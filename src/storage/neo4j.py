"""Neo4j knowledge graph store for semantic memory."""

import re
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from neo4j import AsyncGraphDatabase
from neo4j.exceptions import ClientError as Neo4jClientError

from ..core.config import get_settings
from ..utils.logging_config import get_logger
from .base import GraphStoreBase

logger = get_logger(__name__)


_REL_TYPE_ALLOWLIST = re.compile(r"^[A-Za-z0-9_\s]+$")

# Most-recent episode IDs kept per edge. Interpolated into Cypher list slices, so it
# must stay an int literal.
_EVIDENCE_IDS_CAP = 50


def _sanitize_rel_type(predicate: str) -> str:
    """Sanitize predicate for Neo4j relationship type (SEC-01: strict allowlist, reject invalid)."""
    if not _REL_TYPE_ALLOWLIST.match(predicate):
        raise ValueError(
            "Invalid relationship type: only alphanumeric characters, underscores, and spaces allowed"
        )
    sanitized = "".join(
        c if c.isalnum() or c == "_" else "_" for c in predicate.upper().replace(" ", "_")
    )
    # Strip leading/trailing underscores and collapse runs
    sanitized = "_".join(part for part in sanitized.split("_") if part)
    if not sanitized or not sanitized.replace("_", "").isalnum():
        return "RELATED_TO"
    return sanitized


class Neo4jGraphStore(GraphStoreBase):
    """
    Neo4j-based knowledge graph for semantic memory.
    Stores entities as nodes and relations as edges.

    Note: The scope_id parameter is used as the identity key in the graph.
    Graph data is partitioned by tenant_id and scope_id.
    """

    def __init__(self, driver: Any | None = None):
        if driver is not None:
            self.driver = driver
        else:
            settings = get_settings()
            self.driver = AsyncGraphDatabase.driver(
                settings.database.neo4j_url,
                auth=(settings.database.neo4j_user, settings.database.neo4j_password),
            )

    async def close(self) -> None:
        await self.driver.close()

    async def merge_node(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
        entity_type: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str:
        """Create or update a node. Uses MERGE to avoid duplicates."""
        properties = properties or {}
        if namespace is not None:
            properties["namespace"] = namespace
        now = datetime.now(UTC).isoformat()

        # Node identity is (tenant_id, scope_id, entity) — matching the unique
        # constraint and merge_edge(). entity_type is a mutable property, NOT part
        # of identity; including it here would fork nodes and violate the
        # constraint when an edge first created the node as 'UNKNOWN'.
        query = """
        MERGE (n:Entity {
            tenant_id: $tenant_id,
            scope_id: $scope_id,
            entity: $entity
        })
        ON CREATE SET
            n.created_at = $now,
            n.updated_at = $now,
            n += $properties,
            n.entity_type = $entity_type
        ON MATCH SET
            n.updated_at = $now,
            n += $properties,
            n.entity_type = coalesce($entity_type, n.entity_type)
        RETURN elementId(n) AS node_id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                tenant_id=tenant_id,
                scope_id=scope_id,
                entity=entity,
                entity_type=entity_type,
                properties=properties,
                now=now,
            )
            record = await result.single()
            return record["node_id"] if record else ""

    async def merge_nodes_batch(
        self,
        tenant_id: str,
        scope_id: str,
        nodes: list[dict[str, Any]],
    ) -> int:
        """Batch-merge entity nodes using a single UNWIND query."""
        if not nodes:
            return 0
        now = datetime.now(UTC).isoformat()
        params = [
            {
                "entity": n["entity"],
                "entity_type": n["entity_type"],
                "properties": n.get("properties") or {},
            }
            for n in nodes
        ]

        # Identity is (tenant_id, scope_id, entity) only — see merge_node().
        query = """
        UNWIND $batch AS item
        MERGE (n:Entity {
            tenant_id: $tenant_id,
            scope_id: $scope_id,
            entity: item.entity
        })
        ON CREATE SET
            n.created_at = $now,
            n.updated_at = $now,
            n += item.properties,
            n.entity_type = item.entity_type
        ON MATCH SET
            n.updated_at = $now,
            n += item.properties,
            n.entity_type = coalesce(item.entity_type, n.entity_type)
        RETURN count(n) AS cnt
        """

        try:
            async with self.driver.session() as session:
                result = await session.run(
                    query,
                    tenant_id=tenant_id,
                    scope_id=scope_id,
                    batch=params,
                    now=now,
                )
                record = await result.single()
                return record["cnt"] if record else len(nodes)
        except Exception:
            count = 0
            for n in nodes:
                await self.merge_node(
                    tenant_id=tenant_id,
                    scope_id=scope_id,
                    entity=n["entity"],
                    entity_type=n["entity_type"],
                    properties=n.get("properties"),
                )
                count += 1
            return count

    async def merge_edge(
        self,
        tenant_id: str,
        scope_id: str,
        subject: str,
        predicate: str,
        object: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str:
        """Create or update an edge between two nodes. Creates nodes if they don't exist."""
        target = object  # Avoid shadowing built-in 'object'
        properties = dict(properties or {})
        if namespace is not None:
            properties["namespace"] = namespace
        rel_type = _sanitize_rel_type(predicate)
        confidence = properties.get("confidence", 0.8)
        # evidence_ids is a union across every episode that asserted the edge; `r +=`
        # would overwrite it with only the most recent episode's IDs. Handled apart
        # from the property map, and only when non-empty so fact-sync edges (which
        # pass no evidence) keep their NULL instead of gaining an empty list.
        # ponytail: capped at _EVIDENCE_IDS_CAP most-recent IDs. A hot edge re-asserted
        # every session would otherwise grow the list without bound, and the reader
        # (_retrieve_graph) truncates to step.top_k anyway. Raise the cap if a consumer
        # ever needs full assertion history.
        evidence_ids = properties.pop("evidence_ids", None) or []
        now = datetime.now(UTC).isoformat()

        query = f"""
        MERGE (s:Entity {{
            tenant_id: $tenant_id,
            scope_id: $scope_id,
            entity: $subject
        }})
        ON CREATE SET s.created_at = $now, s.entity_type = 'UNKNOWN'

        MERGE (o:Entity {{
            tenant_id: $tenant_id,
            scope_id: $scope_id,
            entity: $target
        }})
        ON CREATE SET o.created_at = $now, o.entity_type = 'UNKNOWN'

        MERGE (s)-[r:`{rel_type}`]->(o)
        ON CREATE SET
            r.created_at = $now,
            r.updated_at = $now,
            r.confidence = $confidence,
            r += $properties
        ON MATCH SET
            r.updated_at = $now,
            r.access_count = coalesce(r.access_count, 0) + 1,
            r += $properties
        SET r.evidence_ids = CASE
            WHEN size($evidence_ids) > 0 THEN
                ([x IN coalesce(r.evidence_ids, []) WHERE NOT x IN $evidence_ids]
                    + $evidence_ids)[-{_EVIDENCE_IDS_CAP}..]
            ELSE r.evidence_ids
        END

        RETURN elementId(r) AS edge_id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                tenant_id=tenant_id,
                scope_id=scope_id,
                subject=subject,
                target=target,
                properties=properties,
                confidence=confidence,
                evidence_ids=evidence_ids,
                now=now,
            )
            record = await result.single()
            return record["edge_id"] if record else ""

    async def merge_edges_batch(
        self,
        tenant_id: str,
        scope_id: str,
        edges: list[dict[str, Any]],
    ) -> list[str]:
        """Batch-merge multiple edges in a single session.

        Edges are grouped by sanitised relationship type, and each group is
        written with a single UNWIND Cypher statement (Neo4j does not support
        dynamic relationship types inside UNWIND).
        """
        if not edges:
            return []

        from collections import defaultdict

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in edges:
            rel_type = _sanitize_rel_type(edge.get("predicate", "RELATED_TO"))
            props = dict(edge.get("properties", {}) or {})
            groups[rel_type].append(
                {
                    "subject": edge["subject"],
                    "object": edge["object"],
                    "confidence": props.pop("confidence", 0.8),
                    # Unioned separately in the Cypher below — `r +=` would overwrite
                    # it with only the most recent episode's IDs on every re-assertion.
                    "evidence_ids": props.pop("evidence_ids", None) or [],
                    "properties": props,
                }
            )

        now = datetime.now(UTC).isoformat()
        all_ids: list[str] = []

        async with self.driver.session() as session:
            for rel_type, batch in groups.items():
                query = f"""
                UNWIND $batch AS edge
                MERGE (s:Entity {{
                    tenant_id: $tenant_id,
                    scope_id: $scope_id,
                    entity: edge.subject
                }})
                ON CREATE SET s.created_at = $now, s.entity_type = 'UNKNOWN'

                MERGE (o:Entity {{
                    tenant_id: $tenant_id,
                    scope_id: $scope_id,
                    entity: edge.object
                }})
                ON CREATE SET o.created_at = $now, o.entity_type = 'UNKNOWN'

                MERGE (s)-[r:`{rel_type}`]->(o)
                ON CREATE SET
                    r.created_at = $now,
                    r.updated_at = $now,
                    r.confidence = edge.confidence,
                    r += edge.properties
                ON MATCH SET
                    r.updated_at = $now,
                    r.access_count = coalesce(r.access_count, 0) + 1,
                    r += edge.properties
                SET r.evidence_ids = CASE
                    WHEN size(edge.evidence_ids) > 0 THEN
                        ([x IN coalesce(r.evidence_ids, []) WHERE NOT x IN edge.evidence_ids]
                            + edge.evidence_ids)[-{_EVIDENCE_IDS_CAP}..]
                    ELSE r.evidence_ids
                END

                RETURN elementId(r) AS edge_id
                """
                result = await session.run(
                    query,
                    tenant_id=tenant_id,
                    scope_id=scope_id,
                    batch=batch,
                    now=now,
                )
                records = await result.data()
                all_ids.extend(r["edge_id"] for r in records if "edge_id" in r)

        return all_ids

    async def personalized_pagerank(
        self,
        tenant_id: str,
        scope_id: str,
        seed_entities: list[str],
        top_k: int = 20,
        damping: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Run Personalized PageRank from seed entities. Falls back to multi-hop if GDS unavailable.

        The fallback is what actually runs on any deployment without the GDS plugin —
        including this one — so treat it as the primary path, not a safety net. It is a
        path-count proximity score, not PageRank, which is where the unbounded scores
        (315, 744 observed) come from.

        Depth is 2, not 3, on measured evidence: on a real tenant, depth 3 reached 504
        entities against depth 2's 502 — two more — while counting roughly 63x as many
        paths (max raw score 117153 vs 1849) and taking 2.5x as long, which pushed the
        prong past its 2s step budget so it timed out and contributed nothing. The extra
        hop buys reachability that is already there. This also matches the retrieval
        literature, where hop depth contributes far less than cue quality and text
        grounding.
        """
        seed_variants = list(
            dict.fromkeys(
                variant
                for s in (seed_entities or [])
                if isinstance(s, str) and s.strip()
                for variant in (s.strip(), s.strip().lower(), s.strip().title(), s.strip().upper())
            )
        )
        if not seed_variants:
            return []

        fallback_query = """
        MATCH (seed:Entity)
        WHERE seed.tenant_id = $tenant_id
          AND seed.scope_id = $scope_id
          AND seed.entity IN $seeds

        CALL (seed) {
            MATCH path = (seed)-[*1..2]-(related:Entity)
            WHERE related.tenant_id = $tenant_id
              AND related.scope_id = $scope_id
              AND related <> seed
              AND ALL(rel IN relationships(path) WHERE
                  NOT type(rel) IN ['SUPERSEDES', 'CONTRADICTS']
                  AND coalesce(rel.is_current, true) = true
              )
            RETURN related, path
            LIMIT 400
        }

        WITH related,
             min(length(path)) AS min_distance,
             sum(
                 reduce(w = 1.0, rel IN relationships(path) |
                     w * CASE
                         WHEN type(rel) IN ['CAUSED', 'CAUSAL'] THEN 1.35
                         WHEN type(rel) = 'TRANSITIONS_VIA' THEN 1.30
                         WHEN type(rel) IN ['GOAL', 'STATE', 'VALUE', 'POLICY'] THEN 1.25
                         ELSE 1.0
                     END
                 )
             ) AS weighted_paths

        RETURN related.entity AS entity,
               related.entity_type AS entity_type,
               (1.0 / (min_distance + 1)) * weighted_paths AS score,
               properties(related) AS properties
        ORDER BY score DESC
        LIMIT $top_k
        """

        # GDS 2.x removed anonymous projection: gds.pageRank.stream takes a graph *name*,
        # not a {nodeQuery, relationshipQuery} map. The 1.x form this used to send failed
        # with "Type mismatch: expected String but was Map" on every call, so the fallback
        # ran even where GDS was installed. The projection is therefore mandatory, and is
        # dropped again below — a leaked projection holds its nodes in heap for the life
        # of the database.
        # gds.graph.project.cypher warns as deprecated in 2.13 in favour of the
        # gds.graph.project aggregation form. Kept deliberately: the aggregation form
        # projects only nodes that appear in a relationship, so an isolated seed entity
        # would vanish from the graph and take its own PPR mass with it. Revisit when a
        # GDS version actually removes this, and handle isolated seeds explicitly then.
        # Skipping GDS is a *measured* default, not a fear of the plugin. On the full
        # 2,387-sample frozen corpus with GDS live, real PPR scored 0.5031 against the
        # traversal fallback's 0.5046 — a 0.0015 difference, under 4 samples, noise — while
        # read latency went from ~174ms to ~700ms. Four to five times the cost for nothing
        # measurable. This matches the retrieval literature: cue quality and text grounding
        # carry the multi-hop gain, not traversal sophistication.
        #
        # The flag exists so this is an explicit decision. Before it, which algorithm ran
        # was decided implicitly by whether a plugin happened to be installed — the same
        # silent-behaviour class that let a GDS 1.x call survive here undetected.
        if not get_settings().features.graph_pagerank_enabled:
            async with self.driver.session() as session:
                result = await session.run(
                    fallback_query,
                    tenant_id=tenant_id,
                    scope_id=scope_id,
                    seeds=seed_variants,
                    top_k=top_k,
                )
                records = await result.data()
                return list(records) if records else []

        graph_name = f"ppr-{uuid4().hex}"
        node_query = (
            "MATCH (n:Entity) WHERE n.tenant_id = $tenant_id AND n.scope_id = $scope_id "
            "RETURN id(n) AS id"
        )
        rel_query = (
            "MATCH (n1:Entity)-[r]->(n2:Entity) WHERE n1.tenant_id = $tenant_id "
            "AND n1.scope_id = $scope_id RETURN id(n1) AS source, id(n2) AS target"
        )

        async with self.driver.session() as session:
            try:
                await session.run(
                    "CALL gds.graph.project.cypher($graph_name, $node_query, $rel_query, "
                    "{parameters: {tenant_id: $tenant_id, scope_id: $scope_id}}) "
                    "YIELD graphName RETURN graphName",
                    graph_name=graph_name,
                    node_query=node_query,
                    rel_query=rel_query,
                    tenant_id=tenant_id,
                    scope_id=scope_id,
                )
                try:
                    result = await session.run(
                        """
                        MATCH (source:Entity)
                        WHERE source.tenant_id = $tenant_id
                          AND source.scope_id = $scope_id
                          AND source.entity IN $seeds
                        WITH collect(source) AS sources

                        CALL gds.pageRank.stream($graph_name, {
                            dampingFactor: $damping,
                            sourceNodes: sources
                        })
                        YIELD nodeId, score

                        MATCH (n:Entity) WHERE id(n) = nodeId
                        RETURN n.entity AS entity,
                               n.entity_type AS entity_type,
                               score,
                               properties(n) AS properties
                        ORDER BY score DESC
                        LIMIT $top_k
                        """,
                        graph_name=graph_name,
                        tenant_id=tenant_id,
                        scope_id=scope_id,
                        seeds=seed_entities,
                        damping=damping,
                        top_k=top_k,
                    )
                    records = await result.data()
                finally:
                    # Best-effort: a failed drop must not mask the result or the error
                    # that got us here, but it must still be attempted on both paths.
                    try:
                        await session.run(
                            "CALL gds.graph.drop($graph_name, false) YIELD graphName "
                            "RETURN graphName",
                            graph_name=graph_name,
                        )
                    except Exception:
                        logger.warning("gds_projection_drop_failed", extra={"graph": graph_name})
                return list(records) if records else []
            except Neo4jClientError:
                # GDS not installed, or the projection was refused. Either way the
                # fallback is a path-count proximity score, NOT PageRank — which is why
                # its scores are unbounded and its docstring used to lie.
                logger.debug("GDS unavailable, falling back to multi-hop heuristic")
                result = await session.run(
                    fallback_query,
                    tenant_id=tenant_id,
                    scope_id=scope_id,
                    seeds=seed_variants,
                    top_k=top_k,
                )
                records = await result.data()
                return list(records) if records else []

    async def record_belief_revision(
        self,
        tenant_id: str,
        scope_id: str,
        old_id: str,
        new_id: str,
        relation_type: str = "SUPERSEDES",
        reason: str = "",
        namespace: str | None = None,
    ) -> str:
        """Record formal AGM belief-revision edge (:SUPERSEDES or :CONTRADICTS) and expire single-evidence edges."""
        rel_clean = "CONTRADICTS" if str(relation_type).upper() == "CONTRADICTS" else "SUPERSEDES"
        now = datetime.now(UTC).isoformat()
        edge_id = await self.merge_edge(
            tenant_id=tenant_id,
            scope_id=scope_id,
            subject=f"episode:{new_id}",
            predicate=rel_clean,
            object=f"episode:{old_id}",
            properties={
                "confidence": 0.95 if rel_clean == "SUPERSEDES" else 0.65,
                "reason": reason,
                "is_current": True,
                "valid_from": now,
            },
            namespace=namespace,
        )
        if rel_clean == "SUPERSEDES":
            invalidate_query = """
            MATCH (a:Entity {tenant_id: $tenant_id, scope_id: $scope_id})-[r]->(b:Entity {tenant_id: $tenant_id, scope_id: $scope_id})
            WHERE NOT type(r) IN ['SUPERSEDES', 'CONTRADICTS']
              AND r.evidence_ids IS NOT NULL
              AND size(r.evidence_ids) = 1
              AND r.evidence_ids[0] = $old_id
            SET r.is_current = false,
                r.valid_to = coalesce(r.valid_to, $now),
                r.superseded_by = $new_id
            """
            try:
                async with self.driver.session() as session:
                    await session.run(
                        invalidate_query,
                        tenant_id=tenant_id,
                        scope_id=scope_id,
                        old_id=old_id,
                        new_id=new_id,
                        now=now,
                    )
            except Exception as exc:
                logger.debug("neo4j_supersede_edge_invalidation_failed", extra={"error": str(exc)})
        return edge_id

    async def get_entity_facts(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
    ) -> list[dict[str, Any]]:
        """Get all current facts (relations) about an entity using composite index lookup."""
        s = (entity or "").strip()
        if not s:
            return []
        variants = list(dict.fromkeys((s, s.lower(), s.title(), s.upper())))
        query = """
        MATCH (e:Entity)
        WHERE e.tenant_id = $tenant_id
          AND e.scope_id = $scope_id
          AND e.entity IN $variants
        CALL (e) {
            MATCH (e)-[r]-(other:Entity)
            WHERE NOT type(r) IN ['SUPERSEDES', 'CONTRADICTS']
              AND coalesce(r.is_current, true) = true
            RETURN r, other
            LIMIT 80
        }
        RETURN type(r) AS predicate,
               CASE
                   WHEN startNode(r) = e THEN 'outgoing'
                   ELSE 'incoming'
               END AS direction,
               other.entity AS related_entity,
               other.entity_type AS related_type,
               properties(r) AS relation_properties
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                tenant_id=tenant_id,
                scope_id=scope_id,
                variants=variants,
            )
            records = await result.data()
            return list(records) if records else []

    async def get_entity_facts_batch(
        self,
        tenant_id: str,
        scope_id: str,
        entity_names: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        """Get current relations for multiple entities in one indexed Cypher round-trip."""
        if not entity_names:
            return {}

        variant_to_canon: dict[str, list[str]] = {}
        all_variants: list[str] = []
        for raw_name in entity_names:
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            clean = raw_name.strip()
            low = clean.lower()
            if clean not in variant_to_canon.setdefault(low, []):
                variant_to_canon[low].append(clean)
            for v in (clean, low, clean.title(), clean.upper()):
                if v not in all_variants:
                    all_variants.append(v)

        if not all_variants:
            return {}

        query = """
        MATCH (e:Entity)
        WHERE e.tenant_id = $tenant_id
          AND e.scope_id = $scope_id
          AND e.entity IN $variants
        CALL (e) {
            MATCH (e)-[r]-(other:Entity)
            WHERE NOT type(r) IN ['SUPERSEDES', 'CONTRADICTS']
              AND coalesce(r.is_current, true) = true
            RETURN r, other
            LIMIT 60
        }
        RETURN e.entity AS entity_name,
               type(r) AS predicate,
               CASE
                   WHEN startNode(r) = e THEN 'outgoing'
                   ELSE 'incoming'
               END AS direction,
               other.entity AS related_entity,
               other.entity_type AS related_type,
               properties(r) AS relation_properties
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                tenant_id=tenant_id,
                scope_id=scope_id,
                variants=all_variants,
            )
            records = await result.data()

        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in records or []:
            raw_matched = record.pop("entity_name", None)
            if raw_matched is None:
                continue
            matched = str(raw_matched).strip().lower()
            targets = variant_to_canon.get(matched) or [str(raw_matched)]
            for canon in targets:
                grouped.setdefault(canon, []).append(dict(record))
        return grouped


async def initialize_graph_schema(store: Neo4jGraphStore) -> None:
    """Initialize Neo4j constraints and indexes.

    Tries to create a unique constraint (best-case for correctness).
    Falls back to a plain RANGE index if duplicates already exist.
    """
    async with store.driver.session() as session:
        # Try unique constraint first; fall back to plain index if duplicates exist.
        try:
            await session.run("""
                CREATE CONSTRAINT entity_unique IF NOT EXISTS
                FOR (n:Entity)
                REQUIRE (n.tenant_id, n.scope_id, n.entity) IS UNIQUE
            """)
        except Exception:
            await session.run("""
                CREATE INDEX entity_lookup IF NOT EXISTS
                FOR (n:Entity)
                ON (n.tenant_id, n.scope_id, n.entity)
            """)
        await session.run("""
            CREATE INDEX entity_type_idx IF NOT EXISTS
            FOR (n:Entity)
            ON (n.tenant_id, n.scope_id, n.entity_type)
        """)
        await session.run("""
            CREATE INDEX entity_time_idx IF NOT EXISTS
            FOR (n:Entity)
            ON (n.tenant_id, n.scope_id, n.updated_at)
        """)
