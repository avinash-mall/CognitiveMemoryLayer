"""Neocortical store: semantic memory facade (graph + fact store)."""

import inspect
from datetime import datetime
from typing import Any, Protocol

from ...core.schemas import Relation
from .schemas import FactCategory, SemanticFact


class GraphStoreLike(Protocol):
    """Graph-store contract used by neocortical memory."""

    async def merge_node(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
        entity_type: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str: ...

    async def merge_edge(
        self,
        tenant_id: str,
        scope_id: str,
        subject: str,
        predicate: str,
        object: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str: ...

    async def merge_nodes_batch(
        self,
        tenant_id: str,
        scope_id: str,
        nodes: list[dict[str, Any]],
    ) -> int: ...

    async def merge_edges_batch(
        self,
        tenant_id: str,
        scope_id: str,
        edges: list[dict[str, Any]],
    ) -> list[str]: ...

    async def personalized_pagerank(
        self,
        tenant_id: str,
        scope_id: str,
        seed_entities: list[str],
        top_k: int = 20,
        damping: float = 0.85,
    ) -> list[dict[str, Any]]: ...

    async def get_entity_facts(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
    ) -> list[dict[str, Any]]: ...

    async def get_entity_facts_batch(
        self,
        tenant_id: str,
        scope_id: str,
        entity_names: list[str],
    ) -> dict[str, list[dict[str, Any]]]: ...


class FactStoreLike(Protocol):
    """Fact-store contract used by neocortical memory."""

    async def upsert_fact(
        self,
        tenant_id: str,
        key: str,
        value: Any,
        confidence: float = 0.8,
        evidence_ids: list[str] | None = None,
        valid_from: datetime | None = None,
        context_tags: list[str] | None = None,
        valid_to: datetime | None = None,
    ) -> SemanticFact: ...

    async def get_fact(
        self,
        tenant_id: str,
        key: str,
        include_historical: bool = False,
        *,
        scope: str | None = None,
    ) -> SemanticFact | None: ...

    async def get_tenant_profile(self, tenant_id: str) -> dict[str, Any]: ...

    async def search_facts(
        self,
        tenant_id: str,
        query: str,
        limit: int = 20,
    ) -> list[SemanticFact]: ...

    async def search_facts_batch(
        self,
        tenant_id: str,
        entity_names: list[str],
        limit_per_entity: int = 5,
    ) -> dict[str, list[SemanticFact]]: ...

    async def get_facts_by_category(
        self,
        tenant_id: str,
        category: FactCategory,
        current_only: bool = True,
        limit: int = 50,
    ) -> list[SemanticFact]: ...

    async def get_facts_by_categories(
        self,
        tenant_id: str,
        categories: list[FactCategory],
        current_only: bool = True,
        limit: int = 200,
    ) -> list[SemanticFact]: ...

    async def invalidate_fact(
        self,
        tenant_id: str,
        key: str,
        reason: str = "superseded",
    ) -> bool: ...


class NeocorticalStore:
    """
    Semantic memory store combining knowledge graph, structured fact store, and cortical hypergraph.
    """

    def __init__(
        self,
        graph_store: GraphStoreLike,
        fact_store: FactStoreLike,
        hypergraph: Any | None = None,
    ):
        self.graph = graph_store
        self.facts = fact_store
        if hypergraph is not None:
            self.hypergraph = hypergraph
        else:
            from .hypergraph import CorticalHypergraphEngine

            pg_sf = getattr(fact_store, "session_factory", None)
            sq_store = getattr(fact_store, "_mem_store", None)
            self.hypergraph = CorticalHypergraphEngine(
                pg_session_factory=pg_sf,
                sqlite_store=sq_store,
                neo4j_graph=graph_store,
            )

    async def store_fact(
        self,
        tenant_id: str,
        key: str,
        value: Any,
        confidence: float = 0.8,
        evidence_ids: list[str] | None = None,
        context_tags: list[str] | None = None,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
    ) -> SemanticFact:
        """Store a semantic fact; optionally sync to graph if relation-like. Holistic: tenant-only."""
        fact = await self.facts.upsert_fact(
            tenant_id,
            key,
            value,
            confidence,
            evidence_ids,
            context_tags=context_tags,
            valid_from=valid_from,
            valid_to=valid_to,
        )
        if ":" in key and isinstance(value, str):
            await self._sync_fact_to_graph(tenant_id, fact)
        return fact

    async def store_relation(
        self,
        tenant_id: str,
        relation: Relation,
        evidence_ids: list[str] | None = None,
    ) -> str:
        """Store a relation in the knowledge graph. Holistic: tenant as partition."""
        edge_id = await self.graph.merge_edge(
            tenant_id,
            tenant_id,  # scope_id = tenant_id for holistic (one partition per tenant)
            subject=relation.subject,
            predicate=relation.predicate,
            object=relation.object,
            properties={
                "confidence": relation.confidence,
                "evidence_ids": evidence_ids or [],
            },
        )
        return edge_id

    async def store_relations_batch(
        self,
        tenant_id: str,
        relations: list[Relation],
        evidence_ids: list[str] | None = None,
    ) -> list[str]:
        """Store multiple relations using batch merge when available."""
        if hasattr(self.graph, "merge_edges_batch") and len(relations) > 1:
            edges = [
                {
                    "subject": r.subject,
                    "predicate": r.predicate,
                    "object": r.object,
                    "properties": {
                        "confidence": r.confidence,
                        "evidence_ids": evidence_ids or [],
                    },
                }
                for r in relations
            ]
            return await self.graph.merge_edges_batch(tenant_id, tenant_id, edges)
        return [await self.store_relation(tenant_id, rel, evidence_ids) for rel in relations]

    async def get_fact(
        self,
        tenant_id: str,
        key: str,
        include_historical: bool = False,
        *,
        scope: str | None = None,
    ) -> SemanticFact | None:
        """Get a fact by key (optionally filtered to *scope*). Holistic: tenant-only."""
        if scope is not None:
            return await self.facts.get_fact(
                tenant_id, key, include_historical=include_historical, scope=scope
            )
        if include_historical:
            return await self.facts.get_fact(tenant_id, key, include_historical=True)
        return await self.facts.get_fact(tenant_id, key)

    async def get_tenant_profile(self, tenant_id: str) -> dict[str, Any]:
        """Get structured profile for tenant. Holistic: tenant-only."""
        return await self.facts.get_tenant_profile(tenant_id)

    async def multi_hop_query(
        self,
        tenant_id: str,
        seed_entities: list[str],
    ) -> list[dict[str, Any]]:
        """Multi-hop reasoning from seed entities via Personalized PageRank.

        Depth is **not** a parameter. Reachability is whatever
        ``personalized_pagerank`` propagates from the seeds; this method takes its
        top 20 entities, keeps the first 10, and attaches each one's graph
        relations and semantic facts. There is no hop loop to bound.

        Uses single-query batching to avoid the N+1 pattern:
        one Cypher ``UNWIND`` call for all graph relations and one
        SQL ``subject IN (...)`` call for all semantic facts.

        Holistic: tenant-only.
        """
        # ponytail: if real depth control is ever needed it belongs in
        # personalized_pagerank (damping / iteration count), not as a max_hops
        # argument here — a previous `max_hops=3` was accepted and never read.
        related = await self.graph.personalized_pagerank(
            tenant_id, tenant_id, seed_entities=seed_entities, top_k=20
        )
        entity_names = [item["entity"] for item in related[:10]]
        if not entity_names:
            return []

        # Single Cypher query for all entities (replaces N individual calls)
        graph_by_entity = await self.graph.get_entity_facts_batch(
            tenant_id, tenant_id, entity_names
        )

        # Single SQL query for all entities (replaces N individual calls)
        facts_by_entity = await self.facts.search_facts_batch(
            tenant_id, entity_names, limit_per_entity=5
        )

        results: list[dict[str, Any]] = []
        for name in entity_names:
            score = next(
                (item.get("score", 0) for item in related if item["entity"] == name),
                0,
            )
            results.append(
                {
                    "entity": name,
                    "relations": graph_by_entity.get(name, []),
                    "facts": [
                        {"key": f.key, "value": f.value, "confidence": f.confidence}
                        for f in facts_by_entity.get(name, [])
                    ],
                    "relevance_score": score,
                }
            )
        return results

    async def text_search(
        self,
        tenant_id: str,
        query: str,
        limit: int = 10,
        namespace: str | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """Search semantic memory by text. Holistic: tenant-only."""
        kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(self.facts.search_facts).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_kw or "namespace" in params:
                kwargs["namespace"] = namespace
            if has_var_kw or "include_superseded" in params:
                kwargs["include_superseded"] = include_superseded
        except (TypeError, ValueError):
            pass
        facts = await self.facts.search_facts(tenant_id, query, limit, **kwargs)
        return [
            {
                "type": "fact",
                "key": f.key,
                "value": f.value,
                "confidence": f.confidence,
                "category": f.category.value,
                "context_tags": list(f.context_tags),
                "valid_from": f.valid_from,
                "valid_to": f.valid_to,
                "is_current": f.is_current,
                "updated_at": f.updated_at,
                "created_at": f.created_at,
            }
            for f in facts
        ]

    async def _sync_fact_to_graph(self, tenant_id: str, fact: SemanticFact) -> None:
        """Sync a fact to the knowledge graph as a relation. Partition by tenant."""
        rel_type = fact.category.value.upper()
        props: dict[str, Any] = {
            "confidence": fact.confidence,
            "fact_id": fact.id,
            "predicate": fact.predicate,
            "is_current": bool(fact.is_current),
            "evidence_ids": list(fact.evidence_ids or []),
        }
        if fact.valid_to is not None:
            props["valid_to"] = (
                fact.valid_to.isoformat()
                if hasattr(fact.valid_to, "isoformat")
                else str(fact.valid_to)
            )
        await self.graph.merge_edge(
            tenant_id,
            tenant_id,
            subject=fact.subject,
            predicate=rel_type,
            object=str(fact.value),
            properties=props,
        )
