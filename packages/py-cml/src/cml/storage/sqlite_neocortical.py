"""SQLite-backed Neocortical Graph & Semantic Fact Stores for py-cml embedded parity.

Replaces NoOpGraphStore and NoOpFactStore in EmbeddedCognitiveMemoryLayer so embedded
deployments get full entity-relation graph traversal, sub-5ms Personalized PageRank,
versioned semantic facts, and tokenized BM25/keyword fact search over a single SQLite DB.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import aiosqlite

from src.memory.neocortical.schemas import FactCategory, SemanticFact
from src.storage.base import GraphStoreBase


def _parse_iso_dt(val: Any) -> datetime | None:
    if not val or not isinstance(val, str):
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None


def _norm_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _extract_fact_qualifiers(tags: list[str] | None) -> tuple[str | None, str | None, bool]:
    scope: str | None = None
    axis: str | None = None
    explicit_composes = False
    for raw_tag in tags or []:
        t_low = str(raw_tag or "").strip().lower()
        if t_low.startswith("scope:") and scope is None:
            val = t_low[6:].strip()
            if val:
                scope = val
        elif t_low.startswith("axis:") and axis is None:
            val = t_low[5:].strip()
            if val:
                axis = val
        elif t_low == "relation:composes":
            explicit_composes = True
    return scope, axis, explicit_composes


def _extract_generation_tags(tags: list[str] | None) -> tuple[int | None, int | None]:
    if not tags:
        return None, None
    write_gen: int | None = None
    plan_gen: int | None = None
    for raw_tag in tags:
        t_low = str(raw_tag or "").strip().lower()
        if t_low.startswith("write_gen:") and write_gen is None:
            val = t_low[10:].strip()
            if val.isdigit():
                write_gen = int(val)
        elif t_low.startswith("plan_gen:") and plan_gen is None:
            val = t_low[9:].strip()
            if val.isdigit():
                plan_gen = int(val)
    return write_gen, plan_gen


def _append_unique_tag(tags: list[str] | None, tag: str) -> list[str]:
    out = [str(t) for t in (tags or []) if t]
    if tag not in out:
        out.append(tag)
    return out


def _infer_category_subject_predicate(key: str) -> tuple[FactCategory, str, str]:
    parts = [p.strip() for p in (key or "").split(":") if p.strip()]
    subject = parts[0] if parts else "user"
    predicate = parts[-1] if len(parts) >= 2 else (key or "fact")
    cat = FactCategory.CUSTOM
    if len(parts) >= 3:
        raw_cat = parts[1].lower()
        for c in FactCategory:
            if c.value == raw_cat:
                cat = c
                break
    return cat, subject, predicate


class SQLiteGraphStore(GraphStoreBase):
    """SQLite-backed knowledge graph with fast in-memory Personalized PageRank."""

    def __init__(
        self,
        sqlite_memory_store: Any,
        *,
        invalidation_fence: Any | None = None,
    ) -> None:
        self._mem_store = sqlite_memory_store
        self.invalidation_fence = invalidation_fence

    async def _db(self) -> aiosqlite.Connection:
        if self._mem_store._db is None:
            await self._mem_store.initialize()
        assert self._mem_store._db is not None
        return self._mem_store._db

    async def merge_node(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
        entity_type: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str:
        db = await self._db()
        norm = entity.strip()
        node_id = f"{tenant_id}:{scope_id}:{norm.lower()}"
        props = dict(properties or {})
        if namespace is not None:
            props["namespace"] = namespace
        now = datetime.now(UTC).isoformat()
        await db.execute(
            """
            INSERT INTO graph_nodes (id, tenant_id, scope_id, entity, entity_type, properties, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                entity_type = excluded.entity_type,
                properties = excluded.properties,
                updated_at = excluded.updated_at
            """,
            (node_id, tenant_id, scope_id, norm, entity_type or "ENTITY", json.dumps(props), now),
        )
        await db.commit()
        return node_id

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
        db = await self._db()
        s_norm = subject.strip()
        p_norm = (predicate or "RELATED_TO").strip().upper().replace(" ", "_")
        o_norm = object.strip()
        await self.merge_node(tenant_id, scope_id, s_norm, "ENTITY", namespace=namespace)
        await self.merge_node(tenant_id, scope_id, o_norm, "ENTITY", namespace=namespace)
        edge_id = f"{tenant_id}:{scope_id}:{s_norm.lower()}:{p_norm}:{o_norm.lower()}"
        props = dict(properties or {})
        now = datetime.now(UTC).isoformat()
        await db.execute(
            """
            INSERT INTO graph_edges (id, tenant_id, scope_id, subject, predicate, object, properties, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                properties = excluded.properties,
                updated_at = excluded.updated_at
            """,
            (edge_id, tenant_id, scope_id, s_norm, p_norm, o_norm, json.dumps(props), now),
        )
        await db.commit()
        return edge_id

    async def merge_edges_batch(
        self,
        tenant_id: str,
        scope_id: str,
        edges: list[dict[str, Any]],
    ) -> list[str]:
        if not edges:
            return []
        db = await self._db()
        now = datetime.now(UTC).isoformat()
        ids: list[str] = []
        for e in edges:
            subj = str(e.get("subject") or "").strip()
            pred = str(e.get("predicate") or "RELATED_TO").strip().upper().replace(" ", "_")
            obj = str(e.get("object") or "").strip()
            if not (subj and obj):
                continue
            ns = e.get("namespace")
            node_props = json.dumps({"namespace": ns} if ns is not None else {})
            for ent in (subj, obj):
                nid = f"{tenant_id}:{scope_id}:{ent.lower()}"
                await db.execute(
                    """
                    INSERT INTO graph_nodes (id, tenant_id, scope_id, entity, entity_type, properties, updated_at)
                    VALUES (?, ?, ?, ?, 'ENTITY', ?, ?)
                    ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at
                    """,
                    (nid, tenant_id, scope_id, ent, node_props, now),
                )
            eid = f"{tenant_id}:{scope_id}:{subj.lower()}:{pred}:{obj.lower()}"
            e_props = dict(e.get("properties") or {})
            if ns is not None:
                e_props["namespace"] = ns
            await db.execute(
                """
                INSERT INTO graph_edges (id, tenant_id, scope_id, subject, predicate, object, properties, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    properties = excluded.properties,
                    updated_at = excluded.updated_at
                """,
                (eid, tenant_id, scope_id, subj, pred, obj, json.dumps(e_props), now),
            )
            ids.append(eid)
        await db.commit()
        return ids

    async def get_entity_facts(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
    ) -> list[dict[str, Any]]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        ent_low = entity.strip().lower()
        async with db.execute(
            """
            SELECT subject, predicate, object, properties
            FROM graph_edges
            WHERE tenant_id = ? AND (lower(subject) = ? OR lower(object) = ?)
            LIMIT 50
            """,
            (tenant_id, ent_low, ent_low),
        ) as cur:
            rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            pred = str(r["predicate"] or "")
            if pred.upper() in ("SUPERSEDES", "CONTRADICTS"):
                continue
            props = json.loads(r["properties"] or "{}")
            if props.get("is_current") is False:
                continue
            out.append(
                {
                    "subject": r["subject"],
                    "predicate": pred,
                    "object": r["object"],
                    "properties": props,
                    "relation_properties": props,
                    "evidence_ids": props.get("evidence_ids", []),
                }
            )
        return out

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
            db = await self._db()
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT subject, predicate, object, properties FROM graph_edges WHERE tenant_id = ? AND scope_id = ?",
                (tenant_id, scope_id),
            ) as cur:
                rows = await cur.fetchall()
            for r in rows:
                pred = str(r["predicate"] or "").upper()
                if pred in ("SUPERSEDES", "CONTRADICTS"):
                    continue
                props = json.loads(r["properties"] or "{}")
                eids = props.get("evidence_ids") or []
                if len(eids) == 1 and str(eids[0]) == str(old_id):
                    props["is_current"] = False
                    props["valid_to"] = props.get("valid_to") or now
                    props["superseded_by"] = new_id
                    await db.execute(
                        """
                        UPDATE graph_edges SET properties = ?, updated_at = ?
                        WHERE tenant_id = ? AND scope_id = ? AND subject = ? AND predicate = ? AND object = ?
                        """,
                        (
                            json.dumps(props),
                            now,
                            tenant_id,
                            scope_id,
                            r["subject"],
                            r["predicate"],
                            r["object"],
                        ),
                    )
            await db.commit()
        return edge_id

    async def get_entity_facts_batch(
        self,
        tenant_id: str,
        scope_id: str,
        entity_names: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for name in entity_names:
            facts = await self.get_entity_facts(tenant_id, scope_id, name)
            if facts:
                out[name] = facts
        return out

    async def personalized_pagerank(
        self,
        tenant_id: str,
        scope_id: str,
        seed_entities: list[str],
        top_k: int = 20,
        damping: float = 0.85,
    ) -> list[dict[str, Any]]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT subject, predicate, object, properties FROM graph_edges WHERE tenant_id = ? LIMIT 5000",
            (tenant_id,),
        ) as cur:
            rows = await cur.fetchall()
        if not rows or not seed_entities:
            return []

        adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        display_name: dict[str, str] = {}
        edge_evidence: dict[str, list[str]] = defaultdict(list)
        edge_weights = {
            "CAUSED": 1.35,
            "CAUSAL": 1.35,
            "TRANSITIONS_VIA": 1.30,
            "GOAL": 1.25,
            "STATE": 1.25,
            "VALUE": 1.25,
            "POLICY": 1.25,
        }
        for r in rows:
            pred = str(r["predicate"] or "").upper()
            if pred in ("SUPERSEDES", "CONTRADICTS"):
                continue
            props = json.loads(r["properties"] or "{}")
            if props.get("is_current") is False:
                continue
            s = str(r["subject"])
            o = str(r["object"])
            sl, ol = s.lower(), o.lower()
            display_name[sl] = s
            display_name[ol] = o
            w = edge_weights.get(pred, 1.0)
            adj[sl].append((ol, w))
            adj[ol].append((sl, w))
            for eid in props.get("evidence_ids", []) or []:
                edge_evidence[sl].append(str(eid))
                edge_evidence[ol].append(str(eid))

        seeds = [s.strip().lower() for s in seed_entities if s.strip().lower() in display_name]
        if not seeds:
            return []
        p_val = 1.0 / len(seeds)
        p_vec = {s: p_val for s in seeds}
        scores = dict(p_vec)
        for _ in range(10):
            nxt: dict[str, float] = {k: (1.0 - damping) * v for k, v in p_vec.items()}
            for u, mass in scores.items():
                nbrs = adj.get(u)
                if not nbrs:
                    continue
                total_w = sum(w for _, w in nbrs) or 1.0
                for v, w in nbrs:
                    nxt[v] = nxt.get(v, 0.0) + damping * mass * (w / total_w)
            scores = nxt

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                "entity": display_name.get(node, node),
                "score": round(sc, 5),
                "evidence_ids": list(dict.fromkeys(edge_evidence.get(node, [])))[:10],
            }
            for node, sc in ranked
        ]


class SQLiteFactStore:
    """SQLite-backed SemanticFactStore with tokenized relevance search."""

    def __init__(
        self,
        sqlite_memory_store: Any,
        *,
        invalidation_fence: Any | None = None,
    ) -> None:
        self._mem_store = sqlite_memory_store
        self.invalidation_fence = invalidation_fence

    async def _db(self) -> aiosqlite.Connection:
        if self._mem_store._db is None:
            await self._mem_store.initialize()
        assert self._mem_store._db is not None
        return self._mem_store._db

    @staticmethod
    def _row_to_fact(row: dict[str, Any]) -> SemanticFact:
        raw_cat = str(row.get("category") or "custom")
        cat = FactCategory.CUSTOM
        for c in FactCategory:
            if c.value == raw_cat:
                cat = c
                break

        def _parse_dt(val: Any) -> datetime | None:
            if not val or not isinstance(val, str):
                return None
            try:
                return datetime.fromisoformat(val.replace("Z", "+00:00"))
            except ValueError:
                return None

        now = datetime.now(UTC)
        return SemanticFact(
            id=str(row["id"]),
            tenant_id=str(row["tenant_id"]),
            category=cat,
            key=str(row["key"]),
            subject=str(row["subject"]),
            predicate=str(row["predicate"]),
            value=json.loads(row["value_json"]) if row.get("value_json") else "",
            value_type=str(row.get("value_type") or "string"),
            context_tags=json.loads(row.get("context_tags") or "[]"),
            confidence=float(row.get("confidence") or 0.8),
            evidence_count=int(row.get("evidence_count") or 1),
            evidence_ids=json.loads(row.get("evidence_ids") or "[]"),
            valid_from=_parse_dt(row.get("valid_from")),
            valid_to=_parse_dt(row.get("valid_to")),
            is_current=bool(row.get("is_current", 1)),
            created_at=_parse_dt(row.get("created_at")) or now,
            updated_at=_parse_dt(row.get("updated_at")) or now,
            version=int(row.get("version") or 1),
            supersedes_id=row.get("supersedes_id"),
        )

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
        *,
        write_generation: int | None = None,
        plan_generation: int | None = None,
    ) -> SemanticFact:
        if self.invalidation_fence is not None:
            tag_wgen, tag_pgen = _extract_generation_tags(context_tags)
            eff_wgen = write_generation if write_generation is not None else tag_wgen
            eff_pgen = plan_generation if plan_generation is not None else tag_pgen
            if eff_wgen is not None or eff_pgen is not None:
                allowed, receipt = self.invalidation_fence.validate_write(
                    tenant_id,
                    key,
                    write_generation=eff_wgen,
                    plan_generation=eff_pgen,
                    operation="upsert_fact",
                )
                if not allowed and receipt is not None:
                    raise receipt.as_error()
        db = await self._db()
        db.row_factory = aiosqlite.Row
        cat, subject, predicate = _infer_category_subject_predicate(key)
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        val_json = json.dumps(value)
        vtype = "list" if isinstance(value, list) else "string"
        already_expired = bool(valid_to is not None and _norm_utc(valid_to) < now_dt)

        async with db.execute(
            "SELECT * FROM semantic_facts WHERE tenant_id = ? AND key = ? AND is_current = 1 ORDER BY version DESC, updated_at DESC",
            (tenant_id, key),
        ) as cur:
            current_rows = [dict(r) for r in await cur.fetchall()]

        in_scope, in_axis, in_composes = _extract_fact_qualifiers(context_tags)
        ex: dict[str, Any] | None = None
        for cand in current_rows:
            ex_tags = json.loads(cand.get("context_tags") or "[]")
            ex_scope, ex_axis, _ = _extract_fact_qualifiers(ex_tags)
            if (
                (not in_composes or in_axis is not None)
                and (ex_scope, ex_axis) == (in_scope, in_axis)
            ) or (
                in_composes
                and in_axis is None
                and (ex_scope, ex_axis) == (in_scope, None)
                and cand.get("value_json") == val_json
            ):
                ex = cand
                break

        supersedes_id: str | None = None
        new_ver = 1
        out_is_current = 0 if already_expired else 1
        out_valid_from = valid_from.isoformat() if valid_from else None
        out_valid_to = valid_to.isoformat() if valid_to else None
        out_tags = list(context_tags or [])

        if ex is not None:
            prev_ev = json.loads(ex.get("evidence_ids") or "[]")
            merged_ev = list(dict.fromkeys(prev_ev + list(evidence_ids or [])))
            new_ver = int(ex.get("version") or 1) + 1
            if ex.get("value_json") == val_json and not already_expired:
                await db.execute(
                    """
                    UPDATE semantic_facts SET
                        confidence = ?, evidence_count = ?, evidence_ids = ?,
                        valid_from = ?, valid_to = ?, updated_at = ?, version = ?
                    WHERE id = ?
                    """,
                    (
                        confidence,
                        len(merged_ev) or 1,
                        json.dumps(merged_ev),
                        valid_from.isoformat() if valid_from else ex.get("valid_from"),
                        valid_to.isoformat() if valid_to else ex.get("valid_to"),
                        now,
                        new_ver,
                        ex["id"],
                    ),
                )
                await db.commit()
                async with db.execute(
                    "SELECT * FROM semantic_facts WHERE id = ? LIMIT 1", (ex["id"],)
                ) as cur:
                    updated_row = await cur.fetchone()
                assert updated_row is not None
                return self._row_to_fact(dict(updated_row))
            ex_vf = _parse_iso_dt(ex.get("valid_from"))
            if (
                valid_from is not None
                and ex_vf is not None
                and _norm_utc(valid_from) < _norm_utc(ex_vf)
                and ex.get("value_json") != val_json
            ):
                # Out-of-order historical backfill: preserve existing current fact untouched
                out_is_current = 0
                out_valid_from = valid_from.isoformat()
                out_valid_to = ex["valid_from"]
                new_ver = max(1, int(ex.get("version") or 1))
                supersedes_id = None
            else:
                # Chronological progression: distinguish warranted time-expiry vs contradiction
                supersedes_id = str(ex["id"])
                eff_dt = valid_from or now_dt
                end_iso = eff_dt.isoformat()
                ex_tags_list = json.loads(ex.get("context_tags") or "[]")
                ex_vt = _parse_iso_dt(ex.get("valid_to"))
                if ex_vt is not None and _norm_utc(ex_vt) <= _norm_utc(eff_dt):
                    retired_tags = _append_unique_tag(ex_tags_list, "retirement:time_expired")
                    out_tags = _append_unique_tag(out_tags, "retirement:time_warranted")
                    await db.execute(
                        "UPDATE semantic_facts SET is_current = 0, context_tags = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(retired_tags), now, ex["id"]),
                    )
                else:
                    retired_tags = _append_unique_tag(ex_tags_list, "retirement:contradiction")
                    await db.execute(
                        "UPDATE semantic_facts SET is_current = 0, valid_to = ?, context_tags = ?, updated_at = ? WHERE id = ?",
                        (end_iso, json.dumps(retired_tags), now, ex["id"]),
                    )
        elif current_rows:
            same_scope_sibling = any(
                _extract_fact_qualifiers(json.loads(sib.get("context_tags") or "[]"))[0] == in_scope
                for sib in current_rows
            )
            rel_tag = (
                "relation:composes"
                if (same_scope_sibling or in_composes)
                else "relation:scoped_parallel"
            )
            for sib in current_rows:
                sib_tags = _append_unique_tag(json.loads(sib.get("context_tags") or "[]"), rel_tag)
                await db.execute(
                    "UPDATE semantic_facts SET context_tags = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(sib_tags), now, sib["id"]),
                )
            out_tags = _append_unique_tag(out_tags, rel_tag)

        fid = str(uuid4())
        ev_list = list(evidence_ids or [])
        await db.execute(
            """
            INSERT INTO semantic_facts (
                id, tenant_id, category, key, subject, predicate, value_json, value_type,
                context_tags, confidence, evidence_count, evidence_ids, valid_from, valid_to,
                is_current, created_at, updated_at, version, supersedes_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fid,
                tenant_id,
                cat.value,
                key,
                subject,
                predicate,
                val_json,
                vtype,
                json.dumps(out_tags),
                confidence,
                max(1, len(ev_list)),
                json.dumps(ev_list),
                out_valid_from,
                out_valid_to,
                out_is_current,
                now,
                now,
                new_ver,
                supersedes_id,
            ),
        )
        await db.commit()
        async with db.execute("SELECT * FROM semantic_facts WHERE id = ? LIMIT 1", (fid,)) as cur:
            inserted_row = await cur.fetchone()
        assert inserted_row is not None
        return self._row_to_fact(dict(inserted_row))

    async def get_fact(
        self,
        tenant_id: str,
        key: str,
        include_historical: bool = False,
        *,
        scope: str | None = None,
    ) -> SemanticFact | None:
        scope_tag: str | None = None
        if scope is not None and scope.strip():
            s_low = scope.strip().lower()
            scope_tag = s_low if s_low.startswith("scope:") else f"scope:{s_low}"

        db = await self._db()
        db.row_factory = aiosqlite.Row
        sql = "SELECT * FROM semantic_facts WHERE tenant_id = ? AND key = ?"
        params: list[Any] = [tenant_id, key]
        if not include_historical:
            sql += " AND is_current = 1 AND (valid_to IS NULL OR valid_to >= ?)"
            params.append(datetime.now(UTC).isoformat())
        sql += " ORDER BY version DESC, updated_at DESC"
        if scope_tag is None:
            sql += " LIMIT 1"
            async with db.execute(sql, params) as cur:
                row = await cur.fetchone()
            return self._row_to_fact(dict(row)) if row else None

        async with db.execute(sql, params) as cur:
            rows = await cur.fetchall()
        for row in rows:
            d = dict(row)
            row_tags = [str(t).strip().lower() for t in json.loads(d.get("context_tags") or "[]")]
            if scope_tag in row_tags:
                return self._row_to_fact(d)
        return None

    async def get_facts_by_category(
        self,
        tenant_id: str,
        category: FactCategory,
        current_only: bool = True,
        limit: int = 50,
    ) -> list[SemanticFact]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        sql = "SELECT * FROM semantic_facts WHERE tenant_id = ? AND category = ?"
        params: list[Any] = [tenant_id, category.value]
        if current_only:
            sql += " AND is_current = 1 AND (valid_to IS NULL OR valid_to >= ?)"
            params.append(datetime.now(UTC).isoformat())
        sql += " ORDER BY confidence DESC, updated_at DESC LIMIT ?"
        params.append(limit)
        async with db.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_fact(dict(r)) for r in rows]

    async def get_facts_by_categories(
        self,
        tenant_id: str,
        categories: list[FactCategory],
        current_only: bool = True,
        limit: int = 200,
    ) -> list[SemanticFact]:
        if not categories:
            return []
        db = await self._db()
        db.row_factory = aiosqlite.Row
        placeholders = ", ".join("?" for _ in categories)
        sql = f"SELECT * FROM semantic_facts WHERE tenant_id = ? AND category IN ({placeholders})"
        params: list[Any] = [tenant_id, *[c.value for c in categories]]
        if current_only:
            sql += " AND is_current = 1 AND (valid_to IS NULL OR valid_to >= ?)"
            params.append(datetime.now(UTC).isoformat())
        sql += " ORDER BY confidence DESC LIMIT ?"
        params.append(limit)
        async with db.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_fact(dict(r)) for r in rows]

    async def get_tenant_profile(self, tenant_id: str) -> dict[str, Any]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        now_iso = datetime.now(UTC).isoformat()
        async with db.execute(
            "SELECT * FROM semantic_facts WHERE tenant_id = ? AND is_current = 1 AND (valid_to IS NULL OR valid_to >= ?) ORDER BY confidence DESC LIMIT 200",
            (tenant_id, now_iso),
        ) as cur:
            rows = await cur.fetchall()
        grouped: dict[str, dict[str, Any]] = defaultdict(dict)
        for r in rows:
            fact = self._row_to_fact(dict(r))
            grouped[fact.category.value][fact.predicate] = fact.value
        return dict(grouped)

    async def search_facts(
        self,
        tenant_id: str,
        query: str,
        limit: int = 20,
        *,
        namespace: str | None = None,
        include_superseded: bool = False,
    ) -> list[SemanticFact]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        tokens = [
            t
            for t in re.findall(r"[a-zA-Z0-9]{2,}", (query or "").lower())
            if t not in {"the", "and", "for", "what", "when", "where", "who", "how", "did", "does"}
        ]
        if not tokens:
            return []
        now_iso = datetime.now(UTC).isoformat()
        sql = "SELECT * FROM semantic_facts WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        if not include_superseded:
            sql += " AND is_current = 1 AND (valid_to IS NULL OR valid_to >= ?)"
            params.append(now_iso)
            sql += " ORDER BY confidence DESC, updated_at DESC LIMIT 1000"
        else:
            sql += " ORDER BY is_current DESC, updated_at DESC LIMIT 1000"
        async with db.execute(sql, params) as cur:
            rows = await cur.fetchall()
        unique_tokens = set(tokens)
        ns_tag = f"ns:{namespace}" if namespace else None
        q_low = (query or "").lower().strip()
        scored: list[tuple[tuple[float, int, float], SemanticFact]] = []
        for r in rows:
            fact = self._row_to_fact(dict(r))
            if ns_tag is not None:
                tags = fact.context_tags or []
                if tags and ns_tag not in tags and any(str(t).startswith("ns:") for t in tags):
                    continue
            blob = f"{fact.subject} {fact.predicate} {fact.value} {fact.key}".lower()
            hits = sum(1 for t in unique_tokens if t in blob)
            if hits > 0:
                exact = 1.0 if q_low and q_low in blob else 0.0
                coverage = hits / len(unique_tokens)
                curr_rank = 1 if fact.is_current else 0
                score = min(0.95, 0.45 + 0.50 * coverage) * max(0.5, fact.confidence)
                scored.append(((exact + coverage, curr_rank, score), fact))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:limit]]

    async def get_fact_lineage(self, tenant_id: str, key: str) -> list[SemanticFact]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM semantic_facts WHERE tenant_id = ? AND key = ? ORDER BY version ASC",
            (tenant_id, key),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_fact(dict(r)) for r in rows]

    async def get_superseded_chain(self, tenant_id: str, fact_id: str) -> list[SemanticFact]:
        db = await self._db()
        db.row_factory = aiosqlite.Row
        chain: list[SemanticFact] = []
        cur_id: str | None = fact_id
        seen: set[str] = set()
        while cur_id and cur_id not in seen:
            seen.add(cur_id)
            async with db.execute(
                "SELECT * FROM semantic_facts WHERE tenant_id = ? AND id = ? LIMIT 1",
                (tenant_id, cur_id),
            ) as cur:
                row = await cur.fetchone()
            if not row:
                break
            fact = self._row_to_fact(dict(row))
            chain.append(fact)
            cur_id = fact.supersedes_id
        return chain

    async def search_facts_batch(
        self,
        tenant_id: str,
        entity_names: list[str],
        limit_per_entity: int = 5,
    ) -> dict[str, list[SemanticFact]]:
        out: dict[str, list[SemanticFact]] = {}
        for ent in entity_names:
            hits = await self.search_facts(tenant_id, ent, limit=limit_per_entity)
            if hits:
                out[ent] = hits
        return out

    async def invalidate_fact(
        self,
        tenant_id: str,
        key: str,
        reason: str = "superseded",
    ) -> bool:
        db = await self._db()
        cur = await db.execute(
            "UPDATE semantic_facts SET is_current = 0, updated_at = ? WHERE tenant_id = ? AND key = ? AND is_current = 1",
            (datetime.now(UTC).isoformat(), tenant_id, key),
        )
        await db.commit()
        if self.invalidation_fence is not None:
            self.invalidation_fence.bump_invalidation(tenant_id, key, reason=reason)
        return (cur.rowcount or 0) > 0

    async def propagate_tombstones(
        self,
        tenant_id: str,
        forgotten_ids: list[str],
        action: str = "delete",
    ) -> int:
        """Propagate forgotten/invalidated episode tombstones to semantic facts."""
        forgotten_set = {str(fid) for fid in forgotten_ids if fid}
        if not forgotten_set:
            return 0
        db = await self._db()
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM semantic_facts WHERE tenant_id = ? AND is_current = 1",
            (tenant_id,),
        ) as cur:
            rows = await cur.fetchall()

        now_iso = datetime.now(UTC).isoformat()
        affected = 0
        for row in rows:
            orig_ev = [str(x) for x in json.loads(row["evidence_ids"] or "[]") if x]
            if not (set(orig_ev) & forgotten_set):
                continue
            remaining_ev = [x for x in orig_ev if x not in forgotten_set]
            orphan_ratio = (
                1.0
                if not remaining_ev
                else (len(orig_ev) - len(remaining_ev)) / max(1, len(orig_ev))
            )
            if not remaining_ev and action in ("delete", "incorrect"):
                await db.execute(
                    """
                    UPDATE semantic_facts
                    SET is_current = 0, valid_to = ?, evidence_ids = '[]', evidence_count = 0, updated_at = ?
                    WHERE id = ?
                    """,
                    (now_iso, now_iso, row["id"]),
                )
            else:
                cur_conf = float(row["confidence"] if row["confidence"] is not None else 0.8)
                new_conf = round(
                    cur_conf * (0.5 if not remaining_ev else (1.0 - 0.5 * orphan_ratio)),
                    4,
                )
                tags = [
                    str(t)
                    for t in json.loads(row["context_tags"] or "[]")
                    if not str(t).startswith("tombstone:ratio:") and str(t) != "tombstone:orphaned"
                ]
                tags.append("tombstone:orphaned")
                tags.append(f"tombstone:ratio:{orphan_ratio:.2f}")
                await db.execute(
                    """
                    UPDATE semantic_facts
                    SET evidence_ids = ?, evidence_count = ?, confidence = ?, context_tags = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        json.dumps(remaining_ev),
                        len(remaining_ev),
                        new_conf,
                        json.dumps(tags),
                        now_iso,
                        row["id"],
                    ),
                )
            affected += 1

        if affected:
            await db.commit()
        return affected
