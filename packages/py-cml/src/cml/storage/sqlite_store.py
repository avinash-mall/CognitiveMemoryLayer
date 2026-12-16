"""SQLite-based memory store for embedded lite mode."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

try:
    from cml_contracts.enums import (
        MemorySource,
        MemoryStatus,
        MemoryType,
    )
    from src.consolidation.epistemic_fidelity import normalize_write_provenance_metadata
    from src.core.schemas import (
        EntityMention,
        MemoryRecord,
        MemoryRecordCreate,
        Provenance,
        Relation,
    )
    from src.storage.base import MemoryStoreBase
except ImportError as e:
    raise ImportError(
        'Embedded lite mode requires the CML engine. From repo root: pip install -e ".[embedded]".'
    ) from e

import aiosqlite


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class SQLiteMemoryStore(MemoryStoreBase):
    """Memory store backed by SQLite with in-memory cosine similarity for vector search."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._dmn_drive_lock = asyncio.Lock()
        self._retired_hashes: OrderedDict[tuple[str, str], tuple[str, str]] = OrderedDict()

    def _record_retired_hash(
        self, tenant_id: str, content_hash: str | None, retired_id: str, status: str
    ) -> None:
        if not tenant_id or not content_hash:
            return
        k = (tenant_id, content_hash)
        self._retired_hashes.pop(k, None)
        self._retired_hashes[k] = (retired_id, status)
        if len(self._retired_hashes) > 4096:
            self._retired_hashes.popitem(last=False)

    async def initialize(self) -> None:
        """Create tables and indexes."""
        self._db = await aiosqlite.connect(self.db_path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA busy_timeout=5000")
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                text TEXT NOT NULL,
                key TEXT,
                namespace TEXT,
                embedding TEXT,
                entities TEXT,
                relations TEXT,
                metadata TEXT,
                context_tags TEXT,
                confidence REAL DEFAULT 0.5,
                importance REAL DEFAULT 0.5,
                access_count INTEGER DEFAULT 0,
                decay_rate REAL DEFAULT 0.01,
                timestamp TEXT,
                written_at TEXT,
                valid_from TEXT,
                valid_to TEXT,
                content_hash TEXT,
                version INTEGER DEFAULT 1,
                supersedes_id TEXT,
                provenance TEXT,
                source_session_id TEXT,
                agent_id TEXT,
                last_accessed_at TEXT,
                labile INTEGER DEFAULT 0
            )
            """)
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_tenant ON memories(tenant_id)"
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_tenant_status ON memories(tenant_id, status)"
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_tenant_hash ON memories(tenant_id, content_hash, status)"
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_tenant_key ON memories(tenant_id, key, status)"
        )
        # Dentate Gyrus SQLite FTS5 sparse lexical index + sync triggers
        self._fts5_enabled = False
        try:
            await self._db.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id UNINDEXED,
                    tenant_id UNINDEXED,
                    text
                )
                """
            )
            await self._db.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_memories_fts_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(id, tenant_id, text) VALUES (new.id, new.tenant_id, new.text);
                END
                """
            )
            await self._db.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_memories_fts_ad AFTER DELETE ON memories BEGIN
                    DELETE FROM memories_fts WHERE id = old.id;
                END
                """
            )
            await self._db.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_memories_fts_au AFTER UPDATE ON memories BEGIN
                    DELETE FROM memories_fts WHERE id = old.id;
                    INSERT INTO memories_fts(id, tenant_id, text) VALUES (new.id, new.tenant_id, new.text);
                END
                """
            )
            self._fts5_enabled = True
        except Exception:
            self._fts5_enabled = False

        # CML v3.0 Neocortical, Hypergraph, DMN Self-Profile & Procedural tables
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_facts (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                category TEXT NOT NULL,
                key TEXT NOT NULL,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                value_json TEXT NOT NULL,
                value_type TEXT NOT NULL,
                context_tags TEXT,
                confidence REAL DEFAULT 0.8,
                evidence_count INTEGER DEFAULT 1,
                evidence_ids TEXT,
                valid_from TEXT,
                valid_to TEXT,
                is_current INTEGER DEFAULT 1,
                created_at TEXT,
                updated_at TEXT,
                version INTEGER DEFAULT 1,
                supersedes_id TEXT
            )
            """
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_sf_tenant_key ON semantic_facts(tenant_id, key, is_current)"
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS graph_nodes (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                scope_id TEXT NOT NULL,
                entity TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                properties TEXT,
                updated_at TEXT
            )
            """
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS graph_edges (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                scope_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                properties TEXT,
                updated_at TEXT
            )
            """
        )
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_ge_tenant ON graph_edges(tenant_id)")
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS hyperedge_engrams (
                engram_key TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                id TEXT NOT NULL,
                actors TEXT NOT NULL,
                entities TEXT NOT NULL,
                event_summary TEXT NOT NULL,
                temporal_anchor TEXT,
                location TEXT,
                causal_state TEXT,
                prospective_cues TEXT NOT NULL,
                sensory_descriptors TEXT NOT NULL,
                episode_ids TEXT NOT NULL,
                confidence REAL DEFAULT 0.85,
                synaptic_weight REAL DEFAULT 1.0,
                updated_at TEXT,
                PRIMARY KEY (tenant_id, engram_key)
            )
            """
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_self_profiles (
                tenant_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                evidence_count INTEGER DEFAULT 1,
                updated_at TEXT,
                PRIMARY KEY (tenant_id, subject)
            )
            """
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS procedural_skills (
                tenant_id TEXT NOT NULL,
                skill_key TEXT NOT NULL,
                trigger_pattern TEXT NOT NULL,
                steps TEXT NOT NULL,
                pitfalls TEXT NOT NULL,
                success_count INTEGER DEFAULT 1,
                failure_count INTEGER DEFAULT 0,
                synaptic_weight REAL DEFAULT 1.0,
                embedding_json TEXT,
                updated_at TEXT,
                PRIMARY KEY (tenant_id, skill_key)
            )
            """
        )
        # DMN Idle Mind-Wandering, Prospective Triggers, Outreach Queue & Worker Leases
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_state (
                tenant_id TEXT PRIMARY KEY,
                write_seq INTEGER NOT NULL DEFAULT 0,
                last_explored_seq INTEGER NOT NULL DEFAULT 0,
                last_cycle_at TEXT,
                tokens_used_hour INTEGER NOT NULL DEFAULT 0,
                hour_window_started_at TEXT,
                cycles_completed INTEGER NOT NULL DEFAULT 0,
                preemptions_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_sampled_pairs (
                tenant_id TEXT NOT NULL,
                pair_hash TEXT NOT NULL,
                verdict TEXT NOT NULL DEFAULT 'none',
                created_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, pair_hash)
            )
            """
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS ix_dmn_sampled_pairs_tenant_created ON dmn_sampled_pairs(tenant_id, created_at)"
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_prospective_triggers (
                memory_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                namespace TEXT,
                condition_cue TEXT NOT NULL,
                insight_summary TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'armed',
                fire_count INTEGER NOT NULL DEFAULT 0,
                max_fires INTEGER NOT NULL DEFAULT 1,
                cooldown_until TEXT,
                expires_at TEXT,
                evidence_ids TEXT NOT NULL DEFAULT '[]',
                last_fired_at TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS ix_dmn_prospective_triggers_tenant ON dmn_prospective_triggers(tenant_id)"
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS ix_dmn_prospective_tenant_state ON dmn_prospective_triggers(tenant_id, state)"
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_outreach_queue (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                namespace TEXT,
                dedup_key TEXT NOT NULL,
                trigger_memory_id TEXT,
                insight_type TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                urgency TEXT NOT NULL DEFAULT 'high',
                confidence REAL NOT NULL DEFAULT 0.8,
                status TEXT NOT NULL DEFAULT 'pending',
                evidence_ids TEXT NOT NULL DEFAULT '[]',
                feedback_note TEXT,
                snooze_until TEXT,
                webhook_delivered_at TEXT,
                created_at TEXT NOT NULL,
                acked_at TEXT,
                UNIQUE(tenant_id, dedup_key)
            )
            """
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS ix_dmn_outreach_queue_tenant ON dmn_outreach_queue(tenant_id)"
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS ix_dmn_outreach_tenant_status ON dmn_outreach_queue(tenant_id, status)"
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_worker_leases (
                lease_key TEXT PRIMARY KEY,
                worker_id TEXT NOT NULL,
                lease_epoch INTEGER NOT NULL DEFAULT 1,
                acquired_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
            """
        )
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS dmn_drives (
                tenant_id TEXT PRIMARY KEY,
                epistemic_uncertainty REAL NOT NULL DEFAULT 0.0,
                unconsolidated_load REAL NOT NULL DEFAULT 0.0,
                goal_urgency REAL NOT NULL DEFAULT 0.0,
                social_inhibition REAL NOT NULL DEFAULT 0.0,
                last_consolidated_seq INTEGER NOT NULL DEFAULT 0,
                open_goal_count INTEGER NOT NULL DEFAULT 0,
                open_goals_anchor_at TEXT,
                addressed_conflict_ids TEXT NOT NULL DEFAULT '[]',
                prepared_goal_watermarks TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'))
            )
            """
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS ix_dmn_drives_updated_at ON dmn_drives(updated_at)"
        )
        await self._db.commit()

    async def close(self) -> None:
        async with self._lock:
            if self._db:
                await self._db.close()
                self._db = None

    def _hash_content(
        self,
        text: str,
        tenant_id: str,
        *,
        namespace: str | None = None,
        write_intent: str | None = None,
        actor: str | None = None,
        logical_id: str | None = None,
        attempt_id: str | None = None,
    ) -> str:
        normalized_text = text.lower().strip()
        ns = str(namespace or "").strip()
        intent = str(write_intent or "").strip().lower()
        lid = str(logical_id or "").strip()
        aid = str(attempt_id or "").strip()
        if not intent and not ns and not lid and not aid:
            content = f"{tenant_id}:{normalized_text}"
        else:
            act = str(actor or "").strip()
            if lid or aid:
                content = f"{tenant_id}|{ns}|{intent}|{act}|{lid}|{aid}:{normalized_text}"
            else:
                content = f"{tenant_id}|{ns}|{intent}|{act}:{normalized_text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def _dt_iso(self, dt: datetime | None) -> str | None:
        if dt is None:
            return None
        return dt.isoformat()

    def _parse_dt(self, s: str | None) -> datetime | None:
        if not s:
            return None
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None

    def _apply_filters(
        self,
        query: str,
        params: list[Any],
        filters: dict[str, Any] | None,
    ) -> tuple[str, list[Any]]:
        if not filters:
            return query, params

        def _append_equality(field: str, value: Any) -> None:
            nonlocal query
            if isinstance(value, (list, tuple, set, frozenset)):
                values = [item for item in value if item is not None]
                if not values:
                    return
                placeholders = ", ".join("?" for _ in values)
                query += f" AND {field} IN ({placeholders})"
                params.extend(values)
                return
            query += f" AND {field} = ?"
            params.append(value)

        for field in ("status", "type", "source_session_id", "namespace", "key"):
            value = filters.get(field)
            if value:
                _append_equality(field, value)

        min_conf = filters.get("min_confidence")
        if min_conf is not None:
            query += " AND confidence >= ?"
            params.append(float(min_conf))

        since = filters.get("since")
        time_col = (
            "COALESCE(valid_from, timestamp)"
            if filters.get("time_basis") == "event"
            else "timestamp"
        )
        if since:
            query += f" AND {time_col} >= ?"
            params.append(self._dt_iso(since) if isinstance(since, datetime) else since)

        until = filters.get("until")
        if until:
            query += f" AND {time_col} <= ?"
            params.append(self._dt_iso(until) if isinstance(until, datetime) else until)

        if filters.get("exclude_expired"):
            query += " AND (valid_to IS NULL OR valid_to >= ?)"
            params.append(datetime.now(UTC).isoformat())

        if filters.get("unconsolidated"):
            query += (
                " AND ("
                "metadata IS NULL OR metadata = '' OR NOT json_valid(metadata) OR ("
                "json_extract(metadata, '$.consolidated') IS NOT 1 "
                "AND json_extract(metadata, '$.consolidated') IS NOT 'true' "
                "AND json_extract(metadata, '$.window_consolidated') IS NOT 1 "
                "AND json_extract(metadata, '$.window_consolidated') IS NOT 'true'"
                "))"
            )

        if filters.get("pointer_only"):
            query += (
                " AND json_valid(metadata) AND ("
                "(json_extract(metadata, '$.proustian_cue_pointer') IS NOT NULL "
                "AND json_extract(metadata, '$.proustian_cue_pointer') != 0 "
                "AND json_extract(metadata, '$.proustian_cue_pointer') != '') "
                "OR (json_extract(metadata, '$.is_prospective_index') IS NOT NULL "
                "AND json_extract(metadata, '$.is_prospective_index') != 0 "
                "AND json_extract(metadata, '$.is_prospective_index') != '') "
                "OR (json_extract(metadata, '$.prospective_implication') IS NOT NULL "
                "AND json_extract(metadata, '$.prospective_implication') != 0 "
                "AND json_extract(metadata, '$.prospective_implication') != '') "
                "OR json_extract(metadata, '$.conway_tier') = 'chapter_gist'"
                ")"
            )

        return query, params

    async def upsert(self, record: MemoryRecordCreate) -> MemoryRecord:
        meta_dict = normalize_write_provenance_metadata(dict(record.metadata or {}))
        write_intent = (
            str(meta_dict.get("write_intent") or meta_dict.get("intent") or "").strip().lower()
        )
        ns = str(record.namespace or "").strip()
        actor = str(record.agent_id or meta_dict.get("actor") or "").strip()
        logical_id = str(meta_dict.get("logical_id") or "").strip()
        attempt_id = str(meta_dict.get("attempt_id") or "").strip()
        base_hash = self._hash_content(record.text, record.tenant_id)
        content_hash = (
            base_hash
            if (not write_intent and not ns and not logical_id and not attempt_id)
            else self._hash_content(
                record.text,
                record.tenant_id,
                namespace=ns,
                write_intent=write_intent,
                actor=actor,
                logical_id=logical_id,
                attempt_id=attempt_id,
            )
        )
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now = datetime.now(UTC)
        ts = record.timestamp or now
        raw_decay = getattr(record, "decay_rate", None)
        decay_val = (
            float(raw_decay)
            if raw_decay is not None
            else (0.0 if record.type == MemoryType.CONSTRAINT else 0.01)
        )
        valid_from_iso = self._dt_iso(getattr(record, "valid_from", None))
        valid_to_iso = self._dt_iso(getattr(record, "valid_to", None))
        sup_id_raw = getattr(record, "supersedes_id", None)
        sup_id_str = str(sup_id_raw) if sup_id_raw else None

        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            row = None
            if record.key:
                async with self._db.execute(
                    """
                    SELECT id, status, version FROM memories
                    WHERE tenant_id = ? AND (key = ? OR content_hash = ?)
                    ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, written_at DESC
                    LIMIT 1
                    """,
                    (record.tenant_id, record.key, content_hash),
                ) as cur_k:
                    row = await cur_k.fetchone()
            else:
                async with self._db.execute(
                    """
                    SELECT id, status, version FROM memories
                    WHERE tenant_id = ? AND content_hash = ?
                    ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, written_at DESC
                    LIMIT 1
                    """,
                    (record.tenant_id, content_hash),
                ) as cursor:
                    row = await cursor.fetchone()

            version_conflict = False
            conflict_existing_id = ""
            conflict_cur_ver = 1
            conflict_exp_ver: int | None = None
            if (
                row is not None
                and str(row[1]) == MemoryStatus.ACTIVE.value
                and meta_dict.get("expected_version") is not None
            ):
                try:
                    conflict_exp_ver = int(meta_dict["expected_version"])
                except (TypeError, ValueError):
                    conflict_exp_ver = None
                conflict_cur_ver = int(row[2] or 1)
                if conflict_exp_ver is not None and conflict_exp_ver != conflict_cur_ver:
                    version_conflict = True
                    conflict_existing_id = str(row[0])

            if (
                row is not None
                and str(row[1]) == MemoryStatus.ACTIVE.value
                and not version_conflict
            ):
                existing_id = UUID(row[0])
                await self._db.execute(
                    """
                    UPDATE memories SET
                        type = ?, status = ?, text = ?, key = ?, namespace = ?,
                        embedding = ?, entities = ?, relations = ?, metadata = ?,
                        context_tags = ?, confidence = ?, importance = ?, decay_rate = ?,
                        timestamp = ?, written_at = ?, valid_from = ?, valid_to = ?,
                        supersedes_id = COALESCE(?, supersedes_id), content_hash = ?,
                        version = version + 1, provenance = ?, source_session_id = ?, agent_id = ?
                    WHERE id = ?
                    """,
                    (
                        record.type.value,
                        MemoryStatus.ACTIVE.value,
                        record.text,
                        record.key,
                        record.namespace,
                        json.dumps(record.embedding) if record.embedding else None,
                        json.dumps([e.model_dump() for e in record.entities]),
                        json.dumps([r.model_dump() for r in record.relations]),
                        json.dumps(meta_dict),
                        json.dumps(record.context_tags or []),
                        record.confidence,
                        record.importance,
                        decay_val,
                        ts.isoformat(),
                        now.isoformat(),
                        valid_from_iso,
                        valid_to_iso,
                        sup_id_str,
                        content_hash,
                        record.provenance.model_dump_json(),
                        record.source_session_id,
                        record.agent_id,
                        str(existing_id),
                    ),
                )
                await self._db.commit()
                target_id = existing_id
            else:
                retired_match: tuple[str, str] | None = None
                if not version_conflict:
                    if row is not None and str(row[1]) != MemoryStatus.ACTIVE.value:
                        retired_match = (str(row[0]), str(row[1]))
                    elif row is None:
                        retired_match = self._retired_hashes.get(
                            (record.tenant_id, content_hash)
                        ) or self._retired_hashes.get((record.tenant_id, base_hash))
                    if (
                        retired_match is not None
                        and not write_intent
                        and not meta_dict.get("allow_resurrect")
                    ):
                        meta_dict["epistemic_state"] = "quarantined"
                        meta_dict["resurrection_detected"] = True
                        meta_dict["swap_clause"] = {
                            "intent_tag": "none",
                            "transition": "resurrection_quarantined",
                            "prior_retired_id": retired_match[0],
                            "prior_retired_status": retired_match[1],
                            "actor": actor,
                            "timestamp": now.isoformat(),
                        }

                record_id = uuid4()
                insert_key = record.key
                insert_hash = content_hash
                if version_conflict:
                    insert_key = (
                        f"{record.key}:version_conflict:{uuid4().hex[:8]}" if record.key else None
                    )
                    insert_hash = self._hash_content(
                        f"{record.text}|vc|{uuid4().hex}", record.tenant_id
                    )
                    meta_dict["version_conflict"] = True
                    meta_dict["epistemic_state"] = "quarantined"
                    meta_dict["actual_version"] = conflict_cur_ver
                    meta_dict["expected_version"] = conflict_exp_ver
                    meta_dict["conflict_target_key"] = record.key or ""
                    try:
                        from src.retrieval.reality_monitor import record_contradiction

                        record_contradiction(
                            record.tenant_id,
                            record.key or record.text[:80],
                            "stale_version_write_rejected",
                            f"expected_version={conflict_exp_ver} != actual_version={conflict_cur_ver}",
                            memory_ids=[conflict_existing_id],
                        )
                    except Exception:
                        pass
                elif write_intent in {"repair", "retry", "reverify", "backfill"}:
                    norm_text = record.text.lower().strip()
                    async with self._db.execute(
                        """
                        SELECT id FROM memories
                        WHERE tenant_id = ? AND status = ?
                          AND (content_hash = ? OR lower(trim(text)) = ?)
                        ORDER BY written_at DESC, timestamp DESC
                        LIMIT 1
                        """,
                        (record.tenant_id, MemoryStatus.ACTIVE.value, base_hash, norm_text),
                    ) as prior_cur:
                        prior_row = await prior_cur.fetchone()
                    if prior_row is not None and str(prior_row[0]) != str(record_id):
                        prior_id = str(prior_row[0])
                        meta_dict["prior_episode_id"] = prior_id
                        meta_dict["write_intent"] = write_intent
                        if write_intent == "repair" and not sup_id_str:
                            sup_id_str = prior_id
                elif write_intent in {"revert", "deliberate_revert", "restore"}:
                    norm_text = record.text.lower().strip()
                    async with self._db.execute(
                        """
                        SELECT id, status FROM memories
                        WHERE tenant_id = ?
                          AND (content_hash = ? OR lower(trim(text)) = ?)
                        ORDER BY CASE WHEN status != ? THEN 0 ELSE 1 END, written_at DESC, timestamp DESC
                        LIMIT 1
                        """,
                        (record.tenant_id, base_hash, norm_text, MemoryStatus.ACTIVE.value),
                    ) as prior_rev_cur:
                        prior_rev_row = await prior_rev_cur.fetchone()
                    mem_retired = self._retired_hashes.get((record.tenant_id, base_hash))
                    if prior_rev_row is not None:
                        prior_rev_id = str(prior_rev_row[0])
                        prior_rev_status = str(prior_rev_row[1])
                    elif mem_retired is not None:
                        prior_rev_id, prior_rev_status = mem_retired
                    else:
                        prior_rev_id, prior_rev_status = "", ""
                    self._retired_hashes.pop((record.tenant_id, base_hash), None)
                    self._retired_hashes.pop((record.tenant_id, content_hash), None)
                    meta_dict["write_intent"] = write_intent
                    if prior_rev_id and prior_rev_id != str(record_id):
                        meta_dict["prior_episode_id"] = prior_rev_id
                    if meta_dict.get("epistemic_state") == "quarantined":
                        meta_dict.pop("epistemic_state", None)
                    meta_dict["swap_clause"] = {
                        "intent_tag": write_intent,
                        "transition": "deliberate_revert",
                        "prior_retired_id": prior_rev_id,
                        "prior_retired_status": prior_rev_status,
                        "actor": actor,
                        "reason": str(
                            meta_dict.get("swap_reason") or meta_dict.get("reason") or ""
                        ),
                        "timestamp": now.isoformat(),
                    }
                await self._db.execute(
                    """
                    INSERT INTO memories (
                        id, tenant_id, type, status, text, key, namespace, embedding,
                        entities, relations, metadata, context_tags, confidence, importance,
                        access_count, decay_rate, timestamp, written_at, valid_from, valid_to,
                        content_hash, version, supersedes_id, provenance,
                        source_session_id, agent_id, labile
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 0)
                    """,
                    (
                        str(record_id),
                        record.tenant_id,
                        record.type.value,
                        MemoryStatus.ACTIVE.value,
                        record.text,
                        insert_key,
                        record.namespace,
                        json.dumps(record.embedding) if record.embedding else None,
                        json.dumps([e.model_dump() for e in record.entities]),
                        json.dumps([r.model_dump() for r in record.relations]),
                        json.dumps(meta_dict),
                        json.dumps(record.context_tags or []),
                        record.confidence,
                        record.importance,
                        decay_val,
                        ts.isoformat(),
                        now.isoformat(),
                        valid_from_iso,
                        valid_to_iso,
                        insert_hash,
                        sup_id_str,
                        record.provenance.model_dump_json(),
                        record.source_session_id,
                        record.agent_id,
                    ),
                )
                await self._db.commit()
                target_id = record_id

            sup_key = str(meta_dict.get("supersession_key") or "").strip()
            caveat_state = str(meta_dict.get("caveat_state") or "").strip().lower()
            ep_state_low = str(meta_dict.get("epistemic_state") or "").strip().lower()
            link_committed = False
            if (
                not version_conflict
                and sup_id_str
                and str(sup_id_str) != str(target_id)
                and ep_state_low not in {"pending", "unverified", "quarantined"}
            ):
                async with self._db.execute(
                    "SELECT metadata FROM memories WHERE tenant_id = ? AND id = ?",
                    (record.tenant_id, str(sup_id_str)),
                ) as cur_parent:
                    parent_row = await cur_parent.fetchone()
                if parent_row is not None:
                    try:
                        p_meta = json.loads(parent_row[0]) if parent_row[0] else {}
                    except Exception:
                        p_meta = {}
                    if not isinstance(p_meta, dict):
                        p_meta = {}
                    p_meta["superseded_by_id"] = str(target_id)
                    p_meta["superseded_at"] = now.isoformat()
                    await self._db.execute(
                        "UPDATE memories SET metadata = ? WHERE id = ?",
                        (json.dumps(p_meta), str(sup_id_str)),
                    )
                    link_committed = True
            if (
                not version_conflict
                and sup_key
                and caveat_state in {"resolved", "succeeded", "confirmed", "cleared"}
            ):
                async with self._db.execute(
                    """
                    SELECT id, metadata FROM memories
                    WHERE tenant_id = ? AND status = ? AND id != ? AND metadata LIKE ?
                    """,
                    (
                        record.tenant_id,
                        MemoryStatus.ACTIVE.value,
                        str(target_id),
                        f"%{sup_key}%",
                    ),
                ) as cur_sup:
                    sup_rows = await cur_sup.fetchall()
                for old_id, raw_old_meta in sup_rows:
                    try:
                        old_meta = json.loads(raw_old_meta) if raw_old_meta else {}
                    except Exception:
                        old_meta = {}
                    if not isinstance(old_meta, dict):
                        continue
                    if old_meta.get("supersession_key") != sup_key:
                        continue
                    old_state = str(old_meta.get("caveat_state") or "").strip().lower()
                    if old_state in {"failed", "open", "caveat", "pending", "unresolved", ""}:
                        old_meta["caveat_superseded_by"] = str(target_id)
                        old_meta["caveat_superseded_at"] = now.isoformat()
                        old_meta["tombstone_hidden"] = True
                        await self._db.execute(
                            "UPDATE memories SET status = ?, metadata = ? WHERE id = ?",
                            (MemoryStatus.ARCHIVED.value, json.dumps(old_meta), str(old_id)),
                        )
                        link_committed = True
            if link_committed:
                await self._db.commit()
        out = await self.get_by_id(target_id)
        if out is None:
            raise RuntimeError("upsert failed to return record")
        return out

    async def get_by_id(self, record_id: UUID) -> MemoryRecord | None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        async with self._db.execute(
            "SELECT * FROM memories WHERE id = ?", (str(record_id),)
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_record(dict(row))

    async def get_by_ids_batch(
        self,
        record_ids: list[UUID],
        lightweight: bool = False,
    ) -> list[MemoryRecord]:
        """Get multiple records by IDs in batched SQLite queries."""
        if not record_ids:
            return []
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        cols = (
            "id, tenant_id, type, status, text, key, namespace, NULL AS embedding, "
            "entities, relations, metadata, context_tags, confidence, importance, "
            "access_count, decay_rate, timestamp, written_at, valid_from, valid_to, "
            "content_hash, version, supersedes_id, provenance, source_session_id, "
            "agent_id, last_accessed_at, labile"
            if lightweight
            else "*"
        )
        out: list[MemoryRecord] = []
        str_ids = [str(rid) for rid in record_ids]
        for i in range(0, len(str_ids), 500):
            chunk = str_ids[i : i + 500]
            placeholders = ", ".join("?" for _ in chunk)
            async with self._db.execute(
                f"SELECT {cols} FROM memories WHERE id IN ({placeholders})",
                chunk,
            ) as cursor:
                rows = await cursor.fetchall()
            out.extend(self._row_to_record(dict(r)) for r in rows)
        return out

    async def get_by_key(
        self,
        tenant_id: str,
        key: str,
        context_filter: list[str] | None = None,
    ) -> MemoryRecord | None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        async with self._db.execute(
            "SELECT * FROM memories WHERE tenant_id = ? AND key = ? AND status = ?",
            (tenant_id, key, MemoryStatus.ACTIVE.value),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_record(dict(row))

    async def delete(self, record_id: UUID, hard: bool = False) -> bool:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        if hard:
            async with self._db.execute(
                "SELECT tenant_id, content_hash, text FROM memories WHERE id = ?",
                (str(record_id),),
            ) as pre_cur:
                pre_row = await pre_cur.fetchone()
            cursor = await self._db.execute("DELETE FROM memories WHERE id = ?", (str(record_id),))
            if pre_row is not None and cursor.rowcount and cursor.rowcount > 0:
                t_id, c_hash, r_txt = (
                    str(pre_row[0] or ""),
                    str(pre_row[1] or ""),
                    str(pre_row[2] or ""),
                )
                self._record_retired_hash(t_id, c_hash, str(record_id), MemoryStatus.DELETED.value)
                if r_txt:
                    self._record_retired_hash(
                        t_id,
                        self._hash_content(r_txt, t_id),
                        str(record_id),
                        MemoryStatus.DELETED.value,
                    )
        else:
            cursor = await self._db.execute(
                "UPDATE memories SET status = ? WHERE id = ?",
                (MemoryStatus.DELETED.value, str(record_id)),
            )
        await self._db.commit()
        return bool(cursor.rowcount and cursor.rowcount > 0)

    async def update(
        self,
        record_id: UUID,
        patch: dict[str, Any],
        increment_version: bool = True,
    ) -> MemoryRecord | None:
        rec = await self.get_by_id(record_id)
        if rec is None:
            return None
        if self._db is None:
            return None
        allow = {
            "access_count",
            "last_accessed_at",
            "confidence",
            "importance",
            "decay_rate",
            "status",
            "metadata",
            "text",
            "key",
            "namespace",
            "embedding",
            "valid_from",
            "valid_to",
            "supersedes_id",
            "labile",
            "entities",
            "relations",
            "context_tags",
            "source_session_id",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in patch.items():
            key = "metadata" if k == "meta" else k
            if key not in allow:
                continue
            if key == "embedding":
                updates.append("embedding = ?")
                params.append(json.dumps(v) if v else None)
            elif key in ("entities", "relations", "context_tags", "metadata"):
                updates.append(f"{key} = ?")
                params.append(json.dumps(v) if v else "[]" if key != "metadata" else "{}")
            elif key in ("last_accessed_at", "valid_from", "valid_to") and isinstance(v, datetime):
                updates.append(f"{key} = ?")
                params.append(v.isoformat())
            elif key == "supersedes_id":
                updates.append("supersedes_id = ?")
                params.append(str(v) if v else None)
            elif key == "labile":
                updates.append("labile = ?")
                params.append(1 if v else 0)
            else:
                updates.append(f"{key} = ?")
                params.append(v)
        if not updates:
            return rec
        if increment_version:
            updates.append("version = version + 1")
        params.append(str(record_id))
        async with self._lock:
            await self._db.execute(f"UPDATE memories SET {', '.join(updates)} WHERE id = ?", params)
            await self._db.commit()
        return await self.get_by_id(record_id)

    async def deactivate_constraints_by_key(
        self,
        tenant_id: str,
        fact_key: str,
        superseded_by_key: str | None = None,
    ) -> int:
        """Archive active episodic CONSTRAINT records matching *fact_key* (Postgres parity)."""
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_iso = datetime.now(UTC).isoformat()
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            async with self._db.execute(
                "SELECT id, metadata FROM memories WHERE tenant_id = ? AND key = ? AND type = ? AND status = ?",
                (tenant_id, fact_key, MemoryType.CONSTRAINT.value, MemoryStatus.ACTIVE.value),
            ) as cur:
                rows = await cur.fetchall()
            if not rows:
                return 0
            for r in rows:
                meta = json.loads(r["metadata"] or "{}") if isinstance(r["metadata"], str) else {}
                lineage = list(meta.get("supersession_lineage") or [])
                lineage.append(
                    {
                        "superseded_at": now_iso,
                        "superseded_by_key": superseded_by_key or fact_key,
                    }
                )
                meta["supersession_lineage"] = lineage
                meta["superseded"] = True
                await self._db.execute(
                    "UPDATE memories SET status = ?, valid_to = COALESCE(valid_to, ?), metadata = ?, version = version + 1 WHERE id = ?",
                    (MemoryStatus.ARCHIVED.value, now_iso, json.dumps(meta), r["id"]),
                )
            await self._db.commit()
            return sum(1 for _ in rows)

    async def vector_search(
        self,
        tenant_id: str,
        embedding: list[float],
        top_k: int = 10,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        min_similarity: float = -1.0,
    ) -> list[MemoryRecord]:
        eff_filters = dict(filters or {})
        if "status" not in eff_filters:
            eff_filters["status"] = [MemoryStatus.ACTIVE.value, MemoryStatus.SILENT.value]
        if "exclude_expired" not in eff_filters:
            eff_filters["exclude_expired"] = True
        rows = await self.scan(
            tenant_id=tenant_id,
            filters=eff_filters,
            limit=25000,
            offset=0,
        )
        scored: list[tuple[float, MemoryRecord]] = []
        reactivated_ids: list[UUID] = []
        for rec in rows:
            if not rec.embedding:
                continue
            if context_filter and not (set(rec.context_tags or []) & set(context_filter)):
                continue
            sim = _cosine_similarity(embedding, rec.embedding)
            if rec.status == MemoryStatus.SILENT:
                if sim < 0.82:
                    continue
                rec.status = MemoryStatus.ACTIVE
                reactivated_ids.append(rec.id)
            if sim >= min_similarity:
                rec.metadata["_similarity"] = sim
                scored.append((sim, rec))
        for rid in reactivated_ids:
            await self.update(rid, {"status": MemoryStatus.ACTIVE.value}, increment_version=False)
        scored.sort(key=lambda x: -x[0])
        return [rec for _, rec in scored[:top_k]]

    async def sparse_lexical_search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 15,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[MemoryRecord, float]]:
        """Dentate Gyrus sparse lexical search via SQLite FTS5 BM25 (with base fallback)."""
        import re

        if self._db is None:
            await self.initialize()
        assert self._db is not None
        if not getattr(self, "_fts5_enabled", False):
            return await super().sparse_lexical_search(
                tenant_id, query, top_k=top_k, context_filter=context_filter, filters=filters
            )
        stopwords = {
            "the",
            "and",
            "for",
            "that",
            "this",
            "with",
            "what",
            "when",
            "where",
            "who",
            "which",
            "how",
            "did",
            "does",
            "was",
            "were",
            "are",
            "have",
            "has",
            "had",
            "from",
            "about",
            "into",
            "would",
            "could",
            "should",
        }
        tokens = [
            t for t in re.findall(r"[a-zA-Z0-9]{2,}", (query or "").lower()) if t not in stopwords
        ]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in list(dict.fromkeys(tokens))[:16])
        try:
            self._db.row_factory = aiosqlite.Row
            status_val = (filters or {}).get("status", MemoryStatus.ACTIVE.value)
            sql = """
                SELECT m.*, (-bm25(memories_fts)) AS bm25_score
                FROM memories_fts
                JOIN memories m ON m.id = memories_fts.id
                WHERE memories_fts MATCH ? AND m.tenant_id = ? AND m.status = ?
                ORDER BY bm25(memories_fts) ASC
                LIMIT ?
            """
            async with self._db.execute(sql, (fts_query, tenant_id, status_val, top_k * 2)) as cur:
                rows = await cur.fetchall()
            if not rows:
                return []
            max_bm25 = max(max(0.01, float(r["bm25_score"] or 0.0)) for r in rows)
            out: list[tuple[MemoryRecord, float]] = []
            for r in rows:
                rec = self._row_to_record(dict(r))
                if context_filter and not (set(rec.context_tags or []) & set(context_filter)):
                    continue
                norm = min(0.94, 0.48 + 0.46 * (max(0.0, float(r["bm25_score"] or 0.0)) / max_bm25))
                rec.metadata["_lexical_score"] = norm
                out.append((rec, norm))
                if len(out) >= top_k:
                    break
            return out
        except Exception:
            return await super().sparse_lexical_search(
                tenant_id, query, top_k=top_k, context_filter=context_filter, filters=filters
            )

    async def scan(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
        order_by: str | None = None,
        limit: int = 100,
        offset: int = 0,
        lightweight: bool = False,
    ) -> list[MemoryRecord]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        cols = (
            "id, tenant_id, type, status, text, key, namespace, NULL AS embedding, "
            "entities, relations, metadata, context_tags, confidence, importance, "
            "access_count, decay_rate, timestamp, written_at, valid_from, valid_to, "
            "content_hash, version, supersedes_id, provenance, source_session_id, "
            "agent_id, last_accessed_at, labile"
            if lightweight
            else "*"
        )
        q = f"SELECT {cols} FROM memories WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        q, params = self._apply_filters(q, params, filters)
        order_clause = "timestamp DESC"
        if order_by:
            ob = order_by.strip().lower()
            if ob in ("timestamp", "+timestamp", "timestamp asc", "asc"):
                order_clause = "timestamp ASC"
            elif ob in ("-importance", "importance desc"):
                order_clause = "importance DESC, timestamp DESC"
            elif ob in ("importance", "+importance"):
                order_clause = "importance ASC"
        q += f" ORDER BY {order_clause} LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        async with self._db.execute(q, params) as cursor:
            rows = await cursor.fetchall()
        records = [self._row_to_record(dict(r)) for r in rows]
        if filters:
            ctx_tags = filters.get("context_tags")
            if ctx_tags:
                wanted = set(ctx_tags) if isinstance(ctx_tags, (list, set, tuple)) else {ctx_tags}
                records = [r for r in records if set(r.context_tags or []) & wanted]
            if filters.get("unconsolidated"):
                records = [
                    r
                    for r in records
                    if not (r.metadata or {}).get("consolidated")
                    and not (r.metadata or {}).get("window_consolidated")
                ]
            if filters.get("pointer_only"):
                records = [
                    r
                    for r in records
                    if (r.metadata or {}).get("proustian_cue_pointer")
                    or (r.metadata or {}).get("is_prospective_index")
                    or (r.metadata or {}).get("prospective_implication")
                    or (r.metadata or {}).get("conway_tier") == "chapter_gist"
                ]
        return records

    async def scan_texts_for_gate(
        self,
        tenant_id: str,
        limit: int = 50,
    ) -> list[str]:
        """Fetch only text column for write-gate novelty check, excluding synthetic pointers."""
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        sql = """
            SELECT text FROM memories
            WHERE tenant_id = ? AND status = ?
              AND (
                  key IS NULL OR (
                      key NOT LIKE 'prospective:%'
                      AND key NOT LIKE 'proustian:%'
                      AND key NOT LIKE 'chapter:%'
                      AND key NOT LIKE 'prospective_dmn:%'
                  )
              )
            ORDER BY timestamp DESC
            LIMIT ?
        """
        async with self._db.execute(sql, (tenant_id, MemoryStatus.ACTIVE.value, limit)) as cur:
            rows = await cur.fetchall()
        return [str(r[0]) for r in rows]

    async def count(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
    ) -> int:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        q = "SELECT COUNT(*) FROM memories WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        q, params = self._apply_filters(q, params, filters)
        async with self._db.execute(q, params) as cursor:
            row = await cursor.fetchone()
        return row[0] if row else 0

    async def delete_by_filter(
        self,
        tenant_id: str,
        filters: dict[str, Any],
    ) -> int:
        """Delete records matching filters. Returns count of deleted records."""
        if not filters:
            raise ValueError("delete_by_filter requires at least one filter criterion")
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        q = "DELETE FROM memories WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        q, params = self._apply_filters(q, params, filters)
        async with self._lock:
            cursor = await self._db.execute(q, params)
            await self._db.commit()
        return cursor.rowcount if cursor.rowcount is not None else 0

    async def count_references_to(self, record_id: UUID) -> int:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        rid = str(record_id)
        like_rid = f"%{rid}%"
        total = 0
        self._db.row_factory = aiosqlite.Row

        # 1. Other active memories (supersedes_id, provenance.evidence_refs, metadata.*)
        async with self._db.execute(
            """
            SELECT id, supersedes_id, provenance, metadata FROM memories
            WHERE status = ? AND id != ?
              AND (supersedes_id = ? OR provenance LIKE ? OR metadata LIKE ?)
            """,
            (MemoryStatus.ACTIVE.value, rid, rid, like_rid, like_rid),
        ) as cur:
            mem_rows = await cur.fetchall()
        for r in mem_rows:
            if str(r["supersedes_id"] or "") == rid:
                total += 1
                continue
            try:
                prov = (
                    json.loads(r["provenance"] or "{}") if isinstance(r["provenance"], str) else {}
                )
            except Exception:
                prov = {}
            try:
                meta = json.loads(r["metadata"] or "{}") if isinstance(r["metadata"], str) else {}
            except Exception:
                meta = {}
            prov_refs = (
                [str(x) for x in (prov.get("evidence_refs") or [])]
                if isinstance(prov, dict)
                else []
            )
            meta_refs = (
                [str(x) for x in (meta.get("evidence_refs") or [])]
                if isinstance(meta, dict)
                else []
            )
            meta_eids = (
                [str(x) for x in (meta.get("evidence_ids") or [])] if isinstance(meta, dict) else []
            )
            parent_ep = str(meta.get("parent_episode_id") or "") if isinstance(meta, dict) else ""
            if rid in prov_refs or rid in meta_refs or rid in meta_eids or parent_ep == rid:
                total += 1

        # 2. Current semantic_facts (evidence_ids)
        try:
            async with self._db.execute(
                "SELECT evidence_ids FROM semantic_facts WHERE is_current = 1 AND evidence_ids LIKE ?",
                (like_rid,),
            ) as cur:
                sf_rows = await cur.fetchall()
            for r in sf_rows:
                try:
                    eids = json.loads(r["evidence_ids"] or "[]")
                except Exception:
                    eids = []
                if isinstance(eids, list) and rid in {str(x) for x in eids}:
                    total += 1
        except Exception:
            pass

        # 3. hyperedge_engrams (episode_ids)
        try:
            async with self._db.execute(
                "SELECT episode_ids FROM hyperedge_engrams WHERE episode_ids LIKE ?",
                (like_rid,),
            ) as cur:
                he_rows = await cur.fetchall()
            for r in he_rows:
                try:
                    eids = json.loads(r["episode_ids"] or "[]")
                except Exception:
                    eids = []
                if isinstance(eids, list) and rid in {str(x) for x in eids}:
                    total += 1
        except Exception:
            pass

        # 4. dmn_prospective_triggers (armed/surfaced evidence_ids)
        try:
            async with self._db.execute(
                "SELECT evidence_ids FROM dmn_prospective_triggers WHERE state IN ('armed', 'surfaced') AND evidence_ids LIKE ?",
                (like_rid,),
            ) as cur:
                pt_rows = await cur.fetchall()
            for r in pt_rows:
                try:
                    eids = json.loads(r["evidence_ids"] or "[]")
                except Exception:
                    eids = []
                if isinstance(eids, list) and rid in {str(x) for x in eids}:
                    total += 1
        except Exception:
            pass

        # 5. dmn_outreach_queue (pending/snoozed evidence_ids)
        try:
            async with self._db.execute(
                "SELECT evidence_ids FROM dmn_outreach_queue WHERE status IN ('pending', 'snoozed') AND evidence_ids LIKE ?",
                (like_rid,),
            ) as cur:
                oq_rows = await cur.fetchall()
            for r in oq_rows:
                try:
                    eids = json.loads(r["evidence_ids"] or "[]")
                except Exception:
                    eids = []
                if isinstance(eids, list) and rid in {str(x) for x in eids}:
                    total += 1
        except Exception:
            pass

        return total

    async def bulk_dependency_counts(
        self,
        tenant_id: str,
        memory_ids: list[str],
    ) -> dict[str, int]:
        """Count cross-store references to each memory ID for ``tenant_id``."""
        counts: dict[str, int] = {str(mid): 0 for mid in memory_ids if mid}
        targets = set(counts.keys())
        if not targets:
            return {}
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row

        # 1. Other active memories
        async with self._db.execute(
            "SELECT id, supersedes_id, provenance, metadata FROM memories WHERE tenant_id = ? AND status = ?",
            (tenant_id, MemoryStatus.ACTIVE.value),
        ) as cur:
            mem_rows = await cur.fetchall()
        for r in mem_rows:
            src_id = str(r["id"])
            refs: set[str] = set()
            sup_id = str(r["supersedes_id"] or "")
            if sup_id in targets:
                refs.add(sup_id)
            try:
                prov = (
                    json.loads(r["provenance"] or "{}") if isinstance(r["provenance"], str) else {}
                )
            except Exception:
                prov = {}
            try:
                meta = json.loads(r["metadata"] or "{}") if isinstance(r["metadata"], str) else {}
            except Exception:
                meta = {}
            if isinstance(prov, dict):
                for x in prov.get("evidence_refs") or []:
                    sx = str(x)
                    if sx in targets:
                        refs.add(sx)
            if isinstance(meta, dict):
                for field in ("evidence_refs", "evidence_ids"):
                    for x in meta.get(field) or []:
                        sx = str(x)
                        if sx in targets:
                            refs.add(sx)
                pep = str(meta.get("parent_episode_id") or "")
                if pep in targets:
                    refs.add(pep)
            refs.discard(src_id)
            for ref_id in refs:
                counts[ref_id] += 1

        # 2-5. Cross-table evidence JSON lists
        cross_queries = (
            (
                "SELECT evidence_ids AS ids FROM semantic_facts WHERE tenant_id = ? AND is_current = 1",
                (tenant_id,),
            ),
            ("SELECT episode_ids AS ids FROM hyperedge_engrams WHERE tenant_id = ?", (tenant_id,)),
            (
                "SELECT evidence_ids AS ids FROM dmn_prospective_triggers WHERE tenant_id = ? AND state IN ('armed', 'surfaced')",
                (tenant_id,),
            ),
            (
                "SELECT evidence_ids AS ids FROM dmn_outreach_queue WHERE tenant_id = ? AND status IN ('pending', 'snoozed')",
                (tenant_id,),
            ),
        )
        for sql, q_params in cross_queries:
            try:
                async with self._db.execute(sql, q_params) as cur:
                    rows = await cur.fetchall()
                for r in rows:
                    try:
                        raw_list = json.loads(r["ids"] or "[]")
                    except Exception:
                        raw_list = []
                    if isinstance(raw_list, list):
                        for eid in {str(x) for x in raw_list}:
                            if eid in targets:
                                counts[eid] += 1
            except Exception:
                pass

        return counts

    async def increment_access_counts(
        self, record_ids: list[UUID], last_accessed_at: datetime | None = None
    ) -> None:
        """Atomic batch increment of access_count and last_accessed_at for retrieved records."""
        if not record_ids:
            return
        now_iso = (last_accessed_at or datetime.now(UTC)).isoformat()
        str_ids = [str(rid) for rid in record_ids if rid is not None]
        if not str_ids:
            return
        async with self._lock:
            if self._db is None:
                return
            for i in range(0, len(str_ids), 500):
                chunk = str_ids[i : i + 500]
                placeholders = ", ".join("?" for _ in chunk)
                await self._db.execute(
                    f"UPDATE memories SET access_count = COALESCE(access_count, 0) + 1, "
                    f"last_accessed_at = ? WHERE id IN ({placeholders})",
                    [now_iso, *chunk],
                )
            await self._db.commit()

    def _row_to_record(self, row: dict[str, Any]) -> MemoryRecord:
        try:
            mem_type = MemoryType(row["type"])
        except (ValueError, KeyError):
            mem_type = MemoryType.EPISODIC_EVENT
        try:
            status = MemoryStatus(row.get("status", "active"))
        except (ValueError, KeyError):
            status = MemoryStatus.ACTIVE
        prov = row.get("provenance")
        if isinstance(prov, str):
            prov = json.loads(prov) if prov else {}
        if not isinstance(prov, dict):
            prov = {}
        if "source" not in prov:
            prov["source"] = MemorySource.AGENT_INFERRED.value
        provenance = Provenance(**prov)
        entities = row.get("entities")
        if isinstance(entities, str):
            entities = json.loads(entities) if entities else []
        entities = [EntityMention(**e) for e in (entities or [])]
        relations = row.get("relations")
        if isinstance(relations, str):
            relations = json.loads(relations) if relations else []
        relations = [Relation(**r) for r in (relations or [])]
        context_tags = row.get("context_tags")
        if isinstance(context_tags, str):
            context_tags = json.loads(context_tags) if context_tags else []
        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata) if metadata else {}
        emb = row.get("embedding")
        if isinstance(emb, str):
            emb = json.loads(emb) if emb else None
        return MemoryRecord(
            id=UUID(row["id"]),
            tenant_id=row["tenant_id"],
            context_tags=context_tags or [],
            source_session_id=row.get("source_session_id"),
            agent_id=row.get("agent_id"),
            namespace=row.get("namespace"),
            type=mem_type,
            text=row["text"],
            key=row.get("key"),
            embedding=emb,
            entities=entities,
            relations=relations,
            metadata=metadata or {},
            timestamp=self._parse_dt(row.get("timestamp")) or datetime.now(UTC),
            written_at=self._parse_dt(row.get("written_at")) or datetime.now(UTC),
            valid_from=self._parse_dt(row.get("valid_from")),
            valid_to=self._parse_dt(row.get("valid_to")),
            confidence=float(row.get("confidence", 0.5)),
            importance=float(row.get("importance", 0.5)),
            access_count=int(row.get("access_count", 0)),
            last_accessed_at=self._parse_dt(row.get("last_accessed_at")),
            decay_rate=float(row.get("decay_rate", 0.01)),
            status=status,
            labile=bool(row.get("labile", 0)),
            provenance=provenance,
            version=int(row.get("version", 1)),
            supersedes_id=(UUID(row["supersedes_id"]) if row.get("supersedes_id") else None),
            content_hash=row.get("content_hash"),
        )

    async def save_hyperedges(self, tenant_id: str, engrams: list[Any]) -> None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now = datetime.now(UTC).isoformat()
        for eng in engrams:
            await self._db.execute(
                """
                INSERT INTO hyperedge_engrams (
                    engram_key, tenant_id, id, actors, entities, event_summary,
                    temporal_anchor, location, causal_state, prospective_cues,
                    sensory_descriptors, episode_ids, confidence, synaptic_weight, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, engram_key) DO UPDATE SET
                    actors = excluded.actors,
                    entities = excluded.entities,
                    event_summary = excluded.event_summary,
                    temporal_anchor = excluded.temporal_anchor,
                    location = excluded.location,
                    causal_state = excluded.causal_state,
                    prospective_cues = excluded.prospective_cues,
                    sensory_descriptors = excluded.sensory_descriptors,
                    episode_ids = excluded.episode_ids,
                    confidence = excluded.confidence,
                    synaptic_weight = excluded.synaptic_weight,
                    updated_at = excluded.updated_at
                """,
                (
                    eng.engram_key,
                    tenant_id,
                    eng.id,
                    json.dumps(eng.actors),
                    json.dumps(eng.entities),
                    eng.event_summary,
                    eng.temporal_anchor,
                    eng.location,
                    eng.causal_state,
                    json.dumps(eng.prospective_cues),
                    json.dumps(eng.sensory_descriptors),
                    json.dumps(eng.episode_ids),
                    eng.confidence,
                    eng.synaptic_weight,
                    now,
                ),
            )
        await self._db.commit()

    async def load_hyperedges(self, tenant_id: str) -> list[Any]:
        from src.memory.neocortical.hypergraph import HyperedgeEngram

        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        async with self._db.execute(
            "SELECT * FROM hyperedge_engrams WHERE tenant_id = ? LIMIT 5000", (tenant_id,)
        ) as cur:
            rows = await cur.fetchall()
        out: list[Any] = []
        for r in rows:
            out.append(
                HyperedgeEngram(
                    id=str(r["id"]),
                    engram_key=str(r["engram_key"]),
                    tenant_id=str(r["tenant_id"]),
                    event_summary=str(r["event_summary"]),
                    actors=json.loads(r["actors"] or "[]"),
                    entities=json.loads(r["entities"] or "[]"),
                    temporal_anchor=r["temporal_anchor"],
                    location=r["location"],
                    causal_state=r["causal_state"],
                    prospective_cues=json.loads(r["prospective_cues"] or "[]"),
                    sensory_descriptors=json.loads(r["sensory_descriptors"] or "[]"),
                    episode_ids=json.loads(r["episode_ids"] or "[]"),
                    confidence=float(r["confidence"] or 0.85),
                    synaptic_weight=float(r["synaptic_weight"] or 1.0),
                )
            )
        return out

    async def save_dmn_profile(
        self, tenant_id: str, subject: str, profile_data: dict[str, Any], evidence_count: int = 1
    ) -> None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        await self._db.execute(
            """
            INSERT INTO dmn_self_profiles (tenant_id, subject, profile_json, evidence_count, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, subject) DO UPDATE SET
                profile_json = excluded.profile_json,
                evidence_count = excluded.evidence_count,
                updated_at = excluded.updated_at
            """,
            (
                tenant_id,
                subject.strip(),
                json.dumps(profile_data),
                evidence_count,
                datetime.now(UTC).isoformat(),
            ),
        )
        await self._db.commit()

    async def load_dmn_profiles(self, tenant_id: str) -> dict[str, dict[str, Any]]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        async with self._db.execute(
            "SELECT subject, profile_json FROM dmn_self_profiles WHERE tenant_id = ?", (tenant_id,)
        ) as cur:
            rows = await cur.fetchall()
        return {str(r["subject"]): json.loads(r["profile_json"] or "{}") for r in rows}

    async def save_procedural_skill(self, tenant_id: str, skill: dict[str, Any]) -> None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        await self._db.execute(
            """
            INSERT INTO procedural_skills (
                tenant_id, skill_key, trigger_pattern, steps, pitfalls,
                success_count, failure_count, synaptic_weight, embedding_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, skill_key) DO UPDATE SET
                trigger_pattern = excluded.trigger_pattern,
                steps = excluded.steps,
                pitfalls = excluded.pitfalls,
                success_count = excluded.success_count,
                failure_count = excluded.failure_count,
                synaptic_weight = excluded.synaptic_weight,
                embedding_json = excluded.embedding_json,
                updated_at = excluded.updated_at
            """,
            (
                tenant_id,
                skill["skill_key"],
                skill["trigger_pattern"],
                json.dumps(skill.get("steps") or []),
                json.dumps(skill.get("pitfalls") or []),
                int(skill.get("success_count", 1)),
                int(skill.get("failure_count", 0)),
                float(skill.get("synaptic_weight", 1.0)),
                json.dumps(skill["embedding"]) if skill.get("embedding") else None,
                datetime.now(UTC).isoformat(),
            ),
        )
        await self._db.commit()

    async def load_procedural_skills(self, tenant_id: str) -> list[dict[str, Any]]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        self._db.row_factory = aiosqlite.Row
        async with self._db.execute(
            "SELECT * FROM procedural_skills WHERE tenant_id = ? ORDER BY synaptic_weight DESC LIMIT 500",
            (tenant_id,),
        ) as cur:
            rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "skill_key": r["skill_key"],
                    "trigger_pattern": r["trigger_pattern"],
                    "steps": json.loads(r["steps"] or "[]"),
                    "pitfalls": json.loads(r["pitfalls"] or "[]"),
                    "success_count": int(r["success_count"] or 1),
                    "failure_count": int(r["failure_count"] or 0),
                    "synaptic_weight": float(r["synaptic_weight"] or 1.0),
                    "embedding": json.loads(r["embedding_json"]) if r["embedding_json"] else None,
                }
            )
        return out

    async def propagate_tombstones(
        self,
        tenant_id: str,
        forgotten_ids: list[str],
        action: str = "delete",
    ) -> int:
        """Propagate deletions/invalidations to derived hippocampal records."""
        forgotten_set = {str(fid) for fid in forgotten_ids if fid}
        if not forgotten_set:
            return 0
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            async with self._db.execute(
                """
                SELECT id, key, metadata, confidence FROM memories
                WHERE tenant_id = ? AND status = ?
                  AND (
                    key LIKE 'chapter:%'
                    OR key LIKE 'proustian:%'
                    OR key LIKE 'prospective:%'
                    OR metadata LIKE '%chapter_gist%'
                    OR metadata LIKE '%proustian_cue%'
                    OR metadata LIKE '%prospective_index%'
                  )
                """,
                (tenant_id, MemoryStatus.ACTIVE.value),
            ) as cur:
                rows = await cur.fetchall()

            affected = 0
            for row in rows:
                meta = json.loads(row["metadata"] or "{}") if row["metadata"] else {}
                if meta.get("parent_episode_id"):
                    support_ids = [str(meta["parent_episode_id"])]
                elif meta.get("child_episode_ids"):
                    support_ids = [str(x) for x in meta["child_episode_ids"] if x]
                elif meta.get("prospective_source_id"):
                    support_ids = [str(meta["prospective_source_id"])]
                elif meta.get("parent_id"):
                    support_ids = [str(meta["parent_id"])]
                else:
                    rec_key = str(row["key"] or "")
                    parts = [p for p in rec_key.split(":")[1:] if p]
                    support_ids = [p for p in parts if p in forgotten_set]

                hit_ids = [sid for sid in support_ids if sid in forgotten_set]
                if not hit_ids:
                    continue

                all_tombstoned = sorted(set(meta.get("tombstone_origin") or []) | set(hit_ids))
                orphan_ratio = min(
                    1.0,
                    len(set(support_ids) & set(all_tombstoned)) / max(1, len(support_ids)),
                )
                meta["orphaned_provenance"] = True
                meta["tombstone_origin"] = all_tombstoned
                meta["orphan_ratio"] = round(orphan_ratio, 4)
                meta["derivation_depth"] = int(meta.get("derivation_depth") or 1)

                cur_conf = float(row["confidence"] if row["confidence"] is not None else 0.5)
                if orphan_ratio >= 1.0:
                    if action in ("delete", "incorrect"):
                        new_status = MemoryStatus.DELETED.value
                        new_conf = 0.0
                    elif action == "archive":
                        new_status = MemoryStatus.ARCHIVED.value
                        new_conf = round(cur_conf * 0.5, 4)
                    elif action == "silence":
                        new_status = MemoryStatus.SILENT.value
                        new_conf = round(cur_conf * 0.5, 4)
                    else:
                        new_status = MemoryStatus.DELETED.value
                        new_conf = 0.0
                else:
                    new_status = MemoryStatus.ACTIVE.value
                    new_conf = round(cur_conf * (1.0 - 0.5 * orphan_ratio), 4)

                await self._db.execute(
                    "UPDATE memories SET status = ?, confidence = ?, metadata = ? WHERE id = ?",
                    (new_status, new_conf, json.dumps(meta), row["id"]),
                )
                affected += 1

            if affected:
                await self._db.commit()
            return affected

    # ── DMN Idle Mind-Wandering, Prospective Triggers & Outreach Queue ──────

    @staticmethod
    def _dmn_aware_utc(dt: datetime | None) -> datetime | None:
        if dt is None:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    def _dmn_dt_iso(self, dt: datetime | None) -> str | None:
        aware = self._dmn_aware_utc(dt)
        if aware is None:
            return None
        return aware.isoformat(timespec="microseconds")

    def _dmn_parse_dt(self, val: Any) -> datetime | None:
        if val is None:
            return None
        if isinstance(val, datetime):
            return self._dmn_aware_utc(val)
        parsed = self._parse_dt(str(val))
        return self._dmn_aware_utc(parsed)

    def _dmn_state_row_to_dict(self, row: Any) -> dict[str, Any]:
        return {
            "tenant_id": str(row["tenant_id"]),
            "write_seq": int(row["write_seq"] or 0),
            "last_explored_seq": int(row["last_explored_seq"] or 0),
            "last_cycle_at": self._dmn_parse_dt(row["last_cycle_at"]),
            "tokens_used_hour": int(row["tokens_used_hour"] or 0),
            "hour_window_started_at": self._dmn_parse_dt(row["hour_window_started_at"]),
            "cycles_completed": int(row["cycles_completed"] or 0),
            "preemptions_count": int(row["preemptions_count"] or 0),
        }

    def _dmn_trigger_row_to_dict(self, row: Any) -> dict[str, Any]:
        raw_eids = row["evidence_ids"]
        if isinstance(raw_eids, str):
            try:
                raw_eids = json.loads(raw_eids or "[]")
            except Exception:
                raw_eids = []
        return {
            "memory_id": str(row["memory_id"]),
            "tenant_id": str(row["tenant_id"]),
            "namespace": row["namespace"],
            "condition_cue": str(row["condition_cue"]),
            "insight_summary": str(row["insight_summary"]),
            "state": str(row["state"]),
            "fire_count": int(row["fire_count"] or 0),
            "max_fires": int(row["max_fires"] or 1),
            "cooldown_until": self._dmn_parse_dt(row["cooldown_until"]),
            "expires_at": self._dmn_parse_dt(row["expires_at"]),
            "evidence_ids": [str(x) for x in (raw_eids or [])],
            "last_fired_at": self._dmn_parse_dt(row["last_fired_at"]),
            "created_at": self._dmn_parse_dt(row["created_at"]) or datetime.now(UTC),
        }

    def _dmn_outreach_row_to_dict(self, row: Any) -> dict[str, Any]:
        raw_eids = row["evidence_ids"]
        if isinstance(raw_eids, str):
            try:
                raw_eids = json.loads(raw_eids or "[]")
            except Exception:
                raw_eids = []
        return {
            "id": str(row["id"]),
            "tenant_id": str(row["tenant_id"]),
            "namespace": row["namespace"],
            "dedup_key": str(row["dedup_key"]),
            "trigger_memory_id": row["trigger_memory_id"],
            "insight_type": str(row["insight_type"]),
            "title": str(row["title"]),
            "message": str(row["message"]),
            "urgency": str(row["urgency"]),
            "confidence": float(row["confidence"]),
            "status": str(row["status"]),
            "evidence_ids": [str(x) for x in (raw_eids or [])],
            "feedback_note": row["feedback_note"],
            "snooze_until": self._dmn_parse_dt(row["snooze_until"]),
            "webhook_delivered_at": self._dmn_parse_dt(row["webhook_delivered_at"]),
            "created_at": self._dmn_parse_dt(row["created_at"]) or datetime.now(UTC),
            "acked_at": self._dmn_parse_dt(row["acked_at"]),
        }

    async def dmn_get_or_init_state(self, tenant_id: str) -> dict[str, Any]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                "INSERT OR IGNORE INTO dmn_state (tenant_id) VALUES (?)",
                (tenant_id,),
            )
            await self._db.commit()
            async with self._db.execute(
                "SELECT * FROM dmn_state WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                row = await cur.fetchone()
        assert row is not None
        return self._dmn_state_row_to_dict(row)

    async def dmn_bump_write_seq(self, tenant_id: str, delta: int = 1) -> int:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        async with self._lock:
            await self._db.execute(
                """
                INSERT INTO dmn_state (tenant_id, write_seq) VALUES (?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    write_seq = dmn_state.write_seq + excluded.write_seq
                """,
                (tenant_id, int(delta)),
            )
            await self._db.commit()
            async with self._db.execute(
                "SELECT write_seq FROM dmn_state WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def dmn_update_state(
        self,
        tenant_id: str,
        *,
        last_explored_seq: int | None = None,
        last_cycle_at: datetime | None = None,
        tokens_delta: int = 0,
        cycles_delta: int = 0,
        preemptions_delta: int = 0,
    ) -> dict[str, Any]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = datetime.now(UTC)
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                "INSERT OR IGNORE INTO dmn_state (tenant_id) VALUES (?)",
                (tenant_id,),
            )
            async with self._db.execute(
                "SELECT * FROM dmn_state WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                row = await cur.fetchone()
            assert row is not None
            cur_state = self._dmn_state_row_to_dict(row)

            win_start = cur_state["hour_window_started_at"]
            if win_start is None or (now_utc - win_start).total_seconds() >= 3600:
                new_tokens = max(0, int(tokens_delta))
                new_win_start = now_utc
            else:
                new_tokens = max(0, cur_state["tokens_used_hour"] + int(tokens_delta))
                new_win_start = win_start

            new_explored = (
                int(last_explored_seq)
                if last_explored_seq is not None
                else cur_state["last_explored_seq"]
            )
            new_cycle_at = (
                self._dmn_aware_utc(last_cycle_at)
                if last_cycle_at is not None
                else cur_state["last_cycle_at"]
            )
            new_cycles = max(0, cur_state["cycles_completed"] + int(cycles_delta))
            new_preemptions = max(0, cur_state["preemptions_count"] + int(preemptions_delta))

            await self._db.execute(
                """
                UPDATE dmn_state
                SET last_explored_seq = ?,
                    last_cycle_at = ?,
                    tokens_used_hour = ?,
                    hour_window_started_at = ?,
                    cycles_completed = ?,
                    preemptions_count = ?
                WHERE tenant_id = ?
                """,
                (
                    new_explored,
                    self._dmn_dt_iso(new_cycle_at),
                    new_tokens,
                    self._dmn_dt_iso(new_win_start),
                    new_cycles,
                    new_preemptions,
                    tenant_id,
                ),
            )
            await self._db.commit()
            async with self._db.execute(
                "SELECT * FROM dmn_state WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                updated = await cur.fetchone()
        assert updated is not None
        return self._dmn_state_row_to_dict(updated)

    async def dmn_get_sampled_pair_hashes(
        self,
        tenant_id: str,
        pair_hashes: list[str] | None = None,
        limit: int = 10000,
    ) -> set[str]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        out: set[str] = set()
        if pair_hashes is not None:
            if not pair_hashes:
                return out
            unique_hashes = list(dict.fromkeys(str(h) for h in pair_hashes))
            for i in range(0, len(unique_hashes), 500):
                chunk = unique_hashes[i : i + 500]
                placeholders = ", ".join("?" for _ in chunk)
                async with self._db.execute(
                    f"SELECT pair_hash FROM dmn_sampled_pairs WHERE tenant_id = ? AND pair_hash IN ({placeholders})",
                    [tenant_id, *chunk],
                ) as cur:
                    rows = await cur.fetchall()
                out.update(str(r[0]) for r in rows)
            return out

        async with self._db.execute(
            "SELECT pair_hash FROM dmn_sampled_pairs WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
            (tenant_id, int(limit)),
        ) as cur:
            rows = await cur.fetchall()
        out.update(str(r[0]) for r in rows)
        return out

    async def dmn_record_sampled_pairs(
        self,
        tenant_id: str,
        pairs: list[tuple[str, str]],
        max_retained: int = 10000,
    ) -> int:
        if not pairs:
            return 0
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_iso = self._dmn_dt_iso(datetime.now(UTC))
        async with self._lock:
            for pair_hash, verdict in pairs:
                await self._db.execute(
                    """
                    INSERT INTO dmn_sampled_pairs (tenant_id, pair_hash, verdict, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(tenant_id, pair_hash) DO UPDATE SET
                        verdict = excluded.verdict,
                        created_at = excluded.created_at
                    """,
                    (tenant_id, str(pair_hash), str(verdict), now_iso),
                )
            if max_retained >= 0:
                await self._db.execute(
                    """
                    DELETE FROM dmn_sampled_pairs
                    WHERE tenant_id = ?
                      AND pair_hash NOT IN (
                          SELECT pair_hash FROM dmn_sampled_pairs
                          WHERE tenant_id = ?
                          ORDER BY created_at DESC
                          LIMIT ?
                      )
                    """,
                    (tenant_id, tenant_id, int(max_retained)),
                )
            await self._db.commit()
        return len(pairs)

    async def dmn_register_prospective_trigger(
        self,
        *,
        memory_id: str,
        tenant_id: str,
        namespace: str | None,
        condition_cue: str,
        insight_summary: str,
        evidence_ids: list[str],
        max_fires: int = 1,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_iso = self._dmn_dt_iso(datetime.now(UTC))
        exp_iso = self._dmn_dt_iso(expires_at)
        eids_json = json.dumps([str(e) for e in (evidence_ids or [])])
        mid = str(memory_id)
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                """
                INSERT INTO dmn_prospective_triggers (
                    memory_id, tenant_id, namespace, condition_cue, insight_summary,
                    state, fire_count, max_fires, cooldown_until, expires_at,
                    evidence_ids, last_fired_at, created_at
                ) VALUES (?, ?, ?, ?, ?, 'armed', 0, ?, NULL, ?, ?, NULL, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    tenant_id = excluded.tenant_id,
                    namespace = excluded.namespace,
                    condition_cue = excluded.condition_cue,
                    insight_summary = excluded.insight_summary,
                    state = 'armed',
                    fire_count = 0,
                    max_fires = excluded.max_fires,
                    cooldown_until = NULL,
                    expires_at = excluded.expires_at,
                    evidence_ids = excluded.evidence_ids,
                    last_fired_at = NULL,
                    created_at = excluded.created_at
                """,
                (
                    mid,
                    tenant_id,
                    namespace,
                    condition_cue,
                    insight_summary,
                    max(1, int(max_fires)),
                    exp_iso,
                    eids_json,
                    now_iso,
                ),
            )
            await self._db.commit()
            async with self._db.execute(
                "SELECT * FROM dmn_prospective_triggers WHERE memory_id = ?",
                (mid,),
            ) as cur:
                row = await cur.fetchone()
        assert row is not None
        return self._dmn_trigger_row_to_dict(row)

    async def dmn_list_active_trigger_states(
        self,
        tenant_id: str,
        memory_ids: list[str] | None = None,
        now: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        if memory_ids is not None and not memory_ids:
            return {}
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = self._dmn_aware_utc(now) or datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        assert now_iso is not None
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                """
                UPDATE dmn_prospective_triggers
                SET state = 'expired'
                WHERE tenant_id = ?
                  AND state IN ('armed', 'surfaced')
                  AND expires_at IS NOT NULL
                  AND expires_at <= ?
                """,
                (tenant_id, now_iso),
            )
            await self._db.commit()

            base_sql = """
                SELECT * FROM dmn_prospective_triggers
                WHERE tenant_id = ?
                  AND state IN ('armed', 'surfaced')
                  AND fire_count < max_fires
                  AND (expires_at IS NULL OR expires_at > ?)
                  AND (cooldown_until IS NULL OR cooldown_until <= ?)
            """
            rows: list[Any] = []
            if memory_ids is None:
                async with self._db.execute(base_sql, (tenant_id, now_iso, now_iso)) as cur:
                    rows = list(await cur.fetchall())
            else:
                str_ids = [str(m) for m in memory_ids]
                for i in range(0, len(str_ids), 500):
                    chunk = str_ids[i : i + 500]
                    placeholders = ", ".join("?" for _ in chunk)
                    async with self._db.execute(
                        f"{base_sql} AND memory_id IN ({placeholders})",
                        [tenant_id, now_iso, now_iso, *chunk],
                    ) as cur:
                        rows.extend(await cur.fetchall())

        return {str(r["memory_id"]): self._dmn_trigger_row_to_dict(r) for r in rows}

    async def dmn_count_armed_triggers(
        self,
        tenant_id: str,
        now: datetime | None = None,
    ) -> int:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = self._dmn_aware_utc(now) or datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        async with self._db.execute(
            """
            SELECT COUNT(*) FROM dmn_prospective_triggers
            WHERE tenant_id = ?
              AND state IN ('armed', 'surfaced')
              AND fire_count < max_fires
              AND (expires_at IS NULL OR expires_at > ?)
            """,
            (tenant_id, now_iso),
        ) as cur:
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def dmn_try_consume_trigger(
        self,
        memory_id: str,
        *,
        cooldown_seconds: float = 0.0,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = self._dmn_aware_utc(now) or datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        cd_iso = (
            self._dmn_dt_iso(now_utc + timedelta(seconds=float(cooldown_seconds)))
            if cooldown_seconds > 0
            else None
        )
        mid = str(memory_id)
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            cur = await self._db.execute(
                """
                UPDATE dmn_prospective_triggers
                SET fire_count = fire_count + 1,
                    state = CASE WHEN fire_count + 1 >= max_fires THEN 'consumed' ELSE 'surfaced' END,
                    last_fired_at = ?,
                    cooldown_until = CASE WHEN fire_count + 1 >= max_fires THEN NULL ELSE ? END
                WHERE memory_id = ?
                  AND state IN ('armed', 'surfaced')
                  AND fire_count < max_fires
                  AND (cooldown_until IS NULL OR cooldown_until <= ?)
                  AND (expires_at IS NULL OR expires_at > ?)
                """,
                (now_iso, cd_iso, mid, now_iso, now_iso),
            )
            if cur.rowcount != 1:
                await self._db.commit()
                return None
            async with self._db.execute(
                "SELECT * FROM dmn_prospective_triggers WHERE memory_id = ?",
                (mid,),
            ) as sel_cur:
                row = await sel_cur.fetchone()
            if row is not None and str(row["state"]) == "consumed":
                await self._db.execute(
                    "UPDATE memories SET status = ? WHERE id = ?",
                    (MemoryStatus.ARCHIVED.value, mid),
                )
            await self._db.commit()
        return self._dmn_trigger_row_to_dict(row) if row is not None else None

    async def dmn_enqueue_outreach(
        self,
        *,
        item_id: str,
        tenant_id: str,
        namespace: str | None,
        dedup_key: str,
        trigger_memory_id: str | None,
        insight_type: str,
        title: str,
        message: str,
        urgency: str,
        confidence: float,
        evidence_ids: list[str],
        cooldown_hours: float = 48.0,
        max_per_day: int = 5,
    ) -> dict[str, Any] | None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        day_ago_iso = self._dmn_dt_iso(now_utc - timedelta(hours=24))
        cooldown_cutoff = now_utc - timedelta(hours=float(cooldown_hours))
        eids_json = json.dumps([str(e) for e in (evidence_ids or [])])

        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            async with self._db.execute(
                "SELECT COUNT(*) FROM dmn_outreach_queue WHERE tenant_id = ? AND created_at >= ?",
                (tenant_id, day_ago_iso),
            ) as cnt_cur:
                cnt_row = await cnt_cur.fetchone()
            if cnt_row and int(cnt_row[0]) >= int(max_per_day):
                return None

            async with self._db.execute(
                "SELECT * FROM dmn_outreach_queue WHERE tenant_id = ? AND dedup_key = ?",
                (tenant_id, dedup_key),
            ) as ex_cur:
                existing = await ex_cur.fetchone()

            if existing is not None:
                ex_status = str(existing["status"])
                if ex_status in ("pending", "delivered", "snoozed"):
                    return None
                ex_acked = self._dmn_parse_dt(existing["acked_at"])
                if (
                    ex_status in ("acked", "dismissed")
                    and ex_acked is not None
                    and ex_acked > cooldown_cutoff
                ):
                    return None
                await self._db.execute(
                    """
                    UPDATE dmn_outreach_queue
                    SET id = ?,
                        namespace = ?,
                        trigger_memory_id = ?,
                        insight_type = ?,
                        title = ?,
                        message = ?,
                        urgency = ?,
                        confidence = ?,
                        status = 'pending',
                        evidence_ids = ?,
                        feedback_note = NULL,
                        snooze_until = NULL,
                        webhook_delivered_at = NULL,
                        created_at = ?,
                        acked_at = NULL
                    WHERE tenant_id = ? AND dedup_key = ?
                    """,
                    (
                        str(item_id),
                        namespace,
                        trigger_memory_id,
                        insight_type,
                        title,
                        message,
                        urgency,
                        float(confidence),
                        eids_json,
                        now_iso,
                        tenant_id,
                        dedup_key,
                    ),
                )
            else:
                await self._db.execute(
                    """
                    INSERT INTO dmn_outreach_queue (
                        id, tenant_id, namespace, dedup_key, trigger_memory_id,
                        insight_type, title, message, urgency, confidence,
                        status, evidence_ids, feedback_note, snooze_until,
                        webhook_delivered_at, created_at, acked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, NULL, NULL, NULL, ?, NULL)
                    """,
                    (
                        str(item_id),
                        tenant_id,
                        namespace,
                        dedup_key,
                        trigger_memory_id,
                        insight_type,
                        title,
                        message,
                        urgency,
                        float(confidence),
                        eids_json,
                        now_iso,
                    ),
                )
            await self._db.commit()
            async with self._db.execute(
                "SELECT * FROM dmn_outreach_queue WHERE tenant_id = ? AND dedup_key = ?",
                (tenant_id, dedup_key),
            ) as out_cur:
                out_row = await out_cur.fetchone()
        return self._dmn_outreach_row_to_dict(out_row) if out_row is not None else None

    async def dmn_list_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        status: str | None = "pending",
        limit: int = 20,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = self._dmn_aware_utc(now) or datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                """
                UPDATE dmn_outreach_queue
                SET status = 'pending', snooze_until = NULL
                WHERE tenant_id = ? AND status = 'snoozed' AND snooze_until IS NOT NULL AND snooze_until <= ?
                """,
                (tenant_id, now_iso),
            )
            await self._db.commit()

            sql = "SELECT * FROM dmn_outreach_queue WHERE tenant_id = ?"
            params: list[Any] = [tenant_id]
            if namespace is not None:
                sql += " AND namespace = ?"
                params.append(namespace)
            if status is not None and status != "all":
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY created_at DESC LIMIT ?"
            params.append(int(limit))
            async with self._db.execute(sql, params) as cur:
                rows = await cur.fetchall()
        return [self._dmn_outreach_row_to_dict(r) for r in rows]

    async def dmn_count_pending_outreach(
        self,
        tenant_id: str,
        now: datetime | None = None,
    ) -> int:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = self._dmn_aware_utc(now) or datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        async with self._db.execute(
            """
            SELECT COUNT(*) FROM dmn_outreach_queue
            WHERE tenant_id = ?
              AND (
                  status = 'pending'
                  OR (status = 'snoozed' AND snooze_until IS NOT NULL AND snooze_until <= ?)
              )
            """,
            (tenant_id, now_iso),
        ) as cur:
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def dmn_ack_outreach(
        self,
        tenant_id: str,
        outreach_id: str,
        *,
        action: str = "ack",
        snooze_seconds: int | None = None,
        feedback_note: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = self._dmn_aware_utc(now) or datetime.now(UTC)
        act = action.strip().lower()
        if act in ("ack", "acked"):
            new_status = "acked"
            acked_iso = self._dmn_dt_iso(now_utc)
            snooze_iso = None
        elif act in ("dismiss", "dismissed"):
            new_status = "dismissed"
            acked_iso = self._dmn_dt_iso(now_utc)
            snooze_iso = None
        elif act in ("snooze", "snoozed"):
            new_status = "snoozed"
            acked_iso = None
            dur = max(0, int(snooze_seconds if snooze_seconds is not None else 3600))
            snooze_iso = self._dmn_dt_iso(now_utc + timedelta(seconds=dur))
        elif act == "delivered":
            new_status = "delivered"
            acked_iso = None
            snooze_iso = None
        else:
            raise ValueError(f"Unsupported outreach action: {action}")

        async with self._lock:
            self._db.row_factory = aiosqlite.Row
            cur = await self._db.execute(
                """
                UPDATE dmn_outreach_queue
                SET status = ?,
                    acked_at = ?,
                    snooze_until = ?,
                    feedback_note = COALESCE(?, feedback_note)
                WHERE tenant_id = ? AND id = ?
                """,
                (new_status, acked_iso, snooze_iso, feedback_note, tenant_id, str(outreach_id)),
            )
            await self._db.commit()
            if cur.rowcount == 0:
                return None
            async with self._db.execute(
                "SELECT * FROM dmn_outreach_queue WHERE tenant_id = ? AND id = ?",
                (tenant_id, str(outreach_id)),
            ) as sel_cur:
                row = await sel_cur.fetchone()
        return self._dmn_outreach_row_to_dict(row) if row is not None else None

    async def dmn_mark_outreach_webhook_delivered(
        self,
        tenant_id: str,
        outreach_id: str,
        delivered_at: datetime | None = None,
    ) -> None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        del_iso = self._dmn_dt_iso(delivered_at or datetime.now(UTC))
        async with self._lock:
            await self._db.execute(
                "UPDATE dmn_outreach_queue SET webhook_delivered_at = ? WHERE tenant_id = ? AND id = ?",
                (del_iso, tenant_id, str(outreach_id)),
            )
            await self._db.commit()

    async def dmn_try_acquire_lease(
        self,
        lease_key: str,
        worker_id: str,
        ttl_seconds: float = 60.0,
    ) -> int | None:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        exp_iso = self._dmn_dt_iso(now_utc + timedelta(seconds=float(ttl_seconds)))
        async with self._lock:
            async with self._db.execute(
                """
                INSERT INTO dmn_worker_leases (lease_key, worker_id, lease_epoch, acquired_at, expires_at)
                VALUES (?, ?, 1, ?, ?)
                ON CONFLICT(lease_key) DO UPDATE SET
                    worker_id = excluded.worker_id,
                    lease_epoch = dmn_worker_leases.lease_epoch + 1,
                    acquired_at = excluded.acquired_at,
                    expires_at = excluded.expires_at
                WHERE dmn_worker_leases.expires_at <= ? OR dmn_worker_leases.worker_id = excluded.worker_id
                RETURNING lease_epoch
                """,
                (lease_key, worker_id, now_iso, exp_iso, now_iso),
            ) as cur:
                row = await cur.fetchone()
            await self._db.commit()
        return int(row[0]) if row is not None else None

    async def dmn_renew_lease(
        self,
        lease_key: str,
        worker_id: str,
        lease_epoch: int,
        ttl_seconds: float = 60.0,
    ) -> bool:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_utc = datetime.now(UTC)
        now_iso = self._dmn_dt_iso(now_utc)
        exp_iso = self._dmn_dt_iso(now_utc + timedelta(seconds=float(ttl_seconds)))
        async with self._lock:
            cur = await self._db.execute(
                """
                UPDATE dmn_worker_leases
                SET expires_at = ?
                WHERE lease_key = ? AND worker_id = ? AND lease_epoch = ? AND expires_at > ?
                """,
                (exp_iso, lease_key, worker_id, int(lease_epoch), now_iso),
            )
            await self._db.commit()
        return bool(cur.rowcount and cur.rowcount == 1)

    async def dmn_release_lease(
        self,
        lease_key: str,
        worker_id: str,
        lease_epoch: int,
    ) -> bool:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        async with self._lock:
            cur = await self._db.execute(
                """
                DELETE FROM dmn_worker_leases
                WHERE lease_key = ? AND worker_id = ? AND lease_epoch = ?
                """,
                (lease_key, worker_id, int(lease_epoch)),
            )
            await self._db.commit()
        return bool(cur.rowcount and cur.rowcount == 1)

    # ── DMN Homeostatic Drives ─────────────────────────────────────────────

    @staticmethod
    def _clamp_drive(value: Any) -> float:
        try:
            num = float(0.0 if value is None else value)
        except (TypeError, ValueError):
            return 0.0
        if math.isnan(num):
            return 0.0
        if math.isinf(num):
            return 1.0 if num > 0 else 0.0
        return max(0.0, min(1.0, num))

    @staticmethod
    def _normalize_conflict_ids(raw: Any) -> list[str]:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw or "[]")
            except Exception:
                raw = []
        if not isinstance(raw, list):
            return []
        return [str(x) for x in raw if x is not None][-128:]

    @staticmethod
    def _normalize_goal_watermarks(raw: Any) -> dict[str, int]:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw or "{}")
            except Exception:
                raw = {}
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, int] = {}
        for k, v in raw.items():
            if k is None:
                continue
            try:
                cleaned[str(k)] = max(0, int(v))
            except (TypeError, ValueError):
                continue
        if len(cleaned) <= 64:
            return cleaned
        top = sorted(cleaned.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:64]
        return dict(top)

    def _normalize_drives_payload(
        self,
        tenant_id: str,
        payload: dict[str, Any],
        *,
        updated_at: datetime,
    ) -> dict[str, Any]:
        return {
            "tenant_id": str(tenant_id),
            "epistemic_uncertainty": self._clamp_drive(payload.get("epistemic_uncertainty")),
            "unconsolidated_load": self._clamp_drive(payload.get("unconsolidated_load")),
            "goal_urgency": self._clamp_drive(payload.get("goal_urgency")),
            "social_inhibition": self._clamp_drive(payload.get("social_inhibition")),
            "last_consolidated_seq": max(0, int(payload.get("last_consolidated_seq") or 0)),
            "open_goal_count": max(0, int(payload.get("open_goal_count") or 0)),
            "open_goals_anchor_at": self._dmn_parse_dt(payload.get("open_goals_anchor_at")),
            "addressed_conflict_ids": self._normalize_conflict_ids(
                payload.get("addressed_conflict_ids")
            ),
            "prepared_goal_watermarks": self._normalize_goal_watermarks(
                payload.get("prepared_goal_watermarks")
            ),
            "updated_at": self._dmn_aware_utc(updated_at) or datetime.now(UTC),
        }

    def _dmn_drives_row_to_dict(self, row: Any) -> dict[str, Any]:
        updated_at = self._dmn_parse_dt(row["updated_at"]) or datetime.now(UTC)
        return self._normalize_drives_payload(
            str(row["tenant_id"]),
            {
                "epistemic_uncertainty": row["epistemic_uncertainty"],
                "unconsolidated_load": row["unconsolidated_load"],
                "goal_urgency": row["goal_urgency"],
                "social_inhibition": row["social_inhibition"],
                "last_consolidated_seq": row["last_consolidated_seq"],
                "open_goal_count": row["open_goal_count"],
                "open_goals_anchor_at": row["open_goals_anchor_at"],
                "addressed_conflict_ids": row["addressed_conflict_ids"],
                "prepared_goal_watermarks": row["prepared_goal_watermarks"],
            },
            updated_at=updated_at,
        )

    async def dmn_get_or_init_drives(self, tenant_id: str) -> dict[str, Any]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_iso = self._dmn_dt_iso(datetime.now(UTC))
        async with self._dmn_drive_lock, self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                "INSERT OR IGNORE INTO dmn_drives (tenant_id, updated_at) VALUES (?, ?)",
                (tenant_id, now_iso),
            )
            await self._db.commit()
            async with self._db.execute(
                "SELECT * FROM dmn_drives WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                row = await cur.fetchone()
        assert row is not None
        return self._dmn_drives_row_to_dict(row)

    async def dmn_apply_drive_mutation(
        self,
        tenant_id: str,
        mutator_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        now_iso = self._dmn_dt_iso(datetime.now(UTC))
        async with self._dmn_drive_lock, self._lock:
            self._db.row_factory = aiosqlite.Row
            await self._db.execute(
                "INSERT OR IGNORE INTO dmn_drives (tenant_id, updated_at) VALUES (?, ?)",
                (tenant_id, now_iso),
            )
            async with self._db.execute(
                "SELECT * FROM dmn_drives WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                row = await cur.fetchone()
            assert row is not None
            current = self._dmn_drives_row_to_dict(row)
            prev_updated_at = current["updated_at"]
            mutator_input = {
                **current,
                "addressed_conflict_ids": list(current["addressed_conflict_ids"]),
                "prepared_goal_watermarks": dict(current["prepared_goal_watermarks"]),
            }
            updated = mutator_fn(mutator_input)
            if updated is None:
                updated = mutator_input
            raw_updated_at = updated.get("updated_at")
            if raw_updated_at is None or raw_updated_at is prev_updated_at:
                resolved_updated_at = datetime.now(UTC)
            else:
                resolved_updated_at = self._dmn_parse_dt(raw_updated_at) or datetime.now(UTC)
            merged = {**current, **updated}
            normalized = self._normalize_drives_payload(
                tenant_id,
                merged,
                updated_at=resolved_updated_at,
            )

            await self._db.execute(
                """
                UPDATE dmn_drives
                SET epistemic_uncertainty = ?,
                    unconsolidated_load = ?,
                    goal_urgency = ?,
                    social_inhibition = ?,
                    last_consolidated_seq = ?,
                    open_goal_count = ?,
                    open_goals_anchor_at = ?,
                    addressed_conflict_ids = ?,
                    prepared_goal_watermarks = ?,
                    updated_at = ?
                WHERE tenant_id = ?
                """,
                (
                    normalized["epistemic_uncertainty"],
                    normalized["unconsolidated_load"],
                    normalized["goal_urgency"],
                    normalized["social_inhibition"],
                    normalized["last_consolidated_seq"],
                    normalized["open_goal_count"],
                    self._dmn_dt_iso(normalized["open_goals_anchor_at"]),
                    json.dumps(normalized["addressed_conflict_ids"]),
                    json.dumps(normalized["prepared_goal_watermarks"]),
                    self._dmn_dt_iso(normalized["updated_at"]),
                    tenant_id,
                ),
            )
            await self._db.commit()
            async with self._db.execute(
                "SELECT * FROM dmn_drives WHERE tenant_id = ?",
                (tenant_id,),
            ) as cur:
                updated_row = await cur.fetchone()
        assert updated_row is not None
        return self._dmn_drives_row_to_dict(updated_row)

    async def dmn_list_known_tenants(self, limit: int = 100) -> list[str]:
        if limit <= 0:
            return []
        if self._db is None:
            await self.initialize()
        assert self._db is not None
        async with (
            self._lock,
            self._db.execute(
                """
                SELECT tenant_id FROM (
                    SELECT tenant_id FROM dmn_state
                    WHERE write_seq > last_explored_seq
                    UNION
                    SELECT tenant_id FROM dmn_drives
                    WHERE open_goal_count > 0
                       OR epistemic_uncertainty > 0.05
                       OR unconsolidated_load > 0.05
                       OR goal_urgency > 0.05
                )
                ORDER BY tenant_id ASC
                LIMIT ?
                """,
                (int(limit),),
            ) as cur,
        ):
            rows = await cur.fetchall()
        return [str(r[0]) for r in rows]
