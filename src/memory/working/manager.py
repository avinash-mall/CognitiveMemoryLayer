"""Executive Working Memory Manager: Redis-backed read-write state, conditioning, and chunking."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from ...utils.bounded_state import BoundedStateMap
from ...utils.logging_config import get_logger
from ...utils.similarity import jaccard, word_set
from .chunker import SemchunkChunker, _generate_chunk_id
from .models import _DEICTIC_PRONOUN_RE, ChunkType, SemanticChunk, WorkingMemoryState

logger = get_logger(__name__)


class WorkingMemoryManager:
    """Manages read-write executive working memory per tenant/session scope.

    Capabilities:
    1. Semantic chunking + read-only coreference preview before write-gating/redaction.
    2. Post-gate, PII-redacted ingestion of unconsolidated turns, active goals,
       active sub-tasks, and recent tool/environment errors.
    3. Redis persistence (``wm:{tenant_id}:{scope_id}``) for low-latency cross-worker
       sharing, with ``BoundedStateMap`` L1 hot cache and embedded-mode fallback.
    4. Executive query conditioning (pronoun/entity focus + task-state ``recent_context``)
       and active working-memory slice fusion during ``read()`` / ``get_context()``.
    """

    def __init__(
        self,
        max_chunks_per_user: int = 10,
        max_scopes: int = 1000,
        scope_ttl_seconds: float = 1800.0,
        redis_client: Any | None = None,
    ) -> None:
        self._states: BoundedStateMap[WorkingMemoryState] = BoundedStateMap(
            max_size=max_scopes,
            ttl_seconds=scope_ttl_seconds,
        )
        self.max_chunks = max_chunks_per_user
        self.scope_ttl_seconds = scope_ttl_seconds
        self.redis = redis_client

        from ...core.config import get_settings

        cfg = get_settings().chunker
        self.chunker = SemchunkChunker(
            tokenizer_id=cfg.tokenizer,
            chunk_size=cfg.chunk_size,
            overlap_percent=cfg.overlap_percent,
        )

    @staticmethod
    def _get_key(tenant_id: str, scope_id: str) -> str:
        return f"{tenant_id}:{scope_id}"

    @staticmethod
    def _redis_state_key(tenant_id: str, scope_id: str) -> str:
        return f"wm:{tenant_id}:{scope_id}"

    @staticmethod
    def _redis_index_key(tenant_id: str) -> str:
        return f"wm_scopes:{tenant_id}"

    async def _persist_state(
        self, tenant_id: str, scope_id: str, state: WorkingMemoryState
    ) -> None:
        key = self._get_key(tenant_id, scope_id)
        self._states.set(key, state)
        if self.redis is None:
            return
        ttl = max(1, int(self.scope_ttl_seconds))
        try:
            payload = json.dumps(state.to_dict(), ensure_ascii=False)
            rkey = self._redis_state_key(tenant_id, scope_id)
            if hasattr(self.redis, "set"):
                await self.redis.set(rkey, payload, ex=ttl)
            else:
                await self.redis.setex(rkey, ttl, payload)
            if hasattr(self.redis, "sadd"):
                await self.redis.sadd(self._redis_index_key(tenant_id), scope_id)
            if hasattr(self.redis, "expire"):
                await self.redis.expire(self._redis_index_key(tenant_id), ttl)
        except Exception as exc:
            logger.debug("working_memory_redis_persist_failed", extra={"error": str(exc)})

    async def get_state(self, tenant_id: str, scope_id: str) -> WorkingMemoryState:
        """Get or create working memory state for scope (hydrating from Redis on cache miss)."""
        key = self._get_key(tenant_id, scope_id)
        cached = self._states.get(key)
        if cached is not None:
            return cached

        if self.redis is not None:
            try:
                raw = await self.redis.get(self._redis_state_key(tenant_id, scope_id))
                if raw:
                    decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    state = WorkingMemoryState.from_dict(json.loads(decoded))
                    state.max_chunks = self.max_chunks
                    self._states.set(key, state)
                    return state
            except Exception as exc:
                logger.debug("working_memory_redis_load_failed", extra={"error": str(exc)})

        return self._states.get_or_create(
            key,
            factory=lambda: WorkingMemoryState(
                tenant_id=tenant_id,
                user_id=scope_id,
                max_chunks=self.max_chunks,
            ),
        )

    async def _get_tenant_states(
        self,
        tenant_id: str,
        scope_id: str | None = None,
    ) -> list[WorkingMemoryState]:
        if scope_id:
            st = await self.get_state(tenant_id, scope_id)
            if (
                st.chunks
                or st.active_goals
                or st.active_subtasks
                or st.recent_errors
                or st.active_entities
            ):
                return [st]
            return []

        if self.redis is not None and hasattr(self.redis, "smembers"):
            try:
                members = await self.redis.smembers(self._redis_index_key(tenant_id))
                scopes = [
                    sc
                    for m in list(members or [])[:12]
                    if (sc := (m.decode("utf-8") if isinstance(m, bytes) else str(m)))
                ]
                missing_scopes = [
                    sc for sc in scopes if self._states.get(self._get_key(tenant_id, sc)) is None
                ]
                if missing_scopes:
                    if hasattr(self.redis, "mget"):
                        rkeys = [self._redis_state_key(tenant_id, sc) for sc in missing_scopes]
                        raw_values = await self.redis.mget(*rkeys)
                        for sc, raw in zip(missing_scopes, raw_values, strict=False):
                            if not raw:
                                continue
                            try:
                                decoded = (
                                    raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                                )
                                state = WorkingMemoryState.from_dict(json.loads(decoded))
                                state.max_chunks = self.max_chunks
                                self._states.set(self._get_key(tenant_id, sc), state)
                            except Exception:
                                pass
                    else:
                        for sc in missing_scopes:
                            await self.get_state(tenant_id, sc)
            except Exception:
                pass

        states = self._states.values_by_prefix(f"{tenant_id}:")
        active = [
            s
            for s in states
            if (
                s.chunks
                or s.active_goals
                or s.active_subtasks
                or s.recent_errors
                or s.active_entities
            )
        ]
        active.sort(key=lambda s: s.last_updated, reverse=True)
        return active

    async def chunk_for_encoding(
        self,
        tenant_id: str,
        scope_id: str,
        text: str,
        turn_id: str | None = None,
        role: str = "user",
        timestamp: datetime | None = None,
    ) -> list[SemanticChunk]:
        """Chunk incoming text and bind active entity focus WITHOUT storing unredacted text."""
        state = await self.get_state(tenant_id, scope_id)
        chunks = self.chunker.chunk(text, turn_id=turn_id, role=role, timestamp=timestamp)
        for chunk in chunks:
            state.preview_coreference_binding(chunk)
        return chunks

    async def record_stored_records(
        self,
        tenant_id: str,
        scope_id: str,
        records: list[Any],
        *,
        role: str = "user",
        metadata: dict[str, Any] | None = None,
        context_tags: list[str] | None = None,
    ) -> None:
        """Record ONLY WriteGate-approved, PII-redacted records into Working Memory."""
        if not records and not metadata:
            return
        state = await self.get_state(tenant_id, scope_id)
        req_meta = dict(metadata or {})

        if not records and req_meta:
            state.update_executive_signals(
                "",
                role=role,
                metadata=req_meta,
                context_tags=context_tags,
            )
            await self._persist_state(tenant_id, scope_id, state)
            return

        type_to_chunk = {
            "preference": ChunkType.PREFERENCE,
            "constraint": ChunkType.CONSTRAINT,
            "gotcha": ChunkType.CONSTRAINT,
            "semantic_fact": ChunkType.FACT,
            "state_transition": ChunkType.EVENT,
            "procedure": ChunkType.INSTRUCTION,
        }
        for idx, rec in enumerate(records):
            rec_text = str(getattr(rec, "text", "") or "").strip()
            if not rec_text:
                continue
            rec_meta = dict(getattr(rec, "metadata", None) or {})
            merged_meta = {**req_meta, **rec_meta, "record_id": str(getattr(rec, "id", ""))}
            raw_type = getattr(rec, "type", None)
            type_str = str(getattr(raw_type, "value", raw_type) or "").lower()
            ctype = type_to_chunk.get(type_str, ChunkType.STATEMENT)
            eff_role = str(rec_meta.get("source_role") or role or "user")
            ts = getattr(rec, "timestamp", None) or datetime.now(UTC)
            rec_ents = [
                str(getattr(e, "normalized", None) or getattr(e, "text", ""))
                for e in (getattr(rec, "entities", None) or [])
                if getattr(e, "normalized", None) or getattr(e, "text", None)
            ]
            chunk = SemanticChunk(
                id=str(getattr(rec, "id", None) or _generate_chunk_id(rec_text, idx)),
                text=rec_text,
                chunk_type=ctype,
                source_turn_id=rec_meta.get("source_turn_id"),
                source_role=eff_role,
                entities=rec_ents,
                salience=float(getattr(rec, "importance", 0.5)),
                confidence=float(getattr(rec, "confidence", 0.8)),
                timestamp=ts,
                metadata=merged_meta,
            )
            state.add_chunk(chunk)
            state.update_executive_signals(
                rec_text,
                role=eff_role,
                metadata=merged_meta,
                context_tags=list(getattr(rec, "context_tags", None) or context_tags or []),
            )
        state.turn_count += 1
        await self._persist_state(tenant_id, scope_id, state)

    async def process_input(
        self,
        tenant_id: str,
        scope_id: str,
        text: str,
        turn_id: str | None = None,
        role: str = "user",
        timestamp: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        context_tags: list[str] | None = None,
    ) -> list[SemanticChunk]:
        """Process verified input directly into working memory and persist to Redis."""
        state = await self.get_state(tenant_id, scope_id)
        new_chunks = self.chunker.chunk(text, turn_id=turn_id, role=role, timestamp=timestamp)
        for chunk in new_chunks:
            if metadata:
                chunk.metadata.update(metadata)
            state.add_chunk(chunk)
            state.update_executive_signals(
                chunk.text,
                role=role,
                metadata=chunk.metadata,
                context_tags=context_tags,
            )
        state.turn_count += 1
        await self._persist_state(tenant_id, scope_id, state)
        return new_chunks

    async def get_executive_slice(
        self,
        tenant_id: str,
        scope_id: str | None = None,
        *,
        max_recent_turns: int = 4,
    ) -> dict[str, Any]:
        """Return the active working-memory slice (unconsolidated turns, goals, subtasks, errors)."""
        states = await self._get_tenant_states(tenant_id, scope_id=scope_id)
        if not states:
            return {
                "recent_turns": [],
                "active_goals": [],
                "active_subtasks": [],
                "recent_errors": [],
                "active_entities": [],
                "current_topic": None,
                "recent_context": None,
                "markdown_lines": [],
            }

        goals: list[str] = []
        subtasks: list[str] = []
        errors: list[str] = []
        entities: list[str] = []
        all_chunks: list[SemanticChunk] = []
        seen_chunk_texts: set[str] = set()

        for st in states:
            for g in st.active_goals:
                if g.lower() not in {x.lower() for x in goals}:
                    goals.append(g)
            for sub in st.active_subtasks:
                if sub.lower() not in {x.lower() for x in subtasks}:
                    subtasks.append(sub)
            for err in st.recent_errors:
                if err.lower() not in {x.lower() for x in errors}:
                    errors.append(err)
            for ent in st.active_entities:
                if ent not in entities:
                    entities.append(ent)
            for ch in st.chunks:
                if ch.metadata.get("window_consolidated") or ch.metadata.get("consolidated"):
                    continue
                if ch.text and ch.text not in seen_chunk_texts:
                    seen_chunk_texts.add(ch.text)
                    all_chunks.append(ch)

        all_chunks.sort(key=lambda c: c.timestamp, reverse=True)
        recent_chunks = list(reversed(all_chunks[:max_recent_turns]))
        recent_turns: list[dict[str, Any]] = [
            {
                "id": c.id,
                "role": c.source_role or "user",
                "text": c.text,
                "timestamp": c.timestamp,
                "salience": c.salience,
                "confidence": c.confidence,
                "metadata": dict(c.metadata or {}),
            }
            for c in recent_chunks
        ]

        ctx_parts: list[str] = []
        if goals:
            ctx_parts.append("Active goals: " + " | ".join(goals[:2]))
        if subtasks:
            ctx_parts.append("Active subtasks: " + " | ".join(subtasks[:2]))
        if errors:
            ctx_parts.append("Recent errors: " + " | ".join(errors[:2]))
        if entities:
            ctx_parts.append("Active focus: " + ", ".join(entities[:5]))
        if recent_turns:
            turn_snips = [f"[{t['role']}] {str(t['text'])[:120]}" for t in recent_turns[-2:]]
            ctx_parts.append("Recent turns: " + " ; ".join(turn_snips))
        recent_context = "\n".join(ctx_parts) if ctx_parts else None

        md_lines: list[str] = []
        for g in goals[:3]:
            md_lines.append(f"- [Active Goal] {g}")
        for sub in subtasks[:2]:
            md_lines.append(f"- [Active Sub-Task] {sub}")
        for err in errors[:3]:
            md_lines.append(f"- [Recent Tool/Env Error] {err}")
        if scope_id and recent_turns:
            for t in recent_turns[-3:]:
                md_lines.append(f"- [Unconsolidated {t['role']} turn] {str(t['text'])[:200]}")

        return {
            "recent_turns": recent_turns,
            "active_goals": goals[:4],
            "active_subtasks": subtasks[:4],
            "recent_errors": errors[:4],
            "active_entities": entities[:7],
            "current_topic": states[0].current_topic,
            "recent_context": recent_context,
            "markdown_lines": md_lines,
        }

    async def condition_query(
        self,
        tenant_id: str,
        query: str,
        *,
        scope_id: str | None = None,
    ) -> tuple[str, str | None, dict[str, Any]]:
        """Condition a retrieval query using executive working-memory state."""
        exec_slice = await self.get_executive_slice(tenant_id, scope_id=scope_id)
        raw_q = (query or "").strip()
        if not raw_q:
            return query, exec_slice.get("recent_context"), exec_slice

        active_ents: list[str] = list(exec_slice.get("active_entities") or [])
        conditioned_q = raw_q
        if active_ents and _DEICTIC_PRONOUN_RE.search(raw_q):
            q_low = raw_q.lower()
            missing_ents = [e for e in active_ents[:2] if e.lower() not in q_low]
            if missing_ents:
                conditioned_q = f"{raw_q} (context: {', '.join(missing_ents)})"

        return conditioned_q, exec_slice.get("recent_context"), exec_slice

    async def asearch_active_chunks(
        self,
        tenant_id: str,
        query: str,
        *,
        scope_id: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[SemanticChunk, float]]:
        """Hydrate Redis working-memory scopes if needed, then run active-chunk search."""
        await self._get_tenant_states(tenant_id, scope_id=scope_id)
        return self.search_active_chunks(tenant_id, query, scope_id=scope_id, top_k=top_k)

    def search_active_chunks(
        self,
        tenant_id: str,
        query: str,
        *,
        scope_id: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[SemanticChunk, float]]:
        """Zero-latency search over active working-memory slots for a tenant."""
        if not query or not query.strip():
            return []
        states = (
            [s for s in [self._states.get(self._get_key(tenant_id, scope_id))] if s is not None]
            if scope_id
            else self._states.values_by_prefix(f"{tenant_id}:")
        )
        if not states:
            return []

        q_words = word_set(query)
        if not q_words:
            return []

        scored: list[tuple[SemanticChunk, float]] = []
        seen_texts: set[str] = set()
        for state in states:
            for chunk in state.chunks:
                if not chunk.text or chunk.text in seen_texts:
                    continue
                seen_texts.add(chunk.text)
                c_words = word_set(chunk.text)
                focus_words = word_set(" ".join(chunk.entities))
                all_c_words = c_words | focus_words
                if not all_c_words:
                    continue
                overlap = len(q_words & all_c_words) / max(1, len(q_words))
                jacc = jaccard(q_words, all_c_words)
                rel = min(0.92, 0.55 * overlap + 0.45 * jacc + 0.10 * chunk.salience)
                if overlap > 0 and rel >= 0.25:
                    scored.append((chunk, round(rel, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def evict_records(
        self,
        tenant_id: str,
        record_ids: list[str],
        *,
        texts: set[str] | None = None,
    ) -> int:
        """Evict forgotten/tombstoned records from cached and Redis working-memory states."""
        id_set = {str(rid) for rid in (record_ids or []) if rid}
        norm_texts = {str(t).strip().lower() for t in (texts or set()) if str(t).strip()}
        if not id_set and not norm_texts:
            return 0

        tenant_states = await self._get_tenant_states(tenant_id)
        l1_states = self._states.values_by_prefix(f"{tenant_id}:")
        seen_ids: set[int] = set()
        all_states: list[WorkingMemoryState] = []
        for st in [*tenant_states, *l1_states]:
            oid = id(st)
            if oid not in seen_ids:
                seen_ids.add(oid)
                all_states.append(st)

        evicted = 0
        for st in all_states:
            kept: list[SemanticChunk] = []
            removed = 0
            for chunk in st.chunks:
                ch_id = str(getattr(chunk, "id", "") or "")
                ch_meta = getattr(chunk, "metadata", None) or {}
                ch_rec_id = str(ch_meta.get("record_id") or "")
                ch_txt = str(getattr(chunk, "text", "") or "").strip().lower()
                if (id_set and (ch_id in id_set or ch_rec_id in id_set)) or (
                    norm_texts and ch_txt in norm_texts
                ):
                    removed += 1
                else:
                    kept.append(chunk)
            if removed > 0:
                st.chunks = kept
                evicted += removed
                await self._persist_state(tenant_id, st.user_id, st)
        return evicted

    async def clear_scope(self, tenant_id: str, scope_id: str) -> None:
        """Clear working memory for a single scope in both L1 cache and Redis."""
        self._states.delete(self._get_key(tenant_id, scope_id))
        if self.redis is not None:
            try:
                await self.redis.delete(self._redis_state_key(tenant_id, scope_id))
                if hasattr(self.redis, "srem"):
                    await self.redis.srem(self._redis_index_key(tenant_id), scope_id)
            except Exception:
                pass

    async def clear_tenant(self, tenant_id: str) -> int:
        """Clear all working-memory scopes for *tenant_id* (GDPR erasure)."""
        removed = self._states.delete_by_prefix(f"{tenant_id}:")
        if self.redis is not None:
            try:
                idx_key = self._redis_index_key(tenant_id)
                if hasattr(self.redis, "smembers"):
                    members = await self.redis.smembers(idx_key)
                    keys_to_del = [idx_key] + [
                        self._redis_state_key(
                            tenant_id,
                            m.decode("utf-8") if isinstance(m, bytes) else str(m),
                        )
                        for m in (members or [])
                    ]
                    if keys_to_del:
                        await self.redis.delete(*keys_to_del)
            except Exception:
                pass
        return removed
