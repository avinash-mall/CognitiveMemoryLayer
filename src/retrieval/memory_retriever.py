"""Main memory retriever facade."""

import asyncio
import hashlib
import inspect
import re
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from ..core.config import get_settings
from ..core.schemas import MemoryPacket, RetrievedMemory
from ..memory.hippocampal.store import HippocampalStore
from ..memory.neocortical.store import NeocorticalStore
from ..utils.llm import LLMClient
from ..utils.logging_config import get_logger
from .augmenters import RetrievalAugmentersMixin
from .classifier import QueryClassifier
from .explain import RetrievalExplainMixin
from .packet_builder import (
    MemoryPacketBuilder,
    _get_epistemic_state,
    _is_quarantined,
    extract_typed_constraints,
)
from .planner import RetrievalPlanner, RetrievalSource, RetrievalStep
from .reranker import MemoryReranker, RerankerConfig
from .retriever import HybridRetriever
from .rrf import rrf_merge

_logger = get_logger(__name__)

_BG_ACCESS_TASKS: set[Any] = set()

_ANCHOR_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "which",
        "why",
        "how",
        "did",
        "does",
        "do",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "has",
        "have",
        "had",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "with",
        "about",
        "if",
        "tell",
        "describe",
        "explain",
        "list",
        "name",
        "give",
        "the",
        "this",
        "that",
    }
)
_SINGLE_HOP_LIST_CUES = (
    "all ",
    "how many",
    "both",
    "list ",
    "types",
    "kinds",
    "books",
    "activities",
    "paintings",
    "countries",
)
_STAGE2_LIST_CUES = (*_SINGLE_HOP_LIST_CUES, "compare")


def _all_anchors_in_text(query: str, text_lower: str) -> bool:
    """Return True if all proper-noun anchors (len>=3, non-stopword) and 4-digit years appear in text_lower."""
    for noun in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", query or ""):
        low = noun.lower()
        if low in _ANCHOR_STOPWORDS:
            continue
        if low not in text_lower:
            return False
    return all(yr in text_lower for yr in re.findall(r"\b(?:19|20)\d{2}\b", query or ""))


def _content_word_coverage(query: str, text_lower: str) -> float:
    """Return fraction of query content stems (len>=4, non-stopword) matched in text_lower."""
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{4,}", (query or "").lower())
        if tok not in _ANCHOR_STOPWORDS
    ]
    if not tokens:
        return 1.0
    stems = [t[:5] if len(t) > 5 else t for t in dict.fromkeys(tokens)]
    hits = sum(1 for st in stems if st in text_lower)
    return hits / len(stems)


def _schedule_access_count_update(hippocampal: Any, records: list[Any]) -> None:
    """Fire-and-forget batch access count increment for returned hippocampal records."""
    store = getattr(hippocampal, "store", None)
    inc_fn = getattr(store, "increment_access_counts", None) if store is not None else None
    if not callable(inc_fn) or not records:
        return
    ids: list[Any] = []
    seen: set[str] = set()
    for m in records:
        if getattr(m, "retrieval_source", None) in ("facts", "working_memory", "graph"):
            continue
        rec = getattr(m, "record", None)
        rid = getattr(rec, "id", None)
        if rid is None:
            continue
        s_rid = str(rid)
        if s_rid in seen:
            continue
        seen.add(s_rid)
        ids.append(rid)
    if not ids:
        return
    try:
        maybe_coro = inc_fn(ids, datetime.now(UTC))
        if not hasattr(maybe_coro, "__await__"):
            return
        task = asyncio.create_task(maybe_coro)
        _BG_ACCESS_TASKS.add(task)

        def _done(t: Any) -> None:
            _BG_ACCESS_TASKS.discard(t)
            try:
                t.exception()
            except Exception:
                pass

        task.add_done_callback(_done)
    except Exception:
        pass


GRAPH_RETRIEVAL_SOURCE = "graph"


def _is_hidden_tombstone(cand: RetrievedMemory) -> bool:
    """Return True if a candidate is a non-active tombstone that must be hidden on serve."""
    rec = getattr(cand, "record", None)
    if rec is None:
        return False
    raw_st = getattr(rec, "status", None)
    st_val = str(getattr(raw_st, "value", raw_st) or "").strip().lower()
    if st_val in {"deleted", "archived", "superseded"}:
        return True
    c_meta = getattr(rec, "metadata", None) or {}
    return bool(c_meta.get("tombstone_hidden") or c_meta.get("caveat_superseded_by"))


def _build_completeness_manifest(
    *,
    total_raw_candidates: int,
    injected_count: int,
    active_count: int,
    quarantined_count: int,
    tombstones_hidden: int,
    effective_include_pending: bool,
    rendered_memories: list[RetrievedMemory],
    tenant_id: str = "",
    query: str = "",
) -> dict[str, Any]:
    """Build serve-path completeness and population-conservation manifest."""
    dropped_count = max(0, active_count - injected_count)
    pending_excluded = 0 if effective_include_pending else quarantined_count
    pending_rendered = (
        sum(1 for m in rendered_memories if _is_quarantined(m)) if effective_include_pending else 0
    )
    scope_sig = f"{tenant_id}|{query}|{effective_include_pending}|{total_raw_candidates}"
    return {
        "candidates_considered": total_raw_candidates,
        "count_rendered": injected_count,
        "pending_excluded": pending_excluded,
        "pending_rendered": pending_rendered,
        "tombstones_hidden": tombstones_hidden,
        "dropped_by_budget_or_rank": dropped_count,
        "include_pending": effective_include_pending,
        "is_complete_view": (
            pending_excluded == 0 and tombstones_hidden == 0 and dropped_count == 0
        ),
        "population_conserved": (
            total_raw_candidates
            == injected_count + pending_excluded + tombstones_hidden + dropped_count
        ),
        "run_id": uuid4().hex[:12],
        "probe_ts": datetime.now(UTC).isoformat(),
        "scope_hash": hashlib.sha256(scope_sig.encode("utf-8")).hexdigest()[:16],
    }


def _stamp_in_batch_addressability(candidates: list[RetrievedMemory]) -> None:
    """Detect stale_witness against in-batch retrieved episodes without extra IO."""
    if not candidates:
        return
    has_pointers = any(
        isinstance(getattr(getattr(m, "record", None), "metadata", None), dict)
        and (
            "claim_pointers" in (m.record.metadata or {})
            or "source_content_hashes" in (m.record.metadata or {})
        )
        for m in candidates
    )
    if not has_pointers:
        return

    text_by_id: dict[str, str] = {
        str(m.record.id): str(getattr(m.record, "text", "") or "")
        for m in candidates
        if getattr(m, "record", None) is not None
    }
    for m in candidates:
        rec = getattr(m, "record", None)
        if rec is None:
            continue
        meta = getattr(rec, "metadata", None)
        if not isinstance(meta, dict):
            continue
        pointer_pairs: list[tuple[str, str]] = []
        src_hashes = meta.get("source_content_hashes")
        if isinstance(src_hashes, dict):
            for ep_id, h_val in src_hashes.items():
                if ep_id and h_val:
                    pointer_pairs.append((str(ep_id), str(h_val)))
        claim_ptrs = meta.get("claim_pointers")
        if isinstance(claim_ptrs, dict):
            for ep_id, h_val in claim_ptrs.items():
                if ep_id and h_val:
                    pointer_pairs.append((str(ep_id), str(h_val)))
        elif isinstance(claim_ptrs, list):
            for ptr in claim_ptrs:
                if isinstance(ptr, dict):
                    ep_id = ptr.get("episode_id") or ptr.get("source_id") or ptr.get("id")
                    h_val = ptr.get("content_hash") or ptr.get("hash") or ptr.get("sha256")
                    if ep_id and h_val:
                        pointer_pairs.append((str(ep_id), str(h_val)))
        if not pointer_pairs:
            continue
        for ep_id, pinned_hash in pointer_pairs:
            if ep_id in text_by_id:
                actual_hash = hashlib.sha256(text_by_id[ep_id].strip().encode("utf-8")).hexdigest()[
                    :16
                ]
                if actual_hash != pinned_hash[:16]:
                    meta_copy = dict(meta)
                    meta_copy["addressability_status"] = "stale_witness"
                    rec.metadata = meta_copy
                    break


def drop_graph_results(memories: list[RetrievedMemory], *, enabled: bool) -> list[RetrievedMemory]:
    """Remove knowledge-graph hits from the candidate set.

    Called before the rerank cap, not after: filtering at packet-build time would leave
    the slots a graph hit consumed already spent, which defeats the point. Everything
    else — vector, facts, constraints — passes through untouched.

    ``enabled`` is inverted from the feature flag at the call site so the flag can stay
    positively named (graph_results_in_packet) while this function stays a filter.
    """
    if not enabled:
        return memories
    return [m for m in memories if m.retrieval_source != GRAPH_RETRIEVAL_SOURCE]


# Feeling-of-knowing thresholds. A packet is "sufficient" when at least one memory is a
# strong match and the retrieval is not merely a flat field of weak ones. Calibrated to sit
# just under the vector prong's typical direct-answer band rather than to any single query.
SUFFICIENCY_STRENGTH_FLOOR = 0.55
SUFFICIENCY_SUPPORT_FLOOR = 0.45


def assess_sufficiency(memories: list[RetrievedMemory]) -> dict[str, Any]:
    """Score whether retrieval found anything worth answering from.

    Distinct from relevance rank on purpose. Ranking answers "which of these is best",
    which is defined even when every candidate is junk; this answers "is there anything
    here at all", which is what a caller needs in order to decline. Models are
    demonstrably bad at making that call for themselves — abstention does not improve
    with scale, and reasoning fine-tuning measurably degrades it — so the memory layer
    computing it from its own score distribution is more trustworthy than asking the
    answering model to introspect.

    Cheap by design: mean/max of the first-pass scores, no LLM and no extra query.
    """
    scores = sorted((m.relevance_score for m in memories), reverse=True)
    strength = scores[0] if scores else 0.0
    support = sum(1 for s in scores if s >= SUFFICIENCY_SUPPORT_FLOOR)
    return {
        "evidence_strength": round(strength, 4),
        "supporting_memories": support,
        "retrieved": len(scores),
        "sufficient": bool(scores) and strength >= SUFFICIENCY_STRENGTH_FLOOR,
    }


def _reranker_config_from_settings() -> RerankerConfig:
    """Build RerankerConfig from application settings."""
    settings = get_settings()
    r = settings.retrieval.reranker
    return RerankerConfig(
        recency_weight=r.recency_weight,
        relevance_weight=r.relevance_weight,
        confidence_weight=r.confidence_weight,
    )


class MemoryRetriever(RetrievalAugmentersMixin, RetrievalExplainMixin):
    """Main entry point for memory retrieval. Coordinates classification, planning, retrieval, rerank, and formatting. Holistic: tenant-only."""

    def __init__(
        self,
        hippocampal: HippocampalStore,
        neocortical: NeocorticalStore,
        llm_client: LLMClient | None = None,
        working_memory: Any | None = None,
        dmn_store: Any | None = None,
        procedural_engine: Any | None = None,
        recall_floor_monitor: Any | None = None,
        recall_drift_ledger: Any | None = None,
        delete_generation_barrier: Any | None = None,
    ):
        self.classifier = QueryClassifier(llm_client)
        self.planner = RetrievalPlanner()
        self.retriever = HybridRetriever(hippocampal, neocortical)
        self.reranker = MemoryReranker(config=_reranker_config_from_settings())
        self.packet_builder = MemoryPacketBuilder()
        self.llm_client = llm_client
        self.working_memory = working_memory
        self.dmn_store = dmn_store
        self.procedural_engine = procedural_engine
        self.recall_floor_monitor = recall_floor_monitor
        self.recall_drift_ledger = recall_drift_ledger
        self.delete_generation_barrier = delete_generation_barrier
        from .associative_adapter import AssociativeResidualAdapter

        self.associative_adapter = AssociativeResidualAdapter()

        # --- Stage 1 & 2 LLM_INTERNAL Retrieval Helper (Multi-angle HyDE + Judged Delivery) ---
        self._hyde_generator = None
        settings = get_settings()

        if llm_client and (
            settings.features.hyde_retrieval_enabled
            or getattr(settings.features, "llm_multi_angle_expansion_enabled", True)
            or getattr(settings.features, "llm_judged_delivery_enabled", True)
        ):
            from .hyde import HyDEGenerator

            self._hyde_generator = HyDEGenerator(llm_client)

    @staticmethod
    def _apply_session_scope_restrictions(
        plan,
        *,
        source_session_id: str | None,
    ) -> None:
        """Restrict retrieval sources for session-scoped reads."""
        if not source_session_id:
            return
        kept_steps: list[RetrievalStep] = []
        idx_map: dict[int, int] = {}
        for old_idx, step in enumerate(plan.steps):
            if step.source in {RetrievalSource.VECTOR, RetrievalSource.CONSTRAINTS}:
                idx_map[old_idx] = len(kept_steps)
                kept_steps.append(step)
        kept_groups: list[list[int]] = []
        for group in plan.parallel_steps:
            new_group = [idx_map[i] for i in group if i in idx_map]
            if new_group:
                kept_groups.append(new_group)
        plan.steps = kept_steps
        plan.parallel_steps = kept_groups or (
            [[i for i in range(len(plan.steps))]] if plan.steps else []
        )

    @staticmethod
    def _inject_step_filters(
        plan,
        *,
        memory_types: list[str] | None,
        since: datetime | None,
        until: datetime | None,
        source_session_id: str | None,
        namespace: str | None = None,
    ) -> None:
        """Inject API-level filters into planned retrieval steps."""
        if not (memory_types or since or until or source_session_id or namespace):
            return
        for step in plan.steps:
            if memory_types and not step.memory_types:
                step.memory_types = memory_types
            if since or until or source_session_id or namespace:
                time_filter = step.time_filter or {}
                if since:
                    time_filter["since"] = since
                if until:
                    time_filter["until"] = until
                if source_session_id:
                    time_filter["source_session_id"] = source_session_id
                if namespace:
                    time_filter["namespace"] = namespace
                step.time_filter = time_filter

    async def _prepare_plan_and_embedding(
        self,
        tenant_id: str,
        query: str,
        *,
        recent_context: str | None = None,
        memory_types: list[str] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        user_timezone: str | None = None,
        source_session_id: str | None = None,
        namespace: str | None = None,
        fast_classify: bool = False,
    ) -> tuple[Any, list[float] | None]:
        """Classify, plan, filter, and embed the query concurrently."""
        try:
            classify_coro = self.classifier.classify(
                query, recent_context=recent_context, fast_only=fast_classify
            )
        except TypeError:
            classify_coro = self.classifier.classify(query, recent_context=recent_context)

        analysis, emb_result = await asyncio.gather(
            classify_coro,
            self.retriever.hippocampal.embeddings.embed(query),
        )
        if user_timezone is not None:
            analysis.user_timezone = user_timezone
        plan = self.planner.plan(analysis)
        self._apply_session_scope_restrictions(plan, source_session_id=source_session_id)
        self._inject_step_filters(
            plan,
            memory_types=memory_types,
            since=since,
            until=until,
            source_session_id=source_session_id,
            namespace=namespace,
        )

        query_embedding = emb_result.embedding if plan.steps else None
        return plan, query_embedding

    async def _resolve_supersession_window(
        self,
        candidates: list[RetrievedMemory],
        *,
        include_pending: bool,
    ) -> list[RetrievedMemory]:
        """Resolve backward supersedes_id and forward superseded_by_id links in retrieval window."""
        if not candidates:
            return candidates
        has_supersession = any(
            getattr(getattr(c, "record", None), "supersedes_id", None) is not None
            or bool(
                (getattr(getattr(c, "record", None), "metadata", None) or {}).get(
                    "superseded_by_id"
                )
            )
            for c in candidates
        )
        if not has_supersession:
            return candidates

        working_list = list(candidates)
        by_id: dict[str, RetrievedMemory] = {
            str(c.record.id): c for c in working_list if getattr(c, "record", None) is not None
        }

        store = getattr(self.retriever.hippocampal, "store", None)
        if store is not None and hasattr(store, "get_by_ids_batch"):
            frontier = list(working_list)
            for _ in range(4):
                missing_ids: list[UUID] = []
                seen_missing: set[str] = set()
                for c in frontier:
                    rec = getattr(c, "record", None)
                    if rec is None:
                        continue
                    sid = (getattr(rec, "metadata", None) or {}).get("superseded_by_id")
                    if not sid:
                        continue
                    sid_str = str(sid).strip()
                    if sid_str and sid_str not in by_id and sid_str not in seen_missing:
                        try:
                            missing_ids.append(UUID(sid_str))
                            seen_missing.add(sid_str)
                        except ValueError:
                            pass
                if not missing_ids:
                    break
                try:
                    fetched = await store.get_by_ids_batch(missing_ids)
                except Exception:
                    break
                next_frontier: list[RetrievedMemory] = []
                for rec in fetched or ():
                    raw_st = getattr(rec, "status", None)
                    st_val = str(getattr(raw_st, "value", raw_st) or "").strip().lower()
                    if st_val != "active":
                        continue
                    wrapped = RetrievedMemory(
                        record=rec,
                        relevance_score=0.0,
                        retrieval_source="supersession_replacement",
                    )
                    if _is_hidden_tombstone(wrapped):
                        continue
                    if not include_pending and _is_quarantined(wrapped):
                        continue
                    rid = str(rec.id)
                    if rid not in by_id:
                        by_id[rid] = wrapped
                        working_list.append(wrapped)
                        next_frontier.append(wrapped)
                frontier = next_frontier
                if not frontier:
                    break

        def _is_eligible_successor(m: RetrievedMemory) -> bool:
            return (not _is_hidden_tombstone(m)) and (include_pending or not _is_quarantined(m))

        edges: dict[str, str] = {}
        for rid, cand in by_id.items():
            rec = getattr(cand, "record", None)
            if rec is None:
                continue
            meta = getattr(rec, "metadata", None) or {}
            fwd = meta.get("superseded_by_id")
            if fwd:
                fwd_id = str(fwd).strip()
                if fwd_id != rid and fwd_id in by_id and _is_eligible_successor(by_id[fwd_id]):
                    edges[rid] = fwd_id
            sup_old = getattr(rec, "supersedes_id", None)
            if sup_old is not None:
                old_id = str(sup_old).strip()
                if old_id != rid and old_id in by_id and _is_eligible_successor(cand):
                    edges.setdefault(old_id, rid)

        if not edges:
            return working_list

        for old_id in list(edges.keys()):
            curr = old_id
            visited: set[str] = {curr}
            chain_ancestors: list[str] = [curr]
            for _ in range(8):
                nxt = edges.get(curr)
                if not nxt or nxt in visited:
                    break
                visited.add(nxt)
                curr = nxt
                if nxt in edges:
                    chain_ancestors.append(nxt)
            term_id = curr
            if term_id == old_id or term_id not in by_id or old_id not in by_id:
                continue

            old_cand = by_id[old_id]
            term_cand = by_id[term_id]
            inherited = round(old_cand.relevance_score * 0.98, 4)
            if old_cand.relevance_score >= 0.55:
                inherited = max(inherited, 0.62)
            term_cand.relevance_score = max(term_cand.relevance_score, inherited)

            term_meta = dict(getattr(term_cand.record, "metadata", None) or {})
            term_meta["_supersession_floor"] = max(
                float(term_meta.get("_supersession_floor") or 0.0), inherited
            )
            term_meta["supersedes_resolved_from"] = old_id

            existing_prov = list(term_meta.get("correction_provenance") or [])
            seen_prov_ids = {
                str(p.get("superseded_id"))
                for p in existing_prov
                if isinstance(p, dict) and p.get("superseded_id")
            }
            prov_obj = getattr(term_cand.record, "provenance", None)
            prov_src = getattr(prov_obj, "source", "") if prov_obj is not None else ""
            prov_src_str = str(getattr(prov_src, "value", prov_src) or "")
            for anc_id in chain_ancestors:
                if anc_id == term_id or anc_id in seen_prov_ids or anc_id not in by_id:
                    continue
                anc_rec = by_id[anc_id].record
                anc_meta = getattr(anc_rec, "metadata", None) or {}
                existing_prov.append(
                    {
                        "superseded_id": str(anc_id),
                        "superseded_claim_excerpt": str(getattr(anc_rec, "text", "") or "")[:160],
                        "superseded_at": str(anc_meta.get("superseded_at") or ""),
                        "corrector": str(term_meta.get("corrector") or prov_src_str),
                        "rationale": str(
                            term_meta.get("correction_rationale")
                            or term_meta.get("rationale")
                            or ""
                        ),
                    }
                )
                seen_prov_ids.add(str(anc_id))
            if existing_prov:
                term_meta["correction_provenance"] = existing_prov
            term_cand.record.metadata = term_meta

            old_meta = dict(getattr(old_cand.record, "metadata", None) or {})
            old_meta["tombstone_hidden"] = True
            old_meta["superseded_in_window_by"] = term_id
            old_cand.record.metadata = old_meta

        return working_list

    async def retrieve(
        self,
        tenant_id: str,
        query: str,
        max_results: int = 20,
        context_filter: list[str] | None = None,
        recent_context: str | None = None,
        return_packet: bool = True,
        memory_types: list[str] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        user_timezone: str | None = None,
        source_session_id: str | None = None,
        working_memory_scope_id: str | None = None,
        namespace: str | None = None,
        skip_llm_probing: bool = False,
        target_model: str | None = None,
        include_pending: bool = False,
        record_access: bool | None = None,
        filters: dict[str, Any] | None = None,
    ) -> MemoryPacket:
        """Retrieve relevant memories across all Whole-Brain pathways. Holistic: tenant-only."""
        _del_barrier = getattr(self, "delete_generation_barrier", None)
        read_start_gen = (
            int(_del_barrier.current_generation(tenant_id)) if _del_barrier is not None else 0
        )
        clean_filters = dict(filters) if filters else None
        include_from_filters = (
            bool(clean_filters.pop("include_pending", False)) if clean_filters else False
        )
        effective_include_pending = bool(include_pending or include_from_filters)
        raw_rec_access = clean_filters.pop("record_access", None) if clean_filters else None
        effective_record_access = (
            record_access
            if record_access is not None
            else (bool(raw_rec_access) if raw_rec_access is not None else None)
        )
        should_record_access = (
            bool(effective_record_access)
            if effective_record_access is not None
            else (not effective_include_pending)
        )
        settings = get_settings()
        wm_exec_slice: dict[str, Any] = {}
        conditioned_query = query
        effective_recent_context = recent_context
        wm_scope = working_memory_scope_id or source_session_id
        if (
            self.working_memory is not None
            and getattr(settings.features, "working_memory_context_binding_enabled", True)
            and hasattr(self.working_memory, "condition_query")
        ):
            try:
                (
                    conditioned_query,
                    wm_recent_ctx,
                    wm_exec_slice,
                ) = await self.working_memory.condition_query(tenant_id, query, scope_id=wm_scope)
                if effective_recent_context is None and wm_recent_ctx:
                    effective_recent_context = wm_recent_ctx
            except Exception as exc_wm:
                _logger.debug("working_memory_condition_failed", error=str(exc_wm))

        routing_intent = "single_hop"
        is_cognitive_cue = False
        try:
            from ..core.laya_system1 import LayaSystem1Engine

            routing = LayaSystem1Engine.classify_query_routing(query)
            routing_intent = routing.intent
            is_cognitive_cue = routing.is_cognitive_cue
        except Exception:
            pass

        # LayaSystem1 + fast NER + regex time_reference + Planner VECTOR.top_k>=18
        # avoids a serial ~650ms LLM classify call and preserves KV-prefix cache slots.
        fast_classify = True
        hyde_enabled = bool(
            self._hyde_generator
            and (
                settings.features.hyde_retrieval_enabled
                or getattr(settings.features, "llm_multi_angle_expansion_enabled", True)
            )
        )
        use_multi_angle = bool(
            getattr(settings.features, "llm_multi_angle_expansion_enabled", True)
        )

        hyde_expand_task: asyncio.Task[Any] | None = None
        dmn_task: asyncio.Task[Any] | None = None
        proc_task: asyncio.Task[Any] | None = None

        try:
            if (
                hyde_enabled
                and use_multi_angle
                and not skip_llm_probing
                and (is_cognitive_cue or routing_intent != "single_hop")
                and hasattr(self._hyde_generator, "expand_multi_angle_queries")
            ):
                assert self._hyde_generator is not None
                hyde_expand_task = asyncio.create_task(
                    self._hyde_generator.expand_multi_angle_queries(
                        query,
                        is_cognitive=is_cognitive_cue,
                        routing_intent=routing_intent,
                    )
                )

            if self.dmn_store is not None and getattr(
                settings.features, "conway_hierarchy_enabled", True
            ):
                dmn_store_ref = self.dmn_store

                async def _safe_dmn() -> list[str]:
                    try:
                        return await dmn_store_ref.get_formatted_profiles(tenant_id, query) or []
                    except Exception:
                        return []

                dmn_task = asyncio.create_task(_safe_dmn())

            plan, query_embedding = await self._prepare_plan_and_embedding(
                tenant_id,
                conditioned_query,
                recent_context=effective_recent_context,
                memory_types=memory_types,
                since=since,
                until=until,
                user_timezone=user_timezone,
                source_session_id=source_session_id,
                namespace=namespace,
                fast_classify=fast_classify,
            )

            # Neuromodulatory Gain (ACh retrieval mode + LC-NE exploration breadth)
            ce_temperature = 1.0
            ppr_damping = 0.82
            neuro_dict: dict[str, Any] = {}
            if getattr(settings.features, "neuromodulation_enabled", True):
                try:
                    from ..memory.neuromodulation import NeuromodulatoryController

                    nstate = NeuromodulatoryController.for_read(
                        query,
                        routing_intent=routing_intent,
                        is_cognitive_cue=is_cognitive_cue,
                        recent_context=effective_recent_context,
                    )
                    ce_temperature = nstate.cross_encoder_temperature
                    ppr_damping = nstate.ppr_damping
                    neuro_dict = {
                        "ach_mode": nstate.ach_mode,
                        "ne_arousal_gain": nstate.ne_arousal_gain,
                        "candidate_pool": nstate.recommended_candidate_pool,
                    }
                except Exception:
                    pass

            if self.procedural_engine is not None and getattr(
                settings.features, "procedural_rpe_enabled", True
            ):
                proc_engine_ref = self.procedural_engine

                async def _safe_proc() -> list[str]:
                    try:
                        skills = await proc_engine_ref.retrieve_skills(
                            tenant_id, query, query_embedding=query_embedding, top_k=3
                        )
                        return [s.format_playbook_line() for s in skills] if skills else []
                    except Exception:
                        return []

                proc_task = asyncio.create_task(_safe_proc())

            # Execute Dense/Plan + Dentate Gyrus Sparse BM25 + CA3 Hypergraph PPR concurrently
            coros: list[Any] = [
                self.retriever.retrieve(
                    tenant_id,
                    plan,
                    context_filter=context_filter,
                    query_embedding=query_embedding,
                    track_access=False,
                    skip_contiguity=True,
                )
            ]
            run_bm25 = bool(getattr(settings.features, "sparse_bm25_enabled", True))
            run_ppr = bool(
                getattr(settings.features, "hypergraph_ppr_enabled", True) and not source_session_id
            )
            use_aug_timeouts = bool(getattr(settings.features, "retrieval_timeouts_enabled", True))
            raw_step_ms = float(getattr(settings.retrieval, "default_step_timeout_ms", 3000))
            aug_timeout_s = 2.5 if raw_step_ms == 800.0 else max(0.5, raw_step_ms / 1000.0)

            aug_status: dict[str, str] = {}

            async def _guard_aug(coro: Any, label: str) -> list[RetrievedMemory]:
                if not use_aug_timeouts:
                    try:
                        res = await coro
                        aug_status[label] = "ok"
                        return res
                    except Exception:
                        aug_status[label] = "failed"
                        return []
                try:
                    res = await asyncio.wait_for(coro, timeout=aug_timeout_s)
                    aug_status[label] = "ok"
                    return res
                except TimeoutError:
                    aug_status[label] = "timeout"
                    _logger.info(
                        "retrieval_augmenter_timeout",
                        extra={"source": label, "timeout_s": aug_timeout_s},
                    )
                    return []
                except Exception:
                    aug_status[label] = "failed"
                    return []

            if run_bm25:
                coros.append(
                    _guard_aug(
                        self._sparse_bm25_augment(
                            tenant_id,
                            query,
                            top_k=20,
                            context_filter=context_filter,
                            memory_types=memory_types,
                            since=since,
                            until=until,
                            source_session_id=source_session_id,
                            namespace=namespace,
                            keep_proustian=is_cognitive_cue,
                        ),
                        "sparse_bm25",
                    )
                )
            if run_ppr:
                coros.append(
                    _guard_aug(
                        self._hypergraph_ppr_augment(
                            tenant_id,
                            query,
                            getattr(plan.analysis, "entities", None),
                            damping=ppr_damping,
                            memory_types=memory_types,
                            source_session_id=source_session_id,
                            namespace=namespace,
                        ),
                        "hypergraph_ppr",
                    )
                )

            parallel_out = await asyncio.gather(*coros)
            raw_results: list[RetrievedMemory] = parallel_out[0]
            _floor_mon = getattr(self, "recall_floor_monitor", None)
            initial_raw_results: list[RetrievedMemory] = (
                list(raw_results) if _floor_mon is not None else []
            )
            facts_raw_count = sum(1 for r in raw_results if r.retrieval_source == "facts")
            vector_raw_count = sum(1 for r in raw_results if r.retrieval_source == "vector")
            prospective_raw_count = sum(
                1 for r in raw_results if r.retrieval_source == "prospective_parent"
            )
            had_prospective_cues = any(
                (r.record.metadata or {}).get("is_prospective_index")
                and not (r.record.metadata or {}).get("dmn_prospective")
                for r in raw_results
            )
            extra_result_lists: list[list[RetrievedMemory]] = []
            bm25_hits: list[RetrievedMemory] = []
            ppr_hits: list[RetrievedMemory] = []
            idx_cursor = 1
            if run_bm25:
                bm25_hits = parallel_out[idx_cursor]
                idx_cursor += 1
                if bm25_hits:
                    extra_result_lists.append(bm25_hits)
            if run_ppr:
                ppr_hits = parallel_out[idx_cursor]
                if ppr_hits:
                    extra_result_lists.append(ppr_hits)

            q_low = (query or "").lower()
            hyde_hit_ids: set[str] = set()
            angle_lists: list[list[RetrievedMemory]] = [raw_results]
            if hyde_enabled and not skip_llm_probing:
                skip_hyde_gate = False
                if routing_intent == "single_hop" and not is_cognitive_cue:
                    has_list_cue = any(cue in q_low for cue in _SINGLE_HOP_LIST_CUES)
                    if not has_list_cue:
                        stage1_all = raw_results + [m for rl in extra_result_lists for m in rl]
                        top_rel = max((m.relevance_score for m in stage1_all), default=0.0)
                        top_vec_rel = max(
                            (
                                m.relevance_score
                                for m in raw_results
                                if m.retrieval_source == "vector"
                            ),
                            default=0.0,
                        )
                        raw_ids = {str(m.record.id) for m in raw_results}
                        bm25_ids = {str(m.record.id) for m in bm25_hits}
                        overlap_ok = bool(raw_ids & bm25_ids) or top_vec_rel >= 0.75
                        if top_rel >= 0.74 and top_vec_rel >= 0.69 and overlap_ok:
                            top4 = sorted(
                                stage1_all, key=lambda m: m.relevance_score, reverse=True
                            )[:4]
                            top4_text = " ".join(
                                str(getattr(m.record, "text", "") or "") for m in top4
                            ).lower()
                            if (
                                _all_anchors_in_text(query, top4_text)
                                and _content_word_coverage(query, top4_text) >= 0.80
                            ):
                                skip_hyde_gate = True

                if not skip_hyde_gate:
                    pre_hypos: list[str] | None = None
                    if hyde_expand_task is not None:
                        try:
                            pre_hypos = await hyde_expand_task
                        except Exception:
                            pre_hypos = None
                    try:
                        hyde_result_lists = await self._hyde_augment(
                            tenant_id,
                            query,
                            plan,
                            context_filter,
                            run_bm25=run_bm25,
                            run_ppr=run_ppr,
                            ppr_damping=ppr_damping,
                            memory_types=memory_types,
                            source_session_id=source_session_id,
                            namespace=namespace,
                            precomputed_hypos=pre_hypos if pre_hypos else None,
                        )
                    except TypeError:
                        hyde_result_lists = await self._hyde_augment(
                            tenant_id,
                            query,
                            plan,
                            context_filter,
                            run_bm25=run_bm25,
                            run_ppr=run_ppr,
                            ppr_damping=ppr_damping,
                            memory_types=memory_types,
                            source_session_id=source_session_id,
                            namespace=namespace,
                        )
                    for rl in hyde_result_lists:
                        if rl:
                            extra_result_lists.append(rl)
                            angle_lists.append(rl)
                            for r in rl:
                                hyde_hit_ids.add(str(r.record.id))

            # Speaker Persona-Profile Augmentation for common-sense / hypothetical queries
            if routing_intent == "common_sense":
                persona_hits = await self._persona_profile_augment(
                    tenant_id, query, plan, context_filter
                )
                if persona_hits:
                    extra_result_lists.append(persona_hits)
                    angle_lists.append(persona_hits)

            # ACC Feeling-of-Knowing Iterative Recollection (fallback when Stage-2 judged delivery is off)
            judged_delivery_on = bool(
                getattr(settings.features, "llm_judged_delivery_enabled", True)
                and self._hyde_generator is not None
            )
            if (
                not skip_llm_probing
                and not judged_delivery_on
                and not is_cognitive_cue
                and getattr(settings.features, "multi_hop_recollection_enabled", True)
                and self._hyde_generator is not None
                and (raw_results or extra_result_lists)
            ):
                acc_enabled = bool(getattr(settings.features, "acc_iterative_loop_enabled", True))
                max_hops = 2 if (acc_enabled and routing_intent == "multi_hop") else 1
                seed_pool = list(raw_results)
                for rl in extra_result_lists[:2]:
                    seed_pool.extend(rl[:6])
                seen_subq: set[str] = set()
                for _hop in range(max_hops):
                    snippets = [
                        str(getattr(r.record, "text", "") or "").strip()
                        for r in seed_pool[:14]
                        if getattr(r.record, "text", None)
                    ]
                    if not snippets:
                        break
                    bridge_q = await self._hyde_generator.generate_bridge_query(query, snippets)
                    if not bridge_q or bridge_q.lower() in seen_subq:
                        break
                    seen_subq.add(bridge_q.lower())
                    try:
                        emb = await self.retriever.hippocampal.embeddings.embed(bridge_q)
                        hop_dense = await self.retriever.retrieve(
                            tenant_id,
                            plan,
                            context_filter=context_filter,
                            query_embedding=emb.embedding,
                            skip_expansion=True,
                            track_access=False,
                            skip_contiguity=True,
                        )
                        if hop_dense:
                            extra_result_lists.append(hop_dense)
                            seed_pool = hop_dense[:6] + seed_pool
                        if run_bm25:
                            hop_lex = await self._sparse_bm25_augment(
                                tenant_id,
                                bridge_q,
                                top_k=10,
                                context_filter=context_filter,
                                source_session_id=source_session_id,
                            )
                            if hop_lex:
                                extra_result_lists.append(hop_lex)
                    except Exception as exc:
                        _logger.debug("acc_hop_failed", error=str(exc))
                        break

            if extra_result_lists:
                # Track multi-pathway Synaptic Co-Activation across all parallel prongs
                source_tracker: dict[str, set[str]] = {}
                for r in raw_results:
                    source_tracker.setdefault(str(r.record.id), set()).add(r.retrieval_source)
                for rl in extra_result_lists:
                    for r in rl:
                        source_tracker.setdefault(str(r.record.id), set()).add(r.retrieval_source)

                main_dicts = [{"id": str(r.record.id), "mem": r} for r in raw_results]
                all_lists = [main_dicts] + [
                    [{"id": str(r.record.id), "mem": r} for r in rl] for rl in extra_result_lists
                ]
                merged = rrf_merge(all_lists, k=60)
                seen_ids: set[str] = set()
                deduped_results: list[RetrievedMemory] = []
                for item in merged:
                    rid = item["id"]
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        mem: RetrievedMemory = item["mem"]
                        rank = len(deduped_results)
                        srcs = source_tracker.get(rid, {mem.retrieval_source})
                        meta = dict(mem.record.metadata or {})
                        if len(srcs) > 1:
                            meta["_converging_sources"] = sorted(srcs)
                            meta["_coactivation_count"] = len(srcs)
                            # Synaptic co-activation resonance bonus
                            mem.relevance_score = min(
                                0.97, mem.relevance_score + 0.06 * (len(srcs) - 1)
                            )
                        if rank < 12 and (is_cognitive_cue or rid in hyde_hit_ids or rank < 8):
                            rrf_floor = max(0.55, 0.84 - 0.018 * rank)
                            if mem.relevance_score < rrf_floor:
                                mem.relevance_score = rrf_floor
                        if is_cognitive_cue and rid in hyde_hit_ids:
                            meta["_hyde_promoted"] = True
                        mem.record.metadata = meta
                        deduped_results.append(mem)
                raw_results = deduped_results
                if len(angle_lists) >= 2:
                    self._apply_entity_bridge_boost(raw_results, angle_lists, query)

            # Resolve Grounded Proustian Cue Pointers -> verbatim parent episodes
            if getattr(settings.features, "conway_hierarchy_enabled", True) and raw_results:
                raw_results = await self._resolve_proustian_and_conway_parents(
                    raw_results, is_cognitive_cue=is_cognitive_cue
                )

            # Post-merge ±2 conversational pair contiguity across all prongs (HyDE/BM25/PPR/Proustian)
            if (
                getattr(settings.features, "temporal_contiguity_enabled", True)
                and raw_results
                and not memory_types
            ):
                raw_results = await self._expand_post_merge_contiguity(
                    tenant_id,
                    raw_results,
                    k=2,
                    max_seeds=8 if is_cognitive_cue else 6,
                )

            raw_results = drop_graph_results(
                raw_results, enabled=not settings.features.graph_results_in_packet
            )

            if self.working_memory is not None and getattr(
                settings.features, "working_memory_context_binding_enabled", True
            ):
                raw_results = await self._overlay_working_memory(
                    tenant_id, conditioned_query, raw_results, source_session_id=wm_scope
                )

            # System-1 Query-Side Associative Residual Adapter (zero-LLM cue-trigger bridging)
            assoc_meta: dict[str, Any] = {}
            assoc_hits: list[RetrievedMemory] = []
            assoc_attempted = False
            assoc_failed = False
            assoc_adapter = getattr(self, "associative_adapter", None)
            if assoc_adapter is not None and query_embedding is not None:
                assoc_attempted = True
                try:
                    assoc_hits, assoc_meta = await assoc_adapter.augment_and_rescore(
                        store=getattr(self.retriever.hippocampal, "store", None),
                        tenant_id=tenant_id,
                        query_embedding=query_embedding,
                        candidates=raw_results,
                        context_filter=context_filter,
                        namespace=namespace,
                        source_session_id=source_session_id,
                        memory_types=memory_types,
                        top_k=12 if is_cognitive_cue else 8,
                    )
                    if assoc_hits:
                        existing_r_ids = {str(r.record.id) for r in raw_results}
                        for ah in assoc_hits:
                            if str(ah.record.id) not in existing_r_ids:
                                existing_r_ids.add(str(ah.record.id))
                                raw_results.append(ah)
                except Exception as exc_assoc:
                    assoc_failed = True
                    _logger.debug("associative_adapter_failed", error=str(exc_assoc))

            # Recurrent CA3-PFC Session Inhibition-of-Return (IOR) Enumerative Multi-Hop Loop
            if not skip_llm_probing and routing_intent == "multi_hop" and not source_session_id:
                raw_results = await self._session_ior_multihop_probe(
                    tenant_id,
                    query,
                    raw_results,
                    context_filter=context_filter,
                    namespace=namespace,
                    memory_types=memory_types,
                )

            # Enforce explicit caller filters across all merged pathways
            # (including facts, working-memory overlay, Conway parents, and PPR/BM25).
            if namespace:
                ns_tag = f"ns:{namespace}"
                raw_results = [
                    r
                    for r in raw_results
                    if getattr(r.record, "namespace", None) == namespace
                    or ns_tag in (getattr(r.record, "context_tags", None) or [])
                ]
            if memory_types:
                allowed_types = {
                    str(mt.value if hasattr(mt, "value") else mt).lower() for mt in memory_types
                }
                raw_results = [
                    r
                    for r in raw_results
                    if str(
                        r.record.type.value if hasattr(r.record.type, "value") else r.record.type
                    ).lower()
                    in allowed_types
                ]
            if since is not None or until is not None:
                from ..storage.utils import naive_utc

                since_utc = naive_utc(since)
                until_utc = naive_utc(until)
                filtered_time: list[RetrievedMemory] = []
                for r in raw_results:
                    rec_ts = naive_utc(getattr(r.record, "timestamp", None))
                    if rec_ts is None:
                        continue
                    if since_utc is not None and rec_ts < since_utc:
                        continue
                    if until_utc is not None and rec_ts > until_utc:
                        continue
                    filtered_time.append(r)
                raw_results = filtered_time

            raw_results = await self._resolve_supersession_window(
                raw_results, include_pending=effective_include_pending
            )

            # Pre-resolution quarantine & tombstone filter: exclude tombstones and
            # pending / unverified / quarantined traces before reranking, sufficiency,
            # and packet building.
            total_raw_candidates = len(raw_results)
            non_tombstone_results: list[RetrievedMemory] = []
            tombstones_hidden = 0
            for cand in raw_results:
                c_meta = getattr(cand.record, "metadata", None) or {}
                if c_meta.get("dmn_prospective") or str(
                    getattr(cand.record, "key", "") or ""
                ).startswith("prospective_dmn:"):
                    raw_st = getattr(cand.record, "status", "active")
                    st_val = str(getattr(raw_st, "value", raw_st) or "active").strip().lower()
                    if st_val != "active" or c_meta.get("prospective_consumed"):
                        tombstones_hidden += 1
                        continue
                    insight_txt = str(
                        c_meta.get("insight_summary") or cand.record.text or ""
                    ).strip()
                    if insight_txt and insight_txt != cand.record.text:
                        cand.record.text = insight_txt
                if _is_hidden_tombstone(cand):
                    tombstones_hidden += 1
                else:
                    non_tombstone_results.append(cand)

            quarantined_candidates: list[RetrievedMemory] = []
            if not effective_include_pending:
                active_candidates: list[RetrievedMemory] = []
                for cand in non_tombstone_results:
                    if _is_quarantined(cand):
                        quarantined_candidates.append(cand)
                    else:
                        active_candidates.append(cand)
                raw_results = active_candidates
            else:
                active_candidates = list(non_tombstone_results)
                raw_results = active_candidates

            _stamp_in_batch_addressability(raw_results)

            # Rerank a wider pool so Neocortical facts/constraints never starve Hippocampal episodes,
            # modulated by LC-NE recommended_candidate_pool, then run Stage-2 Judged Delivery.
            neuro_pool = int(neuro_dict.get("candidate_pool") or 45)
            wide_cap = max(max_results + 25, neuro_pool, 45)
            skip_ce_fast = False
            if skip_llm_probing:
                try:
                    ce_enabled = bool(
                        getattr(get_settings().features, "cross_encoder_enabled", True)
                    )
                    if not ce_enabled:
                        skip_ce_fast = True
                    else:
                        from .cross_encoder import get_cross_encoder

                        ce_inst = get_cross_encoder()
                        ce_inst._ensure_loaded()
                        skip_ce_fast = ce_inst.device == "cpu"
                except Exception:
                    skip_ce_fast = False
            try:
                wide_reranked = await self.reranker.rerank(
                    raw_results,
                    query,
                    max_results=wide_cap,
                    ce_temperature=ce_temperature,
                    skip_cross_encoder=skip_ce_fast,
                )
            except TypeError:
                wide_reranked = await self.reranker.rerank(
                    raw_results, query, max_results=wide_cap, ce_temperature=ce_temperature
                )

            if any(
                (getattr(getattr(m, "record", None), "metadata", None) or {}).get(
                    "_supersession_floor"
                )
                is not None
                for m in raw_results
            ):
                wide_ids = {
                    str(m.record.id)
                    for m in wide_reranked
                    if getattr(m, "record", None) is not None
                }
                for m in raw_results:
                    rec = getattr(m, "record", None)
                    if rec is None:
                        continue
                    floor_val = (getattr(rec, "metadata", None) or {}).get("_supersession_floor")
                    if floor_val is not None:
                        m.relevance_score = max(m.relevance_score, float(floor_val))
                        if str(rec.id) not in wide_ids:
                            wide_reranked.append(m)
                            wide_ids.add(str(rec.id))
                for m in wide_reranked:
                    rec = getattr(m, "record", None)
                    if rec is not None:
                        floor_val = (getattr(rec, "metadata", None) or {}).get(
                            "_supersession_floor"
                        )
                        if floor_val is not None:
                            m.relevance_score = max(m.relevance_score, float(floor_val))
                wide_reranked.sort(key=lambda m: getattr(m, "relevance_score", 0.0), reverse=True)

            def _is_chapter_gist_mem(m: RetrievedMemory) -> bool:
                rmeta = m.record.metadata or {}
                txt = str(m.record.text or "")
                return bool(
                    rmeta.get("conway_tier") == "chapter_gist" or txt.startswith("[Chapter Summary")
                )

            def _is_raw_dialogue_dump_gist(m: RetrievedMemory) -> bool:
                txt = str(m.record.text or "")
                return txt.startswith("[Chapter Summary") and "] Session dialogue (" in txt

            llm_grounding_info: dict[str, Any] = {}
            if (
                not skip_llm_probing
                and judged_delivery_on
                and self._hyde_generator is not None
                and hasattr(self._hyde_generator, "evaluate_candidates_and_grounding")
                and len(wide_reranked) >= 2
            ):
                try:
                    stage2_bypassed = False
                    ce_top0 = float((wide_reranked[0].record.metadata or {}).get("_ce_score", 0.0))
                    ce_top4 = (
                        float((wide_reranked[4].record.metadata or {}).get("_ce_score", 0.0))
                        if len(wide_reranked) >= 5
                        else 0.0
                    )
                    if (
                        not is_cognitive_cue
                        and routing_intent in ("single_hop", "preference_lookup", "identity_lookup")
                        and not any(cue in q_low for cue in _STAGE2_LIST_CUES)
                        and len(wide_reranked) >= 1
                        and ce_top0 >= 0.70
                        and (len(wide_reranked) < 5 or (ce_top0 - ce_top4) >= 0.16)
                    ):
                        from .reality_monitor import CA1RealityMonitor

                        rm_report = CA1RealityMonitor.inspect(query, wide_reranked[:8])
                        top0_text = str(getattr(wide_reranked[0].record, "text", "") or "").lower()
                        if (
                            not rm_report.has_mismatch
                            and _all_anchors_in_text(query, top0_text)
                            and _content_word_coverage(query, top0_text) >= 0.75
                        ):
                            llm_grounding_info = {
                                "grounding": "supported",
                                "swap_note": "",
                                "selected_count": 1,
                            }
                            stage2_bypassed = True

                    if not stage2_bypassed:
                        # Keep full 36-candidate pool on Cognitive so distant cue turns at rank 25..36
                        # are never truncated before Stage-2 LLM selection.
                        max_eval = (
                            36
                            if is_cognitive_cue
                            else (24 if routing_intent == "single_hop" else 32)
                        )
                        eval_pool: list[tuple[int, RetrievedMemory]] = []
                        eval_gist_count = 0
                        for idx_w, m in enumerate(wide_reranked):
                            if (m.record.metadata or {}).get("proustian_cue_pointer"):
                                continue
                            if _is_raw_dialogue_dump_gist(m):
                                continue
                            if _is_chapter_gist_mem(m):
                                if eval_gist_count >= 2:
                                    continue
                                eval_gist_count += 1
                            eval_pool.append((idx_w, m))
                            if len(eval_pool) >= max_eval:
                                break
                        cand_lines: list[str] = []
                        for _, m in eval_pool:
                            rmeta = m.record.metadata or {}
                            said = (
                                m.record.timestamp.strftime("%Y-%m-%d")
                                if hasattr(m.record.timestamp, "strftime")
                                else ""
                            )
                            ev_d = str(
                                rmeta.get("event_date_display") or rmeta.get("event_date") or ""
                            )[:72]
                            d_hdr = (
                                f"[{said}, refers to {ev_d}] "
                                if (said and ev_d and ev_d != said)
                                else (f"[{said}] " if said else "")
                            )
                            spk = str(rmeta.get("speaker") or "").strip()
                            txt = str(m.record.text or "").strip()
                            s_hdr = f"{spk}: " if spk and not txt.startswith(f"{spk}:") else ""
                            cand_lines.append(f"{d_hdr}{s_hdr}{txt}")

                        try:
                            jd_res = await self._hyde_generator.evaluate_candidates_and_grounding(
                                query,
                                cand_lines,
                                is_cognitive=is_cognitive_cue,
                                routing_intent=routing_intent,
                                max_candidates=max_eval,
                            )
                        except TypeError:
                            jd_res = await self._hyde_generator.evaluate_candidates_and_grounding(
                                query,
                                cand_lines,
                                is_cognitive=is_cognitive_cue,
                                routing_intent=routing_intent,
                            )
                        if jd_res:
                            llm_grounding_info = {
                                "grounding": jd_res.get("grounding", ""),
                                "swap_note": jd_res.get("swap_note", ""),
                                "selected_count": len(jd_res.get("selected_indices") or []),
                            }
                            sel_local = jd_res.get("selected_indices") or []
                            chosen_orig_indices = [
                                eval_pool[c][0] for c in sel_local if 0 <= c < len(eval_pool)
                            ]
                            chosen_orig_set = set(chosen_orig_indices)
                            promoted_sel: list[RetrievedMemory] = []
                            for rank_i, orig_i in enumerate(chosen_orig_indices):
                                m = wide_reranked[orig_i]
                                m.relevance_score = max(m.relevance_score, 0.99 - 0.008 * rank_i)
                                m_meta = dict(m.record.metadata or {})
                                m_meta["_llm_selected"] = True
                                if is_cognitive_cue:
                                    m_meta["_hyde_promoted"] = True
                                m.record.metadata = m_meta
                                promoted_sel.append(m)

                            # Optional targeted 2nd-hop bridge fetch when Stage-2 spots an unresolved reference
                            bridge_q = str(jd_res.get("bridge_query") or "").strip()
                            bridge_added: list[RetrievedMemory] = []
                            if bridge_q and not source_session_id:
                                try:
                                    from .planner import (
                                        RetrievalPlan,
                                        RetrievalSource,
                                        RetrievalStep,
                                    )

                                    b_plan = RetrievalPlan(
                                        query=bridge_q,
                                        analysis=plan.analysis,
                                        steps=[
                                            RetrievalStep(
                                                source=RetrievalSource.VECTOR,
                                                query=bridge_q,
                                                top_k=12,
                                                priority=1,
                                                timeout_ms=5000,
                                            )
                                        ],
                                        parallel_steps=[[0]],
                                        total_timeout_ms=8000,
                                        max_results=12,
                                    )

                                    async def _run_b_dense() -> list[RetrievedMemory]:
                                        b_emb = await self.retriever.hippocampal.embeddings.embed(
                                            bridge_q
                                        )
                                        return await self.retriever.retrieve(
                                            tenant_id,
                                            b_plan,
                                            context_filter=context_filter,
                                            query_embedding=b_emb.embedding,
                                            skip_expansion=True,
                                            track_access=False,
                                            skip_contiguity=True,
                                        )

                                    async def _run_b_lex() -> list[RetrievedMemory]:
                                        if not run_bm25:
                                            return []
                                        return await self._sparse_bm25_augment(
                                            tenant_id,
                                            bridge_q,
                                            top_k=8,
                                            context_filter=context_filter,
                                            memory_types=memory_types,
                                        )

                                    b_dense, b_lex = await asyncio.gather(
                                        _run_b_dense(), _run_b_lex()
                                    )
                                    existing_w_ids = {str(x.record.id) for x in wide_reranked}
                                    for bm in b_dense[:4] + b_lex[:3]:
                                        bid = str(bm.record.id)
                                        if bid not in existing_w_ids and not _is_chapter_gist_mem(
                                            bm
                                        ):
                                            existing_w_ids.add(bid)
                                            bm.relevance_score = max(bm.relevance_score, 0.91)
                                            bmeta = dict(bm.record.metadata or {})
                                            bmeta["_llm_selected"] = True
                                            bm.record.metadata = bmeta
                                            bridge_added.append(bm)
                                            if len(bridge_added) >= 3:
                                                break
                                except Exception as exc_b:
                                    _logger.debug("judged_bridge_hop_failed", error=str(exc_b))

                            rest_wide = [
                                m
                                for idx_w, m in enumerate(wide_reranked)
                                if idx_w not in chosen_orig_set
                            ]
                            wide_reranked = promoted_sel + bridge_added + rest_wide
                            if (
                                promoted_sel
                                and getattr(settings.features, "temporal_contiguity_enabled", True)
                                and not memory_types
                            ):
                                wide_reranked = await self._expand_post_merge_contiguity(
                                    tenant_id,
                                    wide_reranked,
                                    k=2,
                                    max_seeds=min(4, len(promoted_sel)),
                                )
                except Exception as exc_jd:
                    _logger.debug("judged_delivery_stage_failed", error=str(exc_jd))

            if len(wide_reranked) <= max_results:
                reranked = [m for m in wide_reranked if not _is_raw_dialogue_dump_gist(m)]
            else:
                from ..core.enums import MemoryType

                def _is_pure_episode(m: RetrievedMemory) -> bool:
                    meta = m.record.metadata or {}
                    if (
                        meta.get("proustian_cue_pointer")
                        or meta.get("dmn_prospective")
                        or _is_chapter_gist_mem(m)
                    ):
                        return False
                    if m.retrieval_source in ("facts", "constraints"):
                        return False
                    if m.record.type in (
                        MemoryType.SEMANTIC_FACT,
                        MemoryType.PREFERENCE,
                        MemoryType.PROCEDURE,
                    ):
                        return False
                    if m.record.type in (MemoryType.CONSTRAINT, MemoryType.GOTCHA):
                        # On Cognitive cues (or when promoted / high relevance), verbatim CONSTRAINT
                        # turns are genuine hippocampal dialogue episodes and must never be capped out.
                        return bool(
                            is_cognitive_cue
                            or meta.get("_llm_selected")
                            or meta.get("_proustian_promoted")
                            or meta.get("_hyde_promoted")
                            or meta.get("_associative_boosted")
                            or m.relevance_score >= 0.72
                        )
                    return True

                pure_eps = [m for m in wide_reranked if _is_pure_episode(m)]
                constraints_pool = [
                    m
                    for m in wide_reranked
                    if m.record.type in (MemoryType.CONSTRAINT, MemoryType.GOTCHA)
                    and not _is_pure_episode(m)
                    and not (m.record.metadata or {}).get("proustian_cue_pointer")
                    and m.relevance_score >= 0.58
                ]
                prospective_pool = [
                    m
                    for m in wide_reranked
                    if (m.record.metadata or {}).get("dmn_prospective")
                    and m.relevance_score >= 0.45
                ]
                atomic_facts_pool = [
                    m
                    for m in wide_reranked
                    if not _is_pure_episode(m)
                    and not (m.record.metadata or {}).get("dmn_prospective")
                    and m.record.type not in (MemoryType.CONSTRAINT, MemoryType.GOTCHA)
                    and not _is_chapter_gist_mem(m)
                    and m.relevance_score >= 0.58
                ]
                chapter_gists_pool = [
                    m
                    for m in wide_reranked
                    if _is_chapter_gist_mem(m)
                    and not _is_raw_dialogue_dump_gist(m)
                    and m.relevance_score >= 0.62
                ]
                c_cap = 6 if is_cognitive_cue else (2 if routing_intent == "multi_hop" else 4)
                allow_prospective_quota = bool(
                    is_cognitive_cue
                    or routing_intent in ("common_sense", "cognitive", "cognitive_empathy")
                )
                p_cap = 2 if allow_prospective_quota else 0
                f_cap = max(
                    1,
                    (3 if (is_cognitive_cue or routing_intent == "multi_hop") else 4)
                    - len(prospective_pool[:p_cap]),
                )
                g_cap = 0 if (is_cognitive_cue or routing_intent == "multi_hop") else 1
                chosen_aux = (
                    constraints_pool[:c_cap]
                    + prospective_pool[:p_cap]
                    + atomic_facts_pool[:f_cap]
                    + chapter_gists_pool[:g_cap]
                )
                ep_cap = max(1, max_results - len(chosen_aux))
                chosen_eps = pure_eps[:ep_cap]
                if (
                    not allow_prospective_quota
                    and prospective_pool
                    and (len(chosen_eps) + len(chosen_aux) < max_results)
                ):
                    spare_p = min(2, max_results - len(chosen_eps) - len(chosen_aux))
                    chosen_aux.extend(prospective_pool[:spare_p])
                keep_ids = {id(m) for m in (chosen_eps + chosen_aux)}
                reranked = [m for m in wide_reranked if id(m) in keep_ids][:max_results]

            # Round 2 Cognitive Cue Selection fallback (only when Stage-2 judged delivery did not run)
            if (
                not skip_llm_probing
                and not llm_grounding_info
                and is_cognitive_cue
                and self._hyde_generator is not None
                and hasattr(self._hyde_generator, "select_cognitive_cues")
                and len(reranked) > 3
            ):
                try:
                    verbatim_pool = [
                        (idx_r, m)
                        for idx_r, m in enumerate(reranked[:24])
                        if not (m.record.metadata or {}).get("proustian_cue_pointer")
                    ]
                    cand_texts = [
                        f"({(m.record.metadata or {}).get('speaker', '')}) {m.record.text}".strip()
                        for _, m in verbatim_pool
                    ]
                    chosen_local = await self._hyde_generator.select_cognitive_cues(
                        query, cand_texts
                    )
                    if chosen_local:
                        chosen_orig = [
                            verbatim_pool[c][0] for c in chosen_local if c < len(verbatim_pool)
                        ]
                        promoted = []
                        chosen_set = set(chosen_orig)
                        for rank_i, idx in enumerate(chosen_orig):
                            m = reranked[idx]
                            m.relevance_score = max(m.relevance_score, 0.99 - 0.01 * rank_i)
                            meta = dict(m.record.metadata or {})
                            meta["_hyde_promoted"] = True
                            m.record.metadata = meta
                            promoted.append(m)
                        rest = [m for i, m in enumerate(reranked) if i not in chosen_set]
                        reranked = promoted + rest
                except Exception as exc:
                    _logger.debug("cognitive_cue_selection_failed", error=str(exc))

            if not effective_include_pending and reranked:
                filtered_reranked: list[RetrievedMemory] = []
                seen_q_ids = {str(q.record.id) for q in quarantined_candidates}
                for m in reranked:
                    if _is_quarantined(m):
                        if str(m.record.id) not in seen_q_ids:
                            quarantined_candidates.append(m)
                            seen_q_ids.add(str(m.record.id))
                    else:
                        filtered_reranked.append(m)
                reranked = filtered_reranked
            quarantined_count = len(quarantined_candidates)

            raw_meta = plan.analysis.metadata.get("retrieval_meta")
            retrieval_meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}

            sources_attempted = set(retrieval_meta.get("sources_attempted") or []) | {
                s.source.value for s in (getattr(plan, "steps", None) or [])
            }
            sources_timed_out = set(retrieval_meta.get("sources_timed_out") or [])
            sources_failed = set(retrieval_meta.get("sources_failed") or [])
            pathway_diagnostics: dict[str, str] = {}
            for src_name, src_cnt in (("facts", facts_raw_count), ("vector", vector_raw_count)):
                if src_name in sources_timed_out:
                    pathway_diagnostics[src_name] = "MISS:ROUTE_TIMEOUT"
                elif src_name in sources_failed:
                    pathway_diagnostics[src_name] = "MISS:ROUTE_FAILED"
                elif src_name in sources_attempted or src_cnt > 0:
                    pathway_diagnostics[src_name] = (
                        f"HIT:{src_cnt}" if src_cnt > 0 else "MISS:NO_HITS"
                    )
            if run_bm25:
                bm25_st = aug_status.get("sparse_bm25", "ok")
                if bm25_st == "timeout":
                    pathway_diagnostics["sparse_bm25"] = "MISS:ROUTE_TIMEOUT"
                elif bm25_st == "failed":
                    pathway_diagnostics["sparse_bm25"] = "MISS:ROUTE_FAILED"
                else:
                    pathway_diagnostics["sparse_bm25"] = (
                        f"HIT:{len(bm25_hits)}" if bm25_hits else "MISS:NO_HITS"
                    )
            if run_ppr:
                ppr_st = aug_status.get("hypergraph_ppr", "ok")
                if ppr_st == "timeout":
                    pathway_diagnostics["hypergraph_ppr"] = "MISS:ROUTE_TIMEOUT"
                elif ppr_st == "failed":
                    pathway_diagnostics["hypergraph_ppr"] = "MISS:ROUTE_FAILED"
                else:
                    pathway_diagnostics["hypergraph_ppr"] = (
                        f"HIT:{len(ppr_hits)}" if ppr_hits else "MISS:NO_HITS"
                    )
            if prospective_raw_count > 0 or had_prospective_cues:
                pathway_diagnostics["prospective"] = (
                    f"HIT:{prospective_raw_count}" if prospective_raw_count > 0 else "MISS:NO_HITS"
                )
            if assoc_attempted:
                if assoc_failed:
                    pathway_diagnostics["associative"] = "MISS:ROUTE_FAILED"
                else:
                    assoc_n = len(assoc_hits) + int(assoc_meta.get("candidates_boosted") or 0)
                    pathway_diagnostics["associative"] = (
                        f"HIT:{assoc_n}" if assoc_n > 0 else "MISS:NO_HITS"
                    )

            retrieval_meta["pathway_diagnostics"] = pathway_diagnostics
            _floor_mon = getattr(self, "recall_floor_monitor", None)
            if _floor_mon is not None:
                matched_canary = _floor_mon.match_canary_query(tenant_id, query)
                if matched_canary is not None:
                    raw_route_candidates = {
                        "vector": [
                            r for r in initial_raw_results if r.retrieval_source == "vector"
                        ],
                        "facts": [r for r in initial_raw_results if r.retrieval_source == "facts"],
                        "bm25": list(bm25_hits),
                        "ppr": list(ppr_hits),
                    }
                    canary_events = _floor_mon.evaluate_probe(
                        matched_canary,
                        served_memories=reranked,
                        raw_route_candidates=raw_route_candidates,
                        pathway_diagnostics=pathway_diagnostics,
                    )
                    retrieval_meta["canary_probe"] = [ev.to_dict() for ev in canary_events]
            from .recall_receipt_drift import compute_retrieval_config_fingerprint

            emb_obj = getattr(self.retriever.hippocampal, "embeddings", None)
            raw_emb_m = getattr(emb_obj, "model", None) or getattr(emb_obj, "model_name", None)
            emb_model_id = (
                raw_emb_m
                if isinstance(raw_emb_m, str) and raw_emb_m.strip()
                else (type(emb_obj).__name__ if emb_obj is not None else "none")
            )
            rerank_cfg = getattr(self.reranker, "config", None)
            raw_rec_w = getattr(rerank_cfg, "recency_weight", None)
            raw_rel_w = getattr(rerank_cfg, "relevance_weight", None)
            rec_w_str = (
                f"{float(raw_rec_w):.2f}"
                if isinstance(raw_rec_w, int | float) and not isinstance(raw_rec_w, bool)
                else "default"
            )
            rel_w_str = (
                f"{float(raw_rel_w):.2f}"
                if isinstance(raw_rel_w, int | float) and not isinstance(raw_rel_w, bool)
                else "default"
            )
            rerank_id = f"{type(self.reranker).__name__}:rec={rec_w_str}:rel={rel_w_str}"
            cfg_fp = compute_retrieval_config_fingerprint(
                embedding_model=emb_model_id,
                reranker_build=rerank_id,
                extra_context={
                    "ce": bool(
                        getattr(settings.features, "cross_encoder_reranking_enabled", False)
                    ),
                    "hyde": bool(self._hyde_generator is not None),
                    "target_model": str(target_model or ""),
                },
            )
            retrieval_meta["config_fingerprint"] = cfg_fp
            _drift_ledger = getattr(self, "recall_drift_ledger", None)
            if _drift_ledger is not None:
                rcpt, drift_ev = _drift_ledger.record_recall(
                    tenant_id,
                    query=query,
                    memory_ids=[str(m.record.id) for m in reranked if getattr(m, "record", None)],
                    config_fingerprint=cfg_fp,
                )
                retrieval_meta["recall_receipt"] = rcpt.to_dict()
                if drift_ev is not None:
                    retrieval_meta["recall_identity_drift"] = drift_ev.to_dict()

            retrieval_meta["quarantine"] = {
                "excluded_count": quarantined_count,
                "include_pending": effective_include_pending,
            }

            if neuro_dict and reranked:
                retrieval_meta["neuromodulation"] = neuro_dict
            if llm_grounding_info:
                retrieval_meta["llm_grounding"] = llm_grounding_info
            if assoc_meta and (
                assoc_meta.get("candidates_boosted") or assoc_meta.get("associative_hits")
            ):
                retrieval_meta["associative_adapter"] = assoc_meta
            if wm_exec_slice and (
                wm_exec_slice.get("active_goals")
                or wm_exec_slice.get("active_subtasks")
                or wm_exec_slice.get("recent_errors")
                or wm_exec_slice.get("recent_turns")
            ):
                retrieval_meta["working_memory"] = {
                    "active_goals": wm_exec_slice.get("active_goals", []),
                    "active_subtasks": wm_exec_slice.get("active_subtasks", []),
                    "recent_errors": wm_exec_slice.get("recent_errors", []),
                    "active_entities": wm_exec_slice.get("active_entities", []),
                    "markdown_lines": wm_exec_slice.get("markdown_lines", []),
                }

            # Attach Conway Tier-3 Persistent DMN Self-Profiles & Procedural Skill Playbooks
            dmn_lines: list[str] = []
            if dmn_task is not None:
                dmn_lines = await dmn_task
                if dmn_lines:
                    retrieval_meta["dmn_self_profiles"] = dmn_lines

            proc_lines: list[str] = []
            if proc_task is not None:
                proc_lines = await proc_task
                if proc_lines:
                    retrieval_meta["procedural_skills"] = proc_lines

            if _del_barrier is not None:
                serve_delete_gen = int(_del_barrier.current_generation(tenant_id))
                if serve_delete_gen > read_start_gen:
                    reval = _del_barrier.revalidate_candidates(
                        tenant_id,
                        read_start_gen=read_start_gen,
                        active_candidates=active_candidates,
                        reranked_candidates=reranked,
                        quarantined_candidates=quarantined_candidates,
                        include_pending=effective_include_pending,
                    )
                    active_candidates = reval.active_candidates
                    reranked = reval.reranked_candidates
                    quarantined_candidates = reval.quarantined_candidates
                    quarantined_count = len(quarantined_candidates)
                    tombstones_hidden += reval.newly_hidden_tombstones
                    retrieval_meta["quarantine"] = {
                        "excluded_count": quarantined_count,
                        "include_pending": effective_include_pending,
                    }
                    retrieval_meta["delete_generation_barrier"] = reval.to_dict()

            if reranked:
                try:
                    from .reality_monitor import CA1RealityMonitor, record_contradiction

                    rm_verdict = CA1RealityMonitor.inspect(query, reranked)
                    rm_meta_payload: dict[str, Any] = {
                        "verification_status": rm_verdict.verification_status,
                        "has_mismatch": rm_verdict.has_mismatch,
                        "mismatch_evidence": list(rm_verdict.mismatch_evidence),
                    }
                    if not return_packet and rm_verdict.warnings:
                        mem_ids = [
                            str(m.record.id) for m in reranked[:10] if getattr(m, "record", None)
                        ]
                        if should_record_access:
                            for rw in rm_verdict.warnings:
                                record_contradiction(
                                    tenant_id, query, "reality_monitoring", rw, memory_ids=mem_ids
                                )
                        rm_meta_payload["conflicts"] = [
                            {"type": "reality_monitoring", "detail": rw}
                            for rw in rm_verdict.warnings
                        ]
                    retrieval_meta["reality_monitoring"] = rm_meta_payload
                except Exception:
                    pass

            sufficiency = assess_sufficiency(reranked)
            if should_record_access:
                _schedule_access_count_update(self.retriever.hippocampal, reranked)
            if return_packet:
                build_kwargs: dict[str, Any] = {
                    "record_contradictions": bool(should_record_access),
                }
                if llm_grounding_info:
                    build_kwargs["llm_grounding"] = llm_grounding_info
                if effective_include_pending:
                    build_kwargs["include_pending"] = True
                try:
                    packet = self.packet_builder.build(reranked, query, **build_kwargs)
                except TypeError:
                    build_kwargs.pop("include_pending", None)
                    build_kwargs.pop("record_contradictions", None)
                    packet = self.packet_builder.build(reranked, query, **build_kwargs)

                if quarantined_candidates:
                    for q_mem in quarantined_candidates[:3]:
                        q_state = _get_epistemic_state(q_mem)
                        q_text = str(getattr(q_mem.record, "text", "") or "")[:90]
                        notice = f"Quarantined ({q_state}): {q_text}"
                        if notice not in packet.open_questions:
                            packet.open_questions.append(notice)

                pkg_meta = getattr(packet, "retrieval_meta", None) or {}
                pkg_rm = pkg_meta.get("reality_monitoring") if isinstance(pkg_meta, dict) else None
                if isinstance(pkg_rm, dict) and "conflicts" in pkg_rm:
                    rm_merged = dict(retrieval_meta.get("reality_monitoring") or {})
                    rm_merged["conflicts"] = list(pkg_rm["conflicts"])
                    retrieval_meta["reality_monitoring"] = rm_merged
                if isinstance(pkg_meta, dict):
                    if "slot_provenance" in pkg_meta:
                        retrieval_meta["slot_provenance"] = pkg_meta["slot_provenance"]
                    if "precedence_drift" in pkg_meta:
                        retrieval_meta["precedence_drift"] = pkg_meta["precedence_drift"]

                if getattr(settings.features, "preplay_simulation_enabled", True) and (
                    is_cognitive_cue or proc_lines
                ):
                    try:
                        from .preplay import HippocampalPreplaySimulator

                        alerts = HippocampalPreplaySimulator.inline_packet_check(
                            query, packet, dmn_lines=dmn_lines, procedural_lines=proc_lines
                        )
                        if alerts:
                            retrieval_meta["preplay_alerts"] = alerts
                    except Exception:
                        pass

                injected_count = len(packet.all_memories)
                retrieval_meta["exclusion_summary"] = {
                    "candidates_considered": total_raw_candidates,
                    "quarantined": quarantined_count,
                    "injected": injected_count,
                    "dropped_by_budget_or_rank": max(0, len(active_candidates) - injected_count),
                }
                retrieval_meta["completeness_manifest"] = _build_completeness_manifest(
                    total_raw_candidates=total_raw_candidates,
                    injected_count=injected_count,
                    active_count=len(active_candidates),
                    quarantined_count=quarantined_count,
                    tombstones_hidden=tombstones_hidden,
                    effective_include_pending=effective_include_pending,
                    rendered_memories=packet.all_memories,
                    tenant_id=tenant_id,
                    query=query,
                )
                retrieval_meta["typed_constraints"] = extract_typed_constraints(packet)
                packet.retrieval_meta = retrieval_meta
                packet.sufficiency = sufficiency
                if packet.all_memories and getattr(
                    settings.features, "intrinsic_memory_enabled", True
                ):
                    spec = self.compute_intrinsic_spec(
                        packet,
                        tenant_id=tenant_id,
                        intent=plan.analysis.intent.value,
                        target_model=target_model,
                    )
                    meta_copy = dict(packet.retrieval_meta or {})
                    meta_copy["intrinsic_injection"] = spec.to_dict()
                    packet.retrieval_meta = meta_copy
                if should_record_access:
                    await self._consume_dmn_prospective_triggers(tenant_id, packet.all_memories)
                return packet
            injected_fallback = len(reranked)
            retrieval_meta["exclusion_summary"] = {
                "candidates_considered": total_raw_candidates,
                "quarantined": quarantined_count,
                "injected": injected_fallback,
                "dropped_by_budget_or_rank": max(0, len(active_candidates) - injected_fallback),
            }
            retrieval_meta["completeness_manifest"] = _build_completeness_manifest(
                total_raw_candidates=total_raw_candidates,
                injected_count=injected_fallback,
                active_count=len(active_candidates),
                quarantined_count=quarantined_count,
                tombstones_hidden=tombstones_hidden,
                effective_include_pending=effective_include_pending,
                rendered_memories=reranked,
                tenant_id=tenant_id,
                query=query,
            )
            fallback_packet = MemoryPacket(
                query=query,
                recent_episodes=reranked,
                retrieval_meta=retrieval_meta,
                sufficiency=sufficiency,
            )
            retrieval_meta["typed_constraints"] = extract_typed_constraints(fallback_packet)
            if quarantined_candidates:
                for q_mem in quarantined_candidates[:3]:
                    q_state = _get_epistemic_state(q_mem)
                    q_text = str(getattr(q_mem.record, "text", "") or "")[:90]
                    fallback_packet.open_questions.append(f"Quarantined ({q_state}): {q_text}")
            if fallback_packet.all_memories and getattr(
                settings.features, "intrinsic_memory_enabled", True
            ):
                spec = self.compute_intrinsic_spec(
                    fallback_packet,
                    tenant_id=tenant_id,
                    intent=plan.analysis.intent.value,
                    target_model=target_model,
                )
                meta_copy = dict(fallback_packet.retrieval_meta or {})
                meta_copy["intrinsic_injection"] = spec.to_dict()
                fallback_packet.retrieval_meta = meta_copy
            if should_record_access:
                await self._consume_dmn_prospective_triggers(
                    tenant_id, fallback_packet.all_memories
                )
            return fallback_packet
        finally:
            for _bg_task in (hyde_expand_task, dmn_task, proc_task):
                if _bg_task is not None and not _bg_task.done():
                    _bg_task.cancel()

    async def _consume_dmn_prospective_triggers(
        self,
        tenant_id: str,
        memories: list[RetrievedMemory],
    ) -> None:
        """Atomically consume DMN prospective triggers surfaced in a committed read."""
        if not memories:
            return
        hipp = getattr(self, "hippocampal", None) or getattr(
            getattr(self, "retriever", None), "hippocampal", None
        )
        store = getattr(hipp, "store", None) if hipp is not None else None
        consume_fn = getattr(store, "dmn_try_consume_trigger", None) if store is not None else None
        if not callable(consume_fn):
            return

        any_consumed = False
        for m in memories:
            rec = getattr(m, "record", None)
            if rec is None:
                continue
            meta = getattr(rec, "metadata", None) or {}
            if not (
                meta.get("dmn_prospective")
                or str(getattr(rec, "key", "") or "").startswith("prospective_dmn:")
            ):
                continue
            try:
                res = consume_fn(str(rec.id))
                consumed = await res if inspect.isawaitable(res) else res
                if consumed:
                    any_consumed = True
            except Exception as exc:
                _logger.debug(
                    "dmn_prospective_consume_failed",
                    tenant_id=tenant_id,
                    memory_id=str(rec.id),
                    error=str(exc),
                )

        if any_consumed:
            try:
                from ..subconscious import resonance_index as ri

                getter = getattr(ri, "get_default_resonance_registry", None) or getattr(
                    ri, "get_tenant_resonance_registry", None
                )
                if getter is not None:
                    getter().invalidate(tenant_id)
            except Exception:
                pass

    async def _session_ior_multihop_probe(
        self,
        tenant_id: str,
        query: str,
        raw_results: list[RetrievedMemory],
        *,
        context_filter: list[str] | None = None,
        namespace: str | None = None,
        memory_types: list[str] | None = None,
    ) -> list[RetrievedMemory]:
        """Zero-LLM Pass-2 Session Inhibition-of-Return (IOR) probe for multi-hop queries."""
        try:
            visited_sessions = {
                str(
                    (m.record.metadata or {}).get("source_session_id")
                    or getattr(m.record, "source_session_id", None)
                    or ""
                )
                for m in raw_results[:8]
            } - {""}

            query_subjects = list(
                dict.fromkeys(
                    w
                    for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", query or "")
                    if w.lower() not in _ANCHOR_STOPWORDS
                )
            )
            subj_lows = {s.lower() for s in query_subjects}
            pred_tokens = list(
                dict.fromkeys(
                    w
                    for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())
                    if w not in _ANCHOR_STOPWORDS and w not in subj_lows
                )
            )
            probe_query = " ".join(query_subjects + pred_tokens[:8]) or query
            subj_or_pred = " ".join(query_subjects[:2] + pred_tokens[:4]) or probe_query

            hipp = getattr(self, "hippocampal", None) or getattr(
                getattr(self, "retriever", None), "hippocampal", None
            )
            neo = getattr(self, "neocortical", None) or getattr(
                getattr(self, "retriever", None), "neocortical", None
            )

            ior_filters: dict[str, Any] = {"exclude_expired": True}
            if namespace:
                ior_filters["namespace"] = namespace
            if memory_types:
                ior_filters["type"] = memory_types

            hipp_hits: list[Any] = []
            search_fn = getattr(hipp, "search", None)
            if callable(search_fn):
                try:
                    maybe_coro = search_fn(
                        tenant_id,
                        query=probe_query,
                        top_k=24,
                        context_filter=context_filter,
                        filters=ior_filters,
                        track_access=False,
                    )
                except TypeError:
                    try:
                        maybe_coro = search_fn(
                            query=probe_query,
                            top_k=24,
                            skip_expansion=True,
                            track_access=False,
                        )
                    except TypeError:
                        maybe_coro = search_fn(tenant_id, query=probe_query, top_k=24)
                if inspect.isawaitable(maybe_coro):
                    res = await maybe_coro
                    if isinstance(res, list):
                        hipp_hits = res

            fact_hits: list[Any] = []
            facts_store = getattr(neo, "facts", None)
            search_facts_fn = getattr(facts_store, "search_facts", None)
            if callable(search_facts_fn):
                try:
                    maybe_f = search_facts_fn(tenant_id, subj_or_pred, limit=12)
                    if inspect.isawaitable(maybe_f):
                        f_res = await maybe_f
                        if isinstance(f_res, list):
                            fact_hits = f_res
                except Exception:
                    fact_hits = []

            if not hipp_hits and not fact_hits:
                return raw_results

            from ..core.enums import MemorySource, MemoryType
            from ..core.schemas import MemoryRecord, Provenance

            merged = list(raw_results)
            existing_ids = {str(r.record.id) for r in merged}
            existing_texts = {str(r.record.text or "") for r in merged}
            per_session_counts: dict[str, int] = {}
            injected_eps = 0

            for item in hipp_hits:
                rec = getattr(item, "record", item)
                rec_text = getattr(rec, "text", None)
                if not isinstance(rec_text, str) or not rec_text.strip():
                    continue
                rid = str(getattr(rec, "id", ""))
                if not rid or rid in existing_ids:
                    continue
                rec_meta = getattr(rec, "metadata", None) or {}
                if (
                    rec_meta.get("proustian_cue_pointer")
                    or rec_meta.get("conway_tier") == "chapter_gist"
                    or getattr(rec, "type", None) == MemoryType.SEMANTIC_FACT
                ):
                    continue
                sid = str(
                    rec_meta.get("source_session_id")
                    or getattr(rec, "source_session_id", None)
                    or ""
                )
                if visited_sessions and (not sid or sid in visited_sessions):
                    continue
                rec_txt_low = rec_text.lower()
                if subj_lows:
                    rec_spk_low = str(rec_meta.get("speaker") or "").lower()
                    if not any(s in rec_txt_low or s in rec_spk_low for s in subj_lows):
                        continue
                has_pred_hit = bool(pred_tokens) and any(pt in rec_txt_low for pt in pred_tokens)
                sim = rec_meta.get("_similarity")
                sim_val = (
                    float(sim)
                    if isinstance(sim, int | float)
                    else float(getattr(item, "relevance_score", 0.0) or 0.0)
                )
                if not (has_pred_hit or sim_val >= 0.52):
                    continue
                sess_key = sid or "__nosess__"
                if per_session_counts.get(sess_key, 0) >= 1:
                    continue

                rel = min(
                    0.88,
                    max(
                        sim_val + (0.04 if has_pred_hit else 0.0),
                        0.54 if has_pred_hit else sim_val,
                    ),
                )
                new_meta = dict(rec_meta)
                new_meta["_session_ior_promoted"] = True
                if isinstance(rec, type(merged[0].record)) if merged else hasattr(rec, "metadata"):
                    try:
                        rec.metadata = new_meta
                    except Exception:
                        pass
                existing_ids.add(rid)
                existing_texts.add(rec_text)
                per_session_counts[sess_key] = per_session_counts.get(sess_key, 0) + 1
                merged.append(
                    RetrievedMemory(
                        record=rec,
                        relevance_score=rel,
                        retrieval_source="session_ior",
                    )
                )
                injected_eps += 1
                if injected_eps >= 4:
                    break

            if fact_hits:
                from uuid import uuid4

                injected_facts = 0
                for fact in fact_hits:
                    f_val = str(getattr(fact, "value", "") or "").strip()
                    if len(f_val) < 3:
                        continue
                    f_subj = str(getattr(fact, "subject", "") or "").strip()
                    f_pred = str(getattr(fact, "predicate", "") or "").strip()
                    if pred_tokens and not any(
                        pt in f_val.lower() or pt in f_pred.lower() for pt in pred_tokens
                    ):
                        continue
                    f_key = getattr(fact, "key", None)
                    f_text = (
                        f"{f_subj}: {f_val}"
                        if f_subj and f_subj.lower() not in f_val.lower()
                        else (f"{f_pred}: {f_val}" if f_pred else f_val)
                    )
                    if f_text in existing_texts:
                        continue
                    if subj_lows:
                        blob = f"{f_subj} {f_text} {f_key or ''}".lower()
                        if not any(s in blob for s in subj_lows):
                            continue
                    fid = getattr(fact, "id", None)
                    try:
                        from uuid import UUID

                        rec_uuid = UUID(str(fid)) if fid else uuid4()
                    except Exception:
                        rec_uuid = uuid4()
                    fact_rec = MemoryRecord(
                        id=rec_uuid,
                        tenant_id=tenant_id,
                        context_tags=list(getattr(fact, "context_tags", None) or []),
                        type=MemoryType.SEMANTIC_FACT,
                        text=f_text,
                        key=f_key,
                        confidence=float(getattr(fact, "confidence", 0.75) or 0.75),
                        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
                        timestamp=getattr(fact, "valid_from", None)
                        or getattr(fact, "updated_at", None)
                        or datetime.now(UTC),
                        metadata={"_session_ior_fact": True},
                    )
                    existing_texts.add(f_text)
                    merged.append(
                        RetrievedMemory(
                            record=fact_rec,
                            relevance_score=0.64,
                            retrieval_source="facts",
                        )
                    )
                    injected_facts += 1
                    if injected_facts >= 2:
                        break

            return merged
        except Exception as exc:
            _logger.debug("session_ior_multihop_failed", error=str(exc))
            return raw_results

    async def _overlay_working_memory(
        self,
        tenant_id: str,
        query: str,
        raw_results: list[RetrievedMemory],
        *,
        source_session_id: str | None = None,
    ) -> list[RetrievedMemory]:
        """Overlay active Baddeley Working Memory slots (hydrating Redis if cold)."""
        if self.working_memory is None:
            return raw_results
        try:
            from uuid import uuid4

            from ..core.enums import MemorySource, MemoryType
            from ..core.schemas import MemoryRecord, Provenance

            if hasattr(self.working_memory, "asearch_active_chunks"):
                wm_hits = await self.working_memory.asearch_active_chunks(
                    tenant_id, query, scope_id=source_session_id, top_k=3
                )
            elif hasattr(self.working_memory, "search_active_chunks"):
                wm_hits = self.working_memory.search_active_chunks(
                    tenant_id, query, scope_id=source_session_id, top_k=3
                )
            else:
                return raw_results
            if not wm_hits:
                return raw_results

            by_text = {r.record.text: r for r in raw_results}
            merged = list(raw_results)
            for chunk, rel in wm_hits:
                if chunk.text in by_text:
                    existing = by_text[chunk.text]
                    existing.relevance_score = max(existing.relevance_score, rel)
                    meta = existing.record.metadata
                    if isinstance(meta, dict):
                        srcs = set(meta.get("_converging_sources", [existing.retrieval_source]))
                        srcs.add("working_memory")
                        meta["_converging_sources"] = sorted(srcs)
                        meta["_coactivation_count"] = len(srcs)
                else:
                    src = (
                        MemorySource.AGENT_INFERRED
                        if chunk.source_role in ("assistant", "tool", "system")
                        else MemorySource.USER_EXPLICIT
                    )
                    rec = MemoryRecord(
                        id=uuid4(),
                        tenant_id=tenant_id,
                        context_tags=[],
                        source_session_id=source_session_id,
                        type=MemoryType.EPISODIC_EVENT,
                        text=chunk.text,
                        confidence=chunk.confidence,
                        importance=chunk.salience,
                        timestamp=chunk.timestamp,
                        provenance=Provenance(source=src),
                        metadata={
                            **dict(chunk.metadata or {}),
                            "working_memory_overlay": True,
                        },
                    )
                    rm = RetrievedMemory(
                        record=rec,
                        relevance_score=rel,
                        retrieval_source="working_memory",
                    )
                    merged.append(rm)
                    by_text[chunk.text] = rm
            return merged
        except Exception as exc:
            _logger.debug("working_memory_overlay_failed", error=str(exc))
            return raw_results

    def compute_intrinsic_spec(
        self,
        packet: MemoryPacket,
        *,
        tenant_id: str | None = None,
        intent: str | None = None,
        target_hidden_dim: int | None = None,
        target_model: str | None = None,
    ) -> Any:
        """Synthesize ActiveCML IntrinsicInjectionSpec for the given MemoryPacket."""
        from ..intrinsic.controller import get_intrinsic_controller
        from ..utils.metrics import INTRINSIC_SPECS_COMPUTED

        effective_model = target_model or getattr(
            getattr(get_settings(), "intrinsic", None), "default_target_model", None
        )
        controller: Any = get_intrinsic_controller()
        try:
            spec = controller.compute_spec(
                packet,
                tenant_id=tenant_id,
                intent=intent,
                target_hidden_dim=target_hidden_dim,
                target_model=effective_model,
            )
        except TypeError as exc:
            if "target_model" not in str(exc):
                raise
            spec = controller.compute_spec(
                packet,
                tenant_id=tenant_id,
                intent=intent,
                target_hidden_dim=target_hidden_dim,
            )
        INTRINSIC_SPECS_COMPUTED.labels(
            model_family=str(getattr(spec, "model_family", "generic") or "generic")
        ).inc()
        return spec
