"""Hippocampal store: episodic memory with write gate, embedding, and vector store."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import structlog

from ...core.enums import MemorySource, MemoryStatus, MemoryType
from ...core.schemas import (
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
)
from ...storage.base import MemoryStoreBase
from ...utils.embeddings import EmbeddingClient
from ..working.models import SemanticChunk
from .redactor import PIIRedactor
from .write_gate import WriteDecision, WriteGate, WriteGateResult

if TYPE_CHECKING:
    from ...extraction.constraint_extractor import ConstraintExtractor
    from ...extraction.unified_write_extractor import (
        UnifiedExtractionResult,
        UnifiedWritePathExtractor,
    )


# Dedicated executor for Phase 1 (write-gate evaluation) so CPU-bound gate work
# doesn't block the event loop during embedding. Worker count configurable via
# PERFORMANCE__GATE_EXECUTOR_WORKERS; 0 = auto (min(cpu_count, 8)).
#
# Imported here rather than at module top and *not* reused by the methods below:
# pool size is read once at import, but the per-call settings reads deliberately
# re-import inside each method so `monkeypatch.setattr("src.core.config.
# get_settings", ...)` reaches them. Binding the name at module scope silently
# pins those reads to the unpatched function.
from ...core.config import get_settings as _settings_for_pool_size

_GATE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=_settings_for_pool_size().performance.resolved_gate_workers(),
    thread_name_prefix="write_gate",
)


def _gate_result_to_dict(g: WriteGateResult) -> dict:
    """Serialize for API (eval mode)."""
    return {"decision": g.decision.value, "reason": g.reason}


class HippocampalStore:
    """
    Fast episodic memory store.
    Coordinates write gate, redaction, embedding, extraction, and vector store.
    """

    def __init__(
        self,
        vector_store: MemoryStoreBase,
        embedding_client: EmbeddingClient,
        write_gate: WriteGate | None = None,
        redactor: PIIRedactor | None = None,
        constraint_extractor: ConstraintExtractor | None = None,
        unified_extractor: UnifiedWritePathExtractor | None = None,
    ) -> None:
        from ...extraction.constraint_extractor import ConstraintExtractor as _ConstraintExtractor

        self.store = vector_store
        self.embeddings = embedding_client
        self.write_gate = write_gate or WriteGate()
        self.redactor = redactor or PIIRedactor()
        self.constraint_extractor = constraint_extractor or _ConstraintExtractor()
        self.unified_extractor = unified_extractor
        # Scan coalescing: avoids redundant DB queries for concurrent writes to the same tenant.
        # _scan_cache: tenant_id -> (monotonic_ts, result_dicts)
        # _scan_futures: tenant_id -> in-flight Future (deduplicate concurrent requests)
        self._scan_cache: dict[str, tuple[float, list[dict]]] = {}
        self._scan_futures: dict[str, asyncio.Future] = {}

    def _use_unified_write_path(self) -> bool:
        """True when use_llm_enabled and we have a unified extractor."""
        from ...core.config import get_settings

        if self.unified_extractor is None:
            return False

        return get_settings().features.use_llm_enabled

    _SCAN_CACHE_TTL = 2.0  # seconds — sufficient to coalesce a burst of concurrent writes

    async def _get_existing_for_gate(self, tenant_id: str) -> list[dict]:
        """Return recent active memories for write-gate novelty check.

        Uses a 2-second TTL cache + in-flight coalescing so N concurrent writes to the
        same tenant issue at most ONE DB scan instead of N, cutting scan_ms from
        19-233 ms down to ~0 ms for all but the first request per burst.
        """
        loop = asyncio.get_running_loop()
        now = loop.time()

        # Fast path: warm cache hit
        cached = self._scan_cache.get(tenant_id)
        if cached and (now - cached[0]) < self._SCAN_CACHE_TTL:
            return list(cached[1])  # return a copy so callers can append freely

        # Coalesce: if a scan is already in-flight for this tenant, wait for it
        if tenant_id in self._scan_futures:
            try:
                return list(await self._scan_futures[tenant_id])
            except Exception:
                pass  # fall through to issue a fresh query

        # Issue a new DB scan and let all concurrent waiters share the result
        fut: asyncio.Future[list[dict]] = loop.create_future()
        self._scan_futures[tenant_id] = fut
        try:
            texts = await self.store.scan_texts_for_gate(tenant_id, limit=10)
            result = [{"text": t} for t in texts]
            self._scan_cache[tenant_id] = (loop.time(), result)
            fut.set_result(result)
            return list(result)
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            self._scan_futures.pop(tenant_id, None)

    async def encode_batch(
        self,
        tenant_id: str,
        chunks: list[SemanticChunk],
        context_tags: list[str] | None = None,
        source_session_id: str | None = None,
        agent_id: str | None = None,
        namespace: str | None = None,
        request_metadata: dict[str, Any] | None = None,
        memory_type_override: MemoryType | None = None,
        return_gate_results: bool = False,
        unified_results: list[UnifiedExtractionResult | None] | None = None,
        skip_llm_extraction: bool = False,
    ):
        """Encode chunks using a 4-phase batched pipeline.

        Phase 1: Gate + redact all chunks (CPU only, no network calls).
        Phase 2: Batch-embed surviving texts in ONE API call.
        Phase 3: Batch-extract entities and relations (concurrent).
        Phase 4: Upsert records (bounded concurrency).

        Each record's timestamp comes from its own ``chunk.timestamp``, which the
        chunker already stamps from the write's timestamp, so there is
        deliberately no per-call override.
        """
        import time as _phase_time

        _t_scan_start = _phase_time.perf_counter()
        existing_dicts = await self._get_existing_for_gate(tenant_id)
        _t_scan_end = _phase_time.perf_counter()

        # ---- Phase 1: Gate + Redact in thread executor ----
        from ...core.config import get_settings

        gate_results_list: list[dict] = []
        _ur_list = unified_results if unified_results is not None else [None] * len(chunks)

        _cfg = get_settings().features

        _wg = self.write_gate
        _rd = self.redactor
        _cfg_snap = _cfg

        def _run_gate() -> list[tuple[int, SemanticChunk, WriteGateResult, str]]:
            _surviving: list[tuple[int, SemanticChunk, WriteGateResult, str]] = []
            _novelties: list[float] = _wg.compute_novelty_batch(
                list(chunks), existing_memories=existing_dicts
            )
            for _idx, _chunk in enumerate(chunks):
                _ur = _ur_list[_idx] if _idx < len(_ur_list) else None
                _gate = _wg.evaluate(
                    _chunk,
                    existing_memories=existing_dicts,
                    context=request_metadata,
                    unified_result=_ur,
                    precomputed_novelty=_novelties[_idx],
                )
                if _gate.decision == WriteDecision.SKIP:
                    _surviving.append((_idx, _chunk, _gate, ""))  # empty text signals SKIP
                    continue
                _text = _chunk.text
                if _gate.redaction_required and not (
                    _cfg_snap.use_llm_enabled and _ur and getattr(_ur, "pii_spans", None)
                ):
                    _text = _rd.redact(_text).redacted_text
                _surviving.append((_idx, _chunk, _gate, _text))
            return _surviving

        _t_gate_start = _phase_time.perf_counter()
        _all_gate_results = await asyncio.get_running_loop().run_in_executor(
            _GATE_EXECUTOR, _run_gate
        )
        _t_gate_end = _phase_time.perf_counter()

        surviving: list[tuple[int, SemanticChunk, WriteGateResult, str]] = []
        for _idx, _chunk, _gate, _text in _all_gate_results:
            if return_gate_results:
                gate_results_list.append(_gate_result_to_dict(_gate))
            if _gate.decision != WriteDecision.SKIP:
                surviving.append((_idx, _chunk, _gate, _text))

        if not surviving:
            return ([], gate_results_list if return_gate_results else None, [], [])

        # ---- Phase 1.5: Unified extraction (when LLM flags enabled) ----
        if unified_results is None:
            unified_results = [None] * len(chunks)
        # Map unified_results (by chunk index) to surviving
        surviving_unified: list[UnifiedExtractionResult | None] = []
        for idx, chunk, _, _ in surviving:
            ur = unified_results[idx] if idx < len(unified_results) else None
            surviving_unified.append(ur)

        if (
            not skip_llm_extraction
            and all(r is None for r in surviving_unified)
            and not all(
                bool((chunk.metadata or {}).get("thalamic_triaged_system1"))
                for _idx, chunk, _gr, _txt in surviving
            )
            and self._use_unified_write_path()
            and self.unified_extractor
        ):
            tasks = [
                (
                    asyncio.sleep(0, result=None)
                    if (chunk.metadata or {}).get("thalamic_triaged_system1")
                    else self.unified_extractor.extract(chunk)
                )
                for _idx, chunk, _gr, _txt in surviving
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            for i, res in enumerate(raw_results):
                if i < len(surviving_unified):
                    surviving_unified[i] = res if not isinstance(res, BaseException) else None

        unified_results = surviving_unified

        # Apply LLM PII spans to texts before embedding (merge with regex redaction)
        cfg = get_settings().features
        final_texts: list[str] = []
        for i, (_idx, chunk, gate_result, text) in enumerate(surviving):
            ures = unified_results[i] if i < len(unified_results) else None
            if ures is not None and getattr(ures, "pii_spans", None) and cfg.use_llm_enabled:
                pii_spans = [(s.start, s.end, s.pii_type) for s in ures.pii_spans]
                text = self.redactor.redact(chunk.text, additional_spans=pii_spans).redacted_text
            final_texts.append(text)

        # ---- Temporal resolution: "yesterday" -> an absolute date ----
        # Pure regex, no LLM, anchored on each chunk's own timestamp. packet_builder
        # renders event_date on the Recent Events section, which is what lets the model
        # answer "when did X happen". Kept as one flat loop rather than folded into
        # _process_chunk so the regex passes stay off the concurrent gather.
        from ...extraction.temporal_resolver import extract_event_info

        event_dates: list[str | None] = []
        event_infos: list[dict[str, Any] | None] = []
        for (_idx, chunk, _gr, _txt), etext in zip(surviving, final_texts, strict=True):
            info = (
                extract_event_info(etext, chunk.timestamp)
                if cfg.temporal_resolution_enabled
                else None
            )
            event_infos.append(info)
            event_dates.append(
                info["resolved_date"].isoformat()
                if info and info.get("resolved_date") is not None
                else None
            )

        # ---- Phase 2: Embed ----
        _t_p2 = _phase_time.perf_counter()
        texts_to_embed = final_texts
        embedding_results = await self.embeddings.embed_batch(texts_to_embed)
        _t_p3 = _phase_time.perf_counter()

        # ---- Phase 3.5: heuristic constraint extraction only for chunks without LLM unified output ----
        _surviving_chunks = [s[1] for s in surviving]
        _needs_regex_ce = [
            not (
                cfg.use_llm_enabled and i < len(unified_results) and unified_results[i] is not None
            )
            for i in range(len(_surviving_chunks))
        ]
        if any(_needs_regex_ce):
            _ce = self.constraint_extractor
            _ev_loop = asyncio.get_running_loop()

            def _run_constraints() -> list[list[Any]]:
                constraint_out: list[list[Any]] = []
                for idx_c, _chunk in enumerate(_surviving_chunks):
                    if not _needs_regex_ce[idx_c]:
                        constraint_out.append([])
                        continue
                    try:
                        constraint_out.append(_ce.extract(_chunk))
                    except Exception:
                        constraint_out.append([])
                return constraint_out

            constraint_results_batch = await _ev_loop.run_in_executor(None, _run_constraints)
        else:
            constraint_results_batch = [[] for _ in _surviving_chunks]
        _t_p4 = _phase_time.perf_counter()

        # ---- Phase 4: Upsert (bounded concurrency) ----
        results: list[MemoryRecord] = []

        async def _process_chunk(idx: int) -> MemoryRecord | None:
            _oi, chunk, gate_result, _ = surviving[idx]
            text = final_texts[idx]
            embedding_result = embedding_results[idx]
            unified_res = unified_results[idx] if idx < len(unified_results) else None
            settings = get_settings().features

            # Use unified entities/relations when LLM unified path ran; otherwise run fast
            # deterministic System-1 NER + caller metadata relation passthrough so Neo4j is
            # populated even on write_batch / non-LLM paths.
            from ...utils.ner import extract_fast_entities_and_relations

            if self._use_unified_write_path() and unified_res is not None:
                entities = list(unified_res.entities)
                relations = list(unified_res.relations)
                if request_metadata and (
                    request_metadata.get("relations") or request_metadata.get("entities")
                ):
                    extra_e, extra_r = extract_fast_entities_and_relations(
                        "", metadata=request_metadata
                    )
                    seen_e = {e.normalized.lower() for e in entities}
                    for ee in extra_e:
                        if ee.normalized.lower() not in seen_e:
                            entities.append(ee)
                    relations.extend(extra_r)
            else:
                entities, relations = extract_fast_entities_and_relations(
                    text,
                    speaker=(request_metadata or {}).get("speaker"),
                    metadata=request_metadata,
                )
            # text from surviving is already redacted (incl. LLM spans applied above)

            memory_type = memory_type_override
            if (
                memory_type is None
                and unified_res
                and settings.use_llm_enabled
                and unified_res.memory_type
            ):
                try:
                    memory_type = MemoryType(unified_res.memory_type)
                except ValueError:
                    structlog.get_logger(__name__).debug(
                        "invalid_llm_memory_type",
                        raw_type=unified_res.memory_type,
                    )
            if memory_type is None:
                memory_type = (
                    gate_result.memory_types[0]
                    if gate_result.memory_types
                    else MemoryType.EPISODIC_EVENT
                )

            # Constraint extraction: unified LLM or precomputed batch (Phase 3.5 thread)
            if unified_res and settings.use_llm_enabled:
                extracted_constraints = list(getattr(unified_res, "constraints", None) or [])
            else:
                extracted_constraints = (
                    constraint_results_batch[idx]
                    if idx < len(constraint_results_batch)
                    else self.constraint_extractor.extract(chunk)
                )
            constraint_dicts = [c.to_dict() for c in extracted_constraints]

            # Promote high-confidence constraints to CONSTRAINT when no caller override was set
            # and the turn was only generically typed as an event/conversation/message.
            if (
                memory_type_override is None
                and memory_type
                in (
                    MemoryType.EPISODIC_EVENT,
                    MemoryType.CONVERSATION,
                    MemoryType.MESSAGE,
                )
                and extracted_constraints
                and any(c.confidence >= 0.7 for c in extracted_constraints)
            ):
                memory_type = MemoryType.CONSTRAINT

            chunk_meta = getattr(chunk, "metadata", None) or {}
            req_meta = request_metadata or {}
            write_intent = (
                str(
                    req_meta.get("write_intent")
                    or req_meta.get("intent")
                    or chunk_meta.get("write_intent")
                    or chunk_meta.get("intent")
                    or ""
                )
                .strip()
                .lower()
            )
            logical_id = str(
                req_meta.get("logical_id") or chunk_meta.get("logical_id") or ""
            ).strip()
            attempt_id = str(
                req_meta.get("attempt_id") or chunk_meta.get("attempt_id") or ""
            ).strip()
            if memory_type == MemoryType.CONSTRAINT and extracted_constraints:
                from ...extraction.constraint_extractor import ConstraintExtractor

                key = ConstraintExtractor.constraint_fact_key(extracted_constraints[0])
                if key and write_intent:
                    key = f"{key}:intent:{write_intent}"[:190]
                if key and attempt_id:
                    key = f"{key}:attempt:{logical_id}:{attempt_id}"[:190]
            else:
                key = (
                    self._generate_key(chunk, memory_type, request_metadata=request_metadata) or ""
                )

            importance = gate_result.importance
            if (
                unified_res
                and settings.use_llm_enabled
                and getattr(unified_res, "importance", None) is not None
            ):
                importance = unified_res.importance

            system_metadata: dict[str, Any] = {
                "chunk_type": chunk.chunk_type.value,
                "source_turn_id": chunk.source_turn_id,
                "source_role": chunk.source_role,
            }
            for _fwd_key in (
                "write_intent",
                "reason",
                "swap_reason",
                "logical_id",
                "attempt_id",
                "cited",
                "citation",
                "source_ref",
                "evidence_kind",
                "last_verified_ts",
                "verification_pin",
                "actor_lineage",
                "verifier_lineage",
                "validator_runs",
                "validator_disagreements",
                "commit_status",
                "expires_at",
                "receipt_ref",
                "op_intent",
                "supersession_key",
                "caveat_state",
                "claim_polarity",
                "is_negative_claim",
                "search_radius",
                "attention_delta",
                "is_correction",
                "cost_anchor",
                "cost_stripped",
                "expected_version",
                "evidence_depth",
                "evidence_class",
                "checked_at",
                "claim_volatility",
            ):
                if _fwd_key in chunk_meta and _fwd_key not in system_metadata:
                    system_metadata[_fwd_key] = chunk_meta[_fwd_key]
            if (chunk.metadata or {}).get("working_memory_focus"):
                system_metadata["working_memory_focus"] = list(
                    chunk.metadata["working_memory_focus"]
                )
            if constraint_dicts:
                system_metadata["constraints"] = constraint_dicts

            # Amygdala Somatic Markers (Damasio): tag affective valence & arousal and
            # modulate flashbulb retention when not explicitly overridden by LLM.
            somatic_mod = 1.0
            if getattr(settings, "somatic_markers_enabled", True):
                from ..somatic import SomaticMarkerAnalyzer

                somatic = SomaticMarkerAnalyzer.analyze(text)
                if somatic.arousal > 0.0 or somatic.valence != 0.0:
                    system_metadata["somatic_marker"] = somatic.to_dict()
                    somatic_mod = somatic.retention_modifier
                    if not (unified_res and settings.use_llm_enabled):
                        importance = min(1.0, round(importance + somatic.importance_boost, 4))

            # Precedence, deliberately three-tiered: the regex date goes in before the
            # merge so an explicit caller-supplied event_date wins over it, and the LLM's
            # speaker/event_date go in after so the model wins over both.
            if event_dates[idx]:
                system_metadata["event_date"] = event_dates[idx]
                ev_info = event_infos[idx] if idx < len(event_infos) else None
                if ev_info:
                    if ev_info.get("display"):
                        system_metadata["event_date_display"] = ev_info["display"]
                    if ev_info.get("granularity"):
                        system_metadata["temporal_granularity"] = ev_info["granularity"]
            merged_metadata = {**system_metadata, **(request_metadata or {})}
            if unified_res:
                if unified_res.speaker:
                    merged_metadata["speaker"] = unified_res.speaker
                # Only when the regex found nothing. The regex resolves against this
                # record's own timestamp, so it is right by construction; the LLM is
                # guessing. Measured on a LoCoMo subset: letting the model win put a
                # wrong date on 178 of 1,328 records (13.4%), every one the same
                # hallucinated day, and dropped the temporal category from 0.32 to 0.13.
                if unified_res.event_date and "event_date" not in merged_metadata:
                    merged_metadata["event_date"] = unified_res.event_date

            effective_ct = context_tags or []
            if (
                not effective_ct
                and unified_res
                and settings.use_llm_enabled
                and getattr(unified_res, "context_tags", None)
            ):
                effective_ct = unified_res.context_tags

            conf = chunk.confidence
            if (
                unified_res
                and settings.use_llm_enabled
                and getattr(unified_res, "confidence", None) is not None
            ):
                conf = unified_res.confidence

            decay_rate_val = None
            dr2 = getattr(unified_res, "decay_rate", None) if unified_res else None
            if unified_res and settings.use_llm_enabled and dr2 is not None and 0.0 <= dr2 <= 0.5:
                decay_rate_val = dr2
            elif somatic_mod < 1.0:
                decay_rate_val = round(max(0.002, 0.01 * somatic_mod), 5)

            # Shield verified persistent constraints and environment gotchas from long-horizon Ebbinghaus decay
            if memory_type == MemoryType.GOTCHA:
                decay_rate_val = 0.0
            elif memory_type == MemoryType.CONSTRAINT:
                top_ctype = (
                    str(extracted_constraints[0].constraint_type or "").lower()
                    if extracted_constraints
                    else ""
                )
                if top_ctype == "state":
                    decay_rate_val = (
                        min(decay_rate_val, 0.001) if decay_rate_val is not None else 0.001
                    )
                else:
                    decay_rate_val = 0.0

            inferred_roles = {"assistant", "agent", "system"}
            prov_source = (
                MemorySource.AGENT_INFERRED
                if (
                    str(chunk.source_role or "").strip().lower() in inferred_roles
                    or bool((merged_metadata or {}).get("inferred"))
                )
                else MemorySource.USER_EXPLICIT
            )
            record_create = MemoryRecordCreate(
                tenant_id=tenant_id,
                context_tags=effective_ct,
                source_session_id=source_session_id,
                agent_id=agent_id,
                namespace=namespace,
                type=memory_type,
                text=text,
                key=key,
                embedding=embedding_result.embedding,
                entities=entities,
                relations=relations,
                metadata=merged_metadata,
                timestamp=chunk.timestamp,
                confidence=conf,
                importance=importance,
                decay_rate=decay_rate_val,
                provenance=Provenance(
                    source=prov_source,
                    evidence_refs=([chunk.source_turn_id] if chunk.source_turn_id else []),
                    model_version=embedding_result.model,
                ),
            )
            stored = await self.store.upsert(record_create)
            return stored

        _t_p4_start = _phase_time.perf_counter()
        tasks = [_process_chunk(i) for i in range(len(surviving))]  # type: ignore[misc]
        stored_results = await asyncio.gather(*tasks, return_exceptions=True)
        _t_p4_end = _phase_time.perf_counter()

        # Co-align stored records with their source chunk + extraction results.
        # stored_results[i] corresponds to surviving[i] / unified_results[i].
        # Dropping failed upserts from `results` alone would desync those indices,
        # so build all aligned lists together — the write-time facts/constraints
        # phases rely on stored[k] <-> chunk[k].
        aligned_unified: list[UnifiedExtractionResult | None] = []
        aligned_chunks: list[SemanticChunk] = []
        for i, res in enumerate(stored_results):
            if isinstance(res, BaseException):
                structlog.get_logger(__name__).error("encode_batch_upsert_failed", error=str(res))
                continue
            if res is not None:
                rec = cast("MemoryRecord", res)
                results.append(rec)
                aligned_unified.append(unified_results[i] if i < len(unified_results) else None)
                aligned_chunks.append(surviving[i][1])
                existing_dicts.append({"text": rec.text})

        # Deliberately after the aligned lists are built and NOT appended to `results`:
        # that list feeds graph sync, the write-time facts/constraints phases and the
        # write response's memory_id, none of which should see synthetic rows.
        _ep_state = (
            str((request_metadata or {}).get("epistemic_state") or "").strip().lower()
            if isinstance(request_metadata, dict)
            else ""
        )
        _commit_state = (
            str((request_metadata or {}).get("commit_status") or "").strip().lower()
            if isinstance(request_metadata, dict)
            else ""
        )
        if _ep_state not in {"pending", "unverified", "quarantined"} and _commit_state not in {
            "simulated",
            "expired_intention",
        }:
            await self._store_prospective_indexes(results, aligned_unified)

        structlog.get_logger("encode_timing").info(
            "encode_batch_full_timing",
            scan_ms=round((_t_scan_end - _t_scan_start) * 1000, 1),
            gate_ms=round((_t_gate_end - _t_gate_start) * 1000, 1),
            embed_ms=round((_t_p3 - _t_p2) * 1000, 1),
            extract_ms=round((_t_p4 - _t_p3) * 1000, 1),
            upsert_ms=round((_t_p4_end - _t_p4_start) * 1000, 1),
        )

        return (
            results,
            (gate_results_list if return_gate_results else None),
            aligned_unified,
            aligned_chunks,
        )

    async def search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 10,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        query_embedding: list[float] | None = None,
        track_access: bool = True,
    ) -> list[MemoryRecord]:
        if query_embedding is None:
            emb_result = await self.embeddings.embed(query)
            embedding = emb_result.embedding
        else:
            embedding = query_embedding
        results = await self.store.vector_search(
            tenant_id,
            embedding=embedding,
            top_k=top_k,
            context_filter=context_filter,
            filters=filters,
        )
        # Batch update access tracking: atomic increment to avoid lost update (BUG-02)
        if track_access and results:
            now = datetime.now(UTC)
            for record in results:
                record.access_count += 1
                record.last_accessed_at = now
            if hasattr(self.store, "increment_access_counts"):
                await self.store.increment_access_counts([r.id for r in results], now)
            else:
                import asyncio

                await asyncio.gather(
                    *[
                        self.store.update(
                            record.id,
                            {
                                "access_count": record.access_count,
                                "last_accessed_at": now,
                            },
                            increment_version=False,
                        )
                        for record in results
                    ]
                )
        return results

    async def deactivate_constraints_by_key(
        self,
        tenant_id: str,
        constraint_key: str,
        superseded_by_key: str | None = None,
    ) -> int:
        """Deactivate previous episodic CONSTRAINT records with the same fact key."""
        if hasattr(self.store, "deactivate_constraints_by_key"):
            try:
                return await self.store.deactivate_constraints_by_key(
                    tenant_id,
                    constraint_key,
                    superseded_by_key=superseded_by_key,
                )
            except TypeError:
                # Backward compatibility for stores with legacy two-arg signature.
                return await self.store.deactivate_constraints_by_key(tenant_id, constraint_key)
        return 0

    async def get_recent(
        self,
        tenant_id: str,
        limit: int = 20,
        memory_types: list[MemoryType] | None = None,
    ) -> list[MemoryRecord]:
        filters: dict[str, Any] = {"status": MemoryStatus.ACTIVE.value}
        if memory_types:
            filters["type"] = [t.value for t in memory_types]
        return await self.store.scan(
            tenant_id,
            filters=filters,
            order_by="-timestamp",
            limit=limit,
        )

    async def _store_prospective_indexes(
        self,
        records: list[MemoryRecord],
        unified_results: list[UnifiedExtractionResult | None],
    ) -> None:
        """Store the LLM's forward-looking implications as linked, searchable records.

        One ``embed_batch`` for the whole write, not one per source record: in a batch
        of N chunks the per-record form issued N small embedding calls.

        There is deliberately no fallback to a dedicated indexer when the unified result
        carries no implications. That fallback made one extra LLM call *per record*, on
        a path where the LLM is already 95.8% of write latency.
        """
        from ...core.config import get_settings

        features = get_settings().features
        if not features.prospective_indexing_enabled:
            return

        pairs: list[tuple[MemoryRecord, str]] = []
        for record, unified in zip(records, unified_results, strict=False):
            rec_meta = record.metadata if isinstance(record.metadata, dict) else {}
            rec_ep = str(rec_meta.get("epistemic_state") or "").strip().lower()
            rec_commit = str(rec_meta.get("commit_status") or "").strip().lower()
            if (
                rec_ep in {"pending", "unverified", "quarantined"}
                or rec_commit in {"simulated", "expired_intention"}
                or rec_meta.get("version_conflict") is True
            ):
                continue
            implications = getattr(unified, "prospective_implications", None) if unified else None
            if not implications:
                from ..prospective import ProspectiveMemoryEngine

                implications = ProspectiveMemoryEngine.induce_implication_strings(
                    record.text, max_count=getattr(features, "prospective_index_count", 4)
                )
            for text in (implications or [])[: getattr(features, "prospective_index_count", 4)]:
                pairs.append((record, text))
        if not pairs:
            return

        try:
            embeddings = await self.embeddings.embed_batch([text for _r, text in pairs])
            await asyncio.gather(
                *[
                    self.store.upsert(self._prospective_record(record, text, emb.embedding))
                    for (record, text), emb in zip(pairs, embeddings, strict=True)
                ],
                return_exceptions=True,
            )
        except Exception as exc:
            structlog.get_logger(__name__).warning(
                "prospective_index_storage_failed",
                error=str(exc),
                count=len(pairs),
            )

    @staticmethod
    def _prospective_record(
        source: MemoryRecord, text: str, embedding: list[float]
    ) -> MemoryRecordCreate:
        """One implication, tagged so it can never be mistaken for user testimony."""
        digest = hashlib.sha256(text.encode()).hexdigest()[:12]
        return MemoryRecordCreate(
            tenant_id=source.tenant_id,
            context_tags=list(source.context_tags or []),
            source_session_id=source.source_session_id,
            agent_id=source.agent_id,
            namespace=source.namespace,
            type=MemoryType.EPISODIC_EVENT,
            text=text,
            key=f"prospective:{source.id}:{digest}",
            embedding=embedding,
            entities=[],
            relations=[],
            metadata={
                "prospective_source_id": str(source.id),
                "parent_id": str(source.id),
                "prospective_source_text": source.text[:500],
                "is_prospective_index": True,
            },
            timestamp=source.timestamp,
            confidence=source.confidence * 0.9,
            importance=source.importance * 0.8,
            provenance=Provenance(
                source=MemorySource.AGENT_INFERRED,
                evidence_refs=[str(source.id)],
            ),
        )

    def _generate_key(
        self,
        chunk: SemanticChunk,
        memory_type: MemoryType,
        request_metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Generate a stable, unique key for deduplication.

        Uses a content-based hash so that distinct facts sharing the same
        first entity (e.g. "Italian food" vs "Italian music") receive
        different keys and are never silently overwritten.
        """
        if memory_type not in (
            MemoryType.PREFERENCE,
            MemoryType.SEMANTIC_FACT,
            MemoryType.CONSTRAINT,
        ):
            return None

        text_normalized = chunk.text.strip().lower()
        content_hash = hashlib.sha256(text_normalized.encode()).hexdigest()[:16]

        # Include first entity for human readability
        entity_prefix = ""
        if chunk.entities:
            entity_prefix = chunk.entities[0].lower().replace(" ", "_") + ":"

        base_key = f"{memory_type.value}:{entity_prefix}{content_hash}"
        chunk_meta = getattr(chunk, "metadata", None) or {}
        req_meta = request_metadata or {}
        write_intent = (
            str(
                req_meta.get("write_intent")
                or req_meta.get("intent")
                or chunk_meta.get("write_intent")
                or chunk_meta.get("intent")
                or ""
            )
            .strip()
            .lower()
        )
        logical_id = str(req_meta.get("logical_id") or chunk_meta.get("logical_id") or "").strip()
        attempt_id = str(req_meta.get("attempt_id") or chunk_meta.get("attempt_id") or "").strip()
        if write_intent:
            base_key = f"{base_key}:intent:{write_intent}"[:190]
        if attempt_id:
            base_key = f"{base_key}:attempt:{logical_id}:{attempt_id}"[:190]
        return base_key
