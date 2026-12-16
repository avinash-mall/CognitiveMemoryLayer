"""Memory orchestrator: coordinates all memory operations."""

import asyncio
import contextlib
import inspect
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock
from uuid import UUID

from cml_contracts.models import (
    DMNEffectorKind,
    DMNOutreachAckResponse,
    DMNOutreachItem,
    DMNOutreachListResponse,
    DMNRunResponse,
    DMNStatusResponse,
    HomeostaticDriveState,
)

from ..consolidation.worker import ConsolidationWorker
from ..core.enums import MemoryStatus, MemoryType
from ..core.exceptions import MemoryAccessDenied, MemoryNotFoundError
from ..core.schemas import MemoryPacket
from ..dmn import DMNWorker, HomeostaticDriveController, SalienceActivityTracker
from ..forgetting.delete_generation_barrier import DeleteGenerationBarrier
from ..forgetting.worker import ForgettingWorker
from ..memory.hippocampal.store import HippocampalStore
from ..memory.neocortical.store import NeocorticalStore
from ..memory.working.manager import WorkingMemoryManager
from ..reconsolidation.service import ReconsolidationService
from ..storage.base import MemoryStoreBase
from ..storage.noop_stores import NoOpFactStore, NoOpGraphStore
from ._write_pipeline import WritePathConfig, WritePipelineMixin

if TYPE_CHECKING:
    from ..memory.neocortical.fact_store import SemanticFactStore
    from ..retrieval.memory_retriever import MemoryRetriever
    from ..storage.connection import DatabaseManager
    from ..storage.neo4j import Neo4jGraphStore
    from ..storage.postgres import PostgresMemoryStore
else:
    try:
        from ..memory.neocortical.fact_store import SemanticFactStore
        from ..storage.connection import DatabaseManager
        from ..storage.neo4j import Neo4jGraphStore
        from ..storage.postgres import PostgresMemoryStore
    except ImportError:
        SemanticFactStore = None
        DatabaseManager = Any
        Neo4jGraphStore = None
        PostgresMemoryStore = None
from ..utils.embeddings import CachedEmbeddings, EmbeddingClient, get_embedding_client
from ..utils.llm import LLMClient, get_internal_llm_client
from ..utils.logging_config import get_logger

logger = get_logger(__name__)

_SESSION_CONTEXT_LIMIT = 50  # Max memories to return in session context


def _invalidate_subconscious_cache(tenant_id: str | None) -> None:
    """Best-effort invalidation of the tenant's subconscious resonance cache."""
    if not tenant_id:
        return
    try:
        from ..subconscious import invalidate_tenant_resonance

        invalidate_tenant_resonance(tenant_id)
    except Exception:
        pass


class MemoryOrchestrator(WritePipelineMixin):
    """
    Main orchestrator for all memory operations.
    Coordinates working memory, hippocampal, neocortical, retrieval, reconsolidation,
    consolidation, and forgetting.
    """

    def __init__(
        self,
        working_memory: WorkingMemoryManager,
        hippocampal: HippocampalStore,
        neocortical: NeocorticalStore,
        retriever: "MemoryRetriever",
        reconsolidation: ReconsolidationService,
        consolidation: ConsolidationWorker,
        forgetting: ForgettingWorker,
        dmn_store: Any | None = None,
        procedural_engine: Any | None = None,
        windowed_consolidator: Any | None = None,
        dopamine_rpe: Any | None = None,
        preplay_simulator: Any | None = None,
        invalidation_fence: Any | None = None,
        premise_ledger: Any | None = None,
        delete_generation_barrier: Any | None = None,
        dmn_worker: Any | None = None,
        activity_tracker: SalienceActivityTracker | None = None,
    ):
        self.working_memory = working_memory
        self.hippocampal = hippocampal
        self.neocortical = neocortical
        self.retriever = retriever
        self.reconsolidation = reconsolidation
        self.consolidation = consolidation
        self.forgetting = forgetting
        self.dmn_store = dmn_store
        self.procedural_engine = procedural_engine
        self.windowed_consolidator = windowed_consolidator
        self.dopamine_rpe = dopamine_rpe
        self.preplay_simulator = preplay_simulator
        self.invalidation_fence = invalidation_fence
        self.premise_ledger = premise_ledger
        self.delete_generation_barrier = (
            delete_generation_barrier
            if delete_generation_barrier is not None
            else DeleteGenerationBarrier()
        )
        self.activity_tracker: SalienceActivityTracker = (
            activity_tracker if activity_tracker is not None else SalienceActivityTracker()
        )
        self.dmn_worker: DMNWorker | None = None
        if dmn_worker is not None:
            self.dmn_worker = dmn_worker
            if (
                not isinstance(self.dmn_worker, MagicMock)
                and getattr(self.dmn_worker, "on_tombstones_propagated", None) is None
            ):
                self.dmn_worker.on_tombstones_propagated = self._on_dmn_tombstones_propagated
        elif self.hippocampal is not None and not isinstance(self.hippocampal, MagicMock):
            store = getattr(self.hippocampal, "store", None) or getattr(
                self.hippocampal, "vector_store", None
            )
            if store is not None and not isinstance(store, MagicMock):
                self.dmn_worker = DMNWorker(
                    store,
                    activity_tracker=self.activity_tracker,
                    llm_client=getattr(self.retriever, "llm_client", None)
                    if self.retriever is not None and not isinstance(self.retriever, MagicMock)
                    else None,
                    embedding_client=getattr(self.hippocampal, "embeddings", None),
                    windowed_consolidator=self.windowed_consolidator,
                    consolidation_worker=self.consolidation
                    if not isinstance(self.consolidation, MagicMock)
                    else None,
                    forgetting_worker=self.forgetting
                    if not isinstance(self.forgetting, MagicMock)
                    else None,
                    neocortical_store=self.neocortical
                    if not isinstance(self.neocortical, MagicMock)
                    else None,
                    on_tombstones_propagated=self._on_dmn_tombstones_propagated,
                    working_memory=self.working_memory
                    if not isinstance(self.working_memory, MagicMock)
                    else None,
                    retriever=self.retriever
                    if self.retriever is not None and not isinstance(self.retriever, MagicMock)
                    else None,
                )
        if (
            self.retriever is not None
            and not isinstance(self.retriever, MagicMock)
            and getattr(self.retriever, "delete_generation_barrier", None) is None
        ):
            try:
                self.retriever.delete_generation_barrier = self.delete_generation_barrier
            except Exception:
                pass

    def _foreground_store(self) -> Any | None:
        hipp = getattr(self, "hippocampal", None)
        if hipp is None:
            return None
        store = getattr(hipp, "store", None) or getattr(hipp, "vector_store", None)
        if store is None or isinstance(store, MagicMock):
            return None
        return store

    def _on_dmn_tombstones_propagated(self, tenant_id: str) -> None:
        """Invalidate derived caches when Stage 3 DMN forgetting removes records."""
        assoc = getattr(self.retriever, "associative_adapter", None)
        if (
            assoc is not None
            and not isinstance(assoc, MagicMock)
            and hasattr(assoc, "invalidate_tenant_cache")
        ):
            try:
                assoc.invalidate_tenant_cache(tenant_id)
            except Exception:
                pass
        _invalidate_subconscious_cache(tenant_id)

    def _get_activity_tracker(self) -> SalienceActivityTracker:
        tracker = getattr(self, "activity_tracker", None)
        if tracker is None:
            tracker = SalienceActivityTracker()
            self.activity_tracker = tracker
        return tracker

    def _notify_drive_controller(self) -> HomeostaticDriveController | None:
        worker = getattr(self, "dmn_worker", None)
        if worker is None or isinstance(worker, MagicMock):
            return None
        dc = getattr(worker, "drive_controller", None)
        if dc is None or isinstance(dc, MagicMock):
            return None
        return dc

    def _require_dmn_worker(self) -> DMNWorker:
        worker = getattr(self, "dmn_worker", None)
        if worker is None:
            hipp = getattr(self, "hippocampal", None)
            ret = getattr(self, "retriever", None)
            cons = getattr(self, "consolidation", None)
            forg = getattr(self, "forgetting", None)
            neo = getattr(self, "neocortical", None)
            wm = getattr(self, "working_memory", None)
            store = self._foreground_store()
            worker = DMNWorker(
                store,
                activity_tracker=self._get_activity_tracker(),
                llm_client=getattr(ret, "llm_client", None)
                if ret is not None and not isinstance(ret, MagicMock)
                else None,
                embedding_client=getattr(hipp, "embeddings", None)
                if hipp is not None and not isinstance(hipp, MagicMock)
                else None,
                windowed_consolidator=getattr(self, "windowed_consolidator", None),
                consolidation_worker=cons
                if cons is not None and not isinstance(cons, MagicMock)
                else None,
                forgetting_worker=forg
                if forg is not None and not isinstance(forg, MagicMock)
                else None,
                neocortical_store=neo
                if neo is not None and not isinstance(neo, MagicMock)
                else None,
                on_tombstones_propagated=self._on_dmn_tombstones_propagated,
                working_memory=wm if wm is not None and not isinstance(wm, MagicMock) else None,
                retriever=ret if ret is not None and not isinstance(ret, MagicMock) else None,
            )
            self.dmn_worker = worker
        return worker

    @classmethod
    async def create(cls, db_manager: DatabaseManager) -> "MemoryOrchestrator":
        """Factory method to create orchestrator with all dependencies."""
        from ..core.config import get_settings

        settings = get_settings()
        internal_llm = None
        if settings.features.use_llm_enabled:
            import os

            cfg_llm = settings.llm_internal
            provider = (cfg_llm.provider or "").lower()
            if provider == "openai" and not cfg_llm.base_url:
                has_key = bool(cfg_llm.api_key or os.environ.get("OPENAI_API_KEY", ""))
            else:
                has_key = bool(
                    cfg_llm.api_key
                    or os.environ.get("LLM_INTERNAL__API_KEY")
                    or os.environ.get("OPENAI_API_KEY")
                    or os.environ.get("OPENROUTER_API_KEY")
                )
            is_local_compat = bool(
                cfg_llm.base_url
                and any(
                    h in cfg_llm.base_url for h in ("localhost", "127.0.0.1", "0.0.0.0", "host.")
                )
            )
            if (
                provider in ("openai", "gemini", "claude", "anthropic")
                and not has_key
                and not is_local_compat
            ):
                logger.warning(
                    "internal_llm_missing_api_key_fallback",
                    extra={"provider": provider, "model": cfg_llm.model},
                )
            else:
                internal_llm = get_internal_llm_client()
        embedding_client: EmbeddingClient = get_embedding_client()

        # Phase 2.3: wrap with Redis cache when available and enabled
        redis_client = getattr(db_manager, "redis", None)
        if redis_client and settings.features.cached_embeddings_enabled:
            embedding_client = CachedEmbeddings(
                client=embedding_client,
                redis_client=redis_client,
                ttl_seconds=86400,
            )

        episodic_store = PostgresMemoryStore(db_manager.pg_session)
        graph_store = Neo4jGraphStore(db_manager.neo4j_driver)
        fact_store = SemanticFactStore(db_manager.pg_session)
        neocortical = NeocorticalStore(graph_store, fact_store)

        from ..storage.neo4j import initialize_graph_schema

        try:
            await initialize_graph_schema(graph_store)
        except Exception as exc:
            logger.warning("neo4j_schema_init_failed", extra={"error": str(exc)})

        working_memory = WorkingMemoryManager(redis_client=redis_client)
        from ..extraction.unified_write_extractor import UnifiedWritePathExtractor

        unified_extractor = UnifiedWritePathExtractor(internal_llm) if internal_llm else None
        hippocampal = HippocampalStore(
            vector_store=episodic_store,
            embedding_client=embedding_client,
            unified_extractor=unified_extractor,
        )

        from ..consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
        from ..memory.dmn import PersistentDMNStore
        from ..memory.procedural import ProceduralMemoryEngine
        from ..reconsolidation.dopamine_rpe import DopamineRPEEngine
        from ..retrieval.memory_retriever import MemoryRetriever
        from ..retrieval.preplay import HippocampalPreplaySimulator

        dmn_store = PersistentDMNStore(pg_session_factory=db_manager.pg_session)
        procedural_engine = ProceduralMemoryEngine(
            embedding_client=embedding_client,
            pg_session_factory=db_manager.pg_session,
        )

        retriever = MemoryRetriever(
            hippocampal=hippocampal,
            neocortical=neocortical,
            llm_client=internal_llm,
            working_memory=working_memory,
            dmn_store=dmn_store,
            procedural_engine=procedural_engine,
        )

        raw_wsize = getattr(settings.features, "windowed_consolidation_turn_size", 18)
        wsize = raw_wsize if isinstance(raw_wsize, int) else 18
        windowed_consolidator = WindowedMicroSleepConsolidator(
            episodic_store=episodic_store,
            neocortical_store=neocortical,
            embedding_client=embedding_client,
            llm_client=internal_llm,
            dmn_store=dmn_store,
            window_size=wsize,
            procedural_engine=procedural_engine,
        )
        dopamine_rpe = DopamineRPEEngine(
            episodic_store=episodic_store,
            neocortical_store=neocortical,
            procedural_engine=procedural_engine,
            embedding_client=embedding_client,
        )
        preplay_simulator = HippocampalPreplaySimulator(
            retriever=retriever,
            dmn_store=dmn_store,
            procedural_engine=procedural_engine,
            llm_client=internal_llm,
        )

        reconsolidation = ReconsolidationService(
            memory_store=episodic_store,
            llm_client=internal_llm,
            fact_extractor=unified_extractor,
            redis_client=redis_client,
            embedding_client=embedding_client,
            neocortical_store=neocortical,
        )

        consolidation = ConsolidationWorker(
            episodic_store=episodic_store,
            neocortical_store=neocortical,
            llm_client=internal_llm,
        )

        forgetting = ForgettingWorker(
            store=episodic_store,
            compression_llm_client=internal_llm,
        )

        activity_tracker = SalienceActivityTracker()
        dmn_worker = DMNWorker(
            episodic_store,
            activity_tracker=activity_tracker,
            llm_client=internal_llm,
            embedding_client=embedding_client,
            windowed_consolidator=windowed_consolidator,
            consolidation_worker=consolidation,
            forgetting_worker=forgetting,
            neocortical_store=neocortical,
            working_memory=working_memory,
            retriever=retriever,
        )

        return cls(
            working_memory=working_memory,
            hippocampal=hippocampal,
            neocortical=neocortical,
            retriever=retriever,
            reconsolidation=reconsolidation,
            consolidation=consolidation,
            forgetting=forgetting,
            dmn_store=dmn_store,
            procedural_engine=procedural_engine,
            windowed_consolidator=windowed_consolidator,
            dopamine_rpe=dopamine_rpe,
            preplay_simulator=preplay_simulator,
            dmn_worker=dmn_worker,
            activity_tracker=activity_tracker,
        )

    @classmethod
    async def create_lite(
        cls,
        episodic_store: MemoryStoreBase,
        embedding_client: EmbeddingClient,
        llm_client: LLMClient | None = None,
    ) -> "MemoryOrchestrator":
        """Factory for embedded lite mode: SQLite-backed Neocortical + Hypergraph + DMN parity."""
        graph_store: Any
        fact_store: Any
        is_sqlite_mem = type(episodic_store).__name__ == "SQLiteMemoryStore"
        if is_sqlite_mem:
            try:
                from cml.storage.sqlite_neocortical import SQLiteFactStore, SQLiteGraphStore

                graph_store = SQLiteGraphStore(episodic_store)
                fact_store = SQLiteFactStore(episodic_store)
            except Exception:
                graph_store = NoOpGraphStore()
                fact_store = NoOpFactStore()
        else:
            graph_store = NoOpGraphStore()
            fact_store = NoOpFactStore()
        neocortical = NeocorticalStore(graph_store, fact_store)

        working_memory = WorkingMemoryManager()
        from ..core.config import get_settings

        settings = get_settings()
        runtime_llm = llm_client if settings.features.use_llm_enabled else None

        from ..consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
        from ..extraction.unified_write_extractor import UnifiedWritePathExtractor
        from ..memory.dmn import PersistentDMNStore
        from ..memory.procedural import ProceduralMemoryEngine
        from ..reconsolidation.dopamine_rpe import DopamineRPEEngine
        from ..retrieval.memory_retriever import MemoryRetriever
        from ..retrieval.preplay import HippocampalPreplaySimulator

        lite_extractor = UnifiedWritePathExtractor(runtime_llm) if runtime_llm else None
        hippocampal = HippocampalStore(
            vector_store=episodic_store,
            embedding_client=embedding_client,
            unified_extractor=lite_extractor,
        )

        sq_ref = episodic_store if is_sqlite_mem else None
        dmn_store = PersistentDMNStore(sqlite_store=sq_ref)
        procedural_engine = ProceduralMemoryEngine(
            embedding_client=embedding_client,
            sqlite_store=sq_ref,
        )

        retriever = MemoryRetriever(
            hippocampal=hippocampal,
            neocortical=neocortical,
            llm_client=runtime_llm,
            working_memory=working_memory,
            dmn_store=dmn_store,
            procedural_engine=procedural_engine,
        )

        raw_wsize = getattr(settings.features, "windowed_consolidation_turn_size", 18)
        wsize = raw_wsize if isinstance(raw_wsize, int) else 18
        windowed_consolidator = WindowedMicroSleepConsolidator(
            episodic_store=episodic_store,
            neocortical_store=neocortical,
            embedding_client=embedding_client,
            llm_client=runtime_llm,
            dmn_store=dmn_store,
            window_size=wsize,
            procedural_engine=procedural_engine,
        )
        dopamine_rpe = DopamineRPEEngine(
            episodic_store=episodic_store,
            neocortical_store=neocortical,
            procedural_engine=procedural_engine,
            embedding_client=embedding_client,
        )
        preplay_simulator = HippocampalPreplaySimulator(
            retriever=retriever,
            dmn_store=dmn_store,
            procedural_engine=procedural_engine,
            llm_client=runtime_llm,
        )

        reconsolidation = ReconsolidationService(
            memory_store=episodic_store,
            llm_client=runtime_llm,
            fact_extractor=lite_extractor,
            redis_client=None,
            embedding_client=embedding_client,
            neocortical_store=neocortical,
        )

        consolidation = ConsolidationWorker(
            episodic_store=episodic_store,
            neocortical_store=neocortical,
            llm_client=runtime_llm,
        )

        forgetting = ForgettingWorker(
            store=episodic_store,
            compression_llm_client=runtime_llm,
        )

        activity_tracker = SalienceActivityTracker()
        dmn_worker = DMNWorker(
            episodic_store,
            activity_tracker=activity_tracker,
            llm_client=runtime_llm,
            embedding_client=embedding_client,
            windowed_consolidator=windowed_consolidator,
            consolidation_worker=consolidation,
            forgetting_worker=forgetting,
            neocortical_store=neocortical,
            working_memory=working_memory,
            retriever=retriever,
        )

        return cls(
            working_memory=working_memory,
            hippocampal=hippocampal,
            neocortical=neocortical,
            retriever=retriever,
            reconsolidation=reconsolidation,
            consolidation=consolidation,
            forgetting=forgetting,
            dmn_store=dmn_store,
            procedural_engine=procedural_engine,
            windowed_consolidator=windowed_consolidator,
            dopamine_rpe=dopamine_rpe,
            preplay_simulator=preplay_simulator,
            dmn_worker=dmn_worker,
            activity_tracker=activity_tracker,
        )

    async def write(
        self,
        tenant_id: str,
        content: str,
        context_tags: list[str] | None = None,
        session_id: str | None = None,
        memory_type: Any | None = None,
        metadata: dict[str, Any] | None = None,
        turn_id: str | None = None,
        agent_id: str | None = None,
        namespace: str | None = None,
        timestamp: datetime | None = None,
        eval_mode: bool = False,
        media: list[dict[str, Any]] | None = None,
        skip_llm_extraction: bool = False,
    ) -> dict[str, Any]:
        """Write new information (plus optional multimodal media) to memory. Holistic: tenant-only."""
        import time as _time

        async with self._get_activity_tracker().track_foreground(
            tenant_id, is_mutation=True, store=self._foreground_store()
        ):
            return await self._write_impl(
                tenant_id=tenant_id,
                content=content,
                context_tags=context_tags,
                session_id=session_id,
                memory_type=memory_type,
                metadata=metadata,
                turn_id=turn_id,
                agent_id=agent_id,
                namespace=namespace,
                timestamp=timestamp,
                eval_mode=eval_mode,
                media=media,
                skip_llm_extraction=skip_llm_extraction,
                _time=_time,
            )

    async def _write_impl(
        self,
        *,
        tenant_id: str,
        content: str,
        context_tags: list[str] | None,
        session_id: str | None,
        memory_type: Any | None,
        metadata: dict[str, Any] | None,
        turn_id: str | None,
        agent_id: str | None,
        namespace: str | None,
        timestamp: datetime | None,
        eval_mode: bool,
        media: list[dict[str, Any]] | None,
        skip_llm_extraction: bool,
        _time: Any,
    ) -> dict[str, Any]:
        _t0 = _time.perf_counter()

        if self.invalidation_fence is not None and isinstance(metadata, dict):
            fence_target = metadata.get("target_key_or_id") or metadata.get("target_id")
            w_gen = metadata.get("write_generation")
            p_gen = metadata.get("plan_generation")
            if fence_target and (w_gen is not None or p_gen is not None):
                allowed, receipt = self.invalidation_fence.validate_write(
                    tenant_id,
                    str(fence_target),
                    write_generation=int(w_gen) if w_gen is not None else None,
                    plan_generation=int(p_gen) if p_gen is not None else None,
                    operation="orchestrator_write",
                )
                if not allowed and receipt is not None:
                    refused_resp: dict[str, Any] = {
                        "memory_id": None,
                        "chunks_created": 0,
                        "message": "Write refused by commit-point invalidation fence",
                        "status": "refused_by_invalidation_fence",
                        "invalidation_fence_receipt": receipt.to_dict(),
                    }
                    if eval_mode:
                        refused_resp["eval_outcome"] = "skipped"
                        refused_resp["eval_reason"] = "refused_by_invalidation_fence"
                    return refused_resp

        raw_media = media or ((metadata or {}).get("media") if isinstance(metadata, dict) else None)
        if raw_media and isinstance(raw_media, list):
            try:
                from ..core.config import get_settings as _get_mm_settings

                if getattr(_get_mm_settings().features, "perirhinal_multimodal_enabled", True):
                    from ..memory.sensory.perirhinal import PerirhinalSensoryStream

                    descriptors = await PerirhinalSensoryStream.extract_descriptors(
                        raw_media, llm_client=getattr(self.retriever, "llm_client", None)
                    )
                    if descriptors:
                        content = PerirhinalSensoryStream.enrich_content_with_sensory(
                            content, descriptors
                        )
                        metadata = dict(metadata or {})
                        metadata["perirhinal_descriptors"] = descriptors
            except Exception as exc:
                logger.debug("perirhinal_write_enrich_failed", extra={"error": str(exc)})

        turn_role = self._resolve_turn_role(context_tags, metadata, memory_type)
        chunks_for_encoding = await self._phase_ingest(
            tenant_id, content, session_id, turn_id, timestamp, role=turn_role
        )
        _t_ingest = _time.perf_counter()

        if not chunks_for_encoding:
            return self._empty_write_response(eval_mode)

        # Resolve memory_type override if provided (deferred import for circular dep)
        from ..core.enums import MemoryType as _MemoryType

        is_untrusted_external = (
            isinstance(metadata, dict) and metadata.get("source_trust") == "untrusted_external"
        )
        if is_untrusted_external:
            skip_llm_extraction = True

        epistemic_state = (
            str((metadata or {}).get("epistemic_state") or "").strip().lower()
            if isinstance(metadata, dict)
            else ""
        )
        is_pending_epistemic = epistemic_state in {"pending", "unverified", "quarantined"}

        _memory_type_override = None
        if memory_type is not None:
            if isinstance(memory_type, _MemoryType):
                _memory_type_override = memory_type
            else:
                try:
                    _memory_type_override = (
                        _MemoryType(memory_type)
                        if isinstance(memory_type, str)
                        else _MemoryType(memory_type.value)
                    )
                except (ValueError, AttributeError):
                    logger.warning(
                        "invalid_memory_type_override",
                        extra={"memory_type": str(memory_type), "tenant_id": tenant_id},
                    )

        if (is_untrusted_external or is_pending_epistemic) and (
            _memory_type_override is None
            or _memory_type_override
            in (
                _MemoryType.CONSTRAINT,
                _MemoryType.PREFERENCE,
                _MemoryType.PROCEDURE,
            )
        ):
            _memory_type_override = _MemoryType.EPISODIC_EVENT

        # Resolve all feature flags once (S-02: no repeated get_settings() in phases)
        from ..core.config import get_settings as _get_settings

        wpc = WritePathConfig.from_settings(
            _get_settings(),
            has_unified_extractor=getattr(self.hippocampal, "unified_extractor", None) is not None,
        )
        # eval_mode skips the *batched* unified extraction and constraint deactivation.
        # Note it does not skip LLM enrichment: encode_batch re-runs unified extraction
        # per chunk when unified_results is None, so eval mode substitutes N per-chunk
        # extract() calls for one extract_batch(). Deactivation stays skipped because it
        # is the one phase here that makes extra LLM calls (detect_supersession).
        if not eval_mode and not skip_llm_extraction:
            unified_results = await self._phase_unified_extraction(chunks_for_encoding, wpc)
        else:
            unified_results = None
        _t_unified = _time.perf_counter()

        if not (is_untrusted_external or is_pending_epistemic):
            await self._phase_deactivate_constraints(
                tenant_id,
                chunks_for_encoding,
                unified_results,
                wpc,
                fast_only=(eval_mode or skip_llm_extraction),
            )
        _t_deactivate = _time.perf_counter()

        (
            stored,
            gate_results,
            unified_results,
            stored_chunks,
        ) = await self._phase_encode_and_store(
            tenant_id=tenant_id,
            chunks=chunks_for_encoding,
            context_tags=context_tags,
            session_id=session_id,
            agent_id=agent_id,
            namespace=namespace,
            metadata=metadata,
            memory_type_override=_memory_type_override,
            eval_mode=eval_mode,
            unified_results=unified_results,
            skip_llm_extraction=skip_llm_extraction,
        )
        _t_encode = _time.perf_counter()

        # Record ONLY WriteGate-approved, PII-redacted records into Working Memory
        if (stored or metadata) and hasattr(self.working_memory, "record_stored_records"):
            await self.working_memory.record_stored_records(
                tenant_id=tenant_id,
                scope_id=session_id or tenant_id,
                records=stored,
                role=turn_role,
                metadata=metadata,
                context_tags=context_tags,
            )

        # These run on the eval path too. They used to be skipped as "low-quality
        # neocortical data", but _sync_to_graph is the only writer of Neo4j entities and
        # relations in the codebase, so skipping it left the graph empty for every eval
        # tenant — and the LoCoMo-Plus multi-hop score was therefore measured against
        # nothing. Same for the fact prong: no write-time facts meant _retrieve_facts had
        # nothing to return. None of the three calls an LLM; the latency argument for
        # skipping them does not hold.
        graph_task = (
            asyncio.create_task(self._sync_to_graph(tenant_id, stored))
            if (stored and not is_pending_epistemic)
            else None
        )
        # stored_chunks is positionally aligned with stored / unified_results
        # (one entry per stored record), so stored[idx] always corresponds to
        # chunks[idx] in both phases — even when the write gate skipped some
        # chunks or an upsert was dropped.
        if not (is_untrusted_external or is_pending_epistemic):
            _facts_coro = self._phase_write_time_facts(
                tenant_id,
                stored_chunks,
                stored,
                unified_results,
                timestamp,
                wpc,
            )
            _constraints_coro = self._phase_write_constraints(
                tenant_id, stored_chunks, stored, unified_results, timestamp, wpc
            )
            await asyncio.gather(_facts_coro, _constraints_coro)
        _t_facts = _time.perf_counter()
        _t_constraints = _t_facts

        # Awaited here, not inside the block that created it: an un-awaited task is
        # GC-eligible mid-flight, which is how graph writes would silently vanish.
        if graph_task is not None:
            try:
                await asyncio.wait_for(graph_task, timeout=2.0)
            except Exception as exc:
                logger.warning("graph_sync_incomplete", extra={"error": str(exc)})
        _t_graph = _time.perf_counter()

        logger.info(
            "write_phase_timing",
            extra={
                "tenant_id": tenant_id,
                "ingest_ms": round((_t_ingest - _t0) * 1000, 1),
                "unified_ms": round((_t_unified - _t_ingest) * 1000, 1),
                "deactivate_ms": round((_t_deactivate - _t_unified) * 1000, 1),
                "encode_ms": round((_t_encode - _t_deactivate) * 1000, 1),
                "facts_ms": round((_t_facts - _t_encode) * 1000, 1),
                "constraints_ms": round((_t_constraints - _t_facts) * 1000, 1),
                "graph_ms": round((_t_graph - _t_constraints) * 1000, 1),
                "total_ms": round((_t_graph - _t0) * 1000, 1),
            },
        )
        _invalidate_subconscious_cache(tenant_id)
        dc = self._notify_drive_controller()
        if dc is not None and dc.is_enabled():
            new_goals: list[str] = []
            if isinstance(metadata, dict):
                raw_goal = metadata.get("goal") or metadata.get("active_goal")
                if raw_goal:
                    new_goals.append(str(raw_goal))
                raw_goals = metadata.get("goals")
                if isinstance(raw_goals, (list, tuple)):
                    new_goals.extend(str(g) for g in raw_goals if g)
            if (
                context_tags
                and any("goal" in str(t).lower() for t in context_tags)
                and not new_goals
            ):
                new_goals.append(content[:160])
            for rec in stored:
                rec_meta = getattr(rec, "metadata", None)
                rec_text = str(getattr(rec, "text", "") or "")
                if (
                    "[goal]" in rec_text.lower()
                    or rec_text.lower().startswith("goal:")
                    or (
                        isinstance(rec_meta, dict)
                        and (rec_meta.get("is_goal") or rec_meta.get("goal"))
                    )
                ):
                    new_goals.append(
                        str(rec_meta.get("goal"))
                        if isinstance(rec_meta, dict) and rec_meta.get("goal")
                        else rec_text[:160]
                    )
            has_error = bool(
                (isinstance(metadata, dict) and (metadata.get("error") or metadata.get("is_error")))
                or (context_tags and any("error" in str(t).lower() for t in context_tags))
            )
            if stored or new_goals or is_pending_epistemic or has_error:
                dc.record_write_impulse(
                    tenant_id,
                    chunks_stored=len(stored),
                    new_goals=new_goals,
                    has_pending_conflict=is_pending_epistemic,
                    has_error=has_error,
                )
        return self._build_write_response(stored, gate_results, eval_mode)

    async def write_batch(
        self,
        tenant_id: str,
        turns: list[dict[str, Any]],
        eval_mode: bool = False,
    ) -> dict[str, Any]:
        """Write multiple turns to memory in a single call.

        Each item in *turns* is a dict with keys matching WriteMemoryRequest:
        content, session_id, metadata, turn_id, timestamp (optional).
        Returns aggregate stats.

        Turns are processed concurrently in micro-batches so that the
        BatchingEmbeddingClient can coalesce GPU encode calls.
        """
        import time as _time

        async with self._get_activity_tracker().track_foreground(
            tenant_id, is_mutation=True, store=self._foreground_store()
        ):
            return await self._write_batch_impl(
                tenant_id=tenant_id,
                turns=turns,
                eval_mode=eval_mode,
                _time=_time,
            )

    async def _write_batch_impl(
        self,
        *,
        tenant_id: str,
        turns: list[dict[str, Any]],
        eval_mode: bool,
        _time: Any,
    ) -> dict[str, Any]:
        _t0 = _time.perf_counter()
        total_stored = 0
        total_chunks = 0

        valid_turns = [t for t in turns if t.get("content")]
        from ..core.config import get_settings as _get_wb_settings

        fast_batch = bool(
            getattr(_get_wb_settings().features, "batch_write_system1_fastpath", True)
        )

        # Process in concurrent micro-batches of 8 so embedding coalescing
        # can batch GPU calls while not overwhelming DB connections.
        eval_outcomes: dict[str, int] = {"stored": 0, "skipped": 0}
        eval_details: list[dict[str, Any]] = []
        _micro_batch = 8
        for batch_start in range(0, len(valid_turns), _micro_batch):
            batch = valid_turns[batch_start : batch_start + _micro_batch]
            coros = [
                self.write(
                    tenant_id=tenant_id,
                    content=turn["content"],
                    context_tags=turn.get("context_tags"),
                    session_id=turn.get("session_id"),
                    memory_type=turn.get("memory_type"),
                    namespace=turn.get("namespace"),
                    metadata=turn.get("metadata"),
                    turn_id=turn.get("turn_id"),
                    timestamp=turn.get("timestamp"),
                    eval_mode=eval_mode,
                    skip_llm_extraction=fast_batch,
                )
                for turn in batch
            ]
            results = await asyncio.gather(*coros, return_exceptions=True)
            for turn_in, r in zip(batch, results, strict=False):
                if isinstance(r, BaseException):
                    logger.warning("write_batch_turn_error", error=str(r))
                    continue
                total_chunks += r.get("chunks_created", 0)
                if r.get("memory_id"):
                    total_stored += 1
                if eval_mode:
                    outcome_str = str(
                        r.get("eval_outcome") or ("stored" if r.get("memory_id") else "skipped")
                    )
                    eval_outcomes[outcome_str] = eval_outcomes.get(outcome_str, 0) + 1
                    eval_details.append(
                        {
                            "turn_id": turn_in.get("turn_id"),
                            "session_id": turn_in.get("session_id"),
                            "eval_outcome": outcome_str,
                            "eval_reason": r.get("eval_reason", ""),
                        }
                    )

        elapsed_ms = round((_time.perf_counter() - _t0) * 1000, 1)
        logger.info(
            "write_batch_timing",
            extra={
                "tenant_id": tenant_id,
                "turns": len(turns),
                "total_ms": elapsed_ms,
                "avg_ms": round(elapsed_ms / max(len(turns), 1), 1),
            },
        )
        out_resp: dict[str, Any] = {
            "success": True,
            "turns_processed": len(valid_turns),
            "chunks_created": total_chunks,
            "message": f"Batch wrote {len(valid_turns)} turns ({elapsed_ms:.0f}ms)",
        }
        if eval_mode:
            out_resp["eval_outcomes"] = eval_outcomes
            out_resp["eval_details"] = eval_details
        _invalidate_subconscious_cache(tenant_id)
        dc = self._notify_drive_controller()
        if dc is not None and dc.is_enabled() and total_chunks > 0:
            dc.record_write_impulse(tenant_id, chunks_stored=total_chunks)
        return out_resp

    async def read(
        self,
        tenant_id: str,
        query: str,
        max_results: int = 10,
        context_filter: list[str] | None = None,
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
        probe_only: bool = False,
    ) -> MemoryPacket:
        """Retrieve relevant memories. Holistic: tenant-only."""
        effective_record_access = False if probe_only else record_access
        fg_ctx: Any = (
            contextlib.nullcontext()
            if probe_only
            else self._get_activity_tracker().track_foreground(
                tenant_id, is_mutation=False, store=self._foreground_store()
            )
        )
        async with fg_ctx:
            retrieve_kwargs: dict[str, Any] = {
                "tenant_id": tenant_id,
                "query": query,
                "max_results": max_results,
                "context_filter": context_filter,
                "memory_types": memory_types,
                "since": since,
                "until": until,
                "user_timezone": user_timezone,
                "source_session_id": source_session_id,
                "working_memory_scope_id": working_memory_scope_id,
                "namespace": namespace,
            }
            if skip_llm_probing:
                retrieve_kwargs["skip_llm_probing"] = True
            if target_model is not None:
                retrieve_kwargs["target_model"] = target_model
            if include_pending:
                merged_filters = dict(retrieve_kwargs.get("filters") or {})
                merged_filters["include_pending"] = True
                retrieve_kwargs["filters"] = merged_filters
            if effective_record_access is not None:
                retrieve_kwargs["record_access"] = effective_record_access

            packet: MemoryPacket | None = None
            for _ in range(5):
                try:
                    packet = await self.retriever.retrieve(**retrieve_kwargs)
                    break
                except TypeError as exc:
                    err_msg = str(exc)
                    if "skip_llm_probing" in err_msg and "skip_llm_probing" in retrieve_kwargs:
                        retrieve_kwargs.pop("skip_llm_probing", None)
                        continue
                    if "target_model" in err_msg and "target_model" in retrieve_kwargs:
                        retrieve_kwargs.pop("target_model", None)
                        continue
                    if "filters" in err_msg and "filters" in retrieve_kwargs:
                        retrieve_kwargs.pop("filters", None)
                        continue
                    if "record_access" in err_msg and "record_access" in retrieve_kwargs:
                        retrieve_kwargs.pop("record_access", None)
                        continue
                    raise
            if packet is None:
                packet = await self.retriever.retrieve(**retrieve_kwargs)
            if not probe_only:
                dc = self._notify_drive_controller()
                if dc is not None and dc.is_enabled():
                    rm_meta = (getattr(packet, "retrieval_meta", None) or {}).get(
                        "reality_monitoring"
                    )
                    conflicts = rm_meta.get("conflicts") if isinstance(rm_meta, dict) else None
                    if conflicts:
                        dc.record_contradiction_impulse(tenant_id, count=len(conflicts))
            return packet

    async def update(
        self,
        tenant_id: str,
        memory_id: UUID,
        text: str | None = None,
        confidence: float | None = None,
        importance: float | None = None,
        metadata: dict | None = None,
        feedback: str | None = None,
    ) -> dict[str, Any]:
        """Update an existing memory. Holistic: tenant-only."""
        async with self._get_activity_tracker().track_foreground(
            tenant_id, is_mutation=True, store=self._foreground_store()
        ):
            record = await self.hippocampal.store.get_by_id(memory_id)
            if not record:
                raise MemoryNotFoundError(memory_id)
            if record.tenant_id != tenant_id:
                raise MemoryAccessDenied("Memory does not belong to tenant")

            patch: dict[str, Any] = {}
            if text is not None:
                patch["text"] = text
                emb_result = await self.hippocampal.embeddings.embed(text)
                patch["embedding"] = emb_result.embedding
            if confidence is not None:
                patch["confidence"] = confidence
            if importance is not None:
                patch["importance"] = importance
            if metadata is not None:
                patch["metadata"] = metadata

            if feedback == "correct":
                patch["confidence"] = min(
                    1.0, (record.confidence if confidence is None else confidence) + 0.2
                )
            elif feedback == "incorrect":
                patch["confidence"] = 0.0
                patch["status"] = MemoryStatus.DELETED.value
            elif feedback == "outdated":
                patch["valid_to"] = datetime.now(UTC)

            result = await self.hippocampal.store.update(memory_id, patch)
            if feedback == "incorrect":
                await self._propagate_tombstones_safe(tenant_id, [memory_id], action="incorrect")
            _invalidate_subconscious_cache(tenant_id)
            return {
                "version": result.version if result else 1,
            }

    async def _propagate_tombstones_detailed(
        self,
        tenant_id: str,
        forgotten_ids: list[UUID | str],
        action: str,
    ) -> dict[str, Any]:
        """Propagate tombstones across stores and report per-store verification status."""
        str_ids = [str(fid) for fid in forgotten_ids if fid]
        counts: dict[str, int] = {
            "derived_memories": 0,
            "semantic_facts": 0,
            "hypergraph_pruned": 0,
            "working_memory_evicted": 0,
            "procedural_rules": 0,
        }
        verified_stores: list[str] = ["hippocampal_store"]
        failed_or_unverifiable_stores: list[str] = []
        if not str_ids:
            return {
                "counts": counts,
                "verified_stores": verified_stores,
                "failed_or_unverifiable_stores": failed_or_unverifiable_stores,
            }

        hipp = getattr(self, "hippocampal", None)
        store = getattr(hipp, "store", None) if hipp is not None else None
        prop_mem = getattr(store, "propagate_tombstones", None) if store is not None else None
        if store is not None and not isinstance(store, MagicMock) and callable(prop_mem):
            try:
                mem_res = prop_mem(tenant_id, str_ids, action=action)
                if inspect.isawaitable(mem_res):
                    mem_res = await mem_res
                counts["derived_memories"] = int(mem_res or 0)
                verified_stores.append("hippocampal_derived")
            except Exception as exc:
                logger.warning(
                    "tombstone_propagation_memory_failed",
                    extra={"tenant_id": tenant_id, "error": str(exc)},
                )
                failed_or_unverifiable_stores.append("hippocampal_derived")

        neocortical = getattr(self, "neocortical", None)
        if neocortical is not None:
            facts = getattr(neocortical, "facts", None)
            prop_facts = getattr(facts, "propagate_tombstones", None) if facts is not None else None
            if facts is not None and not isinstance(facts, MagicMock) and callable(prop_facts):
                try:
                    fact_res = prop_facts(tenant_id, str_ids, action=action)
                    if inspect.isawaitable(fact_res):
                        fact_res = await fact_res
                    counts["semantic_facts"] = int(fact_res or 0)
                    verified_stores.append("neocortical_facts")
                except Exception as exc:
                    logger.warning(
                        "tombstone_propagation_facts_failed",
                        extra={"tenant_id": tenant_id, "error": str(exc)},
                    )
                    failed_or_unverifiable_stores.append("neocortical_facts")

            hg = getattr(neocortical, "hypergraph", None)
            if (
                hg is not None
                and not isinstance(hg, MagicMock)
                and callable(getattr(hg, "prune_episodes", None))
            ):
                try:
                    hg_res = hg.prune_episodes(tenant_id, str_ids)
                    if inspect.isawaitable(hg_res):
                        hg_res = await hg_res
                    counts["hypergraph_pruned"] = int(hg_res or 0)
                    verified_stores.append("cortical_hypergraph")
                except Exception as exc:
                    logger.warning(
                        "tombstone_propagation_hypergraph_failed",
                        extra={"tenant_id": tenant_id, "error": str(exc)},
                    )
                    failed_or_unverifiable_stores.append("cortical_hypergraph")

        wm = getattr(self, "working_memory", None)
        if (
            wm is not None
            and not isinstance(wm, MagicMock)
            and callable(getattr(wm, "evict_records", None))
        ):
            try:
                wm_res = wm.evict_records(tenant_id, str_ids)
                if inspect.isawaitable(wm_res):
                    wm_res = await wm_res
                counts["working_memory_evicted"] = int(wm_res or 0)
                verified_stores.append("working_memory")
            except Exception as exc:
                logger.warning(
                    "tombstone_propagation_working_memory_failed",
                    extra={"tenant_id": tenant_id, "error": str(exc)},
                )
                failed_or_unverifiable_stores.append("working_memory")

        retriever = getattr(self, "retriever", None)
        assoc = getattr(retriever, "associative_adapter", None) if retriever is not None else None
        if (
            assoc is not None
            and not isinstance(assoc, MagicMock)
            and callable(getattr(assoc, "invalidate_tenant_cache", None))
        ):
            try:
                assoc.invalidate_tenant_cache(tenant_id)
                verified_stores.append("associative_cache")
            except Exception as exc:
                logger.warning(
                    "tombstone_propagation_associative_failed",
                    extra={"tenant_id": tenant_id, "error": str(exc)},
                )
                failed_or_unverifiable_stores.append("associative_cache")

        proc = getattr(self, "procedural_engine", None)
        prop_proc = getattr(proc, "propagate_tombstones", None) if proc is not None else None
        if proc is not None and not isinstance(proc, MagicMock) and callable(prop_proc):
            try:
                proc_res = prop_proc(tenant_id, str_ids, action=action)
                if inspect.isawaitable(proc_res):
                    proc_res = await proc_res
                counts["procedural_rules"] = int(proc_res or 0)
                verified_stores.append("procedural_skills")
            except Exception as exc:
                logger.warning(
                    "tombstone_propagation_procedural_failed",
                    extra={"tenant_id": tenant_id, "error": str(exc)},
                )
                failed_or_unverifiable_stores.append("procedural_skills")

        prem_ledger = getattr(self, "premise_ledger", None)
        if prem_ledger is not None and not isinstance(prem_ledger, MagicMock):
            try:
                inv_res = prem_ledger.invalidate_premises(
                    tenant_id,
                    str_ids,
                    reason=f"propagate_tombstones:{action}",
                )
                counts["premise_dependents_invalidated"] = len(inv_res.invalidated_dependents)
                verified_stores.append("premise_ledger")
            except Exception as exc:
                logger.warning(
                    "tombstone_propagation_premise_ledger_failed",
                    extra={"tenant_id": tenant_id, "error": str(exc)},
                )
                failed_or_unverifiable_stores.append("premise_ledger")

        _invalidate_subconscious_cache(tenant_id)
        verified_stores.append("subconscious_cache")
        return {
            "counts": counts,
            "verified_stores": verified_stores,
            "failed_or_unverifiable_stores": failed_or_unverifiable_stores,
        }

    async def _propagate_tombstones_safe(
        self,
        tenant_id: str,
        forgotten_ids: list[UUID | str],
        action: str,
    ) -> dict[str, int]:
        """Safely propagate tombstones across hippocampal, neocortical, hypergraph, and cache layers."""
        detail = await self._propagate_tombstones_detailed(tenant_id, forgotten_ids, action)
        return dict(detail["counts"])

    async def forget(
        self,
        tenant_id: str,
        memory_ids: list[UUID] | None = None,
        query: str | None = None,
        before: datetime | None = None,
        action: str = "delete",
    ) -> dict[str, Any]:
        """Forget memories. Holistic: tenant-only.

        Collects all target IDs into a set first to avoid double-counting when
        multiple criteria overlap (MED-19).
        """
        async with self._get_activity_tracker().track_foreground(
            tenant_id, is_mutation=True, store=self._foreground_store()
        ):
            return await self._forget_impl(
                tenant_id=tenant_id,
                memory_ids=memory_ids,
                query=query,
                before=before,
                action=action,
            )

    async def _forget_impl(
        self,
        *,
        tenant_id: str,
        memory_ids: list[UUID] | None,
        query: str | None,
        before: datetime | None,
        action: str,
    ) -> dict[str, Any]:
        target_ids: set[UUID] = set()

        def owns(record) -> bool:
            return record.tenant_id == tenant_id

        # Collect IDs from explicit memory_ids (batch fetch)
        if memory_ids:
            records = await self.hippocampal.store.get_by_ids_batch(memory_ids)
            for record in records:
                if owns(record):
                    target_ids.add(record.id)

        # Collect IDs from query-based search using direct vector similarity so
        # forget(query=...) only deletes genuine matches and never wipes unrelated
        # memories promoted by retrieval RRF floors or constraint injection.
        if query:
            embeddings = getattr(self.hippocampal, "embeddings", None)
            if embeddings is not None and hasattr(self.hippocampal.store, "vector_search"):
                emb_result = await embeddings.embed(query)
                matched = await self.hippocampal.store.vector_search(
                    tenant_id,
                    emb_result.embedding,
                    top_k=100,
                    filters={"status": MemoryStatus.ACTIVE.value},
                    min_similarity=0.55,
                )
                for record in matched:
                    if owns(record):
                        target_ids.add(record.id)
            else:
                try:
                    packet = await self.retriever.retrieve(
                        tenant_id, query=query, max_results=100, record_access=False
                    )
                except TypeError as exc:
                    if "record_access" not in str(exc):
                        raise
                    packet = await self.retriever.retrieve(tenant_id, query=query, max_results=100)
                ids_from_query = [
                    mem.record.id for mem in packet.all_memories if mem.relevance_score >= 0.85
                ]
                if ids_from_query:
                    records = await self.hippocampal.store.get_by_ids_batch(ids_from_query)
                    for record in records:
                        if owns(record):
                            target_ids.add(record.id)

        # Collect IDs by time filter (cursor-based pagination)
        if before:
            from src.storage.utils import naive_utc

            before_utc = naive_utc(before)
            offset = 0
            while True:
                records = await self.hippocampal.store.scan(
                    tenant_id,
                    filters={"status": MemoryStatus.ACTIVE.value},
                    limit=500,
                    offset=offset,
                )
                if not records:
                    break
                for r in records:
                    rec_ts = naive_utc(r.timestamp)
                    if rec_ts is not None and before_utc is not None and rec_ts < before_utc:
                        target_ids.add(r.id)
                offset += len(records)

        # Apply forget action to deduplicated set
        if action == "delete":
            for mid in target_ids:
                await self.hippocampal.store.delete(mid, hard=True)
        elif action == "archive":
            for mid in target_ids:
                await self.hippocampal.store.update(
                    mid, {"status": MemoryStatus.ARCHIVED.value}, increment_version=False
                )
        elif action == "silence":
            for mid in target_ids:
                await self.hippocampal.store.update(
                    mid, {"status": MemoryStatus.SILENT.value}, increment_version=False
                )
        else:
            for mid in target_ids:
                await self.hippocampal.store.delete(mid, hard=False)

        if not target_ids:
            return {
                "affected_count": 0,
                "deletion_ack": {
                    "action": action,
                    "affected_count": 0,
                    "target_ids": [],
                    "verified_stores": ["hippocampal_store"],
                    "failed_or_unverifiable_stores": [],
                    "propagation_counts": {
                        "derived_memories": 0,
                        "semantic_facts": 0,
                        "hypergraph_pruned": 0,
                        "working_memory_evicted": 0,
                        "procedural_rules": 0,
                    },
                    "scoped_status": "noop",
                },
            }

        del_barrier = getattr(self, "delete_generation_barrier", None)
        barrier_rec = None
        if del_barrier is not None:
            barrier_rec = del_barrier.commit_and_enforce(
                tenant_id,
                [str(tid) for tid in target_ids],
                action=action,
            )

        detail = await self._propagate_tombstones_detailed(
            tenant_id, list(target_ids), action=action
        )
        ack: dict[str, Any] = {
            "action": action,
            "affected_count": len(target_ids),
            "target_ids": [str(tid) for tid in target_ids],
            "verified_stores": detail["verified_stores"],
            "failed_or_unverifiable_stores": detail["failed_or_unverifiable_stores"],
            "propagation_counts": detail["counts"],
            "scoped_status": (
                "partial_unverified"
                if detail["failed_or_unverifiable_stores"]
                else "fully_propagated"
            ),
        }
        if del_barrier is not None and barrier_rec is not None:
            if not detail["failed_or_unverifiable_stores"]:
                del_barrier.mark_propagation_verified(
                    tenant_id,
                    barrier_rec.delete_gen,
                    verified_stores=detail["verified_stores"],
                )
            ack_eval = del_barrier.evaluate_delete_ack(tenant_id, barrier_rec.delete_gen)
            ack["delete_gen"] = barrier_rec.delete_gen
            ack["deletion_stage"] = barrier_rec.stage
            ack["deletion_stage_history"] = list(barrier_rec.stage_history)
            ack["barrier_ack"] = ack_eval.ack_status
        inv_fence = getattr(self, "invalidation_fence", None)
        if inv_fence is not None:
            ack["invalidation_generations"] = inv_fence.bump_many(
                tenant_id,
                [str(tid) for tid in target_ids],
                reason=f"forget:{action}",
            )
        prem_ledger = getattr(self, "premise_ledger", None)
        if prem_ledger is not None:
            inv_res = prem_ledger.invalidate_premises(
                tenant_id,
                [str(tid) for tid in target_ids],
                reason=f"forget:{action}",
            )
            ack["invalidated_dependents"] = list(inv_res.invalidated_dependents)
            ack["premise_cycles_detected"] = [list(c) for c in inv_res.cycles_detected]
        return {
            "affected_count": len(target_ids),
            "deletion_ack": ack,
        }

    async def get_session_context(
        self,
        tenant_id: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Get full session context for LLM (messages, tool_results, scratch_pad, context_string).

        When session_id is provided, scopes retrieval to memories from that
        session only (via source_session_id filter) instead of returning all
        tenant memories.
        """
        if session_id:
            # Scoped retrieval: only memories belonging to this session
            filters: dict[str, Any] = {
                "status": MemoryStatus.ACTIVE.value,
                "source_session_id": session_id,
            }
            records = await self.hippocampal.store.scan(
                tenant_id,
                filters=filters,
                order_by="-timestamp",
                limit=_SESSION_CONTEXT_LIMIT,
            )
            # Build items directly from records
            messages = []
            tool_results = []
            scratch_pad = []
            for r in records:
                t = r.type.value if hasattr(r.type, "value") else str(r.type)
                item = {
                    "id": r.id,
                    "text": r.text,
                    "type": t,
                    "confidence": r.confidence,
                    "relevance": 1.0,
                    "timestamp": r.timestamp,
                    "metadata": r.metadata or {},
                }
                if t in ("message", "conversation"):
                    messages.append(item)
                elif t == "tool_result":
                    tool_results.append(item)
                elif t == "scratch":
                    scratch_pad.append(item)
                else:
                    messages.append(item)

            from ..core.schemas import RetrievedMemory
            from ..retrieval.packet_builder import MemoryPacketBuilder

            # Build a minimal packet for context string generation and fuse active Working Memory
            retrieved = [
                RetrievedMemory(record=r, relevance_score=1.0, retrieval_source="session")
                for r in records
            ]
            wm_slice: dict[str, Any] = {}
            if hasattr(self.working_memory, "get_executive_slice"):
                wm_slice = await self.working_memory.get_executive_slice(
                    tenant_id, scope_id=session_id
                )
                for goal_txt in wm_slice.get("active_goals", []):
                    scratch_pad.append(
                        {
                            "id": UUID(int=0),
                            "text": f"[Active Goal] {goal_txt}",
                            "type": "scratch",
                            "confidence": 0.9,
                            "relevance": 1.0,
                            "timestamp": datetime.now(UTC),
                            "metadata": {"working_memory": "active_goal"},
                        }
                    )
                for err_txt in wm_slice.get("recent_errors", []):
                    tool_results.append(
                        {
                            "id": UUID(int=0),
                            "text": err_txt,
                            "type": "tool_result",
                            "confidence": 0.9,
                            "relevance": 1.0,
                            "timestamp": datetime.now(UTC),
                            "metadata": {"working_memory": "recent_error"},
                        }
                    )
            builder = MemoryPacketBuilder()
            packet = builder.build(retrieved, query="")
            if wm_slice.get("markdown_lines"):
                packet.retrieval_meta = {"working_memory": wm_slice}
            context_string = builder.to_llm_context(packet, max_tokens=4000)
        else:
            # Fallback: tenant-wide retrieval when no session specified
            packet = await self.retriever.retrieve(
                tenant_id=tenant_id,
                query="",
                max_results=50,
            )
            messages = []
            tool_results = []
            scratch_pad = []
            for m in packet.all_memories:
                t = m.record.type.value if hasattr(m.record.type, "value") else str(m.record.type)
                item = {
                    "id": m.record.id,
                    "text": m.record.text,
                    "type": t,
                    "confidence": m.record.confidence,
                    "relevance": m.relevance_score,
                    "timestamp": m.record.timestamp,
                    "metadata": m.record.metadata or {},
                }
                if t in ("message", "conversation"):
                    messages.append(item)
                elif t == "tool_result":
                    tool_results.append(item)
                elif t == "scratch":
                    scratch_pad.append(item)
                else:
                    messages.append(item)
            from ..retrieval.packet_builder import MemoryPacketBuilder

            builder = MemoryPacketBuilder()
            context_string = builder.to_llm_context(packet, max_tokens=4000)

        return {
            "messages": messages,
            "tool_results": tool_results,
            "scratch_pad": scratch_pad,
            "context_string": context_string,
        }

    async def delete_all(
        self,
        tenant_id: str,
    ) -> int:
        """Delete all memories for a tenant (GDPR). Holistic: tenant-only. Paginates until none left."""
        if hasattr(self.working_memory, "clear_tenant"):
            await self.working_memory.clear_tenant(tenant_id)
        affected = 0
        deleted_ids: list[str] = []
        while True:
            records = await self.hippocampal.store.scan(tenant_id, limit=1000)
            if not records:
                break
            for r in records:
                await self.hippocampal.store.delete(r.id, hard=True)
                deleted_ids.append(str(r.id))
                affected += 1
        del_barrier = getattr(self, "delete_generation_barrier", None)
        if del_barrier is not None and deleted_ids:
            rec_b = del_barrier.commit_and_enforce(tenant_id, deleted_ids, action="delete_all")
            del_barrier.mark_propagation_verified(
                tenant_id, rec_b.delete_gen, verified_stores=["hippocampal_store"]
            )
        _invalidate_subconscious_cache(tenant_id)
        return affected

    async def get_stats(
        self,
        tenant_id: str,
    ) -> dict[str, Any]:
        """Get memory statistics for tenant. Holistic: tenant-only.

        Uses count queries per status and per type for accurate results even
        when the tenant has more than 1,000 records (MED-18).
        """
        total = await self.hippocampal.store.count(tenant_id)
        active = await self.hippocampal.store.count(
            tenant_id,
            filters={"status": MemoryStatus.ACTIVE.value},
        )
        silent = await self.hippocampal.store.count(
            tenant_id,
            filters={"status": MemoryStatus.SILENT.value},
        )
        archived = await self.hippocampal.store.count(
            tenant_id,
            filters={"status": MemoryStatus.ARCHIVED.value},
        )

        # Count per type using dedicated count queries (not limited to first N records)
        by_type: dict[str, int] = {}
        for mt in MemoryType:
            cnt = await self.hippocampal.store.count(tenant_id, filters={"type": mt.value})
            if cnt > 0:
                by_type[mt.value] = cnt

        # Sample a limited set for aggregate statistics
        records = await self.hippocampal.store.scan(tenant_id, limit=1000, order_by="-timestamp")
        timestamps = [r.timestamp for r in records if r.timestamp]
        confidences = [r.confidence for r in records]
        importances = [r.importance for r in records]

        return {
            "total_memories": total,
            "active_memories": active,
            "silent_memories": silent,
            "archived_memories": archived,
            "by_type": by_type,
            "avg_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
            "avg_importance": sum(importances) / len(importances) if importances else 0.0,
            "oldest_memory": min(timestamps) if timestamps else None,
            "newest_memory": max(timestamps) if timestamps else None,
            "estimated_size_mb": total * 0.001,
        }

    async def consolidate_windowed(
        self,
        tenant_id: str,
        *,
        session_id: str | None = None,
        namespace: str | None = None,
        max_episodes: int = 2000,
        use_llm: bool | None = None,
    ) -> dict[str, int]:
        """Run Windowed Micro-Sleep Consolidation (Hyperedges + Proustian Cues + Conway + DMN)."""
        from ..consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
        from ..core.config import get_settings

        if not getattr(get_settings().features, "windowed_consolidation_enabled", True):
            return {
                "windows_processed": 0,
                "episodes_consolidated": 0,
                "facts_stored": 0,
                "hyperedges_stored": 0,
                "proustian_pointers_stored": 0,
                "chapters_stored": 0,
                "dmn_profiles_updated": 0,
                "procedural_skills": 0,
            }

        consolidator = self.windowed_consolidator
        if consolidator is None:
            consolidator = WindowedMicroSleepConsolidator(
                episodic_store=self.hippocampal.store,
                neocortical_store=self.neocortical,
                embedding_client=self.hippocampal.embeddings,
                llm_client=getattr(self.retriever, "llm_client", None),
                dmn_store=self.dmn_store,
                procedural_engine=self.procedural_engine,
            )
            self.windowed_consolidator = consolidator

        # Allow explicit on-demand System-2 LLM consolidation even when bulk write ran with use_llm=false
        prev_llm = consolidator.llm_client
        if use_llm is True and prev_llm is None:
            try:
                consolidator.llm_client = get_internal_llm_client()
            except Exception:
                pass
        elif use_llm is False:
            consolidator.llm_client = None

        try:
            res_cw = await consolidator.consolidate_tenant(
                tenant_id=tenant_id,
                session_id=session_id,
                namespace=namespace,
                max_episodes=max_episodes,
            )
            assoc = getattr(self.retriever, "associative_adapter", None)
            if assoc is not None and hasattr(assoc, "invalidate_tenant_cache"):
                assoc.invalidate_tenant_cache(tenant_id)
            _invalidate_subconscious_cache(tenant_id)
            return res_cw
        finally:
            if use_llm is False:
                consolidator.llm_client = prev_llm

    async def feedback(
        self,
        tenant_id: str,
        *,
        outcome_reward: float,
        expected_reward: float = 0.5,
        query: str | None = None,
        memory_ids: list[str] | None = None,
        correction_text: str | None = None,
        preferred_steps: list[str] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply Dopaminergic Reward Prediction Error (RPE) feedback & Procedural compilation."""
        from ..memory.procedural import ProceduralMemoryEngine
        from ..reconsolidation.dopamine_rpe import DopamineRPEEngine

        if self.dopamine_rpe is None:
            proc = self.procedural_engine or ProceduralMemoryEngine(
                embedding_client=self.hippocampal.embeddings
            )
            self.procedural_engine = proc
            self.dopamine_rpe = DopamineRPEEngine(
                episodic_store=self.hippocampal.store,
                neocortical_store=self.neocortical,
                procedural_engine=proc,
                embedding_client=self.hippocampal.embeddings,
            )

        res = await self.dopamine_rpe.process_feedback(
            tenant_id=tenant_id,
            outcome_reward=outcome_reward,
            expected_reward=expected_reward,
            query=query,
            memory_ids=memory_ids,
            correction_text=correction_text,
            preferred_steps=preferred_steps,
            session_id=session_id,
        )
        dc = self._notify_drive_controller()
        if dc is not None and dc.is_enabled():
            dc.record_rpe_impulse(
                tenant_id,
                rpe_delta=float(getattr(res, "rpe_delta", 0.0) or 0.0),
                labile_count=int(getattr(res, "memories_marked_labile", 0) or 0),
                memory_ids=memory_ids or (),
            )
        return res.to_dict()

    async def simulate(
        self,
        tenant_id: str,
        scenario: str,
        *,
        max_results: int = 12,
        context_filter: list[str] | None = None,
    ) -> dict[str, Any]:
        """Execute Hippocampal Forward Preplay / Counterfactual Simulation."""
        from ..retrieval.preplay import HippocampalPreplaySimulator

        if self.preplay_simulator is None:
            self.preplay_simulator = HippocampalPreplaySimulator(
                retriever=self.retriever,
                dmn_store=self.dmn_store,
                procedural_engine=self.procedural_engine,
                llm_client=getattr(self.retriever, "llm_client", None),
            )
        verdict = await self.preplay_simulator.simulate(
            tenant_id=tenant_id,
            scenario=scenario,
            max_results=max_results,
            context_filter=context_filter,
        )
        return verdict.to_dict()

    async def dmn_status(self, tenant_id: str) -> DMNStatusResponse:
        """Return live DMN status, quiescence state, and host resource telemetry."""
        return await self._require_dmn_worker().get_status(tenant_id)

    async def dmn_drives(self, tenant_id: str) -> HomeostaticDriveState:
        """Return continuous homeostatic drive state and effector routing for a tenant."""
        return await self._require_dmn_worker().get_drives(tenant_id)

    async def dmn_run(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        force: bool = False,
        use_llm: bool | None = None,
        run_rem_chain: bool = True,
        max_pairs: int | None = None,
        effector: DMNEffectorKind | None = None,
    ) -> DMNRunResponse:
        """Execute a DMN idle consolidation, mind-wandering, and forgetting cycle."""
        return await self._require_dmn_worker().run_cycle(
            tenant_id,
            namespace=namespace,
            force=force,
            use_llm=use_llm,
            run_rem_chain=run_rem_chain,
            max_pairs=max_pairs,
            effector=effector,
        )

    async def dmn_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        status: str | None = "pending",
        limit: int = 20,
    ) -> DMNOutreachListResponse:
        """List proactive DMN outreach items for a tenant."""
        items = await self._require_dmn_worker().list_outreach(
            tenant_id,
            namespace=namespace,
            status=status,
            limit=limit,
        )
        return DMNOutreachListResponse(
            tenant_id=tenant_id,
            items=items,
            total_count=len(items),
        )

    async def dmn_ack_outreach(
        self,
        tenant_id: str,
        outreach_id: str,
        *,
        action: str = "ack",
        snooze_seconds: int | None = None,
        feedback_note: str | None = None,
    ) -> DMNOutreachAckResponse:
        """Acknowledge, dismiss, or snooze a proactive DMN outreach item."""
        item = await self._require_dmn_worker().ack_outreach(
            tenant_id,
            outreach_id,
            action=action,
            snooze_seconds=snooze_seconds,
            feedback_note=feedback_note,
        )
        return DMNOutreachAckResponse(
            success=item is not None,
            item=item,
        )

    def dmn_subscribe_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
    ) -> AsyncIterator[DMNOutreachItem]:
        """Subscribe to real-time DMN proactive outreach events for a tenant."""
        return self._require_dmn_worker().subscribe_outreach(
            tenant_id,
            namespace=namespace,
        )
