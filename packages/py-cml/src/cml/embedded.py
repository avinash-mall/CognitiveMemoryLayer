"""Embedded CognitiveMemoryLayer — runs in-process without a server."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, Literal, cast
from uuid import UUID

from cml import _endpoints as ep
from cml._embedded_engine import ensure_engine_available
from cml.embedded_config import EmbeddedConfig
from cml.exceptions import NotFoundError, ValidationError
from cml.models import (
    DMNEffectorKind,
    DMNOutreachAckResponse,
    DMNOutreachItem,
    DMNOutreachListResponse,
    DMNRunResponse,
    DMNStatusResponse,
    ForgetResponse,
    HomeostaticDriveState,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateResponse,
    MemoryItem,
    ReadResponse,
    SessionContextResponse,
    SessionResponse,
    StatsResponse,
    SteeringVerificationResponse,
    SubconsciousRecallItem,
    TurnResponse,
    UpdateResponse,
    WriteBatchResponse,
    WriteBatchTurn,
    WriteResponse,
)
from cml.models.enums import MemoryType
from cml.utils.logging import logger

CONSOLIDATION_INTERVAL_SEC = 24 * 3600  # 24 hours
FORGETTING_INTERVAL_SEC = 24 * 3600  # 24 hours
_LAST_EMBEDDING_KEY: tuple[tuple[str, str | None], ...] | None = None


async def _consolidation_loop(orchestrator: Any, tenant_id: str) -> None:
    """Background task: run Windowed Micro-Sleep Consolidation periodically."""
    while True:
        await asyncio.sleep(CONSOLIDATION_INTERVAL_SEC)
        try:
            await orchestrator.consolidate_windowed(tenant_id=tenant_id)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Consolidation failed: %s", e)


async def _forgetting_loop(orchestrator: Any, tenant_id: str) -> None:
    """Background task: run forgetting periodically (dry_run=False)."""
    while True:
        await asyncio.sleep(FORGETTING_INTERVAL_SEC)
        try:
            await orchestrator.forgetting.run_forgetting(
                tenant_id=tenant_id, user_id=tenant_id, dry_run=False
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Forgetting loop failed: %s", e)


def _check_embedded_deps() -> None:
    """Raise if embedded dependencies are not available."""
    ensure_engine_available()


def _retrieved_to_memory_item(rec: Any) -> MemoryItem:
    """Map engine RetrievedMemory to cognitive-memory-layer MemoryItem."""
    r = rec.record
    return MemoryItem(
        id=r.id,
        text=r.text,
        type=r.type.value if hasattr(r.type, "value") else str(r.type),
        confidence=r.confidence,
        relevance=rec.relevance_score,
        timestamp=r.timestamp,
        metadata=r.metadata or {},
    )


def _packet_to_read_response(
    query: str, packet: Any, elapsed_ms: float = 0.0, response_format: str = "packet"
) -> ReadResponse:
    """Map engine MemoryPacket to ReadResponse, mirroring the server's format branches.

    Matches `src/api/routes.py`: ``"list"`` returns the flat list only and leaves the
    categorised buckets empty; ``"llm_context"`` is the only format that builds
    ``llm_context``. Embedded mode previously ignored the argument entirely — it
    filled every bucket and paid for a `to_llm_context()` call on every read,
    including the default ``"packet"`` path where the server returns None.
    """
    facts = [_retrieved_to_memory_item(m) for m in getattr(packet, "facts", [])]
    preferences = [_retrieved_to_memory_item(m) for m in getattr(packet, "preferences", [])]
    episodes = [_retrieved_to_memory_item(m) for m in getattr(packet, "recent_episodes", [])]
    procedures = [_retrieved_to_memory_item(m) for m in getattr(packet, "procedures", [])]
    constraints = [_retrieved_to_memory_item(m) for m in getattr(packet, "constraints", [])]
    all_items = facts + preferences + episodes + procedures + constraints

    if response_format == "list":
        facts, preferences, episodes, constraints = [], [], [], []

    llm_context: str | None = None
    if response_format == "llm_context":
        try:
            from src.retrieval.packet_builder import MemoryPacketBuilder

            builder = MemoryPacketBuilder()
            llm_context = builder.to_llm_context(packet, max_tokens=4000)
        except Exception as e:
            logger.warning(
                "Failed to import MemoryPacketBuilder, using fallback context: %s",
                e,
            )
            llm_context = "\n".join(f"- {m.text}" for m in all_items[:20])

    raw_meta = getattr(packet, "retrieval_meta", None)
    retrieval_meta = raw_meta if isinstance(raw_meta, dict) else None
    raw_suff = getattr(packet, "sufficiency", None)
    sufficiency = raw_suff if isinstance(raw_suff, dict) else None
    raw_open_questions = getattr(packet, "open_questions", None)
    open_questions = list(raw_open_questions) if isinstance(raw_open_questions, list) else []
    raw_warnings = getattr(packet, "warnings", None)
    warnings = list(raw_warnings) if isinstance(raw_warnings, list) else []

    return ReadResponse(
        query=query,
        memories=all_items,
        facts=facts,
        preferences=preferences,
        episodes=episodes,
        constraints=constraints,
        llm_context=llm_context,
        retrieval_meta=retrieval_meta,
        sufficiency=sufficiency,
        open_questions=open_questions,
        warnings=warnings,
        total_count=len(getattr(packet, "all_memories", all_items)),
        elapsed_ms=elapsed_ms,
    )


def _build_subconscious_config(
    *,
    subconscious_mode: Literal["auto", "explicit_cue", "latent_steering", "side_channel_only"],
    listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"],
    refractory_tokens: int | None,
    firing_threshold: float | None,
    max_injections: int | None,
    strip_recall_tags: bool,
) -> Any:
    """Construct a SubconsciousConfig from SDK keyword overrides."""
    from src.subconscious.schemas import SubconsciousConfig

    kwargs: dict[str, Any] = {"strip_recall_tags": strip_recall_tags}
    if subconscious_mode != "auto":
        kwargs["injection_style"] = subconscious_mode
    if listener_mode != "auto":
        kwargs["listener_mode"] = listener_mode
    if refractory_tokens is not None:
        kwargs["refractory_tokens"] = refractory_tokens
    if firing_threshold is not None:
        kwargs["firing_threshold"] = firing_threshold
    if max_injections is not None:
        kwargs["max_injections_per_turn"] = max_injections
    return SubconsciousConfig(**kwargs)


def _resolve_optional_intrinsic_runtime() -> Any | None:
    """Resolve the global HF intrinsic runtime if available."""
    try:
        from src.intrinsic.runtime import get_intrinsic_runtime

        return get_intrinsic_runtime()
    except Exception:
        return None


def _subconscious_result_to_response(
    result: dict[str, Any],
    *,
    fallback_model: str,
    fallback_provider: str,
) -> IntrinsicGenerateResponse:
    """Convert SubconsciousStreamOrchestrator.generate output into IntrinsicGenerateResponse."""
    recalls = [
        SubconsciousRecallItem(**r) if isinstance(r, dict) else r
        for r in (result.get("subconscious_recalls") or [])
    ]
    return IntrinsicGenerateResponse(
        text=str(result.get("text", "") or ""),
        target_model=str(result.get("target_model") or fallback_model),
        provider_used=str(result.get("provider_used") or fallback_provider),
        memories_retrieved=int(result.get("memories_retrieved", 0) or 0),
        selected_depths=list(result.get("selected_depths") or []),
        applied_mechanisms=list(result.get("applied_mechanisms") or []),
        intrinsic_injection=result.get("intrinsic_injection"),
        elapsed_ms=float(result.get("elapsed_ms", 0.0) or 0.0),
        subconscious_recalls=recalls,
        internal_context_text=result.get("internal_context_text"),
        stream_interrupts=int(result.get("stream_interrupts", 0) or 0),
    )


def _has_real_attr(obj: Any, attr: str) -> bool:
    """Return True if ``attr`` is an actual attribute or class member (ignoring MagicMock auto-attrs)."""
    if obj is None:
        return False
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict) and attr in obj_dict:
        return True
    return getattr(type(obj), attr, None) is not None


class EmbeddedCognitiveMemoryLayer:
    """In-process CognitiveMemoryLayer engine. No server, no HTTP."""

    def __init__(
        self,
        *,
        config: EmbeddedConfig | None = None,
        storage_mode: str = "lite",
        tenant_id: str = "default",
        db_path: str | None = None,
        embedding_provider: str = "local",
        llm_api_key: str | None = None,
    ) -> None:
        if config is not None:
            self._config = config
        else:
            self._config = EmbeddedConfig(
                storage_mode=storage_mode,  # type: ignore[arg-type]
                tenant_id=tenant_id,
            )
            if db_path is not None:
                self._config.database.database_url = (
                    f"sqlite+aiosqlite:///{db_path}"
                    if not db_path.startswith("sqlite")
                    else db_path
                )
            if embedding_provider != "local":
                self._config.embedding.provider = embedding_provider  # type: ignore[assignment]
            if llm_api_key is not None:
                self._config.llm.api_key = llm_api_key
        self._orchestrator: Any = None
        self._sqlite_store: Any = None
        self._initialized = False
        self._background_tasks: list[asyncio.Task[Any]] = []

    async def initialize(self) -> None:
        """Initialize storage and the memory orchestrator."""
        _check_embedded_deps()
        if self._config.storage_mode != "lite":
            raise NotImplementedError(
                "Only storage_mode='lite' is implemented. "
                "Standard/full require the server or additional wiring."
            )
        from cml.storage.sqlite_store import SQLiteMemoryStore

        db_url = self._config.database.database_url
        if db_url.startswith("sqlite+aiosqlite://"):
            raw = db_url.replace("sqlite+aiosqlite:///", "")
            # Preserve absolute path: "/tmp/foo" or "//tmp/foo" -> "/tmp/foo"; "relative" -> "relative"
            if raw.startswith("//"):
                path = raw[1:]
            elif raw.startswith("/"):
                path = raw
            else:
                path = raw.strip("/") or ":memory:"
        else:
            path = ":memory:"
        self._sqlite_store = SQLiteMemoryStore(db_path=path)
        await self._sqlite_store.initialize()

        # Build the embedding client from embedded config first, falling back to
        # repo env defaults only for fields the caller did not override.
        import os

        from src.core.config import get_settings as get_engine_settings
        from src.utils.embeddings import clear_embedding_client_cache

        embedding_env_keys = (
            "EMBEDDING_INTERNAL__PROVIDER",
            "EMBEDDING_INTERNAL__MODEL",
            "EMBEDDING_INTERNAL__LOCAL_MODEL",
            "EMBEDDING_INTERNAL__DIMENSIONS",
            "EMBEDDING_INTERNAL__API_KEY",
            "EMBEDDING_INTERNAL__BASE_URL",
        )
        previous_embedding_env = {key: os.environ.get(key) for key in embedding_env_keys}
        embedding_overrides = {
            "EMBEDDING_INTERNAL__PROVIDER": self._config.embedding.provider,
            "EMBEDDING_INTERNAL__MODEL": self._config.embedding.model,
            "EMBEDDING_INTERNAL__LOCAL_MODEL": self._config.embedding.model,
            "EMBEDDING_INTERNAL__DIMENSIONS": str(self._config.embedding.dimensions),
            "EMBEDDING_INTERNAL__API_KEY": self._config.embedding.api_key,
            "EMBEDDING_INTERNAL__BASE_URL": self._config.embedding.base_url,
        }
        global _LAST_EMBEDDING_KEY
        embedding_key = tuple(sorted(embedding_overrides.items()))
        try:
            for key, value in embedding_overrides.items():
                if value in (None, ""):
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = str(value)
            if hasattr(get_engine_settings, "cache_clear"):
                get_engine_settings.cache_clear()
            if embedding_key != _LAST_EMBEDDING_KEY:
                clear_embedding_client_cache()
                _LAST_EMBEDDING_KEY = embedding_key
            from src.utils.embeddings import get_embedding_client

            embedding_client = get_embedding_client()
        finally:
            for key, value in previous_embedding_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            if hasattr(get_engine_settings, "cache_clear"):
                get_engine_settings.cache_clear()

        llm_client: Any | None = None
        # Respect master LLM switch: in non-LLM mode, do not construct an LLM client.
        llm_enabled = False
        try:
            from src.core.config import get_settings

            s = get_settings()
            llm_enabled = bool(getattr(s.features, "use_llm_enabled", True))
            if llm_enabled:
                li = s.llm_internal
                if not self._config.llm.base_url and getattr(li, "base_url", None):
                    self._config.llm.base_url = li.base_url
                if not self._config.llm.model and getattr(li, "model", None):
                    self._config.llm.model = li.model
                if (
                    self._config.llm.provider == "openai"
                    and getattr(li, "provider", None)
                    and li.provider != "openai"
                ):
                    self._config.llm.provider = cast("Any", li.provider)
                if not self._config.llm.api_key and getattr(li, "api_key", None):
                    self._config.llm.api_key = li.api_key
                if self._config.llm.extra_body is None and getattr(li, "extra_body", None):
                    self._config.llm.extra_body = li.extra_body
        except Exception:
            llm_enabled = False

        if llm_enabled:
            provider = str(self._config.llm.provider or "").lower()
            has_key = bool(
                self._config.llm.api_key
                or os.environ.get("LLM_INTERNAL__API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or os.environ.get("OPENROUTER_API_KEY")
            )
            is_local_compat = bool(
                self._config.llm.base_url
                and any(
                    h in self._config.llm.base_url
                    for h in ("localhost", "127.0.0.1", "0.0.0.0", "host.")
                )
            )
            if (
                provider in ("openai", "gemini", "claude", "anthropic")
                and not has_key
                and not is_local_compat
            ):
                logger.warning(
                    "Embedded mode: use_llm_enabled=True with cloud provider '%s' "
                    "and no API key; falling back to llm_client=None.",
                    provider,
                )
            else:
                from src.utils.llm import OpenAICompatibleClient

                resolved_key = (
                    self._config.llm.api_key
                    or os.environ.get("LLM_INTERNAL__API_KEY")
                    or os.environ.get("OPENAI_API_KEY")
                    or os.environ.get("OPENROUTER_API_KEY")
                    or "dummy"
                )
                llm_client = OpenAICompatibleClient(
                    model=self._config.llm.model,
                    base_url=self._config.llm.base_url,
                    api_key=resolved_key,
                    extra_body=self._config.llm.extra_body,
                )

        from src.memory.orchestrator import MemoryOrchestrator

        self._orchestrator = await MemoryOrchestrator.create_lite(
            self._sqlite_store,
            embedding_client,
            llm_client,
        )

        activity_tracker = (
            getattr(self._orchestrator, "activity_tracker", None)
            if _has_real_attr(self._orchestrator, "activity_tracker")
            else None
        )
        if activity_tracker is None and _has_real_attr(self._orchestrator, "retriever"):
            from src.dmn.activity_tracker import SalienceActivityTracker

            activity_tracker = SalienceActivityTracker()
            self._orchestrator.activity_tracker = activity_tracker

        dmn_worker = (
            getattr(self._orchestrator, "dmn_worker", None)
            if _has_real_attr(self._orchestrator, "dmn_worker")
            else None
        )
        if (
            dmn_worker is None
            and activity_tracker is not None
            and _has_real_attr(self._orchestrator, "retriever")
        ):
            from src.core.config import DMNSettings
            from src.core.config import get_settings as get_dmn_app_settings
            from src.dmn.worker import DMNWorker

            try:
                base_dmn = getattr(get_dmn_app_settings(), "dmn", None) or DMNSettings()
            except Exception:
                base_dmn = DMNSettings()
            dmn_settings = base_dmn.model_copy(
                update={"idle_quiet_seconds": float(self._config.dmn_idle_quiet_seconds)}
            )
            try:
                from src.subconscious.resonance_index import invalidate_tenant_resonance

                tombstone_cb: Any = invalidate_tenant_resonance
            except Exception:
                tombstone_cb = None

            dmn_llm = (
                getattr(getattr(self._orchestrator, "retriever", None), "llm_client", None)
                or llm_client
            )
            dmn_worker_params = inspect.signature(DMNWorker.__init__).parameters
            dmn_worker_kwargs: dict[str, Any] = {
                "activity_tracker": activity_tracker,
                "llm_client": dmn_llm,
                "embedding_client": embedding_client,
                "settings": dmn_settings,
                "windowed_consolidator": getattr(self._orchestrator, "windowed_consolidator", None),
                "consolidation_worker": getattr(self._orchestrator, "consolidation", None),
                "forgetting_worker": getattr(self._orchestrator, "forgetting", None),
                "neocortical_store": getattr(self._orchestrator, "neocortical", None),
                "on_tombstones_propagated": tombstone_cb,
            }
            if "working_memory" in dmn_worker_params:
                dmn_worker_kwargs["working_memory"] = getattr(
                    self._orchestrator, "working_memory", None
                )
            if "retriever" in dmn_worker_params:
                dmn_worker_kwargs["retriever"] = getattr(self._orchestrator, "retriever", None)
            dmn_worker = DMNWorker(self._sqlite_store, **dmn_worker_kwargs)
            self._orchestrator.dmn_worker = dmn_worker
        elif (
            dmn_worker is not None
            and "dmn_idle_quiet_seconds" in self._config.model_fields_set
            and _has_real_attr(dmn_worker, "settings")
        ):
            with contextlib.suppress(Exception):
                dmn_worker.settings = dmn_worker.settings.model_copy(
                    update={"idle_quiet_seconds": float(self._config.dmn_idle_quiet_seconds)}
                )

        self._initialized = True

        if self._config.auto_consolidate:
            task = asyncio.create_task(
                _consolidation_loop(self._orchestrator, self._config.tenant_id)
            )
            self._background_tasks.append(task)
        if self._config.auto_forget:
            task = asyncio.create_task(_forgetting_loop(self._orchestrator, self._config.tenant_id))
            self._background_tasks.append(task)
        if (
            self._config.auto_dmn
            and dmn_worker is not None
            and _has_real_attr(dmn_worker, "start_background_worker")
        ):
            await dmn_worker.start_background_worker()

    def _ensure_initialized(self) -> None:
        if not self._initialized or self._orchestrator is None:
            raise RuntimeError(
                "EmbeddedCognitiveMemoryLayer not initialized. "
                "Use `async with` or call `await memory.initialize()` first."
            )

    def _require_dmn_worker(self) -> Any:
        dmn_worker = getattr(self._orchestrator, "dmn_worker", None)
        if dmn_worker is None or not _has_real_attr(self._orchestrator, "dmn_worker"):
            raise RuntimeError("DMNWorker is not initialized on this orchestrator.")
        return dmn_worker

    @asynccontextmanager
    async def _track_foreground(self, *, is_mutation: bool = False) -> AsyncIterator[None]:
        tracker = (
            getattr(self._orchestrator, "activity_tracker", None)
            if self._orchestrator is not None
            and _has_real_attr(self._orchestrator, "activity_tracker")
            else None
        )
        if tracker is not None and _has_real_attr(tracker, "track_foreground"):
            ctx = tracker.track_foreground(
                self._config.tenant_id,
                is_mutation=is_mutation,
                store=self._sqlite_store,
            )
            if hasattr(ctx, "__aenter__") and hasattr(ctx, "__aexit__"):
                async with ctx:
                    yield
                return
        yield

    async def _maybe_consume_prospective_recall(
        self,
        recall: Any,
        *,
        seen_ids: set[str] | None = None,
    ) -> None:
        dmn_worker = (
            getattr(self._orchestrator, "dmn_worker", None)
            if self._orchestrator is not None and _has_real_attr(self._orchestrator, "dmn_worker")
            else None
        )
        prospective_store = (
            getattr(dmn_worker, "prospective_store", None)
            if dmn_worker is not None and _has_real_attr(dmn_worker, "prospective_store")
            else None
        )
        if prospective_store is None or not _has_real_attr(
            prospective_store, "try_consume_on_delivery"
        ):
            return

        if isinstance(recall, dict):
            raw_id = recall.get("memory_id")
            mem_type = recall.get("memory_type")
            is_prospective = (
                mem_type in ("dmn_prospective", "hypothesis")
                or bool(recall.get("dmn_prospective"))
                or bool((recall.get("metadata") or {}).get("dmn_prospective"))
            )
        else:
            raw_id = getattr(recall, "memory_id", None)
            mem_type = getattr(recall, "memory_type", None)
            is_prospective = (
                mem_type in ("dmn_prospective", "hypothesis")
                or bool(getattr(recall, "dmn_prospective", False))
                or bool((getattr(recall, "metadata", None) or {}).get("dmn_prospective"))
            )
        if not raw_id or not is_prospective:
            return
        mem_id = str(raw_id)
        if seen_ids is not None:
            if mem_id in seen_ids:
                return
            seen_ids.add(mem_id)
        try:
            await prospective_store.try_consume_on_delivery(self._config.tenant_id, mem_id)
        except Exception as exc:
            logger.debug("dmn_prospective_consume_failed: memory_id=%s error=%s", mem_id, exc)

    async def close(self) -> None:
        """Shutdown storage and workers."""
        for t in self._background_tasks:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await t
        self._background_tasks.clear()
        dmn_worker = (
            getattr(self._orchestrator, "dmn_worker", None)
            if self._orchestrator is not None and _has_real_attr(self._orchestrator, "dmn_worker")
            else None
        )
        if dmn_worker is not None and _has_real_attr(dmn_worker, "stop_background_worker"):
            with contextlib.suppress(Exception):
                res = dmn_worker.stop_background_worker()
                if inspect.isawaitable(res):
                    await res
        if self._sqlite_store is not None and hasattr(self._sqlite_store, "close"):
            await self._sqlite_store.close()
        self._orchestrator = None
        self._sqlite_store = None
        self._initialized = False

    async def __aenter__(self) -> EmbeddedCognitiveMemoryLayer:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.close()

    async def write(
        self,
        content: str,
        *,
        context_tags: list[str] | None = None,
        session_id: str | None = None,
        memory_type: MemoryType | None = None,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
        turn_id: str | None = None,
        agent_id: str | None = None,
        timestamp: datetime | None = None,
        eval_mode: bool = False,
        media: list[dict[str, Any]] | None = None,
    ) -> WriteResponse:
        """Store a memory. When eval_mode=True, response includes eval_outcome and eval_reason from the write gate."""
        self._ensure_initialized()
        async with self._track_foreground(is_mutation=True):
            result = await self._orchestrator.write(
                tenant_id=self._config.tenant_id,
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
            )
        mid = result.get("memory_id")
        return WriteResponse(
            success=True,
            memory_id=UUID(str(mid)) if mid else None,
            chunks_created=result.get("chunks_created", 0),
            message=result.get("message", ""),
            eval_outcome=result.get("eval_outcome"),
            eval_reason=result.get("eval_reason"),
        )

    async def read(
        self,
        query: str,
        *,
        max_results: int = 10,
        context_filter: list[str] | None = None,
        memory_types: list[MemoryType] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        format: str = "packet",
        response_format: Literal["packet", "list", "llm_context"] | None = None,
        user_timezone: str | None = None,
        namespace: str | None = None,
        fast_mode: bool = False,
        target_model: str | None = None,
        include_pending: bool = False,
        record_access: bool | None = None,
        probe_only: bool = False,
    ) -> ReadResponse:
        """Retrieve memories by query."""
        self._ensure_initialized()
        t0 = time.perf_counter()
        memory_type_values = (
            [mt.value if hasattr(mt, "value") else str(mt) for mt in memory_types]
            if memory_types
            else None
        )
        read_kwargs: dict[str, Any] = {
            "tenant_id": self._config.tenant_id,
            "query": query,
            "max_results": max_results,
            "context_filter": context_filter,
            "memory_types": memory_type_values,
            "since": since,
            "until": until,
            "user_timezone": user_timezone,
            "namespace": namespace,
        }
        if fast_mode:
            read_kwargs["skip_llm_probing"] = True
        if target_model is not None:
            read_kwargs["target_model"] = target_model
        if include_pending:
            read_kwargs["include_pending"] = True
        effective_record_access = False if probe_only else record_access
        if probe_only:
            read_kwargs["probe_only"] = True
            read_kwargs["record_access"] = False
        elif effective_record_access is not None:
            read_kwargs["record_access"] = effective_record_access
        fg_ctx: Any = (
            contextlib.nullcontext() if probe_only else self._track_foreground(is_mutation=False)
        )
        async with fg_ctx:
            packet = None
            for _ in range(5):
                try:
                    packet = await self._orchestrator.read(**read_kwargs)
                    break
                except TypeError as exc:
                    err_msg = str(exc)
                    popped = False
                    for kw in ("target_model", "include_pending", "record_access", "probe_only"):
                        if kw in err_msg and kw in read_kwargs:
                            read_kwargs.pop(kw, None)
                            popped = True
                    if not popped:
                        raise
            if packet is None:
                packet = await self._orchestrator.read(**read_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        effective_format = response_format if response_format is not None else format
        return _packet_to_read_response(query, packet, elapsed_ms, effective_format)

    async def turn(
        self,
        user_message: str,
        *,
        assistant_response: str | None = None,
        session_id: str | None = None,
        max_context_tokens: int = 1500,
        timestamp: datetime | None = None,
        user_timezone: str | None = None,
        target_model: str | None = None,
    ) -> TurnResponse:
        """Process a conversational turn."""
        self._ensure_initialized()
        from src.memory.seamless_provider import SeamlessMemoryProvider

        provider = SeamlessMemoryProvider(
            self._orchestrator,
            max_context_tokens=max_context_tokens,
        )
        turn_kwargs: dict[str, Any] = {
            "tenant_id": self._config.tenant_id,
            "user_message": user_message,
            "assistant_response": assistant_response,
            "session_id": session_id,
            "timestamp": timestamp,
            "user_timezone": user_timezone,
        }
        if target_model is not None:
            turn_kwargs["target_model"] = target_model
        async with self._track_foreground(is_mutation=True):
            result = await provider.process_turn(**turn_kwargs)
        raw_intrinsic = getattr(result, "intrinsic_injection", None)
        return TurnResponse(
            memory_context=result.memory_context,
            memories_retrieved=len(result.injected_memories),
            memories_stored=result.stored_count,
            reconsolidation_applied=result.reconsolidation_applied,
            intrinsic_injection=raw_intrinsic if isinstance(raw_intrinsic, dict) else None,
        )

    async def update(
        self,
        memory_id: UUID,
        *,
        text: str | None = None,
        confidence: float | None = None,
        importance: float | None = None,
        metadata: dict[str, Any] | None = None,
        feedback: str | None = None,
    ) -> UpdateResponse:
        """Update an existing memory."""
        self._ensure_initialized()
        from src.core.exceptions import MemoryAccessDenied, MemoryNotFoundError

        try:
            async with self._track_foreground(is_mutation=True):
                result = await self._orchestrator.update(
                    tenant_id=self._config.tenant_id,
                    memory_id=memory_id,
                    text=text,
                    confidence=confidence,
                    importance=importance,
                    metadata=metadata,
                    feedback=feedback,
                )
        except (MemoryNotFoundError, MemoryAccessDenied) as exc:
            raise NotFoundError(str(exc)) from exc
        return UpdateResponse(
            success=True,
            memory_id=memory_id,
            version=result.get("version", 1),
        )

    async def forget(
        self,
        *,
        memory_ids: list[UUID] | None = None,
        query: str | None = None,
        before: datetime | None = None,
        action: str = "delete",
    ) -> ForgetResponse:
        """Forget memories."""
        if not memory_ids and not query and before is None:
            raise ValidationError("At least one of memory_ids, query, or before must be provided")
        self._ensure_initialized()
        async with self._track_foreground(is_mutation=True):
            result = await self._orchestrator.forget(
                tenant_id=self._config.tenant_id,
                memory_ids=memory_ids,
                query=query,
                before=before,
                action=action,
            )
        return ForgetResponse(
            success=True,
            affected_count=result.get("affected_count", 0),
        )

    async def stats(self) -> StatsResponse:
        """Get memory statistics."""
        self._ensure_initialized()
        result = await self._orchestrator.get_stats(tenant_id=self._config.tenant_id)
        return StatsResponse(**result)

    async def create_session(
        self,
        *,
        name: str | None = None,
        ttl_hours: int = 24,
        metadata: dict[str, Any] | None = None,
    ) -> SessionResponse:
        """Create a session (lite: working-memory scoped)."""
        from datetime import timedelta
        from uuid import uuid4

        _ = (name, metadata)
        session_id = str(uuid4())
        now = datetime.now(UTC)
        expires_at = now + timedelta(hours=ttl_hours)
        return SessionResponse(
            session_id=session_id,
            created_at=now,
            expires_at=expires_at,
        )

    async def get_session_context(self, session_id: str) -> SessionContextResponse:
        """Get session context (lite: recent memories + active working memory)."""
        self._ensure_initialized()
        ctx = await self._orchestrator.get_session_context(
            tenant_id=self._config.tenant_id,
            session_id=session_id,
        )

        def _to_memory_item(m: dict[str, Any]) -> MemoryItem:
            mid = m.get("id")
            if isinstance(mid, str):
                mid = UUID(mid)
            elif not isinstance(mid, UUID):
                mid = UUID(str(mid)) if mid else UUID(int=0)
            ts = m.get("timestamp")
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            elif ts is None:
                ts = datetime.now(UTC)
            return MemoryItem(
                id=mid,
                text=m.get("text", ""),
                type=m.get("type", "episodic_event"),
                confidence=float(m.get("confidence", 0.5)),
                relevance=float(m.get("relevance", 0.0)),
                timestamp=ts,
                metadata=m.get("metadata") or {},
            )

        messages = [_to_memory_item(m) for m in ctx.get("messages", [])]
        tool_results = [_to_memory_item(t) for t in ctx.get("tool_results", [])]
        scratch_pad = [_to_memory_item(s) for s in ctx.get("scratch_pad", [])]
        return SessionContextResponse(
            session_id=session_id,
            messages=messages,
            tool_results=tool_results,
            scratch_pad=scratch_pad,
            context_string=ctx.get("context_string", ""),
        )

    async def delete_all(self, *, confirm: bool = False) -> int:
        """Delete all memories for the tenant."""
        ep.require_delete_all_confirmation(confirm)
        self._ensure_initialized()
        n: int = await self._orchestrator.delete_all(tenant_id=self._config.tenant_id)
        return n

    async def get_context(
        self,
        query: str,
        *,
        max_results: int = 10,
        context_filter: list[str] | None = None,
        memory_types: list[MemoryType] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        user_timezone: str | None = None,
        namespace: str | None = None,
        fast_mode: bool = False,
        target_model: str | None = None,
    ) -> str:
        """Convenience: return LLM context string."""
        result = await self.read(
            query,
            max_results=max_results,
            context_filter=context_filter,
            memory_types=memory_types,
            since=since,
            until=until,
            user_timezone=user_timezone,
            namespace=namespace,
            format="llm_context",
            fast_mode=fast_mode,
            target_model=target_model,
        )
        return result.context

    async def remember(self, content: str, **kwargs: Any) -> WriteResponse:
        """Alias for write()."""
        return await self.write(content, **kwargs)

    async def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        target_model: str | None = None,
        **kwargs: Any,
    ) -> ReadResponse:
        """Alias for read()."""
        return await self.read(query, namespace=namespace, target_model=target_model, **kwargs)

    async def consolidate_windowed(
        self,
        *,
        session_id: str | None = None,
        namespace: str | None = None,
        max_episodes: int = 2000,
        use_llm: bool | None = None,
    ) -> Any:
        """Run Windowed Micro-Sleep Consolidation in embedded mode."""
        from cml.models import WindowConsolidateResponse

        self._ensure_initialized()
        stats = await self._orchestrator.consolidate_windowed(
            tenant_id=self._config.tenant_id,
            session_id=session_id,
            namespace=namespace,
            max_episodes=max_episodes,
            use_llm=use_llm,
        )
        return WindowConsolidateResponse(**stats)

    async def feedback(
        self,
        outcome_reward: float,
        *,
        expected_reward: float = 0.5,
        query: str | None = None,
        memory_ids: list[str] | None = None,
        correction_text: str | None = None,
        preferred_steps: list[str] | None = None,
        session_id: str | None = None,
    ) -> Any:
        """Apply Dopaminergic Reward Prediction Error (RPE) feedback in embedded mode."""
        from cml.models import FeedbackResponse

        self._ensure_initialized()
        res = await self._orchestrator.feedback(
            tenant_id=self._config.tenant_id,
            outcome_reward=outcome_reward,
            expected_reward=expected_reward,
            query=query,
            memory_ids=memory_ids,
            correction_text=correction_text,
            preferred_steps=preferred_steps,
            session_id=session_id,
        )
        return FeedbackResponse(**res)

    async def simulate(
        self,
        scenario: str,
        *,
        max_results: int = 12,
        context_filter: list[str] | None = None,
    ) -> Any:
        """Execute Hippocampal Forward Preplay / Counterfactual Simulation in embedded mode."""
        from cml.models import SimulateResponse

        self._ensure_initialized()
        verdict = await self._orchestrator.simulate(
            tenant_id=self._config.tenant_id,
            scenario=scenario,
            max_results=max_results,
            context_filter=context_filter,
        )
        return SimulateResponse(**verdict)

    async def consolidate(
        self,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Trigger episodic-to-semantic sleep-cycle consolidation in embedded mode."""
        self._ensure_initialized()
        tid = tenant_id or self._config.tenant_id
        uid = user_id or tid
        report = await self._orchestrator.consolidation.consolidate(
            tenant_id=tid,
            user_id=uid,
        )
        return {
            "status": "consolidation_completed",
            "tenant_id": tid,
            "user_id": uid,
            "episodes_sampled": report.episodes_sampled,
            "clusters_formed": report.clusters_formed,
            "clusters_skipped_no_recurrence": report.clusters_skipped_no_recurrence,
            "gists_extracted": report.gists_extracted,
            "details_recovered": report.details_recovered,
        }

    async def run_forgetting(
        self,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        dry_run: bool = True,
        max_memories: int = 5000,
    ) -> dict[str, Any]:
        """Trigger active forgetting cycle in embedded mode."""
        self._ensure_initialized()
        tid = tenant_id or self._config.tenant_id
        uid = user_id or tid
        report = await self._orchestrator.forgetting.run_forgetting(
            tenant_id=tid,
            user_id=uid,
            max_memories=max_memories,
            dry_run=dry_run,
        )
        return {
            "status": "forgetting_completed",
            "tenant_id": tid,
            "user_id": uid,
            "dry_run": dry_run,
            "memories_scanned": report.memories_scanned,
            "operations_applied": report.result.operations_applied,
        }

    async def write_batch(
        self,
        turns: Sequence[WriteBatchTurn | dict[str, Any]],
        *,
        session_id: str | None = None,
        namespace: str | None = None,
        eval_mode: bool = False,
    ) -> WriteBatchResponse:
        """Write multiple turns via the orchestrator's System-1 fast-path batch method."""
        self._ensure_initialized()
        normalized_turns = ep.normalize_write_batch_turns(
            turns,
            session_id=session_id,
            namespace=namespace,
        )
        async with self._track_foreground(is_mutation=True):
            result = await self._orchestrator.write_batch(
                tenant_id=self._config.tenant_id,
                turns=normalized_turns,
                eval_mode=eval_mode,
            )
        return WriteBatchResponse(**result)

    async def batch_write(
        self,
        items: list[dict[str, Any]],
        *,
        session_id: str | None = None,
        namespace: str | None = None,
    ) -> list[WriteResponse]:
        """Write multiple memories sequentially in embedded mode (preserving turn_id & timestamp)."""
        ep.validate_batch_write_items(items)
        return [
            await self.write(
                content=item["content"],
                context_tags=item.get("context_tags"),
                session_id=session_id or item.get("session_id"),
                memory_type=item.get("memory_type"),
                namespace=namespace or item.get("namespace"),
                metadata=item.get("metadata"),
                turn_id=item.get("turn_id"),
                agent_id=item.get("agent_id"),
                timestamp=item.get("timestamp"),
            )
            for item in items
        ]

    async def batch_read(
        self,
        queries: list[str],
        *,
        max_results: int = 10,
        response_format: str = "packet",
        fast_mode: bool = False,
        target_model: str | None = None,
    ) -> list[ReadResponse]:
        """Execute multiple read queries sequentially in embedded mode."""
        return [
            await self.read(
                q,
                max_results=max_results,
                format=response_format,
                fast_mode=fast_mode,
                target_model=target_model,
            )
            for q in queries
        ]

    async def generate(
        self,
        prompt: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = False,
        subconscious: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> IntrinsicGenerateResponse:
        """Retrieve memories, synthesize ActiveCML intrinsic spec, and generate a grounded response."""
        self._ensure_initialized()
        t0 = time.perf_counter()
        effective_model = target_model or self._config.llm.model or "default"
        subconscious_flag_enabled = True
        try:
            from src.core.config import get_settings

            subconscious_flag_enabled = bool(
                getattr(get_settings().features, "subconscious_recall_enabled", True)
            )
        except Exception:
            subconscious_flag_enabled = True

        if subconscious and subconscious_flag_enabled:
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                self._orchestrator,
                runtime=_resolve_optional_intrinsic_runtime(),
            )
            async with self._track_foreground(is_mutation=store_turn):
                result = await stream_orch.generate(
                    tenant_id=self._config.tenant_id,
                    prompt=prompt,
                    query=query,
                    target_model=effective_model,
                    provider=provider,
                    system_prompt=system_prompt,
                    session_id=session_id,
                    namespace=namespace,
                    max_results=max_results,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    fast_mode=fast_mode,
                    store_turn=store_turn,
                    subconscious_config=sub_cfg,
                    llm_base_url=self._config.llm.base_url,
                    llm_api_key=self._config.llm.api_key,
                    extra_body=self._config.llm.extra_body,
                )
                seen_prospective_ids: set[str] = set()
                for recall in result.get("subconscious_recalls") or []:
                    await self._maybe_consume_prospective_recall(
                        recall, seen_ids=seen_prospective_ids
                    )
            return _subconscious_result_to_response(
                result,
                fallback_model=effective_model,
                fallback_provider=provider,
            )

        effective_query = query or prompt

        read_kwargs: dict[str, Any] = {
            "tenant_id": self._config.tenant_id,
            "query": effective_query,
            "max_results": max_results,
            "target_model": effective_model,
            "skip_llm_probing": fast_mode,
        }
        if namespace is not None:
            read_kwargs["namespace"] = namespace
        if session_id is not None:
            read_kwargs["working_memory_scope_id"] = session_id

        async with self._track_foreground(is_mutation=False):
            try:
                packet = await self._orchestrator.read(**read_kwargs)
            except TypeError as exc:
                err_msg = str(exc)
                if "target_model" in err_msg:
                    read_kwargs.pop("target_model", None)
                if "skip_llm_probing" in err_msg:
                    read_kwargs.pop("skip_llm_probing", None)
                if "working_memory_scope_id" in err_msg:
                    read_kwargs.pop("working_memory_scope_id", None)
                packet = await self._orchestrator.read(**read_kwargs)

        raw_spec = (getattr(packet, "retrieval_meta", None) or {}).get("intrinsic_injection")
        spec_dict: dict[str, Any] = dict(raw_spec) if isinstance(raw_spec, dict) else {}

        runtime: Any = None
        hf_registered = False
        try:
            from src.intrinsic.runtime import get_intrinsic_runtime

            runtime = get_intrinsic_runtime()
            hf_models = getattr(runtime, "_hf_models", None)
            hf_registered = isinstance(hf_models, dict) and effective_model in hf_models
        except Exception:
            runtime = None
            hf_registered = False

        applied_mechanisms: list[str] = []
        provider_used = provider

        if provider == "hf_whitebox" or (provider == "auto" and hf_registered):
            if runtime is None or not callable(getattr(runtime, "generate_hf", None)):
                raise RuntimeError("White-box HuggingFace intrinsic runtime is unavailable.")
            if not hf_registered:
                raise ValidationError(
                    f"Model '{effective_model}' is not registered in the white-box HF runtime."
                )
            hf_result = await asyncio.to_thread(
                runtime.generate_hf,
                effective_model,
                prompt,
                packet,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                tenant_id=self._config.tenant_id,
            )
            if isinstance(hf_result, str):
                generated_text = hf_result
                applied_mechanisms = list(spec_dict.get("selected_depths") or [])
            elif isinstance(hf_result, dict):
                generated_text = str(hf_result.get("text", "") or "")
                if isinstance(hf_result.get("spec"), dict):
                    raw_spec = hf_result["spec"]
                    spec_dict = dict(raw_spec)
                applied_mechanisms = list(
                    hf_result.get("applied_mechanisms")
                    or hf_result.get("depths_applied")
                    or spec_dict.get("selected_depths")
                    or []
                )
            else:
                generated_text = str(getattr(hf_result, "text", "") or "")
                applied_mechanisms = list(
                    getattr(hf_result, "applied_mechanisms", None)
                    or getattr(hf_result, "depths_applied", None)
                    or spec_dict.get("selected_depths")
                    or []
                )
            provider_used = "hf_whitebox"
        else:
            llm_context = ""
            try:
                from src.retrieval.packet_builder import MemoryPacketBuilder

                llm_context = MemoryPacketBuilder().to_llm_context(
                    packet,
                    prepend_synaptic_prefix=True,
                )
            except Exception:
                if hasattr(packet, "to_context_string"):
                    llm_context = packet.to_context_string()
            full_system_prompt = (
                f"{llm_context}\n\n{system_prompt}" if llm_context else system_prompt
            )

            llm_client = getattr(getattr(self._orchestrator, "retriever", None), "llm_client", None)
            if llm_client is None and (self._config.llm.api_key or self._config.llm.base_url):
                from src.utils.llm import OpenAICompatibleClient

                llm_client = OpenAICompatibleClient(
                    model=effective_model,
                    base_url=self._config.llm.base_url,
                    api_key=self._config.llm.api_key or "dummy",
                    extra_body=self._config.llm.extra_body,
                )
            if llm_client is None:
                raise RuntimeError(
                    "No LLM client configured in embedded mode and target_model is not registered in HF runtime."
                )

            raw_logit_bias = spec_dict.get("logit_bias")
            if (
                isinstance(raw_logit_bias, dict)
                and raw_logit_bias
                and spec_dict.get("logit_bias_compatible", True) is not False
                and spec_dict.get("logit_bias_applicable", True) is not False
                and hasattr(llm_client, "client")
                and hasattr(llm_client.client, "chat")
            ):
                messages: list[dict[str, str]] = []
                if full_system_prompt:
                    messages.append({"role": "system", "content": full_system_prompt})
                messages.append({"role": "user", "content": prompt})
                try:
                    resp = await llm_client.client.chat.completions.create(
                        model=effective_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_new_tokens,
                        logit_bias=raw_logit_bias,
                    )
                    msg_obj = resp.choices[0].message
                    generated_text = str(
                        msg_obj.content or getattr(msg_obj, "reasoning_content", None) or ""
                    )
                    applied_mechanisms.append("logit")
                except Exception as exc:
                    err_lower = str(exc).lower()
                    if any(
                        tok in err_lower for tok in ("logit_bias", "400", "422", "invalid_request")
                    ):
                        generated_text = await llm_client.complete(
                            prompt,
                            temperature=temperature,
                            max_tokens=max_new_tokens,
                            system_prompt=full_system_prompt,
                        )
                    else:
                        raise
            else:
                generated_text = await llm_client.complete(
                    prompt,
                    temperature=temperature,
                    max_tokens=max_new_tokens,
                    system_prompt=full_system_prompt,
                )
            if spec_dict.get("canonical_kv_prefix"):
                applied_mechanisms.append("synaptic_kv")
            provider_used = "openai_compatible" if provider == "auto" else provider

        if store_turn:
            async with self._track_foreground(is_mutation=True):
                await self._orchestrator.write(
                    tenant_id=self._config.tenant_id,
                    content=f"User: {prompt}\nAssistant: {generated_text}",
                    session_id=session_id,
                    namespace=namespace,
                    context_tags=["conversation", "intrinsic_generate"],
                    metadata={"target_model": effective_model, "provider": provider_used},
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return IntrinsicGenerateResponse(
            text=generated_text,
            target_model=effective_model,
            provider_used=provider_used,
            memories_retrieved=len(getattr(packet, "all_memories", []) or []),
            selected_depths=list(spec_dict.get("selected_depths") or []),
            applied_mechanisms=applied_mechanisms,
            intrinsic_injection=raw_spec if isinstance(raw_spec, dict) else None,
            elapsed_ms=elapsed_ms,
        )

    async def generate_stream(
        self,
        prompt: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = False,
        subconscious: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream memory-grounded tokens and subconscious recall events in embedded mode."""
        self._ensure_initialized()
        from src.subconscious.schemas import SubconsciousConfig
        from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

        effective_model = target_model or self._config.llm.model or "default"
        sub_cfg = (
            _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            if subconscious
            else SubconsciousConfig(max_injections_per_turn=0, strip_recall_tags=strip_recall_tags)
        )
        stream_orch = SubconsciousStreamOrchestrator(
            self._orchestrator,
            runtime=_resolve_optional_intrinsic_runtime(),
        )
        seen_prospective_ids: set[str] = set()
        async with self._track_foreground(is_mutation=store_turn):
            async for event in stream_orch.stream_generate(
                tenant_id=self._config.tenant_id,
                prompt=prompt,
                query=query,
                target_model=effective_model,
                provider=provider,
                system_prompt=system_prompt,
                session_id=session_id,
                namespace=namespace,
                max_results=max_results,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                fast_mode=fast_mode,
                store_turn=store_turn,
                subconscious_config=sub_cfg,
                llm_base_url=self._config.llm.base_url,
                llm_api_key=self._config.llm.api_key,
                extra_body=self._config.llm.extra_body,
            ):
                if isinstance(event, dict):
                    kind = event.get("event")
                    if kind == "subconscious_recall":
                        await self._maybe_consume_prospective_recall(
                            event, seen_ids=seen_prospective_ids
                        )
                    elif kind == "summary":
                        for recall in event.get("subconscious_recalls") or []:
                            await self._maybe_consume_prospective_recall(
                                recall, seen_ids=seen_prospective_ids
                            )
                yield event

    async def calibrate_intrinsic(
        self,
        model_id: str,
        *,
        embeddings: list[list[float]] | None = None,
        hidden_by_layer: dict[str, list[list[float]]] | dict[int, list[list[float]]] | None = None,
        rank: int = 32,
        reg: float = 1.0,
        calibrate_reverse_projector: bool = True,
        sample_tenant_memories: bool = True,
        max_calibration_samples: int = 1024,
    ) -> IntrinsicCalibrateResponse:
        """Calibrate a CrossSpaceProjector (and optional reverse projector) in embedded mode."""
        self._ensure_initialized()
        from src.intrinsic.activation_hooks import (
            _DEFAULT_ANCHOR_TEXTS,
            CrossSpaceProjector,
            HiddenToEmbeddingProjector,
        )
        from src.intrinsic.runtime import get_intrinsic_runtime
        from src.intrinsic.tiered_store import get_tiered_intrinsic_store

        store = get_tiered_intrinsic_store()
        if embeddings is not None and hidden_by_layer is not None:
            hidden_int = {int(k): v for k, v in hidden_by_layer.items()}
            projector = CrossSpaceProjector.fit_pairs(
                model_id,
                embeddings,
                hidden_int,
                rank=rank,
                reg=reg,
            )
            store.register_projector(model_id, projector)
            reverse_calibrated = False
            if calibrate_reverse_projector:
                rev_proj = HiddenToEmbeddingProjector.fit_pairs(
                    model_id,
                    hidden_int,
                    embeddings,
                    rank=max(rank, 64),
                    reg=reg,
                )
                store.register_reverse_projector(model_id, rev_proj)
                reverse_calibrated = True
            return IntrinsicCalibrateResponse(
                success=True,
                model_id=model_id,
                embed_dim=int(projector.embed_dim),
                hidden_dim=int(projector.hidden_dim),
                layers_calibrated=sorted(int(layer) for layer in projector.layers),
                rank=rank,
                message=f"Calibrated CrossSpaceProjector for '{model_id}' from {len(embeddings)} pairs.",
                reverse_projector_calibrated=reverse_calibrated,
                calibration_samples_used=len(embeddings),
            )

        runtime = get_intrinsic_runtime()
        hf_models = getattr(runtime, "_hf_models", None)
        if not (isinstance(hf_models, dict) and model_id in hf_models):
            raise ValidationError(
                f"Model '{model_id}' is not registered as a white-box HF model and "
                "no calibration pairs (embeddings, hidden_by_layer) were provided."
            )

        embeddings_client = getattr(
            getattr(self._orchestrator, "hippocampal", None), "embeddings", None
        )
        if embeddings_client is None:
            raise RuntimeError(
                "Hippocampal embedding client is unavailable for live HF calibration."
            )

        loop = asyncio.get_running_loop()

        async def _embed_texts_async(texts: list[str]) -> list[list[float]]:
            if not texts:
                return []
            if hasattr(embeddings_client, "embed_batch"):
                res = await embeddings_client.embed_batch(texts)
                return [list(getattr(r, "embedding", r)) for r in res]
            out: list[list[float]] = []
            for text in texts:
                item = await embeddings_client.embed(text)
                out.append(list(getattr(item, "embedding", item)))
            return out

        def _sync_embed_fn(texts: list[str]) -> list[list[float]]:
            return asyncio.run_coroutine_threadsafe(_embed_texts_async(texts), loop).result()

        reverse_calibrated = False
        samples_used = 0
        if calibrate_reverse_projector:
            embedded_pairs: list[tuple[str, list[float] | None]] = []
            unembedded_pairs: list[tuple[str, list[float] | None]] = []
            if sample_tenant_memories:
                try:
                    from src.subconscious.resonance_index import TenantResonanceIndex

                    idx = await TenantResonanceIndex.hydrate_from_orchestrator(
                        self._orchestrator, self._config.tenant_id
                    )
                    for entry in idx.entries:
                        txt = (getattr(entry, "text", "") or "").strip()
                        if not txt:
                            continue
                        emb = idx.get_embedding(entry.memory_id)
                        if emb is not None:
                            embedded_pairs.append((txt, emb))
                            if len(embedded_pairs) >= max_calibration_samples:
                                break
                        elif len(unembedded_pairs) < max_calibration_samples:
                            unembedded_pairs.append((txt, None))
                except Exception as exc:
                    logger.debug("Failed to sample tenant memories for reverse projector: %s", exc)

            if len(embedded_pairs) >= 16:
                raw_pairs = embedded_pairs[:max_calibration_samples]
            else:
                raw_pairs = (embedded_pairs + unembedded_pairs)[:max_calibration_samples]

            if len(raw_pairs) < 16:
                existing_texts = {t for t, _ in raw_pairs}
                for anchor in _DEFAULT_ANCHOR_TEXTS:
                    if len(raw_pairs) >= max_calibration_samples:
                        break
                    if anchor not in existing_texts:
                        raw_pairs.append((anchor, None))
                        existing_texts.add(anchor)

            missing_indices = [i for i, (_, emb) in enumerate(raw_pairs) if emb is None]
            if missing_indices:
                missing_texts = [raw_pairs[i][0] for i in missing_indices]
                computed_embeddings = await _embed_texts_async(missing_texts)
                for pos, emb in zip(missing_indices, computed_embeddings, strict=True):
                    raw_pairs[pos] = (raw_pairs[pos][0], emb)

            all_texts = [t for t, _ in raw_pairs]
            all_embeddings = [emb for _, emb in raw_pairs if emb is not None]

            calibrate_both = getattr(runtime, "calibrate_both_projectors", None)
            if callable(calibrate_both):
                projector, rev_proj = await asyncio.to_thread(
                    calibrate_both,
                    model_id,
                    _sync_embed_fn,
                    sample_texts=all_texts,
                    precomputed_embeddings=all_embeddings,
                    forward_rank=rank,
                    reverse_rank=max(rank, 64),
                    reg=reg,
                )
            else:
                precomputed_map = dict(zip(all_texts, all_embeddings, strict=True))

                def _precomputed_embed_fn(texts: list[str]) -> list[list[float]]:
                    missing = [t for t in texts if t not in precomputed_map]
                    if missing:
                        for t, e in zip(missing, _sync_embed_fn(missing), strict=True):
                            precomputed_map[t] = e
                    return [precomputed_map[t] for t in texts]

                fwd_kwargs: dict[str, Any] = {"rank": rank}
                try:
                    sig = inspect.signature(runtime.calibrate_model_projector)
                    if "anchor_texts" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        fwd_kwargs["anchor_texts"] = all_texts
                except (TypeError, ValueError):
                    pass

                projector = await asyncio.to_thread(
                    runtime.calibrate_model_projector,
                    model_id,
                    _precomputed_embed_fn,
                    **fwd_kwargs,
                )
                rev_proj = await asyncio.to_thread(
                    runtime.calibrate_reverse_projector,
                    model_id,
                    _precomputed_embed_fn,
                    sample_texts=all_texts or None,
                    rank=max(rank, 64),
                )

            store.register_projector(model_id, projector)
            store.register_reverse_projector(model_id, rev_proj)
            reverse_calibrated = True
            samples_used = len(all_texts)
        else:
            projector = await asyncio.to_thread(
                runtime.calibrate_model_projector,
                model_id,
                _sync_embed_fn,
                rank=rank,
            )
            store.register_projector(model_id, projector)

        return IntrinsicCalibrateResponse(
            success=True,
            model_id=model_id,
            embed_dim=int(projector.embed_dim),
            hidden_dim=int(projector.hidden_dim),
            layers_calibrated=sorted(int(layer) for layer in projector.layers),
            rank=rank,
            message=f"Calibrated CrossSpaceProjector from live HF model '{model_id}'.",
            reverse_projector_calibrated=reverse_calibrated,
            calibration_samples_used=samples_used,
        )

    async def verify_steering(
        self,
        prompt: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        namespace: str | None = None,
        session_id: str | None = None,
        expected_anchors: list[str] | None = None,
        max_results: int = 2,
        max_new_tokens: int = 512,
        include_sham_control: bool = True,
        sham_cue_text: str = (
            "Office plants in Building C are watered every alternate Wednesday morning."
        ),
        zero_prompt_ablation: bool = True,
        top_k_logits: int = 10,
        fast_mode: bool = True,
    ) -> SteeringVerificationResponse:
        """Verify causal ActiveCML steering across baseline, steered, and optional sham arms."""
        self._ensure_initialized()
        from src.subconscious.diagnostics import SteeringDiagnosticVerifier

        effective_model = target_model or self._config.llm.model or "default"
        verifier = SteeringDiagnosticVerifier(
            self._orchestrator,
            runtime=_resolve_optional_intrinsic_runtime(),
        )
        async with self._track_foreground(is_mutation=False):
            res = await verifier.verify(
                tenant_id=self._config.tenant_id,
                prompt=prompt,
                query=query,
                target_model=effective_model,
                provider=provider,
                system_prompt=system_prompt,
                namespace=namespace,
                session_id=session_id,
                expected_anchors=list(expected_anchors or []),
                max_results=max_results,
                max_new_tokens=max_new_tokens,
                include_sham_control=include_sham_control,
                sham_cue_text=sham_cue_text,
                zero_prompt_ablation=zero_prompt_ablation,
                top_k_logits=top_k_logits,
                fast_mode=fast_mode,
                llm_base_url=self._config.llm.base_url,
                llm_api_key=self._config.llm.api_key,
                extra_body=self._config.llm.extra_body,
            )
        return SteeringVerificationResponse.model_validate(res)

    async def dmn_status(self, *, tenant_id: str | None = None) -> DMNStatusResponse:
        """Return current Default Mode Network status, quiescence, and resource telemetry."""
        self._ensure_initialized()
        tid = tenant_id or self._config.tenant_id
        dmn_worker = self._require_dmn_worker()
        return cast("DMNStatusResponse", await dmn_worker.get_status(tid))

    async def dmn_drives(self, *, tenant_id: str | None = None) -> HomeostaticDriveState:
        """Return current Default Mode Network homeostatic drive state."""
        self._ensure_initialized()
        tid = tenant_id or self._config.tenant_id
        dmn_worker = self._require_dmn_worker()
        get_drives = getattr(dmn_worker, "get_drives", None)
        if callable(get_drives):
            return cast("HomeostaticDriveState", await get_drives(tid))
        status = await dmn_worker.get_status(tid)
        return cast(
            "HomeostaticDriveState",
            status.drives or HomeostaticDriveState(tenant_id=tid),
        )

    async def dmn_run(
        self,
        *,
        tenant_id: str | None = None,
        namespace: str | None = None,
        force: bool = False,
        use_llm: bool | None = None,
        run_rem_chain: bool = True,
        max_pairs: int | None = None,
        effector: DMNEffectorKind | None = None,
    ) -> DMNRunResponse:
        """Trigger a Default Mode Network idle consolidation and mind-wandering cycle."""
        self._ensure_initialized()
        ep.build_dmn_run_body(
            namespace=namespace,
            force=force,
            use_llm=use_llm,
            run_rem_chain=run_rem_chain,
            max_pairs=max_pairs,
            effector=effector,
        )
        tid = tenant_id or self._config.tenant_id
        dmn_worker = self._require_dmn_worker()
        run_kwargs: dict[str, Any] = {
            "namespace": namespace,
            "force": force,
            "use_llm": use_llm,
            "run_rem_chain": run_rem_chain,
            "max_pairs": max_pairs,
        }
        if "effector" in inspect.signature(dmn_worker.run_cycle).parameters:
            run_kwargs["effector"] = effector
        return cast(
            "DMNRunResponse",
            await dmn_worker.run_cycle(tid, **run_kwargs),
        )

    async def dmn_outreach(
        self,
        *,
        tenant_id: str | None = None,
        namespace: str | None = None,
        status: str = "pending",
        limit: int = 20,
    ) -> DMNOutreachListResponse:
        """List proactive Default Mode Network outreach items."""
        self._ensure_initialized()
        tid = tenant_id or self._config.tenant_id
        dmn_worker = self._require_dmn_worker()
        items = list(
            await dmn_worker.list_outreach(
                tid,
                namespace=namespace,
                status=status,
                limit=limit,
            )
        )
        return DMNOutreachListResponse(
            tenant_id=tid,
            items=items,
            total_count=len(items),
        )

    async def dmn_ack_outreach(
        self,
        outreach_id: str,
        *,
        tenant_id: str | None = None,
        action: str = "ack",
        snooze_seconds: int | None = None,
        feedback_note: str | None = None,
    ) -> DMNOutreachAckResponse:
        """Acknowledge, dismiss, or snooze a proactive DMN outreach item."""
        self._ensure_initialized()
        ep.build_dmn_ack_body(
            action=action,
            snooze_seconds=snooze_seconds,
            feedback_note=feedback_note,
        )
        tid = tenant_id or self._config.tenant_id
        dmn_worker = self._require_dmn_worker()
        item = await dmn_worker.ack_outreach(
            tid,
            outreach_id,
            action=action,
            snooze_seconds=snooze_seconds,
            feedback_note=feedback_note,
        )
        return DMNOutreachAckResponse(success=item is not None, item=item)

    async def dmn_outreach_stream(
        self,
        *,
        tenant_id: str | None = None,
        namespace: str | None = None,
        include_pending: bool = True,
        max_events: int | None = None,
    ) -> AsyncIterator[DMNOutreachItem]:
        """Stream pending and live proactive DMN outreach items in embedded mode."""
        self._ensure_initialized()
        if max_events is not None and max_events <= 0:
            return
        tid = tenant_id or self._config.tenant_id
        dmn_worker = self._require_dmn_worker()
        seen_ids: set[str] = set()
        yielded = 0
        if include_pending:
            pending = await dmn_worker.list_outreach(
                tid,
                namespace=namespace,
                status="pending",
                limit=50,
            )
            for item in pending:
                seen_ids.add(item.id)
                yield item
                yielded += 1
                if max_events is not None and yielded >= max_events:
                    return
        async for item in dmn_worker.subscribe_outreach(tid, namespace=namespace):
            if item.id not in seen_ids:
                seen_ids.add(item.id)
                yield item
                yielded += 1
                if max_events is not None and yielded >= max_events:
                    return
