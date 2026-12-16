"""API routes for memory operations. Holistic: tenant-only, no scopes."""

import asyncio
import importlib
import inspect
import json
import os
import traceback
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from ..core.config import get_settings
from ..core.exceptions import MemoryAccessDenied, MemoryNotFoundError
from ..memory.orchestrator import MemoryOrchestrator
from ..memory.seamless_provider import SeamlessMemoryProvider
from ..utils.metrics import INTRINSIC_GENERATIONS, MEMORY_READS, MEMORY_WRITES
from .auth import AuthContext, get_auth_context, require_admin_permission, require_write_permission
from .schemas import (
    CreateSessionRequest,
    CreateSessionResponse,
    DMNOutreachAckRequest,
    DMNOutreachAckResponse,
    DMNOutreachListResponse,
    DMNRunRequest,
    DMNRunResponse,
    DMNStatusResponse,
    FeedbackRequest,
    FeedbackResponse,
    ForgetRequest,
    ForgetResponse,
    HomeostaticDriveState,
    IntrinsicCalibrateRequest,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateRequest,
    IntrinsicGenerateResponse,
    MemoryItem,
    MemoryStats,
    ProcessTurnRequest,
    ProcessTurnResponse,
    ReadMemoryRequest,
    ReadMemoryResponse,
    SessionContextResponse,
    SimulateRequest,
    SimulateResponse,
    SteeringVerificationRequest,
    SteeringVerificationResponse,
    SubconsciousRecallItem,
    UpdateMemoryRequest,
    UpdateMemoryResponse,
    WindowConsolidateRequest,
    WindowConsolidateResponse,
    WriteBatchRequest,
    WriteBatchResponse,
    WriteMemoryRequest,
    WriteMemoryResponse,
)

logger = structlog.get_logger()
router = APIRouter(tags=["memory"])
_NO_LOGIT_BIAS_ENDPOINTS: set[str] = set()


def get_orchestrator(request: Request) -> MemoryOrchestrator:
    """Get memory orchestrator from app state."""
    return request.app.state.orchestrator


def _safe_500_detail(e: Exception) -> str:
    """SEC-04: avoid leaking internal details in 500 responses unless debug."""
    return str(e) if get_settings().debug else "Internal server error"


@asynccontextmanager
async def _track_foreground_if_supported(
    orchestrator: Any,
    tenant_id: str,
    *,
    is_mutation: bool = False,
):
    """Wrap foreground generation in SalienceActivityTracker when available (safe on stubs/mocks)."""
    tracker = getattr(orchestrator, "activity_tracker", None)
    track_fn = getattr(tracker, "track_foreground", None) if tracker is not None else None
    if tracker is not None and callable(track_fn):
        cm = track_fn(tenant_id, is_mutation=is_mutation)
        if hasattr(cm, "__aenter__") and hasattr(cm, "__aexit__"):
            async with cm:
                yield
            return
    yield


def _to_memory_item(mem) -> MemoryItem:
    """Convert a retrieved memory (with .record, .relevance_score) to MemoryItem."""
    t = mem.record.type
    type_str = t.value if hasattr(t, "value") else str(t)
    return MemoryItem(
        id=mem.record.id,
        text=mem.record.text,
        type=type_str,
        confidence=mem.record.confidence,
        relevance=mem.relevance_score,
        timestamp=mem.record.timestamp,
        metadata=mem.record.metadata or {},
    )


# ---- General Memory API ----


@router.post("/memory/write", response_model=WriteMemoryResponse)
async def write_memory(
    request: Request,
    body: WriteMemoryRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Store new information in memory. Accepts content, optional context tags, session ID, and memory type. Use X-Eval-Mode: true header for evaluation outcome/reason. Tenant-scoped via X-Tenant-ID. Internal LLM: ~1 call per chunk (UnifiedWritePathExtractor) with default settings."""
    if len(body.content) > 100_000:
        raise HTTPException(
            status_code=400, detail="Content exceeds maximum length (100,000 characters)"
        )
    eval_mode = (request.headers.get("X-Eval-Mode") or "").strip().lower() in ("true", "1", "yes")
    try:
        result = await orchestrator.write(
            tenant_id=auth.tenant_id,
            content=body.content,
            context_tags=body.context_tags,
            session_id=body.session_id,
            memory_type=body.memory_type,
            metadata=body.metadata,
            turn_id=body.turn_id,
            agent_id=body.agent_id,
            namespace=body.namespace,
            timestamp=body.timestamp,
            eval_mode=eval_mode,
            media=body.media,
        )
        MEMORY_WRITES.labels(tenant_id=auth.tenant_id, status="success").inc()
        return WriteMemoryResponse(
            success=True,
            memory_id=result.get("memory_id"),
            chunks_created=result.get("chunks_created", 0),
            message=result.get("message", "Memory stored successfully"),
            eval_outcome=result.get("eval_outcome"),
            eval_reason=result.get("eval_reason"),
        )
    except Exception as e:
        MEMORY_WRITES.labels(tenant_id=auth.tenant_id, status="error").inc()
        logger.error(
            "memory_write_failed",
            tenant_id=auth.tenant_id,
            error=str(e),
            traceback=traceback.format_exc(),
        )
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/write_batch", response_model=WriteBatchResponse)
async def write_memory_batch(
    request: Request,
    body: WriteBatchRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Write multiple turns to memory in a single HTTP call. Reduces round-trip
    overhead for bulk ingestion. Use X-Eval-Mode: true to skip non-essential
    extraction phases."""
    eval_mode = (request.headers.get("X-Eval-Mode") or "").strip().lower() in ("true", "1", "yes")
    if eval_mode:
        dmn_worker = getattr(orchestrator, "dmn_worker", None)
        if dmn_worker is not None and callable(getattr(dmn_worker, "mark_eval_frozen", None)):
            dmn_worker.mark_eval_frozen(auth.tenant_id)
    try:
        turns = [
            {
                "content": t.content,
                "session_id": t.session_id,
                "context_tags": t.context_tags,
                "memory_type": t.memory_type,
                "namespace": t.namespace,
                "metadata": t.metadata,
                "turn_id": t.turn_id,
                "timestamp": t.timestamp,
            }
            for t in body.turns
        ]
        result = await orchestrator.write_batch(
            tenant_id=auth.tenant_id,
            turns=turns,
            eval_mode=eval_mode,
        )
        MEMORY_WRITES.labels(tenant_id=auth.tenant_id, status="success").inc(len(turns))
        return WriteBatchResponse(
            success=True,
            turns_processed=result.get("turns_processed", 0),
            chunks_created=result.get("chunks_created", 0),
            message=result.get("message", "Batch write complete"),
            eval_outcomes=result.get("eval_outcomes"),
            eval_details=result.get("eval_details"),
        )
    except Exception as e:
        MEMORY_WRITES.labels(tenant_id=auth.tenant_id, status="error").inc()
        logger.error(
            "memory_write_batch_failed",
            tenant_id=auth.tenant_id,
            error=str(e),
            traceback=traceback.format_exc(),
        )
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/turn", response_model=ProcessTurnResponse)
async def process_turn(
    body: ProcessTurnRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Process a conversation turn with seamless memory: auto-retrieves relevant context for the user message, optionally auto-stores it, and returns formatted memory context for LLM injection. Internal LLM: ~5-10 calls (retrieve + 2 writes + reconsolidation). Reconsolidation runs when assistant response and retrieved memories exist; write alone cannot perform reconsolidation."""
    try:
        provider = SeamlessMemoryProvider(
            orchestrator,
            max_context_tokens=body.max_context_tokens,
            auto_store=True,
        )
        turn_kwargs: dict[str, Any] = {
            "tenant_id": auth.tenant_id,
            "user_message": body.user_message,
            "assistant_response": body.assistant_response,
            "session_id": body.session_id,
            "timestamp": body.timestamp,
            "user_timezone": body.user_timezone,
        }
        if getattr(body, "target_model", None) is not None:
            turn_kwargs["target_model"] = body.target_model
        result = await provider.process_turn(**turn_kwargs)
        return ProcessTurnResponse(
            memory_context=result.memory_context,
            memories_retrieved=len(result.injected_memories),
            memories_stored=result.stored_count,
            reconsolidation_applied=result.reconsolidation_applied,
            intrinsic_injection=getattr(result, "intrinsic_injection", None),
        )
    except Exception as e:
        logger.exception("process_turn_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


def _maybe_add_include_pending(
    kwargs: dict[str, Any], body: ReadMemoryRequest, orchestrator: Any
) -> None:
    """Forward include_pending to orchestrator.read when supported by its signature."""
    inc = bool(getattr(body, "include_pending", False))
    try:
        sig = inspect.signature(orchestrator.read)
        params = sig.parameters
        has_explicit = "include_pending" in params
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        has_explicit = False
        has_var_kw = False
    if has_explicit or (inc and has_var_kw):
        kwargs["include_pending"] = inc


def _maybe_add_probe_only(
    kwargs: dict[str, Any], body: ReadMemoryRequest, orchestrator: Any
) -> None:
    """Forward probe_only (or fallback record_access=False) to orchestrator.read when supported."""
    probe = bool(getattr(body, "probe_only", False))
    try:
        sig = inspect.signature(orchestrator.read)
        params = sig.parameters
        has_explicit = "probe_only" in params
        has_rec_access = "record_access" in params
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        has_explicit = False
        has_rec_access = False
        has_var_kw = False
    if has_explicit or (probe and has_var_kw):
        kwargs["probe_only"] = probe
    elif probe and has_rec_access:
        kwargs["record_access"] = False


async def _execute_read_memory(
    *,
    tenant_id: str,
    body: ReadMemoryRequest,
    orchestrator: MemoryOrchestrator,
    source_session_id: str | None = None,
) -> ReadMemoryResponse:
    """Shared implementation for tenant-wide and session-scoped memory reads."""
    start = datetime.now(UTC)
    memory_type_values = (
        [mt.value if hasattr(mt, "value") else str(mt) for mt in body.memory_types]
        if body.memory_types
        else None
    )
    read_kwargs: dict[str, Any] = {
        "tenant_id": tenant_id,
        "query": body.query,
        "max_results": body.max_results,
        "context_filter": body.context_filter,
        "memory_types": memory_type_values,
        "since": body.since,
        "until": body.until,
        "user_timezone": body.user_timezone,
    }
    if body.namespace is not None:
        read_kwargs["namespace"] = body.namespace
    if source_session_id is not None:
        read_kwargs["source_session_id"] = source_session_id
    if getattr(body, "fast_mode", False):
        read_kwargs["skip_llm_probing"] = True
    if getattr(body, "target_model", None) is not None:
        read_kwargs["target_model"] = body.target_model
    _maybe_add_include_pending(read_kwargs, body, orchestrator)
    _maybe_add_probe_only(read_kwargs, body, orchestrator)
    packet = await orchestrator.read(**read_kwargs)
    elapsed_ms = (datetime.now(UTC) - start).total_seconds() * 1000

    all_memories = [_to_memory_item(m) for m in packet.all_memories]

    if body.response_format == "list":
        facts = []
        preferences = []
        episodes = []
        constraints = []
    else:
        facts = [_to_memory_item(m) for m in packet.facts]
        preferences = [_to_memory_item(m) for m in packet.preferences]
        episodes = [_to_memory_item(m) for m in packet.recent_episodes]
        constraints = [_to_memory_item(m) for m in packet.constraints]

    llm_context = None
    if body.response_format == "llm_context":
        from ..retrieval.packet_builder import MemoryPacketBuilder

        builder = MemoryPacketBuilder()
        llm_context = builder.to_llm_context(packet, max_tokens=3000)

    return ReadMemoryResponse(
        query=body.query,
        memories=all_memories,
        facts=facts,
        preferences=preferences,
        episodes=episodes,
        constraints=constraints,
        llm_context=llm_context,
        retrieval_meta=packet.retrieval_meta,
        sufficiency=packet.sufficiency,
        open_questions=packet.open_questions,
        warnings=packet.warnings,
        total_count=len(all_memories),
        elapsed_ms=elapsed_ms,
    )


@router.post("/memory/read", response_model=ReadMemoryResponse)
async def read_memory(
    body: ReadMemoryRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Retrieve memories relevant to a query. Supports filtering by context tags, memory types, and date range. Returns facts, preferences, episodes, and optional llm_context format."""
    MEMORY_READS.labels(tenant_id=auth.tenant_id).inc()
    try:
        return await _execute_read_memory(
            tenant_id=auth.tenant_id,
            body=body,
            orchestrator=orchestrator,
        )
    except Exception as e:
        logger.exception("read_memory_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/update", response_model=UpdateMemoryResponse)
async def update_memory(
    body: UpdateMemoryRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Update an existing memory: change text, confidence, importance, or metadata. Supports feedback for reconsolidation."""
    try:
        result = await orchestrator.update(
            tenant_id=auth.tenant_id,
            memory_id=body.memory_id,
            text=body.text,
            confidence=body.confidence,
            importance=body.importance,
            metadata=body.metadata,
            feedback=body.feedback,
        )
        return UpdateMemoryResponse(
            success=True,
            memory_id=body.memory_id,
            version=result.get("version", 1),
            message="Memory updated successfully",
        )
    except (MemoryNotFoundError, MemoryAccessDenied):
        raise
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("update_memory_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/forget", response_model=ForgetResponse)
async def forget_memory(
    body: ForgetRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Forget (delete, archive, or silence) memories. Can target specific memory IDs or match by query and date."""
    try:
        result = await orchestrator.forget(
            tenant_id=auth.tenant_id,
            memory_ids=body.memory_ids,
            query=body.query,
            before=body.before,
            action=body.action,
        )
        return ForgetResponse(
            success=True,
            affected_count=result.get("affected_count", 0),
            message=f"{result.get('affected_count', 0)} memories {body.action}d",
        )
    except Exception as e:
        logger.exception("forget_memory_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.get("/memory/stats", response_model=MemoryStats)
async def get_memory_stats(
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Get memory statistics for the current tenant: total counts, breakdown by type, and storage estimates."""
    try:
        stats = await orchestrator.get_stats(tenant_id=auth.tenant_id)
        return MemoryStats(**stats)
    except Exception as e:
        logger.exception("get_memory_stats_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


# ---- Session-based API (convenience for scope=SESSION) ----


@router.post("/session/create", response_model=CreateSessionResponse)
async def create_session(
    request: Request,
    body: CreateSessionRequest,
    auth: AuthContext = Depends(require_write_permission),
):
    """Create a new memory session. Returns a session_id for use in subsequent write/read calls. Sessions are persisted in Redis with configurable TTL."""
    session_id = str(uuid4())
    now = datetime.now(UTC)
    ttl_hours = body.ttl_hours if body.ttl_hours is not None else 24
    expires_at = now + timedelta(hours=ttl_hours)
    ttl_seconds = max(1, int(ttl_hours * 3600))
    if (
        hasattr(request.app.state, "db")
        and request.app.state.db
        and getattr(request.app.state.db, "redis", None)
    ):
        payload = json.dumps(
            {
                "tenant_id": auth.tenant_id,
                "created_at": now.isoformat(),
                "expires_at": expires_at.isoformat(),
            }
        )
        await request.app.state.db.redis.setex(f"session:{session_id}", ttl_seconds, payload)
    return CreateSessionResponse(
        session_id=session_id,
        created_at=now,
        expires_at=expires_at,
    )


@router.post("/session/{session_id}/write", response_model=WriteMemoryResponse)
async def session_write(
    request: Request,
    session_id: str,
    body: WriteMemoryRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Write to memory scoped to a session. Same as /memory/write but with session_id in the path. Use X-Eval-Mode for evaluation."""
    if len(body.content) > 100_000:
        raise HTTPException(
            status_code=400, detail="Content exceeds maximum length (100,000 characters)"
        )
    eval_mode = (request.headers.get("X-Eval-Mode") or "").strip().lower() in ("true", "1", "yes")
    try:
        result = await orchestrator.write(
            tenant_id=auth.tenant_id,
            content=body.content,
            context_tags=body.context_tags or ["conversation"],
            session_id=session_id,
            memory_type=body.memory_type,
            metadata=body.metadata,
            turn_id=body.turn_id,
            agent_id=body.agent_id,
            namespace=body.namespace,
            timestamp=body.timestamp,
            eval_mode=eval_mode,
            media=body.media,
        )
        MEMORY_WRITES.labels(tenant_id=auth.tenant_id, status="success").inc()
        return WriteMemoryResponse(
            success=True,
            memory_id=result.get("memory_id"),
            chunks_created=result.get("chunks_created", 0),
            message=result.get("message", "Memory stored successfully"),
            eval_outcome=result.get("eval_outcome"),
            eval_reason=result.get("eval_reason"),
        )
    except Exception as e:
        MEMORY_WRITES.labels(tenant_id=auth.tenant_id, status="error").inc()
        logger.exception("session_write_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post(
    "/session/{session_id}/read",
    response_model=ReadMemoryResponse,
)
async def session_read(
    session_id: str,
    body: ReadMemoryRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Retrieve memories scoped to path `session_id`."""
    MEMORY_READS.labels(tenant_id=auth.tenant_id).inc()
    try:
        return await _execute_read_memory(
            tenant_id=auth.tenant_id,
            body=body,
            orchestrator=orchestrator,
            source_session_id=session_id,
        )
    except Exception as e:
        logger.exception("session_read_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.get("/session/{session_id}/context", response_model=SessionContextResponse)
async def session_context(
    session_id: str,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Get full session context for LLM injection: messages, tool results, scratch pad, and a preformatted context string."""
    try:
        ctx = await orchestrator.get_session_context(
            tenant_id=auth.tenant_id,
            session_id=session_id,
        )

        def to_memory_item(d):
            return MemoryItem(
                id=d["id"],
                text=d["text"],
                type=d["type"],
                confidence=d["confidence"],
                relevance=d["relevance"],
                timestamp=d["timestamp"],
                metadata=d.get("metadata") or {},
            )

        return SessionContextResponse(
            session_id=session_id,
            messages=[to_memory_item(m) for m in ctx.get("messages", [])],
            tool_results=[to_memory_item(t) for t in ctx.get("tool_results", [])],
            scratch_pad=[to_memory_item(s) for s in ctx.get("scratch_pad", [])],
            context_string=ctx.get("context_string", ""),
        )
    except Exception as e:
        logger.exception("session_context_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.delete("/memory/all")
async def delete_all_memories(
    auth: AuthContext = Depends(require_admin_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Delete all memories for the authenticated tenant. Admin-only. Use for GDPR data erasure."""
    try:
        affected = await orchestrator.delete_all(tenant_id=auth.tenant_id)
        return {"affected_count": affected}
    except Exception as e:
        logger.exception("delete_all_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.get("/health")
async def health_check():
    """Liveness/readiness check. Returns status and timestamp. No authentication required."""
    return {"status": "healthy", "timestamp": datetime.now(UTC).isoformat()}


@router.post("/memory/consolidate_windowed", response_model=WindowConsolidateResponse)
async def consolidate_windowed_endpoint(
    body: WindowConsolidateRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Run Windowed Micro-Sleep Consolidation (Hypergraph + Proustian Cues + Conway + DMN)."""
    try:
        stats = await orchestrator.consolidate_windowed(
            tenant_id=auth.tenant_id,
            session_id=body.session_id,
            namespace=body.namespace,
            max_episodes=body.max_episodes,
            use_llm=body.use_llm,
        )
        return WindowConsolidateResponse(**stats)
    except Exception as e:
        logger.exception("window_consolidate_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/feedback", response_model=FeedbackResponse)
async def feedback_endpoint(
    body: FeedbackRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Apply Dopaminergic Reward Prediction Error (RPE) feedback & Procedural compilation."""
    try:
        res = await orchestrator.feedback(
            tenant_id=auth.tenant_id,
            outcome_reward=body.outcome_reward,
            expected_reward=body.expected_reward,
            query=body.query,
            memory_ids=body.memory_ids,
            correction_text=body.correction_text,
            preferred_steps=body.preferred_steps,
            session_id=body.session_id,
        )
        return FeedbackResponse(**res)
    except Exception as e:
        logger.exception("feedback_rpe_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/simulate", response_model=SimulateResponse)
async def simulate_endpoint(
    body: SimulateRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Execute Hippocampal Forward Preplay / Counterfactual Simulation."""
    try:
        verdict = await orchestrator.simulate(
            tenant_id=auth.tenant_id,
            scenario=body.scenario,
            max_results=body.max_results,
            context_filter=body.context_filter,
        )
        return SimulateResponse(**verdict)
    except Exception as e:
        logger.exception("simulate_preplay_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/read/stream")
async def read_memory_stream(
    body: ReadMemoryRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Stream memories as Server-Sent Events (SSE).

    Same retrieval semantics as /memory/read, but results are streamed
    incrementally. Useful for large result sets or UIs that want progressive
    rendering. Each event is a JSON-encoded MemoryItem.
    """
    from starlette.responses import StreamingResponse

    MEMORY_READS.labels(tenant_id=auth.tenant_id).inc()
    start = datetime.now(UTC)

    memory_type_values = (
        [mt.value if hasattr(mt, "value") else str(mt) for mt in body.memory_types]
        if body.memory_types
        else None
    )

    async def event_generator():
        try:
            stream_kwargs: dict[str, Any] = {
                "tenant_id": auth.tenant_id,
                "query": body.query,
                "max_results": body.max_results,
                "context_filter": body.context_filter,
                "memory_types": memory_type_values,
                "since": body.since,
                "until": body.until,
                "user_timezone": body.user_timezone,
                "namespace": body.namespace,
            }
            if getattr(body, "fast_mode", False):
                stream_kwargs["skip_llm_probing"] = True
            if getattr(body, "target_model", None) is not None:
                stream_kwargs["target_model"] = body.target_model
            _maybe_add_include_pending(stream_kwargs, body, orchestrator)
            _maybe_add_probe_only(stream_kwargs, body, orchestrator)
            packet = await orchestrator.read(**stream_kwargs)
            for mem in packet.all_memories:
                item = _to_memory_item(mem)
                yield f"data: {json.dumps(item.model_dump(), default=str)}\n\n"

            elapsed_ms = (datetime.now(UTC) - start).total_seconds() * 1000
            meta = {
                "total_count": len(packet.all_memories),
                "elapsed_ms": round(elapsed_ms, 2),
                "retrieval_meta": packet.retrieval_meta,
            }
            yield f"event: done\ndata: {json.dumps(meta)}\n\n"
        except Exception as e:
            logger.exception("stream_read_failed", tenant_id=auth.tenant_id, error=str(e))
            yield f"event: error\ndata: {json.dumps({'detail': _safe_500_detail(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _resolve_intrinsic_symbol(name: str, fallback_submodules: tuple[str, ...] = ()) -> Any:
    """Resolve an optional ActiveCML symbol from src.intrinsic lazily."""
    try:
        intrinsic_mod = importlib.import_module("src.intrinsic")
        sym = getattr(intrinsic_mod, name, None)
        if sym is not None:
            return sym
    except ImportError:
        pass
    for submod in fallback_submodules:
        try:
            mod = importlib.import_module(f"src.intrinsic.{submod}")
            sym = getattr(mod, name, None)
            if sym is not None:
                return sym
        except ImportError:
            continue
    return None


def _is_hf_model_registered(runtime: Any, model_id: str) -> bool:
    """Check whether a model_id is registered as a white-box HF model in runtime."""
    if runtime is None:
        return False
    for attr in ("has_hf_model", "is_registered"):
        fn = getattr(runtime, attr, None)
        if callable(fn):
            return bool(fn(model_id))
    reg_fn = getattr(runtime, "registered_hf_models", None)
    if callable(reg_fn):
        return model_id in (reg_fn() or [])
    hf_models = getattr(runtime, "_hf_models", None)
    if isinstance(hf_models, dict):
        return model_id in hf_models
    return False


def _register_projector_in_store(store: Any, model_id: str, projector: Any) -> None:
    """Register a fitted CrossSpaceProjector in the tiered intrinsic store."""
    if store is None:
        return
    for method_name in ("register_projector", "put_projector", "set_projector"):
        fn = getattr(store, method_name, None)
        if callable(fn):
            try:
                fn(model_id, projector)
            except TypeError:
                fn(projector)
            return


def _build_subconscious_config(body: IntrinsicGenerateRequest, settings: Any) -> Any:
    """Build a SubconsciousConfig from settings overridden by per-request fields."""
    from ..subconscious.schemas import SubconsciousConfig

    sc = getattr(settings, "subconscious", None)
    enabled = bool(
        body.subconscious and getattr(settings.features, "subconscious_recall_enabled", True)
    )
    base_kwargs: dict[str, Any] = (
        {
            "listener_mode": sc.listener_mode,
            "injection_style": sc.injection_style,
            "probe_stride_tokens": sc.probe_stride_tokens,
            "window_clauses": sc.window_clauses,
            "firing_threshold": sc.firing_threshold,
            "noise_floor": sc.noise_floor,
            "decay_lambda": sc.decay_lambda,
            "convergence_bonus": sc.convergence_bonus,
            "refractory_tokens": sc.refractory_tokens,
            "initial_warmup_tokens": sc.initial_warmup_tokens,
            "max_injections_per_turn": sc.max_injections_per_turn,
            "novelty_max_cosine": sc.novelty_max_cosine,
            "novelty_max_jaccard": sc.novelty_max_jaccard,
            "strip_recall_tags": sc.strip_recall_tags,
        }
        if sc is not None
        else {}
    )
    if body.subconscious_mode != "auto":
        base_kwargs["injection_style"] = body.subconscious_mode
    if body.listener_mode != "auto":
        base_kwargs["listener_mode"] = body.listener_mode
    if body.refractory_tokens is not None:
        base_kwargs["refractory_tokens"] = body.refractory_tokens
    if body.firing_threshold is not None:
        base_kwargs["firing_threshold"] = body.firing_threshold
    if body.max_injections is not None:
        base_kwargs["max_injections_per_turn"] = body.max_injections
    base_kwargs["strip_recall_tags"] = body.strip_recall_tags
    if not enabled:
        base_kwargs["max_injections_per_turn"] = 0
    return SubconsciousConfig(**base_kwargs)


async def _collect_calibration_samples(
    orchestrator: MemoryOrchestrator,
    tenant_id: str,
    *,
    sample_tenant_memories: bool,
    max_samples: int,
) -> tuple[list[str], list[list[float] | None]]:
    """Sample active non-quarantined tenant memories + precomputed embeddings with anchor fallback."""
    try:
        from ..intrinsic.activation_hooks import _DEFAULT_ANCHOR_TEXTS

        anchors = list(_DEFAULT_ANCHOR_TEXTS)
    except Exception:
        anchors = [
            "The user lives in Seattle and works as a structural engineer.",
            "Always respond concisely in bullet points without markdown tables.",
            "The user is strictly vegetarian and allergic to peanuts.",
            "Prefer Python 3.12 with asyncio and strict type annotations.",
        ]

    texts: list[str] = []
    precomputed: list[list[float] | None] = []
    seen: set[str] = set()
    if sample_tenant_memories:
        try:
            from ..subconscious.resonance_index import TenantResonanceIndex

            res_idx = await TenantResonanceIndex.hydrate_from_orchestrator(orchestrator, tenant_id)
            for entry in res_idx.entries:
                txt = (entry.text or "").strip()
                if txt and txt not in seen:
                    seen.add(txt)
                    texts.append(txt)
                    precomputed.append(res_idx.get_embedding(entry.memory_id))
                    if len(texts) >= max_samples:
                        return texts, precomputed
        except Exception as exc:
            logger.debug("reverse_calibration_tenant_sample_failed", error=str(exc))

    if not sample_tenant_memories or len(texts) < 16:
        for anchor in anchors:
            if anchor not in seen:
                seen.add(anchor)
                texts.append(anchor)
                precomputed.append(None)
                if len(texts) >= max_samples:
                    break

    return texts[:max_samples], precomputed[:max_samples]


def _make_cached_embed_fn(
    sync_embed_fn: Any,
    sample_texts: list[str],
    precomputed_embeddings: list[list[float] | None],
) -> Any:
    """Wrap sync_embed_fn with precomputed tenant embeddings to skip redundant embedder calls."""
    cached: dict[str, list[float]] = {
        txt: emb
        for txt, emb in zip(sample_texts, precomputed_embeddings, strict=True)
        if emb is not None and len(emb) > 0
    }
    if not cached:
        return sync_embed_fn

    def _cached_embed_fn(texts: list[str]) -> list[list[float]]:
        missing = [t for t in texts if t not in cached]
        if missing:
            computed = sync_embed_fn(missing)
            for t, vec in zip(missing, computed, strict=True):
                cached[t] = list(vec)
        return [cached[t] for t in texts]

    return _cached_embed_fn


def _invoke_calibrate_both(
    cal_both_fn: Any,
    model_id: str,
    embed_fn: Any,
    sample_texts: list[str],
    precomputed_embeddings: list[list[float] | None],
    rank: int,
    reg: float,
) -> tuple[Any, Any]:
    """Invoke runtime.calibrate_both_projectors adaptively across supported signatures."""
    try:
        sig = inspect.signature(cal_both_fn)
        params = dict(sig.parameters)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = True

    kwargs: dict[str, Any] = {}
    if accepts_var_kw or "sample_texts" in params:
        kwargs["sample_texts"] = sample_texts
    elif "anchor_texts" in params:
        kwargs["anchor_texts"] = sample_texts
    if accepts_var_kw or "rank" in params:
        kwargs["rank"] = rank
    if accepts_var_kw or "reverse_rank" in params:
        kwargs["reverse_rank"] = max(rank, 64)
    if accepts_var_kw or "reg" in params:
        kwargs["reg"] = reg
    if (
        (accepts_var_kw or "precomputed_embeddings" in params)
        and precomputed_embeddings
        and any(e is not None for e in precomputed_embeddings)
    ):
        kwargs["precomputed_embeddings"] = precomputed_embeddings

    res = cal_both_fn(model_id, embed_fn, **kwargs)
    if isinstance(res, dict):
        return res.get("projector"), res.get("reverse_projector")
    if isinstance(res, tuple) and len(res) >= 2:
        return res[0], res[1]
    return res, None


@router.post("/memory/intrinsic/calibrate", response_model=IntrinsicCalibrateResponse)
async def calibrate_intrinsic_projector(
    body: IntrinsicCalibrateRequest,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Calibrate a CrossSpaceProjector (and optional reverse projector) for a target LLM."""
    cross_space_cls = _resolve_intrinsic_symbol(
        "CrossSpaceProjector",
        ("activation_hooks", "cross_space", "projector", "space_projector"),
    )
    hidden_to_emb_cls = _resolve_intrinsic_symbol(
        "HiddenToEmbeddingProjector",
        ("activation_hooks",),
    )
    get_store_fn = _resolve_intrinsic_symbol(
        "get_tiered_intrinsic_store", ("tiered_store", "store")
    )
    get_runtime_fn = _resolve_intrinsic_symbol("get_intrinsic_runtime", ("runtime", "controller"))

    store = get_store_fn() if callable(get_store_fn) else None
    runtime = get_runtime_fn() if callable(get_runtime_fn) else None

    try:
        if body.embeddings is not None and body.hidden_by_layer is not None:
            if cross_space_cls is None:
                raise HTTPException(
                    status_code=501,
                    detail="CrossSpaceProjector is not available in this installation.",
                )
            try:
                hidden_by_layer_int = {int(k): v for k, v in body.hidden_by_layer.items()}
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="hidden_by_layer keys must be integer layer indices.",
                ) from exc

            projector = cross_space_cls.fit_pairs(
                body.model_id,
                body.embeddings,
                hidden_by_layer_int,
                rank=body.rank,
                reg=body.reg,
            )
            _register_projector_in_store(store, body.model_id, projector)

            reverse_calibrated = False
            samples_used = 0
            if body.calibrate_reverse_projector and hidden_to_emb_cls is not None:
                rev_proj = hidden_to_emb_cls.fit_pairs(
                    body.model_id,
                    hidden_by_layer_int,
                    body.embeddings,
                    rank=max(body.rank, 64),
                    reg=body.reg,
                )
                reg_rev_fn = getattr(store, "register_reverse_projector", None)
                if callable(reg_rev_fn):
                    reg_rev_fn(body.model_id, rev_proj)
                reverse_calibrated = True
                samples_used = len(body.embeddings)

            embed_dim = int(
                getattr(projector, "embed_dim", len(body.embeddings[0]) if body.embeddings else 0)
            )
            first_layer: list[list[float]] = next(iter(hidden_by_layer_int.values()), [])
            hidden_dim = int(
                getattr(projector, "hidden_dim", len(first_layer[0]) if first_layer else 0)
            )
            layers_calibrated = sorted(
                int(layer)
                for layer in (getattr(projector, "layers", None) or hidden_by_layer_int.keys())
            )
            return IntrinsicCalibrateResponse(
                success=True,
                model_id=body.model_id,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                layers_calibrated=layers_calibrated,
                rank=body.rank,
                message=f"Calibrated CrossSpaceProjector for '{body.model_id}' from {len(body.embeddings)} pairs.",
                reverse_projector_calibrated=reverse_calibrated,
                calibration_samples_used=samples_used,
            )

        if not _is_hf_model_registered(runtime, body.model_id):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{body.model_id}' is not registered as a white-box HF model and "
                    "no calibration pairs (embeddings, hidden_by_layer) were provided."
                ),
            )

        embeddings_client = getattr(getattr(orchestrator, "hippocampal", None), "embeddings", None)
        if embeddings_client is None:
            raise HTTPException(
                status_code=503,
                detail="Hippocampal embedding client is unavailable for live HF calibration.",
            )

        loop = asyncio.get_running_loop()

        def _sync_embed_fn(texts: list[str]) -> list[list[float]]:
            if hasattr(embeddings_client, "embed_batch"):
                res = asyncio.run_coroutine_threadsafe(
                    embeddings_client.embed_batch(texts), loop
                ).result()
                return [list(getattr(r, "embedding", r)) for r in res]

            async def _embed_all() -> list[list[float]]:
                out = []
                for text in texts:
                    item = await embeddings_client.embed(text)
                    out.append(list(getattr(item, "embedding", item)))
                return out

            return asyncio.run_coroutine_threadsafe(_embed_all(), loop).result()

        sample_texts: list[str] = []
        precomputed_embeddings: list[list[float] | None] = []
        embed_fn_for_cal: Any = _sync_embed_fn
        if body.calibrate_reverse_projector:
            sample_texts, precomputed_embeddings = await _collect_calibration_samples(
                orchestrator,
                auth.tenant_id,
                sample_tenant_memories=body.sample_tenant_memories,
                max_samples=body.max_calibration_samples,
            )
            embed_fn_for_cal = _make_cached_embed_fn(
                _sync_embed_fn, sample_texts, precomputed_embeddings
            )

        projector = None
        rev_proj = None
        reverse_calibrated = False
        samples_used = 0

        cal_both_fn = getattr(runtime, "calibrate_both_projectors", None)
        if body.calibrate_reverse_projector and callable(cal_both_fn):
            projector, rev_proj = await asyncio.to_thread(
                _invoke_calibrate_both,
                cal_both_fn,
                body.model_id,
                embed_fn_for_cal,
                sample_texts,
                precomputed_embeddings,
                body.rank,
                body.reg,
            )
            if rev_proj is not None:
                reg_rev_fn = getattr(store, "register_reverse_projector", None)
                if callable(reg_rev_fn):
                    reg_rev_fn(body.model_id, rev_proj)
                reverse_calibrated = True
                samples_used = len(sample_texts)

        if projector is None:
            cal_proj_fn = getattr(runtime, "calibrate_model_projector", None)
            if callable(cal_proj_fn):
                projector = await asyncio.to_thread(
                    cal_proj_fn,
                    body.model_id,
                    embed_fn_for_cal,
                    rank=body.rank,
                )

        if projector is None:
            for method_name in ("calibrate_hf", "calibrate_model", "calibrate_projector"):
                fn = getattr(runtime, method_name, None)
                if callable(fn):
                    projector = await asyncio.to_thread(
                        fn,
                        body.model_id,
                        embeddings_client,
                        rank=body.rank,
                        reg=body.reg,
                    )
                    break

        if projector is None and cross_space_cls is not None:
            for cls_method in ("fit_from_hf", "calibrate_from_hf"):
                fn = getattr(cross_space_cls, cls_method, None)
                if callable(fn):
                    projector = await asyncio.to_thread(
                        fn,
                        runtime,
                        body.model_id,
                        embeddings_client,
                        rank=body.rank,
                        reg=body.reg,
                    )
                    break

        if projector is None:
            raise HTTPException(
                status_code=501,
                detail="Live HF calibration handler is not implemented in intrinsic runtime.",
            )

        _register_projector_in_store(store, body.model_id, projector)

        if body.calibrate_reverse_projector and not reverse_calibrated:
            cal_rev_fn = getattr(runtime, "calibrate_reverse_projector", None)
            if callable(cal_rev_fn):
                rev_proj = await asyncio.to_thread(
                    cal_rev_fn,
                    body.model_id,
                    embed_fn_for_cal,
                    sample_texts=sample_texts,
                    rank=max(body.rank, 64),
                )
                reg_rev_fn = getattr(store, "register_reverse_projector", None)
                if callable(reg_rev_fn) and rev_proj is not None:
                    reg_rev_fn(body.model_id, rev_proj)
                reverse_calibrated = True
                samples_used = len(sample_texts)

        embed_dim = int(getattr(projector, "embed_dim", 0) or 0)
        hidden_dim = int(getattr(projector, "hidden_dim", 0) or 0)
        layers_calibrated = sorted(
            int(layer) for layer in (getattr(projector, "layers", None) or [])
        )
        return IntrinsicCalibrateResponse(
            success=True,
            model_id=body.model_id,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            layers_calibrated=layers_calibrated,
            rank=body.rank,
            message=f"Calibrated CrossSpaceProjector from live HF model '{body.model_id}'.",
            reverse_projector_calibrated=reverse_calibrated,
            calibration_samples_used=samples_used,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("intrinsic_calibrate_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/generate", response_model=IntrinsicGenerateResponse)
async def generate_with_intrinsic_memory(
    body: IntrinsicGenerateRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Retrieve memories, synthesize ActiveCML intrinsic spec, and generate a grounded response."""
    if body.store_turn and not auth.can_write:
        raise HTTPException(status_code=403, detail="Write permission required to store turn")

    start = datetime.now(UTC)
    settings = get_settings()
    intrinsic_cfg = getattr(settings, "intrinsic", None)
    effective_model = (
        body.target_model
        or getattr(intrinsic_cfg, "default_target_model", None)
        or settings.llm_internal.model
    )
    query = body.query or body.prompt

    try:
        async with _track_foreground_if_supported(orchestrator, auth.tenant_id, is_mutation=False):
            get_runtime_fn = _resolve_intrinsic_symbol("get_intrinsic_runtime", ("runtime",))
            runtime = get_runtime_fn() if callable(get_runtime_fn) else None
            hf_registered = _is_hf_model_registered(runtime, effective_model)

            if body.subconscious and getattr(
                settings.features, "subconscious_recall_enabled", True
            ):
                if body.provider == "hf_whitebox":
                    if runtime is None or not callable(
                        getattr(runtime, "stream_hf_subconscious", None)
                    ):
                        raise HTTPException(
                            status_code=501,
                            detail="White-box HuggingFace subconscious runtime is unavailable.",
                        )
                    if not hf_registered:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Model '{effective_model}' is not registered in the white-box HF runtime.",
                        )

                from ..subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

                sub_cfg = _build_subconscious_config(body, settings)
                res = await SubconsciousStreamOrchestrator(orchestrator, runtime=runtime).generate(
                    tenant_id=auth.tenant_id,
                    prompt=body.prompt,
                    query=query,
                    target_model=effective_model,
                    provider=body.provider,
                    system_prompt=body.system_prompt,
                    session_id=body.session_id,
                    namespace=body.namespace,
                    max_results=body.max_results,
                    max_new_tokens=body.max_new_tokens,
                    temperature=body.temperature,
                    fast_mode=body.fast_mode,
                    store_turn=body.store_turn,
                    subconscious_config=sub_cfg,
                )
                provider_used = str(res.get("provider_used") or body.provider)
                INTRINSIC_GENERATIONS.labels(provider=provider_used, status="success").inc()
                recalls = [
                    SubconsciousRecallItem.model_validate(item)
                    for item in (res.get("subconscious_recalls") or [])
                ]
                return IntrinsicGenerateResponse(
                    text=str(res.get("text") or ""),
                    target_model=str(res.get("target_model") or effective_model),
                    provider_used=provider_used,
                    memories_retrieved=int(res.get("memories_retrieved") or 0),
                    selected_depths=list(res.get("selected_depths") or []),
                    applied_mechanisms=list(res.get("applied_mechanisms") or []),
                    intrinsic_injection=res.get("intrinsic_injection"),
                    elapsed_ms=float(res.get("elapsed_ms") or 0.0),
                    subconscious_recalls=recalls,
                    internal_context_text=res.get("internal_context_text"),
                    stream_interrupts=int(res.get("stream_interrupts") or 0),
                )

            read_kwargs: dict[str, Any] = {
                "tenant_id": auth.tenant_id,
                "query": query,
                "max_results": body.max_results,
                "target_model": effective_model,
                "skip_llm_probing": body.fast_mode,
            }
            if body.namespace is not None:
                read_kwargs["namespace"] = body.namespace
            if body.session_id is not None:
                read_kwargs["working_memory_scope_id"] = body.session_id

            try:
                packet = await orchestrator.read(**read_kwargs)
            except TypeError as exc:
                err_msg = str(exc)
                if "target_model" in err_msg:
                    read_kwargs.pop("target_model", None)
                if "skip_llm_probing" in err_msg:
                    read_kwargs.pop("skip_llm_probing", None)
                packet = await orchestrator.read(**read_kwargs)

            raw_spec = (getattr(packet, "retrieval_meta", None) or {}).get("intrinsic_injection")
            spec_dict: dict[str, Any] = raw_spec if isinstance(raw_spec, dict) else {}

            from ..retrieval.packet_builder import MemoryPacketBuilder

            llm_context = MemoryPacketBuilder().to_llm_context(
                packet,
                prepend_synaptic_prefix=True,
            )
            full_system_prompt = (
                f"{llm_context}\n\n{body.system_prompt}" if llm_context else body.system_prompt
            )

            applied_mechanisms: list[str] = []
            provider_used = body.provider

            if body.provider == "hf_whitebox" or (body.provider == "auto" and hf_registered):
                if runtime is None or not callable(getattr(runtime, "generate_hf", None)):
                    raise HTTPException(
                        status_code=501,
                        detail="White-box HuggingFace intrinsic runtime is unavailable.",
                    )
                if not hf_registered:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Model '{effective_model}' is not registered in the white-box HF runtime.",
                    )
                hf_result = await asyncio.to_thread(
                    runtime.generate_hf,
                    effective_model,
                    body.prompt,
                    packet,
                    max_new_tokens=body.max_new_tokens,
                    temperature=body.temperature,
                    tenant_id=auth.tenant_id,
                )
                if isinstance(hf_result, str):
                    generated_text = hf_result
                    applied_mechanisms = list(spec_dict.get("selected_depths") or [])
                elif isinstance(hf_result, dict):
                    generated_text = str(hf_result.get("text", "") or "")
                    if isinstance(hf_result.get("spec"), dict):
                        raw_spec = hf_result["spec"]
                        spec_dict = raw_spec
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
                from ..utils.llm import (
                    OpenAICompatibleClient,
                    _build_llm_client_from_config,
                    _content_or_warn,
                )

                cfg_provider = (settings.llm_internal.provider or "openai").lower()
                target_provider = cfg_provider if body.provider == "auto" else body.provider
                if target_provider in ("anthropic", "claude", "gemini"):
                    api_key = (
                        settings.llm_internal.api_key
                        or os.environ.get("OPENAI_API_KEY")
                        or os.environ.get("OPENROUTER_API_KEY")
                        or ""
                    )
                    client = _build_llm_client_from_config(
                        provider=target_provider,
                        model=effective_model,
                        api_key=api_key,
                        base_url=settings.llm_internal.base_url,
                        env_prefix="LLM_INTERNAL",
                        extra_body=settings.llm_internal.extra_body,
                    )
                    generated_text = await client.complete(
                        body.prompt,
                        temperature=body.temperature,
                        max_tokens=body.max_new_tokens,
                        system_prompt=full_system_prompt,
                    )
                    provider_used = (
                        "anthropic" if target_provider in ("anthropic", "claude") else "gemini"
                    )
                    if spec_dict.get("canonical_kv_prefix"):
                        applied_mechanisms.append("synaptic_kv")
                else:
                    vllm_lora_routing = bool(getattr(intrinsic_cfg, "vllm_lora_routing", False))
                    lora_adapter_id = spec_dict.get("lora_adapter_id")
                    request_model = (
                        str(lora_adapter_id)
                        if (vllm_lora_routing and lora_adapter_id)
                        else effective_model
                    )
                    oai_client = OpenAICompatibleClient(model=request_model)
                    base_url = str(
                        getattr(oai_client, "_base_url", "")
                        or getattr(getattr(oai_client, "client", None), "base_url", "")
                        or ""
                    ).rstrip("/")
                    endpoint_key = f"{base_url}::{oai_client.model}"
                    raw_logit_bias = spec_dict.get("logit_bias")
                    logit_bias_ok = (
                        isinstance(raw_logit_bias, dict)
                        and bool(raw_logit_bias)
                        and spec_dict.get("logit_bias_compatible", True) is not False
                        and spec_dict.get("logit_bias_applicable", True) is not False
                        and endpoint_key not in _NO_LOGIT_BIAS_ENDPOINTS
                    )

                    if (
                        logit_bias_ok
                        and hasattr(oai_client, "client")
                        and hasattr(oai_client.client, "chat")
                    ):
                        messages: list[dict[str, str]] = []
                        if full_system_prompt:
                            messages.append({"role": "system", "content": full_system_prompt})
                        messages.append({"role": "user", "content": body.prompt})
                        try:
                            response = await oai_client.client.chat.completions.create(
                                model=oai_client.model,
                                messages=messages,  # type: ignore[arg-type]
                                temperature=body.temperature,
                                max_tokens=body.max_new_tokens,
                                logit_bias=raw_logit_bias,
                                extra_body=oai_client.extra_body,
                            )
                            generated_text = _content_or_warn(
                                response, where="intrinsic_generate", max_tokens=body.max_new_tokens
                            )
                            applied_mechanisms.append("logit")
                        except Exception as exc:
                            err_lower = str(exc).lower()
                            if any(
                                tok in err_lower
                                for tok in ("logit_bias", "400", "422", "invalid_request")
                            ):
                                _NO_LOGIT_BIAS_ENDPOINTS.add(endpoint_key)
                                logger.warning(
                                    "intrinsic_logit_bias_unsupported_fallback",
                                    endpoint=endpoint_key,
                                    error=str(exc),
                                )
                                generated_text = await oai_client.complete(
                                    body.prompt,
                                    temperature=body.temperature,
                                    max_tokens=body.max_new_tokens,
                                    system_prompt=full_system_prompt,
                                )
                            else:
                                raise
                    else:
                        generated_text = await oai_client.complete(
                            body.prompt,
                            temperature=body.temperature,
                            max_tokens=body.max_new_tokens,
                            system_prompt=full_system_prompt,
                        )
                    if spec_dict.get("canonical_kv_prefix"):
                        applied_mechanisms.append("synaptic_kv")
                    if vllm_lora_routing and lora_adapter_id:
                        applied_mechanisms.append("weight_lora")
                    provider_used = "openai_compatible"

            INTRINSIC_GENERATIONS.labels(provider=provider_used, status="success").inc()

            if body.store_turn:
                await orchestrator.write(
                    tenant_id=auth.tenant_id,
                    content=f"User: {body.prompt}\nAssistant: {generated_text}",
                    session_id=body.session_id,
                    namespace=body.namespace,
                    context_tags=["conversation", "intrinsic_generate"],
                    metadata={"target_model": effective_model, "provider": provider_used},
                )

            elapsed_ms = round((datetime.now(UTC) - start).total_seconds() * 1000, 2)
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
    except HTTPException:
        INTRINSIC_GENERATIONS.labels(provider=body.provider, status="error").inc()
        raise
    except Exception as e:
        INTRINSIC_GENERATIONS.labels(provider=body.provider, status="error").inc()
        logger.exception("intrinsic_generate_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/generate/stream")
async def generate_with_intrinsic_memory_stream(
    body: IntrinsicGenerateRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Stream intrinsic + subconscious memory-augmented generation as Server-Sent Events."""
    from starlette.responses import StreamingResponse

    if body.store_turn and not auth.can_write:
        raise HTTPException(status_code=403, detail="Write permission required to store turn")

    settings = get_settings()
    intrinsic_cfg = getattr(settings, "intrinsic", None)
    effective_model = (
        body.target_model
        or getattr(intrinsic_cfg, "default_target_model", None)
        or settings.llm_internal.model
    )
    query = body.query or body.prompt

    get_runtime_fn = _resolve_intrinsic_symbol("get_intrinsic_runtime", ("runtime",))
    runtime = get_runtime_fn() if callable(get_runtime_fn) else None
    hf_registered = _is_hf_model_registered(runtime, effective_model)
    if body.provider == "hf_whitebox":
        if runtime is None or not callable(getattr(runtime, "stream_hf_subconscious", None)):
            raise HTTPException(
                status_code=501,
                detail="White-box HuggingFace subconscious runtime is unavailable.",
            )
        if not hf_registered:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{effective_model}' is not registered in the white-box HF runtime.",
            )

    sub_cfg = _build_subconscious_config(body, settings)

    async def event_generator():
        from ..subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

        summary_ev: dict[str, Any] = {}
        try:
            async with _track_foreground_if_supported(
                orchestrator, auth.tenant_id, is_mutation=False
            ):
                stream_orch = SubconsciousStreamOrchestrator(orchestrator, runtime=runtime)
                async for ev in stream_orch.stream_generate(
                    tenant_id=auth.tenant_id,
                    prompt=body.prompt,
                    query=query,
                    target_model=effective_model,
                    provider=body.provider,
                    system_prompt=body.system_prompt,
                    session_id=body.session_id,
                    namespace=body.namespace,
                    max_results=body.max_results,
                    max_new_tokens=body.max_new_tokens,
                    temperature=body.temperature,
                    fast_mode=body.fast_mode,
                    store_turn=body.store_turn,
                    subconscious_config=sub_cfg,
                ):
                    ev_name = str(ev.get("event") or "token")
                    if ev_name == "summary":
                        summary_ev = ev
                    yield f"event: {ev_name}\ndata: {json.dumps(ev, default=str)}\n\n"

                provider_used = str(summary_ev.get("provider_used") or body.provider)
                INTRINSIC_GENERATIONS.labels(provider=provider_used, status="success").inc()
                done_meta = {
                    "elapsed_ms": summary_ev.get("elapsed_ms", 0.0),
                    "provider_used": provider_used,
                    "stream_interrupts": summary_ev.get("stream_interrupts", 0),
                    "subconscious_recalls": len(summary_ev.get("subconscious_recalls") or []),
                }
                yield f"event: done\ndata: {json.dumps(done_meta, default=str)}\n\n"
        except Exception as e:
            INTRINSIC_GENERATIONS.labels(provider=body.provider, status="error").inc()
            logger.exception(
                "intrinsic_generate_stream_failed", tenant_id=auth.tenant_id, error=str(e)
            )
            yield f"event: error\ndata: {json.dumps({'detail': _safe_500_detail(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/memory/verify_steering", response_model=SteeringVerificationResponse)
async def verify_intrinsic_steering(
    body: SteeringVerificationRequest,
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Run causal steering verification across baseline, steered, and optional sham arms."""
    settings = get_settings()
    intrinsic_cfg = getattr(settings, "intrinsic", None)
    effective_model = (
        body.target_model
        or getattr(intrinsic_cfg, "default_target_model", None)
        or settings.llm_internal.model
    )
    try:
        get_runtime_fn = _resolve_intrinsic_symbol("get_intrinsic_runtime", ("runtime",))
        runtime = get_runtime_fn() if callable(get_runtime_fn) else None
        from ..subconscious.diagnostics import SteeringDiagnosticVerifier

        res = await SteeringDiagnosticVerifier(orchestrator, runtime=runtime).verify(
            tenant_id=auth.tenant_id,
            prompt=body.prompt,
            query=body.query,
            target_model=effective_model,
            provider=body.provider,
            system_prompt=body.system_prompt,
            namespace=body.namespace,
            session_id=body.session_id,
            expected_anchors=list(body.expected_anchors),
            max_results=body.max_results,
            max_new_tokens=body.max_new_tokens,
            include_sham_control=body.include_sham_control,
            sham_cue_text=body.sham_cue_text,
            zero_prompt_ablation=body.zero_prompt_ablation,
            top_k_logits=body.top_k_logits,
            fast_mode=body.fast_mode,
        )
        return SteeringVerificationResponse.model_validate(res)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("verify_steering_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


# ---- Default Mode Network (DMN) Idle Consolidation & Outreach API ----


@router.get("/memory/dmn/status", response_model=DMNStatusResponse)
async def dmn_status(
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Return live DMN status, quiescence state, and host resource telemetry."""
    try:
        return await orchestrator.dmn_status(auth.tenant_id)
    except Exception as e:
        logger.exception("dmn_status_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.get("/memory/dmn/drives", response_model=HomeostaticDriveState)
async def dmn_drives(
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Return live continuous homeostatic drive state for the authenticated tenant."""
    try:
        return await orchestrator.dmn_drives(auth.tenant_id)
    except Exception as e:
        logger.exception("dmn_drives_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/dmn/run", response_model=DMNRunResponse)
async def dmn_run(
    body: DMNRunRequest | None = None,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Trigger a DMN idle consolidation, mind-wandering, and forgetting cycle."""
    req = body or DMNRunRequest()
    try:
        return await orchestrator.dmn_run(
            auth.tenant_id,
            namespace=req.namespace,
            force=req.force,
            use_llm=req.use_llm,
            run_rem_chain=req.run_rem_chain,
            max_pairs=req.max_pairs,
            effector=req.effector,
        )
    except Exception as e:
        logger.exception("dmn_run_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.get("/memory/dmn/outreach", response_model=DMNOutreachListResponse)
async def dmn_outreach(
    namespace: str | None = None,
    status: str = "pending",
    limit: int = Query(default=20, ge=1, le=100),
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """List proactive DMN outreach items for the authenticated tenant."""
    try:
        return await orchestrator.dmn_outreach(
            auth.tenant_id,
            namespace=namespace,
            status=status,
            limit=limit,
        )
    except Exception as e:
        logger.exception("dmn_outreach_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.post("/memory/dmn/outreach/{outreach_id}/ack", response_model=DMNOutreachAckResponse)
async def dmn_ack_outreach(
    outreach_id: str,
    body: DMNOutreachAckRequest | None = None,
    auth: AuthContext = Depends(require_write_permission),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Acknowledge, dismiss, or snooze a proactive DMN outreach item."""
    req = body or DMNOutreachAckRequest()
    try:
        return await orchestrator.dmn_ack_outreach(
            auth.tenant_id,
            outreach_id,
            action=req.action,
            snooze_seconds=req.snooze_seconds,
            feedback_note=req.feedback_note,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("dmn_ack_outreach_failed", tenant_id=auth.tenant_id, error=str(e))
        raise HTTPException(status_code=500, detail=_safe_500_detail(e))


@router.get("/memory/dmn/outreach/stream")
async def dmn_outreach_stream(
    namespace: str | None = None,
    include_pending: bool = True,
    max_events: int | None = Query(default=None, ge=1),
    auth: AuthContext = Depends(get_auth_context),
    orchestrator: MemoryOrchestrator = Depends(get_orchestrator),
):
    """Stream pending and live proactive DMN outreach items via Server-Sent Events."""
    from starlette.responses import StreamingResponse

    async def event_generator():
        seen_ids: set[str] = set()
        emitted = 0
        if include_pending:
            pending_resp = await orchestrator.dmn_outreach(
                auth.tenant_id,
                namespace=namespace,
                status="pending",
                limit=100,
            )
            for item in pending_resp.items:
                seen_ids.add(item.id)
                emitted += 1
                yield f"data: {item.model_dump_json()}\n\n"
                if max_events is not None and emitted >= max_events:
                    return

        sub_iter = orchestrator.dmn_subscribe_outreach(
            auth.tenant_id, namespace=namespace
        ).__aiter__()
        pending_next: asyncio.Task[Any] | None = None
        try:
            while True:
                if pending_next is None:
                    pending_next = asyncio.create_task(sub_iter.__anext__())
                try:
                    item = await asyncio.wait_for(asyncio.shield(pending_next), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                except StopAsyncIteration:
                    pending_next = None
                    break
                pending_next = None
                if item.id not in seen_ids:
                    seen_ids.add(item.id)
                    emitted += 1
                    yield f"data: {item.model_dump_json()}\n\n"
                    if max_events is not None and emitted >= max_events:
                        return
        except asyncio.CancelledError:
            return
        finally:
            if pending_next is not None and not pending_next.done():
                pending_next.cancel()
                await asyncio.gather(pending_next, return_exceptions=True)
            aclose = getattr(sub_iter, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
