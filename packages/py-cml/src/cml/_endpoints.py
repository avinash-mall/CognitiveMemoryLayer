"""Shared endpoint helpers for sync and async clients.

Centralises validation, URL query parameters, request-body construction, and
fallback response helpers so ``client.py`` and ``async_client.py`` stay thin,
type-safe, and free of duplicated logic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from cml.exceptions import ServerError, ValidationError
from cml.models import (
    CreateSessionRequest,
    DashboardFeedbackRequest,
    DashboardForgettingPreviewRequest,
    DashboardRetrievalRequest,
    DashboardSimulateRequest,
    DashboardWindowConsolidateRequest,
    DashboardWriteSimulationRequest,
    DMNEffectorKind,
    DMNOutreachAckRequest,
    DMNOutreachItem,
    DMNRunRequest,
    FeedbackRequest,
    ForgetRequest,
    IntrinsicCalibrateRequest,
    IntrinsicGenerateRequest,
    ReadRequest,
    ReadResponse,
    SimulateRequest,
    SteeringVerificationRequest,
    TurnRequest,
    UpdateRequest,
    WindowConsolidateRequest,
    WriteBatchRequest,
    WriteBatchResponse,
    WriteBatchTurn,
    WriteRequest,
)


def _dump_request(
    model_cls: type[BaseModel], /, *, by_alias: bool = False, **kwargs: Any
) -> dict[str, Any]:
    try:
        model = model_cls(**kwargs)
    except PydanticValidationError as exc:
        raise ValidationError(str(exc)) from exc
    return model.model_dump(exclude_none=True, by_alias=by_alias, mode="json")


def eval_mode_headers(eval_mode: bool) -> dict[str, str] | None:
    return {"X-Eval-Mode": "true"} if eval_mode else None


def build_write_body(
    content: str,
    *,
    context_tags: list[str] | None = None,
    session_id: str | None = None,
    memory_type: Any | None = None,
    namespace: str | None = None,
    metadata: dict[str, Any] | None = None,
    turn_id: str | None = None,
    agent_id: str | None = None,
    timestamp: datetime | None = None,
    media: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _dump_request(
        WriteRequest,
        content=content,
        context_tags=context_tags,
        session_id=session_id,
        memory_type=memory_type,
        namespace=namespace,
        metadata=metadata or {},
        turn_id=turn_id,
        agent_id=agent_id,
        timestamp=timestamp,
        media=media,
    )


def build_read_body(
    query: str,
    *,
    max_results: int = 10,
    context_filter: list[str] | None = None,
    memory_types: list[Any] | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    response_format: Literal["packet", "list", "llm_context"] = "packet",
    user_timezone: str | None = None,
    namespace: str | None = None,
    fast_mode: bool = False,
    target_model: str | None = None,
    probe_only: bool = False,
) -> dict[str, Any]:
    payload = _dump_request(
        ReadRequest,
        by_alias=True,
        query=query,
        max_results=max_results,
        context_filter=context_filter,
        memory_types=memory_types,
        since=since,
        until=until,
        format=response_format,
        user_timezone=user_timezone,
        namespace=namespace,
        fast_mode=fast_mode,
        target_model=target_model,
        probe_only=probe_only,
    )
    if not fast_mode:
        payload.pop("fast_mode", None)
    if not probe_only:
        payload.pop("probe_only", None)
    return payload


def build_read_stream_body(
    query: str,
    *,
    max_results: int = 10,
    context_filter: list[str] | None = None,
    memory_types: list[Any] | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    user_timezone: str | None = None,
    namespace: str | None = None,
    fast_mode: bool = False,
    target_model: str | None = None,
    probe_only: bool = False,
) -> dict[str, Any]:
    payload = _dump_request(
        ReadRequest,
        by_alias=True,
        query=query,
        max_results=max_results,
        context_filter=context_filter,
        memory_types=memory_types,
        since=since,
        until=until,
        user_timezone=user_timezone,
        namespace=namespace,
        fast_mode=fast_mode,
        target_model=target_model,
        probe_only=probe_only,
    )
    if not fast_mode:
        payload.pop("fast_mode", None)
    if not probe_only:
        payload.pop("probe_only", None)
    return payload


def empty_read_response(query: str) -> ReadResponse:
    return ReadResponse(query=query, memories=[], total_count=0, elapsed_ms=0.0)


def build_turn_body(
    user_message: str,
    *,
    assistant_response: str | None = None,
    session_id: str | None = None,
    max_context_tokens: int = 1500,
    timestamp: datetime | None = None,
    user_timezone: str | None = None,
    target_model: str | None = None,
) -> dict[str, Any]:
    return _dump_request(
        TurnRequest,
        user_message=user_message,
        assistant_response=assistant_response,
        session_id=session_id,
        max_context_tokens=max_context_tokens,
        timestamp=timestamp,
        user_timezone=user_timezone,
        target_model=target_model,
    )


def build_intrinsic_generate_body(
    prompt: str,
    *,
    query: str | None = None,
    target_model: str | None = None,
    provider: Literal["auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"] = "auto",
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
) -> dict[str, Any]:
    return _dump_request(
        IntrinsicGenerateRequest,
        prompt=prompt,
        query=query,
        target_model=target_model,
        provider=provider,
        system_prompt=system_prompt,
        session_id=session_id,
        namespace=namespace,
        max_results=max_results,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        fast_mode=fast_mode,
        store_turn=store_turn,
        subconscious=subconscious,
        subconscious_mode=subconscious_mode,
        listener_mode=listener_mode,
        refractory_tokens=refractory_tokens,
        firing_threshold=firing_threshold,
        max_injections=max_injections,
        strip_recall_tags=strip_recall_tags,
    )


def build_intrinsic_calibrate_body(
    model_id: str,
    *,
    embeddings: list[list[float]] | None = None,
    hidden_by_layer: dict[str, list[list[float]]] | dict[int, list[list[float]]] | None = None,
    rank: int = 32,
    reg: float = 1.0,
    calibrate_reverse_projector: bool = True,
    sample_tenant_memories: bool = True,
    max_calibration_samples: int = 1024,
) -> dict[str, Any]:
    normalized_hidden = (
        {str(k): v for k, v in hidden_by_layer.items()} if hidden_by_layer is not None else None
    )
    return _dump_request(
        IntrinsicCalibrateRequest,
        model_id=model_id,
        embeddings=embeddings,
        hidden_by_layer=normalized_hidden,
        rank=rank,
        reg=reg,
        calibrate_reverse_projector=calibrate_reverse_projector,
        sample_tenant_memories=sample_tenant_memories,
        max_calibration_samples=max_calibration_samples,
    )


def build_verify_steering_body(
    prompt: str,
    *,
    query: str | None = None,
    target_model: str | None = None,
    provider: Literal["auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"] = "auto",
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
) -> dict[str, Any]:
    return _dump_request(
        SteeringVerificationRequest,
        prompt=prompt,
        query=query,
        target_model=target_model,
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
    )


def build_update_body(
    memory_id: UUID,
    *,
    text: str | None = None,
    confidence: float | None = None,
    importance: float | None = None,
    metadata: dict[str, Any] | None = None,
    feedback: str | None = None,
) -> dict[str, Any]:
    return _dump_request(
        UpdateRequest,
        memory_id=memory_id,
        text=text,
        confidence=confidence,
        importance=importance,
        metadata=metadata,
        feedback=feedback,
    )


def build_forget_body(
    *,
    memory_ids: list[UUID] | None = None,
    query: str | None = None,
    before: datetime | None = None,
    action: Literal["delete", "archive", "silence"] = "delete",
) -> dict[str, Any]:
    if not memory_ids and not query and before is None:
        raise ValidationError("At least one of memory_ids, query, or before must be provided")
    return _dump_request(
        ForgetRequest,
        memory_ids=memory_ids,
        query=query,
        before=before,
        action=action,
    )


def build_create_session_body(
    *,
    name: str | None = None,
    ttl_hours: int = 24,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _dump_request(
        CreateSessionRequest,
        name=name,
        ttl_hours=ttl_hours,
        metadata=metadata or {},
    )


def require_delete_all_confirmation(confirm: bool) -> None:
    if not confirm:
        raise ValidationError("delete_all requires confirm=True to avoid accidental data loss")


def require_reset_confirmation(confirm: bool) -> dict[str, bool]:
    if not confirm:
        raise ValidationError("You must pass confirm=True to reset the database.")
    return {"confirm": True}


def build_consolidate_windowed_body(
    *,
    session_id: str | None = None,
    namespace: str | None = None,
    max_episodes: int = 2000,
    use_llm: bool | None = None,
) -> dict[str, Any]:
    return _dump_request(
        WindowConsolidateRequest,
        session_id=session_id,
        namespace=namespace,
        max_episodes=max_episodes,
        use_llm=use_llm,
    )


def build_feedback_body(
    outcome_reward: float,
    *,
    expected_reward: float = 0.5,
    query: str | None = None,
    memory_ids: list[str] | None = None,
    correction_text: str | None = None,
    preferred_steps: list[str] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    return _dump_request(
        FeedbackRequest,
        outcome_reward=outcome_reward,
        expected_reward=expected_reward,
        query=query,
        memory_ids=memory_ids,
        correction_text=correction_text,
        preferred_steps=preferred_steps,
        session_id=session_id,
    )


def build_simulate_body(
    scenario: str,
    *,
    max_results: int = 12,
    context_filter: list[str] | None = None,
) -> dict[str, Any]:
    return _dump_request(
        SimulateRequest,
        scenario=scenario,
        max_results=max_results,
        context_filter=context_filter,
    )


def build_tenant_user_payload(
    default_tenant_id: str,
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"tenant_id": tenant_id or default_tenant_id}
    if user_id is not None:
        payload["user_id"] = user_id
    return payload


def build_forgetting_payload(
    default_tenant_id: str,
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
    dry_run: bool = True,
    max_memories: int = 5000,
) -> dict[str, Any]:
    payload = build_tenant_user_payload(default_tenant_id, tenant_id=tenant_id, user_id=user_id)
    payload["dry_run"] = dry_run
    payload["max_memories"] = max_memories
    return payload


def validate_batch_write_items(items: list[dict[str, Any]]) -> None:
    for i, item in enumerate(items):
        if not isinstance(item, dict) or "content" not in item:
            raise ValidationError(
                f"Each item must be a dict with a 'content' key; item at index {i} is invalid"
            )


def normalize_write_batch_turns(
    turns: Sequence[WriteBatchTurn | dict[str, Any]],
    *,
    session_id: str | None = None,
    namespace: str | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize write_batch turns while preserving datetime timestamps."""
    if isinstance(turns, (str, bytes)) or not turns:
        raise ValidationError("turns must be a non-empty sequence of WriteBatchTurn or dict items")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(turns):
        if isinstance(item, WriteBatchTurn):
            raw = item.model_dump(exclude_none=False)
        elif isinstance(item, dict):
            raw = dict(item)
        else:
            raise ValidationError(
                f"Each turn must be a WriteBatchTurn or dict; item at index {idx} is {type(item).__name__}"
            )
        if raw.get("session_id") is None and session_id is not None:
            raw["session_id"] = session_id
        if raw.get("namespace") is None and namespace is not None:
            raw["namespace"] = namespace
        try:
            validated = WriteBatchTurn.model_validate(raw)
        except PydanticValidationError as exc:
            raise ValidationError(str(exc)) from exc
        normalized.append(
            {
                "content": validated.content,
                "session_id": validated.session_id,
                "context_tags": validated.context_tags,
                "memory_type": validated.memory_type,
                "namespace": validated.namespace,
                "metadata": validated.metadata,
                "turn_id": validated.turn_id,
                "timestamp": validated.timestamp,
            }
        )
    return normalized


def build_write_batch_chunks(
    turns: Sequence[WriteBatchTurn | dict[str, Any]],
    *,
    session_id: str | None = None,
    namespace: str | None = None,
    chunk_size: int = 500,
) -> list[dict[str, Any]]:
    """Validate turns, apply defaults, and split into <=chunk_size WriteBatchRequest bodies."""
    if chunk_size < 1 or chunk_size > 500:
        raise ValidationError("chunk_size must be between 1 and 500")
    normalized = normalize_write_batch_turns(
        turns,
        session_id=session_id,
        namespace=namespace,
    )
    return [
        _dump_request(WriteBatchRequest, turns=normalized[i : i + chunk_size])
        for i in range(0, len(normalized), chunk_size)
    ]


def merge_write_batch_responses(responses: list[WriteBatchResponse]) -> WriteBatchResponse:
    """Merge one or more chunked WriteBatchResponse payloads into a single summary."""
    if not responses:
        return WriteBatchResponse(
            success=True,
            turns_processed=0,
            chunks_created=0,
            message="Batch wrote 0 turns",
        )
    if len(responses) == 1:
        return responses[0]

    turns_processed = sum(r.turns_processed for r in responses)
    chunks_created = sum(r.chunks_created for r in responses)
    success = all(r.success for r in responses)

    merged_outcomes: dict[str, int] | None = None
    for resp in responses:
        if resp.eval_outcomes is not None:
            if merged_outcomes is None:
                merged_outcomes = {}
            for key, count in resp.eval_outcomes.items():
                merged_outcomes[key] = merged_outcomes.get(key, 0) + count

    merged_details: list[dict[str, Any]] | None = None
    for resp in responses:
        if resp.eval_details is not None:
            if merged_details is None:
                merged_details = []
            merged_details.extend(resp.eval_details)

    return WriteBatchResponse(
        success=success,
        turns_processed=turns_processed,
        chunks_created=chunks_created,
        message=(
            f"Batch wrote {turns_processed} turns across {len(responses)} chunks "
            f"({chunks_created} chunks created)"
        ),
        eval_outcomes=merged_outcomes,
        eval_details=merged_details,
    )


def optional_tenant_params(tenant_id: str | None) -> dict[str, Any]:
    return {"tenant_id": tenant_id} if tenant_id is not None else {}


def build_dashboard_memories_params(
    *,
    tenant_id: str | None = None,
    page: int = 1,
    per_page: int = 25,
    type: str | None = None,
    status: str | None = None,
    search: str | None = None,
    sort_by: str = "written_at",
    order: str = "desc",
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "page": page,
        "per_page": per_page,
        "sort_by": sort_by,
        "order": order,
    }
    if tenant_id:
        params["tenant_id"] = tenant_id
    if type:
        params["type"] = type
    if status:
        params["status"] = status
    if search:
        params["search"] = search
    return params


def build_dashboard_facts_params(
    *,
    tenant_id: str | None = None,
    category: str | None = None,
    current_only: bool = True,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "current_only": current_only,
        "limit": limit,
        "offset": offset,
    }
    if tenant_id is not None:
        params["tenant_id"] = tenant_id
    if category is not None:
        params["category"] = category
    return params


def build_bulk_action_payload(
    memory_ids: list[UUID], action: Literal["archive", "silence", "delete"]
) -> dict[str, Any]:
    return {"memory_ids": [str(m) for m in memory_ids], "action": action}


def build_timeline_params(
    *,
    tenant_id: str | None = None,
    days: int = 30,
    metric: str = "memories",
) -> dict[str, Any]:
    params: dict[str, Any] = {"days": days, "metric": metric}
    if tenant_id:
        params["tenant_id"] = tenant_id
    return params


def build_graph_overview_params(
    default_tenant_id: str,
    *,
    tenant_id: str | None = None,
    scope_id: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"tenant_id": tenant_id or default_tenant_id}
    if scope_id is not None:
        params["scope_id"] = scope_id
    return params


def build_explore_graph_params(
    default_tenant_id: str,
    *,
    tenant_id: str | None = None,
    entity: str,
    scope_id: str = "default",
    depth: int = 2,
) -> dict[str, Any]:
    return {
        "tenant_id": tenant_id or default_tenant_id,
        "entity": entity,
        "scope_id": scope_id,
        "depth": depth,
    }


def build_search_graph_params(
    query: str,
    *,
    tenant_id: str | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    params: dict[str, Any] = {"query": query, "limit": limit}
    if tenant_id is not None:
        params["tenant_id"] = tenant_id
    return params


def build_test_retrieval_payload(
    default_tenant_id: str,
    query: str,
    *,
    tenant_id: str | None = None,
    max_results: int = 10,
    context_filter: list[str] | None = None,
    memory_types: list[str] | None = None,
    response_format: Literal["packet", "list", "llm_context"] = "list",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tenant_id": tenant_id or default_tenant_id,
        "query": query,
        "max_results": max_results,
        "format": response_format,
    }
    if context_filter is not None:
        payload["context_filter"] = context_filter
    if memory_types is not None:
        payload["memory_types"] = memory_types
    return payload


def build_jobs_params(
    *,
    tenant_id: str | None = None,
    job_type: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if tenant_id is not None:
        params["tenant_id"] = tenant_id
    if job_type is not None:
        params["job_type"] = job_type
    return params


def build_explain_retrieval_payload(
    default_tenant_id: str,
    query: str,
    *,
    tenant_id: str | None = None,
    max_results: int = 10,
    context_filter: list[str] | None = None,
    memory_types: list[str] | None = None,
    format: Literal["packet", "list", "llm_context"] = "packet",
) -> dict[str, Any]:
    return _dump_request(
        DashboardRetrievalRequest,
        tenant_id=tenant_id or default_tenant_id,
        query=query,
        max_results=max_results,
        context_filter=context_filter,
        memory_types=memory_types,
        format=format,
    )


def build_write_simulation_payload(
    default_tenant_id: str,
    content: str,
    *,
    tenant_id: str | None = None,
    context_tags: list[str] | None = None,
    session_id: str | None = None,
    memory_type: str | None = None,
    namespace: str | None = None,
    metadata: dict[str, Any] | None = None,
    timestamp: datetime | None = None,
    compare_extractors: bool = False,
) -> dict[str, Any]:
    return _dump_request(
        DashboardWriteSimulationRequest,
        tenant_id=tenant_id or default_tenant_id,
        content=content,
        context_tags=context_tags,
        session_id=session_id,
        memory_type=memory_type,
        namespace=namespace,
        metadata=metadata or {},
        timestamp=timestamp,
        compare_extractors=compare_extractors,
    )


def build_forgetting_preview_payload(
    default_tenant_id: str,
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
    max_memories: int = 200,
) -> dict[str, Any]:
    return _dump_request(
        DashboardForgettingPreviewRequest,
        tenant_id=tenant_id or default_tenant_id,
        user_id=user_id,
        max_memories=max_memories,
    )


def build_admin_consolidate_windowed_payload(
    default_tenant_id: str,
    *,
    tenant_id: str | None = None,
    session_id: str | None = None,
    max_episodes: int = 500,
    use_llm: bool = True,
) -> dict[str, Any]:
    return _dump_request(
        DashboardWindowConsolidateRequest,
        tenant_id=tenant_id or default_tenant_id,
        session_id=session_id,
        max_episodes=max_episodes,
        use_llm=use_llm,
    )


def build_admin_simulate_payload(
    default_tenant_id: str,
    scenario: str,
    *,
    tenant_id: str | None = None,
    max_results: int = 12,
    context_filter: list[str] | None = None,
) -> dict[str, Any]:
    return _dump_request(
        DashboardSimulateRequest,
        tenant_id=tenant_id or default_tenant_id,
        scenario=scenario,
        max_results=max_results,
        context_filter=context_filter,
    )


def build_admin_feedback_payload(
    default_tenant_id: str,
    outcome_reward: float,
    *,
    tenant_id: str | None = None,
    expected_reward: float = 0.5,
    query: str = "",
    memory_ids: list[str] | None = None,
    correction_text: str | None = None,
    preferred_steps: list[str] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    return _dump_request(
        DashboardFeedbackRequest,
        tenant_id=tenant_id or default_tenant_id,
        outcome_reward=outcome_reward,
        expected_reward=expected_reward,
        query=query,
        memory_ids=memory_ids or [],
        correction_text=correction_text,
        preferred_steps=preferred_steps,
        session_id=session_id,
    )


def validate_iter_memory_types(memory_types: list[Any] | None) -> None:
    if memory_types and len(memory_types) > 1:
        raise ValidationError(
            "iter_memories() supports at most one memory type; "
            f"got {len(memory_types)}. Pass a single type or None."
        )


def build_iter_memories_params(
    *,
    page: int,
    batch_size: int,
    status: str | None,
    memory_types: list[Any] | None,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"page": page, "per_page": batch_size}
    if tenant_id:
        params["tenant_id"] = tenant_id
    if status is not None:
        params["status"] = status
    if memory_types:
        params["type"] = memory_types[0].value
    return params


def build_dmn_run_body(
    *,
    namespace: str | None = None,
    force: bool = False,
    use_llm: bool | None = None,
    run_rem_chain: bool = True,
    max_pairs: int | None = None,
    effector: DMNEffectorKind | None = None,
) -> dict[str, Any]:
    return _dump_request(
        DMNRunRequest,
        namespace=namespace,
        force=force,
        use_llm=use_llm,
        run_rem_chain=run_rem_chain,
        max_pairs=max_pairs,
        effector=effector,
    )


def build_dmn_outreach_params(
    *,
    namespace: str | None = None,
    status: str = "pending",
    limit: int = 20,
) -> dict[str, Any]:
    params: dict[str, Any] = {"status": status, "limit": limit}
    if namespace is not None:
        params["namespace"] = namespace
    return params


def build_dmn_ack_body(
    *,
    action: str = "ack",
    snooze_seconds: int | None = None,
    feedback_note: str | None = None,
) -> dict[str, Any]:
    return _dump_request(
        DMNOutreachAckRequest,
        action=action,
        snooze_seconds=snooze_seconds,
        feedback_note=feedback_note,
    )


def build_dmn_outreach_stream_params(
    *,
    namespace: str | None = None,
    include_pending: bool = True,
    max_events: int | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"include_pending": include_pending}
    if namespace is not None:
        params["namespace"] = namespace
    if max_events is not None:
        params["max_events"] = max_events
    return params


def parse_dmn_outreach_sse_line(
    line: str, event_type: str
) -> tuple[str, DMNOutreachItem | None, bool]:
    """Parse one SSE line from ``GET /memory/dmn/outreach/stream``.

    Returns ``(next_event_type, parsed_item_or_none, should_stop)``.
    """
    if not line or line.startswith(":"):
        return event_type, None, False
    if line.startswith("event:"):
        return line[6:].strip(), None, False
    if line.startswith("data:"):
        raw_data = line[5:].strip()
        if not raw_data:
            return event_type, None, False
        if event_type == "error":
            try:
                err_payload = json.loads(raw_data)
                detail = (
                    err_payload.get("detail", "Stream error")
                    if isinstance(err_payload, dict)
                    else str(err_payload)
                )
            except json.JSONDecodeError:
                detail = raw_data
            raise ServerError(detail, status_code=500)
        if event_type == "done":
            return event_type, None, True
        return "message", DMNOutreachItem.model_validate_json(raw_data), False
    return event_type, None, False
