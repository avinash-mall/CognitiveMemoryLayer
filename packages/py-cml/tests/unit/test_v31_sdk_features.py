"""Unit tests for py-cml v3.1.0 SDK features, contracts, and cognitive helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

import cml
from cml import (
    AsyncCognitiveMemoryLayer,
    CognitiveMemoryLayer,
    EmbeddedCognitiveMemoryLayer,
    EmbeddedConfig,
    FeedbackResponse,
    MemorySource,
    MemoryStatus,
    MemoryType,
    OperationType,
    ReadResponse,
    SimulateResponse,
    TurnResponse,
    ValidationError,
    WindowConsolidateResponse,
    WriteBatchResponse,
    WriteBatchTurn,
    WriteResponse,
)
from cml.config import CMLConfig
from cml.models import MemoryItem, WriteBatchRequest


def test_version_and_top_level_exports() -> None:
    """Verify current package version and all top-level cml exports."""
    assert cml.__version__ == "3.2.0"
    assert MemoryType.STATE_TRANSITION == "state_transition"
    assert MemoryType.GOTCHA == "gotcha"
    assert MemoryStatus.ACTIVE == "active"
    assert MemorySource.USER_EXPLICIT == "user_explicit"
    assert OperationType.ADD == "add"
    assert ReadResponse is not None
    assert WriteResponse is not None
    assert WriteBatchTurn is not None
    assert WriteBatchResponse is not None
    assert TurnResponse is not None
    assert WindowConsolidateResponse is not None
    assert FeedbackResponse is not None
    assert SimulateResponse is not None


def test_write_batch_contracts_are_single_source_of_truth() -> None:
    """Server schemas and SDK contracts must reference the exact same WriteBatch models."""
    import importlib.util
    from pathlib import Path

    import cml_contracts

    assert cml_contracts.WriteBatchTurn is WriteBatchTurn
    assert cml_contracts.WriteBatchRequest is WriteBatchRequest
    assert cml_contracts.WriteBatchResponse is WriteBatchResponse

    schemas_path = Path(__file__).resolve().parents[4] / "src" / "api" / "schemas.py"
    if schemas_path.is_file():
        spec = importlib.util.spec_from_file_location("_server_schemas_check", schemas_path)
        assert spec is not None and spec.loader is not None
        server_schemas = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server_schemas)
        assert server_schemas.WriteBatchTurn is WriteBatchTurn
        assert server_schemas.WriteBatchRequest is WriteBatchRequest
        assert server_schemas.WriteBatchResponse is WriteBatchResponse


def test_sync_write_batch_auto_chunks_over_500_and_merges_eval_mode(
    cml_config: CMLConfig,
) -> None:
    """Sync write_batch splits >500 turns into <=500 HTTP calls and merges responses."""
    client = CognitiveMemoryLayer(config=cml_config)
    responses = [
        {
            "success": True,
            "turns_processed": 500,
            "chunks_created": 500,
            "message": "Batch wrote 500 turns (100ms)",
            "eval_outcomes": {"stored": 490, "skipped": 10},
            "eval_details": [{"turn_id": "t-0", "eval_outcome": "stored"}],
        },
        {
            "success": True,
            "turns_processed": 5,
            "chunks_created": 5,
            "message": "Batch wrote 5 turns (5ms)",
            "eval_outcomes": {"stored": 4, "skipped": 1},
            "eval_details": [{"turn_id": "t-500", "eval_outcome": "skipped"}],
        },
    ]
    client._transport.request = MagicMock(side_effect=responses)  # type: ignore[method-assign]

    ts = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    turns: list[WriteBatchTurn | dict] = [
        WriteBatchTurn(content=f"Turn {i}", turn_id=f"t-{i}", timestamp=ts)
        if i % 2 == 0
        else {"content": f"Turn {i}", "turn_id": f"t-{i}", "session_id": "custom-sess"}
        for i in range(505)
    ]

    res = client.write_batch(
        turns,
        session_id="default-sess",
        namespace="default-ns",
        eval_mode=True,
    )
    assert isinstance(res, WriteBatchResponse)
    assert res.success is True
    assert res.turns_processed == 505
    assert res.chunks_created == 505
    assert res.eval_outcomes == {"stored": 494, "skipped": 11}
    assert res.eval_details == [
        {"turn_id": "t-0", "eval_outcome": "stored"},
        {"turn_id": "t-500", "eval_outcome": "skipped"},
    ]

    assert client._transport.request.call_count == 2
    first_call = client._transport.request.call_args_list[0]
    second_call = client._transport.request.call_args_list[1]
    assert first_call[0] == ("POST", "/memory/write_batch")
    assert second_call[0] == ("POST", "/memory/write_batch")
    assert first_call[1]["extra_headers"] == {"X-Eval-Mode": "true"}
    assert second_call[1]["extra_headers"] == {"X-Eval-Mode": "true"}
    assert len(first_call[1]["json"]["turns"]) == 500
    assert len(second_call[1]["json"]["turns"]) == 5
    # Turn 0 had no session_id -> receives default; Turn 1 had custom-sess -> preserved
    assert first_call[1]["json"]["turns"][0]["session_id"] == "default-sess"
    assert first_call[1]["json"]["turns"][0]["namespace"] == "default-ns"
    assert first_call[1]["json"]["turns"][1]["session_id"] == "custom-sess"
    assert first_call[1]["json"]["turns"][1]["namespace"] == "default-ns"


def test_sync_write_batch_empty_and_invalid_raises_validation_error(
    cml_config: CMLConfig,
) -> None:
    """Empty or malformed turns raise cml.exceptions.ValidationError before transport."""
    client = CognitiveMemoryLayer(config=cml_config)
    client._transport.request = MagicMock()  # type: ignore[method-assign]

    with pytest.raises(ValidationError):
        client.write_batch([])
    with pytest.raises(ValidationError):
        client.write_batch([{"content": ""}])
    client._transport.request.assert_not_called()


@pytest.mark.asyncio
async def test_async_write_batch_auto_chunks_and_eval_mode(cml_config: CMLConfig) -> None:
    """Async write_batch splits >500 turns, sends X-Eval-Mode, and merges responses."""
    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport.request = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {
                "success": True,
                "turns_processed": 500,
                "chunks_created": 500,
                "message": "chunk 1",
                "eval_outcomes": {"stored": 500, "skipped": 0},
                "eval_details": [{"turn_id": "0", "eval_outcome": "stored"}],
            },
            {
                "success": False,
                "turns_processed": 2,
                "chunks_created": 1,
                "message": "chunk 2",
                "eval_outcomes": {"stored": 1, "skipped": 1},
                "eval_details": [{"turn_id": "500", "eval_outcome": "skipped"}],
            },
        ]
    )

    turns = [{"content": f"msg {i}", "turn_id": str(i)} for i in range(502)]
    res = await client.write_batch(turns, session_id="s-async", namespace="ns-a", eval_mode=True)

    assert res.success is False
    assert res.turns_processed == 502
    assert res.chunks_created == 501
    assert res.eval_outcomes == {"stored": 501, "skipped": 1}
    assert len(res.eval_details or []) == 2
    assert client._transport.request.call_count == 2
    assert client._transport.request.call_args_list[0][1]["extra_headers"] == {
        "X-Eval-Mode": "true"
    }

    with pytest.raises(ValidationError):
        await client.write_batch([])


def test_sync_namespaced_and_session_scope_wrappers(cml_config: CMLConfig) -> None:
    """NamespacedClient and SessionScope forward namespace/session_id in write_batch, get_context, search."""
    client = CognitiveMemoryLayer(config=cml_config)
    client._transport.request = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            {"success": True, "turns_processed": 1, "chunks_created": 1, "message": "ok"},
            {"success": True, "turns_processed": 1, "chunks_created": 1, "message": "ok"},
            {
                "query": "q1",
                "memories": [],
                "llm_context": "ctx1",
                "total_count": 0,
                "elapsed_ms": 1.0,
            },
            {"query": "q2", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {
                "query": "q3",
                "memories": [],
                "llm_context": "ctx3",
                "total_count": 0,
                "elapsed_ms": 1.0,
            },
            {"query": "q4", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
        ]
    )

    ns = client.with_namespace("ns-team")
    ns.write_batch([{"content": "hello ns"}], eval_mode=True)
    call0 = client._transport.request.call_args_list[0]
    assert call0[1]["json"]["turns"][0]["namespace"] == "ns-team"
    assert call0[1]["extra_headers"] == {"X-Eval-Mode": "true"}

    from cml.client import SessionScope

    scope = SessionScope(client, "sess-42")
    scope.write_batch([{"content": "hello sess"}])
    call1 = client._transport.request.call_args_list[1]
    assert call1[1]["json"]["turns"][0]["session_id"] == "sess-42"

    # Namespace forwarding on direct client get_context & search
    assert client.get_context("q1", namespace="ns-direct") == "ctx1"
    assert client._transport.request.call_args_list[2][1]["json"]["namespace"] == "ns-direct"

    client.search("q2", namespace="ns-search")
    assert client._transport.request.call_args_list[3][1]["json"]["namespace"] == "ns-search"

    # Namespace forwarding on NamespacedClient get_context & search (including namespace=None)
    assert ns.get_context("q3", namespace=None) == "ctx3"
    assert client._transport.request.call_args_list[4][1]["json"]["namespace"] == "ns-team"

    ns.search("q4", namespace=None)
    assert client._transport.request.call_args_list[5][1]["json"]["namespace"] == "ns-team"


@pytest.mark.asyncio
async def test_async_namespaced_and_session_scope_wrappers(cml_config: CMLConfig) -> None:
    """AsyncNamespacedClient and AsyncSessionScope forward namespace/session_id."""
    from cml.async_client import AsyncSessionScope

    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport.request = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {"success": True, "turns_processed": 1, "chunks_created": 1, "message": "ok"},
            {"success": True, "turns_processed": 1, "chunks_created": 1, "message": "ok"},
            {
                "query": "q1",
                "memories": [],
                "llm_context": "ctx1",
                "total_count": 0,
                "elapsed_ms": 1.0,
            },
            {"query": "q2", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {
                "query": "q3",
                "memories": [],
                "llm_context": "ctx3",
                "total_count": 0,
                "elapsed_ms": 1.0,
            },
            {"query": "q4", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
        ]
    )

    ns = client.with_namespace("ns-async")
    await ns.write_batch([{"content": "hello async ns"}], eval_mode=True)
    call0 = client._transport.request.call_args_list[0]
    assert call0[1]["json"]["turns"][0]["namespace"] == "ns-async"
    assert call0[1]["extra_headers"] == {"X-Eval-Mode": "true"}

    scope = AsyncSessionScope(client, "sess-async-99")
    await scope.write_batch([{"content": "hello async sess"}])
    call1 = client._transport.request.call_args_list[1]
    assert call1[1]["json"]["turns"][0]["session_id"] == "sess-async-99"

    assert await client.get_context("q1", namespace="ns-direct") == "ctx1"
    assert client._transport.request.call_args_list[2][1]["json"]["namespace"] == "ns-direct"

    await client.search("q2", namespace="ns-search")
    assert client._transport.request.call_args_list[3][1]["json"]["namespace"] == "ns-search"

    assert await ns.get_context("q3", namespace=None) == "ctx3"
    assert client._transport.request.call_args_list[4][1]["json"]["namespace"] == "ns-async"

    await ns.search("q4", namespace=None)
    assert client._transport.request.call_args_list[5][1]["json"]["namespace"] == "ns-async"


@pytest.mark.asyncio
async def test_embedded_write_batch_and_namespace_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EmbeddedCognitiveMemoryLayer.write_batch preserves datetime and supports eval_mode & namespace."""
    monkeypatch.setenv("EMBEDDING_INTERNAL__PROVIDER", "mock")
    monkeypatch.setenv("FEATURES__USE_LLM_ENABLED", "false")

    cfg = EmbeddedConfig(tenant_id="sdk-v31-embedded")
    cfg.database.database_url = "sqlite+aiosqlite:///:memory:"
    cfg.embedding.provider = "mock"

    async with EmbeddedCognitiveMemoryLayer(config=cfg) as memory:
        with pytest.raises(ValidationError):
            await memory.write_batch([])

        ts = datetime(2026, 2, 10, 15, 30, tzinfo=UTC)
        res = await memory.write_batch(
            [
                WriteBatchTurn(
                    content="User must never deploy on Fridays after 3 PM.",
                    turn_id="turn-1",
                    timestamp=ts,
                ),
                {
                    "content": "User switched primary database to PostgreSQL 16.",
                    "turn_id": "turn-2",
                    "timestamp": ts,
                },
            ],
            session_id="emb-sess",
            namespace="emb-ns",
            eval_mode=True,
        )
        assert isinstance(res, WriteBatchResponse)
        assert res.success is True
        assert res.turns_processed == 2
        assert res.eval_outcomes is not None
        assert res.eval_details is not None
        assert len(res.eval_details) == 2

        search_res = await memory.search("PostgreSQL", namespace="emb-ns")
        assert isinstance(search_res, ReadResponse)
        ctx = await memory.get_context("Friday deploy", namespace="emb-ns")
        assert isinstance(ctx, str)


def test_read_response_v31_cognitive_and_executive_helpers() -> None:
    """Test working_memory, state_transitions, gotchas, and format_invariant_constraints."""
    ts = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    c1 = MemoryItem(
        id=UUID("00000000-0000-0000-0000-000000000001"),
        text="Never call drop_table in production.",
        type="constraint",
        confidence=0.95,
        relevance=0.9,
        timestamp=ts,
        metadata={"constraint_type": "policy"},
    )
    c2 = MemoryItem(
        id=UUID("00000000-0000-0000-0000-000000000002"),
        text="Maintain budget under $500/month.",
        type="constraint",
        confidence=0.9,
        relevance=0.85,
        timestamp=ts,
        metadata={"category": "goal"},
    )
    c3 = MemoryItem(
        id=UUID("00000000-0000-0000-0000-000000000003"),
        text="Always verify checksums.",
        type="constraint",
        confidence=0.88,
        relevance=0.8,
        timestamp=ts,
        metadata={},
    )
    st = MemoryItem(
        id=UUID("00000000-0000-0000-0000-000000000004"),
        text="Click Save -> Status transitions from Draft to Published.",
        type="state_transition",
        confidence=0.92,
        relevance=0.88,
        timestamp=ts,
        metadata={},
    )
    gotcha = MemoryItem(
        id=UUID("00000000-0000-0000-0000-000000000005"),
        text="Modal close button is hidden until scrolling down.",
        type="gotcha",
        confidence=0.91,
        relevance=0.87,
        timestamp=ts,
        metadata={},
    )
    # Duplicate ID between constraints and gotchas should be deduplicated
    gotcha_dup = MemoryItem(
        id=UUID("00000000-0000-0000-0000-000000000001"),
        text="Duplicate constraint/gotcha id.",
        type="gotcha",
        confidence=0.95,
        relevance=0.9,
        timestamp=ts,
        metadata={},
    )

    wm_payload = {"scratch": ["step 1"], "active_goal": "deploy"}
    resp = ReadResponse(
        query="deploy",
        memories=[st, gotcha, gotcha_dup],
        constraints=[c1, c2, c3],
        retrieval_meta={"working_memory": wm_payload},
        total_count=3,
        elapsed_ms=12.0,
    )

    assert resp.working_memory == wm_payload
    assert resp.state_transitions == [st]
    assert resp.gotchas == [gotcha, gotcha_dup]

    formatted = resp.format_invariant_constraints()
    assert formatted.splitlines() == [
        "## Hard Invariant User Constraints (Must Obey)",
        "- [Policy] Never call drop_table in production.",
        "- [Goal] Maintain budget under $500/month.",
        "- [Constraint] Always verify checksums.",
        "- [Gotcha] Modal close button is hidden until scrolling down.",
    ]

    empty_resp = ReadResponse(query="empty", memories=[], total_count=0, elapsed_ms=1.0)
    assert empty_resp.working_memory is None
    assert empty_resp.state_transitions == []
    assert empty_resp.gotchas == []
    assert empty_resp.format_invariant_constraints() == ""


def test_build_read_body_fast_mode_omitted_by_default_and_included_when_true() -> None:
    """build_read_body omits fast_mode unless fast_mode=True."""
    from cml._endpoints import build_read_body

    default_body = build_read_body(query="hi")
    assert "fast_mode" not in default_body

    fast_body = build_read_body(query="hi", fast_mode=True)
    assert fast_body["fast_mode"] is True


def test_sync_read_fast_mode_forwarding(cml_config: CMLConfig) -> None:
    """CognitiveMemoryLayer.read forwards fast_mode=True and omits it by default."""
    client = CognitiveMemoryLayer(config=cml_config)
    client._transport.request = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            {"query": "hi", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {"query": "hi", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
        ]
    )

    client.read("hi")
    client.read("hi", fast_mode=True)

    call0 = client._transport.request.call_args_list[0]
    call1 = client._transport.request.call_args_list[1]
    assert call0[0] == ("POST", "/memory/read")
    assert "fast_mode" not in call0[1]["json"]
    assert call1[0] == ("POST", "/memory/read")
    assert call1[1]["json"]["fast_mode"] is True


@pytest.mark.asyncio
async def test_async_read_fast_mode_forwarding(cml_config: CMLConfig) -> None:
    """AsyncCognitiveMemoryLayer.read forwards fast_mode=True and omits it by default."""
    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport.request = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {"query": "hi", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {"query": "hi", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
        ]
    )

    await client.read("hi")
    await client.read("hi", fast_mode=True)

    call0 = client._transport.request.call_args_list[0]
    call1 = client._transport.request.call_args_list[1]
    assert call0[0] == ("POST", "/memory/read")
    assert "fast_mode" not in call0[1]["json"]
    assert call1[0] == ("POST", "/memory/read")
    assert call1[1]["json"]["fast_mode"] is True
