"""Unit tests for EmbeddedCognitiveMemoryLayer.read() format / response_format parity."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

try:
    from cml.storage.sqlite_store import SQLiteMemoryStore  # noqa: F401
except ImportError:
    pytest.skip(
        'Embedded engine not available. From repo root: pip install -e ".[embedded]".',
        allow_module_level=True,
    )

from cml import EmbeddedCognitiveMemoryLayer, EmbeddedConfig


def _sample_packet() -> SimpleNamespace:
    record = SimpleNamespace(
        id=uuid4(),
        text="User prefers green tea in the morning.",
        type=SimpleNamespace(value="preference"),
        confidence=0.95,
        timestamp=datetime(2026, 1, 15, 9, 0, tzinfo=UTC),
        metadata={"source": "unit-test"},
    )
    retrieved = SimpleNamespace(record=record, relevance_score=0.9)
    return SimpleNamespace(
        all_memories=[retrieved],
        facts=[],
        preferences=[retrieved],
        recent_episodes=[],
        procedures=[],
        constraints=[],
        retrieval_meta=None,
        sufficiency=None,
        open_questions=[],
        warnings=[],
    )


@pytest.mark.asyncio
async def test_embedded_read_accepts_response_format_and_format() -> None:
    """Embedded read() supports both response_format and legacy format arguments."""
    client = EmbeddedCognitiveMemoryLayer(config=EmbeddedConfig(tenant_id="test-format"))
    client._orchestrator = MagicMock()
    client._orchestrator.read = AsyncMock(side_effect=lambda **_: _sample_packet())
    client._initialized = True

    res_response_format = await client.read("tea", response_format="llm_context")
    assert res_response_format.llm_context is not None
    assert "green tea" in res_response_format.llm_context
    assert res_response_format.context == res_response_format.llm_context

    res_legacy_format = await client.read("tea", format="llm_context")
    assert res_legacy_format.llm_context is not None
    assert "green tea" in res_legacy_format.llm_context

    res_packet = await client.read("tea", response_format="packet")
    assert res_packet.llm_context is None
    assert len(res_packet.preferences) == 1

    res_list = await client.read("tea", response_format="list")
    assert res_list.llm_context is None
    assert res_list.preferences == []
    assert len(res_list.memories) == 1


@pytest.mark.asyncio
async def test_embedded_read_in_memory_roundtrip_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory EmbeddedCognitiveMemoryLayer.read() works with both format and response_format."""
    monkeypatch.setenv("EMBEDDING_INTERNAL__PROVIDER", "mock")
    monkeypatch.setenv("FEATURES__USE_LLM_ENABLED", "false")

    async with EmbeddedCognitiveMemoryLayer(db_path=":memory:") as memory:
        await memory.write("User prefers green tea and runs marathons.", session_id="fmt-test")

        res_rf = await memory.read("tea", response_format="llm_context", fast_mode=True)
        res_fmt = await memory.read("tea", format="llm_context", fast_mode=True)

        assert res_rf.total_count >= 1
        assert res_rf.llm_context is not None
        assert res_fmt.llm_context is not None
