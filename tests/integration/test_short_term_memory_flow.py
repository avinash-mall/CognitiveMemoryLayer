"""Integration tests for executive working-memory ingest, write-gate handoff, and conditioning."""

from __future__ import annotations

import pytest

from src.memory.hippocampal.write_gate import WriteGate
from src.memory.working.manager import WorkingMemoryManager


@pytest.mark.asyncio
async def test_working_memory_chunk_for_encoding_and_write_gate_handoff():
    """Feed chunk_for_encoding output to WriteGate; assert chunk fields preserved."""
    wm = WorkingMemoryManager()
    encodable = await wm.chunk_for_encoding(
        "tenant-a",
        "user-a",
        "I prefer tea. My name is Carol.",
        turn_id="turn-1",
        role="user",
    )
    assert encodable, "Chunker should produce at least one encodable chunk"
    gate = WriteGate()
    for chunk in encodable:
        result = gate.evaluate(chunk)
        assert chunk.text
        assert chunk.chunk_type is not None
        assert 0 <= chunk.salience <= 1.0
        assert result.decision.value in ("store", "skip", "redact_and_store")
        if result.decision.value != "skip":
            assert result.memory_types


@pytest.mark.asyncio
async def test_working_memory_executive_slice_and_clear_flow():
    """Ingest verified turns -> inspect executive slice & query conditioning -> clear."""
    wm = WorkingMemoryManager(max_chunks_per_user=10)
    chunks_1 = await wm.process_input(
        "tenant-a",
        "user-a",
        "My goal is to complete the Q4 migration with Alex in Berlin.",
        turn_id="turn-1",
        role="user",
    )
    assert len(chunks_1) >= 1

    chunks_2 = await wm.process_input(
        "tenant-a",
        "user-a",
        "Error: failed to connect to staging endpoint.",
        turn_id="turn-2",
        role="tool",
    )
    assert len(chunks_2) >= 1

    exec_slice = await wm.get_executive_slice("tenant-a", scope_id="user-a")
    assert len(exec_slice["active_goals"]) == 1
    assert len(exec_slice["recent_errors"]) == 1
    assert len(exec_slice["recent_turns"]) >= 2

    cond_q, recent_ctx, _ = await wm.condition_query(
        "tenant-a", "What happened when he tested there?", scope_id="user-a"
    )
    assert "Alex" in cond_q or "Berlin" in cond_q
    assert recent_ctx is not None

    await wm.clear_scope("tenant-a", "user-a")
    after = await wm.get_executive_slice("tenant-a", scope_id="user-a")
    assert after["recent_turns"] == []
    assert after["active_goals"] == []
