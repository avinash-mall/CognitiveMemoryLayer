"""Unit tests for read-write executive working memory, Redis backing, and query conditioning."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from src.core.enums import MemorySource, MemoryType
from src.core.schemas import MemoryRecord, Provenance
from src.memory.working.chunker import SemchunkChunker
from src.memory.working.manager import WorkingMemoryManager
from src.memory.working.models import ChunkType, SemanticChunk, WorkingMemoryState


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}

    async def setex(self, key: str, _ttl: int, value: str) -> None:
        self.kv[key] = value

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def sadd(self, key: str, member: str) -> None:
        self.sets.setdefault(key, set()).add(member)

    async def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    async def srem(self, key: str, member: str) -> None:
        if key in self.sets:
            self.sets[key].discard(member)

    async def expire(self, _key: str, _ttl: int) -> None:
        return None

    async def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                removed += 1
            if k in self.sets:
                del self.sets[k]
                removed += 1
        return removed


class TestSemchunkChunker:
    """Semchunk-based chunker."""

    def test_chunk_returns_semantic_chunks(self):
        chunker = SemchunkChunker(
            tokenizer_id="google/flan-t5-base",
            chunk_size=500,
            overlap_percent=0.15,
        )
        chunks = chunker.chunk("I prefer dark mode", role="user")
        assert len(chunks) >= 1
        for c in chunks:
            assert c.chunk_type == ChunkType.STATEMENT
            assert c.salience == 0.5
            assert c.text

    def test_chunk_preserves_text_content(self):
        chunker = SemchunkChunker(
            tokenizer_id="google/flan-t5-base",
            chunk_size=500,
            overlap_percent=0.15,
        )
        chunks = chunker.chunk("My name is Alice.")
        assert len(chunks) >= 1
        texts = " ".join(c.text for c in chunks)
        assert "Alice" in texts

    def test_chunk_handles_questions(self):
        chunker = SemchunkChunker(
            tokenizer_id="google/flan-t5-base",
            chunk_size=500,
            overlap_percent=0.15,
        )
        chunks = chunker.chunk("What time is it?")
        assert len(chunks) >= 1


class TestWorkingMemoryState:
    """WorkingMemoryState capacity, salience, serialization, and executive signals."""

    def test_add_chunk_evicts_low_salience(self):
        state = WorkingMemoryState("t1", "u1", max_chunks=2)
        state.add_chunk(
            SemanticChunk(id="1", text="a", chunk_type=ChunkType.STATEMENT, salience=0.9)
        )
        state.add_chunk(
            SemanticChunk(id="2", text="b", chunk_type=ChunkType.STATEMENT, salience=0.3)
        )
        state.add_chunk(
            SemanticChunk(id="3", text="c", chunk_type=ChunkType.STATEMENT, salience=0.8)
        )
        assert len(state.chunks) == 2
        ids = [c.id for c in state.chunks]
        assert "2" not in ids
        assert "1" in ids
        assert "3" in ids

    def test_roundtrip_serialization_preserves_executive_fields(self):
        state = WorkingMemoryState("t1", "s1", max_chunks=5)
        state.add_chunk(
            SemanticChunk(
                id="c1",
                text="My goal is to migrate the ServiceNow catalog before Friday.",
                source_role="user",
                salience=0.8,
            )
        )
        state.update_executive_signals(
            "Error: cannot modify read-only Urgent checkbox",
            role="tool",
        )
        restored = WorkingMemoryState.from_dict(state.to_dict())
        assert restored.tenant_id == "t1"
        assert len(restored.chunks) == 1
        assert len(restored.active_goals) == 1
        assert len(restored.recent_errors) == 1
        assert "ServiceNow" in restored.active_entities


class TestWorkingMemoryManagerReadWrite:
    """Read-write executive working memory with Redis persistence and pre-gate safety."""

    @pytest.mark.asyncio
    async def test_pre_gate_chunking_never_stores_unapproved_text(self):
        wm = WorkingMemoryManager()
        await wm.process_input("t1", "s1", "Melanie moved to Seattle.")
        # Candidate secret turn is chunked for encoding, NOT stored until WriteGate approves
        candidate_chunks = await wm.chunk_for_encoding(
            "t1", "s1", "She keeps api_key=sk-secret1234567890abcd there."
        )
        assert len(candidate_chunks) >= 1
        assert (
            "Melanie" in candidate_chunks[0].entities or "Seattle" in candidate_chunks[0].entities
        )
        hits = wm.search_active_chunks("t1", "sk-secret1234567890abcd", scope_id="s1")
        assert hits == []

    @pytest.mark.asyncio
    async def test_redis_roundtrip_and_query_conditioning(self):
        redis = _FakeRedis()
        wm_writer = WorkingMemoryManager(redis_client=redis)
        rec = MemoryRecord(
            id=uuid4(),
            tenant_id="t1",
            context_tags=["goal"],
            source_session_id="s1",
            type=MemoryType.EPISODIC_EVENT,
            text="Caroline is saving up for her adoption agency application in Seattle.",
            confidence=0.9,
            importance=0.85,
            timestamp=datetime.now(UTC),
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            metadata={"source_role": "user", "subtask": "Next step: gather financial references"},
        )
        await wm_writer.record_stored_records(
            "t1",
            "s1",
            [rec],
            role="user",
            metadata={"tool_error": "Validation error: missing notarized reference form"},
            context_tags=["goal"],
        )

        # Fresh worker with empty L1 cache hydrates state from Redis on read!
        wm_reader = WorkingMemoryManager(redis_client=redis)
        conditioned_q, recent_ctx, exec_slice = await wm_reader.condition_query(
            "t1", "What step does she need next there?", scope_id="s1"
        )
        assert "Caroline" in conditioned_q or "Seattle" in conditioned_q
        assert recent_ctx is not None
        assert "Active goals:" in recent_ctx
        assert "Recent errors:" in recent_ctx
        assert len(exec_slice["active_goals"]) == 1
        assert len(exec_slice["active_subtasks"]) == 1
        assert len(exec_slice["recent_errors"]) == 1

        # GDPR tenant erasure clears both L1 and Redis
        await wm_reader.clear_tenant("t1")
        wm_after = WorkingMemoryManager(redis_client=redis)
        after_slice = await wm_after.get_executive_slice("t1", scope_id="s1")
        assert after_slice["recent_turns"] == []
        assert after_slice["active_goals"] == []
