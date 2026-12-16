"""Unit tests for MemoryRetriever (embedding reuse, etc.)."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryPacket, MemoryRecord, Provenance, RetrievedMemory
from src.retrieval.planner import RetrievalPlan, RetrievalSource, RetrievalStep
from src.retrieval.query_types import QueryAnalysis, QueryIntent
from src.utils.embeddings import EmbeddingResult


@pytest.mark.asyncio
async def test_retrieve_embeds_query_once(mock_embeddings):
    """MemoryRetriever.retrieve() calls embeddings.embed exactly once per query,
    passing the embedding to HybridRetriever to avoid duplicate embedding calls.
    """
    from src.retrieval.memory_retriever import MemoryRetriever

    # Ensure mock returns proper EmbeddingResult
    mock_embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=10,
        )
    )

    hippocampal = MagicMock()
    hippocampal.embeddings = mock_embeddings
    hippocampal.search = AsyncMock(return_value=[])

    neocortical = MagicMock()
    neocortical.facts = MagicMock()
    neocortical.facts.get_facts_by_category = AsyncMock(return_value=[])
    neocortical.get_fact = AsyncMock(return_value=None)
    neocortical.text_search = AsyncMock(return_value=[])

    retriever = MemoryRetriever(
        hippocampal=hippocampal,
        neocortical=neocortical,
        llm_client=None,
    )

    # Decision-style query triggers both VECTOR and CONSTRAINTS steps
    await retriever.retrieve("tenant-1", "Should I order the lobster?")

    # Embeddings.embed must be called exactly once
    assert mock_embeddings.embed.await_count == 1
    mock_embeddings.embed.assert_called_once_with("Should I order the lobster?")


@pytest.mark.asyncio
async def test_retrieve_propagates_retrieval_meta(mock_embeddings):
    """MemoryRetriever copies retriever diagnostics into MemoryPacket.retrieval_meta."""
    from src.retrieval.memory_retriever import MemoryRetriever

    mock_embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=10,
        )
    )
    hippocampal = MagicMock()
    hippocampal.embeddings = mock_embeddings
    neocortical = MagicMock()

    retriever = MemoryRetriever(hippocampal=hippocampal, neocortical=neocortical, llm_client=None)

    analysis = QueryAnalysis(
        original_query="q",
        intent=QueryIntent.GENERAL_QUESTION,
        confidence=0.8,
    )
    plan = RetrievalPlan(
        query="q",
        analysis=analysis,
        steps=[RetrievalStep(source=RetrievalSource.VECTOR, query="q")],
    )
    retriever.classifier = MagicMock()
    retriever.classifier.classify = AsyncMock(return_value=analysis)
    retriever.planner = MagicMock()
    retriever.planner.plan = MagicMock(return_value=plan)

    async def _mock_retrieve(*_args, **_kwargs):
        plan.analysis.metadata["retrieval_meta"] = {
            "sources_completed": ["vector"],
            "sources_timed_out": [],
            "total_elapsed_ms": 12.3,
        }
        return []

    retriever.retriever = MagicMock()
    retriever.retriever.hippocampal = MagicMock()
    retriever.retriever.hippocampal.embeddings = MagicMock()
    retriever.retriever.hippocampal.embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=10,
        )
    )
    retriever.retriever.retrieve = AsyncMock(side_effect=_mock_retrieve)
    retriever.reranker = MagicMock()
    retriever.reranker.rerank = AsyncMock(return_value=[])
    retriever.packet_builder = MagicMock()
    retriever.packet_builder.build = MagicMock(return_value=MemoryPacket(query="q"))

    packet = await retriever.retrieve("tenant-1", "q")
    assert packet.retrieval_meta is not None
    assert packet.retrieval_meta["sources_completed"] == ["vector"]
    assert packet.retrieval_meta["sources_timed_out"] == []
    assert packet.retrieval_meta["total_elapsed_ms"] == 12.3
    assert isinstance(packet.retrieval_meta["pathway_diagnostics"], dict)
    assert packet.retrieval_meta["pathway_diagnostics"]["vector"] == "MISS:NO_HITS"
    assert packet.retrieval_meta["quarantine"] == {
        "excluded_count": 0,
        "include_pending": False,
    }
    assert packet.retrieval_meta["exclusion_summary"] == {
        "candidates_considered": 0,
        "quarantined": 0,
        "injected": 0,
        "dropped_by_budget_or_rank": 0,
    }


@pytest.mark.asyncio
async def test_retrieve_session_scope_prunes_sources_and_applies_filter(mock_embeddings):
    """Session-scoped retrieval keeps VECTOR/CONSTRAINTS only and adds source_session_id filter."""
    from src.retrieval.memory_retriever import MemoryRetriever

    mock_embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=10,
        )
    )
    hippocampal = MagicMock()
    hippocampal.embeddings = mock_embeddings
    neocortical = MagicMock()
    retriever = MemoryRetriever(hippocampal=hippocampal, neocortical=neocortical, llm_client=None)

    analysis = QueryAnalysis(
        original_query="q",
        intent=QueryIntent.GENERAL_QUESTION,
        confidence=0.8,
    )
    plan = RetrievalPlan(
        query="q",
        analysis=analysis,
        steps=[
            RetrievalStep(source=RetrievalSource.FACTS, query="q"),
            RetrievalStep(source=RetrievalSource.VECTOR, query="q"),
            RetrievalStep(source=RetrievalSource.GRAPH, query="q"),
            RetrievalStep(source=RetrievalSource.CONSTRAINTS, query="q"),
        ],
        parallel_steps=[[0, 1, 2, 3]],
    )

    retriever.classifier = MagicMock()
    retriever.classifier.classify = AsyncMock(return_value=analysis)
    retriever.planner = MagicMock()
    retriever.planner.plan = MagicMock(return_value=plan)

    captured = {}

    async def _capture_retrieve(_tenant, passed_plan, **kwargs):
        captured["plan"] = passed_plan
        return []

    retriever.retriever = MagicMock()
    retriever.retriever.hippocampal = MagicMock()
    retriever.retriever.hippocampal.embeddings = MagicMock()
    retriever.retriever.hippocampal.embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=10,
        )
    )
    retriever.retriever.retrieve = AsyncMock(side_effect=_capture_retrieve)
    retriever.reranker = MagicMock()
    retriever.reranker.rerank = AsyncMock(return_value=[])
    retriever.packet_builder = MagicMock()
    retriever.packet_builder.build = MagicMock(return_value=MemoryPacket(query="q"))

    await retriever.retrieve("tenant-1", "q", source_session_id="session-123")

    assert "plan" in captured
    filtered_sources = [s.source for s in captured["plan"].steps]
    assert filtered_sources == [RetrievalSource.VECTOR, RetrievalSource.CONSTRAINTS]
    for step in captured["plan"].steps:
        assert step.time_filter is not None
        assert step.time_filter["source_session_id"] == "session-123"


def _make_retrieved(
    text: str,
    *,
    mem_type: MemoryType = MemoryType.EPISODIC_EVENT,
    retrieval_source: str = "vector",
    score: float = 0.85,
    metadata: dict | None = None,
) -> RetrievedMemory:
    now = datetime.now(UTC)
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        namespace="default",
        type=mem_type,
        text=text,
        metadata=dict(metadata or {}),
        timestamp=now,
        written_at=now,
        confidence=0.9,
        importance=0.8,
        status=MemoryStatus.ACTIVE,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    return RetrievedMemory(
        record=rec,
        relevance_score=score,
        retrieval_source=retrieval_source,
    )


@pytest.mark.asyncio
async def test_dmn_prospective_does_not_displace_episodes_or_facts_on_single_hop(
    mock_embeddings,
):
    """dmn_prospective must not displace pure_eps or atomic_facts on factual single_hop queries,
    while still surfacing on common_sense queries or when spare capacity exists.
    """
    from src.retrieval.memory_retriever import MemoryRetriever

    mock_embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=10,
        )
    )
    hippocampal = MagicMock()
    hippocampal.embeddings = mock_embeddings
    neocortical = MagicMock()
    retriever = MemoryRetriever(hippocampal=hippocampal, neocortical=neocortical, llm_client=None)

    def _setup_retriever(candidates: list[RetrievedMemory]) -> list[RetrievedMemory]:
        analysis = QueryAnalysis(
            original_query="q",
            intent=QueryIntent.GENERAL_QUESTION,
            confidence=0.8,
        )
        plan = RetrievalPlan(
            query="q",
            analysis=analysis,
            steps=[RetrievalStep(source=RetrievalSource.VECTOR, query="q")],
        )
        retriever.classifier = MagicMock()
        retriever.classifier.classify = AsyncMock(return_value=analysis)
        retriever.planner = MagicMock()
        retriever.planner.plan = MagicMock(return_value=plan)
        retriever.retriever = MagicMock()
        retriever.retriever.hippocampal = MagicMock()
        retriever.retriever.hippocampal.embeddings = mock_embeddings
        retriever.retriever.retrieve = AsyncMock(return_value=list(candidates))
        retriever.reranker = MagicMock()
        retriever.reranker.rerank = AsyncMock(return_value=list(candidates))
        captured_reranked: list[RetrievedMemory] = []

        def _capture_build(memories, *_args, **_kwargs):
            captured_reranked.clear()
            captured_reranked.extend(memories)
            return MemoryPacket(query="q", recent_episodes=list(memories))

        retriever.packet_builder = MagicMock()
        retriever.packet_builder.build = MagicMock(side_effect=_capture_build)
        return captured_reranked

    # 1) Factual single_hop query with full candidates (> max_results=6):
    #    3 pure_eps + 3 atomic_facts + 2 high-scoring dmn_prospective = 8 > 6
    prospective_items = [
        _make_retrieved(
            f"Prospective insight {i}",
            mem_type=MemoryType.HYPOTHESIS,
            retrieval_source="vector",
            score=0.95,
            metadata={"dmn_prospective": True, "epistemic_state": "confirmed"},
        )
        for i in range(2)
    ]
    fact_items = [
        _make_retrieved(
            f"Atomic fact {i}",
            mem_type=MemoryType.SEMANTIC_FACT,
            retrieval_source="facts",
            score=0.80,
        )
        for i in range(3)
    ]
    episode_items = [
        _make_retrieved(
            f"Episode {i}",
            mem_type=MemoryType.EPISODIC_EVENT,
            retrieval_source="vector",
            score=0.85,
        )
        for i in range(3)
    ]

    captured_single_hop = _setup_retriever(prospective_items + episode_items + fact_items)
    await retriever.retrieve(
        "tenant-1",
        "What city is Alice's office located in?",
        max_results=6,
        skip_llm_probing=True,
    )
    assert len(captured_single_hop) == 6
    assert all(not (m.record.metadata or {}).get("dmn_prospective") for m in captured_single_hop)
    assert {m.record.text for m in captured_single_hop} == {
        *(f"Episode {i}" for i in range(3)),
        *(f"Atomic fact {i}" for i in range(3)),
    }

    # 2) Common-sense query (> max_results=6): prospective quota (p_cap=2) surfaces prospective items
    captured_common_sense = _setup_retriever(prospective_items + episode_items + fact_items)
    await retriever.retrieve(
        "tenant-1",
        "What would you suggest for Alice's weekend?",
        max_results=6,
        skip_llm_probing=True,
    )
    assert len(captured_common_sense) == 6
    prospective_count = sum(
        1 for m in captured_common_sense if (m.record.metadata or {}).get("dmn_prospective")
    )
    assert prospective_count == 2

    # 3) Factual single_hop query with spare capacity (> max_results=6 total candidates,
    #    but only 2 episodes + 1 qualifying fact, leaving 3 spare slots): prospective fills spare capacity
    low_score_facts = [
        _make_retrieved(
            f"Low score fact {i}",
            mem_type=MemoryType.SEMANTIC_FACT,
            retrieval_source="facts",
            score=0.30,
        )
        for i in range(2)
    ]
    captured_spare = _setup_retriever(
        prospective_items + episode_items[:2] + fact_items[:1] + low_score_facts
    )
    await retriever.retrieve(
        "tenant-1",
        "What city is Alice's office located in?",
        max_results=6,
        skip_llm_probing=True,
    )
    spare_prospective_count = sum(
        1 for m in captured_spare if (m.record.metadata or {}).get("dmn_prospective")
    )
    assert spare_prospective_count == 2
    assert {m.record.text for m in captured_spare} >= {
        "Episode 0",
        "Episode 1",
        "Atomic fact 0",
    }
