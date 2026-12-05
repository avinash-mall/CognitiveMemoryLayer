"""Unit tests for retrieval speedups and quality guardrails."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import numpy as np
import pytest

from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.laya_system1 import QueryRoutingDecision
from src.core.schemas import MemoryRecord, Provenance, RetrievedMemory
from src.memory.dmn import PersistentDMNStore
from src.memory.neocortical.hypergraph import CorticalHypergraphEngine
from src.retrieval.associative_adapter import AssociativeResidualAdapter
from src.retrieval.classifier import QueryClassifier
from src.retrieval.cross_encoder import CrossEncoderScorer
from src.retrieval.memory_retriever import MemoryRetriever
from src.retrieval.planner import RetrievalPlanner, RetrievalSource
from src.retrieval.query_types import QueryAnalysis, QueryIntent
from src.retrieval.reranker import MemoryReranker
from src.utils.embeddings import CachedEmbeddings, EmbeddingResult
from src.utils.similarity import word_set


def _make_memory(
    text: str,
    *,
    relevance: float = 0.8,
    speaker: str | None = None,
    ce_score: float | None = None,
    extra_meta: dict | None = None,
) -> RetrievedMemory:
    meta: dict = dict(extra_meta or {})
    if speaker is not None:
        meta["speaker"] = speaker
    if ce_score is not None:
        meta["_ce_score"] = ce_score
    record = MemoryRecord(
        id=uuid4(),
        tenant_id="t1",
        context_tags=["personal"],
        source_session_id="sess-1",
        type=MemoryType.EPISODIC_EVENT,
        text=text,
        confidence=0.9,
        importance=0.7,
        timestamp=datetime(2025, 6, 1, 12, 0, tzinfo=UTC),
        written_at=datetime(2025, 6, 1, 12, 0, tzinfo=UTC),
        status=MemoryStatus.ACTIVE,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        metadata=meta,
    )
    return RetrievedMemory(
        record=record,
        relevance_score=relevance,
        retrieval_source="vector",
    )


# ---------------------------------------------------------------------------
# 1. CachedEmbeddings Two-Tier LRU + Binary Float32 + Legacy JSON Compat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cached_embeddings_lru_two_tier_avoids_second_redis_and_inner_call() -> None:
    """First embed('hello') hits redis.get + inner.embed; second returns from in-RAM LRU."""
    expected = EmbeddingResult(
        embedding=[0.25, -0.5, 0.75, 0.125],
        model="mock-embed",
        dimensions=4,
        tokens_used=2,
    )
    inner = MagicMock()
    inner.dimensions = 4
    inner.model_name = "mock-embed"
    inner.embed = AsyncMock(return_value=expected)

    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.setex = AsyncMock(return_value=True)

    cached = CachedEmbeddings(inner, redis, ttl_seconds=600)

    first = await cached.embed("hello")
    await asyncio.sleep(0)  # allow background setex task to settle

    assert first.embedding == expected.embedding
    assert redis.get.await_count == 1
    assert inner.embed.await_count == 1
    assert cached._cache_key("hello") in cached._lru

    second = await cached.embed("hello")
    assert second.embedding == expected.embedding
    assert redis.get.await_count == 1
    assert inner.embed.await_count == 1


def test_cached_embeddings_binary_float32_and_legacy_json_compat() -> None:
    """_serialize_cached writes CMLF32 binary; _deserialize_cached reads both CMLF32 and JSON."""
    original = EmbeddingResult(
        embedding=[0.125, -0.5, 0.3333333, 1.25],
        model="nomic-embed",
        dimensions=4,
        tokens_used=7,
    )
    raw = CachedEmbeddings._serialize_cached(original)
    assert isinstance(raw, bytes)
    assert raw.startswith(b"CMLF32:")

    decoded = CachedEmbeddings._deserialize_cached(raw)
    assert decoded.model == "nomic-embed"
    assert decoded.dimensions == 4
    assert decoded.tokens_used == 7
    assert len(decoded.embedding) == 4
    for a, b in zip(decoded.embedding, original.embedding, strict=True):
        assert abs(a - b) < 1e-6

    legacy_payload = {
        "embedding": [0.1, 0.2, 0.3],
        "model": "legacy-model",
        "dimensions": 3,
        "tokens_used": 5,
    }
    legacy_str = json.dumps(legacy_payload)
    dec_str = CachedEmbeddings._deserialize_cached(legacy_str)
    dec_bytes = CachedEmbeddings._deserialize_cached(legacy_str.encode("utf-8"))
    for dec in (dec_str, dec_bytes):
        assert dec.model == "legacy-model"
        assert dec.dimensions == 3
        assert dec.tokens_used == 5
        assert dec.embedding == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.asyncio
async def test_cached_embeddings_embed_batch_serves_lru_and_batches_misses() -> None:
    """embed_batch(['a', 'b']) serves 'a' from _lru and only calls mget/inner for 'b'."""
    vec_a = EmbeddingResult(embedding=[1.0, 0.0], model="m", dimensions=2, tokens_used=1)
    vec_b = EmbeddingResult(embedding=[0.0, 1.0], model="m", dimensions=2, tokens_used=1)

    inner = MagicMock()
    inner.dimensions = 2
    inner.model_name = "m"
    inner.embed = AsyncMock(return_value=vec_a)
    inner.embed_batch = AsyncMock(return_value=[vec_b])

    pipe = MagicMock()
    pipe.setex = MagicMock()
    pipe.execute = AsyncMock(return_value=[True])

    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.setex = AsyncMock(return_value=True)
    redis.mget = AsyncMock(return_value=[None])
    redis.pipeline = MagicMock(return_value=pipe)

    cached = CachedEmbeddings(inner, redis)

    await cached.embed("a")
    await asyncio.sleep(0)

    res = await cached.embed_batch(["a", "b"])
    assert [r.embedding for r in res] == [vec_a.embedding, vec_b.embedding]
    redis.mget.assert_awaited_once_with(cached._cache_key("b"))
    inner.embed_batch.assert_awaited_once_with(["b"])


# ---------------------------------------------------------------------------
# 2. CrossEncoderScorer Length-Sorted Batching + Score Cache
# ---------------------------------------------------------------------------


def test_cross_encoder_length_sorted_batching_and_score_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """score_pairs sorts uncached pairs by length, scatters sigmoid scores, and caches hits."""
    scorer = CrossEncoderScorer(model_name="BAAI/bge-reranker-v2-m3")
    monkeypatch.setattr(CrossEncoderScorer, "_is_mock_mode", staticmethod(lambda: False))
    scorer._load_attempted = True

    long_text = "long text " * 20
    short_text = "short"
    medium_text = "medium text"
    brand_new_text = "brand new text"

    logits_by_doc = {
        short_text: 2.0,
        medium_text: -1.0,
        long_text: 0.5,
        brand_new_text: 1.25,
    }
    predict_calls: list[list[tuple[str, str]]] = []

    def _fake_predict(pairs: list[tuple[str, str]], **_kwargs: object) -> np.ndarray:
        predict_calls.append(list(pairs))
        return np.array([logits_by_doc[d] for _, d in pairs], dtype=np.float32)

    mock_model = MagicMock()
    mock_model.predict = MagicMock(side_effect=_fake_predict)
    scorer._model = mock_model

    scores1 = scorer.score_pairs("query", [long_text, short_text, medium_text])

    assert len(predict_calls) == 1
    assert predict_calls[0] == [
        ("query", short_text),
        ("query", medium_text),
        ("query", long_text),
    ]
    expected_sigmoid = lambda x: 1.0 / (1.0 + math.exp(-x))  # noqa: E731
    assert scores1 == pytest.approx(
        [
            expected_sigmoid(logits_by_doc[long_text]),
            expected_sigmoid(logits_by_doc[short_text]),
            expected_sigmoid(logits_by_doc[medium_text]),
        ],
        abs=1e-6,
    )

    scores2 = scorer.score_pairs("query", [short_text, brand_new_text, long_text])
    assert len(predict_calls) == 2
    assert predict_calls[1] == [("query", brand_new_text)]
    assert scores2[0] == pytest.approx(scores1[1], abs=1e-6)
    assert scores2[1] == pytest.approx(expected_sigmoid(logits_by_doc[brand_new_text]), abs=1e-6)
    assert scores2[2] == pytest.approx(scores1[0], abs=1e-6)


# ---------------------------------------------------------------------------
# 3. MemoryReranker word_sets MMR Equivalence
# ---------------------------------------------------------------------------


def test_memory_reranker_word_sets_mmr_equivalence() -> None:
    """_apply_diversity_with_indices produces identical output with and without word_sets."""
    reranker = MemoryReranker()
    texts = [
        "Caroline went to Seattle for a photography conference in 2022.",
        "Caroline went to Seattle for a photography workshop in 2022.",
        "Melanie adopted two rescue cats from the local shelter.",
        "David prefers dark roast pour-over coffee every morning.",
        "Caroline bought a vintage film camera during her Seattle trip.",
        "The team moved database backups to encrypted object storage.",
    ]
    scores = [0.95, 0.94, 0.88, 0.82, 0.79, 0.72]
    scored = [
        (sc, _make_memory(txt, relevance=sc), idx)
        for idx, (sc, txt) in enumerate(zip(scores, texts, strict=True))
    ]
    word_sets = {idx: word_set(mem.record.text) for _, mem, idx in scored}

    with_ws = reranker._apply_diversity_with_indices(scored, max_results=3, word_sets=word_sets)
    without_ws = reranker._apply_diversity_with_indices(scored, max_results=3, word_sets=None)

    assert len(with_ws) == len(without_ws) == 3
    assert [(s, m.record.id, idx) for s, m, idx in with_ws] == [
        (s, m.record.id, idx) for s, m, idx in without_ws
    ]


# ---------------------------------------------------------------------------
# 4. AssociativeResidualAdapter Negative Bridge-Bank Cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_associative_adapter_negative_bridge_bank_cache() -> None:
    """Empty scan caches negative entry until invalidate_tenant_cache, passing pointer_only=True."""
    adapter = AssociativeResidualAdapter()
    store = MagicMock()
    store.scan = AsyncMock(return_value=[])
    store.get_by_ids_batch = AsyncMock(return_value=[])

    q_emb = [1.0, 0.0, 0.0, 0.0]

    hits1, meta1 = await adapter.augment_and_rescore(
        store=store,
        tenant_id="tenant-neg",
        query_embedding=q_emb,
        candidates=[],
        namespace="ns-1",
    )
    hits2, meta2 = await adapter.augment_and_rescore(
        store=store,
        tenant_id="tenant-neg",
        query_embedding=q_emb,
        candidates=[],
        namespace="ns-1",
    )

    assert hits1 == [] and meta1 == {}
    assert hits2 == [] and meta2 == {}
    assert store.scan.await_count == 1
    scan_kwargs = store.scan.call_args.kwargs
    assert scan_kwargs["filters"]["pointer_only"] is True
    assert scan_kwargs["filters"]["namespace"] == "ns-1"

    adapter.invalidate_tenant_cache("tenant-neg")
    await adapter.augment_and_rescore(
        store=store,
        tenant_id="tenant-neg",
        query_embedding=q_emb,
        candidates=[],
        namespace="ns-1",
    )
    assert store.scan.await_count == 2


# ---------------------------------------------------------------------------
# 5. QueryClassifier(fast_only=True) & RetrievalPlanner top_k >= 18 Guardrail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_classifier_fast_only_skips_llm_and_extracts_entities_and_year(
    mock_llm: AsyncMock,
) -> None:
    """fast_only=True skips llm.complete_json and extracts proper nouns & 4-digit year."""
    classifier = QueryClassifier(llm_client=mock_llm)
    analysis = await classifier.classify("Where did Caroline travel in 2022?", fast_only=True)

    assert mock_llm.complete_json.await_count == 0
    assert "Caroline" in analysis.entities
    assert analysis.time_reference is not None
    assert "2022" in analysis.time_reference


def test_retrieval_planner_constraint_check_clamps_vector_top_k_without_mutating() -> None:
    """CONSTRAINT_CHECK clamps VECTOR step top_k to >= 18 without mutating analysis."""
    analysis = QueryAnalysis(
        original_query="Can I eat shellfish given my dietary rules?",
        intent=QueryIntent.CONSTRAINT_CHECK,
        confidence=0.9,
        suggested_top_k=5,
    )
    plan = RetrievalPlanner().plan(analysis)

    vector_steps = [s for s in plan.steps if s.source == RetrievalSource.VECTOR]
    assert len(vector_steps) == 1
    assert vector_steps[0].top_k == 18
    assert analysis.suggested_top_k == 5


# ---------------------------------------------------------------------------
# 6. Cold-Tenant Concurrent Hydration Lock (PersistentDMNStore & Hypergraph)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dmn_store_concurrent_hydration_lock_waits_and_returns_profile() -> None:
    """Concurrent _ensure_hydrated callers wait on lock and both receive hydrated profiles."""
    execute_calls = 0

    class _FakeScalarResult:
        def all(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    subject="Caroline",
                    profile_json={"traits": ["adventurous"], "values": ["community"]},
                    evidence_count=3,
                )
            ]

    class _FakeExecuteResult:
        def scalars(self) -> _FakeScalarResult:
            return _FakeScalarResult()

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def execute(self, *_args: object) -> _FakeExecuteResult:
            nonlocal execute_calls
            execute_calls += 1
            await asyncio.sleep(0.03)
            return _FakeExecuteResult()

    store = PersistentDMNStore(pg_session_factory=lambda: _FakeSession())
    b1, b2 = await asyncio.gather(store._ensure_hydrated("t1"), store._ensure_hydrated("t1"))

    assert execute_calls == 1
    assert "caroline" in b1 and "caroline" in b2
    assert b1["caroline"].traits == ["adventurous"]
    assert b2["caroline"].traits == ["adventurous"]
    assert b1["caroline"].evidence_count == 3


@pytest.mark.asyncio
async def test_hypergraph_concurrent_hydration_lock_waits_and_returns_engram() -> None:
    """Concurrent CorticalHypergraphEngine._ensure_hydrated waits on lock and shares engrams."""
    execute_calls = 0
    engram_id = uuid4()

    class _FakeScalarResult:
        def all(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    id=engram_id,
                    engram_key="ek-1",
                    tenant_id="t1",
                    event_summary="Caroline visited Seattle in 2022",
                    actors=["Caroline"],
                    entities=["Seattle"],
                    temporal_anchor="2022",
                    location="Seattle",
                    causal_state=None,
                    prospective_cues=[],
                    sensory_descriptors=[],
                    episode_ids=["ep-1"],
                    confidence=0.9,
                    synaptic_weight=1.0,
                )
            ]

    class _FakeExecuteResult:
        def scalars(self) -> _FakeScalarResult:
            return _FakeScalarResult()

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def execute(self, *_args: object) -> _FakeExecuteResult:
            nonlocal execute_calls
            execute_calls += 1
            await asyncio.sleep(0.03)
            return _FakeExecuteResult()

    engine = CorticalHypergraphEngine(pg_session_factory=lambda: _FakeSession())
    idx1, idx2 = await asyncio.gather(
        engine._ensure_hydrated("t1"),
        engine._ensure_hydrated("t1"),
    )

    assert execute_calls == 1
    assert idx1.hydrated is True and idx2.hydrated is True
    assert len(idx1.engrams) == 1
    assert len(idx2.engrams) == 1


# ---------------------------------------------------------------------------
# 7. MemoryRetriever skip_llm_probing + Adversarial-Guarded Stage-2 Bypass
# ---------------------------------------------------------------------------


def _build_retriever_with_mocks(
    mock_embeddings: MagicMock,
    mock_llm: AsyncMock,
    candidates: list[RetrievedMemory],
    *,
    routing_intent: str = "single_hop",
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MemoryRetriever, MagicMock]:
    mock_embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 8,
            model="mock",
            dimensions=8,
            tokens_used=5,
        )
    )
    hippocampal = MagicMock()
    hippocampal.embeddings = mock_embeddings
    hippocampal.store = None
    neocortical = MagicMock()

    retriever = MemoryRetriever(
        hippocampal=hippocampal,
        neocortical=neocortical,
        llm_client=mock_llm,
    )

    hyde_mock = MagicMock()
    hyde_mock.expand_multi_angle_queries = AsyncMock(return_value=["angle-1"])
    hyde_mock.evaluate_candidates_and_grounding = AsyncMock(
        return_value={
            "selected_indices": [0],
            "grounding": "supported",
            "swap_note": "",
        }
    )
    hyde_mock.generate_hypothetical = AsyncMock(return_value="hypo")
    hyde_mock.select_cognitive_cues = AsyncMock(return_value=[])
    retriever._hyde_generator = hyde_mock

    retriever.retriever = MagicMock()
    retriever.retriever.hippocampal = hippocampal
    retriever.retriever.retrieve = AsyncMock(return_value=list(candidates))
    retriever._sparse_bm25_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
    retriever._hypergraph_ppr_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
    retriever._hyde_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
    retriever._resolve_proustian_and_conway_parents = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda res, **_kw: res
    )
    retriever._expand_post_merge_contiguity = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda _tid, res, **_kw: res
    )
    retriever.associative_adapter = None  # type: ignore[assignment]
    retriever.reranker = MagicMock()
    retriever.reranker.rerank = AsyncMock(return_value=list(candidates))

    from src.core.laya_system1 import LayaSystem1Engine

    monkeypatch.setattr(
        LayaSystem1Engine,
        "classify_query_routing",
        classmethod(
            lambda _cls, _q, **_kw: QueryRoutingDecision(
                intent=routing_intent,
                needs_wide_context=(routing_intent != "single_hop"),
                is_cognitive_cue=False,
                recommended_max_episodes=16,
                confidence=0.9,
                source="test",
            )
        ),
    )
    return retriever, hyde_mock


@pytest.mark.asyncio
async def test_memory_retriever_skip_llm_probing_skips_expand_and_stage2(
    mock_embeddings: MagicMock,
    mock_llm: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """skip_llm_probing=True never calls expand_multi_angle_queries or evaluate_candidates_and_grounding."""
    candidates = [
        _make_memory("Caroline visited Seattle in 2022.", relevance=0.9, ce_score=0.5),
        _make_memory("Caroline moved to Portland in 2023.", relevance=0.85, ce_score=0.4),
    ]
    retriever, hyde_mock = _build_retriever_with_mocks(
        mock_embeddings,
        mock_llm,
        candidates,
        routing_intent="multi_hop",
        monkeypatch=monkeypatch,
    )

    await retriever.retrieve(
        "t1",
        "Where did Caroline live before moving to Portland?",
        skip_llm_probing=True,
    )

    assert hyde_mock.expand_multi_angle_queries.await_count == 0
    assert hyde_mock.evaluate_candidates_and_grounding.await_count == 0


@pytest.mark.asyncio
async def test_memory_retriever_stage2_bypass_on_confident_grounded_single_hop(
    mock_embeddings: MagicMock,
    mock_llm: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage-2 bypasses evaluate_candidates_and_grounding when CE margin, RM, and content match pass."""
    candidates = [
        _make_memory(
            "Caroline works as a software engineer in Seattle.",
            relevance=0.95,
            speaker="Caroline",
            ce_score=0.92,
        ),
        _make_memory(
            "Alice likes hiking on weekends.", relevance=0.45, speaker="Alice", ce_score=0.20
        ),
        _make_memory("Bob enjoys jazz piano.", relevance=0.40, speaker="Bob", ce_score=0.20),
        _make_memory("David runs marathons.", relevance=0.35, speaker="David", ce_score=0.20),
        _make_memory("Eve bakes sourdough bread.", relevance=0.30, speaker="Eve", ce_score=0.20),
    ]
    retriever, hyde_mock = _build_retriever_with_mocks(
        mock_embeddings,
        mock_llm,
        candidates,
        routing_intent="single_hop",
        monkeypatch=monkeypatch,
    )

    packet = await retriever.retrieve(
        "t1",
        "Where does Caroline work as an engineer?",
        skip_llm_probing=False,
    )

    assert hyde_mock.evaluate_candidates_and_grounding.await_count == 0
    assert packet.retrieval_meta is not None
    assert packet.retrieval_meta["llm_grounding"]["grounding"] == "supported"
    assert packet.retrieval_meta["llm_grounding"]["selected_count"] == 1


@pytest.mark.asyncio
async def test_memory_retriever_stage2_does_not_bypass_on_speaker_swap_or_low_ce(
    mock_embeddings: MagicMock,
    mock_llm: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage-2 calls evaluate_candidates_and_grounding on Speaker-Swap and on low CE score."""
    # Case A: High CE score (0.92), but CA1RealityMonitor catches speaker-swap (Melanie, not Caroline)
    swap_candidates = [
        _make_memory(
            "Melanie: I love painting pottery in my studio.",
            relevance=0.95,
            speaker="Melanie",
            ce_score=0.92,
        ),
        _make_memory(
            "Melanie: Painting pottery helps me relax after work.",
            relevance=0.70,
            speaker="Melanie",
            ce_score=0.20,
        ),
        _make_memory(
            "Alice went grocery shopping.", relevance=0.40, speaker="Alice", ce_score=0.20
        ),
        _make_memory("Bob fixed his bicycle.", relevance=0.35, speaker="Bob", ce_score=0.20),
        _make_memory("Eve watered the plants.", relevance=0.30, speaker="Eve", ce_score=0.20),
    ]
    retriever_swap, hyde_swap = _build_retriever_with_mocks(
        mock_embeddings,
        mock_llm,
        swap_candidates,
        routing_intent="single_hop",
        monkeypatch=monkeypatch,
    )
    await retriever_swap.retrieve(
        "t1",
        "What did Caroline say about painting pottery?",
        skip_llm_probing=False,
    )
    assert hyde_swap.evaluate_candidates_and_grounding.await_count == 1

    # Case B: Grounded speaker/text, but low CE score (0.55 < 0.86) prevents bypass
    low_ce_candidates = [
        _make_memory(
            "Caroline works as a software engineer in Seattle.",
            relevance=0.75,
            speaker="Caroline",
            ce_score=0.55,
        ),
        _make_memory("Alice likes hiking.", relevance=0.45, speaker="Alice", ce_score=0.20),
        _make_memory("Bob plays piano.", relevance=0.40, speaker="Bob", ce_score=0.20),
        _make_memory("David runs marathons.", relevance=0.35, speaker="David", ce_score=0.20),
        _make_memory("Eve bakes bread.", relevance=0.30, speaker="Eve", ce_score=0.20),
    ]
    retriever_low, hyde_low = _build_retriever_with_mocks(
        mock_embeddings,
        mock_llm,
        low_ce_candidates,
        routing_intent="single_hop",
        monkeypatch=monkeypatch,
    )
    await retriever_low.retrieve(
        "t1",
        "Where does Caroline work as an engineer?",
        skip_llm_probing=False,
    )
    assert hyde_low.evaluate_candidates_and_grounding.await_count == 1
