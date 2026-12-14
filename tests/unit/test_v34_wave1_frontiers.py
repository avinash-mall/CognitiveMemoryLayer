"""Unit tests for CML v3.4+ Wave 1 Frontier implementations (Items 1..11)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from src.core.enums import MemorySource, MemoryType
from src.core.schemas import MemoryRecord, Provenance, RetrievedMemory
from src.retrieval.memory_retriever import MemoryRetriever
from src.retrieval.recall_floors import (
    CanaryProbeMonitor,
    PerRouteRecallEvaluator,
    RecallFloorConfig,
    classify_query_recall_band,
    normalize_route_name,
)
from src.utils.embeddings import EmbeddingResult


def _make_retrieved_memory(
    text: str,
    *,
    source: str = "vector",
    score: float = 0.85,
    metadata: dict | None = None,
) -> RetrievedMemory:
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text=text,
        confidence=0.9,
        importance=0.7,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=datetime.now(UTC),
        metadata=metadata or {},
    )
    return RetrievedMemory(record=rec, relevance_score=score, retrieval_source=source)


# ---------------------------------------------------------------------------
# Item 1: per-route-recall-floors-with-canary-probes-detect
# ---------------------------------------------------------------------------


def test_item1_pooled_recall_masking_detected_when_single_route_degrades() -> None:
    """Pooled recall >= 0.75 must never pass when a single route or entity_exact floor fails."""
    cfg = RecallFloorConfig(
        per_route_floors={"vector": 0.70, "bm25": 0.75, "ppr": 0.60, "facts": 0.70},
        per_class_floors={"entity_exact": 0.80, "broad_semantic": 0.70},
        per_route_class_floors={("bm25", "entity_exact"): 0.85},
        reference_pooled_floor=0.75,
    )
    evaluator = PerRouteRecallEvaluator(config=cfg)

    # Broad semantic routes perform near 100% (30 hits across vector/ppr/facts)
    for route in ("vector", "ppr", "facts"):
        for _ in range(10):
            evaluator.record_observation(route, "broad_semantic", True)

    # Lexical/BM25 entity-exact route silently degrades to 2/6 (33.3%)
    for hit in (True, True, False, False, False, False):
        evaluator.record_observation("sparse_bm25", "entity_exact", hit)

    report = evaluator.evaluate()
    assert report.pooled_recall > 0.85
    assert report.passed is False
    assert report.pooled_masked_failure is True
    assert "bm25" in report.failed_routes
    assert "entity_exact" in report.failed_classes
    assert "bm25:entity_exact" in report.failed_route_classes


def test_item1_canary_probe_splits_never_scored_vs_scored_below_cutoff() -> None:
    """Canary probe evaluator separates `never_scored` index gaps from `scored_below_cutoff` drops."""
    monitor = CanaryProbeMonitor()
    canary = monitor.register_canary(
        "tenant-1",
        surface_token="CML-CANARY-99AF01",
        target_routes=("vector", "bm25", "ppr", "facts"),
    )

    served_vec = _make_retrieved_memory(
        canary.content,
        source="vector",
        score=0.91,
        metadata=canary.to_metadata(),
    )
    low_ranked_bm25 = _make_retrieved_memory(
        canary.content,
        source="sparse_bm25",
        score=0.29,
        metadata=canary.to_metadata(),
    )
    unrelated_ppr = _make_retrieved_memory(
        "Unrelated graph neighborhood node",
        source="hypergraph_ppr",
        score=0.61,
    )

    events = monitor.evaluate_probe(
        canary,
        served_memories=[served_vec],
        raw_route_candidates={
            "vector": [served_vec],
            "sparse_bm25": [low_ranked_bm25],
            "hypergraph_ppr": [unrelated_ppr],
            "facts": [],
        },
        pathway_diagnostics={
            "vector": "HIT:1",
            "sparse_bm25": "HIT:1",
            "hypergraph_ppr": "HIT:1",
            "facts": "MISS:ROUTE_TIMEOUT",
        },
        cutoff_threshold=0.55,
    )

    by_route = {e.route: e for e in events}
    assert by_route["vector"].hit is True
    assert by_route["vector"].miss_classification is None

    assert by_route["bm25"].hit is False
    assert by_route["bm25"].miss_classification == "scored_below_cutoff"
    assert by_route["bm25"].score_observed == pytest.approx(0.29)

    assert by_route["ppr"].hit is False
    assert by_route["ppr"].miss_classification == "never_scored"

    assert by_route["facts"].hit is False
    assert by_route["facts"].miss_classification == "never_scored"
    assert by_route["facts"].diagnostic_status == "MISS:ROUTE_TIMEOUT"

    health = monitor.health_report()
    assert health["registered_canaries"] == 1
    assert health["per_route_canaries"]["bm25"]["scored_below_cutoff"] == 1
    assert health["per_route_canaries"]["ppr"]["never_scored"] == 1
    assert len(health["drift_timeline"]) == 3


def test_item1_pathway_diagnostics_ingestion_and_query_band_classification() -> None:
    """`pathway_diagnostics` aliases normalize cleanly and query band classifier avoids false positives."""
    assert normalize_route_name("sparse_bm25") == "bm25"
    assert normalize_route_name("hypergraph_ppr") == "ppr"
    assert (
        classify_query_recall_band("What is our general deployment philosophy?") == "broad_semantic"
    )
    assert classify_query_recall_band("Lookup ticket INC-4821 owner") == "entity_exact"
    assert classify_query_recall_band("CML-CANARY-ABCD12") == "entity_exact"

    evaluator = PerRouteRecallEvaluator()
    outcomes = evaluator.record_from_pathway_diagnostics(
        {
            "vector": "HIT:4",
            "sparse_bm25": "MISS:NO_HITS",
            "hypergraph_ppr": "HIT:2",
            "facts": "HIT:1",
        },
        query="Lookup ticket INC-4821 owner",
        served_routes=["vector", "facts"],
    )
    assert outcomes == {"vector": True, "bm25": False, "ppr": False, "facts": True}


@pytest.mark.asyncio
async def test_item1_memory_retriever_canary_probe_hook_populates_retrieval_meta(
    mock_embeddings: MagicMock,
) -> None:
    """MemoryRetriever evaluates registered canary probes via `pathway_diagnostics` with zero default impact."""
    mock_embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 1536,
            model="test",
            dimensions=1536,
            tokens_used=8,
        )
    )
    monitor = CanaryProbeMonitor()
    canary = monitor.register_canary(
        "tenant-1",
        surface_token="CML-CANARY-77BE44",
        target_routes=("vector", "bm25"),
    )
    canary_mem = _make_retrieved_memory(
        canary.content,
        source="vector",
        score=0.92,
        metadata=canary.to_metadata(),
    )

    hippocampal = MagicMock()
    hippocampal.embeddings = mock_embeddings
    hippocampal.search = AsyncMock(return_value=[canary_mem.record])
    hippocampal.store = MagicMock()
    hippocampal.store.text_search = AsyncMock(return_value=[])

    neocortical = MagicMock()
    neocortical.facts = MagicMock()
    neocortical.facts.get_facts_by_category = AsyncMock(return_value=[])
    neocortical.get_fact = AsyncMock(return_value=None)
    neocortical.text_search = AsyncMock(return_value=[])

    retriever = MemoryRetriever(
        hippocampal=hippocampal,
        neocortical=neocortical,
        llm_client=None,
        recall_floor_monitor=monitor,
    )

    # Non-canary read leaves `canary_probe` absent
    normal_pkt = await retriever.retrieve("tenant-1", "What are our general notes?")
    assert "canary_probe" not in normal_pkt.retrieval_meta

    # Canary probe query triggers per-route evaluation in `retrieval_meta['canary_probe']`
    probe_pkt = await retriever.retrieve("tenant-1", canary.surface_token)
    assert "canary_probe" in probe_pkt.retrieval_meta
    probe_rows = {row["route"]: row for row in probe_pkt.retrieval_meta["canary_probe"]}
    assert probe_rows["vector"]["hit"] is True
    assert probe_rows["bm25"]["hit"] is False
    assert probe_rows["bm25"]["miss_classification"] == "never_scored"
