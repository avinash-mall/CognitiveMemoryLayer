"""Unit tests for CML v3.4+ Wave 1 Frontier implementations (Items 1..11)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from src.consolidation.causal_anchors import (
    CausalAnchorStore,
    extract_causal_anchor,
    extract_resume_tokens,
)
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from src.consolidation.freshness_qualifiers import (
    FreshnessConsolidationDecayer,
    FreshnessScopedQualifier,
)
from src.consolidation.generation_fence import ConsolidationGenerationFence
from src.consolidation.migrator import ConsolidationMigrator
from src.consolidation.schema_aligner import AlignmentResult
from src.consolidation.summarizer import ExtractedGist
from src.consolidation.verification_scheduler import BudgetedVerificationScheduler
from src.consolidation.windowed_consolidator import _is_pending_record
from src.consolidation.worker import ConsolidationWorker
from src.core.enums import MemorySource, MemoryType
from src.core.schemas import MemoryRecord, Provenance, RetrievedMemory
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor
from src.forgetting.regrowth_ledger import WriteRegrowthLedger, compute_content_digest
from src.intrinsic.controller import IntrinsicController
from src.intrinsic.execution_manifest import (
    ExecutionManifest,
    ManifestForkedVerdictCache,
    evaluate_manifest_divergence,
)
from src.memory.hippocampal.clock_provenance import (
    ClockAnchor,
    ClockTier,
    ScopeViolationRecord,
    classify_absence_semantics,
    compute_scoped_interval,
)
from src.memory.hippocampal.revision_pointers import (
    SourceRevisionRegistry,
    VersionPinnedPointer,
    check_dual_surface_reachability,
)
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.neocortical.cohort_aggregates import CohortAggregateEngine
from src.memory.neocortical.hypergraph import CorticalHypergraphEngine
from src.memory.working.models import ChunkType, SemanticChunk
from src.retrieval.memory_retriever import MemoryRetriever
from src.retrieval.packet_builder import (
    MemoryPacketBuilder,
    extract_typed_constraints,
    get_serve_status_marker,
)
from src.retrieval.reality_monitor import CA1RealityMonitor
from src.retrieval.recall_floors import (
    CanaryProbeMonitor,
    PerRouteRecallEvaluator,
    RecallFloorConfig,
    classify_query_recall_band,
    normalize_route_name,
)
from src.retrieval.span_verification import (
    EvidenceSpanBinding,
    EvidenceSpanStore,
    compute_span_hash,
)
from src.retrieval.temporal_engine import HippocampalTimeCellEngine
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


# ---------------------------------------------------------------------------
# Item 2: freshness-scoped-qualifiers-with-stale-while
# ---------------------------------------------------------------------------


def test_item2_freshness_qualifier_rfc9111_lifecycle_and_staleness_receipt() -> None:
    """RFC-9111 validity windows distinguish `fresh`, `stale_while_revalidate`, and `unresolved_evidence`."""
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    qual = FreshnessScopedQualifier(
        qualifier_id="hold-billing-42",
        statement="Hold billing settlement until ledger reconciliation completes",
        valid_from=t0,
        expires_at=t0 + timedelta(hours=2),
        revalidate_before=t0 + timedelta(hours=6),
        source_version="ledger-spec@v3",
        owner="finops-gate",
        scope="billing",
    )

    assert qual.evaluate_freshness(now=t0 - timedelta(minutes=5)) == "not_yet_valid"
    assert qual.evaluate_freshness(now=t0 + timedelta(hours=1)) == "fresh"
    assert qual.build_staleness_receipt(now=t0 + timedelta(hours=1)) is None

    # Past expires_at (2h) but within revalidate_before (6h) -> stale_while_revalidate
    swr_now = t0 + timedelta(hours=3)
    assert qual.evaluate_freshness(now=swr_now) == "stale_while_revalidate"
    swr_receipt = qual.build_staleness_receipt(now=swr_now)
    assert swr_receipt is not None
    assert swr_receipt.allow_as_current is False
    assert swr_receipt.source_version == "ledger-spec@v3"
    assert swr_receipt.gate_directive == "revalidate_or_hold"

    # Past both expires_at and revalidate_before -> unresolved_evidence
    hard_exp = t0 + timedelta(hours=8)
    assert qual.evaluate_freshness(now=hard_exp) == "unresolved_evidence"
    hard_receipt = qual.build_staleness_receipt(now=hard_exp)
    assert hard_receipt is not None
    assert hard_receipt.gate_directive == "block_and_reresolve"


def test_item2_consolidation_decays_expired_holds_into_unresolved_band() -> None:
    """Micro-sleep decays expired qualifiers into `unresolved_evidence` with 0 silent drops or promotions."""
    now = datetime.now(UTC)
    fresh_q = FreshnessScopedQualifier(
        qualifier_id="hold-fresh",
        statement="Hold schema migration on shard-1",
        valid_from=now - timedelta(hours=1),
        expires_at=now + timedelta(hours=4),
        revalidate_before=now + timedelta(hours=8),
        source_version="v1",
        owner="dba",
        scope="prod-deploy",
    )
    expired_q = FreshnessScopedQualifier(
        qualifier_id="hold-lapsed",
        statement="Hold prod release until canary error rate < 0.1%",
        valid_from=now - timedelta(hours=10),
        expires_at=now - timedelta(hours=2),
        revalidate_before=now - timedelta(hours=1),
        source_version="v2",
        owner="sre-oncall",
        scope="prod-deploy",
    )

    fresh_mem = _make_retrieved_memory(fresh_q.statement, metadata=fresh_q.to_metadata())
    expired_mem = _make_retrieved_memory(expired_q.statement, metadata=expired_q.to_metadata())

    decayer = FreshnessConsolidationDecayer()
    report = decayer.consolidate_records([fresh_mem, expired_mem], now=now)
    assert report.inspected == 2
    assert report.fresh_retained == 1
    assert report.decayed_to_unresolved == 1
    assert report.silent_drops == 0
    assert report.silent_promotions == 0
    assert expired_mem.record.metadata["freshness_band"] == "unresolved_evidence"
    assert "staleness_receipt" in expired_mem.record.metadata

    # Windowed consolidator blocks silent promotion of decayed/stale qualifiers
    assert _is_pending_record(expired_mem.record) is True
    assert _is_pending_record(fresh_mem.record) is False

    # Fail-closed release gate blocks prod-deploy because lapsed hold was not revalidated
    gate_verdict = decayer.check_release_gate(scope="prod-deploy")
    assert gate_verdict["allowed"] is False
    assert gate_verdict["gate_action"] == "block_until_revalidated"
    assert gate_verdict["unresolved_holds"][0]["qualifier_id"] == "hold-lapsed"


def test_item2_revalidation_receipt_clears_unresolved_band_auditably() -> None:
    """Revalidating a decayed qualifier writes an auditable branch receipt and clears the gate."""
    now = datetime.now(UTC)
    decayer = FreshnessConsolidationDecayer()
    lapsed = FreshnessScopedQualifier(
        qualifier_id="hold-sec-9",
        statement="Hold external webhook egress until TLS rotation verified",
        valid_from=now - timedelta(days=2),
        expires_at=now - timedelta(hours=3),
        source_version="sec-policy@1.0",
        owner="secops",
        scope="webhook",
    )
    mem = _make_retrieved_memory(lapsed.statement, metadata=lapsed.to_metadata())
    decayer.consolidate_records([mem], now=now)
    assert decayer.check_release_gate(scope="webhook")["allowed"] is False

    decayed_obj = decayer.unresolved_band["hold-sec-9"]
    renewed, receipt = decayer.revalidate_qualifier(
        decayed_obj,
        branch_taken="explicitly_released",
        new_source_version="sec-policy@1.1",
        verifier="secops-approver",
        rationale="TLS cert rotation verified in run-884",
        now=now,
    )
    assert renewed.band == "revoked"
    assert receipt["branch_taken"] == "explicitly_released"
    assert receipt["previous_source_version"] == "sec-policy@1.0"
    assert receipt["new_source_version"] == "sec-policy@1.1"
    assert decayer.check_release_gate(scope="webhook")["allowed"] is True


def test_item2_packet_builder_and_serve_status_marker_surface_staleness_receipt() -> None:
    """`get_serve_status_marker` and `MemoryPacketBuilder` wrap expired qualifiers in staleness receipts."""
    now = datetime.now(UTC)
    swr_q = FreshnessScopedQualifier(
        qualifier_id="qual-swr",
        statement="Do not auto-scale worker pool above 16 replicas",
        valid_from=now - timedelta(hours=5),
        expires_at=now - timedelta(minutes=30),
        revalidate_before=now + timedelta(hours=2),
        source_version="autoscaler@v4",
        owner="platform",
    )
    unres_q = FreshnessScopedQualifier(
        qualifier_id="qual-unres",
        statement="Freeze region failover until DNS TTL drains",
        valid_from=now - timedelta(hours=10),
        expires_at=now - timedelta(hours=4),
        revalidate_before=now - timedelta(hours=1),
        source_version="dns@v2",
        owner="neteng",
    )

    swr_mem = _make_retrieved_memory(swr_q.statement, metadata=swr_q.to_metadata())
    swr_mem.record.type = MemoryType.CONSTRAINT
    unres_mem = _make_retrieved_memory(unres_q.statement, metadata=unres_q.to_metadata())
    unres_mem.record.type = MemoryType.CONSTRAINT

    assert get_serve_status_marker(swr_mem) == "stale_while_revalidate"
    assert get_serve_status_marker(unres_mem) == "unresolved_evidence"

    builder = MemoryPacketBuilder()
    packet = builder.build([swr_mem, unres_mem], "Can we scale and failover now?")
    assert swr_mem.record.metadata["serve_status_marker"] == "stale_while_revalidate"
    assert swr_mem.record.metadata["staleness_receipt"]["allow_as_current"] is False
    assert unres_mem.record.metadata["serve_status_marker"] == "unresolved_evidence"
    assert unres_mem.record.metadata["staleness_receipt"]["gate_directive"] == "block_and_reresolve"
    md = builder.to_llm_context(packet, max_tokens=1500)
    assert "stale-while-revalidate" in md
    assert "unresolved-evidence" in md


# ---------------------------------------------------------------------------
# Item 3: causal-anchor-records-preserve-initiator-edges-when
# ---------------------------------------------------------------------------


def test_item3_extract_causal_anchor_preserves_initiator_prohibition_and_resume_tokens() -> None:
    """Causal anchor extraction captures initiator edge, verbatim prohibition, and cursor tokens."""
    text = (
        "@lightningzero vetoed direct client billing sync at cursor=cur_88a19f. "
        "Do not contact client billing endpoint before chk_4401 settles."
    )
    tokens = extract_resume_tokens(text, metadata={"stream_id": " placeholder "})
    assert "cursor=cur_88a19f" in tokens
    assert "chk_4401" in tokens

    anchor = extract_causal_anchor(text, episode_id="ep-101", tenant_id="tenant-1")
    assert anchor is not None
    assert anchor.immutable is True
    assert anchor.initiator == "@lightningzero"
    assert anchor.action == "vetoed"
    assert "cursor=cur_88a19f" in anchor.resume_tokens
    assert "chk_4401" in anchor.resume_tokens
    assert anchor.verbatim_prohibition is not None
    assert "vetoed direct client billing sync" in anchor.verbatim_prohibition


def test_item3_causal_anchor_store_retains_immutable_roots_and_detects_polarity_flip() -> None:
    """`CausalAnchorStore` retains immutable stubs before episode drop and flags prohibition flips."""
    store = CausalAnchorStore()
    ep1 = _make_retrieved_memory(
        "OpsLead forbade customer outreach while cursor=cur_5501 is open.",
        metadata={"initiator": "OpsLead"},
    )
    stub = store.emit_before_drop(ep1)
    assert stub is not None
    assert len(store.list_anchors(tenant_id="tenant-1")) == 1

    # Summary inverts prohibition into permission ("coordinate ... and proceed") and drops cursor
    audit = store.audit_summary(
        "Team is approved to coordinate customer outreach and proceed.",
        tenant_id="tenant-1",
    )
    assert audit["passive_initiator_erasure"] is True
    assert audit["corruption_suspect"] is True
    assert "cursor=cur_5501" in audit["dropped_resume_tokens"]


def test_item3_compaction_fidelity_flags_passive_voice_initiator_erasure() -> None:
    """Rewriting an active initiator into passive voice ('was raised / was halted') flags fidelity loss."""
    sources = [
        "@alice vetoed production shard migration; never bypass staging gate.",
    ]
    passive_summary = "An issue was raised earlier and production shard migration was vetoed; never bypass staging gate."

    res = evaluate_compaction_fidelity(sources, passive_summary, source_ids=["ep-a1"])
    lp = res["loss_profile"]
    assert lp["passive_initiator_erasure"] is True
    assert "@alice" in lp["erased_initiators"]
    assert lp["corruption_suspect"] is True
    assert "CAUSAL_INITIATOR_ERASED" in lp["drift_polarities"]
    assert res["advisory_only"] is True
    assert any(s["modality"] == "causal_anchor" for s in res["preserved_decision_spans"])


def test_item3_compaction_fidelity_flags_lost_resume_cursors_and_passes_when_intact() -> None:
    """Dropping machine-usable resume cursors triggers `DROPPED_RESUME_CURSOR`, while preserving passes."""
    sources = [
        "SecBot initiated log replay from cursor=cur_91be7 at checkpoint=chk_2048.",
    ]
    lost_cursor_summary = "SecBot initiated log replay from the previous checkpoint."
    res_lost = evaluate_compaction_fidelity(sources, lost_cursor_summary, source_ids=["ep-r1"])
    assert "cursor=cur_91be7" in res_lost["loss_profile"]["dropped_resume_tokens"]
    assert "checkpoint=chk_2048" in res_lost["loss_profile"]["dropped_resume_tokens"]
    assert "DROPPED_RESUME_CURSOR" in res_lost["loss_profile"]["drift_polarities"]
    assert res_lost["advisory_only"] is True

    intact_summary = "SecBot initiated log replay from cursor=cur_91be7 at checkpoint=chk_2048."
    res_ok = evaluate_compaction_fidelity(sources, intact_summary, source_ids=["ep-r1"])
    assert res_ok["loss_profile"]["passive_initiator_erasure"] is False
    assert res_ok["loss_profile"]["dropped_resume_tokens"] == []


# ---------------------------------------------------------------------------
# Item 4: memory-write-ledger-with-deletion-regrowth-detection
# ---------------------------------------------------------------------------


def test_item4_regrowth_ledger_quarantines_template_sync_resurrection_in_o1() -> None:
    """Accidental template/sync re-ingestion of a deleted memory is quarantined in O(1)."""
    ledger = WriteRegrowthLedger(max_deleted_digests=64)
    deleted_text = "Always route settlement payouts through legacy-bank-v1."
    ledger.record_deletion(
        "tenant-1",
        deleted_text,
        memory_id="mem-del-1",
        rationale="deprecated_settlement_route",
    )

    # Whitespace/case-varied template sync re-adds the deleted directive
    verdict = ledger.check_and_record_write(
        "tenant-1",
        "  always route settlement payouts   through LEGACY-BANK-V1. ",
        source="template_sync",
    )
    assert verdict.is_regrowth is True
    assert verdict.action == "quarantine_regrowth"
    assert verdict.prior_deleted_memory_id == "mem-del-1"

    # Cross-tenant isolation preserved
    other_tenant = ledger.check_and_record_write("tenant-2", deleted_text)
    assert other_tenant.is_regrowth is False
    assert other_tenant.action == "allow"


def test_item4_explicit_restore_intent_clears_tombstone_auditably() -> None:
    """Deliberate `write_intent='restore'` clears the deletion digest and logs `explicit_restore`."""
    ledger = WriteRegrowthLedger()
    text = "Prefer region eu-central-1 for compliance exports."
    ledger.record_deletion("tenant-1", text, memory_id="mem-77")

    restored = ledger.check_and_record_write(
        "tenant-1",
        text,
        write_intent="restore",
        source="admin_cli",
    )
    assert restored.is_regrowth is True
    assert restored.action == "allow_explicit_restore"
    assert any(e.op == "explicit_restore" for e in ledger.entries)

    # Subsequent write after explicit restore is treated as clean
    subsequent = ledger.check_and_record_write(
        "tenant-1",
        text,
        previous_text="Old preference",
    )
    assert subsequent.action == "allow"


@pytest.mark.asyncio
async def test_item4_write_gate_and_forgetting_executor_end_to_end_regrowth_quarantine() -> None:
    """`ForgettingExecutor` deletion feeds `WriteRegrowthLedger` so `WriteGate` blocks regrowth."""
    ledger = WriteRegrowthLedger()
    mem = _make_retrieved_memory("Use deprecated webhook secret endpoint /v0/hooks.")

    store = MagicMock()
    store.count_references_to = AsyncMock(return_value=0)
    store.get_by_id = AsyncMock(return_value=mem.record)
    store.delete = AsyncMock(return_value=True)

    executor = ForgettingExecutor(store=store, regrowth_ledger=ledger)
    op = ForgettingOperation(
        memory_id=mem.record.id,
        action=ForgettingAction.DELETE,
        relevance_score=0.05,
        reason="retired_endpoint",
    )
    res_forget = await executor.execute([op])
    assert res_forget.deleted == 1

    gate = WriteGate(regrowth_ledger=ledger)
    chunk = SemanticChunk(
        id="chk-1",
        text="Use deprecated webhook secret endpoint /v0/hooks.",
        chunk_type=ChunkType.INSTRUCTION,
        salience=0.8,
    )
    gate_res = gate.evaluate(chunk, context={"tenant_id": "tenant-1", "source": "bundle_sync"})
    assert gate_res.decision == WriteDecision.SKIP
    assert "deletion_regrowth_quarantined" in gate_res.risk_flags


def test_item4_live_store_auditor_and_governance_attestations() -> None:
    """Weekly auditor flags hash-reappearing live records and unjustified governing memories."""
    ledger = WriteRegrowthLedger()
    resurrected_text = "Auto-approve vendor invoices under $5000 without PO."
    digest = compute_content_digest(resurrected_text)
    ledger.record_deletion("tenant-1", resurrected_text, memory_id="mem-old-9")

    # Record one justified and one unjustified/stale governance attestation
    ledger.record_governance_attestation(
        "tenant-1",
        "mem-active-1",
        task_context="invoice_approval",
        governing_reason="Active CFO policy 2026-Q4",
        staleness_flag=False,
    )
    ledger.record_governance_attestation(
        "tenant-1",
        "mem-stale-2",
        task_context="invoice_approval",
        governing_reason="",
        staleness_flag=True,
    )

    live_resurrected = _make_retrieved_memory(resurrected_text)
    live_clean = _make_retrieved_memory("Require two-person approval on wire transfers.")
    audit = ledger.audit_live_store("tenant-1", [live_resurrected, live_clean])

    assert audit["live_inspected"] == 2
    assert len(audit["regrown_in_store"]) == 1
    assert audit["regrown_in_store"][0]["content_digest"] == digest
    assert audit["regrowth_survival_rate"] == pytest.approx(0.5)
    assert len(audit["unjustified_governing_memories"]) == 1
    assert audit["unjustified_governing_memories"][0]["memory_id"] == "mem-stale-2"


# ---------------------------------------------------------------------------
# Item 5: high-resolved-execution-manifests-with-context
# ---------------------------------------------------------------------------


def test_item5_execution_manifest_captures_resolved_backend_and_dispatch_drift() -> None:
    """Resolved backend/precision dispatch changes diverge `config_fingerprint` even for same model label."""
    m_gpu = ExecutionManifest.build(
        model_id="llama-3.1-8b-instruct",
        extractor_version="v3.4",
        backend_kind="vllm",
        dispatch_path="bf16_flash_attn",
        verdict_inputs={"claim": "throughput > 1200 tok/s"},
    )
    m_cpu_fallback = ExecutionManifest.build(
        model_id="llama-3.1-8b-instruct",
        extractor_version="v3.4",
        backend_kind="vllm",
        dispatch_path="fp32_cpu_fallback",
        verdict_inputs={"claim": "throughput > 1200 tok/s"},
    )

    assert m_gpu.config_fingerprint != m_cpu_fallback.config_fingerprint
    assert m_gpu.verdict_inputs_hash == m_cpu_fallback.verdict_inputs_hash

    div = evaluate_manifest_divergence(m_gpu, m_cpu_fallback)
    assert div.diverged is True
    assert div.divergent_dimensions == ("dispatch_path",)
    assert div.requires_revalidation is True
    assert div.confidence_multiplier < 1.0


def test_item5_forked_verdict_cache_invalidates_across_drift_and_forks_append_only() -> None:
    """`ManifestForkedVerdictCache` invalidates on model/extractor drift and forks without overwriting."""
    cache = ManifestForkedVerdictCache()
    m_v1 = ExecutionManifest.build(
        model_id="gpt-4o-mini",
        extractor_version="extractor-v3.2",
        verdict_inputs={"q": "is_safe"},
    )
    m_v2 = ExecutionManifest.build(
        model_id="gpt-4o",
        extractor_version="extractor-v3.4",
        verdict_inputs={"q": "is_safe"},
    )

    b1 = cache.put_verdict("exp-safety-42", {"safe": True}, manifest=m_v1, confidence=0.92)
    exact = cache.resolve_for_context("exp-safety-42", m_v1)
    assert exact["status"] == "exact_match"
    assert exact["invalidated"] is False
    assert exact["verdict"] == {"safe": True}

    # Under drifted context m_v2, cached verdict is invalidated rather than served verbatim
    drifted = cache.resolve_for_context("exp-safety-42", m_v2)
    assert drifted["status"] == "context_diverged_recompute_required"
    assert drifted["invalidated"] is True
    assert drifted["verdict"] is None
    assert drifted["adjusted_confidence"] < 0.92
    assert set(drifted["divergence"]["divergent_dimensions"]) == {"model_id", "extractor_version"}

    # Recomputing forks append-only, retaining b1 under original fingerprint
    b2 = cache.put_verdict("exp-safety-42", {"safe": False}, manifest=m_v2, confidence=0.95)
    assert b2.forked_from_fingerprint == b1.manifest.config_fingerprint
    branches = cache.get_branches("exp-safety-42")
    assert len(branches) == 2
    assert branches[0].verdict == {"safe": True}
    assert branches[1].verdict == {"safe": False}


def test_item5_manifest_roundtrip_serialization_preserves_fingerprints() -> None:
    """`ExecutionManifest.to_dict` / `from_dict` round-trips all fingerprint fields."""
    man = ExecutionManifest.build(
        model_id="claude-3-5-sonnet",
        extractor_version="v3.4.1",
        backend_kind="anthropic_cloud",
        dispatch_path="anthropic_ephemeral",
        tool_schemas=[{"name": "search", "v": 2}],
        verdict_inputs=["ep-1", "ep-2"],
    )
    restored = ExecutionManifest.from_dict(man.to_dict())
    assert restored is not None
    assert restored.config_fingerprint == man.config_fingerprint
    assert restored.verdict_inputs_hash == man.verdict_inputs_hash
    assert restored.tool_schemas_hash == man.tool_schemas_hash


def test_item5_intrinsic_controller_attaches_manifest_and_discounts_diverged_context() -> None:
    """`IntrinsicController.compute_spec` emits `execution_manifest` and flags diverged memories."""
    controller = IntrinsicController()
    builder = MemoryPacketBuilder()

    old_man = ExecutionManifest.build(
        model_id="legacy-model-v1",
        extractor_version="v2.9",
        backend_kind="hf_local",
    )
    diverged_mem = _make_retrieved_memory(
        "Prefer batch size 64 on GPU worker.",
        metadata={"execution_manifest": old_man.to_dict()},
    )
    pkt_diverged = builder.build([diverged_mem], "What batch size should we use?")
    spec_diverged = controller.compute_spec(pkt_diverged, target_model="gpt-4o")

    assert spec_diverged.execution_manifest is not None
    assert spec_diverged.execution_manifest["extractor_version"] == "v3.4"
    assert (
        str(diverged_mem.record.id)
        in spec_diverged.execution_manifest["context_diverged_memory_ids"]
    )

    # Compare against memory formed under matching resolved manifest
    matching_man = ExecutionManifest.from_dict(spec_diverged.execution_manifest)
    assert matching_man is not None
    fresh_mem = _make_retrieved_memory(
        "Prefer batch size 64 on GPU worker.",
        metadata={"execution_manifest": matching_man.to_dict()},
    )
    pkt_fresh = builder.build([fresh_mem], "What batch size should we use?")
    spec_fresh = controller.compute_spec(pkt_fresh, target_model="gpt-4o")
    assert "context_diverged_memory_ids" not in (spec_fresh.execution_manifest or {})
    assert spec_diverged.gate_strength < spec_fresh.gate_strength


# ---------------------------------------------------------------------------
# Item 6: budgeted-verification-scheduler-rank-unverified
# ---------------------------------------------------------------------------


def test_item6_scheduler_ranks_unverified_beliefs_by_impact_over_cost() -> None:
    """`BudgetedVerificationScheduler` ignores verified records and ranks pending by `impact / cost`."""
    scheduler = BudgetedVerificationScheduler(per_cycle_token_cap=1000, per_cycle_probe_cap=5)

    cheap_constraint = _make_retrieved_memory(
        "Pending safety gate hold on billing.",
        metadata={
            "epistemic_state": "pending",
            "estimated_verification_cost": 50,
            "retrieval_frequency": 12,
            "gates_actions": True,
        },
    )
    expensive_constraint = _make_retrieved_memory(
        "Expensive full-cluster audit belief.",
        metadata={
            "epistemic_state": "unverified",
            "estimated_verification_cost": 800,
            "retrieval_frequency": 12,
            "gates_actions": True,
        },
    )
    already_verified = _make_retrieved_memory(
        "Already verified fact.",
        metadata={"epistemic_state": "verified", "estimated_verification_cost": 10},
    )

    plan = scheduler.schedule_cycle([expensive_constraint, already_verified, cheap_constraint])
    assert len(plan.scheduled) == 2
    assert plan.scheduled[0].belief_id == str(cheap_constraint.record.id)
    assert plan.scheduled[1].belief_id == str(expensive_constraint.record.id)
    assert plan.scheduled[0].priority_ratio > plan.scheduled[1].priority_ratio


def test_item6_strict_token_and_probe_caps_emit_deferred_backlog_and_age_out_stale() -> None:
    """Cycle token/probe caps strictly bound allocations and emit deferred backlog + aged expiry."""
    now = datetime.now(UTC)
    scheduler = BudgetedVerificationScheduler(
        per_cycle_token_cap=200,
        per_cycle_probe_cap=2,
        max_unverified_age_hours=500.0,
        expiry_priority_floor=0.005,
    )

    m1 = _make_retrieved_memory(
        "Pending belief 1",
        metadata={"epistemic_state": "pending", "estimated_verification_cost": 120},
    )
    m2 = _make_retrieved_memory(
        "Pending belief 2",
        metadata={"epistemic_state": "pending", "estimated_verification_cost": 120},
    )
    stale_low = _make_retrieved_memory(
        "Ancient trivial rumor",
        metadata={"epistemic_state": "unverified", "estimated_verification_cost": 600},
    )
    stale_low.record.importance = 0.05
    stale_low.record.timestamp = now - timedelta(hours=900)

    plan = scheduler.schedule_cycle([m1, m2, stale_low], now=now)
    assert plan.tokens_allocated == 120
    assert plan.tokens_allocated <= plan.token_budget
    assert len(plan.scheduled) == 1
    assert len(plan.deferred_backlog) == 1
    assert plan.deferred_backlog[0]["reason"] == "token_budget_exhausted"
    assert str(stale_low.record.id) in plan.aged_to_expiry_ids
    assert stale_low.record.metadata["verification_aged_out"] is True


def test_item6_reask_success_rate_split_by_answered_wrong_vs_unanswered_by_threshold() -> None:
    """`metrics_report` splits `reask_success_rate` cleanly by `answered_wrong` vs `unanswered_by_threshold`."""
    scheduler = BudgetedVerificationScheduler()
    pending_mem = _make_retrieved_memory(
        "Comment 881 verification status",
        metadata={"epistemic_state": "pending"},
    )

    # 1 of 2 answered_wrong re-asks succeeds -> 0.5
    scheduler.record_outcome(
        "b-1",
        outcome="answered_wrong",
        prior_failure_mode="answered_wrong",
        tokens_spent=80,
    )
    scheduler.record_outcome(
        str(pending_mem.record.id),
        outcome="verified",
        prior_failure_mode="answered_wrong",
        tokens_spent=90,
        target_record=pending_mem,
    )

    # 3 of 4 unanswered_by_threshold re-asks succeed -> 0.75
    for idx, out in enumerate(("verified", "verified", "verified", "unanswered_by_threshold")):
        scheduler.record_outcome(
            f"b-th-{idx}",
            outcome=out,
            prior_failure_mode="unanswered_by_threshold",
            tokens_spent=60,
        )

    assert pending_mem.record.metadata["epistemic_state"] == "verified"
    assert len(pending_mem.record.metadata["verification_receipts"]) == 1

    metrics = scheduler.metrics_report()
    by_mode = metrics["reask_success_rate"]["by_failure_mode"]
    assert by_mode["answered_wrong"]["attempts"] == 2
    assert by_mode["answered_wrong"]["reask_success_rate"] == pytest.approx(0.5)
    assert by_mode["unanswered_by_threshold"]["attempts"] == 4
    assert by_mode["unanswered_by_threshold"]["reask_success_rate"] == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_item6_consolidation_worker_verification_scheduler_hook() -> None:
    """`ConsolidationWorker.consolidate` invokes `verification_scheduler` during micro-sleep."""
    scheduler = BudgetedVerificationScheduler(per_cycle_token_cap=150, per_cycle_probe_cap=5)
    ep1 = _make_retrieved_memory(
        "Pending claim A",
        metadata={"epistemic_state": "pending", "estimated_verification_cost": 100},
    ).record
    ep2 = _make_retrieved_memory(
        "Pending claim B",
        metadata={"epistemic_state": "unverified", "estimated_verification_cost": 100},
    ).record

    episodic_store = MagicMock()
    neocortical_store = MagicMock()
    neocortical_store.facts = MagicMock()

    worker = ConsolidationWorker(
        episodic_store=episodic_store,
        neocortical_store=neocortical_store,
        llm_client=None,
        verification_scheduler=scheduler,
    )
    worker.sampler = MagicMock()
    worker.sampler.sample = AsyncMock(return_value=[ep1, ep2])
    worker.clusterer = MagicMock()
    worker.clusterer.cluster = MagicMock(return_value=[])
    worker.extractor = MagicMock()
    worker.extractor.extract_from_clusters = AsyncMock(return_value=[])
    worker.extractor.recover_details = AsyncMock(return_value=[])
    worker.aligner = MagicMock()
    worker.aligner.align_batch = AsyncMock(return_value=[])
    worker.migrator = MagicMock()
    worker.migrator.semantic = MagicMock()
    worker.migrator.semantic.store_relations_batch = None
    from src.consolidation.migrator import MigrationResult

    worker.migrator.migrate = AsyncMock(return_value=MigrationResult(0, 0, 0, 0, []))

    report = await worker.consolidate("tenant-1", "user-1")
    assert report.verification_scheduled == 1
    assert report.verification_deferred == 1


# ---------------------------------------------------------------------------
# Item 7: version-pinned-evidence-pointers-source-revisions
# ---------------------------------------------------------------------------


def test_item7_version_pinned_pointer_detects_drift_and_recovers_historic_span() -> None:
    """Editing an external policy document flags `revision_drifted` while recovering historic v1 span."""
    registry = SourceRevisionRegistry()
    doc_v1 = "Header.\nRule 4.1: Expense reimbursements under $250 auto-approve.\nFooter."
    rev_v1 = registry.register_revision("doc:expense-policy", doc_v1)

    ptr = VersionPinnedPointer.pin_from_document(
        "doc:expense-policy",
        doc_v1,
        quoted_span="Rule 4.1: Expense reimbursements under $250 auto-approve.",
        locator="section:4.1",
    )
    assert ptr.source_revision_hash == rev_v1

    fresh = registry.resolve_pointer(ptr)
    assert fresh.status == "pinned_fresh"
    assert fresh.revision_drifted is False

    # External policy edits threshold to $100
    doc_v2 = "Header.\nRule 4.1: Expense reimbursements under $100 require VP signoff.\nFooter."
    rev_v2 = registry.register_revision("doc:expense-policy", doc_v2)
    assert rev_v2 != rev_v1

    drifted = registry.resolve_pointer(ptr)
    assert drifted.status == "revision_drifted"
    assert drifted.revision_drifted is True
    assert drifted.historic_span_recovered is True
    assert drifted.pinned_span == "Rule 4.1: Expense reimbursements under $250 auto-approve."


def test_item7_unrecoverable_evidence_when_historic_revision_absent_and_quote_invalid() -> None:
    """Missing historic revision with tampered/empty quote resolves to `evidence_unrecoverable`."""
    registry = SourceRevisionRegistry()
    registry.register_revision("doc:spec-9", "Current live specification v5.")

    bad_ptr = VersionPinnedPointer(
        source_id="doc:spec-9",
        source_revision_hash="deadbeef00112233",
        span_offset=(10, 40),
        quoted_span="",
        quoted_span_hash="ff00112233445566",
    )
    res = registry.resolve_pointer(bad_ptr)
    assert res.status == "evidence_unrecoverable"
    assert res.historic_span_recovered is False


def test_item7_provenance_pins_and_packet_builder_revision_drifted_marker() -> None:
    """`Provenance.evidence_pins` + `audit_record` surfaces `revision_drifted` in `MemoryPacketBuilder`."""
    registry = SourceRevisionRegistry()
    v1_text = "SLA Tier-1: P1 response within 30 minutes."
    rev1 = registry.register_revision("doc:sla", v1_text)
    ptr = VersionPinnedPointer.pin_from_document(
        "doc:sla", v1_text, quoted_span="P1 response within 30 minutes."
    )

    mem = _make_retrieved_memory("Tier-1 P1 SLA response window is 30 minutes.")
    mem.record.provenance = Provenance(
        source=MemorySource.USER_EXPLICIT,
        evidence_refs=["doc:sla"],
        source_revision_hash=rev1,
        evidence_pins=[ptr.to_dict()],
    )

    # Mutate external document
    registry.register_revision("doc:sla", "SLA Tier-1: P1 response within 15 minutes.")
    resolutions = registry.audit_record(mem)
    assert len(resolutions) == 1
    assert resolutions[0].status == "revision_drifted"
    assert get_serve_status_marker(mem) == "revision_drifted"

    builder = MemoryPacketBuilder()
    pkt = builder.build([mem], "What is the P1 SLA response time?")
    ctx = builder.to_llm_context(pkt, max_tokens=1200)
    assert "revision-drifted" in ctx


def test_item7_dual_surface_reachability_probe_flags_single_route_divergence() -> None:
    """Post-consolidation dual-surface probe requires >= 2 independent retrieval routes."""
    ok = check_dual_surface_reachability("mem-1", {"vector": True, "bm25": True, "ppr": False})
    assert ok["status"] == "surface_consistent"
    assert ok["surface_divergent"] is False

    bad = check_dual_surface_reachability("mem-2", {"vector": True, "bm25": False, "ppr": False})
    assert bad["status"] == "surface_divergent"
    assert bad["surface_divergent"] is True


# ---------------------------------------------------------------------------
# Item 8: evidence-span-bound-verification-records-verified
# ---------------------------------------------------------------------------


def test_item8_verified_promotion_requires_resolvable_source_ids_and_span_hash() -> None:
    """`promote_to_verified` requires resolvable `source_ids` + `span_hash`, else demotes to `unanchored_verified`."""
    store = EvidenceSpanStore()
    backed = _make_retrieved_memory("Database failover RTO is 45 seconds.")
    ok_res = store.promote_to_verified(
        backed,
        source_ids=["ep-rto-1"],
        span_text="Failover drill completed with RTO = 45 seconds.",
    )
    assert ok_res["promoted"] is True
    assert backed.record.metadata["epistemic_state"] == "verified"
    assert backed.record.metadata["span_verification_status"] == "span_verified"
    assert get_serve_status_marker(backed) == "verified_active"

    # Promotion without resolvable evidence span is demoted to unanchored_verified
    unbacked = _make_retrieved_memory("Unbacked green-check claim.")
    bad_res = store.promote_to_verified(unbacked, source_ids=[], span_hash="missing")
    assert bad_res["promoted"] is False
    assert unbacked.record.metadata["epistemic_state"] == "unanchored_verified"
    assert unbacked.record.metadata["advisory_only"] is True
    assert str(unbacked.record.id) in store.reverify_queue


def test_item8_recall_audit_demotes_stale_or_scalar_only_verified_claims() -> None:
    """`audit_recall_candidates` demotes scalar-only `'verified'` flags and stale span hashes."""
    store = EvidenceSpanStore()
    fresh_claim = _make_retrieved_memory("Canary error budget is 0.1%.")
    store.promote_to_verified(
        fresh_claim,
        source_ids=["ep-budget-1"],
        span_text="Approved canary error budget: 0.1%.",
    )

    stale_claim = _make_retrieved_memory("Staging freeze lifts Friday.")
    store.promote_to_verified(
        stale_claim,
        source_ids=["ep-freeze-2"],
        span_text="Staging freeze lifts Friday at 17:00 UTC.",
    )
    # Underlying evidence span changes -> stored span_hash is now stale
    store.register_span("ep-freeze-2", "Staging freeze extended indefinitely.")

    scalar_only = _make_retrieved_memory(
        "Legacy trust-once verified claim.",
        metadata={"epistemic_state": "verified"},
    )

    demoted = store.audit_recall_candidates([fresh_claim, stale_claim, scalar_only])
    demoted_ids = {d["claim_id"] for d in demoted}
    assert str(fresh_claim.record.id) not in demoted_ids
    assert str(stale_claim.record.id) in demoted_ids
    assert str(scalar_only.record.id) in demoted_ids
    assert get_serve_status_marker(fresh_claim) == "verified_active"
    assert get_serve_status_marker(stale_claim) == "unanchored_verified"
    assert get_serve_status_marker(scalar_only) == "unanchored_verified"


def test_item8_compaction_fidelity_span_hash_interoperability() -> None:
    """`EvidenceSpanBinding.from_metadata` binds seamlessly to `epistemic_fidelity` `span_hash`."""
    fidelity = evaluate_compaction_fidelity(
        ["Primary Redis cluster runs version 7.2."],
        "Primary Redis cluster runs version 7.2.",
        source_ids=["ep-redis-1"],
    )
    meta = {
        "epistemic_state": "verified",
        "compaction_lineage": fidelity["compaction_lineage"],
        "fidelity_watermark": fidelity["fidelity_watermark"],
    }
    binding = EvidenceSpanBinding.from_metadata(meta, claim_id="claim-redis")
    assert binding is not None
    assert binding.source_ids == ("ep-redis-1",)
    assert binding.span_hash == compute_span_hash("Primary Redis cluster runs version 7.2.")


def test_item8_packet_builder_and_reality_monitor_surface_unanchored_verified() -> None:
    """Unanchored verified constraints render advisory markers and update `CA1RealityMonitor`."""
    unanchored = _make_retrieved_memory(
        "Never run compaction during peak checkout window.",
        metadata={
            "epistemic_state": "verified",
            "require_span_bound_verification": True,
        },
    )
    unanchored.record.type = MemoryType.CONSTRAINT

    assert get_serve_status_marker(unanchored) == "unanchored_verified"

    builder = MemoryPacketBuilder()
    pkt = builder.build([unanchored], "Can we run compaction during peak checkout window?")
    typed = extract_typed_constraints(pkt)
    assert typed[0]["enforcement"] == "advisory"
    assert typed[0]["serve_status_marker"] == "unanchored_verified"

    ctx = builder.to_llm_context(pkt, max_tokens=1200)
    assert "unanchored-verified" in ctx

    verdict = CA1RealityMonitor.inspect(
        "What is the never-run policy during peak checkout?", [unanchored]
    )
    assert verdict.verification_status == "unanchored_verified"
    assert str(unanchored.record.id) in verdict.unanchored_verified_ids


# ---------------------------------------------------------------------------
# Item 9: clock-provenance-typed-anchors-stamps-carry-their
# ---------------------------------------------------------------------------


def test_item9_cross_scope_interval_subtraction_rejected_into_scope_violation() -> None:
    """Interval subtraction across distinct `scope_id`s is rejected and logged to `violation_ledger`."""
    t1 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 1, 10, 5, tzinfo=UTC)
    a1 = ClockAnchor(
        timestamp=t1,
        clock_id="ntp:eu-1",
        clock_source="ntp_synced",
        clock_tier=int(ClockTier.NTP_SYNCED),
        scope_id="cache:shard-a",
    )
    a2 = ClockAnchor(
        timestamp=t2,
        clock_id="ntp:eu-1",
        clock_source="ntp_synced",
        clock_tier=int(ClockTier.NTP_SYNCED),
        scope_id="cache:shard-b",
    )

    ledger: list[ScopeViolationRecord] = []
    res = compute_scoped_interval(a1, a2, violation_ledger=ledger)
    assert res.admissible is False
    assert res.duration_seconds is None
    assert res.scope_violation is not None
    assert len(ledger) == 1
    assert ledger[0].start_scope_id == "cache:shard-a"
    assert ledger[0].end_scope_id == "cache:shard-b"


def test_item9_heterogeneous_clock_tiers_emit_clock_mismatch_warning() -> None:
    """Same-scope anchors from different clock tiers compute duration with `clock_mismatch` warning."""
    t1 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 1, 12, 2, tzinfo=UTC)
    authority = ClockAnchor(
        timestamp=t1,
        clock_id="ledger:stripe",
        clock_source="external_authority",
        clock_tier=int(ClockTier.EXTERNAL_AUTHORITY),
        scope_id="order:991",
    )
    local_dev = ClockAnchor(
        timestamp=t2,
        clock_id="client:laptop-7",
        clock_source="local_monotonic",
        clock_tier=int(ClockTier.LOCAL_MONOTONIC),
        timezone="America/New_York",
        scope_id="order:991",
    )

    res = compute_scoped_interval(authority, local_dev)
    assert res.admissible is True
    assert res.duration_seconds == pytest.approx(120.0)
    assert res.clock_mismatch is True
    assert res.clock_mismatch_warning is not None
    assert "ledger:stripe" in res.clock_mismatch_warning
    assert "client:laptop-7" in res.clock_mismatch_warning


def test_item9_silence_vs_explicit_nil_absence_semantics() -> None:
    """`classify_absence_semantics` separates explicit nil samples from unreported silence windows."""
    t0 = datetime.now(UTC)
    obs = ClockAnchor(timestamp=t0, clock_id="c1")
    nil_anc = ClockAnchor(timestamp=t0, clock_id="c1", absence_semantics="explicit_nil")
    sil_anc = ClockAnchor(timestamp=t0, clock_id="c1", absence_semantics="no_data_reported")

    assert classify_absence_semantics(obs) == "observed_value"
    assert classify_absence_semantics(nil_anc) == "explicit_nil_at_known_time"
    assert classify_absence_semantics(sil_anc) == "unreported_silence_window"


def test_item9_temporal_engine_refuses_cross_scope_span_and_warns_on_clock_mismatch() -> None:
    """`HippocampalTimeCellEngine` blocks cross-scope span subtraction and surfaces clock mismatches."""
    t1 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)

    ep_a = _make_retrieved_memory(
        "Sampled queue depth = 0 on shard-a.",
        metadata={
            "event_date": "2026-11-01",
            **ClockAnchor(
                timestamp=t1,
                clock_id="ntp:node-1",
                clock_source="ntp_synced",
                clock_tier=int(ClockTier.NTP_SYNCED),
                scope_id="shard-a",
            ).to_metadata(),
        },
    )
    ep_b_cross = _make_retrieved_memory(
        "Sampled queue depth = 42 on shard-b.",
        metadata={
            "event_date": "2026-11-10",
            **ClockAnchor(
                timestamp=t2,
                clock_id="local:node-2",
                clock_source="local_monotonic",
                clock_tier=int(ClockTier.LOCAL_MONOTONIC),
                scope_id="shard-b",
            ).to_metadata(),
        },
    )

    cross_block = HippocampalTimeCellEngine.build_timeline_block([ep_a, ep_b_cross])
    assert "Overall span" not in cross_block
    assert "scope_violation" in cross_block
    assert "clock_mismatch" in cross_block

    # Same scope, different clocks -> Overall span rendered WITH clock warning
    ep_a2 = _make_retrieved_memory(
        "Sampled queue depth = 15 on shard-a.",
        metadata={
            "event_date": "2026-11-10",
            **ClockAnchor(
                timestamp=t2,
                clock_id="local:node-2",
                clock_source="local_monotonic",
                clock_tier=int(ClockTier.LOCAL_MONOTONIC),
                scope_id="shard-a",
            ).to_metadata(),
        },
    )
    same_scope_block = HippocampalTimeCellEngine.build_timeline_block([ep_a, ep_a2])
    assert "Overall span" in same_scope_block
    assert "9 days" in same_scope_block
    assert "clock_mismatch" in same_scope_block


# ---------------------------------------------------------------------------
# Item 10: generation-fenced-consolidation-writes-run
# ---------------------------------------------------------------------------


def test_item10_generation_fence_cas_voids_stale_run_after_cancel_or_rollback() -> None:
    """Bumping generation on cancel/rollback voids late commits from the dead run via CAS."""
    fence = ConsolidationGenerationFence()
    lease_old = fence.begin_run("tenant-1", run_id="run-cancelled")
    assert lease_old.generation == 1

    new_gen = fence.bump_on_cancel_or_rollback(
        "tenant-1",
        reason="worker_cancelled",
        cancelled_run_id=lease_old.run_id,
    )
    assert new_gen == 2

    ok_old, receipt = fence.validate_commit(
        "tenant-1",
        lease_old.generation,
        run_id=lease_old.run_id,
        operation="semantic_promotion",
    )
    assert ok_old is False
    assert receipt is not None
    assert receipt.reason == "stale_generation"
    assert receipt.attempted_generation == 1
    assert receipt.current_generation == 2

    lease_new = fence.begin_run("tenant-1", run_id="run-fresh")
    ok_new, receipt_new = fence.validate_commit("tenant-1", lease_new.generation)
    assert ok_new is True
    assert receipt_new is None


def test_item10_runs_liveness_distinguishes_fenced_empty_from_quiet_cycles() -> None:
    """`record_cycle_outcome` advances `runs_liveness` and separates `fenced_empty` from `quiet`."""
    fence = ConsolidationGenerationFence()
    gen1 = fence.current_generation("tenant-1")

    quiet_rec = fence.record_cycle_outcome(
        "tenant-1",
        run_id="run-q1",
        run_generation=gen1,
        committed_writes=0,
        voided_writes=0,
    )
    assert quiet_rec.cycle_state == "quiet"
    assert quiet_rec.liveness_token == 1
    assert fence.liveness_report("tenant-1")["consecutive_quiet_cycles"] == 1

    fence.bump_on_cancel_or_rollback("tenant-1", reason="rollback")
    fenced_rec = fence.record_cycle_outcome(
        "tenant-1",
        run_id="run-stale",
        run_generation=gen1,
        committed_writes=0,
        voided_writes=2,
    )
    assert fenced_rec.cycle_state == "fenced_empty"
    assert fenced_rec.liveness_token == 2
    report = fence.liveness_report("tenant-1")
    assert report["last_cycle_state"] == "fenced_empty"
    assert report["consecutive_quiet_cycles"] == 0


@pytest.mark.asyncio
async def test_item10_consolidation_migrator_voids_late_flushed_promotions() -> None:
    """`ConsolidationMigrator` voids stale-generation promotions at commit point with zero mutation."""
    fence = ConsolidationGenerationFence()
    lease = fence.begin_run("tenant-1", run_id="run-late")

    neocortical = MagicMock()
    neocortical.store_fact = AsyncMock()
    episodic = MagicMock()
    episodic.get_by_id = AsyncMock()
    episodic.update = AsyncMock()

    migrator = ConsolidationMigrator(neocortical, episodic, generation_fence=fence)
    alignment = AlignmentResult(
        gist=ExtractedGist(
            text="Stale belief superseded by newer run",
            gist_type="fact",
            confidence=0.85,
            supporting_episode_ids=[str(uuid4())],
        )
    )

    # Cancel run before queued migration flushes
    fence.bump_on_cancel_or_rollback("tenant-1", cancelled_run_id=lease.run_id)

    res = await migrator.migrate(
        "tenant-1",
        [alignment],
        run_generation=lease.generation,
        run_id=lease.run_id,
    )
    assert res.facts_created == 0
    assert res.facts_updated == 0
    assert res.episodes_marked == 0
    assert res.fenced_voided == 1
    assert res.cycle_state == "fenced_empty"
    assert res.stale_receipts[0]["reason"] == "stale_generation"
    assert neocortical.store_fact.await_count == 0
    assert episodic.update.await_count == 0


@pytest.mark.asyncio
async def test_item10_consolidation_migrator_commits_active_gen_and_reports_quiet() -> None:
    """Active-generation migration commits facts (`committed`) and empty runs report `quiet`."""
    fence = ConsolidationGenerationFence()
    neocortical = MagicMock()
    neocortical.store_fact = AsyncMock()
    episodic = MagicMock()
    episodic.get_by_id = AsyncMock(return_value=None)

    migrator = ConsolidationMigrator(neocortical, episodic, generation_fence=fence)
    lease = fence.begin_run("tenant-1", run_id="run-ok")

    empty_res = await migrator.migrate(
        "tenant-1", [], run_generation=lease.generation, run_id="run-empty"
    )
    assert empty_res.cycle_state == "quiet"

    alignment = AlignmentResult(
        gist=ExtractedGist(
            text="User prefers dark mode IDE theme",
            gist_type="preference",
            confidence=0.9,
            supporting_episode_ids=[],
        )
    )
    ok_res = await migrator.migrate(
        "tenant-1",
        [alignment],
        run_generation=lease.generation,
        run_id=lease.run_id,
    )
    assert ok_res.facts_created == 1
    assert ok_res.fenced_voided == 0
    assert ok_res.cycle_state == "committed"
    assert neocortical.store_fact.await_count == 1


# ---------------------------------------------------------------------------
# Item 11: cohort-level-aggregate-memory-tiers-promote-repeated
# ---------------------------------------------------------------------------


def test_item11_cohort_aggregate_requires_three_distinct_entities() -> None:
    """Same-entity repeats never promote; >= 3 distinct entities synthesize a `CohortAggregate`."""
    engine = CohortAggregateEngine(min_distinct_entities=3)
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)

    # 3 repeats from Alice alone -> support is still 1 distinct entity -> no aggregate
    for idx in range(3):
        agg = engine.ingest_observation(
            "tenant-1",
            cohort_key="street:oak-ave",
            entity_id="contact:alice",
            attribute="parking_permit_delay",
            episode_id=f"ep-a{idx}",
            observed_at=t0,
        )
        assert agg is None

    # 2nd distinct entity (Bob) -> still below threshold 3
    assert (
        engine.ingest_observation(
            "tenant-1",
            cohort_key="street:oak-ave",
            entity_id="contact:bob",
            attribute="parking_permit_delay",
            episode_id="ep-b1",
            observed_at=t0,
        )
        is None
    )
    pre_q = engine.query_cohort("tenant-1", "street:oak-ave", now=t0)
    assert pre_q.served_from_tier == "per_entity_fallback"
    assert "ep-b1" in pre_q.fallback_episode_ids

    # 3rd distinct entity (Carol) -> promotes to support-counted CohortAggregate!
    promoted = engine.ingest_observation(
        "tenant-1",
        cohort_key="street:oak-ave",
        entity_id="contact:carol",
        attribute="parking_permit_delay",
        episode_id="ep-c1",
        observed_at=t0,
    )
    assert promoted is not None
    assert promoted.support_count == 3
    assert promoted.corroborating_entities == (
        "contact:alice",
        "contact:bob",
        "contact:carol",
    )

    post_q = engine.query_cohort("tenant-1", "street:oak-ave", now=t0)
    assert post_q.served_from_tier == "cohort_aggregate"
    assert len(post_q.aggregates) == 1
    assert post_q.ppr_prior_entities == (
        "contact:alice",
        "contact:bob",
        "contact:carol",
    )


def test_item11_corroboration_confidence_and_staleness_decay_back_to_episodes() -> None:
    """Stale cohort aggregates decay below floor and demote back to per-entity episodes."""
    t0 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    engine = CohortAggregateEngine(
        min_distinct_entities=3,
        decay_tau_hours=48.0,
        demotion_confidence_floor=0.35,
    )
    for ent in ("c1", "c2", "c3"):
        agg3 = engine.ingest_observation(
            "tenant-1",
            cohort_key="segment:smb",
            entity_id=ent,
            attribute="onboarding_friction",
            episode_id=f"ep-{ent}",
            observed_at=t0,
        )
    assert agg3 is not None
    conf_3 = agg3.compute_confidence(now=t0)

    agg4 = engine.ingest_observation(
        "tenant-1",
        cohort_key="segment:smb",
        entity_id="c4",
        attribute="onboarding_friction",
        episode_id="ep-c4",
        observed_at=t0,
    )
    assert agg4 is not None
    assert agg4.compute_confidence(now=t0) > conf_3

    # Advance 200 hours (~4.1x tau) -> confidence decays below 0.35 -> demotes to episodes
    stale_now = t0 + timedelta(hours=200)
    demoted = engine.apply_decay_cycle("tenant-1", now=stale_now)
    assert len(demoted) == 1
    assert demoted[0].status == "demoted_to_episodes"

    q_stale = engine.query_cohort("tenant-1", "segment:smb", now=stale_now)
    assert q_stale.served_from_tier == "per_entity_fallback"
    assert len(q_stale.fallback_episode_ids) == 4


def test_item11_cohort_first_lookup_filters_by_attribute_query() -> None:
    """Cohort-first query serves promoted attributes from group tier and unpromoted via fallback."""
    t0 = datetime.now(UTC)
    engine = CohortAggregateEngine(min_distinct_entities=3)
    for ent in ("eng-1", "eng-2", "eng-3"):
        engine.ingest_observation(
            "tenant-1",
            cohort_key="company:acme",
            entity_id=ent,
            attribute="sso_saml_blocker",
            episode_id=f"ep-sso-{ent}",
            observed_at=t0,
        )
    engine.ingest_observation(
        "tenant-1",
        cohort_key="company:acme",
        entity_id="fin-1",
        attribute="custom_invoice_po",
        episode_id="ep-po-1",
        observed_at=t0,
    )

    sso_res = engine.query_cohort("tenant-1", "company:acme", attribute_query="sso", now=t0)
    assert sso_res.served_from_tier == "cohort_aggregate"
    assert sso_res.aggregates[0].attribute == "sso_saml_blocker"

    po_res = engine.query_cohort("tenant-1", "company:acme", attribute_query="invoice", now=t0)
    assert po_res.served_from_tier == "per_entity_fallback"
    assert po_res.fallback_episode_ids == ("ep-po-1",)


@pytest.mark.asyncio
async def test_item11_cortical_hypergraph_materializes_cohort_engrams_for_ppr() -> None:
    """`CorticalHypergraphEngine.promote_cohort_aggregates` wires cohort nodes into CA3 PPR."""
    hg = CorticalHypergraphEngine()
    now = datetime.now(UTC)
    records = [
        _make_retrieved_memory(
            f"Contact {i} on zip:94107 reported severe fiber_latency.",
            metadata={
                "cohort_key": "zip:94107",
                "cohort_attribute": "fiber_latency",
                "entity_id": f"contact-{i}",
            },
        )
        for i in range(1, 4)
    ]

    promoted = await hg.promote_cohort_aggregates("tenant-1", records, now=now)
    assert len(promoted) == 1
    assert promoted[0].support_count == 3

    cohort_hit = hg.query_cohort_first("tenant-1", "zip:94107", attribute_query="fiber", now=now)
    assert cohort_hit.served_from_tier == "cohort_aggregate"

    ranked_eps, ranked_engrams = await hg.spreading_activation(
        "tenant-1",
        "What fiber_latency issue affects zip:94107?",
        seed_entities=["cohort:zip:94107"],
    )
    assert len(ranked_engrams) >= 1
    retrieved_ep_ids = {ep_id for ep_id, _score in ranked_eps}
    for r in records:
        assert str(r.record.id) in retrieved_ep_ids
