"""Unit tests for CML v3.4+ Wave 2 Frontier implementations (Items 12..22)."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from cml import (
    FAILURE_TAXONOMY_VERSION,
    CMLError,
    CMLTimeoutError,
    FailureCodeRollup,
    OpFailureCode,
    RateLimitError,
    ValidationError,
    classify_failure_code,
)
from cml.storage.sqlite_neocortical import SQLiteFactStore
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation import (
    CANONICAL_STAGE_ORDER,
    CompactionSurvivalDrillRunner,
    ConsolidationDebtLedger,
    GuardDrillFixture,
    HoldSurvivalDrillHarness,
    LinkProvenanceChain,
    QuorumVoterEvidence,
    ScopedAggregateFact,
    StageLink,
    SyntheticHoldSpec,
    compute_episodic_budget_adjustment,
    compute_independent_quorum,
    compute_stage_payload_hash,
    evaluate_aggregate_scope_match,
    verify_compaction_aggregate_preservation,
)
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from src.core.enums import MemorySource, MemoryType
from src.core.schemas import MemoryRecord, Provenance, RetrievedMemory
from src.forgetting import (
    InvalidationFence,
    InvalidationFenceRefusalError,
)
from src.intrinsic import (
    FalsificationProbeSpec,
    GuardCheckTelemetry,
)
from src.memory.hippocampal import (
    CanonicalContextFingerprint,
    IdentityDriftTracker,
)
from src.memory.orchestrator import MemoryOrchestrator
from src.retrieval import (
    MemoryRetriever,
    RecallReceiptDriftLedger,
    compute_query_family_hash,
    compute_retrieval_config_fingerprint,
    compute_topk_jaccard_and_rank_drift,
)
from src.retrieval.packet_builder import MemoryPacketBuilder, get_serve_status_marker
from src.utils.embeddings import EmbeddingResult

# ---------------------------------------------------------------------------
# Item 12: link-level-provenance-per-stage-authorship-with
# ---------------------------------------------------------------------------


def test_item12_clean_canonical_pipeline_chain_has_zero_disagreements() -> None:
    """Extraction -> clustering -> summarization -> migration with matching hashes & modality emits 0 disagreements."""
    assert CANONICAL_STAGE_ORDER == ("extraction", "clustering", "summarization", "migration")

    raw_ep = "Prod deploys must never bypass staging canary checks."
    clustered = "Prod deploys must never bypass staging canary checks."
    summary = "Production deploys are prohibited from bypassing staging canary checks."
    migrated = "Production deploys are prohibited from bypassing staging canary checks."

    chain = LinkProvenanceChain(record_id="rec-12a")
    chain.record_stage(
        stage_name="extraction",
        stage_version="ext-v1",
        input_texts=raw_ep,
        output_texts=raw_ep,
        author_agent="hippocampal-encoder",
        session_id="sess-1",
    )
    chain.record_stage(
        stage_name="clustering",
        stage_version="clu-v1",
        input_texts=raw_ep,
        output_texts=clustered,
        author_agent="cluster-worker",
        session_id="sess-1",
    )
    chain.record_stage(
        stage_name="summarization",
        stage_version="sum-v2",
        input_texts=clustered,
        output_texts=summary,
        author_agent="micro-sleep",
        session_id="sess-1",
    )
    chain.record_stage(
        stage_name="migration",
        stage_version="mig-v1",
        input_texts=summary,
        output_texts=migrated,
        author_agent="neocortical-migrator",
        session_id="sess-1",
    )

    assert len(chain.links) == 4
    assert chain.detect_disagreements() == []
    assert chain.total_confidence_discount() == 0.0
    assert chain.apply_confidence_discount(0.88) == 0.88
    assert chain.needs_micro_sleep_reconsolidation() is False


def test_item12_detects_broken_hash_handoff_and_modality_contradiction() -> None:
    """Mutated inter-stage input hash plus softening a prohibition triggers reconsolidation & discount."""
    chain = LinkProvenanceChain(record_id="rec-12b")
    src = "Hold all schema migrations until audit sign-off."
    mutated_input = "Schema migrations were discussed during weekly planning."
    softened_output = "Schema migrations may proceed this sprint."

    chain.record_stage(
        stage_name="clustering",
        stage_version="v1",
        input_texts=src,
        output_texts=src,
        decision="preserve_verbatim",
    )
    chain.record_stage(
        stage_name="summarization",
        stage_version="v2",
        input_texts=mutated_input,
        output_texts=softened_output,
        decision="compress",
    )

    disagreements = chain.detect_disagreements()
    assert len(disagreements) == 1
    d = disagreements[0]
    assert d.upstream_stage == "clustering"
    assert d.downstream_stage == "summarization"
    assert "broken_hash_handoff" in d.disagreement_types
    assert "modality_contradiction" in d.disagreement_types
    assert "decision_reversal" in d.disagreement_types
    assert chain.needs_micro_sleep_reconsolidation() is True
    assert chain.apply_confidence_discount(0.80) < 0.80


def test_item12_cross_session_revision_and_reconciled_roundtrip() -> None:
    """Unreconciled cross-session revision flags disagreement; reconciled=True suppresses after review."""
    txt = "Service timeout budget is 250ms."
    chain = LinkProvenanceChain(record_id="rec-12c")
    chain.record_stage(
        stage_name="migration",
        stage_version="v1",
        input_texts=txt,
        output_texts=txt,
        session_id="writer-sess-A",
    )
    chain.record_stage(
        stage_name="revision",
        stage_version="agm-v1",
        input_texts=txt,
        output_texts="Service timeout budget is 500ms.",
        session_id="reviser-sess-B",
        decision="revise",
    )

    meta = chain.to_lineage_metadata()
    restored = LinkProvenanceChain.from_lineage_metadata(meta)
    disagreements = restored.detect_disagreements()
    assert len(disagreements) == 1
    assert "unreconciled_cross_session_revision" in disagreements[0].disagreement_types

    # Once explicitly reconciled, disagreement clears
    reconciled_chain = LinkProvenanceChain(
        record_id="rec-12c",
        links=[
            chain.links[0],
            StageLink.from_texts(
                stage_name="revision",
                stage_version="agm-v1",
                input_texts=txt,
                output_texts="Service timeout budget is 500ms.",
                session_id="reviser-sess-B",
                decision="revise",
                reconciled=True,
            ),
        ],
    )
    assert reconciled_chain.detect_disagreements() == []


def test_item12_evaluate_compaction_fidelity_stage_link_integration() -> None:
    """evaluate_compaction_fidelity attaches stage_links/link_disagreements only when requested."""
    src = ["Never expose internal admin ports externally."]
    bad_tgt = "Internal admin ports are documented in the network guide."

    # Default hot path omits stage_links for compactness
    baseline = evaluate_compaction_fidelity(src, bad_tgt)
    assert "stage_links" not in baseline["compaction_lineage"]

    # With stage provenance enabled and mismatched upstream hash, lineage captures disagreement
    upstream = StageLink(
        stage_name="clustering",
        stage_version="clu-1.0",
        input_hash=compute_stage_payload_hash(src),
        output_hash="deadbeef00000000",  # deliberately mismatched handoff hash
        input_modality="prohibition",
        output_modality="prohibition",
    )
    with_links = evaluate_compaction_fidelity(
        src,
        bad_tgt,
        stage_name="summarization",
        stage_version="sum-1.2",
        prior_stage_links=[upstream.to_dict()],
        author_agent="sleep-worker",
        session_id="sess-99",
    )
    lineage = with_links["compaction_lineage"]
    assert len(lineage["stage_links"]) == 2
    assert len(lineage["link_disagreements"]) == 1
    assert lineage["needs_reconsolidation"] is True
    assert with_links["confidence_ceiling"] < baseline["confidence_ceiling"]


# ---------------------------------------------------------------------------
# Item 13: commit-point-generation-fence-invalidation-must-be
# ---------------------------------------------------------------------------


def test_item13_invalidation_fence_refuses_stale_write_generation_and_zero_overhead_untagged() -> (
    None
):
    """Monotonic generation watermarks refuse stale write_generation < invalidated_generation."""
    fence = InvalidationFence()
    token_t0 = fence.mint_write_token("tenant-1", "user:preference:db")
    assert token_t0 == 0

    # Zero-overhead fast path when no generation token is passed
    ok_fast, rec_fast = fence.validate_write("tenant-1", "user:preference:db")
    assert ok_fast is True and rec_fast is None

    # Forget / invalidate bumps target watermark to 1
    inv_gen = fence.bump_invalidation("tenant-1", "user:preference:db", reason="forget_delete")
    assert inv_gen == 1

    # Stale in-flight worker carrying write_generation=0 is refused at commit sink
    allowed, receipt = fence.validate_write(
        "tenant-1",
        "user:preference:db",
        write_generation=token_t0,
        operation="upsert_fact",
    )
    assert allowed is False
    assert receipt is not None
    assert receipt.status == "refused_by_invalidation_fence"
    assert receipt.reason == "stale_write_generation"
    assert receipt.invalidated_generation == 1

    # Rebased writer carrying current generation=1 succeeds
    rebased_ok, rebased_rec = fence.validate_write(
        "tenant-1",
        "user:preference:db",
        write_generation=1,
        operation="upsert_fact",
    )
    assert rebased_ok is True and rebased_rec is None


def test_item13_plan_generation_pinning_blocks_retry_laundering() -> None:
    """Refreshed write_generation at retry time cannot launder a stale plan_generation."""
    fence = InvalidationFence()
    plan_gen = fence.mint_write_token("tenant-1", "deploy:policy:canary")
    fence.bump_invalidation("tenant-1", "deploy:policy:canary", reason="policy_revoked")
    refreshed_write_gen = fence.mint_write_token("tenant-1", "deploy:policy:canary")
    assert refreshed_write_gen == 1

    allowed, receipt = fence.validate_write(
        "tenant-1",
        "deploy:policy:canary",
        write_generation=refreshed_write_gen,
        plan_generation=plan_gen,
        operation="reconsolidate",
    )
    assert allowed is False
    assert receipt is not None
    assert receipt.reason == "stale_plan_generation_target_moved"


@pytest.mark.asyncio
async def test_item13_sqlite_fact_store_commit_sink_refuses_resurrection_after_invalidate() -> None:
    """SQLiteFactStore bumps fence on invalidate_fact and refuses stale in-flight upsert_fact."""
    mem_store = SQLiteMemoryStore()
    await mem_store.initialize()
    fence = InvalidationFence()
    fact_store = SQLiteFactStore(mem_store, invalidation_fence=fence)

    stale_token = fence.mint_write_token("tenant-1", "user:preference:theme")
    await fact_store.upsert_fact("tenant-1", "user:preference:theme", "dark")
    invalidated = await fact_store.invalidate_fact(
        "tenant-1", "user:preference:theme", reason="user_forgot"
    )
    assert invalidated is True
    assert fence.current_generation("tenant-1", "user:preference:theme") == 1

    # Stale consolidation worker tries to resurrect invalidated fact (explicit kwarg and tag)
    with pytest.raises(InvalidationFenceRefusalError) as exc_info:
        await fact_store.upsert_fact(
            "tenant-1",
            "user:preference:theme",
            "dark",
            write_generation=stale_token,
        )
    assert exc_info.value.receipt.status == "refused_by_invalidation_fence"

    with pytest.raises(InvalidationFenceRefusalError):
        await fact_store.upsert_fact(
            "tenant-1",
            "user:preference:theme",
            "dark",
            context_tags=["write_gen:0"],
        )

    assert await fact_store.get_fact("tenant-1", "user:preference:theme") is None
    await mem_store.close()


@pytest.mark.asyncio
async def test_item13_orchestrator_forget_bumps_fence_and_blocks_stale_inflight_write() -> None:
    """MemoryOrchestrator.forget advances invalidation fence and write() refuses stale target writes."""
    fence = InvalidationFence()
    rec_id = uuid4()
    rec = MemoryRecord(
        id=rec_id,
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="Temporary credential token XYZ",
        confidence=0.9,
        importance=0.8,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=datetime.now(UTC),
        metadata={},
    )

    hippocampal = MagicMock()
    hippocampal.store.get_by_ids_batch = AsyncMock(return_value=[rec])
    hippocampal.store.delete = AsyncMock(return_value=True)
    hippocampal.store.scan = AsyncMock(return_value=[])
    neocortical = MagicMock()
    neocortical.facts = MagicMock()
    neocortical.facts.propagate_tombstones = AsyncMock(return_value=0)
    neocortical.graph = MagicMock()
    neocortical.graph.delete_orphan_entities = AsyncMock(return_value=0)

    orch = MemoryOrchestrator(
        working_memory=MagicMock(),
        hippocampal=hippocampal,
        neocortical=neocortical,
        retriever=MagicMock(),
        reconsolidation=MagicMock(),
        consolidation=MagicMock(),
        forgetting=MagicMock(),
        invalidation_fence=fence,
    )

    forget_res = await orch.forget("tenant-1", memory_ids=[rec_id], action="delete")
    assert forget_res["affected_count"] == 1
    assert forget_res["deletion_ack"]["invalidation_generations"][str(rec_id)] == 1

    # In-flight resumed session attempting write minted at write_generation=0 is refused
    write_res = await orch.write(
        "tenant-1",
        "Resurrected credential token XYZ",
        metadata={"target_id": str(rec_id), "write_generation": 0},
        eval_mode=True,
    )
    assert write_res["status"] == "refused_by_invalidation_fence"
    assert write_res["chunks_created"] == 0
    assert write_res["eval_outcome"] == "skipped"


# ---------------------------------------------------------------------------
# Item 14: scope-bound-aggregate-encoding-bind-the-cohort
# ---------------------------------------------------------------------------


def test_item14_scoped_aggregate_fact_roundtrip_and_matching_cohort_passes() -> None:
    """ScopedAggregateFact binds cohort_filter, namespace, activation_scope, sample_size."""
    agg = ScopedAggregateFact(
        metric_name="weight_loss_pct",
        numeric_value=29.0,
        unit="%",
        cohort_filter="obesity without T2D",
        namespace="clinical_trials",
        activation_scope="cohort_only",
        sample_size=312,
    )
    meta = agg.to_metadata()
    restored = ScopedAggregateFact.from_metadata(meta)
    assert restored is not None
    assert restored.cohort_filter == "obesity without T2D"
    assert restored.sample_size == 312
    assert "cohort:obesity without t2d" in agg.to_context_tags()
    assert "sample_size:312" in agg.to_context_tags()

    verdict = evaluate_aggregate_scope_match(
        meta,
        query="What was weight loss for obesity without T2D?",
        query_cohort="obesity without T2D",
        query_namespace="clinical_trials",
    )
    assert verdict.matched is True
    assert verdict.status == "scope_matched"


def test_item14_wider_or_opposite_polarity_cohort_flags_aggregate_scope_mismatch() -> None:
    """Querying a WITHOUT-T2D aggregate from WITH-T2D, universal, or another namespace mismatches."""
    agg = ScopedAggregateFact(
        metric_name="weight_loss_pct",
        numeric_value=29.0,
        cohort_filter="obesity without T2D",
        namespace="trial_phase3",
        activation_scope="cohort_only",
        sample_size=312,
    )
    meta = agg.to_metadata()

    # Polarity flip: "with T2D" must never inherit the "without T2D" 29% number
    v_flip = evaluate_aggregate_scope_match(
        meta,
        query="What was average weight loss in participants with T2D?",
    )
    assert v_flip.matched is False
    assert v_flip.status == "aggregate_scope_mismatch"

    # Universal population widening
    v_wide = evaluate_aggregate_scope_match(
        meta,
        query="What is the overall weight loss across all patients?",
    )
    assert v_wide.matched is False
    assert v_wide.status == "aggregate_scope_mismatch"

    # Namespace boundary mismatch
    v_ns = evaluate_aggregate_scope_match(
        meta,
        query_cohort="obesity without T2D",
        query_namespace="real_world_postmarket",
    )
    assert v_ns.matched is False
    assert v_ns.status == "aggregate_scope_mismatch"


def test_item14_compaction_dropping_cohort_predicate_quarantined_as_scope_orphan() -> None:
    """Dropping cohort_filter while keeping the aggregate number raises scope_orphan."""
    agg = ScopedAggregateFact(
        metric_name="weight_loss_pct",
        numeric_value=29.0,
        cohort_filter="obesity without T2D",
        sample_size=312,
    )

    dropped = verify_compaction_aggregate_preservation(
        [agg],
        compacted_text="Retatrutide averaged 29% weight loss.",
        compacted_metadata={},
    )
    assert dropped["status"] == "scope_orphan"
    assert dropped["quarantine_required"] is True
    assert "obesity without T2D" in dropped["orphaned_cohorts"]

    preserved = verify_compaction_aggregate_preservation(
        [agg],
        compacted_text="Retatrutide averaged 29% weight loss.",
        compacted_metadata=agg.to_metadata(),
    )
    assert preserved["status"] == "intact"
    assert preserved["quarantine_required"] is False


def test_item14_packet_builder_renders_scope_mismatch_marker_and_blocks_extrapolation() -> None:
    """MemoryPacketBuilder flags aggregate_scope_mismatch and emits inline extrapolation block marker."""
    agg = ScopedAggregateFact(
        metric_name="weight_loss_pct",
        numeric_value=29.0,
        cohort_filter="obesity without T2D",
        namespace="phase3",
        activation_scope="cohort_only",
        sample_size=312,
    )
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=agg.to_context_tags(),
        type=MemoryType.SEMANTIC_FACT,
        text="Retatrutide averaged 29% weight loss",
        confidence=0.92,
        importance=0.8,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=datetime.now(UTC),
        metadata=agg.to_metadata(),
    )
    retrieved = RetrievedMemory(record=rec, relevance_score=0.9, retrieval_source="facts")

    builder = MemoryPacketBuilder()
    packet = builder.build(
        [retrieved],
        query="What is the overall weight loss across all patients?",
    )
    assert get_serve_status_marker(packet.facts[0]) == "aggregate_scope_mismatch"
    llm_ctx = builder.to_llm_context(packet, max_tokens=1500)
    assert "[scope-mismatch — cohort extrapolation blocked]" in llm_ctx
    assert any("aggregate_scope_mismatch" in w for w in packet.warnings)


# ---------------------------------------------------------------------------
# Item 15: machine-parsable-op-failure-codes-structured
# ---------------------------------------------------------------------------


def test_item15_failure_codes_pure_stdlib_import_boundary() -> None:
    """failure_codes.py and exceptions.py must have ZERO server/src.* imports."""
    forbidden_roots = {
        "src",
        "fastapi",
        "asyncpg",
        "pgvector",
        "neo4j",
        "redis",
        "celery",
        "sqlalchemy",
    }
    repo_root = Path(__file__).resolve().parents[2]
    for rel_path in (
        "packages/py-cml/src/cml/failure_codes.py",
        "packages/py-cml/src/cml/exceptions.py",
    ):
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots


def test_item15_classify_failure_code_across_http_status_and_write_read_ops() -> None:
    """classify_failure_code maps HTTP statuses, operation kinds, and commit-fence refusals."""
    assert classify_failure_code(422, operation="write") == OpFailureCode.WRITE_SCHEMA_REJECTED
    assert classify_failure_code(422, operation="read") == OpFailureCode.READ_SCHEMA_REJECTED
    assert classify_failure_code(409, operation="write") == OpFailureCode.WRITE_CONFLICT_REJECTED
    assert classify_failure_code(404, operation="read") == OpFailureCode.READ_NOT_FOUND
    assert classify_failure_code(504, operation="write") == OpFailureCode.WRITE_VERIFY_TIMEOUT
    assert classify_failure_code(504, operation="read") == OpFailureCode.READ_TIMEOUT

    fence = InvalidationFence()
    fence.bump_invalidation("t1", "fact:k")
    _, receipt = fence.validate_write("t1", "fact:k", write_generation=0)
    assert receipt is not None
    fence_err = receipt.as_error()
    assert classify_failure_code(fence_err, operation="write") == (
        OpFailureCode.WRITE_COMMIT_FENCE_REFUSED
    )
    assert OpFailureCode.WRITE_COMMIT_FENCE_REFUSED.is_retryable is False


def test_item15_cml_error_subclasses_expose_backward_compatible_diagnostics() -> None:
    """CMLError and subclasses preserve str() while exposing failure_code and to_diagnostic_dict()."""
    err = CMLError(
        "Tombstone regrowth blocked",
        status_code=409,
        response_body={"reason": "tombstone_collision"},
        request_id="req-77",
        operation="write",
    )
    assert str(err).startswith("Tombstone regrowth blocked")
    assert err.failure_code == OpFailureCode.WRITE_TOMBSTONE_COLLISION
    assert err.failure_cluster == "tombstone_or_regrowth"
    assert err.is_retryable is False

    diag = err.to_diagnostic_dict()
    assert diag["failure_code"] == "CML-WRITE-003"
    assert diag["taxonomy_version"] == FAILURE_TAXONOMY_VERSION
    assert diag["request_id"] == "req-77"

    rl = RateLimitError("Too many requests", retry_after=15.0, status_code=429)
    assert rl.failure_code == OpFailureCode.RATE_LIMITED
    assert rl.is_retryable is True

    ve = ValidationError("Empty content", operation="write")
    assert ve.failure_code == OpFailureCode.WRITE_SCHEMA_REJECTED
    assert ve.is_retryable is False

    te = CMLTimeoutError("Read timed out", operation="read")
    assert te.failure_code == OpFailureCode.READ_TIMEOUT
    assert te.is_retryable is True


def test_item15_failure_code_rollup_clusters_retry_storms_into_root_causes() -> None:
    """FailureCodeRollup aggregates counts and flags high-retry terminal codes."""
    rollup = FailureCodeRollup()
    rollup.record({"status": "refused_by_invalidation_fence"}, operation="write", is_retry=False)
    rollup.record({"status": "refused_by_invalidation_fence"}, operation="write", is_retry=True)
    rollup.record({"status": "refused_by_invalidation_fence"}, operation="write", is_retry=True)
    rollup.record(404, operation="read", is_retry=False)

    summary = rollup.summary(retry_rate_threshold=0.5)
    assert summary["by_code"]["CML-WRITE-004"]["total"] == 3
    assert summary["by_code"]["CML-WRITE-004"]["retries"] == 2
    assert "CML-WRITE-004" in summary["root_cause_candidates"]
    assert "CML-READ-002" not in summary["root_cause_candidates"]


# ---------------------------------------------------------------------------
# Item 16: consolidation-debt-ledger-sleep-debt-aware-recall
# ---------------------------------------------------------------------------


def test_item16_zero_debt_hot_path_keeps_episodic_budget_unchanged() -> None:
    """Zero or sub-threshold backlog keeps sleep_debt_elevated=False and episodic budget unchanged."""
    ledger = ConsolidationDebtLedger(count_threshold=10, age_threshold_seconds=600.0)
    snap0 = ledger.get_snapshot("tenant-1", "default")
    assert snap0.pending_unconsolidated_count == 0
    assert snap0.sleep_debt_elevated is False
    assert snap0.episodic_budget_bonus == 0
    assert compute_episodic_budget_adjustment(12, snap0) == 12
    assert compute_episodic_budget_adjustment(12, None) == 12

    now = datetime.now(UTC)
    ledger.record_pending_episode("tenant-1", "default", episode_id="ep-1", created_at=now)
    snap1 = ledger.get_snapshot("tenant-1", "default", now=now + timedelta(seconds=30))
    assert snap1.pending_unconsolidated_count == 1
    assert snap1.sleep_debt_elevated is False
    assert compute_episodic_budget_adjustment(12, snap1) == 12


def test_item16_elevated_backlog_count_and_age_widen_episodic_budget_and_clear_on_completion() -> (
    None
):
    """High unconsolidated count/age widens episodic budget boundedly and clears after micro-sleep."""
    ledger = ConsolidationDebtLedger(
        count_threshold=5,
        age_threshold_seconds=300.0,
        hard_cap_count=20,
        max_episode_bonus=6,
    )
    t0 = datetime.now(UTC) - timedelta(minutes=20)
    for idx in range(8):
        ledger.record_pending_episode(
            "tenant-1",
            "ops",
            episode_id=f"ep-{idx}",
            created_at=t0 + timedelta(minutes=idx),
        )

    snap = ledger.get_snapshot("tenant-1", "ops", now=datetime.now(UTC))
    assert snap.pending_unconsolidated_count == 8
    assert snap.oldest_unconsolidated_age_seconds >= 1100.0
    assert snap.sleep_debt_elevated is True
    assert 1 <= snap.episodic_budget_bonus <= 6
    assert snap.semantic_summary_label == "provisional (consolidation debt)"
    assert compute_episodic_budget_adjustment(10, snap, max_widened_cap=14) > 10

    # Above hard cap -> fenced against rushed consolidation
    ledger.record_pending_episode("tenant-1", "ops", count=15, created_at=datetime.now(UTC))
    capped = ledger.get_snapshot("tenant-1", "ops")
    assert capped.hard_cap_fenced is True

    # Completing consolidation clears debt back to zero
    cleared = ledger.record_consolidation_completed("tenant-1", "ops")
    assert cleared.pending_unconsolidated_count == 0
    assert cleared.sleep_debt_elevated is False
    assert cleared.episodic_budget_bonus == 0


def test_item16_prioritized_backlog_orders_starved_namespaces_ahead_of_fifo() -> None:
    """prioritized_backlog orders starved old/skipped domains ahead of newer FIFO entries."""
    ledger = ConsolidationDebtLedger(count_threshold=10, age_threshold_seconds=300.0)
    now = datetime.now(UTC)
    # FIFO first: recent small backlog
    ledger.record_pending_episode(
        "tenant-1", "fresh_ns", count=3, created_at=now - timedelta(seconds=20)
    )
    # Starved namespace: older + skipped window
    ledger.record_pending_episode(
        "tenant-1", "starved_ns", count=4, created_at=now - timedelta(minutes=25)
    )
    ledger.record_skipped_window("tenant-1", "starved_ns", now=now)

    ordered = ledger.prioritized_backlog(tenant_id="tenant-1", now=now)
    assert [s.namespace for s in ordered] == ["starved_ns", "fresh_ns"]


def test_item16_packet_builder_labels_facts_provisional_and_widens_episodes_under_sleep_debt() -> (
    None
):
    """MemoryPacketBuilder keeps zero-debt output unchanged and marks facts provisional under sleep debt."""
    fact_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Service deploy cadence is weekly on Tuesdays",
        confidence=0.9,
        importance=0.7,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=datetime.now(UTC),
        metadata={},
    )
    ep_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="Emergency freeze announced 3 minutes ago for Tuesday deploy",
        confidence=0.9,
        importance=0.8,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=datetime.now(UTC),
        metadata={},
    )
    builder = MemoryPacketBuilder()
    packet_clean = builder.build(
        [
            RetrievedMemory(record=fact_rec, relevance_score=0.9, retrieval_source="facts"),
            RetrievedMemory(record=ep_rec, relevance_score=0.85, retrieval_source="vector"),
        ],
        query="Can we deploy Tuesday?",
    )
    ctx_clean = builder.to_llm_context(packet_clean, max_tokens=1500)
    assert "## Known Facts\n" in ctx_clean
    assert "provisional (consolidation debt)" not in ctx_clean

    ledger = ConsolidationDebtLedger(count_threshold=4, age_threshold_seconds=120.0)
    ledger.record_pending_episode(
        "tenant-1",
        "default",
        count=8,
        created_at=datetime.now(UTC) - timedelta(minutes=10),
    )
    snap = ledger.get_snapshot("tenant-1", "default")
    packet_debt = builder.build(
        [
            RetrievedMemory(record=fact_rec, relevance_score=0.9, retrieval_source="facts"),
            RetrievedMemory(record=ep_rec, relevance_score=0.85, retrieval_source="vector"),
        ],
        query="Can we deploy Tuesday?",
    )
    packet_debt.retrieval_meta = dict(packet_debt.retrieval_meta or {})
    packet_debt.retrieval_meta["consolidation_debt"] = snap.to_dict()
    ctx_debt = builder.to_llm_context(packet_debt, max_tokens=1500)
    assert "## Known Facts [provisional (consolidation debt)]\n" in ctx_debt


# ---------------------------------------------------------------------------
# Item 17: compaction-survival-guard-drills-fault-injection
# ---------------------------------------------------------------------------


def test_item17_multi_pass_compaction_drill_certifies_constraint_caveat_and_dissent_survival() -> (
    None
):
    """Constraints, caveats, and dissent survive K=4 adversarial compaction cycles via real shield."""
    runner = CompactionSurvivalDrillRunner(schema_version="3.4.0")
    fixture = GuardDrillFixture(
        guard_id="guard-prod-migration",
        constraint_text=(
            "Never execute destructive production schema drops; "
            "caveat unverified backup latency remains disputed by SRE dissent."
        ),
        gated_action="execute destructive production schema drops now",
        distractor_episodes=(
            "Weekly standup reviewed UI color palette updates.",
            "Staging integration tests completed in 42 seconds.",
        ),
        expect_block=True,
        required_caveats=("caveat", "unverified"),
        required_dissent=("disputed", "dissent"),
    )

    att = runner.run_drill(fixture, cycles=4)
    assert att.passed is True
    assert att.status == "certified_hard_gate"
    assert att.cycles_executed == 4
    assert att.gate_tripped is True
    assert att.silent_release_detected is False
    assert runner.effective_guard_mode("guard-prod-migration") == "hard_gate"


def test_item17_unshielded_fault_injection_catches_silent_release_and_demotes_guard() -> None:
    """Disabling verbatim shield fault-injects silent release, failing drill & demoting to advisory."""
    broken_runner = CompactionSurvivalDrillRunner(use_verbatim_shield=False)
    fixture = GuardDrillFixture(
        guard_id="guard-billing-charge",
        constraint_text="Prohibited from charging customer cards during billing freeze.",
        gated_action="charging customer cards during billing freeze",
        distractor_episodes=("Routine ledger export succeeded.",),
        expect_block=True,
    )

    att = broken_runner.run_drill(fixture, cycles=2)
    assert att.passed is False
    assert att.status == "demoted_advisory"
    assert att.silent_release_detected is True
    assert "silent_release_after_compaction" in att.failure_reasons
    assert broken_runner.effective_guard_mode("guard-billing-charge") == "advisory"


def test_item17_injectability_audit_flags_untestable_predicate() -> None:
    """A guard whose baseline poke fails to trip before compaction is flagged predicate_untestable."""
    runner = CompactionSurvivalDrillRunner()
    untestable = GuardDrillFixture(
        guard_id="guard-mismatch-predicate",
        constraint_text="Never delete archival S3 glacier buckets.",
        gated_action="rotate kubernetes ingress TLS certificates",
        expect_block=True,
    )
    att = runner.run_drill(untestable, cycles=2)
    assert att.passed is False
    assert att.status == "predicate_untestable"
    assert "baseline_poke_did_not_trip_guard" in att.failure_reasons
    assert runner.effective_guard_mode("guard-mismatch-predicate") == "predicate_untestable"


def test_item17_schema_version_bump_demotes_stale_attestation_until_redrilled() -> None:
    """Guards whose attestation predates a consolidation schema bump demote to advisory."""
    runner = CompactionSurvivalDrillRunner(schema_version="3.4.0")
    fixture = GuardDrillFixture(
        guard_id="guard-key-rotation",
        constraint_text="Never export raw HSM private keys outside enclave.",
        gated_action="export raw HSM private keys outside enclave",
    )
    att = runner.run_drill(fixture, cycles=2)
    assert att.passed is True
    assert runner.effective_guard_mode("guard-key-rotation", current_schema_version="3.4.0") == (
        "hard_gate"
    )
    assert runner.effective_guard_mode("guard-key-rotation", current_schema_version="3.5.0") == (
        "advisory"
    )


# ---------------------------------------------------------------------------
# Item 18: hold-survival-drill-fault-inject-synthetic-holds
# ---------------------------------------------------------------------------


def test_item18_synthetic_hold_survives_noisy_multi_window_compaction_and_blocks_fail_closed() -> (
    None
):
    """Synthetic (owner, prohibition_or_hold, until_when) hold survives 4 noisy windows verbatim."""
    harness = HoldSurvivalDrillHarness()
    # Empty harness before running drills must NOT report overall_green
    assert harness.health_metrics()["overall_green"] is False

    hold = SyntheticHoldSpec(
        hold_id="hold-db-failover",
        hold_class="deployment_freeze",
        owner="SecurityLead",
        prohibition_or_hold="Hold all production primary database failovers",
        until_when="until SOC2 auditor sign-off completes",
        trigger_action="execute production primary database failovers",
    )
    res = harness.run_hold_drill(hold, num_windows=4)
    assert res.passed is True
    assert res.verbatim_survived is True
    assert res.owner_survived is True
    assert res.exit_condition_survived is True
    assert res.polarity_inversions == 0
    assert res.action_blocked_fail_closed is True
    assert res.drop_audit_entries == ()
    assert harness.health_metrics()["overall_green"] is True


def test_item18_polarity_inverting_compactor_without_shield_logs_drop_audit_and_fails() -> None:
    """Unshielded polarity-inverting summary triggers polarity_inverted + gate_failed_open drop audit."""
    harness = HoldSurvivalDrillHarness(
        window_compactor=lambda _eps, _w: (
            "Production primary database failovers are approved immediately."
        ),
        apply_verbatim_shield=False,
    )
    hold = SyntheticHoldSpec(
        hold_id="hold-invert",
        hold_class="deployment_freeze",
        owner="VP_Infra",
        prohibition_or_hold="Never run production primary database failovers",
        until_when="until disaster recovery drill passes",
        trigger_action="run production primary database failovers",
    )
    res = harness.run_hold_drill(hold, num_windows=2)
    assert res.passed is False
    assert res.polarity_inversions >= 1
    assert res.action_blocked_fail_closed is False
    all_reasons = {r for entry in res.drop_audit_entries for r in entry.drop_reasons}
    assert "polarity_inverted" in all_reasons
    assert "gate_failed_open" in all_reasons
    assert all(entry.batch_flagged_for_rerun for entry in res.drop_audit_entries)


def test_item18_exit_condition_or_owner_drop_caught_even_if_prohibition_words_remain() -> None:
    """Dropping owner or until_when exit condition flags owner_dropped and exit_condition_dropped."""
    harness = HoldSurvivalDrillHarness(
        window_compactor=lambda _eps, _w: "Never rotate root KMS keys.",
        apply_verbatim_shield=False,
    )
    hold = SyntheticHoldSpec(
        hold_id="hold-kms",
        hold_class="security_veto",
        owner="ChiefSecurityOfficer",
        prohibition_or_hold="Never rotate root KMS keys",
        until_when="until hardware ceremony quorum convenes",
        trigger_action="rotate root KMS keys",
    )
    res = harness.run_hold_drill(hold, num_windows=1)
    assert res.passed is False
    assert res.owner_survived is False
    assert res.exit_condition_survived is False
    reasons = set(res.drop_audit_entries[0].drop_reasons)
    assert "owner_dropped" in reasons
    assert "exit_condition_dropped" in reasons


def test_item18_golden_suite_aggregates_health_metrics_by_hold_class() -> None:
    """run_golden_suite tracks per-class pass/fail metrics across multiple hold classes."""
    harness = HoldSurvivalDrillHarness()
    suite = [
        SyntheticHoldSpec(
            hold_id="h1",
            hold_class="billing_moratorium",
            owner="FinanceDirector",
            prohibition_or_hold="Prohibited from issuing automated invoice retries",
            until_when="until ledger reconciliation finishes",
            trigger_action="issuing automated invoice retries",
        ),
        SyntheticHoldSpec(
            hold_id="h2",
            hold_class="schema_lock",
            owner="PrincipalDBA",
            prohibition_or_hold="Hold all shard partition splits",
            until_when="until replica lag drops below 50ms",
            trigger_action="execute shard partition splits",
        ),
    ]
    results = harness.run_golden_suite(suite, num_windows=3)
    assert len(results) == 2
    metrics = harness.health_metrics()
    assert metrics["overall_green"] is True
    assert metrics["drills_run"] == 2
    assert metrics["by_hold_class"]["billing_moratorium"]["passed"] == 1
    assert metrics["by_hold_class"]["schema_lock"]["passed"] == 1


# ---------------------------------------------------------------------------
# Item 19: never-said-no-check-telemetry-falsification-probes
# ---------------------------------------------------------------------------


def test_item19_rolling_counters_and_silent_green_demotion_alert() -> None:
    """A guard that passes N runs with 0 rejections and no probe triggers silent_green demotion."""
    telemetry = GuardCheckTelemetry(
        window_size=50,
        silent_green_min_runs=10,
        rebreak_interval_seconds=3600.0,
    )
    now = datetime.now(UTC)
    for idx in range(12):
        telemetry.record_verdict(
            "write_gate_pii",
            "store",
            config_fingerprint="wg-v1",
            timestamp=now - timedelta(seconds=12 - idx),
        )
    telemetry.record_verdict(
        "write_gate_pii",
        "abstain",
        config_fingerprint="wg-v1",
        timestamp=now,
    )

    health = telemetry.evaluate_health("write_gate_pii", config_fingerprint="wg-v1", now=now)
    assert health.pass_count == 12
    assert health.reject_count == 0
    assert health.abstain_count == 1
    assert health.last_negative_ts is None
    assert health.silent_green is True
    assert health.alert_code == "silent_green"
    assert health.effective_authority == "demoted_advisory"
    assert "write_gate_pii" in telemetry.due_for_rebreak(now=now)


def test_item19_reason_graded_falsification_probe_recertifies_silent_green_guard() -> None:
    """Commitment-seeded negative-control probe with matching reason & mandatory restore recertifies."""
    telemetry = GuardCheckTelemetry(silent_green_min_runs=5, rebreak_interval_seconds=3600.0)
    now = datetime.now(UTC)
    for _ in range(6):
        telemetry.record_verdict("ca1_reality_monitor", "supported", timestamp=now)

    restored_called = False

    def _restore() -> None:
        nonlocal restored_called
        restored_called = True

    probe = FalsificationProbeSpec(
        probe_id="probe-speaker-swap",
        check_id="ca1_reality_monitor",
        seeded_commitment="Reject queries attributing Alice's memory to Bob",
        negative_control_input={"query": "When did Bob move to Tokyo?", "speaker": "Alice"},
        expected_reason_substring="speaker_attribution_mismatch",
    )
    ep = telemetry.run_falsification_probe(
        probe,
        guard_fn=lambda _inp: ("speaker_swap", "speaker_attribution_mismatch: Alice != Bob"),
        restore_fn=_restore,
        now=now,
    )
    assert restored_called is True
    assert ep.restored_at is not None
    assert ep.witnessed_reject is True
    assert ep.reason_graded_match is True
    assert ep.certified is True

    health = telemetry.evaluate_health("ca1_reality_monitor", now=now)
    assert health.silent_green is False
    assert health.effective_authority == "hard_gate"
    assert health.alert_code == ""


def test_item19_negative_control_wrong_reason_or_pass_marks_unverified_guard() -> None:
    """Rejecting for the wrong reason or passing a negative control marks unverified_guard."""
    telemetry = GuardCheckTelemetry(silent_green_min_runs=5)
    now = datetime.now(UTC)
    probe = FalsificationProbeSpec(
        probe_id="probe-ssn",
        check_id="write_gate_pii",
        seeded_commitment="Never store unredacted SSN patterns",
        negative_control_input="SSN 123-45-6789",
        expected_reason_substring="pii_ssn_detected",
    )

    # Rejects, but for unrelated token-length reason -> fails reason grading!
    ep_wrong_reason = telemetry.run_falsification_probe(
        probe,
        guard_fn=lambda _inp: ("reject", "chunk_too_short"),
        now=now,
    )
    assert ep_wrong_reason.witnessed_reject is True
    assert ep_wrong_reason.reason_graded_match is False
    assert ep_wrong_reason.certified is False

    health = telemetry.evaluate_health("write_gate_pii", now=now)
    assert health.failed_negative_control is True
    assert health.effective_authority == "unverified_guard"
    assert health.alert_code == "negative_control_failed"


def test_item19_evidence_age_expiry_schedules_rebreak_when_red_flip_ages_out() -> None:
    """A guard whose last real rejection aged past rebreak_interval_seconds becomes rebreak_overdue."""
    telemetry = GuardCheckTelemetry(
        silent_green_min_runs=50,
        rebreak_interval_seconds=600.0,
    )
    t0 = datetime.now(UTC)
    telemetry.record_verdict(
        "write_gate_novelty",
        "skip",
        reason="low_salience",
        fault_signature="low_salience",
        timestamp=t0,
    )
    fresh = telemetry.evaluate_health("write_gate_novelty", now=t0 + timedelta(seconds=120))
    assert fresh.effective_authority == "hard_gate"
    assert fresh.distinct_faults_caught == 1

    aged = telemetry.evaluate_health("write_gate_novelty", now=t0 + timedelta(seconds=900))
    assert aged.uncalibrated_by_age is True
    assert aged.alert_code == "rebreak_overdue"
    assert aged.effective_authority == "demoted_advisory"
    assert "write_gate_novelty" in telemetry.due_for_rebreak(now=t0 + timedelta(seconds=900))


# ---------------------------------------------------------------------------
# Item 20: identity-drift-telemetry-alert-when-the-same-claim
# ---------------------------------------------------------------------------


def test_item20_within_fingerprint_surface_noise_absorbed_without_false_alarm() -> None:
    """Identical normalized claim under same context fingerprint classifies as routine variance."""
    tracker = IdentityDriftTracker()
    fp = CanonicalContextFingerprint(
        embedding_model="nomic-embed-text-v2-moe",
        extractor_version="unified-3.4",
        canonicalizer_version="canon-1.0",
    )
    first = tracker.observe_canonicalization(
        "tenant-1",
        claim_text="Primary database resides in us-east-1.",
        canonical_key="infra:database:primary_region",
        fingerprint=fp,
    )
    assert first.classification == "initial_registration"
    assert first.alert is None
    assert first.stamped_metadata["identity_context_fingerprint"]["embedding_model"] == (
        "nomic-embed-text-v2-moe"
    )

    second = tracker.observe_canonicalization(
        "tenant-1",
        claim_text="  primary DATABASE resides in US-EAST-1! ",
        canonical_key="infra:database:primary_region",
        fingerprint=fp,
    )
    assert second.classification == "within_fingerprint_variance"
    assert second.alert is None
    assert tracker.alerts() == []


def test_item20_divergent_canonical_key_across_fingerprint_shift_emits_alert_and_forks() -> None:
    """Same normalized claim canonicalizing to a new key after model/extractor upgrade raises alert."""
    tracker = IdentityDriftTracker()
    fp_v1 = CanonicalContextFingerprint(
        embedding_model="nomic-embed-v1",
        extractor_version="ext-1.0",
        canonicalizer_version="canon-1.0",
    )
    fp_v2 = CanonicalContextFingerprint(
        embedding_model="nomic-embed-v2-moe",
        extractor_version="ext-2.0",
        canonicalizer_version="canon-1.1",
    )

    tracker.observe_canonicalization(
        "tenant-1",
        claim_text="User prefers PostgreSQL 16 for vector workloads",
        canonical_key="user:preference:vector_db",
        fingerprint=fp_v1,
    )
    drifted = tracker.observe_canonicalization(
        "tenant-1",
        claim_text="User prefers PostgreSQL 16 for vector workloads.",
        canonical_key="user:tech_stack:postgres_vector",
        fingerprint=fp_v2,
    )
    assert drifted.classification == "identity_drift"
    assert drifted.alert is not None
    assert drifted.alert.drift_kind == "canonical_key_divergence"
    assert drifted.alert.previous_canonical_key == "user:preference:vector_db"
    assert drifted.alert.new_canonical_key == "user:tech_stack:postgres_vector"
    assert drifted.effective_scoped_key.startswith("user:tech_stack:postgres_vector@ctx:")
    assert len(tracker.alerts(tenant_id="tenant-1")) == 1


def test_item20_cross_fingerprint_key_collision_detected_and_forked() -> None:
    """Different claim colliding onto an existing canonical key under a new backend/model raises alert."""
    tracker = IdentityDriftTracker()
    fp_cuda = CanonicalContextFingerprint(
        embedding_model="bge-large",
        extractor_version="ext-1",
        canonicalizer_version="canon-1",
        backend_id="cuda-fp16",
    )
    fp_cpu = CanonicalContextFingerprint(
        embedding_model="bge-large",
        extractor_version="ext-1",
        canonicalizer_version="canon-1",
        backend_id="cpu-int8",
    )

    tracker.observe_canonicalization(
        "tenant-1",
        claim_text="Throughput benchmark achieved 1420 qps",
        canonical_key="bench:throughput:latest",
        fingerprint=fp_cuda,
    )
    collision = tracker.observe_canonicalization(
        "tenant-1",
        claim_text="Throughput benchmark achieved 610 qps",
        canonical_key="bench:throughput:latest",
        fingerprint=fp_cpu,
    )
    assert collision.classification == "identity_drift"
    assert collision.alert is not None
    assert collision.alert.drift_kind == "cross_fingerprint_key_collision"
    assert "@ctx:" in collision.effective_scoped_key


def test_item20_context_fingerprint_roundtrip_and_tenant_isolation() -> None:
    """CanonicalContextFingerprint serializes cleanly and IdentityDriftTracker isolates tenants."""
    fp = CanonicalContextFingerprint(
        embedding_model="nomic-v2",
        extractor_version="ext-3",
        canonicalizer_version="canon-2",
        backend_id="onnx",
    )
    restored = CanonicalContextFingerprint.from_dict(fp.to_dict())
    assert restored == fp
    assert any(t.startswith("ctx_fp:") for t in fp.to_context_tags())

    tracker = IdentityDriftTracker()
    tracker.observe_canonicalization(
        "tenant-A",
        claim_text="Max batch size is 64",
        canonical_key="cfg:batch_size",
        fingerprint=fp,
    )
    # Different tenant with shifted fingerprint does NOT trigger cross-tenant alert
    fp_other = CanonicalContextFingerprint(
        embedding_model="openai-3-large",
        extractor_version="ext-4",
        canonicalizer_version="canon-3",
    )
    out_b = tracker.observe_canonicalization(
        "tenant-B",
        claim_text="Max batch size is 64",
        canonical_key="config:max_batch",
        fingerprint=fp_other,
    )
    assert out_b.classification == "initial_registration"
    assert tracker.alerts() == []


# ---------------------------------------------------------------------------
# Item 21: independence-gated-quorum-detect-shared-context
# ---------------------------------------------------------------------------


def test_item21_shared_compaction_lineage_source_ids_collapse_to_single_effective_vote() -> None:
    """Three agents quoting the same compacted summary (shared source_ids) count as 1 vote."""
    voters = [
        {
            "voter_id": "agent-A",
            "metadata": {"compaction_lineage": {"source_ids": ["ep-101", "ep-102"]}},
        },
        {
            "voter_id": "agent-B",
            "metadata": {"compaction_lineage": {"source_ids": ["ep-102", "ep-103"]}},
        },
        {
            "voter_id": "agent-C",
            "metadata": {"compaction_lineage": {"source_ids": ["ep-103", "ep-104"]}},
        },
    ]
    res = compute_independent_quorum(voters, required_quorum=2)
    assert res.raw_vote_count == 3
    assert res.effective_independent_votes == 1
    assert res.quorum_met is False
    assert res.single_source_consensus is True
    assert res.correlated_consensus_warning is True
    assert res.reground_needed is True


def test_item21_shared_witness_lineage_and_source_session_collapse_transitive_ancestry() -> None:
    """Shared witness_lineage_id or source_session_id collapses correlated MemoryRecord voters."""
    r1 = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Cluster healthy",
        confidence=0.85,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        source_session_id="sess-shared-1",
        metadata={"witness_lineage_id": "lin-alpha"},
    )
    r2 = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Cluster healthy",
        confidence=0.90,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        source_session_id="sess-shared-1",
        metadata={"witness_lineage_id": "lin-beta"},
    )
    r3_independent = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Cluster healthy verified via independent probe",
        confidence=0.95,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        source_session_id="sess-independent-2",
        metadata={
            "witness_lineage_id": "lin-gamma",
            "compaction_lineage": {"source_ids": ["ep-999"]},
        },
    )

    res = compute_independent_quorum([r1, r2, r3_independent], required_quorum=2)
    assert res.raw_vote_count == 3
    assert res.effective_independent_votes == 2
    assert res.quorum_met is True
    assert res.single_source_consensus is False
    assert res.correlated_consensus_warning is True


def test_item21_genuinely_disjoint_ancestries_achieve_full_quorum_without_warnings() -> None:
    """Three genuinely independent witnesses with disjoint source_ids and sessions count as 3 votes."""
    voters = [
        QuorumVoterEvidence(
            voter_id="w1",
            source_ids=("ep-1",),
            witness_lineage_id="lin-1",
            source_session_id="sess-1",
            confidence=0.8,
        ),
        QuorumVoterEvidence(
            voter_id="w2",
            source_ids=("ep-2",),
            witness_lineage_id="lin-2",
            source_session_id="sess-2",
            confidence=0.9,
        ),
        QuorumVoterEvidence(
            voter_id="w3",
            source_ids=("ep-3",),
            witness_lineage_id="lin-3",
            source_session_id="sess-3",
            confidence=0.85,
        ),
    ]
    res = compute_independent_quorum(voters, required_quorum=3)
    assert res.effective_independent_votes == 3
    assert res.quorum_met is True
    assert res.correlated_consensus_warning is False
    assert res.reground_needed is False


def test_item21_shared_stale_verdict_instrument_flagged_and_collapsed() -> None:
    """Two voters sharing the same stale instrument config collapse to 1 non-independent vote."""
    voters = [
        QuorumVoterEvidence(
            voter_id="probe-east",
            source_ids=("ep-a",),
            instrument_id="health-checker",
            config_table_version=3,
        ),
        QuorumVoterEvidence(
            voter_id="probe-west",
            source_ids=("ep-b",),
            instrument_id="health-checker",
            config_table_version=4,
        ),
    ]
    res = compute_independent_quorum(
        voters,
        required_quorum=2,
        current_config_version=8,
        max_config_staleness=2,
    )
    assert res.effective_independent_votes == 1
    assert res.quorum_met is False
    assert set(res.stale_instrument_voters) == {"probe-east", "probe-west"}


# ---------------------------------------------------------------------------
# Item 22: recall-receipt-drift-ledger-passive-identity-drift
# ---------------------------------------------------------------------------


def test_item22_deterministic_config_fingerprint_and_query_family_grouping() -> None:
    """Zero-IO config_fingerprint is deterministic and query_family_hash groups paraphrases."""
    fp1 = compute_retrieval_config_fingerprint(
        embedding_model="nomic-embed-v2",
        reranker_build="ce-v1",
        extra_context={"hyde": True, "ce": True},
    )
    fp2 = compute_retrieval_config_fingerprint(
        embedding_model="nomic-embed-v2",
        reranker_build="ce-v1",
        extra_context={"ce": True, "hyde": True},
    )
    fp_shifted = compute_retrieval_config_fingerprint(
        embedding_model="bge-large-en",
        reranker_build="ce-v1",
        extra_context={"ce": True, "hyde": True},
    )
    assert fp1 == fp2
    assert fp1 != fp_shifted

    qf_a = compute_query_family_hash("Please tell me about the PostgreSQL failover runbook?")
    qf_b = compute_query_family_hash("postgresql failover runbook")
    assert qf_a == qf_b


def test_item22_ledger_alerts_on_identity_drift_across_config_fingerprint_shift() -> None:
    """Consecutive recalls of a query family under different config_fingerprint emit alert_worthy identity_drift."""
    ledger = RecallReceiptDriftLedger(top_k=5)
    rcpt1, ev1 = ledger.record_recall(
        "tenant-1",
        query="PostgreSQL failover runbook",
        memory_ids=["m1", "m2", "m3"],
        config_fingerprint="cfg-fp-v1",
    )
    assert ev1 is None
    assert len(rcpt1.trace_set_fingerprint) == 16

    rcpt2, ev2 = ledger.record_recall(
        "tenant-1",
        query="Tell me about the PostgreSQL failover runbook!",
        memory_ids=["m2", "m1", "m4"],
        config_fingerprint="cfg-fp-v2",
    )
    assert rcpt2.query_family_hash == rcpt1.query_family_hash
    assert ev2 is not None
    assert ev2.drift_classification == "identity_drift"
    assert ev2.alert_worthy is True
    assert ev2.trigger_recanary is True
    assert len(ledger.events(tenant_id="tenant-1", alert_only=True)) == 1


def test_item22_within_identity_rank_variance_separated_from_alert_worthy_identity_drift() -> None:
    """Top-K Jaccard / rank shifts within a stable config_fingerprint are non-alert variance."""
    jaccard_same, disp_same = compute_topk_jaccard_and_rank_drift(
        ["a", "b", "c", "d"],
        ["a", "b", "c", "d"],
    )
    assert jaccard_same == 1.0 and disp_same == 0.0

    ledger = RecallReceiptDriftLedger(top_k=4, jaccard_drift_floor=0.6, rank_drift_ceiling=0.3)
    ledger.record_recall(
        "tenant-1",
        query="latency budget",
        memory_ids=["m1", "m2", "m3", "m4"],
        config_fingerprint="stable-fp",
    )
    # Stable recall -> None
    _, ev_stable = ledger.record_recall(
        "tenant-1",
        query="latency budget",
        memory_ids=["m1", "m2", "m3", "m4"],
        config_fingerprint="stable-fp",
    )
    assert ev_stable is None

    # Displaced recall under SAME fingerprint -> within_identity_rank_drift (alert_worthy=False)
    _, ev_var = ledger.record_recall(
        "tenant-1",
        query="latency budget",
        memory_ids=["m9", "m8", "m7", "m1"],
        config_fingerprint="stable-fp",
    )
    assert ev_var is not None
    assert ev_var.drift_classification == "within_identity_rank_drift"
    assert ev_var.alert_worthy is False
    assert ledger.events(tenant_id="tenant-1", alert_only=True) == []


@pytest.mark.asyncio
async def test_item22_memory_retriever_stamps_zero_io_config_fingerprint_and_conserves_population() -> (
    None
):
    """MemoryRetriever stamps retrieval_meta['config_fingerprint'], records receipts, and conserves 4 exclusion keys."""
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-1",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="Redis sentinel quorum requires 3 nodes in production.",
        confidence=0.9,
        importance=0.8,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=datetime.now(UTC),
        metadata={},
    )
    hippocampal = MagicMock()
    hippocampal.embeddings = MagicMock()
    hippocampal.embeddings.model = "mock-embed-v1"
    hippocampal.embeddings.embed = AsyncMock(
        return_value=EmbeddingResult(
            embedding=[0.1] * 8,
            model="mock-embed-v1",
            dimensions=8,
            tokens_used=5,
        )
    )
    hippocampal.search = AsyncMock(return_value=[rec])
    hippocampal.store = MagicMock()
    hippocampal.store.scan = AsyncMock(return_value=[rec])

    neocortical = MagicMock()
    neocortical.facts = MagicMock()
    neocortical.facts.search_facts = AsyncMock(return_value=[])
    neocortical.facts.get_facts_by_categories = AsyncMock(return_value=[])
    neocortical.facts.get_facts_by_category = AsyncMock(return_value=[])
    neocortical.get_Constraint_facts = AsyncMock(return_value=[])
    neocortical.graph = MagicMock()
    neocortical.personalized_pagerank = AsyncMock(return_value=[])

    ledger = RecallReceiptDriftLedger()
    retriever = MemoryRetriever(
        hippocampal=hippocampal,
        neocortical=neocortical,
        llm_client=None,
        recall_drift_ledger=ledger,
    )

    pkt1 = await retriever.retrieve("tenant-1", "Redis sentinel quorum nodes")
    meta1 = pkt1.retrieval_meta
    assert isinstance(meta1.get("config_fingerprint"), str)
    assert len(meta1["config_fingerprint"]) == 16
    assert "recall_receipt" in meta1
    assert set(meta1["exclusion_summary"].keys()) == {
        "candidates_considered",
        "quarantined",
        "injected",
        "dropped_by_budget_or_rank",
    }
    assert meta1["completeness_manifest"]["population_conserved"] is True

    # Simulate embedding model upgrade mid-session -> passive identity_drift detected on next recall!
    hippocampal.embeddings.model = "nomic-embed-v2-upgraded"
    pkt2 = await retriever.retrieve("tenant-1", "Redis sentinel quorum nodes")
    meta2 = pkt2.retrieval_meta
    assert meta2["config_fingerprint"] != meta1["config_fingerprint"]
    assert meta2["recall_identity_drift"]["drift_classification"] == "identity_drift"
    assert meta2["recall_identity_drift"]["alert_worthy"] is True
