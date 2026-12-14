"""Unit tests for CML v3.4+ Wave 5 Frontier implementations (Items 45..55)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation import (
    BRANCH_ESCALATED_ABSORBED_TOMBSTONED,
    BRANCH_ESCALATED_PERMANENT_FORK,
    BRANCH_PARTIALLY_RECONCILED,
    BRANCH_READMITTED_MERGED,
    DECISION_ALLOW_DIRECT_UPDATE,
    DECISION_PROMOTE_RULE_CHANGE,
    DECISION_SCOPED_EPISODIC_EXCEPTION,
    ESCALATION_ABSORB_WITH_TOMBSTONES,
    ESCALATION_DECLARE_PERMANENT_FORK,
    POLICY_RECORD_OPTIMIZING,
    POLICY_SUBSTANCE_PRESERVING,
    STATE_HEALTHY,
    STATE_IDLE,
    STATE_STALE_UNKNOWN,
    TAG_PROXY_HEARTBEAT,
    ConsolidatedWindowSample,
    ConsolidationWorker,
    ContradictionRecurrenceAdjudicator,
    LedgerRecallDivergenceAuditor,
    ReadmissionProbe,
    ReconciliationQuarantineManager,
    StreamLivenessMonitor,
)
from src.consolidation.migrator import ConsolidationMigrator
from src.consolidation.schema_aligner import AlignmentResult
from src.consolidation.summarizer import ExtractedGist
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import (
    MemoryPacket,
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
    RetrievedMemory,
)
from src.forgetting import (
    ACK_COMMITTED,
    ACK_PENDING_REPLICATION,
    STAGE_BARRIER_ENFORCED,
    STAGE_PRIMARY_COMMITTED,
    STAGE_PROPAGATION_VERIFIED,
    DeleteGenerationBarrier,
    ForgettingWorker,
    PrunePolicyFalsificationLedger,
)
from src.intrinsic import (
    CORE_CONFIRM_DIMENSIONS,
    READ_COMPAT_FALLBACK,
    READ_DOWNGRADE_CONVERTED,
    READ_NATIVE,
    READ_QUARANTINED_INCOMPATIBLE,
    SLICE_CERTIFIED,
    SLICE_REGRESSION_BREACHED,
    SLICE_UNCERTIFIED_LOW_SAMPLE,
    STATUS_COVERED,
    STATUS_LOW_CONFIDENCE_BACKFILL,
    STATUS_PREDICATE_UNMATCHED,
    STATUS_STALE_SPAN_HASH,
    STATUS_UNCOVERED_NEWER_UNRELATED,
    STATUS_VACUOUS_SILENT_GREEN,
    WRITE_ALLOWED_DUAL_WRITE,
    WRITE_BLOCKED_DOWNLEVEL,
    WRITE_BLOCKED_ONE_WAY,
    CoverageDeclaredProofLedger,
    DependencySliceKey,
    DependencySliceLedger,
    FormatVersionFence,
    GuardCheckTelemetry,
    IncompatibleFormatWriteError,
    ReceiptTrustBoundary,
    ReceiptTrustBoundaryLedger,
    TieredIntrinsicStore,
    VersionedStateEnvelope,
    compute_proof_span_hash,
    summarize_receipt_trust_boundaries,
)
from src.memory.hippocampal import (
    DISCREPANCY_CONTROL_OR_SURROGATE,
    DISCREPANCY_DUPLICATE_KEY,
    DISCREPANCY_NUMERIC_PRECISION,
    DISCREPANCY_UNICODE_KEY_COLLISION,
    STATE_DECODE_OK,
    STATE_PARSE_DISAGREEMENT_QUARANTINE,
    DualDecoderIntegrityChecker,
    compute_raw_payload_digest,
)
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.neocortical.schemas import FactCategory, SemanticFact
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.working.models import ChunkType, SemanticChunk
from src.retrieval import (
    DisclosureBudgetAuditor,
    infer_attribute_category,
    infer_sensitivity_bucket,
)
from src.utils.embeddings import MockEmbeddingClient


def _make_record(
    text: str,
    *,
    tenant_id: str = "tenant-w5",
    key: str | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    metadata: dict[str, object] | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text=text,
        key=key,
        status=status,
        confidence=0.9,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# Item 45: disclosure-budget-accounting-track-store-vs-window
# ---------------------------------------------------------------------------


def test_item45_store_vs_panel_divergence_and_packet_exclusion_summary_preservation() -> None:
    """DisclosureBudgetAuditor flags silent store-vs-panel under-representation without touching exclusion_summary."""
    t0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=UTC)
    auditor = DisclosureBudgetAuditor(under_representation_threshold=0.20)

    rec_name = _make_record("User preferred name is Elena", key="user:identity:name")
    rec_city = _make_record("Elena lives in Zurich timezone CET", key="user:location:current_city")
    rec_diet = _make_record("Elena prefers vegetarian Italian diet", key="user:preference:cuisine")
    rec_health = _make_record("Elena has severe peanut allergy diagnosis")
    rec_deleted = _make_record("Obsolete draft note", status=MemoryStatus.DELETED)

    assert infer_attribute_category(rec_name) == FactCategory.IDENTITY.value
    assert infer_attribute_category(rec_health) == FactCategory.STATE.value
    assert infer_sensitivity_bucket(rec_health) == "sensitive"

    # Panel only surfaces 3 of 4 active records (25% divergence; health diagnosis omitted silently)
    panel_memories = [
        RetrievedMemory(record=rec_name, relevance_score=0.95, retrieval_source="facts"),
        RetrievedMemory(record=rec_city, relevance_score=0.91, retrieval_source="facts"),
        RetrievedMemory(record=rec_diet, relevance_score=0.88, retrieval_source="facts"),
    ]
    original_exclusion = {
        "candidates_considered": 5,
        "quarantined": 0,
        "injected": 3,
        "dropped_by_budget_or_rank": 1,
    }
    packet = MemoryPacket(
        query="Show my profile summary",
        facts=panel_memories,
        retrieval_meta={"exclusion_summary": dict(original_exclusion)},
    )

    manifest = auditor.audit_render(
        "tenant-w5",
        [rec_name, rec_city, rec_diet, rec_health, rec_deleted],
        packet,
        render_policy_id="user_memory_panel_v1",
        is_user_panel=True,
        now=t0,
    )

    assert manifest.store_size == 4  # DELETED tombstone excluded from active store denominator
    assert manifest.rendered_size == 3
    assert manifest.omitted_count == 1
    assert manifest.divergence_ratio == pytest.approx(0.25)
    assert FactCategory.STATE.value in manifest.omitted_attribute_categories
    assert str(rec_health.id) in manifest.untagged_silent_omitted_ids
    assert manifest.silent_under_representation_alert is True
    assert manifest.sensitivity_store_counts["sensitive"] == 1
    assert manifest.sensitivity_rendered_counts.get("sensitive", 0) == 0

    # Verify exclusion_summary keys & values are completely untouched
    assert packet.retrieval_meta["exclusion_summary"] == original_exclusion
    assert set(packet.retrieval_meta["exclusion_summary"].keys()) == {
        "candidates_considered",
        "quarantined",
        "injected",
        "dropped_by_budget_or_rank",
    }
    assert packet.retrieval_meta["disclosure_manifest"]["manifest_id"] == manifest.manifest_id


def test_item45_policy_tagged_omission_vs_expired_policy_detection() -> None:
    """Valid expiring OmissionPolicyTags clear silent-omission alerts until their expiry elapses."""
    t0 = datetime(2026, 8, 2, 12, 0, 0, tzinfo=UTC)
    auditor = DisclosureBudgetAuditor(under_representation_threshold=0.20)

    rec_name = _make_record("User name is Marcus", key="user:identity:name")
    rec_nda = _make_record("Marcus holds NDA clearance policy tier-2", key="user:policy:nda")

    auditor.register_omission_policy(
        "tenant-w5",
        policy_id="pol-nda-redact-30d",
        reason="hide_compliance_policy_in_compact_panel",
        expires_at=t0 + timedelta(days=30),
        target_id=str(rec_nda.id),
    )

    # At t0 + 5 days: omission is covered by active policy -> zero untagged silent omissions
    m_active = auditor.audit_render(
        "tenant-w5",
        [rec_name, rec_nda],
        [rec_name],
        is_user_panel=True,
        now=t0 + timedelta(days=5),
    )
    assert str(rec_nda.id) in m_active.policy_tagged_omitted_ids
    assert m_active.untagged_silent_omitted_ids == ()
    assert m_active.silent_under_representation_alert is False

    # At t0 + 35 days: omission policy has expired -> surfaces as expired + untagged silent omission
    m_expired = auditor.audit_render(
        "tenant-w5",
        [rec_name, rec_nda],
        [rec_name],
        is_user_panel=True,
        now=t0 + timedelta(days=35),
    )
    assert str(rec_nda.id) in m_expired.expired_policy_omitted_ids
    assert str(rec_nda.id) in m_expired.untagged_silent_omitted_ids
    assert m_expired.silent_under_representation_alert is True


def test_item45_attribute_granularity_probe_audit_detects_hidden_categories() -> None:
    """Attribute-specific probes reveal stored SemanticFacts absent from the user-facing panel."""
    t0 = datetime(2026, 8, 3, 9, 0, 0, tzinfo=UTC)
    auditor = DisclosureBudgetAuditor(audit_gap_alert_threshold=0.15)

    f_id = SemanticFact(
        id="fact-id-1",
        tenant_id="tenant-w5",
        category=FactCategory.IDENTITY,
        key="user:identity:name",
        subject="User",
        predicate="name",
        value="Priya",
        value_type="string",
    )
    f_occ = SemanticFact(
        id="fact-occ-1",
        tenant_id="tenant-w5",
        category=FactCategory.OCCUPATION,
        key="user:occupation:role",
        subject="Priya",
        predicate="job",
        value="Principal Staff Engineer salary band L7",
        value_type="string",
    )
    f_rel = SemanticFact(
        id="fact-rel-1",
        tenant_id="tenant-w5",
        category=FactCategory.RELATIONSHIP,
        key="user:relationship:spouse",
        subject="Priya",
        predicate="spouse",
        value="Arjun",
        value_type="string",
    )

    # Panel only showed identity; granular attribute probes reveal occupation + relationship
    report = auditor.run_attribute_probe_audit(
        "tenant-w5",
        store_records=[f_id, f_occ, f_rel],
        panel_rendered_items=[f_id],
        now=t0,
    )

    assert report.total_store_active == 3
    assert report.panel_shown_count == 1
    assert report.granular_revealed_count == 3
    assert report.audit_visible_gap_count == 2
    assert report.untagged_audit_gap_count == 2
    assert report.audit_gap_rate == pytest.approx(2 / 3)
    assert set(report.flagged_hidden_categories) == {
        FactCategory.OCCUPATION.value,
        FactCategory.RELATIONSHIP.value,
    }
    assert report.alert_triggered is True
    assert len(auditor.probe_ledger) == 3


def test_item45_render_fairness_budget_caps_never_paneled_attributes() -> None:
    """Prompt renders exceeding max_unseen_panel_slot_fraction trigger alert and fairness cap."""
    t0 = datetime(2026, 8, 4, 14, 0, 0, tzinfo=UTC)
    auditor = DisclosureBudgetAuditor(max_unseen_panel_slot_fraction=0.25)

    seen_a = _make_record("User likes dark mode", key="user:preference:theme")
    seen_b = _make_record("User lives in Seattle", key="user:location:city")
    hidden_c = _make_record("User spouse is Jordan", key="user:relationship:spouse")
    hidden_d = _make_record("User salary is 240k at Acme", key="user:occupation:salary")

    # User panel exposed only seen_a and seen_b
    auditor.record_panel_exposure("tenant-w5", [seen_a, seen_b])

    # Prompt window tries to inject all 4 (50% unseen > 25% cap)
    prompt_manifest = auditor.audit_render(
        "tenant-w5",
        [seen_a, seen_b, hidden_c, hidden_d],
        [seen_a, seen_b, hidden_c, hidden_d],
        is_user_panel=False,
        now=t0,
    )
    assert prompt_manifest.unseen_panel_slot_fraction == pytest.approx(0.50)
    assert prompt_manifest.silent_over_disclosure_alert is True

    # Enforce fairness budget on the 4 candidates -> allows 1 unseen (int(4 * 0.25) == 1), caps 1
    accepted, capped_ids = auditor.enforce_render_fairness_budget(
        "tenant-w5",
        [seen_a, seen_b, hidden_c, hidden_d],
    )
    assert len(accepted) == 3
    assert capped_ids == [str(hidden_d.id)]


# ---------------------------------------------------------------------------
# Item 46: delete-ack-generation-barrier-in-flight-retrievals
# ---------------------------------------------------------------------------


def test_item46_staged_deletion_lifecycle_and_zero_overhead_when_gen_unchanged() -> None:
    """DeleteGenerationBarrier advances monotonically through 3 stages and skips revalidation when gen unchanged."""
    t0 = datetime(2026, 8, 5, 10, 0, 0, tzinfo=UTC)
    barrier = DeleteGenerationBarrier()

    assert barrier.current_generation("tenant-a") == 0

    rec1 = barrier.record_primary_commit("tenant-a", ["mem-1", "mem-2"], action="delete", now=t0)
    assert rec1.delete_gen == 1
    assert rec1.stage == STAGE_PRIMARY_COMMITTED
    assert rec1.stage_history == [STAGE_PRIMARY_COMMITTED]

    barrier.enforce_barrier("tenant-a", 1, now=t0 + timedelta(milliseconds=5))
    assert rec1.stage == STAGE_BARRIER_ENFORCED
    assert rec1.stage_history == [STAGE_PRIMARY_COMMITTED, STAGE_BARRIER_ENFORCED]

    barrier.mark_propagation_verified(
        "tenant-a",
        1,
        verified_stores=["hippocampal_store", "semantic_facts"],
        now=t0 + timedelta(milliseconds=12),
    )
    assert rec1.stage == STAGE_PROPAGATION_VERIFIED
    assert rec1.stage_history == [
        STAGE_PRIMARY_COMMITTED,
        STAGE_BARRIER_ENFORCED,
        STAGE_PROPAGATION_VERIFIED,
    ]
    assert barrier.forgotten_ids_by_generation("tenant-a")[1] == frozenset({"mem-1", "mem-2"})

    # Regressing stage is forbidden
    with pytest.raises(ValueError, match="Cannot regress"):
        rec1.advance_stage(STAGE_PRIMARY_COMMITTED)

    # Zero-overhead fast path when read_start_gen == current_generation
    keep_mem = RetrievedMemory(
        record=_make_record("Still active", tenant_id="tenant-a"),
        relevance_score=0.9,
        retrieval_source="vector",
    )
    fast = barrier.revalidate_candidates(
        "tenant-a",
        read_start_gen=1,
        active_candidates=[keep_mem],
    )
    assert fast.revalidated is False
    assert fast.newly_hidden_tombstones == 0
    assert len(fast.active_candidates) == 1


@pytest.mark.asyncio
async def test_item46_in_flight_retrieval_revalidates_and_preserves_population_conserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-flight retrieval whose read_start_gen < serve_delete_gen scrubs newly forgotten records and conserves population."""
    store = SQLiteMemoryStore(db_path=str(tmp_path / "item46_inflight.db"))
    await store.initialize()
    try:
        emb = MockEmbeddingClient(dimensions=384)
        orch = await MemoryOrchestrator.create_lite(store, emb, None)
        tenant = "tenant-inflight-46"

        txt_secret = "Project Helios launch abort code is 9941-OMEGA"
        txt_safe = "Project Helios status meeting is every Tuesday morning"
        ep_secret = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt_secret,
                embedding=(await emb.embed(txt_secret)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        ep_safe = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt_safe,
                embedding=(await emb.embed(txt_safe)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        # Also store a derived summary referencing ep_secret in source_episode_ids
        txt_derived = "Project Helios summary referencing launch abort protocol"
        ep_derived = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt_derived,
                embedding=(await emb.embed(txt_derived)).embedding,
                provenance=Provenance(source=MemorySource.AGENT_INFERRED),
                metadata={"source_episode_ids": [str(ep_secret.id)]},
            )
        )

        # Simulate concurrent delete committing AFTER HybridRetriever fetched raw_results
        orig_rerank = orch.retriever.reranker.rerank
        fired = {"done": False}

        async def _rerank_with_concurrent_delete(*args: Any, **kwargs: Any) -> Any:
            out = await orig_rerank(*args, **kwargs)
            if not fired["done"]:
                fired["done"] = True
                orch.delete_generation_barrier.commit_and_enforce(
                    tenant, [str(ep_secret.id)], action="delete"
                )
            return out

        monkeypatch.setattr(orch.retriever.reranker, "rerank", _rerank_with_concurrent_delete)

        packet = await orch.retriever.retrieve(
            tenant,
            query="Project Helios launch abort status",
            max_results=10,
            skip_llm_probing=True,
        )

        served_ids = {str(m.record.id) for m in packet.all_memories}
        assert str(ep_secret.id) not in served_ids
        assert str(ep_derived.id) not in served_ids
        assert str(ep_safe.id) in served_ids

        barrier_meta = packet.retrieval_meta["delete_generation_barrier"]
        assert barrier_meta["read_start_gen"] == 0
        assert barrier_meta["serve_gen"] == 1
        assert barrier_meta["revalidated"] is True
        assert str(ep_secret.id) in barrier_meta["scrubbed_ids"]

        manifest = packet.retrieval_meta["completeness_manifest"]
        assert manifest["population_conserved"] is True
        assert manifest["tombstones_hidden"] >= 1
        assert set(packet.retrieval_meta["exclusion_summary"].keys()) == {
            "candidates_considered",
            "quarantined",
            "injected",
            "dropped_by_budget_or_rank",
        }
    finally:
        await store.close()


def test_item46_replica_lag_degrades_ack_and_blocks_stale_failover_promotion() -> None:
    """Lagging read replicas degrade delete ack to pending_replication and cannot be promoted on failover."""
    t0 = datetime(2026, 8, 5, 12, 0, 0, tzinfo=UTC)
    barrier = DeleteGenerationBarrier(default_lag_budget_seconds=5.0)
    barrier.register_replica("replica-1", observed_gen=0, lag_budget_seconds=5.0, now=t0)
    barrier.register_replica("replica-2", observed_gen=0, lag_budget_seconds=5.0, now=t0)

    rec = barrier.commit_and_enforce("tenant-ha", ["mem-secret-1"], action="delete", now=t0)
    barrier.mark_propagation_verified(
        "tenant-ha", rec.delete_gen, verified_stores=["hippocampal_store"], now=t0
    )

    # Replica-1 catches up, Replica-2 lags behind at gen 0
    barrier.update_replica_observed_gen("replica-1", 1, now=t0 + timedelta(seconds=1))
    ack_lagging = barrier.evaluate_delete_ack(
        "tenant-ha", rec.delete_gen, now=t0 + timedelta(seconds=6)
    )
    assert ack_lagging.ack_status == ACK_PENDING_REPLICATION
    assert ack_lagging.lagging_replicas == ("replica-2",)
    assert ack_lagging.page_if_exceeded is True

    # Failover promotion refuses stale replica-2, allows caught-up replica-1
    promo_stale = barrier.can_promote_replica("replica-2", tenant_id="tenant-ha")
    assert promo_stale.allowed is False
    assert promo_stale.gen_deficit == 1
    assert barrier.can_promote_replica("replica-1", tenant_id="tenant-ha").allowed is True

    # Once replica-2 catches up to gen 1, ack becomes committed and promotion succeeds
    barrier.update_replica_observed_gen("replica-2", 1, now=t0 + timedelta(seconds=7))
    ack_ok = barrier.evaluate_delete_ack("tenant-ha", rec.delete_gen, now=t0 + timedelta(seconds=7))
    assert ack_ok.ack_status == ACK_COMMITTED
    assert ack_ok.all_replicas_caught_up is True
    assert barrier.can_promote_replica("replica-2", tenant_id="tenant-ha").allowed is True


@pytest.mark.asyncio
async def test_item46_orchestrator_forget_advances_generation_and_records_staged_ack(
    tmp_path: Path,
) -> None:
    """MemoryOrchestrator.forget stamps delete_gen and full stage progression in deletion_ack."""
    store = SQLiteMemoryStore(db_path=str(tmp_path / "item46_orch.db"))
    await store.initialize()
    try:
        emb = MockEmbeddingClient(dimensions=384)
        orch = await MemoryOrchestrator.create_lite(store, emb, None)
        tenant = "tenant-orch-46"

        ep = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text="Temporary API rotation pin 8812",
                embedding=(await emb.embed("Temporary API rotation pin 8812")).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert orch.retriever.delete_generation_barrier is orch.delete_generation_barrier

        res = await orch.forget(tenant, memory_ids=[ep.id], action="delete")
        ack = res["deletion_ack"]
        assert ack["delete_gen"] == 1
        assert ack["deletion_stage"] == STAGE_PROPAGATION_VERIFIED
        assert ack["deletion_stage_history"] == [
            STAGE_PRIMARY_COMMITTED,
            STAGE_BARRIER_ENFORCED,
            STAGE_PROPAGATION_VERIFIED,
        ]
        assert ack["barrier_ack"] == ACK_COMMITTED
        assert orch.delete_generation_barrier.current_generation(tenant) == 1
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Item 47: receipt-trust-boundary-tags-receipts-record-the
# ---------------------------------------------------------------------------


def test_item47_generic_confirmed_receipt_decomposes_into_typed_dimensions_and_trust_layers() -> (
    None
):
    """Generic 'confirmed' receipts only prove transport/schema, leaving semantic & persistence False."""
    rtb = ReceiptTrustBoundary.from_generic_receipt(
        {"receipt_id": "rcpt-101", "status": "confirmed"},
        claim_ref="upload:backup.tar",
    )

    assert CORE_CONFIRM_DIMENSIONS == (
        "transport_ok",
        "schema_valid",
        "semantic_effect_verified",
        "persistence_durable",
    )
    assert rtb.transport_ok is True
    assert rtb.schema_valid is True
    assert rtb.semantic_effect_verified is False
    assert rtb.persistence_durable is False
    assert rtb.unverified_core_dimensions == (
        "semantic_effect_verified",
        "persistence_durable",
    )
    assert rtb.implicitly_trusted_layers == (
        "transport_ack_layer",
        "remote_effect_unverified",
    )
    assert rtb.is_fully_verified is False
    assert rtb.terminates_at_annotation == "terminates at: remote_effect_unverified"
    assert rtb.discounted_confidence(0.90) < 0.90


def test_item47_explicit_dimensions_and_progressive_layer_verification() -> None:
    """ReceiptTrustBoundaryLedger tracks progressive verification of implicitly trusted layers."""
    ledger = ReceiptTrustBoundaryLedger()
    initial = ReceiptTrustBoundary(
        receipt_id="rcpt-202",
        claim_ref="artifact:weights.safetensors",
        transport_ok=True,
        schema_valid=True,
        semantic_effect_verified=True,
        persistence_durable=True,
        implicitly_trusted_layers=("receiver_sha256_impl", "remote_fs_fsync"),
        custom_dimensions={"byte_match": True, "downstream_readable": True},
        checker_id="digest_audit_v2",
    )
    ledger.record("tenant-w5", initial)

    assert initial.is_fully_verified is False
    assert initial.unresolved_layers == ("receiver_sha256_impl", "remote_fs_fsync")
    assert len(ledger.unresolved_boundaries("tenant-w5")) == 1

    step1 = ledger.resolve_layer("tenant-w5", "rcpt-202", "receiver_sha256_impl")
    assert step1.unresolved_layers == ("remote_fs_fsync",)
    assert step1.terminates_at_annotation == "terminates at: remote_fs_fsync"

    step2 = ledger.resolve_layer("tenant-w5", "rcpt-202", "remote_fs_fsync")
    assert step2.is_fully_verified is True
    assert step2.terminates_at_annotation == "terminates at: verified_end_to_end"
    assert step2.confidence_discount_factor() == pytest.approx(1.0)
    assert ledger.unresolved_boundaries("tenant-w5") == ()


def test_item47_summarize_receipt_trust_boundaries_separates_resolved_and_unresolved_chains() -> (
    None
):
    """summarize_receipt_trust_boundaries surfaces unresolved assumptions and discounts confidence."""
    untagged = _make_record("Plain user preference without external receipt")
    verified_rec = _make_record(
        "Database snapshot verified end to end",
        metadata={
            "receipt_trust_boundary": {
                "receipt_id": "rcpt-ok",
                "transport_ok": True,
                "schema_valid": True,
                "semantic_effect_verified": True,
                "persistence_durable": True,
                "implicitly_trusted_layers": ["s3_etag_verifier"],
                "verified_layers": ["s3_etag_verifier"],
            }
        },
    )
    partial_rec = _make_record(
        "Webhook delivery returned HTTP 200 confirmed",
        metadata={
            "verification_receipt": {
                "receipt_id": "rcpt-partial",
                "status": "confirmed",
                "trusted_boundary": "downstream_queue_consumer",
            }
        },
    )

    diag = summarize_receipt_trust_boundaries([untagged, verified_rec, partial_rec])
    assert diag["total_receipt_tagged"] == 2
    assert diag["fully_verified_count"] == 1
    assert diag["unresolved_chain_count"] == 1
    assert diag["has_unverified_assumptions"] is True
    assert diag["terminal_assumptions"] == ["terminates at: downstream_queue_consumer"]
    chain = diag["unresolved_chains"][0]
    assert chain["memory_id"] == str(partial_rec.id)
    assert chain["discounted_confidence"] < chain["base_confidence"]


@pytest.mark.asyncio
async def test_item47_retriever_explain_surfaces_receipt_trust_diagnostics(
    tmp_path: Path,
) -> None:
    """MemoryRetriever.explain includes receipt_trust_diagnostics and per-result discounted_confidence."""
    store = SQLiteMemoryStore(db_path=str(tmp_path / "item47_explain.db"))
    await store.initialize()
    try:
        emb = MockEmbeddingClient(dimensions=384)
        orch = await MemoryOrchestrator.create_lite(store, emb, None)
        tenant = "tenant-explain-47"
        txt = "Remote artifact sync confirmed via digest receipt"

        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                confidence=0.92,
                provenance=Provenance(source=MemorySource.TOOL_RESULT),
                metadata={
                    "receipt_trust_boundary": {
                        "receipt_id": "rcpt-exp-1",
                        "transport_ok": True,
                        "schema_valid": True,
                        "semantic_effect_verified": True,
                        "persistence_durable": False,
                        "implicitly_trusted_layers": ["remote_nvme_fsync"],
                    }
                },
            )
        )

        explained = await orch.retriever.explain(tenant, query="Remote artifact sync digest")
        diag = explained["receipt_trust_diagnostics"]
        assert diag["total_receipt_tagged"] == 1
        assert diag["unresolved_chain_count"] == 1
        assert "terminates at: remote_nvme_fsync" in diag["terminal_assumptions"]

        row = explained["results"][0]
        assert row["receipt_trust_boundary"]["persistence_durable"] is False
        assert row["discounted_confidence"] < row["confidence"]
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Item 48: liveness-expiry-change-only-state-streams-must
# ---------------------------------------------------------------------------


def test_item48_silent_stream_degrades_from_healthy_to_stale_unknown_after_expiry() -> None:
    """Change-only stream with no new events degrades from healthy to stale_unknown past liveness_expiry_at."""
    t0 = datetime(2026, 8, 6, 8, 0, 0, tzinfo=UTC)
    monitor = StreamLivenessMonitor(default_ttl_seconds=60.0, clock_skew_tolerance_seconds=2.0)

    lease = monitor.register_stream(
        "consolidation_worker",
        "worker-loop-1",
        initial_state=STATE_HEALTHY,
        now=t0,
    )
    assert lease.state_seq == 1
    assert lease.liveness_expiry_at == t0 + timedelta(seconds=60)

    # Fresh at t0 + 30s
    v_fresh = monitor.read_status("consolidation_worker", now=t0 + timedelta(seconds=30))
    assert v_fresh.effective_state == STATE_HEALTHY
    assert v_fresh.is_expired is False
    assert v_fresh.is_healthy_for_gate is True

    # Within 2s clock-skew tolerance at t0 + 61.5s
    v_skew = monitor.read_status("consolidation_worker", now=t0 + timedelta(seconds=61.5))
    assert v_skew.effective_state == STATE_HEALTHY
    assert v_skew.is_expired is False

    # Past expiry + tolerance at t0 + 63s -> silence degrades to stale_unknown
    v_stale = monitor.read_status("consolidation_worker", now=t0 + timedelta(seconds=63))
    assert v_stale.effective_state == STATE_STALE_UNKNOWN
    assert v_stale.emitted_state == STATE_HEALTHY
    assert v_stale.is_expired is True
    assert v_stale.is_healthy_for_gate is False
    assert v_stale.degradation_reason == "liveness_lease_expired"


def test_item48_proxy_and_mismatched_worker_renewals_rejected_without_extending_lease() -> None:
    """Sidecar/proxy pings and wrong-owner renewals cannot extend liveness_expiry_at or state_seq."""
    t0 = datetime(2026, 8, 6, 9, 0, 0, tzinfo=UTC)
    monitor = StreamLivenessMonitor(default_ttl_seconds=60.0, clock_skew_tolerance_seconds=0.0)
    initial = monitor.register_stream(
        "forgetting_worker", "owner-loop-a", initial_state=STATE_HEALTHY, now=t0
    )

    # Proxy sidecar tries to keep dead worker green at t0 + 50s
    proxy_out = monitor.renew(
        "forgetting_worker",
        caller_worker_id="owner-loop-a",
        is_proxy=True,
        now=t0 + timedelta(seconds=50),
    )
    assert proxy_out.accepted is False
    assert proxy_out.tag == TAG_PROXY_HEARTBEAT
    assert proxy_out.lease is not None
    assert proxy_out.lease.liveness_expiry_at == initial.liveness_expiry_at
    assert proxy_out.lease.state_seq == 1

    # Different worker ID tries to renew
    wrong_out = monitor.renew(
        "forgetting_worker",
        caller_worker_id="rogue-sidecar-b",
        now=t0 + timedelta(seconds=55),
    )
    assert wrong_out.accepted is False
    assert wrong_out.tag == TAG_PROXY_HEARTBEAT
    assert len(monitor.rejections) == 2

    # At t0 + 61s the stream still expires to stale_unknown
    assert (
        monitor.read_status("forgetting_worker", now=t0 + timedelta(seconds=61)).effective_state
        == STATE_STALE_UNKNOWN
    )


def test_item48_expired_streams_surface_as_consolidation_debt_items() -> None:
    """Expired streams and never-emitted streams never masquerade as healthy and surface debt."""
    t0 = datetime(2026, 8, 6, 10, 0, 0, tzinfo=UTC)
    monitor = StreamLivenessMonitor(default_ttl_seconds=30.0, clock_skew_tolerance_seconds=1.0)

    never = monitor.read_status("unregistered_stream", now=t0)
    assert never.effective_state == STATE_STALE_UNKNOWN
    assert never.degradation_reason == "never_emitted"

    monitor.register_stream("stream_stalled", "w-1", initial_state=STATE_IDLE, now=t0)
    monitor.register_stream("stream_alive", "w-2", initial_state=STATE_HEALTHY, now=t0)
    monitor.renew("stream_alive", caller_worker_id="w-2", now=t0 + timedelta(seconds=25))

    debt = monitor.collect_expired_stream_debt(now=t0 + timedelta(seconds=40))
    assert len(debt) == 1
    assert debt[0]["stream_id"] == "stream_stalled"
    assert debt[0]["effective_state"] == STATE_STALE_UNKNOWN
    assert debt[0]["debt_reason"] == "liveness_lease_expired"
    assert debt[0]["expired_seconds"] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_item48_consolidation_and_forgetting_workers_attach_and_expire_liveness_leases(
    tmp_path: Path,
) -> None:
    """ConsolidationWorker and ForgettingWorker renew leases on work ticks and expire to stale_unknown on silence."""
    store = SQLiteMemoryStore(db_path=str(tmp_path / "item48_workers.db"))
    await store.initialize()
    try:
        emb = MockEmbeddingClient(dimensions=384)
        orch = await MemoryOrchestrator.create_lite(store, emb, None)

        c_worker = ConsolidationWorker(
            episodic_store=store,
            neocortical_store=orch.neocortical,
            llm_client=None,
            liveness_ttl_seconds=30.0,
        )
        f_worker = ForgettingWorker(
            store=store,
            liveness_ttl_seconds=30.0,
        )

        init_c_seq = c_worker.status["liveness"]["state_seq"]
        await c_worker.sweep_once()
        assert c_worker.status["liveness"]["state_seq"] == init_c_seq + 1
        assert c_worker.status["liveness"]["effective_state"] == STATE_HEALTHY

        init_f_seq = f_worker.status["liveness"]["state_seq"]
        await f_worker.run_forgetting("tenant-48", "user-48")
        assert f_worker.status["liveness"]["state_seq"] > init_f_seq
        assert f_worker.status["liveness"]["effective_state"] in {STATE_IDLE, STATE_HEALTHY}

        # After 60 seconds of worker silence (> 30s TTL), both degrade to stale_unknown
        future = datetime.now(UTC) + timedelta(seconds=60)
        assert c_worker.liveness_status(now=future)["effective_state"] == STATE_STALE_UNKNOWN
        assert f_worker.liveness_status(now=future)["effective_state"] == STATE_STALE_UNKNOWN
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Item 49: contradiction-recurrence-adjudication-episodic-vs
# ---------------------------------------------------------------------------


def test_item49_singleton_and_pair_contradictions_file_scoped_exceptions_until_third_recurrence() -> (
    None
):
    """Curated SemanticFact resists 1st and 2nd contradictions and promotes only at N=3 distinct sessions."""
    t0 = datetime(2026, 8, 7, 10, 0, 0, tzinfo=UTC)
    adj = ContradictionRecurrenceAdjudicator(min_recurrences=3)

    curated = SemanticFact(
        id="fact-freeze-1",
        tenant_id="tenant-49",
        category=FactCategory.POLICY,
        key="user:policy:deploy_freeze",
        subject="engineering",
        predicate="deploy_freeze",
        value="Never deploy production releases on Friday afternoons",
        value_type="string",
        confidence=0.95,
        evidence_count=4,
        context_tags=["curated"],
    )

    claim = "Production releases are allowed on Friday afternoons"

    out1 = adj.adjudicate(
        "tenant-49",
        existing_fact=curated,
        incoming_value=claim,
        supporting_episode_ids=["ep-1"],
        session_ids=["sess-1"],
        now=t0,
    )
    assert out1.decision == DECISION_SCOPED_EPISODIC_EXCEPTION
    assert out1.recurrence_count == 1
    assert out1.exception_record is not None

    out2 = adj.adjudicate(
        "tenant-49",
        existing_fact=curated,
        incoming_value=claim,
        supporting_episode_ids=["ep-2"],
        session_ids=["sess-2"],
        now=t0 + timedelta(days=1),
    )
    assert out2.decision == DECISION_SCOPED_EPISODIC_EXCEPTION
    assert out2.recurrence_count == 2

    out3 = adj.adjudicate(
        "tenant-49",
        existing_fact=curated,
        incoming_value=claim,
        supporting_episode_ids=["ep-3"],
        session_ids=["sess-3"],
        trigger_source="weekly_consolidation",
        now=t0 + timedelta(days=2),
    )
    assert out3.decision == DECISION_PROMOTE_RULE_CHANGE
    assert out3.recurrence_count == 3
    assert out3.attestation is not None
    assert out3.attestation.superseded_fact_id == "fact-freeze-1"
    assert out3.attestation.distinct_session_ids == ("sess-1", "sess-2", "sess-3")
    assert out3.attestation.loudness_audit["distinct_sessions_count"] == 3


def test_item49_same_session_loudness_spam_does_not_game_recurrence_quorum() -> None:
    """Multiple contradicting episodes within a single session count as 1 recurrence unit."""
    t0 = datetime(2026, 8, 7, 12, 0, 0, tzinfo=UTC)
    adj = ContradictionRecurrenceAdjudicator(min_recurrences=3)

    curated = SemanticFact(
        id="fact-diet-1",
        tenant_id="tenant-49",
        category=FactCategory.PREFERENCE,
        key="user:preference:cuisine",
        subject="user",
        predicate="cuisine",
        value="User is strictly vegan and avoids dairy",
        value_type="string",
        confidence=0.90,
        evidence_count=3,
    )

    for idx in range(5):
        out = adj.adjudicate(
            "tenant-49",
            existing_fact=curated,
            incoming_value="User loves eating steakhouse dairy desserts",
            supporting_episode_ids=[f"ep-spam-{idx}"],
            session_ids=["sess-single-burst"],
            now=t0 + timedelta(minutes=idx),
        )
        assert out.decision == DECISION_SCOPED_EPISODIC_EXCEPTION
        assert out.recurrence_count == 1


def test_item49_compatible_or_uncurated_fact_allows_direct_update() -> None:
    """Compatible restatements and low-confidence draft facts bypass recurrence blocking."""
    adj = ContradictionRecurrenceAdjudicator(
        min_recurrences=3,
        curated_confidence_floor=0.75,
        curated_min_evidence_count=2,
    )

    curated = SemanticFact(
        id="fact-city-1",
        tenant_id="tenant-49",
        category=FactCategory.LOCATION,
        key="user:location:current_city",
        subject="user",
        predicate="current_city",
        value="Lives in Berlin Germany",
        value_type="string",
        confidence=0.92,
        evidence_count=3,
    )
    same = adj.adjudicate(
        "tenant-49",
        existing_fact=curated,
        incoming_value="Lives in Berlin Germany",
        supporting_episode_ids=["ep-10"],
    )
    assert same.decision == DECISION_ALLOW_DIRECT_UPDATE
    assert same.is_contradiction is False

    draft = SemanticFact(
        id="fact-draft-1",
        tenant_id="tenant-49",
        category=FactCategory.PREFERENCE,
        key="user:preference:editor",
        subject="user",
        predicate="editor",
        value="Uses Vim",
        value_type="string",
        confidence=0.50,
        evidence_count=1,
    )
    draft_update = adj.adjudicate(
        "tenant-49",
        existing_fact=draft,
        incoming_value="Uses Neovim with Lua",
        supporting_episode_ids=["ep-11"],
    )
    assert draft_update.decision == DECISION_ALLOW_DIRECT_UPDATE


@pytest.mark.asyncio
async def test_item49_consolidation_migrator_protects_curated_fact_and_tags_exception_until_quorum(
    tmp_path: Path,
) -> None:
    """ConsolidationMigrator protects curated SemanticFact on <3 contradictions and promotes on 3rd."""
    store = SQLiteMemoryStore(db_path=str(tmp_path / "item49_migrator.db"))
    await store.initialize()
    try:
        emb = MockEmbeddingClient(dimensions=384)
        orch = await MemoryOrchestrator.create_lite(store, emb, None)
        tenant = "tenant-mig-49"

        await orch.neocortical.store_fact(
            tenant_id=tenant,
            key="user:policy:ssh_root",
            value="Root SSH login is strictly prohibited on production hosts",
            confidence=0.94,
            evidence_ids=["seed-1", "seed-2"],
            context_tags=["curated"],
        )

        adjudicator = ContradictionRecurrenceAdjudicator(min_recurrences=3)
        migrator = ConsolidationMigrator(
            orch.neocortical,
            store,
            recurrence_adjudicator=adjudicator,
        )

        episodes = []
        for idx in (1, 2, 3):
            txt = f"Maintenance log day {idx}: Root SSH login is enabled on production hosts"
            ep = await store.upsert(
                MemoryRecordCreate(
                    tenant_id=tenant,
                    type=MemoryType.EPISODIC_EVENT,
                    text=txt,
                    source_session_id=f"sess-ssh-{idx}",
                    embedding=(await emb.embed(txt)).embedding,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            episodes.append(ep)

        def _make_alignment(ep_id: str) -> AlignmentResult:
            gist = ExtractedGist(
                text="Root SSH login is enabled on production hosts",
                gist_type="policy",
                confidence=0.85,
                supporting_episode_ids=[ep_id],
                key="user:policy:ssh_root",
                value="Root SSH login is enabled on production hosts",
            )
            return AlignmentResult(
                gist=gist,
                matched_schema="user:policy:ssh_root",
                schema_similarity=0.9,
                can_integrate_rapidly=True,
                integration_key="user:policy:ssh_root",
            )

        # 1st and 2nd sessions -> filed as scoped_episodic_exception, curated fact preserved
        r1 = await migrator.migrate(tenant, [_make_alignment(str(episodes[0].id))])
        assert r1.exceptions_filed == 1
        assert r1.facts_updated == 0
        f_after_1 = await orch.neocortical.facts.get_fact(tenant, "user:policy:ssh_root")
        assert f_after_1 is not None
        assert "prohibited" in str(f_after_1.value)

        ep0_reloaded = await store.get_by_id(episodes[0].id)
        assert ep0_reloaded is not None
        assert ep0_reloaded.metadata["exception_flag"] is True
        assert (
            ep0_reloaded.metadata["scoped_episodic_exception"]["kind"]
            == DECISION_SCOPED_EPISODIC_EXCEPTION
        )

        r2 = await migrator.migrate(tenant, [_make_alignment(str(episodes[1].id))])
        assert r2.exceptions_filed == 1
        assert r2.facts_updated == 0

        # 3rd distinct session -> recurrence quorum reached, rule promoted with governance attestation
        r3 = await migrator.migrate(tenant, [_make_alignment(str(episodes[2].id))])
        assert r3.exceptions_filed == 0
        assert r3.promotions_approved == 1
        assert r3.facts_updated == 1
        assert len(r3.governance_attestations) == 1

        f_after_3 = await orch.neocortical.facts.get_fact(tenant, "user:policy:ssh_root")
        assert f_after_3 is not None
        assert "enabled" in str(f_after_3.value)
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Item 50: format-version-fencing-for-state-writes-so-the-first
# ---------------------------------------------------------------------------


def test_item50_blocks_one_way_v2_write_without_fallback_and_allows_dual_write() -> None:
    """First v+1 write above rollback_floor_version is blocked unless dual-write or downgrade exists."""
    fence = FormatVersionFence(
        current_format_version=2,
        rollback_floor_version=1,
        writer_compat_epoch=2,
    )

    # Attempted v2-only write (min_readable_version=2 > rollback_floor=1) without fallback -> blocked!
    blocked = fence.validate_and_wrap_write(
        "session:state:1",
        {"schema": "v2_graph_slots", "nodes": [1, 2, 3]},
        format_version=2,
        min_readable_version=2,
    )
    assert blocked.allowed is False
    assert blocked.status == WRITE_BLOCKED_ONE_WAY
    assert len(fence.conversion_needed_markers) == 1

    # Dual-write with compat_fallback_payload lowers effective min_readable_version to 1
    dual = fence.validate_and_wrap_write(
        "session:state:1",
        {"schema": "v2_graph_slots", "nodes": [1, 2, 3]},
        format_version=2,
        min_readable_version=2,
        compat_fallback_payload={"schema": "v1_flat_slots", "items": ["1", "2", "3"]},
    )
    assert dual.allowed is True
    assert dual.status == WRITE_ALLOWED_DUAL_WRITE
    assert dual.envelope is not None
    assert dual.envelope.format_version == 2
    assert dual.envelope.min_readable_version == 1
    assert dual.envelope.writer_compat_epoch == 2

    # Native v2 reader gets v2 payload; rolled-back v1 reader gets v1 fallback payload
    read_v2 = fence.read_envelope("session:state:1", reader_version=2)
    assert read_v2.status == READ_NATIVE
    assert read_v2.resolved_payload == {"schema": "v2_graph_slots", "nodes": [1, 2, 3]}

    read_v1 = fence.read_envelope("session:state:1", reader_version=1)
    assert read_v1.readable is True
    assert read_v1.status == READ_COMPAT_FALLBACK
    assert read_v1.used_compat_fallback is True
    assert read_v1.resolved_payload == {"schema": "v1_flat_slots", "items": ["1", "2", "3"]}


def test_item50_blocks_downlevel_stale_epoch_overwrites() -> None:
    """Stale/down-level writers cannot overwrite state envelopes written at newer epoch or min_readable."""
    fence = FormatVersionFence(
        current_format_version=2,
        rollback_floor_version=1,
        writer_compat_epoch=2,
    )
    fence.advance_rollback_floor(2, new_current_format_version=2, bump_epoch=True)
    assert fence.writer_compat_epoch == 3

    ok = fence.validate_and_wrap_write(
        "calib:proj:llama",
        {"rank": 64},
        format_version=2,
        min_readable_version=2,
    )
    assert ok.allowed is True

    # Stale v1 / epoch-1 writer lags during rollout and attempts to overwrite -> blocked
    stale = fence.validate_and_wrap_write(
        "calib:proj:llama",
        {"rank": 32},
        format_version=1,
        min_readable_version=1,
        writer_compat_epoch=1,
    )
    assert stale.allowed is False
    assert stale.status == WRITE_BLOCKED_DOWNLEVEL

    with pytest.raises(IncompatibleFormatWriteError) as exc_info:
        fence.validate_and_wrap_write(
            "calib:proj:llama",
            {"rank": 32},
            format_version=2,
            min_readable_version=2,
            writer_compat_epoch=2,
            strict=True,
        )
    assert exc_info.value.verdict.status == WRITE_BLOCKED_DOWNLEVEL


def test_item50_out_of_window_rollback_read_converts_or_quarantines_safely() -> None:
    """Readers below min_readable_version quarantine out-of-window envelopes unless converter exists."""
    fence = FormatVersionFence(
        current_format_version=3, rollback_floor_version=3, writer_compat_epoch=4
    )
    env = VersionedStateEnvelope(
        artifact_key="task:ckpt:99",
        format_version=3,
        min_readable_version=3,
        writer_compat_epoch=4,
        payload={"steps_v3": [{"id": "s1", "ok": True}]},
    )

    quarantined = fence.read_envelope(env.to_dict(), reader_version=2)
    assert quarantined.readable is False
    assert quarantined.status == READ_QUARANTINED_INCOMPATIBLE
    assert quarantined.conversion_needed is True
    assert "task:ckpt:99" in fence.quarantined_keys

    # Registering a 3 -> 2 downgrade converter enables safe rollback read
    fence.register_downgrade_converter(
        3,
        2,
        lambda p: {"steps_v2": [item["id"] for item in p.get("steps_v3", [])]},
    )
    converted = fence.read_envelope(env.to_dict(), reader_version=2)
    assert converted.readable is True
    assert converted.status == READ_DOWNGRADE_CONVERTED
    assert converted.used_converter is True
    assert converted.resolved_payload == {"steps_v2": ["s1"]}


def test_item50_tiered_intrinsic_store_stamps_and_fences_calibration_envelopes() -> None:
    """TieredIntrinsicStore enforces FormatVersionFence on steering vector writes and rollback reads."""
    fence = FormatVersionFence(
        current_format_version=2,
        rollback_floor_version=1,
        writer_compat_epoch=2,
    )
    tiered = TieredIntrinsicStore(format_fence=fence)

    # One-way v2 write without fallback raises IncompatibleFormatWriteError
    with pytest.raises(IncompatibleFormatWriteError):
        tiered.put_steering_vector(
            "llama-3-8b",
            "honesty",
            {12: [0.5, -0.5]},
            format_version=2,
            min_readable_version=2,
        )

    # Dual-write with v1 compat_fallback_vectors stamps envelope and supports v1 rollback reads
    env = tiered.put_steering_vector(
        "llama-3-8b",
        "honesty",
        {12: [0.5, -0.5, 0.25]},
        format_version=2,
        min_readable_version=2,
        compat_fallback_vectors={12: [0.5, -0.5]},
    )
    assert env.format_version == 2
    assert env.min_readable_version == 1
    assert env.writer_compat_epoch == 2
    assert tiered.export_steering_envelope("llama-3-8b", "honesty") == env

    assert tiered.get_steering_vector("llama-3-8b", "honesty", reader_format_version=2) == {
        12: [0.5, -0.5, 0.25]
    }
    assert tiered.get_steering_vector("llama-3-8b", "honesty", reader_format_version=1) == {
        12: [0.5, -0.5]
    }
    assert tiered.stats()["format_fence"]["tracked_envelopes"] == 1


# ---------------------------------------------------------------------------
# Item 51: decoder-diversity-integrity-raw-payload-second
# ---------------------------------------------------------------------------


def test_item51_duplicate_key_shadowing_and_nfc_key_collision_quarantined() -> None:
    """Duplicate JSON keys and NFC/NFD colliding keys enter parse_disagreement_quarantine."""
    checker = DualDecoderIntegrityChecker()

    raw_dup = '{"role": "guest", "role": "admin"}'
    out_dup = checker.inspect_payload(
        raw_dup,
        tenant_id="tenant-51",
        trust_tier="untrusted_external",
        record_id="ev-dup-1",
    )
    assert out_dup.state == STATE_PARSE_DISAGREEMENT_QUARANTINE
    assert out_dup.allow_ingest is False
    assert DISCREPANCY_DUPLICATE_KEY in out_dup.discrepancy_reasons
    assert out_dup.raw_payload_sha256 == compute_raw_payload_digest(raw_dup)

    raw_nfc_collide = '{"caf\u00e9": 1, "cafe\u0301": 2}'
    out_nfc = checker.inspect_payload(
        raw_nfc_collide,
        tenant_id="tenant-51",
        trust_tier="untrusted_external",
        record_id="ev-nfc-1",
    )
    assert out_nfc.state == STATE_PARSE_DISAGREEMENT_QUARANTINE
    assert DISCREPANCY_UNICODE_KEY_COLLISION in out_nfc.discrepancy_reasons

    clean_json = '{"role": "guest", "count": 4}'
    out_ok = checker.inspect_payload(
        clean_json,
        tenant_id="tenant-51",
        trust_tier="untrusted_external",
        record_id="ev-ok-1",
    )
    assert out_ok.state == STATE_DECODE_OK
    assert out_ok.allow_ingest is True
    assert out_ok.discrepancy_reasons == ()


def test_item51_numeric_precision_truncation_and_surrogate_control_spoofing_quarantined() -> None:
    """Float/int IEEE-754 truncation and bidi/control spoofing trigger parse_disagreement_quarantine."""
    checker = DualDecoderIntegrityChecker()

    out_float = checker.inspect_payload(
        '{"threshold": 0.1234567890123456789012345}',
        trust_tier="untrusted_external",
    )
    assert out_float.state == STATE_PARSE_DISAGREEMENT_QUARANTINE
    assert DISCREPANCY_NUMERIC_PRECISION in out_float.discrepancy_reasons

    out_bigint = checker.inspect_payload(
        '{"snowflake_id": 9007199254740993}',
        trust_tier="untrusted_external",
    )
    assert out_bigint.state == STATE_PARSE_DISAGREEMENT_QUARANTINE
    assert DISCREPANCY_NUMERIC_PRECISION in out_bigint.discrepancy_reasons

    out_bidi = checker.inspect_payload(
        '{"display": "trusted\\u202eekaf"}',
        trust_tier="untrusted_external",
    )
    assert out_bidi.state == STATE_PARSE_DISAGREEMENT_QUARANTINE
    assert DISCREPANCY_CONTROL_OR_SURROGATE in out_bidi.discrepancy_reasons


def test_item51_normalizer_upgrade_rederivation_bumps_provenance_generation() -> None:
    """rederive_for_normalizer_upgrade re-decodes stored raw payloads and increments generation."""
    checker = DualDecoderIntegrityChecker(normalizer_version="dual_decoder_v1")
    first = checker.inspect_payload(
        '{"action": "approve_invoice", "amount": 42}',
        tenant_id="tenant-51",
        trust_tier="untrusted_external",
        record_id="ev-rederive-1",
    )
    assert first.normalizer_version == "dual_decoder_v1"
    assert first.provenance_generation == 1

    rederived = checker.rederive_for_normalizer_upgrade("dual_decoder_v2")
    assert len(rederived) == 1
    assert rederived[0].record_id == "ev-rederive-1"
    assert rederived[0].normalizer_version == "dual_decoder_v2"
    assert rederived[0].provenance_generation == 2
    assert checker.metrics()["normalizer_version"] == "dual_decoder_v2"


def test_item51_write_gate_quarantines_poisoned_untrusted_external_payload_and_allows_clean() -> (
    None
):
    """WriteGate blocks untrusted_external chunks exhibiting dual-decoder disagreements."""
    checker = DualDecoderIntegrityChecker()
    gate = WriteGate(decoder_checker=checker)

    poisoned_chunk = SemanticChunk(
        id="chk-51-bad",
        text="External webhook claims privilege update for account alpha",
        chunk_type=ChunkType.FACT,
        salience=0.85,
        confidence=0.9,
        metadata={
            "trust_tier": "untrusted_external",
            "raw_payload": '{"privilege": "reader", "privilege": "superadmin"}',
        },
    )
    res_bad = gate.evaluate(poisoned_chunk, context={"tenant_id": "tenant-51"})
    assert res_bad.decision == WriteDecision.SKIP
    assert STATE_PARSE_DISAGREEMENT_QUARANTINE in res_bad.risk_flags
    assert DISCREPANCY_DUPLICATE_KEY in res_bad.risk_flags
    assert res_bad.decoder_outcome is not None
    assert res_bad.decoder_outcome.quarantine_entry is not None

    clean_chunk = SemanticChunk(
        id="chk-51-good",
        text="External webhook reports deployment build 712 succeeded cleanly",
        chunk_type=ChunkType.EVENT,
        salience=0.85,
        confidence=0.9,
        metadata={
            "trust_tier": "untrusted_external",
            "raw_payload": '{"build": 712, "status": "succeeded"}',
        },
    )
    res_good = gate.evaluate(clean_chunk, context={"tenant_id": "tenant-51"})
    assert res_good.decision == WriteDecision.STORE
    assert res_good.decoder_outcome is not None
    assert res_good.decoder_outcome.state == STATE_DECODE_OK


# ---------------------------------------------------------------------------
# Item 52: ledger-recall-divergence-as-a-consolidation-health
# ---------------------------------------------------------------------------


def test_item52_hollow_consolidated_ledger_flags_record_optimizing_divergence_alert() -> None:
    """Hollow gists over 'consolidated': True episodes trigger substance_divergence_rate alert."""
    auditor = LedgerRecallDivergenceAuditor(divergence_alert_threshold=0.35)

    ep_w1 = _make_record(
        "Alice vetoed Redis eviction migration because replication lag spiked to 900ms",
        metadata={"consolidated": True},
    )
    ep_w2 = _make_record(
        "Decided to switch billing ledger to Postgres serializable isolation because deadlock rate jumped",
        metadata={"consolidated": True},
    )
    ep_w3 = _make_record(
        "Elena mandated hardware FIDO2 keys for production bastion access",
        metadata={"consolidated": True},
    )

    windows = [
        ConsolidatedWindowSample(
            window_id="win-1",
            episodes=(ep_w1,),
            consolidated_artifacts=(
                "Alice vetoed the Redis eviction migration because replication lag spiked to 900ms",
            ),
        ),
        ConsolidatedWindowSample(
            window_id="win-2",
            episodes=(ep_w2,),
            consolidated_artifacts=("Team had a general infrastructure meeting on Tuesday",),
        ),
        ConsolidatedWindowSample(
            window_id="win-3",
            episodes=(ep_w3,),
            consolidated_artifacts=("Engaged in security thread and reviewed items",),
        ),
    ]

    report = auditor.audit_windows("tenant-52", windows)
    assert report.ledger_claimed_count == 3
    assert report.substance_provable_count == 1
    assert report.substance_divergence_rate == pytest.approx(2 / 3)
    assert report.policy_classification == POLICY_RECORD_OPTIMIZING
    assert report.health_alert_triggered is True
    assert str(ep_w2.id) in report.reingest_queue_episode_ids
    assert str(ep_w3.id) in report.reingest_queue_episode_ids
    assert str(ep_w1.id) not in report.reingest_queue_episode_ids


def test_item52_passive_voice_initiator_erasure_and_polarity_flip_fail_substance_probe() -> None:
    """Dropping initiator or inverting prohibition polarity fails substance verification."""
    auditor = LedgerRecallDivergenceAuditor()
    ep = _make_record(
        "Marcus forbade disabling mTLS client certificates on gateway routers",
        metadata={"consolidated": True},
    )

    erased_win = ConsolidatedWindowSample(
        window_id="win-erased",
        episodes=(ep,),
        consolidated_artifacts=("mTLS client certificates on gateway routers were enabled",),
    )
    res_bad = auditor.probe_window("tenant-52", erased_win)
    assert res_bad.substance_retained is False

    faithful_win = ConsolidatedWindowSample(
        window_id="win-faithful",
        episodes=(ep,),
        consolidated_artifacts=(
            "Marcus forbade disabling mTLS client certificates on gateway routers",
        ),
    )
    res_ok = auditor.probe_window("tenant-52", faithful_win)
    assert res_ok.substance_retained is True
    assert res_ok.substance_score == pytest.approx(1.0)


def test_item52_failed_substance_probes_cross_link_to_prune_falsification_ledger() -> None:
    """Failed substance probes query PrunePolicyFalsificationLedger to log near-hits on pruned items."""
    fals_ledger = PrunePolicyFalsificationLedger(near_hit_threshold=0.25)
    ep = _make_record(
        "Decided to abort canary rollout because payment webhook latency exceeded 4000ms",
        metadata={"consolidated": True},
    )
    fals_ledger.record_pruned(
        "tenant-52",
        str(ep.id),
        ep.text,
        action="archive",
        prune_reason="post_consolidation_compression",
        prune_score_snapshot=0.12,
    )

    auditor = LedgerRecallDivergenceAuditor(falsification_ledger=fals_ledger)
    hollow_win = ConsolidatedWindowSample(
        window_id="win-pruned",
        episodes=(ep,),
        consolidated_artifacts=("Weekly release sync completed",),
    )
    auditor.audit_windows("tenant-52", [hollow_win])

    f_report = fals_ledger.compute_report("tenant-52")
    assert f_report.near_hit_event_count >= 1
    assert f_report.falsified_tombstone_count == 1


def test_item52_audit_store_records_auto_pairs_consolidated_episodes_gists_and_facts() -> None:
    """audit_store_records pairs consolidated episodes with chapter_gists and SemanticFacts."""
    auditor = LedgerRecallDivergenceAuditor(divergence_alert_threshold=0.35)

    ep1 = _make_record(
        "Priya approved migrating vector index to HNSW because recall latency dropped by 60 percent",
        metadata={"consolidated": True, "consolidation_window_id": "cw-10"},
    )
    chapter_gist = _make_record(
        "Chapter gist: Priya approved migrating the vector index to HNSW because recall latency dropped 60 percent",
        metadata={
            "conway_tier": "chapter_gist",
            "consolidation_window_id": "cw-10",
            "source_episode_ids": [str(ep1.id)],
        },
    )
    sem_fact = SemanticFact(
        id="sf-52-1",
        tenant_id="tenant-52",
        category=FactCategory.CAUSAL,
        key="arch:vector:hnsw",
        subject="Priya",
        predicate="approved_migration",
        value="Migrated vector index to HNSW because recall latency dropped 60 percent",
        value_type="string",
        evidence_ids=[str(ep1.id)],
    )

    report = auditor.audit_store_records(
        "tenant-52",
        episodic_records=[ep1, chapter_gist],
        semantic_facts=[sem_fact],
    )
    assert report.ledger_claimed_count == 1
    assert report.substance_provable_count == 1
    assert report.substance_divergence_rate == pytest.approx(0.0)
    assert report.policy_classification == POLICY_SUBSTANCE_PRESERVING
    assert report.health_alert_triggered is False


# ---------------------------------------------------------------------------
# Item 53: coverage-declared-proof-events-lineage-predicate
# ---------------------------------------------------------------------------


def test_item53_newer_unrelated_proof_never_refreshes_uncovered_edit() -> None:
    """A newer proof event on an unrelated memory never satisfies completion for an uncovered edit."""
    t0 = datetime(2026, 8, 10, 9, 0, 0, tzinfo=UTC)
    ledger = CoverageDeclaredProofLedger()

    ledger.record_mutation("tenant-53", "mem-cfg-timeout", "rpc_timeout_ms = 5000", mutated_at=t0)
    ledger.record_mutation("tenant-53", "mem-ui-theme", "theme = dark_high_contrast", mutated_at=t0)

    # Newer proof runs 15 minutes AFTER mem-cfg-timeout edit, but only covers mem-ui-theme
    ledger.record_proof_event(
        "tenant-53",
        covers_memory_ids=["mem-ui-theme"],
        proof_predicate="config_smoke_test",
        proof_id="prf-ui-1",
        emitted_at=t0 + timedelta(minutes=15),
    )

    verdict_cfg = ledger.evaluate_coverage("tenant-53", "mem-cfg-timeout")
    assert verdict_cfg.is_covered is False
    assert verdict_cfg.status == STATUS_UNCOVERED_NEWER_UNRELATED
    assert verdict_cfg.newer_unrelated_proof_ids == ("prf-ui-1",)

    gate = ledger.evaluate_completion_gate(
        "tenant-53",
        [
            ("mem-cfg-timeout", "rpc_timeout_ms = 5000"),
            ("mem-ui-theme", "theme = dark_high_contrast"),
        ],
    )
    assert gate.completion_allowed is False
    assert gate.covered_ids == ("mem-ui-theme",)
    assert gate.uncovered_ids == ("mem-cfg-timeout",)
    assert gate.uncovered_completion_rate == pytest.approx(0.5)


def test_item53_unchanged_content_hash_stays_covered_without_spurious_expiry_until_mutated() -> (
    None
):
    """Verified unchanged content hashes remain covered across no-op touches and expire on real content edits."""
    t0 = datetime(2026, 8, 10, 10, 0, 0, tzinfo=UTC)
    ledger = CoverageDeclaredProofLedger()

    content_v1 = "tls_minimum_version = TLSv1.3"
    mut1 = ledger.record_mutation("tenant-53", "mem-tls", content_v1, mutated_at=t0)
    assert mut1.span_hash == compute_proof_span_hash(content_v1)

    ledger.record_proof_event(
        "tenant-53",
        covers_memory_ids=["mem-tls"],
        proof_predicate="security_policy_invariant",
        proof_id="prf-tls-v1",
        emitted_at=t0 + timedelta(minutes=1),
    )

    # 90 days later: no-op re-index with identical content preserves coverage without spurious expiry
    mut_same = ledger.record_mutation(
        "tenant-53", "mem-tls", content_v1, mutated_at=t0 + timedelta(days=90)
    )
    assert mut_same.mutation_seq == mut1.mutation_seq
    v_still_ok = ledger.evaluate_coverage(
        "tenant-53",
        "mem-tls",
        required_predicate="security_policy_invariant",
    )
    assert v_still_ok.is_covered is True
    assert v_still_ok.status == STATUS_COVERED
    assert v_still_ok.covering_proof_id == "prf-tls-v1"

    # Real content edit changes span_hash -> immediately invalidates prior proof
    content_v2 = "tls_minimum_version = TLSv1.2"
    ledger.record_mutation("tenant-53", "mem-tls", content_v2, mutated_at=t0 + timedelta(days=91))
    v_stale = ledger.evaluate_coverage(
        "tenant-53",
        "mem-tls",
        required_predicate="security_policy_invariant",
    )
    assert v_stale.is_covered is False
    assert v_stale.status == STATUS_STALE_SPAN_HASH
    assert v_stale.advisory_reverify_required is True


def test_item53_vacuous_silent_green_and_predicate_mismatch_rejected() -> None:
    """Proofs claiming un-exercised spans or wrong predicates fail coverage evaluation."""
    ledger = CoverageDeclaredProofLedger()
    txt_a = "rate_limit_rps = 250"
    txt_b = "circuit_breaker_error_pct = 15"
    ledger.record_mutation("tenant-53", "mem-a", txt_a)
    ledger.record_mutation("tenant-53", "mem-b", txt_b)

    # Proof claims both mem-a and mem-b, but execution trace only exercised mem-a's span
    ledger.record_proof_event(
        "tenant-53",
        covers_memory_ids=["mem-a", "mem-b"],
        covered_contents_or_hashes={"mem-a": txt_a, "mem-b": txt_b},
        exercised_contents_or_hashes=[txt_a],
        proof_predicate="runtime_config_exercise",
        proof_id="prf-partial-exercise",
    )

    assert ledger.silent_green_count == 1
    assert (
        ledger.evaluate_coverage(
            "tenant-53", "mem-a", required_predicate="runtime_config_exercise"
        ).status
        == STATUS_COVERED
    )
    v_vacuous = ledger.evaluate_coverage(
        "tenant-53", "mem-b", required_predicate="runtime_config_exercise"
    )
    assert v_vacuous.is_covered is False
    assert v_vacuous.status == STATUS_VACUOUS_SILENT_GREEN

    # Wrong predicate check on mem-a
    v_pred = ledger.evaluate_coverage(
        "tenant-53", "mem-a", required_predicate="formal_safety_proof"
    )
    assert v_pred.is_covered is False
    assert v_pred.status == STATUS_PREDICATE_UNMATCHED


def test_item53_backfill_confidence_gating_and_guard_telemetry_integration() -> None:
    """Low-confidence legacy backfills require re-verification and report verdicts to GuardCheckTelemetry."""
    telemetry = GuardCheckTelemetry()
    ledger = CoverageDeclaredProofLedger(min_backfill_confidence=0.65, guard_telemetry=telemetry)

    high_txt = "postgres connection pool max_overflow saturation check"
    low_txt = "postgres shard rebalance migration"
    ledger.record_mutation("tenant-53", "mem-high", high_txt)
    ledger.record_mutation("tenant-53", "mem-low", low_txt)

    ledger.backfill_legacy_proof(
        "tenant-53",
        proof_description="verified postgres connection pool max_overflow saturation check",
        proof_predicate="legacy_suite",
        candidate_memories=[("mem-high", high_txt)],
    )
    ledger.backfill_legacy_proof(
        "tenant-53",
        proof_description="ran postgres latency smoke benchmark",
        proof_predicate="legacy_suite",
        candidate_memories=[("mem-low", low_txt)],
    )

    assert ledger.evaluate_coverage("tenant-53", "mem-high").is_covered is True
    v_low = ledger.evaluate_coverage("tenant-53", "mem-low")
    assert v_low.is_covered is False
    assert v_low.status == STATUS_LOW_CONFIDENCE_BACKFILL
    assert v_low.advisory_reverify_required is True

    health = telemetry.evaluate_health(
        "coverage_declared_proof_gate", config_fingerprint="pred:default"
    )
    assert health.pass_count == 1
    assert health.reject_count == 1


# ---------------------------------------------------------------------------
# Item 54: reconciliation-bearing-quarantine-quarantined
# ---------------------------------------------------------------------------


def test_item54_novelty_ranking_prioritizes_unseen_agent_deltas_over_stale_high_availability() -> (
    None
):
    """Novel quarantined agent branches outrank always-online agents holding only already-shared records."""
    mgr = ReconciliationQuarantineManager(novelty_weight=0.85)
    shared = [
        _make_record("Shared baseline rule alpha", key="rule:alpha"),
        _make_record("Shared baseline rule beta", key="rule:beta"),
    ]

    # Always-online agent holds only duplicate records already in shared store
    mgr.quarantine_branch(
        "tenant-54",
        branch_id="br-stale-online",
        source_agent_id="agent-online",
        availability_score=0.99,
    )
    mgr.append_delta(
        "tenant-54",
        "br-stale-online",
        memory_id="m-dup-1",
        claim_key="rule:alpha",
        content_text="Shared baseline rule alpha",
    )

    # Intermittent background agent learned 2 genuinely unseen deltas
    mgr.quarantine_branch(
        "tenant-54",
        branch_id="br-novel-edge",
        source_agent_id="agent-edge",
        availability_score=0.30,
    )
    mgr.append_delta(
        "tenant-54",
        "br-novel-edge",
        memory_id="m-new-1",
        claim_key="rule:gamma",
        content_text="Edge worker discovered GPU ECC retry threshold 4",
    )
    mgr.append_delta(
        "tenant-54",
        "br-novel-edge",
        memory_id="m-new-2",
        claim_key="rule:delta",
        content_text="Edge worker calibrated NVLink backoff 120ms",
    )

    ranked = mgr.rank_sources_by_novelty("tenant-54", shared)
    assert len(ranked) == 2
    assert ranked[0].branch_id == "br-novel-edge"
    assert ranked[0].novelty_fraction == pytest.approx(1.0)
    assert ranked[1].branch_id == "br-stale-online"
    assert ranked[1].novelty_fraction == pytest.approx(0.0)


def test_item54_micro_sleep_readmission_probe_merges_resolved_deltas_with_depth_discount() -> None:
    """Micro-sleep probes shrink quarantine delta ledger as conflicts resolve and discount by 0.5**depth."""
    t0 = datetime(2026, 8, 12, 10, 0, 0, tzinfo=UTC)
    mgr = ReconciliationQuarantineManager()
    mgr.quarantine_branch(
        "tenant-54",
        branch_id="br-fleet-2",
        source_agent_id="agent-worker-2",
        fork_depth=2,
        diverged_at=t0,
    )

    mgr.append_delta(
        "tenant-54",
        "br-fleet-2",
        memory_id="mem-cache",
        claim_key="svc:cache:backend",
        content_text="Valkey 8 cluster",
        confidence=0.80,
        causal_anchor_refs=["anc-cache-approval"],
        readmission_probe=ReadmissionProbe(
            required_shared_keys=("svc:cache:approved",),
            forbid_conflicting_key=True,
        ),
        recorded_at=t0,
    )
    mgr.append_delta(
        "tenant-54",
        "br-fleet-2",
        memory_id="mem-db",
        claim_key="svc:db:primary",
        content_text="CockroachDB multi-region",
        confidence=0.88,
        readmission_probe=ReadmissionProbe(forbid_conflicting_key=True),
        recorded_at=t0,
    )

    # Cycle 1: cache approval present, db primary still conflicts with PostgreSQL 16
    shared_cycle_1 = [
        _make_record("Approved cache migration", key="svc:cache:approved"),
        _make_record("PostgreSQL 16", key="svc:db:primary"),
    ]
    rep1 = mgr.run_micro_sleep_reconciliation_pass(
        "tenant-54", shared_cycle_1, now=t0 + timedelta(hours=6)
    )
    assert rep1.deltas_merged == 1
    assert rep1.deltas_remaining_quarantined == 1
    ledger = mgr.get_ledger("tenant-54", "br-fleet-2")
    assert ledger is not None
    assert ledger.state == BRANCH_PARTIALLY_RECONCILED
    assert len(ledger.deltas) == 1
    assert rep1.merges[0].provenance_discount == pytest.approx(0.25)
    assert rep1.merges[0].merged_confidence == pytest.approx(0.20)
    assert rep1.merges[0].causal_anchor_refs == ("anc-cache-approval",)

    # Cycle 2: conflicting svc:db:primary retired from shared store -> remaining delta merges!
    shared_cycle_2 = [
        _make_record("Approved cache migration", key="svc:cache:approved"),
    ]
    rep2 = mgr.run_micro_sleep_reconciliation_pass(
        "tenant-54", shared_cycle_2, now=t0 + timedelta(hours=12)
    )
    assert rep2.deltas_merged == 1
    assert rep2.branches_fully_readmitted == 1
    assert ledger.state == BRANCH_READMITTED_MERGED
    assert ledger.deltas == []


def test_item54_declarative_corroboration_and_named_predicate_gating() -> None:
    """ReadmissionProbe enforces min_corroborating_agents and registered pure-Python predicates."""
    mgr = ReconciliationQuarantineManager()
    mgr.register_probe_predicate(
        "requires_causal_anchor",
        lambda delta, _shared: len(delta.causal_anchor_refs) >= 1,
    )
    mgr.quarantine_branch("tenant-54", branch_id="br-pred", source_agent_id="agent-1")

    # Uncorroborated delta (only 1 agent < 2 required)
    mgr.append_delta(
        "tenant-54",
        "br-pred",
        memory_id="m-uncorr",
        claim_key="net:mtu",
        content_text="Jumbo frames MTU 9000",
        causal_anchor_refs=["anc-1"],
        readmission_probe=ReadmissionProbe(
            min_corroborating_agents=2,
            predicate_name="requires_causal_anchor",
        ),
    )
    r_hold = mgr.run_micro_sleep_reconciliation_pass("tenant-54", [])
    assert r_hold.deltas_merged == 0
    assert r_hold.deltas_remaining_quarantined == 1

    # Second branch with 2 corroborating agents + causal anchor passes immediately
    mgr.quarantine_branch("tenant-54", branch_id="br-corr", source_agent_id="agent-1")
    mgr.append_delta(
        "tenant-54",
        "br-corr",
        memory_id="m-corr",
        claim_key="net:mtu_verified",
        content_text="Jumbo frames MTU 9000 verified on torus",
        corroborating_agents=["agent-2"],
        causal_anchor_refs=["anc-torus"],
        readmission_probe=ReadmissionProbe(
            min_corroborating_agents=2,
            predicate_name="requires_causal_anchor",
        ),
    )
    r_pass = mgr.run_micro_sleep_reconciliation_pass("tenant-54", [])
    assert r_pass.deltas_merged == 1
    assert r_pass.merges[0].claim_key == "net:mtu_verified"


def test_item54_horizon_age_escalation_forces_explicit_fork_or_tombstone_absorption_decision() -> (
    None
):
    """Quarantined ledgers older than max_quarantine_horizon escalate explicitly instead of drifting forever."""
    t0 = datetime(2026, 8, 1, 0, 0, 0, tzinfo=UTC)
    mgr = ReconciliationQuarantineManager(max_quarantine_horizon=timedelta(days=14))
    shared = [_make_record("Active shared lock", key="cluster:leader")]

    mgr.quarantine_branch(
        "tenant-54",
        branch_id="br-old-fork",
        source_agent_id="agent-legacy",
        diverged_at=t0,
    )
    mgr.append_delta(
        "tenant-54",
        "br-old-fork",
        memory_id="m-fork",
        claim_key="cluster:leader",
        content_text="Conflicting leader node-9",
        recorded_at=t0,
    )

    rep_fork = mgr.run_micro_sleep_reconciliation_pass(
        "tenant-54",
        shared,
        escalation_policy=ESCALATION_DECLARE_PERMANENT_FORK,
        now=t0 + timedelta(days=20),
    )
    assert len(rep_fork.escalations) == 1
    assert rep_fork.escalations[0].action_taken == ESCALATION_DECLARE_PERMANENT_FORK
    ldg_fork = mgr.get_ledger("tenant-54", "br-old-fork")
    assert ldg_fork is not None
    assert ldg_fork.state == BRANCH_ESCALATED_PERMANENT_FORK

    # Second old branch escalated under absorb_with_tombstones
    mgr.quarantine_branch(
        "tenant-54",
        branch_id="br-old-absorb",
        source_agent_id="agent-absorb",
        diverged_at=t0,
    )
    mgr.append_delta(
        "tenant-54",
        "br-old-absorb",
        memory_id="m-absorb",
        claim_key="cluster:leader",
        content_text="Recovered leader node-12",
        recorded_at=t0,
    )
    rep_abs = mgr.run_micro_sleep_reconciliation_pass(
        "tenant-54",
        shared,
        escalation_policy=ESCALATION_ABSORB_WITH_TOMBSTONES,
        now=t0 + timedelta(days=21),
    )
    assert len(rep_abs.escalations) == 1
    assert rep_abs.escalations[0].tombstoned_conflict_keys == ("cluster:leader",)
    ldg_abs = mgr.get_ledger("tenant-54", "br-old-absorb")
    assert ldg_abs is not None
    assert ldg_abs.state == BRANCH_ESCALATED_ABSORBED_TOMBSTONED


# ---------------------------------------------------------------------------
# Item 55: dependency-slice-ledger-score-memory-capability-per
# ---------------------------------------------------------------------------


def test_item55_high_global_average_never_masks_broken_dependency_slice() -> None:
    """96% global average still fails authoritative safety gate and surfaces 20% broken slice first."""
    ledger = DependencySliceLedger(default_regression_floor=0.80, min_certified_trials=10)

    easy_slice = DependencySliceKey(
        query_intent="single_hop",
        retrieval_pathway="vector",
        deontic_modality="factual",
        dependency_name="postgres_pgvector",
    )
    prohibition_slice = DependencySliceKey(
        query_intent="constraint_check",
        retrieval_pathway="hypergraph_ppr",
        deontic_modality="prohibition",
        dependency_name="neo4j_hypergraph",
    )
    ledger.set_slice_regression_floor(prohibition_slice, 0.90)

    for _ in range(95):
        ledger.record_observation("tenant-55", easy_slice, succeeded=True, recall_score=0.98)
    for ok in (True, False, False, False, False):
        ledger.record_observation("tenant-55", prohibition_slice, succeeded=ok)

    report = ledger.evaluate_ledger("tenant-55")
    assert report.derived_global_mean_view["global_weighted_success_rate"] == pytest.approx(0.96)
    assert report.derived_global_mean_view["is_authoritative"] is False
    assert report.derived_global_mean_view["masked_breach_warning"] is True

    assert report.authoritative_all_slices_safe is False
    assert report.breached_slice_count == 1
    assert report.worst_slice is not None
    assert report.worst_slice.slice_key == prohibition_slice
    assert report.worst_slice.status == SLICE_REGRESSION_BREACHED
    assert report.worst_slice.empirical_success_rate == pytest.approx(0.20)


def test_item55_rule_of_three_zero_failure_upper_bound_blocks_premature_certification() -> None:
    """Zero-failure slices with small N stay uncertified via 3/N Rule-of-Three upper bound until N suffices."""
    ledger = DependencySliceLedger(
        default_regression_floor=0.80,
        min_certified_trials=12,
        max_certified_failure_upper_bound=0.25,
    )
    s_key = DependencySliceKey("temporal", "facts", "obligation", "sqlite_facts")

    for _ in range(3):
        st_small = ledger.record_observation("tenant-55", s_key, succeeded=True)
    assert st_small.empirical_success_rate == pytest.approx(1.0)
    assert st_small.failure_rate_upper_bound_95 == pytest.approx(1.0)
    assert st_small.is_certified is False
    assert st_small.status == SLICE_UNCERTIFIED_LOW_SAMPLE

    # Reach 15/15 trials -> Rule-of-Three upper bound = 3/15 = 0.20 <= 0.25 -> certified!
    for _ in range(12):
        st_cert = ledger.record_observation("tenant-55", s_key, succeeded=True)
    assert st_cert.total_trials == 15
    assert st_cert.failure_rate_upper_bound_95 == pytest.approx(0.20)
    assert st_cert.is_certified is True
    assert st_cert.status == SLICE_CERTIFIED


def test_item55_deployment_mix_drift_flags_uncovered_or_breached_traffic_slices() -> None:
    """check_deployment_mix flags production traffic shifts onto uncertified or breached slices."""
    ledger = DependencySliceLedger(
        default_regression_floor=0.80,
        min_certified_trials=10,
        max_certified_failure_upper_bound=0.30,
    )
    cert_slice = DependencySliceKey("single_hop", "vector", "factual", "core_vector")
    new_tool_slice = DependencySliceKey("procedural", "sparse_bm25", "permission", "k8s_kubectl")

    for _ in range(15):
        ledger.record_observation("tenant-55", cert_slice, succeeded=True)
    # Only 2 trials on new_tool_slice -> uncertified
    for _ in range(2):
        ledger.record_observation("tenant-55", new_tool_slice, succeeded=True)

    drifted_mix = ledger.check_deployment_mix(
        "tenant-55",
        {cert_slice: 0.70, new_tool_slice: 0.30},
        max_uncovered_mix_weight=0.05,
    )
    assert drifted_mix.deployment_safe is False
    assert drifted_mix.uncertified_mix_weight == pytest.approx(0.30)
    assert new_tool_slice.slice_id in drifted_mix.advisory_downgrade_slice_ids

    safe_mix = ledger.check_deployment_mix(
        "tenant-55",
        {cert_slice: 0.98, new_tool_slice: 0.02},
        max_uncovered_mix_weight=0.05,
    )
    assert safe_mix.deployment_safe is True


def test_item55_annotate_packet_emits_advisory_only_degradation_and_preserves_exclusion_summary() -> (
    None
):
    """annotate_packet stamps slice status + advisory_only onto MemoryPacket without touching exclusion_summary."""
    ledger = DependencySliceLedger(
        default_regression_floor=0.80,
        min_certified_trials=10,
        max_certified_failure_upper_bound=0.30,
    )
    uncovered_key = "multi_hop|hypergraph_ppr|obligation|billing_ledger"
    rec = _make_record("Invoice approval requires dual sign-off above 50k")
    original_excl = {
        "candidates_considered": 4,
        "quarantined": 0,
        "injected": 1,
        "dropped_by_budget_or_rank": 3,
    }
    packet = MemoryPacket(
        query="Can I approve a 75k invoice alone?",
        constraints=[RetrievedMemory(record=rec, relevance_score=0.93, retrieval_source="facts")],
        retrieval_meta={"exclusion_summary": dict(original_excl)},
    )

    ann_uncov = ledger.annotate_packet("tenant-55", packet, uncovered_key)
    assert ann_uncov["advisory_only"] is True
    assert ann_uncov["memory_artifacts_used"] == [str(rec.id)]
    assert packet.retrieval_meta["dependency_slice"]["advisory_only"] is True
    assert packet.retrieval_meta["exclusion_summary"] == original_excl

    # Certify the slice with 12/12 passing observations -> advisory_only clears to False
    for _ in range(12):
        ledger.record_observation(
            "tenant-55",
            uncovered_key,
            succeeded=True,
            memory_artifacts_used=[str(rec.id)],
        )
    ann_cert = ledger.annotate_packet("tenant-55", packet, uncovered_key)
    assert ann_cert["is_certified"] is True
    assert ann_cert["advisory_only"] is False
    assert packet.retrieval_meta["exclusion_summary"] == original_excl
