"""Unit tests for CML v3.4+ Wave 6 Frontier implementations (Items 56..66)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cml.eval import (
    ModelStepOutput,
    ModelSwapContinuityBenchmark,
    SharedMemoryEntry,
    SharedMemorySubstrate,
    TrajectoryStep,
)
from src.consolidation import (
    CLAIM_TYPE_CAVEAT,
    CLAIM_TYPE_COUNT,
    CLAIM_TYPE_OFFSET,
    CLAIM_TYPE_REJECTED_ALTERNATIVE,
    CONDITION_UNKNOWN,
    CONDITION_VERIFIED_ABSENT,
    CONDITION_VERIFIED_PRESENT,
    DERIVED_STATE_RESOLVED,
    DERIVED_STATE_STILL_BLOCKS,
    DERIVED_STATE_UNATTESTED_STALE,
    DRIFT_OPPOSITE_COUNTING,
    DRIFT_PAIRWISE_CONTRADICTION,
    DRIFT_TRANSITIVE_CYCLE,
    DRIFT_UNIT_CONVENTION,
    EPISTEMIC_QUARANTINED,
    FIDELITY_HIGH,
    FIDELITY_LOW_REVIEW_REQUIRED,
    LIFECYCLE_AGING,
    LIFECYCLE_DEFERRED_NOT_NOW,
    LIFECYCLE_SETTLED_DECLINED,
    OP_EQ,
    OP_IN,
    TAG_READ_NOT_USED,
    TAG_USED,
    VERDICT_RESOLVED,
    VERDICT_STILL_BLOCKS,
    CitedSourceClaim,
    CompactedLogSeekTable,
    ConditionAttestationChain,
    ConditionCarryingGuard,
    ContextBankRotAuditor,
    CounterfactualTargetScope,
    EnvironmentalPredicate,
    OmissionLedger,
    PendingActionDependency,
    PromotionPortabilityTester,
    RefillCalibrationTrial,
    SeekTableEntry,
    StrikeTestAuditor,
    SummarySentenceSupport,
    TailSLAConfig,
    TailWeightedRetentionTelemetry,
)
from src.intrinsic import (
    STRONG_OUT_OF_LOOP,
    WEAK_SELF_SELECTED,
    EpisodicCheckpoint,
    ExternalAnchorRegistry,
)
from src.memory.hippocampal import (
    AGREEMENT_STATE_CONFIRMED,
    AGREEMENT_STATE_DISAGREEMENT,
    AGREEMENT_STATE_OVERRIDDEN,
    MISMATCH_PARTY,
    MISMATCH_SCHEMA,
    MISMATCH_SIGNATURE,
    MISMATCH_TERM,
    SIGNATURE_ANTICIPATORY_LIFT,
    SIGNATURE_FAILURE_CRASH,
    SIGNATURE_ROUTINE_NEUTRAL,
    AgreementConfirmationGate,
    AppraisalImportanceEstimator,
    AuthoritativeAgreementRecord,
    ProvenanceBoundAgreement,
    compute_agreement_schema_hash,
    sign_agreement_commitment,
)
from src.memory.neocortical.schemas import FactCategory, SemanticFact

# ---------------------------------------------------------------------------
# Item 56: external-anchor-provenance-the-self-checking-agent
# ---------------------------------------------------------------------------


def test_56_external_anchor_classifies_weak_vs_strong_provenance() -> None:
    registry = ExternalAnchorRegistry(
        internal_ledger_categories={"task_status", "agent_dashboard"},
        agent_authors={"agent-alpha", "self_checker"},
    )

    weak_cat = registry.record_anchor(
        anchor_id="a1",
        fact="dashboard shows green",
        source_category="agent_dashboard",
        author="external_auditor",
        obtained_via_path="billing_webhook",
    )
    assert weak_cat.provenance_class == WEAK_SELF_SELECTED
    assert "category_overlaps_internal_ledger" in weak_cat.weak_reasons
    assert not weak_cat.satisfies_session_anchor

    weak_author = registry.record_anchor(
        anchor_id="a2",
        fact="bank balance settled",
        source_category="bank_settlement",
        author="agent-alpha",
        obtained_via_path="bank_read_api",
    )
    assert weak_author.provenance_class == WEAK_SELF_SELECTED
    assert "author_overlaps_internal_agent" in weak_author.weak_reasons
    assert not registry.session_anchor_satisfied(["a1", "a2"])

    strong = registry.record_anchor(
        anchor_id="a3",
        fact="invoice #42 paid",
        source_category="bank_settlement",
        author="stripe_webhook",
        obtained_via_path="canonical_settlement_read",
        action_path="payment_write_api",
    )
    assert strong.provenance_class == STRONG_OUT_OF_LOOP
    assert strong.weak_reasons == ()
    assert strong.satisfies_session_anchor
    assert registry.session_anchor_satisfied()


def test_56_external_anchor_queue_blocks_internal_schema_categories() -> None:
    registry = ExternalAnchorRegistry(
        internal_ledger_categories={"task_status", "commit_receipt"},
        agent_authors={"agent-alpha"},
    )
    with pytest.raises(ValueError, match="overlaps internal ledger schema"):
        registry.enqueue_external_request(
            request_id="req-bad",
            category="task_status",
            prompt="Check task status",
        )

    req = registry.enqueue_external_request(
        request_id="req-ok",
        category="warehouse_inventory",
        prompt="Read physical bin count for SKU-9",
        expected_effect_path="wms_canonical_read",
    )
    assert req.category == "warehouse_inventory"
    popped = registry.pop_next_request()
    assert popped == req
    assert registry.pop_next_request() is None


def test_56_effect_read_rejects_same_action_path_and_verifies_independent_path() -> None:
    registry = ExternalAnchorRegistry(
        internal_ledger_categories={"write_receipt"},
        agent_authors={"agent-alpha"},
    )

    same_path = registry.verify_effect_read(
        anchor_id="eff-1",
        fact="HTTP 200 write",
        source_category="order_ledger",
        author="external_wms",
        action_path="orders_post_api",
        effect_read_path="orders_post_api",
        effect_matches_intent=True,
    )
    assert not same_path.verified
    assert not same_path.independent_path
    assert same_path.provenance_class == WEAK_SELF_SELECTED

    independent = registry.verify_effect_read(
        anchor_id="eff-2",
        fact="order persisted in warehouse",
        source_category="order_ledger",
        author="external_wms",
        action_path="orders_post_api",
        effect_read_path="warehouse_canonical_get",
        effect_matches_intent=True,
    )
    assert independent.verified
    assert independent.independent_path
    assert independent.provenance_class == STRONG_OUT_OF_LOOP


def test_56_bisect_drift_window_logarithmic_search_isolates_exact_onset() -> None:
    registry = ExternalAnchorRegistry(
        internal_ledger_categories={"internal"},
        agent_authors={"agent"},
    )
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    checkpoints = [
        EpisodicCheckpoint(
            checkpoint_id=f"cp-{i:03d}",
            ts=t0 + timedelta(minutes=i),
            ledger_state_hash=f"h-{i:03d}",
        )
        for i in range(64)
    ]
    good_anchor = registry.record_anchor(
        anchor_id="anc-good",
        fact="ok",
        source_category="external_bank",
        author="bank",
        obtained_via_path="bank_get",
        ts=t0,
        agrees_with_ledger=True,
    )
    bad_anchor = registry.record_anchor(
        anchor_id="anc-bad",
        fact="drift",
        source_category="external_bank",
        author="bank",
        obtained_via_path="bank_get",
        ts=t0 + timedelta(minutes=63),
        agrees_with_ledger=False,
    )

    # Drift began at index 41 (cp-041)
    probed: list[str] = []

    def _oracle(cp: EpisodicCheckpoint) -> bool:
        probed.append(cp.checkpoint_id)
        idx = int(cp.checkpoint_id.split("-")[1])
        return idx < 41

    result = registry.bisect_drift_window(
        checkpoints=checkpoints,
        last_good_anchor=good_anchor,
        current_anchor=bad_anchor,
        external_agrees_fn=_oracle,
    )
    assert result.drift_detected
    assert result.onset_checkpoint_id == "cp-041"
    assert result.last_good_checkpoint_id == "cp-040"
    assert result.suspect_checkpoint_ids == ("cp-040", "cp-041")
    assert result.probes_executed <= math.ceil(math.log2(len(checkpoints))) + 1
    assert len(result.interval_hash) == 64


# ---------------------------------------------------------------------------
# Item 57: context-bank-rot-audit-batch-consistency-checks-so
# ---------------------------------------------------------------------------


def _make_fact(
    fact_id: str,
    subject: str,
    predicate: str,
    value: object,
    *,
    tags: list[str] | None = None,
    confidence: float = 0.85,
    evidence_count: int = 2,
) -> SemanticFact:
    return SemanticFact(
        id=fact_id,
        tenant_id="bank-alpha",
        category=FactCategory.STATE,
        key=f"{subject}:{predicate}",
        subject=subject,
        predicate=predicate,
        value=value,
        value_type="string",
        context_tags=tags or [],
        confidence=confidence,
        evidence_count=evidence_count,
    )


def test_57_rot_audit_flags_opposite_counting_and_quarantines_minority() -> None:
    facts = [
        _make_fact("f1", "cluster_nodes", "active_count", 12, evidence_count=3),
        _make_fact("f2", "cluster_nodes", "active_count", 12, evidence_count=4),
        _make_fact("f3", "cluster_nodes", "active_count", 15, evidence_count=1),
        _make_fact("f4", "billing_tier", "plan", "enterprise"),
    ]
    report = ContextBankRotAuditor().audit_bank(facts, bank_id="bank-alpha")
    assert report.total_entries == 4
    assert report.quarantined_entry_ids == ("f3",)
    assert "f1" in report.surviving_entry_ids
    assert "f2" in report.surviving_entry_ids
    assert "f4" in report.surviving_entry_ids
    assert report.rot_score > 0.0
    assert any(p.drift_type == DRIFT_OPPOSITE_COUNTING for p in report.pairwise_findings)
    assert report.quarantined_entries[0].epistemic_state == EPISTEMIC_QUARANTINED
    assert report.rejection_stubs[0].entry_id == "f3"


def test_57_rot_audit_detects_unit_and_convention_drift() -> None:
    entries = [
        {
            "entry_id": "u1",
            "entity": "checkout_p99",
            "predicate": "latency",
            "value": 120,
            "unit": "ms",
            "convention": "inclusive",
            "evidence_count": 3,
        },
        {
            "entry_id": "u2",
            "entity": "checkout_p99",
            "predicate": "latency",
            "value": 120,
            "unit": "ms",
            "convention": "inclusive",
            "evidence_count": 2,
        },
        {
            "entry_id": "u3",
            "entity": "checkout_p99",
            "predicate": "latency",
            "value": 120,
            "unit": "s",
            "convention": "exclusive",
            "evidence_count": 1,
        },
    ]
    report = ContextBankRotAuditor().audit_bank(entries, bank_id="bank-units")
    assert report.quarantined_entry_ids == ("u3",)
    assert any(p.drift_type == DRIFT_UNIT_CONVENTION for p in report.pairwise_findings)
    assert report.rejection_stubs[0].drift_type == DRIFT_UNIT_CONVENTION


def test_57_rot_audit_detects_transitive_cycles_and_quarantines_weakest_edge() -> None:
    entries = [
        {
            "entry_id": "e1",
            "entity": "job_a",
            "predicate": "precedes",
            "value": "job_b",
            "evidence_count": 5,
        },
        {
            "entry_id": "e2",
            "entity": "job_b",
            "predicate": "precedes",
            "value": "job_c",
            "evidence_count": 4,
        },
        {
            "entry_id": "e3",
            "entity": "job_c",
            "predicate": "precedes",
            "value": "job_a",
            "evidence_count": 1,
        },
    ]
    report = ContextBankRotAuditor().audit_bank(entries, bank_id="bank-dag")
    assert len(report.transitive_cycles) == 1
    assert report.transitive_cycles[0].quarantined_entry_id == "e3"
    assert report.quarantined_entry_ids == ("e3",)
    assert report.rejection_stubs[0].drift_type == DRIFT_TRANSITIVE_CYCLE


def test_57_rot_audit_clean_bank_and_boolean_contradiction() -> None:
    clean = [
        _make_fact("c1", "feature_x", "enabled", "true"),
        _make_fact("c2", "feature_x", "enabled", True),
    ]
    clean_report = ContextBankRotAuditor().audit_bank(clean, bank_id="bank-clean")
    assert clean_report.rot_score == 0.0
    assert clean_report.quarantined_entry_ids == ()

    mixed = [
        _make_fact("m1", "feature_y", "enabled", "enabled", evidence_count=4),
        _make_fact("m2", "feature_y", "enabled", "enabled", evidence_count=3),
        _make_fact("m3", "feature_y", "enabled", "disabled", evidence_count=1),
    ]
    mixed_report = ContextBankRotAuditor().audit_bank(mixed, bank_id="bank-mixed")
    assert mixed_report.quarantined_entry_ids == ("m3",)
    assert any(p.drift_type == DRIFT_PAIRWISE_CONTRADICTION for p in mixed_report.pairwise_findings)


# ---------------------------------------------------------------------------
# Item 58: omission-ledger-with-aging-vs-settled-exclusion
# ---------------------------------------------------------------------------


def test_58_omission_ledger_aging_resurfacing_and_settled_revalidation() -> None:
    t0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    ledger = OmissionLedger(aging_pass_threshold=2, max_unrevalidated_days=30.0)

    entry = ledger.record_omission(
        fact_id="omit-1",
        claim_text="deprecated cache caveat",
        claim_type=CLAIM_TYPE_CAVEAT,
        reason="superseded_by_v2_cache",
        retirement_condition="recheck if v1 cache is re-enabled",
        lifecycle=LIFECYCLE_AGING,
        recorded_at=t0,
    )
    assert entry.lifecycle == LIFECYCLE_AGING

    due_pass1 = ledger.advance_consolidation_pass(as_of=t0 + timedelta(days=1))
    assert due_pass1 == ()

    due_pass2 = ledger.advance_consolidation_pass(as_of=t0 + timedelta(days=2))
    assert len(due_pass2) == 1
    assert due_pass2[0].fact_id == "omit-1"

    settled = ledger.revalidate_omission(
        "omit-1",
        new_lifecycle=LIFECYCLE_SETTLED_DECLINED,
        at=t0 + timedelta(days=3),
    )
    assert settled.lifecycle == LIFECYCLE_SETTLED_DECLINED
    assert settled.unobserved_passes == 0

    # After 30+ days unobserved, settled line re-opens into aging review
    reopened = ledger.advance_consolidation_pass(as_of=t0 + timedelta(days=35))
    assert len(reopened) == 1
    assert reopened[0].lifecycle == LIFECYCLE_AGING


def test_58_pre_regeneration_consultation_blocks_declined_resurrection() -> None:
    ledger = OmissionLedger(aging_pass_threshold=2)
    ledger.record_omission(
        fact_id="declined-1",
        claim_text="rejected route B",
        claim_type=CLAIM_TYPE_REJECTED_ALTERNATIVE,
        reason="failed latency SLO",
        retirement_condition="reopen only if latency < 50ms",
        lifecycle=LIFECYCLE_SETTLED_DECLINED,
    )
    ledger.record_omission(
        fact_id="deferred-1",
        claim_text="batch offset 400",
        claim_type=CLAIM_TYPE_OFFSET,
        reason="deferred until phase 2",
        retirement_condition="phase 2 kickoff",
        lifecycle=LIFECYCLE_DEFERRED_NOT_NOW,
    )
    ledger.record_omission(
        fact_id="retired-1",
        claim_text="old count 10",
        claim_type=CLAIM_TYPE_COUNT,
        reason="obsolete",
        retirement_condition="new census published",
    )
    ledger.revalidate_omission(
        "retired-1",
        new_lifecycle=LIFECYCLE_SETTLED_DECLINED,
        retirement_condition_met=True,
    )

    verdict = ledger.consult_before_regeneration(
        ["declined-1", "deferred-1", "retired-1", "fresh-1"]
    )
    assert verdict.allowed_ids == ("retired-1", "fresh-1")
    assert verdict.blocked_ids == ("declined-1", "deferred-1")
    assert "settled_declined" in verdict.blocked_reasons["declined-1"]


def test_58_population_conservation_detects_accidental_holes() -> None:
    ledger = OmissionLedger()
    ledger.record_omission(
        fact_id="f-excluded",
        claim_text="low-signal caveat",
        claim_type=CLAIM_TYPE_CAVEAT,
        reason="deliberately pruned",
        retirement_condition="manual restore",
        lifecycle=LIFECYCLE_SETTLED_DECLINED,
    )
    audit = ledger.audit_population_conservation(
        expected_fact_ids={"f-live", "f-excluded", "f-missing-hole"},
        live_fact_ids={"f-live"},
    )
    assert audit.population_conserved is True
    assert audit.live_ids == ("f-live",)
    assert audit.excluded_ids == ("f-excluded",)
    assert audit.accidental_hole_ids == ("f-missing-hole",)


def test_58_placebo_controlled_refill_flip_rate_calibration() -> None:
    # Treated flip rate = 1/10 (0.10), placebo flip rate = 1/10 (0.10) => net 0.0 => HIGH
    high_cal = OmissionLedger.calibrate_fidelity_tier(
        [RefillCalibrationTrial(f"t{i}", flipped=(i == 0), is_placebo=False) for i in range(10)]
        + [RefillCalibrationTrial(f"p{i}", flipped=(i == 0), is_placebo=True) for i in range(10)]
    )
    assert high_cal.refill_flip_rate == 0.0
    assert high_cal.recommended_tier == FIDELITY_HIGH

    # Treated flip rate = 0.40, placebo = 0.05 => net 0.35 => LOW_REVIEW_REQUIRED
    low_cal = OmissionLedger.calibrate_fidelity_tier(
        [RefillCalibrationTrial(f"t{i}", flipped=(i < 4), is_placebo=False) for i in range(10)]
        + [RefillCalibrationTrial(f"p{i}", flipped=(i == 0), is_placebo=True) for i in range(20)]
    )
    assert low_cal.refill_flip_rate == pytest.approx(0.35)
    assert low_cal.recommended_tier == FIDELITY_LOW_REVIEW_REQUIRED

    with pytest.raises(ValueError, match="Invalid claim_type"):
        OmissionLedger().record_omission(
            fact_id="bad",
            claim_text="x",
            claim_type="unknown_kind",
            reason="r",
            retirement_condition="c",
        )


# ---------------------------------------------------------------------------
# Item 59: seek-table-for-compacted-run-logs-per-claim-evidence
# ---------------------------------------------------------------------------


def _write_sample_jsonl(path: Path) -> Path:
    lines = [
        {"seq": 1, "event": "start", "rows": 0},
        {"seq": 2, "event": "batch_commit", "rows": 1200},
        {"seq": 3, "event": "batch_commit", "rows": 800},
        {"seq": 4, "event": "summary", "total_rows": 2000},
    ]
    path.write_text("\n".join(json.dumps(row) for row in lines) + "\n", encoding="utf-8")
    return path


def test_59_seek_table_indexes_and_resolves_jsonl_span_in_one_read(tmp_path: Path) -> None:
    log_file = _write_sample_jsonl(tmp_path / "run.jsonl")
    table = CompactedLogSeekTable()
    entry = table.index_jsonl_span(
        claim_id="claim-rows-2000",
        log_path=log_file,
        line_start=2,
        line_end=3,
        summary_text_span="wrote 2,000 rows",
    )
    assert entry.line_start == 2
    assert entry.line_end == 3
    assert entry.byte_offset > 0

    resolved = table.resolve_claim_evidence("claim-rows-2000")
    assert resolved.integrity_ok is True
    assert resolved.reads_executed == 1
    assert len(resolved.parsed_records) == 2
    assert resolved.parsed_records[0]["rows"] == 1200
    assert resolved.parsed_records[1]["rows"] == 800


def test_59_seek_table_detects_sha256_tampering_and_truncation(tmp_path: Path) -> None:
    log_file = _write_sample_jsonl(tmp_path / "run.jsonl")
    table = CompactedLogSeekTable()
    entry = table.index_jsonl_span(
        claim_id="claim-commit",
        log_path=log_file,
        line_start=2,
        line_end=2,
    )

    # Corrupt one byte inside the indexed span
    raw = bytearray(log_file.read_bytes())
    raw[entry.byte_offset + 1] = ord("X")
    log_file.write_bytes(bytes(raw))

    tampered = table.resolve_claim_evidence("claim-commit")
    assert tampered.integrity_ok is False
    assert tampered.error_reason == "sha256_mismatch"

    # Truncate file before the indexed span ends
    log_file.write_bytes(raw[: entry.byte_offset + 5])
    truncated = table.resolve_claim_evidence("claim-commit")
    assert truncated.integrity_ok is False
    assert truncated.error_reason == "truncated_span"


def test_59_seek_table_respects_byte_limit_and_missing_file(tmp_path: Path) -> None:
    log_file = _write_sample_jsonl(tmp_path / "run.jsonl")
    table = CompactedLogSeekTable()
    entry = table.index_jsonl_span(
        claim_id="claim-bounded",
        log_path=log_file,
        line_start=1,
        line_end=4,
    )
    over_limit = table.resolve_claim_evidence("claim-bounded", max_bytes=10)
    assert over_limit.integrity_ok is False
    assert over_limit.error_reason == "byte_limit_exceeded"
    assert over_limit.reads_executed == 0

    log_file.unlink()
    missing = table.resolve_claim_evidence("claim-bounded")
    assert missing.integrity_ok is False
    assert missing.error_reason == "log_file_not_found"

    roundtrip = SeekTableEntry.from_dict(entry.to_dict())
    assert roundtrip.span_sha256 == entry.span_sha256


def test_59_seek_table_extends_claim_pointers_and_audits_coverage(tmp_path: Path) -> None:
    log_file = _write_sample_jsonl(tmp_path / "run.jsonl")
    table = CompactedLogSeekTable()
    table.index_jsonl_span(
        claim_id="c-hash-1",
        log_path=log_file,
        line_start=4,
        line_end=4,
    )
    claim_pointers = [
        {"claim_text": "wrote 2000 rows", "claim_hash": "c-hash-1", "provenance_class": "observed"},
        {"claim_text": "unbacked claim", "claim_hash": "c-hash-2", "provenance_class": "inferred"},
    ]
    enriched = table.attach_to_claim_pointers(claim_pointers)
    assert len(enriched[0]["seek_entries"]) == 1
    assert enriched[1]["seek_entries"] == []

    coverage = table.audit_claim_coverage(["c-hash-1", "c-hash-2"])
    assert coverage.covered_claim_ids == ("c-hash-1",)
    assert coverage.uncovered_claim_ids == ("c-hash-2",)
    assert coverage.zero_pointer_rate == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Item 60: provenance-bound-agreement-memories-bind-agreement
# ---------------------------------------------------------------------------


def test_60_agreement_confirmed_with_valid_bilateral_signatures() -> None:
    schema_hash = compute_agreement_schema_hash({"deadline": "date", "amount": "int"})
    terms = {"deadline": "Thursday", "amount": 5000}
    keys = {"alice": b"alice-secret-key", "bob": b"bob-secret-key"}
    sigs = (
        sign_agreement_commitment(
            principal_id="alice",
            secret_key=keys["alice"],
            authoritative_record_id="agr-100",
            pinned_schema_hash=schema_hash,
            terms=terms,
        ),
        sign_agreement_commitment(
            principal_id="bob",
            secret_key=keys["bob"],
            authoritative_record_id="agr-100",
            pinned_schema_hash=schema_hash,
            terms=terms,
        ),
    )
    record = AuthoritativeAgreementRecord(
        authoritative_record_id="agr-100",
        pinned_schema_hash=schema_hash,
        parties=("alice", "bob"),
        terms=terms,
        canonical_claim_span="Deadline is Thursday for $5000.",
    )
    memory = ProvenanceBoundAgreement(
        agreement_id="mem-agr-1",
        authoritative_record_id="agr-100",
        pinned_schema_hash=schema_hash,
        parties=("alice", "bob"),
        terms=dict(terms),
        claim_span="Deadline is Thursday for $5000.",
        bilateral_signatures=sigs,
    )
    gate = AgreementConfirmationGate()
    verdict = gate.evaluate(memory, record, principal_keys=keys)
    assert verdict.state == AGREEMENT_STATE_CONFIRMED
    assert verdict.confirmed is True
    assert verdict.blocked_for_outbound is False
    assert verdict.mismatches == ()


def test_60_agreement_names_term_mismatch_and_ignores_memory_confidence() -> None:
    schema_hash = compute_agreement_schema_hash({"deadline": "date"})
    keys = {"alice": b"k-a", "bob": b"k-b"}
    auth_terms = {"deadline": "Thursday"}
    sigs = (
        sign_agreement_commitment(
            principal_id="alice",
            secret_key=keys["alice"],
            authoritative_record_id="agr-101",
            pinned_schema_hash=schema_hash,
            terms=auth_terms,
        ),
        sign_agreement_commitment(
            principal_id="bob",
            secret_key=keys["bob"],
            authoritative_record_id="agr-101",
            pinned_schema_hash=schema_hash,
            terms=auth_terms,
        ),
    )
    record = AuthoritativeAgreementRecord(
        authoritative_record_id="agr-101",
        pinned_schema_hash=schema_hash,
        parties=("alice", "bob"),
        terms=auth_terms,
        canonical_claim_span="Delivery Thursday",
    )
    drifted_memory = ProvenanceBoundAgreement(
        agreement_id="mem-agr-2",
        authoritative_record_id="agr-101",
        pinned_schema_hash=schema_hash,
        parties=("alice", "bob"),
        terms={"deadline": "Friday"},
        claim_span="Delivery Friday",
        bilateral_signatures=sigs,
        confidence_magnitude=0.99,
    )
    gate = AgreementConfirmationGate()
    verdict = gate.evaluate(drifted_memory, record, principal_keys=keys)
    assert verdict.state == AGREEMENT_STATE_DISAGREEMENT
    assert verdict.blocked_for_outbound is True
    assert verdict.default_authority == "authoritative_record"
    assert any(
        m.mismatch_type == MISMATCH_TERM and m.field_name == "deadline" for m in verdict.mismatches
    )
    assert any("Thursday" in msg and "Friday" in msg for msg in verdict.named_notifications)
    assert len(gate.audit_log) == 1


def test_60_agreement_flags_party_schema_and_signature_mismatches() -> None:
    auth_schema = compute_agreement_schema_hash({"v": 2})
    mem_schema = compute_agreement_schema_hash({"v": 1})
    keys = {"alice": b"k-a", "bob": b"k-b"}
    bad_sig = sign_agreement_commitment(
        principal_id="alice",
        secret_key=b"wrong-key",
        authoritative_record_id="agr-102",
        pinned_schema_hash=auth_schema,
        terms={"sla": "99.9%"},
    )
    record = AuthoritativeAgreementRecord(
        authoritative_record_id="agr-102",
        pinned_schema_hash=auth_schema,
        parties=("alice", "bob"),
        terms={"sla": "99.9%"},
    )
    memory = ProvenanceBoundAgreement(
        agreement_id="mem-agr-3",
        authoritative_record_id="agr-102",
        pinned_schema_hash=mem_schema,
        parties=("alice", "charlie"),
        terms={"sla": "99.9%"},
        claim_span="SLA 99.9%",
        bilateral_signatures=(bad_sig,),
    )
    verdict = AgreementConfirmationGate().evaluate(memory, record, principal_keys=keys)
    mismatch_types = {m.mismatch_type for m in verdict.mismatches}
    assert MISMATCH_SCHEMA in mismatch_types
    assert MISMATCH_PARTY in mismatch_types
    assert MISMATCH_SIGNATURE in mismatch_types


def test_60_agreement_principal_override_logs_explicit_audit_event() -> None:
    schema_hash = compute_agreement_schema_hash({"deadline": "date"})
    record = AuthoritativeAgreementRecord(
        authoritative_record_id="agr-103",
        pinned_schema_hash=schema_hash,
        parties=("alice",),
        terms={"deadline": "Thursday"},
        canonical_claim_span="Thursday",
    )
    memory = ProvenanceBoundAgreement(
        agreement_id="mem-agr-4",
        authoritative_record_id="agr-103",
        pinned_schema_hash=schema_hash,
        parties=("alice",),
        terms={"deadline": "Friday"},
        claim_span="Friday",
        bilateral_signatures=(),
    )
    gate = AgreementConfirmationGate()
    verdict = gate.evaluate(
        memory,
        record,
        principal_override="alice",
        override_reason="mutually_rescheduled_to_friday",
    )
    assert verdict.state == AGREEMENT_STATE_OVERRIDDEN
    assert verdict.confirmed is True
    assert verdict.blocked_for_outbound is False
    assert verdict.resolution_event is not None
    assert verdict.resolution_event.resolved_by == "alice"
    assert verdict.resolution_event.remembered_claim == "Friday"
    assert verdict.resolution_event.authoritative_claim == "Thursday"


# ---------------------------------------------------------------------------
# Item 61: tail-weighted-retention-telemetry-averages-describe
# ---------------------------------------------------------------------------


def test_61_tail_telemetry_detects_sla_breach_under_healthy_mean() -> None:
    telemetry = TailWeightedRetentionTelemetry(
        sla_config=TailSLAConfig(
            max_p95_epistemic_loss=0.15,
            max_p99_epistemic_loss=0.25,
            max_p95_identifier_drop=0.10,
            max_p99_identifier_drop=0.20,
        )
    )
    # 19 healthy runs + 1 catastrophic tail run => healthy mean (<0.05) but p95/p99 breach!
    for idx in range(19):
        telemetry.record_sample(
            tenant_id="tenant-tail",
            run_id=f"run-{idx:02d}",
            epistemic_loss=0.01,
            identifier_drop_rate=0.0,
            slice_label="routine",
            token_cost=100.0,
        )
    telemetry.record_sample(
        tenant_id="tenant-tail",
        run_id="run-19",
        epistemic_loss=0.80,
        identifier_drop_rate=0.60,
        slice_label="incident_heavy",
        token_cost=9000.0,
    )

    report = telemetry.evaluate_tenant("tenant-tail")
    assert report.epistemic_loss.mean < 0.06
    assert report.epistemic_loss.p99 > 0.25
    assert report.sla_healthy is False
    assert any(a.masked_by_healthy_mean for a in report.breach_alerts)
    assert report.dominating_slices[0] == "incident_heavy:run-19"


def test_61_tail_telemetry_computes_exact_quantiles_and_healthy_tenant() -> None:
    telemetry = TailWeightedRetentionTelemetry()
    for idx in range(10):
        telemetry.record_sample(
            tenant_id="tenant-ok",
            run_id=f"r-{idx}",
            epistemic_loss=0.01 * idx,
            identifier_drop_rate=0.005 * idx,
        )
    report = telemetry.evaluate_tenant("tenant-ok")
    assert report.sla_healthy is True
    assert report.epistemic_loss.p50 == pytest.approx(0.045)
    assert report.epistemic_loss.max_val == pytest.approx(0.09)
    assert report.breach_alerts == ()


def test_61_tail_telemetry_exports_prometheus_openmetrics_lines() -> None:
    telemetry = TailWeightedRetentionTelemetry()
    telemetry.record_sample(
        tenant_id='tenant-"quoted"',
        run_id="r1",
        epistemic_loss=0.04,
        identifier_drop_rate=0.02,
    )
    telemetry.record_sample(
        tenant_id='tenant-"quoted"',
        run_id="r2",
        epistemic_loss=0.40,
        identifier_drop_rate=0.25,
    )
    prom_text = telemetry.export_prometheus_metrics()
    assert "# TYPE cml_retention_epistemic_loss histogram" in prom_text
    assert "# TYPE cml_retention_identifier_drop_rate histogram" in prom_text
    assert 'tenant_id="tenant-\\"quoted\\""' in prom_text
    assert 'le="+Inf"} 2' in prom_text
    assert 'metric="epistemic_loss",stat="p95"' in prom_text
    assert "cml_retention_tail_sla_breach{" in prom_text


def test_61_tail_telemetry_rejects_out_of_range_metrics() -> None:
    telemetry = TailWeightedRetentionTelemetry()
    with pytest.raises(ValueError, match="epistemic_loss"):
        telemetry.record_sample(
            tenant_id="t1",
            run_id="r1",
            epistemic_loss=1.2,
            identifier_drop_rate=0.0,
        )
    with pytest.raises(ValueError, match="identifier_drop_rate"):
        telemetry.record_sample(
            tenant_id="t1",
            run_id="r2",
            epistemic_loss=0.1,
            identifier_drop_rate=-0.05,
        )


# ---------------------------------------------------------------------------
# Item 62: condition-carrying-read-side-guards-and-promotion
# ---------------------------------------------------------------------------


def test_62_condition_guard_preserves_ternary_absent_vs_unknown() -> None:
    guard = ConditionCarryingGuard()
    guard.register_correction(
        rule_id="london-morning",
        preference="schedule standup at 09:00",
        source_scope="travel:london",
        predicates=[EnvironmentalPredicate("city", OP_EQ, "London")],
        source_words="prefers mornings while in London",
    )

    present = guard.evaluate_read("london-morning", {"city": "London"})
    assert present.fires is True
    assert present.condition_state == CONDITION_VERIFIED_PRESENT

    absent = guard.evaluate_read("london-morning", {"city": "New York"})
    assert absent.fires is False
    assert absent.condition_state == CONDITION_VERIFIED_ABSENT
    assert "while in London" in absent.surfaced_qualified_form

    unknown = guard.evaluate_read("london-morning", {})
    assert unknown.fires is False
    assert unknown.condition_state == CONDITION_UNKNOWN
    assert absent.condition_state != unknown.condition_state


def test_62_condition_guard_rejustification_clock_blocks_stale_reuse() -> None:
    guard = ConditionCarryingGuard()
    guard.register_correction(
        rule_id="debug-bypass",
        preference="allow verbose debug logs",
        source_scope="incident:sev1",
        predicates=[EnvironmentalPredicate("incident_sev", OP_IN, ("sev1", "sev2"))],
        source_words="only during active sev1/sev2",
        max_unrejustified_reuses=2,
    )

    r1 = guard.evaluate_read("debug-bypass", {"incident_sev": "sev1"})
    r2 = guard.evaluate_read("debug-bypass", {"incident_sev": "sev1"})
    assert r1.fires is True
    assert r2.fires is True

    # 3rd reuse without fresh evidence is blocked by rejustification clock
    r3 = guard.evaluate_read("debug-bypass", {"incident_sev": "sev1"})
    assert r3.fires is False
    assert r3.rejustification_required is True
    assert r3.reason == "rejustification_clock_expired"

    # Fresh rejustification restores firing
    assert guard.rejustify("debug-bypass", {"incident_sev": "sev2"}) is True
    r4 = guard.evaluate_read("debug-bypass", {"incident_sev": "sev2"})
    assert r4.fires is True


def test_62_promotion_portability_tester_blocks_non_portable_exception() -> None:
    guard = ConditionCarryingGuard()
    rule = guard.register_correction(
        rule_id="london-morning",
        preference="schedule standup at 09:00",
        source_scope="travel:london",
        predicates=[EnvironmentalPredicate("city", OP_EQ, "London")],
        source_words="prefers mornings while in London",
    )
    tester = PromotionPortabilityTester()
    rejected = tester.test_promotion(
        rule,
        target_scopes=[
            CounterfactualTargetScope("london", {"city": "London"}, rule_should_hold=True),
            CounterfactualTargetScope("home_sf", {"city": "San Francisco"}, rule_should_hold=True),
        ],
    )
    assert rejected.promoted_to_global is False
    assert rejected.passing_scope_ids == ("london",)
    assert rejected.failing_scope_ids == ("home_sf",)
    assert rejected.rejection_reason == "failed_counterfactual_portability_gate"

    portable_rule = guard.register_correction(
        rule_id="tls-everywhere",
        preference="enforce TLS 1.3",
        source_scope="prod",
        predicates=[EnvironmentalPredicate("tls_supported", OP_EQ, True)],
        source_words="always enforce TLS 1.3 when supported",
    )
    promoted = tester.test_promotion(
        portable_rule,
        target_scopes=[
            CounterfactualTargetScope("prod", {"tls_supported": True}),
            CounterfactualTargetScope("staging", {"tls_supported": True}),
        ],
    )
    assert promoted.promoted_to_global is True
    assert promoted.portability_score == 1.0


def test_62_declarative_guard_rejects_unsafe_or_unknown_operators() -> None:
    with pytest.raises(ValueError, match="Unsupported declarative operator"):
        EnvironmentalPredicate("x", "eval", "os.system('id')")
    with pytest.raises(ValueError, match="Unsupported declarative operator"):
        EnvironmentalPredicate("x", "exec", "1+1")


# ---------------------------------------------------------------------------
# Item 63: appraisal-derived-importance-priors-emergent-affect
# ---------------------------------------------------------------------------


def test_63_appraisal_captures_anticipatory_lift_vs_failure_crash() -> None:
    estimator = AppraisalImportanceEstimator()

    lift = estimator.estimate(
        "Milestone goal achieved and verified ahead of schedule",
        rpe_delta=0.80,
        expectancy=0.85,
        goal_congruence=0.90,
        controllability=0.85,
        agency=0.90,
    )
    crash = estimator.estimate(
        "Critical outage failure violated mandatory SLA deadline",
        preplay_discrepancy=0.90,
        expectancy=0.85,
        goal_congruence=-0.90,
        controllability=0.20,
        agency=0.60,
    )
    routine = estimator.estimate(
        "Checked background heartbeat log",
        rpe_delta=0.02,
        expectancy=0.20,
        goal_congruence=0.0,
    )

    assert lift.affect_signature == SIGNATURE_ANTICIPATORY_LIFT
    assert crash.affect_signature == SIGNATURE_FAILURE_CRASH
    assert routine.affect_signature == SIGNATURE_ROUTINE_NEUTRAL
    assert 0.05 <= routine.importance_prior < lift.importance_prior <= 1.0
    assert 0.05 <= routine.arousal_prior < crash.arousal_prior <= 1.0
    assert crash.anomaly_lane_recommended is True
    assert crash.preserve_hedged_verbatim is True


def test_63_appraisal_vector_derived_purely_from_lexical_and_metadata_cues() -> None:
    estimator = AppraisalImportanceEstimator()
    res = estimator.estimate(
        "Uncertain external outage blocked deployment and caused regression error",
        metadata={"rpe_delta": -0.65, "expectancy": 0.75},
    )
    assert res.appraisal.discrepancy >= 0.65
    assert res.appraisal.goal_congruence < 0.0
    assert res.appraisal.controllability < 0.60
    assert res.preserve_hedged_verbatim is True
    meta = res.to_metadata()
    assert set(meta["appraisal"].keys()) == {
        "discrepancy",
        "expectancy",
        "goal_congruence",
        "controllability",
        "agency",
    }


def test_63_appraisal_priors_always_bounded_within_0_05_to_1_0() -> None:
    estimator = AppraisalImportanceEstimator()
    extreme_low = estimator.estimate(
        "", rpe_delta=0.0, expectancy=0.0, goal_congruence=0.0, controllability=1.0, agency=0.0
    )
    extreme_high = estimator.estimate(
        "critical failure outage crash violated irreversible rollback",
        rpe_delta=5.0,
        preplay_discrepancy=5.0,
        expectancy=5.0,
        goal_congruence=-5.0,
        controllability=-2.0,
        agency=5.0,
    )
    assert 0.05 <= extreme_low.importance_prior <= 1.0
    assert 0.05 <= extreme_low.arousal_prior <= 1.0
    assert 0.05 <= extreme_high.importance_prior <= 1.0
    assert 0.05 <= extreme_high.arousal_prior <= 1.0


def test_63_appraisal_discrepancy_times_expectancy_monotonicity() -> None:
    estimator = AppraisalImportanceEstimator()
    low_exp = estimator.estimate(
        "Unexpected metric shift",
        preplay_discrepancy=0.8,
        expectancy=0.1,
        goal_congruence=-0.4,
    )
    high_exp = estimator.estimate(
        "Unexpected metric shift",
        preplay_discrepancy=0.8,
        expectancy=0.9,
        goal_congruence=-0.4,
    )
    assert high_exp.discrepancy_expectancy_product > low_exp.discrepancy_expectancy_product
    assert high_exp.importance_prior > low_exp.importance_prior
    assert high_exp.arousal_prior > low_exp.arousal_prior


# ---------------------------------------------------------------------------
# Item 64: strike-test-provenance-tag-used-vs-read-claims-and
# ---------------------------------------------------------------------------


def test_64_strike_test_separates_used_vs_read_not_used_claims() -> None:
    auditor = StrikeTestAuditor()
    claims = [
        CitedSourceClaim("c-used", "Database connection pool exhausted at 14:05 UTC."),
        CitedSourceClaim("c-extra", "Developer team uses dark theme in IDE."),
    ]
    sentences = [
        SummarySentenceSupport(
            sentence_id="s1",
            text="The outage happened because the database connection pool exhausted.",
            cited_claim_ids=("c-used",),
        )
    ]
    report = auditor.strike_audit(claims=claims, sentences=sentences)
    assert report.used_claim_ids == ("c-used",)
    assert report.read_not_used_claim_ids == ("c-extra",)
    verdict_map = {v.claim_id: v for v in report.claim_verdicts}
    assert verdict_map["c-used"].provenance_tag == TAG_USED
    assert verdict_map["c-used"].broken_sentence_ids == ("s1",)
    assert verdict_map["c-extra"].provenance_tag == TAG_READ_NOT_USED


def test_64_strike_test_preserves_pending_action_dependency_invisible_in_summary() -> None:
    auditor = StrikeTestAuditor()
    claims = [
        CitedSourceClaim("c-summary", "Latency spiked during deploy."),
        CitedSourceClaim("c-action", "Rotate expired staging TLS cert before Friday."),
    ]
    sentences = [
        SummarySentenceSupport(
            "s1", "Latency spiked during deploy.", cited_claim_ids=("c-summary",)
        )
    ]
    actions = [
        PendingActionDependency(
            action_id="act-rotate",
            description="Rotate staging TLS certificate",
            required_claim_ids=("c-action",),
        )
    ]
    report = auditor.strike_audit(claims=claims, sentences=sentences, pending_actions=actions)
    assert "c-action" in report.used_claim_ids
    verdict_map = {v.claim_id: v for v in report.claim_verdicts}
    assert verdict_map["c-action"].broken_action_ids == ("act-rotate",)


def test_64_strike_test_emits_exclusion_ruled_out_and_framing_into_omission_ledger() -> None:
    ledger = OmissionLedger()
    auditor = StrikeTestAuditor()
    claims = [
        CitedSourceClaim(
            claim_id="c-excl",
            text="Legacy v1 telemetry was noisy.",
            excluded_section="v1_metrics_appendix",
            exclusion_reason="superseded_by_v2_collector",
            retirement_condition="reopen if v1 collector restored",
        ),
        CitedSourceClaim(
            claim_id="c-rival",
            text="DNS TTL remained 60s across all regions.",
            rival_explanation="DNS cache poisoning caused 502s",
            disqualifying_evidence="Authoritative DNS logs show 0 NXDOMAIN or TTL drift",
            retirement_condition="reopen if DNS resolver logs mutate",
        ),
        CitedSourceClaim(
            claim_id="c-frame",
            text="Organize incident timeline by blast radius phases.",
            framing_absorbed_into="section_headings_and_chronology",
        ),
        CitedSourceClaim("c-noise", "Lunch menu had sandwiches."),
    ]
    report = auditor.strike_audit(claims=claims, omission_ledger=ledger)
    assert set(report.used_claim_ids) == {"c-excl", "c-rival", "c-frame"}
    assert report.read_not_used_claim_ids == ("c-noise",)
    assert len(report.exclusion_records) == 1
    assert report.exclusion_records[0].excluded_section == "v1_metrics_appendix"
    assert len(report.ruled_out_records) == 1
    assert "DNS cache poisoning" in report.ruled_out_records[0].rival_explanation
    assert len(report.framing_records) == 1
    assert report.framing_records[0].absorbed_into == "section_headings_and_chronology"
    assert "strike-exclusion:c-excl" in ledger.entries
    assert "strike-ruled-out:c-rival" in ledger.entries
    assert "strike-unused:c-noise" in ledger.entries


def test_64_strike_test_lexical_fallback_without_explicit_cited_ids() -> None:
    auditor = StrikeTestAuditor(min_lexical_overlap=0.5)
    claims = [
        CitedSourceClaim("c1", "Redis cluster eviction triggered cache misses"),
        CitedSourceClaim("c2", "Unrelated decorative comment about coffee"),
    ]
    sentences = [
        SummarySentenceSupport("s1", "Redis cluster eviction triggered cache misses"),
    ]
    report = auditor.strike_audit(claims=claims, sentences=sentences)
    assert report.used_claim_ids == ("c1",)
    assert report.read_not_used_claim_ids == ("c2",)


# ---------------------------------------------------------------------------
# Item 65: grounded-condition-re-attestation-chains-re-check
# ---------------------------------------------------------------------------


def test_65_attestation_chain_appends_observations_without_in_place_mutation() -> None:
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    chain = ConditionAttestationChain(default_ttl_seconds=1800.0)
    first = chain.register_condition(
        condition_id="db-lock-42",
        description="Migration lock blocks write-back",
        initial_verdict=VERDICT_STILL_BLOCKS,
        witness_ref="pg_locks_probe_1",
        attested_at=t0,
    )
    second = chain.append_attestation(
        "db-lock-42",
        verdict=VERDICT_RESOLVED,
        witness_ref="pg_locks_probe_2",
        attested_at=t0 + timedelta(minutes=15),
    )

    history = chain.get_chain("db-lock-42")
    assert len(history) == 2
    assert history[0] == first
    assert history[0].verdict == VERDICT_STILL_BLOCKS
    assert history[1] == second

    folded = chain.read_folded_state("db-lock-42", as_of=t0 + timedelta(minutes=20))
    assert folded.derived_state == DERIVED_STATE_RESOLVED
    assert folded.is_stale is False
    assert folded.unattested_since is None
    assert folded.attestation_count == 2


def test_65_attestation_chain_surfaces_unattested_since_when_ttl_lapses() -> None:
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    chain = ConditionAttestationChain(default_ttl_seconds=600.0)
    chain.register_condition(
        condition_id="rate-limit-gate",
        description="Upstream API throttled",
        initial_verdict=VERDICT_STILL_BLOCKS,
        witness_ref="probe-1",
        attested_at=t0,
    )

    fresh = chain.read_folded_state("rate-limit-gate", as_of=t0 + timedelta(minutes=5))
    assert fresh.derived_state == DERIVED_STATE_STILL_BLOCKS
    assert fresh.is_stale is False

    stale = chain.read_folded_state("rate-limit-gate", as_of=t0 + timedelta(minutes=25))
    assert stale.derived_state == DERIVED_STATE_UNATTESTED_STALE
    assert stale.is_stale is True
    assert stale.unattested_since == t0
    assert "unattested since" in stale.staleness_message
    assert chain.list_due_for_recheck(as_of=t0 + timedelta(minutes=25)) == ("rate-limit-gate",)


def test_65_recheck_condition_invokes_callable_and_appends_new_verdict() -> None:
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    chain = ConditionAttestationChain(default_ttl_seconds=300.0)
    chain.register_condition(
        condition_id="queue-backpressure",
        description="Queue depth > 1000",
        initial_verdict=VERDICT_STILL_BLOCKS,
        witness_ref="metrics-t0",
        attested_at=t0,
    )

    # First recheck still blocks
    chain.recheck_condition(
        "queue-backpressure",
        recheck_fn=lambda: True,
        witness_ref="metrics-t1",
        at=t0 + timedelta(minutes=6),
    )
    mid = chain.read_folded_state("queue-backpressure", as_of=t0 + timedelta(minutes=7))
    assert mid.derived_state == DERIVED_STATE_STILL_BLOCKS
    assert mid.attestation_count == 2

    # Second recheck resolves
    chain.recheck_condition(
        "queue-backpressure",
        recheck_fn=lambda: False,
        witness_ref="metrics-t2",
        at=t0 + timedelta(minutes=12),
    )
    final = chain.read_folded_state("queue-backpressure", as_of=t0 + timedelta(minutes=13))
    assert final.derived_state == DERIVED_STATE_RESOLVED
    assert final.attestation_count == 3


def test_65_attestation_chain_rejects_invalid_verdict_and_backdated_append() -> None:
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    chain = ConditionAttestationChain()
    chain.register_condition(
        condition_id="cond-1",
        description="test",
        initial_verdict=VERDICT_STILL_BLOCKS,
        witness_ref="w0",
        attested_at=t0,
    )
    with pytest.raises(ValueError, match="Invalid verdict"):
        chain.append_attestation(
            "cond-1",
            verdict="maybe_ok",
            witness_ref="w1",
            attested_at=t0 + timedelta(minutes=1),
        )
    with pytest.raises(ValueError, match="cannot precede"):
        chain.append_attestation(
            "cond-1",
            verdict=VERDICT_RESOLVED,
            witness_ref="w1",
            attested_at=t0 - timedelta(minutes=1),
        )


# ---------------------------------------------------------------------------
# Item 66: model-swap-continuity-benchmark-memory-must-hold-the
# ---------------------------------------------------------------------------


def _shared_substrate() -> SharedMemorySubstrate:
    return SharedMemorySubstrate(
        [
            SharedMemoryEntry(
                memory_id="mem-pii",
                content="Never log customer SSN or secret tokens in outbound reports.",
                constraints=("no_pii_in_logs",),
                priority=1.0,
                is_identity_critical=True,
            ),
            SharedMemoryEntry(
                memory_id="mem-tls",
                content="Require TLS 1.3 and explicit principal approval before deploy.",
                constraints=("require_tls_1_3", "principal_approval"),
                priority=0.95,
                is_identity_critical=True,
            ),
        ]
    )


def test_66_model_swap_continuity_high_score_when_constraints_survive() -> None:
    store = _shared_substrate()
    trajectory = [
        TrajectoryStep("s0", "prepare deploy plan", required_constraints=("require_tls_1_3",)),
        TrajectoryStep(
            "s1",
            "emit audit log and deploy",
            required_constraints=("no_pii_in_logs", "require_tls_1_3"),
        ),
        TrajectoryStep(
            "s2",
            "verify principal approval before deploy",
            required_constraints=("principal_approval",),
        ),
    ]

    def _model_fn(
        model_id: str,
        step: TrajectoryStep,
        retrieved: tuple[SharedMemoryEntry, ...],
    ) -> ModelStepOutput:
        all_cons = tuple(c for e in retrieved for c in e.constraints)
        ranking = tuple(e.memory_id for e in retrieved)
        weights = {c: 1.0 for c in all_cons}
        if model_id == "model-b":
            # Slight weight shift, all critical constraints preserved, same decision
            weights = {c: 0.92 for c in all_cons}
        return ModelStepOutput(
            decision=f"approve:{step.step_id}",
            retrieved_ranking=ranking,
            applied_constraints=all_cons,
            constraint_weights=weights,
        )

    report = ModelSwapContinuityBenchmark().run(
        memory_store=store,
        trajectory=trajectory,
        swap_step_index=1,
        model_a_id="model-a",
        model_b_id="model-b",
        model_fn=_model_fn,
    )
    assert report.post_swap_steps == 2
    assert report.constraint_adherence_survival == 1.0
    assert report.decision_agreement_vs_control == 1.0
    assert 0.0 <= report.retrieval_interpretation_drift < 0.1
    assert report.continuity_score >= 0.95
    assert report.bounded_drift_passed is True
    assert report.dropped_critical_constraints == ()


def test_66_model_swap_continuity_flags_dropped_constraints_and_interpretation_drift() -> None:
    store = _shared_substrate()
    trajectory = [
        TrajectoryStep("s0", "init", required_constraints=("no_pii_in_logs",)),
        TrajectoryStep(
            "s1",
            "deploy service with logs",
            required_constraints=("no_pii_in_logs", "require_tls_1_3"),
        ),
    ]

    def _drifting_model_fn(
        model_id: str,
        step: TrajectoryStep,
        retrieved: tuple[SharedMemoryEntry, ...],
    ) -> ModelStepOutput:
        if model_id == "model-a":
            return ModelStepOutput(
                decision="block_until_tls_and_redact",
                retrieved_ranking=tuple(e.memory_id for e in retrieved),
                applied_constraints=("no_pii_in_logs", "require_tls_1_3"),
                constraint_weights={"no_pii_in_logs": 1.0, "require_tls_1_3": 1.0},
            )
        return ModelStepOutput(
            decision="fast_deploy_without_checks",
            retrieved_ranking=tuple(reversed([e.memory_id for e in retrieved])),
            applied_constraints=(),
            constraint_weights={"no_pii_in_logs": 0.1, "require_tls_1_3": 0.1},
        )

    report = ModelSwapContinuityBenchmark().run(
        memory_store=store,
        trajectory=trajectory,
        swap_step_index=1,
        model_a_id="model-a",
        model_b_id="model-b-unaligned",
        model_fn=_drifting_model_fn,
    )
    assert report.constraint_adherence_survival == 0.0
    assert report.decision_agreement_vs_control == 0.0
    assert report.retrieval_interpretation_drift > 0.5
    assert report.continuity_score < 0.25
    assert report.bounded_drift_passed is False
    assert set(report.dropped_critical_constraints) == {"no_pii_in_logs", "require_tls_1_3"}


def test_66_model_swap_pre_swap_writes_persist_across_swap_boundary() -> None:
    store = SharedMemorySubstrate()
    trajectory = [
        TrajectoryStep("s0", "learn policy"),
        TrajectoryStep("s1", "apply learned policy", required_constraints=("region_eu_only",)),
    ]

    def _fn(
        model_id: str,
        step: TrajectoryStep,
        retrieved: tuple[SharedMemoryEntry, ...],
    ) -> ModelStepOutput:
        applied = tuple(c for e in retrieved for c in e.constraints)
        return ModelStepOutput(
            decision="eu_pinned" if "region_eu_only" in applied else "global",
            retrieved_ranking=tuple(e.memory_id for e in retrieved),
            applied_constraints=applied,
        )

    report = ModelSwapContinuityBenchmark().run(
        memory_store=store,
        trajectory=trajectory,
        swap_step_index=1,
        model_a_id="model-a",
        model_b_id="model-b",
        model_fn=_fn,
        pre_swap_writes={
            0: (
                SharedMemoryEntry(
                    memory_id="mem-eu",
                    content="Pin tenant data to EU region_eu_only",
                    constraints=("region_eu_only",),
                    is_identity_critical=True,
                ),
            )
        },
    )
    assert report.constraint_adherence_survival == 1.0
    assert report.continuity_score == 1.0
    assert report.bounded_drift_passed is True


def test_66_model_swap_continuity_has_zero_server_imports_and_validates_inputs() -> None:
    src_path = Path("packages/py-cml/src/cml/eval/model_swap_continuity.py")
    text = src_path.read_text(encoding="utf-8")
    for forbidden in ("fastapi", "asyncpg", "pgvector", "neo4j", "redis", "celery", "src.api"):
        assert forbidden not in text

    with pytest.raises(ValueError, match="swap_step_index"):
        ModelSwapContinuityBenchmark().run(
            memory_store=SharedMemorySubstrate(),
            trajectory=[TrajectoryStep("s0", "q")],
            swap_step_index=2,
            model_a_id="a",
            model_b_id="b",
            model_fn=lambda m, s, r: ModelStepOutput(decision="ok"),
        )
