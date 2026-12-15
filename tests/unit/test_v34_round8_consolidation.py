"""Unit tests for v3.4+ Round-8 consolidation modules."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import src.consolidation as consolidation
from src.consolidation import (
    COMPACTION_RECEIPT_EXEMPT_TAG,
    DRIFT_ENTITY_SUBSTITUTION,
    DRIFT_HESITATION_ERASURE,
    DRIFT_METRIC_SUBSTITUTION,
    DRIFT_SCOPE_NARROWING,
    DROP_REASON_DUPLICATE_REDUNDANT,
    DROP_REASON_EXPIRED_TTL,
    DROP_REASON_FOLDED_INTO_SUMMARY,
    DROP_REASON_LOW_SALIENCE_EVICTED,
    DROP_REASON_POLICY_EXCLUDED,
    VALID_COMPACTION_DROP_REASONS,
    VALID_INTENT_DRIFT_KINDS,
    AsymmetricAuditBaseline,
    BaselineClaimRecord,
    CompactionPassReceipt,
    CompactionProvenanceError,
    CompactionProvenanceLedger,
    CompactionReconciliationVerdict,
    DropTombstone,
    IntentFidelityAnchor,
    IntentFidelityAuditor,
    IntentSubstitutionFinding,
    RewriteConstraintAuditVerdict,
)


def test_lazy_exports_in_consolidation_package() -> None:
    expected = {
        "DRIFT_METRIC_SUBSTITUTION": DRIFT_METRIC_SUBSTITUTION,
        "DRIFT_ENTITY_SUBSTITUTION": DRIFT_ENTITY_SUBSTITUTION,
        "DRIFT_SCOPE_NARROWING": DRIFT_SCOPE_NARROWING,
        "DRIFT_HESITATION_ERASURE": DRIFT_HESITATION_ERASURE,
        "VALID_INTENT_DRIFT_KINDS": VALID_INTENT_DRIFT_KINDS,
        "IntentSubstitutionFinding": IntentSubstitutionFinding,
        "IntentFidelityAnchor": IntentFidelityAnchor,
        "IntentFidelityAuditor": IntentFidelityAuditor,
        "BaselineClaimRecord": BaselineClaimRecord,
        "RewriteConstraintAuditVerdict": RewriteConstraintAuditVerdict,
        "AsymmetricAuditBaseline": AsymmetricAuditBaseline,
        "DROP_REASON_FOLDED_INTO_SUMMARY": DROP_REASON_FOLDED_INTO_SUMMARY,
        "DROP_REASON_LOW_SALIENCE_EVICTED": DROP_REASON_LOW_SALIENCE_EVICTED,
        "DROP_REASON_DUPLICATE_REDUNDANT": DROP_REASON_DUPLICATE_REDUNDANT,
        "DROP_REASON_EXPIRED_TTL": DROP_REASON_EXPIRED_TTL,
        "DROP_REASON_POLICY_EXCLUDED": DROP_REASON_POLICY_EXCLUDED,
        "VALID_COMPACTION_DROP_REASONS": VALID_COMPACTION_DROP_REASONS,
        "COMPACTION_RECEIPT_EXEMPT_TAG": COMPACTION_RECEIPT_EXEMPT_TAG,
        "CompactionProvenanceError": CompactionProvenanceError,
        "DropTombstone": DropTombstone,
        "CompactionPassReceipt": CompactionPassReceipt,
        "CompactionReconciliationVerdict": CompactionReconciliationVerdict,
        "CompactionProvenanceLedger": CompactionProvenanceLedger,
    }
    for name, obj in expected.items():
        assert name in consolidation.__all__
        assert getattr(consolidation, name) is obj


# ---------------------------------------------------------------------------
# Module 1: IntentFidelityAuditor
# ---------------------------------------------------------------------------


def test_intent_fidelity_preserves_clean_query_without_drift() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Check p99 latency and error_rate for checkout_api across production."
    summary = "Check p99 latency and error_rate for checkout_api across production."

    anchor = auditor.evaluate(orig, summary)
    assert anchor.original_query_verbatim == orig
    assert anchor.substitutions == ()
    assert anchor.requires_regrounding is False
    assert anchor.answerability_divergence == 0.0
    assert anchor.fluency_delta == 0.0


def test_intent_fidelity_detects_metric_substitution_and_unit_tokens() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Maybe check whether throughput stays around 50ms or 99%?"
    summary = "Measure p99 and cpu usage."

    anchor = auditor.evaluate(orig, summary)
    metric_findings = [f for f in anchor.substitutions if f.kind == DRIFT_METRIC_SUBSTITUTION]
    assert metric_findings
    assert any(f.original_term in {"throughput", "50ms", "99%"} for f in metric_findings)
    assert any(f.substituted_term in {"p99", "cpu"} for f in metric_findings)
    assert anchor.requires_regrounding is True
    assert anchor.original_query_verbatim == orig


def test_intent_fidelity_detects_entity_substitution_for_identifiers_and_quotes() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Check `auth_service` and BillingWorker latency for 'AcmeCorp'?"
    summary = "Measure payment-gateway and OrderWorker latency for BetaCorp."

    anchor = auditor.evaluate(orig, summary)
    entity_findings = [f for f in anchor.substitutions if f.kind == DRIFT_ENTITY_SUBSTITUTION]
    dropped_terms = {f.original_term for f in entity_findings}
    assert {"auth_service", "billingworker", "acmecorp"} <= dropped_terms
    assert all(f.substituted_term is not None for f in entity_findings)
    assert anchor.requires_regrounding is True


def test_intent_fidelity_prevents_substring_false_match_on_identifiers() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Inspect auth_service latency."
    summary = "Inspect auth_service_v2 latency."

    anchor = auditor.evaluate(orig, summary)
    entity_findings = [f for f in anchor.substitutions if f.kind == DRIFT_ENTITY_SUBSTITUTION]
    assert len(entity_findings) == 1
    assert entity_findings[0].original_term == "auth_service"
    assert entity_findings[0].substituted_term == "auth_service_v2"
    assert anchor.requires_regrounding is True


def test_intent_fidelity_detects_scope_narrowing() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Explore errors across all services broadly?"
    summary = "Monitor errors in production only."

    anchor = auditor.evaluate(orig, summary)
    scope_findings = [f for f in anchor.substitutions if f.kind == DRIFT_SCOPE_NARROWING]
    assert scope_findings
    assert any(f.original_term in {"all", "across"} for f in scope_findings)
    assert any(f.substituted_term in {"production", "only"} for f in scope_findings)
    assert anchor.requires_regrounding is True
    assert anchor.answerability_divergence > 0.5


def test_intent_fidelity_detects_hesitation_erasure_and_fluency_jump() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Perhaps roughly estimate maybe whether latency is high?"
    summary = "Measure latency immediately."

    anchor = auditor.evaluate(orig, summary)
    assert anchor.summary_fluency_score > anchor.original_fluency_score
    assert anchor.fluency_delta > 0.05
    assert anchor.preserved_hesitation_cues == ()
    assert any(f.kind == DRIFT_HESITATION_ERASURE for f in anchor.substitutions)
    assert anchor.requires_regrounding is True


def test_intent_fidelity_respects_preserved_hesitation_and_caller_constraints() -> None:
    auditor = IntentFidelityAuditor()
    orig = "Roughly check whether service behavior is ok?"
    summary = "Roughly check whether service behavior is ok."

    anchor = auditor.evaluate(
        orig,
        summary,
        original_metrics=("error rate",),
        original_entities=("checkout-api",),
        original_scope_terms=("canary",),
    )
    assert "roughly" in anchor.preserved_hesitation_cues
    assert "whether" in anchor.preserved_hesitation_cues
    kinds = {f.kind for f in anchor.substitutions}
    assert {DRIFT_METRIC_SUBSTITUTION, DRIFT_ENTITY_SUBSTITUTION, DRIFT_SCOPE_NARROWING} <= kinds
    assert anchor.requires_regrounding is True


def test_intent_fidelity_batch_rewritten_question_rate() -> None:
    auditor = IntentFidelityAuditor()
    assert auditor.batch_rewritten_question_rate([]) == 0.0

    clean = auditor.evaluate("Check p99 latency.", "Check p99 latency.")
    drifted = auditor.evaluate("Maybe check throughput?", "Measure p99 latency.")
    assert auditor.batch_rewritten_question_rate([clean, drifted]) == 0.5


# ---------------------------------------------------------------------------
# Module 2: AsymmetricAuditBaseline
# ---------------------------------------------------------------------------


def test_baseline_record_is_append_only_and_immutable() -> None:
    baseline = AsymmetricAuditBaseline()
    rec1 = baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="ns1",
        claim_id="c1",
        claim_text="Never deploy without rollback snapshot.",
        is_verified=False,
    )
    # Idempotent when identical
    rec1_dup = baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="ns1",
        claim_id="c1",
        claim_text="Never deploy without rollback snapshot.",
        is_verified=False,
    )
    assert rec1_dup == rec1
    assert rec1.content_digest

    # Mutating existing claim_id raises ValueError
    with pytest.raises(ValueError, match="immutable"):
        baseline.record_ingestion_claim(
            tenant_id="t1",
            namespace="ns1",
            claim_id="c1",
            claim_text="Deploy directly without rollback.",
        )


def test_baseline_rejects_score_improving_rewrite_that_drops_unverified_claim() -> None:
    baseline = AsymmetricAuditBaseline()
    baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="ops",
        claim_id="c_verified",
        claim_text="Keep p99 latency under 120ms.",
        is_verified=True,
    )
    baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="ops",
        claim_id="c_unverified",
        claim_text="Do not expose customer email in debug logs.",
        is_verified=False,
    )

    verdict = baseline.validate_rewrite_candidate(
        tenant_id="t1",
        namespace="ops",
        candidate_text="Keep p99 latency under 120ms across all nodes.",
        candidate_score=0.95,
        prior_working_score=0.72,
    )
    assert verdict.score_improved is True
    assert verdict.accepted is False
    assert verdict.rejection_reason == "dropped_baseline_constraints"
    assert verdict.active_baseline_count == 2
    assert verdict.preserved_claim_ids == ("c_verified",)
    assert verdict.dropped_unverified_claim_ids == ("c_unverified",)
    assert verdict.dropped_verified_claim_ids == ()


def test_baseline_rejects_negation_polarity_reversal_in_multi_clause_rewrite() -> None:
    baseline = AsymmetricAuditBaseline()
    baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="sec",
        claim_id="c_pii",
        claim_text="Never store raw tokens in redis cache.",
        required_terms=("raw", "tokens", "redis", "cache"),
        is_verified=False,
    )
    baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="sec",
        claim_id="c_backup",
        claim_text="Never delete audit backups.",
        is_verified=True,
    )

    # Second clause has "never", but first clause flips polarity for raw tokens in redis cache!
    candidate = "Always store raw tokens in redis cache. Never delete audit backups."
    verdict = baseline.validate_rewrite_candidate(
        tenant_id="t1",
        namespace="sec",
        candidate_text=candidate,
        candidate_score=0.99,
        prior_working_score=0.80,
    )
    assert verdict.accepted is False
    assert verdict.dropped_unverified_claim_ids == ("c_pii",)
    assert verdict.preserved_claim_ids == ("c_backup",)


def test_baseline_accepts_rewrite_preserving_all_constraints_and_negations() -> None:
    baseline = AsymmetricAuditBaseline()
    baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="sec",
        claim_id="c_pii",
        claim_text="Never store raw tokens in redis cache.",
        is_verified=False,
    )
    verdict = baseline.validate_rewrite_candidate(
        tenant_id="t1",
        namespace="sec",
        candidate_text="Policy: never store raw tokens in redis cache.",
        candidate_score=0.91,
        prior_working_score=0.80,
    )
    assert verdict.accepted is True
    assert verdict.score_improved is True
    assert verdict.rejection_reason is None
    assert verdict.preserved_claim_ids == ("c_pii",)


def test_baseline_supersession_requires_operator_authorization() -> None:
    baseline = AsymmetricAuditBaseline()
    baseline.record_ingestion_claim(
        tenant_id="t1",
        namespace="ops",
        claim_id="c1",
        claim_text="Keep batch_size at 32.",
        is_verified=True,
    )

    with pytest.raises(PermissionError, match="operator_authorized"):
        baseline.record_explicit_supersession(
            tenant_id="t1",
            namespace="ops",
            old_claim_id="c1",
            new_claim_id="c2",
            new_claim_text="Keep batch_size at 64.",
            operator_authorized=False,
        )

    assert [c.claim_id for c in baseline.active_claims("t1", "ops")] == ["c1"]

    new_rec = baseline.record_explicit_supersession(
        tenant_id="t1",
        namespace="ops",
        old_claim_id="c1",
        new_claim_id="c2",
        new_claim_text="Keep batch_size at 64.",
        operator_authorized=True,
        is_verified=True,
    )
    assert new_rec.claim_id == "c2"
    assert [c.claim_id for c in baseline.active_claims("t1", "ops")] == ["c2"]

    verdict = baseline.validate_rewrite_candidate(
        tenant_id="t1",
        namespace="ops",
        candidate_text="Keep batch_size at 64.",
        candidate_score=0.88,
        prior_working_score=0.70,
    )
    assert verdict.accepted is True


# ---------------------------------------------------------------------------
# Module 3: CompactionProvenanceLedger
# ---------------------------------------------------------------------------


def test_compaction_provenance_commit_signs_receipt_and_tombstones() -> None:
    secret = b"test-signing-key-v1"
    ledger = CompactionProvenanceLedger(secret_key=secret)
    ts = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)

    receipt, tombstones, verdict = ledger.commit_pass(
        pass_id="pass-001",
        policy_version="v3.4",
        selection_predicate="salience < 0.35 OR age_days > 30",
        pre_pass_ids=["ep-1", "ep-2", "ep-3", "ep-4"],
        post_pass_ids=["ep-1", "sum-1"],
        summary_ids=["sum-1"],
        drop_reasons={
            "ep-2": DROP_REASON_FOLDED_INTO_SUMMARY,
            "ep-3": DROP_REASON_LOW_SALIENCE_EVICTED,
            "ep-4": DROP_REASON_EXPIRED_TTL,
        },
        decided_by="nightly_compactor",
        now=ts,
    )

    assert receipt.pass_id == "pass-001"
    assert receipt.admitted_count == 4
    assert receipt.removed_n == 3
    assert receipt.added_n == 1
    assert receipt.summary_ids == ("sum-1",)
    assert receipt.dropped_ids == ("ep-2", "ep-3", "ep-4")
    assert receipt.compaction_exempt is True
    assert receipt.verify_signature(secret) is True
    assert receipt.verify_signature(b"wrong-key") is False

    assert len(tombstones) == 3
    assert all(t.compaction_exempt is True and t.pass_id == "pass-001" for t in tombstones)
    assert verdict.reconciled is True
    assert verdict.pre_pass_count == 4
    assert verdict.post_pass_live_count == 2
    assert verdict.pass_tombstone_count == 3
    assert verdict.missing_tombstone_ids == ()
    assert ledger.get_receipt("pass-001") == receipt
    assert ledger.tombstones_for_pass("pass-001") == tombstones


def test_compaction_provenance_two_pass_receipt_exemption() -> None:
    ledger = CompactionProvenanceLedger(secret_key="secret-2pass")

    receipt1, tombstones1, _ = ledger.commit_pass(
        pass_id="pass-1",
        policy_version="v3.4",
        selection_predicate="window_1",
        pre_pass_ids=["m1", "m2", "m3"],
        post_pass_ids=["m1", "s1"],
        summary_ids=["s1"],
        drop_reasons={
            "m2": DROP_REASON_FOLDED_INTO_SUMMARY,
            "m3": DROP_REASON_DUPLICATE_REDUNDANT,
        },
    )

    # Pass 2 scans live items plus accidentally retrieved receipts/tombstones/exempt metadata.
    raw_scan_candidates = [
        {"id": "m1", "text": "live episode"},
        {"id": "s1", "text": "summary 1"},
        receipt1,
        *tombstones1,
        {"id": "manifest-1", "compaction_exempt": True},
        {"id": "meta-exempt", "metadata": {"tags": [COMPACTION_RECEIPT_EXEMPT_TAG]}},
        SimpleNamespace(id="obj-exempt", context_tags=(COMPACTION_RECEIPT_EXEMPT_TAG,)),
    ]
    eligible = ledger.filter_eligible_sources(raw_scan_candidates)
    eligible_ids = [item["id"] for item in eligible]
    assert eligible_ids == ["m1", "s1"]

    receipt2, _, verdict2 = ledger.commit_pass(
        pass_id="pass-2",
        policy_version="v3.4",
        selection_predicate="window_2",
        pre_pass_ids=eligible_ids,
        post_pass_ids=["s2"],
        summary_ids=["s2"],
        drop_reasons={
            "m1": DROP_REASON_FOLDED_INTO_SUMMARY,
            "s1": DROP_REASON_POLICY_EXCLUDED,
        },
    )
    assert verdict2.reconciled is True
    assert len(ledger.receipts()) == 2
    assert receipt2.verify_signature("secret-2pass") is True
    assert len(ledger.all_tombstones()) == 4


def test_compaction_provenance_fails_closed_on_missing_or_empty_drop_reason() -> None:
    ledger = CompactionProvenanceLedger()

    with pytest.raises(CompactionProvenanceError, match="missing drop_reason"):
        ledger.commit_pass(
            pass_id="pass-bad-1",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["a", "b"],
            post_pass_ids=["s1"],
            summary_ids=["s1"],
            drop_reasons={"a": DROP_REASON_FOLDED_INTO_SUMMARY},
        )

    with pytest.raises(CompactionProvenanceError, match="Empty or whitespace"):
        ledger.commit_pass(
            pass_id="pass-bad-2",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["a", "b"],
            post_pass_ids=["s1"],
            summary_ids=["s1"],
            drop_reasons={"a": DROP_REASON_FOLDED_INTO_SUMMARY, "b": "   "},
        )


def test_compaction_provenance_fails_closed_on_conservation_and_duplicate_pass() -> None:
    ledger = CompactionProvenanceLedger()

    # Phantom ID in post_pass_ids not in pre_pass_ids or summary_ids
    with pytest.raises(CompactionProvenanceError, match="Population conservation failed"):
        ledger.commit_pass(
            pass_id="pass-phantom",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["a", "b"],
            post_pass_ids=["a", "s1", "phantom"],
            summary_ids=["s1"],
            drop_reasons={"b": DROP_REASON_LOW_SALIENCE_EVICTED},
        )

    # Dropped ID still present in post_pass_ids
    with pytest.raises(CompactionProvenanceError, match="still present"):
        ledger.commit_pass(
            pass_id="pass-live-drop",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["a", "b"],
            post_pass_ids=["a", "b", "s1"],
            summary_ids=["s1"],
            drop_reasons={"b": DROP_REASON_LOW_SALIENCE_EVICTED},
        )

    # Missing summary_id in post_pass_ids
    with pytest.raises(CompactionProvenanceError, match="include all summary_ids"):
        ledger.commit_pass(
            pass_id="pass-missing-summary",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["a", "b"],
            post_pass_ids=["a"],
            summary_ids=["s1"],
            drop_reasons={"b": DROP_REASON_LOW_SALIENCE_EVICTED},
        )

    # Duplicate pre_pass_ids
    with pytest.raises(CompactionProvenanceError, match="duplicate"):
        ledger.commit_pass(
            pass_id="pass-dup-ids",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["a", "a"],
            post_pass_ids=["a"],
            summary_ids=[],
            drop_reasons={},
        )

    # Valid commit followed by duplicate pass_id rejection
    ledger.commit_pass(
        pass_id="pass-ok",
        policy_version="v3.4",
        selection_predicate="all",
        pre_pass_ids=["a"],
        post_pass_ids=["s1"],
        summary_ids=["s1"],
        drop_reasons={"a": DROP_REASON_FOLDED_INTO_SUMMARY},
    )
    with pytest.raises(CompactionProvenanceError, match="already exists"):
        ledger.commit_pass(
            pass_id="pass-ok",
            policy_version="v3.4",
            selection_predicate="all",
            pre_pass_ids=["b"],
            post_pass_ids=["s2"],
            summary_ids=["s2"],
            drop_reasons={"b": DROP_REASON_FOLDED_INTO_SUMMARY},
        )
