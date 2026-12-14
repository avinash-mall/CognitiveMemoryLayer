"""Unit tests for CML v3.4+ Wave 6 Frontier implementations (Items 56..66)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from src.consolidation import (
    DRIFT_OPPOSITE_COUNTING,
    DRIFT_PAIRWISE_CONTRADICTION,
    DRIFT_TRANSITIVE_CYCLE,
    DRIFT_UNIT_CONVENTION,
    EPISTEMIC_QUARANTINED,
    ContextBankRotAuditor,
)
from src.intrinsic import (
    STRONG_OUT_OF_LOOP,
    WEAK_SELF_SELECTED,
    EpisodicCheckpoint,
    ExternalAnchorRegistry,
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
