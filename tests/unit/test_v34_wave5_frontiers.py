"""Unit tests for CML v3.4+ Wave 5 Frontier implementations (Items 45..55)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryPacket, MemoryRecord, Provenance, RetrievedMemory
from src.memory.neocortical.schemas import FactCategory, SemanticFact
from src.retrieval import (
    DisclosureBudgetAuditor,
    infer_attribute_category,
    infer_sensitivity_bucket,
)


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
