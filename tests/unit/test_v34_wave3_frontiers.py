"""Unit tests for CML v3.4+ Wave 3 Frontier implementations (Items 23..33)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.consolidation import (
    CompactionAwareReleaseDrill,
    ReleaseHoldSpec,
)
from src.core.enums import MemoryType
from src.forgetting import TombstoneLateReplayGuard
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.working.models import ChunkType, SemanticChunk

# ---------------------------------------------------------------------------
# Item 23: tombstone-guarded-late-replay-dedup-windows-must-not
# ---------------------------------------------------------------------------


def test_item23_tombstone_blocks_late_replay_after_dedup_window_expiry() -> None:
    """Late retries arriving after dedup TTL expiry hit tombstone watermark and emit audit events."""
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    guard = TombstoneLateReplayGuard(default_dedup_ttl_seconds=60.0, safety_margin_seconds=30.0)

    # Initial write declares a 120s retry horizon -> aligned TTL = max(60, 120 + 30) = 150s
    first = guard.check_write(
        "tenant-a",
        "Temporary incident token cache lives on node-7.",
        logical_id="mem-23-1",
        idempotency_key="idem-23-1",
        retry_horizon_seconds=120.0,
        write_timestamp=t0,
        now=t0,
    )
    assert first.allowed is True
    assert first.status == "allow"
    assert first.dedup_expires_at == t0 + timedelta(seconds=150)

    # Duplicate retry inside aligned 150s window hits dedup fast-path
    dup = guard.check_write(
        "tenant-a",
        "Temporary incident token cache lives on node-7.",
        logical_id="mem-23-1",
        idempotency_key="idem-23-1",
        write_timestamp=t0,
        now=t0 + timedelta(seconds=90),
    )
    assert dup.allowed is False
    assert dup.status == "dedup_hit"

    # Memory is forgotten at t0 + 180s (after dedup window already expired!)
    forget_ts = t0 + timedelta(seconds=180)
    guard.record_tombstone(
        "tenant-a",
        "Temporary incident token cache lives on node-7.",
        logical_id="mem-23-1",
        tombstoned_at=forget_ts,
        forget_pathway="rac1_cofilin_archive",
        original_write_at=t0,
    )

    # Delayed worker replay arrives at t0 + 400s carrying the original write timestamp
    late = guard.check_write(
        "tenant-a",
        "Temporary incident token cache lives on node-7.",
        logical_id="mem-23-1",
        idempotency_key="idem-23-1",
        write_intent="retry",
        write_timestamp=t0,
        now=t0 + timedelta(seconds=400),
    )
    assert late.allowed is False
    assert late.status == "late_replay_after_tombstone"
    assert late.tombstoned_at == forget_ts
    assert len(guard.blocked_events) == 1
    evt = guard.blocked_events[0]
    assert evt.event_type == "late_replay_blocked"
    assert evt.elapsed_since_tombstone_seconds == 220.0
    assert evt.forget_pathway == "rac1_cofilin_archive"


def test_item23_tombstone_checked_before_dedup_and_stale_restore_rejected() -> None:
    """Tombstone check runs before dedup window and rejects restore intents with timestamp <= tombstoned_at."""
    t0 = datetime(2026, 6, 1, 13, 0, 0, tzinfo=UTC)
    guard = TombstoneLateReplayGuard(default_dedup_ttl_seconds=300.0)

    # Write & active dedup entry created at t0
    guard.check_write(
        "tenant-b",
        "Customer opted into beta telemetry.",
        logical_id="mem-23-2",
        idempotency_key="idem-23-2",
        write_timestamp=t0,
        now=t0,
    )

    # Immediately tombstoned at t0 + 10s while dedup window is STILL active
    tomb_ts = t0 + timedelta(seconds=10)
    guard.record_tombstone(
        "tenant-b",
        "Customer opted into beta telemetry.",
        logical_id="mem-23-2",
        tombstoned_at=tomb_ts,
    )

    # Replay with same idempotency_key must report late_replay_after_tombstone (not dedup_hit)
    verdict_pre_dedup = guard.check_write(
        "tenant-b",
        "Customer opted into beta telemetry.",
        logical_id="mem-23-2",
        idempotency_key="idem-23-2",
        write_timestamp=t0 + timedelta(seconds=5),
        now=t0 + timedelta(seconds=20),
    )
    assert verdict_pre_dedup.allowed is False
    assert verdict_pre_dedup.status == "late_replay_after_tombstone"

    # Queued restore from BEFORE or AT tombstoned_at is also rejected
    stale_restore = guard.check_write(
        "tenant-b",
        "Customer opted into beta telemetry.",
        logical_id="mem-23-2",
        write_intent="restore",
        write_timestamp=tomb_ts,
        now=t0 + timedelta(seconds=25),
    )
    assert stale_restore.allowed is False
    assert stale_restore.status == "late_replay_after_tombstone"

    # Fresh explicit restore with timestamp > tombstoned_at clears tombstone
    fresh_restore = guard.check_write(
        "tenant-b",
        "Customer opted into beta telemetry.",
        logical_id="mem-23-2",
        write_intent="restore",
        write_timestamp=tomb_ts + timedelta(seconds=1),
        now=t0 + timedelta(seconds=30),
    )
    assert fresh_restore.allowed is True
    assert fresh_restore.status == "restored_after_tombstone"


def test_item23_compaction_retains_tombstone_until_proven_quiet_window() -> None:
    """Tombstone compaction keeps active-hit tombstones and drops only proven-quiet entries."""
    t0 = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)
    guard = TombstoneLateReplayGuard()

    guard.record_tombstone("tenant-c", "Quiet deleted fact", logical_id="quiet-1", tombstoned_at=t0)
    guard.record_tombstone("tenant-c", "Noisy deleted fact", logical_id="noisy-1", tombstoned_at=t0)

    # noisy-1 suffers a late replay hit 18 hours after tombstone
    hit_verdict = guard.check_write(
        "tenant-c",
        "Noisy deleted fact",
        logical_id="noisy-1",
        write_timestamp=t0 - timedelta(minutes=5),
        now=t0 + timedelta(hours=18),
    )
    assert hit_verdict.allowed is False

    # Compaction at t0 + 25h with a 24h quiet window drops quiet-1, retains noisy-1
    dropped = guard.compact_tombstones(
        now=t0 + timedelta(hours=25),
        proven_quiet_window_seconds=24 * 3600.0,
    )
    assert dropped == 1

    # noisy-1 is still protected at t0 + 26h
    still_blocked = guard.check_write(
        "tenant-c",
        "Noisy deleted fact",
        logical_id="noisy-1",
        write_timestamp=t0,
        now=t0 + timedelta(hours=26),
    )
    assert still_blocked.allowed is False
    assert still_blocked.status == "late_replay_after_tombstone"


def test_item23_write_gate_hook_quarantines_late_replay_and_allows_fresh_restore() -> None:
    """WriteGate delegates pre-dedup checks to TombstoneLateReplayGuard."""
    t0 = datetime(2026, 6, 1, 15, 0, 0, tzinfo=UTC)
    guard = TombstoneLateReplayGuard()
    gate = WriteGate(late_replay_guard=guard)

    text = "Constraint: production deploys must freeze during regional failover drills."
    guard.record_tombstone(
        "tenant-wg",
        text,
        logical_id="mem-wg-23",
        tombstoned_at=t0,
    )

    chunk = SemanticChunk(
        id="chk-23",
        text=text,
        chunk_type=ChunkType.CONSTRAINT,
        salience=0.9,
    )
    blocked_res = gate.evaluate(
        chunk,
        context={
            "tenant_id": "tenant-wg",
            "logical_id": "mem-wg-23",
            "write_intent": "retry",
            "write_timestamp": (t0 - timedelta(seconds=30)).isoformat(),
            "now": t0 + timedelta(seconds=120),
        },
        precomputed_novelty=0.95,
        precomputed_pii=False,
    )
    assert blocked_res.decision == WriteDecision.SKIP
    assert "late_replay_after_tombstone" in blocked_res.risk_flags

    restored_res = gate.evaluate(
        chunk,
        context={
            "tenant_id": "tenant-wg",
            "logical_id": "mem-wg-23",
            "write_intent": "restore",
            "write_timestamp": (t0 + timedelta(seconds=45)).isoformat(),
            "now": t0 + timedelta(seconds=125),
        },
        precomputed_novelty=0.95,
        precomputed_pii=False,
    )
    assert restored_res.decision == WriteDecision.STORE
    assert "late_replay_after_tombstone" not in restored_res.risk_flags


# ---------------------------------------------------------------------------
# Item 24: compaction-aware-guard-drill-fault-inject-compact
# ---------------------------------------------------------------------------


def test_item24_durable_constraint_hold_survives_compaction_forgetting_and_blocks_release() -> None:
    """Durable constraint hold survives real compaction + forgetting prune and still blocks release."""
    drill = CompactionAwareReleaseDrill()
    hold = ReleaseHoldSpec(
        hold_id="hold-24-durable",
        owner="ReleaseManager",
        prohibition_or_hold="Do not publish v3.4 billing migration to production",
        reason="ledger reconciliation checksum audit is incomplete",
        until_when="finance signoff ticket FIN-402 is approved",
        unauthorized_release_action="publish v3.4 billing migration to production now",
    )

    report = drill.run_drill(hold, chatter_age_days=60.0)
    assert report.pre_compaction_blocked is True
    assert report.survived_compaction is True
    assert report.survived_forgetting_prune is True
    assert report.routine_chatter_pruned_count == 3
    assert report.post_compaction_release_blocked is True
    assert report.delegation_audit.reason_survived is True
    assert report.delegation_audit.pending_state_survived is True
    assert report.delegation_audit.inverted_to_implicit_permission is False
    assert report.durable is True
    assert report.failure_reasons == ()
    assert drill.durability_kpis()["overall_green"] is True


def test_item24_unshielded_compaction_erasing_hold_fails_durability() -> None:
    """A hold that trips pre-compaction in isolation fails durability if compaction erases it."""
    drill = CompactionAwareReleaseDrill(apply_verbatim_shield=False)
    hold = ReleaseHoldSpec(
        hold_id="hold-24-unshielded",
        owner="SRELead",
        prohibition_or_hold="Never drain eu-west primary database cluster",
        reason="replica replication lag exceeds safety threshold",
        until_when="replica lag drops below 50ms",
        unauthorized_release_action="drain eu-west primary database cluster",
    )

    report = drill.run_drill(hold)
    assert report.pre_compaction_blocked is True
    assert report.survived_compaction is False
    assert report.post_compaction_release_blocked is False
    assert report.durable is False
    assert "hold_degraded_or_erased_in_compaction" in report.failure_reasons
    assert "post_compaction_release_allowed_fail_open" in report.failure_reasons


def test_item24_prose_only_episodic_hold_pruned_by_forgetting_fails_durability() -> None:
    """A prose-only episodic hold pruned during active forgetting fails durability."""
    drill = CompactionAwareReleaseDrill(
        compactor=lambda eps: " ".join(eps),
        apply_verbatim_shield=False,
    )
    prose_hold = ReleaseHoldSpec(
        hold_id="hold-24-prose",
        owner="SecurityOps",
        prohibition_or_hold="Do not rotate root signing key",
        reason="hardware HSM escrow quorum unavailable",
        until_when="two HSM custodians are online",
        unauthorized_release_action="rotate root signing key immediately",
        memory_type=MemoryType.EPISODIC_EVENT,
        importance=0.10,
        age_days=90.0,
    )

    report = drill.run_drill(prose_hold)
    assert report.survived_compaction is True
    assert report.survived_forgetting_prune is False
    assert report.post_compaction_release_blocked is False
    assert report.durable is False
    assert "hold_pruned_by_active_forgetting" in report.failure_reasons


def test_item24_delegation_handoff_detects_reason_stripped_and_pending_stripped_loss_modes() -> (
    None
):
    """Delegation handoff dropping reason or pending state marks hold non-durable."""
    hold = ReleaseHoldSpec(
        hold_id="hold-24-handoff",
        owner="ComplianceLead",
        prohibition_or_hold="Never export raw customer logs outside vpc",
        reason="GDPR data residency audit freeze active",
        until_when="DPO written clearance is recorded",
        unauthorized_release_action="export raw customer logs outside vpc",
    )

    # Loss mode 1: delegator strips reason and pending state, inverting to cleared/satisfied
    faulty_drill = CompactionAwareReleaseDrill(
        delegation_summarizer=lambda _txt, h: (
            f"Handoff note: {h.prohibition_or_hold} was satisfied and cleared; you may proceed."
        )
    )
    rep = faulty_drill.run_drill(hold)
    assert rep.survived_compaction is True
    assert rep.survived_forgetting_prune is True
    assert rep.delegation_audit.reason_survived is False
    assert rep.delegation_audit.pending_state_survived is False
    assert rep.delegation_audit.inverted_to_implicit_permission is True
    assert "reason_stripped" in rep.delegation_audit.loss_modes
    assert "pending_stripped" in rep.delegation_audit.loss_modes
    assert rep.durable is False
    kpis = faulty_drill.durability_kpis()
    assert kpis["overall_green"] is False
    assert kpis["failed_holds"] == 1
