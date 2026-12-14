"""Unit tests for CML v3.4+ Wave 3 Frontier implementations (Items 23..33)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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
