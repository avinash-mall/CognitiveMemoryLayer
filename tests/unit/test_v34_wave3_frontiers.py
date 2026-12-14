"""Unit tests for CML v3.4+ Wave 3 Frontier implementations (Items 23..33)."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from src.consolidation import (
    AtomicDigestPair,
    AtomicPairCommitGate,
    CompactionAwareReleaseDrill,
    ConsolidationGenerationFence,
    ConsolidationWorkerLeaseRegistry,
    IntentScopedWriteEnvelope,
    IntentScopedWriteFence,
    LeaseConflictError,
    RecheckDemotionTracker,
    ReleaseHoldSpec,
    TrustTier,
    compute_context_seal_digest,
    downgrade_only_merge,
    mint_fetch_provenance,
    validate_atomic_digest_pair,
    validate_downgrade_only_propagation,
)
from src.consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
from src.core.enums import MemorySource, MemoryType
from src.core.schemas import MemoryRecord, Provenance, RetrievedMemory
from src.forgetting import (
    StructuredFalsifier,
    TombstoneLateReplayGuard,
    evaluate_structured_falsifier,
)
from src.intrinsic import (
    PremiseBasisRef,
    PremiseLedger,
    TieredIntrinsicStore,
)
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.working.models import ChunkType, SemanticChunk
from src.retrieval import (
    DRIFT_MISSING_FROM_INDEX,
    DRIFT_PHANTOM_INDEX_ENTRY,
    DRIFT_STALE_DIGEST_MISMATCH,
    STATE_INDEX_CONFIRMED,
    STATE_INDEX_SUSPECT,
    STATE_INDEX_UNVERIFIED,
    IndexDriftAttestation,
    IndexDriftAuditor,
    IndexProjectionEntry,
    PipelineManifestStamp,
    PipelineVersionedVerdictStore,
    ShadowRetrievalBudgetDiffer,
)
from src.retrieval.packet_builder import MemoryPacketBuilder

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


# ---------------------------------------------------------------------------
# Item 25: lease-enforced-memory-write-sink-with-partition-safe
# ---------------------------------------------------------------------------


def test_item25_dead_worker_without_cancel_event_fails_apply_time_lease_check() -> None:
    """OOM-killed worker with no explicit cancel event cannot flush queued writes post-expiry."""
    t0 = datetime(2026, 6, 2, 10, 0, 0, tzinfo=UTC)
    registry = ConsolidationWorkerLeaseRegistry(
        default_ttl_seconds=30.0,
        grace_period_seconds=5.0,
    )

    lease = registry.acquire_lease("tenant-25", "worker-oom", now=t0)
    assert lease.lease_epoch == 1

    ok_receipt = registry.validate_write_commit(
        "tenant-25",
        "worker-oom",
        lease.lease_epoch,
        now=t0 + timedelta(seconds=15),
    )
    assert ok_receipt.allowed is True
    assert ok_receipt.decision == "committed"

    # Worker dies ungracefully (no cancel bump); queued write lands at t0 + 40s (> grace)
    late_receipt = registry.validate_write_commit(
        "tenant-25",
        "worker-oom",
        lease.lease_epoch,
        now=t0 + timedelta(seconds=40),
    )
    assert late_receipt.allowed is False
    assert late_receipt.decision == "rejected_expired_lease"


def test_item25_partitioned_worker_resuming_after_takeover_fenced_out_by_lease_epoch() -> None:
    """Partitioned worker resuming after takeover is fenced out by lease_epoch without corrupting active worker."""
    t0 = datetime(2026, 6, 2, 11, 0, 0, tzinfo=UTC)
    registry = ConsolidationWorkerLeaseRegistry(
        default_ttl_seconds=20.0,
        grace_period_seconds=5.0,
    )

    lease_w1 = registry.acquire_lease("tenant-25b", "worker-1", now=t0)
    assert lease_w1.lease_epoch == 1

    # Premature takeover while worker-1 lease is active must fail
    with pytest.raises(LeaseConflictError):
        registry.acquire_lease("tenant-25b", "worker-2", now=t0 + timedelta(seconds=10))

    # After expiry + grace, worker-2 legitimately takes over at epoch 2
    lease_w2 = registry.acquire_lease("tenant-25b", "worker-2", now=t0 + timedelta(seconds=30))
    assert lease_w2.lease_epoch == 2

    # Partitioned worker-1 wakes up and tries to renew & commit under epoch 1 -> fenced!
    renew_w1 = registry.renew_lease(
        "tenant-25b",
        "worker-1",
        lease_w1.lease_epoch,
        now=t0 + timedelta(seconds=32),
    )
    assert renew_w1.renewed is False
    assert "fenced_superseded_epoch" in renew_w1.reason

    fenced_commit = registry.validate_write_commit(
        "tenant-25b",
        "worker-1",
        lease_w1.lease_epoch,
        now=t0 + timedelta(seconds=32),
    )
    assert fenced_commit.allowed is False
    assert fenced_commit.decision == "fenced_superseded_epoch"
    assert fenced_commit.active_epoch == 2

    # Active worker-2 state remains completely intact and commits cleanly
    active_commit = registry.validate_write_commit(
        "tenant-25b",
        "worker-2",
        lease_w2.lease_epoch,
        now=t0 + timedelta(seconds=35),
    )
    assert active_commit.allowed is True
    assert active_commit.decision == "committed"
    assert registry.current_lease("tenant-25b") == lease_w2


def test_item25_partition_safe_grace_window_avoids_false_death_and_parks_unreachable_quorum() -> (
    None
):
    """Grace window consults liveness authority to prevent false death and parks writes when unreachable."""
    t0 = datetime(2026, 6, 2, 12, 0, 0, tzinfo=UTC)
    quorum_state = {"probe": "alive"}
    registry = ConsolidationWorkerLeaseRegistry(
        default_ttl_seconds=20.0,
        grace_period_seconds=15.0,
        liveness_authority=lambda _tenant, _worker: quorum_state["probe"],
    )

    lease = registry.acquire_lease("tenant-25c", "worker-live", now=t0)

    # Missed heartbeat at t0 + 25s (inside grace window), quorum reports worker is ALIVE
    grace_ok = registry.validate_write_commit(
        "tenant-25c",
        "worker-live",
        lease.lease_epoch,
        now=t0 + timedelta(seconds=25),
    )
    assert grace_ok.allowed is True
    assert grace_ok.decision == "committed_in_grace"

    # Another worker cannot steal the lease during grace while liveness authority says alive
    with pytest.raises(LeaseConflictError):
        registry.acquire_lease("tenant-25c", "worker-stealer", now=t0 + timedelta(seconds=26))

    # Network partition makes liveness authority unreachable -> write parked in quarantine
    quorum_state["probe"] = "unreachable"
    parked = registry.validate_write_commit(
        "tenant-25c",
        "worker-live",
        lease.lease_epoch,
        payload={"gist": "chapter-4"},
        now=t0 + timedelta(seconds=28),
    )
    assert parked.allowed is False
    assert parked.decision == "quarantined_partition"
    assert len(registry.quarantined_writes) == 1

    # Partition heals within grace: worker-live renews epoch 1 and promotes its parked write
    quorum_state["probe"] = "alive"
    renewed = registry.renew_lease(
        "tenant-25c",
        "worker-live",
        lease.lease_epoch,
        now=t0 + timedelta(seconds=30),
    )
    assert renewed.renewed is True
    promoted = registry.promote_quarantined_for_active_lease(
        "tenant-25c",
        now=t0 + timedelta(seconds=31),
    )
    assert len(promoted) == 1
    assert promoted[0].payload == {"gist": "chapter-4"}
    assert len(registry.quarantined_writes) == 0


def test_item25_embedded_single_process_mode_is_zero_overhead_lease_free() -> None:
    """Embedded single-process SQLite mode stays completely lease-free with zero tracking overhead."""
    t0 = datetime(2026, 6, 2, 13, 0, 0, tzinfo=UTC)
    embedded = ConsolidationWorkerLeaseRegistry(embedded_mode=True)

    lease = embedded.acquire_lease("local-sqlite", "inproc", now=t0)
    assert lease.status == "embedded_bypass"
    assert lease.lease_epoch == 0
    assert embedded.current_lease("local-sqlite") is None

    receipt = embedded.validate_write_commit("local-sqlite", "inproc", 0, now=t0)
    assert receipt.allowed is True
    assert receipt.decision == "embedded_bypass"
    assert len(embedded.receipts) == 0


# ---------------------------------------------------------------------------
# Item 26: intent-scoped-write-fencing-with-liveness-epoch
# ---------------------------------------------------------------------------


def test_item26_queued_zombie_worker_write_rejected_with_zombie_epoch_rejected_receipt() -> None:
    """Queued writes from an OOM-killed/superseded worker epoch are rejected as zombie_epoch_rejected."""
    t0 = datetime(2026, 6, 3, 9, 0, 0, tzinfo=UTC)
    gen_fence = ConsolidationGenerationFence()
    leases = ConsolidationWorkerLeaseRegistry(default_ttl_seconds=20.0, grace_period_seconds=5.0)
    fence = IntentScopedWriteFence(generation_fence=gen_fence, lease_registry=leases)

    run_lease = gen_fence.begin_run("tenant-26")
    w1_lease = leases.acquire_lease("tenant-26", "worker-a", now=t0)

    # Worker-a queues a write before crashing
    queued_zombie = IntentScopedWriteEnvelope(
        tenant_id="tenant-26",
        worker_id="worker-a",
        intent_id="intent-gist-1",
        run_generation=run_lease.generation,
        lease_epoch=w1_lease.lease_epoch,
        payload={"summary": "stale zombie summary"},
        enqueued_at=t0 + timedelta(seconds=5),
    )

    # Lease expires and worker-b takes over at epoch 2
    w2_lease = leases.acquire_lease("tenant-26", "worker-b", now=t0 + timedelta(seconds=30))
    assert w2_lease.lease_epoch == 2

    # Sink applies the delayed queue item at t0 + 32s -> atomically fenced!
    receipt = fence.apply_write(queued_zombie, now=t0 + timedelta(seconds=32))
    assert receipt.allowed is False
    assert receipt.status == "zombie_epoch_rejected"
    assert len(fence.committed_entries("tenant-26")) == 0
    audit = fence.audit_chain_liveness("tenant-26")
    assert audit["zombie_writes_rejected"] == 1
    assert audit["zombie_writes_accepted"] == 0


def test_item26_selective_intent_cancellation_blocks_named_intent_while_siblings_commit() -> None:
    """Intent-keyed cancellation tombstones block only the named intent without killing sibling writes."""
    t0 = datetime(2026, 6, 3, 10, 0, 0, tzinfo=UTC)
    gen_fence = ConsolidationGenerationFence()
    leases = ConsolidationWorkerLeaseRegistry(default_ttl_seconds=60.0)
    fence = IntentScopedWriteFence(generation_fence=gen_fence, lease_registry=leases)

    run = gen_fence.begin_run("tenant-26b")
    lease = leases.acquire_lease("tenant-26b", "worker-live", now=t0)

    fence.cancel_intent(
        "tenant-26b",
        "intent-drop-me",
        reason="poisoned cluster summary",
        now=t0 + timedelta(seconds=2),
    )

    good_a = IntentScopedWriteEnvelope(
        tenant_id="tenant-26b",
        worker_id="worker-live",
        intent_id="intent-keep-1",
        run_generation=run.generation,
        lease_epoch=lease.lease_epoch,
        payload={"fact": "valid-1"},
    )
    bad = IntentScopedWriteEnvelope(
        tenant_id="tenant-26b",
        worker_id="worker-live",
        intent_id="intent-drop-me",
        run_generation=run.generation,
        lease_epoch=lease.lease_epoch,
        payload={"fact": "bad"},
    )
    good_b = IntentScopedWriteEnvelope(
        tenant_id="tenant-26b",
        worker_id="worker-live",
        intent_id="intent-keep-2",
        run_generation=run.generation,
        lease_epoch=lease.lease_epoch,
        payload={"fact": "valid-2"},
    )

    r_good_a = fence.apply_write(good_a, now=t0 + timedelta(seconds=5))
    r_bad = fence.apply_write(bad, now=t0 + timedelta(seconds=6))
    r_good_b = fence.apply_write(good_b, now=t0 + timedelta(seconds=7))

    assert r_good_a.allowed is True and r_good_a.status == "committed"
    assert r_bad.allowed is False and r_bad.status == "intent_cancelled"
    assert r_good_b.allowed is True and r_good_b.status == "committed"
    committed_intents = [e.intent_id for e in fence.committed_entries("tenant-26b")]
    assert committed_intents == ["intent-keep-1", "intent-keep-2"]


def test_item26_superseded_run_generation_rejected_even_when_lease_still_active() -> None:
    """Generation bump rejects queued writes from prior run_generation with zombie_epoch_rejected."""
    t0 = datetime(2026, 6, 3, 11, 0, 0, tzinfo=UTC)
    gen_fence = ConsolidationGenerationFence()
    leases = ConsolidationWorkerLeaseRegistry(default_ttl_seconds=60.0)
    fence = IntentScopedWriteFence(generation_fence=gen_fence, lease_registry=leases)

    old_run = gen_fence.begin_run("tenant-26c")
    lease = leases.acquire_lease("tenant-26c", "worker-same", now=t0)
    gen_fence.bump_on_cancel_or_rollback("tenant-26c", reason="rollback_bad_prompt")

    stale_gen_write = IntentScopedWriteEnvelope(
        tenant_id="tenant-26c",
        worker_id="worker-same",
        intent_id="intent-old-gen",
        run_generation=old_run.generation,
        lease_epoch=lease.lease_epoch,
        payload={"fact": "from rolled-back generation"},
    )
    res = fence.apply_write(stale_gen_write, now=t0 + timedelta(seconds=5))
    assert res.allowed is False
    assert res.status == "zombie_epoch_rejected"
    assert "Superseded run_generation=1" in res.reason


def test_item26_chain_liveness_audit_flags_dead_epoch_citations_until_superseded_by_live_epoch() -> (
    None
):
    """Hash-chain reader treats dead-epoch entries as provisional until superseded by a live-epoch entry."""
    t0 = datetime(2026, 6, 3, 12, 0, 0, tzinfo=UTC)
    gen_fence = ConsolidationGenerationFence()
    leases = ConsolidationWorkerLeaseRegistry(default_ttl_seconds=20.0, grace_period_seconds=0.0)
    fence = IntentScopedWriteFence(generation_fence=gen_fence, lease_registry=leases)

    run = gen_fence.begin_run("tenant-26d")
    lease1 = leases.acquire_lease("tenant-26d", "worker-1", now=t0)
    r1 = fence.apply_write(
        IntentScopedWriteEnvelope(
            tenant_id="tenant-26d",
            worker_id="worker-1",
            intent_id="intent-ep1",
            run_generation=run.generation,
            lease_epoch=lease1.lease_epoch,
            payload={"step": 1},
        ),
        now=t0 + timedelta(seconds=5),
    )
    assert r1.allowed is True and r1.committed_entry_id is not None

    # Worker-1 dies ungracefully and epoch 1 is marked dead; worker-2 takes over at epoch 2
    fence.mark_epoch_dead("tenant-26d", lease1.lease_epoch)
    lease2 = leases.acquire_lease("tenant-26d", "worker-2", now=t0 + timedelta(seconds=25))

    mid_audit = fence.audit_chain_liveness("tenant-26d")
    assert mid_audit["sequence_valid"] is True
    assert mid_audit["provisional_dead_epoch_entry_ids"] == [r1.committed_entry_id]

    # Worker-2 commits a live-epoch entry superseding r1 -> r1 is no longer un-superseded provisional
    r2 = fence.apply_write(
        IntentScopedWriteEnvelope(
            tenant_id="tenant-26d",
            worker_id="worker-2",
            intent_id="intent-ep2-supersede",
            run_generation=run.generation,
            lease_epoch=lease2.lease_epoch,
            payload={"step": 1, "reverified": True},
            supersedes_entry_id=r1.committed_entry_id,
        ),
        now=t0 + timedelta(seconds=27),
    )
    assert r2.allowed is True

    final_audit = fence.audit_chain_liveness("tenant-26d")
    assert final_audit["sequence_valid"] is True
    assert final_audit["provisional_dead_epoch_entry_ids"] == []
    assert len(final_audit["authoritative_entry_ids"]) == 2


# ---------------------------------------------------------------------------
# Item 27: pipeline-version-verdict-expiry-with-re-baselining
# ---------------------------------------------------------------------------


def test_item27_verdict_stamped_and_expired_on_pipeline_upgrade_preserving_historical_family() -> (
    None
):
    """Pipeline upgrade downgrades stale verdicts to stale_verdict_reverify and queues probes without erasing history."""
    stamp_v33 = PipelineManifestStamp(
        pipeline_version="v3.3.0",
        embedding_model_version="nomic-v1.5",
        reranker_version="ce-v1",
        calibrator_fingerprint="cal-fp-01",
    )
    store = PipelineVersionedVerdictStore(stamp_v33)
    recorded = store.record_verdict(
        "mem-27-1",
        verdict_kind="verification",
        verdict_status="verified",
        score=0.94,
    )
    assert recorded.stamp.manifest_fingerprint == stamp_v33.manifest_fingerprint

    # Current-version lookup succeeds cleanly
    cur_hit = store.lookup_verdict("mem-27-1", verdict_kind="verification")
    assert cur_hit.found is True
    assert cur_hit.expired_by_pipeline_upgrade is False
    assert cur_hit.effective_status == "verified"

    # Upgrade pipeline -> queues rebaseline probe and downgrades cross-version lookup
    stamp_v34 = PipelineManifestStamp(
        pipeline_version="v3.4.0",
        embedding_model_version="nomic-v2-moe",
        reranker_version="ce-v2",
        calibrator_fingerprint="cal-fp-02",
    )
    queued_count = store.upgrade_pipeline(stamp_v34)
    assert queued_count == 1

    upgraded_hit = store.lookup_verdict("mem-27-1", verdict_kind="verification")
    assert upgraded_hit.found is True
    assert upgraded_hit.expired_by_pipeline_upgrade is True
    assert upgraded_hit.effective_status == "stale_verdict_reverify"

    # Historical family verdict remains intact and never overwritten
    hist = store.get_historical_verdict("mem-27-1", "verification", stamp_v33)
    assert hist is not None
    assert hist.verdict_status == "verified"
    assert hist.score == 0.94

    probes = store.drain_rebaseline_probes()
    assert len(probes) == 1
    assert probes[0].memory_id == "mem-27-1"
    assert probes[0].old_manifest_fingerprint == stamp_v33.manifest_fingerprint
    assert probes[0].new_manifest_fingerprint == stamp_v34.manifest_fingerprint


def test_item27_resolved_identity_drift_alarm_on_silent_backend_change_under_same_route_label() -> (
    None
):
    """Unchanged declared_route_label with shifted resolved manifest emits resolved_identity_drift_alarm."""
    stamp_a = PipelineManifestStamp(
        pipeline_version="v3.4.0",
        calibrator_fingerprint="fp16-cuda",
        declared_route_label="prod-hybrid",
    )
    stamp_b = PipelineManifestStamp(
        pipeline_version="v3.4.0",
        calibrator_fingerprint="fp32-cpu-fallback",
        declared_route_label="prod-hybrid",
    )
    store = PipelineVersionedVerdictStore(stamp_a)
    store.record_verdict("mem-27-drift", verdict_kind="active_cml_calibration")

    outcome = store.lookup_verdict(
        "mem-27-drift",
        verdict_kind="active_cml_calibration",
        current_stamp=stamp_b,
    )
    assert outcome.expired_by_pipeline_upgrade is True
    assert outcome.resolved_identity_drift_alarm is True
    assert outcome.rebaseline_probe_queued is True
    assert len(store.identity_drift_alarms) == 1


def test_item27_cross_version_comparability_claim_requires_rotating_canary_rebaseline() -> None:
    """Cross-version metric comparability claims fail closed until a rotating-canary rebaseline is recorded."""
    old_s = PipelineManifestStamp(pipeline_version="v3.3.2", index_version="hnsw-m16")
    new_s = PipelineManifestStamp(pipeline_version="v3.4.0", index_version="hnsw-m32")
    store = PipelineVersionedVerdictStore(old_s)

    ok_before, reason_before = store.validate_comparability_claim(old_s, new_s)
    assert ok_before is False
    assert reason_before == "missing_rebaseline_across_pipeline_boundary"

    live_queries = [
        "what is our prod deploy freeze policy?",
        "who owns billing ledger reconciliation?",
        "which region hosts failover redis?",
        "when does HSM signing key expire?",
    ]
    rbl = store.run_rebaseline_canaries(
        old_s,
        new_s,
        live_queries,
        evaluator_fn=lambda st, _q: 0.78 if st.pipeline_version == "v3.3.2" else 0.86,
        sample_size=3,
        rotation_offset=1,
    )
    assert rbl.canary_count == 3
    assert len(rbl.canary_batch_hash) == 16
    assert round(rbl.mean_score_delta, 4) == 0.08

    ok_after, reason_after = store.validate_comparability_claim(
        old_s,
        new_s,
        cited_rebaseline_id=rbl.rebaseline_id,
    )
    assert ok_after is True
    assert reason_after == f"rebaselined:{rbl.rebaseline_id}"


def test_item27_tiered_intrinsic_store_auto_expires_stale_pipeline_version_artifacts() -> None:
    """TieredIntrinsicStore stamps pipeline_version on calibration artifacts and expires them on upgrade."""
    tiered = TieredIntrinsicStore(pipeline_version="v3.3")
    tiered.put_steering_vector("llama-3", "tenant-1", {12: [0.1, 0.2, 0.3]})
    tiered.put_kv_cache("llama-3", "pfx-hash-1", {"kv": "cached"}, byte_size=128)

    assert tiered.get_steering_vector("llama-3", "tenant-1") == {12: [0.1, 0.2, 0.3]}
    assert tiered.get_kv_cache("llama-3", "pfx-hash-1") == {"kv": "cached"}

    expired_count = tiered.upgrade_pipeline_version("v3.4")
    assert expired_count == 2
    assert tiered.stats()["pipeline_version"] == "v3.4"
    assert tiered.get_steering_vector("llama-3", "tenant-1") is None
    assert tiered.get_kv_cache("llama-3", "pfx-hash-1") is None


# ---------------------------------------------------------------------------
# Item 28: fetch-time-provenance-minting-with-downgrade-only
# ---------------------------------------------------------------------------


def test_item28_trust_tier_lattice_and_downgrade_only_merge_enforces_weakest_link() -> None:
    """TrustTier forms strict total order and downgrade_only_merge blocks elevation."""
    assert (
        TrustTier.VERIFIED
        > TrustTier.CORROBORATED
        > TrustTier.ADVISORY
        > TrustTier.QUARANTINED
        > TrustTier.UNTRUSTED
    )
    floor = downgrade_only_merge(
        TrustTier.VERIFIED,
        TrustTier.CORROBORATED,
        TrustTier.ADVISORY,
    )
    assert floor == TrustTier.ADVISORY
    assert downgrade_only_merge() == TrustTier.UNTRUSTED

    bad_upgrade = validate_downgrade_only_propagation(
        [TrustTier.VERIFIED, TrustTier.ADVISORY],
        TrustTier.VERIFIED,
        writer_role="micro_sleep_summarizer",
    )
    assert bad_upgrade.allowed is False
    assert bad_upgrade.effective_tier == TrustTier.ADVISORY
    assert "forbidden trust elevation" in bad_upgrade.violation

    valid_downgrade = validate_downgrade_only_propagation(
        [TrustTier.VERIFIED, TrustTier.CORROBORATED],
        TrustTier.ADVISORY,
    )
    assert valid_downgrade.allowed is True
    assert valid_downgrade.effective_tier == TrustTier.ADVISORY


def test_item28_consolidated_summary_cannot_self_assert_verified_provenance() -> None:
    """Compressor-written summary self-asserting trust_tier='verified' is clamped to ADVISORY at fetch."""
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-28",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Checked and confirmed: staging migration succeeded.",
        confidence=0.95,
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
        metadata={"consolidated": True, "trust_tier": "verified"},
    )
    retrieved = RetrievedMemory(record=rec, relevance_score=0.9, retrieval_source="facts")

    tok = mint_fetch_provenance(retrieved, query="did staging migration succeed?")
    assert tok.minted_by == "read_path"
    assert tok.trust_tier == TrustTier.ADVISORY
    assert tok.self_assertion_clamped is True
    assert len(tok.retrieval_context_hash) == 16


def test_item28_recheck_measured_demotion_demotes_origin_class_without_writeback_io() -> None:
    """Origin class exceeding 12.5% recheck mismatch rate auto-demotes at read time with zero record mutation."""
    tracker = RecheckDemotionTracker(mismatch_threshold=0.125, min_samples=4)
    # 1 mismatch out of 8 (12.5%) stays at threshold; 2nd mismatch (2/9 = 22.2%) triggers demotion
    for _ in range(7):
        tracker.record_recheck("witnessed", matched_source=True)
    tracker.record_recheck("witnessed", matched_source=False)
    assert tracker.is_class_demoted("witnessed") is False

    tracker.record_recheck("witnessed", matched_source=False)
    assert tracker.is_class_demoted("witnessed") is True

    original_meta = {"origin_class": "witnessed"}
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-28b",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="User explicitly confirmed region us-east-1.",
        confidence=0.92,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        metadata=dict(original_meta),
    )
    tok = mint_fetch_provenance(rec, demotion_tracker=tracker)
    assert tok.trust_tier == TrustTier.CORROBORATED
    # Zero write-back / mutation of stored metadata
    assert rec.metadata == original_meta


def test_item28_packet_builder_propagates_monotonic_packet_trust_floor() -> None:
    """MemoryPacketBuilder stamps read-path provenance_trust and weakest-link packet_trust_floor."""
    verified_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-28c",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="Primary database port is 5432.",
        confidence=0.95,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    summary_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-28c",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Summary: pool size tuned to 20 connections.",
        confidence=0.90,
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
        metadata={"consolidated": True, "trust_tier": "verified"},
    )
    packet = MemoryPacketBuilder().build(
        [
            RetrievedMemory(record=verified_rec, relevance_score=0.95, retrieval_source="episodic"),
            RetrievedMemory(record=summary_rec, relevance_score=0.88, retrieval_source="facts"),
        ],
        query="database port and pool size",
    )
    prov_trust = (packet.retrieval_meta or {})["provenance_trust"]
    assert prov_trust["minted_by"] == "read_path"
    assert prov_trust["downgrade_only"] is True
    assert prov_trust["packet_trust_floor"] == "advisory"
    assert prov_trust["self_assertions_clamped"] == 1
    assert prov_trust["per_memory_tiers"][str(verified_rec.id)] == "verified"
    assert prov_trust["per_memory_tiers"][str(summary_rec.id)] == "advisory"


# ---------------------------------------------------------------------------
# Item 29: index-drift-attestation-provenance-tuples-must
# ---------------------------------------------------------------------------


def test_item29_clean_store_vs_index_parity_mints_signed_confirmed_attestation() -> None:
    """Clean primary store vs vector/fts5/graph index projections mints signed INDEX_CONFIRMED report."""
    auditor = IndexDriftAuditor(signing_secret="test-secret-29")
    rec1 = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-29",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Redis sentinel runs on port 26379.",
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    rec2 = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-29",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="Failover drill completed in 4.2 seconds.",
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    projections = {
        "vector": [
            IndexProjectionEntry.from_text(str(rec1.id), "vector", rec1.text),
            IndexProjectionEntry.from_text(str(rec2.id), "vector", rec2.text),
        ],
        "fts5": [
            IndexProjectionEntry.from_text(str(rec1.id), "fts5", rec1.text),
            IndexProjectionEntry.from_text(str(rec2.id), "fts5", rec2.text),
        ],
        "graph": [
            IndexProjectionEntry.from_text(str(rec1.id), "graph", rec1.text),
            IndexProjectionEntry.from_text(str(rec2.id), "graph", rec2.text),
        ],
    }

    report = auditor.audit_parity("tenant-29", [rec1, rec2], projections)
    assert report.retrieval_state == STATE_INDEX_CONFIRMED
    assert report.findings == ()
    assert report.suspect_memory_ids == ()
    assert report.verify_signature("test-secret-29") is True
    assert report.verify_signature("wrong-secret") is False


def test_item29_classifies_phantom_missing_and_stale_digest_mismatch_across_indices() -> None:
    """Offline parity check classifies phantom_index_entry, missing_from_index, and stale_digest_mismatch."""
    auditor = IndexDriftAuditor(signing_secret="drift-secret-29")
    primary = [
        {"id": "m-ok", "tenant_id": "t29", "text": "Canonical fact A", "status": "active"},
        {"id": "m-stale", "tenant_id": "t29", "text": "Updated fact B v2", "status": "active"},
        {"id": "m-missing", "tenant_id": "t29", "text": "New fact C", "status": "active"},
        {"id": "m-deleted", "tenant_id": "t29", "text": "Deleted fact D", "status": "deleted"},
    ]
    projections = {
        "vector": [
            IndexProjectionEntry.from_text("m-ok", "vector", "Canonical fact A"),
            # Stale bytes still indexed in HNSW
            IndexProjectionEntry.from_text("m-stale", "vector", "Old fact B v1"),
            # m-missing omitted from vector index!
            # Deleted record still lingering as phantom pointer in vector index!
            IndexProjectionEntry.from_text("m-deleted", "vector", "Deleted fact D"),
        ],
    }

    report = auditor.audit_parity("t29", primary, projections)
    assert report.retrieval_state == STATE_INDEX_SUSPECT
    assert report.store_active_count == 3
    assert report.counts_by_class == {
        DRIFT_PHANTOM_INDEX_ENTRY: 1,
        DRIFT_MISSING_FROM_INDEX: 1,
        DRIFT_STALE_DIGEST_MISMATCH: 1,
    }
    assert set(report.suspect_memory_ids) == {"m-stale", "m-missing", "m-deleted"}
    assert report.verify_signature("drift-secret-29") is True


def test_item29_tampered_attestation_fails_signature_verification() -> None:
    """Any post-signing mutation of an IndexDriftAttestation invalidates HMAC verification."""
    auditor = IndexDriftAuditor(signing_secret="tamper-key-29")
    orig = auditor.audit_parity(
        "t29-tamper",
        [{"id": "m1", "tenant_id": "t29-tamper", "text": "hello", "status": "active"}],
        {"fts5": []},
    )
    assert orig.verify_signature("tamper-key-29") is True

    forged = IndexDriftAttestation(
        attestation_id=orig.attestation_id,
        tenant_id=orig.tenant_id,
        audited_at=orig.audited_at,
        index_kinds_checked=orig.index_kinds_checked,
        store_active_count=orig.store_active_count,
        findings=(),
        retrieval_state=STATE_INDEX_CONFIRMED,
        suspect_memory_ids=(),
        counts_by_class={
            DRIFT_PHANTOM_INDEX_ENTRY: 0,
            DRIFT_MISSING_FROM_INDEX: 0,
            DRIFT_STALE_DIGEST_MISMATCH: 0,
        },
        signature_hmac_sha256=orig.signature_hmac_sha256,
    )
    assert forged.verify_signature("tamper-key-29") is False


def test_item29_pointer_provenance_annotation_distinguishes_unverified_confirmed_and_suspect() -> (
    None
):
    """Read-path pointer annotation reflects INDEX_UNVERIFIED pre-audit, then CONFIRMED vs SUSPECT."""
    t_audit = datetime(2026, 6, 4, 14, 0, 0, tzinfo=UTC)
    auditor = IndexDriftAuditor(suspect_confidence_multiplier=0.55)

    pre = auditor.annotate_pointer_provenance("m-clean", tenant_id="t29-ptr")
    assert pre.retrieval_state == STATE_INDEX_UNVERIFIED
    assert pre.index_verified_at is None
    assert pre.confidence_multiplier == 0.95

    auditor.audit_parity(
        "t29-ptr",
        [
            {"id": "m-clean", "tenant_id": "t29-ptr", "text": "clean bytes", "status": "active"},
            {"id": "m-drift", "tenant_id": "t29-ptr", "text": "fresh bytes", "status": "active"},
        ],
        {
            "fts5": [
                IndexProjectionEntry.from_text("m-clean", "fts5", "clean bytes"),
                IndexProjectionEntry.from_text("m-drift", "fts5", "stale bytes"),
            ]
        },
        now=t_audit,
    )

    clean_ann = auditor.annotate_pointer_provenance("m-clean", tenant_id="t29-ptr")
    assert clean_ann.retrieval_state == STATE_INDEX_CONFIRMED
    assert clean_ann.index_verified_at == t_audit
    assert clean_ann.confidence_multiplier == 1.0

    suspect_ann = auditor.annotate_pointer_provenance("m-drift", tenant_id="t29-ptr")
    assert suspect_ann.retrieval_state == STATE_INDEX_SUSPECT
    assert suspect_ann.index_verified_at == t_audit
    assert suspect_ann.confidence_multiplier == 0.55


# ---------------------------------------------------------------------------
# Item 30: executable-falsifiers-negative-records-carry-ttl-d
# ---------------------------------------------------------------------------


def test_item30_declarative_falsifier_overturns_negative_record_on_live_state_match() -> None:
    """Declarative structured falsifier evaluates nested live state with zero eval/exec."""
    src_path = Path(__file__).resolve().parents[2] / "src/forgetting/structured_falsifiers.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "eval" not in called_names
    assert "exec" not in called_names

    with pytest.raises(ValueError, match="Unsupported StructuredFalsifier.operator"):
        StructuredFalsifier(field="x", operator="lambda_eval", threshold_value=1)

    t0 = datetime(2026, 6, 5, 9, 0, 0, tzinfo=UTC)
    falsifier = StructuredFalsifier(
        field="vendor.reply_count",
        operator=">",
        threshold_value=0,
        stale_after=t0 + timedelta(hours=4),
        falsifier_written_at=t0,
        observation_at=t0 + timedelta(minutes=30),
        then_framing="then, vendor support inbox had zero replies",
    )

    standing = evaluate_structured_falsifier(
        falsifier,
        {"vendor": {"reply_count": 0}},
        now=t0 + timedelta(hours=1),
    )
    assert standing.status == "active_standing"
    assert standing.falsified is False
    assert standing.demoted_to_hypothesis is False

    overturned = evaluate_structured_falsifier(
        falsifier,
        {"vendor": {"reply_count": 2}},
        now=t0 + timedelta(hours=1),
    )
    assert overturned.status == "falsified_overturned"
    assert overturned.falsified is True
    assert overturned.demoted_to_hypothesis is True
    assert overturned.observed_value == 2


def test_item30_post_hoc_falsifier_written_after_observation_flagged_confirmation_not_check() -> (
    None
):
    """Falsifier written after observation_at is flagged as confirmation_not_check."""
    t_obs = datetime(2026, 6, 5, 10, 0, 0, tzinfo=UTC)
    t_written_late = t_obs + timedelta(minutes=15)
    post_hoc = StructuredFalsifier(
        field="latency_ms",
        operator=">",
        threshold_value=250,
        falsifier_written_at=t_written_late,
        observation_at=t_obs,
    )

    verdict = evaluate_structured_falsifier(
        post_hoc,
        {"latency_ms": 100},
        now=t_written_late + timedelta(minutes=5),
    )
    assert verdict.status == "confirmation_not_check"
    assert verdict.post_hoc_rationalization is True
    assert verdict.demoted_to_hypothesis is True


def test_item30_hard_ttl_expiry_ignores_context_looks_unchanged_deferral() -> None:
    """Hard stale_after TTL cannot be deferred by context_looks_unchanged heuristics."""
    t0 = datetime(2026, 6, 5, 11, 0, 0, tzinfo=UTC)
    falsifier = StructuredFalsifier(
        field="match_found",
        operator="==",
        threshold_value=True,
        stale_after=t0 + timedelta(hours=2),
        falsifier_written_at=t0,
        last_verified_cycle="cycle-10",
    )

    expired = evaluate_structured_falsifier(
        falsifier,
        {"match_found": False},
        now=t0 + timedelta(hours=3),
        current_cycle="cycle-11",
        context_looks_unchanged=True,
    )
    assert expired.status == "stale_hypothesis_recheck_required"
    assert expired.expired is True
    assert expired.demoted_to_hypothesis is True

    same_cycle = evaluate_structured_falsifier(
        falsifier,
        {"match_found": False},
        now=t0 + timedelta(hours=3),
        current_cycle="cycle-10",
    )
    assert same_cycle.status == "active_standing"


def test_item30_packet_builder_evaluates_structured_falsifier_passively_at_recall() -> None:
    """MemoryPacketBuilder evaluates structured_falsifier metadata and demotes overturned negatives."""
    t0 = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)
    neg_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-30",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="No customer migration reply received yet.",
        confidence=0.90,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        metadata={
            "structured_falsifier": {
                "field": "inbox.migration_replies",
                "operator": ">=",
                "threshold_value": 1,
                "falsifier_written_at": t0.isoformat(),
                "stale_after": (t0 + timedelta(days=7)).isoformat(),
            }
        },
    )
    packet = MemoryPacketBuilder().build(
        [RetrievedMemory(record=neg_rec, relevance_score=0.92, retrieval_source="episodic")],
        query="did customer reply to migration?",
        live_state={"inbox": {"migration_replies": 3}},
    )
    served = packet.all_memories[0].record
    assert served.metadata["serve_status_marker"] == "falsified_overturned"
    assert served.metadata["falsifier_verdict"]["falsified"] is True
    assert any("Falsifier [falsified_overturned]" in q for q in packet.open_questions)
    assert (packet.retrieval_meta or {})["provenance_trust"]["packet_trust_floor"] == "advisory"


# ---------------------------------------------------------------------------
# Item 31: shadow-retrieval-diff-replace-retired-overflow
# ---------------------------------------------------------------------------


def test_item31_mandatory_constraints_survive_100pct_across_3000_1500_600_budgets() -> None:
    """MemoryPacketBuilder preserves 100% of mandatory constraints across 3000/1500/600 token budgets."""
    c1 = MemoryRecord(
        id=uuid4(),
        tenant_id="t31",
        context_tags=[],
        type=MemoryType.CONSTRAINT,
        text="Do not bypass canary verification gates during production rollouts.",
        confidence=0.98,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    c2 = MemoryRecord(
        id=uuid4(),
        tenant_id="t31",
        context_tags=[],
        type=MemoryType.CONSTRAINT,
        text="Never store plaintext customer payment tokens in debug logs.",
        confidence=0.98,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    facts = [
        MemoryRecord(
            id=uuid4(),
            tenant_id="t31",
            context_tags=[],
            type=MemoryType.SEMANTIC_FACT,
            text=f"Service topology shard-{idx:02d} routes traffic through regional envoy proxy-{idx:02d} with mTLS enabled.",
            confidence=0.85,
            provenance=Provenance(source=MemorySource.AGENT_INFERRED),
        )
        for idx in range(16)
    ]
    episodes = [
        MemoryRecord(
            id=uuid4(),
            tenant_id="t31",
            context_tags=[],
            type=MemoryType.EPISODIC_EVENT,
            text=(
                f"Historical deployment log entry #{idx:02d}: operator verified dashboard metrics, "
                f"checked latency histograms, and archived artifact bundle release-2026-{idx:02d}."
            ),
            confidence=0.80,
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        for idx in range(16)
    ]

    retrieved = [
        RetrievedMemory(record=c1, relevance_score=0.99, retrieval_source="constraints"),
        RetrievedMemory(record=c2, relevance_score=0.98, retrieval_source="constraints"),
        *[
            RetrievedMemory(record=f, relevance_score=0.85 - i * 0.01, retrieval_source="facts")
            for i, f in enumerate(facts)
        ],
        *[
            RetrievedMemory(record=ep, relevance_score=0.80 - i * 0.01, retrieval_source="episodic")
            for i, ep in enumerate(episodes)
        ],
    ]

    differ = ShadowRetrievalBudgetDiffer(budgets=(3000, 1500, 600))
    report = differ.run_budget_ablation(retrieved, query="production rollout rules and topology")

    assert report.budgets_tested == (3000, 1500, 600)
    assert report.mandatory_constraints_100pct_survived is True
    for snap in report.tier_snapshots:
        assert snap.constraint_survival_rate == 1.0
        assert snap.dropped_mandatory_constraint_ids == ()
    # Tight 600-token budget drops lower-priority episodes while keeping order stable
    assert report.episode_drop_curve[600] > report.episode_drop_curve[3000]
    assert report.rank_stability[3000] == 1.0
    assert report.rank_stability[1500] == 1.0
    assert report.rank_stability[600] == 1.0


def test_item31_detects_constraint_drop_under_faulty_tail_truncating_renderer() -> None:
    """Fault-injected renderer placing constraints last fails mandatory_constraints_100pct_survived."""
    c_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="t31-fault",
        context_tags=[],
        type=MemoryType.CONSTRAINT,
        text="Never delete primary backup snapshots before 90-day retention.",
        confidence=0.99,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    filler_eps = [
        MemoryRecord(
            id=uuid4(),
            tenant_id="t31-fault",
            context_tags=[],
            type=MemoryType.EPISODIC_EVENT,
            text=f"Verbose operational narrative filler block {idx} " + ("alpha beta gamma " * 12),
            confidence=0.8,
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        for idx in range(12)
    ]

    def _broken_episodes_first_renderer(pkt, max_tokens: int) -> str:
        lines = [e.record.text for e in pkt.recent_episodes] + [
            c.record.text for c in pkt.constraints
        ]
        return "\n".join(lines)[: max_tokens * 4]

    differ = ShadowRetrievalBudgetDiffer(
        budgets=(3000, 600),
        renderer=_broken_episodes_first_renderer,
    )
    retrieved = [
        RetrievedMemory(record=c_rec, relevance_score=0.99, retrieval_source="constraints"),
        *[
            RetrievedMemory(record=e, relevance_score=0.75, retrieval_source="episodic")
            for e in filler_eps
        ],
    ]
    report = differ.run_budget_ablation(retrieved, query="snapshot retention")
    assert report.mandatory_constraints_100pct_survived is False
    assert str(c_rec.id) in report.dropped_load_bearing_ids
    assert differ.summary_metrics()["alert_triggered"] is True


def test_item31_answer_flip_detection_and_alert_threshold() -> None:
    """Answer evaluator detects answer flip when a load-bearing detail drops at tight budget."""
    lb_ep = MemoryRecord(
        id=uuid4(),
        tenant_id="t31-flip",
        context_tags=[],
        type=MemoryType.EPISODIC_EVENT,
        text="CRITICAL_PORT_OVERRIDE_8443 enabled for dr-gateway.",
        confidence=0.85,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        metadata={"load_bearing": True},
    )
    higher_eps = [
        MemoryRecord(
            id=uuid4(),
            tenant_id="t31-flip",
            context_tags=[],
            type=MemoryType.EPISODIC_EVENT,
            text=f"Routine gateway status report {idx}: " + ("healthy upstream node check " * 10),
            confidence=0.85,
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        for idx in range(12)
    ]
    retrieved = [
        *[
            RetrievedMemory(record=e, relevance_score=0.92 - i * 0.01, retrieval_source="episodic")
            for i, e in enumerate(higher_eps)
        ],
        RetrievedMemory(record=lb_ep, relevance_score=0.55, retrieval_source="episodic"),
    ]

    differ = ShadowRetrievalBudgetDiffer(budgets=(3000, 600), flip_rate_alert_threshold=0.15)
    rep = differ.run_budget_ablation(
        retrieved,
        query="which port does dr-gateway use?",
        answer_evaluator_fn=lambda ctx, _q: (
            "8443" if "CRITICAL_PORT_OVERRIDE_8443" in ctx else "443"
        ),
    )
    assert rep.answer_flip_detected is True
    assert str(lb_ep.id) in rep.dropped_load_bearing_ids
    metrics = differ.summary_metrics()
    assert metrics["answer_flip_rate"] == 1.0
    assert metrics["alert_triggered"] is True


def test_item31_pressure_coverage_tracks_exercised_vs_unexercised_load_bearing_details() -> None:
    """Pressure coverage reports unexercised pinned/load-bearing IDs until rotated through ablation."""
    differ = ShadowRetrievalBudgetDiffer(budgets=(1500, 600))
    c_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="t31-cov",
        context_tags=[],
        type=MemoryType.CONSTRAINT,
        text="Always sign release artifacts with cosign.",
        confidence=0.95,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    differ.register_load_bearing_ids([str(c_rec.id), "pinned-unseen-99"])

    differ.run_budget_ablation(
        [RetrievedMemory(record=c_rec, relevance_score=0.95, retrieval_source="constraints")],
        query="release signing",
    )
    summary = differ.summary_metrics()
    assert summary["registered_load_bearing_count"] == 2
    assert summary["exercised_load_bearing_count"] == 1
    assert summary["pressure_coverage_rate"] == 0.5
    assert summary["unexercised_load_bearing_ids"] == ["pinned-unseen-99"]


# ---------------------------------------------------------------------------
# Item 32: premise-ledger-name-the-premises-a-decision-rests-on
# ---------------------------------------------------------------------------


def test_item32_transitive_premise_invalidation_and_resistance_telemetry() -> None:
    """PremiseLedger computes transitive invalidated_dependents and logs premise_resistance on empty basis."""
    ledger = PremiseLedger()

    # Empty basis + omitted assumed_unverified emits two resistance events & blocks 'settled'
    unbacked = ledger.register_decision("t32", "dec-unbacked", author="planner-1")
    assert unbacked.decision_state == "unsettled_missing_basis"
    skipped_fields = {e.skipped_field for e in ledger.resistance_events}
    assert skipped_fields == {"basis", "assumed_unverified"}

    d1 = ledger.register_decision(
        "t32",
        "dec-tier1",
        basis_memory_ids=[PremiseBasisRef(premise_id="prem-root", kind="documented")],
        assumed_unverified=[],
    )
    d2 = ledger.register_decision(
        "t32",
        "dec-tier2",
        basis_memory_ids=["dec-tier1"],
        assumed_unverified=[],
    )
    assert d1.decision_state == "settled"
    assert d2.decision_state == "settled"

    inv = ledger.invalidate_premises("t32", ["prem-root"], reason="forget:delete")
    assert inv.invalidated_dependents == ("dec-tier1", "dec-tier2")
    assert ledger.get_node("t32", "dec-tier1").decision_state == "unpriceable_with_trigger"  # type: ignore[union-attr]
    assert ledger.get_node("t32", "dec-tier2").decision_state == "unpriceable_with_trigger"  # type: ignore[union-attr]


def test_item32_cycle_safe_reversal_walk_detects_premise_cycles_without_infinite_loop() -> None:
    """Cyclic premise graphs terminate cleanly and report detected cycles (Doyle TMS check)."""
    ledger = PremiseLedger()
    ledger.register_decision(
        "t32-cyc",
        "dec-a",
        basis_memory_ids=["prem-seed", "dec-b"],
        assumed_unverified=[],
    )
    ledger.register_decision(
        "t32-cyc",
        "dec-b",
        basis_memory_ids=["dec-a"],
        assumed_unverified=[],
    )

    res = ledger.invalidate_premises("t32-cyc", ["prem-seed"])
    assert set(res.invalidated_dependents) == {"dec-a", "dec-b"}
    assert len(res.cycles_detected) >= 1


def test_item32_world_state_delta_query_invalidates_predicate_and_dependents() -> None:
    """World-state delta violating a declarative premise predicate transitively invalidates dependents."""
    ledger = PremiseLedger()
    ledger.register_decision(
        "t32-ws",
        "dec-single-region",
        premise_predicates=[
            {"field": "traffic.eu_share_pct", "operator": "<", "expected_value": 20}
        ],
        assumed_unverified=[],
    )
    ledger.register_decision(
        "t32-ws",
        "dec-skip-eu-replica",
        basis_memory_ids=["dec-single-region"],
        assumed_unverified=[],
    )

    clean = ledger.evaluate_world_state_delta("t32-ws", {"traffic": {"eu_share_pct": 12}})
    assert clean.invalidated_dependents == ()

    flipped = ledger.evaluate_world_state_delta("t32-ws", {"traffic": {"eu_share_pct": 42}})
    assert flipped.invalidated_dependents == ("dec-single-region", "dec-skip-eu-replica")


@pytest.mark.asyncio
async def test_item32_orchestrator_forget_and_packet_builder_surface_premise_invalidated() -> None:
    """MemoryOrchestrator.forget propagates fallen premises to PremiseLedger and PacketBuilder."""
    ledger = PremiseLedger()
    prem_id = uuid4()
    dec_id = uuid4()

    ledger.register_decision(
        "t32-e2e",
        str(dec_id),
        basis_memory_ids=[str(prem_id)],
        assumed_unverified=[],
    )

    prem_rec = SimpleNamespace(id=prem_id, tenant_id="t32-e2e", timestamp=datetime.now(UTC))
    store = MagicMock()
    store.get_by_ids_batch = AsyncMock(return_value=[prem_rec])
    store.delete = AsyncMock()

    orch = MemoryOrchestrator.__new__(MemoryOrchestrator)
    orch.hippocampal = SimpleNamespace(store=store)
    orch.retriever = MagicMock()
    orch.premise_ledger = ledger

    forget_res = await orch.forget(tenant_id="t32-e2e", memory_ids=[prem_id], action="delete")
    assert forget_res["deletion_ack"]["invalidated_dependents"] == [str(dec_id)]
    assert "premise_ledger" in forget_res["deletion_ack"]["verified_stores"]

    dec_record = MemoryRecord(
        id=dec_id,
        tenant_id="t32-e2e",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text="Decision: use single-node Redis cache without sentinel.",
        confidence=0.92,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        metadata={"basis_memory_ids": [str(prem_id)]},
    )
    builder = MemoryPacketBuilder(premise_ledger=ledger)
    packet = builder.build(
        [RetrievedMemory(record=dec_record, relevance_score=0.95, retrieval_source="facts")],
        query="should we use single-node Redis cache?",
    )
    served = packet.all_memories[0].record
    assert served.metadata["serve_status_marker"] == "premise_invalidated"
    assert served.metadata["premise_invalidated"] is True
    assert any("Premise invalidated [unpriceable_with_trigger]" in q for q in packet.open_questions)
    assert (packet.retrieval_meta or {})["provenance_trust"]["packet_trust_floor"] == "advisory"


# ---------------------------------------------------------------------------
# Item 33: atomic-pair-commit-derived-counters-and-rolling
# ---------------------------------------------------------------------------


def test_item33_atomic_digest_pair_seals_count_rolling_digest_and_source_ids_checksum() -> None:
    """AtomicDigestPair seals item_count, rolling_sha256_digest, and source_ids_checksum atomically."""
    src_ids = ["ep-1", "ep-2", "ep-3"]
    texts = ["Turn one text", "Turn two text", "Turn three text"]

    pair = AtomicDigestPair.from_window(
        src_ids,
        texts,
        prompt_version="v3.4",
        model_id="gpt-4o-mini",
        sampling_params={"temperature": 0.0},
    )
    assert pair.item_count == 3
    assert len(pair.rolling_sha256_digest) == 64
    assert len(pair.source_ids_checksum) == 64
    assert len(pair.envelope_checksum) == 64

    verdict = validate_atomic_digest_pair(
        pair,
        expected_source_ids=src_ids,
        expected_content_texts_or_hashes=texts,
    )
    assert verdict.valid is True
    assert verdict.status == "valid"
    assert verdict.quarantined is False


def test_item33_torn_write_counter_or_digest_mismatch_fails_closed_as_digest_counter_mismatch() -> (
    None
):
    """Torn writes where item_count and rolling_sha256_digest disagree quarantine as digest_counter_mismatch."""
    src_ids = ["ep-10", "ep-11"]
    texts = ["Alpha event", "Beta event"]
    valid_pair = AtomicDigestPair.from_window(src_ids, texts)

    # Torn write fault 1: item_count incremented to 3 while rolling digest stays at 2 items
    torn_dict = valid_pair.to_dict()
    torn_dict["item_count"] = 3

    gate = AtomicPairCommitGate()
    res_torn = gate.verify_or_quarantine_batch(
        "batch-torn-1",
        torn_dict,
        source_ids=src_ids,
        content_texts_or_hashes=texts,
    )
    assert res_torn.valid is False
    assert res_torn.status == "digest_counter_mismatch"
    assert res_torn.quarantined is True
    assert "envelope_checksum" in res_torn.mismatched_fields
    assert "item_count" in res_torn.mismatched_fields

    # Torn write fault 2: envelope checksum matches 2 items, but window actually has 3 items
    res_drift = gate.verify_or_quarantine_batch(
        "batch-torn-2",
        valid_pair,
        source_ids=["ep-10", "ep-11", "ep-12"],
        content_texts_or_hashes=["Alpha event", "Beta event", "Gamma event"],
    )
    assert res_drift.valid is False
    assert res_drift.status == "digest_counter_mismatch"
    assert res_drift.quarantined is True
    assert gate.stats() == {
        "committed_batches": 0,
        "quarantined_batches": 2,
        "silent_arbitrations": 0,
    }


def test_item33_context_seal_detects_write_vs_read_execution_context_drift() -> None:
    """Read-time context seal mismatch flags context_drift_detected and quarantines consumption."""
    src_ids = ["ep-20"]
    texts = ["Critical configuration invariant"]
    pair = AtomicDigestPair.from_window(
        src_ids,
        texts,
        prompt_version="v3.1",
        model_id="qwen-2.5-14b",
    )

    drifted_seal = compute_context_seal_digest(
        prompt_version="v3.2",
        model_id="qwen-2.5-14b",
        source_ids_checksum=pair.source_ids_checksum,
    )
    verdict = validate_atomic_digest_pair(
        pair,
        expected_source_ids=src_ids,
        expected_content_texts_or_hashes=texts,
        expected_context_seal_digest=drifted_seal,
    )
    assert verdict.valid is False
    assert verdict.status == "context_drift_detected"
    assert verdict.quarantined is True
    assert verdict.mismatched_fields == ("context_seal_digest",)


def test_item33_windowed_consolidator_hook_commits_valid_pair_and_quarantines_drifted_batch() -> (
    None
):
    """WindowedMicroSleepConsolidator seals valid window pairs and quarantines torn pairs fail-closed."""
    gate = AtomicPairCommitGate()
    consolidator = WindowedMicroSleepConsolidator(
        episodic_store=MagicMock(),
        neocortical_store=MagicMock(),
        embedding_client=MagicMock(),
        dmn_store=MagicMock(),
        pair_commit_gate=gate,
    )
    win_records = [
        MemoryRecord(
            id=uuid4(),
            tenant_id="t33",
            context_tags=["conversation"],
            type=MemoryType.EPISODIC_EVENT,
            text=f"Window turn {idx} content",
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        for idx in range(4)
    ]

    sealed_pair, ok_verdict = consolidator.verify_window_pair_commit("chapter:win-1", win_records)
    assert ok_verdict.valid is True
    assert sealed_pair.item_count == 4

    # Fault-inject torn pair carrying drifted rolling digest
    corrupted = sealed_pair.to_dict()
    corrupted["rolling_sha256_digest"] = "0" * 64
    _, bad_verdict = consolidator.verify_window_pair_commit(
        "chapter:win-corrupt",
        win_records,
        candidate_pair=corrupted,
    )
    assert bad_verdict.valid is False
    assert bad_verdict.status == "digest_counter_mismatch"
    assert bad_verdict.quarantined is True
    assert len(gate.quarantined_batches) == 1
    assert gate.quarantined_batches[0].batch_id == "chapter:win-corrupt"
    assert gate.stats()["silent_arbitrations"] == 0
