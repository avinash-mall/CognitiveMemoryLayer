"""Unit tests for CML v3.4+ Wave 4 Frontier implementations (Items 34..44)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryRecord, Provenance
from src.forgetting import (
    PrunePolicyFalsificationLedger,
    build_embedding_sketch,
    build_token_shingle_sketch,
)
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor

# ---------------------------------------------------------------------------
# Item 34: prune-policy-falsification-ledger-access-frequency
# ---------------------------------------------------------------------------


def test_item34_near_hit_logging_breaks_self_confirming_frequency_ratchet() -> None:
    """Queries matching pruned tombstones log near-hits and compute false_prune_rate."""
    t0 = datetime(2026, 7, 1, 9, 0, 0, tzinfo=UTC)
    ledger = PrunePolicyFalsificationLedger(near_hit_threshold=0.45, promotion_min_hits=2)

    # Prune 3 low-frequency items (1 rare annual compliance key, 2 truly obsolete logs)
    ledger.record_pruned(
        "tenant-a",
        "mem-annual-tax",
        "Annual SOX fiscal audit signing hardware token vault rotation procedure",
        action="archive",
        prune_reason="low_access_frequency",
        prune_score_snapshot=0.14,
        embedding=[1.0, 0.0, 0.0, 0.0],
        pruned_at=t0,
    )
    ledger.record_pruned(
        "tenant-a",
        "mem-ephemeral-1",
        "Temporary lunch order poll slack thread friday pizza",
        action="delete",
        prune_reason="low_access_frequency",
        prune_score_snapshot=0.08,
        embedding=[0.0, 1.0, 0.0, 0.0],
        pruned_at=t0,
    )
    ledger.record_pruned(
        "tenant-a",
        "mem-ephemeral-2",
        "Transient debug stdout ping healthcheck ok",
        action="archive",
        prune_reason="low_access_frequency",
        prune_score_snapshot=0.11,
        embedding=[0.0, 0.0, 1.0, 0.0],
        pruned_at=t0,
    )

    # Annual audit arrives 20 days later and queries for the pruned SOX procedure
    hits = ledger.probe_query(
        "tenant-a",
        "SOX fiscal audit hardware token vault rotation procedure",
        query_embedding=[0.96, 0.05, 0.0, 0.0],
        now=t0 + timedelta(days=20),
    )
    assert len(hits) == 1
    assert hits[0].memory_id == "mem-annual-tax"
    assert hits[0].match_channel == "hybrid"
    assert hits[0].similarity >= 0.45

    report = ledger.compute_report("tenant-a", now=t0 + timedelta(days=20))
    assert report.total_pruned_tracked == 3
    assert report.falsified_tombstone_count == 1
    assert report.near_hit_event_count == 1
    assert report.false_prune_rate == pytest.approx(1 / 3, rel=1e-4)
    assert report.action_false_prune_rates["archive"] == pytest.approx(0.5)
    assert report.action_false_prune_rates["delete"] == pytest.approx(0.0)


def test_item34_promotion_gate_and_rehydration_demand_evidence_bonus() -> None:
    """Cold-tier items promote only after rolling-window near-hits exceed promotion_min_hits."""
    t0 = datetime(2026, 7, 1, 9, 0, 0, tzinfo=UTC)
    ledger = PrunePolicyFalsificationLedger(
        near_hit_threshold=0.40,
        promotion_min_hits=2,
        promotion_window_seconds=3600.0,
        demand_bonus_per_hit=0.18,
        max_demand_bonus=0.40,
    )
    ledger.record_pruned(
        "tenant-a",
        "mem-cold-1",
        "Disaster recovery BGP failover runbook for primary transit provider",
        action="archive",
        prune_score_snapshot=0.19,
        pruned_at=t0,
    )

    # Single hit is logged but below promotion_min_hits=2
    hits1 = ledger.probe_query(
        "tenant-a",
        "BGP failover runbook primary transit provider",
        now=t0 + timedelta(minutes=10),
    )
    assert len(hits1) == 1
    verdicts1 = ledger.evaluate_promotion_gate("tenant-a", now=t0 + timedelta(minutes=10))
    assert verdicts1[0].eligible_for_rehydration is False
    assert verdicts1[0].demand_evidence_bonus == 0.0

    # Second hit inside window crosses gate; third hit caps bonus at max_demand_bonus=0.40
    ledger.probe_query(
        "tenant-a",
        "Disaster recovery BGP failover runbook",
        now=t0 + timedelta(minutes=25),
    )
    ledger.probe_query(
        "tenant-a",
        "primary transit provider BGP failover runbook",
        now=t0 + timedelta(minutes=30),
    )
    verdicts2 = ledger.evaluate_promotion_gate("tenant-a", now=t0 + timedelta(minutes=31))
    assert verdicts2[0].eligible_for_rehydration is True
    assert verdicts2[0].near_hit_count == 3
    assert verdicts2[0].demand_evidence_bonus == pytest.approx(0.40)

    bonus = ledger.mark_rehydrated("tenant-a", "mem-cold-1", now=t0 + timedelta(minutes=32))
    assert bonus == pytest.approx(0.40)

    # Once rehydrated, subsequent queries do not emit duplicate tombstone miss hits,
    # while historical false-prune accounting remains intact.
    assert (
        ledger.probe_query(
            "tenant-a",
            "Disaster recovery BGP failover runbook",
            now=t0 + timedelta(minutes=35),
        )
        == []
    )
    report = ledger.compute_report("tenant-a", now=t0 + timedelta(minutes=35))
    assert report.false_prune_rate == 1.0


def test_item34_edge_cases_isolation_lru_bounds_and_sketch_compression() -> None:
    """Tenant/namespace isolation, bounded LRU eviction, and high-dim sketch pooling."""
    with pytest.raises(ValueError, match="near_hit_threshold"):
        PrunePolicyFalsificationLedger(near_hit_threshold=0.0)
    with pytest.raises(ValueError, match="promotion_min_hits"):
        PrunePolicyFalsificationLedger(promotion_min_hits=0)

    # High-dimensional embedding pools deterministically down to max_dims
    pooled = build_embedding_sketch([float(i % 7 + 1) for i in range(256)], max_dims=16)
    assert pooled is not None
    assert len(pooled) == 16
    assert build_embedding_sketch([0.0, 0.0, 0.0, 0.0], max_dims=8) is None
    assert build_token_shingle_sketch("") == frozenset()

    ledger = PrunePolicyFalsificationLedger(
        near_hit_threshold=0.35,
        max_tombstones=2,
        promotion_min_hits=2,
        promotion_window_seconds=60.0,
    )
    t0 = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
    ledger.record_pruned("tenant-a", "m1", "alpha beta gamma delta", namespace="ns1", pruned_at=t0)
    ledger.record_pruned("tenant-a", "m2", "epsilon zeta eta theta", namespace="ns1", pruned_at=t0)
    ledger.record_pruned("tenant-a", "m3", "iota kappa lambda mu", namespace="ns2", pruned_at=t0)

    # LRU bound max_tombstones=2 evicted m1
    assert ledger.tombstone_count == 2
    assert ledger.get_tombstone("tenant-a", "m1") is None

    # Tenant & namespace filters isolate probes
    assert ledger.probe_query("tenant-b", "iota kappa lambda mu", now=t0) == []
    assert ledger.probe_query("tenant-a", "iota kappa lambda mu", namespace="ns1", now=t0) == []
    hits = ledger.probe_query("tenant-a", "iota kappa lambda mu", namespace="ns2", now=t0)
    assert len(hits) == 1 and hits[0].memory_id == "m3"


@pytest.mark.asyncio
async def test_item34_forgetting_executor_integration_records_pruned_tombstones() -> None:
    """ForgettingExecutor automatically records archive/compress/delete sketches (not dry-run/decay)."""
    mem_archive_id = uuid4()
    mem_decay_id = uuid4()
    rec_archive = MemoryRecord(
        id=mem_archive_id,
        tenant_id="tenant-exec",
        namespace="ops",
        type=MemoryType.EPISODIC_EVENT,
        text="Quarterly cold-storage encryption master key recovery ceremony steps",
        embedding=[0.5, 0.5, 0.5, 0.5],
        confidence=0.7,
        importance=0.4,
        status=MemoryStatus.ACTIVE,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    rec_decay = MemoryRecord(
        id=mem_decay_id,
        tenant_id="tenant-exec",
        namespace="ops",
        type=MemoryType.EPISODIC_EVENT,
        text="Minor transient latency observation on staging worker",
        confidence=0.6,
        importance=0.3,
        status=MemoryStatus.ACTIVE,
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )

    records = {mem_archive_id: rec_archive, mem_decay_id: rec_decay}
    store = AsyncMock()
    store.get_by_id = AsyncMock(side_effect=lambda mid: records.get(mid))
    store.update = AsyncMock(side_effect=lambda mid, patch, **kw: records.get(mid))
    store.count_references_to = AsyncMock(return_value=0)
    store.delete = AsyncMock(return_value=True)

    ledger = PrunePolicyFalsificationLedger(near_hit_threshold=0.40)
    executor = ForgettingExecutor(store=store, falsification_ledger=ledger)

    ops = [
        ForgettingOperation(
            action=ForgettingAction.ARCHIVE,
            memory_id=mem_archive_id,
            relevance_score=0.16,
            reason="Score 0.16 below threshold",
        ),
        ForgettingOperation(
            action=ForgettingAction.DECAY,
            memory_id=mem_decay_id,
            new_confidence=0.45,
            relevance_score=0.42,
            reason="Decay pass",
        ),
    ]

    # Dry-run must not pollute the falsification ledger
    await executor.execute(ops, dry_run=True)
    assert ledger.tombstone_count == 0

    # Live execution records ARCHIVE in falsification ledger, ignores non-pruning DECAY
    res = await executor.execute(ops, dry_run=False)
    assert res.archived == 1
    assert res.decayed == 1
    assert ledger.tombstone_count == 1

    hits = ledger.probe_query(
        "tenant-exec",
        "cold-storage encryption master key recovery ceremony",
        namespace="ops",
    )
    assert len(hits) == 1
    assert hits[0].memory_id == str(mem_archive_id)
    assert hits[0].prune_score_snapshot == pytest.approx(0.16)
