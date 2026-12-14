"""Unit tests for CML v3.4+ Wave 4 Frontier implementations (Items 34..44)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.consolidation import (
    CorrectionEventSubstrate,
    CorrectionEventType,
)
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryRecord, Provenance
from src.forgetting import (
    PrunePolicyFalsificationLedger,
    build_embedding_sketch,
    build_token_shingle_sketch,
)
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor
from src.memory.neocortical.schemas import FactCategory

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


# ---------------------------------------------------------------------------
# Item 35: correction-event-substrate-persist-episodic
# ---------------------------------------------------------------------------


def test_item35_byte_identical_semantic_profile_rebuild_after_cache_wipe() -> None:
    """Folding disposable SemanticFact preference profiles survives cache wipe byte-identically."""
    t0 = datetime(2026, 7, 2, 10, 0, 0, tzinfo=UTC)
    substrate = CorrectionEventSubstrate(half_life_seconds=86400.0 * 7)

    substrate.append_event(
        "tenant-pref",
        "verbosity",
        "concise_bullets",
        event_type=CorrectionEventType.INTERRUPT.value,
        scope="code_review",
        observed_context_fingerprint="ctx:pr-diff-review",
        token_position=140,
        timestamp=t0,
    )
    substrate.append_event(
        "tenant-pref",
        "verbosity",
        "concise_bullets",
        event_type=CorrectionEventType.SKIPPED_SCAN.value,
        scope="code_review",
        observed_context_fingerprint="ctx:pr-diff-review-2",
        token_position=95,
        timestamp=t0 + timedelta(hours=4),
    )
    substrate.append_event(
        "tenant-pref",
        "verbosity",
        "full_trace_with_logs",
        event_type=CorrectionEventType.REREAD.value,
        scope="incident_response",
        observed_context_fingerprint="ctx:sev1-postmortem",
        token_position=420,
        timestamp=t0 + timedelta(hours=6),
    )

    assert substrate.verify_chain_integrity() is True
    before_wipe = substrate.fold_profile("tenant-pref")
    scoped_before = substrate.fold_profile("tenant-pref", scope="code_review")
    assert substrate.cached_profile_count == 2
    assert len(before_wipe.facts) == 2
    assert len(scoped_before.facts) == 1
    assert scoped_before.facts[0].category == FactCategory.PREFERENCE
    assert scoped_before.facts[0].value == "concise_bullets"

    # Wipe the disposable semantic cache completely and rebuild from scratch
    evicted = substrate.wipe_disposable_cache()
    assert evicted == 2
    assert substrate.cached_profile_count == 0

    after_wipe = substrate.fold_profile("tenant-pref")
    scoped_after = substrate.fold_profile("tenant-pref", scope="code_review")

    assert after_wipe.profile_bytes == before_wipe.profile_bytes
    assert after_wipe.profile_digest == before_wipe.profile_digest
    assert scoped_after.profile_bytes == scoped_before.profile_bytes
    assert after_wipe.facts == before_wipe.facts


def test_item35_revisions_recency_shift_and_retraction_boundaries() -> None:
    """Preference shifts and retractions increment revisions without mutating episodic history."""
    t0 = datetime(2026, 7, 1, 8, 0, 0, tzinfo=UTC)
    substrate = CorrectionEventSubstrate(half_life_seconds=86400.0 * 2)

    # Initial preference at day 0
    substrate.append_event(
        "tenant-rev",
        "interrupt_cadence",
        "ask_every_step",
        event_type=CorrectionEventType.EXPLICIT_REPAIR.value,
        scope="global",
        timestamp=t0,
    )
    v1_profile = substrate.fold_profile("tenant-rev")
    v1_fact = v1_profile.get_fact("user:preference:global:interrupt_cadence")
    assert v1_fact is not None
    assert v1_fact.value == "ask_every_step"
    assert v1_fact.version == 1
    assert v1_fact.supersedes_id is None

    # 10 days later (5 half-lives), operator switches preference to autonomous_batch
    substrate.append_event(
        "tenant-rev",
        "interrupt_cadence",
        "autonomous_batch",
        event_type=CorrectionEventType.ACCEPTED_UNCERTAINTY.value,
        scope="global",
        timestamp=t0 + timedelta(days=10),
    )
    v2_profile = substrate.fold_profile("tenant-rev")
    v2_fact = v2_profile.get_fact("user:preference:global:interrupt_cadence")
    assert v2_fact is not None
    assert v2_fact.value == "autonomous_batch"
    assert v2_fact.version == 2
    assert v2_fact.supersedes_id == v1_fact.id

    # Explicit retraction clears the derived conclusion while keeping all 3 episodes intact
    substrate.append_event(
        "tenant-rev",
        "interrupt_cadence",
        None,
        event_type=CorrectionEventType.RETRACT.value,
        scope="global",
        timestamp=t0 + timedelta(days=11),
    )
    retracted_profile = substrate.fold_profile("tenant-rev")
    assert retracted_profile.get_fact("user:preference:global:interrupt_cadence") is None
    assert len(substrate.events("tenant-rev")) == 3


def test_item35_watermark_staleness_eviction_and_historical_replay() -> None:
    """Profiles carry watermark horizons, detect staleness, and support up_to_seq replay."""
    t0 = datetime(2026, 7, 3, 12, 0, 0, tzinfo=UTC)
    substrate = CorrectionEventSubstrate(max_watermark_lag=0)

    substrate.append_event("t1", "format", "json", scope="api", timestamp=t0)
    p1 = substrate.fold_profile("t1", scope="api")
    assert p1.watermark_seq == 1
    assert p1.is_stale(substrate.tenant_watermark("t1", scope="api")) is False

    # Appending a new event advances the substrate watermark, rendering p1 stale
    substrate.append_event(
        "t1",
        "format",
        "yaml",
        scope="api",
        weight=2.0,
        timestamp=t0 + timedelta(minutes=5),
    )
    current_wm = substrate.tenant_watermark("t1", scope="api")
    assert current_wm == 2
    assert p1.is_stale(current_wm) is True
    assert p1.staleness_events_behind(current_wm) == 1

    # Folding automatically evicts stale cache entry and rebuilds at watermark=2
    p2 = substrate.fold_profile("t1", scope="api")
    assert p2.watermark_seq == 2
    assert p2.facts[0].value == "yaml"

    # Historical fold up_to_seq=1 reproduces p1 byte-for-byte without clobbering cache
    replay_p1 = substrate.fold_profile("t1", scope="api", up_to_seq=1)
    assert replay_p1.profile_bytes == p1.profile_bytes


def test_item35_episodic_memory_record_repair_ingestion_and_validation() -> None:
    """Episodic MemoryRecord with write_intent='repair' projects onto CorrectionEventSubstrate."""
    with pytest.raises(ValueError, match="half_life_seconds"):
        CorrectionEventSubstrate(half_life_seconds=0.0)

    substrate = CorrectionEventSubstrate()
    with pytest.raises(ValueError, match="non-empty"):
        substrate.append_event("", "verbosity", "short")
    with pytest.raises(ValueError, match="weight"):
        substrate.append_event("t1", "verbosity", "short", weight=0.0)

    non_repair = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-ep",
        type=MemoryType.EPISODIC_EVENT,
        text="Routine status update",
        metadata={"write_intent": "normal"},
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    assert substrate.ingest_memory_record_episode(non_repair) is None

    repair_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-ep",
        namespace="ops",
        key="summary_density",
        type=MemoryType.EPISODIC_EVENT,
        text="terse_table",
        confidence=0.9,
        metadata={
            "write_intent": "repair",
            "preference_correction": {
                "preference_key": "summary_density",
                "preferred_value": "terse_table",
                "event_type": "interrupt",
                "token_position": 64,
            },
        },
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    ev = substrate.ingest_memory_record_episode(repair_rec)
    assert ev is not None
    assert ev.scope == "ops"
    assert ev.event_type == "interrupt"
    folded = substrate.fold_profile("tenant-ep", scope="ops")
    assert len(folded.facts) == 1
    assert folded.facts[0].value == "terse_table"
