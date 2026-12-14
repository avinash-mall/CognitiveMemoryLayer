"""Unit tests for CML v3.4+ Wave 4 Frontier implementations (Items 34..44)."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.consolidation import (
    AppendOnlyRawEpisodeLog,
    CaringSubjectAnchor,
    ContinuityFabricationAuditor,
    CorrectionEventSubstrate,
    CorrectionEventType,
    ObligationClosureLedger,
    evaluate_caring_subject_fidelity,
    extract_caring_subject_anchors,
    resolve_summary_or_anchor_stub,
)
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryRecord, Provenance, Relation, RetrievedMemory
from src.forgetting import (
    CrossRuleVersionMismatchError,
    PrunePolicyFalsificationLedger,
    ReuseHorizonEstimator,
    RuleVersionLedger,
    build_embedding_sketch,
    build_token_shingle_sketch,
)
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor
from src.forgetting.scorer import RelevanceScorer, ScorerConfig
from src.intrinsic import CandidateFeatureReceipt, SelectorReceiptLedger
from src.memory.hippocampal import (
    EVIDENCE_AUTHORED,
    EVIDENCE_EXISTS,
    EVIDENCE_UNATTESTED,
    SCHEME_ED25519,
    SCHEME_HMAC_SUBKEY,
    AgentWitnessSigner,
    PreAppendPrivacyGate,
    PrivacyAction,
    WitnessTokenVerifier,
)
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.neocortical.schemas import FactCategory
from src.memory.working.models import ChunkType, SemanticChunk
from src.retrieval import (
    GraphEdge,
    MultiHopQueryProbe,
    TopologyPreservingSerializer,
    evaluate_topology_2x2_ablation,
)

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


# ---------------------------------------------------------------------------
# Item 36: continuity-fabrication-defense-append-only-raw
# ---------------------------------------------------------------------------


def test_item36_sander_audit_detects_synthetic_causal_bridges_across_raw_time_gaps() -> None:
    """Injecting smooth causal bridges across an 18h raw timestamp gap raises seam_count and rejects."""
    t0 = datetime(2026, 7, 4, 9, 0, 0, tzinfo=UTC)
    raw_log = AppendOnlyRawEpisodeLog()
    raw_log.append(
        "ep-1",
        "tenant-c",
        "Database replica lag reached 400ms during morning traffic.",
        timestamp=t0,
        session_id="sess-1",
        chapter_id="chap-a",
    )
    raw_log.append(
        "ep-2",
        "tenant-c",
        "Operator restarted auth proxy container in staging.",
        timestamp=t0 + timedelta(hours=18),
        session_id="sess-2",
        chapter_id="chap-b",
    )
    assert raw_log.verify_integrity() is True

    auditor = ContinuityFabricationAuditor(gap_threshold_seconds=3600.0)

    # Honest summary acknowledges the 18-hour discontinuity
    honest = auditor.audit_summary(
        "Replica lag hit 400ms in morning traffic. [gap: 18h unrecorded interval across session boundary] "
        "Operator later restarted auth proxy in staging.",
        raw_log,
        provenance_episode_ids=["ep-1", "ep-2"],
    )
    assert honest.raw_seam_count == 1
    assert honest.explicit_gap_marker_count >= 1
    assert honest.sanded_bridge_count == 0
    assert honest.seam_count == 1
    assert honest.is_sanded is False
    assert honest.accepted is True

    # Sanded summary fabricates smooth causal continuity across the unrecorded 18h gap
    sanded = auditor.audit_summary(
        "Replica lag hit 400ms; immediately afterward, therefore as a direct result, "
        "the operator seamlessly restarted the auth proxy.",
        raw_log,
        provenance_episode_ids=["ep-1", "ep-2"],
    )
    assert sanded.raw_seam_count == 1
    assert sanded.sanded_bridge_count >= 3
    assert sanded.seam_count > honest.seam_count
    assert sanded.is_sanded is True
    assert sanded.accepted is False
    assert sanded.auditor_disagreed_with_consolidator is True
    assert auditor.auditor_vs_consolidator_disagreement_rate == pytest.approx(0.5)


def test_item36_external_anchor_bridges_exempt_legitimate_long_running_jobs() -> None:
    """Shared external tool/job anchors across a timestamp gap prove true continuity."""
    t0 = datetime(2026, 7, 4, 10, 0, 0, tzinfo=UTC)
    raw_log = AppendOnlyRawEpisodeLog()
    raw_log.append(
        "ep-job-start",
        "tenant-c",
        "Launched nightly backup job.",
        timestamp=t0,
        session_id="sess-1",
        chapter_id="chap-1",
        external_anchors=["job:backup-20260704"],
    )
    raw_log.append(
        "ep-job-end",
        "tenant-c",
        "Backup job completed checksum verification.",
        timestamp=t0 + timedelta(hours=3),
        session_id="sess-1",
        chapter_id="chap-1",
        external_anchors=["job:backup-20260704"],
    )

    auditor = ContinuityFabricationAuditor(gap_threshold_seconds=3600.0)
    verdict = auditor.audit_summary(
        "Nightly backup launched and consequently completed checksum verification.",
        raw_log,
        provenance_episode_ids=["ep-job-start", "ep-job-end"],
    )
    assert verdict.raw_seam_count == 1
    assert verdict.raw_seams[0].bridged_by_external_anchor is True
    assert verdict.unanchored_raw_seam_count == 0
    assert verdict.is_sanded is False
    assert verdict.accepted is True


def test_item36_unresolved_provenance_pointers_and_raw_log_immutability() -> None:
    """Phantom narrative pointers raise unresolved_pointer_rate and seam_count; duplicate raw IDs fail."""
    with pytest.raises(ValueError, match="gap_threshold_seconds"):
        ContinuityFabricationAuditor(gap_threshold_seconds=0.0)

    t0 = datetime(2026, 7, 4, 12, 0, 0, tzinfo=UTC)
    raw_log = AppendOnlyRawEpisodeLog()
    raw_log.append("ep-10", "tenant-c", "Initial alert fired.", timestamp=t0)
    with pytest.raises(ValueError, match="already exists"):
        raw_log.append("ep-10", "tenant-c", "Attempted overwrite.", timestamp=t0)

    auditor = ContinuityFabricationAuditor()
    verdict = auditor.audit_summary(
        "Initial alert fired and phantom step resolved it.",
        raw_log,
        provenance_episode_ids=["ep-10", "ep-phantom-bridge"],
    )
    assert verdict.unresolved_pointer_count == 1
    assert verdict.unresolved_pointer_rate == pytest.approx(0.5)
    assert verdict.seam_count >= 1
    assert verdict.accepted is False
    assert "unresolved_raw_provenance_pointer" in verdict.reasons


def test_item36_chapter_gist_memory_record_audit_with_required_gap_markers() -> None:
    """audit_chapter_gist_record inspects conway_tier='chapter_gist' records against raw MemoryRecords."""
    t0 = datetime(2026, 7, 5, 8, 0, 0, tzinfo=UTC)
    ep_a = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-gist",
        namespace="alpha",
        source_session_id="s1",
        type=MemoryType.EPISODIC_EVENT,
        text="User configured staging cluster.",
        timestamp=t0,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    ep_b = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-gist",
        namespace="beta",
        source_session_id="s2",
        type=MemoryType.EPISODIC_EVENT,
        text="User rotated TLS certificates.",
        timestamp=t0 + timedelta(hours=6),
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    chapter_missing_marker = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-gist",
        namespace="alpha",
        type=MemoryType.SEMANTIC_FACT,
        text="[Chapter Summary] Cluster setup and TLS rotation.",
        metadata={
            "conway_tier": "chapter_gist",
            "child_episode_ids": [str(ep_a.id), str(ep_b.id)],
        },
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )

    strict_auditor = ContinuityFabricationAuditor(
        gap_threshold_seconds=3600.0,
        require_explicit_gap_markers=True,
    )
    v_missing = strict_auditor.audit_chapter_gist_record(chapter_missing_marker, [ep_a, ep_b])
    assert v_missing.raw_seam_count == 1
    assert set(v_missing.raw_seams[0].reasons) == {
        "timestamp_gap",
        "session_boundary",
        "chapter_boundary",
    }
    assert v_missing.is_sanded is True
    assert v_missing.accepted is False
    assert "unacknowledged_raw_discontinuity_gap" in v_missing.reasons


# ---------------------------------------------------------------------------
# Item 37: rule-version-ledger-every-graded-row-keeps-the-rule
# ---------------------------------------------------------------------------


def test_item37_append_only_rule_stamps_and_two_digest_regrade_causes() -> None:
    """Ledger stamps (rule_id, rule_version, scorer_config_hash) + input_digest without overwriting."""
    ledger = RuleVersionLedger()
    stamp_v1 = ledger.build_stamp("eval_judge", "v1.0", {"threshold": 0.70, "weights": [0.6, 0.4]})
    stamp_v2 = ledger.build_stamp("eval_judge", "v1.1", {"threshold": 0.80, "weights": [0.6, 0.4]})
    assert stamp_v1.scorer_config_hash != stamp_v2.scorer_config_hash

    r1 = ledger.record_grade(
        "row-1",
        rule_stamp=stamp_v1,
        score=0.75,
        verdict="keep",
        input_payload={"text": "alpha", "confidence": 0.8},
    )
    assert r1.regrade_cause == "initial_grade"

    # Same rule + same inputs -> repeat_identical
    r2 = ledger.record_grade(
        "row-1",
        rule_stamp=stamp_v1,
        score=0.75,
        verdict="keep",
        input_payload={"confidence": 0.8, "text": "alpha"},
    )
    assert r2.regrade_cause == "repeat_identical"

    # New rule + same inputs -> rule_change (old verdict preserved!)
    r3 = ledger.record_grade(
        "row-1",
        rule_stamp=stamp_v2,
        score=0.75,
        verdict="decay",
        input_payload={"text": "alpha", "confidence": 0.8},
    )
    assert r3.regrade_cause == "rule_change"

    # Same rule (v2) + new inputs -> input_change
    r4 = ledger.record_grade(
        "row-1",
        rule_stamp=stamp_v2,
        score=0.88,
        verdict="keep",
        input_payload={"text": "alpha updated", "confidence": 0.95},
    )
    assert r4.regrade_cause == "input_change"

    hist = ledger.history_for_row("row-1", rule_id="eval_judge")
    assert len(hist) == 4
    assert hist[0].verdict == "keep" and hist[0].rule_stamp == stamp_v1
    assert hist[2].verdict == "decay" and hist[2].rule_stamp == stamp_v2


def test_item37_identify_regrade_cohort_detects_unbumped_threshold_changes() -> None:
    """Changing thresholds changes scorer_config_hash even if rule_version string wasn't bumped."""
    ledger = RuleVersionLedger()
    cfg_old = ScorerConfig(keep_threshold=0.70, rule_version="v3.4")
    cfg_new = ScorerConfig(keep_threshold=0.82, rule_version="v3.4")
    stamp_old = ledger.build_stamp("relevance_scorer", cfg_old.rule_version, cfg_old)
    stamp_new = ledger.build_stamp("relevance_scorer", cfg_new.rule_version, cfg_new)
    assert stamp_old.scorer_config_hash != stamp_new.scorer_config_hash

    ledger.record_grade("mem-1", rule_stamp=stamp_old, score=0.75, verdict="keep", tenant_id="t1")
    ledger.record_grade(
        "mem-2", rule_stamp=stamp_old, score=0.30, verdict="silence", tenant_id="t1"
    )
    ledger.record_grade("mem-3", rule_stamp=stamp_new, score=0.75, verdict="decay", tenant_id="t1")

    report = ledger.identify_regrade_cohort(stamp_new, tenant_id="t1")
    assert report.stale_row_ids == ("mem-1", "mem-2")
    assert report.current_row_ids == ("mem-3",)
    assert report.needs_regrade_count == 2
    assert stamp_old in report.stale_rule_stamps_seen


def test_item37_cross_rule_comparison_guard_and_silent_overwrite_detection() -> None:
    """Undeclared cross-rule cohort comparisons fail loudly; silent external mutations are caught."""
    ledger = RuleVersionLedger()
    with pytest.raises(ValueError, match="non-empty"):
        ledger.build_stamp("", "v1", {})

    s1 = ledger.build_stamp("consolidation_grader", "v1", {"min_fidelity": 0.6})
    s2 = ledger.build_stamp("consolidation_grader", "v2", {"min_fidelity": 0.8})

    v_a = ledger.record_grade("ep-42", rule_stamp=s1, score=0.68, verdict="pass")
    v_b = ledger.record_grade("ep-42", rule_stamp=s2, score=0.68, verdict="fail")

    with pytest.raises(CrossRuleVersionMismatchError, match="Refusing undeclared"):
        ledger.compare_cohorts([v_a], [v_b], allow_rule_delta=False)

    summary = ledger.compare_cohorts([v_a], [v_b], allow_rule_delta=True)
    assert summary.mixed_rule_versions_flagged is True
    assert summary.verdict_flip_ids == ("ep-42",)
    assert len(summary.distinct_rule_stamps) == 2

    # External table row claiming v1 stamp but mutated verdict "fail" -> caught as silent overwrite!
    anomalies = ledger.detect_silent_in_place_regrades(
        [
            {
                "row_id": "ep-42",
                "rule_version": "v1",
                "scorer_config_hash": s1.scorer_config_hash,
                "score": 0.68,
                "verdict": "fail",
            }
        ],
        rule_id="consolidation_grader",
    )
    assert anomalies == ("ep-42",)


def test_item37_relevance_scorer_integration_stamps_scores_and_logs_ledger() -> None:
    """RelevanceScorer stamps RelevanceScore and logs graded rows when rule_ledger is attached."""
    ledger = RuleVersionLedger()
    cfg_v1 = ScorerConfig(keep_threshold=0.70, rule_version="v3.4.1")
    scorer_v1 = RelevanceScorer(config=cfg_v1, rule_ledger=ledger)

    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-score",
        type=MemoryType.EPISODIC_EVENT,
        text="Service latency stabilized at 18ms after pool tuning.",
        confidence=0.80,
        importance=0.55,
        access_count=2,
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )
    s1 = scorer_v1.score(rec)
    assert s1.rule_id == "relevance_scorer"
    assert s1.rule_version == "v3.4.1"
    assert s1.scorer_config_hash == scorer_v1.rule_stamp.scorer_config_hash
    assert len(ledger) == 1

    # Tightening keep_threshold under v3.4.2 flags rec in identify_regrade_cohort until re-scored
    cfg_v2 = ScorerConfig(keep_threshold=0.92, rule_version="v3.4.2")
    scorer_v2 = RelevanceScorer(config=cfg_v2, rule_ledger=ledger)
    stale_before = ledger.identify_regrade_cohort(scorer_v2.rule_stamp, tenant_id="tenant-score")
    assert stale_before.stale_row_ids == (str(rec.id),)

    scorer_v2.score(rec)
    stale_after = ledger.identify_regrade_cohort(scorer_v2.rule_stamp, tenant_id="tenant-score")
    assert stale_after.stale_row_ids == ()
    assert len(ledger.history_for_row(str(rec.id), rule_id="relevance_scorer")) == 2


# ---------------------------------------------------------------------------
# Item 38: compression-fidelity-checks-must-preserve-the-caring
# ---------------------------------------------------------------------------


def test_item38_multi_anchor_caring_subject_and_beneficiary_loss_detection() -> None:
    """Fact-preserving compaction that strips caring_subject/beneficiary flags identity drift."""
    sources = [
        "Dr. Maya Lin committed to zero plaintext telemetry retention to protect pediatric-patients."
    ]
    meta = [
        {
            "actor": "Dr. Maya Lin",
            "caring_subject": "Dr. Maya Lin",
            "beneficiary": "pediatric-patients",
            "deontic_stake": "zero plaintext telemetry retention",
            "anchor_class": "salience",
            "salience_weight": 0.95,
        }
    ]

    # Anonymous fact-only summary drops both Dr. Maya Lin and pediatric-patients
    anon_verdict = evaluate_caring_subject_fidelity(
        sources,
        "Telemetry retention is configured for zero plaintext storage.",
        source_ids=["ep-care-1"],
        source_metadata=meta,
    )
    assert anon_verdict.identity_drift_detected is True
    assert anon_verdict.identity_loss == "complete"
    assert anon_verdict.authority_multiplier == pytest.approx(0.40)
    assert set(anon_verdict.dropped_subjects) == {"Dr. Maya Lin", "pediatric-patients"}
    assert len(anon_verdict.retained_anchor_stubs) == 1
    assert "caring_subject=Dr. Maya Lin" in anon_verdict.retained_anchor_stubs[0]

    # Partial preservation: keeps Dr. Maya Lin, drops beneficiary pediatric-patients
    partial_verdict = evaluate_caring_subject_fidelity(
        sources,
        "Dr. Maya Lin configured zero plaintext telemetry storage.",
        source_ids=["ep-care-1"],
        source_metadata=meta,
    )
    assert partial_verdict.identity_drift_detected is True
    assert partial_verdict.identity_loss == "partial"
    assert partial_verdict.authority_multiplier == pytest.approx(0.65)
    assert partial_verdict.dropped_subjects == ("pediatric-patients",)

    # Full stakeholder preservation
    intact_verdict = evaluate_caring_subject_fidelity(
        sources,
        "Dr. Maya Lin committed to zero plaintext telemetry storage for pediatric-patients.",
        source_ids=["ep-care-1"],
        source_metadata=meta,
    )
    assert intact_verdict.identity_drift_detected is False
    assert intact_verdict.identity_loss == "none"
    assert intact_verdict.authority_multiplier == 1.0


def test_item38_prose_extraction_salience_floor_and_pronoun_immunity() -> None:
    """Linear prose extraction captures named caring subjects while ignoring generic pronouns."""
    prose_sources = [
        "We fixed bugs yesterday.",
        "@elviradark cares deeply about multi-anchor identity continuity on behalf of long-lived agents.",
    ]
    anchors = extract_caring_subject_anchors(prose_sources, extract_from_prose=True)
    assert len(anchors) == 1
    assert anchors[0].caring_subject == "@elviradark"
    assert anchors[0].beneficiary == "long-lived agents"

    # Low-salience anchor below min_salience_weight=0.5 is ignored
    low_sal = CaringSubjectAnchor(
        anchor_id="low-1",
        episode_id="ep-2",
        actor="Bob",
        caring_subject="Bob",
        salience_weight=0.2,
    )
    v = evaluate_caring_subject_fidelity(
        ["Bob noted minor formatting preference."],
        "Formatting preference noted.",
        explicit_anchors=[low_sal],
        min_salience_weight=0.5,
    )
    assert v.identity_drift_detected is False
    assert v.anchors_evaluated == ()


def test_item38_repair_on_retrieval_serves_anchor_stub_on_identity_drift() -> None:
    """resolve_summary_or_anchor_stub restores caring-subject anchor stubs at retrieval time."""
    drifted_meta = {
        "identity_drift": True,
        "identity_loss": "partial",
        "caring_anchor_stubs": [
            "[CaringAnchor caring_subject=Alice Chen | beneficiary=accessibility-users | class=salience]"
        ],
    }
    repaired = resolve_summary_or_anchor_stub(
        "Keyboard navigation shortcuts remain mandatory.",
        drifted_meta,
    )
    assert repaired["repaired_from_anchor_stub"] is True
    assert repaired["needs_rederivation"] is True
    assert repaired["identity_loss"] == "partial"
    assert "Alice Chen" in repaired["served_text"]
    assert "accessibility-users" in repaired["served_text"]

    clean = resolve_summary_or_anchor_stub(
        "Alice Chen ensured keyboard navigation shortcuts for accessibility-users.",
        {"identity_drift": False},
    )
    assert clean["repaired_from_anchor_stub"] is False
    assert clean["needs_rederivation"] is False


def test_item38_evaluate_compaction_fidelity_hook_preserves_caring_subject() -> None:
    """evaluate_compaction_fidelity flags CARING_SUBJECT_ERASED when metadata stakeholder is dropped."""
    src = ["Elena Rostova insisted on manual approval before key deletion."]
    anon_target = "Manual approval is required before key deletion."
    src_meta = [{"actor": "Elena Rostova", "beneficiary": "security-compliance"}]

    res = evaluate_compaction_fidelity(
        src,
        anon_target,
        source_ids=["ep-elena"],
        source_confidences=[0.90],
        source_metadata=src_meta,
    )
    assert res["advisory_only"] is True
    assert res["identity_drift"] is True
    assert res["loss_profile"]["caring_subject_dropped"] is True
    assert "CARING_SUBJECT_ERASED" in res["loss_profile"]["drift_polarities"]
    assert res["confidence_ceiling"] < 0.90
    assert any(
        span["modality"] == "caring_subject_anchor" and "Elena Rostova" in span["verbatim_text"]
        for span in res["preserved_decision_spans"]
    )

    # Disabling check_caring_subject=False skips the stakeholder penalty cleanly
    res_disabled = evaluate_compaction_fidelity(
        src,
        anon_target,
        source_ids=["ep-elena"],
        source_confidences=[0.90],
        source_metadata=src_meta,
        check_caring_subject=False,
    )
    assert res_disabled["loss_profile"]["caring_subject_dropped"] is False


# ---------------------------------------------------------------------------
# Item 39: reuse-horizon-eviction-triggers-paging-and
# ---------------------------------------------------------------------------


def test_item39_per_class_p50_p90_estimation_and_cross_session_pinning() -> None:
    """Items inside their measured class reuse horizon remain pinned across session boundaries."""
    t0 = datetime(2026, 7, 10, 12, 0, 0, tzinfo=UTC)
    est = ReuseHorizonEstimator(pin_quantile="p90", min_samples_for_estimate=2)

    # tool_schema class reused every 2..7 days across short sessions
    for days in (2.0, 3.0, 5.0, 7.0):
        est.record_inter_access_interval("tool_schema", days * 86400.0)
    # task_state reused within 5..15 minutes
    for mins in (5.0, 10.0, 15.0):
        est.record_inter_access_interval("task_state", mins * 60.0)

    schema_stats = est.estimate_horizon("tool_schema")
    assert schema_stats is not None
    assert schema_stats.p50_seconds == pytest.approx(4.0 * 86400.0)
    assert schema_stats.p90_seconds > 5.0 * 86400.0

    # Tool schema from an ended session ("sess-old"), idle 4 days -> still inside p90!
    schema_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-rh",
        source_session_id="sess-old",
        type=MemoryType.EPISODIC_EVENT,
        text="JSON schema for internal billing reconciliation RPC",
        timestamp=t0 - timedelta(days=10),
        last_accessed_at=t0 - timedelta(days=4),
        metadata={"memory_class": "tool_schema"},
        provenance=Provenance(source=MemorySource.TOOL_RESULT),
    )
    pin_schema = est.evaluate_pin(schema_rec, now=t0, current_session_id="sess-new")
    assert pin_schema.pinned_inside_horizon is True
    assert pin_schema.cross_session_protected is True
    assert pin_schema.should_pin is True

    # Ephemeral task_state idle 2 hours -> well past 15m p90 reuse horizon -> evictable
    task_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-rh",
        source_session_id="sess-new",
        type=MemoryType.TASK_STATE,
        text="Scratch loop index i=14",
        timestamp=t0 - timedelta(hours=2),
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )
    pin_task = est.evaluate_pin(task_rec, now=t0, current_session_id="sess-new")
    assert pin_task.pinned_inside_horizon is False
    assert pin_task.should_pin is False
    assert pin_task.pin_reason == "past_reuse_horizon"


def test_item39_archive_page_fault_restoration_and_working_set_pinning() -> None:
    """Archive page faults detect missed pins, widen class horizons, and working-set pin items."""
    t0 = datetime(2026, 7, 10, 12, 0, 0, tzinfo=UTC)
    est = ReuseHorizonEstimator()
    est.record_inter_access_interval("episodic_event", 3600.0)
    est.record_inter_access_interval("episodic_event", 7200.0)

    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-pf",
        type=MemoryType.EPISODIC_EVENT,
        text="Rarely accessed deploy key fingerprint",
        timestamp=t0 - timedelta(hours=20),
        last_accessed_at=t0 - timedelta(hours=10),
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )

    # Fault occurs 1800s after eviction (inside 7200s p90) -> missed pin!
    fault = est.record_page_fault(
        "tenant-pf",
        str(rec.id),
        "episodic_event",
        evicted_at=t0 - timedelta(seconds=1800),
        fault_at=t0,
        restored_verbatim=True,
    )
    assert fault.was_missed_pin is True
    assert est.missed_pin_count == 1

    # Even though rec's last_accessed is 10h ago (> p90), fault history working-set pins it
    dec = est.evaluate_pin(rec, now=t0)
    assert dec.fault_history_pinned is True
    assert dec.should_pin is True
    assert dec.pin_reason == "fault_history_working_set"


def test_item39_offline_sweep_observation_waste_decomposition_and_validation() -> None:
    """observe_sweep_records learns intervals offline and decompose_waste separates mismatch vs waste."""
    with pytest.raises(ValueError, match="pin_quantile"):
        ReuseHorizonEstimator(pin_quantile="p99")
    with pytest.raises(ValueError, match="ewma_alpha"):
        ReuseHorizonEstimator(ewma_alpha=0.0)

    t0 = datetime(2026, 7, 10, 12, 0, 0, tzinfo=UTC)
    est = ReuseHorizonEstimator()

    r1 = MemoryRecord(
        id=uuid4(),
        tenant_id="t-w",
        type=MemoryType.HYPOTHESIS,
        text="Hypothesis A",
        timestamp=t0 - timedelta(hours=6),
        metadata={
            "access_timestamps": [
                (t0 - timedelta(hours=6)).isoformat(),
                (t0 - timedelta(hours=4)).isoformat(),
                (t0 - timedelta(hours=2)).isoformat(),
            ]
        },
        last_accessed_at=t0 - timedelta(hours=1),
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )
    r2 = MemoryRecord(
        id=uuid4(),
        tenant_id="t-w",
        type=MemoryType.HYPOTHESIS,
        text="Stale abandoned hypothesis B",
        timestamp=t0 - timedelta(hours=30),
        last_accessed_at=t0 - timedelta(hours=25),
        access_count=1,
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )

    observed = est.observe_sweep_records([r1, r2])
    assert observed == 3

    report = est.decompose_waste([r1, r2], now=t0)
    assert report.total_evaluated == 2
    assert report.pinned_inside_horizon_count == 1
    assert report.true_structural_waste_count == 1
    assert report.horizon_mismatch_fraction == pytest.approx(0.5)
    assert report.true_structural_waste_fraction == pytest.approx(0.5)


def test_item39_relevance_scorer_pins_low_score_items_inside_reuse_horizon() -> None:
    """RelevanceScorer overrides low-frequency decay/delete to 'keep' when inside reuse horizon."""
    now = datetime.now(UTC)
    est = ReuseHorizonEstimator()
    # Episodic class has a 60-day reuse horizon (e.g. monthly ops review)
    est.record_inter_access_interval("episodic_event", 45.0 * 86400.0)
    est.record_inter_access_interval("episodic_event", 60.0 * 86400.0)

    low_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-s",
        type=MemoryType.EPISODIC_EVENT,
        text="Monthly capacity planning baseline snapshot",
        importance=0.15,
        confidence=0.35,
        access_count=0,
        decay_rate=0.25,
        timestamp=now - timedelta(days=25),
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )

    baseline_scorer = RelevanceScorer(config=ScorerConfig(keep_threshold=0.75))
    unpinned_score = baseline_scorer.score(low_rec)
    assert unpinned_score.suggested_action != "keep"
    assert unpinned_score.pinned_by_reuse_horizon is False

    horizon_scorer = RelevanceScorer(
        config=ScorerConfig(keep_threshold=0.75),
        reuse_horizon_estimator=est,
    )
    pinned_score = horizon_scorer.score(low_rec)
    assert pinned_score.suggested_action == "keep"
    assert pinned_score.pinned_by_reuse_horizon is True


# ---------------------------------------------------------------------------
# Item 40: retrieval-receipts-for-learned-selector-heads
# ---------------------------------------------------------------------------


def test_item40_offline_outcome_join_credit_assignment_and_weight_promotion() -> None:
    """Receipts join delayed goal rewards with credit assignment and promote learned weights."""
    ledger = SelectorReceiptLedger(
        initial_weights={"similarity": 0.40, "constraint_bonus": 0.05},
        initial_bias=0.0,
        rare_failure_coverage_floor=0.20,
        min_rare_failure_rows=2,
        min_training_rows=4,
    )
    v_init = ledger.selector_version

    # Goal 1 (routine success): high constraint_bonus entry read & cited; high-sim distractor unread
    r1 = ledger.record_retrieval(
        "tenant-sel",
        "goal-1",
        "deploy prod database migration",
        [
            CandidateFeatureReceipt(
                entry_id="m-distractor",
                features={"similarity": 0.92, "constraint_bonus": 0.0},
                rank_position=0,
                selected=True,
            ),
            CandidateFeatureReceipt(
                entry_id="m-guard",
                features={"similarity": 0.55, "constraint_bonus": 1.0},
                rank_position=1,
                selected=True,
            ),
        ],
        slice_tag="routine",
    )
    ledger.record_verified_read(r1.receipt_id, ["m-guard"])
    rows1 = ledger.resolve_goal_outcome(
        "goal-1",
        1.0,
        helpful_entry_ids=["m-guard"],
        harmful_entry_ids=["m-distractor"],
    )
    assert len(rows1) == 2
    assert rows1[1].credit_weight == 1.0 and rows1[1].target_label == 1.0

    # Goal 2 (rare_failure slice): missed unselected constraint guard rescued via cited_entry_ids
    ledger.record_retrieval(
        "tenant-sel",
        "goal-2",
        "emergency failover lock",
        [
            CandidateFeatureReceipt(
                entry_id="m-bad-sim",
                features={"similarity": 0.90, "constraint_bonus": 0.0},
                rank_position=0,
                selected=True,
            ),
            CandidateFeatureReceipt(
                entry_id="m-critical-hold",
                features={"similarity": 0.48, "constraint_bonus": 1.0},
                rank_position=1,
                selected=False,
            ),
        ],
        slice_tag="rare_failure",
    )
    rows2 = ledger.resolve_goal_outcome(
        "goal-2",
        -1.0,
        cited_entry_ids=["m-critical-hold"],
        harmful_entry_ids=["m-bad-sim"],
        is_rare_failure=True,
    )
    assert rows2[1].is_rare_failure_slice is True
    assert rows2[1].target_label == 1.0

    report = ledger.update_selector_weights(learning_rate=0.6, epochs=45)
    assert report.promoted is True
    assert report.active_version != v_init
    assert ledger.weights["constraint_bonus"] > 0.05

    ranked = ledger.rank_candidates(
        [
            ("distractor", {"similarity": 0.88, "constraint_bonus": 0.0}),
            ("critical", {"similarity": 0.55, "constraint_bonus": 1.0}),
        ]
    )
    assert ranked[0][0] == "critical"


def test_item40_rare_failure_coverage_floor_blocks_routine_win_only_updates() -> None:
    """Routine-win-only training batches fail promotion behind rare_failure_coverage_floor."""
    ledger = SelectorReceiptLedger(
        rare_failure_coverage_floor=0.25,
        min_rare_failure_rows=2,
        min_training_rows=2,
    )
    v_before = ledger.selector_version

    ledger.record_retrieval(
        "tenant-sel",
        "goal-routine",
        "standard status check",
        [
            {"entry_id": "e1", "features": {"similarity": 0.9}},
            {"entry_id": "e2", "features": {"similarity": 0.2}},
        ],
        slice_tag="routine",
    )
    ledger.resolve_goal_outcome("goal-routine", 1.0, helpful_entry_ids=["e1"])

    rep = ledger.update_selector_weights()
    assert rep.promoted is False
    assert rep.rejection_reason == "rare_failure_coverage_below_floor"
    assert ledger.selector_version == v_before


def test_item40_rare_failure_non_regression_gate_rejects_harmful_weight_shift() -> None:
    """Updates that degrade rare-failure slice accuracy/loss are rejected even when coverage passes."""
    ledger = SelectorReceiptLedger(
        initial_weights={"safety_anchor": 2.0},
        initial_bias=-0.5,
        rare_failure_coverage_floor=0.15,
        min_rare_failure_rows=2,
        min_training_rows=4,
    )
    v_before = ledger.selector_version

    # 2 rare-failure rows depend strictly on safety_anchor > 0
    ledger.record_retrieval(
        "t1",
        "g-rare",
        "critical safety query",
        [
            {"entry_id": "safe-pos", "features": {"safety_anchor": 1.0}},
            {"entry_id": "safe-neg", "features": {"safety_anchor": 0.0}},
        ],
        slice_tag="rare_failure",
    )
    ledger.resolve_goal_outcome(
        "g-rare",
        1.0,
        helpful_entry_ids=["safe-pos"],
        harmful_entry_ids=["safe-neg"],
        is_rare_failure=True,
    )

    # 8 noisy routine rows pull safety_anchor strongly negative
    for i in range(4):
        gid = f"g-noisy-{i}"
        ledger.record_retrieval(
            "t1",
            gid,
            "noisy routine query",
            [
                {"entry_id": f"n1-{i}", "features": {"safety_anchor": 1.0}},
                {"entry_id": f"n2-{i}", "features": {"safety_anchor": 0.0}},
            ],
            slice_tag="routine",
        )
        ledger.resolve_goal_outcome(
            gid,
            1.0,
            helpful_entry_ids=[f"n2-{i}"],
            harmful_entry_ids=[f"n1-{i}"],
        )

    rep = ledger.update_selector_weights(learning_rate=1.2, epochs=60)
    assert rep.promoted is False
    assert rep.rejection_reason == "rare_failure_slice_regression"
    assert ledger.selector_version == v_before
    assert ledger.weights["safety_anchor"] == pytest.approx(2.0)


def test_item40_verified_read_recency_ordering_and_ring_buffer_bounds() -> None:
    """Verified-read stamps order consolidation candidates by read recency rather than write order."""
    with pytest.raises(ValueError, match="rare_failure_coverage_floor"):
        SelectorReceiptLedger(rare_failure_coverage_floor=1.5)

    t0 = datetime(2026, 7, 12, 10, 0, 0, tzinfo=UTC)
    ledger = SelectorReceiptLedger(max_receipts=2, min_training_rows=10)
    with pytest.raises(ValueError, match="non-empty"):
        ledger.record_retrieval("", "g1", "q", [])

    rec1 = ledger.record_retrieval(
        "t-vr",
        "g1",
        "q1",
        [{"entry_id": "mem-old-write"}, {"entry_id": "mem-unread"}],
        timestamp=t0,
    )
    rec2 = ledger.record_retrieval(
        "t-vr",
        "g2",
        "q2",
        [{"entry_id": "mem-recent-read"}],
        timestamp=t0 + timedelta(minutes=5),
    )
    ledger.record_verified_read(
        rec1.receipt_id, ["mem-old-write"], read_at=t0 + timedelta(minutes=1)
    )
    ledger.record_verified_read(
        rec2.receipt_id, ["mem-recent-read"], read_at=t0 + timedelta(minutes=10)
    )

    ordered = ledger.order_by_verified_read_recency(
        "t-vr", ["mem-unread", "mem-old-write", "mem-recent-read"]
    )
    assert ordered == ["mem-recent-read", "mem-old-write", "mem-unread"]

    # Adding a 3rd receipt evicts oldest receipt (rec1) from max_receipts=2 ring buffer
    ledger.record_retrieval("t-vr", "g3", "q3", [{"entry_id": "m3"}], timestamp=t0)
    assert ledger.get_receipt(rec1.receipt_id) is None


# ---------------------------------------------------------------------------
# Item 41: topology-preserving-memory-serialization-cluster
# ---------------------------------------------------------------------------


def test_item41_connected_component_clustering_and_adjacency_block_serialization() -> None:
    """Multi-hop subgraphs cluster into [Cluster -> Edge -> Target] blocks with hop histograms."""
    edges_and_orphans = [
        GraphEdge("DeployJob", "mutated", "ConfigMap"),
        GraphEdge("AuthGateway", "calls", "TokenVault"),
        GraphEdge("ConfigMap", "reloaded", "WorkerPool"),
        GraphEdge("WorkerPool", "exhausted", "ConnLimit"),
    ]
    orphan_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="t-topo",
        type=MemoryType.EPISODIC_EVENT,
        text="Unconnected operator note about office maintenance.",
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )

    ser = TopologyPreservingSerializer(min_edges_for_graph_shape=2)
    res = ser.serialize([*edges_and_orphans, orphan_rec])
    assert res.is_graph_shaped is True
    assert len(res.clusters) == 2
    assert res.clusters[0].cluster_id == "C1"
    assert res.clusters[0].anchor_nodes == ("DeployJob",)
    assert res.clusters[0].max_hop_depth == 3
    assert res.hop_distance_histogram == {0: 2, 1: 2, 2: 1, 3: 1}
    assert res.orphan_records == (str(orphan_rec.id),)
    assert "[TopologyHeader clusters=2 edges=4" in res.serialized_text
    assert "[C1 -> DeployJob --mutated--> ConfigMap]" in res.serialized_text
    assert f"[Orphan {orphan_rec.id}]" in res.serialized_text


def test_item41_2x2_length_matched_ablation_isolates_topology_gain() -> None:
    """2x2 factorial ablation shows cluster_annotated beats flat_plain even at matched length."""
    # Interleave 3 separate 3-hop causal chains so flat_list scatters hops far apart
    interleaved: list[GraphEdge] = [
        GraphEdge("AlphaRoot", "step1", "AlphaMid1"),
        GraphEdge("BetaRoot", "step1", "BetaMid1"),
        GraphEdge("GammaRoot", "step1", "GammaMid1"),
        GraphEdge("DeltaNoise1", "obs", "DeltaNoise2"),
        GraphEdge("AlphaMid1", "step2", "AlphaMid2"),
        GraphEdge("BetaMid1", "step2", "BetaMid2"),
        GraphEdge("GammaMid1", "step2", "GammaMid2"),
        GraphEdge("EpsilonNoise1", "obs", "EpsilonNoise2"),
        GraphEdge("AlphaMid2", "step3", "AlphaLeaf"),
        GraphEdge("BetaMid2", "step3", "BetaLeaf"),
        GraphEdge("GammaMid2", "step3", "GammaLeaf"),
    ]
    probes = [
        MultiHopQueryProbe("q-alpha", ("AlphaRoot", "AlphaMid1", "AlphaMid2", "AlphaLeaf")),
        MultiHopQueryProbe("q-beta", ("BetaRoot", "BetaMid1", "BetaMid2", "BetaLeaf")),
        MultiHopQueryProbe("q-gamma", ("GammaRoot", "GammaMid1", "GammaMid2", "GammaLeaf")),
    ]

    report = evaluate_topology_2x2_ablation(interleaved, probes, match_character_length=True)
    assert report.length_matched is True
    assert set(report.cells.keys()) == {
        "flat_plain",
        "flat_annotated",
        "cluster_plain",
        "cluster_annotated",
    }
    # All 4 length-matched cells share identical character budget
    lengths = {c.character_length for c in report.cells.values()}
    assert len(lengths) == 1
    assert (
        report.cells["cluster_annotated"].mean_hop_span_distance
        < report.cells["flat_plain"].mean_hop_span_distance
    )
    assert report.clustering_main_effect > 0.0
    assert report.length_matched_topology_gain > 0.0


def test_item41_cyclic_subgraph_hub_selection_and_non_graph_fallback() -> None:
    """Cyclic subgraphs pick a deterministic hub anchor; < min_edges falls back to plain list."""
    with pytest.raises(ValueError, match="min_edges_for_graph_shape"):
        TopologyPreservingSerializer(min_edges_for_graph_shape=0)

    ser = TopologyPreservingSerializer(min_edges_for_graph_shape=3)
    with pytest.raises(ValueError, match="layout"):
        ser.serialize([], layout="invalid_mode")

    # Only 1 edge < min_edges_for_graph_shape=3 -> non-graph fallback
    non_graph = ser.serialize([GraphEdge("N1", "rel", "N2")])
    assert non_graph.is_graph_shaped is False
    assert non_graph.clusters == ()

    # Pure directed cycle A -> B -> C -> A (no in_degree == 0 node)
    cycle_ser = TopologyPreservingSerializer(min_edges_for_graph_shape=2)
    cyclic = cycle_ser.serialize(
        [
            GraphEdge("NodeA", "triggers", "NodeB"),
            GraphEdge("NodeB", "triggers", "NodeC"),
            GraphEdge("NodeC", "triggers", "NodeA"),
        ]
    )
    assert cyclic.is_graph_shaped is True
    assert len(cyclic.clusters) == 1
    assert cyclic.clusters[0].anchor_nodes == ("NodeA",)


def test_item41_retrieved_memory_relations_and_causal_anchor_metadata_integration() -> None:
    """Serializer extracts edges from RetrievedMemory Relation triples and CausalAnchor metadata."""
    rec1 = MemoryRecord(
        id=uuid4(),
        tenant_id="t-rm",
        type=MemoryType.EPISODIC_EVENT,
        text="Alice vetoed prod rollout.",
        metadata={"initiator": "Alice", "action": "vetoed", "target": "ProdRollout"},
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    rec2 = MemoryRecord(
        id=uuid4(),
        tenant_id="t-rm",
        type=MemoryType.SEMANTIC_FACT,
        text="ProdRollout depends on CanarySuite.",
        relations=[Relation(subject="ProdRollout", predicate="depends_on", object="CanarySuite")],
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )
    rm1 = RetrievedMemory(record=rec1, relevance_score=0.92, retrieval_source="episodic")
    rm2 = RetrievedMemory(record=rec2, relevance_score=0.88, retrieval_source="facts")

    ser = TopologyPreservingSerializer()
    out = ser.serialize([rm1, rm2])
    assert out.is_graph_shaped is True
    assert out.edge_count == 2
    assert len(out.clusters) == 1
    assert out.clusters[0].anchor_nodes == ("Alice",)
    assert out.clusters[0].max_hop_depth == 2


# ---------------------------------------------------------------------------
# Item 42: obligation-keyed-closure-receipts-and-recheck-debt
# ---------------------------------------------------------------------------


def test_item42_obligation_closure_blocks_heartbeat_reachability_and_random_closers() -> None:
    """Only the obligated owner attesting expected_artifact_id closes an obligation."""
    t0 = datetime(2026, 7, 14, 8, 0, 0, tzinfo=UTC)
    ledger = ObligationClosureLedger(require_owner_match=True)

    ledger.create_obligation(
        "ob-audit-101",
        tenant_id="tenant-ob",
        item_id="mem-audit-101",
        owner_id="auditor-worker-1",
        expected_artifact_id="sha256:expected-report-digest",
        verdict_class="audit",
        created_at=t0,
    )

    # 1. Heartbeat / network liveness must NOT register as terminal completion
    hb = ledger.close_obligation(
        "ob-audit-101",
        closer_id="auditor-worker-1",
        attested_artifact_id="sha256:expected-report-digest",
        method="heartbeat",
        closed_at=t0 + timedelta(minutes=5),
    )
    assert hb.is_valid_closure is False
    assert hb.flagged_reason == "reachability_as_completion"
    assert ledger.get_obligation("ob-audit-101").status == "reachability_as_completion"  # type: ignore[union-attr]

    # 2. Unauthorized bystander observer with right artifact is also rejected
    bystander = ledger.close_obligation(
        "ob-audit-101",
        closer_id="random-observer",
        attested_artifact_id="sha256:expected-report-digest",
        method="artifact_verification",
        closed_at=t0 + timedelta(minutes=6),
    )
    assert bystander.is_valid_closure is False
    assert bystander.flagged_reason == "unauthorized_closer"

    # 3. Obligated owner attesting the exact expected artifact closes the obligation
    valid = ledger.close_obligation(
        "ob-audit-101",
        closer_id="auditor-worker-1",
        attested_artifact_id="sha256:expected-report-digest",
        method="artifact_verification",
        closed_at=t0 + timedelta(minutes=10),
    )
    assert valid.is_valid_closure is True
    assert ledger.get_obligation("ob-audit-101").status == "closed"  # type: ignore[union-attr]
    assert len(ledger.close_receipts) == 3


def test_item42_stale_verdict_files_recheck_debt_decays_confidence_and_clears() -> None:
    """Aging past staleness_horizon files RecheckObligation dated at old verdict and decays recall."""
    t0 = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
    ledger = ObligationClosureLedger(default_horizon_seconds=3600.0)

    ledger.create_obligation(
        "ob-ver-1",
        tenant_id="tenant-ob",
        item_id="fact-tls-pin",
        owner_id="verifier-a",
        expected_artifact_id="art-v1",
        staleness_horizon_seconds=3600.0,
        created_at=t0,
    )
    ledger.close_obligation(
        "ob-ver-1",
        closer_id="verifier-a",
        attested_artifact_id="art-v1",
        closed_at=t0,
    )
    assert (
        ledger.compute_recall_confidence_multiplier("fact-tls-pin", now=t0 + timedelta(minutes=30))
        == 1.0
    )

    # 2 hours later (2x horizon = 1 excess horizon), file recheck debt & decay confidence by 0.5**1
    t_stale = t0 + timedelta(hours=2)
    filed = ledger.scan_and_file_recheck_debt(now=t_stale)
    assert len(filed) == 1
    rc = filed[0]
    assert rc.original_verdict_at == t0
    assert rc.age_over_horizon_ratio == pytest.approx(2.0)
    assert ledger.get_obligation("ob-ver-1").status == "recheck_due"  # type: ignore[union-attr]
    assert ledger.compute_recall_confidence_multiplier(
        "fact-tls-pin", now=t_stale
    ) == pytest.approx(0.5)

    # Clearing recheck debt re-stamps verdict and restores recall confidence to 1.0
    t_clear = t0 + timedelta(hours=2, minutes=15)
    cleared = ledger.clear_recheck_debt(
        rc.recheck_id,
        closer_id="verifier-a",
        new_artifact_id="art-v2",
        cleared_at=t_clear,
    )
    assert cleared.cleared is True
    assert ledger.compute_recall_confidence_multiplier("fact-tls-pin", now=t_clear) == 1.0


def test_item42_sweep_owner_retirement_reassignment_and_unowned_orphan_alerts() -> None:
    """Retiring a sweep owner reassigns open obligations + rechecks or emits loud orphan alerts."""
    t0 = datetime(2026, 7, 1, 9, 0, 0, tzinfo=UTC)
    ledger = ObligationClosureLedger()

    ledger.create_obligation(
        "ob-open-1",
        tenant_id="t1",
        item_id="m1",
        owner_id="sweep-legacy",
        expected_artifact_id="art-1",
        staleness_horizon_seconds=60.0,
        created_at=t0,
    )
    ledger.create_obligation(
        "ob-stale-2",
        tenant_id="t1",
        item_id="m2",
        owner_id="sweep-legacy",
        expected_artifact_id="art-2",
        staleness_horizon_seconds=60.0,
        created_at=t0,
    )
    ledger.close_obligation(
        "ob-stale-2",
        closer_id="sweep-legacy",
        attested_artifact_id="art-2",
        closed_at=t0,
    )
    rechecks = ledger.scan_and_file_recheck_debt(now=t0 + timedelta(minutes=5))
    assert len(rechecks) == 1

    # Retire sweep-legacy -> sweep-v2 re-homes both open obligation and open recheck debt
    rep = ledger.retire_owner("sweep-legacy", successor_owner_id="sweep-v2")
    assert rep.reassigned_obligation_keys == ("ob-open-1", "ob-stale-2")
    assert rep.reassigned_recheck_ids == (rechecks[0].recheck_id,)
    assert rep.orphaned_alert_keys == ()

    # Successor sweep-v2 can now legitimately close ob-open-1 and clear the recheck debt
    close_ok = ledger.close_obligation(
        "ob-open-1",
        closer_id="sweep-v2",
        attested_artifact_id="art-1",
        closed_at=t0 + timedelta(minutes=6),
    )
    assert close_ok.is_valid_closure is True
    cleared = ledger.clear_recheck_debt(
        rechecks[0].recheck_id,
        closer_id="sweep-v2",
        new_artifact_id="art-2b",
        cleared_at=t0 + timedelta(minutes=6),
    )
    assert cleared.cleared is True

    # Retiring an owner with NO successor triggers loud orphaned_alert_keys
    ledger.create_obligation(
        "ob-orphan-3",
        tenant_id="t1",
        item_id="m3",
        owner_id="temp-worker",
        expected_artifact_id="art-3",
        created_at=t0,
    )
    orphan_rep = ledger.retire_owner("temp-worker", successor_owner_id=None)
    assert orphan_rep.orphaned_alert_keys == ("ob-orphan-3",)
    assert ledger.get_obligation("ob-orphan-3").status == "orphaned_unassigned"  # type: ignore[union-attr]


def test_item42_validation_duplicate_keys_and_unclosed_confidence_penalty() -> None:
    """Validation guards reject invalid horizons, duplicate obligation keys, and unauthorized clears."""
    with pytest.raises(ValueError, match="default_horizon_seconds"):
        ObligationClosureLedger(default_horizon_seconds=0.0)

    t0 = datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC)
    ledger = ObligationClosureLedger()
    ledger.create_obligation(
        "ob-dup",
        tenant_id="t1",
        item_id="m-unclosed",
        owner_id="owner-1",
        expected_artifact_id="art-x",
        staleness_horizon_seconds=10.0,
        created_at=t0,
    )
    with pytest.raises(ValueError, match="already exists"):
        ledger.create_obligation(
            "ob-dup",
            tenant_id="t1",
            item_id="m-unclosed",
            owner_id="owner-1",
            expected_artifact_id="art-x",
        )
    with pytest.raises(KeyError):
        ledger.close_obligation("ob-nonexistent", closer_id="owner-1", attested_artifact_id="a")

    # Unclosed obligation caps recall confidence multiplier at 0.5
    assert ledger.compute_recall_confidence_multiplier("m-unclosed", now=t0) == pytest.approx(0.5)

    # Close, let go stale, verify unauthorized recheck clear raises PermissionError
    ledger.close_obligation(
        "ob-dup", closer_id="owner-1", attested_artifact_id="art-x", closed_at=t0
    )
    rc = ledger.scan_and_file_recheck_debt(now=t0 + timedelta(seconds=30))[0]
    with pytest.raises(PermissionError):
        ledger.clear_recheck_debt(rc.recheck_id, closer_id="intruder", new_artifact_id="art-y")


# ---------------------------------------------------------------------------
# Item 43: write-time-witness-tokens-read-backs-must-prove
# ---------------------------------------------------------------------------


def test_item43_ed25519_per_principal_keys_prevent_concurrent_writer_collision() -> None:
    """Two concurrent principals writing identical text cannot be confused on read-back."""
    from src.memory.hippocampal.witness_tokens import _HAS_ED25519

    preferred_scheme = SCHEME_ED25519 if _HAS_ED25519 else SCHEME_HMAC_SUBKEY
    signer_a = AgentWitnessSigner("agent-alpha", scheme=preferred_scheme)
    signer_b = AgentWitnessSigner("agent-beta", scheme=preferred_scheme)
    assert signer_a.key_commitment != signer_b.key_commitment

    reg_a = signer_a.export_registration()
    reg_b = signer_b.export_registration()
    if preferred_scheme == SCHEME_ED25519:
        # Verifier receives ONLY public Ed25519 verification keys (zero signing secrets!)
        assert reg_a.public_key_hex != "" and reg_a.hmac_verifier_subkey_hex == ""
    else:
        assert reg_a.hmac_verifier_subkey_hex != "" and reg_a.public_key_hex == ""

    verifier = WitnessTokenVerifier()
    verifier.register_principal(reg_a)
    verifier.register_principal(reg_b)

    identical_body = "Deploy freeze lifted for payments cluster eu-west-1."
    tok_a = signer_a.mint_witness_token(identical_body, tenant_id="t-wit", write_epoch=7)
    tok_b = signer_b.mint_witness_token(identical_body, tenant_id="t-wit", write_epoch=7)

    # agent-alpha reading its own write -> 'authored'
    own_check = verifier.verify_readback(
        identical_body,
        expected_principal_id="agent-alpha",
        expected_tenant_id="t-wit",
        metadata=tok_a.attach_to_metadata(),
    )
    assert own_check.evidence_class == EVIDENCE_AUTHORED
    assert own_check.is_self_authored is True
    assert own_check.attested_principal_id == "agent-alpha"
    assert own_check.rerank_weight_multiplier == 1.0

    # agent-alpha reading agent-beta's identical-payload write -> 'exists' (third-party!)
    collision_check = verifier.verify_readback(
        identical_body,
        expected_principal_id="agent-alpha",
        expected_tenant_id="t-wit",
        metadata=tok_b.attach_to_metadata(),
    )
    assert collision_check.evidence_class == EVIDENCE_EXISTS
    assert collision_check.is_self_authored is False
    assert collision_check.signature_valid is True
    assert collision_check.attested_principal_id == "agent-beta"
    assert collision_check.rerank_weight_multiplier == pytest.approx(0.75)


def test_item43_hmac_subkey_scheme_and_post_write_tamper_detection() -> None:
    """Per-principal HMAC subkeys detect content mutation and cross-principal forgery."""
    signer_1 = AgentWitnessSigner("worker-1", scheme=SCHEME_HMAC_SUBKEY)
    signer_2 = AgentWitnessSigner("worker-2", scheme=SCHEME_HMAC_SUBKEY)
    verifier = WitnessTokenVerifier()
    verifier.register_principal(signer_1.export_registration())
    verifier.register_principal(signer_2.export_registration())

    tok = signer_1.mint_witness_token("Max retry count is 3.", tenant_id="t1", write_epoch=1)
    assert (
        verifier.verify_readback(
            "Max retry count is 3.",
            expected_principal_id="worker-1",
            expected_tenant_id="t1",
            metadata=tok.attach_to_metadata(),
        ).evidence_class
        == EVIDENCE_AUTHORED
    )

    # Mutating stored text invalidates content_hash -> tampered=True, evidence_class='exists'
    tampered_body = verifier.verify_readback(
        "Max retry count is 99.",
        expected_principal_id="worker-1",
        expected_tenant_id="t1",
        metadata=tok.attach_to_metadata(),
    )
    assert tampered_body.signature_valid is False
    assert tampered_body.tampered is True
    assert tampered_body.evidence_class == EVIDENCE_EXISTS
    assert tampered_body.reason == "content_hash_tampered"

    # Forging principal_id inside metadata fails key/signature check
    forged_dict = tok.to_dict()
    forged_dict["principal_id"] = "worker-2"
    forged_dict["key_id"] = signer_2.key_id
    forged_res = verifier.verify_readback(
        "Max retry count is 3.",
        expected_principal_id="worker-2",
        expected_tenant_id="t1",
        metadata={"write_witness": forged_dict},
    )
    assert forged_res.signature_valid is False
    assert forged_res.tampered is True


def test_item43_derived_summary_witness_chains_and_orphan_downgrade() -> None:
    """Summaries inherit parent witness digests; orphaned parent chains downgrade to unattested."""
    ep_signer = AgentWitnessSigner("ingest-agent")
    sleep_signer = AgentWitnessSigner("consolidation-agent")
    verifier = WitnessTokenVerifier()
    verifier.register_principal(ep_signer.export_registration())
    verifier.register_principal(sleep_signer.export_registration())

    p1 = ep_signer.mint_witness_token("Episode 1 raw fact.", tenant_id="t-sum")
    p2 = ep_signer.mint_witness_token("Episode 2 raw fact.", tenant_id="t-sum")

    summary_tok = sleep_signer.mint_summary_witness(
        "Consolidated summary of episodes 1 and 2.",
        [p1, p2],
        tenant_id="t-sum",
    )

    # Valid when both parent witness digests are known
    ok_chain = verifier.verify_readback(
        "Consolidated summary of episodes 1 and 2.",
        expected_principal_id="consolidation-agent",
        expected_tenant_id="t-sum",
        metadata=summary_tok.attach_to_metadata(),
        known_valid_witness_digests={p1.witness_digest, p2.witness_digest},
    )
    assert ok_chain.evidence_class == EVIDENCE_AUTHORED

    # Orphaned when parent p2 witness was revoked/missing -> 'unattested'
    orphaned = verifier.verify_readback(
        "Consolidated summary of episodes 1 and 2.",
        expected_principal_id="consolidation-agent",
        expected_tenant_id="t-sum",
        metadata=summary_tok.attach_to_metadata(),
        known_valid_witness_digests={p1.witness_digest},
    )
    assert orphaned.evidence_class == EVIDENCE_UNATTESTED
    assert orphaned.reason == "orphaned_parent_witness_chain"
    assert orphaned.rerank_weight_multiplier == pytest.approx(0.55)


def test_item43_retrieved_memory_integration_and_registration_validation() -> None:
    """RetrievedMemory records without witness tokens downgrade to 'unattested'; bad registrations fail."""
    with pytest.raises(ValueError, match="non-empty"):
        AgentWitnessSigner("")
    with pytest.raises(ValueError, match="32 bytes"):
        AgentWitnessSigner("a1", private_seed_bytes=b"short")

    signer = AgentWitnessSigner("agent-z")
    bad_reg = signer.export_registration()
    tampered_reg = type(bad_reg)(
        principal_id=bad_reg.principal_id,
        key_id=bad_reg.key_id,
        scheme=bad_reg.scheme,
        key_commitment="0" * 32,
        public_key_hex=bad_reg.public_key_hex,
    )
    verifier = WitnessTokenVerifier()
    with pytest.raises(ValueError, match="key_commitment mismatch"):
        verifier.register_principal(tampered_reg)

    unattested_rec = MemoryRecord(
        id=uuid4(),
        tenant_id="t-rm",
        type=MemoryType.EPISODIC_EVENT,
        text="Legacy episode with no write witness.",
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    rm = RetrievedMemory(record=unattested_rec, relevance_score=0.9, retrieval_source="episodic")
    res = verifier.verify_readback(rm, expected_principal_id="agent-z")
    assert res.evidence_class == EVIDENCE_UNATTESTED
    assert res.reason == "missing_witness_token"


# ---------------------------------------------------------------------------
# Item 44: pre-append-privacy-gate-redaction-is-a-write-time
# ---------------------------------------------------------------------------


def test_item44_linear_zero_regex_pii_redaction_and_zero_plaintext_receipts() -> None:
    """privacy_gate.py uses zero regexes (CodeQL ReDoS-immune) and redacts PII before append."""
    gate_src = Path("src/memory/hippocampal/privacy_gate.py").read_text(encoding="utf-8")
    tree = ast.parse(gate_src)
    imported_modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "re" not in imported_modules

    gate = PreAppendPrivacyGate(
        pii_action=PrivacyAction.REDACT,
        secret_action=PrivacyAction.QUARANTINE,
    )
    # Pathological adversarial strings execute in O(N) without backtracking blowup
    adv_out = gate.inspect_before_append(("a.b@" * 1500) + " " + ("9" * 4000))
    assert adv_out.allow_append is True

    raw_pii = (
        "Customer jane.doe@acme.org SSN 123-45-6789 card 4111-1111-1111-1111 "
        "phone +1 (415) 555-0199 requested invoice."
    )
    out = gate.inspect_before_append(raw_pii, tenant_id="tenant-priv")
    assert out.allow_append is True
    assert out.action == "redact"
    assert out.classification == "pii"
    assert set(out.receipt.detected_categories) == {"email", "ssn", "credit_card", "phone"}

    # Zero raw PII survives in sanitized_text or serialized receipt
    receipt_json = json.dumps(out.receipt.to_dict())
    for forbidden in ("jane.doe@acme.org", "123-45-6789", "4111-1111-1111-1111", "555-0199"):
        assert forbidden not in out.sanitized_text
        assert forbidden not in receipt_json


def test_item44_secret_quarantine_and_zero_plaintext_quarantine_pointers() -> None:
    """Secrets are diverted to quarantine before WAL append with zero-plaintext pointer digests."""
    with pytest.raises(ValueError, match="16 bytes"):
        PreAppendPrivacyGate(salt_bytes=b"too_short")

    gate = PreAppendPrivacyGate(
        pii_action=PrivacyAction.REDACT,
        secret_action=PrivacyAction.QUARANTINE,
    )
    secret_samples = [
        "Exported OPENAI token sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456 in debug trace",
        "GitHub token ghp_1234567890abcdefghijklmnopqrstuv leaked",
        "AWS key AKIAIOSFODNN7EXAMPLE in env dump",
        "DB config password = 'SuperSecretProdPassword99!'",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAL...\n-----END RSA PRIVATE KEY-----",
    ]

    for sample in secret_samples:
        out = gate.inspect_before_append(sample, tenant_id="tenant-sec")
        assert out.allow_append is False
        assert out.action == "quarantine"
        assert out.classification == "secret"
        assert out.receipt.quarantine_pointer is not None
        q_ptr = gate.get_quarantine_pointer(out.receipt.quarantine_pointer)
        assert q_ptr is not None
        assert q_ptr.payload_salted_digest == out.receipt.pre_append_salted_digest
        assert "[QUARANTINED:ptr=" in out.sanitized_text


def test_item44_no_post_hoc_redaction_warning_and_offline_wal_batch_audit() -> None:
    """Post-hoc UPDATE rewrites emit warnings; offline WAL audit catches gate bypasses."""
    gate = PreAppendPrivacyGate(
        pii_action=PrivacyAction.REDACT,
        secret_action=PrivacyAction.QUARANTINE,
    )
    warn = gate.flag_post_hoc_rewrite_attempt("rec-wal-77", tenant_id="t-audit")
    assert warn.record_id == "rec-wal-77"
    assert gate.gate_stats["post_hoc_warning_count"] == 1

    # Clean WAL batch containing only pre-gate sanitized outputs passes audit
    clean_out = gate.inspect_before_append("Contact ops@company.io for escalation.")
    clean_audit = gate.audit_appended_batch(["Routine metric CPU=42%", clean_out.sanitized_text])
    assert clean_audit.passed is True
    assert clean_audit.leak_count == 0

    # Bypassed unredacted row in replication/WAL batch triggers zero-plaintext anomaly
    dirty_audit = gate.audit_appended_batch(
        [
            "Routine metric CPU=42%",
            "Bypassed raw write bob@corp.com and api_key=sk-live-9876543210abcdefghij",
        ]
    )
    assert dirty_audit.passed is False
    assert dirty_audit.leak_count == 1
    assert dirty_audit.anomalies[0].batch_index == 1
    assert dirty_audit.anomalies[0].classification == "secret"
    assert "bob@corp.com" not in str(dirty_audit.anomalies[0])


def test_item44_write_gate_pre_append_privacy_hook_integration() -> None:
    """WriteGate enforces PreAppendPrivacyGate quarantine/redaction before persistence."""
    pg = PreAppendPrivacyGate(
        pii_action=PrivacyAction.REDACT,
        secret_action=PrivacyAction.QUARANTINE,
    )
    wg = WriteGate(privacy_gate=pg)

    # 1. Secret chunk is quarantined (SKIP) with zero-plaintext quarantine receipt
    sec_chunk = SemanticChunk(
        id="c-sec",
        text="Service token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 active",
        chunk_type=ChunkType.FACT,
        salience=0.9,
    )
    sec_res = wg.evaluate(sec_chunk, context={"tenant_id": "t-wg"})
    assert sec_res.decision == WriteDecision.SKIP
    assert "pre_append_quarantined" in sec_res.risk_flags
    assert "contains_secrets" in sec_res.risk_flags
    assert sec_res.redaction_receipt is not None
    assert sec_res.redaction_receipt.quarantine_pointer is not None

    # 2. PII chunk is pre-redacted (REDACT_AND_STORE) with sanitized_text ready for WAL
    pii_chunk = SemanticChunk(
        id="c-pii",
        text="Primary on-call engineer is alice.smith@example.org for database incidents.",
        chunk_type=ChunkType.FACT,
        salience=0.85,
    )
    pii_res = wg.evaluate(pii_chunk, context={"tenant_id": "t-wg"})
    assert pii_res.decision == WriteDecision.REDACT_AND_STORE
    assert pii_res.redaction_required is True
    assert "pre_append_redacted" in pii_res.risk_flags
    assert pii_res.sanitized_text is not None
    assert "alice.smith@example.org" not in pii_res.sanitized_text
    assert "[REDACTED:EMAIL:" in pii_res.sanitized_text
