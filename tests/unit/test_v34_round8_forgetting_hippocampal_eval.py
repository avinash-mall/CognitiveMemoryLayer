"""Unit tests for Round-8 forgetting rollback boundaries, positive attribution, and paired calibration."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cml.eval import (
    CalibrationEpisodeSpec,
    PairedControlCalibrationHarness,
)
from src.forgetting import (
    CUSTODY_STATUS_CLEAN,
    CUSTODY_STATUS_CUSTODY_TRANSFERRED_SUSPECT,
    CUSTODY_STATUS_POST_ROLLBACK_RESUMED,
    CUSTODY_STATUS_QUARANTINED_BAD_WINDOW,
    CUSTODY_STATUS_TOMBSTONED_DELETED,
    DataLifecycleRollbackCoordinator,
    ExternalDeletionTombstone,
    ExternalTombstoneJournal,
    StoreNotReconciledError,
    WriteLogRecord,
)
from src.memory.hippocampal import (
    ATTRIBUTION_LEGACY_PATH,
    ATTRIBUTION_MANUAL,
    ATTRIBUTION_STAMPED,
    ATTRIBUTION_SUSPECT_PROPAGATED,
    ATTRIBUTION_UNKNOWN,
    DeployWindowSpec,
    PositiveAttributionLedger,
)


def _ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 15, hour, minute, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Module 1: DataLifecycleRollbackCoordinator & ExternalTombstoneJournal
# ---------------------------------------------------------------------------


def test_rollback_coordinator_fails_closed_before_reconcile() -> None:
    journal = ExternalTombstoneJournal()
    coord = DataLifecycleRollbackCoordinator(journal)
    plan = coord.build_boundary_plan(
        onset_ts=_ts(10, 0),
        revert_ts=_ts(11, 0),
        desired_state_ts=_ts(9, 55),
        harmful_write_classes=("corrupt_summary",),
        bad_deploy_ids=("deploy-bad-1",),
    )

    coord.stage_restored_snapshot(
        [
            WriteLogRecord(
                record_id="rec-1",
                tenant_id="t1",
                write_class="episode",
                written_at=_ts(9, 30),
                deploy_id="deploy-good-0",
                payload_digest="sha256:aaa",
                text="safe baseline record",
            )
        ]
    )

    assert coord.is_ready_for_reads is False
    with pytest.raises(StoreNotReconciledError):
        coord.read_visible_records()
    with pytest.raises(StoreNotReconciledError):
        coord.custody_status_for("rec-1")

    report = coord.reconcile_before_open(plan)
    assert report.ready_for_reads is True
    assert coord.is_ready_for_reads is True
    assert [r.record_id for r in coord.read_visible_records()] == ["rec-1"]


def test_rollback_replays_external_tombstones_preventing_resurrection() -> None:
    journal = ExternalTombstoneJournal()
    # Snapshot taken at 09:00 contains rec-deleted; user deleted it at 09:05.
    journal.append_deletion(
        record_id="rec-deleted",
        tenant_id="tenant-a",
        deleted_at=_ts(9, 5),
        requested_by="user-42",
        reason="gdpr_erasure",
    )
    # Same record_id in another tenant must NOT be affected.
    coord = DataLifecycleRollbackCoordinator(journal)
    plan = coord.build_boundary_plan(
        onset_ts=_ts(9, 10),
        revert_ts=_ts(9, 30),
        desired_state_ts=_ts(9, 0),
        harmful_write_classes=("bad_compaction",),
    )

    coord.stage_restored_snapshot(
        [
            WriteLogRecord(
                record_id="rec-deleted",
                tenant_id="tenant-a",
                write_class="episode",
                written_at=_ts(8, 50),
                deploy_id="deploy-good",
                payload_digest="sha256:del",
                text="must never resurrect",
            ),
            WriteLogRecord(
                record_id="rec-deleted",
                tenant_id="tenant-b",
                write_class="episode",
                written_at=_ts(8, 50),
                deploy_id="deploy-good",
                payload_digest="sha256:other",
                text="different tenant survives",
            ),
        ]
    )

    report = coord.reconcile_before_open(plan)
    assert report.tombstone_purged_record_ids == ("rec-deleted",)
    assert (
        coord.custody_status_for("rec-deleted", tenant_id="tenant-a")
        == CUSTODY_STATUS_TOMBSTONED_DELETED
    )
    assert coord.custody_status_for("rec-deleted", tenant_id="tenant-b") == CUSTODY_STATUS_CLEAN
    visible_a = coord.read_visible_records(tenant_id="tenant-a")
    visible_b = coord.read_visible_records(tenant_id="tenant-b")
    assert visible_a == ()
    assert len(visible_b) == 1
    assert visible_b[0].tenant_id == "tenant-b"
    assert len(journal.tombstones_for_tenant("tenant-a")) == 1
    assert journal.tombstones_for_tenant("tenant-b") == ()


def test_rollback_quarantines_bad_window_and_preserves_unrelated_good_writes() -> None:
    journal = ExternalTombstoneJournal()
    coord = DataLifecycleRollbackCoordinator(journal)
    plan = coord.build_boundary_plan(
        onset_ts=_ts(10, 0),
        revert_ts=_ts(11, 0),
        desired_state_ts=_ts(10, 0),
        harmful_write_classes=("bad_summary",),
        bad_deploy_ids=("deploy-buggy",),
    )

    coord.stage_restored_snapshot(
        [
            WriteLogRecord(
                record_id="rec-harmful-class",
                tenant_id="t1",
                write_class="bad_summary",
                written_at=_ts(10, 15),
                deploy_id="deploy-good",
                payload_digest="sha256:1",
            ),
            WriteLogRecord(
                record_id="rec-bad-deploy",
                tenant_id="t1",
                write_class="episode",
                written_at=_ts(10, 30),
                deploy_id="deploy-buggy",
                payload_digest="sha256:2",
            ),
            WriteLogRecord(
                record_id="rec-good-in-window",
                tenant_id="t1",
                write_class="episode",
                written_at=_ts(10, 45),
                deploy_id="deploy-good",
                payload_digest="sha256:3",
            ),
        ]
    )

    report = coord.reconcile_before_open(plan)
    assert set(report.quarantined_record_ids) == {"rec-harmful-class", "rec-bad-deploy"}
    assert report.clean_surviving_record_ids == ("rec-good-in-window",)
    assert coord.custody_status_for("rec-harmful-class") == CUSTODY_STATUS_QUARANTINED_BAD_WINDOW
    assert coord.custody_status_for("rec-bad-deploy") == CUSTODY_STATUS_QUARANTINED_BAD_WINDOW
    assert coord.custody_status_for("rec-good-in-window") == CUSTODY_STATUS_CLEAN
    assert [r.record_id for r in coord.read_visible_records()] == ["rec-good-in-window"]


def test_rollback_flags_custody_transferred_suspect_and_post_rollback_resumed() -> None:
    journal = ExternalTombstoneJournal()
    coord = DataLifecycleRollbackCoordinator(journal)
    plan = coord.build_boundary_plan(
        onset_ts=_ts(10, 0),
        revert_ts=_ts(11, 0),
        desired_state_ts=_ts(9, 59),
        harmful_write_classes=("bad_summary",),
        bad_deploy_ids=("deploy-buggy",),
        post_rollback_deploy_id="deploy-recovered-v2",
    )

    coord.stage_restored_snapshot(
        [
            # Unattributed write inside window -> custody_transferred_suspect
            WriteLogRecord(
                record_id="rec-unattributed-in-win",
                tenant_id="t1",
                write_class="episode",
                written_at=_ts(10, 20),
                deploy_id=None,
                payload_digest="sha256:u1",
            ),
            # Bad deploy write outside window -> custody_transferred_suspect
            WriteLogRecord(
                record_id="rec-bad-deploy-outside",
                tenant_id="t1",
                write_class="episode",
                written_at=_ts(11, 10),
                deploy_id="deploy-buggy",
                payload_digest="sha256:b1",
            ),
            # Post-rollback clean resumed write -> post_rollback_resumed (visible)
            WriteLogRecord(
                record_id="rec-post-rollback",
                tenant_id="t1",
                write_class="episode",
                written_at=_ts(11, 20),
                deploy_id="deploy-recovered-v2",
                payload_digest="sha256:p1",
            ),
        ]
    )

    report = coord.reconcile_before_open(plan)
    assert set(report.custody_suspect_record_ids) == {
        "rec-unattributed-in-win",
        "rec-bad-deploy-outside",
    }
    assert (
        coord.custody_status_for("rec-unattributed-in-win")
        == CUSTODY_STATUS_CUSTODY_TRANSFERRED_SUSPECT
    )
    assert (
        coord.custody_status_for("rec-bad-deploy-outside")
        == CUSTODY_STATUS_CUSTODY_TRANSFERRED_SUSPECT
    )
    assert coord.custody_status_for("rec-post-rollback") == CUSTODY_STATUS_POST_ROLLBACK_RESUMED
    assert report.post_rollback_marker_id == f"deploy-recovered-v2:{plan.plan_id}"
    assert coord.post_rollback_marker_id == report.post_rollback_marker_id
    assert [r.record_id for r in coord.read_visible_records()] == ["rec-post-rollback"]


def test_rollback_boundary_plan_validation() -> None:
    journal = ExternalTombstoneJournal()
    journal.append_deletion(
        ExternalDeletionTombstone(
            record_id="r-ext",
            tenant_id="t1",
            deleted_at=_ts(8, 0),
            requested_by="ops",
        )
    )
    assert len(journal.all_tombstones()) == 1

    coord = DataLifecycleRollbackCoordinator(journal)
    with pytest.raises(ValueError, match="onset_ts"):
        coord.build_boundary_plan(
            onset_ts=_ts(11, 0),
            revert_ts=_ts(10, 0),
            desired_state_ts=_ts(9, 0),
            harmful_write_classes=("x",),
        )
    with pytest.raises(ValueError, match="desired_state_ts"):
        coord.build_boundary_plan(
            onset_ts=_ts(9, 0),
            revert_ts=_ts(10, 0),
            desired_state_ts=_ts(10, 30),
            harmful_write_classes=("x",),
        )
    with pytest.raises(ValueError, match="harmful_write_classes"):
        coord.build_boundary_plan(
            onset_ts=_ts(9, 0),
            revert_ts=_ts(10, 0),
            desired_state_ts=_ts(9, 0),
            harmful_write_classes=(),
            bad_deploy_ids=(),
        )


# ---------------------------------------------------------------------------
# Module 2: PositiveAttributionLedger
# ---------------------------------------------------------------------------


def test_positive_attribution_never_stores_none_and_downgrades_unattributed_stamped() -> None:
    ledger = PositiveAttributionLedger()

    ev_none = ledger.record_write_attribution(
        record_id="m1",
        written_at=_ts(9, 0),
        attribution_status=None,
        deploy_id=None,
        assigned_via="write_gate_default",
    )
    ev_empty_stamp = ledger.record_write_attribution(
        record_id="m2",
        written_at=_ts(9, 5),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="   ",
        assigned_via="write_gate_default",
    )
    ev_valid_stamp = ledger.record_write_attribution(
        record_id="m3",
        written_at=_ts(9, 10),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v1",
        assigned_via="deploy_env_tag",
    )

    assert ev_none.attribution_status == ATTRIBUTION_UNKNOWN
    assert ev_empty_stamp.attribution_status == ATTRIBUTION_UNKNOWN
    assert ev_valid_stamp.attribution_status == ATTRIBUTION_STAMPED
    assert ledger.query_by_status(ATTRIBUTION_UNKNOWN) == ("m1", "m2")
    assert ledger.query_by_status(ATTRIBUTION_STAMPED) == ("m3",)

    with pytest.raises(ValueError, match="assigned_via"):
        ledger.record_write_attribution(
            record_id="m4",
            written_at=_ts(9, 15),
            attribution_status=ATTRIBUTION_MANUAL,
            assigned_via="  ",
        )


def test_append_only_overturn_preserves_history_and_updates_index() -> None:
    ledger = PositiveAttributionLedger()
    ev1 = ledger.record_write_attribution(
        record_id="rec-ov",
        written_at=_ts(9, 0),
        attribution_status=None,
        assigned_via="ingest_fallback",
        assigned_by="writer",
    )
    ev2 = ledger.overturn_attribution(
        record_id="rec-ov",
        new_status=ATTRIBUTION_LEGACY_PATH,
        assigned_via="backfill_audit_v1",
        assigned_by="auditor-bot",
        remediation_window_id="win-2026-12",
        reason="matched legacy importer signature",
    )
    ev3 = ledger.overturn_attribution(
        record_id="rec-ov",
        new_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-legacy-fixed",
        assigned_via="manual_verification",
        assigned_by="sre-lead",
        remediation_window_id="win-2026-12",
        reason="verified deploy manifest",
    )

    history = ledger.history_for_record("rec-ov")
    assert [e.event_id for e in history] == [ev1.event_id, ev2.event_id, ev3.event_id]
    assert history[0].attribution_status == ATTRIBUTION_UNKNOWN
    assert history[1].overturns_event_id == ev1.event_id
    assert history[2].overturns_event_id == ev2.event_id
    assert history[2].remediation_window_id == "win-2026-12"

    # Secondary index reflects only current active judgment
    assert ledger.query_by_status(ATTRIBUTION_UNKNOWN) == ()
    assert ledger.query_by_status(ATTRIBUTION_LEGACY_PATH) == ()
    assert ledger.query_by_status(ATTRIBUTION_STAMPED) == ("rec-ov",)
    assert ledger.query_suspect_records() == ()


def test_stamp_vs_deploy_window_disagreement_detects_instrumentation_lie() -> None:
    ledger = PositiveAttributionLedger()
    ledger.register_deploy_window(
        DeployWindowSpec(
            deploy_id="deploy-v3",
            window_start=_ts(10, 0),
            window_end=_ts(12, 0),
        )
    )

    # In-window write: clean
    ledger.record_write_attribution(
        record_id="rec-ok",
        written_at=_ts(11, 0),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v3",
    )
    assert ledger.stamp_window_disagreements() == ()

    # Out-of-window write claiming deploy-v3: instrumentation lie!
    ledger.record_write_attribution(
        record_id="rec-lie-early",
        written_at=_ts(9, 45),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v3",
    )
    ledger.record_write_attribution(
        record_id="rec-lie-late",
        written_at=_ts(12, 5),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v3",
    )

    findings = ledger.stamp_window_disagreements()
    assert len(findings) == 2
    assert {f.record_id for f in findings} == {"rec-lie-early", "rec-lie-late"}
    assert all(f.finding_kind == "stamp_outside_deploy_window" for f in findings)
    assert all(f.stamped_deploy_id == "deploy-v3" for f in findings)


def test_suspect_lineage_propagation_prevents_summary_laundering() -> None:
    ledger = PositiveAttributionLedger()
    ledger.register_deploy_window(
        DeployWindowSpec(deploy_id="deploy-v1", window_start=_ts(8, 0), window_end=_ts(10, 0))
    )
    ledger.record_write_attribution(
        record_id="src-clean-1",
        written_at=_ts(9, 0),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v1",
    )
    ledger.record_write_attribution(
        record_id="src-clean-2",
        written_at=_ts(9, 30),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v1",
    )
    ledger.record_write_attribution(
        record_id="src-legacy",
        written_at=_ts(9, 15),
        attribution_status=ATTRIBUTION_LEGACY_PATH,
    )
    ledger.record_write_attribution(
        record_id="src-lie",
        written_at=_ts(11, 0),
        attribution_status=ATTRIBUTION_STAMPED,
        deploy_id="deploy-v1",
    )

    clean_sum = ledger.propagate_to_derived_summary(
        summary_id="sum-clean",
        source_record_ids=("src-clean-1", "src-clean-2"),
    )
    mixed_legacy_sum = ledger.propagate_to_derived_summary(
        summary_id="sum-mixed-legacy",
        source_record_ids=("src-clean-1", "src-legacy"),
    )
    missing_src_sum = ledger.propagate_to_derived_summary(
        summary_id="sum-missing-src",
        source_record_ids=("src-clean-1", "src-not-in-ledger"),
    )
    lie_src_sum = ledger.propagate_to_derived_summary(
        summary_id="sum-lie-src",
        source_record_ids=("src-clean-1", "src-lie"),
    )

    assert clean_sum.attribution_status == ATTRIBUTION_STAMPED
    assert clean_sum.deploy_id == "deploy-v1"
    assert mixed_legacy_sum.attribution_status == ATTRIBUTION_SUSPECT_PROPAGATED
    assert missing_src_sum.attribution_status == ATTRIBUTION_SUSPECT_PROPAGATED
    assert lie_src_sum.attribution_status == ATTRIBUTION_SUSPECT_PROPAGATED
    assert set(ledger.query_suspect_records()) == {
        "src-legacy",
        "sum-mixed-legacy",
        "sum-missing-src",
        "sum-lie-src",
    }


def test_window_closure_rejects_blank_condition_and_records_verified_closure() -> None:
    ledger = PositiveAttributionLedger()
    with pytest.raises(ValueError, match="verified_condition"):
        ledger.close_suspect_window(
            window_id="win-1",
            verified_condition="   ",
            resolved_record_ids=("r1",),
            assigned_via="remediation_audit",
        )

    with pytest.raises(ValueError, match="assigned_via"):
        ledger.close_suspect_window(
            window_id="win-1",
            verified_condition="all_records_reattributed",
            resolved_record_ids=("r1",),
            assigned_via="",
        )

    closure = ledger.close_suspect_window(
        window_id="win-1",
        verified_condition="100_percent_reattributed_and_verified",
        resolved_record_ids=("r1", "r2"),
        assigned_via="remediation_job_v2",
        assigned_at=_ts(14, 0) + timedelta(minutes=5),
    )
    assert closure.window_id == "win-1"
    assert closure.resolved_record_ids == ("r1", "r2")
    assert ledger.window_closures() == (closure,)


# ---------------------------------------------------------------------------
# Module 3 integration check via cml.eval public exports
# ---------------------------------------------------------------------------


def test_paired_control_calibration_public_exports_and_attribution() -> None:
    harness = PairedControlCalibrationHarness(num_bins=5, min_noise_floor=0.005)
    episodes = [
        CalibrationEpisodeSpec(episode_id=f"ep-{i}", prompt=f"q{i}", ground_truth="a", base_seed=i)
        for i in range(10)
    ]

    def runner(ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool) -> tuple[float, float]:
        # Baseline generator (memory off) is well calibrated: conf=0.5, acc=0.5 -> ECE=0.0
        # Memory compaction (memory on) strips hedges -> conf=0.95, acc=0.5 -> ECE=0.45
        if memory_enabled:
            return (0.95, 0.5 if int(ep.episode_id.split("-")[1]) % 2 == 0 else 0.5)
        return (0.5, 0.5)

    report = harness.run_paired(episodes, runner)
    assert report.compaction_attributable_drift is True
    assert report.generator_baseline_ece == pytest.approx(0.0)
    assert report.marginal_ece_delta == pytest.approx(0.45)
