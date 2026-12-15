"""Data-lifecycle rollback boundaries, custody-transfer quarantine, and recovery plans.

Implements persistent memory rollback boundaries that prevent snapshot restores from
resurrecting user-deleted records and isolate unattributed or bug-window writes:
1. External Tombstone Journal: lives strictly outside snapshot/workspace restore
   boundaries so user deletions survive any point-in-time snapshot restore.
2. Fail-Closed Restore Gate: restored snapshots are staged in a closed-for-reads state
   and raise ``StoreNotReconciledError`` until ``reconcile_before_open`` replays the
   external tombstone journal and applies the rollback boundary plan.
3. Custody-Transfer Quarantine: separates harmful write classes / bad deploys inside
   the ``[onset_ts, revert_ts]`` window (preserving unrelated good writes), flags
   unattributed (``deploy_id is None``) in-window writes and out-of-window bad-deploy
   writes as ``custody_transferred_suspect``, and stamps an explicit post-rollback
   resumption marker before opening for reads.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

CUSTODY_STATUS_CLEAN = "clean"
CUSTODY_STATUS_QUARANTINED_BAD_WINDOW = "quarantined_bad_window"
CUSTODY_STATUS_CUSTODY_TRANSFERRED_SUSPECT = "custody_transferred_suspect"
CUSTODY_STATUS_POST_ROLLBACK_RESUMED = "post_rollback_resumed"
CUSTODY_STATUS_TOMBSTONED_DELETED = "tombstoned_deleted"


class StoreNotReconciledError(RuntimeError):
    """Raised when a caller attempts to read a restored store before tombstone reconciliation."""


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class WriteLogRecord:
    """Immutable write-log record included in a snapshot or post-rollback stream."""

    record_id: str
    tenant_id: str
    write_class: str
    written_at: datetime
    deploy_id: str | None
    payload_digest: str
    text: str = ""


@dataclass(frozen=True)
class ExternalDeletionTombstone:
    """Authoritative user/compliance deletion record persisted outside snapshot restores."""

    record_id: str
    tenant_id: str
    deleted_at: datetime
    requested_by: str
    reason: str = "user_requested_delete"


@dataclass(frozen=True)
class RollbackBoundaryPlan:
    """Validated plan bounding the bad deploy/window and desired recovery state."""

    plan_id: str
    onset_ts: datetime
    revert_ts: datetime
    desired_state_ts: datetime
    harmful_write_classes: tuple[str, ...]
    bad_deploy_ids: tuple[str, ...]
    post_rollback_deploy_id: str


@dataclass(frozen=True)
class RollbackReconciliationReport:
    """Auditable outcome of replaying external tombstones and applying custody quarantine."""

    plan_id: str
    quarantined_record_ids: tuple[str, ...]
    custody_suspect_record_ids: tuple[str, ...]
    tombstone_purged_record_ids: tuple[str, ...]
    clean_surviving_record_ids: tuple[str, ...]
    post_rollback_marker_id: str
    ready_for_reads: bool


class ExternalTombstoneJournal:
    """Append-only deletion tombstone journal outside snapshot restore boundaries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tombstones: list[ExternalDeletionTombstone] = []
        self._by_key: dict[tuple[str, str], ExternalDeletionTombstone] = {}

    @staticmethod
    def _norm_key(tenant_id: str, record_id: str) -> tuple[str, str]:
        return (str(tenant_id).strip(), str(record_id).strip())

    def append_deletion(
        self,
        record_id: str | ExternalDeletionTombstone,
        tenant_id: str | None = None,
        deleted_at: datetime | None = None,
        requested_by: str = "user",
        reason: str = "user_requested_delete",
    ) -> ExternalDeletionTombstone:
        """Record an authoritative deletion outside any snapshot/workspace restore boundary."""
        if isinstance(record_id, ExternalDeletionTombstone):
            entry = ExternalDeletionTombstone(
                record_id=str(record_id.record_id).strip(),
                tenant_id=str(record_id.tenant_id).strip(),
                deleted_at=_to_utc(record_id.deleted_at),
                requested_by=str(record_id.requested_by).strip() or "user",
                reason=str(record_id.reason).strip() or "user_requested_delete",
            )
        else:
            clean_rec_id = str(record_id).strip()
            clean_tenant_id = str(tenant_id or "").strip()
            if not clean_rec_id:
                raise ValueError("record_id must be non-empty.")
            if not clean_tenant_id:
                raise ValueError("tenant_id must be non-empty.")
            entry = ExternalDeletionTombstone(
                record_id=clean_rec_id,
                tenant_id=clean_tenant_id,
                deleted_at=_to_utc(deleted_at) if deleted_at is not None else datetime.now(UTC),
                requested_by=str(requested_by).strip() or "user",
                reason=str(reason).strip() or "user_requested_delete",
            )

        if not entry.record_id or not entry.tenant_id:
            raise ValueError("Both record_id and tenant_id must be non-empty.")

        key = self._norm_key(entry.tenant_id, entry.record_id)
        with self._lock:
            self._tombstones.append(entry)
            self._by_key[key] = entry
        return entry

    def is_tombstoned(self, tenant_id: str, record_id: str) -> bool:
        """Return True if ``(tenant_id, record_id)`` has an external deletion tombstone."""
        key = self._norm_key(tenant_id, record_id)
        with self._lock:
            return key in self._by_key

    def tombstones_for_tenant(self, tenant_id: str) -> tuple[ExternalDeletionTombstone, ...]:
        """Return all deletion tombstones for ``tenant_id`` in append order."""
        clean_tenant = str(tenant_id).strip()
        with self._lock:
            return tuple(t for t in self._tombstones if t.tenant_id == clean_tenant)

    def all_tombstones(self) -> tuple[ExternalDeletionTombstone, ...]:
        """Return all deletion tombstones across all tenants in append order."""
        with self._lock:
            return tuple(self._tombstones)


class DataLifecycleRollbackCoordinator:
    """Coordinates fail-closed snapshot staging, tombstone replay, and custody quarantine."""

    def __init__(self, tombstone_journal: ExternalTombstoneJournal) -> None:
        self._journal = tombstone_journal
        self._lock = threading.RLock()
        self._staged_records: list[WriteLogRecord] = []
        self._custody_by_record: dict[tuple[str, str], str] = {}
        self._reconciled = False
        self._post_rollback_marker_id: str | None = None
        self._last_report: RollbackReconciliationReport | None = None

    @property
    def is_ready_for_reads(self) -> bool:
        """Return True only after ``reconcile_before_open`` completes for the staged snapshot."""
        with self._lock:
            return self._reconciled

    @property
    def post_rollback_marker_id(self) -> str | None:
        """Return the active post-rollback marker stamped by reconciliation, if any."""
        with self._lock:
            return self._post_rollback_marker_id

    @property
    def last_report(self) -> RollbackReconciliationReport | None:
        """Return the most recent ``RollbackReconciliationReport``, if any."""
        with self._lock:
            return self._last_report

    def custody_status_for(self, record_id: str, tenant_id: str | None = None) -> str | None:
        """Return the classified custody status for a staged record after reconciliation."""
        clean_rec_id = str(record_id).strip()
        clean_tenant = str(tenant_id).strip() if tenant_id is not None else None
        with self._lock:
            if not self._reconciled:
                raise StoreNotReconciledError(
                    "Snapshot store has not been reconciled; call reconcile_before_open first."
                )
            if clean_tenant is not None:
                return self._custody_by_record.get((clean_tenant, clean_rec_id))
            for (t_id, r_id), status in self._custody_by_record.items():
                if r_id == clean_rec_id:
                    return status
            return None

    def build_boundary_plan(
        self,
        *,
        onset_ts: datetime,
        revert_ts: datetime,
        desired_state_ts: datetime,
        harmful_write_classes: Sequence[str],
        bad_deploy_ids: Sequence[str] = (),
        post_rollback_deploy_id: str = "rollback-recovery-v1",
    ) -> RollbackBoundaryPlan:
        """Construct and validate a ``RollbackBoundaryPlan``."""
        onset_utc = _to_utc(onset_ts)
        revert_utc = _to_utc(revert_ts)
        desired_utc = _to_utc(desired_state_ts)

        if onset_utc > revert_utc:
            raise ValueError("onset_ts must be <= revert_ts.")
        if desired_utc > revert_utc:
            raise ValueError("desired_state_ts must be <= revert_ts.")

        harmful_classes = tuple(
            cls_name.strip() for cls_name in harmful_write_classes if str(cls_name).strip()
        )
        bad_deploys = tuple(dep.strip() for dep in bad_deploy_ids if str(dep).strip())
        if not harmful_classes and not bad_deploys:
            raise ValueError(
                "At least one of harmful_write_classes or bad_deploy_ids must be non-empty."
            )

        clean_post_deploy = str(post_rollback_deploy_id).strip()
        if not clean_post_deploy:
            raise ValueError("post_rollback_deploy_id must be non-empty.")

        return RollbackBoundaryPlan(
            plan_id=f"rb-{uuid4().hex[:12]}",
            onset_ts=onset_utc,
            revert_ts=revert_utc,
            desired_state_ts=desired_utc,
            harmful_write_classes=harmful_classes,
            bad_deploy_ids=bad_deploys,
            post_rollback_deploy_id=clean_post_deploy,
        )

    def stage_restored_snapshot(self, records: Sequence[WriteLogRecord]) -> None:
        """Stage a restored snapshot in a fail-closed state until reconciled."""
        with self._lock:
            self._staged_records = list(records)
            self._custody_by_record = {}
            self._reconciled = False
            self._post_rollback_marker_id = None
            self._last_report = None

    def reconcile_before_open(self, plan: RollbackBoundaryPlan) -> RollbackReconciliationReport:
        """Replay external tombstones and quarantine suspect/bad-window records before opening."""
        onset_utc = _to_utc(plan.onset_ts)
        revert_utc = _to_utc(plan.revert_ts)
        harmful_set = set(plan.harmful_write_classes)
        bad_deploy_set = set(plan.bad_deploy_ids)

        with self._lock:
            tombstoned_keys = {
                (t.tenant_id.strip(), t.record_id.strip()) for t in self._journal.all_tombstones()
            }

            tombstone_purged: list[str] = []
            quarantined: list[str] = []
            custody_suspect: list[str] = []
            clean_surviving: list[str] = []
            custody_map: dict[tuple[str, str], str] = {}

            for rec in self._staged_records:
                rec_key = (str(rec.tenant_id).strip(), str(rec.record_id).strip())
                written_utc = _to_utc(rec.written_at)
                deploy_id = (
                    str(rec.deploy_id).strip()
                    if rec.deploy_id is not None and str(rec.deploy_id).strip()
                    else None
                )
                in_window = onset_utc <= written_utc <= revert_utc

                # 1. Replay external tombstone journal FIRST: deletions outlive snapshot restore.
                if rec_key in tombstoned_keys:
                    custody_map[rec_key] = CUSTODY_STATUS_TOMBSTONED_DELETED
                    tombstone_purged.append(rec.record_id)
                    continue

                # 2. Isolate records inside [onset_ts, revert_ts] matching harmful classes or bad deploys.
                if in_window and (
                    rec.write_class in harmful_set
                    or (deploy_id is not None and deploy_id in bad_deploy_set)
                ):
                    custody_map[rec_key] = CUSTODY_STATUS_QUARANTINED_BAD_WINDOW
                    quarantined.append(rec.record_id)
                    continue

                # 3. Flag unattributed writes inside window or bad-deploy writes outside window.
                if (in_window and deploy_id is None) or (
                    not in_window and deploy_id is not None and deploy_id in bad_deploy_set
                ):
                    custody_map[rec_key] = CUSTODY_STATUS_CUSTODY_TRANSFERRED_SUSPECT
                    custody_suspect.append(rec.record_id)
                    continue

                # 4. Surviving record: distinguish explicit post-rollback resumption from clean baseline.
                if deploy_id == plan.post_rollback_deploy_id and written_utc > revert_utc:
                    custody_map[rec_key] = CUSTODY_STATUS_POST_ROLLBACK_RESUMED
                else:
                    custody_map[rec_key] = CUSTODY_STATUS_CLEAN
                clean_surviving.append(rec.record_id)

            marker_id = f"{plan.post_rollback_deploy_id}:{plan.plan_id}"
            report = RollbackReconciliationReport(
                plan_id=plan.plan_id,
                quarantined_record_ids=tuple(quarantined),
                custody_suspect_record_ids=tuple(custody_suspect),
                tombstone_purged_record_ids=tuple(tombstone_purged),
                clean_surviving_record_ids=tuple(clean_surviving),
                post_rollback_marker_id=marker_id,
                ready_for_reads=True,
            )
            self._custody_by_record = custody_map
            self._post_rollback_marker_id = marker_id
            self._reconciled = True
            self._last_report = report
            return report

    def read_visible_records(self, tenant_id: str | None = None) -> tuple[WriteLogRecord, ...]:
        """Return clean/post-rollback surviving records, failing closed until reconciled."""
        with self._lock:
            if not self._reconciled:
                raise StoreNotReconciledError(
                    "Restored snapshot cannot be read before reconcile_before_open() runs."
                )
            allowed = {CUSTODY_STATUS_CLEAN, CUSTODY_STATUS_POST_ROLLBACK_RESUMED}
            clean_tenant = str(tenant_id).strip() if tenant_id is not None else None
            visible: list[WriteLogRecord] = []
            for rec in self._staged_records:
                rec_key = (str(rec.tenant_id).strip(), str(rec.record_id).strip())
                if self._custody_by_record.get(rec_key) not in allowed:
                    continue
                if clean_tenant is not None and rec_key[0] != clean_tenant:
                    continue
                visible.append(rec)
            return tuple(visible)


__all__ = [
    "CUSTODY_STATUS_CLEAN",
    "CUSTODY_STATUS_CUSTODY_TRANSFERRED_SUSPECT",
    "CUSTODY_STATUS_POST_ROLLBACK_RESUMED",
    "CUSTODY_STATUS_QUARANTINED_BAD_WINDOW",
    "CUSTODY_STATUS_TOMBSTONED_DELETED",
    "DataLifecycleRollbackCoordinator",
    "ExternalDeletionTombstone",
    "ExternalTombstoneJournal",
    "RollbackBoundaryPlan",
    "RollbackReconciliationReport",
    "StoreNotReconciledError",
    "WriteLogRecord",
]
