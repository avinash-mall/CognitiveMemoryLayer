"""Obligation-keyed closure receipts, recheck debt, and owner retirement (v3.4+ frontier).

Prevents terminal memory states (`verified`, `audited`, `consolidated`) from being
closed by arbitrary observers, network reachability heartbeats, or silently aging
verdicts:
1. Tracks named `owed -> closed` `ObligationRecord`s keyed by `obligation_key` with
   append-only `ObligationClosureReceipt`s.
2. Flags network heartbeat/ping closes or mismatched artifact IDs as
   `reachability_as_completion` (and unauthorized closers as `unauthorized_closer`).
3. Files explicit `RecheckObligation` debt items (dated at the original verdict
   timestamp) whenever a closed verdict ages past its `staleness_horizon_seconds`,
   decaying recall-time confidence until the debt is cleared.
4. Reassigns open obligations and recheck debt when a sweep/agent owner retires or
   is renamed (`retire_owner`), emitting loud alerts on unowned debt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_HEARTBEAT_METHODS: frozenset[str] = frozenset(
    {
        "heartbeat",
        "ping",
        "reachability",
        "healthcheck",
        "tcp_probe",
        "liveness_only",
    }
)

_DEFAULT_STALENESS_HORIZONS: dict[str, float] = {
    "verification": 86400.0 * 7,
    "audit": 86400.0 * 14,
    "consolidation": 86400.0 * 30,
}


@dataclass(frozen=True)
class ObligationRecord:
    """Named obligation tracking expected artifact delivery and staleness horizon."""

    obligation_key: str
    tenant_id: str
    item_id: str
    owner_id: str
    owed_to: str
    expected_artifact_id: str
    verdict_class: str
    staleness_horizon_seconds: float
    created_at: datetime
    deadline: datetime | None = None
    status: str = "owed"
    closed_at: datetime | None = None
    reassigned_from: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligation_key": self.obligation_key,
            "tenant_id": self.tenant_id,
            "item_id": self.item_id,
            "owner_id": self.owner_id,
            "owed_to": self.owed_to,
            "expected_artifact_id": self.expected_artifact_id,
            "verdict_class": self.verdict_class,
            "staleness_horizon_seconds": self.staleness_horizon_seconds,
            "created_at": self.created_at.isoformat(),
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "status": self.status,
            "closed_at": self.closed_at.isoformat() if self.closed_at else None,
            "reassigned_from": list(self.reassigned_from),
        }


@dataclass(frozen=True)
class ObligationClosureReceipt:
    """Append-only close receipt keyed to `obligation_key` rather than row/host."""

    receipt_id: str
    obligation_key: str
    closer_id: str
    attested_artifact_id: str
    expected_artifact_id: str
    method: str
    is_valid_closure: bool
    flagged_reason: str
    closed_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "obligation_key": self.obligation_key,
            "closer_id": self.closer_id,
            "attested_artifact_id": self.attested_artifact_id,
            "expected_artifact_id": self.expected_artifact_id,
            "method": self.method,
            "is_valid_closure": self.is_valid_closure,
            "flagged_reason": self.flagged_reason,
            "closed_at": self.closed_at.isoformat(),
        }


@dataclass(frozen=True)
class RecheckObligation:
    """Explicit debt filed when a supporting verdict ages past its staleness horizon."""

    recheck_id: str
    parent_obligation_key: str
    tenant_id: str
    item_id: str
    owner_id: str
    original_verdict_at: datetime
    filed_at: datetime
    age_over_horizon_ratio: float
    cleared: bool = False
    cleared_at: datetime | None = None
    clearing_artifact_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "recheck_id": self.recheck_id,
            "parent_obligation_key": self.parent_obligation_key,
            "tenant_id": self.tenant_id,
            "item_id": self.item_id,
            "owner_id": self.owner_id,
            "original_verdict_at": self.original_verdict_at.isoformat(),
            "filed_at": self.filed_at.isoformat(),
            "age_over_horizon_ratio": self.age_over_horizon_ratio,
            "cleared": self.cleared,
            "cleared_at": self.cleared_at.isoformat() if self.cleared_at else None,
            "clearing_artifact_id": self.clearing_artifact_id,
        }


@dataclass(frozen=True)
class OwnerRetirementReport:
    """Reassignment and orphan-alert receipt emitted when a sweep/agent owner retires."""

    retired_owner_id: str
    successor_owner_id: str | None
    reassigned_obligation_keys: tuple[str, ...]
    reassigned_recheck_ids: tuple[str, ...]
    orphaned_alert_keys: tuple[str, ...]


class ObligationClosureLedger:
    """Tracks `owed -> closed` obligation receipts, stale-verdict recheck debt, and owner handoffs."""

    def __init__(
        self,
        *,
        staleness_horizons_seconds: Mapping[str, float] | None = None,
        default_horizon_seconds: float = 86400.0 * 7,
        require_owner_match: bool = True,
    ) -> None:
        if default_horizon_seconds <= 0:
            raise ValueError("default_horizon_seconds must be > 0")
        self.default_horizon_seconds = float(default_horizon_seconds)
        self.require_owner_match = bool(require_owner_match)
        merged = dict(_DEFAULT_STALENESS_HORIZONS)
        if staleness_horizons_seconds:
            for k, v in staleness_horizons_seconds.items():
                if float(v) <= 0:
                    raise ValueError(f"staleness horizon for {k!r} must be > 0")
                merged[str(k).strip().lower()] = float(v)
        self._horizons = merged

        self._obligations: dict[str, ObligationRecord] = {}
        self._close_receipts: list[ObligationClosureReceipt] = []
        self._rechecks: dict[str, RecheckObligation] = {}

    @property
    def close_receipts(self) -> tuple[ObligationClosureReceipt, ...]:
        return tuple(self._close_receipts)

    def get_obligation(self, obligation_key: str) -> ObligationRecord | None:
        return self._obligations.get(obligation_key)

    def get_recheck(self, recheck_id: str) -> RecheckObligation | None:
        return self._rechecks.get(recheck_id)

    def list_open_rechecks(self, *, tenant_id: str | None = None) -> tuple[RecheckObligation, ...]:
        return tuple(
            r
            for r in self._rechecks.values()
            if not r.cleared and (tenant_id is None or r.tenant_id == tenant_id)
        )

    def create_obligation(
        self,
        obligation_key: str,
        *,
        tenant_id: str,
        item_id: str,
        owner_id: str,
        expected_artifact_id: str,
        owed_to: str = "governance",
        verdict_class: str = "verification",
        staleness_horizon_seconds: float | None = None,
        deadline: datetime | None = None,
        created_at: datetime | None = None,
    ) -> ObligationRecord:
        """Create a named `owed` obligation keyed by `obligation_key`."""
        ob_key = (obligation_key or "").strip()
        t_id = (tenant_id or "").strip()
        i_id = (item_id or "").strip()
        ow_id = (owner_id or "").strip()
        exp_art = (expected_artifact_id or "").strip()
        if not ob_key or not t_id or not i_id or not ow_id or not exp_art:
            raise ValueError(
                "obligation_key, tenant_id, item_id, owner_id, and expected_artifact_id must be non-empty"
            )
        if ob_key in self._obligations:
            raise ValueError(f"obligation_key {ob_key!r} already exists")

        ts = created_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        dl: datetime | None = None
        if deadline is not None:
            dl = deadline if deadline.tzinfo is not None else deadline.replace(tzinfo=UTC)

        v_cls = (verdict_class or "verification").strip().lower() or "verification"
        horizon = (
            float(staleness_horizon_seconds)
            if staleness_horizon_seconds is not None
            else self._horizons.get(v_cls, self.default_horizon_seconds)
        )
        if horizon <= 0:
            raise ValueError("staleness_horizon_seconds must be > 0")

        rec = ObligationRecord(
            obligation_key=ob_key,
            tenant_id=t_id,
            item_id=i_id,
            owner_id=ow_id,
            owed_to=(owed_to or "governance").strip() or "governance",
            expected_artifact_id=exp_art,
            verdict_class=v_cls,
            staleness_horizon_seconds=horizon,
            created_at=ts,
            deadline=dl,
            status="owed",
        )
        self._obligations[ob_key] = rec
        return rec

    def close_obligation(
        self,
        obligation_key: str,
        *,
        closer_id: str,
        attested_artifact_id: str,
        method: str = "artifact_verification",
        closed_at: datetime | None = None,
    ) -> ObligationClosureReceipt:
        """Attempt to close `obligation_key` with an append-only artifact receipt."""
        ob = self._obligations.get(obligation_key)
        if ob is None:
            raise KeyError(f"Unknown obligation_key {obligation_key!r}")

        ts = closed_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        norm_closer = (closer_id or "").strip()
        norm_art = (attested_artifact_id or "").strip()
        norm_method = (method or "artifact_verification").strip().lower()

        flagged = ""
        if norm_method in _HEARTBEAT_METHODS or norm_art != ob.expected_artifact_id:
            flagged = "reachability_as_completion"
        elif self.require_owner_match and norm_closer != ob.owner_id:
            flagged = "unauthorized_closer"

        valid = flagged == ""
        receipt = ObligationClosureReceipt(
            receipt_id=f"ocr-{uuid4().hex[:12]}",
            obligation_key=obligation_key,
            closer_id=norm_closer,
            attested_artifact_id=norm_art,
            expected_artifact_id=ob.expected_artifact_id,
            method=norm_method,
            is_valid_closure=valid,
            flagged_reason=flagged,
            closed_at=ts,
        )
        self._close_receipts.append(receipt)

        if valid:
            self._obligations[obligation_key] = replace(
                ob,
                status="closed",
                closed_at=ts,
            )
        elif flagged == "reachability_as_completion" and ob.status == "owed":
            self._obligations[obligation_key] = replace(
                ob,
                status="reachability_as_completion",
            )
        return receipt

    def scan_and_file_recheck_debt(
        self,
        *,
        now: datetime | None = None,
        tenant_id: str | None = None,
    ) -> tuple[RecheckObligation, ...]:
        """Scan closed verdicts past their staleness horizon and file `RecheckObligation` debt."""
        ts_now = now or datetime.now(UTC)
        if ts_now.tzinfo is None:
            ts_now = ts_now.replace(tzinfo=UTC)

        open_parent_keys = {
            r.parent_obligation_key for r in self._rechecks.values() if not r.cleared
        }
        newly_filed: list[RecheckObligation] = []

        for ob_key, ob in list(self._obligations.items()):
            if tenant_id is not None and ob.tenant_id != tenant_id:
                continue
            if ob.closed_at is None or ob_key in open_parent_keys:
                continue
            age_s = max(0.0, (ts_now - ob.closed_at).total_seconds())
            if age_s <= ob.staleness_horizon_seconds:
                continue

            ratio = round(age_s / ob.staleness_horizon_seconds, 6)
            rc_id = f"rc-{ob_key}-{len(self._rechecks) + 1}"
            recheck = RecheckObligation(
                recheck_id=rc_id,
                parent_obligation_key=ob_key,
                tenant_id=ob.tenant_id,
                item_id=ob.item_id,
                owner_id=ob.owner_id,
                original_verdict_at=ob.closed_at,
                filed_at=ts_now,
                age_over_horizon_ratio=ratio,
                cleared=False,
            )
            self._rechecks[rc_id] = recheck
            self._obligations[ob_key] = replace(ob, status="recheck_due")
            newly_filed.append(recheck)

        return tuple(newly_filed)

    def clear_recheck_debt(
        self,
        recheck_id: str,
        *,
        closer_id: str,
        new_artifact_id: str,
        cleared_at: datetime | None = None,
    ) -> RecheckObligation:
        """Clear an open `RecheckObligation` and re-stamp the parent obligation verdict."""
        rc = self._rechecks.get(recheck_id)
        if rc is None:
            raise KeyError(f"Unknown recheck_id {recheck_id!r}")
        ob = self._obligations[rc.parent_obligation_key]
        norm_closer = (closer_id or "").strip()
        norm_art = (new_artifact_id or "").strip()
        if not norm_art:
            raise ValueError("new_artifact_id must be non-empty")
        if self.require_owner_match and norm_closer != rc.owner_id:
            raise PermissionError(
                f"Closer {norm_closer!r} does not match recheck owner {rc.owner_id!r}"
            )

        ts = cleared_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        cleared_rc = replace(
            rc,
            cleared=True,
            cleared_at=ts,
            clearing_artifact_id=norm_art,
        )
        self._rechecks[recheck_id] = cleared_rc
        self._obligations[ob.obligation_key] = replace(
            ob,
            expected_artifact_id=norm_art,
            status="closed",
            closed_at=ts,
        )
        self._close_receipts.append(
            ObligationClosureReceipt(
                receipt_id=f"ocr-{uuid4().hex[:12]}",
                obligation_key=ob.obligation_key,
                closer_id=norm_closer,
                attested_artifact_id=norm_art,
                expected_artifact_id=norm_art,
                method="recheck_verification",
                is_valid_closure=True,
                flagged_reason="",
                closed_at=ts,
            )
        )
        return cleared_rc

    def compute_recall_confidence_multiplier(
        self,
        item_id: str,
        *,
        now: datetime | None = None,
    ) -> float:
        """Compute `0.5 ** excess_horizons` confidence decay when verdict debt is stale."""
        ts_now = now or datetime.now(UTC)
        if ts_now.tzinfo is None:
            ts_now = ts_now.replace(tzinfo=UTC)

        matching = [ob for ob in self._obligations.values() if ob.item_id == item_id]
        if not matching:
            return 1.0

        multipliers: list[float] = []
        for ob in matching:
            if ob.closed_at is None:
                # Never validly closed -> half confidence penalty
                multipliers.append(0.5)
                continue
            age_s = max(0.0, (ts_now - ob.closed_at).total_seconds())
            if age_s <= ob.staleness_horizon_seconds:
                multipliers.append(1.0)
            else:
                excess = (age_s - ob.staleness_horizon_seconds) / ob.staleness_horizon_seconds
                multipliers.append(round(0.5**excess, 6))
        return min(multipliers)

    def retire_owner(
        self,
        retired_owner_id: str,
        *,
        successor_owner_id: str | None = None,
    ) -> OwnerRetirementReport:
        """Reassign open obligations & recheck debt on owner retirement, or alert loudly."""
        retired = (retired_owner_id or "").strip()
        if not retired:
            raise ValueError("retired_owner_id must be non-empty")
        successor = (successor_owner_id or "").strip() or None

        reassigned_obs: list[str] = []
        reassigned_rcs: list[str] = []
        orphaned_alerts: list[str] = []

        for ob_key, ob in list(self._obligations.items()):
            if ob.owner_id != retired:
                continue
            # Closed obligations with no open recheck debt remain historical records,
            # EXCEPT we still re-home future recheck ownership if successor is named!
            is_open = ob.status != "closed"
            if successor is not None:
                self._obligations[ob_key] = replace(
                    ob,
                    owner_id=successor,
                    reassigned_from=(*ob.reassigned_from, retired),
                    status="owed" if ob.status == "orphaned_unassigned" else ob.status,
                )
                if is_open:
                    reassigned_obs.append(ob_key)
            elif is_open:
                self._obligations[ob_key] = replace(ob, status="orphaned_unassigned")
                orphaned_alerts.append(ob_key)

        for rc_id, rc in list(self._rechecks.items()):
            if rc.owner_id != retired or rc.cleared:
                continue
            if successor is not None:
                self._rechecks[rc_id] = replace(rc, owner_id=successor)
                reassigned_rcs.append(rc_id)
            else:
                if rc.parent_obligation_key not in orphaned_alerts:
                    orphaned_alerts.append(rc.parent_obligation_key)

        return OwnerRetirementReport(
            retired_owner_id=retired,
            successor_owner_id=successor,
            reassigned_obligation_keys=tuple(sorted(reassigned_obs)),
            reassigned_recheck_ids=tuple(sorted(reassigned_rcs)),
            orphaned_alert_keys=tuple(sorted(orphaned_alerts)),
        )
