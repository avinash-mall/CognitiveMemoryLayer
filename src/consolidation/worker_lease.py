"""Lease-enforced consolidation write sink with partition-safe false-death handling.

Closes unintentional worker death (OOM-kill, container eviction, network partition)
where explicit cancel/generation-bump events never fire:
1. Renewable monotonic fencing leases `(worker_id, lease_epoch, expires_at)` per tenant.
2. Apply-time commit fencing: partitioned/resumed zombie workers carrying a superseded
   `lease_epoch` are fenced out at commit time without mutating active worker state.
3. Partition-safe grace window: on missed renewal within `grace_period_seconds`, consults
   an optional `liveness_authority` (`"alive" | "dead" | "unreachable"`). Unreachable
   quorum parks writes in a quarantine buffer instead of killing live work or blindly
   committing zombie writes.
4. Zero-overhead single-process embedded mode (`embedded_mode=True`).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

LivenessAuthorityFn = Callable[[str, str], str]


class LeaseConflictError(RuntimeError):
    """Raised when a worker attempts to seize an unexpired lease held by another worker."""


@dataclass(frozen=True)
class WorkerLease:
    """Monotonic fencing lease issued to a consolidation worker."""

    tenant_id: str
    worker_id: str
    lease_epoch: int
    acquired_at: datetime
    expires_at: datetime
    grace_until: datetime
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "worker_id": self.worker_id,
            "lease_epoch": self.lease_epoch,
            "acquired_at": self.acquired_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "grace_until": self.grace_until.isoformat(),
            "status": self.status,
        }


@dataclass(frozen=True)
class LeaseWriteReceipt:
    """Apply-time verdict receipt emitted by the lease-enforced memory write sink."""

    receipt_id: str
    tenant_id: str
    worker_id: str
    attempted_epoch: int
    active_epoch: int
    allowed: bool
    decision: str
    operation: str
    reason: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "worker_id": self.worker_id,
            "attempted_epoch": self.attempted_epoch,
            "active_epoch": self.active_epoch,
            "allowed": self.allowed,
            "decision": self.decision,
            "operation": self.operation,
            "reason": self.reason,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class QuarantinedLeaseWrite:
    """Write parked during a control-plane / liveness-authority partition."""

    quarantine_id: str
    tenant_id: str
    worker_id: str
    lease_epoch: int
    operation: str
    payload: Any
    parked_at: datetime


@dataclass(frozen=True)
class LeaseRenewalResult:
    """Result of a worker lease renewal request."""

    renewed: bool
    lease: WorkerLease | None
    reason: str


class ConsolidationWorkerLeaseRegistry:
    """Manages renewable monotonic worker leases and apply-time sink fencing."""

    def __init__(
        self,
        *,
        embedded_mode: bool = False,
        default_ttl_seconds: float = 30.0,
        grace_period_seconds: float = 10.0,
        liveness_authority: LivenessAuthorityFn | None = None,
    ) -> None:
        self.embedded_mode = bool(embedded_mode)
        self.default_ttl_seconds = max(1.0, float(default_ttl_seconds))
        self.grace_period_seconds = max(0.0, float(grace_period_seconds))
        self.liveness_authority = liveness_authority

        self._lock = threading.RLock()
        self._monotonic_epochs: dict[str, int] = {}
        self._active_leases: dict[str, WorkerLease] = {}
        self._quarantine: list[QuarantinedLeaseWrite] = []
        self._receipts: list[LeaseWriteReceipt] = []

    @property
    def receipts(self) -> tuple[LeaseWriteReceipt, ...]:
        with self._lock:
            return tuple(self._receipts)

    @property
    def quarantined_writes(self) -> tuple[QuarantinedLeaseWrite, ...]:
        with self._lock:
            return tuple(self._quarantine)

    def current_lease(self, tenant_id: str = "global") -> WorkerLease | None:
        if self.embedded_mode:
            return None
        with self._lock:
            return self._active_leases.get(tenant_id or "global")

    def acquire_lease(
        self,
        tenant_id: str,
        worker_id: str,
        *,
        ttl_seconds: float | None = None,
        force_takeover: bool = False,
        now: datetime | None = None,
    ) -> WorkerLease:
        """Acquire or take over a tenant consolidation lease with a strictly higher epoch."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        w_id = (worker_id or "").strip() or "embedded-worker"

        if self.embedded_mode:
            far_future = eval_now + timedelta(days=3650)
            return WorkerLease(
                tenant_id=t_key,
                worker_id=w_id,
                lease_epoch=0,
                acquired_at=eval_now,
                expires_at=far_future,
                grace_until=far_future,
                status="embedded_bypass",
            )

        ttl = max(1.0, float(ttl_seconds)) if ttl_seconds is not None else self.default_ttl_seconds
        with self._lock:
            current = self._active_leases.get(t_key)
            if current is not None and not force_takeover and current.worker_id != w_id:
                if eval_now <= current.expires_at:
                    raise LeaseConflictError(
                        f"Lease for tenant={t_key!r} is actively held by worker={current.worker_id!r} "
                        f"at epoch={current.lease_epoch} until {current.expires_at.isoformat()}"
                    )
                if eval_now <= current.grace_until and self.liveness_authority is not None:
                    probe = (
                        str(self.liveness_authority(t_key, current.worker_id) or "").strip().lower()
                    )
                    if probe == "alive":
                        raise LeaseConflictError(
                            f"Lease for tenant={t_key!r} is in grace window and liveness authority "
                            f"confirmed worker={current.worker_id!r} is still alive"
                        )

            next_epoch = self._monotonic_epochs.get(t_key, 0) + 1
            self._monotonic_epochs[t_key] = next_epoch
            expires_at = eval_now + timedelta(seconds=ttl)
            grace_until = expires_at + timedelta(seconds=self.grace_period_seconds)
            lease = WorkerLease(
                tenant_id=t_key,
                worker_id=w_id,
                lease_epoch=next_epoch,
                acquired_at=eval_now,
                expires_at=expires_at,
                grace_until=grace_until,
                status="active",
            )
            self._active_leases[t_key] = lease
            # Any quarantined writes from older epochs on this tenant are superseded by takeover
            self._quarantine = [
                q
                for q in self._quarantine
                if not (q.tenant_id == t_key and q.lease_epoch < next_epoch)
            ]
            return lease

    def renew_lease(
        self,
        tenant_id: str,
        worker_id: str,
        lease_epoch: int,
        *,
        ttl_seconds: float | None = None,
        now: datetime | None = None,
    ) -> LeaseRenewalResult:
        """Renew an existing worker lease; rejects superseded epochs after takeover."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        w_id = (worker_id or "").strip()

        if self.embedded_mode:
            far_future = eval_now + timedelta(days=3650)
            return LeaseRenewalResult(
                renewed=True,
                lease=WorkerLease(
                    tenant_id=t_key,
                    worker_id=w_id or "embedded-worker",
                    lease_epoch=0,
                    acquired_at=eval_now,
                    expires_at=far_future,
                    grace_until=far_future,
                    status="embedded_bypass",
                ),
                reason="embedded_mode_bypass",
            )

        ttl = max(1.0, float(ttl_seconds)) if ttl_seconds is not None else self.default_ttl_seconds
        with self._lock:
            current = self._active_leases.get(t_key)
            if current is None:
                return LeaseRenewalResult(
                    renewed=False,
                    lease=None,
                    reason="no_active_lease",
                )
            if int(lease_epoch) != current.lease_epoch or current.worker_id != w_id:
                return LeaseRenewalResult(
                    renewed=False,
                    lease=None,
                    reason=(
                        f"fenced_superseded_epoch: attempted=({w_id}, {lease_epoch}), "
                        f"active=({current.worker_id}, {current.lease_epoch})"
                    ),
                )
            if eval_now > current.grace_until:
                return LeaseRenewalResult(
                    renewed=False,
                    lease=None,
                    reason="lease_expired_past_grace",
                )
            if eval_now > current.expires_at and self.liveness_authority is not None:
                probe = str(self.liveness_authority(t_key, w_id) or "").strip().lower()
                if probe == "dead":
                    return LeaseRenewalResult(
                        renewed=False,
                        lease=None,
                        reason="liveness_authority_reported_dead",
                    )

            expires_at = eval_now + timedelta(seconds=ttl)
            grace_until = expires_at + timedelta(seconds=self.grace_period_seconds)
            renewed_lease = WorkerLease(
                tenant_id=t_key,
                worker_id=w_id,
                lease_epoch=current.lease_epoch,
                acquired_at=current.acquired_at,
                expires_at=expires_at,
                grace_until=grace_until,
                status="active",
            )
            self._active_leases[t_key] = renewed_lease
            return LeaseRenewalResult(
                renewed=True,
                lease=renewed_lease,
                reason="renewed",
            )

    def validate_write_commit(
        self,
        tenant_id: str,
        worker_id: str,
        lease_epoch: int,
        *,
        operation: str = "consolidation_commit",
        payload: Any = None,
        now: datetime | None = None,
    ) -> LeaseWriteReceipt:
        """Validate worker lease at write-sink apply time with partition-safe grace handling."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        w_id = (worker_id or "").strip()

        if self.embedded_mode:
            return LeaseWriteReceipt(
                receipt_id=f"lwr-{uuid4().hex[:10]}",
                tenant_id=t_key,
                worker_id=w_id or "embedded-worker",
                attempted_epoch=int(lease_epoch),
                active_epoch=0,
                allowed=True,
                decision="embedded_bypass",
                operation=operation,
                reason="Single-process embedded mode skips distributed lease overhead",
                timestamp=eval_now,
            )

        with self._lock:
            current = self._active_leases.get(t_key)
            active_epoch = current.lease_epoch if current is not None else 0

            if current is None:
                receipt = LeaseWriteReceipt(
                    receipt_id=f"lwr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=w_id,
                    attempted_epoch=int(lease_epoch),
                    active_epoch=0,
                    allowed=False,
                    decision="rejected_no_lease",
                    operation=operation,
                    reason="No active worker lease registered for tenant",
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            if int(lease_epoch) != current.lease_epoch or w_id != current.worker_id:
                receipt = LeaseWriteReceipt(
                    receipt_id=f"lwr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=w_id,
                    attempted_epoch=int(lease_epoch),
                    active_epoch=active_epoch,
                    allowed=False,
                    decision="fenced_superseded_epoch",
                    operation=operation,
                    reason=(
                        f"Partitioned/zombie worker ({w_id!r}, epoch={lease_epoch}) fenced out by "
                        f"active holder ({current.worker_id!r}, epoch={current.lease_epoch})"
                    ),
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            if eval_now <= current.expires_at:
                receipt = LeaseWriteReceipt(
                    receipt_id=f"lwr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=w_id,
                    attempted_epoch=int(lease_epoch),
                    active_epoch=active_epoch,
                    allowed=True,
                    decision="committed",
                    operation=operation,
                    reason="Active unexpired worker lease verified at commit sink",
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            # Inside partition-safe grace window after missed renewal
            if eval_now <= current.grace_until and self.liveness_authority is not None:
                probe = str(self.liveness_authority(t_key, w_id) or "").strip().lower()
                if probe == "alive":
                    receipt = LeaseWriteReceipt(
                        receipt_id=f"lwr-{uuid4().hex[:10]}",
                        tenant_id=t_key,
                        worker_id=w_id,
                        attempted_epoch=int(lease_epoch),
                        active_epoch=active_epoch,
                        allowed=True,
                        decision="committed_in_grace",
                        operation=operation,
                        reason="Liveness authority confirmed worker alive during grace window",
                        timestamp=eval_now,
                    )
                    self._receipts.append(receipt)
                    return receipt

                if probe == "unreachable":
                    self._quarantine.append(
                        QuarantinedLeaseWrite(
                            quarantine_id=f"qlw-{uuid4().hex[:10]}",
                            tenant_id=t_key,
                            worker_id=w_id,
                            lease_epoch=int(lease_epoch),
                            operation=operation,
                            payload=payload,
                            parked_at=eval_now,
                        )
                    )
                    receipt = LeaseWriteReceipt(
                        receipt_id=f"lwr-{uuid4().hex[:10]}",
                        tenant_id=t_key,
                        worker_id=w_id,
                        attempted_epoch=int(lease_epoch),
                        active_epoch=active_epoch,
                        allowed=False,
                        decision="quarantined_partition",
                        operation=operation,
                        reason="Liveness authority unreachable during grace window; write parked",
                        timestamp=eval_now,
                    )
                    self._receipts.append(receipt)
                    return receipt

            receipt = LeaseWriteReceipt(
                receipt_id=f"lwr-{uuid4().hex[:10]}",
                tenant_id=t_key,
                worker_id=w_id,
                attempted_epoch=int(lease_epoch),
                active_epoch=active_epoch,
                allowed=False,
                decision="rejected_expired_lease",
                operation=operation,
                reason=f"Worker lease expired at {current.expires_at.isoformat()} without renewal",
                timestamp=eval_now,
            )
            self._receipts.append(receipt)
            return receipt

    def promote_quarantined_for_active_lease(
        self,
        tenant_id: str,
        *,
        now: datetime | None = None,
    ) -> list[QuarantinedLeaseWrite]:
        """Promote parked writes once partition heals and the same epoch renews its lease."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        with self._lock:
            current = self._active_leases.get(t_key)
            if current is None or eval_now > current.expires_at:
                return []
            promoted: list[QuarantinedLeaseWrite] = []
            remaining: list[QuarantinedLeaseWrite] = []
            for item in self._quarantine:
                if (
                    item.tenant_id == t_key
                    and item.lease_epoch == current.lease_epoch
                    and item.worker_id == current.worker_id
                ):
                    promoted.append(item)
                else:
                    remaining.append(item)
            self._quarantine = remaining
            return promoted
