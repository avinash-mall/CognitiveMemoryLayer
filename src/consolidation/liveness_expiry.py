"""Liveness Expiry for Change-Only State Streams: silence never reads as healthy.

Change-only worker and consolidation state streams emit events only on transitions, making
a stalled consolidator, dead heartbeat loop, or hung forgetting worker indistinguishable from
a healthy idle one unless every liveness claim carries an explicit ``liveness_expiry_at``:
1. Work-loop-bound leases: attaches ``(last_heartbeat_at, liveness_expiry_at, state_seq)``
   computed at emit/renewal time, never synthesized at read time.
2. No sidecar/proxy spoofing: only the registered ``owner_worker_id`` executing the work loop
   can extend ``liveness_expiry_at``; proxy/sidecar pings are rejected with ``proxy_heartbeat``.
3. Read-time downgrade: once ``now > liveness_expiry_at + clock_skew_tolerance``, status
   resolves automatically to ``stale_unknown`` (never ``healthy`` or ``idle``) and surfaces
   expired streams as consolidation debt items.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

STATE_HEALTHY = "healthy"
STATE_IDLE = "idle"
STATE_CONSOLIDATED = "consolidated"
STATE_AWAITING_REVIEW = "awaiting_review"
STATE_STOPPED = "stopped"
STATE_STALE_UNKNOWN = "stale_unknown"

VALID_EMITTED_STATES: frozenset[str] = frozenset(
    {
        STATE_HEALTHY,
        STATE_IDLE,
        STATE_CONSOLIDATED,
        STATE_AWAITING_REVIEW,
        STATE_STOPPED,
    }
)

GATE_HEALTHY_STATES: frozenset[str] = frozenset(
    {
        STATE_HEALTHY,
        STATE_IDLE,
        STATE_CONSOLIDATED,
    }
)

TAG_WORKER_RENEWED = "worker_renewed"
TAG_PROXY_HEARTBEAT = "proxy_heartbeat"


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class StreamLivenessLease:
    """Immutable snapshot of a change-only state stream's worker-renewed liveness lease."""

    stream_id: str
    owner_worker_id: str
    emitted_state: str
    state_seq: int
    last_heartbeat_at: datetime
    liveness_expiry_at: datetime
    ttl_seconds: float
    progress_detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "owner_worker_id": self.owner_worker_id,
            "emitted_state": self.emitted_state,
            "state_seq": self.state_seq,
            "last_heartbeat_at": self.last_heartbeat_at.isoformat(),
            "liveness_expiry_at": self.liveness_expiry_at.isoformat(),
            "ttl_seconds": self.ttl_seconds,
            "progress_detail": self.progress_detail,
        }


@dataclass(frozen=True)
class ProxyRenewalRejection:
    """Audit record when a sidecar or mismatched worker attempts to renew a stream's lease."""

    stream_id: str
    expected_owner_id: str
    caller_worker_id: str
    tag: str
    reason: str
    attempted_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "expected_owner_id": self.expected_owner_id,
            "caller_worker_id": self.caller_worker_id,
            "tag": self.tag,
            "reason": self.reason,
            "attempted_at": self.attempted_at.isoformat(),
        }


@dataclass(frozen=True)
class LivenessRenewalOutcome:
    """Result of a stream liveness emit or renewal attempt."""

    accepted: bool
    tag: str
    lease: StreamLivenessLease | None
    rejection: ProxyRenewalRejection | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "tag": self.tag,
            "lease": self.lease.to_dict() if self.lease is not None else None,
            "rejection": self.rejection.to_dict() if self.rejection is not None else None,
        }


@dataclass(frozen=True)
class LivenessReadVerdict:
    """Read-time resolved health state for a change-only state stream."""

    stream_id: str
    effective_state: str
    emitted_state: str | None
    state_seq: int
    is_expired: bool
    is_healthy_for_gate: bool
    last_heartbeat_at: datetime | None
    liveness_expiry_at: datetime | None
    seconds_until_expiry: float
    owner_worker_id: str | None = None
    progress_detail: str = ""
    degradation_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "effective_state": self.effective_state,
            "emitted_state": self.emitted_state,
            "state_seq": self.state_seq,
            "is_expired": self.is_expired,
            "is_healthy_for_gate": self.is_healthy_for_gate,
            "last_heartbeat_at": (
                self.last_heartbeat_at.isoformat() if self.last_heartbeat_at is not None else None
            ),
            "liveness_expiry_at": (
                self.liveness_expiry_at.isoformat() if self.liveness_expiry_at is not None else None
            ),
            "seconds_until_expiry": round(self.seconds_until_expiry, 4),
            "owner_worker_id": self.owner_worker_id,
            "progress_detail": self.progress_detail,
            "degradation_reason": self.degradation_reason,
        }


class StreamLivenessMonitor:
    """Attaches expiring liveness leases to change-only worker state streams."""

    def __init__(
        self,
        *,
        default_ttl_seconds: float = 900.0,
        clock_skew_tolerance_seconds: float = 2.0,
        min_renewal_interval_seconds: float = 0.0,
    ) -> None:
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive")
        self.default_ttl_seconds = float(default_ttl_seconds)
        self.clock_skew_tolerance_seconds = max(0.0, float(clock_skew_tolerance_seconds))
        self.min_renewal_interval_seconds = max(0.0, float(min_renewal_interval_seconds))

        self._leases: dict[str, StreamLivenessLease] = {}
        self._owners: dict[str, str] = {}
        self._rejections: list[ProxyRenewalRejection] = []

    @property
    def rejections(self) -> tuple[ProxyRenewalRejection, ...]:
        return tuple(self._rejections)

    def register_stream(
        self,
        stream_id: str,
        owner_worker_id: str,
        *,
        initial_state: str = STATE_IDLE,
        ttl_seconds: float | None = None,
        now: datetime | None = None,
        progress_detail: str = "registered",
    ) -> StreamLivenessLease:
        """Bind ``stream_id`` to ``owner_worker_id`` and emit its initial expiring lease."""
        s_id = stream_id.strip()
        w_id = owner_worker_id.strip()
        if not s_id or not w_id:
            raise ValueError("stream_id and owner_worker_id must be non-empty")
        state = initial_state.strip().lower()
        if state not in VALID_EMITTED_STATES:
            raise ValueError(f"Unsupported liveness state: {initial_state!r}")

        ref_now = _ensure_utc(now or datetime.now(UTC))
        eff_ttl = self.default_ttl_seconds if ttl_seconds is None else max(0.1, float(ttl_seconds))
        prev = self._leases.get(s_id)
        next_seq = (prev.state_seq + 1) if prev is not None else 1

        self._owners[s_id] = w_id
        lease = StreamLivenessLease(
            stream_id=s_id,
            owner_worker_id=w_id,
            emitted_state=state,
            state_seq=next_seq,
            last_heartbeat_at=ref_now,
            liveness_expiry_at=ref_now + timedelta(seconds=eff_ttl),
            ttl_seconds=eff_ttl,
            progress_detail=progress_detail,
        )
        self._leases[s_id] = lease
        return lease

    def renew(
        self,
        stream_id: str,
        *,
        caller_worker_id: str,
        state: str | None = None,
        ttl_seconds: float | None = None,
        is_proxy: bool = False,
        progress_detail: str = "",
        now: datetime | None = None,
    ) -> LivenessRenewalOutcome:
        """Extend ``liveness_expiry_at`` from the owning work loop; reject proxy/sidecar pings."""
        s_id = stream_id.strip()
        caller = caller_worker_id.strip()
        ref_now = _ensure_utc(now or datetime.now(UTC))

        expected_owner = self._owners.get(s_id)
        current_lease = self._leases.get(s_id)

        if is_proxy or (expected_owner is not None and caller != expected_owner):
            reason = (
                "sidecar_or_proxy_renewal_forbidden"
                if is_proxy
                else f"worker_owner_mismatch:expected={expected_owner},got={caller}"
            )
            rej = ProxyRenewalRejection(
                stream_id=s_id,
                expected_owner_id=expected_owner or "unregistered",
                caller_worker_id=caller or "anonymous_proxy",
                tag=TAG_PROXY_HEARTBEAT,
                reason=reason,
                attempted_at=ref_now,
            )
            self._rejections.append(rej)
            return LivenessRenewalOutcome(
                accepted=False,
                tag=TAG_PROXY_HEARTBEAT,
                lease=current_lease,
                rejection=rej,
            )

        if current_lease is None:
            lease = self.register_stream(
                s_id,
                caller,
                initial_state=state or STATE_HEALTHY,
                ttl_seconds=ttl_seconds,
                now=ref_now,
                progress_detail=progress_detail or "initial_heartbeat",
            )
            return LivenessRenewalOutcome(accepted=True, tag=TAG_WORKER_RENEWED, lease=lease)

        eff_state = state.strip().lower() if state is not None else current_lease.emitted_state
        if eff_state not in VALID_EMITTED_STATES:
            raise ValueError(f"Unsupported liveness state: {state!r}")

        # Optional storm throttle when state unchanged within min_renewal_interval_seconds
        if (
            self.min_renewal_interval_seconds > 0.0
            and eff_state == current_lease.emitted_state
            and (ref_now - current_lease.last_heartbeat_at).total_seconds()
            < self.min_renewal_interval_seconds
        ):
            return LivenessRenewalOutcome(
                accepted=True,
                tag="throttled_noop",
                lease=current_lease,
            )

        eff_ttl = current_lease.ttl_seconds if ttl_seconds is None else max(0.1, float(ttl_seconds))
        updated = StreamLivenessLease(
            stream_id=s_id,
            owner_worker_id=current_lease.owner_worker_id,
            emitted_state=eff_state,
            state_seq=current_lease.state_seq + 1,
            last_heartbeat_at=ref_now,
            liveness_expiry_at=ref_now + timedelta(seconds=eff_ttl),
            ttl_seconds=eff_ttl,
            progress_detail=progress_detail or current_lease.progress_detail,
        )
        self._leases[s_id] = updated
        return LivenessRenewalOutcome(accepted=True, tag=TAG_WORKER_RENEWED, lease=updated)

    def read_status(
        self,
        stream_id: str,
        *,
        now: datetime | None = None,
    ) -> LivenessReadVerdict:
        """Resolve stream health at read time, degrading expired leases to ``stale_unknown``."""
        s_id = stream_id.strip()
        ref_now = _ensure_utc(now or datetime.now(UTC))
        lease = self._leases.get(s_id)

        if lease is None:
            return LivenessReadVerdict(
                stream_id=s_id,
                effective_state=STATE_STALE_UNKNOWN,
                emitted_state=None,
                state_seq=0,
                is_expired=True,
                is_healthy_for_gate=False,
                last_heartbeat_at=None,
                liveness_expiry_at=None,
                seconds_until_expiry=0.0,
                degradation_reason="never_emitted",
            )

        deadline_with_skew = lease.liveness_expiry_at + timedelta(
            seconds=self.clock_skew_tolerance_seconds
        )
        remaining = (lease.liveness_expiry_at - ref_now).total_seconds()

        if ref_now > deadline_with_skew:
            return LivenessReadVerdict(
                stream_id=s_id,
                effective_state=STATE_STALE_UNKNOWN,
                emitted_state=lease.emitted_state,
                state_seq=lease.state_seq,
                is_expired=True,
                is_healthy_for_gate=False,
                last_heartbeat_at=lease.last_heartbeat_at,
                liveness_expiry_at=lease.liveness_expiry_at,
                seconds_until_expiry=remaining,
                owner_worker_id=lease.owner_worker_id,
                progress_detail=lease.progress_detail,
                degradation_reason="liveness_lease_expired",
            )

        return LivenessReadVerdict(
            stream_id=s_id,
            effective_state=lease.emitted_state,
            emitted_state=lease.emitted_state,
            state_seq=lease.state_seq,
            is_expired=False,
            is_healthy_for_gate=lease.emitted_state in GATE_HEALTHY_STATES,
            last_heartbeat_at=lease.last_heartbeat_at,
            liveness_expiry_at=lease.liveness_expiry_at,
            seconds_until_expiry=remaining,
            owner_worker_id=lease.owner_worker_id,
            progress_detail=lease.progress_detail,
            degradation_reason=None,
        )

    def collect_expired_stream_debt(
        self,
        *,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Surface expired liveness claims as consolidation debt items instead of skipping silently."""
        ref_now = _ensure_utc(now or datetime.now(UTC))
        debt_items: list[dict[str, Any]] = []
        for s_id in sorted(self._leases):
            verdict = self.read_status(s_id, now=ref_now)
            if verdict.is_expired:
                debt_items.append(
                    {
                        "stream_id": s_id,
                        "owner_worker_id": verdict.owner_worker_id,
                        "last_emitted_state": verdict.emitted_state,
                        "effective_state": STATE_STALE_UNKNOWN,
                        "state_seq": verdict.state_seq,
                        "expired_seconds": round(abs(min(0.0, verdict.seconds_until_expiry)), 4),
                        "debt_reason": verdict.degradation_reason or "liveness_lease_expired",
                    }
                )
        return debt_items
