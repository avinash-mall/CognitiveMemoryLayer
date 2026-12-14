"""Never-Said-No Check Telemetry: rolling verdict counters, reason-graded falsification probes, and silent-green demotion.

Tracks rolling `(pass_count, reject_count, abstain_count, last_negative_ts)` per
`(check_id, config_fingerprint)` across CML gates (`WriteGate`, `CA1RealityMonitor`,
intrinsic controllers), executes commitment-seeded negative-control falsification
probes with reason-grading and mandatory `restored_at` stamps, schedules re-breaks
by red-flip evidence age, and demotes `silent_green` or failed-probe guards to
advisory/unverified authority.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_PASS_VERDICTS: frozenset[str] = frozenset(
    {"pass", "passed", "allow", "allowed", "store", "stored", "supported", "green", "ok"}
)
_REJECT_VERDICTS: frozenset[str] = frozenset(
    {
        "reject",
        "rejected",
        "fail",
        "failed",
        "block",
        "blocked",
        "skip",
        "skipped",
        "deny",
        "denied",
        "red",
        "unsupported_premise",
        "speaker_swap",
    }
)
_ABSTAIN_VERDICTS: frozenset[str] = frozenset(
    {"abstain", "abstained", "defer", "deferred", "uncertain", "insufficient_evidence"}
)


def normalize_guard_verdict(raw_verdict: str) -> str:
    """Normalize gate-specific decision labels into `'pass'`, `'reject'`, or `'abstain'`."""
    v = (raw_verdict or "").strip().lower()
    if v in _REJECT_VERDICTS:
        return "reject"
    if v in _ABSTAIN_VERDICTS:
        return "abstain"
    if v in _PASS_VERDICTS:
        return "pass"
    raise ValueError(f"Unrecognized guard verdict: {raw_verdict!r}")


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class FalsificationProbeSpec:
    """Commitment-seeded negative-control probe with expected rejection reason."""

    probe_id: str
    check_id: str
    seeded_commitment: str
    negative_control_input: Any
    expected_reason_substring: str


@dataclass(frozen=True)
class FalsificationEpisode:
    """Audit record for a deliberate-break falsification probe with mandatory restoration."""

    episode_id: str
    check_id: str
    config_fingerprint: str
    probe_id: str
    injected_fault: str
    witnessed_reject: bool
    reason_graded_match: bool
    observed_verdict: str
    observed_reason: str
    witnessed_flip_at: datetime | None
    restored_at: datetime
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "check_id": self.check_id,
            "config_fingerprint": self.config_fingerprint,
            "probe_id": self.probe_id,
            "injected_fault": self.injected_fault,
            "witnessed_reject": self.witnessed_reject,
            "reason_graded_match": self.reason_graded_match,
            "observed_verdict": self.observed_verdict,
            "observed_reason": self.observed_reason,
            "witnessed_flip_at": (
                self.witnessed_flip_at.isoformat() if self.witnessed_flip_at else None
            ),
            "restored_at": self.restored_at.isoformat(),
            "certified": self.certified,
        }


@dataclass(frozen=True)
class GuardHealthStatus:
    """Evaluated health, calibration age, and authority mode of a guard check."""

    check_id: str
    config_fingerprint: str
    pass_count: int
    reject_count: int
    abstain_count: int
    distinct_faults_caught: int
    last_negative_ts: datetime | None
    last_certified_probe_ts: datetime | None
    silent_green: bool
    uncalibrated_by_age: bool
    failed_negative_control: bool
    effective_authority: str  # "hard_gate" | "demoted_advisory" | "unverified_guard"
    alert_code: str  # "" | "silent_green" | "negative_control_failed" | "rebreak_overdue"

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "config_fingerprint": self.config_fingerprint,
            "pass_count": self.pass_count,
            "reject_count": self.reject_count,
            "abstain_count": self.abstain_count,
            "distinct_faults_caught": self.distinct_faults_caught,
            "last_negative_ts": (
                self.last_negative_ts.isoformat() if self.last_negative_ts else None
            ),
            "last_certified_probe_ts": (
                self.last_certified_probe_ts.isoformat() if self.last_certified_probe_ts else None
            ),
            "silent_green": self.silent_green,
            "uncalibrated_by_age": self.uncalibrated_by_age,
            "failed_negative_control": self.failed_negative_control,
            "effective_authority": self.effective_authority,
            "alert_code": self.alert_code,
        }


@dataclass
class _CheckBucket:
    events: deque[tuple[str, str, datetime]]
    distinct_faults: set[str] = field(default_factory=set)
    last_negative_ts: datetime | None = None
    last_certified_probe_ts: datetime | None = None
    latest_probe_failed: bool = False


class GuardCheckTelemetry:
    """Rolling verdict telemetry, negative-control probe runner, and silent-green detector."""

    def __init__(
        self,
        *,
        window_size: int = 200,
        silent_green_min_runs: int = 20,
        rebreak_interval_seconds: float = 86400.0,
    ) -> None:
        self._lock = threading.RLock()
        self.window_size = max(5, int(window_size))
        self.silent_green_min_runs = max(1, int(silent_green_min_runs))
        self.rebreak_interval_seconds = max(1.0, float(rebreak_interval_seconds))
        self._buckets: dict[tuple[str, str], _CheckBucket] = {}
        self._episodes: list[FalsificationEpisode] = []

    @staticmethod
    def _norm_key(check_id: str, config_fingerprint: str) -> tuple[str, str]:
        return (
            str(check_id or "").strip() or "unknown_check",
            str(config_fingerprint or "default").strip() or "default",
        )

    def _get_bucket(self, key: tuple[str, str]) -> _CheckBucket:
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _CheckBucket(events=deque(maxlen=self.window_size))
            self._buckets[key] = bucket
        return bucket

    def record_verdict(
        self,
        check_id: str,
        verdict: str,
        *,
        config_fingerprint: str = "default",
        reason: str = "",
        fault_signature: str = "",
        timestamp: datetime | None = None,
    ) -> str:
        """Append a live guard decision (`pass`, `reject`, or `abstain`) to rolling window."""
        norm_v = normalize_guard_verdict(verdict)
        ts = _ensure_utc(timestamp)
        key = self._norm_key(check_id, config_fingerprint)
        with self._lock:
            b = self._get_bucket(key)
            b.events.append((norm_v, str(reason or ""), ts))
            if norm_v == "reject":
                if b.last_negative_ts is None or ts > b.last_negative_ts:
                    b.last_negative_ts = ts
                sig = str(fault_signature or reason or "").strip()
                if sig:
                    b.distinct_faults.add(sig)
        return norm_v

    def run_falsification_probe(
        self,
        probe: FalsificationProbeSpec,
        guard_fn: Callable[[Any], tuple[str, str]],
        *,
        restore_fn: Callable[[], None] | None = None,
        config_fingerprint: str = "default",
        now: datetime | None = None,
    ) -> FalsificationEpisode:
        """Execute a commitment-seeded negative control with reason-grading and mandatory restore."""
        probe_ts = _ensure_utc(now)
        key = self._norm_key(probe.check_id, config_fingerprint)

        observed_raw = "error"
        observed_reason = ""
        restored_at: datetime | None = None
        try:
            observed_raw, observed_reason = guard_fn(probe.negative_control_input)
        finally:
            if restore_fn is not None:
                restore_fn()
            restored_at = _ensure_utc(now)

        try:
            norm_v = normalize_guard_verdict(observed_raw)
        except ValueError:
            norm_v = "abstain"

        witnessed_reject = norm_v == "reject"
        exp_sub = probe.expected_reason_substring.strip().lower()
        reason_match = bool(
            witnessed_reject and (not exp_sub or exp_sub in (observed_reason or "").lower())
        )
        certified = bool(witnessed_reject and reason_match and restored_at is not None)
        flip_ts = probe_ts if witnessed_reject else None

        episode = FalsificationEpisode(
            episode_id=f"fprobe-{uuid4().hex[:10]}",
            check_id=key[0],
            config_fingerprint=key[1],
            probe_id=probe.probe_id,
            injected_fault=probe.seeded_commitment,
            witnessed_reject=witnessed_reject,
            reason_graded_match=reason_match,
            observed_verdict=norm_v,
            observed_reason=observed_reason,
            witnessed_flip_at=flip_ts,
            restored_at=restored_at,
            certified=certified,
        )

        with self._lock:
            self._episodes.append(episode)
            b = self._get_bucket(key)
            if certified:
                b.last_certified_probe_ts = probe_ts
                b.latest_probe_failed = False
            else:
                b.latest_probe_failed = True
        return episode

    def evaluate_health(
        self,
        check_id: str,
        *,
        config_fingerprint: str = "default",
        now: datetime | None = None,
    ) -> GuardHealthStatus:
        """Compute rolling counts, red-flip evidence age, and silent_green demotion alerts."""
        ref_now = _ensure_utc(now)
        key = self._norm_key(check_id, config_fingerprint)
        with self._lock:
            b = self._buckets.get(key)
            if b is None:
                return GuardHealthStatus(
                    check_id=key[0],
                    config_fingerprint=key[1],
                    pass_count=0,
                    reject_count=0,
                    abstain_count=0,
                    distinct_faults_caught=0,
                    last_negative_ts=None,
                    last_certified_probe_ts=None,
                    silent_green=False,
                    uncalibrated_by_age=True,
                    failed_negative_control=False,
                    effective_authority="demoted_advisory",
                    alert_code="rebreak_overdue",
                )

            p_cnt = sum(1 for v, _, _ in b.events if v == "pass")
            r_cnt = sum(1 for v, _, _ in b.events if v == "reject")
            a_cnt = sum(1 for v, _, _ in b.events if v == "abstain")
            total_traffic = p_cnt + r_cnt + a_cnt

            # Latest red-flip evidence comes from either a real rejection or a certified probe
            evidence_candidates = [
                ts for ts in (b.last_negative_ts, b.last_certified_probe_ts) if ts is not None
            ]
            latest_red_evidence = max(evidence_candidates) if evidence_candidates else None
            uncalibrated = (
                latest_red_evidence is None
                or (ref_now - latest_red_evidence).total_seconds() > self.rebreak_interval_seconds
            )

            probe_fresh = (
                b.last_certified_probe_ts is not None
                and (ref_now - b.last_certified_probe_ts).total_seconds()
                <= self.rebreak_interval_seconds
            )
            silent_green = bool(
                total_traffic >= self.silent_green_min_runs and r_cnt == 0 and not probe_fresh
            )

            if b.latest_probe_failed:
                authority = "unverified_guard"
                alert = "negative_control_failed"
            elif silent_green:
                authority = "demoted_advisory"
                alert = "silent_green"
            elif uncalibrated:
                authority = "demoted_advisory"
                alert = "rebreak_overdue"
            else:
                authority = "hard_gate"
                alert = ""

            return GuardHealthStatus(
                check_id=key[0],
                config_fingerprint=key[1],
                pass_count=p_cnt,
                reject_count=r_cnt,
                abstain_count=a_cnt,
                distinct_faults_caught=len(b.distinct_faults),
                last_negative_ts=b.last_negative_ts,
                last_certified_probe_ts=b.last_certified_probe_ts,
                silent_green=silent_green,
                uncalibrated_by_age=uncalibrated,
                failed_negative_control=b.latest_probe_failed,
                effective_authority=authority,
                alert_code=alert,
            )

    def due_for_rebreak(self, *, now: datetime | None = None) -> list[str]:
        """Return `check_id`s needing a scheduled falsification probe due to age or silent-green."""
        ref_now = _ensure_utc(now)
        with self._lock:
            due: list[str] = []
            for check_id, cfg_fp in sorted(self._buckets.keys()):
                status = self.evaluate_health(check_id, config_fingerprint=cfg_fp, now=ref_now)
                if (
                    status.silent_green
                    or status.uncalibrated_by_age
                    or status.failed_negative_control
                ):
                    due.append(check_id)
            return list(dict.fromkeys(due))

    @property
    def falsification_episodes(self) -> tuple[FalsificationEpisode, ...]:
        with self._lock:
            return tuple(self._episodes)
