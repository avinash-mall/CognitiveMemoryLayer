"""Clock-provenance-typed temporal anchors and scoped interval admissibility.

Stamps carry their producing clock (`clock_id`, `clock_source`, `clock_tier`,
`timezone`, `scope_id`) and silence-vs-absence semantics:
- Rejects cross-scope interval subtraction into an auditable `ScopeViolationRecord`
  instead of fusing unrelated scoped keys into a bogus interval.
- Emits `clock_mismatch` warnings when comparing heterogeneous clock sources or
  trust tiers rather than silently assuming total global clock honesty.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import IntEnum
from typing import Any
from uuid import uuid4


class ClockTier(IntEnum):
    """Trust tier of the clock that produced a temporal anchor."""

    UNTRUSTED_INFERRED = 0
    LOCAL_MONOTONIC = 1
    NTP_SYNCED = 2
    EXTERNAL_AUTHORITY = 3


_SOURCE_DEFAULT_TIER: dict[str, int] = {
    "untrusted_inferred": int(ClockTier.UNTRUSTED_INFERRED),
    "local_monotonic": int(ClockTier.LOCAL_MONOTONIC),
    "ntp_synced": int(ClockTier.NTP_SYNCED),
    "external_authority": int(ClockTier.EXTERNAL_AUTHORITY),
}


def _to_utc(dt: datetime | str | None) -> datetime:
    if isinstance(dt, datetime):
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    if isinstance(dt, str) and dt.strip():
        raw = dt.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(raw)
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
        except ValueError:
            pass
    return datetime.now(UTC)


@dataclass(frozen=True)
class ClockAnchor:
    """Temporal stamp carrying its producing clock provenance and admissibility scope."""

    timestamp: datetime
    clock_id: str
    clock_source: str = "ntp_synced"
    clock_tier: int = int(ClockTier.NTP_SYNCED)
    timezone: str = "UTC"
    scope_id: str = "global"
    absence_semantics: str | None = None  # None | "explicit_nil" | "no_data_reported"

    def to_dict(self) -> dict[str, Any]:
        ts = _to_utc(self.timestamp)
        return {
            "timestamp": ts.isoformat(),
            "clock_id": self.clock_id,
            "clock_source": self.clock_source,
            "clock_tier": int(self.clock_tier),
            "timezone": self.timezone,
            "scope_id": self.scope_id,
            "absence_semantics": self.absence_semantics,
        }

    def to_metadata(self) -> dict[str, Any]:
        return {"clock_anchor": self.to_dict()}

    @classmethod
    def from_record(cls, item: Any) -> ClockAnchor | None:
        """Extract explicit `ClockAnchor` from a `MemoryRecord` / `RetrievedMemory` if tagged."""
        rec = getattr(item, "record", item)
        meta = getattr(rec, "metadata", None)
        if not isinstance(meta, Mapping):
            return None
        raw = meta.get("clock_anchor")
        if isinstance(raw, Mapping) and raw.get("clock_id"):
            c_src = str(raw.get("clock_source") or "ntp_synced").strip().lower()
            default_t = _SOURCE_DEFAULT_TIER.get(c_src, int(ClockTier.NTP_SYNCED))
            tier = int(raw["clock_tier"]) if raw.get("clock_tier") is not None else default_t
            ts_val = (
                raw.get("timestamp") or meta.get("event_date") or getattr(rec, "timestamp", None)
            )
            abs_sem = raw.get("absence_semantics")
            return cls(
                timestamp=_to_utc(ts_val),
                clock_id=str(raw["clock_id"]),
                clock_source=c_src,
                clock_tier=tier,
                timezone=str(raw.get("timezone") or "UTC"),
                scope_id=str(raw.get("scope_id") or "global"),
                absence_semantics=str(abs_sem) if abs_sem else None,
            )

        if "clock_id" in meta or "clock_scope_id" in meta or "clock_source" in meta:
            c_src = str(meta.get("clock_source") or "ntp_synced").strip().lower()
            default_t = _SOURCE_DEFAULT_TIER.get(c_src, int(ClockTier.NTP_SYNCED))
            tier = int(meta["clock_tier"]) if meta.get("clock_tier") is not None else default_t
            ts_val = meta.get("event_date") or getattr(rec, "timestamp", None)
            abs_sem = meta.get("absence_semantics")
            return cls(
                timestamp=_to_utc(ts_val),
                clock_id=str(meta.get("clock_id") or f"clock:{c_src}"),
                clock_source=c_src,
                clock_tier=tier,
                timezone=str(meta.get("timezone") or "UTC"),
                scope_id=str(meta.get("clock_scope_id") or meta.get("scope_id") or "global"),
                absence_semantics=str(abs_sem) if abs_sem else None,
            )
        return None


@dataclass(frozen=True)
class ScopeViolationRecord:
    """Audit record emitted when interval subtraction is attempted across distinct scopes."""

    violation_id: str
    start_scope_id: str
    end_scope_id: str
    start_clock_id: str
    end_clock_id: str
    reason: str
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "violation_id": self.violation_id,
            "start_scope_id": self.start_scope_id,
            "end_scope_id": self.end_scope_id,
            "start_clock_id": self.start_clock_id,
            "end_clock_id": self.end_clock_id,
            "reason": self.reason,
            "recorded_at": self.recorded_at.isoformat(),
        }


@dataclass(frozen=True)
class ScopedIntervalResult:
    """Result of comparing or subtracting two `ClockAnchor` stamps."""

    admissible: bool
    duration_seconds: float | None
    scope_violation: ScopeViolationRecord | None = None
    clock_mismatch: bool = False
    clock_mismatch_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "admissible": self.admissible,
            "duration_seconds": self.duration_seconds,
            "scope_violation": (
                self.scope_violation.to_dict() if self.scope_violation is not None else None
            ),
            "clock_mismatch": self.clock_mismatch,
            "clock_mismatch_warning": self.clock_mismatch_warning,
        }


def classify_absence_semantics(anchor: ClockAnchor) -> str:
    """Distinguish explicit nil observations at a known timestamp from unreported silence."""
    sem = (anchor.absence_semantics or "").strip().lower()
    if sem == "explicit_nil":
        return "explicit_nil_at_known_time"
    if sem == "no_data_reported":
        return "unreported_silence_window"
    return "observed_value"


def compute_scoped_interval(
    start: ClockAnchor,
    end: ClockAnchor,
    *,
    violation_ledger: list[ScopeViolationRecord] | None = None,
) -> ScopedIntervalResult:
    """Compute `[start, end]` duration iff scopes match, warning on heterogeneous clocks."""
    s_scope = (start.scope_id or "global").strip()
    e_scope = (end.scope_id or "global").strip()

    mismatch = (
        start.clock_id != end.clock_id
        or int(start.clock_tier) != int(end.clock_tier)
        or start.clock_source != end.clock_source
    )
    warning: str | None = None
    if mismatch:
        warning = (
            f"clock_mismatch: heterogeneous clocks '{start.clock_id}' "
            f"(source={start.clock_source}, tier={int(start.clock_tier)}, tz={start.timezone}) vs "
            f"'{end.clock_id}' (source={end.clock_source}, tier={int(end.clock_tier)}, tz={end.timezone})"
        )

    if s_scope != e_scope:
        violation = ScopeViolationRecord(
            violation_id=f"sviol-{uuid4().hex[:10]}",
            start_scope_id=s_scope,
            end_scope_id=e_scope,
            start_clock_id=start.clock_id,
            end_clock_id=end.clock_id,
            reason=f"Cross-scope interval subtraction rejected: '{s_scope}' != '{e_scope}'",
        )
        if violation_ledger is not None:
            violation_ledger.append(violation)
        return ScopedIntervalResult(
            admissible=False,
            duration_seconds=None,
            scope_violation=violation,
            clock_mismatch=mismatch,
            clock_mismatch_warning=warning,
        )

    t1 = _to_utc(start.timestamp)
    t2 = _to_utc(end.timestamp)
    return ScopedIntervalResult(
        admissible=True,
        duration_seconds=round((t2 - t1).total_seconds(), 6),
        scope_violation=None,
        clock_mismatch=mismatch,
        clock_mismatch_warning=warning,
    )


def audit_clock_anchors(anchors: Sequence[ClockAnchor]) -> dict[str, Any]:
    """Audit a batch of `ClockAnchor`s for heterogeneous clock tiers and cross-scope spans."""
    if len(anchors) < 2:
        return {
            "clock_mismatch": False,
            "clock_warnings": [],
            "scope_violations": [],
        }
    warnings: list[str] = []
    violations: list[dict[str, Any]] = []
    first = anchors[0]
    for other in anchors[1:]:
        res = compute_scoped_interval(first, other)
        if res.clock_mismatch and res.clock_mismatch_warning:
            if res.clock_mismatch_warning not in warnings:
                warnings.append(res.clock_mismatch_warning)
        if res.scope_violation is not None:
            violations.append(res.scope_violation.to_dict())
    return {
        "clock_mismatch": len(warnings) > 0,
        "clock_warnings": warnings,
        "scope_violations": violations,
    }


__all__ = [
    "ClockAnchor",
    "ClockTier",
    "ScopeViolationRecord",
    "ScopedIntervalResult",
    "audit_clock_anchors",
    "classify_absence_semantics",
    "compute_scoped_interval",
]
