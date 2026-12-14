"""Reuse-horizon eviction triggers and archive page-fault pinning (v3.4+ frontier).

Eviction policies keyed to session boundaries or static token/TTL thresholds
misclassify persistent-tool/schema/premise memories whose true inter-access
reuse horizon spans multiple short sessions, while under-evicting ephemeral
transcript waste after its short reuse horizon expires.

`ReuseHorizonEstimator`:
1. Estimates per-memory-class inter-access reuse horizons `(p50_seconds, p90_seconds)`
   and EWMA offline during forgetting sweeps (zero read-path write amplification).
2. Pins items still inside their measured class reuse horizon (`idle_seconds <= p90`)
   regardless of session boundaries.
3. Records archive `page_fault` restorations ("a page fault is a compaction that
   arrives late"), marking faulted items in a working-set pin set and feeding the
   re-access interval back into the class horizon distribution.
4. Decomposes candidate waste into reuse-horizon mismatch vs true structural waste.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..core.schemas import MemoryRecord


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    """Linearly interpolated quantile on a non-empty sorted float sequence."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def resolve_memory_class(record: MemoryRecord) -> str:
    """Resolve effective reuse-horizon memory class from metadata or `MemoryType`."""
    meta = record.metadata if isinstance(record.metadata, Mapping) else {}
    explicit = str(meta.get("memory_class") or "").strip().lower()
    if explicit:
        return explicit
    rec_type = record.type if isinstance(record.type, str) else record.type.value
    return str(rec_type).strip().lower()


@dataclass(frozen=True)
class MemoryReuseHorizonStats:
    """Estimated inter-access reuse horizon quantiles `(p50, p90)` for a memory class."""

    memory_class: str
    sample_count: int
    p50_seconds: float
    p90_seconds: float
    ewma_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_class": self.memory_class,
            "sample_count": self.sample_count,
            "p50_seconds": self.p50_seconds,
            "p90_seconds": self.p90_seconds,
            "ewma_seconds": self.ewma_seconds,
        }


@dataclass(frozen=True)
class ArchivePageFaultEvent:
    """Telemetry receipt emitted when an archived/evicted item faults back into active use."""

    fault_id: str
    tenant_id: str
    memory_id: str
    memory_class: str
    time_since_eviction_seconds: float
    was_missed_pin: bool
    restored_verbatim: bool
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "tenant_id": self.tenant_id,
            "memory_id": self.memory_id,
            "memory_class": self.memory_class,
            "time_since_eviction_seconds": self.time_since_eviction_seconds,
            "was_missed_pin": self.was_missed_pin,
            "restored_verbatim": self.restored_verbatim,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class ReuseHorizonPinDecision:
    """Per-record forgetting-sweep pinning verdict keyed to measured reuse horizon."""

    memory_id: str
    memory_class: str
    idle_seconds: float
    horizon_p50_seconds: float
    horizon_p90_seconds: float
    pinned_inside_horizon: bool
    fault_history_pinned: bool
    cross_session_protected: bool
    pin_reason: str

    @property
    def should_pin(self) -> bool:
        return self.pinned_inside_horizon or self.fault_history_pinned


@dataclass(frozen=True)
class WasteDecompositionReport:
    """Splits low-frequency candidates into reuse-horizon mismatch vs true structural waste."""

    total_evaluated: int
    pinned_inside_horizon_count: int
    fault_pinned_count: int
    true_structural_waste_count: int
    missed_pin_fault_count: int
    horizon_mismatch_fraction: float
    true_structural_waste_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_evaluated": self.total_evaluated,
            "pinned_inside_horizon_count": self.pinned_inside_horizon_count,
            "fault_pinned_count": self.fault_pinned_count,
            "true_structural_waste_count": self.true_structural_waste_count,
            "missed_pin_fault_count": self.missed_pin_fault_count,
            "horizon_mismatch_fraction": self.horizon_mismatch_fraction,
            "true_structural_waste_fraction": self.true_structural_waste_fraction,
        }


class ReuseHorizonEstimator:
    """Offline forgetting-sweep estimator for per-memory-class reuse horizons and page faults."""

    def __init__(
        self,
        *,
        pin_quantile: str = "p90",
        min_samples_for_estimate: int = 2,
        ewma_alpha: float = 0.25,
        max_samples_per_class: int = 512,
        max_fault_pins: int = 4096,
        max_fault_events: int = 4096,
        default_class_horizons_seconds: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        if pin_quantile not in {"p50", "p90"}:
            raise ValueError("pin_quantile must be 'p50' or 'p90'")
        if not 0.0 < ewma_alpha <= 1.0:
            raise ValueError("ewma_alpha must be in (0.0, 1.0]")
        if min_samples_for_estimate < 1:
            raise ValueError("min_samples_for_estimate must be >= 1")

        self.pin_quantile = pin_quantile
        self.min_samples_for_estimate = int(min_samples_for_estimate)
        self.ewma_alpha = float(ewma_alpha)
        self.max_samples_per_class = max(4, int(max_samples_per_class))
        self.max_fault_pins = max(1, int(max_fault_pins))
        self._defaults: dict[str, tuple[float, float]] = {
            str(k).strip().lower(): (float(v[0]), float(v[1]))
            for k, v in (default_class_horizons_seconds or {}).items()
        }

        self._intervals: dict[str, deque[float]] = {}
        self._ewma: dict[str, float] = {}
        self._fault_pinned: OrderedDict[tuple[str, str], datetime] = OrderedDict()
        self._fault_events: deque[ArchivePageFaultEvent] = deque(
            maxlen=max(1, int(max_fault_events))
        )

    @property
    def page_fault_events(self) -> tuple[ArchivePageFaultEvent, ...]:
        return tuple(self._fault_events)

    @property
    def missed_pin_count(self) -> int:
        return sum(1 for ev in self._fault_events if ev.was_missed_pin)

    def record_inter_access_interval(
        self,
        memory_class: str,
        interval_seconds: float,
    ) -> None:
        """Record an observed re-access interval (seconds) for `memory_class`."""
        cls = (memory_class or "").strip().lower()
        if not cls:
            raise ValueError("memory_class must be non-empty")
        val = max(0.0, float(interval_seconds))
        buf = self._intervals.get(cls)
        if buf is None:
            buf = deque(maxlen=self.max_samples_per_class)
            self._intervals[cls] = buf
        buf.append(val)
        prev = self._ewma.get(cls)
        self._ewma[cls] = (
            val if prev is None else (self.ewma_alpha * val + (1.0 - self.ewma_alpha) * prev)
        )

    def observe_sweep_records(
        self,
        records: Sequence[MemoryRecord],
    ) -> int:
        """Offline forgetting-sweep pass extracting inter-access intervals from records."""
        observed = 0
        for rec in records:
            cls = resolve_memory_class(rec)
            meta = rec.metadata if isinstance(rec.metadata, Mapping) else {}
            raw_ts_list = meta.get("access_timestamps")
            if isinstance(raw_ts_list, Sequence) and not isinstance(raw_ts_list, str | bytes):
                parsed_dts: list[datetime] = []
                for raw_ts in raw_ts_list:
                    if isinstance(raw_ts, datetime):
                        dt = raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=UTC)
                        parsed_dts.append(dt)
                    elif isinstance(raw_ts, str) and raw_ts.strip():
                        try:
                            s = raw_ts.strip().replace("Z", "+00:00")
                            dt = datetime.fromisoformat(s)
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=UTC)
                            parsed_dts.append(dt)
                        except ValueError:
                            continue
                parsed_dts.sort()
                if len(parsed_dts) >= 2:
                    for idx in range(len(parsed_dts) - 1):
                        delta = (parsed_dts[idx + 1] - parsed_dts[idx]).total_seconds()
                        if delta >= 0.0:
                            self.record_inter_access_interval(cls, delta)
                            observed += 1
                    continue

            # Fallback zero-amplification estimator from (timestamp, last_accessed_at, access_count)
            if rec.access_count >= 1 and rec.last_accessed_at is not None:
                c_ts = (
                    rec.timestamp
                    if rec.timestamp.tzinfo is not None
                    else rec.timestamp.replace(tzinfo=UTC)
                )
                l_ts = (
                    rec.last_accessed_at
                    if rec.last_accessed_at.tzinfo is not None
                    else rec.last_accessed_at.replace(tzinfo=UTC)
                )
                span_s = (l_ts - c_ts).total_seconds()
                if span_s > 0.0:
                    mean_interval = span_s / max(1, rec.access_count)
                    self.record_inter_access_interval(cls, mean_interval)
                    observed += 1
        return observed

    def estimate_horizon(self, memory_class: str) -> MemoryReuseHorizonStats | None:
        """Return `(p50, p90, ewma)` reuse horizon stats for `memory_class`, or None if unknown."""
        cls = (memory_class or "").strip().lower()
        buf = self._intervals.get(cls)
        if buf is not None and len(buf) >= self.min_samples_for_estimate:
            ordered = sorted(buf)
            p50 = round(_quantile_sorted(ordered, 0.50), 3)
            p90 = round(_quantile_sorted(ordered, 0.90), 3)
            ewma = round(self._ewma.get(cls, p50), 3)
            return MemoryReuseHorizonStats(
                memory_class=cls,
                sample_count=len(ordered),
                p50_seconds=p50,
                p90_seconds=p90,
                ewma_seconds=ewma,
            )
        if cls in self._defaults:
            d_p50, d_p90 = self._defaults[cls]
            return MemoryReuseHorizonStats(
                memory_class=cls,
                sample_count=0,
                p50_seconds=round(d_p50, 3),
                p90_seconds=round(d_p90, 3),
                ewma_seconds=round(d_p50, 3),
            )
        return None

    def evaluate_pin(
        self,
        record: MemoryRecord,
        *,
        now: datetime | None = None,
        current_session_id: str | None = None,
    ) -> ReuseHorizonPinDecision:
        """Decide whether `record` should be pinned inside its class reuse horizon."""
        ts_now = now or datetime.now(UTC)
        if ts_now.tzinfo is None:
            ts_now = ts_now.replace(tzinfo=UTC)

        anchor_ts = record.last_accessed_at or record.timestamp
        if anchor_ts.tzinfo is None:
            anchor_ts = anchor_ts.replace(tzinfo=UTC)
        idle_s = round(max(0.0, (ts_now - anchor_ts).total_seconds()), 3)

        cls = resolve_memory_class(record)
        mem_id = str(record.id)
        fault_pinned = (record.tenant_id, mem_id) in self._fault_pinned
        stats = self.estimate_horizon(cls)

        cross_session = bool(
            current_session_id is not None
            and record.source_session_id
            and record.source_session_id != current_session_id
        )

        if stats is None:
            reason = "fault_history_working_set" if fault_pinned else "insufficient_samples"
            return ReuseHorizonPinDecision(
                memory_id=mem_id,
                memory_class=cls,
                idle_seconds=idle_s,
                horizon_p50_seconds=0.0,
                horizon_p90_seconds=0.0,
                pinned_inside_horizon=False,
                fault_history_pinned=fault_pinned,
                cross_session_protected=cross_session and fault_pinned,
                pin_reason=reason,
            )

        cutoff = stats.p90_seconds if self.pin_quantile == "p90" else stats.p50_seconds
        inside = idle_s <= cutoff
        if inside:
            reason = f"inside_{self.pin_quantile}_reuse_horizon"
        elif fault_pinned:
            reason = "fault_history_working_set"
        else:
            reason = "past_reuse_horizon"

        return ReuseHorizonPinDecision(
            memory_id=mem_id,
            memory_class=cls,
            idle_seconds=idle_s,
            horizon_p50_seconds=stats.p50_seconds,
            horizon_p90_seconds=stats.p90_seconds,
            pinned_inside_horizon=inside,
            fault_history_pinned=fault_pinned,
            cross_session_protected=cross_session and (inside or fault_pinned),
            pin_reason=reason,
        )

    def record_page_fault(
        self,
        tenant_id: str,
        memory_id: str,
        memory_class: str,
        *,
        evicted_at: datetime,
        fault_at: datetime | None = None,
        restored_verbatim: bool = True,
    ) -> ArchivePageFaultEvent:
        """Record an archive page-fault restoration and mark working-set fault pin."""
        ts_fault = fault_at or datetime.now(UTC)
        if ts_fault.tzinfo is None:
            ts_fault = ts_fault.replace(tzinfo=UTC)
        ts_evict = evicted_at if evicted_at.tzinfo is not None else evicted_at.replace(tzinfo=UTC)
        elapsed_s = round(max(0.0, (ts_fault - ts_evict).total_seconds()), 3)

        cls = (memory_class or "").strip().lower() or "episodic_event"
        mem_key = str(memory_id)
        prior_stats = self.estimate_horizon(cls)
        was_missed = bool(
            (tenant_id, mem_key) in self._fault_pinned
            or (prior_stats is not None and elapsed_s <= prior_stats.p90_seconds)
        )

        # Feed actual re-access latency back into class horizon samples
        self.record_inter_access_interval(cls, elapsed_s)

        pin_key = (tenant_id, mem_key)
        if pin_key in self._fault_pinned:
            self._fault_pinned.move_to_end(pin_key)
        self._fault_pinned[pin_key] = ts_fault
        while len(self._fault_pinned) > self.max_fault_pins:
            self._fault_pinned.popitem(last=False)

        ev = ArchivePageFaultEvent(
            fault_id=f"pf-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            memory_id=mem_key,
            memory_class=cls,
            time_since_eviction_seconds=elapsed_s,
            was_missed_pin=was_missed,
            restored_verbatim=bool(restored_verbatim),
            timestamp=ts_fault,
        )
        self._fault_events.append(ev)
        return ev

    def decompose_waste(
        self,
        records: Sequence[MemoryRecord],
        *,
        now: datetime | None = None,
        current_session_id: str | None = None,
    ) -> WasteDecompositionReport:
        """Decompose candidate corpus into reuse-horizon mismatch vs true structural waste."""
        ts_now = now or datetime.now(UTC)
        if ts_now.tzinfo is None:
            ts_now = ts_now.replace(tzinfo=UTC)

        total = len(records)
        inside_cnt = 0
        fault_cnt = 0
        waste_cnt = 0

        for rec in records:
            dec = self.evaluate_pin(rec, now=ts_now, current_session_id=current_session_id)
            if dec.pinned_inside_horizon:
                inside_cnt += 1
            elif dec.fault_history_pinned:
                fault_cnt += 1
            else:
                waste_cnt += 1

        mismatch_frac = round((inside_cnt + fault_cnt) / total, 6) if total > 0 else 0.0
        waste_frac = round(waste_cnt / total, 6) if total > 0 else 0.0
        return WasteDecompositionReport(
            total_evaluated=total,
            pinned_inside_horizon_count=inside_cnt,
            fault_pinned_count=fault_cnt,
            true_structural_waste_count=waste_cnt,
            missed_pin_fault_count=self.missed_pin_count,
            horizon_mismatch_fraction=mismatch_frac,
            true_structural_waste_fraction=waste_frac,
        )
