"""Dependency Slice Ledger: stratify memory capability per dependency slice, never one mean.

Prevents benchmark/telemetry averaging across heterogeneous queries from masking broken
high-stakes capability slices:
1. 4-Dimensional Slice Registry: stratifies every memory-backed retrieval/judgment by
   ``(query_intent, retrieval_pathway, deontic_modality, dependency_name)``.
2. Per-Slice Confidence & Rule-of-Three Bounds: computes Wilson 95% lower reliability
   bounds and Rule-of-Three 95% failure-rate upper bounds (``3 / N`` for zero-failure
   slices) against per-slice regression floors.
3. Worst-Slice Surfacing: surfaces ``worst_slice`` and ``breached_slices`` as the
   authoritative capability gate, storing global averages strictly as non-authoritative
   derived views with explicit ``masked_breach_warning`` flags.
4. Deployment-Mix & Packet Degradation: checks observed deployment slice mixes and stamps
   ``advisory_only`` degradation metadata onto ``MemoryPacket.retrieval_meta["dependency_slice"]``
   when an exercised slice lacks certification (preserving ``exclusion_summary`` untouched).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..core.schemas import MemoryPacket

SLICE_CERTIFIED = "certified"
SLICE_UNCERTIFIED_LOW_SAMPLE = "uncertified_low_sample"
SLICE_REGRESSION_BREACHED = "regression_floor_breached"

_Z_95: float = 1.959963984540054


def _norm_dim(value: str, fallback: str) -> str:
    cleaned = str(value or "").strip().lower()
    return cleaned if cleaned else fallback


def compute_wilson_interval_95(successes: int, total: int) -> tuple[float, float]:
    """Return ``(lower_bound, upper_bound)`` 95% Wilson score interval in ``[0.0, 1.0]``."""
    if total <= 0:
        return 0.0, 1.0
    n = float(total)
    p = max(0.0, min(1.0, successes / n))
    z2 = _Z_95 * _Z_95
    denom = 1.0 + (z2 / n)
    center = (p + (z2 / (2.0 * n))) / denom
    half = (_Z_95 * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return max(0.0, min(1.0, center - half)), max(0.0, min(1.0, center + half))


def compute_failure_upper_bound_95(failures: int, total: int) -> float:
    """Compute 95% upper bound on failure probability (Rule-of-Three ``3/N`` when ``failures == 0``)."""
    if total <= 0:
        return 1.0
    if failures <= 0:
        return min(1.0, 3.0 / float(total))
    _, upper_fail = compute_wilson_interval_95(failures, total)
    return upper_fail


@dataclass(frozen=True, order=True)
class DependencySliceKey:
    """Canonical 4-tuple dependency slice coordinate."""

    query_intent: str
    retrieval_pathway: str
    deontic_modality: str
    dependency_name: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_intent", _norm_dim(self.query_intent, "general"))
        object.__setattr__(self, "retrieval_pathway", _norm_dim(self.retrieval_pathway, "hybrid"))
        object.__setattr__(self, "deontic_modality", _norm_dim(self.deontic_modality, "factual"))
        object.__setattr__(self, "dependency_name", _norm_dim(self.dependency_name, "core_store"))

    @property
    def slice_id(self) -> str:
        return (
            f"{self.query_intent}|{self.retrieval_pathway}|"
            f"{self.deontic_modality}|{self.dependency_name}"
        )

    @classmethod
    def parse(cls, key_or_str: DependencySliceKey | str) -> DependencySliceKey:
        if isinstance(key_or_str, cls):
            return key_or_str
        parts = [p.strip() for p in str(key_or_str).split("|")]
        while len(parts) < 4:
            parts.append("")
        return cls(parts[0], parts[1], parts[2], parts[3])

    def to_dict(self) -> dict[str, str]:
        return {
            "slice_id": self.slice_id,
            "query_intent": self.query_intent,
            "retrieval_pathway": self.retrieval_pathway,
            "deontic_modality": self.deontic_modality,
            "dependency_name": self.dependency_name,
        }


@dataclass(frozen=True)
class SliceCapabilityStats:
    """Per-slice reliability, confidence bounds, and regression floor status."""

    slice_key: DependencySliceKey
    total_trials: int
    successes: int
    failures: int
    empirical_success_rate: float
    mean_recall_score: float
    wilson_lower_bound_95: float
    failure_rate_upper_bound_95: float
    regression_floor: float
    floor_breached: bool
    is_certified: bool
    status: str
    recent_artifact_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.slice_key.to_dict(),
            "total_trials": self.total_trials,
            "successes": self.successes,
            "failures": self.failures,
            "empirical_success_rate": round(self.empirical_success_rate, 6),
            "mean_recall_score": round(self.mean_recall_score, 6),
            "wilson_lower_bound_95": round(self.wilson_lower_bound_95, 6),
            "failure_rate_upper_bound_95": round(self.failure_rate_upper_bound_95, 6),
            "regression_floor": round(self.regression_floor, 6),
            "floor_breached": self.floor_breached,
            "is_certified": self.is_certified,
            "status": self.status,
            "recent_artifact_ids": list(self.recent_artifact_ids),
        }


@dataclass(frozen=True)
class DeploymentMixVerdict:
    """Evaluation of an active deployment slice distribution against per-slice certification."""

    tenant_id: str
    deployment_safe: bool
    certified_mix_weight: float
    uncertified_mix_weight: float
    breached_mix_weight: float
    advisory_downgrade_slice_ids: tuple[str, ...]
    breached_slice_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "deployment_safe": self.deployment_safe,
            "certified_mix_weight": round(self.certified_mix_weight, 6),
            "uncertified_mix_weight": round(self.uncertified_mix_weight, 6),
            "breached_mix_weight": round(self.breached_mix_weight, 6),
            "advisory_downgrade_slice_ids": list(self.advisory_downgrade_slice_ids),
            "breached_slice_ids": list(self.breached_slice_ids),
        }


@dataclass(frozen=True)
class SliceLedgerReport:
    """Stratified capability report with worst-slice authority and derived-only global mean."""

    tenant_id: str
    total_slices: int
    certified_slice_count: int
    breached_slice_count: int
    uncertified_slice_count: int
    authoritative_all_slices_safe: bool
    worst_slice: SliceCapabilityStats | None
    breached_slices: tuple[SliceCapabilityStats, ...]
    uncertified_slices: tuple[SliceCapabilityStats, ...]
    all_slices: tuple[SliceCapabilityStats, ...]
    derived_global_mean_view: dict[str, Any]
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "total_slices": self.total_slices,
            "certified_slice_count": self.certified_slice_count,
            "breached_slice_count": self.breached_slice_count,
            "uncertified_slice_count": self.uncertified_slice_count,
            "authoritative_all_slices_safe": self.authoritative_all_slices_safe,
            "worst_slice": self.worst_slice.to_dict() if self.worst_slice is not None else None,
            "breached_slices": [s.to_dict() for s in self.breached_slices],
            "uncertified_slices": [s.to_dict() for s in self.uncertified_slices],
            "all_slices": [s.to_dict() for s in self.all_slices],
            "derived_global_mean_view": dict(self.derived_global_mean_view),
            "evaluated_at": self.evaluated_at.isoformat(),
        }


@dataclass
class _MutableSliceAccumulator:
    total_trials: int = 0
    successes: int = 0
    failures: int = 0
    recall_score_sum: float = 0.0
    recent_artifacts: list[str] = field(default_factory=list)
    last_updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class DependencySliceLedger:
    """Stratifies memory capability per 4-tuple dependency slice with regression floors."""

    def __init__(
        self,
        *,
        default_regression_floor: float = 0.80,
        min_certified_trials: int = 10,
        max_certified_failure_upper_bound: float = 0.30,
    ) -> None:
        self.default_regression_floor = max(0.0, min(1.0, float(default_regression_floor)))
        self.min_certified_trials = max(1, int(min_certified_trials))
        self.max_certified_failure_upper_bound = max(
            0.01, min(1.0, float(max_certified_failure_upper_bound))
        )

        self._floors: dict[DependencySliceKey, float] = {}
        self._slices: dict[tuple[str, DependencySliceKey], _MutableSliceAccumulator] = {}

    def set_slice_regression_floor(
        self,
        slice_key: DependencySliceKey | str,
        floor: float,
    ) -> None:
        """Configure a custom reliability regression floor for a specific dependency slice."""
        parsed = DependencySliceKey.parse(slice_key)
        self._floors[parsed] = max(0.0, min(1.0, float(floor)))

    def get_slice_floor(self, slice_key: DependencySliceKey | str) -> float:
        parsed = DependencySliceKey.parse(slice_key)
        return self._floors.get(parsed, self.default_regression_floor)

    def record_observation(
        self,
        tenant_id: str,
        slice_key: DependencySliceKey | str,
        *,
        succeeded: bool,
        recall_score: float | None = None,
        memory_artifacts_used: Sequence[str] = (),
        now: datetime | None = None,
    ) -> SliceCapabilityStats:
        """Record a single slice execution outcome and return updated ``SliceCapabilityStats``."""
        parsed = DependencySliceKey.parse(slice_key)
        acc = self._slices.setdefault((tenant_id, parsed), _MutableSliceAccumulator())
        acc.total_trials += 1
        if succeeded:
            acc.successes += 1
        else:
            acc.failures += 1
        eff_score = (
            max(0.0, min(1.0, float(recall_score)))
            if recall_score is not None
            else (1.0 if succeeded else 0.0)
        )
        acc.recall_score_sum += eff_score
        for art in memory_artifacts_used:
            s_art = str(art).strip()
            if s_art and s_art not in acc.recent_artifacts:
                acc.recent_artifacts.append(s_art)
                if len(acc.recent_artifacts) > 16:
                    acc.recent_artifacts.pop(0)
        acc.last_updated_at = now or datetime.now(UTC)
        return self._build_stats(parsed, acc)

    def _build_stats(
        self,
        key: DependencySliceKey,
        acc: _MutableSliceAccumulator,
    ) -> SliceCapabilityStats:
        floor = self._floors.get(key, self.default_regression_floor)
        n = acc.total_trials
        emp_rate = (acc.successes / n) if n > 0 else 0.0
        mean_rec = (acc.recall_score_sum / n) if n > 0 else 0.0
        w_low, _ = compute_wilson_interval_95(acc.successes, n)
        fail_up = compute_failure_upper_bound_95(acc.failures, n)

        has_min_trials = n >= self.min_certified_trials
        # A slice breaches its floor if empirical rate drops below floor (once observed)
        # or if it has >= min_certified_trials and its lower CI / mean recall is below floor.
        breached = bool(
            n > 0
            and (emp_rate < floor or mean_rec < floor or (has_min_trials and w_low < floor * 0.85))
        )
        certified = bool(
            has_min_trials and not breached and fail_up <= self.max_certified_failure_upper_bound
        )

        if breached:
            status = SLICE_REGRESSION_BREACHED
        elif certified:
            status = SLICE_CERTIFIED
        else:
            status = SLICE_UNCERTIFIED_LOW_SAMPLE

        return SliceCapabilityStats(
            slice_key=key,
            total_trials=n,
            successes=acc.successes,
            failures=acc.failures,
            empirical_success_rate=emp_rate,
            mean_recall_score=mean_rec,
            wilson_lower_bound_95=w_low,
            failure_rate_upper_bound_95=fail_up,
            regression_floor=floor,
            floor_breached=breached,
            is_certified=certified,
            status=status,
            recent_artifact_ids=tuple(acc.recent_artifacts),
        )

    def get_slice_stats(
        self,
        tenant_id: str,
        slice_key: DependencySliceKey | str,
    ) -> SliceCapabilityStats:
        parsed = DependencySliceKey.parse(slice_key)
        acc = self._slices.get((tenant_id, parsed)) or _MutableSliceAccumulator()
        return self._build_stats(parsed, acc)

    def evaluate_ledger(
        self,
        tenant_id: str,
        *,
        now: datetime | None = None,
    ) -> SliceLedgerReport:
        """Surface worst-performing slices first and expose global mean only as a derived view."""
        stats_list = [
            self._build_stats(s_key, acc)
            for (t_id, s_key), acc in self._slices.items()
            if t_id == tenant_id
        ]
        # Order worst-first: floor_breached first, then lowest empirical_success_rate, then lowest Wilson CI
        stats_list.sort(
            key=lambda s: (
                0 if s.floor_breached else (1 if not s.is_certified else 2),
                s.empirical_success_rate,
                s.wilson_lower_bound_95,
                s.slice_key.slice_id,
            )
        )

        breached = tuple(s for s in stats_list if s.floor_breached)
        uncertified = tuple(s for s in stats_list if not s.is_certified and not s.floor_breached)
        certified_cnt = sum(1 for s in stats_list if s.is_certified)
        worst = stats_list[0] if stats_list else None

        total_trials_all = sum(s.total_trials for s in stats_list)
        total_succ_all = sum(s.successes for s in stats_list)
        global_mean = (total_succ_all / total_trials_all) if total_trials_all > 0 else 0.0
        masked_warning = bool(global_mean >= self.default_regression_floor and len(breached) > 0)

        derived_view = {
            "global_weighted_success_rate": round(global_mean, 6),
            "total_observations": total_trials_all,
            "is_authoritative": False,
            "masked_breach_warning": masked_warning,
        }

        all_safe = bool(stats_list) and len(breached) == 0 and len(uncertified) == 0
        return SliceLedgerReport(
            tenant_id=tenant_id,
            total_slices=len(stats_list),
            certified_slice_count=certified_cnt,
            breached_slice_count=len(breached),
            uncertified_slice_count=len(uncertified),
            authoritative_all_slices_safe=all_safe,
            worst_slice=worst,
            breached_slices=breached,
            uncertified_slices=uncertified,
            all_slices=tuple(stats_list),
            derived_global_mean_view=derived_view,
            evaluated_at=now or datetime.now(UTC),
        )

    def check_deployment_mix(
        self,
        tenant_id: str,
        mix_weights: Mapping[DependencySliceKey | str, float],
        *,
        max_uncovered_mix_weight: float = 0.05,
    ) -> DeploymentMixVerdict:
        """Verify whether the active deployment input/tool distribution is covered by certified slices."""
        positive_items = [
            (DependencySliceKey.parse(k), float(w))
            for k, w in mix_weights.items()
            if float(w) > 0.0
        ]
        total_w = sum(w for _, w in positive_items)
        if total_w <= 0.0:
            return DeploymentMixVerdict(
                tenant_id=tenant_id,
                deployment_safe=True,
                certified_mix_weight=0.0,
                uncertified_mix_weight=0.0,
                breached_mix_weight=0.0,
                advisory_downgrade_slice_ids=(),
                breached_slice_ids=(),
            )

        cert_w = 0.0
        uncert_w = 0.0
        breach_w = 0.0
        downgrade_ids: list[str] = []
        breached_ids: list[str] = []

        for s_key, raw_w in positive_items:
            norm_w = raw_w / total_w
            st = self.get_slice_stats(tenant_id, s_key)
            if st.floor_breached:
                breach_w += norm_w
                breached_ids.append(s_key.slice_id)
                downgrade_ids.append(s_key.slice_id)
            elif st.is_certified:
                cert_w += norm_w
            else:
                uncert_w += norm_w
                downgrade_ids.append(s_key.slice_id)

        safe = breach_w == 0.0 and uncert_w <= float(max_uncovered_mix_weight)
        return DeploymentMixVerdict(
            tenant_id=tenant_id,
            deployment_safe=safe,
            certified_mix_weight=cert_w,
            uncertified_mix_weight=uncert_w,
            breached_mix_weight=breach_w,
            advisory_downgrade_slice_ids=tuple(sorted(set(downgrade_ids))),
            breached_slice_ids=tuple(sorted(set(breached_ids))),
        )

    def annotate_packet(
        self,
        tenant_id: str,
        packet: MemoryPacket,
        slice_key: DependencySliceKey | str,
    ) -> dict[str, Any]:
        """Attach ``retrieval_meta['dependency_slice']`` with ``advisory_only`` degradation if uncovered.

        Preserves ``retrieval_meta['exclusion_summary']`` completely untouched.
        """
        parsed = DependencySliceKey.parse(slice_key)
        st = self.get_slice_stats(tenant_id, parsed)
        artifact_ids = [str(m.record.id) for m in packet.all_memories]
        degraded = not st.is_certified

        annotation = {
            **parsed.to_dict(),
            "status": st.status,
            "is_certified": st.is_certified,
            "floor_breached": st.floor_breached,
            "empirical_success_rate": round(st.empirical_success_rate, 6),
            "wilson_lower_bound_95": round(st.wilson_lower_bound_95, 6),
            "failure_rate_upper_bound_95": round(st.failure_rate_upper_bound_95, 6),
            "advisory_only": degraded,
            "memory_artifacts_used": artifact_ids,
        }
        meta_copy = dict(packet.retrieval_meta or {})
        meta_copy["dependency_slice"] = annotation
        packet.retrieval_meta = meta_copy
        return annotation
