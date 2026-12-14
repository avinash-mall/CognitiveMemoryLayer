"""Omission Ledger with Aging-vs-Settled Exclusion Lifecycle.

Distinguishes deliberate consolidation omissions from accidental holes across
compaction generations:
1. Typed Omission Entries: records every pruned/excluded claim with
   ``claim_type in {'count', 'caveat', 'offset', 'rejected_alternative'}``,
   ``lifecycle in {'aging', 'settled_declined', 'deferred_not_now'}``,
   ``reason``, ``recorded_at``, and an explicit ``retirement_condition``.
2. Aging vs Settled Lifecycle: unobserved consolidation passes increment an aging
   counter; crossing the aging threshold resurfaces ``aging`` lines for review
   instead of allowing unvalidated exclusions to harden into standing rules.
3. Pre-Regeneration Exclusion Consultation: ``consult_before_regeneration`` blocks
   resurrection of ``settled_declined`` or active deferred entries before new
   summaries/facts are regenerated.
4. Population Conservation & Hole Detection: ``audit_population_conservation``
   partitions ``expected_population`` into ``live``, ``deliberately_excluded``,
   and ``accidental_holes`` (facts present in neither live memory nor the ledger).
5. Placebo-Controlled Fidelity Calibration: ``calibrate_fidelity_tier`` measures
   placebo-adjusted ``refill_flip_rate`` to calibrate compaction fidelity tiers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

CLAIM_TYPE_COUNT = "count"
CLAIM_TYPE_CAVEAT = "caveat"
CLAIM_TYPE_OFFSET = "offset"
CLAIM_TYPE_REJECTED_ALTERNATIVE = "rejected_alternative"
VALID_OMISSION_CLAIM_TYPES = frozenset(
    {
        CLAIM_TYPE_COUNT,
        CLAIM_TYPE_CAVEAT,
        CLAIM_TYPE_OFFSET,
        CLAIM_TYPE_REJECTED_ALTERNATIVE,
    }
)

LIFECYCLE_AGING = "aging"
LIFECYCLE_SETTLED_DECLINED = "settled_declined"
LIFECYCLE_DEFERRED_NOT_NOW = "deferred_not_now"
VALID_OMISSION_LIFECYCLES = frozenset(
    {
        LIFECYCLE_AGING,
        LIFECYCLE_SETTLED_DECLINED,
        LIFECYCLE_DEFERRED_NOT_NOW,
    }
)

FIDELITY_HIGH = "high_fidelity"
FIDELITY_STANDARD = "standard_fidelity"
FIDELITY_LOW_REVIEW_REQUIRED = "low_fidelity_review_required"


def _ensure_utc(ts: datetime | None) -> datetime:
    if ts is None:
        return datetime.now(UTC)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


@dataclass
class OmissionLedgerEntry:
    """Single cross-compaction omission record with lifecycle and retirement check."""

    fact_id: str
    claim_text: str
    claim_type: str
    lifecycle: str
    reason: str
    retirement_condition: str
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_revalidated_at: datetime | None = None
    unobserved_passes: int = 0
    retired: bool = False
    retired_at: datetime | None = None
    source_compaction_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def age_days(self, *, as_of: datetime | None = None) -> float:
        ref = _ensure_utc(as_of)
        anchor = _ensure_utc(self.last_revalidated_at or self.recorded_at)
        return max(0.0, (ref - anchor).total_seconds() / 86400.0)


@dataclass(frozen=True)
class RegenerationConsultationVerdict:
    """Pre-regeneration exclusion gate outcome for candidate facts/claims."""

    allowed_ids: tuple[str, ...]
    blocked_ids: tuple[str, ...]
    blocked_reasons: dict[str, str]
    resurfaced_review_ids: tuple[str, ...]


@dataclass(frozen=True)
class PopulationConservationAudit:
    """Partition of expected facts into live, excluded, and unexplained holes."""

    expected_count: int
    live_ids: tuple[str, ...]
    excluded_ids: tuple[str, ...]
    accidental_hole_ids: tuple[str, ...]
    population_conserved: bool


@dataclass(frozen=True)
class RefillCalibrationTrial:
    """Single refill trial observation for placebo-controlled calibration."""

    trial_id: str
    flipped: bool
    is_placebo: bool = False


@dataclass(frozen=True)
class FidelityTierCalibration:
    """Placebo-controlled ``refill_flip_rate`` calibration report."""

    treated_total: int
    treated_flips: int
    treated_flip_rate: float
    placebo_total: int
    placebo_flips: int
    placebo_flip_rate: float
    refill_flip_rate: float
    recommended_tier: str


class OmissionLedger:
    """Tracks cross-compaction omissions, lifecycle transitions, and refill calibration."""

    def __init__(
        self,
        *,
        aging_pass_threshold: int = 3,
        max_unrevalidated_days: float = 30.0,
    ) -> None:
        self._aging_pass_threshold = max(1, int(aging_pass_threshold))
        self._max_unrevalidated_days = max(1.0, float(max_unrevalidated_days))
        self._entries: dict[str, OmissionLedgerEntry] = {}

    @property
    def entries(self) -> dict[str, OmissionLedgerEntry]:
        return dict(self._entries)

    def record_omission(
        self,
        *,
        fact_id: str,
        claim_text: str,
        claim_type: str,
        reason: str,
        retirement_condition: str,
        lifecycle: str = LIFECYCLE_AGING,
        recorded_at: datetime | None = None,
        source_compaction_id: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> OmissionLedgerEntry:
        """Record a deliberate consolidation omission with claim type & lifecycle."""
        norm_type = str(claim_type or "").strip().lower()
        if norm_type not in VALID_OMISSION_CLAIM_TYPES:
            raise ValueError(
                f"Invalid claim_type {claim_type!r}; expected one of "
                f"{sorted(VALID_OMISSION_CLAIM_TYPES)}"
            )
        norm_lifecycle = str(lifecycle or "").strip().lower()
        if norm_lifecycle not in VALID_OMISSION_LIFECYCLES:
            raise ValueError(
                f"Invalid lifecycle {lifecycle!r}; expected one of "
                f"{sorted(VALID_OMISSION_LIFECYCLES)}"
            )
        if not str(retirement_condition or "").strip():
            raise ValueError("retirement_condition must be non-empty.")

        ts = _ensure_utc(recorded_at)
        entry = OmissionLedgerEntry(
            fact_id=fact_id,
            claim_text=claim_text,
            claim_type=norm_type,
            lifecycle=norm_lifecycle,
            reason=reason,
            retirement_condition=retirement_condition.strip(),
            recorded_at=ts,
            last_revalidated_at=(ts if norm_lifecycle == LIFECYCLE_SETTLED_DECLINED else None),
            unobserved_passes=0,
            retired=False,
            source_compaction_id=source_compaction_id,
            metadata=dict(metadata) if metadata else {},
        )
        self._entries[fact_id] = entry
        return entry

    def revalidate_omission(
        self,
        fact_id: str,
        *,
        new_lifecycle: str,
        retirement_condition_met: bool = False,
        at: datetime | None = None,
        updated_reason: str | None = None,
    ) -> OmissionLedgerEntry:
        """Revalidate an omission entry, retiring it or setting settled/deferred state."""
        if fact_id not in self._entries:
            raise KeyError(f"Unknown omission fact_id: {fact_id!r}")
        entry = self._entries[fact_id]
        ts = _ensure_utc(at)
        if retirement_condition_met:
            entry.retired = True
            entry.retired_at = ts
            entry.last_revalidated_at = ts
            entry.unobserved_passes = 0
            if updated_reason:
                entry.reason = updated_reason
            return entry

        norm_lifecycle = str(new_lifecycle or "").strip().lower()
        if norm_lifecycle not in VALID_OMISSION_LIFECYCLES:
            raise ValueError(f"Invalid lifecycle {new_lifecycle!r}")
        entry.lifecycle = norm_lifecycle
        entry.last_revalidated_at = ts
        entry.unobserved_passes = 0
        if updated_reason:
            entry.reason = updated_reason
        return entry

    def advance_consolidation_pass(
        self,
        *,
        observed_fact_ids: Iterable[str] = (),
        as_of: datetime | None = None,
    ) -> tuple[OmissionLedgerEntry, ...]:
        """Increment unobserved pass counters and return aging lines due for review."""
        observed = set(observed_fact_ids)
        now = _ensure_utc(as_of)
        due_for_review: list[OmissionLedgerEntry] = []

        for entry in self._entries.values():
            if entry.retired:
                continue
            if entry.fact_id in observed:
                entry.unobserved_passes = 0
                entry.last_revalidated_at = now
                continue
            entry.unobserved_passes += 1
            if entry.lifecycle == LIFECYCLE_AGING and (
                entry.unobserved_passes >= self._aging_pass_threshold
                or entry.age_days(as_of=now) >= self._max_unrevalidated_days
            ):
                due_for_review.append(entry)
            elif (
                entry.lifecycle == LIFECYCLE_SETTLED_DECLINED
                and entry.age_days(as_of=now) >= self._max_unrevalidated_days
            ):
                # Re-open stale settled exclusion into aging review so old exclusions
                # cannot silently ossify past the re-reading window.
                entry.lifecycle = LIFECYCLE_AGING
                due_for_review.append(entry)

        return tuple(sorted(due_for_review, key=lambda e: e.fact_id))

    def consult_before_regeneration(
        self,
        candidate_ids: Iterable[str],
        *,
        as_of: datetime | None = None,
    ) -> RegenerationConsultationVerdict:
        """Check candidates against exclusion ledger to block declined resurrection."""
        now = _ensure_utc(as_of)
        allowed: list[str] = []
        blocked: list[str] = []
        blocked_reasons: dict[str, str] = {}
        resurfaced: list[str] = []

        for cid in candidate_ids:
            entry = self._entries.get(cid)
            if entry is None or entry.retired:
                allowed.append(cid)
                continue
            if entry.lifecycle in (LIFECYCLE_SETTLED_DECLINED, LIFECYCLE_DEFERRED_NOT_NOW):
                blocked.append(cid)
                blocked_reasons[cid] = f"{entry.lifecycle}:{entry.reason}"
            elif entry.lifecycle == LIFECYCLE_AGING:
                if (
                    entry.unobserved_passes >= self._aging_pass_threshold
                    or entry.age_days(as_of=now) >= self._max_unrevalidated_days
                ):
                    # Aging exclusion crossed review threshold -> resurface for review,
                    # still block automatic silent regeneration until revalidated.
                    resurfaced.append(cid)
                blocked.append(cid)
                blocked_reasons[cid] = f"{entry.lifecycle}:{entry.reason}"

        return RegenerationConsultationVerdict(
            allowed_ids=tuple(allowed),
            blocked_ids=tuple(blocked),
            blocked_reasons=blocked_reasons,
            resurfaced_review_ids=tuple(resurfaced),
        )

    def audit_population_conservation(
        self,
        *,
        expected_fact_ids: Iterable[str],
        live_fact_ids: Iterable[str],
    ) -> PopulationConservationAudit:
        """Partition expected population into live, excluded, and accidental holes."""
        expected = set(expected_fact_ids)
        live = set(live_fact_ids) & expected
        active_excluded = {
            fid
            for fid, entry in self._entries.items()
            if fid in expected and not entry.retired and fid not in live
        }
        holes = expected - live - active_excluded
        conserved = (live | active_excluded | holes) == expected
        return PopulationConservationAudit(
            expected_count=len(expected),
            live_ids=tuple(sorted(live)),
            excluded_ids=tuple(sorted(active_excluded)),
            accidental_hole_ids=tuple(sorted(holes)),
            population_conserved=conserved,
        )

    @staticmethod
    def calibrate_fidelity_tier(
        trials: Sequence[RefillCalibrationTrial],
    ) -> FidelityTierCalibration:
        """Calibrate compaction fidelity tier from placebo-controlled refill flip rate."""
        treated = [t for t in trials if not t.is_placebo]
        placebo = [t for t in trials if t.is_placebo]

        treated_total = len(treated)
        treated_flips = sum(1 for t in treated if t.flipped)
        treated_rate = (treated_flips / float(treated_total)) if treated_total > 0 else 0.0

        placebo_total = len(placebo)
        placebo_flips = sum(1 for t in placebo if t.flipped)
        placebo_rate = (placebo_flips / float(placebo_total)) if placebo_total > 0 else 0.0

        net_flip_rate = max(0.0, treated_rate - placebo_rate)
        if net_flip_rate <= 0.05:
            tier = FIDELITY_HIGH
        elif net_flip_rate <= 0.15:
            tier = FIDELITY_STANDARD
        else:
            tier = FIDELITY_LOW_REVIEW_REQUIRED

        return FidelityTierCalibration(
            treated_total=treated_total,
            treated_flips=treated_flips,
            treated_flip_rate=round(treated_rate, 6),
            placebo_total=placebo_total,
            placebo_flips=placebo_flips,
            placebo_flip_rate=round(placebo_rate, 6),
            refill_flip_rate=round(net_flip_rate, 6),
            recommended_tier=tier,
        )


__all__ = [
    "CLAIM_TYPE_CAVEAT",
    "CLAIM_TYPE_COUNT",
    "CLAIM_TYPE_OFFSET",
    "CLAIM_TYPE_REJECTED_ALTERNATIVE",
    "FIDELITY_HIGH",
    "FIDELITY_LOW_REVIEW_REQUIRED",
    "FIDELITY_STANDARD",
    "LIFECYCLE_AGING",
    "LIFECYCLE_DEFERRED_NOT_NOW",
    "LIFECYCLE_SETTLED_DECLINED",
    "VALID_OMISSION_CLAIM_TYPES",
    "VALID_OMISSION_LIFECYCLES",
    "FidelityTierCalibration",
    "OmissionLedger",
    "OmissionLedgerEntry",
    "PopulationConservationAudit",
    "RefillCalibrationTrial",
    "RegenerationConsultationVerdict",
]
