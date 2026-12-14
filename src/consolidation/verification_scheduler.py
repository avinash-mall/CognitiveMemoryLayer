"""Budgeted Verification Scheduler ranking unverified beliefs by impact / verification cost.

During micro-sleep consolidation, prioritizes `epistemic_state` in `{'pending',
'unverified', 'quarantined'}` by `impact_score / estimated_verification_cost`
under strict per-cycle token and probe caps, emits an explicit deferred backlog
rather than dropping budget-exceeded beliefs, ages ultra-low-priority stale
beliefs toward expiry, and tracks `reask_success_rate` split by
`answered_wrong` vs `unanswered_by_threshold`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_UNVERIFIED_STATES: frozenset[str] = frozenset({"pending", "unverified", "quarantined"})
_GATING_TYPES: frozenset[str] = frozenset({"constraint", "gotcha", "policy", "procedure"})
_FAILURE_MODES: tuple[str, ...] = ("answered_wrong", "unanswered_by_threshold")


@dataclass(frozen=True)
class VerificationCandidate:
    """Unverified belief ranked by `impact_score / estimated_token_cost`."""

    belief_id: str
    tenant_id: str
    statement: str
    epistemic_state: str
    importance: float = 0.5
    retrieval_frequency: int = 0
    gates_actions: bool = False
    age_hours: float = 0.0
    estimated_token_cost: int = 100
    estimated_probe_cost: int = 1
    prior_failure_mode: str | None = None

    @property
    def impact_score(self) -> float:
        """Combine importance, retrieval frequency, action-gating relevance, and recency decay."""
        freq_bonus = min(0.50, math.log1p(max(0, self.retrieval_frequency)) * 0.16)
        gate_bonus = 0.35 if self.gates_actions else 0.0
        recency_factor = 1.0 / (1.0 + max(0.0, self.age_hours) / 168.0)
        raw = (max(0.05, float(self.importance)) + freq_bonus + gate_bonus) * (
            0.5 + 0.5 * recency_factor
        )
        return round(raw, 6)

    @property
    def priority_ratio(self) -> float:
        """`impact / verification_cost` scheduling priority."""
        cost = max(1.0, float(self.estimated_token_cost))
        return round(self.impact_score / cost, 8)

    def to_dict(self) -> dict[str, Any]:
        return {
            "belief_id": self.belief_id,
            "tenant_id": self.tenant_id,
            "statement": self.statement,
            "epistemic_state": self.epistemic_state,
            "importance": self.importance,
            "retrieval_frequency": self.retrieval_frequency,
            "gates_actions": self.gates_actions,
            "age_hours": round(self.age_hours, 2),
            "estimated_token_cost": self.estimated_token_cost,
            "estimated_probe_cost": self.estimated_probe_cost,
            "impact_score": self.impact_score,
            "priority_ratio": self.priority_ratio,
            "prior_failure_mode": self.prior_failure_mode,
        }

    @classmethod
    def from_record(
        cls,
        item: Any,
        *,
        now: datetime | None = None,
        default_token_cost: int = 120,
    ) -> VerificationCandidate | None:
        """Build a `VerificationCandidate` if `item` is in an unverified epistemic state."""
        rec = getattr(item, "record", item)
        meta = getattr(rec, "metadata", None)
        if not isinstance(meta, Mapping):
            return None
        state = str(meta.get("epistemic_state") or "").strip().lower()
        if state not in _UNVERIFIED_STATES and not bool(meta.get("verification_pending")):
            return None
        eff_state = state if state in _UNVERIFIED_STATES else "pending"

        ref_now = now or datetime.now(UTC)
        rec_ts = getattr(rec, "timestamp", None)
        age_h = 0.0
        if isinstance(rec_ts, datetime):
            ts_utc = rec_ts if rec_ts.tzinfo is not None else rec_ts.replace(tzinfo=UTC)
            age_h = max(0.0, (ref_now - ts_utc).total_seconds() / 3600.0)

        raw_type = getattr(rec, "type", None)
        type_str = str(getattr(raw_type, "value", raw_type) or "").strip().lower()
        gates = bool(meta.get("gates_actions")) or type_str in _GATING_TYPES

        est_tokens = int(
            meta.get("estimated_verification_cost")
            or meta.get("verification_token_cost")
            or default_token_cost
        )
        est_probes = int(meta.get("verification_probe_cost") or 1)
        freq = int(meta.get("retrieval_frequency") or getattr(rec, "access_count", 0) or 0)
        prior_fail = meta.get("last_verification_failure_mode")
        prior_fail_str = (
            str(prior_fail).strip().lower()
            if isinstance(prior_fail, str) and prior_fail.strip()
            else None
        )
        return cls(
            belief_id=str(getattr(rec, "id", "") or f"belief-{uuid4().hex[:10]}"),
            tenant_id=str(getattr(rec, "tenant_id", "") or ""),
            statement=str(getattr(rec, "text", "") or ""),
            epistemic_state=eff_state,
            importance=float(getattr(rec, "importance", 0.5) or 0.5),
            retrieval_frequency=max(0, freq),
            gates_actions=gates,
            age_hours=age_h,
            estimated_token_cost=max(1, est_tokens),
            estimated_probe_cost=max(1, est_probes),
            prior_failure_mode=prior_fail_str,
        )


@dataclass(frozen=True)
class VerificationSchedulePlan:
    """Output of a single budgeted micro-sleep verification scheduling pass."""

    cycle_id: str
    scheduled: tuple[VerificationCandidate, ...]
    deferred_backlog: tuple[dict[str, Any], ...]
    aged_to_expiry_ids: tuple[str, ...]
    token_budget: int
    tokens_allocated: int
    probe_cap: int
    probes_allocated: int

    @property
    def budget_utilization(self) -> float:
        if self.token_budget <= 0:
            return 0.0
        return round(min(1.0, self.tokens_allocated / self.token_budget), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "scheduled": [c.to_dict() for c in self.scheduled],
            "deferred_backlog": [dict(d) for d in self.deferred_backlog],
            "aged_to_expiry_ids": list(self.aged_to_expiry_ids),
            "token_budget": self.token_budget,
            "tokens_allocated": self.tokens_allocated,
            "probe_cap": self.probe_cap,
            "probes_allocated": self.probes_allocated,
            "budget_utilization": self.budget_utilization,
        }


@dataclass(frozen=True)
class VerificationReceipt:
    """Auditable receipt attached to a belief after a scheduled verification probe."""

    receipt_id: str
    belief_id: str
    cycle_id: str
    check_performed: str
    outcome: str
    prior_failure_mode: str | None = None
    tokens_spent: int = 0
    verified_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "belief_id": self.belief_id,
            "cycle_id": self.cycle_id,
            "check_performed": self.check_performed,
            "outcome": self.outcome,
            "prior_failure_mode": self.prior_failure_mode,
            "tokens_spent": self.tokens_spent,
            "verified_at": self.verified_at.isoformat(),
        }


class BudgetedVerificationScheduler:
    """Schedules unverified beliefs under token/probe caps and tracks split re-ask metrics."""

    def __init__(
        self,
        *,
        per_cycle_token_cap: int = 1200,
        per_cycle_probe_cap: int = 8,
        max_unverified_age_hours: float = 720.0,
        expiry_priority_floor: float = 0.002,
    ) -> None:
        self.per_cycle_token_cap = max(1, int(per_cycle_token_cap))
        self.per_cycle_probe_cap = max(1, int(per_cycle_probe_cap))
        self.max_unverified_age_hours = float(max_unverified_age_hours)
        self.expiry_priority_floor = float(expiry_priority_floor)

        self._cycles_run = 0
        self._total_tokens_budgeted = 0
        self._total_tokens_allocated = 0
        self._receipts: list[VerificationReceipt] = []
        # failure_mode -> [reask_attempts, reask_successes]
        self._reask_stats: dict[str, list[int]] = {mode: [0, 0] for mode in _FAILURE_MODES}

    def schedule_cycle(
        self,
        records: Sequence[Any],
        *,
        token_cap: int | None = None,
        probe_cap: int | None = None,
        now: datetime | None = None,
    ) -> VerificationSchedulePlan:
        """Rank unverified beliefs by `impact / verification_cost` and enforce strict caps."""
        ref_now = now or datetime.now(UTC)
        eff_token_cap = max(
            1, int(token_cap if token_cap is not None else self.per_cycle_token_cap)
        )
        eff_probe_cap = max(
            1, int(probe_cap if probe_cap is not None else self.per_cycle_probe_cap)
        )
        cycle_id = f"vcycle-{uuid4().hex[:10]}"

        candidates: list[VerificationCandidate] = []
        aged_to_expiry: list[str] = []

        for item in records:
            cand = (
                item
                if isinstance(item, VerificationCandidate)
                else VerificationCandidate.from_record(item, now=ref_now)
            )
            if cand is None:
                continue
            if (
                not cand.gates_actions
                and cand.age_hours >= self.max_unverified_age_hours
                and cand.priority_ratio < self.expiry_priority_floor
            ):
                aged_to_expiry.append(cand.belief_id)
                rec = getattr(item, "record", item)
                meta = getattr(rec, "metadata", None)
                if isinstance(meta, dict):
                    updated_meta = dict(meta)
                    updated_meta["verification_aged_out"] = True
                    rec.metadata = updated_meta
                continue
            candidates.append(cand)

        ranked = sorted(
            candidates,
            key=lambda c: (c.priority_ratio, c.impact_score, -c.estimated_token_cost),
            reverse=True,
        )

        scheduled: list[VerificationCandidate] = []
        deferred: list[dict[str, Any]] = []
        tokens_used = 0
        probes_used = 0

        for cand in ranked:
            if probes_used + cand.estimated_probe_cost > eff_probe_cap:
                deferred.append(
                    {
                        "belief_id": cand.belief_id,
                        "priority_ratio": cand.priority_ratio,
                        "estimated_token_cost": cand.estimated_token_cost,
                        "reason": "probe_cap_exhausted",
                    }
                )
                continue
            if tokens_used + cand.estimated_token_cost > eff_token_cap:
                deferred.append(
                    {
                        "belief_id": cand.belief_id,
                        "priority_ratio": cand.priority_ratio,
                        "estimated_token_cost": cand.estimated_token_cost,
                        "reason": "token_budget_exhausted",
                    }
                )
                continue
            scheduled.append(cand)
            tokens_used += cand.estimated_token_cost
            probes_used += cand.estimated_probe_cost

        self._cycles_run += 1
        self._total_tokens_budgeted += eff_token_cap
        self._total_tokens_allocated += tokens_used

        return VerificationSchedulePlan(
            cycle_id=cycle_id,
            scheduled=tuple(scheduled),
            deferred_backlog=tuple(deferred),
            aged_to_expiry_ids=tuple(aged_to_expiry),
            token_budget=eff_token_cap,
            tokens_allocated=tokens_used,
            probe_cap=eff_probe_cap,
            probes_allocated=probes_used,
        )

    def record_outcome(
        self,
        belief_id: str,
        *,
        outcome: str,
        prior_failure_mode: str | None = None,
        check_performed: str = "verification_probe",
        tokens_spent: int = 0,
        cycle_id: str = "",
        target_record: Any | None = None,
        now: datetime | None = None,
    ) -> VerificationReceipt:
        """Record verification verdict receipt and update split `reask_success_rate` counters."""
        ref_now = now or datetime.now(UTC)
        norm_outcome = outcome.strip().lower()
        norm_prior = prior_failure_mode.strip().lower() if prior_failure_mode else None

        if norm_prior in _FAILURE_MODES:
            pair = self._reask_stats.setdefault(norm_prior, [0, 0])
            pair[0] += 1
            if norm_outcome == "verified":
                pair[1] += 1

        receipt = VerificationReceipt(
            receipt_id=f"vrec-{uuid4().hex[:10]}",
            belief_id=belief_id,
            cycle_id=cycle_id or f"vcycle-{uuid4().hex[:8]}",
            check_performed=check_performed,
            outcome=norm_outcome,
            prior_failure_mode=norm_prior,
            tokens_spent=max(0, int(tokens_spent)),
            verified_at=ref_now,
        )
        self._receipts.append(receipt)

        if target_record is not None:
            rec = getattr(target_record, "record", target_record)
            meta = getattr(rec, "metadata", None)
            if isinstance(meta, dict):
                updated_meta = dict(meta)
                existing_receipts = list(updated_meta.get("verification_receipts") or [])
                existing_receipts.append(receipt.to_dict())
                updated_meta["verification_receipts"] = existing_receipts
                if norm_outcome == "verified":
                    updated_meta["epistemic_state"] = "verified"
                    updated_meta["last_verified_at"] = ref_now.isoformat()
                    updated_meta.pop("verification_pending", None)
                elif norm_outcome in _FAILURE_MODES:
                    updated_meta["last_verification_failure_mode"] = norm_outcome
                rec.metadata = updated_meta

        return receipt

    def metrics_report(self) -> dict[str, Any]:
        """Return verification budget utilization and `reask_success_rate` split by failure mode."""
        by_mode: dict[str, dict[str, Any]] = {}
        total_reasks = 0
        total_reask_ok = 0
        for mode in _FAILURE_MODES:
            attempts, succeeded = self._reask_stats.get(mode, [0, 0])
            total_reasks += attempts
            total_reask_ok += succeeded
            by_mode[mode] = {
                "attempts": attempts,
                "succeeded": succeeded,
                "reask_success_rate": round(succeeded / attempts, 4) if attempts > 0 else 0.0,
            }

        verified_count = sum(1 for r in self._receipts if r.outcome == "verified")
        return {
            "cycles_run": self._cycles_run,
            "total_receipts": len(self._receipts),
            "verified_count": verified_count,
            "overall_budget_utilization": (
                round(self._total_tokens_allocated / self._total_tokens_budgeted, 4)
                if self._total_tokens_budgeted > 0
                else 0.0
            ),
            "reask_success_rate": {
                "overall": round(total_reask_ok / total_reasks, 4) if total_reasks > 0 else 0.0,
                "total_reask_attempts": total_reasks,
                "by_failure_mode": by_mode,
            },
        }


__all__ = [
    "BudgetedVerificationScheduler",
    "VerificationCandidate",
    "VerificationReceipt",
    "VerificationSchedulePlan",
]
