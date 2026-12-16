"""Homeostatic Drive Controller & Allostatic Effector Routing for DMN."""

from __future__ import annotations

import hashlib
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from cml_contracts.models import HomeostaticDriveState

from .activity_tracker import SalienceActivityTracker
from .prospective_queue import DMNStoreAdapter
from .resource_probe import resolve_dmn_settings

_DominantDrive = Literal["none", "epistemic_uncertainty", "unconsolidated_load", "goal_urgency"]
_RecommendedEffector = Literal[
    "none",
    "sleep_consolidation",
    "epistemic_verification",
    "goal_preparation",
    "full_rem_cycle",
]


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value if value is not None else default)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return max(0.0, min(1.0, v))


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def compute_goal_hash(text: str) -> str:
    """Compute canonical normalized SHA-256 prefix for an open goal string."""
    normalized = " ".join((text or "").strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


@dataclass
class _PendingDriveImpulse:
    epistemic_delta: float = 0.0
    goal_delta: float = 0.0
    focus_social_delta: float = 0.0
    outreach_social_delta: float = 0.0
    goal_count_hint: int | None = None
    conflict_ids: list[str] = field(default_factory=list)

    def has_changes(self) -> bool:
        return (
            abs(self.epistemic_delta) > 1e-9
            or abs(self.goal_delta) > 1e-9
            or abs(self.focus_social_delta) > 1e-9
            or abs(self.outreach_social_delta) > 1e-9
            or self.goal_count_hint is not None
            or bool(self.conflict_ids)
        )


class HomeostaticDriveController:
    """Continuous [0.0, 1.0] homeostatic drive evaluator and O(1) impulse accumulator."""

    def __init__(
        self,
        store: Any | None = None,
        *,
        settings: Any | None = None,
        adapter: DMNStoreAdapter | None = None,
        activity_tracker: SalienceActivityTracker | None = None,
        debt_ledger: Any | None = None,
    ) -> None:
        self.store = store
        self.settings, _enabled = resolve_dmn_settings(settings)
        self.adapter = adapter or DMNStoreAdapter(store)
        self.activity_tracker = activity_tracker
        self.debt_ledger = debt_ledger

        features = getattr(settings, "features", None) if settings is not None else None
        self._explicit_feature_enabled: bool | None = (
            bool(features.dmn_homeostatic_drives_enabled)
            if features is not None and hasattr(features, "dmn_homeostatic_drives_enabled")
            else None
        )

        self._lock = threading.RLock()
        self._pending: dict[str, _PendingDriveImpulse] = {}
        self._cached_goal_counts: dict[str, int] = {}

    def is_enabled(self) -> bool:
        """Return True if homeostatic drive scheduling is enabled in DMN and feature flags."""
        if not bool(getattr(self.settings, "drives_enabled", True)):
            return False
        if self._explicit_feature_enabled is False:
            return False
        env_val = os.environ.get("FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED")
        if env_val is not None:
            return env_val.strip().lower() not in {"0", "false", "no", "off"}
        try:
            from ..core.config import get_settings

            return bool(getattr(get_settings().features, "dmn_homeostatic_drives_enabled", True))
        except Exception:
            return True

    def record_write_impulse(
        self,
        tenant_id: str,
        *,
        chunks_stored: int = 1,
        new_goals: Sequence[str] = (),
        has_pending_conflict: bool = False,
        has_error: bool = False,
    ) -> None:
        """Record O(1) non-blocking drive impulses from foreground write operations."""
        if not tenant_id:
            return
        with self._lock:
            p = self._pending.setdefault(tenant_id, _PendingDriveImpulse())
            p.focus_social_delta += min(0.24, 0.08 * max(1, int(chunks_stored)))
            clean_goals = [g for g in new_goals if g and str(g).strip()]
            if clean_goals:
                p.goal_delta += min(0.35, 0.20 * len(clean_goals))
                p.goal_count_hint = (p.goal_count_hint or 0) + len(clean_goals)
            if has_pending_conflict or has_error:
                p.epistemic_delta += 0.28 if has_pending_conflict else 0.12

    def record_rpe_impulse(
        self,
        tenant_id: str,
        *,
        rpe_delta: float,
        labile_count: int = 0,
        memory_ids: Sequence[str] = (),
    ) -> None:
        """Record O(1) epistemic/social drive impulse from Dopamine RPE feedback."""
        if not tenant_id:
            return
        delta = float(rpe_delta)
        with self._lock:
            p = self._pending.setdefault(tenant_id, _PendingDriveImpulse())
            if delta <= -0.05 or labile_count > 0:
                p.epistemic_delta += min(
                    0.70,
                    max(0.25 * min(3, max(1, int(labile_count))), abs(delta) * 0.80),
                )
                for mid in memory_ids:
                    if mid:
                        p.conflict_ids.append(f"labile:{mid}")
                        if len(p.conflict_ids) > 64:
                            p.conflict_ids = p.conflict_ids[-64:]
            elif delta >= 0.15:
                p.epistemic_delta -= 0.12
                p.outreach_social_delta -= 0.10

    def record_contradiction_impulse(self, tenant_id: str, *, count: int = 1) -> None:
        """Record O(1) epistemic drive impulse from CA1 reality-monitoring contradictions."""
        if not tenant_id:
            return
        with self._lock:
            p = self._pending.setdefault(tenant_id, _PendingDriveImpulse())
            p.epistemic_delta += min(0.65, 0.30 * max(1, int(count)))

    def record_outreach_dispatched(self, tenant_id: str, *, count: int = 1) -> None:
        """Record O(1) social inhibition impulse after dispatching proactive outreach."""
        if not tenant_id:
            return
        with self._lock:
            p = self._pending.setdefault(tenant_id, _PendingDriveImpulse())
            p.outreach_social_delta += 0.25 * max(1, int(count))

    def record_outreach_feedback(self, tenant_id: str, *, action: str) -> None:
        """Record O(1) social inhibition modulation from user ack/snooze/dismiss feedback."""
        if not tenant_id:
            return
        act = (action or "").strip().lower()
        with self._lock:
            p = self._pending.setdefault(tenant_id, _PendingDriveImpulse())
            if act in {"ack", "acked"}:
                p.outreach_social_delta -= 0.30
            elif act in {"snooze", "snoozed"}:
                p.outreach_social_delta += 0.40
            elif act in {"dismiss", "dismissed"}:
                p.outreach_social_delta += 0.65

    def compute_outreach_modulation(self, social_inhibition: float) -> tuple[bool, float, int]:
        """Compute ``(outreach_suppressed, effective_min_confidence, effective_max_per_day)``."""
        si = _clamp01(social_inhibition)
        suppress_thresh = float(
            getattr(self.settings, "social_inhibition_suppress_threshold", 0.85)
        )
        outreach_suppressed = si >= suppress_thresh
        base_min_conf = float(getattr(self.settings, "outreach_min_confidence", 0.80))
        eff_min_conf = min(0.99, base_min_conf + (0.99 - base_min_conf) * si)
        base_max_per_day = int(getattr(self.settings, "max_outreach_per_day", 5))
        if outreach_suppressed:
            eff_max_per_day = 0
        elif si > 0.0:
            eff_max_per_day = max(0, round(base_max_per_day * (1.0 - 0.85 * si)))
        else:
            eff_max_per_day = base_max_per_day
        return outreach_suppressed, round(eff_min_conf, 4), eff_max_per_day

    def _apply_pending_to_row(
        self,
        cur: dict[str, Any],
        pending: _PendingDriveImpulse | None,
        *,
        ref_now: datetime,
        open_goal_count_override: int | None = None,
    ) -> dict[str, Any]:
        prev_updated = _ensure_utc(cur.get("updated_at")) or ref_now
        dt_mut = max(0.0, (ref_now - prev_updated).total_seconds())
        tau_soc = max(
            1.0, float(getattr(self.settings, "social_inhibition_half_life_seconds", 7200.0))
        )
        tau_epi = max(
            1.0, float(getattr(self.settings, "epistemic_decay_half_life_seconds", 86400.0))
        )

        cur_soc = float(cur.get("social_inhibition") or 0.0) * (0.5 ** (dt_mut / tau_soc))
        epi_drifted = float(cur.get("epistemic_uncertainty") or 0.0) * (0.5 ** (dt_mut / tau_epi))

        if pending is not None:
            if pending.focus_social_delta > 0.0:
                cur_soc = max(cur_soc, min(0.35, cur_soc + pending.focus_social_delta))
            cur_soc = _clamp01(cur_soc + pending.outreach_social_delta)
            cur["epistemic_uncertainty"] = _clamp01(epi_drifted + pending.epistemic_delta)
            cur["goal_urgency"] = _clamp01(
                float(cur.get("goal_urgency") or 0.0) + pending.goal_delta
            )
        else:
            cur["epistemic_uncertainty"] = _clamp01(epi_drifted)

        cur["social_inhibition"] = _clamp01(cur_soc)

        if open_goal_count_override is not None:
            cur["open_goal_count"] = max(0, int(open_goal_count_override))
        elif pending is not None and pending.goal_count_hint is not None:
            cur["open_goal_count"] = max(
                int(cur.get("open_goal_count") or 0), int(pending.goal_count_hint)
            )

        if int(cur.get("open_goal_count") or 0) > 0:
            cur["open_goals_anchor_at"] = cur.get("open_goals_anchor_at") or ref_now
        else:
            cur["open_goals_anchor_at"] = None

        cur["updated_at"] = ref_now
        return cur

    def _requeue_pending(self, tenant_id: str, pending: _PendingDriveImpulse | None) -> None:
        if pending is None or not pending.has_changes():
            return
        with self._lock:
            cur = self._pending.get(tenant_id)
            if cur is None:
                self._pending[tenant_id] = pending
            else:
                cur.epistemic_delta += pending.epistemic_delta
                cur.goal_delta += pending.goal_delta
                cur.focus_social_delta += pending.focus_social_delta
                cur.outreach_social_delta += pending.outreach_social_delta
                if pending.goal_count_hint is not None:
                    cur.goal_count_hint = (cur.goal_count_hint or 0) + pending.goal_count_hint
                if pending.conflict_ids:
                    cur.conflict_ids = (cur.conflict_ids + pending.conflict_ids)[-64:]

    async def evaluate(
        self,
        tenant_id: str,
        *,
        write_seq: int = 0,
        open_goals: Sequence[str] | None = None,
        unaddressed_conflict_ids: Sequence[str] | None = None,
        now: datetime | None = None,
        flush_pending: bool = True,
    ) -> HomeostaticDriveState:
        """Evaluate analytical homeostatic drives and allostatic effector routing."""
        ref_now = _ensure_utc(now) or datetime.now(UTC)
        goal_hashes: list[str] | None = None
        goal_count_override: int | None = None
        goal_count_changed = False

        if open_goals is not None:
            goal_hashes = [compute_goal_hash(g) for g in open_goals if g and str(g).strip()]
            goal_count_override = len(goal_hashes)
            with self._lock:
                cached_gc = self._cached_goal_counts.get(tenant_id)
            goal_count_changed = (cached_gc is not None and cached_gc != goal_count_override) or (
                cached_gc is None and goal_count_override > 0
            )

        with self._lock:
            if flush_pending:
                pending = self._pending.pop(tenant_id, None)
            else:
                pending = self._pending.get(tenant_id)

        has_pending_changes = pending is not None and pending.has_changes()

        if flush_pending and (has_pending_changes or goal_count_changed):

            def _mutator(cur: dict[str, Any]) -> dict[str, Any]:
                return self._apply_pending_to_row(
                    cur,
                    pending,
                    ref_now=ref_now,
                    open_goal_count_override=goal_count_override,
                )

            try:
                row = await self.adapter.apply_drive_mutation(tenant_id, _mutator)
            except Exception:
                self._requeue_pending(tenant_id, pending)
                raise
        else:
            row = await self.adapter.get_drives(tenant_id)
            if not flush_pending and has_pending_changes:
                row = self._apply_pending_to_row(
                    dict(row),
                    pending,
                    ref_now=ref_now,
                    open_goal_count_override=goal_count_override,
                )

        with self._lock:
            self._cached_goal_counts[tenant_id] = int(row.get("open_goal_count") or 0)

        row_updated_at = _ensure_utc(row.get("updated_at")) or ref_now
        dt = max(0.0, (ref_now - row_updated_at).total_seconds())

        # 1. social_inhibition
        tau_soc = max(
            1.0, float(getattr(self.settings, "social_inhibition_half_life_seconds", 7200.0))
        )
        soc = float(row.get("social_inhibition") or 0.0) * (0.5 ** (dt / tau_soc))
        if (
            self.activity_tracker is not None
            and self.activity_tracker.in_flight_count(tenant_id) > 0
        ):
            soc = min(1.0, soc + 0.35)
        soc = _clamp01(soc)

        # 2. unconsolidated_load
        uncons_delta = max(0, int(write_seq) - int(row.get("last_consolidated_seq") or 0))
        n_full = max(2, int(getattr(self.settings, "unconsolidated_full_load_episodes", 16)))
        seq_ratio = min(1.0, uncons_delta / float(n_full))
        debt_score = 0.0
        if self.debt_ledger is not None and hasattr(self.debt_ledger, "get_snapshot"):
            snap = self.debt_ledger.get_snapshot(tenant_id, "default", now=ref_now)
            debt_score = float(getattr(snap, "debt_score", 0.0) or 0.0)
        uncons = min(
            1.0,
            (0.75 * seq_ratio + 0.25 * min(1.0, debt_score)) if debt_score > 0.0 else seq_ratio,
        )
        if uncons_delta > 0:
            uncons = max(
                uncons, float(row.get("unconsolidated_load") or 0.0) * (0.5 ** (dt / 3600.0))
            )
        uncons = _clamp01(uncons)

        # 3. epistemic_uncertainty
        tau_epi = max(
            1.0, float(getattr(self.settings, "epistemic_decay_half_life_seconds", 86400.0))
        )
        epi_decayed = float(row.get("epistemic_uncertainty") or 0.0) * (0.5 ** (dt / tau_epi))
        addressed = set(row.get("addressed_conflict_ids") or [])
        active_unaddressed = [
            cid for cid in (unaddressed_conflict_ids or ()) if cid not in addressed
        ]
        conflict_floor = min(0.95, 0.35 * len(active_unaddressed))
        epi = _clamp01(max(epi_decayed, conflict_floor))

        # 4. goal_urgency (vacation-safe)
        watermarks: dict[str, int] = dict(row.get("prepared_goal_watermarks") or {})
        if goal_hashes is not None:
            total_open_goals = len(goal_hashes)
            unprepared_count = sum(
                1
                for gh in goal_hashes
                if gh not in watermarks or int(write_seq) > int(watermarks[gh])
            )
        else:
            total_open_goals = int(row.get("open_goal_count") or 0)
            unprepared_count = max(
                0,
                total_open_goals
                - sum(1 for wm in watermarks.values() if int(write_seq) <= int(wm)),
            )

        tau_goal = max(
            1.0, float(getattr(self.settings, "goal_urgency_rise_half_life_seconds", 3600.0))
        )
        if unprepared_count > 0:
            anchor = _ensure_utc(row.get("open_goals_anchor_at")) or row_updated_at
            dt_goal = max(0.0, (ref_now - anchor).total_seconds())
            g_base = max(float(row.get("goal_urgency") or 0.0), min(0.55, 0.25 * unprepared_count))
            goal = _clamp01(1.0 - (1.0 - g_base) * (0.5 ** (dt_goal / tau_goal)))
        else:
            satiation_cap = min(
                0.15, float(getattr(self.settings, "drive_satiation_threshold", 0.25)) * 0.6
            )
            goal = (
                0.0
                if total_open_goals == 0
                else _clamp01(
                    min(
                        satiation_cap,
                        float(row.get("goal_urgency") or 0.0) * (0.5 ** (dt / 1800.0)),
                    )
                )
            )

        # Dominant drive & Schmitt-trigger hysteresis
        threshold = float(getattr(self.settings, "drive_activation_threshold", 0.65))
        candidates: list[tuple[_DominantDrive, float]] = [
            ("unconsolidated_load", uncons),
            ("epistemic_uncertainty", epi),
            ("goal_urgency", goal),
        ]
        dom_name, dom_val = max(candidates, key=lambda kv: kv[1])
        dominant_drive: _DominantDrive = dom_name if dom_val > 0.0 else "none"
        above_threshold = dom_val >= threshold

        recommended_effector: _RecommendedEffector
        if above_threshold:
            if uncons >= max(threshold, 0.75) or dom_name == "unconsolidated_load":
                recommended_effector = "sleep_consolidation"
            elif dom_name == "epistemic_uncertainty":
                recommended_effector = "epistemic_verification"
            else:
                recommended_effector = "goal_preparation"
        else:
            recommended_effector = "none"

        outreach_suppressed, eff_min_conf, _ = self.compute_outreach_modulation(soc)

        return HomeostaticDriveState(
            tenant_id=tenant_id,
            epistemic_uncertainty=round(epi, 4),
            unconsolidated_load=round(uncons, 4),
            goal_urgency=round(goal, 4),
            social_inhibition=round(soc, 4),
            dominant_drive=dominant_drive,
            recommended_effector=recommended_effector,
            activation_threshold=round(threshold, 4),
            above_threshold=above_threshold,
            outreach_suppressed=outreach_suppressed,
            effective_outreach_min_confidence=round(eff_min_conf, 4),
            unconsolidated_delta=uncons_delta,
            open_goal_count=total_open_goals,
            unaddressed_conflict_count=len(active_unaddressed),
            updated_at=ref_now,
        )

    async def apply_sleep_relief(
        self,
        tenant_id: str,
        *,
        consolidated_seq: int,
        relief_delta: float = 0.70,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically relieve sleep pressure after ``sleep_consolidation`` / REM."""
        ref_now = _ensure_utc(now) or datetime.now(UTC)

        def _mutator(cur: dict[str, Any]) -> dict[str, Any]:
            self._apply_pending_to_row(cur, None, ref_now=ref_now)
            cur["last_consolidated_seq"] = max(
                int(cur.get("last_consolidated_seq") or 0), int(consolidated_seq)
            )
            cur["unconsolidated_load"] = _clamp01(
                float(cur.get("unconsolidated_load") or 0.0) - float(relief_delta)
            )
            cur["updated_at"] = ref_now
            return cur

        return await self.adapter.apply_drive_mutation(tenant_id, _mutator)

    async def apply_epistemic_relief(
        self,
        tenant_id: str,
        *,
        addressed_ids: Sequence[str],
        relief_delta: float = 0.65,
        outreach_count: int = 0,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically relieve epistemic uncertainty and record addressed conflict IDs."""
        ref_now = _ensure_utc(now) or datetime.now(UTC)
        sat_cap = float(getattr(self.settings, "drive_satiation_threshold", 0.25)) * 0.5

        def _mutator(cur: dict[str, Any]) -> dict[str, Any]:
            self._apply_pending_to_row(cur, None, ref_now=ref_now)
            existing = [str(x) for x in (cur.get("addressed_conflict_ids") or []) if x is not None]
            seen = set(existing)
            for cid in addressed_ids:
                scid = str(cid).strip()
                if scid and scid not in seen:
                    seen.add(scid)
                    existing.append(scid)
            cur["addressed_conflict_ids"] = existing[-128:]
            new_epi = max(0.0, float(cur.get("epistemic_uncertainty") or 0.0) - float(relief_delta))
            cur["epistemic_uncertainty"] = _clamp01(min(new_epi, sat_cap))
            if outreach_count > 0:
                cur["social_inhibition"] = _clamp01(
                    float(cur.get("social_inhibition") or 0.0) + 0.25 * int(outreach_count)
                )
            cur["updated_at"] = ref_now
            return cur

        return await self.adapter.apply_drive_mutation(tenant_id, _mutator)

    async def apply_goal_relief(
        self,
        tenant_id: str,
        *,
        prepared_goal_hashes: Sequence[str],
        write_seq: int,
        open_goal_count: int,
        relief_delta: float = 0.65,
        outreach_count: int = 0,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically relieve goal urgency and record vacation-safe prepared watermarks."""
        ref_now = _ensure_utc(now) or datetime.now(UTC)
        sat_cap = float(getattr(self.settings, "drive_satiation_threshold", 0.25)) * 0.5
        bounded_open = max(0, int(open_goal_count))

        def _mutator(cur: dict[str, Any]) -> dict[str, Any]:
            self._apply_pending_to_row(cur, None, ref_now=ref_now)
            watermarks = dict(cur.get("prepared_goal_watermarks") or {})
            for gh in prepared_goal_hashes:
                sgh = str(gh).strip()
                if sgh:
                    watermarks[sgh] = max(int(watermarks.get(sgh, 0)), int(write_seq))
            if len(watermarks) > 64:
                watermarks = dict(
                    sorted(watermarks.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:64]
                )
            cur["prepared_goal_watermarks"] = watermarks
            cur["open_goal_count"] = bounded_open
            cur["open_goals_anchor_at"] = ref_now if bounded_open > 0 else None
            new_goal = max(0.0, float(cur.get("goal_urgency") or 0.0) - float(relief_delta))
            cur["goal_urgency"] = _clamp01(min(new_goal, sat_cap))
            if outreach_count > 0:
                cur["social_inhibition"] = _clamp01(
                    float(cur.get("social_inhibition") or 0.0) + 0.25 * int(outreach_count)
                )
            cur["updated_at"] = ref_now
            return cur

        res = await self.adapter.apply_drive_mutation(tenant_id, _mutator)
        with self._lock:
            self._cached_goal_counts[tenant_id] = bounded_open
        return res


__all__ = [
    "HomeostaticDriveController",
    "HomeostaticDriveState",
    "compute_goal_hash",
]
