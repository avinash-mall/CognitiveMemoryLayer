"""Consolidation Debt Ledger: sleep-debt-aware recall when micro-sleep falls behind.

Tracks per-(tenant_id, namespace) unconsolidated episode backlog
(`pending_unconsolidated_count`, `oldest_unconsolidated_age_seconds`,
`skipped_window_count`), orders consolidation domains by debt priority rather than
FIFO, fences rushed writes above hard cap, and computes bounded episodic recall
budget widening when sleep debt exceeds threshold while keeping the zero-debt
hot path completely unchanged.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class ConsolidationDebtSnapshot:
    """Point-in-time micro-sleep backlog and recall budget adjustment for a scope."""

    tenant_id: str
    namespace: str
    pending_unconsolidated_count: int
    oldest_unconsolidated_age_seconds: float
    seconds_since_last_consolidation: float
    skipped_window_count: int
    debt_score: float
    sleep_debt_elevated: bool
    hard_cap_fenced: bool
    episodic_budget_bonus: int
    semantic_summary_label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "namespace": self.namespace,
            "pending_unconsolidated_count": self.pending_unconsolidated_count,
            "oldest_unconsolidated_age_seconds": round(self.oldest_unconsolidated_age_seconds, 3),
            "seconds_since_last_consolidation": round(self.seconds_since_last_consolidation, 3),
            "skipped_window_count": self.skipped_window_count,
            "debt_score": round(self.debt_score, 4),
            "sleep_debt_elevated": self.sleep_debt_elevated,
            "hard_cap_fenced": self.hard_cap_fenced,
            "episodic_budget_bonus": self.episodic_budget_bonus,
            "semantic_summary_label": self.semantic_summary_label,
        }


def compute_episodic_budget_adjustment(
    base_episode_limit: int,
    debt_snapshot_or_meta: ConsolidationDebtSnapshot | Mapping[str, Any] | None,
    *,
    max_widened_cap: int = 32,
) -> int:
    """Widen episodic recall limit when sleep debt is elevated; zero change on zero-debt hot path."""
    base = max(1, int(base_episode_limit))
    if debt_snapshot_or_meta is None:
        return base

    if isinstance(debt_snapshot_or_meta, ConsolidationDebtSnapshot):
        elevated = debt_snapshot_or_meta.sleep_debt_elevated
        bonus = debt_snapshot_or_meta.episodic_budget_bonus
    elif isinstance(debt_snapshot_or_meta, Mapping):
        elevated = bool(debt_snapshot_or_meta.get("sleep_debt_elevated", False))
        try:
            bonus = int(debt_snapshot_or_meta.get("episodic_budget_bonus") or 0)
        except (TypeError, ValueError):
            bonus = 0
    else:
        return base

    if not elevated or bonus <= 0:
        return base

    cap = max(base, int(max_widened_cap))
    return min(cap, base + bonus)


@dataclass
class _DomainDebtState:
    pending_count: int = 0
    pending_timestamps: dict[str, datetime] | None = None
    oldest_untracked_ts: datetime | None = None
    last_consolidated_at: datetime | None = None
    skipped_windows: int = 0


class ConsolidationDebtLedger:
    """Per-(tenant_id, namespace) sleep-debt ledger for micro-sleep scheduling and recall."""

    def __init__(
        self,
        *,
        count_threshold: int = 18,
        age_threshold_seconds: float = 900.0,
        debt_score_threshold: float = 1.0,
        hard_cap_count: int = 200,
        max_episode_bonus: int = 6,
    ) -> None:
        self._lock = threading.RLock()
        self.count_threshold = max(1, int(count_threshold))
        self.age_threshold_seconds = max(1.0, float(age_threshold_seconds))
        self.debt_score_threshold = max(0.1, float(debt_score_threshold))
        self.hard_cap_count = max(self.count_threshold + 1, int(hard_cap_count))
        self.max_episode_bonus = max(1, int(max_episode_bonus))
        self._domains: dict[tuple[str, str], _DomainDebtState] = {}

    @staticmethod
    def _norm_scope(tenant_id: str, namespace: str | None) -> tuple[str, str]:
        t = str(tenant_id or "global").strip() or "global"
        ns = str(namespace or "default").strip() or "default"
        return (t, ns)

    def record_pending_episode(
        self,
        tenant_id: str,
        namespace: str | None = "default",
        *,
        episode_id: str = "",
        created_at: datetime | None = None,
        count: int = 1,
    ) -> ConsolidationDebtSnapshot:
        """Register newly written unconsolidated episode(s) in the backlog."""
        key = self._norm_scope(tenant_id, namespace)
        ts = _ensure_utc(created_at)
        inc = max(1, int(count))
        with self._lock:
            st = self._domains.setdefault(key, _DomainDebtState(pending_timestamps={}))
            if st.pending_timestamps is None:
                st.pending_timestamps = {}
            if episode_id:
                if episode_id not in st.pending_timestamps:
                    st.pending_count += 1
                st.pending_timestamps[episode_id] = ts
            else:
                st.pending_count += inc
                if st.oldest_untracked_ts is None or ts < st.oldest_untracked_ts:
                    st.oldest_untracked_ts = ts
            return self.get_snapshot(key[0], key[1], now=max(ts, datetime.now(UTC)))

    def record_skipped_window(
        self,
        tenant_id: str,
        namespace: str | None = "default",
        *,
        now: datetime | None = None,
    ) -> ConsolidationDebtSnapshot:
        """Record a skipped or deferred micro-sleep consolidation window."""
        key = self._norm_scope(tenant_id, namespace)
        with self._lock:
            st = self._domains.setdefault(key, _DomainDebtState(pending_timestamps={}))
            st.skipped_windows += 1
            return self.get_snapshot(key[0], key[1], now=now)

    def record_consolidation_completed(
        self,
        tenant_id: str,
        namespace: str | None = "default",
        *,
        consolidated_count: int | None = None,
        episode_ids: Iterable[str] | None = None,
        completed_at: datetime | None = None,
    ) -> ConsolidationDebtSnapshot:
        """Clear or decrement unconsolidated debt after a micro-sleep window succeeds."""
        key = self._norm_scope(tenant_id, namespace)
        done_ts = _ensure_utc(completed_at)
        with self._lock:
            st = self._domains.setdefault(key, _DomainDebtState(pending_timestamps={}))
            if st.pending_timestamps is None:
                st.pending_timestamps = {}

            removed = 0
            if episode_ids is not None:
                for eid in episode_ids:
                    if eid in st.pending_timestamps:
                        del st.pending_timestamps[eid]
                        removed += 1

            if consolidated_count is not None:
                dec = max(removed, max(0, int(consolidated_count)))
            elif episode_ids is not None:
                dec = removed
            else:
                dec = st.pending_count

            st.pending_count = max(0, st.pending_count - dec)
            if st.pending_count == 0:
                st.pending_timestamps.clear()
                st.oldest_untracked_ts = None
                st.skipped_windows = 0
            elif st.pending_timestamps and len(st.pending_timestamps) > st.pending_count:
                # Evict oldest tracked timestamps that were consolidated by count
                ordered_ids = sorted(
                    st.pending_timestamps,
                    key=lambda k: st.pending_timestamps[k] if st.pending_timestamps else done_ts,
                )
                excess = len(st.pending_timestamps) - st.pending_count
                for old_id in ordered_ids[:excess]:
                    del st.pending_timestamps[old_id]

            st.last_consolidated_at = done_ts
            return self.get_snapshot(key[0], key[1], now=done_ts)

    def get_snapshot(
        self,
        tenant_id: str,
        namespace: str | None = "default",
        *,
        now: datetime | None = None,
    ) -> ConsolidationDebtSnapshot:
        """Compute current sleep-debt score and bounded episodic budget widening."""
        key = self._norm_scope(tenant_id, namespace)
        ref_now = _ensure_utc(now)
        with self._lock:
            st = self._domains.get(key)
            if st is None or st.pending_count <= 0:
                since_last = (
                    max(0.0, (ref_now - st.last_consolidated_at).total_seconds())
                    if (st is not None and st.last_consolidated_at is not None)
                    else 0.0
                )
                return ConsolidationDebtSnapshot(
                    tenant_id=key[0],
                    namespace=key[1],
                    pending_unconsolidated_count=0,
                    oldest_unconsolidated_age_seconds=0.0,
                    seconds_since_last_consolidation=since_last,
                    skipped_window_count=st.skipped_windows if st is not None else 0,
                    debt_score=0.0,
                    sleep_debt_elevated=False,
                    hard_cap_fenced=False,
                    episodic_budget_bonus=0,
                    semantic_summary_label="",
                )

            candidates: list[datetime] = []
            if st.pending_timestamps:
                candidates.append(min(st.pending_timestamps.values()))
            if st.oldest_untracked_ts is not None:
                candidates.append(st.oldest_untracked_ts)

            oldest_age = (
                max(0.0, (ref_now - min(candidates)).total_seconds()) if candidates else 0.0
            )
            since_last = (
                max(0.0, (ref_now - st.last_consolidated_at).total_seconds())
                if st.last_consolidated_at is not None
                else oldest_age
            )

            count_ratio = st.pending_count / float(self.count_threshold)
            age_ratio = oldest_age / float(self.age_threshold_seconds)
            skip_penalty = 0.25 * st.skipped_windows
            debt_score = round(0.6 * count_ratio + 0.4 * age_ratio + skip_penalty, 4)

            elevated = (
                st.pending_count >= self.count_threshold
                or oldest_age >= self.age_threshold_seconds
                or debt_score >= self.debt_score_threshold
            )
            hard_cap = st.pending_count >= self.hard_cap_count

            if not elevated:
                bonus = 0
                label = ""
            else:
                scaled = max(1, round(debt_score * 2.0))
                bonus = min(self.max_episode_bonus, scaled)
                label = "provisional (consolidation debt)"

            return ConsolidationDebtSnapshot(
                tenant_id=key[0],
                namespace=key[1],
                pending_unconsolidated_count=st.pending_count,
                oldest_unconsolidated_age_seconds=oldest_age,
                seconds_since_last_consolidation=since_last,
                skipped_window_count=st.skipped_windows,
                debt_score=debt_score,
                sleep_debt_elevated=elevated,
                hard_cap_fenced=hard_cap,
                episodic_budget_bonus=bonus,
                semantic_summary_label=label,
            )

    def prioritized_backlog(
        self,
        *,
        tenant_id: str | None = None,
        now: datetime | None = None,
    ) -> list[ConsolidationDebtSnapshot]:
        """Order pending domains descending by debt_score so starved scopes consolidate first."""
        ref_now = _ensure_utc(now)
        with self._lock:
            snapshots: list[ConsolidationDebtSnapshot] = []
            for t_id, ns in list(self._domains.keys()):
                if tenant_id is not None and t_id != tenant_id:
                    continue
                snap = self.get_snapshot(t_id, ns, now=ref_now)
                if snap.pending_unconsolidated_count > 0:
                    snapshots.append(snap)
            snapshots.sort(
                key=lambda s: (
                    s.debt_score,
                    s.oldest_unconsolidated_age_seconds,
                    s.pending_unconsolidated_count,
                ),
                reverse=True,
            )
            return snapshots
