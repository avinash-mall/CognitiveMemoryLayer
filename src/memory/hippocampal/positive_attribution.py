"""Positive attribution statuses, provenance-of-provenance, and suspect lineage propagation.

Replaces null-derived attribution archaeology with explicit, indexable positive statuses:
1. Positive Statuses: missing or empty attribution status always normalizes to
   ``ATTRIBUTION_UNKNOWN`` (and ``ATTRIBUTION_STAMPED`` without a ``deploy_id``
   downgrades to ``ATTRIBUTION_UNKNOWN``).
2. Provenance of Provenance: every judgment records ``assigned_via``, ``assigned_by``,
   and ``assigned_at`` in an append-only ``AttributionJudgmentEvent`` log.
3. Append-Only Overturns: overturning an earlier judgment appends a new event linked via
   ``overturns_event_id`` without mutating prior rows.
4. Instrumentation-Lie Detection: registered ``DeployWindowSpec`` bounds detect when a
   stamped ``deploy_id`` claims a write timestamp outside its deploy window, recording
   a first-class ``StampWindowDisagreement``.
5. Suspect Lineage Propagation: derived summaries inherit
   ``ATTRIBUTION_SUSPECT_PROPAGATED`` if any source record is suspect, missing, or has
   a ``StampWindowDisagreement``.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

ATTRIBUTION_STAMPED = "stamped"
ATTRIBUTION_LEGACY_PATH = "legacy_path"
ATTRIBUTION_MANUAL = "manual"
ATTRIBUTION_PRE_INSTRUMENTATION = "pre_instrumentation"
ATTRIBUTION_UNKNOWN = "unknown"
ATTRIBUTION_SUSPECT_PROPAGATED = "suspect_propagated"

VALID_ATTRIBUTION_STATUSES = frozenset(
    {
        ATTRIBUTION_STAMPED,
        ATTRIBUTION_LEGACY_PATH,
        ATTRIBUTION_MANUAL,
        ATTRIBUTION_PRE_INSTRUMENTATION,
        ATTRIBUTION_UNKNOWN,
        ATTRIBUTION_SUSPECT_PROPAGATED,
    }
)

SUSPECT_ATTRIBUTION_STATUSES = frozenset(
    {
        ATTRIBUTION_LEGACY_PATH,
        ATTRIBUTION_MANUAL,
        ATTRIBUTION_PRE_INSTRUMENTATION,
        ATTRIBUTION_UNKNOWN,
        ATTRIBUTION_SUSPECT_PROPAGATED,
    }
)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _clean_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped if stripped else None


@dataclass(frozen=True)
class DeployWindowSpec:
    """Registered valid active timestamp interval for a deploy identifier."""

    deploy_id: str
    window_start: datetime
    window_end: datetime | None = None


@dataclass(frozen=True)
class AttributionJudgmentEvent:
    """Immutable, append-only attribution judgment with provenance-of-provenance."""

    event_id: str
    record_id: str
    attribution_status: str
    deploy_id: str | None
    assigned_via: str
    assigned_by: str
    assigned_at: datetime
    overturns_event_id: str | None = None
    remediation_window_id: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class StampWindowDisagreement:
    """First-class finding emitted when a stamped deploy_id falls outside its deploy window."""

    record_id: str
    stamped_deploy_id: str
    written_at: datetime
    expected_window_start: datetime
    expected_window_end: datetime | None
    finding_kind: str = "stamp_outside_deploy_window"


@dataclass(frozen=True)
class WindowClosureEvent:
    """Explicit auditable closure event requiring a verified condition (silence != closure)."""

    closure_id: str
    window_id: str
    verified_condition: str
    resolved_record_ids: tuple[str, ...]
    assigned_via: str
    assigned_at: datetime


class PositiveAttributionLedger:
    """Append-only ledger of positive attribution judgments and O(1)/O(K) status indexes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._deploy_windows: dict[str, DeployWindowSpec] = {}
        self._events: list[AttributionJudgmentEvent] = []
        self._history: dict[str, list[AttributionJudgmentEvent]] = {}
        self._active_events: dict[str, AttributionJudgmentEvent] = {}
        self._status_index: dict[str, set[str]] = {
            status: set() for status in VALID_ATTRIBUTION_STATUSES
        }
        self._disagreements: list[StampWindowDisagreement] = []
        self._disagreement_record_ids: set[str] = set()
        self._closures: list[WindowClosureEvent] = []

    def register_deploy_window(self, spec: DeployWindowSpec) -> None:
        """Register the active timestamp window for a deploy ID."""
        clean_deploy_id = str(spec.deploy_id).strip()
        if not clean_deploy_id:
            raise ValueError("DeployWindowSpec.deploy_id must be non-empty.")
        start_utc = _to_utc(spec.window_start)
        end_utc = _to_utc(spec.window_end) if spec.window_end is not None else None
        if end_utc is not None and start_utc > end_utc:
            raise ValueError("DeployWindowSpec.window_start must be <= window_end.")
        normalized = DeployWindowSpec(
            deploy_id=clean_deploy_id,
            window_start=start_utc,
            window_end=end_utc,
        )
        with self._lock:
            self._deploy_windows[clean_deploy_id] = normalized

    @staticmethod
    def _normalize_status(status: str | None, deploy_id: str | None) -> str:
        if status is None or not str(status).strip():
            return ATTRIBUTION_UNKNOWN
        norm = str(status).strip().lower()
        if norm not in VALID_ATTRIBUTION_STATUSES:
            raise ValueError(f"Unsupported attribution_status: {status!r}")
        if norm == ATTRIBUTION_STAMPED and deploy_id is None:
            return ATTRIBUTION_UNKNOWN
        return norm

    def _append_event_locked(
        self,
        *,
        record_id: str,
        status: str,
        deploy_id: str | None,
        assigned_via: str,
        assigned_by: str,
        assigned_at: datetime,
        overturns_event_id: str | None = None,
        remediation_window_id: str | None = None,
        reason: str = "",
    ) -> AttributionJudgmentEvent:
        prior = self._active_events.get(record_id)
        if prior is not None:
            self._status_index[prior.attribution_status].discard(record_id)
            if overturns_event_id is None:
                overturns_event_id = prior.event_id

        event = AttributionJudgmentEvent(
            event_id=f"attr-{uuid4().hex[:12]}",
            record_id=record_id,
            attribution_status=status,
            deploy_id=deploy_id,
            assigned_via=assigned_via,
            assigned_by=assigned_by,
            assigned_at=assigned_at,
            overturns_event_id=overturns_event_id,
            remediation_window_id=remediation_window_id,
            reason=reason,
        )
        self._events.append(event)
        self._history.setdefault(record_id, []).append(event)
        self._active_events[record_id] = event
        self._status_index[status].add(record_id)
        return event

    def record_write_attribution(
        self,
        *,
        record_id: str,
        written_at: datetime,
        attribution_status: str | None,
        deploy_id: str | None = None,
        assigned_via: str = "write_gate_default",
        assigned_by: str = "hippocampal_writer",
        assigned_at: datetime | None = None,
        reason: str = "",
    ) -> AttributionJudgmentEvent:
        """Record an initial positive attribution judgment and check deploy-window consistency."""
        clean_rec_id = str(record_id).strip()
        if not clean_rec_id:
            raise ValueError("record_id must be non-empty.")
        clean_via = str(assigned_via).strip()
        if not clean_via:
            raise ValueError("assigned_via must be non-empty.")
        clean_by = str(assigned_by).strip()
        if not clean_by:
            raise ValueError("assigned_by must be non-empty.")

        clean_deploy_id = _clean_opt_str(deploy_id)
        norm_status = self._normalize_status(attribution_status, clean_deploy_id)
        written_utc = _to_utc(written_at)
        assigned_utc = _to_utc(assigned_at) if assigned_at is not None else datetime.now(UTC)

        with self._lock:
            event = self._append_event_locked(
                record_id=clean_rec_id,
                status=norm_status,
                deploy_id=clean_deploy_id,
                assigned_via=clean_via,
                assigned_by=clean_by,
                assigned_at=assigned_utc,
                reason=str(reason),
            )
            if clean_deploy_id is not None and clean_deploy_id in self._deploy_windows:
                spec = self._deploy_windows[clean_deploy_id]
                outside_start = written_utc < spec.window_start
                outside_end = spec.window_end is not None and written_utc > spec.window_end
                if outside_start or outside_end:
                    self._disagreements.append(
                        StampWindowDisagreement(
                            record_id=clean_rec_id,
                            stamped_deploy_id=clean_deploy_id,
                            written_at=written_utc,
                            expected_window_start=spec.window_start,
                            expected_window_end=spec.window_end,
                        )
                    )
                    self._disagreement_record_ids.add(clean_rec_id)
            return event

    def overturn_attribution(
        self,
        *,
        record_id: str,
        new_status: str,
        assigned_via: str,
        assigned_by: str,
        remediation_window_id: str | None = None,
        deploy_id: str | None = None,
        reason: str = "",
        assigned_at: datetime | None = None,
    ) -> AttributionJudgmentEvent:
        """Append an overturning judgment event without mutating prior events."""
        clean_rec_id = str(record_id).strip()
        if not clean_rec_id:
            raise ValueError("record_id must be non-empty.")
        clean_via = str(assigned_via).strip()
        if not clean_via:
            raise ValueError("assigned_via must be non-empty.")
        clean_by = str(assigned_by).strip()
        if not clean_by:
            raise ValueError("assigned_by must be non-empty.")

        clean_deploy_id = _clean_opt_str(deploy_id)
        clean_window_id = _clean_opt_str(remediation_window_id)
        if not str(new_status or "").strip():
            raise ValueError("new_status must be non-empty.")
        norm_status = self._normalize_status(new_status, clean_deploy_id)
        assigned_utc = _to_utc(assigned_at) if assigned_at is not None else datetime.now(UTC)

        with self._lock:
            prior = self._active_events.get(clean_rec_id)
            if prior is None:
                raise ValueError(f"Cannot overturn unknown record_id: {clean_rec_id!r}")
            return self._append_event_locked(
                record_id=clean_rec_id,
                status=norm_status,
                deploy_id=clean_deploy_id,
                assigned_via=clean_via,
                assigned_by=clean_by,
                assigned_at=assigned_utc,
                overturns_event_id=prior.event_id,
                remediation_window_id=clean_window_id,
                reason=str(reason),
            )

    def propagate_to_derived_summary(
        self,
        *,
        summary_id: str,
        source_record_ids: Sequence[str],
        assigned_via: str = "consolidation_lineage",
        assigned_by: str = "consolidator",
        assigned_at: datetime | None = None,
    ) -> AttributionJudgmentEvent:
        """Propagate suspect attribution lineage onto a derived summary record."""
        clean_summary_id = str(summary_id).strip()
        if not clean_summary_id:
            raise ValueError("summary_id must be non-empty.")
        clean_via = str(assigned_via).strip()
        if not clean_via:
            raise ValueError("assigned_via must be non-empty.")
        clean_by = str(assigned_by).strip()
        if not clean_by:
            raise ValueError("assigned_by must be non-empty.")

        assigned_utc = _to_utc(assigned_at) if assigned_at is not None else datetime.now(UTC)
        clean_sources = [str(sid).strip() for sid in source_record_ids if str(sid).strip()]

        with self._lock:
            is_suspect = len(clean_sources) == 0
            source_deploys: set[str] = set()
            suspect_reasons: list[str] = []
            for src_id in clean_sources:
                active = self._active_events.get(src_id)
                if active is None:
                    is_suspect = True
                    suspect_reasons.append(f"missing:{src_id}")
                elif active.attribution_status in SUSPECT_ATTRIBUTION_STATUSES:
                    is_suspect = True
                    suspect_reasons.append(f"{active.attribution_status}:{src_id}")
                elif src_id in self._disagreement_record_ids:
                    is_suspect = True
                    suspect_reasons.append(f"stamp_window_disagreement:{src_id}")
                elif active.deploy_id:
                    source_deploys.add(active.deploy_id)

            if is_suspect:
                status = ATTRIBUTION_SUSPECT_PROPAGATED
                derived_deploy_id: str | None = None
                reason = (
                    "propagated_suspect_lineage:" + ",".join(suspect_reasons)
                    if suspect_reasons
                    else "empty_source_lineage"
                )
            else:
                status = ATTRIBUTION_STAMPED
                derived_deploy_id = (
                    next(iter(source_deploys))
                    if len(source_deploys) == 1
                    else "derived_summary_lineage"
                )
                reason = "all_sources_clean_stamped"

            return self._append_event_locked(
                record_id=clean_summary_id,
                status=status,
                deploy_id=derived_deploy_id,
                assigned_via=clean_via,
                assigned_by=clean_by,
                assigned_at=assigned_utc,
                reason=reason,
            )

    def query_by_status(self, status: str) -> tuple[str, ...]:
        """Return record IDs currently holding ``status`` via the status index."""
        norm = str(status).strip().lower()
        if norm not in VALID_ATTRIBUTION_STATUSES:
            raise ValueError(f"Unsupported attribution_status: {status!r}")
        with self._lock:
            return tuple(sorted(self._status_index[norm]))

    def query_suspect_records(self) -> tuple[str, ...]:
        """Return all record IDs currently holding any suspect attribution status."""
        with self._lock:
            found: set[str] = set()
            for status in SUSPECT_ATTRIBUTION_STATUSES:
                found.update(self._status_index[status])
            return tuple(sorted(found))

    def stamp_window_disagreements(self) -> tuple[StampWindowDisagreement, ...]:
        """Return all recorded stamp-vs-deploy-window disagreements."""
        with self._lock:
            return tuple(self._disagreements)

    def close_suspect_window(
        self,
        *,
        window_id: str,
        verified_condition: str,
        resolved_record_ids: Sequence[str],
        assigned_via: str,
        assigned_at: datetime | None = None,
    ) -> WindowClosureEvent:
        """Record an explicit window closure backed by a verified condition."""
        clean_window = str(window_id).strip()
        if not clean_window:
            raise ValueError("window_id must be non-empty.")
        clean_condition = str(verified_condition).strip()
        if not clean_condition:
            raise ValueError("verified_condition must be non-empty (silence is not closure).")
        clean_via = str(assigned_via).strip()
        if not clean_via:
            raise ValueError("assigned_via must be non-empty.")

        resolved = tuple(str(rid).strip() for rid in resolved_record_ids if str(rid).strip())
        assigned_utc = _to_utc(assigned_at) if assigned_at is not None else datetime.now(UTC)
        closure = WindowClosureEvent(
            closure_id=f"wclose-{uuid4().hex[:12]}",
            window_id=clean_window,
            verified_condition=clean_condition,
            resolved_record_ids=resolved,
            assigned_via=clean_via,
            assigned_at=assigned_utc,
        )
        with self._lock:
            self._closures.append(closure)
        return closure

    def window_closures(self) -> tuple[WindowClosureEvent, ...]:
        """Return all recorded ``WindowClosureEvent`` records."""
        with self._lock:
            return tuple(self._closures)

    def history_for_record(self, record_id: str) -> tuple[AttributionJudgmentEvent, ...]:
        """Return the full append-only judgment history for ``record_id``."""
        clean_rec_id = str(record_id).strip()
        with self._lock:
            return tuple(self._history.get(clean_rec_id, ()))


__all__ = [
    "ATTRIBUTION_LEGACY_PATH",
    "ATTRIBUTION_MANUAL",
    "ATTRIBUTION_PRE_INSTRUMENTATION",
    "ATTRIBUTION_STAMPED",
    "ATTRIBUTION_SUSPECT_PROPAGATED",
    "ATTRIBUTION_UNKNOWN",
    "SUSPECT_ATTRIBUTION_STATUSES",
    "VALID_ATTRIBUTION_STATUSES",
    "AttributionJudgmentEvent",
    "DeployWindowSpec",
    "PositiveAttributionLedger",
    "StampWindowDisagreement",
    "WindowClosureEvent",
]
