"""External Anchor Provenance: out-of-loop ground-truth anchors and drift bisection.

Prevents self-checking agents from validating their own ledger with self-selected
or schema-inside-loop anchors:
1. Externalized Anchor Queue: samples anchor requests from categories strictly
   outside the agent's internal ledger schema so the agent cannot cherry-pick
   confirming facts.
2. Out-of-Loop Provenance Classification: classifies recorded anchors as
   ``WEAK_SELF_SELECTED`` when category, author, or observation path overlaps the
   agent's internal ledger or action path, vs ``STRONG_OUT_OF_LOOP`` when drawn
   from an independent external category, author, and effect-read path.
3. Effect-Level Observation Guard: closes the execute-vs-effect gap by checking
   that effect anchors observe state via a path distinct from the write/action path.
4. Logarithmic Drift-Window Bisection: ``bisect_drift_window`` binary-searches
   sorted episodic checkpoints between ``last_good_ts`` and ``current_ts`` in
   ``O(log N)`` probes to isolate the exact drift onset interval.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

WEAK_SELF_SELECTED = "WEAK_SELF_SELECTED"
STRONG_OUT_OF_LOOP = "STRONG_OUT_OF_LOOP"


def _norm_token(value: str | None) -> str:
    return str(value or "").strip().lower()


def _ensure_utc(ts: datetime | None) -> datetime:
    if ts is None:
        return datetime.now(UTC)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def _compute_interval_hash(
    suspect_start: datetime | None,
    suspect_end: datetime | None,
    checkpoint_ids: Sequence[str],
) -> str:
    payload = "|".join(
        [
            suspect_start.isoformat() if suspect_start is not None else "none",
            suspect_end.isoformat() if suspect_end is not None else "none",
            ",".join(checkpoint_ids),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AnchorRequest:
    """Out-of-loop anchor request queued for external verification."""

    request_id: str
    category: str
    prompt: str
    expected_effect_path: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class ExternalAnchorRecord:
    """Recorded ground-truth anchor with provenance classification."""

    anchor_id: str
    fact: str
    source_category: str
    author: str
    obtained_via_path: str
    ts: datetime
    provenance_class: str
    weak_reasons: tuple[str, ...] = ()
    agrees_with_ledger: bool = True
    action_path: str | None = None
    request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_strong(self) -> bool:
        return self.provenance_class == STRONG_OUT_OF_LOOP

    @property
    def satisfies_session_anchor(self) -> bool:
        return self.is_strong


@dataclass(frozen=True)
class EpisodicCheckpoint:
    """Timestamped episodic state checkpoint for binary drift localization."""

    checkpoint_id: str
    ts: datetime
    ledger_state_hash: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DriftBisectionResult:
    """Result of logarithmic drift-window bisection across episodic checkpoints."""

    drift_detected: bool
    suspect_start: datetime | None
    suspect_end: datetime | None
    onset_checkpoint_id: str | None
    last_good_checkpoint_id: str | None
    suspect_checkpoint_ids: tuple[str, ...]
    probes_executed: int
    total_candidates: int
    interval_hash: str
    reason: str = ""


@dataclass(frozen=True)
class EffectObservationVerdict:
    """Outcome of independent effect-path verification before DONE promotion."""

    verified: bool
    independent_path: bool
    provenance_class: str
    reason: str
    anchor_id: str | None = None


class ExternalAnchorRegistry:
    """Registry enforcing out-of-loop anchor provenance and drift bisection."""

    def __init__(
        self,
        *,
        internal_ledger_categories: Iterable[str] = (),
        agent_authors: Iterable[str] = (),
        external_categories: Iterable[str] = (),
    ) -> None:
        self._internal_categories: set[str] = {
            _norm_token(c) for c in internal_ledger_categories if _norm_token(c)
        }
        self._agent_authors: set[str] = {_norm_token(a) for a in agent_authors if _norm_token(a)}
        self._external_categories: set[str] = {
            _norm_token(c) for c in external_categories if _norm_token(c)
        }
        self._request_queue: deque[AnchorRequest] = deque()
        self._anchors: list[ExternalAnchorRecord] = []
        self._anchor_index: dict[str, ExternalAnchorRecord] = {}

    @property
    def internal_categories(self) -> frozenset[str]:
        return frozenset(self._internal_categories)

    @property
    def agent_authors(self) -> frozenset[str]:
        return frozenset(self._agent_authors)

    @property
    def anchors(self) -> tuple[ExternalAnchorRecord, ...]:
        return tuple(self._anchors)

    @property
    def pending_requests(self) -> tuple[AnchorRequest, ...]:
        return tuple(self._request_queue)

    def register_internal_category(self, category: str) -> None:
        norm = _norm_token(category)
        if norm:
            self._internal_categories.add(norm)

    def register_agent_author(self, author: str) -> None:
        norm = _norm_token(author)
        if norm:
            self._agent_authors.add(norm)

    def enqueue_external_request(
        self,
        *,
        request_id: str,
        category: str,
        prompt: str,
        expected_effect_path: str = "external_canonical_read",
    ) -> AnchorRequest:
        """Queue an out-of-loop anchor request, rejecting internal ledger categories."""
        norm_cat = _norm_token(category)
        if not norm_cat:
            raise ValueError("Anchor request category must be non-empty.")
        if norm_cat in self._internal_categories:
            raise ValueError(
                f"Category '{norm_cat}' overlaps internal ledger schema and cannot enter the "
                "out-of-loop anchor request queue."
            )
        req = AnchorRequest(
            request_id=request_id,
            category=norm_cat,
            prompt=prompt,
            expected_effect_path=_norm_token(expected_effect_path) or "external_canonical_read",
        )
        self._external_categories.add(norm_cat)
        self._request_queue.append(req)
        return req

    def pop_next_request(self) -> AnchorRequest | None:
        if not self._request_queue:
            return None
        return self._request_queue.popleft()

    def classify_provenance(
        self,
        *,
        source_category: str,
        author: str,
        obtained_via_path: str,
        action_path: str | None = None,
        agent_self_selected: bool = False,
        request_id: str | None = None,
    ) -> tuple[str, tuple[str, ...]]:
        """Classify anchor provenance as ``STRONG_OUT_OF_LOOP`` or ``WEAK_SELF_SELECTED``."""
        reasons: list[str] = []
        norm_cat = _norm_token(source_category)
        norm_author = _norm_token(author)
        norm_obs_path = _norm_token(obtained_via_path)
        norm_action_path = _norm_token(action_path)

        if not norm_cat or norm_cat in self._internal_categories:
            reasons.append("category_overlaps_internal_ledger")
        if not norm_author or norm_author in self._agent_authors:
            reasons.append("author_overlaps_internal_agent")
        if agent_self_selected:
            reasons.append("agent_self_selected_anchor")
        if norm_action_path and norm_obs_path == norm_action_path:
            reasons.append("observation_path_matches_action_path")
        if self._external_categories and norm_cat not in self._external_categories:
            if request_id is None and norm_cat not in self._internal_categories:
                # Unregistered external category without out-of-loop queue request is still allowed
                # when author and path are independent, unless self-selected.
                pass

        if reasons:
            return WEAK_SELF_SELECTED, tuple(reasons)
        return STRONG_OUT_OF_LOOP, ()

    def record_anchor(
        self,
        *,
        anchor_id: str,
        fact: str,
        source_category: str,
        author: str,
        obtained_via_path: str,
        ts: datetime | None = None,
        agrees_with_ledger: bool = True,
        action_path: str | None = None,
        agent_self_selected: bool = False,
        request_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExternalAnchorRecord:
        """Tag and store an external anchor with out-of-loop provenance."""
        provenance_class, weak_reasons = self.classify_provenance(
            source_category=source_category,
            author=author,
            obtained_via_path=obtained_via_path,
            action_path=action_path,
            agent_self_selected=agent_self_selected,
            request_id=request_id,
        )
        record = ExternalAnchorRecord(
            anchor_id=anchor_id,
            fact=fact,
            source_category=_norm_token(source_category),
            author=_norm_token(author),
            obtained_via_path=_norm_token(obtained_via_path),
            ts=_ensure_utc(ts),
            provenance_class=provenance_class,
            weak_reasons=weak_reasons,
            agrees_with_ledger=bool(agrees_with_ledger),
            action_path=_norm_token(action_path) if action_path else None,
            request_id=request_id,
            metadata=dict(metadata) if metadata else {},
        )
        self._anchors.append(record)
        self._anchor_index[anchor_id] = record
        return record

    def session_anchor_satisfied(self, anchor_ids: Iterable[str] | None = None) -> bool:
        """Return True only when at least one STRONG_OUT_OF_LOOP anchor exists."""
        if anchor_ids is None:
            candidates: Iterable[ExternalAnchorRecord] = self._anchors
        else:
            candidates = [
                self._anchor_index[aid] for aid in anchor_ids if aid in self._anchor_index
            ]
        return any(rec.satisfies_session_anchor for rec in candidates)

    def verify_effect_read(
        self,
        *,
        anchor_id: str,
        fact: str,
        source_category: str,
        author: str,
        action_path: str,
        effect_read_path: str,
        effect_matches_intent: bool,
        ts: datetime | None = None,
    ) -> EffectObservationVerdict:
        """Verify an action's real-world effect via a distinct non-action read path."""
        rec = self.record_anchor(
            anchor_id=anchor_id,
            fact=fact,
            source_category=source_category,
            author=author,
            obtained_via_path=effect_read_path,
            ts=ts,
            agrees_with_ledger=effect_matches_intent,
            action_path=action_path,
        )
        independent_path = _norm_token(effect_read_path) != _norm_token(action_path)
        if not independent_path:
            return EffectObservationVerdict(
                verified=False,
                independent_path=False,
                provenance_class=rec.provenance_class,
                reason="effect_read_path_must_differ_from_action_path",
                anchor_id=rec.anchor_id,
            )
        if not rec.is_strong:
            return EffectObservationVerdict(
                verified=False,
                independent_path=True,
                provenance_class=rec.provenance_class,
                reason="weak_anchor_provenance:" + ",".join(rec.weak_reasons),
                anchor_id=rec.anchor_id,
            )
        if not effect_matches_intent:
            return EffectObservationVerdict(
                verified=False,
                independent_path=True,
                provenance_class=rec.provenance_class,
                reason="effect_mismatch_detected",
                anchor_id=rec.anchor_id,
            )
        return EffectObservationVerdict(
            verified=True,
            independent_path=True,
            provenance_class=rec.provenance_class,
            reason="independent_effect_verified",
            anchor_id=rec.anchor_id,
        )

    def bisect_drift_window(
        self,
        *,
        checkpoints: Sequence[EpisodicCheckpoint],
        last_good_anchor: ExternalAnchorRecord | datetime,
        current_anchor: ExternalAnchorRecord | datetime,
        external_agrees_fn: Callable[[EpisodicCheckpoint], bool],
        max_probes: int | None = None,
    ) -> DriftBisectionResult:
        """Logarithmic binary search over sorted checkpoints to isolate exact drift onset.

        ``external_agrees_fn(cp)`` returns ``True`` if the external out-of-loop ground
        truth still agrees with the ledger at ``cp``, and ``False`` once drift occurred.
        """
        start_ts = _ensure_utc(
            last_good_anchor.ts
            if isinstance(last_good_anchor, ExternalAnchorRecord)
            else last_good_anchor
        )
        end_ts = _ensure_utc(
            current_anchor.ts
            if isinstance(current_anchor, ExternalAnchorRecord)
            else current_anchor
        )
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts

        window = sorted(
            (cp for cp in checkpoints if start_ts <= _ensure_utc(cp.ts) <= end_ts),
            key=lambda cp: _ensure_utc(cp.ts),
        )
        if not window:
            return DriftBisectionResult(
                drift_detected=False,
                suspect_start=start_ts,
                suspect_end=end_ts,
                onset_checkpoint_id=None,
                last_good_checkpoint_id=None,
                suspect_checkpoint_ids=(),
                probes_executed=0,
                total_candidates=0,
                interval_hash=_compute_interval_hash(start_ts, end_ts, ()),
                reason="no_checkpoints_in_window",
            )

        lo = 0
        hi = len(window) - 1
        probes = 0
        first_bad_idx: int | None = None
        last_good_idx: int | None = None
        probe_limit = max_probes if max_probes is not None and max_probes > 0 else len(window) + 2

        while lo <= hi and probes < probe_limit:
            mid = (lo + hi) // 2
            probes += 1
            if external_agrees_fn(window[mid]):
                last_good_idx = mid
                lo = mid + 1
            else:
                first_bad_idx = mid
                hi = mid - 1

        if first_bad_idx is None:
            return DriftBisectionResult(
                drift_detected=False,
                suspect_start=None,
                suspect_end=None,
                onset_checkpoint_id=None,
                last_good_checkpoint_id=window[last_good_idx].checkpoint_id
                if last_good_idx is not None
                else None,
                suspect_checkpoint_ids=(),
                probes_executed=probes,
                total_candidates=len(window),
                interval_hash=_compute_interval_hash(None, None, ()),
                reason="all_probed_checkpoints_agreed",
            )

        onset_cp = window[first_bad_idx]
        prev_good_cp = (
            window[first_bad_idx - 1]
            if first_bad_idx > 0
            else (window[last_good_idx] if last_good_idx is not None else None)
        )
        suspect_start = _ensure_utc(prev_good_cp.ts) if prev_good_cp is not None else start_ts
        suspect_end = _ensure_utc(onset_cp.ts)
        suspect_ids: tuple[str, ...] = (
            (prev_good_cp.checkpoint_id, onset_cp.checkpoint_id)
            if prev_good_cp is not None
            else (onset_cp.checkpoint_id,)
        )

        # If probe_limit interrupted early, include remaining unprobed bracket [lo..first_bad_idx]
        if lo <= hi and first_bad_idx > lo:
            suspect_ids = tuple(cp.checkpoint_id for cp in window[lo : first_bad_idx + 1])
            suspect_start = _ensure_utc(window[lo].ts)

        return DriftBisectionResult(
            drift_detected=True,
            suspect_start=suspect_start,
            suspect_end=suspect_end,
            onset_checkpoint_id=onset_cp.checkpoint_id,
            last_good_checkpoint_id=prev_good_cp.checkpoint_id
            if prev_good_cp is not None
            else None,
            suspect_checkpoint_ids=suspect_ids,
            probes_executed=probes,
            total_candidates=len(window),
            interval_hash=_compute_interval_hash(suspect_start, suspect_end, suspect_ids),
            reason="drift_onset_localized" if lo > hi else "probe_budget_exhausted_bracket",
        )


__all__ = [
    "STRONG_OUT_OF_LOOP",
    "WEAK_SELF_SELECTED",
    "AnchorRequest",
    "DriftBisectionResult",
    "EffectObservationVerdict",
    "EpisodicCheckpoint",
    "ExternalAnchorRecord",
    "ExternalAnchorRegistry",
]
