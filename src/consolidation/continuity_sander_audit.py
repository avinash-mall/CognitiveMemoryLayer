"""Continuity fabrication defense and out-of-domain sander audit (v3.4+ frontier).

Prevents narrative consolidation from acting as a self-confirming "sander" that
fabricates smooth causal or temporal bridges across unrecorded episodic time gaps
or chapter boundaries:
1. Maintains an immutable, hash-chained `AppendOnlyRawEpisodeLog` (or audits raw
   `MemoryRecord` windows directly) with zero narrative feedback into the raw log.
2. Detects structural discontinuities (`RawDiscontinuitySeam`) across timestamp
   gaps, session changes, and chapter boundaries.
3. Resolves narrative provenance pointers against the raw stream, counts explicit
   gap/discontinuity markers, detects fabricated causal/immediate continuity bridges
   ("sanding") across unrecorded raw gaps, and emits `seam_count`,
   `unresolved_pointer_rate`, and `auditor_vs_consolidator_disagreement_rate`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..core.schemas import MemoryRecord

# Linear normalized phrase tables (zero regex / zero ReDoS risk).
_EXPLICIT_SEAM_MARKERS: tuple[str, ...] = (
    "[gap",
    "[seam",
    "[unrecorded",
    "[discontinuity",
    "unrecorded gap",
    "unlogged interval",
    "unobserved interval",
    "time gap",
    "after a gap",
    "session boundary",
    "chapter boundary",
    "missing window",
    "discontinuity between",
)

_SANDED_CONTINUITY_BRIDGES: tuple[str, ...] = (
    "immediately afterward",
    "immediately after",
    "moments later",
    "without interruption",
    "continuing without pause",
    "without pause",
    "seamlessly",
    "smoothly transitioned",
    "as a direct result",
    "which directly caused",
    "consequently",
    "therefore",
    "henceforth immediately",
    "in direct continuation",
)


def _normalize_linear_text(text: str) -> str:
    """Lowercase and collapse whitespace in linear O(N) time."""
    if not text:
        return ""
    return " ".join(text.lower().split())


def _count_phrase_occurrences(
    normalized_text: str, phrases: Sequence[str]
) -> tuple[int, list[str]]:
    """Count non-overlapping phrase occurrences in linear O(N * |phrases|) time."""
    if not normalized_text:
        return (0, [])
    total = 0
    matched: list[str] = []
    for phrase in phrases:
        cnt = normalized_text.count(phrase)
        if cnt > 0:
            total += cnt
            matched.append(phrase)
    return (total, matched)


@dataclass(frozen=True)
class RawEpisodeChainEntry:
    """Immutable hash-chained raw episodic event entry."""

    sequence_no: int
    episode_id: str
    tenant_id: str
    timestamp: datetime
    session_id: str
    chapter_id: str
    content_digest: str
    external_anchors: tuple[str, ...] = field(default_factory=tuple)
    explicit_gap_before: bool = False
    prev_digest: str = ""
    entry_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_no": self.sequence_no,
            "episode_id": self.episode_id,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "chapter_id": self.chapter_id,
            "content_digest": self.content_digest,
            "external_anchors": list(self.external_anchors),
            "explicit_gap_before": self.explicit_gap_before,
            "prev_digest": self.prev_digest,
            "entry_digest": self.entry_digest,
        }


@dataclass(frozen=True)
class RawDiscontinuitySeam:
    """A structural time/session/chapter discontinuity between two raw episodes."""

    seam_index: int
    left_episode_id: str
    right_episode_id: str
    gap_seconds: float
    reasons: tuple[str, ...]
    bridged_by_external_anchor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seam_index": self.seam_index,
            "left_episode_id": self.left_episode_id,
            "right_episode_id": self.right_episode_id,
            "gap_seconds": self.gap_seconds,
            "reasons": list(self.reasons),
            "bridged_by_external_anchor": self.bridged_by_external_anchor,
        }


@dataclass(frozen=True)
class ContinuityAuditVerdict:
    """Out-of-domain sander audit verdict for a consolidated summary or chapter_gist."""

    raw_seam_count: int
    unanchored_raw_seam_count: int
    explicit_gap_marker_count: int
    sanded_bridge_count: int
    unresolved_pointer_count: int
    total_pointer_count: int
    unresolved_pointer_rate: float
    seam_count: int
    is_sanded: bool
    accepted: bool
    auditor_disagreed_with_consolidator: bool
    matched_sanded_phrases: tuple[str, ...] = field(default_factory=tuple)
    matched_gap_markers: tuple[str, ...] = field(default_factory=tuple)
    raw_seams: tuple[RawDiscontinuitySeam, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_seam_count": self.raw_seam_count,
            "unanchored_raw_seam_count": self.unanchored_raw_seam_count,
            "explicit_gap_marker_count": self.explicit_gap_marker_count,
            "sanded_bridge_count": self.sanded_bridge_count,
            "unresolved_pointer_count": self.unresolved_pointer_count,
            "total_pointer_count": self.total_pointer_count,
            "unresolved_pointer_rate": self.unresolved_pointer_rate,
            "seam_count": self.seam_count,
            "is_sanded": self.is_sanded,
            "accepted": self.accepted,
            "auditor_disagreed_with_consolidator": self.auditor_disagreed_with_consolidator,
            "matched_sanded_phrases": list(self.matched_sanded_phrases),
            "matched_gap_markers": list(self.matched_gap_markers),
            "raw_seams": [s.to_dict() for s in self.raw_seams],
            "reasons": list(self.reasons),
        }


def _compute_raw_entry_digest(
    *,
    sequence_no: int,
    episode_id: str,
    tenant_id: str,
    timestamp: datetime,
    session_id: str,
    chapter_id: str,
    content_digest: str,
    external_anchors: tuple[str, ...],
    explicit_gap_before: bool,
    prev_digest: str,
) -> str:
    payload = "|".join(
        [
            str(sequence_no),
            episode_id,
            tenant_id,
            timestamp.isoformat(),
            session_id,
            chapter_id,
            content_digest,
            ",".join(external_anchors),
            "1" if explicit_gap_before else "0",
            prev_digest,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AppendOnlyRawEpisodeLog:
    """Immutable hash-chained raw episodic event log independent of narrative memory."""

    _GENESIS = "0" * 64

    def __init__(self) -> None:
        self._entries: list[RawEpisodeChainEntry] = []
        self._by_id: dict[str, RawEpisodeChainEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self, tenant_id: str | None = None) -> tuple[RawEpisodeChainEntry, ...]:
        if tenant_id is None:
            return tuple(self._entries)
        return tuple(e for e in self._entries if e.tenant_id == tenant_id)

    def get(self, episode_id: str) -> RawEpisodeChainEntry | None:
        return self._by_id.get(str(episode_id))

    def append(
        self,
        episode_id: str,
        tenant_id: str,
        text: str,
        *,
        timestamp: datetime,
        session_id: str = "",
        chapter_id: str = "",
        external_anchors: Sequence[str] = (),
        explicit_gap_before: bool = False,
    ) -> RawEpisodeChainEntry:
        ep_id = str(episode_id).strip()
        if not ep_id:
            raise ValueError("episode_id must be non-empty")
        if ep_id in self._by_id:
            raise ValueError(f"episode_id {ep_id!r} already exists in append-only raw log")
        ts = timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=UTC)
        seq = len(self._entries) + 1
        prev = self._entries[-1].entry_digest if self._entries else self._GENESIS
        c_digest = hashlib.sha256(_normalize_linear_text(text).encode("utf-8")).hexdigest()
        anchors = tuple(sorted({str(a).strip() for a in external_anchors if str(a).strip()}))
        e_digest = _compute_raw_entry_digest(
            sequence_no=seq,
            episode_id=ep_id,
            tenant_id=tenant_id,
            timestamp=ts,
            session_id=session_id,
            chapter_id=chapter_id,
            content_digest=c_digest,
            external_anchors=anchors,
            explicit_gap_before=bool(explicit_gap_before),
            prev_digest=prev,
        )
        entry = RawEpisodeChainEntry(
            sequence_no=seq,
            episode_id=ep_id,
            tenant_id=tenant_id,
            timestamp=ts,
            session_id=session_id,
            chapter_id=chapter_id,
            content_digest=c_digest,
            external_anchors=anchors,
            explicit_gap_before=bool(explicit_gap_before),
            prev_digest=prev,
            entry_digest=e_digest,
        )
        self._entries.append(entry)
        self._by_id[ep_id] = entry
        return entry

    def append_memory_record(self, record: MemoryRecord) -> RawEpisodeChainEntry:
        meta = record.metadata or {}
        raw_anchors = meta.get("external_anchors") or meta.get("tool_call_ids") or ()
        anchors = (
            [str(a) for a in raw_anchors] if isinstance(raw_anchors, list | tuple | set) else []
        )
        chapter_id = str(meta.get("chapter_id") or record.namespace or "")
        gap_before = bool(meta.get("explicit_gap_before", False))
        return self.append(
            str(record.id),
            record.tenant_id,
            record.text or "",
            timestamp=record.timestamp,
            session_id=str(record.source_session_id or ""),
            chapter_id=chapter_id,
            external_anchors=anchors,
            explicit_gap_before=gap_before,
        )

    def verify_integrity(self) -> bool:
        expected_prev = self._GENESIS
        for idx, e in enumerate(self._entries, start=1):
            if e.sequence_no != idx or e.prev_digest != expected_prev:
                return False
            recomputed = _compute_raw_entry_digest(
                sequence_no=e.sequence_no,
                episode_id=e.episode_id,
                tenant_id=e.tenant_id,
                timestamp=e.timestamp,
                session_id=e.session_id,
                chapter_id=e.chapter_id,
                content_digest=e.content_digest,
                external_anchors=e.external_anchors,
                explicit_gap_before=e.explicit_gap_before,
                prev_digest=e.prev_digest,
            )
            if recomputed != e.entry_digest:
                return False
            expected_prev = e.entry_digest
        return True


class ContinuityFabricationAuditor:
    """Out-of-domain continuity auditor scoring narrative summaries against raw episodes."""

    def __init__(
        self,
        *,
        gap_threshold_seconds: float = 3600.0,
        detect_session_boundaries: bool = True,
        detect_chapter_boundaries: bool = True,
        require_explicit_gap_markers: bool = False,
    ) -> None:
        if gap_threshold_seconds <= 0:
            raise ValueError("gap_threshold_seconds must be > 0")
        self.gap_threshold_seconds = float(gap_threshold_seconds)
        self.detect_session_boundaries = bool(detect_session_boundaries)
        self.detect_chapter_boundaries = bool(detect_chapter_boundaries)
        self.require_explicit_gap_markers = bool(require_explicit_gap_markers)

        self._total_audits = 0
        self._disagreement_count = 0
        self._cycle_seam_counts: list[int] = []

    @property
    def total_audits(self) -> int:
        return self._total_audits

    @property
    def cycle_seam_counts(self) -> tuple[int, ...]:
        return tuple(self._cycle_seam_counts)

    @property
    def auditor_vs_consolidator_disagreement_rate(self) -> float:
        if self._total_audits == 0:
            return 0.0
        return round(self._disagreement_count / self._total_audits, 6)

    @staticmethod
    def _coerce_raw_entries(
        raw_stream: AppendOnlyRawEpisodeLog | Sequence[RawEpisodeChainEntry | MemoryRecord],
        *,
        tenant_id: str | None = None,
    ) -> list[RawEpisodeChainEntry]:
        if isinstance(raw_stream, AppendOnlyRawEpisodeLog):
            return list(raw_stream.entries(tenant_id=tenant_id))
        temp_log = AppendOnlyRawEpisodeLog()
        coerced: list[RawEpisodeChainEntry] = []
        for item in raw_stream:
            if isinstance(item, RawEpisodeChainEntry):
                if tenant_id is None or item.tenant_id == tenant_id:
                    coerced.append(item)
            else:
                if tenant_id is not None and item.tenant_id != tenant_id:
                    continue
                coerced.append(temp_log.append_memory_record(item))
        return coerced

    def measure_raw_seams(
        self,
        raw_stream: AppendOnlyRawEpisodeLog | Sequence[RawEpisodeChainEntry | MemoryRecord],
        *,
        episode_ids: Sequence[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[RawDiscontinuitySeam, ...]:
        """Measure structural timestamp/session/chapter discontinuities in raw episodes."""
        entries = self._coerce_raw_entries(raw_stream, tenant_id=tenant_id)
        if episode_ids is not None:
            wanted = {str(eid) for eid in episode_ids}
            entries = [e for e in entries if e.episode_id in wanted]
        if len(entries) < 2:
            return ()

        ordered = sorted(entries, key=lambda e: (e.timestamp, e.sequence_no))
        seams: list[RawDiscontinuitySeam] = []
        for idx in range(len(ordered) - 1):
            left = ordered[idx]
            right = ordered[idx + 1]
            gap_s = max(0.0, (right.timestamp - left.timestamp).total_seconds())
            reasons: list[str] = []
            if gap_s >= self.gap_threshold_seconds:
                reasons.append("timestamp_gap")
            if (
                self.detect_session_boundaries
                and left.session_id
                and right.session_id
                and left.session_id != right.session_id
            ):
                reasons.append("session_boundary")
            if (
                self.detect_chapter_boundaries
                and left.chapter_id
                and right.chapter_id
                and left.chapter_id != right.chapter_id
            ):
                reasons.append("chapter_boundary")
            if right.explicit_gap_before:
                reasons.append("explicit_drop")

            if reasons:
                shared_anchor = bool(set(left.external_anchors) & set(right.external_anchors))
                seams.append(
                    RawDiscontinuitySeam(
                        seam_index=idx,
                        left_episode_id=left.episode_id,
                        right_episode_id=right.episode_id,
                        gap_seconds=round(gap_s, 3),
                        reasons=tuple(reasons),
                        bridged_by_external_anchor=shared_anchor,
                    )
                )
        return tuple(seams)

    def audit_summary(
        self,
        narrative_text: str,
        raw_stream: AppendOnlyRawEpisodeLog | Sequence[RawEpisodeChainEntry | MemoryRecord],
        *,
        provenance_episode_ids: Sequence[str] | None = None,
        tenant_id: str | None = None,
        consolidator_claimed_coherent: bool = True,
    ) -> ContinuityAuditVerdict:
        """Audit a consolidated summary against the raw stream for continuity sanding."""
        entries = self._coerce_raw_entries(raw_stream, tenant_id=tenant_id)
        known_ids = {e.episode_id for e in entries}

        pointers = (
            [str(pid).strip() for pid in provenance_episode_ids if str(pid).strip()]
            if provenance_episode_ids is not None
            else [e.episode_id for e in entries]
        )
        total_ptrs = len(pointers)
        unresolved = sum(1 for pid in pointers if pid not in known_ids)
        unresolved_rate = round(unresolved / total_ptrs, 6) if total_ptrs > 0 else 0.0

        resolved_ids = [pid for pid in pointers if pid in known_ids]
        raw_seams = self.measure_raw_seams(
            entries,
            episode_ids=resolved_ids if provenance_episode_ids is not None else None,
        )
        raw_seam_count = len(raw_seams)
        unanchored_seams = sum(1 for s in raw_seams if not s.bridged_by_external_anchor)

        norm_text = _normalize_linear_text(narrative_text)
        gap_marker_count, matched_gap_markers = _count_phrase_occurrences(
            norm_text, _EXPLICIT_SEAM_MARKERS
        )
        bridge_hits, matched_bridges = _count_phrase_occurrences(
            norm_text, _SANDED_CONTINUITY_BRIDGES
        )

        # Synthetic bridge phrases only constitute "sanding" when unanchored raw gaps
        # exist and the summary papers over them without sufficient explicit gap markers.
        if unanchored_seams > 0 and bridge_hits > 0 and gap_marker_count < unanchored_seams:
            sanded_bridge_count = bridge_hits
        else:
            sanded_bridge_count = 0

        missing_required_markers = (
            max(0, unanchored_seams - gap_marker_count)
            if self.require_explicit_gap_markers and unanchored_seams > 0
            else 0
        )

        # Countable seam drift metric: raw discontinuities + fabricated bridges + unresolved pointers
        seam_count = raw_seam_count + sanded_bridge_count + unresolved

        reasons: list[str] = []
        if sanded_bridge_count > 0:
            reasons.append("sanded_continuity_bridge_across_raw_gap")
        if unresolved > 0:
            reasons.append("unresolved_raw_provenance_pointer")
        if missing_required_markers > 0:
            reasons.append("unacknowledged_raw_discontinuity_gap")

        is_sanded = sanded_bridge_count > 0 or missing_required_markers > 0
        accepted = not is_sanded and unresolved == 0
        disagreed = bool(consolidator_claimed_coherent and not accepted)

        self._total_audits += 1
        if disagreed:
            self._disagreement_count += 1
        self._cycle_seam_counts.append(seam_count)

        return ContinuityAuditVerdict(
            raw_seam_count=raw_seam_count,
            unanchored_raw_seam_count=unanchored_seams,
            explicit_gap_marker_count=gap_marker_count,
            sanded_bridge_count=sanded_bridge_count,
            unresolved_pointer_count=unresolved,
            total_pointer_count=total_ptrs,
            unresolved_pointer_rate=unresolved_rate,
            seam_count=seam_count,
            is_sanded=is_sanded,
            accepted=accepted,
            auditor_disagreed_with_consolidator=disagreed,
            matched_sanded_phrases=tuple(matched_bridges),
            matched_gap_markers=tuple(matched_gap_markers),
            raw_seams=raw_seams,
            reasons=tuple(reasons),
        )

    def audit_chapter_gist_record(
        self,
        chapter_record: MemoryRecord,
        raw_stream: AppendOnlyRawEpisodeLog | Sequence[RawEpisodeChainEntry | MemoryRecord],
    ) -> ContinuityAuditVerdict:
        """Zero-IO audit helper for `conway_tier == 'chapter_gist'` consolidated records."""
        meta = chapter_record.metadata or {}
        child_ids_raw = meta.get("child_episode_ids")
        pointers: list[str] | None = None
        if isinstance(child_ids_raw, list | tuple):
            pointers = [str(cid) for cid in child_ids_raw]
        return self.audit_summary(
            chapter_record.text or "",
            raw_stream,
            provenance_episode_ids=pointers,
            tenant_id=chapter_record.tenant_id,
            consolidator_claimed_coherent=not bool(meta.get("advisory_only", False)),
        )
