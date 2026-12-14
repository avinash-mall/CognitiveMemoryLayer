"""Version-pinned evidence pointers surviving external document edits.

Pins externally sourced memories to `(source_id, source_revision_hash, span_offset,
quoted_span_hash)` on `Provenance` and record metadata:
- Retains historic document revisions append-only so audit-grade recall recovers
  the exact passage active when a decision was encoded.
- Surfaces `revision_drifted` when live external documents edit (instead of passing
  today's text off as yesterday's evidence) and `evidence_unrecoverable` if no
  retained revision can substantiate the pinned span.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def compute_revision_hash(content: str) -> str:
    """Compute 16-char SHA-256 revision hash over exact document or span content."""
    return hashlib.sha256((content or "").encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class VersionPinnedPointer:
    """Immutable pointer binding a memory claim to a specific external source revision and span."""

    source_id: str
    source_revision_hash: str
    span_offset: tuple[int, int]
    quoted_span: str
    quoted_span_hash: str
    locator: str = ""
    captured_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def pin_from_document(
        cls,
        source_id: str,
        document_text: str,
        *,
        span_offset: tuple[int, int] | None = None,
        quoted_span: str | None = None,
        locator: str = "",
        captured_at: datetime | None = None,
    ) -> VersionPinnedPointer:
        """Create a `VersionPinnedPointer` from a source document and span offset or quote."""
        doc = document_text or ""
        rev_hash = compute_revision_hash(doc)
        if span_offset is not None:
            start = max(0, min(len(doc), int(span_offset[0])))
            end = max(start, min(len(doc), int(span_offset[1])))
            span_txt = doc[start:end] if quoted_span is None else quoted_span
            offset = (start, end)
        elif quoted_span:
            idx = doc.find(quoted_span)
            if idx >= 0:
                offset = (idx, idx + len(quoted_span))
                span_txt = quoted_span
            else:
                offset = (0, 0)
                span_txt = quoted_span
        else:
            offset = (0, len(doc))
            span_txt = doc

        return cls(
            source_id=source_id,
            source_revision_hash=rev_hash,
            span_offset=offset,
            quoted_span=span_txt,
            quoted_span_hash=compute_revision_hash(span_txt),
            locator=locator,
            captured_at=captured_at or datetime.now(UTC),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_revision_hash": self.source_revision_hash,
            "span_offset": [self.span_offset[0], self.span_offset[1]],
            "quoted_span": self.quoted_span,
            "quoted_span_hash": self.quoted_span_hash,
            "locator": self.locator,
            "captured_at": self.captured_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> VersionPinnedPointer | None:
        if not isinstance(data, Mapping) or not data.get("source_id"):
            return None
        rev_hash = str(data.get("source_revision_hash") or "").strip()
        if not rev_hash:
            return None
        raw_off = data.get("span_offset")
        if isinstance(raw_off, list | tuple) and len(raw_off) == 2:
            offset = (int(raw_off[0]), int(raw_off[1]))
        else:
            offset = (0, 0)
        quoted = str(data.get("quoted_span") or "")
        span_hash = str(
            data.get("quoted_span_hash") or (compute_revision_hash(quoted) if quoted else "")
        )
        raw_ts = data.get("captured_at")
        ts = datetime.now(UTC)
        if isinstance(raw_ts, str) and raw_ts:
            try:
                parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                ts = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                pass
        return cls(
            source_id=str(data["source_id"]),
            source_revision_hash=rev_hash,
            span_offset=offset,
            quoted_span=quoted,
            quoted_span_hash=span_hash,
            locator=str(data.get("locator") or ""),
            captured_at=ts,
        )


@dataclass(frozen=True)
class RevisionResolutionResult:
    """Outcome of resolving a `VersionPinnedPointer` against live and retained revisions."""

    source_id: str
    status: str
    revision_drifted: bool
    historic_span_recovered: bool
    pinned_revision_hash: str
    live_revision_hash: str | None
    pinned_span: str | None
    span_relocated_in_live: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "status": self.status,
            "revision_drifted": self.revision_drifted,
            "historic_span_recovered": self.historic_span_recovered,
            "pinned_revision_hash": self.pinned_revision_hash,
            "live_revision_hash": self.live_revision_hash,
            "pinned_span": self.pinned_span,
            "span_relocated_in_live": self.span_relocated_in_live,
        }


class SourceRevisionRegistry:
    """Append-only source revision store preserving historic versions across external edits."""

    def __init__(self) -> None:
        # source_id -> {revision_hash: document_text}
        self._revisions: dict[str, dict[str, str]] = {}
        self._latest_hash: dict[str, str] = {}

    def register_revision(self, source_id: str, document_text: str) -> str:
        """Register a new or updated document revision without overwriting historic versions."""
        rev_hash = compute_revision_hash(document_text)
        bucket = self._revisions.setdefault(source_id, {})
        bucket[rev_hash] = document_text
        self._latest_hash[source_id] = rev_hash
        return rev_hash

    def get_revision_text(self, source_id: str, revision_hash: str) -> str | None:
        return self._revisions.get(source_id, {}).get(revision_hash)

    def resolve_pointer(
        self,
        pointer: VersionPinnedPointer,
        *,
        live_document_text: str | None = None,
    ) -> RevisionResolutionResult:
        """Resolve `pointer` against live source and historic snapshots."""
        live_text = live_document_text
        if live_text is None:
            latest_h = self._latest_hash.get(pointer.source_id)
            if latest_h is not None:
                live_text = self._revisions.get(pointer.source_id, {}).get(latest_h)

        live_hash = compute_revision_hash(live_text) if live_text is not None else None
        historic_doc = self.get_revision_text(pointer.source_id, pointer.source_revision_hash)

        def _extract_verified_span(doc: str | None) -> str | None:
            if doc is None:
                return None
            start, end = pointer.span_offset
            if 0 <= start <= end <= len(doc) and end > start:
                sliced = doc[start:end]
                if compute_revision_hash(sliced) == pointer.quoted_span_hash:
                    return sliced
            if pointer.quoted_span and pointer.quoted_span in doc:
                if compute_revision_hash(pointer.quoted_span) == pointer.quoted_span_hash:
                    return pointer.quoted_span
            return None

        if live_hash is not None and live_hash == pointer.source_revision_hash:
            verified_live = _extract_verified_span(live_text)
            if verified_live is not None:
                return RevisionResolutionResult(
                    source_id=pointer.source_id,
                    status="pinned_fresh",
                    revision_drifted=False,
                    historic_span_recovered=True,
                    pinned_revision_hash=pointer.source_revision_hash,
                    live_revision_hash=live_hash,
                    pinned_span=verified_live,
                    span_relocated_in_live=False,
                )

        recovered_historic = _extract_verified_span(historic_doc)
        if (
            recovered_historic is None
            and historic_doc is None
            and live_hash is not None
            and pointer.quoted_span
            and compute_revision_hash(pointer.quoted_span) == pointer.quoted_span_hash
        ):
            # Embedded verbatim quote carries valid hash even when external archive was pruned
            recovered_historic = pointer.quoted_span

        relocated = bool(
            live_text is not None and pointer.quoted_span and pointer.quoted_span in live_text
        )

        if live_hash is not None and live_hash != pointer.source_revision_hash:
            if recovered_historic is not None:
                return RevisionResolutionResult(
                    source_id=pointer.source_id,
                    status="revision_drifted",
                    revision_drifted=True,
                    historic_span_recovered=True,
                    pinned_revision_hash=pointer.source_revision_hash,
                    live_revision_hash=live_hash,
                    pinned_span=recovered_historic,
                    span_relocated_in_live=relocated,
                )
            return RevisionResolutionResult(
                source_id=pointer.source_id,
                status="evidence_unrecoverable",
                revision_drifted=True,
                historic_span_recovered=False,
                pinned_revision_hash=pointer.source_revision_hash,
                live_revision_hash=live_hash,
                pinned_span=None,
                span_relocated_in_live=False,
            )

        if recovered_historic is not None:
            return RevisionResolutionResult(
                source_id=pointer.source_id,
                status="pinned_fresh",
                revision_drifted=False,
                historic_span_recovered=True,
                pinned_revision_hash=pointer.source_revision_hash,
                live_revision_hash=pointer.source_revision_hash,
                pinned_span=recovered_historic,
                span_relocated_in_live=False,
            )

        return RevisionResolutionResult(
            source_id=pointer.source_id,
            status="evidence_unrecoverable",
            revision_drifted=True,
            historic_span_recovered=False,
            pinned_revision_hash=pointer.source_revision_hash,
            live_revision_hash=live_hash,
            pinned_span=None,
            span_relocated_in_live=False,
        )

    def audit_record(self, item: Any) -> list[RevisionResolutionResult]:
        """Resolve all version-pinned pointers on a `MemoryRecord` / `RetrievedMemory` and stamp status."""
        rec = getattr(item, "record", item)
        meta = dict(getattr(rec, "metadata", None) or {})
        prov = getattr(rec, "provenance", None)

        raw_pins: list[Mapping[str, Any]] = []
        if prov is not None and getattr(prov, "evidence_pins", None):
            for p in prov.evidence_pins:
                if isinstance(p, Mapping):
                    raw_pins.append(p)
        if isinstance(meta.get("evidence_pins"), list):
            for p in meta["evidence_pins"]:
                if isinstance(p, Mapping):
                    raw_pins.append(p)
        if (
            not raw_pins
            and prov is not None
            and getattr(prov, "source_revision_hash", None)
            and (prov.evidence_refs or meta.get("source_id"))
        ):
            sid = str(meta.get("source_id") or prov.evidence_refs[0])
            raw_pins.append(
                {
                    "source_id": sid,
                    "source_revision_hash": prov.source_revision_hash,
                    "quoted_span": str(meta.get("quoted_span") or ""),
                }
            )

        results: list[RevisionResolutionResult] = []
        for raw_p in raw_pins:
            ptr = VersionPinnedPointer.from_dict(raw_p)
            if ptr is not None:
                results.append(self.resolve_pointer(ptr))

        if results:
            statuses = {r.status for r in results}
            if "evidence_unrecoverable" in statuses:
                meta["revision_status"] = "evidence_unrecoverable"
            elif "revision_drifted" in statuses:
                meta["revision_status"] = "revision_drifted"
            else:
                meta["revision_status"] = "pinned_fresh"
            meta["revision_resolutions"] = [r.to_dict() for r in results]
            rec.metadata = meta

        return results


def check_dual_surface_reachability(
    memory_id: str,
    route_hits: Mapping[str, bool],
    *,
    min_independent_routes: int = 2,
) -> dict[str, Any]:
    """Verify a consolidated memory is reachable across >= 2 independent retrieval surfaces."""
    reachable_routes = sorted(r for r, ok in route_hits.items() if ok)
    is_reachable = len(reachable_routes) >= max(1, min_independent_routes)
    return {
        "memory_id": memory_id,
        "reachable_routes": reachable_routes,
        "status": "surface_consistent" if is_reachable else "surface_divergent",
        "surface_divergent": not is_reachable,
    }


__all__ = [
    "RevisionResolutionResult",
    "SourceRevisionRegistry",
    "VersionPinnedPointer",
    "check_dual_surface_reachability",
    "compute_revision_hash",
]
