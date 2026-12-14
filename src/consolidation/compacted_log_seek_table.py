"""Seek Table for Compacted Run Logs: O(1) per-claim byte-range evidence resolution.

Compacted run summaries stay small while remaining one indexed read away from the raw
NDJSON/JSONL evidence backing each retained claim:
1. Byte-Offset & Line-Range Indexing: ``SeekTableEntry`` records
   ``(claim_id, log_path, byte_offset, byte_length, line_start, line_end, span_sha256)``.
2. ``O(1)`` Bounded Seek Resolution: ``resolve_claim_evidence`` opens the target log
   in binary mode, executes a single ``seek(byte_offset)`` + bounded
   ``read(byte_length)``, verifies ``span_sha256``, and parses JSONL lines without
   scanning the file.
3. ``claim_pointers`` Extension & Coverage Audit: enriches existing
   ``claim_pointers`` metadata dicts with ``seek_table`` sidecar pointers and flags
   any retained claim lacking an indexed evidence pointer.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SeekTableEntry:
    """Direct byte-range and line-range index entry into a raw NDJSON/JSONL run log."""

    claim_id: str
    log_path: str
    byte_offset: int
    byte_length: int
    line_start: int
    line_end: int
    span_sha256: str
    evidence_kind: str = "jsonl_span"
    summary_text_span: str = ""
    verified_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if not str(self.claim_id or "").strip():
            raise ValueError("claim_id must be non-empty.")
        if not str(self.log_path or "").strip():
            raise ValueError("log_path must be non-empty.")
        if self.byte_offset < 0:
            raise ValueError("byte_offset must be >= 0.")
        if self.byte_length <= 0:
            raise ValueError("byte_length must be > 0.")
        if self.line_start < 1 or self.line_end < self.line_start:
            raise ValueError("Invalid line range; require 1 <= line_start <= line_end.")
        if len(self.span_sha256) != 64:
            raise ValueError("span_sha256 must be a 64-char hex SHA-256 digest.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "log_path": self.log_path,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "span_sha256": self.span_sha256,
            "evidence_kind": self.evidence_kind,
            "summary_text_span": self.summary_text_span,
            "verified_at": self.verified_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeekTableEntry:
        verified_raw = data.get("verified_at")
        verified_at = (
            datetime.fromisoformat(str(verified_raw)) if verified_raw else datetime.now(UTC)
        )
        return cls(
            claim_id=str(data["claim_id"]),
            log_path=str(data["log_path"]),
            byte_offset=int(data["byte_offset"]),
            byte_length=int(data["byte_length"]),
            line_start=int(data["line_start"]),
            line_end=int(data["line_end"]),
            span_sha256=str(data["span_sha256"]),
            evidence_kind=str(data.get("evidence_kind") or "jsonl_span"),
            summary_text_span=str(data.get("summary_text_span") or ""),
            verified_at=verified_at,
        )


@dataclass(frozen=True)
class SeekResolutionResult:
    """Result of resolving one claim's raw evidence span via O(1) seek + read."""

    claim_id: str
    entry: SeekTableEntry | None
    integrity_ok: bool
    raw_bytes: bytes
    text: str
    parsed_records: tuple[Any, ...]
    reads_executed: int
    error_reason: str = ""


@dataclass(frozen=True)
class ClaimPointerCoverageAudit:
    """Audit verifying every retained claim carries at least one seek-table pointer."""

    total_claims: int
    covered_claim_ids: tuple[str, ...]
    uncovered_claim_ids: tuple[str, ...]
    zero_pointer_rate: float


class CompactedLogSeekTable:
    """Per-claim byte-offset seek table extending ``claim_pointers`` for compacted run logs."""

    def __init__(self, *, default_max_read_bytes: int = 1024 * 1024) -> None:
        self._default_max_read_bytes = max(1, int(default_max_read_bytes))
        self._entries_by_claim: dict[str, list[SeekTableEntry]] = {}

    @property
    def claim_ids(self) -> tuple[str, ...]:
        return tuple(self._entries_by_claim.keys())

    def register_entry(self, entry: SeekTableEntry) -> SeekTableEntry:
        self._entries_by_claim.setdefault(entry.claim_id, []).append(entry)
        return entry

    def get_entries(self, claim_id: str) -> tuple[SeekTableEntry, ...]:
        return tuple(self._entries_by_claim.get(claim_id, ()))

    def index_jsonl_span(
        self,
        *,
        claim_id: str,
        log_path: str | Path,
        line_start: int,
        line_end: int,
        evidence_kind: str = "jsonl_span",
        summary_text_span: str = "",
    ) -> SeekTableEntry:
        """Index lines ``[line_start..line_end]`` (1-indexed inclusive) of a JSONL file."""
        if line_start < 1 or line_end < line_start:
            raise ValueError("line_start and line_end must satisfy 1 <= line_start <= line_end.")
        path = Path(log_path)
        byte_offset = 0
        byte_length = 0
        hasher = hashlib.sha256()
        current_offset = 0
        matched_lines = 0

        with path.open("rb") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line_len = len(raw_line)
                if line_no == line_start:
                    byte_offset = current_offset
                if line_start <= line_no <= line_end:
                    byte_length += line_len
                    hasher.update(raw_line)
                    matched_lines += 1
                current_offset += line_len
                if line_no >= line_end:
                    break

        expected_lines = line_end - line_start + 1
        if matched_lines != expected_lines or byte_length <= 0:
            raise ValueError(
                f"Requested line span {line_start}..{line_end} not fully present in {path}."
            )

        entry = SeekTableEntry(
            claim_id=claim_id,
            log_path=str(path),
            byte_offset=byte_offset,
            byte_length=byte_length,
            line_start=line_start,
            line_end=line_end,
            span_sha256=hasher.hexdigest(),
            evidence_kind=evidence_kind,
            summary_text_span=summary_text_span,
        )
        return self.register_entry(entry)

    def resolve_claim_evidence(
        self,
        claim_id: str,
        *,
        pointer_index: int = 0,
        max_bytes: int | None = None,
    ) -> SeekResolutionResult:
        """Resolve exact raw evidence bytes in one O(1) seek() + bounded read()."""
        entries = self._entries_by_claim.get(claim_id)
        if not entries or pointer_index < 0 or pointer_index >= len(entries):
            return SeekResolutionResult(
                claim_id=claim_id,
                entry=None,
                integrity_ok=False,
                raw_bytes=b"",
                text="",
                parsed_records=(),
                reads_executed=0,
                error_reason="claim_pointer_not_found",
            )

        entry = entries[pointer_index]
        limit = self._default_max_read_bytes if max_bytes is None else max(1, int(max_bytes))
        if entry.byte_length > limit:
            return SeekResolutionResult(
                claim_id=claim_id,
                entry=entry,
                integrity_ok=False,
                raw_bytes=b"",
                text="",
                parsed_records=(),
                reads_executed=0,
                error_reason="byte_limit_exceeded",
            )

        path = Path(entry.log_path)
        if not path.is_file():
            return SeekResolutionResult(
                claim_id=claim_id,
                entry=entry,
                integrity_ok=False,
                raw_bytes=b"",
                text="",
                parsed_records=(),
                reads_executed=0,
                error_reason="log_file_not_found",
            )

        with path.open("rb") as fh:
            fh.seek(entry.byte_offset)
            raw_bytes = fh.read(entry.byte_length)

        if len(raw_bytes) != entry.byte_length:
            return SeekResolutionResult(
                claim_id=claim_id,
                entry=entry,
                integrity_ok=False,
                raw_bytes=raw_bytes,
                text=raw_bytes.decode("utf-8", errors="replace"),
                parsed_records=(),
                reads_executed=1,
                error_reason="truncated_span",
            )

        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != entry.span_sha256:
            return SeekResolutionResult(
                claim_id=claim_id,
                entry=entry,
                integrity_ok=False,
                raw_bytes=raw_bytes,
                text=raw_bytes.decode("utf-8", errors="replace"),
                parsed_records=(),
                reads_executed=1,
                error_reason="sha256_mismatch",
            )

        text = raw_bytes.decode("utf-8")
        parsed: list[Any] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                return SeekResolutionResult(
                    claim_id=claim_id,
                    entry=entry,
                    integrity_ok=False,
                    raw_bytes=raw_bytes,
                    text=text,
                    parsed_records=tuple(parsed),
                    reads_executed=1,
                    error_reason=f"invalid_jsonl:{exc.msg}",
                )

        return SeekResolutionResult(
            claim_id=claim_id,
            entry=entry,
            integrity_ok=True,
            raw_bytes=raw_bytes,
            text=text,
            parsed_records=tuple(parsed),
            reads_executed=1,
            error_reason="",
        )

    def attach_to_claim_pointers(
        self,
        claim_pointers: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return enriched copies of ``claim_pointers`` carrying ``seek_entries``."""
        enriched: list[dict[str, Any]] = []
        for ptr in claim_pointers:
            copy_ptr = dict(ptr)
            cid = str(
                copy_ptr.get("claim_id")
                or copy_ptr.get("claim_hash")
                or copy_ptr.get("claim_text")
                or ""
            )
            entries = self._entries_by_claim.get(cid, [])
            copy_ptr["seek_entries"] = [e.to_dict() for e in entries]
            enriched.append(copy_ptr)
        return enriched

    def audit_claim_coverage(self, retained_claim_ids: Iterable[str]) -> ClaimPointerCoverageAudit:
        """Measure zero-pointer rate across retained compacted claims."""
        claims = [str(c) for c in retained_claim_ids]
        covered = tuple(c for c in claims if self._entries_by_claim.get(c))
        uncovered = tuple(c for c in claims if not self._entries_by_claim.get(c))
        total = len(claims)
        rate = (len(uncovered) / float(total)) if total > 0 else 0.0
        return ClaimPointerCoverageAudit(
            total_claims=total,
            covered_claim_ids=covered,
            uncovered_claim_ids=uncovered,
            zero_pointer_rate=round(rate, 6),
        )


__all__ = [
    "ClaimPointerCoverageAudit",
    "CompactedLogSeekTable",
    "SeekResolutionResult",
    "SeekTableEntry",
]
