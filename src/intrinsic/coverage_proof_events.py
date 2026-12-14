"""Coverage-Declared Proof Events (CDPE): content-addressed lineage predicates over recency gates.

Replaces naive wall-clock recency gates (``proof.ts > edit.ts``) with explicit,
content-addressed proof coverage bindings:
1. Explicit Lineage Declaration: every proof event binds ``(covers_memory_ids,
   covered_span_hashes, proof_predicate)`` computed over exact 16-hex SHA-256 content
   hashes at proof time.
2. No Unrelated-Check Refresh: newer verification events on unrelated memories/configs
   never refresh or clear un-covered mutations (eliminating the claim-proof gap).
3. No Spurious Wall-Clock Expiry: unchanged content hashes that remain covered by a
   passing proof for ``proof_predicate`` stay verified across re-indexing or unrelated
   edits without redundant re-verification.
4. Silent-Green Vacuous Coverage Detection: when ``exercised_span_hashes`` is supplied,
   declarations claiming coverage of spans never actually read/exercised are demoted as
   vacuous silent-green proofs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

STATUS_COVERED = "covered_by_content_addressed_proof"
STATUS_UNCOVERED_NO_PROOF = "uncovered_no_matching_proof"
STATUS_UNCOVERED_NEWER_UNRELATED = "uncovered_despite_newer_unrelated_proof"
STATUS_STALE_SPAN_HASH = "stale_span_hash_after_edit"
STATUS_PREDICATE_UNMATCHED = "predicate_unmatched"
STATUS_VACUOUS_SILENT_GREEN = "vacuous_declaration_not_exercised"
STATUS_LOW_CONFIDENCE_BACKFILL = "low_confidence_backfill_reverify_required"


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def compute_proof_span_hash(content_text: str) -> str:
    """Compute 16-char SHA-256 content span hash (compatible with ``span_verification``)."""
    return hashlib.sha256((content_text or "").encode("utf-8")).hexdigest()[:16]


def _linear_tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        elif buf:
            if len(buf) >= 3:
                tokens.add("".join(buf))
            buf.clear()
    if buf and len(buf) >= 3:
        tokens.add("".join(buf))
    return tokens


@dataclass(frozen=True)
class MemoryMutationEntry:
    """Content-addressed mutation state for a memory or configuration artifact."""

    tenant_id: str
    memory_id: str
    span_hash: str
    mutation_seq: int
    mutated_at: datetime
    content_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "memory_id": self.memory_id,
            "span_hash": self.span_hash,
            "mutation_seq": self.mutation_seq,
            "mutated_at": self.mutated_at.isoformat(),
            "content_preview": self.content_preview,
        }


@dataclass(frozen=True)
class CoverageDeclaredProofEvent:
    """Verification proof event explicitly bound to content-addressed memory & span sets."""

    proof_id: str
    tenant_id: str
    covers_memory_ids: tuple[str, ...]
    covered_span_hashes: dict[str, str]
    proof_predicate: str
    verdict: str = "pass"
    exercised_span_hashes: frozenset[str] | None = None
    backfill_confidence: float = 1.0
    is_backfilled: bool = False
    checker_id: str = "cdpe_verifier"
    emitted_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def is_passing(self) -> bool:
        return self.verdict.strip().lower() in {"pass", "passed", "ok", "verified", "green"}

    @property
    def covered_span_hash_set(self) -> frozenset[str]:
        return frozenset(self.covered_span_hashes.values())

    def vacuous_memory_ids(self) -> tuple[str, ...]:
        """Return declared memory IDs whose ``span_hash`` was absent from ``exercised_span_hashes``."""
        if self.exercised_span_hashes is None:
            return ()
        vacuous: list[str] = []
        for mid in self.covers_memory_ids:
            sh = self.covered_span_hashes.get(mid)
            if not sh or sh not in self.exercised_span_hashes:
                vacuous.append(mid)
        return tuple(vacuous)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proof_id": self.proof_id,
            "tenant_id": self.tenant_id,
            "covers_memory_ids": list(self.covers_memory_ids),
            "covered_span_hashes": dict(self.covered_span_hashes),
            "proof_predicate": self.proof_predicate,
            "verdict": self.verdict,
            "exercised_span_hashes": (
                sorted(self.exercised_span_hashes)
                if self.exercised_span_hashes is not None
                else None
            ),
            "vacuous_memory_ids": list(self.vacuous_memory_ids()),
            "backfill_confidence": round(self.backfill_confidence, 6),
            "is_backfilled": self.is_backfilled,
            "checker_id": self.checker_id,
            "emitted_at": self.emitted_at.isoformat(),
        }


@dataclass(frozen=True)
class ProofCoverageVerdict:
    """Lineage coverage verdict for a single memory or edit target."""

    tenant_id: str
    memory_id: str
    current_span_hash: str
    required_predicate: str | None
    is_covered: bool
    status: str
    covering_proof_id: str | None = None
    covering_predicate: str | None = None
    newer_unrelated_proof_ids: tuple[str, ...] = ()
    advisory_reverify_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "memory_id": self.memory_id,
            "current_span_hash": self.current_span_hash,
            "required_predicate": self.required_predicate,
            "is_covered": self.is_covered,
            "status": self.status,
            "covering_proof_id": self.covering_proof_id,
            "covering_predicate": self.covering_predicate,
            "newer_unrelated_proof_ids": list(self.newer_unrelated_proof_ids),
            "advisory_reverify_required": self.advisory_reverify_required,
        }


@dataclass(frozen=True)
class CompletionGateReport:
    """Batch completion gating summary over declared proof lineage."""

    tenant_id: str
    completion_allowed: bool
    total_targets: int
    covered_ids: tuple[str, ...]
    uncovered_ids: tuple[str, ...]
    uncovered_completion_rate: float
    silent_green_vacuous_count: int
    verdicts: tuple[ProofCoverageVerdict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "completion_allowed": self.completion_allowed,
            "total_targets": self.total_targets,
            "covered_ids": list(self.covered_ids),
            "uncovered_ids": list(self.uncovered_ids),
            "uncovered_completion_rate": round(self.uncovered_completion_rate, 6),
            "silent_green_vacuous_count": self.silent_green_vacuous_count,
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


class CoverageDeclaredProofLedger:
    """Binds verification proof events to content-addressed ``(memory_id, span_hash, predicate)``."""

    def __init__(
        self,
        *,
        min_backfill_confidence: float = 0.65,
        guard_telemetry: Any | None = None,
    ) -> None:
        self.min_backfill_confidence = max(0.1, min(1.0, float(min_backfill_confidence)))
        self.guard_telemetry = guard_telemetry

        self._mutations: dict[tuple[str, str], MemoryMutationEntry] = {}
        self._mutation_seq: int = 0
        self._proofs_by_tenant: dict[str, list[CoverageDeclaredProofEvent]] = {}
        self._proofs_by_memory: dict[tuple[str, str], list[CoverageDeclaredProofEvent]] = {}
        self._silent_green_count: int = 0

    @property
    def silent_green_count(self) -> int:
        return self._silent_green_count

    def record_mutation(
        self,
        tenant_id: str,
        memory_id: str,
        content_text: str,
        *,
        span_hash: str | None = None,
        mutated_at: datetime | None = None,
    ) -> MemoryMutationEntry:
        """Record or update a memory's content-addressed ``span_hash``.

        If the content hash is identical to the existing recorded mutation, preserves
        the original ``mutated_at`` and ``mutation_seq`` so no-op touches never invalidate
        existing content-addressed proofs.
        """
        mid = str(memory_id).strip()
        sh = (span_hash or compute_proof_span_hash(content_text)).strip()
        existing = self._mutations.get((tenant_id, mid))
        if existing is not None and existing.span_hash == sh:
            return existing

        self._mutation_seq += 1
        entry = MemoryMutationEntry(
            tenant_id=tenant_id,
            memory_id=mid,
            span_hash=sh,
            mutation_seq=self._mutation_seq,
            mutated_at=_ensure_utc(mutated_at),
            content_preview=(content_text or "")[:120],
        )
        self._mutations[(tenant_id, mid)] = entry
        return entry

    def record_proof_event(
        self,
        tenant_id: str,
        *,
        covers_memory_ids: Sequence[str],
        proof_predicate: str,
        covered_contents_or_hashes: Mapping[str, str] | None = None,
        verdict: str = "pass",
        exercised_contents_or_hashes: Sequence[str] | None = None,
        proof_id: str | None = None,
        checker_id: str = "cdpe_verifier",
        emitted_at: datetime | None = None,
    ) -> CoverageDeclaredProofEvent:
        """Emit a content-addressed proof event covering ``(covers_memory_ids, covered_span_hashes)``."""
        pred = proof_predicate.strip()
        if not pred:
            raise ValueError("proof_predicate must be non-empty")

        mem_ids = tuple(dict.fromkeys(str(m).strip() for m in covers_memory_ids if str(m).strip()))
        span_map: dict[str, str] = {}
        provided = covered_contents_or_hashes or {}
        for mid in mem_ids:
            if mid in provided:
                raw_val = str(provided[mid])
                # Accept pre-computed 16-hex hash or raw content string
                if len(raw_val) == 16 and all(c in "0123456789abcdef" for c in raw_val.lower()):
                    span_map[mid] = raw_val.lower()
                else:
                    span_map[mid] = compute_proof_span_hash(raw_val)
            else:
                mut = self._mutations.get((tenant_id, mid))
                if mut is not None:
                    span_map[mid] = mut.span_hash

        exercised_set: frozenset[str] | None = None
        if exercised_contents_or_hashes is not None:
            ex_acc: set[str] = set()
            for val in exercised_contents_or_hashes:
                s_val = str(val)
                if len(s_val) == 16 and all(c in "0123456789abcdef" for c in s_val.lower()):
                    ex_acc.add(s_val.lower())
                else:
                    ex_acc.add(compute_proof_span_hash(s_val))
            exercised_set = frozenset(ex_acc)

        ev = CoverageDeclaredProofEvent(
            proof_id=proof_id or f"prf-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            covers_memory_ids=mem_ids,
            covered_span_hashes=span_map,
            proof_predicate=pred,
            verdict=verdict,
            exercised_span_hashes=exercised_set,
            checker_id=checker_id,
            emitted_at=_ensure_utc(emitted_at),
        )
        vacuous = ev.vacuous_memory_ids()
        if vacuous and ev.is_passing:
            self._silent_green_count += len(vacuous)

        self._proofs_by_tenant.setdefault(tenant_id, []).append(ev)
        for mid in mem_ids:
            self._proofs_by_memory.setdefault((tenant_id, mid), []).append(ev)
        return ev

    def backfill_legacy_proof(
        self,
        tenant_id: str,
        *,
        proof_description: str,
        proof_predicate: str,
        candidate_memories: Sequence[tuple[str, str]],
        emitted_at: datetime | None = None,
    ) -> CoverageDeclaredProofEvent:
        """Backfill a legacy coverage-less proof to edits by token overlap with confidence scoring."""
        desc_tokens = _linear_tokenize(proof_description)
        matched_ids: list[str] = []
        span_map: dict[str, str] = {}
        overlaps: list[float] = []

        for mid_raw, content in candidate_memories:
            mid = str(mid_raw).strip()
            if not mid:
                continue
            mem_tokens = _linear_tokenize(content)
            if not desc_tokens or not mem_tokens:
                continue
            inter = len(desc_tokens & mem_tokens)
            if inter == 0:
                continue
            conf = inter / min(len(desc_tokens), len(mem_tokens))
            matched_ids.append(mid)
            span_map[mid] = compute_proof_span_hash(content)
            overlaps.append(conf)

        avg_conf = (sum(overlaps) / len(overlaps)) if overlaps else 0.0
        ev = CoverageDeclaredProofEvent(
            proof_id=f"prf-bf-{uuid4().hex[:10]}",
            tenant_id=tenant_id,
            covers_memory_ids=tuple(dict.fromkeys(matched_ids)),
            covered_span_hashes=span_map,
            proof_predicate=proof_predicate.strip() or "legacy_backfill",
            verdict="pass",
            backfill_confidence=min(1.0, avg_conf),
            is_backfilled=True,
            checker_id="legacy_token_backfill",
            emitted_at=_ensure_utc(emitted_at),
        )
        self._proofs_by_tenant.setdefault(tenant_id, []).append(ev)
        for mid in ev.covers_memory_ids:
            self._proofs_by_memory.setdefault((tenant_id, mid), []).append(ev)
        return ev

    def evaluate_coverage(
        self,
        tenant_id: str,
        memory_id: str,
        content_or_span_hash: str | None = None,
        *,
        required_predicate: str | None = None,
    ) -> ProofCoverageVerdict:
        """Evaluate whether ``memory_id`` at its current content hash is covered by a valid proof."""
        mid = str(memory_id).strip()
        mut = self._mutations.get((tenant_id, mid))

        if content_or_span_hash is not None:
            raw = str(content_or_span_hash)
            if len(raw) == 16 and all(c in "0123456789abcdef" for c in raw.lower()):
                cur_hash = raw.lower()
            else:
                cur_hash = compute_proof_span_hash(raw)
        elif mut is not None:
            cur_hash = mut.span_hash
        else:
            cur_hash = compute_proof_span_hash("")

        req_pred = required_predicate.strip() if required_predicate else None
        mem_proofs = [p for p in self._proofs_by_memory.get((tenant_id, mid), ()) if p.is_passing]

        saw_stale_hash = False
        saw_pred_mismatch = False
        saw_vacuous = False
        saw_low_conf_backfill: CoverageDeclaredProofEvent | None = None

        # Check most-recent matching proofs first, though unchanged hashes never expire!
        for prf in reversed(mem_proofs):
            declared_hash = prf.covered_span_hashes.get(mid)
            if declared_hash != cur_hash:
                saw_stale_hash = True
                continue
            if req_pred is not None and prf.proof_predicate != req_pred:
                saw_pred_mismatch = True
                continue
            if mid in prf.vacuous_memory_ids():
                saw_vacuous = True
                continue
            if prf.is_backfilled and prf.backfill_confidence < self.min_backfill_confidence:
                saw_low_conf_backfill = prf
                continue

            self._emit_telemetry(verdict="pass", predicate=req_pred or "default")
            return ProofCoverageVerdict(
                tenant_id=tenant_id,
                memory_id=mid,
                current_span_hash=cur_hash,
                required_predicate=req_pred,
                is_covered=True,
                status=STATUS_COVERED,
                covering_proof_id=prf.proof_id,
                covering_predicate=prf.proof_predicate,
            )

        # Detect newer unrelated proofs that would have fooled a naive wall-clock recency gate!
        newer_unrelated: list[str] = []
        ref_ts = mut.mutated_at if mut is not None else None
        for t_prf in self._proofs_by_tenant.get(tenant_id, ()):
            if not t_prf.is_passing or mid in t_prf.covers_memory_ids:
                continue
            if ref_ts is None or t_prf.emitted_at >= ref_ts:
                newer_unrelated.append(t_prf.proof_id)

        if saw_low_conf_backfill is not None:
            status = STATUS_LOW_CONFIDENCE_BACKFILL
            reverify = True
        elif saw_vacuous:
            status = STATUS_VACUOUS_SILENT_GREEN
            reverify = True
        elif saw_stale_hash:
            status = STATUS_STALE_SPAN_HASH
            reverify = True
        elif saw_pred_mismatch:
            status = STATUS_PREDICATE_UNMATCHED
            reverify = False
        elif newer_unrelated:
            status = STATUS_UNCOVERED_NEWER_UNRELATED
            reverify = False
        else:
            status = STATUS_UNCOVERED_NO_PROOF
            reverify = False

        self._emit_telemetry(verdict="reject", predicate=req_pred or "default")
        return ProofCoverageVerdict(
            tenant_id=tenant_id,
            memory_id=mid,
            current_span_hash=cur_hash,
            required_predicate=req_pred,
            is_covered=False,
            status=status,
            newer_unrelated_proof_ids=tuple(newer_unrelated),
            advisory_reverify_required=reverify,
        )

    def evaluate_completion_gate(
        self,
        tenant_id: str,
        targets: Sequence[Any],
        *,
        required_predicate: str | None = None,
    ) -> CompletionGateReport:
        """Gate completion across a set of ``MemoryRecord``s or ``(memory_id, content)`` pairs."""
        verdicts: list[ProofCoverageVerdict] = []
        covered_ids: list[str] = []
        uncovered_ids: list[str] = []

        for item in targets:
            if isinstance(item, tuple) and len(item) == 2:
                mid, content = str(item[0]), str(item[1])
            elif isinstance(item, Mapping):
                mid = str(item.get("id") or item.get("memory_id") or "")
                content = str(item.get("text") or item.get("content") or "")
            else:
                rec = getattr(item, "record", item)
                mid = str(getattr(rec, "id", ""))
                content = str(getattr(rec, "text", ""))
            v = self.evaluate_coverage(
                tenant_id,
                mid,
                content,
                required_predicate=required_predicate,
            )
            verdicts.append(v)
            if v.is_covered:
                covered_ids.append(mid)
            else:
                uncovered_ids.append(mid)

        total = len(verdicts)
        uncov_rate = (len(uncovered_ids) / total) if total > 0 else 0.0
        return CompletionGateReport(
            tenant_id=tenant_id,
            completion_allowed=len(uncovered_ids) == 0,
            total_targets=total,
            covered_ids=tuple(covered_ids),
            uncovered_ids=tuple(uncovered_ids),
            uncovered_completion_rate=uncov_rate,
            silent_green_vacuous_count=self._silent_green_count,
            verdicts=tuple(verdicts),
        )

    def _emit_telemetry(self, *, verdict: str, predicate: str) -> None:
        if self.guard_telemetry is not None and hasattr(self.guard_telemetry, "record_verdict"):
            self.guard_telemetry.record_verdict(
                check_id="coverage_declared_proof_gate",
                config_fingerprint=f"pred:{predicate}",
                verdict=verdict,
            )
