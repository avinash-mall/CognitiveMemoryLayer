"""Evidence-span-bound verification records requiring resolvable `source_ids` + `span_hash`.

Ensures `epistemic_state='verified'` promotions carry a verifiable pointer to the
backing evidence span (`source_ids` + 16-char SHA-256 `span_hash` compatible with
`epistemic_fidelity.py`). Unbacked `'verified'` claims lacking resolvable evidence
pointers or failing span hash verification are demoted to `unanchored_verified`
(advisory-only) at promotion or recall audit and queued for re-verification.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def compute_span_hash(span_text: str) -> str:
    """Compute 16-char SHA-256 hash compatible with `epistemic_fidelity.py` `span_hash`."""
    return hashlib.sha256((span_text or "").encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class EvidenceSpanBinding:
    """Cryptographic binding from a verified claim to its backing evidence span."""

    claim_id: str
    source_ids: tuple[str, ...]
    span_hash: str
    evidence_span_ref: str
    verifier: str = "consolidation_verifier"
    verified_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "source_ids": list(self.source_ids),
            "span_hash": self.span_hash,
            "evidence_span_ref": self.evidence_span_ref,
            "verifier": self.verifier,
            "verified_at": self.verified_at.isoformat(),
        }

    @classmethod
    def from_metadata(
        cls,
        meta: Mapping[str, Any] | None,
        *,
        claim_id: str = "",
    ) -> EvidenceSpanBinding | None:
        """Extract `EvidenceSpanBinding` from `evidence_span_binding` or compaction fidelity metadata."""
        if not isinstance(meta, Mapping):
            return None
        raw = meta.get("evidence_span_binding")
        if isinstance(raw, Mapping):
            sids_raw = raw.get("source_ids")
            sids = (
                tuple(str(s) for s in sids_raw if str(s).strip())
                if isinstance(sids_raw, Sequence) and not isinstance(sids_raw, str)
                else ()
            )
            shash = str(raw.get("span_hash") or "").strip()
            if sids and shash:
                return cls(
                    claim_id=str(raw.get("claim_id") or claim_id),
                    source_ids=sids,
                    span_hash=shash,
                    evidence_span_ref=str(raw.get("evidence_span_ref") or f"{sids[0]}#{shash}"),
                    verifier=str(raw.get("verifier") or "consolidation_verifier"),
                )

        # Fallback: compaction_lineage.source_ids + fidelity_watermark.span_hash / source_content_hashes
        lineage = meta.get("compaction_lineage")
        watermark = meta.get("fidelity_watermark")
        src_hashes = meta.get("source_content_hashes")

        sids_list: list[str] = []
        if isinstance(meta.get("source_ids"), Sequence) and not isinstance(
            meta.get("source_ids"), str
        ):
            sids_list.extend(str(s) for s in meta["source_ids"] if str(s).strip())
        elif isinstance(lineage, Mapping) and isinstance(lineage.get("source_ids"), Sequence):
            sids_list.extend(str(s) for s in lineage["source_ids"] if str(s).strip())
        elif isinstance(src_hashes, Mapping):
            sids_list.extend(str(k) for k in src_hashes if str(k).strip())

        shash_val = str(meta.get("span_hash") or "").strip()
        if not shash_val and isinstance(watermark, Mapping):
            shash_val = str(watermark.get("span_hash") or "").strip()
        if not shash_val and isinstance(src_hashes, Mapping) and sids_list:
            shash_val = str(src_hashes.get(sids_list[0]) or "").strip()

        if sids_list and shash_val:
            return cls(
                claim_id=claim_id,
                source_ids=tuple(sids_list),
                span_hash=shash_val,
                evidence_span_ref=f"{sids_list[0]}#{shash_val}",
            )
        return None


def is_unanchored_verified_metadata(meta: Mapping[str, Any] | None) -> bool:
    """Return True if metadata represents a demoted or unbacked `unanchored_verified` claim."""
    if not isinstance(meta, Mapping):
        return False
    ep_state = str(meta.get("epistemic_state") or "").strip().lower()
    span_st = str(meta.get("span_verification_status") or "").strip().lower()
    if ep_state == "unanchored_verified" or span_st == "unanchored_verified":
        return True
    if ep_state == "verified" and bool(meta.get("require_span_bound_verification")):
        return EvidenceSpanBinding.from_metadata(meta) is None
    return False


class EvidenceSpanStore:
    """Append-only evidence span store validating `'verified'` promotions and recall records."""

    def __init__(self) -> None:
        # source_id -> set of registered 16-char span hashes + current primary hash
        self._spans_by_source: dict[str, dict[str, str]] = {}
        self._current_hash_by_source: dict[str, str] = {}
        self._reverify_queue: list[str] = []

    @property
    def reverify_queue(self) -> list[str]:
        return list(self._reverify_queue)

    def register_span(self, source_id: str, span_text: str) -> str:
        """Register or update an evidence span for `source_id`, returning its 16-char `span_hash`."""
        shash = compute_span_hash(span_text)
        self._spans_by_source.setdefault(source_id, {})[shash] = span_text
        self._current_hash_by_source[source_id] = shash
        return shash

    def has_resolvable_binding(
        self,
        binding: EvidenceSpanBinding,
        *,
        require_current_span: bool = True,
    ) -> bool:
        """Verify that at least one `source_id` exists in store and matches `binding.span_hash`."""
        if not binding.source_ids or not binding.span_hash:
            return False
        for sid in binding.source_ids:
            if require_current_span:
                cur = self._current_hash_by_source.get(sid)
                if cur is not None and cur == binding.span_hash:
                    return True
            else:
                if binding.span_hash in self._spans_by_source.get(sid, {}):
                    return True
        return False

    def promote_to_verified(
        self,
        item: Any,
        *,
        source_ids: Sequence[str] | None = None,
        span_text: str | None = None,
        span_hash: str | None = None,
        verifier: str = "consolidation_verifier",
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Promote `item` to `epistemic_state='verified'` iff backed by resolvable `source_ids` + `span_hash`."""
        rec = getattr(item, "record", item)
        claim_id = str(getattr(rec, "id", "") or "claim")
        meta = dict(getattr(rec, "metadata", None) or {})
        clean_sids = tuple(str(s).strip() for s in (source_ids or ()) if str(s).strip())

        eff_hash = (span_hash or "").strip()
        if span_text is not None and clean_sids:
            eff_hash = self.register_span(clean_sids[0], span_text)

        binding = (
            EvidenceSpanBinding(
                claim_id=claim_id,
                source_ids=clean_sids,
                span_hash=eff_hash,
                evidence_span_ref=f"{clean_sids[0]}#{eff_hash}",
                verifier=verifier,
                verified_at=now or datetime.now(UTC),
            )
            if clean_sids and eff_hash
            else EvidenceSpanBinding.from_metadata(meta, claim_id=claim_id)
        )

        if binding is None or not self.has_resolvable_binding(binding):
            meta["epistemic_state"] = "unanchored_verified"
            meta["span_verification_status"] = "unanchored_verified"
            meta["advisory_only"] = True
            meta["verification_pending"] = True
            rec.metadata = meta
            if claim_id not in self._reverify_queue:
                self._reverify_queue.append(claim_id)
            return {
                "claim_id": claim_id,
                "promoted": False,
                "status": "unanchored_verified",
                "reverify_queued": True,
            }

        meta["epistemic_state"] = "verified"
        meta["span_verification_status"] = "span_verified"
        meta["evidence_span_binding"] = binding.to_dict()
        meta["require_span_bound_verification"] = True
        meta["last_verified_at"] = binding.verified_at.isoformat()
        meta.pop("verification_pending", None)
        rec.metadata = meta
        return {
            "claim_id": claim_id,
            "promoted": True,
            "status": "span_verified",
            "binding": binding.to_dict(),
        }

    def audit_recall_candidates(
        self,
        candidates: Sequence[Any],
        *,
        require_current_span: bool = True,
    ) -> list[dict[str, Any]]:
        """Demote `'verified'` candidates lacking resolvable/matching evidence spans to `unanchored_verified`."""
        demoted: list[dict[str, Any]] = []
        for item in candidates:
            rec = getattr(item, "record", item)
            meta = getattr(rec, "metadata", None)
            if not isinstance(meta, dict):
                continue
            ep_state = str(meta.get("epistemic_state") or "").strip().lower()
            if ep_state != "verified":
                continue
            claim_id = str(getattr(rec, "id", "") or "claim")
            binding = EvidenceSpanBinding.from_metadata(meta, claim_id=claim_id)
            if binding is None or not self.has_resolvable_binding(
                binding, require_current_span=require_current_span
            ):
                updated = dict(meta)
                updated["epistemic_state"] = "unanchored_verified"
                updated["span_verification_status"] = "unanchored_verified"
                updated["advisory_only"] = True
                updated["verification_pending"] = True
                rec.metadata = updated
                if claim_id not in self._reverify_queue:
                    self._reverify_queue.append(claim_id)
                demoted.append(
                    {
                        "claim_id": claim_id,
                        "demoted_to": "unanchored_verified",
                        "had_binding": binding is not None,
                    }
                )
        return demoted


__all__ = [
    "EvidenceSpanBinding",
    "EvidenceSpanStore",
    "compute_span_hash",
    "is_unanchored_verified_metadata",
]
