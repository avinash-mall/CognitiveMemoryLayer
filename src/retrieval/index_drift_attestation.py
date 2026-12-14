"""Offline/diagnostic store-vs-index drift attestation for four-pathway retrieval.

Verifies that secondary retrieval projections (`vector`, `fts5`, `graph`) faithfully
point to the authoritative bytes in the primary memory store without adding latency
to hot-path reads:
1. Classifies drift into `phantom_index_entry` (in index, missing/inactive in store),
   `missing_from_index` (active in store, absent from index), and
   `stale_digest_mismatch` (pointer resolves to drifted content digest).
2. Produces HMAC-SHA256-signed `IndexDriftAttestation` reports (`verify_signature`).
3. Annotates fetch-time pointer provenance tuples with `index_verified_at` and
   decodable `retrieval_state` (`INDEX_CONFIRMED`, `INDEX_UNVERIFIED`, `INDEX_SUSPECT`)
   so downstream CA1 Reality Monitor / confidence gates can downgrade suspect pointers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

DRIFT_PHANTOM_INDEX_ENTRY = "phantom_index_entry"
DRIFT_MISSING_FROM_INDEX = "missing_from_index"
DRIFT_STALE_DIGEST_MISMATCH = "stale_digest_mismatch"

STATE_INDEX_CONFIRMED = "INDEX_CONFIRMED"
STATE_INDEX_UNVERIFIED = "INDEX_UNVERIFIED"
STATE_INDEX_SUSPECT = "INDEX_SUSPECT"


def compute_record_digest(text: str) -> str:
    """Compute canonical SHA-256 hex digest over stored record text bytes."""
    normalized = (text or "").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StoreRecordSnapshot:
    """Lightweight primary-store record snapshot for offline index parity audits."""

    memory_id: str
    tenant_id: str
    content_digest: str
    is_active: bool = True

    @classmethod
    def from_record(cls, record: Any, *, default_tenant: str = "global") -> StoreRecordSnapshot:
        """Build snapshot from a `MemoryRecord`, `RetrievedMemory`, or mapping."""
        rec = getattr(record, "record", record)
        if isinstance(rec, cls):
            return rec
        if isinstance(rec, Mapping):
            mem_id = str(rec.get("memory_id") or rec.get("id") or "")
            t_id = str(rec.get("tenant_id") or default_tenant)
            digest = str(rec.get("content_digest") or "") or compute_record_digest(
                str(rec.get("text") or "")
            )
            raw_status = str(rec.get("status") or "active").strip().lower()
            active = bool(rec["is_active"]) if "is_active" in rec else raw_status == "active"
            return cls(
                memory_id=mem_id,
                tenant_id=t_id,
                content_digest=digest,
                is_active=active,
            )

        mem_id = str(getattr(rec, "id", ""))
        t_id = str(getattr(rec, "tenant_id", "") or default_tenant)
        raw_status_obj = getattr(rec, "status", "active")
        status_str = (
            str(getattr(raw_status_obj, "value", raw_status_obj) or "active").strip().lower()
        )
        digest = compute_record_digest(str(getattr(rec, "text", "") or ""))
        return cls(
            memory_id=mem_id,
            tenant_id=t_id,
            content_digest=digest,
            is_active=(status_str == "active"),
        )


@dataclass(frozen=True)
class IndexProjectionEntry:
    """Projected pointer entry in a secondary index (`vector`, `fts5`, or `graph`)."""

    memory_id: str
    index_kind: str
    projected_digest: str

    @classmethod
    def from_text(cls, memory_id: str, index_kind: str, text: str) -> IndexProjectionEntry:
        return cls(
            memory_id=str(memory_id),
            index_kind=(index_kind or "vector").strip().lower(),
            projected_digest=compute_record_digest(text),
        )


@dataclass(frozen=True)
class IndexDriftFinding:
    """Single store-vs-index parity discrepancy."""

    memory_id: str
    index_kind: str
    drift_class: str
    store_digest: str | None = None
    index_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "index_kind": self.index_kind,
            "drift_class": self.drift_class,
            "store_digest": self.store_digest,
            "index_digest": self.index_digest,
        }


def _compute_attestation_hmac(payload: Mapping[str, Any], secret_key: str) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hmac.new(
        secret_key.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


@dataclass(frozen=True)
class IndexDriftAttestation:
    """Signed offline parity attestation across primary store and retrieval indices."""

    attestation_id: str
    tenant_id: str
    audited_at: datetime
    index_kinds_checked: tuple[str, ...]
    store_active_count: int
    findings: tuple[IndexDriftFinding, ...]
    retrieval_state: str
    suspect_memory_ids: tuple[str, ...]
    counts_by_class: dict[str, int]
    signature_hmac_sha256: str

    def _signing_payload(self) -> dict[str, Any]:
        return {
            "attestation_id": self.attestation_id,
            "tenant_id": self.tenant_id,
            "audited_at": self.audited_at.isoformat(),
            "index_kinds_checked": list(self.index_kinds_checked),
            "store_active_count": self.store_active_count,
            "findings": [f.to_dict() for f in self.findings],
            "retrieval_state": self.retrieval_state,
            "suspect_memory_ids": list(self.suspect_memory_ids),
            "counts_by_class": dict(self.counts_by_class),
        }

    def verify_signature(self, secret_key: str) -> bool:
        """Verify HMAC-SHA256 integrity of this attestation report."""
        expected = _compute_attestation_hmac(self._signing_payload(), secret_key)
        return hmac.compare_digest(self.signature_hmac_sha256, expected)

    def to_dict(self) -> dict[str, Any]:
        base = self._signing_payload()
        base["signature_hmac_sha256"] = self.signature_hmac_sha256
        return base


@dataclass(frozen=True)
class PointerProvenanceAnnotation:
    """Read-path pointer verification state distinguishing verified vs suspect indices."""

    memory_id: str
    fetched_at: datetime
    index_verified_at: datetime | None
    retrieval_state: str
    confidence_multiplier: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "fetched_at": self.fetched_at.isoformat(),
            "index_verified_at": (
                self.index_verified_at.isoformat() if self.index_verified_at else None
            ),
            "retrieval_state": self.retrieval_state,
            "confidence_multiplier": self.confidence_multiplier,
        }


class IndexDriftAuditor:
    """Executes offline store-vs-index parity audits and tracks `INDEX_SUSPECT` pointers."""

    def __init__(
        self,
        *,
        signing_secret: str = "cml-index-drift-attestation-v34",
        suspect_confidence_multiplier: float = 0.60,
    ) -> None:
        if not signing_secret:
            raise ValueError("signing_secret must be non-empty")
        self._signing_secret = signing_secret
        self.suspect_confidence_multiplier = max(
            0.0, min(1.0, float(suspect_confidence_multiplier))
        )
        self._latest_attestations: dict[str, IndexDriftAttestation] = {}
        self._suspect_ids_by_tenant: dict[str, set[str]] = {}
        self._verified_at_by_tenant: dict[str, datetime] = {}

    def latest_attestation(self, tenant_id: str = "global") -> IndexDriftAttestation | None:
        return self._latest_attestations.get((tenant_id or "global").strip() or "global")

    def audit_parity(
        self,
        tenant_id: str,
        primary_records: Sequence[Any],
        index_projections: Mapping[str, Sequence[IndexProjectionEntry]],
        *,
        now: datetime | None = None,
    ) -> IndexDriftAttestation:
        """Compare primary store records against `vector`/`fts5`/`graph` index projections."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"

        snapshots = [
            StoreRecordSnapshot.from_record(rec, default_tenant=t_key) for rec in primary_records
        ]
        by_id: dict[str, StoreRecordSnapshot] = {
            s.memory_id: s for s in snapshots if s.tenant_id == t_key and s.memory_id
        }
        active_by_id: dict[str, StoreRecordSnapshot] = {
            mid: s for mid, s in by_id.items() if s.is_active
        }

        checked_kinds = tuple(sorted(str(k).strip().lower() for k in index_projections))
        findings: list[IndexDriftFinding] = []
        counts: dict[str, int] = {
            DRIFT_PHANTOM_INDEX_ENTRY: 0,
            DRIFT_MISSING_FROM_INDEX: 0,
            DRIFT_STALE_DIGEST_MISMATCH: 0,
        }
        suspect_ids: set[str] = set()

        for raw_kind in checked_kinds:
            entries = index_projections.get(raw_kind) or ()
            seen_in_index: set[str] = set()
            for entry in entries:
                mid = str(entry.memory_id)
                seen_in_index.add(mid)
                store_snap = active_by_id.get(mid)
                if store_snap is None:
                    inactive_snap = by_id.get(mid)
                    findings.append(
                        IndexDriftFinding(
                            memory_id=mid,
                            index_kind=raw_kind,
                            drift_class=DRIFT_PHANTOM_INDEX_ENTRY,
                            store_digest=(
                                inactive_snap.content_digest if inactive_snap is not None else None
                            ),
                            index_digest=entry.projected_digest,
                        )
                    )
                    counts[DRIFT_PHANTOM_INDEX_ENTRY] += 1
                    suspect_ids.add(mid)
                elif store_snap.content_digest != entry.projected_digest:
                    findings.append(
                        IndexDriftFinding(
                            memory_id=mid,
                            index_kind=raw_kind,
                            drift_class=DRIFT_STALE_DIGEST_MISMATCH,
                            store_digest=store_snap.content_digest,
                            index_digest=entry.projected_digest,
                        )
                    )
                    counts[DRIFT_STALE_DIGEST_MISMATCH] += 1
                    suspect_ids.add(mid)

            for active_id, active_snap in sorted(active_by_id.items()):
                if active_id not in seen_in_index:
                    findings.append(
                        IndexDriftFinding(
                            memory_id=active_id,
                            index_kind=raw_kind,
                            drift_class=DRIFT_MISSING_FROM_INDEX,
                            store_digest=active_snap.content_digest,
                            index_digest=None,
                        )
                    )
                    counts[DRIFT_MISSING_FROM_INDEX] += 1
                    suspect_ids.add(active_id)

        state = STATE_INDEX_SUSPECT if findings else STATE_INDEX_CONFIRMED
        attestation_id = f"ida-{uuid4().hex[:12]}"
        sorted_suspects = tuple(sorted(suspect_ids))
        findings_tuple = tuple(findings)

        unsigned_payload = {
            "attestation_id": attestation_id,
            "tenant_id": t_key,
            "audited_at": eval_now.isoformat(),
            "index_kinds_checked": list(checked_kinds),
            "store_active_count": len(active_by_id),
            "findings": [f.to_dict() for f in findings_tuple],
            "retrieval_state": state,
            "suspect_memory_ids": list(sorted_suspects),
            "counts_by_class": dict(counts),
        }
        sig = _compute_attestation_hmac(unsigned_payload, self._signing_secret)
        report = IndexDriftAttestation(
            attestation_id=attestation_id,
            tenant_id=t_key,
            audited_at=eval_now,
            index_kinds_checked=checked_kinds,
            store_active_count=len(active_by_id),
            findings=findings_tuple,
            retrieval_state=state,
            suspect_memory_ids=sorted_suspects,
            counts_by_class=counts,
            signature_hmac_sha256=sig,
        )
        self._latest_attestations[t_key] = report
        self._suspect_ids_by_tenant[t_key] = set(sorted_suspects)
        self._verified_at_by_tenant[t_key] = eval_now
        return report

    def annotate_pointer_provenance(
        self,
        memory_id: str,
        *,
        tenant_id: str = "global",
        fetched_at: datetime | None = None,
    ) -> PointerProvenanceAnnotation:
        """Annotate a read-time provenance pointer with `index_verified_at` and `INDEX_*` state."""
        ts = fetched_at or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        verified_at = self._verified_at_by_tenant.get(t_key)
        if verified_at is None:
            return PointerProvenanceAnnotation(
                memory_id=str(memory_id),
                fetched_at=ts,
                index_verified_at=None,
                retrieval_state=STATE_INDEX_UNVERIFIED,
                confidence_multiplier=0.95,
            )

        if str(memory_id) in self._suspect_ids_by_tenant.get(t_key, set()):
            return PointerProvenanceAnnotation(
                memory_id=str(memory_id),
                fetched_at=ts,
                index_verified_at=verified_at,
                retrieval_state=STATE_INDEX_SUSPECT,
                confidence_multiplier=self.suspect_confidence_multiplier,
            )

        return PointerProvenanceAnnotation(
            memory_id=str(memory_id),
            fetched_at=ts,
            index_verified_at=verified_at,
            retrieval_state=STATE_INDEX_CONFIRMED,
            confidence_multiplier=1.0,
        )
