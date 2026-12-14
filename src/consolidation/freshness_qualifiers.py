"""Freshness-scoped qualifiers with RFC-9111 stale-while-revalidate consolidation.

Attaches explicit validity windows (`valid_from`, `expires_at`, `revalidate_before`,
`source_version`, `owner`) to holds, constraints, and qualified claims:
- Expired-but-unrevalidated qualifiers are never presented as current; retrieval wraps
  them in a `StalenessReceipt`.
- Micro-sleep consolidation decays expired qualifiers into the `unresolved_evidence`
  band rather than silently dropping or promoting them, ensuring absence of a hold
  is never inferred from the mere passage of time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def parse_qualifier_dt(val: datetime | str | None) -> datetime | None:
    """Parse an optional datetime or ISO-8601 string into timezone-aware UTC."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=UTC)
    raw = str(val).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class StalenessReceipt:
    """RFC-9111 stale-while-revalidate receipt wrapping a non-fresh qualifier."""

    qualifier_id: str
    freshness_state: str
    last_proven_statement: str
    last_proven_at: str
    valid_from: str
    expired_at: str | None
    revalidate_before: str | None
    source_version: str
    owner: str
    allow_as_current: bool = False
    gate_directive: str = "revalidate_or_hold"

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualifier_id": self.qualifier_id,
            "freshness_state": self.freshness_state,
            "last_proven_statement": self.last_proven_statement,
            "last_proven_at": self.last_proven_at,
            "valid_from": self.valid_from,
            "expired_at": self.expired_at,
            "revalidate_before": self.revalidate_before,
            "source_version": self.source_version,
            "owner": self.owner,
            "allow_as_current": self.allow_as_current,
            "gate_directive": self.gate_directive,
        }


@dataclass(frozen=True)
class FreshnessScopedQualifier:
    """Typed validity-windowed qualifier/hold record with auditable revalidation lifecycle."""

    qualifier_id: str
    statement: str
    valid_from: datetime
    expires_at: datetime | None = None
    revalidate_before: datetime | None = None
    source_version: str = "v1"
    owner: str = "system"
    tenant_id: str = ""
    scope: str = "global"
    band: str = "active"
    last_proven_at: datetime | None = None
    revalidation_receipts: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def evaluate_freshness(self, *, now: datetime | None = None) -> str:
        """Evaluate RFC-9111 freshness state at `now`.

        Returns one of:
        - `fresh`: active and within both `expires_at` and `revalidate_before`
        - `not_yet_valid`: `now < valid_from`
        - `stale_while_revalidate`: past soft boundary while within revalidation grace
        - `unresolved_evidence`: decayed band or hard-expired past `expires_at` & grace
        """
        if self.band == "unresolved_evidence":
            return "unresolved_evidence"
        if self.band == "revoked":
            return "revoked"
        ref_now = parse_qualifier_dt(now) or datetime.now(UTC)
        v_from = parse_qualifier_dt(self.valid_from) or ref_now
        if ref_now < v_from:
            return "not_yet_valid"

        exp_dt = parse_qualifier_dt(self.expires_at)
        rev_dt = parse_qualifier_dt(self.revalidate_before)

        if exp_dt is not None and ref_now > exp_dt:
            if rev_dt is not None and ref_now <= rev_dt:
                return "stale_while_revalidate"
            return "unresolved_evidence"

        if rev_dt is not None and ref_now > rev_dt:
            return "stale_while_revalidate"

        return "fresh"

    def build_staleness_receipt(self, *, now: datetime | None = None) -> StalenessReceipt | None:
        """Return a `StalenessReceipt` if this qualifier is no longer `fresh`."""
        state = self.evaluate_freshness(now=now)
        if state == "fresh":
            return None
        proven_dt = parse_qualifier_dt(self.last_proven_at) or parse_qualifier_dt(self.valid_from)
        proven_iso = (proven_dt or datetime.now(UTC)).isoformat()
        v_from_iso = (parse_qualifier_dt(self.valid_from) or datetime.now(UTC)).isoformat()
        exp_dt = parse_qualifier_dt(self.expires_at)
        rev_dt = parse_qualifier_dt(self.revalidate_before)
        directive = (
            "block_and_reresolve" if state == "unresolved_evidence" else "revalidate_or_hold"
        )
        return StalenessReceipt(
            qualifier_id=self.qualifier_id,
            freshness_state=state,
            last_proven_statement=self.statement,
            last_proven_at=proven_iso,
            valid_from=v_from_iso,
            expired_at=exp_dt.isoformat() if exp_dt is not None else None,
            revalidate_before=rev_dt.isoformat() if rev_dt is not None else None,
            source_version=self.source_version,
            owner=self.owner,
            allow_as_current=False,
            gate_directive=directive,
        )

    def to_metadata(self) -> dict[str, Any]:
        """Serialize qualifier into `MemoryRecord.metadata` structure."""
        exp_dt = parse_qualifier_dt(self.expires_at)
        rev_dt = parse_qualifier_dt(self.revalidate_before)
        v_from = parse_qualifier_dt(self.valid_from) or datetime.now(UTC)
        proven_dt = parse_qualifier_dt(self.last_proven_at) or v_from
        payload: dict[str, Any] = {
            "qualifier_id": self.qualifier_id,
            "statement": self.statement,
            "valid_from": v_from.isoformat(),
            "expires_at": exp_dt.isoformat() if exp_dt is not None else None,
            "revalidate_before": rev_dt.isoformat() if rev_dt is not None else None,
            "source_version": self.source_version,
            "owner": self.owner,
            "scope": self.scope,
            "band": self.band,
            "last_proven_at": proven_dt.isoformat(),
            "revalidation_receipts": [dict(r) for r in self.revalidation_receipts],
        }
        return {
            "freshness_qualifier": payload,
            "freshness_band": self.band,
            "expires_at": payload["expires_at"],
            "revalidate_before": payload["revalidate_before"],
        }

    @classmethod
    def from_metadata(
        cls,
        meta: Mapping[str, Any] | None,
        *,
        statement: str = "",
        tenant_id: str = "",
    ) -> FreshnessScopedQualifier | None:
        """Reconstruct a `FreshnessScopedQualifier` from record metadata if present."""
        if not isinstance(meta, Mapping):
            return None
        # Do not collide with simulated-intent `commit_status` records
        if str(meta.get("commit_status") or "").strip().lower() in {
            "simulated",
            "planned",
            "expired_intention",
        }:
            return None

        raw_q = meta.get("freshness_qualifier")
        if isinstance(raw_q, Mapping):
            v_from = parse_qualifier_dt(raw_q.get("valid_from")) or datetime.now(UTC)
            exp_dt = parse_qualifier_dt(raw_q.get("expires_at"))
            rev_dt = parse_qualifier_dt(raw_q.get("revalidate_before"))
            proven_dt = parse_qualifier_dt(raw_q.get("last_proven_at")) or v_from
            receipts_raw = raw_q.get("revalidation_receipts")
            receipts = (
                tuple(dict(r) for r in receipts_raw if isinstance(r, Mapping))
                if isinstance(receipts_raw, Sequence)
                else ()
            )
            band = str(meta.get("freshness_band") or raw_q.get("band") or "active").strip().lower()
            return cls(
                qualifier_id=str(raw_q.get("qualifier_id") or f"qual-{uuid4().hex[:10]}"),
                statement=str(raw_q.get("statement") or statement or ""),
                valid_from=v_from,
                expires_at=exp_dt,
                revalidate_before=rev_dt,
                source_version=str(raw_q.get("source_version") or "v1"),
                owner=str(raw_q.get("owner") or "system"),
                tenant_id=tenant_id,
                scope=str(raw_q.get("scope") or meta.get("activation") or "global"),
                band=band,
                last_proven_at=proven_dt,
                revalidation_receipts=receipts,
            )

        has_top_freshness = (
            "revalidate_before" in meta
            or meta.get("freshness_band") == "unresolved_evidence"
            or ("expires_at" in meta and "verification_pin" not in meta)
        )
        if not has_top_freshness:
            return None

        v_from = parse_qualifier_dt(meta.get("valid_from")) or datetime.now(UTC)
        exp_dt = parse_qualifier_dt(meta.get("expires_at"))
        rev_dt = parse_qualifier_dt(meta.get("revalidate_before"))
        if (
            exp_dt is None
            and rev_dt is None
            and meta.get("freshness_band") != "unresolved_evidence"
        ):
            return None
        proven_dt = parse_qualifier_dt(meta.get("last_proven_at")) or v_from
        band = str(meta.get("freshness_band") or "active").strip().lower()
        return cls(
            qualifier_id=str(meta.get("qualifier_id") or f"qual-{uuid4().hex[:10]}"),
            statement=statement,
            valid_from=v_from,
            expires_at=exp_dt,
            revalidate_before=rev_dt,
            source_version=str(meta.get("source_version") or "v1"),
            owner=str(meta.get("owner") or "system"),
            tenant_id=tenant_id,
            scope=str(meta.get("scope") or meta.get("activation") or "global"),
            band=band,
            last_proven_at=proven_dt,
        )


def evaluate_metadata_freshness(
    meta: Mapping[str, Any] | None,
    *,
    statement: str = "",
    now: datetime | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Evaluate serve-time freshness marker and optional staleness receipt for `meta`."""
    qual = FreshnessScopedQualifier.from_metadata(meta, statement=statement)
    if qual is None:
        return None, None
    state = qual.evaluate_freshness(now=now)
    if state == "fresh":
        return "fresh", None
    receipt = qual.build_staleness_receipt(now=now)
    return state, (receipt.to_dict() if receipt is not None else None)


@dataclass(frozen=True)
class FreshnessDecayReport:
    """Summary of micro-sleep freshness qualifier consolidation."""

    inspected: int
    fresh_retained: int
    decayed_to_unresolved: int
    silent_drops: int
    silent_promotions: int
    unresolved_qualifier_ids: tuple[str, ...]


class FreshnessConsolidationDecayer:
    """Decays expired qualifiers into `unresolved_evidence` and audits revalidation gates."""

    def __init__(self) -> None:
        self._unresolved_band: dict[str, FreshnessScopedQualifier] = {}

    @property
    def unresolved_band(self) -> dict[str, FreshnessScopedQualifier]:
        return dict(self._unresolved_band)

    def consolidate_records(
        self,
        records: Sequence[Any],
        *,
        now: datetime | None = None,
    ) -> FreshnessDecayReport:
        """Decay expired qualifiers into `unresolved_evidence` in-place without dropping or promoting."""
        ref_now = parse_qualifier_dt(now) or datetime.now(UTC)
        inspected = 0
        fresh_retained = 0
        decayed_ids: list[str] = []

        for item in records:
            rec = getattr(item, "record", item)
            meta = getattr(rec, "metadata", None)
            if not isinstance(meta, dict):
                continue
            text = str(getattr(rec, "text", "") or "")
            tenant_id = str(getattr(rec, "tenant_id", "") or "")
            qual = FreshnessScopedQualifier.from_metadata(meta, statement=text, tenant_id=tenant_id)
            if qual is None:
                continue
            inspected += 1
            state = qual.evaluate_freshness(now=ref_now)
            if state in {"stale_while_revalidate", "unresolved_evidence"}:
                decayed_qual = replace(qual, band="unresolved_evidence")
                receipt = decayed_qual.build_staleness_receipt(now=ref_now)
                updated_meta = dict(meta)
                updated_meta.update(decayed_qual.to_metadata())
                if receipt is not None:
                    updated_meta["staleness_receipt"] = receipt.to_dict()
                rec.metadata = updated_meta
                self._unresolved_band[decayed_qual.qualifier_id] = decayed_qual
                decayed_ids.append(decayed_qual.qualifier_id)
            else:
                fresh_retained += 1

        return FreshnessDecayReport(
            inspected=inspected,
            fresh_retained=fresh_retained,
            decayed_to_unresolved=len(decayed_ids),
            silent_drops=0,
            silent_promotions=0,
            unresolved_qualifier_ids=tuple(decayed_ids),
        )

    def revalidate_qualifier(
        self,
        qualifier: FreshnessScopedQualifier,
        *,
        branch_taken: str,
        new_expires_at: datetime | None = None,
        new_revalidate_before: datetime | None = None,
        new_source_version: str | None = None,
        verifier: str = "release_gate",
        rationale: str = "",
        now: datetime | None = None,
    ) -> tuple[FreshnessScopedQualifier, dict[str, Any]]:
        """Record an auditable gate revalidation receipt (`renewed` or `explicitly_released`)."""
        ref_now = parse_qualifier_dt(now) or datetime.now(UTC)
        norm_branch = branch_taken.strip().lower()
        next_version = new_source_version or qualifier.source_version
        receipt = {
            "receipt_id": f"rev-{uuid4().hex[:10]}",
            "qualifier_id": qualifier.qualifier_id,
            "branch_taken": norm_branch,
            "verified_at": ref_now.isoformat(),
            "verifier": verifier,
            "previous_source_version": qualifier.source_version,
            "new_source_version": next_version,
            "rationale": rationale,
        }
        new_band = "revoked" if norm_branch in {"explicitly_released", "revoked"} else "active"
        updated = replace(
            qualifier,
            expires_at=new_expires_at if new_band == "active" else qualifier.expires_at,
            revalidate_before=(
                new_revalidate_before if new_band == "active" else qualifier.revalidate_before
            ),
            source_version=next_version,
            band=new_band,
            last_proven_at=ref_now,
            revalidation_receipts=(*qualifier.revalidation_receipts, receipt),
        )
        self._unresolved_band.pop(qualifier.qualifier_id, None)
        return updated, receipt

    def check_release_gate(self, *, scope: str | None = None) -> dict[str, Any]:
        """Fail-closed release gate querying `unresolved_evidence` holds before permitting action."""
        target_scope = (scope or "").strip().lower()
        blocking: list[dict[str, Any]] = []
        for qual in self._unresolved_band.values():
            q_scope = qual.scope.strip().lower()
            if target_scope and q_scope not in {"global", target_scope}:
                continue
            receipt = qual.build_staleness_receipt()
            blocking.append(
                {
                    "qualifier_id": qual.qualifier_id,
                    "statement": qual.statement,
                    "scope": qual.scope,
                    "owner": qual.owner,
                    "source_version": qual.source_version,
                    "staleness_receipt": receipt.to_dict() if receipt is not None else None,
                }
            )
        return {
            "allowed": len(blocking) == 0,
            "gate_action": "allow" if not blocking else "block_until_revalidated",
            "unresolved_holds": blocking,
        }


__all__ = [
    "FreshnessConsolidationDecayer",
    "FreshnessDecayReport",
    "FreshnessScopedQualifier",
    "StalenessReceipt",
    "evaluate_metadata_freshness",
    "parse_qualifier_dt",
]
