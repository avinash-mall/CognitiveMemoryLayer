"""Receipt Trust-Boundary Tags: typed confirmation dimensions and terminal assumption tracking.

Decomposes opaque ``"confirmed"`` / boolean receipts into explicit correctness dimensions:
- ``transport_ok``: payload crossed transport boundary without protocol error.
- ``schema_valid``: response/artifact conformed to expected structural schema.
- ``semantic_effect_verified``: intended downstream state transition was independently observed.
- ``persistence_durable``: target storage layer guaranteed crash-durable commit.

Every receipt declares ``implicitly_trusted_layers`` (layers assumed rather than verified)
so recall and ``/explain`` diagnostics can discount confidence for unresolved trust chains
and surface ``"terminates at: <boundary>"`` instead of treating formatted assumptions as
ground truth.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

CORE_CONFIRM_DIMENSIONS: tuple[str, ...] = (
    "transport_ok",
    "schema_valid",
    "semantic_effect_verified",
    "persistence_durable",
)

DEFAULT_LAYER_DECAY: float = 0.88
DEFAULT_UNVERIFIED_DIM_DECAY: float = 0.85
MIN_DISCOUNT_FACTOR: float = 0.20


def _clean_layer_list(layers: Sequence[Any] | None) -> tuple[str, ...]:
    if not layers:
        return ()
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in layers:
        cleaned = str(raw).strip()
        if cleaned and cleaned not in seen_set:
            seen_set.add(cleaned)
            seen.append(cleaned)
    return tuple(seen)


@dataclass(frozen=True)
class ReceiptTrustBoundary:
    """Typed confirmation dimensions and implicit trust-layer declaration for a receipt."""

    receipt_id: str
    claim_ref: str
    transport_ok: bool = False
    schema_valid: bool = False
    semantic_effect_verified: bool = False
    persistence_durable: bool = False
    implicitly_trusted_layers: tuple[str, ...] = ()
    verified_layers: tuple[str, ...] = ()
    custom_dimensions: dict[str, bool] = field(default_factory=dict)
    checker_id: str = "unspecified_checker"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def dimensions(self) -> dict[str, bool]:
        base = {
            "transport_ok": bool(self.transport_ok),
            "schema_valid": bool(self.schema_valid),
            "semantic_effect_verified": bool(self.semantic_effect_verified),
            "persistence_durable": bool(self.persistence_durable),
        }
        for k, v in self.custom_dimensions.items():
            key_clean = str(k).strip()
            if key_clean and key_clean not in base:
                base[key_clean] = bool(v)
        return base

    @property
    def unverified_core_dimensions(self) -> tuple[str, ...]:
        core = {
            "transport_ok": self.transport_ok,
            "schema_valid": self.schema_valid,
            "semantic_effect_verified": self.semantic_effect_verified,
            "persistence_durable": self.persistence_durable,
        }
        return tuple(name for name in CORE_CONFIRM_DIMENSIONS if not core[name])

    @property
    def unverified_dimensions(self) -> tuple[str, ...]:
        dims = self.dimensions
        return tuple(name for name, ok in dims.items() if not ok)

    @property
    def unresolved_layers(self) -> tuple[str, ...]:
        verified = set(self.verified_layers)
        return tuple(layer for layer in self.implicitly_trusted_layers if layer not in verified)

    @property
    def is_fully_verified(self) -> bool:
        return len(self.unverified_dimensions) == 0 and len(self.unresolved_layers) == 0

    @property
    def terminal_boundary(self) -> str:
        unresolved = self.unresolved_layers
        if unresolved:
            return unresolved[-1]
        unverified = self.unverified_dimensions
        if unverified:
            return f"unverified_dimension:{unverified[0]}"
        return "verified_end_to_end"

    @property
    def terminates_at_annotation(self) -> str:
        if self.is_fully_verified:
            return "terminates at: verified_end_to_end"
        return f"terminates at: {self.terminal_boundary}"

    def confidence_discount_factor(
        self,
        *,
        layer_decay: float = DEFAULT_LAYER_DECAY,
        dim_decay: float = DEFAULT_UNVERIFIED_DIM_DECAY,
        min_factor: float = MIN_DISCOUNT_FACTOR,
    ) -> float:
        """Compute multiplicative confidence discount in ``[min_factor, 1.0]``."""
        eff_layer = max(0.1, min(1.0, float(layer_decay)))
        eff_dim = max(0.1, min(1.0, float(dim_decay)))
        n_unresolved = len(self.unresolved_layers)
        n_unverified = len(self.unverified_dimensions)
        raw = (eff_layer**n_unresolved) * (eff_dim**n_unverified)
        return round(max(float(min_factor), min(1.0, raw)), 6)

    def discounted_confidence(
        self,
        base_confidence: float,
        *,
        layer_decay: float = DEFAULT_LAYER_DECAY,
        dim_decay: float = DEFAULT_UNVERIFIED_DIM_DECAY,
    ) -> float:
        base = max(0.0, min(1.0, float(base_confidence)))
        return round(
            base * self.confidence_discount_factor(layer_decay=layer_decay, dim_decay=dim_decay),
            6,
        )

    def with_verified_layer(self, layer_name: str) -> ReceiptTrustBoundary:
        """Return a new ``ReceiptTrustBoundary`` marking ``layer_name`` as independently verified."""
        cleaned = str(layer_name).strip()
        new_verified = (
            _clean_layer_list((*self.verified_layers, cleaned)) if cleaned else self.verified_layers
        )
        return ReceiptTrustBoundary(
            receipt_id=self.receipt_id,
            claim_ref=self.claim_ref,
            transport_ok=self.transport_ok,
            schema_valid=self.schema_valid,
            semantic_effect_verified=self.semantic_effect_verified,
            persistence_durable=self.persistence_durable,
            implicitly_trusted_layers=self.implicitly_trusted_layers,
            verified_layers=new_verified,
            custom_dimensions=dict(self.custom_dimensions),
            checker_id=self.checker_id,
            created_at=self.created_at,
        )

    @classmethod
    def from_generic_receipt(
        cls,
        payload: Mapping[str, Any],
        *,
        claim_ref: str = "",
        default_trusted_layers: Sequence[str] = (
            "transport_ack_layer",
            "remote_effect_unverified",
        ),
    ) -> ReceiptTrustBoundary:
        """Decompose a generic ``{'status': 'confirmed'}`` or structured dict into typed dimensions."""
        rid = str(payload.get("receipt_id") or f"rcpt-{uuid4().hex[:10]}")
        c_ref = str(claim_ref or payload.get("claim_ref") or payload.get("target_id") or "claim")
        checker = str(payload.get("checker_id") or payload.get("verifier") or "generic_ack_adapter")

        dims_sub = payload.get("dimensions") or payload.get("confirm_dimensions")
        dim_map: Mapping[str, Any] = dims_sub if isinstance(dims_sub, Mapping) else {}

        has_explicit_dims = any(k in payload or k in dim_map for k in CORE_CONFIRM_DIMENSIONS)

        if has_explicit_dims:
            t_ok = bool(
                dim_map.get("transport_ok")
                if "transport_ok" in dim_map
                else payload.get("transport_ok", False)
            )
            s_ok = bool(
                dim_map.get("schema_valid")
                if "schema_valid" in dim_map
                else payload.get("schema_valid", False)
            )
            sem_ok = bool(
                dim_map.get("semantic_effect_verified")
                if "semantic_effect_verified" in dim_map
                else payload.get("semantic_effect_verified", False)
            )
            p_ok = bool(
                dim_map.get("persistence_durable")
                if "persistence_durable" in dim_map
                else payload.get("persistence_durable", False)
            )
        else:
            raw_status = str(payload.get("status") or "").strip().lower()
            generic_ok = raw_status in {"confirmed", "ok", "success", "ack", "200"} or bool(
                payload.get("confirmed") or payload.get("ok")
            )
            # Generic confirmation only proves transport_ok (and schema_valid if structured);
            # semantic_effect_verified and persistence_durable remain explicitly False!
            t_ok = generic_ok
            s_ok = generic_ok and bool(payload.get("schema_checked", True))
            sem_ok = False
            p_ok = False

        raw_trusted = payload.get("implicitly_trusted_layers")
        if raw_trusted is None and payload.get("trusted_boundary"):
            raw_trusted = [payload["trusted_boundary"]]
        if (
            raw_trusted is not None
            and isinstance(raw_trusted, Sequence)
            and not isinstance(raw_trusted, str)
        ):
            trusted = _clean_layer_list(raw_trusted)
        elif not has_explicit_dims:
            trusted = _clean_layer_list(default_trusted_layers)
        else:
            trusted = ()

        raw_verified = payload.get("verified_layers")
        verified = (
            _clean_layer_list(raw_verified)
            if isinstance(raw_verified, Sequence) and not isinstance(raw_verified, str)
            else ()
        )

        custom_raw = payload.get("custom_dimensions")
        custom: dict[str, bool] = {}
        if isinstance(custom_raw, Mapping):
            for ck, cv in custom_raw.items():
                if ck not in CORE_CONFIRM_DIMENSIONS:
                    custom[str(ck)] = bool(cv)
        if isinstance(dim_map, Mapping):
            for ck, cv in dim_map.items():
                if ck not in CORE_CONFIRM_DIMENSIONS:
                    custom[str(ck)] = bool(cv)

        return cls(
            receipt_id=rid,
            claim_ref=c_ref,
            transport_ok=t_ok,
            schema_valid=s_ok,
            semantic_effect_verified=sem_ok,
            persistence_durable=p_ok,
            implicitly_trusted_layers=trusted,
            verified_layers=verified,
            custom_dimensions=custom,
            checker_id=checker,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "claim_ref": self.claim_ref,
            "transport_ok": self.transport_ok,
            "schema_valid": self.schema_valid,
            "semantic_effect_verified": self.semantic_effect_verified,
            "persistence_durable": self.persistence_durable,
            "dimensions": self.dimensions,
            "unverified_core_dimensions": list(self.unverified_core_dimensions),
            "unverified_dimensions": list(self.unverified_dimensions),
            "implicitly_trusted_layers": list(self.implicitly_trusted_layers),
            "verified_layers": list(self.verified_layers),
            "unresolved_layers": list(self.unresolved_layers),
            "is_fully_verified": self.is_fully_verified,
            "terminal_boundary": self.terminal_boundary,
            "terminates_at": self.terminates_at_annotation,
            "confidence_discount_factor": self.confidence_discount_factor(),
            "checker_id": self.checker_id,
            "created_at": self.created_at.isoformat(),
        }


class ReceiptTrustBoundaryLedger:
    """Per-tenant registry of receipt trust boundaries and unresolved trust-chain queries."""

    def __init__(
        self,
        *,
        layer_decay: float = DEFAULT_LAYER_DECAY,
        dim_decay: float = DEFAULT_UNVERIFIED_DIM_DECAY,
    ) -> None:
        self.layer_decay = layer_decay
        self.dim_decay = dim_decay
        self._by_tenant: dict[str, dict[str, ReceiptTrustBoundary]] = {}
        self._by_claim: dict[tuple[str, str], list[str]] = {}

    def record(self, tenant_id: str, boundary: ReceiptTrustBoundary) -> ReceiptTrustBoundary:
        t_map = self._by_tenant.setdefault(tenant_id, {})
        t_map[boundary.receipt_id] = boundary
        c_list = self._by_claim.setdefault((tenant_id, boundary.claim_ref), [])
        if boundary.receipt_id not in c_list:
            c_list.append(boundary.receipt_id)
        return boundary

    def record_generic(
        self,
        tenant_id: str,
        payload: Mapping[str, Any],
        *,
        claim_ref: str = "",
    ) -> ReceiptTrustBoundary:
        boundary = ReceiptTrustBoundary.from_generic_receipt(payload, claim_ref=claim_ref)
        return self.record(tenant_id, boundary)

    def resolve_layer(
        self,
        tenant_id: str,
        receipt_id: str,
        layer_name: str,
    ) -> ReceiptTrustBoundary:
        t_map = self._by_tenant.get(tenant_id, {})
        existing = t_map.get(receipt_id)
        if existing is None:
            raise KeyError(f"Unknown receipt_id={receipt_id!r} for tenant_id={tenant_id!r}")
        updated = existing.with_verified_layer(layer_name)
        t_map[receipt_id] = updated
        return updated

    def unresolved_boundaries(self, tenant_id: str) -> tuple[ReceiptTrustBoundary, ...]:
        t_map = self._by_tenant.get(tenant_id, {})
        return tuple(b for b in t_map.values() if not b.is_fully_verified)


def extract_receipt_trust_boundary(item: Any) -> ReceiptTrustBoundary | None:
    """Extract a ``ReceiptTrustBoundary`` from a ``RetrievedMemory``, ``MemoryRecord``, or dict."""
    rec = getattr(item, "record", item)
    if isinstance(rec, ReceiptTrustBoundary):
        return rec
    if isinstance(rec, Mapping):
        cid = str(rec.get("id") or rec.get("memory_id") or "")
        raw_meta = rec.get("metadata")
        meta = raw_meta if isinstance(raw_meta, Mapping) else rec
    else:
        cid = str(getattr(rec, "id", None) or "")
        raw_meta = getattr(rec, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}

    rtb_payload = meta.get("receipt_trust_boundary")
    if isinstance(rtb_payload, ReceiptTrustBoundary):
        return rtb_payload
    if isinstance(rtb_payload, Mapping):
        return ReceiptTrustBoundary.from_generic_receipt(rtb_payload, claim_ref=cid)

    generic_rcpt = meta.get("verification_receipt")
    if isinstance(generic_rcpt, Mapping):
        return ReceiptTrustBoundary.from_generic_receipt(generic_rcpt, claim_ref=cid)
    return None


def summarize_receipt_trust_boundaries(items: Sequence[Any]) -> dict[str, Any]:
    """Produce ``/explain`` diagnostic summary of resolved and unresolved receipt trust chains."""
    total_tagged = 0
    fully_verified = 0
    unresolved_chains: list[dict[str, Any]] = []
    resolved_chains: list[dict[str, Any]] = []
    terminal_assumptions: list[str] = []
    seen_terminals: set[str] = set()

    for item in items:
        boundary = extract_receipt_trust_boundary(item)
        if boundary is None:
            continue
        total_tagged += 1
        rec = getattr(item, "record", item)
        if isinstance(rec, Mapping):
            mid = str(rec.get("id") or boundary.claim_ref)
            base_conf = float(rec.get("confidence", 0.8) or 0.8)
        else:
            mid = str(getattr(rec, "id", None) or boundary.claim_ref)
            base_conf = float(getattr(rec, "confidence", 0.8) or 0.8)

        entry = {
            "memory_id": mid,
            **boundary.to_dict(),
            "base_confidence": round(base_conf, 6),
            "discounted_confidence": boundary.discounted_confidence(base_conf),
        }
        if boundary.is_fully_verified:
            fully_verified += 1
            resolved_chains.append(entry)
        else:
            unresolved_chains.append(entry)
            term = boundary.terminates_at_annotation
            if term not in seen_terminals:
                seen_terminals.add(term)
                terminal_assumptions.append(term)

    return {
        "total_receipt_tagged": total_tagged,
        "fully_verified_count": fully_verified,
        "unresolved_chain_count": len(unresolved_chains),
        "unresolved_chains": unresolved_chains,
        "resolved_chains": resolved_chains,
        "terminal_assumptions": terminal_assumptions,
        "has_unverified_assumptions": len(unresolved_chains) > 0,
    }
