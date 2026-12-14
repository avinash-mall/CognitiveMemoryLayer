"""Provenance-Bound Agreement Memories & Confirmation Gate.

Binds multi-principal agreements and commitments to
``(authoritative_record_id, pinned_schema_hash, bilateral_signatures)`` and explicitly
names term, party, schema, or signature mismatches at confirmation and recall time:
1. Canonical Schema & Terms Hashing: pins agreement schemas and terms via
   deterministic SHA-256 digests.
2. Bilateral Principal Signatures: verifies per-principal HMAC-SHA256 signatures
   over ``(authoritative_record_id, pinned_schema_hash, terms_digest)`` so every
   named party attests to the same pinned agreement.
3. Confirmation & Recall Arbitration Gate: ``AgreementConfirmationGate`` enters
   ``DISAGREEMENT`` on any mismatch, blocks silent reconciliation regardless of
   memory confidence, emits explicit named-mismatch notifications, and logs
   auditable ``AgreementResolutionEvent`` records on override or record confirmation.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

AGREEMENT_STATE_CONFIRMED = "CONFIRMED"
AGREEMENT_STATE_DISAGREEMENT = "DISAGREEMENT"
AGREEMENT_STATE_OVERRIDDEN = "OVERRIDDEN_BY_PRINCIPAL"

MISMATCH_TERM = "term_mismatch"
MISMATCH_PARTY = "party_mismatch"
MISMATCH_SCHEMA = "schema_mismatch"
MISMATCH_RECORD_ID = "record_id_mismatch"
MISMATCH_SIGNATURE = "signature_mismatch"


def compute_agreement_schema_hash(schema_spec: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over an agreement schema specification."""
    canonical = json.dumps(schema_spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_terms_digest(terms: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over normalized agreement terms."""
    canonical = json.dumps(terms, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sign_agreement_commitment(
    *,
    principal_id: str,
    secret_key: bytes,
    authoritative_record_id: str,
    pinned_schema_hash: str,
    terms: Mapping[str, Any],
    role: str = "party",
    signed_at: datetime | None = None,
) -> BilateralSignature:
    """Produce a bilateral HMAC-SHA256 commitment signature for a principal."""
    terms_digest = compute_terms_digest(terms)
    payload = f"{principal_id}|{authoritative_record_id}|{pinned_schema_hash}|{terms_digest}"
    sig_hex = hmac.new(secret_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return BilateralSignature(
        principal_id=principal_id,
        role=role,
        signature_hex=sig_hex,
        pinned_schema_hash=pinned_schema_hash,
        signed_at=signed_at or datetime.now(UTC),
    )


@dataclass(frozen=True)
class BilateralSignature:
    """Cryptographic principal sign-off bound to a pinned agreement schema hash."""

    principal_id: str
    role: str
    signature_hex: str
    pinned_schema_hash: str
    signed_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class AuthoritativeAgreementRecord:
    """Authoritative source-of-truth agreement artifact."""

    authoritative_record_id: str
    pinned_schema_hash: str
    parties: tuple[str, ...]
    terms: dict[str, Any]
    canonical_claim_span: str = ""
    revision_hash: str = ""
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class ProvenanceBoundAgreement:
    """Hippocampal agreement memory bound to record ID, schema hash, and signatures."""

    agreement_id: str
    authoritative_record_id: str
    pinned_schema_hash: str
    parties: tuple[str, ...]
    terms: dict[str, Any]
    claim_span: str
    bilateral_signatures: tuple[BilateralSignature, ...] = ()
    encoded_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    confidence_magnitude: float = 0.8


@dataclass(frozen=True)
class AgreementMismatch:
    """Single explicitly named mismatch between remembered agreement and record."""

    mismatch_type: str
    field_name: str
    authoritative_value: Any
    remembered_value: Any
    description: str


@dataclass(frozen=True)
class AgreementResolutionEvent:
    """Audit event capturing divergence resolution without silent reconciliation."""

    agreement_id: str
    authoritative_record_id: str
    resolution: str
    resolved_by: str
    remembered_claim: str
    authoritative_claim: str
    mismatches: tuple[AgreementMismatch, ...]
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class AgreementConfirmationVerdict:
    """Result of confirmation-time or recall-time agreement verification."""

    state: str
    confirmed: bool
    blocked_for_outbound: bool
    default_authority: str
    mismatches: tuple[AgreementMismatch, ...]
    named_notifications: tuple[str, ...]
    resolution_event: AgreementResolutionEvent | None = None


class AgreementConfirmationGate:
    """Detects and surfaces term, party, schema, and signature mismatches."""

    def __init__(self) -> None:
        self._audit_log: list[AgreementResolutionEvent] = []

    @property
    def audit_log(self) -> tuple[AgreementResolutionEvent, ...]:
        return tuple(self._audit_log)

    @staticmethod
    def _verify_bilateral_signatures(
        *,
        remembered: ProvenanceBoundAgreement,
        authoritative: AuthoritativeAgreementRecord,
        principal_keys: Mapping[str, bytes] | None,
    ) -> list[AgreementMismatch]:
        mismatches: list[AgreementMismatch] = []
        sig_by_principal = {s.principal_id: s for s in remembered.bilateral_signatures}
        required_parties = set(authoritative.parties)
        terms_digest = compute_terms_digest(authoritative.terms)

        for party in sorted(required_parties):
            sig = sig_by_principal.get(party)
            if sig is None:
                mismatches.append(
                    AgreementMismatch(
                        mismatch_type=MISMATCH_SIGNATURE,
                        field_name=f"signature:{party}",
                        authoritative_value="required_bilateral_signature",
                        remembered_value=None,
                        description=(f"Missing bilateral signature for principal '{party}'."),
                    )
                )
                continue
            if sig.pinned_schema_hash != authoritative.pinned_schema_hash:
                mismatches.append(
                    AgreementMismatch(
                        mismatch_type=MISMATCH_SIGNATURE,
                        field_name=f"signature_schema:{party}",
                        authoritative_value=authoritative.pinned_schema_hash,
                        remembered_value=sig.pinned_schema_hash,
                        description=(
                            f"Signature for '{party}' bound to schema "
                            f"{sig.pinned_schema_hash!r}, expected "
                            f"{authoritative.pinned_schema_hash!r}."
                        ),
                    )
                )
                continue
            if principal_keys is not None and party in principal_keys:
                expected_payload = (
                    f"{party}|{authoritative.authoritative_record_id}|"
                    f"{authoritative.pinned_schema_hash}|{terms_digest}"
                )
                expected_hex = hmac.new(
                    principal_keys[party],
                    expected_payload.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                if not hmac.compare_digest(sig.signature_hex, expected_hex):
                    mismatches.append(
                        AgreementMismatch(
                            mismatch_type=MISMATCH_SIGNATURE,
                            field_name=f"signature_hmac:{party}",
                            authoritative_value="valid_hmac",
                            remembered_value="invalid_hmac",
                            description=(f"Bilateral signature verification failed for '{party}'."),
                        )
                    )
        return mismatches

    def evaluate(
        self,
        remembered: ProvenanceBoundAgreement,
        authoritative: AuthoritativeAgreementRecord,
        *,
        principal_keys: Mapping[str, bytes] | None = None,
        principal_override: str | None = None,
        override_reason: str | None = None,
    ) -> AgreementConfirmationVerdict:
        """Compare remembered agreement against authoritative record at confirmation/recall."""
        mismatches: list[AgreementMismatch] = []

        if remembered.authoritative_record_id != authoritative.authoritative_record_id:
            mismatches.append(
                AgreementMismatch(
                    mismatch_type=MISMATCH_RECORD_ID,
                    field_name="authoritative_record_id",
                    authoritative_value=authoritative.authoritative_record_id,
                    remembered_value=remembered.authoritative_record_id,
                    description=(
                        f"Record ID mismatch: authoritative record is "
                        f"{authoritative.authoritative_record_id!r}, memory bound to "
                        f"{remembered.authoritative_record_id!r}."
                    ),
                )
            )

        if remembered.pinned_schema_hash != authoritative.pinned_schema_hash:
            mismatches.append(
                AgreementMismatch(
                    mismatch_type=MISMATCH_SCHEMA,
                    field_name="pinned_schema_hash",
                    authoritative_value=authoritative.pinned_schema_hash,
                    remembered_value=remembered.pinned_schema_hash,
                    description=(
                        f"Schema hash mismatch: record pins {authoritative.pinned_schema_hash!r}; "
                        f"memory pins {remembered.pinned_schema_hash!r}."
                    ),
                )
            )

        auth_parties = set(authoritative.parties)
        mem_parties = set(remembered.parties)
        if auth_parties != mem_parties:
            missing = sorted(auth_parties - mem_parties)
            extra = sorted(mem_parties - auth_parties)
            mismatches.append(
                AgreementMismatch(
                    mismatch_type=MISMATCH_PARTY,
                    field_name="parties",
                    authoritative_value=sorted(auth_parties),
                    remembered_value=sorted(mem_parties),
                    description=(f"Party mismatch: missing={missing}, unexpected={extra}."),
                )
            )

        all_term_keys = sorted(set(authoritative.terms.keys()) | set(remembered.terms.keys()))
        for key in all_term_keys:
            auth_val = authoritative.terms.get(key)
            mem_val = remembered.terms.get(key)
            if auth_val != mem_val:
                mismatches.append(
                    AgreementMismatch(
                        mismatch_type=MISMATCH_TERM,
                        field_name=key,
                        authoritative_value=auth_val,
                        remembered_value=mem_val,
                        description=(
                            f"Term '{key}' mismatch: authoritative record says {auth_val!r}; "
                            f"remembered agreement says {mem_val!r} — confirm or override."
                        ),
                    )
                )

        mismatches.extend(
            self._verify_bilateral_signatures(
                remembered=remembered,
                authoritative=authoritative,
                principal_keys=principal_keys,
            )
        )

        if not mismatches:
            return AgreementConfirmationVerdict(
                state=AGREEMENT_STATE_CONFIRMED,
                confirmed=True,
                blocked_for_outbound=False,
                default_authority="matched_record_and_memory",
                mismatches=(),
                named_notifications=(),
                resolution_event=None,
            )

        notifications = tuple(m.description for m in mismatches)
        if principal_override:
            event = AgreementResolutionEvent(
                agreement_id=remembered.agreement_id,
                authoritative_record_id=authoritative.authoritative_record_id,
                resolution=override_reason or "principal_override",
                resolved_by=principal_override,
                remembered_claim=remembered.claim_span,
                authoritative_claim=authoritative.canonical_claim_span,
                mismatches=tuple(mismatches),
            )
            self._audit_log.append(event)
            return AgreementConfirmationVerdict(
                state=AGREEMENT_STATE_OVERRIDDEN,
                confirmed=True,
                blocked_for_outbound=False,
                default_authority="authoritative_record",
                mismatches=tuple(mismatches),
                named_notifications=notifications,
                resolution_event=event,
            )

        # Confidence magnitude never overrides authoritative record on disagreement.
        event = AgreementResolutionEvent(
            agreement_id=remembered.agreement_id,
            authoritative_record_id=authoritative.authoritative_record_id,
            resolution="deferred_to_authoritative_record_awaiting_confirmation",
            resolved_by="confirmation_gate",
            remembered_claim=remembered.claim_span,
            authoritative_claim=authoritative.canonical_claim_span,
            mismatches=tuple(mismatches),
        )
        self._audit_log.append(event)
        return AgreementConfirmationVerdict(
            state=AGREEMENT_STATE_DISAGREEMENT,
            confirmed=False,
            blocked_for_outbound=True,
            default_authority="authoritative_record",
            mismatches=tuple(mismatches),
            named_notifications=notifications,
            resolution_event=event,
        )


__all__ = [
    "AGREEMENT_STATE_CONFIRMED",
    "AGREEMENT_STATE_DISAGREEMENT",
    "AGREEMENT_STATE_OVERRIDDEN",
    "MISMATCH_PARTY",
    "MISMATCH_RECORD_ID",
    "MISMATCH_SCHEMA",
    "MISMATCH_SIGNATURE",
    "MISMATCH_TERM",
    "AgreementConfirmationGate",
    "AgreementConfirmationVerdict",
    "AgreementMismatch",
    "AgreementResolutionEvent",
    "AuthoritativeAgreementRecord",
    "BilateralSignature",
    "ProvenanceBoundAgreement",
    "compute_agreement_schema_hash",
    "compute_terms_digest",
    "sign_agreement_commitment",
]
