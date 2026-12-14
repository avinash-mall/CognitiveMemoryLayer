"""Write-time cryptographic witness tokens for multi-agent authorship attestation (v3.4+ frontier).

Read-back by ID or payload equality proves only *existence*, not *authorship*: under
concurrent multi-agent writes or post-write tampering, a single shared server HMAC
cannot distinguish which agent principal authored an episode.

`AgentWitnessSigner` and `WitnessTokenVerifier` bind every durable write to a
distinct per-principal cryptographic key commitment:
1. Supports true asymmetric `ed25519` per-agent keypairs (where the verifier holds
   ONLY the principal's 32-byte public verification key and zero signing secrets) as
   well as stdlib `hmac_sha256_subkey` per-principal isolated subkeys.
2. Co-locates `WriteWitnessToken` inside `MemoryRecord.metadata["write_witness"]`
   covering `content_hash || principal_id || key_id || write_epoch || parent_witness_digests`.
3. Classifies recall-time read-backs locally (zero CAS / zero DB I/O) into
   `evidence_class in {"authored", "exists", "unattested"}`, eliminating authorship
   false positives under concurrent-writer collisions and flagging orphaned summaries.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
    )

    _HAS_ED25519 = True
except ImportError:  # pragma: no cover
    _HAS_ED25519 = False

SCHEME_ED25519 = "ed25519"
SCHEME_HMAC_SUBKEY = "hmac_sha256_subkey"

EVIDENCE_AUTHORED = "authored"
EVIDENCE_EXISTS = "exists"
EVIDENCE_UNATTESTED = "unattested"

_RERANK_MULTIPLIERS: dict[str, float] = {
    EVIDENCE_AUTHORED: 1.0,
    EVIDENCE_EXISTS: 0.75,
    EVIDENCE_UNATTESTED: 0.55,
}


def compute_witness_content_hash(text: str) -> str:
    """Compute canonical SHA-256 hex digest over normalized memory text."""
    normalized = " ".join((text or "").strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _compute_key_commitment(
    *,
    scheme: str,
    principal_id: str,
    key_id: str,
    material_bytes: bytes,
) -> str:
    """Compute public non-invertible SHA-256 commitment identifying a principal's key."""
    mat_hash = hashlib.sha256(material_bytes).hexdigest()
    payload = f"v3.4-key-commit|{scheme}|{principal_id}|{key_id}|{mat_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _canonical_signing_message(
    *,
    tenant_id: str,
    principal_id: str,
    key_id: str,
    key_commitment: str,
    write_epoch: int,
    content_hash: str,
    parent_witness_digests: tuple[str, ...],
) -> bytes:
    parents = ",".join(parent_witness_digests)
    msg = (
        f"v3.4-witness|{tenant_id}|{principal_id}|{key_id}|"
        f"{key_commitment}|{write_epoch}|{content_hash}|{parents}"
    )
    return msg.encode("utf-8")


@dataclass(frozen=True)
class PrincipalKeyRegistration:
    """Verifier-side key registration for a distinct agent principal."""

    principal_id: str
    key_id: str
    scheme: str
    key_commitment: str
    public_key_hex: str = ""
    hmac_verifier_subkey_hex: str = ""


@dataclass(frozen=True)
class WriteWitnessToken:
    """Co-located cryptographic authorship token stored in record metadata."""

    principal_id: str
    key_id: str
    key_commitment: str
    scheme: str
    tenant_id: str
    write_epoch: int
    content_hash: str
    signature_hex: str
    parent_witness_digests: tuple[str, ...] = field(default_factory=tuple)
    is_derived_summary: bool = False
    witness_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "principal_id": self.principal_id,
            "key_id": self.key_id,
            "key_commitment": self.key_commitment,
            "scheme": self.scheme,
            "tenant_id": self.tenant_id,
            "write_epoch": self.write_epoch,
            "content_hash": self.content_hash,
            "signature_hex": self.signature_hex,
            "parent_witness_digests": list(self.parent_witness_digests),
            "is_derived_summary": self.is_derived_summary,
            "witness_digest": self.witness_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WriteWitnessToken:
        parents_raw = data.get("parent_witness_digests") or ()
        parents = (
            tuple(str(p) for p in parents_raw)
            if isinstance(parents_raw, Sequence) and not isinstance(parents_raw, str | bytes)
            else ()
        )
        return cls(
            principal_id=str(data.get("principal_id") or ""),
            key_id=str(data.get("key_id") or ""),
            key_commitment=str(data.get("key_commitment") or ""),
            scheme=str(data.get("scheme") or ""),
            tenant_id=str(data.get("tenant_id") or ""),
            write_epoch=int(data.get("write_epoch", 0)),
            content_hash=str(data.get("content_hash") or ""),
            signature_hex=str(data.get("signature_hex") or ""),
            parent_witness_digests=parents,
            is_derived_summary=bool(data.get("is_derived_summary", False)),
            witness_digest=str(data.get("witness_digest") or ""),
        )

    def attach_to_metadata(self, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = dict(metadata or {})
        out["write_witness"] = self.to_dict()
        return out


@dataclass(frozen=True)
class WitnessVerificationResult:
    """Recall-time attestation outcome distinguishing first-person authorship from existence."""

    evidence_class: str
    is_self_authored: bool
    signature_valid: bool
    tampered: bool
    attested_principal_id: str | None
    key_commitment: str | None
    rerank_weight_multiplier: float
    reason: str


def _compute_token_digest(
    *,
    principal_id: str,
    key_id: str,
    key_commitment: str,
    write_epoch: int,
    content_hash: str,
    signature_hex: str,
) -> str:
    raw = f"{principal_id}|{key_id}|{key_commitment}|{write_epoch}|{content_hash}|{signature_hex}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class AgentWitnessSigner:
    """Client/agent-held per-principal witness token signer."""

    def __init__(
        self,
        principal_id: str,
        *,
        key_id: str | None = None,
        scheme: str | None = None,
        private_seed_bytes: bytes | None = None,
    ) -> None:
        p_id = (principal_id or "").strip()
        if not p_id:
            raise ValueError("principal_id must be non-empty")

        chosen_scheme = (
            scheme
            if scheme is not None
            else (SCHEME_ED25519 if _HAS_ED25519 else SCHEME_HMAC_SUBKEY)
        )
        if chosen_scheme not in {SCHEME_ED25519, SCHEME_HMAC_SUBKEY}:
            raise ValueError(f"Unsupported witness signing scheme {chosen_scheme!r}")
        if chosen_scheme == SCHEME_ED25519 and not _HAS_ED25519:  # pragma: no cover
            raise RuntimeError("Ed25519 requested but cryptography package is unavailable")

        seed = private_seed_bytes if private_seed_bytes is not None else secrets.token_bytes(32)
        if len(seed) != 32:
            raise ValueError("private_seed_bytes must be exactly 32 bytes")

        self.principal_id = p_id
        self.scheme = chosen_scheme
        self.key_id = (key_id or f"wk-{p_id}-{hashlib.sha256(seed).hexdigest()[:8]}").strip()
        self._ed_priv: Any = None

        if chosen_scheme == SCHEME_ED25519:
            self._ed_priv = Ed25519PrivateKey.from_private_bytes(seed)
            pub_bytes = self._ed_priv.public_key().public_bytes(
                encoding=Encoding.Raw,
                format=PublicFormat.Raw,
            )
            self._pub_hex = pub_bytes.hex()
            self._hmac_key = b""
            self.key_commitment = _compute_key_commitment(
                scheme=chosen_scheme,
                principal_id=self.principal_id,
                key_id=self.key_id,
                material_bytes=pub_bytes,
            )
        else:
            self._ed_priv = None
            self._pub_hex = ""
            # Derive domain-separated principal subkey
            self._hmac_key = hmac.new(
                seed,
                f"principal-subkey|{self.principal_id}|{self.key_id}".encode(),
                hashlib.sha256,
            ).digest()
            self.key_commitment = _compute_key_commitment(
                scheme=chosen_scheme,
                principal_id=self.principal_id,
                key_id=self.key_id,
                material_bytes=self._hmac_key,
            )

    def export_registration(self) -> PrincipalKeyRegistration:
        """Export verifier registration (zero private signing material in Ed25519 mode)."""
        return PrincipalKeyRegistration(
            principal_id=self.principal_id,
            key_id=self.key_id,
            scheme=self.scheme,
            key_commitment=self.key_commitment,
            public_key_hex=self._pub_hex,
            hmac_verifier_subkey_hex=(
                self._hmac_key.hex() if self.scheme == SCHEME_HMAC_SUBKEY else ""
            ),
        )

    def export_private_seed_bytes(self) -> bytes:
        """Export 32-byte private key seed for agent-side persistence only."""
        if self.scheme == SCHEME_ED25519:
            return self._ed_priv.private_bytes(
                encoding=Encoding.Raw,
                format=PrivateFormat.Raw,
                encryption_algorithm=NoEncryption(),
            )
        return self._hmac_key

    def mint_witness_token(
        self,
        text: str,
        *,
        tenant_id: str = "",
        write_epoch: int = 1,
        parent_witness_digests: Sequence[str] = (),
        is_derived_summary: bool = False,
    ) -> WriteWitnessToken:
        """Mint an unforgeable per-principal witness token at write time."""
        if write_epoch < 0:
            raise ValueError("write_epoch must be >= 0")
        c_hash = compute_witness_content_hash(text)
        parents = tuple(sorted({str(p).strip() for p in parent_witness_digests if str(p).strip()}))
        norm_tenant = (tenant_id or "").strip()

        msg = _canonical_signing_message(
            tenant_id=norm_tenant,
            principal_id=self.principal_id,
            key_id=self.key_id,
            key_commitment=self.key_commitment,
            write_epoch=int(write_epoch),
            content_hash=c_hash,
            parent_witness_digests=parents,
        )
        if self.scheme == SCHEME_ED25519:
            sig_hex = self._ed_priv.sign(msg).hex()
        else:
            sig_hex = hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()

        w_digest = _compute_token_digest(
            principal_id=self.principal_id,
            key_id=self.key_id,
            key_commitment=self.key_commitment,
            write_epoch=int(write_epoch),
            content_hash=c_hash,
            signature_hex=sig_hex,
        )
        return WriteWitnessToken(
            principal_id=self.principal_id,
            key_id=self.key_id,
            key_commitment=self.key_commitment,
            scheme=self.scheme,
            tenant_id=norm_tenant,
            write_epoch=int(write_epoch),
            content_hash=c_hash,
            signature_hex=sig_hex,
            parent_witness_digests=parents,
            is_derived_summary=bool(is_derived_summary),
            witness_digest=w_digest,
        )

    def mint_summary_witness(
        self,
        summary_text: str,
        parent_tokens: Sequence[WriteWitnessToken],
        *,
        tenant_id: str = "",
        write_epoch: int = 1,
    ) -> WriteWitnessToken:
        """Mint a derived summary witness inheriting parent episode witness digests."""
        parent_digests = [t.witness_digest for t in parent_tokens if t.witness_digest]
        return self.mint_witness_token(
            summary_text,
            tenant_id=tenant_id,
            write_epoch=write_epoch,
            parent_witness_digests=parent_digests,
            is_derived_summary=True,
        )


class WitnessTokenVerifier:
    """Local zero-CAS recall verifier attesting principal authorship & summary witness chains."""

    def __init__(self) -> None:
        self._registrations: dict[tuple[str, str], PrincipalKeyRegistration] = {}

    def register_principal(self, registration: PrincipalKeyRegistration) -> None:
        """Register a principal's public key / subkey commitment."""
        p_id = (registration.principal_id or "").strip()
        k_id = (registration.key_id or "").strip()
        if not p_id or not k_id:
            raise ValueError("principal_id and key_id must be non-empty")
        if registration.scheme == SCHEME_ED25519:
            pub_bytes = bytes.fromhex(registration.public_key_hex)
            expected_commit = _compute_key_commitment(
                scheme=SCHEME_ED25519,
                principal_id=p_id,
                key_id=k_id,
                material_bytes=pub_bytes,
            )
        elif registration.scheme == SCHEME_HMAC_SUBKEY:
            sub_bytes = bytes.fromhex(registration.hmac_verifier_subkey_hex)
            expected_commit = _compute_key_commitment(
                scheme=SCHEME_HMAC_SUBKEY,
                principal_id=p_id,
                key_id=k_id,
                material_bytes=sub_bytes,
            )
        else:
            raise ValueError(f"Unsupported scheme {registration.scheme!r}")

        if not hmac.compare_digest(expected_commit, registration.key_commitment):
            raise ValueError("PrincipalKeyRegistration key_commitment mismatch")

        self._registrations[(p_id, k_id)] = registration

    def _verify_cryptographic_token(
        self,
        token: WriteWitnessToken,
        live_text: str,
        *,
        expected_tenant_id: str | None = None,
    ) -> tuple[bool, bool, str]:
        """Return `(signature_valid, tampered, failure_reason)`."""
        reg = self._registrations.get((token.principal_id, token.key_id))
        if reg is None:
            return (False, False, "unregistered_principal_key")
        if not hmac.compare_digest(reg.key_commitment, token.key_commitment):
            return (False, True, "key_commitment_mismatch")
        if expected_tenant_id is not None and token.tenant_id != expected_tenant_id.strip():
            return (False, True, "tenant_binding_mismatch")

        live_hash = compute_witness_content_hash(live_text)
        if not hmac.compare_digest(live_hash, token.content_hash):
            return (False, True, "content_hash_tampered")

        expected_digest = _compute_token_digest(
            principal_id=token.principal_id,
            key_id=token.key_id,
            key_commitment=token.key_commitment,
            write_epoch=token.write_epoch,
            content_hash=token.content_hash,
            signature_hex=token.signature_hex,
        )
        if token.witness_digest and not hmac.compare_digest(expected_digest, token.witness_digest):
            return (False, True, "witness_digest_mismatch")

        msg = _canonical_signing_message(
            tenant_id=token.tenant_id,
            principal_id=token.principal_id,
            key_id=token.key_id,
            key_commitment=token.key_commitment,
            write_epoch=token.write_epoch,
            content_hash=token.content_hash,
            parent_witness_digests=token.parent_witness_digests,
        )

        if reg.scheme == SCHEME_ED25519:
            try:
                pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(reg.public_key_hex))
                pub.verify(bytes.fromhex(token.signature_hex), msg)
                return (True, False, "")
            except (ValueError, InvalidSignature):
                return (False, True, "invalid_ed25519_signature")

        subkey = bytes.fromhex(reg.hmac_verifier_subkey_hex)
        expected_mac = hmac.new(subkey, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_mac, token.signature_hex):
            return (False, True, "invalid_hmac_subkey_signature")
        return (True, False, "")

    def verify_readback(
        self,
        record_or_text: Any,
        *,
        expected_principal_id: str | None = None,
        expected_tenant_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        known_valid_witness_digests: set[str] | frozenset[str] | None = None,
    ) -> WitnessVerificationResult:
        """Verify authorship of a recalled episode or summary in O(1) local time."""
        if isinstance(record_or_text, str):
            text = record_or_text
            meta = metadata or {}
            t_id = expected_tenant_id
        else:
            rec = getattr(record_or_text, "record", record_or_text)
            text = str(getattr(rec, "text", "") or "")
            raw_meta = getattr(rec, "metadata", None)
            meta = (
                metadata
                if metadata is not None
                else (raw_meta if isinstance(raw_meta, Mapping) else {})
            )
            t_id = (
                expected_tenant_id
                if expected_tenant_id is not None
                else str(getattr(rec, "tenant_id", "") or "")
            )

        raw_witness = meta.get("write_witness") if isinstance(meta, Mapping) else None
        if not isinstance(raw_witness, Mapping):
            return WitnessVerificationResult(
                evidence_class=EVIDENCE_UNATTESTED,
                is_self_authored=False,
                signature_valid=False,
                tampered=False,
                attested_principal_id=None,
                key_commitment=None,
                rerank_weight_multiplier=_RERANK_MULTIPLIERS[EVIDENCE_UNATTESTED],
                reason="missing_witness_token",
            )

        token = WriteWitnessToken.from_dict(raw_witness)
        sig_ok, tampered, fail_reason = self._verify_cryptographic_token(
            token,
            text,
            expected_tenant_id=t_id,
        )
        if not sig_ok:
            ev_cls = EVIDENCE_EXISTS if tampered else EVIDENCE_UNATTESTED
            return WitnessVerificationResult(
                evidence_class=ev_cls,
                is_self_authored=False,
                signature_valid=False,
                tampered=tampered,
                attested_principal_id=None,
                key_commitment=token.key_commitment or None,
                rerank_weight_multiplier=_RERANK_MULTIPLIERS[ev_cls],
                reason=fail_reason,
            )

        # Derived summaries must carry at least one resolvable parent witness digest
        if token.is_derived_summary:
            if not token.parent_witness_digests:
                return WitnessVerificationResult(
                    evidence_class=EVIDENCE_UNATTESTED,
                    is_self_authored=False,
                    signature_valid=True,
                    tampered=False,
                    attested_principal_id=token.principal_id,
                    key_commitment=token.key_commitment,
                    rerank_weight_multiplier=_RERANK_MULTIPLIERS[EVIDENCE_UNATTESTED],
                    reason="orphaned_summary_missing_parents",
                )
            if known_valid_witness_digests is not None and not all(
                p in known_valid_witness_digests for p in token.parent_witness_digests
            ):
                return WitnessVerificationResult(
                    evidence_class=EVIDENCE_UNATTESTED,
                    is_self_authored=False,
                    signature_valid=True,
                    tampered=False,
                    attested_principal_id=token.principal_id,
                    key_commitment=token.key_commitment,
                    rerank_weight_multiplier=_RERANK_MULTIPLIERS[EVIDENCE_UNATTESTED],
                    reason="orphaned_parent_witness_chain",
                )

        if (
            expected_principal_id is not None
            and token.principal_id != expected_principal_id.strip()
        ):
            # Cryptographically authentic write, but authored by a DIFFERENT principal!
            return WitnessVerificationResult(
                evidence_class=EVIDENCE_EXISTS,
                is_self_authored=False,
                signature_valid=True,
                tampered=False,
                attested_principal_id=token.principal_id,
                key_commitment=token.key_commitment,
                rerank_weight_multiplier=_RERANK_MULTIPLIERS[EVIDENCE_EXISTS],
                reason="different_principal_author",
            )

        return WitnessVerificationResult(
            evidence_class=EVIDENCE_AUTHORED,
            is_self_authored=True,
            signature_valid=True,
            tampered=False,
            attested_principal_id=token.principal_id,
            key_commitment=token.key_commitment,
            rerank_weight_multiplier=_RERANK_MULTIPLIERS[EVIDENCE_AUTHORED],
            reason="verified_principal_authorship",
        )
