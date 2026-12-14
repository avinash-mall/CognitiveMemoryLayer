"""Identity-Drift Telemetry: detect cross-fingerprint canonicalization divergence at encoding time.

Stamps `(embedding_model, extractor_version, canonicalizer_version)` context
fingerprints onto canonical claim/fact keys and classifies repeat encodings into:
- `within_fingerprint_variance`: routine re-observation within an unchanged context.
- `identity_drift`: identical normalized claim canonicalizing to divergent keys across
  fingerprint shifts (`canonical_key_divergence`), distinct claims colliding onto the
  same key across contexts (`cross_fingerprint_key_collision`), or cross-context trace
  shifts (`context_fingerprint_shift`), emitting an `IdentityDriftAlert` and optional
  context-forked key (`<canonical_key>@ctx:<fp>`).
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def normalize_claim_surface(claim_text: str) -> str:
    """Linear O(N) lowercase alphanumeric token normalizer."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in (claim_text or "").lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                tokens.append("".join(buf))
                buf.clear()
    if buf:
        tokens.append("".join(buf))
    return " ".join(tokens)


def compute_claim_digest(claim_text: str) -> str:
    """Deterministic 16-hex-char SHA-256 digest of a normalized claim surface."""
    norm = normalize_claim_surface(claim_text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CanonicalContextFingerprint:
    """Encoding context tuple governing claim extraction, embedding, and key canonicalization."""

    embedding_model: str
    extractor_version: str
    canonicalizer_version: str
    backend_id: str = "default"

    @property
    def fingerprint_hash(self) -> str:
        payload = "|".join(
            [
                self.embedding_model.strip().lower(),
                self.extractor_version.strip().lower(),
                self.canonicalizer_version.strip().lower(),
                self.backend_id.strip().lower(),
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, str]:
        return {
            "embedding_model": self.embedding_model,
            "extractor_version": self.extractor_version,
            "canonicalizer_version": self.canonicalizer_version,
            "backend_id": self.backend_id,
            "fingerprint_hash": self.fingerprint_hash,
        }

    def to_context_tags(self) -> list[str]:
        return [
            f"ctx_fp:{self.fingerprint_hash}",
            f"emb_model:{self.embedding_model.strip().lower()}",
            f"extractor_ver:{self.extractor_version.strip().lower()}",
            f"canon_ver:{self.canonicalizer_version.strip().lower()}",
        ]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CanonicalContextFingerprint:
        return cls(
            embedding_model=str(data.get("embedding_model") or "unknown").strip(),
            extractor_version=str(data.get("extractor_version") or "v1").strip(),
            canonicalizer_version=str(data.get("canonicalizer_version") or "v1").strip(),
            backend_id=str(data.get("backend_id") or "default").strip(),
        )


@dataclass(frozen=True)
class IdentityDriftAlert:
    """Alert raised when claim canonicalization drifts across encoding context fingerprints."""

    alert_id: str
    tenant_id: str
    drift_kind: str  # "canonical_key_divergence" | "cross_fingerprint_key_collision" | "context_fingerprint_shift"
    normalized_claim: str
    claim_digest: str
    previous_canonical_key: str
    new_canonical_key: str
    previous_fingerprint: CanonicalContextFingerprint
    new_fingerprint: CanonicalContextFingerprint
    forked_variant_key: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "tenant_id": self.tenant_id,
            "drift_kind": self.drift_kind,
            "normalized_claim": self.normalized_claim,
            "claim_digest": self.claim_digest,
            "previous_canonical_key": self.previous_canonical_key,
            "new_canonical_key": self.new_canonical_key,
            "previous_fingerprint": self.previous_fingerprint.to_dict(),
            "new_fingerprint": self.new_fingerprint.to_dict(),
            "forked_variant_key": self.forked_variant_key,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class CanonicalizationOutcome:
    """Decision returned when stamping and validating a canonical claim key."""

    classification: str  # "initial_registration" | "within_fingerprint_variance" | "identity_drift"
    canonical_key: str
    effective_scoped_key: str
    fingerprint_hash: str
    alert: IdentityDriftAlert | None
    stamped_metadata: dict[str, Any]


@dataclass
class _StoredClaimIdentity:
    normalized_claim: str
    claim_digest: str
    canonical_key: str
    fingerprint: CanonicalContextFingerprint


class IdentityDriftTracker:
    """Tracks claim-to-key canonicalizations across `(embedding_model, extractor_version, canonicalizer_version)`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # (tenant_id, claim_digest) -> _StoredClaimIdentity
        self._by_claim: dict[tuple[str, str], _StoredClaimIdentity] = {}
        # (tenant_id, canonical_key) -> _StoredClaimIdentity
        self._by_key: dict[tuple[str, str], _StoredClaimIdentity] = {}
        self._alerts: list[IdentityDriftAlert] = []

    @staticmethod
    def stamp_fact_metadata(
        meta: Mapping[str, Any] | None,
        fingerprint: CanonicalContextFingerprint,
        *,
        canonical_key: str = "",
        effective_scoped_key: str = "",
    ) -> dict[str, Any]:
        """Return metadata copy stamped with `identity_context_fingerprint`."""
        out = dict(meta) if isinstance(meta, Mapping) else {}
        out["identity_context_fingerprint"] = fingerprint.to_dict()
        if canonical_key:
            out["canonical_key"] = canonical_key
        if effective_scoped_key:
            out["effective_scoped_key"] = effective_scoped_key
        return out

    def observe_canonicalization(
        self,
        tenant_id: str,
        *,
        claim_text: str,
        canonical_key: str,
        fingerprint: CanonicalContextFingerprint,
        base_metadata: Mapping[str, Any] | None = None,
        fork_on_drift: bool = True,
    ) -> CanonicalizationOutcome:
        """Observe `(claim_text, canonical_key, fingerprint)` and emit `IdentityDriftAlert` on drift."""
        t_id = str(tenant_id or "global").strip() or "global"
        c_key = str(canonical_key or "").strip()
        norm_claim = normalize_claim_surface(claim_text)
        c_digest = compute_claim_digest(claim_text)
        fp_hash = fingerprint.fingerprint_hash

        with self._lock:
            prev_by_claim = self._by_claim.get((t_id, c_digest))
            prev_by_key = self._by_key.get((t_id, c_key))

            if prev_by_claim is None and prev_by_key is None:
                entry = _StoredClaimIdentity(
                    normalized_claim=norm_claim,
                    claim_digest=c_digest,
                    canonical_key=c_key,
                    fingerprint=fingerprint,
                )
                self._by_claim[(t_id, c_digest)] = entry
                if c_key:
                    self._by_key[(t_id, c_key)] = entry
                stamped = self.stamp_fact_metadata(
                    base_metadata,
                    fingerprint,
                    canonical_key=c_key,
                    effective_scoped_key=c_key,
                )
                return CanonicalizationOutcome(
                    classification="initial_registration",
                    canonical_key=c_key,
                    effective_scoped_key=c_key,
                    fingerprint_hash=fp_hash,
                    alert=None,
                    stamped_metadata=stamped,
                )

            # Same normalized claim seen previously
            if prev_by_claim is not None:
                same_fp = prev_by_claim.fingerprint.fingerprint_hash == fp_hash
                same_key = prev_by_claim.canonical_key == c_key

                if same_fp and same_key:
                    stamped = self.stamp_fact_metadata(
                        base_metadata,
                        fingerprint,
                        canonical_key=c_key,
                        effective_scoped_key=c_key,
                    )
                    return CanonicalizationOutcome(
                        classification="within_fingerprint_variance",
                        canonical_key=c_key,
                        effective_scoped_key=c_key,
                        fingerprint_hash=fp_hash,
                        alert=None,
                        stamped_metadata=stamped,
                    )

                drift_kind = (
                    "canonical_key_divergence" if not same_key else "context_fingerprint_shift"
                )
                forked_key = f"{c_key}@ctx:{fp_hash[:8]}" if fork_on_drift else c_key
                alert = IdentityDriftAlert(
                    alert_id=f"idrift-{uuid4().hex[:10]}",
                    tenant_id=t_id,
                    drift_kind=drift_kind,
                    normalized_claim=norm_claim,
                    claim_digest=c_digest,
                    previous_canonical_key=prev_by_claim.canonical_key,
                    new_canonical_key=c_key,
                    previous_fingerprint=prev_by_claim.fingerprint,
                    new_fingerprint=fingerprint,
                    forked_variant_key=forked_key,
                )
                self._alerts.append(alert)
                stamped = self.stamp_fact_metadata(
                    base_metadata,
                    fingerprint,
                    canonical_key=c_key,
                    effective_scoped_key=forked_key,
                )
                stamped["identity_drift_alert"] = alert.to_dict()
                return CanonicalizationOutcome(
                    classification="identity_drift",
                    canonical_key=c_key,
                    effective_scoped_key=forked_key,
                    fingerprint_hash=fp_hash,
                    alert=alert,
                    stamped_metadata=stamped,
                )

            # Different claim colliding onto an existing canonical_key
            assert prev_by_key is not None
            same_fp = prev_by_key.fingerprint.fingerprint_hash == fp_hash
            if same_fp:
                # Same context updating value under same key (normal belief update, not context drift)
                updated = _StoredClaimIdentity(
                    normalized_claim=norm_claim,
                    claim_digest=c_digest,
                    canonical_key=c_key,
                    fingerprint=fingerprint,
                )
                self._by_claim[(t_id, c_digest)] = updated
                self._by_key[(t_id, c_key)] = updated
                stamped = self.stamp_fact_metadata(
                    base_metadata,
                    fingerprint,
                    canonical_key=c_key,
                    effective_scoped_key=c_key,
                )
                return CanonicalizationOutcome(
                    classification="within_fingerprint_variance",
                    canonical_key=c_key,
                    effective_scoped_key=c_key,
                    fingerprint_hash=fp_hash,
                    alert=None,
                    stamped_metadata=stamped,
                )

            forked_key = f"{c_key}@ctx:{fp_hash[:8]}" if fork_on_drift else c_key
            alert = IdentityDriftAlert(
                alert_id=f"idrift-{uuid4().hex[:10]}",
                tenant_id=t_id,
                drift_kind="cross_fingerprint_key_collision",
                normalized_claim=norm_claim,
                claim_digest=c_digest,
                previous_canonical_key=prev_by_key.canonical_key,
                new_canonical_key=c_key,
                previous_fingerprint=prev_by_key.fingerprint,
                new_fingerprint=fingerprint,
                forked_variant_key=forked_key,
            )
            self._alerts.append(alert)
            stamped = self.stamp_fact_metadata(
                base_metadata,
                fingerprint,
                canonical_key=c_key,
                effective_scoped_key=forked_key,
            )
            stamped["identity_drift_alert"] = alert.to_dict()
            return CanonicalizationOutcome(
                classification="identity_drift",
                canonical_key=c_key,
                effective_scoped_key=forked_key,
                fingerprint_hash=fp_hash,
                alert=alert,
                stamped_metadata=stamped,
            )

    def alerts(self, *, tenant_id: str | None = None) -> list[IdentityDriftAlert]:
        with self._lock:
            if tenant_id is None:
                return list(self._alerts)
            return [a for a in self._alerts if a.tenant_id == tenant_id]
