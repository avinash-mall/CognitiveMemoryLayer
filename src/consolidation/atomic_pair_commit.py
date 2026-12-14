"""Atomic Pair Commit: binds derived counters and rolling SHA-256 digests into one envelope.

Eliminates post-crash / torn-write field arbitration ('which field wins when item_count
and rolling digest disagree?') during windowed micro-sleep consolidation:
1. `AtomicDigestPair` seals `(item_count, rolling_sha256_digest, source_ids_checksum,
   context_seal_digest)` under a single `envelope_checksum`.
2. `validate_atomic_digest_pair` and `AtomicPairCommitGate` verify all paired fields
   before commit or read consumption; any counter-vs-digest mismatch fails closed and
   quarantines the batch as `digest_counter_mismatch` (`silent_arbitrations == 0`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_source_ids_checksum(source_ids: Sequence[str]) -> str:
    """Deterministic SHA-256 over ordered source record IDs."""
    canonical = json.dumps([str(sid) for sid in source_ids], separators=(",", ":"))
    return _sha256_hex(canonical)


def compute_rolling_sha256_digest(
    source_ids: Sequence[str],
    content_items: Sequence[str],
    *,
    already_hashed: bool = False,
) -> str:
    """Compute chained rolling SHA-256 digest over `(source_id, content_hash)` pairs."""
    rolling = "GENESIS"
    for sid, item in zip(source_ids, content_items, strict=False):
        c_hash = str(item) if already_hashed else _sha256_hex((item or "").strip())
        rolling = _sha256_hex(f"{rolling}|{sid}|{c_hash}")
    return rolling


def compute_context_seal_digest(
    *,
    prompt_version: str = "v3.1",
    model_id: str = "default",
    tool_schema_version: str = "v1",
    sampling_params: Mapping[str, Any] | None = None,
    source_ids_checksum: str = "",
) -> str:
    """Seal write-time prompt, model, tool schema, sampling params, and doc-set checksum."""
    canonical = json.dumps(
        {
            "prompt_version": str(prompt_version or "v3.1"),
            "model_id": str(model_id or "default"),
            "tool_schema_version": str(tool_schema_version or "v1"),
            "sampling_params": dict(sampling_params or {}),
            "source_ids_checksum": str(source_ids_checksum or ""),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return _sha256_hex(canonical)


def _compute_envelope_checksum(
    *,
    item_count: int,
    rolling_sha256_digest: str,
    source_ids_checksum: str,
    context_seal_digest: str,
) -> str:
    canonical = json.dumps(
        {
            "item_count": int(item_count),
            "rolling_sha256_digest": str(rolling_sha256_digest),
            "source_ids_checksum": str(source_ids_checksum),
            "context_seal_digest": str(context_seal_digest),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_hex(canonical)


@dataclass(frozen=True)
class AtomicDigestPair:
    """Indivisible checksummed envelope binding derived item count and rolling digests."""

    item_count: int
    rolling_sha256_digest: str
    source_ids_checksum: str
    context_seal_digest: str
    envelope_checksum: str

    @classmethod
    def from_window(
        cls,
        source_ids: Sequence[str],
        content_texts_or_hashes: Sequence[str],
        *,
        already_hashed: bool = False,
        prompt_version: str = "v3.1",
        model_id: str = "default",
        tool_schema_version: str = "v1",
        sampling_params: Mapping[str, Any] | None = None,
    ) -> AtomicDigestPair:
        if len(source_ids) != len(content_texts_or_hashes):
            raise ValueError(
                f"source_ids length ({len(source_ids)}) != content length "
                f"({len(content_texts_or_hashes)})"
            )
        str_ids = [str(sid) for sid in source_ids]
        count = len(str_ids)
        ids_checksum = compute_source_ids_checksum(str_ids)
        rolling = compute_rolling_sha256_digest(
            str_ids,
            content_texts_or_hashes,
            already_hashed=already_hashed,
        )
        ctx_seal = compute_context_seal_digest(
            prompt_version=prompt_version,
            model_id=model_id,
            tool_schema_version=tool_schema_version,
            sampling_params=sampling_params,
            source_ids_checksum=ids_checksum,
        )
        env_checksum = _compute_envelope_checksum(
            item_count=count,
            rolling_sha256_digest=rolling,
            source_ids_checksum=ids_checksum,
            context_seal_digest=ctx_seal,
        )
        return cls(
            item_count=count,
            rolling_sha256_digest=rolling,
            source_ids_checksum=ids_checksum,
            context_seal_digest=ctx_seal,
            envelope_checksum=env_checksum,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AtomicDigestPair:
        return cls(
            item_count=int(data.get("item_count", -1)),
            rolling_sha256_digest=str(data.get("rolling_sha256_digest") or ""),
            source_ids_checksum=str(data.get("source_ids_checksum") or ""),
            context_seal_digest=str(data.get("context_seal_digest") or ""),
            envelope_checksum=str(data.get("envelope_checksum") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": self.item_count,
            "rolling_sha256_digest": self.rolling_sha256_digest,
            "source_ids_checksum": self.source_ids_checksum,
            "context_seal_digest": self.context_seal_digest,
            "envelope_checksum": self.envelope_checksum,
        }


@dataclass(frozen=True)
class AtomicPairValidationResult:
    """Fail-closed validation result for an `AtomicDigestPair`."""

    valid: bool
    status: str
    quarantined: bool
    mismatched_fields: tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "status": self.status,
            "quarantined": self.quarantined,
            "mismatched_fields": list(self.mismatched_fields),
            "reason": self.reason,
        }


def validate_atomic_digest_pair(
    pair: AtomicDigestPair | Mapping[str, Any],
    *,
    expected_source_ids: Sequence[str] | None = None,
    expected_content_texts_or_hashes: Sequence[str] | None = None,
    already_hashed: bool = False,
    expected_context_seal_digest: str | None = None,
) -> AtomicPairValidationResult:
    """Validate internal envelope checksum and optional source/context parity fail-closed."""
    env = pair if isinstance(pair, AtomicDigestPair) else AtomicDigestPair.from_dict(pair)
    mismatches: list[str] = []

    expected_env_sum = _compute_envelope_checksum(
        item_count=env.item_count,
        rolling_sha256_digest=env.rolling_sha256_digest,
        source_ids_checksum=env.source_ids_checksum,
        context_seal_digest=env.context_seal_digest,
    )
    if not hmac.compare_digest(env.envelope_checksum, expected_env_sum):
        mismatches.append("envelope_checksum")

    if expected_source_ids is not None:
        str_ids = [str(sid) for sid in expected_source_ids]
        if len(str_ids) != env.item_count:
            mismatches.append("item_count")
        recomputed_ids_sum = compute_source_ids_checksum(str_ids)
        if not hmac.compare_digest(env.source_ids_checksum, recomputed_ids_sum):
            mismatches.append("source_ids_checksum")

        if expected_content_texts_or_hashes is not None:
            if (
                len(expected_content_texts_or_hashes) != env.item_count
                and "item_count" not in mismatches
            ):
                mismatches.append("item_count")
            recomputed_rolling = compute_rolling_sha256_digest(
                str_ids,
                expected_content_texts_or_hashes,
                already_hashed=already_hashed,
            )
            if not hmac.compare_digest(env.rolling_sha256_digest, recomputed_rolling):
                mismatches.append("rolling_sha256_digest")

    if mismatches:
        return AtomicPairValidationResult(
            valid=False,
            status="digest_counter_mismatch",
            quarantined=True,
            mismatched_fields=tuple(mismatches),
            reason=(
                f"Atomic digest/counter mismatch on fields {mismatches}; "
                "refusing silent arbitration and quarantining batch"
            ),
        )

    if expected_context_seal_digest is not None and not hmac.compare_digest(
        env.context_seal_digest,
        expected_context_seal_digest,
    ):
        return AtomicPairValidationResult(
            valid=False,
            status="context_drift_detected",
            quarantined=True,
            mismatched_fields=("context_seal_digest",),
            reason="Write-time context seal digest drifted from read-time execution context",
        )

    return AtomicPairValidationResult(
        valid=True,
        status="valid",
        quarantined=False,
        reason="AtomicDigestPair checksum and counters verified",
    )


@dataclass(frozen=True)
class QuarantinedPairBatch:
    """Record of a consolidation batch quarantined due to `digest_counter_mismatch`."""

    batch_id: str
    status: str
    mismatched_fields: tuple[str, ...]
    envelope: dict[str, Any]
    quarantined_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class AtomicPairCommitGate:
    """Fail-closed consolidation commit gate enforcing zero silent counter/digest arbitration."""

    def __init__(self) -> None:
        self._committed_count: int = 0
        self._quarantined_batches: list[QuarantinedPairBatch] = []
        self._silent_arbitrations: int = 0

    @property
    def quarantined_batches(self) -> tuple[QuarantinedPairBatch, ...]:
        return tuple(self._quarantined_batches)

    def verify_or_quarantine_batch(
        self,
        batch_id: str,
        pair: AtomicDigestPair | Mapping[str, Any],
        *,
        source_ids: Sequence[str] | None = None,
        content_texts_or_hashes: Sequence[str] | None = None,
        already_hashed: bool = False,
        expected_context_seal_digest: str | None = None,
    ) -> AtomicPairValidationResult:
        """Verify an `AtomicDigestPair` before committing; quarantine on any discrepancy."""
        env = pair if isinstance(pair, AtomicDigestPair) else AtomicDigestPair.from_dict(pair)
        verdict = validate_atomic_digest_pair(
            env,
            expected_source_ids=source_ids,
            expected_content_texts_or_hashes=content_texts_or_hashes,
            already_hashed=already_hashed,
            expected_context_seal_digest=expected_context_seal_digest,
        )
        if not verdict.valid:
            self._quarantined_batches.append(
                QuarantinedPairBatch(
                    batch_id=str(batch_id),
                    status=verdict.status,
                    mismatched_fields=verdict.mismatched_fields,
                    envelope=env.to_dict(),
                )
            )
            return verdict

        self._committed_count += 1
        return verdict

    def stats(self) -> dict[str, int]:
        return {
            "committed_batches": self._committed_count,
            "quarantined_batches": len(self._quarantined_batches),
            "silent_arbitrations": self._silent_arbitrations,
        }
