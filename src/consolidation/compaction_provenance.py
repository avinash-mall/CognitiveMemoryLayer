"""Compaction pass provenance, drop-reason tombstones, and receipt exemption.

Provides HMAC-SHA256 signed compaction pass receipts, immutable drop-reason
tombstones, receipt exemption filtering so pass N+1 never compacts pass N's
provenance artifacts, and fail-closed post-pass population conservation checks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

DROP_REASON_FOLDED_INTO_SUMMARY = "folded_into_summary"
DROP_REASON_LOW_SALIENCE_EVICTED = "low_salience_evicted"
DROP_REASON_DUPLICATE_REDUNDANT = "duplicate_redundant"
DROP_REASON_EXPIRED_TTL = "expired_ttl"
DROP_REASON_POLICY_EXCLUDED = "policy_excluded"

VALID_COMPACTION_DROP_REASONS: frozenset[str] = frozenset(
    {
        DROP_REASON_FOLDED_INTO_SUMMARY,
        DROP_REASON_LOW_SALIENCE_EVICTED,
        DROP_REASON_DUPLICATE_REDUNDANT,
        DROP_REASON_EXPIRED_TTL,
        DROP_REASON_POLICY_EXCLUDED,
    }
)

COMPACTION_RECEIPT_EXEMPT_TAG = "compaction_receipt_exempt"


class CompactionProvenanceError(RuntimeError):
    """Raised when a compaction pass violates provenance or conservation invariants."""


def _normalize_secret_key(secret_key: bytes | str) -> bytes:
    if isinstance(secret_key, str):
        return secret_key.encode("utf-8")
    return bytes(secret_key)


def _canonical_receipt_payload(
    *,
    pass_id: str,
    policy_version: str,
    admitted_count: int,
    selection_predicate: str,
    removed_n: int,
    added_n: int,
    summary_ids: tuple[str, ...],
    dropped_ids: tuple[str, ...],
    created_at: datetime,
    compaction_exempt: bool,
) -> bytes:
    canonical = json.dumps(
        {
            "pass_id": pass_id,
            "policy_version": policy_version,
            "admitted_count": admitted_count,
            "selection_predicate": selection_predicate,
            "removed_n": removed_n,
            "added_n": added_n,
            "summary_ids": list(summary_ids),
            "dropped_ids": list(dropped_ids),
            "created_at": created_at.isoformat(),
            "compaction_exempt": compaction_exempt,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return canonical.encode("utf-8")


def _compute_hmac_signature(secret_key: bytes, payload: bytes) -> str:
    return hmac.new(secret_key, payload, hashlib.sha256).hexdigest()


def _tags_contain_exempt(tags: Any) -> bool:
    if isinstance(tags, (list, tuple, set, frozenset)):
        return COMPACTION_RECEIPT_EXEMPT_TAG in tags
    return False


@dataclass(frozen=True)
class DropTombstone:
    """Immutable drop-reason tombstone for an item evicted/folded during compaction."""

    dropped_id: str
    drop_reason: str
    decided_by: str
    dropped_at: datetime
    pass_id: str
    compaction_exempt: bool = True


@dataclass(frozen=True)
class CompactionPassReceipt:
    """HMAC-SHA256 signed authorship receipt for a single compaction pass."""

    pass_id: str
    policy_version: str
    admitted_count: int
    selection_predicate: str
    removed_n: int
    added_n: int
    summary_ids: tuple[str, ...]
    dropped_ids: tuple[str, ...]
    created_at: datetime
    signature: str
    compaction_exempt: bool = True

    def verify_signature(self, secret_key: bytes | str) -> bool:
        """Verify HMAC-SHA256 signature over canonical receipt fields."""
        key_bytes = _normalize_secret_key(secret_key)
        if not key_bytes or not self.signature:
            return False
        payload = _canonical_receipt_payload(
            pass_id=self.pass_id,
            policy_version=self.policy_version,
            admitted_count=self.admitted_count,
            selection_predicate=self.selection_predicate,
            removed_n=self.removed_n,
            added_n=self.added_n,
            summary_ids=self.summary_ids,
            dropped_ids=self.dropped_ids,
            created_at=self.created_at,
            compaction_exempt=self.compaction_exempt,
        )
        expected = _compute_hmac_signature(key_bytes, payload)
        return hmac.compare_digest(expected, self.signature)


@dataclass(frozen=True)
class CompactionReconciliationVerdict:
    """Fail-closed population conservation audit result for a compaction pass."""

    reconciled: bool
    pre_pass_count: int
    post_pass_live_count: int
    added_n: int
    pass_tombstone_count: int
    reconstructed_dropped_ids: tuple[str, ...]
    missing_tombstone_ids: tuple[str, ...]


class CompactionProvenanceLedger:
    """Append-only ledger of signed compaction receipts and drop tombstones."""

    def __init__(self, secret_key: bytes | str = b"cml-compaction-provenance-v1") -> None:
        key_bytes = _normalize_secret_key(secret_key)
        if not key_bytes:
            raise CompactionProvenanceError("secret_key must not be empty")
        self._secret_key = key_bytes
        self._receipts: dict[str, CompactionPassReceipt] = {}
        self._tombstones_by_pass: dict[str, tuple[DropTombstone, ...]] = {}

    @staticmethod
    def is_compaction_exempt(record_or_meta: Any) -> bool:
        """Return True if an item is a compaction receipt/tombstone or exempt metadata."""
        if record_or_meta is None:
            return False
        if isinstance(record_or_meta, (CompactionPassReceipt, DropTombstone)):
            return True
        if getattr(record_or_meta, "compaction_exempt", False) is True:
            return True
        if _tags_contain_exempt(getattr(record_or_meta, "tags", None)):
            return True
        if _tags_contain_exempt(getattr(record_or_meta, "context_tags", None)):
            return True

        if isinstance(record_or_meta, Mapping):
            if record_or_meta.get("compaction_exempt") is True:
                return True
            if _tags_contain_exempt(record_or_meta.get("tags")):
                return True
            if _tags_contain_exempt(record_or_meta.get("context_tags")):
                return True
            nested_meta = record_or_meta.get("metadata")
            if isinstance(nested_meta, Mapping):
                if nested_meta.get("compaction_exempt") is True:
                    return True
                if _tags_contain_exempt(nested_meta.get("tags")):
                    return True
                if _tags_contain_exempt(nested_meta.get("context_tags")):
                    return True
            return False

        nested_attr_meta = getattr(record_or_meta, "metadata", None)
        if isinstance(nested_attr_meta, Mapping):
            if nested_attr_meta.get("compaction_exempt") is True:
                return True
            if _tags_contain_exempt(nested_attr_meta.get("tags")):
                return True
            if _tags_contain_exempt(nested_attr_meta.get("context_tags")):
                return True
        return False

    def filter_eligible_sources(self, candidates: Sequence[Any]) -> list[Any]:
        """Exclude compaction receipts, tombstones, and exempt metadata from pass scans."""
        return [item for item in candidates if not self.is_compaction_exempt(item)]

    def commit_pass(
        self,
        *,
        pass_id: str,
        policy_version: str,
        selection_predicate: str,
        pre_pass_ids: Sequence[str],
        post_pass_ids: Sequence[str],
        summary_ids: Sequence[str],
        drop_reasons: Mapping[str, str],
        decided_by: str = "consolidation_worker",
        now: datetime | None = None,
    ) -> tuple[CompactionPassReceipt, tuple[DropTombstone, ...], CompactionReconciliationVerdict]:
        """Validate population conservation, sign receipt, and emit drop tombstones."""
        if not pass_id or not pass_id.strip():
            raise CompactionProvenanceError("pass_id must be non-empty")
        if pass_id in self._receipts:
            raise CompactionProvenanceError(
                f"Compaction pass {pass_id!r} already exists in provenance ledger."
            )
        if not policy_version or not policy_version.strip():
            raise CompactionProvenanceError("policy_version must be non-empty")
        if not selection_predicate or not selection_predicate.strip():
            raise CompactionProvenanceError("selection_predicate must be non-empty")
        if not decided_by or not decided_by.strip():
            raise CompactionProvenanceError("decided_by must be non-empty")

        pre_set = set(pre_pass_ids)
        post_set = set(post_pass_ids)
        summary_set = set(summary_ids)

        if len(pre_pass_ids) != len(pre_set):
            raise CompactionProvenanceError("pre_pass_ids contains duplicate IDs.")
        if len(post_pass_ids) != len(post_set):
            raise CompactionProvenanceError("post_pass_ids contains duplicate IDs.")
        if len(summary_ids) != len(summary_set):
            raise CompactionProvenanceError("summary_ids contains duplicate IDs.")

        if not summary_set.issubset(post_set):
            missing_summaries = sorted(summary_set - post_set)
            raise CompactionProvenanceError(
                f"post_pass_ids must include all summary_ids; missing {missing_summaries}."
            )

        still_live_dropped = sorted(id_ for id_ in drop_reasons if id_ in post_set)
        if still_live_dropped:
            raise CompactionProvenanceError(
                f"Dropped IDs still present in post_pass_ids: {still_live_dropped}."
            )

        for dropped_id, reason in drop_reasons.items():
            if not isinstance(reason, str) or not reason.strip():
                raise CompactionProvenanceError(
                    f"Empty or whitespace drop_reason for {dropped_id!r}."
                )

        dropped_from_pre = pre_set - post_set
        missing_reasons = sorted(id_ for id_ in dropped_from_pre if id_ not in drop_reasons)
        if missing_reasons:
            raise CompactionProvenanceError(
                f"Dropped IDs missing drop_reason tombstones: {missing_reasons}."
            )

        unknown_dropped = sorted(id_ for id_ in drop_reasons if id_ not in pre_set)
        if unknown_dropped:
            raise CompactionProvenanceError(
                f"drop_reasons references IDs absent from pre_pass_ids: {unknown_dropped}."
            )

        dropped_ids = tuple(id_ for id_ in pre_pass_ids if id_ in dropped_from_pre)
        summary_tuple = tuple(summary_ids)
        removed_n = len(dropped_ids)
        added_n = len(summary_tuple)

        if len(post_set) - added_n + removed_n != len(pre_set):
            raise CompactionProvenanceError(
                "Population conservation failed: "
                f"post({len(post_set)}) - added({added_n}) + removed({removed_n}) "
                f"!= pre({len(pre_set)})."
            )

        ts = now or datetime.now(UTC)
        tombstones = tuple(
            DropTombstone(
                dropped_id=dropped_id,
                drop_reason=drop_reasons[dropped_id].strip(),
                decided_by=decided_by,
                dropped_at=ts,
                pass_id=pass_id,
                compaction_exempt=True,
            )
            for dropped_id in dropped_ids
        )

        payload = _canonical_receipt_payload(
            pass_id=pass_id,
            policy_version=policy_version,
            admitted_count=len(pre_set),
            selection_predicate=selection_predicate,
            removed_n=removed_n,
            added_n=added_n,
            summary_ids=summary_tuple,
            dropped_ids=dropped_ids,
            created_at=ts,
            compaction_exempt=True,
        )
        signature = _compute_hmac_signature(self._secret_key, payload)

        receipt = CompactionPassReceipt(
            pass_id=pass_id,
            policy_version=policy_version,
            admitted_count=len(pre_set),
            selection_predicate=selection_predicate,
            removed_n=removed_n,
            added_n=added_n,
            summary_ids=summary_tuple,
            dropped_ids=dropped_ids,
            created_at=ts,
            signature=signature,
            compaction_exempt=True,
        )

        verdict = CompactionReconciliationVerdict(
            reconciled=True,
            pre_pass_count=len(pre_set),
            post_pass_live_count=len(post_set),
            added_n=added_n,
            pass_tombstone_count=len(tombstones),
            reconstructed_dropped_ids=dropped_ids,
            missing_tombstone_ids=(),
        )

        self._receipts[pass_id] = receipt
        self._tombstones_by_pass[pass_id] = tombstones
        return receipt, tombstones, verdict

    def get_receipt(self, pass_id: str) -> CompactionPassReceipt | None:
        """Return the signed receipt for `pass_id`, or None if absent."""
        return self._receipts.get(pass_id)

    def receipts(self) -> tuple[CompactionPassReceipt, ...]:
        """Return all committed compaction pass receipts in commit order."""
        return tuple(self._receipts.values())

    def tombstones_for_pass(self, pass_id: str) -> tuple[DropTombstone, ...]:
        """Return all drop tombstones recorded for `pass_id`."""
        return self._tombstones_by_pass.get(pass_id, ())

    def all_tombstones(self) -> tuple[DropTombstone, ...]:
        """Return all drop tombstones across all committed passes."""
        result: list[DropTombstone] = []
        for pass_tombstones in self._tombstones_by_pass.values():
            result.extend(pass_tombstones)
        return tuple(result)
