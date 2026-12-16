"""Machine-parsable operation failure-code taxonomy for py-cml (pure Python stdlib).

Provides a closed, versioned failure-code enum (`OpFailureCode`), deterministic
exception/HTTP classifier (`classify_failure_code`), and diagnostic rollup
aggregator (`FailureCodeRollup`) so background daemons and audits can cluster
root causes without regex scraping free-text error messages.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

FAILURE_TAXONOMY_VERSION = "1.0"

_WRITE_OPERATIONS: frozenset[str] = frozenset(
    {
        "write",
        "write_batch",
        "remember",
        "update",
        "forget",
        "delete_all",
        "consolidate",
        "consolidate_windowed",
        "feedback",
        "reconsolidate",
        "dmn_run",
        "dmn_ack_outreach",
    }
)

_READ_OPERATIONS: frozenset[str] = frozenset(
    {
        "read",
        "recall",
        "turn",
        "simulate",
        "get_session_context",
        "stats",
        "health",
        "dmn_status",
        "dmn_drives",
        "dmn_outreach",
        "dmn_outreach_stream",
        "generate",
        "generate_stream",
        "verify_steering",
    }
)


class OpFailureCode(StrEnum):
    """Closed, append-only terminal failure taxonomy for CML SDK operations."""

    WRITE_SCHEMA_REJECTED = "CML-WRITE-001"
    WRITE_CONFLICT_REJECTED = "CML-WRITE-002"
    WRITE_TOMBSTONE_COLLISION = "CML-WRITE-003"
    WRITE_COMMIT_FENCE_REFUSED = "CML-WRITE-004"
    WRITE_SCOPE_EVICTION_REFUSED = "CML-WRITE-005"
    WRITE_DEDUP_AMBIGUOUS = "CML-WRITE-006"
    WRITE_VERIFY_TIMEOUT = "CML-WRITE-007"

    READ_SCHEMA_REJECTED = "CML-READ-001"
    READ_NOT_FOUND = "CML-READ-002"
    READ_SCOPE_MISMATCH = "CML-READ-003"
    READ_TIMEOUT = "CML-READ-004"

    AUTH_UNAUTHENTICATED = "CML-AUTH-001"
    AUTH_FORBIDDEN = "CML-AUTH-002"
    RATE_LIMITED = "CML-RATE-001"
    TRANSPORT_CONNECTION_FAILED = "CML-NET-001"
    TRANSPORT_TIMEOUT = "CML-NET-002"
    SERVER_INTERNAL_ERROR = "CML-SRV-001"
    UNKNOWN_FAILURE = "CML-GEN-999"

    @property
    def cluster(self) -> str:
        return _CODE_METADATA[self][0]

    @property
    def is_retryable(self) -> bool:
        return _CODE_METADATA[self][1]

    @property
    def retry_advisory(self) -> str:
        return _CODE_METADATA[self][2]


_CODE_METADATA: dict[OpFailureCode, tuple[str, bool, str]] = {
    OpFailureCode.WRITE_SCHEMA_REJECTED: ("schema_validation", False, "fix_payload_do_not_retry"),
    OpFailureCode.WRITE_CONFLICT_REJECTED: (
        "conflict_or_contradiction",
        False,
        "reconcile_conflict_do_not_retry",
    ),
    OpFailureCode.WRITE_TOMBSTONE_COLLISION: (
        "tombstone_or_regrowth",
        False,
        "target_forgotten_do_not_retry",
    ),
    OpFailureCode.WRITE_COMMIT_FENCE_REFUSED: (
        "commit_generation_fence",
        False,
        "rebase_generation_and_replan",
    ),
    OpFailureCode.WRITE_SCOPE_EVICTION_REFUSED: (
        "scope_boundary",
        False,
        "narrow_scope_do_not_retry",
    ),
    OpFailureCode.WRITE_DEDUP_AMBIGUOUS: (
        "dedup_quarantine",
        False,
        "inspect_idempotency_ledger",
    ),
    OpFailureCode.WRITE_VERIFY_TIMEOUT: ("timeout", True, "backoff_and_retry"),
    OpFailureCode.READ_SCHEMA_REJECTED: ("schema_validation", False, "fix_payload_do_not_retry"),
    OpFailureCode.READ_NOT_FOUND: ("not_found", False, "do_not_retry"),
    OpFailureCode.READ_SCOPE_MISMATCH: ("scope_boundary", False, "narrow_scope_do_not_retry"),
    OpFailureCode.READ_TIMEOUT: ("timeout", True, "backoff_and_retry"),
    OpFailureCode.AUTH_UNAUTHENTICATED: ("auth", False, "check_credentials_do_not_retry"),
    OpFailureCode.AUTH_FORBIDDEN: ("auth", False, "check_permissions_do_not_retry"),
    OpFailureCode.RATE_LIMITED: ("rate_limit", True, "respect_retry_after_and_backoff"),
    OpFailureCode.TRANSPORT_CONNECTION_FAILED: ("network", True, "backoff_and_retry"),
    OpFailureCode.TRANSPORT_TIMEOUT: ("timeout", True, "backoff_and_retry"),
    OpFailureCode.SERVER_INTERNAL_ERROR: ("server_5xx", True, "backoff_and_retry"),
    OpFailureCode.UNKNOWN_FAILURE: ("unknown", False, "inspect_logs"),
}


def _coerce_explicit_code(raw: Any) -> OpFailureCode | None:
    if isinstance(raw, OpFailureCode):
        return raw
    if isinstance(raw, str) and raw.strip():
        val = raw.strip().upper()
        for member in OpFailureCode:
            if member.value == val or member.name == val:
                return member
    return None


def _is_read_op(operation: str | None) -> bool:
    op = (operation or "").strip().lower()
    if op in _READ_OPERATIONS:
        return True
    return op.startswith(("read", "get_", "list_", "search"))


def _is_write_op(operation: str | None) -> bool:
    op = (operation or "").strip().lower()
    if op in _WRITE_OPERATIONS:
        return True
    return op.startswith(("write", "create", "upsert", "delete", "forget", "update"))


def _classify_text_cues(detail_text: str, *, is_read: bool) -> OpFailureCode | None:
    low = detail_text.lower()
    if not low:
        return None
    if (
        "refused_by_invalidation_fence" in low
        or "stale_write_generation" in low
        or "stale_plan_generation" in low
        or "stale_generation" in low
        or "invalidation_fence" in low
    ):
        return OpFailureCode.WRITE_COMMIT_FENCE_REFUSED
    if "tombstone" in low or "regrowth" in low or "deleted_digest" in low:
        return OpFailureCode.WRITE_TOMBSTONE_COLLISION
    if "scope_mismatch" in low or "aggregate_scope_mismatch" in low or "scope_eviction" in low:
        return (
            OpFailureCode.READ_SCOPE_MISMATCH
            if is_read
            else OpFailureCode.WRITE_SCOPE_EVICTION_REFUSED
        )
    if "dedup" in low and ("ambiguous" in low or "quarantine" in low):
        return OpFailureCode.WRITE_DEDUP_AMBIGUOUS
    if "contradiction" in low or "conflict_rejected" in low:
        return OpFailureCode.WRITE_CONFLICT_REJECTED
    if "verify_timeout" in low or "verification timed out" in low:
        return OpFailureCode.WRITE_VERIFY_TIMEOUT
    return None


def classify_failure_code(
    exc_or_status: BaseException | int | Mapping[str, Any] | str | None,
    *,
    operation: str | None = None,
) -> OpFailureCode:
    """Deterministically map an exception, HTTP status, or response dict to `OpFailureCode`."""
    is_read = _is_read_op(operation)
    is_write = _is_write_op(operation)

    if isinstance(exc_or_status, OpFailureCode):
        return exc_or_status

    if isinstance(exc_or_status, str):
        direct = _coerce_explicit_code(exc_or_status)
        if direct is not None:
            return direct
        cue = _classify_text_cues(exc_or_status, is_read=is_read)
        return cue if cue is not None else OpFailureCode.UNKNOWN_FAILURE

    status_code: int | None = None
    body: Mapping[str, Any] | None = None
    msg_parts: list[str] = []
    cls_name = ""

    if isinstance(exc_or_status, int):
        status_code = exc_or_status
    elif isinstance(exc_or_status, Mapping):
        body = exc_or_status
        raw_sc = body.get("status_code")
        if isinstance(raw_sc, int):
            status_code = raw_sc
    elif isinstance(exc_or_status, BaseException):
        cls_name = type(exc_or_status).__name__
        explicit_attr = getattr(exc_or_status, "_failure_code", None)
        coerced_attr = _coerce_explicit_code(explicit_attr)
        if coerced_attr is not None:
            return coerced_attr
        raw_sc = getattr(exc_or_status, "status_code", None)
        if isinstance(raw_sc, int):
            status_code = raw_sc
        raw_body = getattr(exc_or_status, "response_body", None)
        if isinstance(raw_body, Mapping):
            body = raw_body
        receipt = getattr(exc_or_status, "receipt", None)
        if receipt is not None:
            r_status = getattr(receipt, "status", "")
            r_reason = getattr(receipt, "reason", "")
            if r_status or r_reason:
                msg_parts.append(f"{r_status} {r_reason}")
        msg_parts.append(str(getattr(exc_or_status, "message", "") or str(exc_or_status)))

    if body is not None:
        for k in ("failure_code", "error_code", "code"):
            explicit_body = _coerce_explicit_code(body.get(k))
            if explicit_body is not None:
                return explicit_body
        for k in ("status", "reason", "detail", "error", "message"):
            v = body.get(k)
            if isinstance(v, str) and v:
                msg_parts.append(v)

    combined_text = " ".join(msg_parts)
    text_code = _classify_text_cues(combined_text, is_read=is_read)
    if text_code is not None:
        return text_code

    # Class-name dispatch (works for both SDK and embedded stdlib/engine errors without imports)
    if cls_name == "InvalidationFenceRefusalError":
        return OpFailureCode.WRITE_COMMIT_FENCE_REFUSED
    if cls_name == "AuthenticationError":
        return OpFailureCode.AUTH_UNAUTHENTICATED
    if cls_name in {"AuthorizationError", "MemoryAccessDenied"}:
        return OpFailureCode.AUTH_FORBIDDEN
    if cls_name in {"NotFoundError", "MemoryNotFoundError"}:
        return OpFailureCode.READ_NOT_FOUND
    if cls_name == "RateLimitError":
        return OpFailureCode.RATE_LIMITED
    if cls_name in {"CMLConnectionError", "ConnectionError"}:
        return OpFailureCode.TRANSPORT_CONNECTION_FAILED
    if cls_name in {"CMLTimeoutError", "TimeoutError"}:
        if is_write:
            return OpFailureCode.WRITE_VERIFY_TIMEOUT
        if is_read:
            return OpFailureCode.READ_TIMEOUT
        return OpFailureCode.TRANSPORT_TIMEOUT
    if cls_name in {"ValidationError", "ValueError"}:
        return (
            OpFailureCode.READ_SCHEMA_REJECTED if is_read else OpFailureCode.WRITE_SCHEMA_REJECTED
        )
    if cls_name == "ServerError" and status_code is None:
        return OpFailureCode.SERVER_INTERNAL_ERROR

    # HTTP status code dispatch
    if status_code is not None:
        if status_code == 401:
            return OpFailureCode.AUTH_UNAUTHENTICATED
        if status_code == 403:
            return OpFailureCode.AUTH_FORBIDDEN
        if status_code == 404:
            return OpFailureCode.READ_NOT_FOUND
        if status_code == 409:
            return OpFailureCode.WRITE_CONFLICT_REJECTED
        if status_code in {400, 422}:
            return (
                OpFailureCode.READ_SCHEMA_REJECTED
                if is_read
                else OpFailureCode.WRITE_SCHEMA_REJECTED
            )
        if status_code == 429:
            return OpFailureCode.RATE_LIMITED
        if status_code in {408, 504}:
            if is_write:
                return OpFailureCode.WRITE_VERIFY_TIMEOUT
            if is_read:
                return OpFailureCode.READ_TIMEOUT
            return OpFailureCode.TRANSPORT_TIMEOUT
        if 500 <= status_code <= 599:
            return OpFailureCode.SERVER_INTERNAL_ERROR

    return OpFailureCode.UNKNOWN_FAILURE


class FailureCodeRollup:
    """Thread-safe diagnostic counter clustering failures and retry storms by `OpFailureCode`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._total_counts: Counter[OpFailureCode] = Counter()
        self._retry_counts: Counter[OpFailureCode] = Counter()

    def record(
        self,
        err_or_code: BaseException | OpFailureCode | int | Mapping[str, Any] | str,
        *,
        operation: str | None = None,
        is_retry: bool = False,
    ) -> OpFailureCode:
        code = classify_failure_code(err_or_code, operation=operation)
        with self._lock:
            self._total_counts[code] += 1
            if is_retry:
                self._retry_counts[code] += 1
        return code

    def summary(self, *, retry_rate_threshold: float = 0.5) -> dict[str, Any]:
        """Group counts by code and cluster, flagging high-retry root-cause candidates."""
        with self._lock:
            by_code: dict[str, dict[str, Any]] = {}
            by_cluster: Counter[str] = Counter()
            root_cause_candidates: list[str] = []

            for code, total in sorted(self._total_counts.items(), key=lambda kv: kv[0].value):
                retries = self._retry_counts.get(code, 0)
                retry_rate = round(retries / max(1, total), 4)
                by_cluster[code.cluster] += total
                by_code[code.value] = {
                    "name": code.name,
                    "cluster": code.cluster,
                    "total": total,
                    "retries": retries,
                    "retry_rate": retry_rate,
                    "is_retryable": code.is_retryable,
                    "retry_advisory": code.retry_advisory,
                }
                if total >= 2 and retry_rate >= retry_rate_threshold:
                    root_cause_candidates.append(code.value)

            return {
                "taxonomy_version": FAILURE_TAXONOMY_VERSION,
                "by_code": by_code,
                "by_cluster": dict(by_cluster),
                "root_cause_candidates": root_cause_candidates,
            }


__all__ = [
    "FAILURE_TAXONOMY_VERSION",
    "FailureCodeRollup",
    "OpFailureCode",
    "classify_failure_code",
]
