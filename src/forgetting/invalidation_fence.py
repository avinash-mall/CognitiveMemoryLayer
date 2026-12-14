"""Commit-Point Generation Fence for active forgetting and fact invalidation.

Refuses stale in-flight writes at the commit sink (not just filtering at recall)
when `write_generation < invalidated_generation` or when a pinned `plan_generation`
predates an invalidation watermark (`target_moved` detection), emitting an auditable
`refused_by_invalidation_fence` receipt with zero overhead when no stale generation
is passed.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class InvalidationFenceReceipt:
    """Receipt emitted when a stale write is refused at the commit sink."""

    receipt_id: str
    tenant_id: str
    target_key_or_id: str
    write_generation: int | None
    plan_generation: int | None
    invalidated_generation: int
    operation: str
    status: str = "refused_by_invalidation_fence"
    reason: str = "stale_write_generation"
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "target_key_or_id": self.target_key_or_id,
            "write_generation": self.write_generation,
            "plan_generation": self.plan_generation,
            "invalidated_generation": self.invalidated_generation,
            "operation": self.operation,
            "status": self.status,
            "reason": self.reason,
            "timestamp": self.timestamp.isoformat(),
        }

    def as_error(self) -> InvalidationFenceRefusalError:
        """Convert receipt into a raiseable `InvalidationFenceRefusalError`."""
        return InvalidationFenceRefusalError(self)


class InvalidationFenceRefusalError(RuntimeError):
    """Raised when a commit-point write sink refuses a stale generation-fenced write."""

    def __init__(self, receipt: InvalidationFenceReceipt) -> None:
        self.receipt = receipt
        super().__init__(
            f"{receipt.status}: target={receipt.target_key_or_id!r} "
            f"write_gen={receipt.write_generation} plan_gen={receipt.plan_generation} "
            f"invalidated_gen={receipt.invalidated_generation} ({receipt.reason})"
        )


def extract_generation_tags(
    context_tags: list[str] | None,
) -> tuple[int | None, int | None]:
    """Extract optional `write_gen:<N>` / `plan_gen:<N>` tokens from `context_tags`."""
    if not context_tags:
        return None, None
    write_gen: int | None = None
    plan_gen: int | None = None
    for raw in context_tags:
        tag = str(raw or "").strip().lower()
        if tag.startswith("write_gen:") and write_gen is None:
            val = tag[10:].strip()
            if val.isdigit():
                write_gen = int(val)
        elif tag.startswith("plan_gen:") and plan_gen is None:
            val = tag[9:].strip()
            if val.isdigit():
                plan_gen = int(val)
    return write_gen, plan_gen


class InvalidationFence:
    """Monotonic per-(tenant_id, target_key_or_id) invalidation generation fence."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._watermarks: dict[tuple[str, str], int] = {}
        self._invalidation_log: list[dict[str, Any]] = []
        self._refusal_receipts: list[InvalidationFenceReceipt] = []

    @staticmethod
    def _norm_key(tenant_id: str, target_key_or_id: str) -> tuple[str, str]:
        return (str(tenant_id or "global").strip(), str(target_key_or_id or "").strip())

    def current_generation(self, tenant_id: str, target_key_or_id: str) -> int:
        """Return monotonic invalidation generation watermark (`0` if never invalidated)."""
        k = self._norm_key(tenant_id, target_key_or_id)
        with self._lock:
            return self._watermarks.get(k, 0)

    def mint_write_token(self, tenant_id: str, target_key_or_id: str) -> int:
        """Capture current generation token at plan/read/dequeue time for a target."""
        return self.current_generation(tenant_id, target_key_or_id)

    def bump_invalidation(
        self,
        tenant_id: str,
        target_key_or_id: str,
        *,
        reason: str = "invalidated",
    ) -> int:
        """Monotonically advance invalidation generation on forget/invalidate/supersede."""
        k = self._norm_key(tenant_id, target_key_or_id)
        if not k[1]:
            return 0
        with self._lock:
            nxt = self._watermarks.get(k, 0) + 1
            self._watermarks[k] = nxt
            self._invalidation_log.append(
                {
                    "tenant_id": k[0],
                    "target_key_or_id": k[1],
                    "invalidated_generation": nxt,
                    "reason": reason,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
            return nxt

    def bump_many(
        self,
        tenant_id: str,
        targets: Iterable[str],
        *,
        reason: str = "forgotten",
    ) -> dict[str, int]:
        """Advance invalidation generations for a batch of forgotten/invalidated targets."""
        updated: dict[str, int] = {}
        with self._lock:
            for raw_target in targets:
                tgt = str(raw_target or "").strip()
                if not tgt:
                    continue
                updated[tgt] = self.bump_invalidation(tenant_id, tgt, reason=reason)
        return updated

    def validate_write(
        self,
        tenant_id: str,
        target_key_or_id: str,
        *,
        write_generation: int | None = None,
        plan_generation: int | None = None,
        operation: str = "write",
    ) -> tuple[bool, InvalidationFenceReceipt | None]:
        """Commit-point validation refusing writes when `write_generation` or `plan_generation` is stale.

        Zero-overhead fast path when neither `write_generation` nor `plan_generation` is provided.
        """
        if write_generation is None and plan_generation is None:
            return True, None

        k = self._norm_key(tenant_id, target_key_or_id)
        if not k[1]:
            return True, None

        with self._lock:
            inv_gen = self._watermarks.get(k, 0)
            if inv_gen == 0:
                return True, None

            w_gen = int(write_generation) if write_generation is not None else None
            p_gen = int(plan_generation) if plan_generation is not None else None

            refusal_reason: str | None = None
            if p_gen is not None and p_gen < inv_gen:
                refusal_reason = "stale_plan_generation_target_moved"
            elif w_gen is not None and w_gen < inv_gen:
                refusal_reason = "stale_write_generation"

            if refusal_reason is None:
                return True, None

            receipt = InvalidationFenceReceipt(
                receipt_id=f"ifence-{uuid4().hex[:10]}",
                tenant_id=k[0],
                target_key_or_id=k[1],
                write_generation=w_gen,
                plan_generation=p_gen,
                invalidated_generation=inv_gen,
                operation=operation,
                status="refused_by_invalidation_fence",
                reason=refusal_reason,
            )
            self._refusal_receipts.append(receipt)
            return False, receipt

    def refusal_receipts(self) -> list[InvalidationFenceReceipt]:
        with self._lock:
            return list(self._refusal_receipts)

    def invalidation_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._invalidation_log)
