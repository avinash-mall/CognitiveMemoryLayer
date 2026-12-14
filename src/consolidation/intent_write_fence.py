"""Intent-scoped write fencing with liveness epoch anchors for queued memory writes.

Combines `(intent_id, run_generation, lease_epoch)` at consolidation write-sink apply
time to close two operational gaps:
1. Selective intent cancellation: operators can tombstone specific `intent_id` writes
   without voiding sibling valid writes from the same consolidation run.
2. Apply-time zombie epoch rejection: queued writes from superseded `run_generation`
   or dead/superseded `lease_epoch` workers are atomically rejected with a
   `zombie_epoch_rejected` receipt (`zombie_writes_accepted == 0`).
3. Sequence + liveness chain audit: hash-chained entries record their `lease_epoch`
   citation so readers classify un-superseded dead-epoch entries as provisional.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from .generation_fence import ConsolidationGenerationFence
from .worker_lease import ConsolidationWorkerLeaseRegistry


@dataclass(frozen=True)
class IntentScopedWriteEnvelope:
    """Queued memory write stamped with `(intent_id, run_generation, lease_epoch)`."""

    tenant_id: str
    worker_id: str
    intent_id: str
    run_generation: int
    lease_epoch: int
    operation: str = "consolidation_write"
    payload: dict[str, Any] = field(default_factory=dict)
    supersedes_entry_id: str | None = None
    enqueued_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class IntentCancellationTombstone:
    """Selective intent-level cancellation marker."""

    tenant_id: str
    intent_id: str
    reason: str
    cancelled_by: str
    cancelled_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class IntentFenceReceipt:
    """Apply-time sink decision receipt for an `IntentScopedWriteEnvelope`."""

    receipt_id: str
    tenant_id: str
    worker_id: str
    intent_id: str
    run_generation: int
    lease_epoch: int
    allowed: bool
    status: str
    reason: str
    committed_entry_id: str | None = None
    entry_hash: str | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "worker_id": self.worker_id,
            "intent_id": self.intent_id,
            "run_generation": self.run_generation,
            "lease_epoch": self.lease_epoch,
            "allowed": self.allowed,
            "status": self.status,
            "reason": self.reason,
            "committed_entry_id": self.committed_entry_id,
            "entry_hash": self.entry_hash,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class ChainedLivenessEntry:
    """Append-only hash-chained write entry anchored to a `lease_epoch`."""

    entry_id: str
    tenant_id: str
    worker_id: str
    intent_id: str
    run_generation: int
    lease_epoch: int
    operation: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    supersedes_entry_id: str | None = None
    committed_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def _compute_chain_hash(
    *,
    prev_hash: str,
    entry_id: str,
    tenant_id: str,
    intent_id: str,
    run_generation: int,
    lease_epoch: int,
    operation: str,
    payload: dict[str, Any],
    supersedes_entry_id: str | None,
) -> str:
    canonical = json.dumps(
        {
            "prev_hash": prev_hash,
            "entry_id": entry_id,
            "tenant_id": tenant_id,
            "intent_id": intent_id,
            "run_generation": run_generation,
            "lease_epoch": lease_epoch,
            "operation": operation,
            "payload": payload,
            "supersedes_entry_id": supersedes_entry_id,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IntentScopedWriteFence:
    """Enforces `(intent_id, run_generation, lease_epoch)` fencing at sink apply time."""

    def __init__(
        self,
        *,
        generation_fence: ConsolidationGenerationFence | None = None,
        lease_registry: ConsolidationWorkerLeaseRegistry | None = None,
    ) -> None:
        self.generation_fence = generation_fence or ConsolidationGenerationFence()
        self.lease_registry = lease_registry or ConsolidationWorkerLeaseRegistry()
        self._lock = threading.RLock()
        self._cancelled_intents: dict[tuple[str, str], IntentCancellationTombstone] = {}
        self._dead_epochs: dict[str, set[int]] = {}
        self._committed_chains: dict[str, list[ChainedLivenessEntry]] = {}
        self._receipts: list[IntentFenceReceipt] = []
        self._zombie_writes_rejected: int = 0
        self._zombie_writes_accepted: int = 0

    @property
    def receipts(self) -> tuple[IntentFenceReceipt, ...]:
        with self._lock:
            return tuple(self._receipts)

    def cancel_intent(
        self,
        tenant_id: str,
        intent_id: str,
        *,
        reason: str = "operator_selective_cancel",
        cancelled_by: str = "operator",
        now: datetime | None = None,
    ) -> IntentCancellationTombstone:
        """Emit an intent-keyed cancellation tombstone leaving sibling intents untouched."""
        t_key = (tenant_id or "global").strip() or "global"
        i_key = (intent_id or "").strip()
        if not i_key:
            raise ValueError("intent_id must be non-empty")
        tomb = IntentCancellationTombstone(
            tenant_id=t_key,
            intent_id=i_key,
            reason=reason,
            cancelled_by=cancelled_by,
            cancelled_at=now or datetime.now(UTC),
        )
        with self._lock:
            self._cancelled_intents[(t_key, i_key)] = tomb
        return tomb

    def mark_epoch_dead(self, tenant_id: str, lease_epoch: int) -> None:
        """Explicitly record a dead/aborted lease_epoch for chain liveness readers."""
        t_key = (tenant_id or "global").strip() or "global"
        with self._lock:
            self._dead_epochs.setdefault(t_key, set()).add(int(lease_epoch))

    def apply_write(
        self,
        envelope: IntentScopedWriteEnvelope,
        *,
        now: datetime | None = None,
    ) -> IntentFenceReceipt:
        """Atomically validate `(intent_id, run_generation, lease_epoch)` at sink apply time."""
        eval_now = now or datetime.now(UTC)
        t_key = (envelope.tenant_id or "global").strip() or "global"
        i_key = (envelope.intent_id or "").strip()

        with self._lock:
            # 1. Selective intent-level tombstone check
            cancelled = self._cancelled_intents.get((t_key, i_key))
            if cancelled is not None:
                receipt = IntentFenceReceipt(
                    receipt_id=f"ifr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=envelope.worker_id,
                    intent_id=i_key,
                    run_generation=int(envelope.run_generation),
                    lease_epoch=int(envelope.lease_epoch),
                    allowed=False,
                    status="intent_cancelled",
                    reason=f"Intent {i_key!r} selectively cancelled: {cancelled.reason}",
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            # 2. Validate run_generation against generation fence
            gen_ok, gen_receipt = self.generation_fence.validate_commit(
                t_key,
                int(envelope.run_generation),
                run_id=envelope.worker_id,
                operation=envelope.operation,
            )
            if not gen_ok:
                self._zombie_writes_rejected += 1
                cur_gen = (
                    gen_receipt.current_generation
                    if gen_receipt is not None
                    else self.generation_fence.current_generation(t_key)
                )
                receipt = IntentFenceReceipt(
                    receipt_id=f"ifr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=envelope.worker_id,
                    intent_id=i_key,
                    run_generation=int(envelope.run_generation),
                    lease_epoch=int(envelope.lease_epoch),
                    allowed=False,
                    status="zombie_epoch_rejected",
                    reason=(
                        f"Superseded run_generation={envelope.run_generation} "
                        f"(active_generation={cur_gen})"
                    ),
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            # 3. Validate lease_epoch liveness against worker lease registry + explicit dead epochs
            if int(envelope.lease_epoch) in self._dead_epochs.get(t_key, set()):
                self._zombie_writes_rejected += 1
                receipt = IntentFenceReceipt(
                    receipt_id=f"ifr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=envelope.worker_id,
                    intent_id=i_key,
                    run_generation=int(envelope.run_generation),
                    lease_epoch=int(envelope.lease_epoch),
                    allowed=False,
                    status="zombie_epoch_rejected",
                    reason=f"Explicitly dead lease_epoch={envelope.lease_epoch} rejected at sink",
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            lease_verdict = self.lease_registry.validate_write_commit(
                t_key,
                envelope.worker_id,
                int(envelope.lease_epoch),
                operation=envelope.operation,
                payload=envelope.payload,
                now=eval_now,
            )
            if not lease_verdict.allowed:
                if lease_verdict.decision == "quarantined_partition":
                    status = "quarantined_partition"
                else:
                    status = "zombie_epoch_rejected"
                    self._zombie_writes_rejected += 1
                receipt = IntentFenceReceipt(
                    receipt_id=f"ifr-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    worker_id=envelope.worker_id,
                    intent_id=i_key,
                    run_generation=int(envelope.run_generation),
                    lease_epoch=int(envelope.lease_epoch),
                    allowed=False,
                    status=status,
                    reason=lease_verdict.reason,
                    timestamp=eval_now,
                )
                self._receipts.append(receipt)
                return receipt

            # 4. Append committed entry to tenant's liveness-anchored hash chain
            chain = self._committed_chains.setdefault(t_key, [])
            prev_hash = chain[-1].entry_hash if chain else "GENESIS"
            entry_id = f"cle-{uuid4().hex[:12]}"
            payload_copy = dict(envelope.payload)
            entry_hash = _compute_chain_hash(
                prev_hash=prev_hash,
                entry_id=entry_id,
                tenant_id=t_key,
                intent_id=i_key,
                run_generation=int(envelope.run_generation),
                lease_epoch=int(envelope.lease_epoch),
                operation=envelope.operation,
                payload=payload_copy,
                supersedes_entry_id=envelope.supersedes_entry_id,
            )
            entry = ChainedLivenessEntry(
                entry_id=entry_id,
                tenant_id=t_key,
                worker_id=envelope.worker_id,
                intent_id=i_key,
                run_generation=int(envelope.run_generation),
                lease_epoch=int(envelope.lease_epoch),
                operation=envelope.operation,
                payload=payload_copy,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                supersedes_entry_id=envelope.supersedes_entry_id,
                committed_at=eval_now,
            )
            chain.append(entry)
            receipt = IntentFenceReceipt(
                receipt_id=f"ifr-{uuid4().hex[:10]}",
                tenant_id=t_key,
                worker_id=envelope.worker_id,
                intent_id=i_key,
                run_generation=int(envelope.run_generation),
                lease_epoch=int(envelope.lease_epoch),
                allowed=True,
                status="committed",
                reason="Validated (intent_id, run_generation, lease_epoch) at apply sink",
                committed_entry_id=entry_id,
                entry_hash=entry_hash,
                timestamp=eval_now,
            )
            self._receipts.append(receipt)
            return receipt

    def committed_entries(self, tenant_id: str = "global") -> tuple[ChainedLivenessEntry, ...]:
        t_key = (tenant_id or "global").strip() or "global"
        with self._lock:
            return tuple(self._committed_chains.get(t_key, []))

    def audit_chain_liveness(self, tenant_id: str = "global") -> dict[str, Any]:
        """Verify both hash-chain sequence integrity and epoch liveness citations."""
        t_key = (tenant_id or "global").strip() or "global"
        with self._lock:
            chain = list(self._committed_chains.get(t_key, []))
            dead_epochs = set(self._dead_epochs.get(t_key, set()))

        active_lease = self.lease_registry.current_lease(t_key)
        live_epoch = active_lease.lease_epoch if active_lease is not None else None

        # Determine which entries have been superseded by an entry citing a live epoch
        superseded_by_live: set[str] = set()
        for entry in chain:
            epoch_is_dead = entry.lease_epoch in dead_epochs
            epoch_is_live = not epoch_is_dead and (
                self.lease_registry.embedded_mode
                or live_epoch is None
                or entry.lease_epoch == live_epoch
            )
            if epoch_is_live and entry.supersedes_entry_id:
                superseded_by_live.add(entry.supersedes_entry_id)

        sequence_valid = True
        expected_prev = "GENESIS"
        provisional_dead_entries: list[str] = []
        authoritative_entries: list[str] = []

        for entry in chain:
            recomputed = _compute_chain_hash(
                prev_hash=entry.prev_hash,
                entry_id=entry.entry_id,
                tenant_id=entry.tenant_id,
                intent_id=entry.intent_id,
                run_generation=entry.run_generation,
                lease_epoch=entry.lease_epoch,
                operation=entry.operation,
                payload=entry.payload,
                supersedes_entry_id=entry.supersedes_entry_id,
            )
            if entry.prev_hash != expected_prev or recomputed != entry.entry_hash:
                sequence_valid = False
            expected_prev = entry.entry_hash

            if entry.lease_epoch in dead_epochs and entry.entry_id not in superseded_by_live:
                provisional_dead_entries.append(entry.entry_id)
            else:
                authoritative_entries.append(entry.entry_id)

        return {
            "tenant_id": t_key,
            "total_entries": len(chain),
            "sequence_valid": sequence_valid,
            "authoritative_entry_ids": authoritative_entries,
            "provisional_dead_epoch_entry_ids": provisional_dead_entries,
            "zombie_writes_rejected": self._zombie_writes_rejected,
            "zombie_writes_accepted": self._zombie_writes_accepted,
        }
