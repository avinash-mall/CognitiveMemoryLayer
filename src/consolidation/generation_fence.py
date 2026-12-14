"""Generation-fenced consolidation writes with commit-point CAS and liveness tokens.

Prevents cancelled, rolled-back, or stale micro-sleep consolidation runs from
mutating semantic or episodic state after their obituary:
- `bump_on_cancel_or_rollback` advances the monotonic `current_generation` and
  appends a tombstone epoch.
- `validate_commit` performs commit-point CAS validation, voiding stale writes
  with an auditable `stale_generation` receipt.
- `record_cycle_outcome` advances `runs_liveness` and separates `fenced_empty`
  cycles from genuinely `quiet` cycles.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class ConsolidationRunLease:
    """Generation token issued to a micro-sleep consolidation run at start."""

    tenant_id: str
    run_id: str
    generation: int
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class StaleGenerationReceipt:
    """Receipt emitted when a stale consolidation commit is voided at the write sink."""

    receipt_id: str
    tenant_id: str
    run_id: str
    attempted_generation: int
    current_generation: int
    voided_operation: str
    reason: str = "stale_generation"
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "run_id": self.run_id,
            "attempted_generation": self.attempted_generation,
            "current_generation": self.current_generation,
            "voided_operation": self.voided_operation,
            "reason": self.reason,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class CycleLivenessRecord:
    """Liveness heartbeat distinguishing `committed`, `fenced_empty`, and `quiet` cycles."""

    tenant_id: str
    run_id: str
    generation: int
    committed_writes: int
    voided_writes: int
    cycle_state: str
    liveness_token: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "run_id": self.run_id,
            "generation": self.generation,
            "committed_writes": self.committed_writes,
            "voided_writes": self.voided_writes,
            "cycle_state": self.cycle_state,
            "liveness_token": self.liveness_token,
            "timestamp": self.timestamp.isoformat(),
        }


class ConsolidationGenerationFence:
    """Monotonic generation fence enforcing CAS at consolidation commit points."""

    def __init__(self, *, initial_generation: int = 1) -> None:
        self._lock = threading.RLock()
        self._initial = max(1, int(initial_generation))
        self._generations: dict[str, int] = {}
        self._runs_liveness: dict[str, int] = {}
        self._consecutive_quiet: dict[str, int] = {}
        self._tombstone_epochs: list[dict[str, Any]] = []
        self._stale_receipts: list[StaleGenerationReceipt] = []
        self._cycle_history: list[CycleLivenessRecord] = []

    def current_generation(self, tenant_id: str = "global") -> int:
        """Return current monotonic generation for `tenant_id`."""
        with self._lock:
            return self._generations.setdefault(tenant_id or "global", self._initial)

    def runs_liveness(self, tenant_id: str = "global") -> int:
        """Return monotonic `runs_liveness` heartbeat counter for `tenant_id`."""
        with self._lock:
            return self._runs_liveness.get(tenant_id or "global", 0)

    def begin_run(
        self,
        tenant_id: str = "global",
        *,
        run_id: str | None = None,
    ) -> ConsolidationRunLease:
        """Acquire a generation-stamped lease for a new consolidation run."""
        t_key = tenant_id or "global"
        with self._lock:
            gen = self._generations.setdefault(t_key, self._initial)
            return ConsolidationRunLease(
                tenant_id=t_key,
                run_id=run_id or f"crun-{uuid4().hex[:10]}",
                generation=gen,
            )

    def bump_on_cancel_or_rollback(
        self,
        tenant_id: str = "global",
        *,
        reason: str = "cancelled_or_rolled_back",
        cancelled_run_id: str = "",
    ) -> int:
        """Advance `current_generation` and record tombstone epoch to fence queued stale writes."""
        t_key = tenant_id or "global"
        with self._lock:
            prev = self._generations.setdefault(t_key, self._initial)
            nxt = prev + 1
            self._generations[t_key] = nxt
            self._tombstone_epochs.append(
                {
                    "tenant_id": t_key,
                    "fenced_generation": prev,
                    "new_generation": nxt,
                    "cancelled_run_id": cancelled_run_id,
                    "reason": reason,
                    "fenced_at": datetime.now(UTC).isoformat(),
                }
            )
            return nxt

    def validate_commit(
        self,
        tenant_id: str,
        run_generation: int,
        *,
        run_id: str = "",
        operation: str = "semantic_promotion",
    ) -> tuple[bool, StaleGenerationReceipt | None]:
        """CAS predicate checked at the commit sink; voids writes when generation drifted."""
        t_key = tenant_id or "global"
        with self._lock:
            cur = self._generations.setdefault(t_key, self._initial)
            if int(run_generation) == cur:
                return True, None
            receipt = StaleGenerationReceipt(
                receipt_id=f"sgen-{uuid4().hex[:10]}",
                tenant_id=t_key,
                run_id=run_id or "unknown_run",
                attempted_generation=int(run_generation),
                current_generation=cur,
                voided_operation=operation,
            )
            self._stale_receipts.append(receipt)
            return False, receipt

    def record_cycle_outcome(
        self,
        tenant_id: str,
        *,
        run_id: str,
        run_generation: int,
        committed_writes: int,
        voided_writes: int = 0,
    ) -> CycleLivenessRecord:
        """Advance `runs_liveness` and classify cycle as `committed`, `fenced_empty`, or `quiet`."""
        t_key = tenant_id or "global"
        with self._lock:
            cur = self._generations.setdefault(t_key, self._initial)
            next_token = self._runs_liveness.get(t_key, 0) + 1
            self._runs_liveness[t_key] = next_token

            if committed_writes > 0:
                state = "committed"
                self._consecutive_quiet[t_key] = 0
            elif voided_writes > 0 or int(run_generation) != cur:
                state = "fenced_empty"
                self._consecutive_quiet[t_key] = 0
            else:
                state = "quiet"
                self._consecutive_quiet[t_key] = self._consecutive_quiet.get(t_key, 0) + 1

            rec = CycleLivenessRecord(
                tenant_id=t_key,
                run_id=run_id,
                generation=int(run_generation),
                committed_writes=committed_writes,
                voided_writes=voided_writes,
                cycle_state=state,
                liveness_token=next_token,
            )
            self._cycle_history.append(rec)
            return rec

    def liveness_report(self, tenant_id: str = "global") -> dict[str, Any]:
        """Return generation epoch, liveness heartbeat, and fenced-vs-quiet telemetry."""
        t_key = tenant_id or "global"
        with self._lock:
            cur = self._generations.setdefault(t_key, self._initial)
            t_cycles = [c for c in self._cycle_history if c.tenant_id == t_key]
            t_receipts = [r.to_dict() for r in self._stale_receipts if r.tenant_id == t_key]
            t_epochs = [e for e in self._tombstone_epochs if e["tenant_id"] == t_key]
            return {
                "tenant_id": t_key,
                "current_generation": cur,
                "runs_liveness": self._runs_liveness.get(t_key, 0),
                "consecutive_quiet_cycles": self._consecutive_quiet.get(t_key, 0),
                "last_cycle_state": t_cycles[-1].cycle_state if t_cycles else "never_run",
                "stale_receipts_count": len(t_receipts),
                "stale_receipts": t_receipts,
                "tombstone_epochs": t_epochs,
            }


__all__ = [
    "ConsolidationGenerationFence",
    "ConsolidationRunLease",
    "CycleLivenessRecord",
    "StaleGenerationReceipt",
]
