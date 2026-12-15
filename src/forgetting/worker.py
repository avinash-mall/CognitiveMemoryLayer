"""Forgetting worker."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from ..consolidation.liveness_expiry import (
    STATE_HEALTHY,
    STATE_IDLE,
    StreamLivenessMonitor,
)
from ..core.enums import MemoryStatus, MemoryType
from ..storage.base import MemoryStoreBase
from ..utils.llm import LLMClient
from ..utils.logging_config import get_logger
from .actions import (
    ForgettingAction,
    ForgettingOperation,
    ForgettingPolicyEngine,
    ForgettingResult,
)
from .executor import ForgettingExecutor
from .interference import InterferenceDetector, InterferenceResult
from .scorer import RelevanceScorer, ScorerConfig

logger = get_logger(__name__)


@dataclass
class ForgettingReport:
    """Report from a forgetting run."""

    tenant_id: str
    user_id: str
    started_at: datetime
    completed_at: datetime
    memories_scanned: int
    memories_scored: int
    result: ForgettingResult
    duplicates_found: int = 0
    duplicates_resolved: int = 0
    elapsed_seconds: float = 0.0


class ForgettingWorker:
    """Orchestrates the active forgetting process."""

    def __init__(
        self,
        store: MemoryStoreBase,
        scorer_config: ScorerConfig | None = None,
        archive_store: MemoryStoreBase | None = None,
        compression_llm_client: LLMClient | None = None,
        compression_max_chars: int = 100,
        liveness_monitor: StreamLivenessMonitor | None = None,
        liveness_ttl_seconds: float = 900.0,
    ) -> None:
        self.store = store
        self.scorer = RelevanceScorer(scorer_config)
        self.policy = ForgettingPolicyEngine(
            compression_max_chars=compression_max_chars,
        )
        self.executor = ForgettingExecutor(
            store,
            archive_store,
            compression_llm_client=compression_llm_client,
            compression_max_chars=compression_max_chars,
        )
        self.interference = InterferenceDetector()
        self.runs_completed = 0
        self.worker_id = f"forgetting-{id(self):x}"
        self.liveness_stream_id = "forgetting_worker"
        self.liveness_monitor = liveness_monitor or StreamLivenessMonitor(
            default_ttl_seconds=liveness_ttl_seconds
        )
        self.liveness_monitor.register_stream(
            self.liveness_stream_id,
            self.worker_id,
            initial_state=STATE_IDLE,
            ttl_seconds=liveness_ttl_seconds,
            progress_detail="initialized",
        )

    def liveness_status(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Resolve expiring stream liveness status (degrades to ``stale_unknown`` on stall)."""
        return self.liveness_monitor.read_status(self.liveness_stream_id, now=now).to_dict()

    @property
    def status(self) -> dict[str, Any]:
        return {
            "runs_completed": self.runs_completed,
            "liveness": self.liveness_status(),
        }

    async def run_forgetting(
        self,
        tenant_id: str,
        user_id: str,
        max_memories: int = 5000,
        dry_run: bool = False,
        coverage_attestation: dict[str, Any] | None = None,
        only_consolidated_older_than_days: int | None = None,
    ) -> ForgettingReport:
        """Run forgetting process for a user."""
        started = datetime.now(UTC)
        self.liveness_monitor.renew(
            self.liveness_stream_id,
            caller_worker_id=self.worker_id,
            state=STATE_HEALTHY,
            progress_detail=f"running_forgetting:{tenant_id}",
            now=started,
        )
        memories = await self.store.scan(
            tenant_id,
            filters={"status": MemoryStatus.ACTIVE.value},
            limit=max_memories,
        )

        if only_consolidated_older_than_days is not None and memories:
            exempt_ephemeral = {MemoryType.SCRATCH.value, MemoryType.TASK_STATE.value}
            filtered_memories = []
            for mem in memories:
                m_type = mem.type.value if hasattr(mem.type, "value") else str(mem.type)
                if m_type in exempt_ephemeral:
                    filtered_memories.append(mem)
                    continue
                meta = mem.metadata if isinstance(mem.metadata, dict) else {}
                is_consolidated = bool(meta.get("consolidated") or meta.get("window_consolidated"))
                if not is_consolidated:
                    continue
                ts = mem.timestamp
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                age_days = (started - ts).total_seconds() / 86400.0
                if age_days >= only_consolidated_older_than_days:
                    filtered_memories.append(mem)
            memories = filtered_memories

        if not memories:
            done_empty = datetime.now(UTC)
            self.runs_completed += 1
            self.liveness_monitor.renew(
                self.liveness_stream_id,
                caller_worker_id=self.worker_id,
                state=STATE_IDLE,
                progress_detail=f"idle_no_memories:{tenant_id}",
                now=done_empty,
            )
            return ForgettingReport(
                tenant_id=tenant_id,
                user_id=user_id,
                started_at=started,
                completed_at=done_empty,
                memories_scanned=0,
                memories_scored=0,
                result=ForgettingResult(0, 0),
            )

        dep_counts = await self._get_dependency_counts(tenant_id, memories)
        scores = self.scorer.score_batch(memories, dep_counts)
        operations = self.policy.plan_operations(scores)

        duplicates = self.interference.detect_duplicates(memories)
        mem_types_by_id = {
            str(m.id): (m.type.value if hasattr(m.type, "value") else str(m.type)) for m in memories
        }
        anomaly_ids = {
            str(m.id)
            for m in memories
            if isinstance(m.metadata, dict)
            and (
                m.metadata.get("anomaly_lane")
                or m.metadata.get("anomaly_flag")
                or m.metadata.get("exception_flag")
            )
        }
        dup_operations = self._plan_duplicate_resolution(
            duplicates, mem_types_by_id=mem_types_by_id, exempt_ids=anomaly_ids
        )
        operations.extend(dup_operations)

        result = await self.executor.execute(
            operations,
            dry_run=dry_run,
            coverage_attestation=coverage_attestation,
        )
        completed = datetime.now(UTC)
        self.runs_completed += 1
        self.liveness_monitor.renew(
            self.liveness_stream_id,
            caller_worker_id=self.worker_id,
            state=STATE_HEALTHY,
            progress_detail=f"completed:{tenant_id}:scanned={len(memories)}",
            now=completed,
        )

        return ForgettingReport(
            tenant_id=tenant_id,
            user_id=user_id,
            started_at=started,
            completed_at=completed,
            memories_scanned=len(memories),
            memories_scored=len(scores),
            result=result,
            duplicates_found=len(duplicates),
            duplicates_resolved=len(dup_operations),
            elapsed_seconds=(completed - started).total_seconds(),
        )

    async def _get_dependency_counts(
        self,
        tenant_id: str,
        memories: list,
    ) -> dict[str, int]:
        """Count how many other memories reference each memory.

        Prefers a single DB aggregation query (O(1) round-trips) when
        available, falling back to the O(n²) Python loop for stores that
        don't support ``bulk_dependency_counts``.
        """
        memory_ids = [str(m.id) for m in memories]

        # Phase 4.1: DB-side aggregation
        if hasattr(self.store, "bulk_dependency_counts"):
            try:
                return await self.store.bulk_dependency_counts(tenant_id, memory_ids)
            except Exception:
                logger.warning("bulk_dependency_counts_fallback", exc_info=True)

        # Fallback: O(n²) Python loop (original implementation)
        counts: dict[str, int] = {}
        for mem in memories:
            mem_id = str(mem.id)
            counts[mem_id] = 0
            for other in memories:
                if other.id == mem.id:
                    continue
                if other.supersedes_id and str(other.supersedes_id) == mem_id:
                    counts[mem_id] += 1
                refs = (other.metadata or {}).get("evidence_refs", [])
                if mem_id in refs:
                    counts[mem_id] += 1
        return counts

    def _plan_duplicate_resolution(
        self,
        duplicates: list[InterferenceResult],
        *,
        mem_types_by_id: dict[str, str] | None = None,
        exempt_ids: set[str] | None = None,
    ) -> list[ForgettingOperation]:
        """Plan operations to resolve duplicates (keep one, delete other)."""
        operations: list[ForgettingOperation] = []
        resolved_ids: set[str] = set()
        protected = self.scorer._PROTECTED_TYPES

        for dup in duplicates:
            if dup.memory_id in resolved_ids or dup.interfering_memory_id in resolved_ids:
                continue
            if dup.keep_id:
                to_delete = (
                    dup.interfering_memory_id if dup.keep_id == dup.memory_id else dup.memory_id
                )
            else:
                to_delete = dup.interfering_memory_id
            if (mem_types_by_id and mem_types_by_id.get(str(to_delete)) in protected) or (
                exempt_ids and str(to_delete) in exempt_ids
            ):
                continue
            operations.append(
                ForgettingOperation(
                    action=ForgettingAction.DELETE,
                    memory_id=UUID(to_delete),
                    reason=f"Duplicate of {dup.memory_id if to_delete == dup.interfering_memory_id else dup.interfering_memory_id}",
                )
            )
            resolved_ids.add(to_delete)
        return operations
