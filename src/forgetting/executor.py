"""Execution of forgetting operations on the memory store."""

import inspect
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from ..consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from ..core.enums import MemorySource, MemoryStatus
from ..core.schemas import MemoryRecord, MemoryRecordCreate, Provenance
from ..storage.base import MemoryStoreBase
from ..utils.llm import LLMClient
from .actions import ForgettingAction, ForgettingOperation, ForgettingResult
from .compression import summarize_for_compression

_DESTRUCTIVE_ACTIONS = frozenset(
    {
        ForgettingAction.DELETE,
        ForgettingAction.ARCHIVE,
        ForgettingAction.SILENCE,
        ForgettingAction.COMPRESS,
    }
)


def verify_destruction_coverage(
    coverage_attestation: dict[str, Any] | None,
    *,
    max_staleness_seconds: int = 300,
) -> tuple[bool, str]:
    """Verify freshness and completeness of a serve-path coverage attestation."""
    if coverage_attestation is None:
        return (True, "")
    if not isinstance(coverage_attestation, dict):
        return (False, "incomplete_or_unverified_coverage")
    run_id = str(coverage_attestation.get("run_id") or "").strip()
    probe_ts_raw = coverage_attestation.get("probe_ts")
    scope_hash = str(coverage_attestation.get("scope_hash") or "").strip()
    is_complete = coverage_attestation.get("is_complete_view")
    coverage_ok = is_complete is True or (
        coverage_attestation.get("coverage") == "full" and is_complete is not False
    )
    if not run_id or not probe_ts_raw or not scope_hash or not coverage_ok:
        return (False, "incomplete_or_unverified_coverage")
    try:
        if isinstance(probe_ts_raw, datetime):
            probe_dt = probe_ts_raw
        else:
            raw_s = str(probe_ts_raw).strip()
            if raw_s.endswith("Z"):
                raw_s = raw_s[:-1] + "+00:00"
            probe_dt = datetime.fromisoformat(raw_s)
        if probe_dt.tzinfo is None:
            probe_dt = probe_dt.replace(tzinfo=UTC)
    except (ValueError, TypeError):
        return (False, "stale_coverage_window")

    age_s = (datetime.now(UTC) - probe_dt).total_seconds()
    if age_s > max_staleness_seconds or age_s < -60:
        return (False, "stale_coverage_window")
    return (True, "")


class ForgettingExecutor:
    """Executes forgetting operations on the memory store."""

    def __init__(
        self,
        store: MemoryStoreBase,
        archive_store: MemoryStoreBase | None = None,
        compression_llm_client: LLMClient | None = None,
        compression_max_chars: int = 100,
        regrowth_ledger: Any | None = None,
        falsification_ledger: Any | None = None,
    ) -> None:
        self.store = store
        self.archive_store = archive_store
        self.compression_llm_client = compression_llm_client
        self.compression_max_chars = compression_max_chars
        self.regrowth_ledger = regrowth_ledger
        self.falsification_ledger = falsification_ledger
        self._last_skip_reason: str | None = None

    async def _count_references_to(self, memory_id: UUID) -> int:
        """Return cross-store dependency count for ``memory_id`` when supported by ``self.store``."""
        count_fn = getattr(self.store, "count_references_to", None)
        if not callable(count_fn):
            return 0
        if inspect.iscoroutinefunction(count_fn):
            return int((await count_fn(memory_id)) or 0)
        res = count_fn(memory_id)
        if inspect.isawaitable(res):
            return int((await res) or 0)
        if isinstance(res, int):
            return res
        return 0

    def _record_falsification_tombstone(
        self,
        record: MemoryRecord,
        op: ForgettingOperation,
    ) -> None:
        """Record bounded pre-prune sketch in falsification ledger when attached."""
        if self.falsification_ledger is None:
            return
        self.falsification_ledger.record_pruned(
            record.tenant_id,
            str(record.id),
            record.text,
            action=op.action.value,
            namespace=record.namespace or "",
            prune_reason=op.reason or f"active_forgetting_{op.action.value}",
            prune_score_snapshot=op.relevance_score,
            embedding=record.embedding,
        )

    async def execute(
        self,
        operations: list[ForgettingOperation],
        dry_run: bool = False,
        *,
        coverage_attestation: dict[str, Any] | None = None,
        max_coverage_staleness_seconds: int = 300,
    ) -> ForgettingResult:
        """Execute forgetting operations. If dry_run, only count, no writes."""
        result = ForgettingResult(
            operations_planned=len(operations),
            operations_applied=0,
        )
        cov_ok, cov_reason = verify_destruction_coverage(
            coverage_attestation, max_staleness_seconds=max_coverage_staleness_seconds
        )

        for op in operations:
            try:
                if op.action == ForgettingAction.KEEP:
                    result.kept += 1
                    continue

                if not cov_ok and op.action in _DESTRUCTIVE_ACTIONS:
                    result.skipped_uncovered += 1
                    receipt = self._build_receipt(op, dry_run=dry_run)
                    receipt["skipped"] = True
                    receipt["skip_reason"] = cov_reason
                    result.eviction_receipts.append(receipt)
                    continue

                if dry_run:
                    self._count_action(result, op.action)
                    result.operations_applied += 1
                    result.eviction_receipts.append(self._build_receipt(op, dry_run=True))
                    continue

                success, skip_reason = await self._execute_operation(op)
                if success:
                    self._count_action(result, op.action)
                    result.operations_applied += 1
                    result.eviction_receipts.append(self._build_receipt(op, dry_run=False))
                else:
                    if skip_reason and hasattr(result, "operations_skipped"):
                        result.operations_skipped += 1
                    msg = skip_reason or f"Failed to execute {op.action} on {op.memory_id}"
                    if result.errors is not None:
                        result.errors.append(msg)
            except Exception as e:
                if result.errors is not None:
                    result.errors.append(f"Error executing {op.action} on {op.memory_id}: {e}")

        return result

    async def _execute_operation(self, op: ForgettingOperation) -> tuple[bool, str | None]:
        """Execute a single operation. Returns (success, skip_reason)."""
        self._last_skip_reason = None
        if op.action == ForgettingAction.DECAY:
            ok = await self._execute_decay(op)
            return (ok, None)
        if op.action == ForgettingAction.SILENCE:
            ok = await self._execute_silence(op)
            return (ok, None if ok else self._last_skip_reason)
        if op.action == ForgettingAction.COMPRESS:
            ok = await self._execute_compress(op)
            return (ok, None if ok else self._last_skip_reason)
        if op.action == ForgettingAction.ARCHIVE:
            ok = await self._execute_archive(op)
            return (ok, None if ok else self._last_skip_reason)
        if op.action == ForgettingAction.DELETE:
            return await self._execute_delete(op)
        return (False, None)

    async def _execute_decay(self, op: ForgettingOperation) -> bool:
        """Reduce confidence of a memory. BUG-05: merge metadata."""
        if op.new_confidence is None:
            return False
        record = await self.store.get_by_id(op.memory_id)
        if not record:
            return False
        merged_meta = {
            **(record.metadata or {}),
            "last_decay": datetime.now(UTC).isoformat(),
        }
        patch: dict[str, object] = {"confidence": op.new_confidence, "metadata": merged_meta}
        result = await self.store.update(op.memory_id, patch, increment_version=False)
        return result is not None

    async def _execute_silence(self, op: ForgettingOperation) -> bool:
        """Mark memory as silent (hard to retrieve). BUG-05: merge metadata."""
        ref_count = await self._count_references_to(op.memory_id)
        if ref_count > 0:
            self._last_skip_reason = f"Skipped silence {op.memory_id}: {ref_count} dependency(ies)"
            return False
        record = await self.store.get_by_id(op.memory_id)
        if not record:
            return False
        merged_meta = {
            **(record.metadata or {}),
            "silenced_at": datetime.now(UTC).isoformat(),
        }
        patch: dict[str, object] = {"status": MemoryStatus.SILENT.value, "metadata": merged_meta}
        result = await self.store.update(op.memory_id, patch)
        if result is not None:
            self._record_falsification_tombstone(record, op)
        return result is not None

    async def _execute_compress(self, op: ForgettingOperation) -> bool:
        """Compress memory to gist-only text via summarizer API/LLM fallback."""
        ref_count = await self._count_references_to(op.memory_id)
        if ref_count > 0:
            self._last_skip_reason = f"Skipped compress {op.memory_id}: {ref_count} dependency(ies)"
            return False
        record = await self.store.get_by_id(op.memory_id)
        if not record:
            return False
        if op.compressed_text:
            compressed = op.compressed_text
        elif len(record.text) > self.compression_max_chars:
            compressed = await summarize_for_compression(
                record.text,
                max_chars=self.compression_max_chars,
                llm_client=self.compression_llm_client,
            )
        else:
            compressed = record.text[: self.compression_max_chars]

        meta = dict(record.metadata or {})
        prev_lineage = meta.get("compaction_lineage")
        prev_gen = int(prev_lineage.get("generation", 0)) if isinstance(prev_lineage, dict) else 0
        fidelity = evaluate_compaction_fidelity(
            [record.text],
            compressed,
            source_ids=[str(record.id)],
            source_confidences=[record.confidence],
            source_metadata=[meta],
            base_target_confidence=record.confidence,
            transform_type="forgetting_compress",
            generation=prev_gen + 1,
        )
        meta["compressed_at"] = datetime.now(UTC).isoformat()
        meta["original_length"] = len(record.text)
        meta["compaction_lineage"] = fidelity["compaction_lineage"]
        meta["loss_profile"] = fidelity["loss_profile"]
        meta["advisory_only"] = fidelity["advisory_only"]
        meta["confidence_ceiling"] = fidelity["confidence_ceiling"]
        meta["preserved_decision_spans"] = fidelity["preserved_decision_spans"]
        meta["fidelity_watermark"] = fidelity["fidelity_watermark"]
        meta["claim_pointers"] = fidelity["claim_pointers"]
        meta["source_content_hashes"] = fidelity["source_content_hashes"]
        meta["inherited_modality"] = fidelity["inherited_modality"]
        if fidelity.get("conflation_stubs"):
            meta["conflation_stubs"] = fidelity["conflation_stubs"]
        if fidelity.get("cost_anchors"):
            meta["cost_anchors"] = fidelity["cost_anchors"]
        if fidelity.get("cost_stripped"):
            meta["cost_stripped"] = True
        if fidelity.get("provenance_kind") == "reconstructed":
            meta["provenance_kind"] = "reconstructed"
        patch: dict[str, object] = {
            "text": compressed,
            "status": MemoryStatus.COMPRESSED.value,
            "embedding": None,
            "entities": [],
            "relations": [],
            "metadata": meta,
        }
        if fidelity["advisory_only"]:
            patch["confidence"] = fidelity["confidence_ceiling"]
        result = await self.store.update(op.memory_id, patch)
        if result is not None:
            self._record_falsification_tombstone(record, op)
        return result is not None

    @staticmethod
    def _build_receipt(op: ForgettingOperation, *, dry_run: bool) -> dict[str, object]:
        return {
            "memory_id": str(op.memory_id),
            "action": op.action.value,
            "role": op.role,
            "relevance_score": round(op.relevance_score, 4),
            "reason": op.reason,
            "dry_run": dry_run,
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def _record_to_create_schema(self, record: MemoryRecord) -> MemoryRecordCreate:
        """Convert MemoryRecord to MemoryRecordCreate for archive upsert.

        All fields required by MemoryRecordCreate are copied, including provenance.
        Used as the single code path when archive_store is set (no data loss).
        """
        provenance = record.provenance
        if provenance is None:
            provenance = Provenance(source=MemorySource.AGENT_INFERRED)
        return MemoryRecordCreate(
            tenant_id=record.tenant_id,
            context_tags=record.context_tags or [],
            source_session_id=record.source_session_id,
            agent_id=record.agent_id,
            namespace=record.namespace,
            type=record.type,
            text=record.text,
            key=record.key,
            embedding=record.embedding,
            entities=record.entities,
            relations=record.relations,
            metadata=record.metadata or {},
            timestamp=record.timestamp,
            confidence=record.confidence,
            importance=record.importance,
            provenance=provenance,
        )

    async def _execute_archive(self, op: ForgettingOperation) -> bool:
        """Move to archive store or mark archived. BUG-04: two-phase for atomicity."""
        ref_count = await self._count_references_to(op.memory_id)
        if ref_count > 0:
            self._last_skip_reason = f"Skipped archive {op.memory_id}: {ref_count} dependency(ies)"
            return False
        record = await self.store.get_by_id(op.memory_id)
        if not record:
            return False
        now_iso = datetime.now(UTC).isoformat()
        merged_meta = {**(record.metadata or {}), "archived_at": now_iso}

        if not self.archive_store:
            patch = {
                "status": MemoryStatus.ARCHIVED.value,
                "metadata": merged_meta,
            }
            result = await self.store.update(op.memory_id, patch)
            if result is not None:
                self._record_falsification_tombstone(record, op)
                if self.regrowth_ledger is not None:
                    self.regrowth_ledger.record_deletion(
                        record.tenant_id,
                        record.text,
                        memory_id=str(record.id),
                        namespace=record.namespace or "",
                        op="archive",
                        rationale=op.reason or "active_forgetting_archive",
                    )
            return result is not None

        # Phase 1: mark ARCHIVED in primary so failure after this doesn't lose data
        await self.store.update(
            op.memory_id,
            {"status": MemoryStatus.ARCHIVED.value, "metadata": merged_meta},
        )
        # Phase 2: copy to archive
        await self.archive_store.upsert(self._record_to_create_schema(record))
        # Phase 3: hard delete from primary
        await self.store.delete(op.memory_id, hard=True)
        self._record_falsification_tombstone(record, op)
        if self.regrowth_ledger is not None:
            self.regrowth_ledger.record_deletion(
                record.tenant_id,
                record.text,
                memory_id=str(record.id),
                namespace=record.namespace or "",
                op="archive",
                rationale=op.reason or "active_forgetting_archive",
            )
        return True

    async def _execute_delete(self, op: ForgettingOperation) -> tuple[bool, str | None]:
        """Soft-delete memory from store; skip if other memories reference it."""
        ref_count = await self.store.count_references_to(op.memory_id)
        if ref_count > 0:
            return (
                False,
                f"Skipped delete {op.memory_id}: {ref_count} dependency(ies)",
            )
        need_prior = self.regrowth_ledger is not None or self.falsification_ledger is not None
        prior_rec = await self.store.get_by_id(op.memory_id) if need_prior else None
        ok = await self.store.delete(op.memory_id, hard=False)
        if ok and prior_rec is not None:
            self._record_falsification_tombstone(prior_rec, op)
            if self.regrowth_ledger is not None:
                self.regrowth_ledger.record_deletion(
                    prior_rec.tenant_id,
                    prior_rec.text,
                    memory_id=str(prior_rec.id),
                    namespace=prior_rec.namespace or "",
                    op="delete",
                    rationale=op.reason or "active_forgetting_delete",
                )
        return (ok, None)

    def _count_action(self, result: ForgettingResult, action: ForgettingAction) -> None:
        """Increment counter for action type."""
        if action == ForgettingAction.KEEP:
            result.kept += 1
        elif action == ForgettingAction.DECAY:
            result.decayed += 1
        elif action == ForgettingAction.SILENCE:
            result.silenced += 1
        elif action == ForgettingAction.COMPRESS:
            result.compressed += 1
        elif action == ForgettingAction.ARCHIVE:
            result.archived += 1
        elif action == ForgettingAction.DELETE:
            result.deleted += 1
