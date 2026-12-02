"""Reconsolidation orchestrator service."""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..core.enums import MemoryType, OperationType
from ..core.schemas import MemoryRecord
from ..storage.base import MemoryStoreBase
from ..utils.logging_config import get_logger
from .belief_revision import RevisionOperation, RevisionPlan, RevisionStrategy
from .conflict_detector import ConflictDetector
from .labile_tracker import LabileStateTracker

logger = get_logger(__name__)


@dataclass
class ReconsolidationResult:
    """Result of reconsolidation process."""

    turn_id: str
    memories_processed: int
    operations_applied: list[dict[str, Any]]
    conflicts_found: int
    elapsed_ms: float


class ReconsolidationService:
    """
    Orchestrates the full reconsolidation process.

    Flow:
    1. Mark retrieved memories as labile
    2. Extract new facts from user message + response
    3. Detect conflicts between new facts and labile memories
    4. Plan and apply revisions
    5. Release memories from labile state
    """

    def __init__(
        self,
        memory_store: MemoryStoreBase,
        llm_client: Any | None = None,
        fact_extractor: Any | None = None,
        redis_client: Any | None = None,
        embedding_client: Any | None = None,
        neocortical_store: Any | None = None,
    ):
        self.store = memory_store
        self.labile_tracker = LabileStateTracker(redis_client=redis_client)
        self.conflict_detector = ConflictDetector(llm_client)
        from .belief_revision import BeliefRevisionEngine

        self.revision_engine = BeliefRevisionEngine()
        self.fact_extractor = fact_extractor
        self.embedding_client = embedding_client
        self.neocortical_store = neocortical_store

    # Maximum memories to run LLM conflict detection against per new fact.
    # Memories are ranked by word-overlap similarity to the new fact before
    # the cap is applied, so the most likely conflicts are always checked.
    _CONFLICT_TOP_K: int = 5  # Comparison window size for conflict detection

    @staticmethod
    def _word_overlap(a: str, b: str) -> float:
        """Jaccard word-overlap between two strings (case-insensitive)."""
        wa = set(a.lower().split())
        wb = set(b.lower().split())
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / len(wa | wb)

    @staticmethod
    def _extract_constraint_meta(record: MemoryRecord) -> dict[str, Any] | None:
        """Extract the first constraint metadata dict from a memory record."""
        meta = record.metadata if isinstance(record.metadata, dict) else {}
        constraints = meta.get("constraints", [])
        if constraints and isinstance(constraints, list) and isinstance(constraints[0], dict):
            return constraints[0]
        return None

    @staticmethod
    def _same_constraint_type(mem: MemoryRecord, target_meta: dict[str, Any]) -> bool:
        """Check if a memory's constraint type matches the target metadata."""
        meta = mem.metadata if isinstance(mem.metadata, dict) else {}
        constraints = meta.get("constraints", [])
        if not constraints or not isinstance(constraints, list):
            return False
        for c in constraints:
            if isinstance(c, dict) and c.get("constraint_type") == target_meta.get(
                "constraint_type"
            ):
                return True
        return False

    def _top_k_similar_memories(
        self,
        fact_text: str,
        memories: list[MemoryRecord],
        k: int,
        *,
        new_record: MemoryRecord | None = None,
    ) -> list[MemoryRecord]:
        """Return the k memories most similar to fact_text.

        When ``new_record`` carries constraint metadata, same-type constraints
        are prioritised so that type-matched conflicts are detected first.
        """
        if len(memories) <= k:
            return memories

        new_meta = self._extract_constraint_meta(new_record) if new_record else None
        if new_meta:
            same_type = [m for m in memories if self._same_constraint_type(m, new_meta)]
            other = [m for m in memories if m not in same_type]
            candidates = same_type[:k]
            if len(candidates) < k:
                candidates.extend(other[: k - len(candidates)])
            return candidates

        # Jaccard word-overlap ranking
        scored = sorted(
            memories,
            key=lambda m: self._word_overlap(fact_text, m.text),
            reverse=True,
        )
        return scored[:k]

    async def process_turn(
        self,
        tenant_id: str,
        scope_id: str,
        turn_id: str,
        user_message: str,
        assistant_response: str,
        retrieved_memories: list[MemoryRecord],
    ) -> ReconsolidationResult:
        """Process a conversation turn for reconsolidation.

        To avoid O(N_facts x N_memories) LLM calls, each new fact is compared
        only against the top-_CONFLICT_TOP_K most text-similar memories.
        """
        start = datetime.now(UTC)
        operations_applied: list[dict[str, Any]] = []
        conflicts_found = 0

        if retrieved_memories:
            await self.labile_tracker.mark_labile(
                tenant_id,
                scope_id,
                turn_id,
                memory_ids=[m.id for m in retrieved_memories],
                query=user_message,
                retrieved_texts=[m.text for m in retrieved_memories],
                relevance_scores=[m.metadata.get("_similarity", 0.5) for m in retrieved_memories],
                confidences=[m.confidence for m in retrieved_memories],
            )
            await self._set_db_labile([m.id for m in retrieved_memories], True)

        new_facts = await self._extract_new_facts(user_message, assistant_response)

        if not new_facts:
            await self.labile_tracker.release_labile(tenant_id, scope_id, turn_id)
            if retrieved_memories:
                await self._set_db_labile([m.id for m in retrieved_memories], False)
            elapsed = (datetime.now(UTC) - start).total_seconds() * 1000
            return ReconsolidationResult(
                turn_id=turn_id,
                memories_processed=len(retrieved_memories),
                operations_applied=[],
                conflicts_found=0,
                elapsed_ms=elapsed,
            )

        for new_fact in new_facts:
            new_record = self._fact_to_lightweight_record(new_fact)
            candidate_memories = self._top_k_similar_memories(
                new_fact["text"],
                retrieved_memories,
                self._CONFLICT_TOP_K,
                new_record=new_record,
            )
            for memory in candidate_memories:
                conflict = await self.conflict_detector.detect(
                    memory,
                    new_fact["text"],
                    new_memory=new_record,
                )
                if conflict.conflict_type.value != "none":
                    conflicts_found += 1

                fact_type = new_fact.get("type", "episodic_event")
                try:
                    mem_type = MemoryType(fact_type)
                except ValueError:
                    mem_type = MemoryType.EPISODIC_EVENT

                plan: RevisionPlan = self.revision_engine.plan_revision(
                    conflict=conflict,
                    old_memory=memory,
                    new_info_type=mem_type,
                    tenant_id=tenant_id,
                    evidence_id=turn_id,
                )

                plan_old_id: str | None = None
                plan_new_id: str | None = None
                for op in plan.operations:
                    if (
                        conflict.conflict_type.value != "none"
                        and op.op_type == OperationType.ADD
                        and op.new_record is not None
                    ):
                        meta = dict(op.new_record.metadata or {})
                        meta["belief_evolution"] = {
                            "previous_memory_id": str(memory.id),
                            "previous_belief": memory.text,
                            "updated_belief": op.new_record.text,
                            "conflict_type": conflict.conflict_type.value,
                            "revised_at": datetime.now(UTC).isoformat(),
                        }
                        op.new_record.metadata = meta
                    success, new_id = await self._apply_operation(op)
                    entry: dict[str, Any] = {
                        "operation": op.op_type.value,
                        "target_id": str(op.target_id) if op.target_id else None,
                        "reason": op.reason,
                        "success": success,
                    }
                    if new_id:
                        entry["new_memory_id"] = new_id
                        plan_new_id = new_id
                    if op.op_type in (OperationType.UPDATE, OperationType.DELETE) and op.target_id:
                        plan_old_id = str(op.target_id)
                    operations_applied.append(entry)

                if plan.strategy == RevisionStrategy.TIME_SLICE and plan_old_id and plan_new_id:
                    await self._backpatch_lineage_id(plan_old_id, plan_new_id)
                    await self._sync_neocortical_revision(
                        tenant_id=tenant_id,
                        old_memory=memory,
                        new_memory_id=plan_new_id,
                        new_statement=conflict.new_statement,
                        relation_type="SUPERSEDES",
                        reason=conflict.conflict_type.value,
                    )
                elif (
                    plan.strategy == RevisionStrategy.ADD_HYPOTHESIS
                    and conflict.conflict_type.value != "none"
                    and plan_new_id
                ):
                    await self._sync_neocortical_revision(
                        tenant_id=tenant_id,
                        old_memory=memory,
                        new_memory_id=plan_new_id,
                        new_statement=conflict.new_statement,
                        relation_type="CONTRADICTS",
                        reason=conflict.conflict_type.value,
                    )

        await self.labile_tracker.release_labile(tenant_id, scope_id, turn_id)
        if retrieved_memories:
            await self._set_db_labile([m.id for m in retrieved_memories], False)
        elapsed = (datetime.now(UTC) - start).total_seconds() * 1000

        return ReconsolidationResult(
            turn_id=turn_id,
            memories_processed=len(retrieved_memories),
            operations_applied=operations_applied,
            conflicts_found=conflicts_found,
            elapsed_ms=elapsed,
        )

    @staticmethod
    def _fact_to_lightweight_record(fact: dict[str, Any]) -> MemoryRecord | None:
        """Build a minimal MemoryRecord from an extracted fact dict.

        This allows the conflict detector's type-aware pre-filter to fire
        when comparing against constraint memories.
        """
        from uuid import uuid4

        from ..core.enums import MemorySource

        fact_type = fact.get("type", "episodic_event")
        try:
            mem_type = MemoryType(fact_type)
        except ValueError:
            mem_type = MemoryType.EPISODIC_EVENT

        metadata: dict[str, Any] = {}
        if fact.get("constraint_type"):
            metadata["constraints"] = [
                {
                    "constraint_type": fact["constraint_type"],
                    "subject": fact.get("subject", "user"),
                    "scope": fact.get("scope"),
                }
            ]

        from ..core.schemas import Provenance

        return MemoryRecord(
            id=uuid4(),
            tenant_id="",
            text=fact.get("text", ""),
            type=mem_type,
            confidence=0.5,
            importance=0.5,
            metadata=metadata,
            context_tags=[],
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )

    async def _extract_new_facts(
        self,
        user_message: str,
        assistant_response: str,
    ) -> list[dict[str, Any]]:
        """Extract facts and constraints from conversation turn."""
        if self.fact_extractor:
            text = f"User: {user_message}\nAssistant: {assistant_response}"
            extracted = await self.fact_extractor.extract(text)
            if isinstance(extracted, list):
                return [
                    {"text": f.text, "type": getattr(f, "type", "semantic_fact")}
                    for f in extracted
                    if getattr(f, "text", None)
                ]
            # UnifiedExtractionResult from UnifiedWritePathExtractor
            out: list[dict[str, Any]] = []
            for f in getattr(extracted, "facts", None) or []:
                val = str(getattr(f, "value", "") or "").strip()
                key = str(getattr(f, "key", "") or "").strip()
                if val:
                    out.append(
                        {
                            "text": f"{key}: {val}" if key else val,
                            "type": "semantic_fact",
                        }
                    )
            for c in getattr(extracted, "constraints", None) or []:
                desc = str(getattr(c, "description", "") or "").strip()
                if desc:
                    out.append(
                        {
                            "text": desc,
                            "type": "constraint",
                            "constraint_type": getattr(c, "constraint_type", "value"),
                            "subject": getattr(c, "subject", "user"),
                            "scope": getattr(c, "scope", []),
                        }
                    )
            if out:
                return out

        from ..extraction.constraint_extractor import ConstraintExtractor
        from ..memory.working.models import ChunkType, SemanticChunk

        facts: list[dict[str, Any]] = []
        if user_message:
            ce = ConstraintExtractor()
            u_chunk = SemanticChunk(
                id="reconsolidation_turn",
                text=user_message,
                chunk_type=ChunkType.STATEMENT,
            )
            for c in ce.extract(u_chunk):
                facts.append(
                    {
                        "text": c.description,
                        "type": "constraint",
                        "constraint_type": c.constraint_type,
                        "subject": c.subject,
                        "scope": c.scope,
                    }
                )

        # Include user + assistant response in fallback; split on . ! ? ;
        combined = f"{user_message} {assistant_response or ''}".strip()
        for sentence in re.split(r"[.!?;]+", combined):
            sentence = sentence.strip()
            if not sentence:
                continue
            lower = sentence.lower()
            if any(
                m in lower
                for m in [
                    "i am",
                    "i'm",
                    "my name",
                    "i live",
                    "i work",
                    "i like",
                    "i prefer",
                    "i no longer",
                    "i stopped",
                    "i switched",
                    "actually",
                ]
            ):
                facts.append(
                    {
                        "text": sentence,
                        "type": (
                            "semantic_fact"
                            if "my name" in lower or "i live" in lower or "i work" in lower
                            else "preference"
                        ),
                    }
                )
        return facts

    async def _apply_operation(self, op: RevisionOperation) -> tuple[bool, str | None]:
        """Apply a single revision operation.

        Returns ``(success, new_record_id)`` where *new_record_id* is populated
        only for ADD operations that create a new episodic memory.
        """
        try:
            if op.op_type == OperationType.ADD:
                if op.new_record:
                    if op.new_record.embedding is None and self.embedding_client is not None:
                        emb_res = await self.embedding_client.embed(op.new_record.text)
                        op.new_record.embedding = emb_res.embedding
                    record = await self.store.upsert(op.new_record)
                    return True, str(record.id) if record else None
                return True, None
            if op.op_type in (
                OperationType.UPDATE,
                OperationType.REINFORCE,
                OperationType.DECAY,
            ):
                if op.target_id and op.patch:
                    await self.store.update(op.target_id, op.patch)
                return True, None
            if op.op_type == OperationType.DELETE:
                if op.target_id:
                    await self.store.delete(op.target_id, hard=False)
                return True, None
            # BUG-14: unknown operation type — do not report success
            logger.warning("revision_unknown_operation_type op_type=%s", op.op_type.value)
            return False, None
        except Exception as e:
            logger.error(
                "revision_operation_failed",
                extra={"op_type": op.op_type.value, "error": str(e)},
            )
            return False, None

    async def _backpatch_lineage_id(self, old_id: str, new_id: str) -> None:
        """Best-effort: add the new record's ID into the old memory's supersession_lineage."""
        try:
            from uuid import UUID as _UUID

            record = await self.store.get_by_id(_UUID(old_id))
            if not record:
                return
            meta = dict(record.metadata or {})
            lineage = meta.get("supersession_lineage", [])
            if isinstance(lineage, list) and lineage:
                lineage[-1]["superseded_by_id"] = new_id
                meta["supersession_lineage"] = lineage
                await self.store.update(_UUID(old_id), {"metadata": meta}, increment_version=False)
        except Exception:
            logger.debug(
                "backpatch_lineage_failed",
                extra={"old_id": old_id, "new_id": new_id},
            )

    async def _sync_neocortical_revision(
        self,
        *,
        tenant_id: str,
        old_memory: MemoryRecord,
        new_memory_id: str,
        new_statement: str,
        relation_type: str,
        reason: str,
    ) -> None:
        """Propagate formal AGM belief revision (SUPERSEDES / CONTRADICTS) to Neocortical facts & graph."""
        if self.neocortical_store is None:
            return
        old_id_str = str(old_memory.id)
        try:
            facts_store = getattr(self.neocortical_store, "facts", None)
            if relation_type == "SUPERSEDES" and facts_store is not None:
                if old_memory.key and hasattr(facts_store, "invalidate_fact"):
                    await facts_store.invalidate_fact(
                        tenant_id, old_memory.key, reason=f"reconsolidation_{reason}"
                    )
                    if hasattr(self.neocortical_store, "store_fact"):
                        await self.neocortical_store.store_fact(
                            tenant_id=tenant_id,
                            key=old_memory.key,
                            value=new_statement,
                            confidence=0.9,
                            evidence_ids=[new_memory_id],
                        )
            graph_store = getattr(self.neocortical_store, "graph", None)
            if graph_store is not None:
                if hasattr(graph_store, "record_belief_revision"):
                    await graph_store.record_belief_revision(
                        tenant_id=tenant_id,
                        scope_id=tenant_id,
                        old_id=old_id_str,
                        new_id=new_memory_id,
                        relation_type=relation_type,
                        reason=reason,
                        namespace=old_memory.namespace,
                    )
                elif hasattr(graph_store, "merge_edge"):
                    await graph_store.merge_edge(
                        tenant_id=tenant_id,
                        scope_id=tenant_id,
                        subject=f"episode:{new_memory_id}",
                        predicate=relation_type,
                        object=f"episode:{old_id_str}",
                        properties={
                            "confidence": 0.95 if relation_type == "SUPERSEDES" else 0.65,
                            "reason": reason,
                            "is_current": True,
                        },
                        namespace=old_memory.namespace,
                    )
        except Exception as exc:
            logger.debug("neocortical_revision_sync_failed", extra={"error": str(exc)})

    async def _set_db_labile(self, memory_ids: list[Any], labile: bool) -> None:
        """Best-effort persistence of labile flag in the backing episodic store."""
        update_fn = getattr(self.store, "update", None)
        if not callable(update_fn):
            return
        for mid in memory_ids:
            try:
                await update_fn(mid, {"labile": labile}, increment_version=False)
            except Exception:
                logger.debug("set_db_labile_failed", extra={"memory_id": str(mid)})
