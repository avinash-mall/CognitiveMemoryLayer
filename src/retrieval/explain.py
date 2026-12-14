"""Explainability workbench helper mixed into MemoryRetriever."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .packet_builder import MemoryPacketBuilder
    from .reranker import MemoryReranker
    from .retriever import HybridRetriever


class RetrievalExplainMixin:
    """Dashboard retrieval explainability builder."""

    retriever: HybridRetriever
    reranker: MemoryReranker
    packet_builder: MemoryPacketBuilder

    working_memory: Any | None

    async def _prepare_plan_and_embedding(
        self,
        tenant_id: str,
        query: str,
        *,
        recent_context: str | None = None,
        memory_types: list[str] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        user_timezone: str | None = None,
        source_session_id: str | None = None,
        namespace: str | None = None,
    ) -> tuple[Any, list[float] | None]:
        raise NotImplementedError

    async def explain(
        self,
        tenant_id: str,
        query: str,
        max_results: int = 20,
        context_filter: list[str] | None = None,
        recent_context: str | None = None,
        memory_types: list[str] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        user_timezone: str | None = None,
        source_session_id: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval with execution and reranker breakdowns for dashboard explain mode."""
        wm_exec_slice: dict[str, Any] = {}
        conditioned_query = query
        eff_recent = recent_context
        wm = getattr(self, "working_memory", None)
        if wm is not None and hasattr(wm, "condition_query"):
            try:
                conditioned_query, wm_ctx, wm_exec_slice = await wm.condition_query(
                    tenant_id, query, scope_id=source_session_id
                )
                if eff_recent is None and wm_ctx:
                    eff_recent = wm_ctx
            except Exception:
                pass
        plan, query_embedding = await self._prepare_plan_and_embedding(
            tenant_id,
            conditioned_query,
            recent_context=eff_recent,
            memory_types=memory_types,
            since=since,
            until=until,
            user_timezone=user_timezone,
            source_session_id=source_session_id,
            namespace=namespace,
        )
        raw_results = await self.retriever.retrieve(
            tenant_id,
            plan,
            context_filter=context_filter,
            query_embedding=query_embedding,
            debug=True,
        )
        reranked, rerank_breakdown = await self.reranker.rerank_with_breakdown(
            raw_results,
            query,
            max_results=max_results,
        )
        packet = self.packet_builder.build(reranked, query)
        rmeta = dict(plan.analysis.metadata.get("retrieval_meta") or {})
        if wm_exec_slice and (
            wm_exec_slice.get("active_goals")
            or wm_exec_slice.get("recent_errors")
            or wm_exec_slice.get("recent_turns")
        ):
            rmeta["working_memory"] = {
                "active_goals": wm_exec_slice.get("active_goals", []),
                "active_subtasks": wm_exec_slice.get("active_subtasks", []),
                "recent_errors": wm_exec_slice.get("recent_errors", []),
                "active_entities": wm_exec_slice.get("active_entities", []),
                "markdown_lines": wm_exec_slice.get("markdown_lines", []),
            }
        packet.retrieval_meta = rmeta or None
        llm_context = self.packet_builder.to_llm_context(packet, max_tokens=3000)

        from ..intrinsic.receipt_trust_boundaries import (
            extract_receipt_trust_boundary,
            summarize_receipt_trust_boundaries,
        )

        trust_diagnostics = summarize_receipt_trust_boundaries(packet.all_memories)

        results = []
        for mem in packet.all_memories:
            rtb = extract_receipt_trust_boundary(mem)
            row: dict[str, Any] = {
                "id": mem.record.id,
                "text": mem.record.text,
                "type": mem.record.type.value,
                "confidence": mem.record.confidence,
                "relevance_score": mem.relevance_score,
                "retrieval_source": mem.retrieval_source,
                "timestamp": mem.record.timestamp,
                "supersedes_id": mem.record.supersedes_id,
                "metadata": mem.record.metadata,
            }
            if rtb is not None:
                row["receipt_trust_boundary"] = rtb.to_dict()
                row["discounted_confidence"] = rtb.discounted_confidence(mem.record.confidence)
            results.append(row)

        plan_steps = [
            {
                "source": step.source.value,
                "priority": step.priority,
                "key": step.key,
                "query": step.query,
                "seeds": list(step.seeds),
                "memory_types": list(step.memory_types),
                "time_filter": dict(step.time_filter or {}) if step.time_filter else None,
                "min_confidence": step.min_confidence,
                "top_k": step.top_k,
                "timeout_ms": step.timeout_ms,
                "skip_if_found": step.skip_if_found,
                "associative_expansion": step.associative_expansion,
                "constraint_categories": list(step.constraint_categories or []),
            }
            for step in plan.steps
        ]

        analysis = plan.analysis
        return {
            "query": query,
            "analysis": {
                "intent": analysis.intent.value,
                "confidence": analysis.confidence,
                "entities": list(analysis.entities),
                "key_phrases": list(analysis.key_phrases),
                "time_reference": analysis.time_reference,
                "time_start": analysis.time_start,
                "time_end": analysis.time_end,
                "suggested_sources": list(analysis.suggested_sources),
                "suggested_top_k": analysis.suggested_top_k,
                "constraint_dimensions": list(analysis.constraint_dimensions or []),
                "is_decision_query": analysis.is_decision_query,
                "metadata": dict(analysis.metadata),
            },
            "plan_steps": plan_steps,
            "parallel_groups": [list(group) for group in plan.parallel_steps],
            "execution_steps": list(plan.analysis.metadata.get("retrieval_steps", [])),
            "retrieval_meta": dict(plan.analysis.metadata.get("retrieval_meta") or {}),
            "packet_warnings": list(packet.warnings),
            "open_questions": list(packet.open_questions),
            "receipt_trust_diagnostics": trust_diagnostics,
            "llm_context": llm_context,
            "results": results,
            "rerank": rerank_breakdown,
            "total_count": len(results),
        }
