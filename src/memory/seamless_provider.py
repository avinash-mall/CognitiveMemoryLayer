"""
Seamless memory provider: automatic retrieval and storage per turn.
Makes memory recall unconscious, like human association.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..core.schemas import MemoryPacket, RetrievedMemory

if TYPE_CHECKING:
    from ..memory.orchestrator import MemoryOrchestrator


@dataclass
class SeamlessTurnResult:
    """Result of processing a conversation turn with seamless memory."""

    memory_context: str  # Formatted string for LLM injection
    injected_memories: list[RetrievedMemory]
    stored_count: int
    reconsolidation_applied: bool
    intrinsic_injection: dict[str, Any] | None = None


class SeamlessMemoryProvider:
    """
    Automatically retrieves relevant memories for each interaction.
    Makes memory recall unconscious - like human association.
    """

    def __init__(
        self,
        orchestrator: "MemoryOrchestrator",
        max_context_tokens: int = 1500,
        auto_store: bool = True,
        relevance_threshold: float = 0.3,
    ):
        self.orchestrator = orchestrator
        self.max_context_tokens = max_context_tokens
        self.auto_store = auto_store
        self.relevance_threshold = relevance_threshold

    async def process_turn(
        self,
        tenant_id: str,
        user_message: str,
        assistant_response: str | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
        timestamp: datetime | None = None,
        user_timezone: str | None = None,
        target_model: str | None = None,
    ) -> SeamlessTurnResult:
        """
        Process a conversation turn:
        1. Auto-retrieve relevant memories for user message
        2. Optionally store salient information
        3. Run reconsolidation if assistant responded
        """
        # Step 1: Retrieve relevant context BEFORE response (always sync)
        retrieve_kwargs: dict[str, Any] = {
            "user_timezone": user_timezone,
            "session_id": session_id,
        }
        if target_model is not None:
            retrieve_kwargs["target_model"] = target_model
        retrieve_res = await self._retrieve_context(
            tenant_id,
            user_message,
            **retrieve_kwargs,
        )
        if len(retrieve_res) == 3:
            memory_context, injected_memories, intrinsic_injection = retrieve_res
        else:
            memory_context, injected_memories = retrieve_res
            intrinsic_injection = None

        stored_count = 0
        reconsolidation_applied = False

        if self.auto_store:
            # Step 2: Store user message
            write_result = await self.orchestrator.write(
                tenant_id=tenant_id,
                content=user_message,
                session_id=session_id,
                turn_id=turn_id,
                context_tags=["conversation", "user_input"],
                metadata={"source_role": "user"},
                timestamp=timestamp,
            )
            stored_count += write_result.get("chunks_created", 0) or (
                1 if write_result.get("memory_id") else 0
            )

            # Step 3: Store assistant response + reconsolidate
            if assistant_response:
                resp_result = await self._process_response(
                    tenant_id=tenant_id,
                    user_message=user_message,
                    assistant_response=assistant_response,
                    session_id=session_id,
                    turn_id=turn_id,
                    retrieved_memories=[m.record for m in injected_memories],
                    timestamp=timestamp,
                )
                stored_count += resp_result.get("chunks_created", 0) or (
                    1 if resp_result.get("memory_id") else 0
                )
                reconsolidation_applied = resp_result.get("reconsolidation_applied", False)

        return SeamlessTurnResult(
            memory_context=memory_context,
            injected_memories=injected_memories,
            stored_count=stored_count,
            reconsolidation_applied=reconsolidation_applied,
            intrinsic_injection=intrinsic_injection,
        )

    async def _retrieve_context(
        self,
        tenant_id: str,
        message: str,
        user_timezone: str | None = None,
        session_id: str | None = None,
        target_model: str | None = None,
    ) -> tuple[str, list[RetrievedMemory], dict[str, Any] | None]:
        """Retrieve and format memories for injection."""
        read_kwargs: dict[str, Any] = {
            "tenant_id": tenant_id,
            "query": message,
            "max_results": 10,
            "user_timezone": user_timezone,
            "skip_llm_probing": True,
        }
        if session_id is not None:
            read_kwargs["working_memory_scope_id"] = session_id
        if target_model is not None:
            read_kwargs["target_model"] = target_model
        packet = await self.orchestrator.read(**read_kwargs)
        # Filter by relevance and format for LLM
        filtered = [m for m in packet.all_memories if m.relevance_score >= self.relevance_threshold]
        context_str = self._format_for_injection(packet, filtered)
        intrinsic_injection = (getattr(packet, "retrieval_meta", None) or {}).get(
            "intrinsic_injection"
        )
        return context_str, filtered, intrinsic_injection

    def _format_for_injection(
        self,
        packet: MemoryPacket,
        memories: list[RetrievedMemory],
    ) -> str:
        """Build a context string from filtered memories (respects max_context_tokens)."""
        max_chars = self.max_context_tokens * 4  # rough: 4 chars per token
        wm_lines = (
            (getattr(packet, "retrieval_meta", None) or {}).get("working_memory") or {}
        ).get("markdown_lines")
        if not memories and not wm_lines and not getattr(packet, "warnings", None):
            return ""

        # Build a packet with filtered memories while preserving warnings & retrieval_meta
        from ..core.enums import MemoryType

        facts = [m for m in memories if m.record.type == MemoryType.SEMANTIC_FACT]
        preferences = [m for m in memories if m.record.type == MemoryType.PREFERENCE]
        procedures = [m for m in memories if m.record.type == MemoryType.PROCEDURE]
        constraints = [m for m in memories if m.record.type == MemoryType.CONSTRAINT]
        recent = [
            m
            for m in memories
            if m.record.type
            not in (
                MemoryType.SEMANTIC_FACT,
                MemoryType.PREFERENCE,
                MemoryType.PROCEDURE,
                MemoryType.CONSTRAINT,
            )
        ]

        filtered_packet = MemoryPacket(
            query=packet.query,
            retrieved_at=packet.retrieved_at,
            facts=facts,
            recent_episodes=recent,
            preferences=preferences,
            procedures=procedures,
            constraints=constraints,
            warnings=list(getattr(packet, "warnings", None) or []),
            open_questions=list(getattr(packet, "open_questions", None) or []),
            retrieval_meta=dict(getattr(packet, "retrieval_meta", None) or {}) or None,
        )

        from ..retrieval.packet_builder import MemoryPacketBuilder

        builder = MemoryPacketBuilder()
        return builder.to_llm_context(filtered_packet, max_tokens=max_chars // 4)

    async def _process_response(
        self,
        tenant_id: str,
        user_message: str,
        assistant_response: str,
        session_id: str | None,
        turn_id: str | None,
        retrieved_memories: list,
        timestamp: datetime | None = None,
    ) -> dict:
        """Store assistant response and run reconsolidation."""

        # Store assistant response with explicit assistant role & turn_id
        assistant_turn_id = f"{turn_id}:assistant" if turn_id else None
        write_result = await self.orchestrator.write(
            tenant_id=tenant_id,
            content=assistant_response,
            session_id=session_id,
            turn_id=assistant_turn_id,
            context_tags=["conversation", "assistant_response"],
            metadata={"source_role": "assistant"},
            timestamp=timestamp,
        )

        scope_id = session_id or tenant_id
        tid = turn_id or "turn"
        reconsolidation_applied = False

        if (
            retrieved_memories
            and hasattr(self.orchestrator, "reconsolidation")
            and self.orchestrator.reconsolidation
        ):
            from ..core.schemas import MemoryRecord

            records = [
                m if isinstance(m, MemoryRecord) else getattr(m, "record", m)
                for m in retrieved_memories
            ]
            rec_result = await self.orchestrator.reconsolidation.process_turn(
                tenant_id=tenant_id,
                scope_id=scope_id,
                turn_id=tid,
                user_message=user_message,
                assistant_response=assistant_response,
                retrieved_memories=records,
            )
            reconsolidation_applied = (
                rec_result.memories_processed > 0 or len(rec_result.operations_applied) > 0
            )

        return {
            **write_result,
            "reconsolidation_applied": reconsolidation_applied,
        }
