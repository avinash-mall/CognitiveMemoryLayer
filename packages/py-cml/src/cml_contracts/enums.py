"""Shared enums for the CognitiveMemoryLayer API contract.

Single source of truth imported by both the server (``src``) and the SDK
(``cml``). Pure stdlib — depends on neither side.

Note: ``MemoryContext`` is intentionally NOT here — it is server-internal and
unused by the SDK, so it stays in ``src/core/enums.py``.
"""

from enum import StrEnum


class MemoryType(StrEnum):
    """Type of memory record."""

    # Existing
    EPISODIC_EVENT = "episodic_event"
    SEMANTIC_FACT = "semantic_fact"
    PROCEDURE = "procedure"
    CONSTRAINT = "constraint"
    HYPOTHESIS = "hypothesis"
    # Generalized (was user-specific)
    PREFERENCE = "preference"
    TASK_STATE = "task_state"
    # General-purpose types
    CONVERSATION = "conversation"  # Chat message/turn
    MESSAGE = "message"  # Single message
    TOOL_RESULT = "tool_result"  # Output from tool execution
    REASONING_STEP = "reasoning_step"  # Chain-of-thought step
    SCRATCH = "scratch"  # Temporary working memory
    KNOWLEDGE = "knowledge"  # General world knowledge
    OBSERVATION = "observation"  # Agent observations
    PLAN = "plan"  # Agent plans/goals
    # Differentiated cognitive & environment experience types
    STATE_TRANSITION = "state_transition"  # Environment state-action-outcome dynamics
    GOTCHA = "gotcha"  # Environment failure traps, UI dead-ends, or verified counter-premises


class MemoryStatus(StrEnum):
    """Lifecycle status of a memory."""

    ACTIVE = "active"
    SILENT = "silent"  # Hard to retrieve, needs strong cue
    COMPRESSED = "compressed"
    ARCHIVED = "archived"
    DELETED = "deleted"


class MemorySource(StrEnum):
    """Provenance source of a memory."""

    USER_EXPLICIT = "user_explicit"  # User directly stated
    USER_CONFIRMED = "user_confirmed"  # User confirmed inference
    AGENT_INFERRED = "agent_inferred"  # Agent extracted/inferred
    TOOL_RESULT = "tool_result"  # From tool execution
    CONSOLIDATION = "consolidation"  # From consolidation process
    RECONSOLIDATION = "reconsolidation"  # Updated after retrieval


class OperationType(StrEnum):
    """Type of operation a reconsolidation plan can apply to a memory."""

    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"
    NOOP = "noop"
    REINFORCE = "reinforce"
    DECAY = "decay"
