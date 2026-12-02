"""Working memory data structures: chunks and executive state."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

_PROPER_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")
_DEICTIC_PRONOUN_RE = re.compile(
    r"\b(?:he|she|they|him|her|them|his|hers|their|there|it|that place|that city|that trip|"
    r"that company|that form|that page|this form|this page|this module)\b",
    re.IGNORECASE,
)
_GOAL_CUE_RE = re.compile(
    r"\bgoal\s*:|\b(?:my goal is|our goal is|trying to|plan to|planning to|aiming to|"
    r"working toward|saving (?:up )?for|want to achieve|hoping to)\b",
    re.IGNORECASE,
)
_SUBTASK_CUE_RE = re.compile(
    r"\btodo\s*:|\b(?:next step|sub-?task|currently working on|need to\s+\w+|first step|step\s+\d+)\b",
    re.IGNORECASE,
)
_ERROR_CUE_RE = re.compile(
    r"\b(?:error|exception|failure)\s*:|\b(?:traceback|failed to|connection refused|cannot\s+\w+|can't\s+\w+|"
    r"unable to|blocked by|timed out|not found|permission denied|validation error|invalid\s+\w+)\b",
    re.IGNORECASE,
)

_IGNORE_CAP_WORDS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "What",
        "When",
        "Where",
        "Which",
        "Who",
        "Why",
        "How",
        "Yes",
        "Yeah",
        "No",
        "Not",
        "And",
        "But",
        "For",
        "With",
        "From",
        "Have",
        "Had",
        "Are",
        "Was",
        "Were",
        "Will",
        "Would",
        "Could",
        "Should",
        "Can",
        "Also",
        "Just",
        "Really",
        "Very",
        "Today",
        "Yesterday",
        "Tomorrow",
    }
)


class ChunkType(StrEnum):
    """Type of semantic chunk."""

    STATEMENT = "statement"
    PREFERENCE = "preference"
    QUESTION = "question"
    INSTRUCTION = "instruction"
    FACT = "fact"
    EVENT = "event"
    OPINION = "opinion"
    CONSTRAINT = "constraint"


def _append_bounded_unique(target: list[str], item: str, max_items: int = 5) -> None:
    cleaned = " ".join((item or "").strip().split())
    if not cleaned:
        return
    cleaned = cleaned[:240]
    norm = cleaned.lower()
    target[:] = [existing for existing in target if existing.lower() != norm]
    target.insert(0, cleaned)
    del target[max_items:]


@dataclass
class SemanticChunk:
    """A semantically coherent unit of information in working memory."""

    id: str
    text: str
    chunk_type: ChunkType = ChunkType.STATEMENT

    source_turn_id: str | None = None
    source_role: str | None = None

    entities: list[str] = field(default_factory=list)

    salience: float = 0.5
    confidence: float = 1.0

    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "chunk_type": self.chunk_type.value
            if isinstance(self.chunk_type, ChunkType)
            else str(self.chunk_type),
            "source_turn_id": self.source_turn_id,
            "source_role": self.source_role,
            "entities": list(self.entities),
            "salience": float(self.salience),
            "confidence": float(self.confidence),
            "timestamp": self.timestamp.isoformat(),
            "metadata": dict(self.metadata or {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SemanticChunk:
        raw_ct = str(data.get("chunk_type") or ChunkType.STATEMENT.value)
        try:
            ct = ChunkType(raw_ct)
        except ValueError:
            ct = ChunkType.STATEMENT
        raw_ts = data.get("timestamp")
        ts = datetime.now(UTC)
        if isinstance(raw_ts, str) and raw_ts:
            try:
                ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            except ValueError:
                ts = datetime.now(UTC)
        return cls(
            id=str(data.get("id") or ""),
            text=str(data.get("text") or ""),
            chunk_type=ct,
            source_turn_id=data.get("source_turn_id"),
            source_role=data.get("source_role"),
            entities=[str(x) for x in (data.get("entities") or []) if x],
            salience=float(data.get("salience", 0.5)),
            confidence=float(data.get("confidence", 1.0)),
            timestamp=ts,
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class WorkingMemoryState:
    """Executive working-memory state for a tenant/session scope.

    Holds post-gate PII-redacted recent unconsolidated chunks alongside
    active user/task goals, active sub-tasks, recent tool/environment errors,
    and Baddeley episodic-buffer entity focus.
    """

    tenant_id: str
    user_id: str

    chunks: list[SemanticChunk] = field(default_factory=list)
    max_chunks: int = 10

    current_topic: str | None = None
    active_entities: list[str] = field(default_factory=list)
    active_goals: list[str] = field(default_factory=list)
    active_subtasks: list[str] = field(default_factory=list)
    recent_errors: list[str] = field(default_factory=list)

    turn_count: int = 0
    last_updated: datetime = field(default_factory=lambda: datetime.now(UTC))

    @staticmethod
    def _extract_entities(text: str) -> list[str]:
        if not text:
            return []
        return [
            m.group(0)
            for m in _PROPER_ENTITY_RE.finditer(text)
            if m.group(0) not in _IGNORE_CAP_WORDS
        ]

    def preview_coreference_binding(self, chunk: SemanticChunk) -> None:
        """Attach active working-memory entity focus onto a candidate chunk without mutating state.

        Called before ``WriteGate`` and ``PIIRedactor`` so pronoun-heavy turns inherit active
        session entities for extraction while rejected/unredacted text never enters ``self.chunks``.
        """
        if not chunk.text:
            return
        extracted = self._extract_entities(chunk.text)
        if self.active_entities and _DEICTIC_PRONOUN_RE.search(chunk.text):
            inherited = [e for e in self.active_entities if e not in extracted][:3]
            if inherited:
                chunk.metadata["working_memory_focus"] = inherited
                for ent in inherited:
                    if ent not in chunk.entities:
                        chunk.entities.append(ent)
        for ent in extracted:
            if ent not in chunk.entities:
                chunk.entities.append(ent)

    def bind_episodic_buffer_context(self, chunk: SemanticChunk) -> None:
        """Baddeley Episodic Buffer: track active entities and bind coreference focus."""
        if not chunk.text:
            return
        extracted = self._extract_entities(chunk.text)
        if self.active_entities and _DEICTIC_PRONOUN_RE.search(chunk.text):
            inherited = [e for e in self.active_entities if e not in extracted][:3]
            if inherited:
                chunk.metadata["working_memory_focus"] = inherited
                for ent in inherited:
                    if ent not in chunk.entities:
                        chunk.entities.append(ent)

        # Update active entity focus (most recent first, max 7 items)
        for ent in reversed(extracted):
            if ent in self.active_entities:
                self.active_entities.remove(ent)
            self.active_entities.insert(0, ent)
            if ent not in chunk.entities:
                chunk.entities.append(ent)
        self.active_entities = self.active_entities[:7]
        if self.active_entities:
            self.current_topic = self.active_entities[0]

    def update_executive_signals(
        self,
        text: str,
        *,
        role: str | None = None,
        metadata: dict[str, Any] | None = None,
        context_tags: list[str] | None = None,
    ) -> None:
        """Extract active goals, sub-tasks, and tool/environment errors from verified text."""
        meta = metadata or {}
        tags = {str(t).lower() for t in (context_tags or []) if t}
        role_low = str(role or meta.get("source_role") or "user").lower()

        explicit_goal = meta.get("goal")
        if isinstance(explicit_goal, str) and explicit_goal.strip():
            _append_bounded_unique(self.active_goals, explicit_goal)
        elif "goal" in tags or (role_low == "user" and _GOAL_CUE_RE.search(text or "")):
            _append_bounded_unique(self.active_goals, text)

        explicit_subtask = meta.get("subtask") or meta.get("active_subtask")
        if isinstance(explicit_subtask, str) and explicit_subtask.strip():
            _append_bounded_unique(self.active_subtasks, explicit_subtask)
        elif "subtask" in tags or _SUBTASK_CUE_RE.search(text or ""):
            _append_bounded_unique(self.active_subtasks, text)

        explicit_err = meta.get("tool_error") or meta.get("error")
        outcome_fail = str(meta.get("outcome") or "").strip().lower() == "failure"
        if isinstance(explicit_err, str) and explicit_err.strip():
            _append_bounded_unique(self.recent_errors, explicit_err)
        elif (
            "error" in tags
            or "gotcha" in tags
            or outcome_fail
            or (role_low in ("tool", "system", "assistant") and _ERROR_CUE_RE.search(text or ""))
            or (role_low == "user" and "error:" in (text or "").lower())
        ):
            _append_bounded_unique(self.recent_errors, text)

    def add_chunk(self, chunk: SemanticChunk) -> None:
        """Add chunk. Eviction: keep most recent N by recency, evict from older by salience."""
        self.bind_episodic_buffer_context(chunk)
        self.update_executive_signals(
            chunk.text,
            role=chunk.source_role,
            metadata=chunk.metadata,
        )
        self.chunks.append(chunk)
        self.last_updated = datetime.now(UTC)

        if len(self.chunks) <= self.max_chunks:
            return

        recent_keep = min(3, max(1, self.max_chunks // 3))
        by_time = sorted(
            self.chunks,
            key=lambda c: c.timestamp,
            reverse=True,
        )
        recent_chunks = by_time[:recent_keep]
        older_chunks = [c for c in self.chunks if c not in recent_chunks]
        older_chunks.sort(key=lambda c: c.salience, reverse=True)
        keep_older = self.max_chunks - recent_keep
        self.chunks = older_chunks[:keep_older] + recent_chunks
        self.chunks.sort(key=lambda c: c.timestamp)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "chunks": [c.to_dict() for c in self.chunks],
            "max_chunks": self.max_chunks,
            "current_topic": self.current_topic,
            "active_entities": list(self.active_entities),
            "active_goals": list(self.active_goals),
            "active_subtasks": list(self.active_subtasks),
            "recent_errors": list(self.recent_errors),
            "turn_count": self.turn_count,
            "last_updated": self.last_updated.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkingMemoryState:
        raw_lu = data.get("last_updated")
        lu = datetime.now(UTC)
        if isinstance(raw_lu, str) and raw_lu:
            try:
                lu = datetime.fromisoformat(raw_lu.replace("Z", "+00:00"))
            except ValueError:
                lu = datetime.now(UTC)
        return cls(
            tenant_id=str(data.get("tenant_id") or ""),
            user_id=str(data.get("user_id") or ""),
            chunks=[
                SemanticChunk.from_dict(c)
                for c in (data.get("chunks") or [])
                if isinstance(c, dict)
            ],
            max_chunks=int(data.get("max_chunks", 10)),
            current_topic=data.get("current_topic"),
            active_entities=[str(x) for x in (data.get("active_entities") or []) if x],
            active_goals=[str(x) for x in (data.get("active_goals") or []) if x],
            active_subtasks=[str(x) for x in (data.get("active_subtasks") or []) if x],
            recent_errors=[str(x) for x in (data.get("recent_errors") or []) if x],
            turn_count=int(data.get("turn_count", 0)),
            last_updated=lu,
        )
