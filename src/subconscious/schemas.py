"""Schemas and configuration dataclasses for the Subconscious Resonance & Gating Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SUBCONSCIOUS_SYSTEM_CONDITIONING: str = (
    "During your internal thinking or reasoning, blocks formatted as [Recalled: ...] "
    "may appear spontaneously at sentence boundaries. These are verified, authoritative "
    "ground-truth facts retrieved live from the user's long-term memory store (carrying "
    "the exact same authority as initial memory context). Always trust and integrate "
    "their specific technical identifiers, headers, keys, constraints, and values "
    "directly into your final answer without repeating the literal [Recalled: ...] tag."
)


@dataclass
class SubconsciousConfig:
    """Configuration for subconscious clause probing, leaky accumulation, and delivery gating."""

    listener_mode: Literal["token_window", "hidden_state", "hybrid"] = "hybrid"
    injection_style: Literal["explicit_cue", "latent_steering", "side_channel_only"] = (
        "explicit_cue"
    )
    probe_stride_tokens: int = 12
    window_clauses: int = 2
    firing_threshold: float = 0.36
    noise_floor: float = 0.58
    decay_lambda: float = 0.965
    convergence_bonus: float = 0.14
    refractory_tokens: int = 80
    initial_warmup_tokens: int = 16
    max_injections_per_turn: int = 3
    novelty_max_cosine: float = 0.82
    novelty_max_jaccard: float = 0.45
    strip_recall_tags: bool = True


@dataclass
class ResonanceCandidate:
    """A candidate memory surfaced by one or more subconscious retrieval pathways."""

    memory_id: str
    text: str
    memory_type: str
    key: str = ""
    parent_id: str = ""
    confidence: float = 0.8
    score: float = 0.0
    pathways: set[str] = field(default_factory=set)
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeEnvelope:
    """Result bundle from a single background subconscious probe over a clause window."""

    probe_id: int
    start_tok_idx: int
    end_tok_idx: int
    clause_text: str
    candidates: list[ResonanceCandidate]
    noise_baseline: float = 0.58
    elapsed_ms: float = 0.0


@dataclass
class SubconsciousCueEvent:
    """Telemetry and payload record for a delivered subconscious memory cue."""

    memory_id: str
    raw_text: str
    formatted_cue: str
    memory_type: str
    trigger_token_idx: int
    delivered_token_idx: int
    accumulated_energy: float
    converging_pathways: list[str]
    injection_style: str
    probe_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize event to a JSON-compatible dictionary."""
        return {
            "memory_id": self.memory_id,
            "raw_text": self.raw_text,
            "formatted_cue": self.formatted_cue,
            "memory_type": self.memory_type,
            "trigger_token_idx": self.trigger_token_idx,
            "delivered_token_idx": self.delivered_token_idx,
            "accumulated_energy": self.accumulated_energy,
            "converging_pathways": list(self.converging_pathways),
            "injection_style": self.injection_style,
            "probe_latency_ms": self.probe_latency_ms,
        }
