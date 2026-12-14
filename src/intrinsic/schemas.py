"""Schemas for ActiveCML Intrinsic Memory injection (Phases I-1..I-10)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class IntrinsicDepth(StrEnum):
    """Intrinsic memory injection depths."""

    NONE = "none"
    LOGIT = "logit"  # I-2: Output distribution bias before sampling (universal HTTP/local)
    KNN_LM = "knn_lm"  # I-2: Non-parametric kNN-LM logit interpolation (local HF white-box)
    ACTIVATION = "activation"  # I-3: Residual stream steering vectors between layers (local hooks)
    SYNAPTIC_KV = "synaptic_kv"  # I-4: Attention KV-cache / deterministic APC prefix injection
    WEIGHT_LORA = "weight_lora"  # I-8: Dynamic LoRA adapter routing (vLLM multi-LoRA / local PEFT)


@dataclass
class IntrinsicInjectionSpec:
    """Complete intrinsic memory injection specification emitted by the Controller."""

    enabled: bool = True
    selected_depths: list[str] = field(default_factory=list)
    gate_strength: float = 0.0  # Calibrated alpha in [0.0, 1.0]
    routing_reason: str = ""

    # Multi-model & routing telemetry
    target_model: str | None = None
    model_family: str = "generic"
    backend_kind: str = "openai_cloud"
    skipped_depths: dict[str, str] = field(default_factory=dict)

    # I-2: Logit bias map {token_id_str: bias_float} + optional kNN-LM settings
    logit_bias: dict[str, float] = field(default_factory=dict)
    boosted_terms: list[str] = field(default_factory=list)
    suppressed_terms: list[str] = field(default_factory=list)
    knn_enabled: bool = False
    knn_lambda: float = 0.0

    # I-3: Activation steering vector metadata & compressed basis vector
    steering_layer_indices: list[int] = field(default_factory=list)
    steering_vector: list[float] = field(default_factory=list)
    steering_scale: float = 0.0
    steering_source: str = (
        "none"  # "projector" | "caa" | "hybrid_caa_projector" | "legacy_centroid" | "none"
    )
    steering_decay_gamma: float = 0.85
    steering_vectors_b64: dict[str, str] = field(default_factory=dict)
    steering_layer_scales: dict[str, float] = field(default_factory=dict)

    # I-4: Synaptic KV-cache / Deterministic Prefix Cache (vLLM APC, Anthropic, Gemini, HF)
    synaptic_prefix_hash: str | None = None
    canonical_kv_prefix: str | None = None
    kv_engram_ids: list[str] = field(default_factory=list)
    provider_cache_format: str = (
        "apc_xml"  # "apc_xml" | "anthropic_ephemeral" | "gemini_system" | "hf_dynamic_cache"
    )
    anthropic_system_blocks: list[dict[str, Any]] = field(default_factory=list)
    gemini_system_prefix: str | None = None

    # I-8: Dynamic LoRA weight adaptation routing
    lora_adapter_id: str | None = None
    lora_domain: str | None = None

    # v3.4: Resolved runtime execution manifest & context-fingerprint telemetry
    execution_manifest: dict[str, Any] | None = None

    def to_dict(self, *, include_full_vectors: bool = False) -> dict[str, Any]:
        """Return a JSON-serializable representation (compact steering preview by default)."""
        data = asdict(self)
        if not include_full_vectors and len(self.steering_vector) > 16:
            data["steering_vector_dim"] = len(self.steering_vector)
            data["steering_vector_preview"] = [round(x, 4) for x in self.steering_vector[:16]]
            del data["steering_vector"]
        return data

    def to_openai_extra_kwargs(
        self,
        *,
        base_model: str | None = None,
        vllm_lora_routing: bool = False,
    ) -> dict[str, Any]:
        """Return kwargs consumable by OpenAI/vLLM/SGLang chat.completions.create."""
        kwargs: dict[str, Any] = {}
        if self.logit_bias:
            kwargs["logit_bias"] = dict(self.logit_bias)
        if self.lora_adapter_id:
            if vllm_lora_routing:
                kwargs["model"] = self.lora_adapter_id
            else:
                if base_model:
                    kwargs["model"] = base_model
                kwargs["extra_body"] = {"lora_request": self.lora_adapter_id}
        elif base_model:
            kwargs["model"] = base_model
        return kwargs

    def to_anthropic_system_blocks(self, base_system_prompt: str = "") -> list[dict[str, Any]]:
        """Build Anthropic Messages API `system` blocks with prompt-caching cache_control."""
        blocks: list[dict[str, Any]] = []
        if self.anthropic_system_blocks:
            blocks.extend(dict(b) for b in self.anthropic_system_blocks)
        elif self.canonical_kv_prefix:
            blocks.append(
                {
                    "type": "text",
                    "text": self.canonical_kv_prefix,
                    "cache_control": {"type": "ephemeral"},
                }
            )
        if base_system_prompt.strip():
            blocks.append({"type": "text", "text": base_system_prompt.strip()})
        return blocks

    def to_gemini_system_instruction(self, base_system_prompt: str = "") -> str:
        """Build Gemini `system_instruction` combining canonical memory prefix and system prompt."""
        parts: list[str] = []
        prefix = self.gemini_system_prefix or self.canonical_kv_prefix
        if prefix and prefix.strip():
            parts.append(prefix.strip())
        if base_system_prompt.strip():
            parts.append(base_system_prompt.strip())
        return "\n\n".join(parts)
