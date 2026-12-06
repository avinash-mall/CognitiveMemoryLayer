"""Unified multi-model & multi-provider ActiveCML Intrinsic Runtime.

Coordinates:
- Local white-box HuggingFace generation (`generate_hf`) combining all 4 depths
  (`SYNAPTIC_KV`, `ACTIVATION`, `KNN_LM`/`LOGIT`, `WEIGHT_LORA`) safely across
  concurrent requests.
- Provider payload formatters for OpenAI/vLLM, Anthropic Messages, and Gemini.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

from .activation_hooks import ContrastiveSteeringExtractor, CrossSpaceProjector
from .controller import IntrinsicController, get_intrinsic_controller
from .logit_interface import (
    KNNMemoryDatastore,
    KNNMemoryLogitsProcessor,
    install_lm_head_hook,
)
from .lora_trainer import IntrinsicLoRAManager
from .model_profiles import (
    ModelProfile,
    ModelProfileRegistry,
    TokenizerRegistry,
    get_model_profile_registry,
    get_tokenizer_registry,
)
from .prefix_synaptic import SynapticKVInjector
from .schemas import IntrinsicDepth, IntrinsicInjectionSpec
from .tiered_store import TieredIntrinsicStore, get_tiered_intrinsic_store


def _encode_prompt(tokenizer: Any, prompt: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(prompt, add_special_tokens=True)
        except TypeError:
            ids = tokenizer.encode(prompt)
        return [int(x) for x in ids]
    out = tokenizer(prompt, return_tensors=None)
    raw = out["input_ids"]
    return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(token_ids, skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(token_ids))
    return " ".join(str(t) for t in token_ids)


def _estimate_cache_bytes(cache_obj: Any) -> int:
    total = 0
    for layer in getattr(cache_obj, "layers", []) or []:
        for attr in ("keys", "values"):
            t = getattr(layer, attr, None)
            if t is not None and hasattr(t, "numel") and hasattr(t, "element_size"):
                total += int(t.numel()) * int(t.element_size())
    return total


class IntrinsicModelRuntime:
    """Manages registered local HF models and multi-provider intrinsic payload adapters."""

    def __init__(
        self,
        *,
        controller: IntrinsicController | None = None,
        profile_registry: ModelProfileRegistry | None = None,
        tokenizer_registry: TokenizerRegistry | None = None,
        tiered_store: TieredIntrinsicStore | None = None,
        lora_manager: IntrinsicLoRAManager | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.profile_registry = profile_registry or get_model_profile_registry()
        self.tokenizer_registry = tokenizer_registry or get_tokenizer_registry()
        self.tiered_store = tiered_store or get_tiered_intrinsic_store()
        self.controller = controller or get_intrinsic_controller()
        self.lora_manager = lora_manager or IntrinsicLoRAManager()
        self._hf_models: dict[str, tuple[Any, Any, ModelProfile]] = {}

    def register_hf_model(
        self,
        model_id: str,
        model: Any,
        tokenizer: Any,
    ) -> ModelProfile:
        """Register a live HuggingFace model + tokenizer for white-box intrinsic execution."""
        profile = self.profile_registry.introspect_hf_model(model, model_id=model_id)
        self.tokenizer_registry.register_hf_tokenizer(model_id, tokenizer)
        install_lm_head_hook(model)
        with self._lock:
            self._hf_models[model_id] = (model, tokenizer, profile)
        return profile

    def get_registered_model(self, model_id: str) -> tuple[Any, Any, ModelProfile]:
        with self._lock:
            entry = self._hf_models.get(model_id)
        if entry is None:
            raise KeyError(f"Model {model_id!r} is not registered in IntrinsicModelRuntime.")
        return entry

    def calibrate_model_projector(
        self,
        model_id: str,
        embed_fn: Callable[[list[str]], list[list[float]]],
        *,
        anchor_texts: list[str] | None = None,
        rank: int = 32,
    ) -> CrossSpaceProjector:
        """Fit and register a CrossSpaceProjector for a registered HF model."""
        model, tokenizer, _profile = self.get_registered_model(model_id)
        projector = CrossSpaceProjector.fit_from_model(
            model,
            tokenizer,
            embed_fn,
            model_id=model_id,
            anchor_texts=anchor_texts,
            rank=rank,
        )
        self.tiered_store.register_projector(model_id, projector)
        return projector

    def distill_model_lora(
        self,
        model_id: str,
        adapter_id: str,
        items: Sequence[str | dict[str, str]],
        *,
        rank: int = 8,
        alpha: float = 16.0,
        steps: int = 12,
        lr: float = 1e-3,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Distill memories into a multi-tenant LoRA adapter and register it on the router."""
        model, tokenizer, profile = self.get_registered_model(model_id)
        metrics = self.lora_manager.distill_memories(
            model,
            tokenizer,
            items,
            adapter_id=adapter_id,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            target_modules=profile.target_lora_modules,
        )
        self.controller.lora_router.register_adapter(adapter_id, domain="distilled")
        if tenant_id:
            self.controller.lora_router.register_tenant_adapter(tenant_id, adapter_id)
        return metrics

    def generate_hf(
        self,
        model_id: str,
        prompt: str,
        packet: Any,
        *,
        max_new_tokens: int = 64,
        use_kv_injection: bool = True,
        use_caa: bool = True,
        use_knn_lm: bool = True,
        use_steering: bool = True,
        use_lora: bool = True,
        tenant_id: str | None = None,
        intent: str | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Execute 4-depth ActiveCML white-box generation on a registered HF model."""
        import torch
        from transformers import LogitsProcessorList

        model, tokenizer, profile = self.get_registered_model(model_id)
        install_lm_head_hook(model)

        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        # 1. Optional live Contrastive Activation Addition (CAA)
        caa_vectors: dict[int, tuple[list[float], float]] | None = None
        if use_caa and use_steering:
            mem_lines: list[str] = []
            for m in getattr(packet, "all_memories", [])[:6]:
                txt = str(getattr(getattr(m, "record", None), "text", "") or "").strip()
                if txt:
                    mem_lines.append(txt)
            if mem_lines:
                focus = "constraint" if getattr(packet, "constraints", None) else "factual"
                caa_layers = profile.resolve_steering_layers(memory_focus=focus)
                caa_vectors = ContrastiveSteeringExtractor.extract(
                    model,
                    tokenizer,
                    prompt,
                    " ".join(mem_lines),
                    caa_layers,
                )

        # 2. Compute intrinsic injection specification
        spec = self.controller.compute_spec(
            packet,
            tenant_id=tenant_id,
            intent=intent,
            target_model=model_id,
            caa_vectors=caa_vectors,
        )

        prompt_ids = _encode_prompt(tokenizer, prompt) or [1]
        prompt_input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        prompt_len = int(prompt_input_ids.shape[1])

        depths_applied: list[str] = []

        # 3. I-4 Synaptic DynamicCache KV injection
        gen_inputs: dict[str, Any] = {
            "input_ids": prompt_input_ids,
            "attention_mask": torch.ones_like(prompt_input_ids),
        }
        if use_kv_injection and spec.canonical_kv_prefix and spec.synaptic_prefix_hash:
            max_pos = getattr(model.config, "max_position_embeddings", None) or getattr(
                model.config, "n_positions", None
            )
            past_cache = self.tiered_store.get_kv_cache(model_id, spec.synaptic_prefix_hash)
            if past_cache is None:
                past_cache, l_mem = SynapticKVInjector.encode_prefix_cache(
                    model, tokenizer, spec.canonical_kv_prefix
                )
                self.tiered_store.put_kv_cache(
                    model_id,
                    spec.synaptic_prefix_hash,
                    past_cache,
                    _estimate_cache_bytes(past_cache),
                )
            else:
                l_mem = int(past_cache.get_seq_length())

            if max_pos is None or (l_mem + prompt_len + max_new_tokens) <= int(max_pos):
                gen_inputs = SynapticKVInjector.prepare_inputs_with_kv_cache(
                    model,
                    prompt_input_ids,
                    past_cache,
                    prompt_attention_mask=gen_inputs["attention_mask"],
                )
                depths_applied.append(IntrinsicDepth.SYNAPTIC_KV.value)

        # 4. I-2 kNN-LM + static logit_bias processor
        logits_processors = LogitsProcessorList()
        if use_knn_lm and spec.knn_enabled:
            mem_pairs: list[tuple[str, float]] = []
            for m in getattr(packet, "all_memories", [])[:12]:
                txt = str(getattr(getattr(m, "record", None), "text", "") or "").strip()
                if txt:
                    rel = float(getattr(m, "relevance_score", 0.5) or 0.5)
                    mem_pairs.append((txt, rel))
            datastore = KNNMemoryDatastore.build(model, tokenizer, mem_pairs) if mem_pairs else None
            logits_processors.append(
                KNNMemoryLogitsProcessor(
                    datastore,
                    base_lambda=spec.knn_lambda or 0.25,
                    static_logit_bias=spec.logit_bias,
                )
            )
            if datastore is not None and len(datastore) > 0:
                depths_applied.append(IntrinsicDepth.KNN_LM.value)
            if spec.logit_bias:
                depths_applied.append(IntrinsicDepth.LOGIT.value)
        elif spec.logit_bias:
            logits_processors.append(
                KNNMemoryLogitsProcessor(None, static_logit_bias=spec.logit_bias)
            )
            depths_applied.append(IntrinsicDepth.LOGIT.value)

        # 5. I-3 Activation Steering vectors
        vectors_by_layer: dict[int, list[float]] = {}
        steer_scale = spec.steering_scale
        steer_layers = spec.steering_layer_indices
        if use_steering:
            vectors_by_layer, layer_scale, layer_ids, _src = (
                self.controller.activation_engine.synthesize_steering_vectors_by_layer(
                    packet,
                    gate_strength=spec.gate_strength,
                    target_model=model_id,
                    tiered_store=self.tiered_store,
                    caa_vectors=caa_vectors,
                    layer_indices=spec.steering_layer_indices,
                )
            )
            if vectors_by_layer and layer_scale > 0.0:
                steer_scale = layer_scale
                steer_layers = layer_ids

        steer_ctx: Any = contextlib.nullcontext()
        if use_steering and vectors_by_layer and steer_scale > 0.0:
            steer_ctx = self.controller.activation_engine.steer_model(
                model,
                vectors_by_layer,
                scale=steer_scale,
                layer_indices=steer_layers,
                decay_gamma=spec.steering_decay_gamma,
                last_token_only_prefill=True,
            )
            depths_applied.append(IntrinsicDepth.ACTIVATION.value)

        # 6. I-8 LoRA adapter activation
        lora_ctx: Any = contextlib.nullcontext()
        if use_lora and spec.lora_adapter_id:
            lora_ctx = self.lora_manager.activate_adapter(spec.lora_adapter_id)
            depths_applied.append(IntrinsicDepth.WEIGHT_LORA.value)

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = getattr(model.config, "eos_token_id", 0)

        gen_kwargs: dict[str, Any] = {
            **gen_inputs,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": int(pad_id) if isinstance(pad_id, int) else 0,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
        if len(logits_processors) > 0:
            gen_kwargs["logits_processor"] = logits_processors

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad(), steer_ctx, lora_ctx:
                output_ids = model.generate(**gen_kwargs)
        finally:
            if was_training:
                model.train()

        gen_token_ids = [int(x) for x in output_ids[0, prompt_len:].tolist()]
        text = _decode_tokens(tokenizer, gen_token_ids)

        return {
            "text": text,
            "generated_token_ids": gen_token_ids,
            "spec": spec.to_dict(),
            "depths_applied": depths_applied,
        }

    def prepare_openai_chat_request(
        self,
        spec: IntrinsicInjectionSpec,
        messages: list[dict[str, Any]],
        *,
        base_model: str | None = None,
        system_prompt: str = "",
    ) -> dict[str, Any]:
        """Format OpenAI / vLLM / SGLang chat.completions payload with APC prefix & kwargs."""
        profile = self.profile_registry.resolve(
            base_model or spec.target_model,
            backend_hint=spec.backend_kind,
        )
        formatted_messages: list[dict[str, Any]] = []
        sys_parts: list[str] = []
        if spec.canonical_kv_prefix and profile.capabilities.supports_apc_prefix:
            sys_parts.append(spec.canonical_kv_prefix)
        if system_prompt.strip():
            sys_parts.append(system_prompt.strip())
        if sys_parts:
            formatted_messages.append({"role": "system", "content": "\n\n".join(sys_parts)})
        formatted_messages.extend(dict(m) for m in messages)

        extra = spec.to_openai_extra_kwargs(
            base_model=base_model or spec.target_model,
            vllm_lora_routing=profile.capabilities.supports_vllm_lora_model_routing,
        )
        payload: dict[str, Any] = {"messages": formatted_messages, **extra}
        return payload

    def prepare_anthropic_messages_request(
        self,
        spec: IntrinsicInjectionSpec,
        messages: list[dict[str, Any]],
        *,
        model: str,
        system_prompt: str = "",
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Format Anthropic Messages API payload with ephemeral cache_control system blocks."""
        system_blocks = spec.to_anthropic_system_blocks(base_system_prompt=system_prompt)
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "messages": [dict(m) for m in messages],
        }
        if system_blocks:
            payload["system"] = system_blocks
        return payload

    def prepare_gemini_generate_request(
        self,
        spec: IntrinsicInjectionSpec,
        contents: Any,
        *,
        system_prompt: str = "",
    ) -> dict[str, Any]:
        """Format Google Gemini generateContent payload with system_instruction."""
        sys_instruction = spec.to_gemini_system_instruction(base_system_prompt=system_prompt)
        payload: dict[str, Any] = {"contents": contents}
        if sys_instruction:
            payload["system_instruction"] = sys_instruction
        return payload


_DEFAULT_INTRINSIC_RUNTIME: IntrinsicModelRuntime | None = None


def get_intrinsic_runtime() -> IntrinsicModelRuntime:
    """Return singleton IntrinsicModelRuntime instance."""
    global _DEFAULT_INTRINSIC_RUNTIME
    if _DEFAULT_INTRINSIC_RUNTIME is None:
        _DEFAULT_INTRINSIC_RUNTIME = IntrinsicModelRuntime()
    return _DEFAULT_INTRINSIC_RUNTIME
