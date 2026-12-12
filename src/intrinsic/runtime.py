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
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .activation_hooks import (
    _DEFAULT_ANCHOR_TEXTS,
    ContrastiveSteeringExtractor,
    CrossSpaceProjector,
    HiddenStatePooler,
    HiddenToEmbeddingProjector,
    _collect_calibration_hidden_states,
    _resolve_calibration_embeddings,
)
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


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return [int(x) for x in ids]
        except TypeError:
            pass
    return _encode_prompt(tokenizer, text)


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(token_ids, skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(token_ids))
    return " ".join(str(t) for t in token_ids)


def _cache_seq_len(cache_obj: Any, fallback: int) -> int:
    if cache_obj is not None and hasattr(cache_obj, "get_seq_length"):
        return int(cache_obj.get_seq_length())
    return int(fallback)


def _resolve_eos_ids(tokenizer: Any, model: Any) -> set[int]:
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    if eos_raw is None:
        eos_raw = getattr(getattr(model, "config", None), "eos_token_id", None)
    if isinstance(eos_raw, int):
        return {eos_raw}
    if isinstance(eos_raw, (list, tuple, set)):
        return {int(x) for x in eos_raw if isinstance(x, int)}
    return set()


@dataclass
class _PreparedHFGeneration:
    model: Any
    tokenizer: Any
    profile: ModelProfile
    device: Any
    prompt_ids: list[int]
    prompt_len: int
    spec: IntrinsicInjectionSpec
    depths_applied: list[str]
    gen_inputs: dict[str, Any]
    logits_processors: Any
    knn_processor: KNNMemoryLogitsProcessor | None
    vectors_by_layer: dict[int, list[float]]
    steer_scale: float
    steer_layers: list[int]
    lora_ctx: Any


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

    @staticmethod
    def _resolve_calibration_layers(
        profile: ModelProfile,
        layer_indices: list[int] | None,
    ) -> list[int] | None:
        if layer_indices is not None:
            return list(layer_indices)
        if (profile.num_layers or 0) > 6:
            return sorted(
                set(
                    profile.resolve_steering_layers(memory_focus="factual")
                    + profile.resolve_steering_layers(memory_focus="constraint")
                )
            )
        return None

    def calibrate_model_projector(
        self,
        model_id: str,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        *,
        anchor_texts: list[str] | None = None,
        precomputed_embeddings: list[list[float]] | Any | None = None,
        layer_indices: list[int] | None = None,
        rank: int = 32,
    ) -> CrossSpaceProjector:
        """Fit and register a CrossSpaceProjector for a registered HF model."""
        model, tokenizer, profile = self.get_registered_model(model_id)
        resolved_layers = self._resolve_calibration_layers(profile, layer_indices)
        projector = CrossSpaceProjector.fit_from_model(
            model,
            tokenizer,
            embed_fn,
            model_id=model_id,
            anchor_texts=anchor_texts,
            precomputed_embeddings=precomputed_embeddings,
            layer_indices=resolved_layers,
            rank=rank,
        )
        self.tiered_store.register_projector(model_id, projector)
        return projector

    def calibrate_reverse_projector(
        self,
        model_id: str,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        *,
        sample_texts: list[str] | None = None,
        precomputed_embeddings: list[list[float]] | Any | None = None,
        layer_indices: list[int] | None = None,
        rank: int = 128,
    ) -> HiddenToEmbeddingProjector:
        """Fit and register a HiddenToEmbeddingProjector for a registered HF model."""
        model, tokenizer, profile = self.get_registered_model(model_id)
        resolved_layers = self._resolve_calibration_layers(profile, layer_indices)
        projector = HiddenToEmbeddingProjector.fit_from_model(
            model,
            tokenizer,
            embed_fn,
            model_id=model_id,
            sample_texts=sample_texts,
            precomputed_embeddings=precomputed_embeddings,
            layer_indices=resolved_layers,
            rank=rank,
        )
        self.tiered_store.register_reverse_projector(model_id, projector)
        return projector

    def calibrate_both_projectors(
        self,
        model_id: str,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        *,
        sample_texts: list[str] | None = None,
        precomputed_embeddings: list[list[float]] | Any | None = None,
        layer_indices: list[int] | None = None,
        forward_rank: int = 32,
        reverse_rank: int = 128,
        reg: float = 1.0,
    ) -> tuple[CrossSpaceProjector, HiddenToEmbeddingProjector]:
        """Calibrate forward and reverse projectors in a single batched forward pass."""
        model, tokenizer, profile = self.get_registered_model(model_id)
        texts = list(sample_texts) if sample_texts else list(_DEFAULT_ANCHOR_TEXTS)
        if not texts:
            raise ValueError("sample_texts must not be empty.")
        resolved_layers = self._resolve_calibration_layers(profile, layer_indices)

        last_hidden, pooled_hidden = _collect_calibration_hidden_states(
            model,
            tokenizer,
            texts,
            layer_indices=resolved_layers,
            collect_last=True,
            collect_pooled=True,
            batch_size=8,
        )
        embeddings = _resolve_calibration_embeddings(texts, embed_fn, precomputed_embeddings)

        fwd_proj = CrossSpaceProjector.fit_pairs(
            model_id=model_id,
            embeddings=embeddings,
            hidden_by_layer=last_hidden,
            rank=forward_rank,
            reg=reg,
        )
        rev_proj = HiddenToEmbeddingProjector.fit_pairs(
            model_id=model_id,
            hidden_by_layer=pooled_hidden,
            embeddings=embeddings,
            rank=reverse_rank,
            reg=reg,
        )
        self.tiered_store.register_projector(model_id, fwd_proj)
        self.tiered_store.register_reverse_projector(model_id, rev_proj)
        return fwd_proj, rev_proj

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

    def _prepare_hf_generation(
        self,
        model_id: str,
        prompt: str,
        packet: Any,
        *,
        max_new_tokens: int,
        use_kv_injection: bool,
        use_caa: bool,
        use_knn_lm: bool,
        use_steering: bool,
        use_lora: bool,
        tenant_id: str | None,
        intent: str | None,
    ) -> _PreparedHFGeneration:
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
        if use_caa and use_steering and packet is not None:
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
        knn_processor: KNNMemoryLogitsProcessor | None = None
        if use_knn_lm and spec.knn_enabled:
            mem_pairs: list[tuple[str, float]] = []
            for m in getattr(packet, "all_memories", [])[:12]:
                txt = str(getattr(getattr(m, "record", None), "text", "") or "").strip()
                if txt:
                    rel = float(getattr(m, "relevance_score", 0.5) or 0.5)
                    mem_pairs.append((txt, rel))
            datastore = KNNMemoryDatastore.build(model, tokenizer, mem_pairs) if mem_pairs else None
            knn_processor = KNNMemoryLogitsProcessor(
                datastore,
                base_lambda=spec.knn_lambda or 0.25,
                static_logit_bias=spec.logit_bias,
            )
            logits_processors.append(knn_processor)
            if datastore is not None and len(datastore) > 0:
                depths_applied.append(IntrinsicDepth.KNN_LM.value)
            if spec.logit_bias:
                depths_applied.append(IntrinsicDepth.LOGIT.value)
        elif spec.logit_bias:
            knn_processor = KNNMemoryLogitsProcessor(None, static_logit_bias=spec.logit_bias)
            logits_processors.append(knn_processor)
            depths_applied.append(IntrinsicDepth.LOGIT.value)

        # 5. I-3 Activation Steering vectors
        vectors_by_layer: dict[int, list[float]] = {}
        steer_scale = spec.steering_scale
        steer_layers = list(spec.steering_layer_indices)
        if use_steering and packet is not None:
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

        # 6. I-8 LoRA adapter activation
        lora_ctx: Any = contextlib.nullcontext()
        if use_lora and spec.lora_adapter_id:
            lora_ctx = self.lora_manager.activate_adapter(spec.lora_adapter_id)
            depths_applied.append(IntrinsicDepth.WEIGHT_LORA.value)

        return _PreparedHFGeneration(
            model=model,
            tokenizer=tokenizer,
            profile=profile,
            device=device,
            prompt_ids=prompt_ids,
            prompt_len=prompt_len,
            spec=spec,
            depths_applied=depths_applied,
            gen_inputs=gen_inputs,
            logits_processors=logits_processors,
            knn_processor=knn_processor,
            vectors_by_layer=vectors_by_layer,
            steer_scale=steer_scale,
            steer_layers=steer_layers,
            lora_ctx=lora_ctx,
        )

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

        prep = self._prepare_hf_generation(
            model_id,
            prompt,
            packet,
            max_new_tokens=max_new_tokens,
            use_kv_injection=use_kv_injection,
            use_caa=use_caa,
            use_knn_lm=use_knn_lm,
            use_steering=use_steering,
            use_lora=use_lora,
            tenant_id=tenant_id,
            intent=intent,
        )
        model = prep.model
        tokenizer = prep.tokenizer

        steer_ctx: Any = contextlib.nullcontext()
        if use_steering and prep.vectors_by_layer and prep.steer_scale > 0.0:
            steer_ctx = self.controller.activation_engine.steer_model(
                model,
                prep.vectors_by_layer,
                scale=prep.steer_scale,
                layer_indices=prep.steer_layers,
                decay_gamma=prep.spec.steering_decay_gamma,
                last_token_only_prefill=True,
            )
            prep.depths_applied.append(IntrinsicDepth.ACTIVATION.value)

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = getattr(model.config, "eos_token_id", 0)

        gen_kwargs: dict[str, Any] = {
            **prep.gen_inputs,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": int(pad_id) if isinstance(pad_id, int) else 0,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
        if len(prep.logits_processors) > 0:
            gen_kwargs["logits_processor"] = prep.logits_processors

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad(), steer_ctx, prep.lora_ctx:
                output_ids = model.generate(**gen_kwargs)
        finally:
            if was_training:
                model.train()

        gen_token_ids = [int(x) for x in output_ids[0, prep.prompt_len :].tolist()]
        text = _decode_tokens(tokenizer, gen_token_ids)

        return {
            "text": text,
            "generated_token_ids": gen_token_ids,
            "spec": prep.spec.to_dict(),
            "depths_applied": prep.depths_applied,
        }

    def stream_hf_subconscious(
        self,
        model_id: str,
        prompt: str,
        packet: Any = None,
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
        stop_strings: Sequence[str] | None = None,
        subconscious_hook: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        pool_window_size: int = 12,
        pool_recency_decay: float = 0.85,
        pool_ema_alpha: float = 0.08,
    ) -> Iterator[dict[str, Any]]:
        """Stepwise DynamicCache decoding loop with hidden-state resonance and mid-stream injection."""
        import torch

        prep = self._prepare_hf_generation(
            model_id,
            prompt,
            packet,
            max_new_tokens=max_new_tokens,
            use_kv_injection=use_kv_injection,
            use_caa=use_caa,
            use_knn_lm=use_knn_lm,
            use_steering=use_steering,
            use_lora=use_lora,
            tenant_id=tenant_id,
            intent=intent,
        )
        model = prep.model
        tokenizer = prep.tokenizer
        profile = prep.profile
        device = prep.device
        spec = prep.spec
        depths_applied = prep.depths_applied
        logits_processors = prep.logits_processors
        knn_processor = prep.knn_processor

        capture_layers = profile.resolve_steering_layers() or [0]
        steer_layers_union = sorted(set(prep.steer_layers) | set(capture_layers))
        initial_vectors = prep.vectors_by_layer if use_steering else {}
        initial_scale = (
            prep.steer_scale
            if (use_steering and prep.vectors_by_layer and prep.steer_scale > 0.0)
            else 0.0
        )
        if initial_vectors and initial_scale > 0.0:
            depths_applied.append(IntrinsicDepth.ACTIVATION.value)

        engine = self.controller.activation_engine
        steer_ctx = engine.steer_model_stateful(
            model,
            initial_vectors,
            scale=initial_scale,
            layer_indices=steer_layers_union,
            decay_gamma=spec.steering_decay_gamma,
            last_token_only_prefill=True,
        )
        capture_ctx = engine.capture_hidden_states(model, capture_layers)

        eos_ids = _resolve_eos_ids(tokenizer, model)
        pooler = HiddenStatePooler(
            window_size=pool_window_size,
            recency_decay=pool_recency_decay,
            ema_alpha=pool_ema_alpha,
        )

        all_token_ids: list[int] = list(prep.prompt_ids)
        visible_token_ids: list[int] = []
        visible_text = ""
        internal_text = ""
        subconscious_recalls: list[dict[str, Any]] = []
        cur_pos = prep.prompt_len

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with (
                torch.no_grad(),
                steer_ctx as active_steering_state,
                capture_ctx as capture_buf,
                prep.lora_ctx,
            ):
                # Initial prefill
                capture_buf.clear()
                prefill_inputs = {**prep.gen_inputs, "use_cache": True}
                out = model(**prefill_inputs)
                past_cache = out.past_key_values
                next_logits = out.logits[:, -1, :]
                cur_pos = _cache_seq_len(past_cache, prep.prompt_len)
                if capture_buf:
                    pooler.update(capture_buf, is_content_token=True, is_clause_boundary=False)

                for step in range(max(0, int(max_new_tokens))):
                    if len(logits_processors) > 0:
                        all_ids_tensor = torch.tensor(
                            [all_token_ids], dtype=torch.long, device=device
                        )
                        scores = logits_processors(all_ids_tensor, next_logits)
                    else:
                        scores = next_logits

                    if not do_sample or float(temperature) <= 1e-5:
                        next_id = int(torch.argmax(scores, dim=-1).item())
                    else:
                        probs = torch.softmax(scores.float() / float(temperature), dim=-1)
                        next_id = int(torch.multinomial(probs, num_samples=1).item())

                    if next_id in eos_ids:
                        break

                    visible_token_ids.append(next_id)
                    all_token_ids.append(next_id)
                    prev_visible_text = visible_text
                    visible_text = _decode_tokens(tokenizer, visible_token_ids)
                    delta_text = visible_text[len(prev_visible_text) :]
                    internal_text += delta_text

                    stop_matched = bool(
                        stop_strings and any(s and s in visible_text for s in stop_strings)
                    )
                    if stop_matched:
                        yield {
                            "event": "token",
                            "text": delta_text,
                            "token_id": next_id,
                            "step": step,
                        }
                        break

                    # Advance 1-token forward pass into DynamicCache
                    capture_buf.clear()
                    step_out = model(
                        input_ids=torch.tensor([[next_id]], dtype=torch.long, device=device),
                        past_key_values=past_cache,
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        attention_mask=torch.ones(
                            (1, cur_pos + 1), dtype=torch.long, device=device
                        ),
                        use_cache=True,
                    )
                    past_cache = step_out.past_key_values
                    next_logits = step_out.logits[:, -1, :]
                    cur_pos = _cache_seq_len(past_cache, cur_pos + 1)

                    if capture_buf:
                        pooler.update(
                            capture_buf,
                            is_content_token=any(c.isalnum() for c in delta_text),
                            is_clause_boundary=any(p in delta_text for p in ".?!;\n"),
                        )

                    yield {
                        "event": "token",
                        "text": delta_text,
                        "token_id": next_id,
                        "step": step,
                    }

                    if subconscious_hook is None:
                        continue

                    pooled_hidden = pooler.pooled()
                    rev_proj = self.tiered_store.get_reverse_projector(model_id)
                    projected_embedding = (
                        rev_proj.project(pooled_hidden)
                        if (rev_proj is not None and pooled_hidden)
                        else None
                    )
                    action = subconscious_hook(
                        {
                            "step": step,
                            "token_id": next_id,
                            "delta_text": delta_text,
                            "visible_text": visible_text,
                            "internal_text": internal_text,
                            "pooled_hidden": pooled_hidden,
                            "projected_embedding": projected_embedding,
                        }
                    )
                    if not isinstance(action, dict):
                        continue

                    action_type = action.get("type")
                    if action_type == "explicit_cue":
                        cue_str = str(action.get("cue_text") or "")
                        cue_ids = _encode_no_special(tokenizer, cue_str) if cue_str else []
                        if cue_ids:
                            capture_buf.clear()
                            cue_t = torch.tensor([cue_ids], dtype=torch.long, device=device)
                            pos_t = torch.arange(
                                cur_pos, cur_pos + len(cue_ids), dtype=torch.long, device=device
                            ).unsqueeze(0)
                            mask_t = torch.ones(
                                (1, cur_pos + len(cue_ids)), dtype=torch.long, device=device
                            )
                            cue_out = model(
                                input_ids=cue_t,
                                past_key_values=past_cache,
                                position_ids=pos_t,
                                attention_mask=mask_t,
                                use_cache=True,
                            )
                            past_cache = cue_out.past_key_values
                            next_logits = cue_out.logits[:, -1, :]
                            cur_pos = _cache_seq_len(past_cache, cur_pos + len(cue_ids))

                            all_token_ids.extend(cue_ids)
                            internal_text += cue_str
                            if not action.get("strip_from_visible", True):
                                visible_token_ids.extend(cue_ids)
                                visible_text = _decode_tokens(tokenizer, visible_token_ids)

                            recall_ev = {
                                "event": "subconscious_recall",
                                **action,
                                "kv_seq_len": cur_pos,
                            }
                            subconscious_recalls.append(dict(recall_ev))
                            yield recall_ev

                    elif action_type == "latent_steering":
                        new_vectors: dict[int, list[float]] = {}
                        raw_vbl = action.get("vectors_by_layer")
                        if isinstance(raw_vbl, Mapping) and raw_vbl:
                            new_vectors = {
                                int(k): [float(x) for x in v] for k, v in raw_vbl.items() if v
                            }
                        elif action.get("memory_embedding") is not None:
                            fwd_proj = self.tiered_store.get_projector(model_id)
                            if fwd_proj is not None:
                                mem_emb = action["memory_embedding"]
                                target_l = prep.steer_layers or capture_layers
                                for l_idx in target_l:
                                    with contextlib.suppress(Exception):
                                        vec, _rms = fwd_proj.project(mem_emb, l_idx)
                                        new_vectors[int(l_idx)] = vec.tolist()

                        if new_vectors and active_steering_state is not None:
                            target_scale = float(action.get("scale") or prep.steer_scale or 0.35)
                            active_steering_state.hot_swap(new_vectors, scale=target_scale)
                            if IntrinsicDepth.ACTIVATION.value not in depths_applied:
                                depths_applied.append(IntrinsicDepth.ACTIVATION.value)

                        bias_patch = action.get("logit_bias")
                        if isinstance(bias_patch, dict) and bias_patch:
                            if knn_processor is None:
                                knn_processor = KNNMemoryLogitsProcessor(None, static_logit_bias={})
                                logits_processors.append(knn_processor)
                            for tid_k, bias_v in bias_patch.items():
                                with contextlib.suppress(TypeError, ValueError):
                                    knn_processor.static_logit_bias[str(int(tid_k))] = float(bias_v)
                            if IntrinsicDepth.LOGIT.value not in depths_applied:
                                depths_applied.append(IntrinsicDepth.LOGIT.value)

                        recall_ev = {
                            "event": "subconscious_recall",
                            **action,
                            "kv_seq_len": cur_pos,
                        }
                        subconscious_recalls.append(dict(recall_ev))
                        yield recall_ev

                yield {
                    "event": "done",
                    "text": visible_text,
                    "internal_context_text": internal_text,
                    "generated_token_ids": list(visible_token_ids),
                    "spec": spec.to_dict(),
                    "depths_applied": list(depths_applied),
                    "subconscious_recalls": list(subconscious_recalls),
                    "kv_seq_len": cur_pos,
                }
        finally:
            if was_training:
                model.train()

    def generate_hf_subconscious(
        self,
        model_id: str,
        prompt: str,
        packet: Any = None,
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
        stop_strings: Sequence[str] | None = None,
        subconscious_hook: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        pool_window_size: int = 12,
        pool_recency_decay: float = 0.85,
        pool_ema_alpha: float = 0.08,
    ) -> dict[str, Any]:
        """Execute stepwise DynamicCache decoding loop and return final generation summary."""
        summary: dict[str, Any] = {}
        for event in self.stream_hf_subconscious(
            model_id,
            prompt,
            packet,
            max_new_tokens=max_new_tokens,
            use_kv_injection=use_kv_injection,
            use_caa=use_caa,
            use_knn_lm=use_knn_lm,
            use_steering=use_steering,
            use_lora=use_lora,
            tenant_id=tenant_id,
            intent=intent,
            do_sample=do_sample,
            temperature=temperature,
            stop_strings=stop_strings,
            subconscious_hook=subconscious_hook,
            pool_window_size=pool_window_size,
            pool_recency_decay=pool_recency_decay,
            pool_ema_alpha=pool_ema_alpha,
        ):
            if event.get("event") == "done":
                summary = {k: v for k, v in event.items() if k != "event"}
        return summary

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
