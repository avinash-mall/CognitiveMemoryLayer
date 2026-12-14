"""Phases I-5, I-9 & I-10: ActiveCML Controller & Gating Unit.

Given a query and retrieved MemoryPacket (plus optional target_model / backend_hint),
decides:
1. Calibrated strength alpha in [0, 1] (based on retrieval sufficiency, memory
   confidence, somatic arousal, and CA1 reality monitoring).
2. Which intrinsic interfaces to activate for the resolved ModelProfile:
   - Logit Interface (I-2): model-aware token logit_bias + optional kNN-LM.
   - Activation Interface (I-3): calibrated CrossSpaceProjector / live CAA steering.
   - Synaptic KV Interface (I-4): DynamicCache, APC XML, Anthropic cache_control,
     or Gemini system_instruction.
   - Weight Adaptation Interface (I-8): dynamic LoRA adapter routing.
"""

from __future__ import annotations

import base64
import os
from typing import Any

import numpy as np

from ..memory.dmn import DefaultModeNetwork
from ..retrieval.reality_monitor import CA1RealityMonitor
from .activation_hooks import ActivationSteeringEngine
from .execution_manifest import ExecutionManifest, evaluate_manifest_divergence
from .logit_interface import LogitBiasSynthesizer
from .lora_router import DynamicLoRARouter
from .model_profiles import (
    BackendKind,
    ModelProfileRegistry,
    get_model_profile_registry,
)
from .prefix_synaptic import SynapticKVManager
from .schemas import IntrinsicDepth, IntrinsicInjectionSpec
from .tiered_store import TieredIntrinsicStore, get_tiered_intrinsic_store


class IntrinsicController:
    """ActiveCML Controller & Gating Unit coordinating all intrinsic memory depths."""

    def __init__(
        self,
        *,
        logit_synthesizer: LogitBiasSynthesizer | None = None,
        activation_engine: ActivationSteeringEngine | None = None,
        synaptic_kv: SynapticKVManager | None = None,
        lora_router: DynamicLoRARouter | None = None,
        profile_registry: ModelProfileRegistry | None = None,
        tiered_store: TieredIntrinsicStore | None = None,
    ) -> None:
        self.profile_registry = profile_registry or get_model_profile_registry()
        self.tiered_store = tiered_store or get_tiered_intrinsic_store()
        self.logit_synthesizer = logit_synthesizer or LogitBiasSynthesizer(
            profile_registry=self.profile_registry
        )
        self.activation_engine = activation_engine or ActivationSteeringEngine()
        self.synaptic_kv = synaptic_kv or SynapticKVManager()
        self.lora_router = lora_router or DynamicLoRARouter()

    def compute_spec(
        self,
        packet: Any,
        *,
        tenant_id: str | None = None,
        intent: str | None = None,
        target_hidden_dim: int | None = None,
        target_model: str | None = None,
        backend_hint: str | None = None,
        caa_vectors: dict[int, tuple[list[float], float]] | None = None,
        include_full_vectors: bool = False,
    ) -> IntrinsicInjectionSpec:
        """Evaluate the MemoryPacket and synthesize a model-aware IntrinsicInjectionSpec."""
        del include_full_vectors  # Applied when serializing via spec.to_dict(...)
        profile = self.profile_registry.resolve(target_model, backend_hint=backend_hint)
        all_mems = list(getattr(packet, "all_memories", []))

        if not all_mems:
            return IntrinsicInjectionSpec(
                enabled=True,
                selected_depths=[IntrinsicDepth.NONE.value],
                gate_strength=0.0,
                routing_reason="No retrieved memories to inject intrinsically.",
                target_model=target_model,
                model_family=profile.family.value,
                backend_kind=profile.backend.value,
            )

        # 1. Calibrate gate strength alpha in [0.15, 1.0]
        suff = getattr(packet, "sufficiency", None) or {}
        top_strength = float(suff.get("evidence_strength", 0.0) or 0.0)
        if top_strength <= 0.0 and all_mems:
            top_strength = max(float(getattr(m, "relevance_score", 0.5) or 0.5) for m in all_mems)

        mean_conf = sum(
            float(getattr(getattr(m, "record", None), "confidence", 0.5) or 0.5)
            for m in all_mems[:8]
        ) / max(1, min(len(all_mems), 8))

        max_arousal = 0.0
        for m in all_mems[:8]:
            meta = getattr(getattr(m, "record", None), "metadata", None) or {}
            somatic = meta.get("somatic_marker")
            if isinstance(somatic, dict):
                max_arousal = max(max_arousal, float(somatic.get("arousal", 0.0) or 0.0))

        gate_strength = min(
            1.0,
            max(
                0.15,
                round(0.50 * min(1.0, top_strength) + 0.35 * mean_conf + 0.15 * max_arousal, 3),
            ),
        )

        # 2. CA1 Reality Monitoring
        query = str(getattr(packet, "query", "") or "")
        verdict = CA1RealityMonitor.inspect(query, all_mems)
        skipped_depths: dict[str, str] = {}

        # 3. I-2 Logit Interface + optional kNN-LM
        if profile.capabilities.supports_logit_bias:
            logit_bias, boosted, suppressed = self.logit_synthesizer.synthesize(
                packet,
                gate_strength=gate_strength,
                unverified_presuppositions=verdict.unverified_presuppositions,
                target_model=target_model,
            )
            if target_model is not None and not logit_bias:
                skipped_depths[IntrinsicDepth.LOGIT.value] = (
                    "tokenizer_unavailable_or_no_anchor_tokens"
                )
        else:
            logit_bias, boosted, suppressed = {}, [], []
            skipped_depths[IntrinsicDepth.LOGIT.value] = (
                f"{profile.family.value}_logit_bias_unsupported"
            )

        knn_enabled = bool(
            profile.capabilities.supports_knn_lm and profile.backend == BackendKind.HF_WHITEBOX
        )
        knn_lambda = round(min(0.45, 0.25 * gate_strength), 4) if knn_enabled else 0.0

        # 4. I-3 Activation Steering Interface
        steer_vec: list[float] = []
        steer_scale: float = 0.0
        steer_layers: list[int] = []
        steer_source: str = "none"
        steer_vectors_b64: dict[str, str] = {}
        steer_layer_scales: dict[str, float] = {}
        if target_model is not None:
            focus = "constraint" if getattr(packet, "constraints", None) else "factual"
            target_layers = profile.resolve_steering_layers(memory_focus=focus)
            has_calibrated_projector = self.tiered_store.get_projector(target_model) is not None
            if not (profile.capabilities.supports_activation_steering or has_calibrated_projector):
                steer_layers = target_layers
                skipped_depths[IntrinsicDepth.ACTIVATION.value] = (
                    f"{profile.backend.value}_no_activation_hook_access"
                )
            else:
                by_layer, steer_scale, steer_layers, steer_source = (
                    self.activation_engine.synthesize_steering_vectors_by_layer(
                        packet,
                        gate_strength=gate_strength,
                        target_model=target_model,
                        tiered_store=self.tiered_store,
                        caa_vectors=caa_vectors,
                        layer_indices=target_layers,
                    )
                )
                if by_layer:
                    steer_vec = next(iter(by_layer.values()))
                    projector = self.tiered_store.get_projector(target_model)
                    try:
                        rho = float(os.environ.get("CML_STEERING_RHO", "0.035"))
                    except ValueError:
                        rho = 0.035
                    for layer_idx, unit_vec in by_layer.items():
                        layer_rms = 1.0
                        if projector is not None and projector.layers:
                            if layer_idx in projector.layers:
                                layer_rms = float(projector.layers[layer_idx][3])
                            else:
                                nearest_idx = min(
                                    projector.layers.keys(),
                                    key=lambda k: abs(k - layer_idx),
                                )
                                layer_rms = float(projector.layers[nearest_idx][3])
                        eff_scale = round(
                            min(4.0, max(0.05, rho * gate_strength * layer_rms)),
                            4,
                        )
                        scaled_arr = np.asarray(unit_vec, dtype=np.float32) * eff_scale
                        steer_vectors_b64[str(layer_idx)] = base64.b64encode(
                            scaled_arr.astype("<f2").tobytes()
                        ).decode("ascii")
                        steer_layer_scales[str(layer_idx)] = eff_scale
                else:
                    skipped_depths[IntrinsicDepth.ACTIVATION.value] = (
                        "uncalibrated_projector_and_no_caa"
                    )
        else:
            steer_vec, steer_scale, steer_layers, steer_source = (
                self.activation_engine.synthesize_steering_vector(
                    packet,
                    gate_strength=gate_strength,
                    target_dim=target_hidden_dim,
                    return_source=True,
                )
            )

        # 5. I-4 Synaptic KV-Prefix Interface
        canonical_prefix, prefix_hash, engram_ids = self.synaptic_kv.build_canonical_prefix(packet)
        anthropic_blocks: list[dict[str, Any]] = []
        gemini_prefix: str | None = None
        if profile.capabilities.supports_anthropic_cache_control:
            provider_cache_format = "anthropic_ephemeral"
            anthropic_blocks = self.synaptic_kv.build_anthropic_blocks(canonical_prefix)
        elif profile.capabilities.supports_gemini_context_cache:
            provider_cache_format = "gemini_system"
            gemini_prefix = self.synaptic_kv.build_gemini_prefix(canonical_prefix)
        elif profile.capabilities.supports_kv_cache_injection:
            provider_cache_format = "hf_dynamic_cache"
        else:
            provider_cache_format = "apc_xml"

        # 6. I-8 Dynamic LoRA Routing
        is_mentalizing = DefaultModeNetwork.is_mentalizing_query(query)
        if target_model is not None and not (
            profile.capabilities.supports_peft_lora
            or profile.capabilities.supports_vllm_lora_model_routing
        ):
            lora_id, lora_domain = None, None
            skipped_depths[IntrinsicDepth.WEIGHT_LORA.value] = (
                f"{profile.backend.value}_no_lora_routing"
            )
        else:
            lora_id, lora_domain = self.lora_router.route(
                tenant_id=tenant_id,
                intent=intent,
                is_mentalizing=is_mentalizing,
                registered_only=(target_model is not None),
            )
            if target_model is not None and lora_id is None:
                skipped_depths[IntrinsicDepth.WEIGHT_LORA.value] = (
                    "no_registered_adapter_for_context"
                )

        selected_depths: list[str] = []
        if logit_bias:
            selected_depths.append(IntrinsicDepth.LOGIT.value)
        if knn_enabled:
            selected_depths.append(IntrinsicDepth.KNN_LM.value)
        if steer_vec:
            selected_depths.append(IntrinsicDepth.ACTIVATION.value)
        if canonical_prefix:
            selected_depths.append(IntrinsicDepth.SYNAPTIC_KV.value)
        if lora_id:
            selected_depths.append(IntrinsicDepth.WEIGHT_LORA.value)

        active_manifest = ExecutionManifest.build(
            model_id=profile.model_id,
            extractor_version="v3.4",
            backend_kind=profile.backend.value,
            dispatch_path=provider_cache_format,
            verdict_inputs={
                "query": query,
                "selected_depths": selected_depths,
                "memory_count": len(all_mems),
            },
        )
        diverged_mem_ids: list[str] = []
        for m in all_mems[:8]:
            rec = getattr(m, "record", None)
            m_meta = getattr(rec, "metadata", None) or {}
            stored_man = ExecutionManifest.from_dict(m_meta.get("execution_manifest"))
            if stored_man is not None:
                div = evaluate_manifest_divergence(stored_man, active_manifest)
                if div.diverged:
                    diverged_mem_ids.append(str(getattr(rec, "id", "")))
        manifest_payload = active_manifest.to_dict()
        if diverged_mem_ids:
            manifest_payload["context_diverged_memory_ids"] = diverged_mem_ids
            gate_strength = round(max(0.15, gate_strength * 0.85), 3)

        return IntrinsicInjectionSpec(
            enabled=True,
            selected_depths=selected_depths or [IntrinsicDepth.NONE.value],
            gate_strength=gate_strength,
            routing_reason=(
                f"Calibrated gate={gate_strength:.2f} (strength={top_strength:.2f}, "
                f"conf={mean_conf:.2f}, arousal={max_arousal:.2f}, "
                f"ca1_mismatch={verdict.has_mismatch}, model={profile.model_id})"
            ),
            target_model=target_model,
            model_family=profile.family.value,
            backend_kind=profile.backend.value,
            skipped_depths=skipped_depths,
            logit_bias=logit_bias,
            boosted_terms=boosted,
            suppressed_terms=suppressed,
            knn_enabled=knn_enabled,
            knn_lambda=knn_lambda,
            steering_layer_indices=steer_layers,
            steering_vector=steer_vec,
            steering_scale=steer_scale,
            steering_source=steer_source,
            steering_vectors_b64=steer_vectors_b64,
            steering_layer_scales=steer_layer_scales,
            synaptic_prefix_hash=prefix_hash or None,
            canonical_kv_prefix=canonical_prefix or None,
            kv_engram_ids=engram_ids,
            provider_cache_format=provider_cache_format,
            anthropic_system_blocks=anthropic_blocks,
            gemini_system_prefix=gemini_prefix,
            lora_adapter_id=lora_id,
            lora_domain=lora_domain,
            execution_manifest=manifest_payload,
        )


_DEFAULT_INTRINSIC_CONTROLLER: IntrinsicController | None = None


def get_intrinsic_controller() -> IntrinsicController:
    """Return singleton IntrinsicController instance."""
    global _DEFAULT_INTRINSIC_CONTROLLER
    if _DEFAULT_INTRINSIC_CONTROLLER is None:
        _DEFAULT_INTRINSIC_CONTROLLER = IntrinsicController()
    return _DEFAULT_INTRINSIC_CONTROLLER
