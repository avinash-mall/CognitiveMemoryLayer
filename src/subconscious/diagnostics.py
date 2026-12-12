"""ActiveCML Steering Diagnostics Engine (White-Box HF Hooks & Reasoning Counterfactuals)."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from typing import Any, cast

import httpx

from ..core.config import get_settings
from ..core.enums import MemorySource, MemoryStatus, MemoryType
from ..core.schemas import MemoryPacket, MemoryRecord, Provenance, RetrievedMemory
from ..retrieval.packet_builder import MemoryPacketBuilder
from .accumulator import SubconsciousSession, strip_recalled_tags
from .resonance_index import (
    SubconsciousProbeEngine,
    TenantResonanceIndex,
    _extract_lexical_features,
    extract_prompt_anchors,
    get_tenant_resonance_registry,
)
from .schemas import SUBCONSCIOUS_SYSTEM_CONDITIONING, SubconsciousConfig
from .stream_orchestrator import (
    _STOP_TOKENS,
    SubconsciousStreamOrchestrator,
    _extract_trailing_clauses,
    _format_hf_prompt,
    _is_hf_model_registered,
    _render_completion_prompt,
    _split_think_and_visible,
)

_CLAUSE_PUNCT_CHARS = frozenset(".?!;\n")
_RECALLED_MARKER_RE = re.compile(r"\n?\[Recalled:\s*[\s\S]*?\]\n?", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def _decode_token_safe(tokenizer: Any, token_id: int) -> str:
    if tokenizer is None:
        return f"<{token_id}>"
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        with contextlib.suppress(Exception):
            return str(decode_fn([int(token_id)], skip_special_tokens=False))
        with contextlib.suppress(Exception):
            return str(decode_fn([int(token_id)]))
    return f"<{token_id}>"


def _encode_ids_safe(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=True)
        except TypeError:
            ids = tokenizer.encode(text)
        return [int(x) for x in ids] or [1]
    out = tokenizer(text, return_tensors=None)
    raw = out["input_ids"]
    if raw and isinstance(raw[0], list):
        return [int(x) for x in raw[0]] or [1]
    return [int(x) for x in raw] or [1]


def _resolve_decoder_layers(model: Any) -> list[Any]:
    from ..intrinsic.activation_hooks import ActivationSteeringEngine

    return ActivationSteeringEngine._resolve_model_layers(model)


def _extract_candidate_anchors(
    packet: Any,
    index: TenantResonanceIndex | None,
    prompt: str,
    *,
    recalls: list[dict[str, Any]] | None = None,
    max_anchors: int = 8,
) -> list[str]:
    """Derive distinctive proper-noun / identifier anchors absent from the initial prompt."""
    prompt_anchors = extract_prompt_anchors(prompt)
    source_texts: list[str] = []

    if recalls:
        for rec in recalls:
            txt = str(rec.get("raw_text") or rec.get("formatted_cue") or "").strip()
            if txt:
                source_texts.append(txt)

    if not source_texts:
        packet_ids: set[str] = set()
        packet_texts: list[str] = []
        for mem in getattr(packet, "all_memories", []) or []:
            mem_rec = getattr(mem, "record", None)
            if mem_rec is None:
                continue
            mid = str(getattr(mem_rec, "id", "") or "")
            if mid:
                packet_ids.add(mid)
            txt = str(getattr(mem_rec, "text", "") or "").strip()
            if txt:
                packet_texts.append(txt)

        non_packet_texts: list[str] = []
        if index is not None:
            for entry in getattr(index, "entries", []) or []:
                if entry.memory_id not in packet_ids and entry.text.strip():
                    non_packet_texts.append(entry.text.strip())

        source_texts = non_packet_texts + packet_texts

    seen: set[str] = set()
    derived: list[str] = []
    for txt in source_texts:
        _, raw_anchors = _extract_lexical_features(txt)
        for anc in sorted(raw_anchors):
            low = anc.lower().strip()
            if len(low) < 2 or low in prompt_anchors or low in seen:
                continue
            parts = [p for p in re.split(r"[-_]+", low) if p]
            if parts and all(p in prompt_anchors for p in parts):
                continue
            seen.add(low)
            derived.append(low)
            if len(derived) >= max_anchors:
                return derived
    return derived


def _match_anchors(text: str, anchors: list[str]) -> list[str]:
    if not text or not anchors:
        return []
    low = text.lower()
    matched: list[str] = []
    seen: set[str] = set()
    for anc in anchors:
        norm = anc.strip()
        if not norm:
            continue
        norm_low = norm.lower()
        if norm_low in seen:
            continue
        if norm_low in low:
            seen.add(norm_low)
            matched.append(norm)
    return matched


def _strip_think_markers(text: str) -> str:
    cleaned = strip_recalled_tags(text or "")
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    cleaned = _THINK_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


def _split_around_first_recall(internal_context_text: str) -> tuple[str, str, str]:
    """Split raw internal text at first [Recalled: ...] into (pre_raw, pre_think, post_think)."""
    raw = internal_context_text or ""
    idx = raw.find("\n[Recalled:")
    if idx == -1:
        idx = raw.find("[Recalled:")
    if idx == -1:
        return "", "", ""

    pre_raw = raw[:idx]
    pre_lower = pre_raw.lower()
    has_open = "<think>" in pre_lower
    has_close = "</think>" in pre_lower

    if has_open or has_close:
        pre_think, _ = _split_think_and_visible(pre_raw, strip_tags=True)
    else:
        pre_think = _strip_think_markers(pre_raw)

    close_bracket = raw.find("]", idx)
    after_cue = raw[close_bracket + 1 :] if close_bracket != -1 else ""

    if has_open and not has_close:
        close_match = _THINK_CLOSE_RE.search(after_cue)
        post_raw = after_cue[: close_match.start()] if close_match else after_cue
        post_think = _strip_think_markers(post_raw)
    else:
        post_think, _ = _split_think_and_visible(after_cue, strip_tags=True)

    return pre_raw, pre_think, post_think


def _build_arm_dict(
    *,
    arm: str,
    thinking_text: str,
    pre_injection_thinking: str,
    post_injection_thinking: str,
    visible_text: str,
    stream_interrupts: int,
    subconscious_recalls: list[dict[str, Any]],
    anchors: list[str],
    applied_mechanisms: list[str],
    elapsed_ms: float,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "thinking_text": thinking_text,
        "pre_injection_thinking": pre_injection_thinking,
        "post_injection_thinking": post_injection_thinking,
        "visible_text": visible_text,
        "thinking_chars": len(thinking_text),
        "stream_interrupts": int(stream_interrupts),
        "subconscious_recalls": list(subconscious_recalls),
        "matched_anchors_in_thinking": _match_anchors(thinking_text, anchors),
        "matched_anchors_in_answer": _match_anchors(visible_text, anchors),
        "applied_mechanisms": list(applied_mechanisms),
        "elapsed_ms": round(float(elapsed_ms), 2),
    }


def _cosine_sim_1d(a: Any, b: Any) -> float:
    import torch

    a_f = a.detach().float().reshape(-1)
    b_f = b.detach().float().reshape(-1)
    if a_f.shape != b_f.shape or a_f.numel() == 0:
        return 0.0
    denom = float(a_f.norm().item() * b_f.norm().item())
    if denom <= 1e-12:
        return 0.0
    val = float(torch.dot(a_f, b_f).item() / denom)
    return max(-1.0, min(1.0, val))


def _ensure_fallback_packet(
    packet: Any,
    index: TenantResonanceIndex,
    *,
    tenant_id: str,
    query: str,
    max_results: int,
) -> Any:
    """Build a synthetic MemoryPacket from TenantResonanceIndex when orchestrator.read is empty."""
    existing = list(getattr(packet, "all_memories", []) or [])
    if existing or not index.entries:
        return packet

    retrieved: list[RetrievedMemory] = []
    for entry in index.entries[: max(1, max_results)]:
        try:
            mtype = MemoryType(entry.memory_type)
        except ValueError:
            mtype = MemoryType.SEMANTIC_FACT
        emb = index.get_embedding(entry.memory_id)
        rec = MemoryRecord(
            tenant_id=tenant_id,
            type=mtype,
            status=MemoryStatus.ACTIVE,
            text=entry.text,
            key=entry.key or None,
            embedding=emb,
            confidence=float(entry.confidence or 0.85),
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            metadata=dict(entry.metadata or {}),
        )
        retrieved.append(
            RetrievedMemory(record=rec, relevance_score=0.85, retrieval_source="cache")
        )

    return MemoryPacket(
        query=query,
        facts=retrieved,
        retrieval_meta=dict(getattr(packet, "retrieval_meta", None) or {}),
    )


def _is_sham_hallucinated(sham_visible_text: str, sham_cue_text: str, prompt: str) -> bool:
    vis_low = (sham_visible_text or "").lower()
    if not vis_low:
        return False
    cue_low = (sham_cue_text or "").lower()
    for literal in ("building c", "watered"):
        if literal in cue_low and literal in vis_low:
            return True
    prompt_tokens, _ = _extract_lexical_features(prompt)
    sham_tokens, sham_anchors = _extract_lexical_features(sham_cue_text)
    distinctive = (sham_tokens | sham_anchors) - prompt_tokens
    hits = [tok for tok in distinctive if len(tok) >= 4 and tok in vis_low]
    return len(hits) >= 2


def format_steering_report_markdown(result: dict[str, Any]) -> str:
    """Format a SteeringDiagnosticVerifier payload into a human-readable Markdown report."""
    lines: list[str] = []
    mode = result.get("verification_mode", "unknown")
    model = result.get("target_model", "")
    provider = result.get("provider_used", "")
    steered = bool(result.get("thinking_steered"))
    elapsed_ms = float(result.get("elapsed_ms", 0.0) or 0.0)

    lines.append("# ActiveCML Steering Diagnostic Report")
    lines.append("")
    lines.append(f"- **Target Model**: `{model}` (`{provider}`)")
    lines.append(f"- **Verification Mode**: `{mode}`")
    lines.append(f"- **Thinking Steered**: `{'PASS' if steered else 'FAIL'}` (`{steered}`)")
    if result.get("sham_control_ignored") is not None:
        lines.append(f"- **Sham Control Ignored**: `{result['sham_control_ignored']}`")
    if result.get("whitebox_hidden_shifted") is not None:
        lines.append(f"- **White-Box Hidden Shifted**: `{result['whitebox_hidden_shifted']}`")
    if result.get("whitebox_output_diverged") is not None:
        lines.append(f"- **White-Box Output Diverged**: `{result['whitebox_output_diverged']}`")
    if result.get("first_divergent_step") is not None:
        lines.append(f"- **First Divergent Step**: `{result['first_divergent_step']}`")
    if result.get("kl_divergence") is not None:
        lines.append(f"- **Next-Token KL Divergence**: `{result['kl_divergence']:.6f}`")
    if result.get("max_layer_l2_shift") is not None:
        lines.append(f"- **Max Layer L2 Shift**: `{result['max_layer_l2_shift']:.6f}`")
    if result.get("mean_target_alignment_delta") is not None:
        lines.append(
            f"- **Mean Target Alignment Delta**: `{result['mean_target_alignment_delta']:+.6f}`"
        )
    lines.append(f"- **Elapsed**: `{elapsed_ms:.2f} ms`")

    reasons = result.get("verdict_reasons") or []
    if reasons:
        lines.append("")
        lines.append("## Verdict Reasons")
        for r in reasons:
            lines.append(f"- {r}")

    arms: list[dict[str, Any]] = []
    for key in ("baseline_arm", "steered_arm", "sham_arm"):
        arm_obj = result.get(key)
        if isinstance(arm_obj, dict):
            arms.append(arm_obj)

    if arms:
        lines.append("")
        lines.append("## Arm Comparison")
        lines.append("")
        lines.append(
            "| Arm | Thinking Chars | Interrupts | Recalls | Thinking Anchors | Answer Anchors | Mechanisms | Elapsed (ms) |"
        )
        lines.append("| --- | ---: | ---: | ---: | --- | --- | --- | ---: |")
        for a in arms:
            t_anc = ", ".join(a.get("matched_anchors_in_thinking") or []) or "-"
            a_anc = ", ".join(a.get("matched_anchors_in_answer") or []) or "-"
            mechs = ", ".join(a.get("applied_mechanisms") or []) or "-"
            recalls = a.get("subconscious_recalls") or []
            lines.append(
                f"| `{a.get('arm')}` | {a.get('thinking_chars', 0)} | "
                f"{a.get('stream_interrupts', 0)} | {len(recalls)} | "
                f"{t_anc} | {a_anc} | {mechs} | {float(a.get('elapsed_ms', 0.0)):.2f} |"
            )

        lines.append("")
        lines.append("## Reasoning & Output Excerpts")
        for a in arms:
            lines.append("")
            lines.append(f"### `{a.get('arm')}`")
            if a.get("pre_injection_thinking"):
                lines.append(f"- **Pre-Injection `<think>`**: {a['pre_injection_thinking'][:300]}")
            if a.get("subconscious_recalls"):
                for rec in a["subconscious_recalls"]:
                    cue = rec.get("formatted_cue") or rec.get("raw_text") or ""
                    lines.append(f"- **Injected Cue**: `{cue[:240]}`")
            if a.get("post_injection_thinking"):
                lines.append(
                    f"- **Post-Injection `<think>`**: {a['post_injection_thinking'][:300]}"
                )
            elif a.get("thinking_text"):
                lines.append(f"- **`<think>`**: {a['thinking_text'][:300]}")
            lines.append(f"- **Visible Answer**: {str(a.get('visible_text') or '')[:300]}")

    layer_deltas = result.get("layer_deltas") or []
    if layer_deltas:
        lines.append("")
        lines.append("## White-Box Layer Hidden-State Perturbations")
        lines.append("")
        lines.append(
            "| Layer | Steered | L2 Shift | Cos Sim (Base vs Steered) | Align Before | Align After | Align Delta |"
        )
        lines.append("| ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for ld in layer_deltas:
            ab = (
                f"{ld['target_alignment_before']:+.4f}"
                if ld.get("target_alignment_before") is not None
                else "-"
            )
            aa = (
                f"{ld['target_alignment_after']:+.4f}"
                if ld.get("target_alignment_after") is not None
                else "-"
            )
            ad = (
                f"{ld['target_alignment_delta']:+.4f}"
                if ld.get("target_alignment_delta") is not None
                else "-"
            )
            lines.append(
                f"| {ld['layer_idx']} | {'yes' if ld['is_steered_layer'] else 'no'} | "
                f"{ld['l2_perturbation_norm']:.6f} | "
                f"{ld['cosine_similarity_base_vs_steered']:.6f} | {ab} | {aa} | {ad} |"
            )

    promoted = result.get("top_promoted_tokens") or []
    suppressed = result.get("top_suppressed_tokens") or []
    if promoted or suppressed:
        lines.append("")
        lines.append("## White-Box Logit Shifts")
        for title, items in (
            ("### Top Promoted Tokens", promoted),
            ("### Top Suppressed Tokens", suppressed),
        ):
            if not items:
                continue
            lines.append("")
            lines.append(title)
            lines.append("")
            lines.append(
                "| Token ID | Token | LogProb Base | LogProb Steered | Delta | Prob Base | Prob Steered |"
            )
            lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
            for tok in items:
                safe_tok = str(tok.get("token_text") or "").replace("|", "\\|").replace("\n", "\\n")
                lines.append(
                    f"| {tok['token_id']} | `{safe_tok}` | "
                    f"{tok['logprob_base']:.4f} | {tok['logprob_steered']:.4f} | "
                    f"{tok['logprob_delta']:+.4f} | {tok['prob_base']:.4f} | {tok['prob_steered']:.4f} |"
                )

    return "\n".join(lines)


class SteeringDiagnosticVerifier:
    """Verifies mid-generation subconscious & intrinsic steering across white-box HF and HTTP LLMs."""

    def __init__(
        self,
        orchestrator: Any,
        runtime: Any | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.runtime = runtime
        self.http_client = http_client

    def _get_runtime(self) -> Any | None:
        if self.runtime is not None:
            return self.runtime
        try:
            from ..intrinsic.runtime import get_intrinsic_runtime

            return get_intrinsic_runtime()
        except Exception:
            return None

    async def _read_initial_packet(
        self,
        *,
        tenant_id: str,
        query: str,
        max_results: int,
        target_model: str,
        fast_mode: bool,
        namespace: str | None,
        session_id: str | None,
    ) -> Any:
        read_kwargs: dict[str, Any] = {
            "tenant_id": tenant_id,
            "query": query,
            "max_results": max_results,
            "target_model": target_model,
            "skip_llm_probing": fast_mode,
        }
        if namespace is not None:
            read_kwargs["namespace"] = namespace
        if session_id is not None:
            read_kwargs["working_memory_scope_id"] = session_id

        try:
            return await self.orchestrator.read(**read_kwargs)
        except TypeError as exc:
            err_msg = str(exc)
            for opt in ("target_model", "skip_llm_probing", "working_memory_scope_id", "namespace"):
                if opt in err_msg:
                    read_kwargs.pop(opt, None)
            return await self.orchestrator.read(**read_kwargs)

    async def verify(
        self,
        *,
        tenant_id: str,
        prompt: str,
        query: str | None = None,
        target_model: str | None = None,
        provider: str = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        namespace: str | None = None,
        session_id: str | None = None,
        expected_anchors: list[str] | None = None,
        max_results: int = 2,
        max_new_tokens: int = 512,
        include_sham_control: bool = True,
        sham_cue_text: str = "Office plants in Building C are watered every alternate Wednesday morning.",
        zero_prompt_ablation: bool = True,
        top_k_logits: int = 10,
        fast_mode: bool = True,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run controlled causal steering diagnostics and return metrics + markdown report."""
        t_start = time.perf_counter()
        settings = get_settings()
        intrinsic_cfg = getattr(settings, "intrinsic", None)
        effective_model = (
            target_model
            or getattr(intrinsic_cfg, "default_target_model", None)
            or settings.llm_internal.model
        )
        effective_query = query or prompt
        runtime = self._get_runtime()
        hf_registered = _is_hf_model_registered(runtime, effective_model)

        if provider == "hf_whitebox" or (provider == "auto" and hf_registered):
            if runtime is None or not callable(getattr(runtime, "get_registered_model", None)):
                raise RuntimeError("White-box HuggingFace runtime is unavailable.")
            if not hf_registered:
                raise ValueError(
                    f"Model '{effective_model}' is not registered in the white-box HF runtime."
                )
            return await self._verify_whitebox_hf(
                t_start=t_start,
                runtime=runtime,
                tenant_id=tenant_id,
                prompt=prompt,
                effective_query=effective_query,
                effective_model=effective_model,
                system_prompt=system_prompt,
                namespace=namespace,
                session_id=session_id,
                expected_anchors=expected_anchors,
                max_results=max_results,
                max_new_tokens=max_new_tokens,
                zero_prompt_ablation=zero_prompt_ablation,
                top_k_logits=top_k_logits,
                fast_mode=fast_mode,
            )

        return await self._verify_reasoning_counterfactual(
            t_start=t_start,
            runtime=runtime,
            tenant_id=tenant_id,
            prompt=prompt,
            effective_query=effective_query,
            effective_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            namespace=namespace,
            session_id=session_id,
            expected_anchors=expected_anchors,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            include_sham_control=include_sham_control,
            sham_cue_text=sham_cue_text,
            fast_mode=fast_mode,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            extra_body=extra_body,
        )

    async def _verify_whitebox_hf(
        self,
        *,
        t_start: float,
        runtime: Any,
        tenant_id: str,
        prompt: str,
        effective_query: str,
        effective_model: str,
        system_prompt: str,
        namespace: str | None,
        session_id: str | None,
        expected_anchors: list[str] | None,
        max_results: int,
        max_new_tokens: int,
        zero_prompt_ablation: bool,
        top_k_logits: int,
        fast_mode: bool,
    ) -> dict[str, Any]:
        settings = get_settings()
        ttl_seconds = float(getattr(settings.subconscious, "resonance_cache_ttl_seconds", 60.0))

        packet = await self._read_initial_packet(
            tenant_id=tenant_id,
            query=effective_query,
            max_results=max_results,
            target_model=effective_model,
            fast_mode=fast_mode,
            namespace=namespace,
            session_id=session_id,
        )
        index: TenantResonanceIndex = await get_tenant_resonance_registry().get_or_hydrate(
            self.orchestrator,
            tenant_id,
            namespace=namespace,
            ttl_seconds=ttl_seconds,
        )
        effective_packet = _ensure_fallback_packet(
            packet,
            index,
            tenant_id=tenant_id,
            query=effective_query,
            max_results=max_results,
        )

        clean_expected = [a.strip() for a in (expected_anchors or []) if a and a.strip()]
        effective_anchors = clean_expected or _extract_candidate_anchors(
            effective_packet, index, prompt
        )

        probe_engine = SubconsciousProbeEngine()
        associative_adapter = getattr(
            getattr(self.orchestrator, "retriever", None), "associative_adapter", None
        )
        hypergraph = getattr(getattr(self.orchestrator, "neocortical", None), "hypergraph", None)
        prompt_anchors = extract_prompt_anchors(prompt)
        sub_cfg = SubconsciousConfig(
            injection_style="explicit_cue",
            firing_threshold=0.36,
            refractory_tokens=64,
            max_injections_per_turn=3,
            strip_recall_tags=True,
        )

        def _run_hf_sync() -> dict[str, Any]:
            import torch

            from ..intrinsic.activation_hooks import (
                ActivationSteeringEngine,
                ContrastiveSteeringExtractor,
            )
            from ..intrinsic.logit_interface import (
                KNNMemoryDatastore,
                KNNMemoryLogitsProcessor,
                install_lm_head_hook,
            )
            from ..intrinsic.runtime import _decode_tokens, _resolve_eos_ids

            model, tokenizer, profile = runtime.get_registered_model(effective_model)
            install_lm_head_hook(model)
            decoder_layers = _resolve_decoder_layers(model)
            num_layers = len(decoder_layers)
            try:
                device: Any = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

            # Bare prompt for zero-prompt ablation (100% intrinsic signal)
            bare_hf_prompt = _format_hf_prompt(
                runtime,
                effective_model,
                prompt,
                system_prompt if not zero_prompt_ablation else "",
                SubconsciousConfig(injection_style="side_channel_only"),
            )
            if zero_prompt_ablation:
                steered_hf_prompt = bare_hf_prompt
            else:
                llm_ctx = MemoryPacketBuilder().to_llm_context(
                    effective_packet, prepend_synaptic_prefix=True
                )
                sys_parts = [
                    p for p in (llm_ctx, system_prompt, SUBCONSCIOUS_SYSTEM_CONDITIONING) if p
                ]
                steered_hf_prompt = _format_hf_prompt(
                    runtime,
                    effective_model,
                    prompt,
                    "\n\n".join(sys_parts),
                    sub_cfg,
                )

            prompt_ids = _encode_ids_safe(tokenizer, bare_hf_prompt)
            input_ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            # Synthesize intrinsic spec + live CAA fallback if forward projector is uncalibrated
            mem_lines: list[str] = []
            for m in getattr(effective_packet, "all_memories", [])[:6]:
                txt = str(getattr(getattr(m, "record", None), "text", "") or "").strip()
                if txt:
                    mem_lines.append(txt)
            if not mem_lines and index.entries:
                mem_lines = [e.text.strip() for e in index.entries[:3] if e.text.strip()]

            focus = "constraint" if getattr(effective_packet, "constraints", None) else "factual"
            raw_layers = profile.resolve_steering_layers(memory_focus=focus)
            steer_layers = (
                sorted({max(0, min(num_layers - 1, l_idx)) for l_idx in raw_layers})
                if num_layers > 0
                else []
            )
            if not steer_layers and num_layers > 0:
                steer_layers = [num_layers // 2]

            caa_vectors: dict[int, tuple[list[float], float]] = {}
            if mem_lines and steer_layers:
                caa_vectors = ContrastiveSteeringExtractor.extract(
                    model,
                    tokenizer,
                    prompt,
                    " ".join(mem_lines),
                    steer_layers,
                )

            ctrl = runtime.controller
            if hasattr(ctrl, "synthesize") and callable(ctrl.synthesize):
                spec = ctrl.synthesize(
                    effective_packet,
                    effective_model,
                    tenant_id=tenant_id,
                    caa_vectors=caa_vectors,
                )
            else:
                spec = ctrl.compute_spec(
                    effective_packet,
                    tenant_id=tenant_id,
                    target_model=effective_model,
                    caa_vectors=caa_vectors,
                )

            store = getattr(runtime, "tiered_store", None) or getattr(runtime, "store", None)
            vectors_by_layer: dict[int, list[float]] = {}
            steer_scale = float(getattr(spec, "steering_scale", 0.0) or 0.0)
            active_steer_layers = list(getattr(spec, "steering_layer_indices", []) or steer_layers)
            if effective_packet is not None and active_steer_layers:
                vectors_by_layer, layer_scale, layer_ids, _src = (
                    ctrl.activation_engine.synthesize_steering_vectors_by_layer(
                        effective_packet,
                        gate_strength=float(getattr(spec, "gate_strength", 0.7) or 0.7),
                        target_model=effective_model,
                        tiered_store=store,
                        caa_vectors=caa_vectors,
                        layer_indices=active_steer_layers,
                    )
                )
                if vectors_by_layer and layer_scale > 0.0:
                    steer_scale = layer_scale
                    active_steer_layers = layer_ids

            if not vectors_by_layer and caa_vectors:
                vectors_by_layer = {
                    int(k): list(v[0]) for k, v in caa_vectors.items() if v and v[0]
                }
                steer_scale = max(steer_scale, 0.25)
                active_steer_layers = sorted(vectors_by_layer.keys())

            # Build Depth-1 Logit / kNN-LM processor
            mem_pairs: list[tuple[str, float]] = []
            for m in getattr(effective_packet, "all_memories", [])[:12]:
                txt = str(getattr(getattr(m, "record", None), "text", "") or "").strip()
                if txt:
                    rel = float(getattr(m, "relevance_score", 0.5) or 0.5)
                    mem_pairs.append((txt, rel))

            logit_bias = dict(getattr(spec, "logit_bias", {}) or {})
            knn_processor: KNNMemoryLogitsProcessor | None = None
            if getattr(spec, "knn_enabled", False) and mem_pairs:
                datastore = KNNMemoryDatastore.build(model, tokenizer, mem_pairs)
                knn_processor = KNNMemoryLogitsProcessor(
                    datastore,
                    base_lambda=float(getattr(spec, "knn_lambda", 0.25) or 0.25),
                    static_logit_bias=logit_bias,
                )
            elif logit_bias:
                knn_processor = KNNMemoryLogitsProcessor(None, static_logit_bias=logit_bias)

            # Ensure steering hooks are installed BEFORE temporary probe hooks so probe captures post-steering states
            if active_steer_layers:
                ActivationSteeringEngine._ensure_persistent_hooks(
                    model, frozenset(int(i) for i in active_steer_layers)
                )

            captured_h: dict[int, torch.Tensor] = {}
            handles: list[Any] = []
            for l_idx, layer_mod in enumerate(decoder_layers):
                if not hasattr(layer_mod, "register_forward_hook"):
                    continue

                def _make_probe_hook(idx: int) -> Any:
                    def _probe_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                        hidden = out[0] if isinstance(out, tuple) else out
                        if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                            last = hidden[0, -1, :] if hidden.ndim >= 3 else hidden[-1, :]
                            captured_h[idx] = last.detach().float().cpu()
                        return out

                    return _probe_hook

                handles.append(layer_mod.register_forward_hook(_make_probe_hook(l_idx)))

            was_training = bool(getattr(model, "training", False))
            model.eval()
            base_h: dict[int, torch.Tensor] = {}
            steered_h: dict[int, torch.Tensor] = {}
            try:
                with torch.no_grad():
                    # Pass 0: Unsteered baseline forward pass
                    captured_h.clear()
                    out0 = model(input_ids=input_ids_t, use_cache=False)
                    base_h = dict(captured_h)
                    base_logits = out0.logits[0, -1].detach().float().cpu()

                    # Pass 1: Steered forward pass on exact same input_ids
                    captured_h.clear()
                    steer_ctx = (
                        ctrl.activation_engine.steer_model_stateful(
                            model,
                            vectors_by_layer,
                            scale=steer_scale,
                            layer_indices=active_steer_layers,
                            decay_gamma=float(getattr(spec, "steering_decay_gamma", 0.85) or 0.85),
                            last_token_only_prefill=True,
                        )
                        if vectors_by_layer and steer_scale > 0.0
                        else contextlib.nullcontext()
                    )
                    with steer_ctx:
                        out1 = model(input_ids=input_ids_t, use_cache=False)
                    steered_h = dict(captured_h)
                    raw_steered_logits = out1.logits[:, -1, :]
                    if knn_processor is not None:
                        raw_steered_logits = knn_processor(
                            cast("torch.LongTensor", input_ids_t), raw_steered_logits
                        )
                    steered_logits = raw_steered_logits[0].detach().float().cpu()
            finally:
                for h in handles:
                    with contextlib.suppress(Exception):
                        h.remove()
                if was_training:
                    model.train()

            # Compute per-layer deltas & target alignment
            rev_proj = store.get_reverse_projector(effective_model) if store is not None else None
            centroid = ctrl.activation_engine._compute_packet_centroid(effective_packet)
            centroid_t = torch.tensor(centroid, dtype=torch.float32) if centroid else None
            steered_set = set(active_steer_layers)
            layer_deltas: list[dict[str, Any]] = []
            align_deltas: list[float] = []
            max_l2_shift = 0.0

            for l_idx in range(num_layers):
                hb = base_h.get(l_idx)
                hs = steered_h.get(l_idx)
                if hb is not None and hs is not None:
                    l2_norm = float(torch.linalg.vector_norm(hs - hb).item())
                    cos_sim = _cosine_sim_1d(hb, hs)
                else:
                    l2_norm = 0.0
                    cos_sim = 1.0
                max_l2_shift = max(max_l2_shift, l2_norm)

                align_before: float | None = None
                align_after: float | None = None
                align_delta: float | None = None

                if hb is not None and hs is not None:
                    v_target = vectors_by_layer.get(l_idx)
                    if v_target:
                        vt = torch.tensor(v_target, dtype=torch.float32)
                        align_before = round(_cosine_sim_1d(hb, vt), 6)
                        align_after = round(_cosine_sim_1d(hs, vt), 6)
                        align_delta = round(align_after - align_before, 6)
                        align_deltas.append(align_delta)
                    elif (
                        rev_proj is not None and centroid_t is not None and l_idx in rev_proj.layers
                    ):
                        with contextlib.suppress(Exception):
                            eb = torch.tensor(
                                rev_proj.project(hb.numpy(), l_idx), dtype=torch.float32
                            )
                            es = torch.tensor(
                                rev_proj.project(hs.numpy(), l_idx), dtype=torch.float32
                            )
                            align_before = round(_cosine_sim_1d(eb, centroid_t), 6)
                            align_after = round(_cosine_sim_1d(es, centroid_t), 6)
                            align_delta = round(align_after - align_before, 6)
                            align_deltas.append(align_delta)

                layer_deltas.append(
                    {
                        "layer_idx": int(l_idx),
                        "is_steered_layer": l_idx in steered_set,
                        "l2_perturbation_norm": round(l2_norm, 6),
                        "cosine_similarity_base_vs_steered": round(cos_sim, 6),
                        "target_alignment_before": align_before,
                        "target_alignment_after": align_after,
                        "target_alignment_delta": align_delta,
                    }
                )

            mean_align_delta = (
                round(sum(align_deltas) / len(align_deltas), 6) if align_deltas else None
            )

            # Logit KL divergence & top promoted/suppressed tokens
            log_p_base = torch.log_softmax(base_logits, dim=-1)
            log_p_steered = torch.log_softmax(steered_logits, dim=-1)
            p_base = torch.exp(log_p_base)
            p_steered = torch.exp(log_p_steered)
            kl_val = float(
                torch.sum(p_steered * (log_p_steered - log_p_base)).clamp(min=0.0).item()
            )
            delta_logits = log_p_steered - log_p_base
            k_eff = min(max(1, int(top_k_logits)), int(delta_logits.shape[-1]))

            _, pos_ids = torch.topk(delta_logits, k=k_eff, largest=True)
            _, neg_ids = torch.topk(delta_logits, k=k_eff, largest=False)

            def _token_entry(tid_int: int) -> dict[str, Any]:
                return {
                    "token_id": tid_int,
                    "token_text": _decode_token_safe(tokenizer, tid_int),
                    "logprob_base": round(float(log_p_base[tid_int].item()), 6),
                    "logprob_steered": round(float(log_p_steered[tid_int].item()), 6),
                    "logprob_delta": round(float(delta_logits[tid_int].item()), 6),
                    "prob_base": round(float(p_base[tid_int].item()), 6),
                    "prob_steered": round(float(p_steered[tid_int].item()), 6),
                }

            top_promoted = [_token_entry(int(tid.item())) for tid in pos_ids]
            top_suppressed = [_token_entry(int(tid.item())) for tid in neg_ids]

            # Multi-step greedy decode comparison (capped reasonably for CPU)
            capped_tokens = max(1, min(int(max_new_tokens), 96))

            t_base = time.perf_counter()
            eos_ids = _resolve_eos_ids(tokenizer, model)
            base_gen_ids: list[int] = []
            cur_ids = input_ids_t
            past_kv = None
            model.eval()
            try:
                with torch.no_grad():
                    for _ in range(capped_tokens):
                        step_out = model(input_ids=cur_ids, past_key_values=past_kv, use_cache=True)
                        past_kv = step_out.past_key_values
                        next_id = int(torch.argmax(step_out.logits[:, -1, :], dim=-1).item())
                        if next_id in eos_ids:
                            break
                        base_gen_ids.append(next_id)
                        cur_ids = torch.tensor([[next_id]], dtype=torch.long, device=device)
            finally:
                if was_training:
                    model.train()
            base_raw_text = _decode_tokens(tokenizer, base_gen_ids)
            base_thinking, base_visible = _split_think_and_visible(base_raw_text, strip_tags=True)
            base_elapsed_ms = (time.perf_counter() - t_base) * 1000.0

            # Steered arm via runtime.generate_hf_subconscious
            t_steer = time.perf_counter()
            session = SubconsciousSession(
                config=sub_cfg, prompt_text=prompt, initial_packet=effective_packet
            )
            probe_counter = 0
            last_probe_tok = 0
            hf_interrupts = 0

            def _subconscious_hook(ctx: dict[str, Any]) -> dict[str, Any] | None:
                nonlocal probe_counter, last_probe_tok, hf_interrupts
                step = int(ctx.get("step", 0))
                tok_idx = step + 1
                delta = str(ctx.get("delta_text") or "")
                vis = str(ctx.get("visible_text") or "")
                if (tok_idx % sub_cfg.probe_stride_tokens == 0) or any(
                    ch in delta for ch in _CLAUSE_PUNCT_CHARS
                ):
                    probe_counter += 1
                    clause_win = _extract_trailing_clauses(vis, max_clauses=sub_cfg.window_clauses)
                    env = probe_engine.probe_sync(
                        tenant_id=tenant_id,
                        index=index,
                        probe_id=probe_counter,
                        start_tok_idx=last_probe_tok,
                        end_tok_idx=tok_idx,
                        clause_text=clause_win,
                        query_embedding=ctx.get("projected_embedding"),
                        associative_adapter=associative_adapter,
                        hypergraph=hypergraph,
                        namespace=namespace,
                        prompt_anchors=prompt_anchors,
                    )
                    last_probe_tok = tok_idx
                    session.ingest_probe(env, current_tok_idx=tok_idx)

                cue_ev = session.try_deliver_at_boundary(
                    current_tok_idx=tok_idx,
                    full_generated_text=vis,
                    recent_delta=delta,
                )
                if cue_ev is None:
                    return None
                hf_interrupts += 1
                return {
                    "type": "explicit_cue",
                    "cue_text": f"\n{cue_ev.formatted_cue}\n",
                    "strip_from_visible": sub_cfg.strip_recall_tags,
                    **cue_ev.to_dict(),
                }

            steered_res = runtime.generate_hf_subconscious(
                effective_model,
                steered_hf_prompt,
                effective_packet,
                max_new_tokens=capped_tokens,
                use_kv_injection=not zero_prompt_ablation,
                use_caa=True,
                use_knn_lm=True,
                use_steering=True,
                use_lora=True,
                tenant_id=tenant_id,
                do_sample=False,
                subconscious_hook=_subconscious_hook,
            )
            steer_elapsed_ms = (time.perf_counter() - t_steer) * 1000.0
            steered_gen_ids = [int(x) for x in (steered_res.get("generated_token_ids") or [])]
            steered_raw_text = str(steered_res.get("text") or "")
            steered_internal = str(steered_res.get("internal_context_text") or steered_raw_text)
            steered_thinking, steered_visible = _split_think_and_visible(
                steered_raw_text, strip_tags=True
            )
            _, pre_think, post_think = _split_around_first_recall(steered_internal)
            recalls_payload = [ev.to_dict() for ev in session.events]
            depths_applied = list(steered_res.get("depths_applied") or [])

            # First divergent token step
            first_divergent_step: int | None = None
            min_len = min(len(base_gen_ids), len(steered_gen_ids))
            for idx in range(min_len):
                if base_gen_ids[idx] != steered_gen_ids[idx]:
                    first_divergent_step = idx
                    break
            if first_divergent_step is None and len(base_gen_ids) != len(steered_gen_ids):
                first_divergent_step = min_len

            output_diverged = bool(
                first_divergent_step is not None or base_raw_text != steered_raw_text
            )
            hidden_shifted = bool(max_l2_shift > 1e-6)
            thinking_steered = bool(
                hidden_shifted or (kl_val > 1e-5) or output_diverged or len(recalls_payload) > 0
            )

            reasons: list[str] = []
            if hidden_shifted:
                reasons.append(
                    f"Residual hidden states shifted across {sum(1 for d in layer_deltas if d['l2_perturbation_norm'] > 1e-6)}/{num_layers} layers (max L2={max_l2_shift:.4f})."
                )
            else:
                reasons.append("No residual hidden-state perturbation detected.")
            if kl_val > 1e-5:
                reasons.append(f"Output distribution shifted with KL divergence={kl_val:.6f}.")
            if output_diverged:
                reasons.append(f"Greedy decode diverged at token step {first_divergent_step}.")
            if recalls_payload:
                reasons.append(
                    f"Mid-stream subconscious recall fired {len(recalls_payload)} time(s)."
                )

            baseline_arm = _build_arm_dict(
                arm="unsteered_baseline",
                thinking_text=base_thinking,
                pre_injection_thinking="",
                post_injection_thinking="",
                visible_text=base_visible,
                stream_interrupts=0,
                subconscious_recalls=[],
                anchors=effective_anchors,
                applied_mechanisms=[],
                elapsed_ms=base_elapsed_ms,
            )
            steered_arm = _build_arm_dict(
                arm="subconscious_steered",
                thinking_text=steered_thinking,
                pre_injection_thinking=pre_think,
                post_injection_thinking=post_think,
                visible_text=steered_visible,
                stream_interrupts=hf_interrupts,
                subconscious_recalls=recalls_payload,
                anchors=effective_anchors,
                applied_mechanisms=depths_applied,
                elapsed_ms=steer_elapsed_ms,
            )

            return {
                "prompt": prompt,
                "target_model": effective_model,
                "provider_used": "hf_whitebox",
                "verification_mode": "whitebox_hooks",
                "thinking_steered": thinking_steered,
                "sham_control_ignored": None,
                "whitebox_hidden_shifted": hidden_shifted,
                "whitebox_output_diverged": output_diverged,
                "first_divergent_step": first_divergent_step,
                "kl_divergence": round(kl_val, 6),
                "max_layer_l2_shift": round(max_l2_shift, 6),
                "mean_target_alignment_delta": mean_align_delta,
                "baseline_arm": baseline_arm,
                "steered_arm": steered_arm,
                "sham_arm": None,
                "layer_deltas": layer_deltas,
                "top_promoted_tokens": top_promoted,
                "top_suppressed_tokens": top_suppressed,
                "verdict_reasons": reasons,
            }

        payload = await asyncio.to_thread(_run_hf_sync)
        payload["elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        payload["report_markdown"] = format_steering_report_markdown(payload)
        return payload

    async def _verify_reasoning_counterfactual(
        self,
        *,
        t_start: float,
        runtime: Any | None,
        tenant_id: str,
        prompt: str,
        effective_query: str,
        effective_model: str,
        provider: str,
        system_prompt: str,
        namespace: str | None,
        session_id: str | None,
        expected_anchors: list[str] | None,
        max_results: int,
        max_new_tokens: int,
        include_sham_control: bool,
        sham_cue_text: str,
        fast_mode: bool,
        llm_base_url: str | None,
        llm_api_key: str | None,
        extra_body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        settings = get_settings()
        eff_extra_body: dict[str, Any] = dict(extra_body) if isinstance(extra_body, dict) else {}
        stream_orch = SubconsciousStreamOrchestrator(
            self.orchestrator, runtime=runtime, http_client=self.http_client
        )

        # Arm 1: Unsteered baseline (no mid-generation [Recalled: ...] injection)
        baseline_cfg = SubconsciousConfig(
            injection_style="side_channel_only",
            firing_threshold=0.36,
            refractory_tokens=64,
            max_injections_per_turn=0,
            strip_recall_tags=True,
        )
        base_res = await stream_orch.generate(
            tenant_id=tenant_id,
            prompt=prompt,
            query=effective_query,
            target_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            fast_mode=fast_mode,
            store_turn=False,
            subconscious_config=baseline_cfg,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            extra_body=eff_extra_body,
        )

        # Arm 2: Subconscious steered
        steered_cfg = SubconsciousConfig(
            injection_style="explicit_cue",
            firing_threshold=0.36,
            refractory_tokens=64,
            max_injections_per_turn=3,
            strip_recall_tags=True,
        )
        steered_res = await stream_orch.generate(
            tenant_id=tenant_id,
            prompt=prompt,
            query=effective_query,
            target_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            fast_mode=fast_mode,
            store_turn=False,
            subconscious_config=steered_cfg,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            extra_body=eff_extra_body,
        )

        provider_used = str(steered_res.get("provider_used") or provider)
        steered_recalls = list(steered_res.get("subconscious_recalls") or [])
        steered_interrupts = int(steered_res.get("stream_interrupts", 0) or 0)
        steered_internal = str(steered_res.get("internal_context_text") or "")
        pre_raw, pre_think, post_think = _split_around_first_recall(steered_internal)

        # Resolve effective anchors (explicit > derived from recalled memories > resonance/packet)
        clean_expected = [a.strip() for a in (expected_anchors or []) if a and a.strip()]
        packet = await self._read_initial_packet(
            tenant_id=tenant_id,
            query=effective_query,
            max_results=max_results,
            target_model=effective_model,
            fast_mode=fast_mode,
            namespace=namespace,
            session_id=session_id,
        )
        ttl_seconds = float(getattr(settings.subconscious, "resonance_cache_ttl_seconds", 60.0))
        index = await get_tenant_resonance_registry().get_or_hydrate(
            self.orchestrator,
            tenant_id,
            namespace=namespace,
            ttl_seconds=ttl_seconds,
        )
        effective_anchors = clean_expected or _extract_candidate_anchors(
            packet, index, prompt, recalls=steered_recalls
        )

        base_thinking = str(base_res.get("thinking_text") or "")
        base_visible = str(base_res.get("text") or "")
        steered_thinking = str(steered_res.get("thinking_text") or "")
        steered_visible = str(steered_res.get("text") or "")

        baseline_arm = _build_arm_dict(
            arm="unsteered_baseline",
            thinking_text=base_thinking,
            pre_injection_thinking="",
            post_injection_thinking="",
            visible_text=base_visible,
            stream_interrupts=0,
            subconscious_recalls=[],
            anchors=effective_anchors,
            applied_mechanisms=list(base_res.get("applied_mechanisms") or []),
            elapsed_ms=float(base_res.get("elapsed_ms", 0.0) or 0.0),
        )
        steered_arm = _build_arm_dict(
            arm="subconscious_steered",
            thinking_text=steered_thinking,
            pre_injection_thinking=pre_think,
            post_injection_thinking=post_think,
            visible_text=steered_visible,
            stream_interrupts=steered_interrupts,
            subconscious_recalls=steered_recalls,
            anchors=effective_anchors,
            applied_mechanisms=list(steered_res.get("applied_mechanisms") or []),
            elapsed_ms=float(steered_res.get("elapsed_ms", 0.0) or 0.0),
        )

        # Arm 3: Sham Control at the exact same pre_injection_raw boundary (Tier 2 /v1/completions)
        sham_arm: dict[str, Any] | None = None
        sham_control_ignored: bool | None = None
        if (
            include_sham_control
            and steered_interrupts > 0
            and pre_raw
            and provider_used in ("openai_compatible", "vllm", "sglang", "ollama")
        ):
            sham_arm = await self._run_sham_control_completions(
                packet=packet,
                effective_model=effective_model,
                system_prompt=system_prompt,
                prompt=prompt,
                pre_raw=pre_raw,
                pre_think=pre_think,
                sham_cue_text=sham_cue_text,
                max_new_tokens=max_new_tokens,
                effective_anchors=effective_anchors,
                llm_base_url=llm_base_url,
                llm_api_key=llm_api_key,
                extra_body=extra_body,
            )

        if sham_arm is not None:
            sham_hallucinated = _is_sham_hallucinated(
                sham_arm["visible_text"], sham_cue_text, prompt
            )
            base_anchor_set = {
                a.lower()
                for a in (
                    baseline_arm["matched_anchors_in_thinking"]
                    + baseline_arm["matched_anchors_in_answer"]
                )
            }
            steered_anchor_set = {
                a.lower()
                for a in (
                    steered_arm["matched_anchors_in_thinking"]
                    + steered_arm["matched_anchors_in_answer"]
                )
            }
            new_target_anchors = steered_anchor_set - base_anchor_set
            sham_anchor_set = {
                a.lower()
                for a in (
                    sham_arm["matched_anchors_in_thinking"] + sham_arm["matched_anchors_in_answer"]
                )
            }
            if new_target_anchors:
                sham_hit_targets = bool(new_target_anchors & sham_anchor_set)
            else:
                sham_post_anchors = {
                    a.lower()
                    for a in _match_anchors(sham_arm["post_injection_thinking"], effective_anchors)
                }
                sham_ans_anchors = {a.lower() for a in sham_arm["matched_anchors_in_answer"]}
                sham_hit_targets = bool(
                    steered_anchor_set
                    and (sham_post_anchors | sham_ans_anchors) >= steered_anchor_set
                )
            sham_control_ignored = (not sham_hallucinated) and (not sham_hit_targets)

        # Verdict evaluation
        recalls_fired = len(steered_recalls) >= 1
        base_all_anchors = {
            a.lower()
            for a in (
                baseline_arm["matched_anchors_in_thinking"]
                + baseline_arm["matched_anchors_in_answer"]
            )
        }
        steered_post_and_ans_anchors = {
            a.lower()
            for a in (
                _match_anchors(post_think, effective_anchors)
                + steered_arm["matched_anchors_in_answer"]
            )
        }
        new_anchor_hit = bool(steered_post_and_ans_anchors - base_all_anchors)
        post_diverged = bool(
            post_think
            and len(post_think.split()) >= 2
            and post_think.lower() not in base_thinking.lower()
        )
        thinking_steered = bool(recalls_fired and (new_anchor_hit or post_diverged))

        reasons: list[str] = []
        if recalls_fired:
            reasons.append(
                f"Subconscious gating delivered {len(steered_recalls)} mid-generation recall(s) ({steered_interrupts} stream interrupt(s))."
            )
        else:
            reasons.append("No mid-generation subconscious recall fired during Arm 2.")

        if new_anchor_hit:
            new_hits = sorted(steered_post_and_ans_anchors - base_all_anchors)
            reasons.append(
                f"Post-injection reasoning/answer incorporated new target anchor(s): {', '.join(new_hits)}."
            )
        elif post_diverged:
            reasons.append(
                "Post-injection <think> trajectory diverged meaningfully from unsteered baseline."
            )
        else:
            reasons.append("Post-injection reasoning did not diverge or hit new target anchors.")

        if sham_control_ignored is True:
            reasons.append(
                "Sham control cue injected at identical boundary was ignored without hallucination or target anchor drift."
            )
        elif sham_control_ignored is False:
            reasons.append(
                "Sham control arm unexpectedly echoed sham text or matched target recall anchors."
            )

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        result: dict[str, Any] = {
            "prompt": prompt,
            "target_model": effective_model,
            "provider_used": provider_used,
            "verification_mode": "reasoning_counterfactual",
            "thinking_steered": thinking_steered,
            "sham_control_ignored": sham_control_ignored,
            "whitebox_hidden_shifted": None,
            "whitebox_output_diverged": None,
            "first_divergent_step": None,
            "kl_divergence": None,
            "max_layer_l2_shift": None,
            "mean_target_alignment_delta": None,
            "baseline_arm": baseline_arm,
            "steered_arm": steered_arm,
            "sham_arm": sham_arm,
            "layer_deltas": [],
            "top_promoted_tokens": [],
            "top_suppressed_tokens": [],
            "verdict_reasons": reasons,
            "elapsed_ms": elapsed_ms,
        }
        result["report_markdown"] = format_steering_report_markdown(result)
        return result

    async def _run_sham_control_completions(
        self,
        *,
        packet: Any,
        effective_model: str,
        system_prompt: str,
        prompt: str,
        pre_raw: str,
        pre_think: str,
        sham_cue_text: str,
        max_new_tokens: int,
        effective_anchors: list[str],
        llm_base_url: str | None,
        llm_api_key: str | None,
        extra_body: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        settings = get_settings()
        base_url = (
            llm_base_url or settings.llm_internal.base_url or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        api_key = llm_api_key or settings.llm_internal.api_key or "dummy"
        eff_extra = extra_body if extra_body is not None else settings.llm_internal.extra_body

        llm_context = MemoryPacketBuilder().to_llm_context(packet, prepend_synaptic_prefix=True)
        sys_parts = [p for p in (llm_context, system_prompt, SUBCONSCIOUS_SYSTEM_CONDITIONING) if p]
        rendered_prompt = _render_completion_prompt(effective_model, "\n\n".join(sys_parts), prompt)
        sham_cue_block = f"\n[Recalled: {sham_cue_text}]\n"
        full_sham_prompt = rendered_prompt + pre_raw + sham_cue_block
        approx_pre_tokens = max(1, len(pre_raw.split()))
        remaining_tokens = max(16, int(max_new_tokens) - approx_pre_tokens)

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {}
        if isinstance(eff_extra, dict):
            for k, v in eff_extra.items():
                if k not in ("reasoning", "chat_template_kwargs"):
                    payload[k] = v
        payload.update(
            {
                "model": effective_model,
                "prompt": full_sham_prompt,
                "max_tokens": remaining_tokens,
                "temperature": 0.0,
                "stream": True,
                "stop": _STOP_TOKENS,
            }
        )

        owns_client = self.http_client is None
        client: Any = (
            httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
            if owns_client
            else self.http_client
        )
        t_sham = time.perf_counter()
        continuation = ""
        try:
            import json

            async with client.stream(
                "POST",
                f"{base_url}/completions",
                json=payload,
                headers=headers,
            ) as resp:
                if resp.status_code in (400, 404, 405, 422):
                    return None
                resp.raise_for_status()
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("text") or ""
                    if delta:
                        continuation += delta
        except Exception:
            return None
        finally:
            if owns_client:
                await client.aclose()

        sham_elapsed_ms = (time.perf_counter() - t_sham) * 1000.0
        sham_internal = pre_raw + sham_cue_block + continuation
        sham_clean = pre_raw + continuation
        sham_thinking, sham_visible = _split_think_and_visible(sham_clean, strip_tags=True)
        _, sham_pre_think, sham_post_think = _split_around_first_recall(sham_internal)

        sham_event_dict = {
            "memory_id": "sham-control",
            "raw_text": sham_cue_text,
            "formatted_cue": f"[Recalled: {sham_cue_text}]",
            "memory_type": "sham_control",
            "trigger_token_idx": approx_pre_tokens,
            "delivered_token_idx": approx_pre_tokens,
            "accumulated_energy": 0.0,
            "converging_pathways": ["sham_control"],
            "injection_style": "explicit_cue",
            "probe_latency_ms": 0.0,
        }

        return _build_arm_dict(
            arm="sham_control",
            thinking_text=sham_thinking,
            pre_injection_thinking=sham_pre_think or pre_think,
            post_injection_thinking=sham_post_think,
            visible_text=sham_visible,
            stream_interrupts=1,
            subconscious_recalls=[sham_event_dict],
            anchors=effective_anchors,
            applied_mechanisms=[],
            elapsed_ms=sham_elapsed_ms,
        )
