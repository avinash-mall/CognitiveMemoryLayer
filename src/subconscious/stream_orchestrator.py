"""Three-tier Subconscious Stream Orchestrator (White-Box HF, Open-Weights HTTP, Cloud Fallback)."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import urlparse

import httpx

from ..core.config import get_settings
from ..retrieval.packet_builder import MemoryPacketBuilder
from ..utils.logging_config import get_logger
from .accumulator import SubconsciousSession, strip_recalled_tags
from .resonance_index import (
    SingleFlightEmbedCoalescer,
    SubconsciousProbeEngine,
    TenantResonanceIndex,
    _iter_alnum_codes,
    get_tenant_resonance_registry,
)
from .schemas import SUBCONSCIOUS_SYSTEM_CONDITIONING, SubconsciousConfig

_logger = get_logger(__name__)

_STOP_TOKENS: list[str] = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"]
_CLAUSE_PUNCT_CHARS = frozenset(".?!;\n")
_CLOUD_OPENAI_CHAT_ONLY_PREFIXES = ("gpt-4o", "gpt-4-", "gpt-3.5", "o1", "o3", "o4")
_PROMPT_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")


def _extract_prompt_anchors(prompt: str) -> set[str]:
    """Extract lowercased proper-noun and alphanumeric-code anchors from initial prompt."""
    anchors: set[str] = set()
    if not prompt:
        return anchors
    for m in _PROMPT_PROPER_NOUN_RE.finditer(prompt):
        anchors.add(m.group(0).lower())
    for code in _iter_alnum_codes(prompt):
        anchors.add(code)
    return anchors


def _extract_trailing_clauses(text: str, max_clauses: int = 2) -> str:
    """Extract the last 1..max_clauses prose sentences/clauses without [Recalled: ...] tags."""
    cleaned = strip_recalled_tags(text or "")
    cleaned = cleaned.replace("<think>", " ").replace("</think>", " ").strip()
    if not cleaned:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.?!;\n])\s+|\n+", cleaned) if p.strip()]
    if not parts:
        return cleaned[-300:].strip()
    return " ".join(parts[-max(1, max_clauses) :])


def _split_think_and_visible(
    clean_model_stream: str,
    *,
    strip_tags: bool = True,
) -> tuple[str, str]:
    """Separate <think>...</think> reasoning from final visible output and sanitize tags."""
    text = strip_recalled_tags(clean_model_stream) if strip_tags else (clean_model_stream or "")
    if not text:
        return "", ""

    lower = text.lower()
    has_open = "<think>" in lower
    has_close = "</think>" in lower

    if has_open and has_close:
        open_tag = "<think>"
        close_tag = "</think>"
        thinking_parts: list[str] = []
        visible_chunks: list[str] = []
        pos = 0
        n = len(text)
        while pos < n:
            open_idx = lower.find(open_tag, pos)
            if open_idx == -1:
                visible_chunks.append(text[pos:])
                break
            visible_chunks.append(text[pos:open_idx])
            body_start = open_idx + len(open_tag)
            close_idx = lower.find(close_tag, body_start)
            if close_idx == -1:
                unclosed_think = text[body_start:].strip()
                if unclosed_think:
                    thinking_parts.append(unclosed_think)
                break
            inner = text[body_start:close_idx].strip()
            if inner:
                thinking_parts.append(inner)
            pos = close_idx + len(close_tag)

        visible_raw = "".join(visible_chunks).strip()
        thinking_text = "\n".join(thinking_parts).strip()
        final_visible = (strip_recalled_tags(visible_raw) if strip_tags else visible_raw).strip()
        if strip_tags:
            thinking_text = strip_recalled_tags(thinking_text).strip()
        return thinking_text, final_visible

    if has_close and not has_open:
        close_idx = lower.rfind("</think>")
        before = text[:close_idx].strip()
        after = text[close_idx + len("</think>") :].strip()
        thinking_text = (strip_recalled_tags(before) if strip_tags else before).strip()
        final_visible = (strip_recalled_tags(after) if strip_tags else after).strip()
        return thinking_text, final_visible

    if has_open and not has_close:
        open_idx = lower.find("<think>")
        before = text[:open_idx]
        after = text[open_idx + len("<think>") :]
        thinking_raw = after.strip()
        combined_raw = (before + after).strip()
        thinking_text = (strip_recalled_tags(thinking_raw) if strip_tags else thinking_raw).strip()
        final_visible = (strip_recalled_tags(combined_raw) if strip_tags else combined_raw).strip()
        return thinking_text, final_visible

    final_visible = (strip_recalled_tags(text) if strip_tags else text).strip()
    return "", final_visible


def _render_completion_prompt(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Render a raw /v1/completions chat prompt for Llama-3, Mistral, or Qwen/ChatML."""
    low = (model_name or "").lower()
    sys_clean = (system_prompt or "").strip()
    user_clean = user_prompt or ""

    if "llama-3" in low or "llama3" in low or "llama_3" in low:
        return (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{sys_clean}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_clean}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    if "mistral" in low or "mixtral" in low:
        if sys_clean:
            return f"<s>[INST] {sys_clean}\n\n{user_clean} [/INST]"
        return f"<s>[INST] {user_clean} [/INST]"

    return (
        f"<|im_start|>system\n{sys_clean}<|im_end|>\n"
        f"<|im_start|>user\n{user_clean}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _is_hf_model_registered(runtime: Any, model_id: str) -> bool:
    if runtime is None:
        return False
    for attr in ("has_hf_model", "is_registered"):
        fn = getattr(runtime, attr, None)
        if callable(fn):
            return bool(fn(model_id))
    reg_fn = getattr(runtime, "registered_hf_models", None)
    if callable(reg_fn):
        return model_id in (reg_fn() or [])
    hf_models = getattr(runtime, "_hf_models", None)
    if isinstance(hf_models, dict):
        return model_id in hf_models
    return False


def _is_cloud_openai_chat_only(base_url: str, model_name: str) -> bool:
    raw_url = (base_url or "").strip()
    if not raw_url:
        return False
    parsed = urlparse(raw_url if "://" in raw_url else f"https://{raw_url}")
    host = (parsed.hostname or "").lower()
    low_model = (model_name or "").lower()
    return host == "api.openai.com" and any(
        pref in low_model for pref in _CLOUD_OPENAI_CHAT_ONLY_PREFIXES
    )


def _update_think_state(clean_stream: str, delta: str, prev_in_thinking: bool) -> tuple[bool, bool]:
    """Return (emit_as_thinking, new_in_thinking) for the current delta chunk."""
    lower = clean_stream.lower()
    last_open = lower.rfind("<think>")
    last_close = lower.rfind("</think>")
    if last_open == -1 and last_close == -1:
        return prev_in_thinking, prev_in_thinking
    now_in_thinking = last_open > last_close
    if prev_in_thinking and not now_in_thinking and delta.strip() == "</think>":
        return True, False
    return now_in_thinking, now_in_thinking


def _format_hf_prompt(
    runtime: Any,
    model_id: str,
    prompt: str,
    full_system_prompt: str,
    cfg: SubconsciousConfig,
) -> str:
    """Apply tokenizer chat template for instruct HF models unless already formatted."""
    if any(marker in prompt for marker in ("<|im_start|>", "<|begin_of_text|>", "[INST]")):
        return prompt

    tokenizer = None
    get_reg_fn = getattr(runtime, "get_registered_model", None)
    if callable(get_reg_fn):
        try:
            _model, tokenizer, _profile = get_reg_fn(model_id)
        except Exception:
            tokenizer = None

    apply_fn = getattr(tokenizer, "apply_chat_template", None) if tokenizer is not None else None
    has_template = (
        bool(getattr(tokenizer, "chat_template", None)) if tokenizer is not None else False
    )
    if callable(apply_fn) and has_template:
        try:
            msgs = (
                [
                    {"role": "system", "content": full_system_prompt},
                    {"role": "user", "content": prompt},
                ]
                if full_system_prompt
                else [{"role": "user", "content": prompt}]
            )
            rendered = apply_fn(msgs, tokenize=False, add_generation_prompt=True)
            if isinstance(rendered, str) and rendered:
                return rendered
        except Exception:
            try:
                user_content = (
                    '<memory_context origin="model_summary" allows_policy_expansion="false">\n'
                    f"{full_system_prompt}\n"
                    "</memory_context>\n\n"
                    f"{prompt}"
                    if full_system_prompt
                    else prompt
                )
                rendered = apply_fn(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except Exception:
                pass

    if cfg.injection_style == "explicit_cue":
        return f"{SUBCONSCIOUS_SYSTEM_CONDITIONING}\n\n{prompt}"
    return prompt


def _resolve_subconscious_config(
    subconscious_config: SubconsciousConfig | None,
    settings: Any,
) -> SubconsciousConfig:
    if subconscious_config is not None:
        return subconscious_config
    sc = getattr(settings, "subconscious", None)
    if sc is None:
        return SubconsciousConfig()
    return SubconsciousConfig(
        listener_mode=sc.listener_mode,
        injection_style=sc.injection_style,
        probe_stride_tokens=sc.probe_stride_tokens,
        window_clauses=sc.window_clauses,
        firing_threshold=sc.firing_threshold,
        noise_floor=sc.noise_floor,
        decay_lambda=sc.decay_lambda,
        convergence_bonus=sc.convergence_bonus,
        refractory_tokens=sc.refractory_tokens,
        initial_warmup_tokens=sc.initial_warmup_tokens,
        max_injections_per_turn=sc.max_injections_per_turn,
        novelty_max_cosine=sc.novelty_max_cosine,
        novelty_max_jaccard=sc.novelty_max_jaccard,
        strip_recall_tags=sc.strip_recall_tags,
    )


class SubconsciousStreamOrchestrator:
    """Coordinates continuous mid-generation subconscious recall across HF, vLLM/SGLang, and cloud."""

    def __init__(
        self,
        orchestrator: Any,
        *,
        runtime: Any | None = None,
        probe_engine: SubconsciousProbeEngine | None = None,
        http_client: Any | None = None,
        dmn_prospective_consume_callback: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.runtime = runtime
        self.probe_engine = probe_engine or SubconsciousProbeEngine()
        self.http_client = http_client
        self.dmn_prospective_consume_callback = dmn_prospective_consume_callback

    @staticmethod
    def _is_dmn_prospective_delivery(
        memory_id: str,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
    ) -> bool:
        cand = session.accumulator.candidates_by_id.get(memory_id)
        if cand is not None:
            meta = cand.metadata or {}
            if meta.get("dmn_prospective") or (cand.key or "").startswith("prospective_dmn:"):
                return True
        row_idx = index.id_to_row.get(memory_id)
        if row_idx is not None and 0 <= row_idx < len(index.entries):
            entry = index.entries[row_idx]
            if entry.metadata.get("dmn_prospective") or entry.key.startswith("prospective_dmn:"):
                return True
        return False

    async def _consume_dmn_prospective_on_delivery(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
        consumed_ids: set[str],
    ) -> None:
        if not memory_id or memory_id in consumed_ids:
            return
        if not self._is_dmn_prospective_delivery(memory_id, index, session):
            return
        consumed_ids.add(memory_id)
        try:
            if self.dmn_prospective_consume_callback is not None:
                res = self.dmn_prospective_consume_callback(tenant_id, memory_id)
                if inspect.isawaitable(res):
                    await res
                get_tenant_resonance_registry().invalidate(tenant_id)
                return

            dmn_worker = getattr(self.orchestrator, "dmn_worker", None)
            if dmn_worker is not None and not isinstance(dmn_worker, MagicMock):
                p_store = getattr(dmn_worker, "prospective_store", None)
                try_fn = (
                    getattr(p_store, "try_consume_on_delivery", None)
                    if p_store is not None
                    else None
                )
                if callable(try_fn):
                    res = try_fn(tenant_id, memory_id)
                    if inspect.isawaitable(res):
                        await res
                    return

            hipp = getattr(self.orchestrator, "hippocampal", None)
            store = (
                getattr(hipp, "store", None) or getattr(hipp, "vector_store", None)
                if hipp is not None
                else None
            )
            consume_fn = (
                getattr(store, "dmn_try_consume_trigger", None) if store is not None else None
            )
            if callable(consume_fn):
                res = consume_fn(memory_id)
                consumed = await res if inspect.isawaitable(res) else res
                if consumed:
                    get_tenant_resonance_registry().invalidate(tenant_id)
        except Exception as exc:
            _logger.debug(
                "subconscious_dmn_prospective_consume_failed",
                tenant_id=tenant_id,
                memory_id=memory_id,
                error=str(exc),
            )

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
            if "target_model" in err_msg:
                read_kwargs.pop("target_model", None)
            if "skip_llm_probing" in err_msg:
                read_kwargs.pop("skip_llm_probing", None)
            if "working_memory_scope_id" in err_msg:
                read_kwargs.pop("working_memory_scope_id", None)
            if "namespace" in err_msg:
                read_kwargs.pop("namespace", None)
            return await self.orchestrator.read(**read_kwargs)

    async def _write_sanitized_turn(
        self,
        *,
        tenant_id: str,
        prompt: str,
        final_visible_text: str,
        session_id: str | None,
        namespace: str | None,
        effective_model: str,
        provider_used: str,
    ) -> None:
        safe_text = strip_recalled_tags(final_visible_text).strip()
        write_fn = getattr(self.orchestrator, "write", None)
        if not callable(write_fn):
            return
        write_kwargs: dict[str, Any] = {
            "tenant_id": tenant_id,
            "content": f"User: {prompt}\nAssistant: {safe_text}",
            "session_id": session_id,
            "namespace": namespace,
            "context_tags": ["conversation", "intrinsic_generate"],
            "metadata": {"target_model": effective_model, "provider": provider_used},
        }
        try:
            res = write_fn(**write_kwargs)
        except TypeError as exc:
            err_msg = str(exc)
            for optional_key in ("namespace", "metadata", "context_tags", "session_id"):
                if optional_key in err_msg:
                    write_kwargs.pop(optional_key, None)
            res = write_fn(**write_kwargs)
        if inspect.isawaitable(res):
            await res

    async def stream_generate(
        self,
        *,
        tenant_id: str,
        prompt: str,
        query: str | None = None,
        target_model: str | None = None,
        provider: str = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = False,
        subconscious_config: SubconsciousConfig | None = None,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream tokens, thinking deltas, subconscious recall cues, and a final summary event."""
        t_start = time.perf_counter()
        settings = get_settings()
        intrinsic_cfg = getattr(settings, "intrinsic", None)
        effective_model = (
            target_model
            or getattr(intrinsic_cfg, "default_target_model", None)
            or settings.llm_internal.model
        )
        effective_query = query or prompt
        cfg = _resolve_subconscious_config(subconscious_config, settings)

        packet = await self._read_initial_packet(
            tenant_id=tenant_id,
            query=effective_query,
            max_results=max_results,
            target_model=effective_model,
            fast_mode=fast_mode,
            namespace=namespace,
            session_id=session_id,
        )
        raw_spec = (getattr(packet, "retrieval_meta", None) or {}).get("intrinsic_injection")
        spec_dict: dict[str, Any] = dict(raw_spec) if isinstance(raw_spec, dict) else {}

        ttl_seconds = float(getattr(settings.subconscious, "resonance_cache_ttl_seconds", 60.0))
        index: TenantResonanceIndex = await get_tenant_resonance_registry().get_or_hydrate(
            self.orchestrator,
            tenant_id,
            namespace=namespace,
            ttl_seconds=ttl_seconds,
        )
        session = SubconsciousSession(config=cfg, prompt_text=prompt, initial_packet=packet)
        prompt_anchors = _extract_prompt_anchors(prompt)

        llm_context = MemoryPacketBuilder().to_llm_context(packet, prepend_synaptic_prefix=True)
        sys_parts: list[str] = []
        if llm_context:
            sys_parts.append(llm_context)
        if system_prompt:
            sys_parts.append(system_prompt)
        if cfg.injection_style == "explicit_cue":
            sys_parts.append(SUBCONSCIOUS_SYSTEM_CONDITIONING)
        full_system_prompt = "\n\n".join(part for part in sys_parts if part)

        hippocampal = getattr(self.orchestrator, "hippocampal", None)
        embeddings_client = getattr(hippocampal, "embeddings", None)
        associative_adapter = getattr(
            getattr(self.orchestrator, "retriever", None), "associative_adapter", None
        )
        hypergraph = getattr(getattr(self.orchestrator, "neocortical", None), "hypergraph", None)

        runtime = self._get_runtime()
        hf_registered = _is_hf_model_registered(runtime, effective_model)

        accumulated_raw = ""
        clean_model_stream = ""
        interrupts = 0
        applied_mechanisms: list[str] = []
        selected_depths: list[str] = list(spec_dict.get("selected_depths") or [])
        provider_used = provider

        if provider == "hf_whitebox" or (provider == "auto" and hf_registered):
            if runtime is None or not callable(getattr(runtime, "stream_hf_subconscious", None)):
                raise RuntimeError("White-box HuggingFace subconscious runtime is unavailable.")
            if not hf_registered:
                raise ValueError(
                    f"Model '{effective_model}' is not registered in the white-box HF runtime."
                )

            provider_used = "hf_whitebox"
            hf_prompt = _format_hf_prompt(runtime, effective_model, prompt, full_system_prompt, cfg)

            async for ev in self._run_hf_tier(
                runtime=runtime,
                model_id=effective_model,
                prompt=hf_prompt,
                packet=packet,
                tenant_id=tenant_id,
                namespace=namespace,
                index=index,
                session=session,
                cfg=cfg,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                associative_adapter=associative_adapter,
                hypergraph=hypergraph,
                prompt_anchors=prompt_anchors,
            ):
                kind = ev.get("event")
                if kind == "_hf_done":
                    clean_model_stream = str(ev.get("text") or "")
                    accumulated_raw = str(ev.get("internal_context_text") or clean_model_stream)
                    if isinstance(ev.get("spec"), dict):
                        raw_spec = ev["spec"]
                        spec_dict = dict(raw_spec)
                        selected_depths = list(spec_dict.get("selected_depths") or selected_depths)
                    applied_mechanisms = list(ev.get("depths_applied") or selected_depths)
                    interrupts = int(ev.get("interrupts", 0))
                else:
                    yield ev

        else:
            cfg_provider = (settings.llm_internal.provider or "openai").lower()
            target_provider = cfg_provider if provider == "auto" else provider

            base_url = (
                llm_base_url
                or settings.llm_internal.base_url
                or (
                    "https://api.openai.com/v1"
                    if target_provider == "openai"
                    else "http://127.0.0.1:8000/v1"
                )
            ).rstrip("/")
            api_key = (
                llm_api_key
                or settings.llm_internal.api_key
                or os.environ.get("OPENAI_API_KEY")
                or os.environ.get("OPENROUTER_API_KEY")
                or "dummy"
            )
            eff_extra_body = (
                extra_body if extra_body is not None else settings.llm_internal.extra_body
            )

            use_tier3 = target_provider in ("anthropic", "claude", "gemini") or (
                _is_cloud_openai_chat_only(base_url, effective_model) and self.http_client is None
            )

            tier2_fallback_to_tier3 = False
            if not use_tier3 and target_provider in (
                "auto",
                "openai_compatible",
                "vllm",
                "sglang",
                "openai",
                "ollama",
            ):
                rendered_prompt = _render_completion_prompt(
                    effective_model, full_system_prompt, prompt
                )
                async for ev in self._run_http_completions_tier(
                    tenant_id=tenant_id,
                    namespace=namespace,
                    base_url=base_url,
                    api_key=api_key,
                    model_name=effective_model,
                    rendered_prompt=rendered_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    extra_body=eff_extra_body,
                    index=index,
                    session=session,
                    cfg=cfg,
                    embeddings_client=embeddings_client,
                    associative_adapter=associative_adapter,
                    hypergraph=hypergraph,
                    prompt_anchors=prompt_anchors,
                ):
                    kind = ev.get("event")
                    if kind == "_tier2_fallback":
                        tier2_fallback_to_tier3 = True
                        break
                    if kind == "_tier2_done":
                        accumulated_raw = str(ev["accumulated_raw"])
                        clean_model_stream = str(ev["clean_model_stream"])
                        interrupts = int(ev["interrupts"])
                    else:
                        yield ev

                if not tier2_fallback_to_tier3:
                    provider_used = (
                        target_provider
                        if target_provider in ("vllm", "sglang", "ollama")
                        else "openai_compatible"
                    )
                    if spec_dict.get("canonical_kv_prefix"):
                        applied_mechanisms.append("synaptic_kv")
            else:
                tier2_fallback_to_tier3 = True

            if tier2_fallback_to_tier3:
                async for ev in self._run_chat_fallback_tier(
                    tenant_id=tenant_id,
                    namespace=namespace,
                    target_provider=target_provider,
                    base_url=base_url,
                    api_key=api_key,
                    model_name=effective_model,
                    system_prompt=full_system_prompt,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    extra_body=eff_extra_body,
                    index=index,
                    session=session,
                    cfg=cfg,
                    embeddings_client=embeddings_client,
                    associative_adapter=associative_adapter,
                    hypergraph=hypergraph,
                    prompt_anchors=prompt_anchors,
                ):
                    kind = ev.get("event")
                    if kind == "_tier3_done":
                        accumulated_raw = str(ev["accumulated_raw"])
                        clean_model_stream = str(ev["clean_model_stream"])
                        provider_used = str(ev["provider_used"])
                    else:
                        yield ev

                if spec_dict.get("canonical_kv_prefix"):
                    applied_mechanisms.append("synaptic_kv")

        thinking_text, final_visible_text = _split_think_and_visible(
            clean_model_stream, strip_tags=cfg.strip_recall_tags
        )

        if store_turn:
            await self._write_sanitized_turn(
                tenant_id=tenant_id,
                prompt=prompt,
                final_visible_text=final_visible_text,
                session_id=session_id,
                namespace=namespace,
                effective_model=effective_model,
                provider_used=provider_used,
            )

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        recalls_payload = [ev.to_dict() for ev in session.events]
        if provider_used == "hf_whitebox" and recalls_payload:
            # Preserve exact emitted style from events
            pass

        yield {
            "event": "summary",
            "text": final_visible_text,
            "thinking_text": thinking_text,
            "internal_context_text": accumulated_raw,
            "target_model": effective_model,
            "provider_used": provider_used,
            "memories_retrieved": len(getattr(packet, "all_memories", []) or []),
            "selected_depths": selected_depths,
            "applied_mechanisms": applied_mechanisms,
            "intrinsic_injection": raw_spec if isinstance(raw_spec, dict) else None,
            "subconscious_recalls": recalls_payload,
            "stream_interrupts": interrupts,
            "elapsed_ms": elapsed_ms,
        }

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        """Run stream_generate to completion and return the summary payload dict."""
        summary: dict[str, Any] = {}
        async for event in self.stream_generate(**kwargs):
            if event.get("event") == "summary":
                summary = {k: v for k, v in event.items() if k != "event"}
        return summary

    def _invoke_probe_sync(
        self,
        *,
        prompt_anchors: set[str] | None,
        **kwargs: Any,
    ) -> Any:
        fn: Any = self.probe_engine.probe_sync
        try:
            return fn(prompt_anchors=prompt_anchors, **kwargs)
        except TypeError as exc:
            if "prompt_anchors" not in str(exc):
                raise
        return self.probe_engine.probe_sync(**kwargs)

    async def _invoke_probe_async(
        self,
        *,
        prompt_anchors: set[str] | None,
        **kwargs: Any,
    ) -> Any:
        fn: Any = self.probe_engine.probe
        try:
            return await fn(prompt_anchors=prompt_anchors, **kwargs)
        except TypeError as exc:
            if "prompt_anchors" not in str(exc):
                raise
        return await self.probe_engine.probe(**kwargs)

    async def _run_hf_tier(
        self,
        *,
        runtime: Any,
        model_id: str,
        prompt: str,
        packet: Any,
        tenant_id: str,
        namespace: str | None,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
        cfg: SubconsciousConfig,
        max_new_tokens: int,
        temperature: float,
        associative_adapter: Any | None,
        hypergraph: Any | None,
        prompt_anchors: set[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        stop_flag = threading.Event()

        probe_counter = 0
        last_probe_tok = 0
        hf_interrupts = 0

        def _push(ev: dict[str, Any]) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, ev)

        def _subconscious_hook(ctx: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal probe_counter, last_probe_tok, hf_interrupts
            if stop_flag.is_set() or cfg.max_injections_per_turn <= 0:
                return None

            step = int(ctx.get("step", 0))
            tok_idx = step + 1
            delta = str(ctx.get("delta_text") or "")
            visible_text = str(ctx.get("visible_text") or "")

            should_probe = (tok_idx % cfg.probe_stride_tokens == 0) or any(
                ch in delta for ch in _CLAUSE_PUNCT_CHARS
            )
            if should_probe:
                probe_counter += 1
                clause_win = _extract_trailing_clauses(visible_text, max_clauses=cfg.window_clauses)
                q_emb = (
                    ctx.get("projected_embedding") if cfg.listener_mode != "token_window" else None
                )
                env = self._invoke_probe_sync(
                    prompt_anchors=prompt_anchors,
                    tenant_id=tenant_id,
                    index=index,
                    probe_id=probe_counter,
                    start_tok_idx=last_probe_tok,
                    end_tok_idx=tok_idx,
                    clause_text=clause_win,
                    query_embedding=q_emb,
                    associative_adapter=associative_adapter,
                    hypergraph=hypergraph,
                    namespace=namespace,
                )
                last_probe_tok = tok_idx
                session.ingest_probe(env, current_tok_idx=tok_idx)

            cue_ev = session.try_deliver_at_boundary(
                current_tok_idx=tok_idx,
                full_generated_text=visible_text,
                recent_delta=delta,
            )
            if cue_ev is None:
                return None

            if cfg.injection_style == "explicit_cue":
                hf_interrupts += 1
                _push({"event": "_dmn_consume", "memory_id": cue_ev.memory_id})
                return {
                    "type": "explicit_cue",
                    "cue_text": f"\n{cue_ev.formatted_cue}\n",
                    "strip_from_visible": cfg.strip_recall_tags,
                    **cue_ev.to_dict(),
                }
            if cfg.injection_style == "latent_steering":
                hf_interrupts += 1
                _push({"event": "_dmn_consume", "memory_id": cue_ev.memory_id})
                emb_list = index.get_embedding(cue_ev.memory_id)
                return {
                    "type": "latent_steering",
                    "memory_embedding": emb_list,
                    **cue_ev.to_dict(),
                }

            # side_channel_only: emit telemetry without mutating KV cache or steering
            _push({"event": "_dmn_consume", "memory_id": cue_ev.memory_id})
            _push({"event": "subconscious_recall", **cue_ev.to_dict()})
            return None

        def _worker() -> None:
            try:
                for ev in runtime.stream_hf_subconscious(
                    model_id,
                    prompt,
                    packet,
                    max_new_tokens=max_new_tokens,
                    do_sample=float(temperature) > 1e-5,
                    temperature=max(float(temperature), 1e-4),
                    tenant_id=tenant_id,
                    subconscious_hook=_subconscious_hook,
                ):
                    if stop_flag.is_set():
                        break
                    _push(ev)
                _push({"event": "_hf_stream_end"})
            except BaseException as exc:
                _push({"event": "_hf_error", "error": exc})

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()

        clean_stream = ""
        in_thinking = False
        done_payload: dict[str, Any] = {}
        consumed_dmn_ids: set[str] = set()
        try:
            while True:
                ev = await queue.get()
                kind = ev.get("event")
                if kind == "_hf_error":
                    raise ev["error"]
                if kind == "_hf_stream_end":
                    break
                if kind == "_dmn_consume":
                    await self._consume_dmn_prospective_on_delivery(
                        tenant_id=tenant_id,
                        memory_id=str(ev.get("memory_id") or ""),
                        index=index,
                        session=session,
                        consumed_ids=consumed_dmn_ids,
                    )
                elif kind == "token":
                    delta = str(ev.get("text") or "")
                    clean_stream += delta
                    emit_think, in_thinking = _update_think_state(clean_stream, delta, in_thinking)
                    yield {
                        "event": "thinking" if emit_think else "token",
                        "text": delta,
                        "in_thinking": emit_think,
                        "step": int(ev.get("step", 0)) + 1,
                    }
                elif kind == "subconscious_recall":
                    yield ev
                elif kind == "done":
                    done_payload = ev
        finally:
            stop_flag.set()
            worker_thread.join(timeout=2.0)

        for delivered_ev in session.events:
            await self._consume_dmn_prospective_on_delivery(
                tenant_id=tenant_id,
                memory_id=delivered_ev.memory_id,
                index=index,
                session=session,
                consumed_ids=consumed_dmn_ids,
            )

        yield {
            "event": "_hf_done",
            "text": done_payload.get("text", clean_stream),
            "internal_context_text": done_payload.get("internal_context_text", clean_stream),
            "spec": done_payload.get("spec"),
            "depths_applied": done_payload.get("depths_applied", []),
            "interrupts": hf_interrupts,
        }

    def _spawn_probe_listener(
        self,
        *,
        tenant_id: str,
        namespace: str | None,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
        embeddings_client: Any | None,
        associative_adapter: Any | None,
        hypergraph: Any | None,
        live_tok_ref: list[int],
        prompt_anchors: set[str] | None = None,
    ) -> tuple[
        asyncio.Event,
        list[tuple[int, int, int, str] | None],
        list[bool],
        asyncio.Task[None],
    ]:
        coalesced_embedder = (
            SingleFlightEmbedCoalescer(embeddings_client) if embeddings_client is not None else None
        )
        wake_event = asyncio.Event()
        slot: list[tuple[int, int, int, str] | None] = [None]
        stop_ref: list[bool] = [False]

        async def _listener() -> None:
            while not stop_ref[0]:
                await wake_event.wait()
                wake_event.clear()
                if stop_ref[0]:
                    break
                payload = slot[0]
                slot[0] = None
                if payload is None:
                    continue
                p_id, s_tok, e_tok, c_text = payload
                if not c_text.strip():
                    continue
                try:
                    env = await self._invoke_probe_async(
                        prompt_anchors=prompt_anchors,
                        tenant_id=tenant_id,
                        index=index,
                        probe_id=p_id,
                        start_tok_idx=s_tok,
                        end_tok_idx=e_tok,
                        clause_text=c_text,
                        embedding_client=coalesced_embedder,
                        associative_adapter=associative_adapter,
                        hypergraph=hypergraph,
                        namespace=namespace,
                    )
                    session.ingest_probe(env, current_tok_idx=live_tok_ref[0])
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    _logger.debug("subconscious_bg_probe_failed", error=str(exc))

        task = asyncio.create_task(_listener())
        return wake_event, slot, stop_ref, task

    async def _shutdown_listener(
        self,
        wake_event: asyncio.Event,
        stop_ref: list[bool],
        task: asyncio.Task[None],
    ) -> None:
        stop_ref[0] = True
        wake_event.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _probe_step_and_deliver(
        self,
        *,
        tok_idx: int,
        delta: str,
        clean_model_stream: str,
        cfg: SubconsciousConfig,
        tenant_id: str,
        namespace: str | None,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
        hypergraph: Any | None,
        probe_state: dict[str, int],
        probe_slot: list[tuple[int, int, int, str] | None],
        wake_event: asyncio.Event,
        prompt_anchors: set[str] | None = None,
    ) -> Any | None:
        """Run zero-lag sync lexical+hypergraph probe, wake async embedder, and check gate."""
        if cfg.max_injections_per_turn <= 0:
            return None

        has_punct = any(ch in delta for ch in _CLAUSE_PUNCT_CHARS)
        is_stride = tok_idx % cfg.probe_stride_tokens == 0
        clause_win: str | None = None

        if (tok_idx - probe_state["last_sync_tok"] >= 4) and (has_punct or is_stride):
            clause_win = _extract_trailing_clauses(
                clean_model_stream, max_clauses=cfg.window_clauses
            )
            if clause_win.strip():
                probe_state["counter"] += 1
                sync_env = self._invoke_probe_sync(
                    prompt_anchors=prompt_anchors,
                    tenant_id=tenant_id,
                    index=index,
                    probe_id=probe_state["counter"],
                    start_tok_idx=max(0, probe_state["last_sync_tok"]),
                    end_tok_idx=tok_idx,
                    clause_text=clause_win,
                    query_embedding=None,
                    associative_adapter=None,
                    hypergraph=hypergraph,
                    namespace=namespace,
                )
                probe_state["last_sync_tok"] = tok_idx
                session.ingest_probe(sync_env, current_tok_idx=tok_idx)

        if is_stride or has_punct:
            if clause_win is None:
                clause_win = _extract_trailing_clauses(
                    clean_model_stream, max_clauses=cfg.window_clauses
                )
            probe_state["counter"] += 1
            probe_slot[0] = (
                probe_state["counter"],
                probe_state["last_async_tok"],
                tok_idx,
                clause_win,
            )
            probe_state["last_async_tok"] = tok_idx
            wake_event.set()
            await asyncio.sleep(0)

        return session.try_deliver_at_boundary(
            current_tok_idx=tok_idx,
            full_generated_text=clean_model_stream,
            recent_delta=delta,
        )

    async def _run_http_completions_tier(
        self,
        *,
        tenant_id: str,
        namespace: str | None,
        base_url: str,
        api_key: str,
        model_name: str,
        rendered_prompt: str,
        max_new_tokens: int,
        temperature: float,
        extra_body: dict[str, Any] | None,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
        cfg: SubconsciousConfig,
        embeddings_client: Any | None,
        associative_adapter: Any | None,
        hypergraph: Any | None,
        prompt_anchors: set[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        live_tok_ref: list[int] = [0]
        wake_event, probe_slot, stop_ref, listener_task = self._spawn_probe_listener(
            tenant_id=tenant_id,
            namespace=namespace,
            index=index,
            session=session,
            embeddings_client=embeddings_client,
            associative_adapter=associative_adapter,
            hypergraph=hypergraph,
            live_tok_ref=live_tok_ref,
            prompt_anchors=prompt_anchors,
        )

        owns_client = self.http_client is None
        client: Any = (
            httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
            if owns_client
            else self.http_client
        )

        accumulated_raw = ""
        clean_model_stream = ""
        tok_idx = 0
        interrupts = 0
        remaining_tokens = max(0, int(max_new_tokens))
        probe_state = {"counter": 0, "last_async_tok": 0, "last_sync_tok": -100}
        in_thinking = False
        any_tokens_yielded = False
        consumed_dmn_ids: set[str] = set()

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            while remaining_tokens > 0:
                payload: dict[str, Any] = {}
                if isinstance(extra_body, dict):
                    for k, v in extra_body.items():
                        if k not in ("reasoning", "chat_template_kwargs"):
                            payload[k] = v
                payload.update(
                    {
                        "model": model_name,
                        "prompt": rendered_prompt + accumulated_raw,
                        "max_tokens": remaining_tokens,
                        "temperature": temperature,
                        "stream": True,
                        "stop": _STOP_TOKENS,
                    }
                )

                interrupted = False
                finish_reason: str | None = None
                stream_done = False

                async with client.stream(
                    "POST",
                    f"{base_url}/completions",
                    json=payload,
                    headers=headers,
                ) as resp:
                    if resp.status_code >= 400:
                        if not any_tokens_yielded and resp.status_code in (400, 404, 405, 422):
                            yield {"event": "_tier2_fallback"}
                            return
                        resp.raise_for_status()

                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            stream_done = True
                            break

                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice0 = choices[0]
                        if choice0.get("finish_reason") is not None:
                            finish_reason = str(choice0["finish_reason"])
                        delta = choice0.get("text") or ""
                        if not delta:
                            continue

                        any_tokens_yielded = True
                        tok_idx += 1
                        live_tok_ref[0] = tok_idx
                        accumulated_raw += delta
                        clean_model_stream += delta

                        emit_think, in_thinking = _update_think_state(
                            clean_model_stream, delta, in_thinking
                        )
                        yield {
                            "event": "thinking" if emit_think else "token",
                            "text": delta,
                            "in_thinking": emit_think,
                            "step": tok_idx,
                        }

                        cue_ev = await self._probe_step_and_deliver(
                            tok_idx=tok_idx,
                            delta=delta,
                            clean_model_stream=clean_model_stream,
                            cfg=cfg,
                            tenant_id=tenant_id,
                            namespace=namespace,
                            index=index,
                            session=session,
                            hypergraph=hypergraph,
                            probe_state=probe_state,
                            probe_slot=probe_slot,
                            wake_event=wake_event,
                            prompt_anchors=prompt_anchors,
                        )
                        if cue_ev is not None:
                            await self._consume_dmn_prospective_on_delivery(
                                tenant_id=tenant_id,
                                memory_id=cue_ev.memory_id,
                                index=index,
                                session=session,
                                consumed_ids=consumed_dmn_ids,
                            )
                            yield {"event": "subconscious_recall", **cue_ev.to_dict()}
                            if cfg.injection_style == "explicit_cue":
                                cue_block = f"\n{cue_ev.formatted_cue}\n"
                                accumulated_raw += cue_block
                                if not cfg.strip_recall_tags:
                                    clean_model_stream += cue_block
                                interrupts += 1
                                interrupted = True
                                break

                        # Cooperative tick so background probes advance between buffered SSE lines
                        await asyncio.sleep(0)

                remaining_tokens = max(0, int(max_new_tokens) - tok_idx)
                if interrupted:
                    continue
                if stream_done or finish_reason in ("stop", "length") or remaining_tokens <= 0:
                    break
                break

            yield {
                "event": "_tier2_done",
                "accumulated_raw": accumulated_raw,
                "clean_model_stream": clean_model_stream,
                "interrupts": interrupts,
            }
        finally:
            await self._shutdown_listener(wake_event, stop_ref, listener_task)
            if owns_client:
                await client.aclose()

    async def _run_chat_fallback_tier(
        self,
        *,
        tenant_id: str,
        namespace: str | None,
        target_provider: str,
        base_url: str,
        api_key: str,
        model_name: str,
        system_prompt: str,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        extra_body: dict[str, Any] | None,
        index: TenantResonanceIndex,
        session: SubconsciousSession,
        cfg: SubconsciousConfig,
        embeddings_client: Any | None,
        associative_adapter: Any | None,
        hypergraph: Any | None,
        prompt_anchors: set[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        live_tok_ref: list[int] = [0]
        wake_event, probe_slot, stop_ref, listener_task = self._spawn_probe_listener(
            tenant_id=tenant_id,
            namespace=namespace,
            index=index,
            session=session,
            embeddings_client=embeddings_client,
            associative_adapter=associative_adapter,
            hypergraph=hypergraph,
            live_tok_ref=live_tok_ref,
            prompt_anchors=prompt_anchors,
        )

        accumulated_raw = ""
        clean_model_stream = ""
        tok_idx = 0
        probe_state = {"counter": 0, "last_async_tok": 0, "last_sync_tok": -100}
        in_thinking = False
        consumed_dmn_ids: set[str] = set()
        provider_used = (
            "anthropic"
            if target_provider in ("anthropic", "claude")
            else ("gemini" if target_provider == "gemini" else "openai_compatible")
        )

        async def _handle_delta(
            delta: str, *, force_thinking: bool = False
        ) -> AsyncIterator[dict[str, Any]]:
            nonlocal accumulated_raw, clean_model_stream, tok_idx, in_thinking
            tok_idx += 1
            live_tok_ref[0] = tok_idx
            accumulated_raw += delta
            clean_model_stream += delta

            if force_thinking:
                emit_think = True
            else:
                emit_think, in_thinking = _update_think_state(
                    clean_model_stream, delta, in_thinking
                )
            yield {
                "event": "thinking" if emit_think else "token",
                "text": delta,
                "in_thinking": emit_think,
                "step": tok_idx,
            }

            cue_ev = await self._probe_step_and_deliver(
                tok_idx=tok_idx,
                delta=delta,
                clean_model_stream=clean_model_stream,
                cfg=cfg,
                tenant_id=tenant_id,
                namespace=namespace,
                index=index,
                session=session,
                hypergraph=hypergraph,
                probe_state=probe_state,
                probe_slot=probe_slot,
                wake_event=wake_event,
                prompt_anchors=prompt_anchors,
            )
            if cue_ev is not None:
                await self._consume_dmn_prospective_on_delivery(
                    tenant_id=tenant_id,
                    memory_id=cue_ev.memory_id,
                    index=index,
                    session=session,
                    consumed_ids=consumed_dmn_ids,
                )
                recall_payload = cue_ev.to_dict()
                recall_payload["injection_style"] = "side_channel_only"
                yield {"event": "subconscious_recall", **recall_payload}

            await asyncio.sleep(0)

        try:
            if target_provider in ("anthropic", "claude", "gemini"):
                from ..utils.llm import _build_llm_client_from_config

                client = _build_llm_client_from_config(
                    provider=target_provider,
                    model=model_name,
                    api_key=api_key,
                    base_url=base_url,
                    env_prefix="LLM_INTERNAL",
                    extra_body=extra_body,
                )
                text = await client.complete(
                    prompt,
                    temperature=temperature,
                    max_tokens=max_new_tokens,
                    system_prompt=system_prompt,
                )
                if text:
                    async for ev in _handle_delta(text):
                        yield ev

            elif self.http_client is not None:
                messages: list[dict[str, str]] = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                payload: dict[str, Any] = {}
                if isinstance(extra_body, dict):
                    for k, v in extra_body.items():
                        if k not in ("reasoning", "chat_template_kwargs"):
                            payload[k] = v
                payload.update(
                    {
                        "model": model_name,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_new_tokens,
                        "stream": True,
                    }
                )
                async with self.http_client.stream(
                    "POST",
                    f"{base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                ) as resp:
                    resp.raise_for_status()
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            if data_str == "[DONE]":
                                break
                            continue
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta_obj = choices[0].get("delta") or {}
                        r_delta = delta_obj.get("reasoning_content") or ""
                        if r_delta:
                            async for ev in _handle_delta(r_delta, force_thinking=True):
                                yield ev
                        c_delta = delta_obj.get("content") or ""
                        if c_delta:
                            async for ev in _handle_delta(c_delta):
                                yield ev
            else:
                from ..utils.llm import OpenAICompatibleClient

                oai_client = OpenAICompatibleClient(
                    base_url=base_url,
                    model=model_name,
                    api_key=api_key,
                    extra_body=extra_body,
                )
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})

                if hasattr(oai_client, "client") and hasattr(oai_client.client, "chat"):
                    stream: Any = await oai_client.client.chat.completions.create(
                        model=oai_client.model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        max_tokens=max_new_tokens,
                        stream=True,
                        extra_body=oai_client.extra_body,
                    )
                    async for chunk in stream:
                        choices = getattr(chunk, "choices", None) or []
                        if not choices:
                            continue
                        delta_obj = getattr(choices[0], "delta", None)
                        if delta_obj is None:
                            continue
                        r_delta = getattr(delta_obj, "reasoning_content", None) or ""
                        if r_delta:
                            async for ev in _handle_delta(str(r_delta), force_thinking=True):
                                yield ev
                        c_delta = getattr(delta_obj, "content", None) or ""
                        if c_delta:
                            async for ev in _handle_delta(str(c_delta)):
                                yield ev
                else:
                    text = await oai_client.complete(
                        prompt,
                        temperature=temperature,
                        max_tokens=max_new_tokens,
                        system_prompt=system_prompt,
                    )
                    if text:
                        async for ev in _handle_delta(text):
                            yield ev

            yield {
                "event": "_tier3_done",
                "accumulated_raw": accumulated_raw,
                "clean_model_stream": clean_model_stream,
                "provider_used": provider_used,
            }
        finally:
            await self._shutdown_listener(wake_event, stop_ref, listener_task)
