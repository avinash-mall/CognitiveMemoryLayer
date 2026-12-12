"""Unified multi-model & multi-provider ActiveCML Intrinsic Client SDK.

Provides ``CMLIntrinsicClient`` (sync) and ``AsyncCMLIntrinsicClient`` (async,
supporting both ``AsyncCognitiveMemoryLayer`` and ``EmbeddedCognitiveMemoryLayer``)
for integrating ActiveCML across four model ecosystems:

1. White-Box HuggingFace Transformers (Synaptic DynamicCache, CAA/Projector steering,
   kNN-LM + logit_bias, and dynamic PEFT LoRA routing)
2. OpenAI / vLLM / SGLang / OpenRouter (APC ``<synaptic_memory_kv_prefix>``,
   ``logit_bias``, and optional vLLM LoRA model routing)
3. Anthropic Claude (ephemeral ``cache_control`` system blocks + dynamic context)
4. Google Gemini (``system_instruction`` framing across ``google-genai`` and
   ``google-generativeai`` clients)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import queue
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any, Literal

from cml.models import IntrinsicGenerateResponse, MemoryItem, ReadResponse, SubconsciousRecallItem

_NO_LOGIT_BIAS_ENDPOINTS: set[str] = set()


def _endpoint_cache_key(openai_client: Any, model: str) -> str:
    base_url = str(getattr(openai_client, "base_url", "") or "").rstrip("/")
    return f"{base_url}::{model}"


def _is_logit_bias_unsupported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("logit_bias", "400", "422", "invalid_request"))


def _get_intrinsic_runtime(override: Any | None = None) -> Any:
    """Resolve the ActiveCML IntrinsicModelRuntime lazily."""
    if override is not None:
        return override
    try:
        from src.intrinsic.runtime import get_intrinsic_runtime
    except ImportError as exc:
        raise RuntimeError(
            "ActiveCML white-box HF runtime requires the embedded engine dependencies "
            "(`src.intrinsic.runtime`)."
        ) from exc
    return get_intrinsic_runtime()


def _memory_item_to_retrieved(item: MemoryItem) -> SimpleNamespace:
    """Convert an SDK MemoryItem into a lightweight RetrievedMemory-like object."""
    meta = dict(item.metadata or {})
    record = SimpleNamespace(
        id=item.id,
        text=item.text,
        type=SimpleNamespace(value=item.type),
        confidence=item.confidence,
        timestamp=item.timestamp,
        metadata=meta,
        key=str(meta.get("key") or ""),
        entities=[],
        embedding=None,
    )
    return SimpleNamespace(record=record, relevance_score=item.relevance)


def _read_response_to_packet(read_res: ReadResponse) -> SimpleNamespace:
    """Reconstruct a lightweight MemoryPacket-compatible wrapper from an HTTP ReadResponse."""
    facts = [_memory_item_to_retrieved(m) for m in read_res.facts]
    preferences = [_memory_item_to_retrieved(m) for m in read_res.preferences]
    constraints = [_memory_item_to_retrieved(m) for m in read_res.constraints]
    episodes = [_memory_item_to_retrieved(m) for m in read_res.episodes]

    seen_ids: set[Any] = set()
    all_memories: list[SimpleNamespace] = []
    for bucket in (constraints, facts, preferences, episodes):
        for mem in bucket:
            mid = getattr(mem.record, "id", None)
            if mid not in seen_ids:
                seen_ids.add(mid)
                all_memories.append(mem)

    for item in read_res.memories:
        if item.id in seen_ids:
            continue
        seen_ids.add(item.id)
        wrapped = _memory_item_to_retrieved(item)
        all_memories.append(wrapped)
        mtype = str(item.type).lower()
        if mtype in ("semantic_fact", "fact"):
            facts.append(wrapped)
        elif mtype == "preference":
            preferences.append(wrapped)
        elif mtype in ("constraint", "gotcha"):
            constraints.append(wrapped)
        elif mtype in ("episodic_event", "episode"):
            episodes.append(wrapped)

    return SimpleNamespace(
        query=read_res.query,
        facts=facts,
        preferences=preferences,
        constraints=constraints,
        recent_episodes=episodes,
        procedures=[],
        all_memories=all_memories,
        sufficiency=read_res.sufficiency,
        warnings=list(read_res.warnings),
        open_questions=list(read_res.open_questions),
        retrieval_meta=read_res.retrieval_meta,
    )


def _strip_leading_prefix(context_text: str, prefix: str | None) -> str:
    """Avoid duplicating a canonical prefix when context already begins with it."""
    ctx = (context_text or "").strip()
    if prefix:
        norm_prefix = prefix.strip()
        if norm_prefix and ctx.startswith(norm_prefix):
            ctx = ctx[len(norm_prefix) :].strip()
    return ctx


def _build_openai_chat_args(
    read_res: ReadResponse,
    user_message: str,
    *,
    model: str,
    system_prompt: str,
    apply_logit_bias: bool,
    apply_apc_prefix: bool,
    vllm_lora_routing: bool,
    completion_kwargs: dict[str, Any],
) -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    """Build (effective_model, messages, extra_kwargs) for OpenAI/vLLM/SGLang."""
    prefix = read_res.synaptic_kv_prefix if apply_apc_prefix else None
    sys_parts: list[str] = []
    if prefix and prefix.strip():
        sys_parts.append(prefix.strip())
    if system_prompt and system_prompt.strip():
        sys_parts.append(system_prompt.strip())
    ctx = _strip_leading_prefix(read_res.context, prefix)
    if ctx:
        sys_parts.append(ctx)

    messages: list[dict[str, str]] = []
    if sys_parts:
        messages.append({"role": "system", "content": "\n\n".join(sys_parts)})
    messages.append({"role": "user", "content": user_message})

    call_kwargs = dict(completion_kwargs)
    if apply_logit_bias and read_res.logit_bias:
        call_kwargs.setdefault("logit_bias", read_res.logit_bias)

    spec = read_res.intrinsic_injection or {}
    lora_adapter_id = spec.get("lora_adapter_id")
    effective_model = str(lora_adapter_id) if (vllm_lora_routing and lora_adapter_id) else model
    return effective_model, messages, call_kwargs


def _build_anthropic_system_blocks(
    read_res: ReadResponse,
    system_prompt: str,
) -> list[dict[str, Any]]:
    """Build Anthropic Messages API system blocks with ephemeral cache_control."""
    blocks = [dict(b) for b in read_res.anthropic_system_blocks]
    prefix = read_res.synaptic_kv_prefix
    if not blocks and prefix and prefix.strip():
        blocks.append(
            {
                "type": "text",
                "text": prefix.strip(),
                "cache_control": {"type": "ephemeral"},
            }
        )

    dynamic_parts: list[str] = []
    if system_prompt and system_prompt.strip():
        dynamic_parts.append(system_prompt.strip())
    ctx = _strip_leading_prefix(read_res.context, prefix)
    if ctx:
        dynamic_parts.append(ctx)
    if dynamic_parts:
        blocks.append({"type": "text", "text": "\n\n".join(dynamic_parts)})
    return blocks


def _extract_anthropic_text(response: Any) -> str:
    """Extract text content from an Anthropic Messages API response."""
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for block in content:
            txt = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if isinstance(txt, str) and txt:
                texts.append(txt)
        if texts:
            return "".join(texts)
    return str(getattr(response, "text", "") or "")


def _build_gemini_system_instruction(read_res: ReadResponse, system_prompt: str) -> str:
    """Build Gemini system_instruction string combining canonical prefix and dynamic context."""
    spec = read_res.intrinsic_injection or {}
    raw_gemini_prefix = spec.get("gemini_system_prefix")
    prefix = (
        str(raw_gemini_prefix).strip()
        if isinstance(raw_gemini_prefix, str) and raw_gemini_prefix.strip()
        else (read_res.synaptic_kv_prefix or "").strip()
    )
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    if system_prompt and system_prompt.strip():
        parts.append(system_prompt.strip())
    ctx = _strip_leading_prefix(read_res.context, prefix or read_res.synaptic_kv_prefix)
    if ctx:
        parts.append(ctx)
    return "\n\n".join(parts)


def _extract_gemini_text(response: Any) -> str:
    """Extract text from a google-genai or google-generativeai response."""
    txt = getattr(response, "text", None)
    if isinstance(txt, str):
        return txt
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            ptxt = getattr(part, "text", None)
            if isinstance(ptxt, str) and ptxt:
                return ptxt
    return ""


def _invoke_gemini(
    gemini_client: Any,
    model: str,
    user_message: str,
    system_instruction: str,
    kwargs: dict[str, Any],
) -> Any:
    """Invoke either google-genai (`client.models.generate_content`) or google-generativeai."""
    call_kwargs = dict(kwargs)
    if hasattr(gemini_client, "models") and hasattr(gemini_client.models, "generate_content"):
        raw_cfg = call_kwargs.pop("config", None)
        if isinstance(raw_cfg, dict):
            config: dict[str, Any] | Any = dict(raw_cfg)
            if system_instruction:
                config.setdefault("system_instruction", system_instruction)
        elif raw_cfg is not None:
            config = raw_cfg
        elif system_instruction:
            config = {"system_instruction": system_instruction}
        else:
            config = None

        if config is not None:
            return gemini_client.models.generate_content(
                model=model,
                contents=user_message,
                config=config,
                **call_kwargs,
            )
        return gemini_client.models.generate_content(
            model=model,
            contents=user_message,
            **call_kwargs,
        )

    if hasattr(gemini_client, "GenerativeModel"):
        gen_model = gemini_client.GenerativeModel(
            model_name=model,
            system_instruction=system_instruction or None,
        )
        return gen_model.generate_content(user_message, **call_kwargs)

    if hasattr(gemini_client, "generate_content"):
        contents = f"{system_instruction}\n\n{user_message}" if system_instruction else user_message
        return gemini_client.generate_content(contents, **call_kwargs)

    raise TypeError(
        "gemini_client must expose `.models.generate_content` (google-genai) "
        "or `.generate_content` / `.GenerativeModel` (google-generativeai)."
    )


def _build_read_kwargs(
    *,
    target_model: str,
    response_format: Literal["packet", "list", "llm_context"],
    namespace: str | None,
    fast_mode: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_results": 10,
        "response_format": response_format,
        "target_model": target_model,
        "fast_mode": fast_mode,
    }
    if namespace is not None:
        kwargs["namespace"] = namespace
    return kwargs


def _build_turn_kwargs(
    memory_client: Any,
    *,
    user_message: str,
    assistant_response: str,
    session_id: str | None,
    model: str,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "user_message": user_message,
        "assistant_response": assistant_response,
        "target_model": model,
    }
    if session_id is not None and not hasattr(memory_client, "session_id"):
        kwargs["session_id"] = session_id
    return kwargs


def _resolve_tenant_id(memory_client: Any, explicit_tenant_id: str | None = None) -> str | None:
    if explicit_tenant_id is not None:
        return explicit_tenant_id
    tid = getattr(memory_client, "tenant_id", None)
    if isinstance(tid, str) and tid:
        return tid
    cfg = getattr(memory_client, "_config", None)
    cfg_tid = getattr(cfg, "tenant_id", None)
    return str(cfg_tid) if isinstance(cfg_tid, str) and cfg_tid else None


def _resolve_optional_runtime(override: Any | None = None) -> Any | None:
    if override is not None:
        return override
    try:
        from src.intrinsic.runtime import get_intrinsic_runtime

        return get_intrinsic_runtime()
    except Exception:
        return None


def _resolve_llm_transport_kwargs(memory_client: Any) -> dict[str, Any]:
    cfg = getattr(memory_client, "_config", None)
    llm_cfg = getattr(cfg, "llm", None)
    if llm_cfg is None:
        return {"llm_base_url": None, "llm_api_key": None, "extra_body": None}
    return {
        "llm_base_url": getattr(llm_cfg, "base_url", None),
        "llm_api_key": getattr(llm_cfg, "api_key", None),
        "extra_body": getattr(llm_cfg, "extra_body", None),
    }


def _resolve_effective_model(
    memory_client: Any,
    target_model: str | None,
    model: str | None,
) -> str | None:
    if target_model is not None:
        return target_model
    if model is not None:
        return model
    cfg = getattr(memory_client, "_config", None)
    llm_cfg = getattr(cfg, "llm", None)
    cfg_model = getattr(llm_cfg, "model", None)
    return str(cfg_model) if isinstance(cfg_model, str) and cfg_model else None


def _build_subconscious_config(
    *,
    subconscious_mode: Literal["auto", "explicit_cue", "latent_steering", "side_channel_only"],
    listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"],
    refractory_tokens: int | None,
    firing_threshold: float | None,
    max_injections: int | None,
    strip_recall_tags: bool,
) -> Any:
    from src.subconscious.schemas import SubconsciousConfig

    kwargs: dict[str, Any] = {"strip_recall_tags": strip_recall_tags}
    if subconscious_mode != "auto":
        kwargs["injection_style"] = subconscious_mode
    if listener_mode != "auto":
        kwargs["listener_mode"] = listener_mode
    if refractory_tokens is not None:
        kwargs["refractory_tokens"] = refractory_tokens
    if firing_threshold is not None:
        kwargs["firing_threshold"] = firing_threshold
    if max_injections is not None:
        kwargs["max_injections_per_turn"] = max_injections
    return SubconsciousConfig(**kwargs)


def _subconscious_result_to_response(
    result: dict[str, Any],
    *,
    fallback_model: str,
    fallback_provider: str,
) -> IntrinsicGenerateResponse:
    recalls = [
        SubconsciousRecallItem(**r) if isinstance(r, dict) else r
        for r in (result.get("subconscious_recalls") or [])
    ]
    return IntrinsicGenerateResponse(
        text=str(result.get("text", "") or ""),
        target_model=str(result.get("target_model") or fallback_model),
        provider_used=str(result.get("provider_used") or fallback_provider),
        memories_retrieved=int(result.get("memories_retrieved", 0) or 0),
        selected_depths=list(result.get("selected_depths") or []),
        applied_mechanisms=list(result.get("applied_mechanisms") or []),
        intrinsic_injection=result.get("intrinsic_injection"),
        elapsed_ms=float(result.get("elapsed_ms", 0.0) or 0.0),
        subconscious_recalls=recalls,
        internal_context_text=result.get("internal_context_text"),
        stream_interrupts=int(result.get("stream_interrupts", 0) or 0),
    )


def _run_coro_sync(coro_fn: Callable[[], Any]) -> Any:
    """Run an async coroutine from synchronous code, safely handling active loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_fn())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_fn())).result()


def _iter_async_sync(
    agen_fn: Callable[[], AsyncIterator[dict[str, Any]]],
) -> Iterator[dict[str, Any]]:
    """Drain an async iterator synchronously via a background thread and queue."""
    out_q: queue.Queue[tuple[bool, Any]] = queue.Queue()

    def _runner() -> None:
        async def _consume() -> None:
            async for item in agen_fn():
                out_q.put((True, item))

        try:
            asyncio.run(_consume())
        except BaseException as exc:
            out_q.put((False, exc))
        else:
            out_q.put((False, None))

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    try:
        while True:
            has_item, payload = out_q.get()
            if has_item:
                yield payload
                continue
            if payload is not None:
                raise payload
            break
    finally:
        thread.join(timeout=1.0)


class CMLIntrinsicClient:
    """Synchronous ActiveCML client spanning HF white-box, OpenAI/vLLM, Anthropic, and Gemini."""

    def __init__(self, memory_client: Any, *, runtime: Any | None = None) -> None:
        self.memory = memory_client
        self._runtime = runtime

    def _get_runtime(self) -> Any:
        return _get_intrinsic_runtime(self._runtime)

    def register_hf_model(self, model_id: str, model: Any, tokenizer: Any) -> Any:
        """Register a local HuggingFace model + tokenizer for white-box intrinsic execution."""
        return self._get_runtime().register_hf_model(model_id, model, tokenizer)

    def calibrate_hf_model(
        self,
        model_id: str,
        *,
        embed_fn: Callable[[list[str]], list[list[float]]],
        anchor_texts: list[str] | None = None,
        rank: int = 32,
        calibrate_reverse: bool = True,
        sample_texts: list[str] | None = None,
    ) -> Any:
        """Fit and register a CrossSpaceProjector (and optional reverse projector) for an HF model."""
        runtime = self._get_runtime()
        projector = runtime.calibrate_model_projector(
            model_id,
            embed_fn,
            anchor_texts=anchor_texts,
            rank=rank,
        )
        if calibrate_reverse:
            runtime.calibrate_reverse_projector(
                model_id,
                embed_fn,
                sample_texts=sample_texts or anchor_texts,
                rank=max(rank, 64),
            )
        return projector

    def distill_lora(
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
        """Distill memory items into a PEFT/LoRA adapter and register it with the router."""
        return dict(
            self._get_runtime().distill_model_lora(
                model_id,
                adapter_id,
                items,
                rank=rank,
                alpha=alpha,
                steps=steps,
                lr=lr,
                tenant_id=_resolve_tenant_id(self.memory, tenant_id),
            )
        )

    def chat_hf(
        self,
        user_message: str,
        *,
        model_id: str,
        session_id: str | None = None,
        namespace: str | None = None,
        max_new_tokens: int = 128,
        use_kv_injection: bool = True,
        use_caa: bool = True,
        use_knn_lm: bool = True,
        use_steering: bool = True,
        use_lora: bool = True,
        fast_mode: bool = False,
        store_turn: bool = True,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Retrieve memories and run 4-depth ActiveCML white-box generation on an HF model."""
        read_res = self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model_id,
                response_format="packet",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        packet = _read_response_to_packet(read_res)
        runtime = self._get_runtime()
        result = dict(
            runtime.generate_hf(
                model_id,
                user_message,
                packet,
                max_new_tokens=max_new_tokens,
                use_kv_injection=use_kv_injection,
                use_caa=use_caa,
                use_knn_lm=use_knn_lm,
                use_steering=use_steering,
                use_lora=use_lora,
                tenant_id=_resolve_tenant_id(self.memory),
                do_sample=do_sample,
                temperature=temperature,
            )
        )
        if store_turn:
            self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=str(result.get("text", "") or ""),
                    session_id=session_id,
                    model=model_id,
                )
            )
        return result

    def chat_openai(
        self,
        user_message: str,
        *,
        openai_client: Any,
        model: str,
        session_id: str | None = None,
        namespace: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        apply_logit_bias: bool = True,
        apply_apc_prefix: bool = True,
        vllm_lora_routing: bool = False,
        fast_mode: bool = False,
        store_turn: bool = True,
        **completion_kwargs: Any,
    ) -> str:
        """Chat via OpenAI / vLLM / SGLang / OpenRouter with APC prefix, logit_bias, and LoRA routing."""
        read_res = self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model,
                response_format="llm_context",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        effective_model, messages, call_kwargs = _build_openai_chat_args(
            read_res,
            user_message,
            model=model,
            system_prompt=system_prompt,
            apply_logit_bias=apply_logit_bias,
            apply_apc_prefix=apply_apc_prefix,
            vllm_lora_routing=vllm_lora_routing,
            completion_kwargs=completion_kwargs,
        )
        endpoint_key = _endpoint_cache_key(openai_client, effective_model)
        if "logit_bias" in call_kwargs and endpoint_key in _NO_LOGIT_BIAS_ENDPOINTS:
            call_kwargs.pop("logit_bias", None)
        try:
            response = openai_client.chat.completions.create(
                model=effective_model,
                messages=messages,
                **call_kwargs,
            )
        except Exception as exc:
            if "logit_bias" in call_kwargs and _is_logit_bias_unsupported_error(exc):
                _NO_LOGIT_BIAS_ENDPOINTS.add(endpoint_key)
                retry_kwargs = dict(call_kwargs)
                retry_kwargs.pop("logit_bias", None)
                response = openai_client.chat.completions.create(
                    model=effective_model,
                    messages=messages,
                    **retry_kwargs,
                )
            else:
                raise
        assistant_message = str(response.choices[0].message.content or "")
        if store_turn:
            self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=assistant_message,
                    session_id=session_id,
                    model=model,
                )
            )
        return assistant_message

    def chat_anthropic(
        self,
        user_message: str,
        *,
        anthropic_client: Any,
        model: str,
        session_id: str | None = None,
        namespace: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_tokens: int = 1024,
        fast_mode: bool = False,
        store_turn: bool = True,
        **kwargs: Any,
    ) -> str:
        """Chat via Anthropic Messages API with ephemeral cache_control memory blocks."""
        read_res = self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model,
                response_format="llm_context",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        system_blocks = _build_anthropic_system_blocks(read_res, system_prompt)
        create_kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": user_message}],
            **kwargs,
        }
        if system_blocks:
            create_kwargs["system"] = system_blocks
        response = anthropic_client.messages.create(**create_kwargs)
        assistant_message = _extract_anthropic_text(response)
        if store_turn:
            self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=assistant_message,
                    session_id=session_id,
                    model=model,
                )
            )
        return assistant_message

    def chat_gemini(
        self,
        user_message: str,
        *,
        gemini_client: Any,
        model: str,
        session_id: str | None = None,
        namespace: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        fast_mode: bool = False,
        store_turn: bool = True,
        **kwargs: Any,
    ) -> str:
        """Chat via Google Gemini (google-genai or google-generativeai) with system_instruction."""
        read_res = self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model,
                response_format="llm_context",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        system_instruction = _build_gemini_system_instruction(read_res, system_prompt)
        response = _invoke_gemini(gemini_client, model, user_message, system_instruction, kwargs)
        assistant_message = _extract_gemini_text(response)
        if store_turn:
            self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=assistant_message,
                    session_id=session_id,
                    model=model,
                )
            )
        return assistant_message

    def chat_subconscious(
        self,
        user_message: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> IntrinsicGenerateResponse:
        """Run subconscious memory-streamed generation via embedded orchestrator or HTTP client."""
        effective_model = _resolve_effective_model(self.memory, target_model, model)
        orchestrator = getattr(self.memory, "_orchestrator", None)
        if orchestrator is not None:
            ensure_init = getattr(self.memory, "_ensure_initialized", None)
            if callable(ensure_init):
                ensure_init()
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                orchestrator,
                runtime=_resolve_optional_runtime(self._runtime),
            )
            llm_kwargs = _resolve_llm_transport_kwargs(self.memory)
            result = _run_coro_sync(
                lambda: stream_orch.generate(
                    tenant_id=_resolve_tenant_id(self.memory) or "default",
                    prompt=user_message,
                    query=query,
                    target_model=effective_model,
                    provider=provider,
                    system_prompt=system_prompt,
                    session_id=session_id,
                    namespace=namespace,
                    max_results=max_results,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    fast_mode=fast_mode,
                    store_turn=store_turn,
                    subconscious_config=sub_cfg,
                    **llm_kwargs,
                )
            )
            return _subconscious_result_to_response(
                result,
                fallback_model=effective_model or "default",
                fallback_provider=provider,
            )

        return self.memory.generate(
            user_message,
            query=query,
            target_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            fast_mode=fast_mode,
            store_turn=store_turn,
            subconscious=True,
            subconscious_mode=subconscious_mode,
            listener_mode=listener_mode,
            refractory_tokens=refractory_tokens,
            firing_threshold=firing_threshold,
            max_injections=max_injections,
            strip_recall_tags=strip_recall_tags,
        )

    def stream_subconscious(
        self,
        user_message: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream subconscious tokens and recall events via embedded orchestrator or HTTP SSE."""
        effective_model = _resolve_effective_model(self.memory, target_model, model)
        orchestrator = getattr(self.memory, "_orchestrator", None)
        if orchestrator is not None:
            ensure_init = getattr(self.memory, "_ensure_initialized", None)
            if callable(ensure_init):
                ensure_init()
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                orchestrator,
                runtime=_resolve_optional_runtime(self._runtime),
            )
            llm_kwargs = _resolve_llm_transport_kwargs(self.memory)
            yield from _iter_async_sync(
                lambda: stream_orch.stream_generate(
                    tenant_id=_resolve_tenant_id(self.memory) or "default",
                    prompt=user_message,
                    query=query,
                    target_model=effective_model,
                    provider=provider,
                    system_prompt=system_prompt,
                    session_id=session_id,
                    namespace=namespace,
                    max_results=max_results,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    fast_mode=fast_mode,
                    store_turn=store_turn,
                    subconscious_config=sub_cfg,
                    **llm_kwargs,
                )
            )
            return

        yield from self.memory.generate_stream(
            user_message,
            query=query,
            target_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            fast_mode=fast_mode,
            store_turn=store_turn,
            subconscious=True,
            subconscious_mode=subconscious_mode,
            listener_mode=listener_mode,
            refractory_tokens=refractory_tokens,
            firing_threshold=firing_threshold,
            max_injections=max_injections,
            strip_recall_tags=strip_recall_tags,
        )

    def chat_hf_subconscious(
        self,
        user_message: str,
        *,
        model_id: str,
        query: str | None = None,
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 128,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> dict[str, Any]:
        """Run white-box HF subconscious generation using local runtime or remote HF provider."""
        orchestrator = getattr(self.memory, "_orchestrator", None)
        runtime = _resolve_optional_runtime(self._runtime)
        hf_models = getattr(runtime, "_hf_models", None)
        has_local_hf = isinstance(hf_models, dict) and model_id in hf_models

        if orchestrator is not None or has_local_hf:
            if orchestrator is not None:
                ensure_init = getattr(self.memory, "_ensure_initialized", None)
                if callable(ensure_init):
                    ensure_init()
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                orchestrator,
                runtime=runtime,
                http_client=None if orchestrator is not None else self.memory,
            )
            llm_kwargs = _resolve_llm_transport_kwargs(self.memory)
            return dict(
                _run_coro_sync(
                    lambda: stream_orch.generate(
                        tenant_id=_resolve_tenant_id(self.memory) or "default",
                        prompt=user_message,
                        query=query,
                        target_model=model_id,
                        provider="hf_whitebox",
                        system_prompt=system_prompt,
                        session_id=session_id,
                        namespace=namespace,
                        max_results=max_results,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        fast_mode=fast_mode,
                        store_turn=store_turn,
                        subconscious_config=sub_cfg,
                        **llm_kwargs,
                    )
                )
            )

        resp = self.memory.generate(
            user_message,
            query=query,
            target_model=model_id,
            provider="hf_whitebox",
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            fast_mode=fast_mode,
            store_turn=store_turn,
            subconscious=True,
            subconscious_mode=subconscious_mode,
            listener_mode=listener_mode,
            refractory_tokens=refractory_tokens,
            firing_threshold=firing_threshold,
            max_injections=max_injections,
            strip_recall_tags=strip_recall_tags,
        )
        return resp.model_dump()


class AsyncCMLIntrinsicClient:
    """Asynchronous ActiveCML client supporting AsyncCognitiveMemoryLayer & EmbeddedCognitiveMemoryLayer."""

    def __init__(self, memory_client: Any, *, runtime: Any | None = None) -> None:
        self.memory = memory_client
        self._runtime = runtime

    def _get_runtime(self) -> Any:
        return _get_intrinsic_runtime(self._runtime)

    def register_hf_model(self, model_id: str, model: Any, tokenizer: Any) -> Any:
        """Register a local HuggingFace model + tokenizer for white-box intrinsic execution."""
        return self._get_runtime().register_hf_model(model_id, model, tokenizer)

    async def calibrate_hf_model(
        self,
        model_id: str,
        *,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        anchor_texts: list[str] | None = None,
        rank: int = 32,
        calibrate_reverse: bool = True,
        sample_texts: list[str] | None = None,
    ) -> Any:
        """Fit and register a CrossSpaceProjector (and optional reverse projector) for an HF model."""
        runtime = self._get_runtime()
        effective_embed_fn = embed_fn
        if effective_embed_fn is None:
            orchestrator = getattr(self.memory, "_orchestrator", None)
            embeddings_client = getattr(
                getattr(orchestrator, "hippocampal", None), "embeddings", None
            )
            if embeddings_client is None:
                raise ValueError(
                    "embed_fn is required when memory_client does not expose an embedded embeddings client."
                )
            loop = asyncio.get_running_loop()

            def _sync_embed_fn(texts: list[str]) -> list[list[float]]:
                if hasattr(embeddings_client, "embed_batch"):
                    res = asyncio.run_coroutine_threadsafe(
                        embeddings_client.embed_batch(texts), loop
                    ).result()
                    return [list(getattr(r, "embedding", r)) for r in res]

                async def _embed_all() -> list[list[float]]:
                    out = []
                    for text in texts:
                        item = await embeddings_client.embed(text)
                        out.append(list(getattr(item, "embedding", item)))
                    return out

                return asyncio.run_coroutine_threadsafe(_embed_all(), loop).result()

            effective_embed_fn = _sync_embed_fn

        projector = await asyncio.to_thread(
            runtime.calibrate_model_projector,
            model_id,
            effective_embed_fn,
            anchor_texts=anchor_texts,
            rank=rank,
        )
        if calibrate_reverse:
            await asyncio.to_thread(
                runtime.calibrate_reverse_projector,
                model_id,
                effective_embed_fn,
                sample_texts=sample_texts or anchor_texts,
                rank=max(rank, 64),
            )
        return projector

    async def distill_lora(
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
        """Distill memory items into a PEFT/LoRA adapter and register it with the router."""
        runtime = self._get_runtime()
        resolved_tenant = _resolve_tenant_id(self.memory, tenant_id)
        return dict(
            await asyncio.to_thread(
                runtime.distill_model_lora,
                model_id,
                adapter_id,
                items,
                rank=rank,
                alpha=alpha,
                steps=steps,
                lr=lr,
                tenant_id=resolved_tenant,
            )
        )

    async def _retrieve_packet_for_hf(
        self,
        user_message: str,
        *,
        model_id: str,
        namespace: str | None,
        fast_mode: bool,
    ) -> Any:
        """Retrieve a MemoryPacket directly from embedded orchestrator when available."""
        orchestrator = getattr(self.memory, "_orchestrator", None)
        if orchestrator is not None:
            ensure_init = getattr(self.memory, "_ensure_initialized", None)
            if callable(ensure_init):
                ensure_init()
            tenant_id = _resolve_tenant_id(self.memory) or "default"
            read_kwargs: dict[str, Any] = {
                "tenant_id": tenant_id,
                "query": user_message,
                "max_results": 10,
                "namespace": namespace,
                "target_model": model_id,
            }
            if fast_mode:
                read_kwargs["skip_llm_probing"] = True
            try:
                return await orchestrator.read(**read_kwargs)
            except TypeError as exc:
                err_msg = str(exc)
                if "target_model" in err_msg:
                    read_kwargs.pop("target_model", None)
                if "skip_llm_probing" in err_msg:
                    read_kwargs.pop("skip_llm_probing", None)
                return await orchestrator.read(**read_kwargs)

        read_res = await self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model_id,
                response_format="packet",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        return _read_response_to_packet(read_res)

    async def chat_hf(
        self,
        user_message: str,
        *,
        model_id: str,
        session_id: str | None = None,
        namespace: str | None = None,
        max_new_tokens: int = 128,
        use_kv_injection: bool = True,
        use_caa: bool = True,
        use_knn_lm: bool = True,
        use_steering: bool = True,
        use_lora: bool = True,
        fast_mode: bool = False,
        store_turn: bool = True,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Retrieve memories (preserving full embeddings in embedded mode) and run HF generation."""
        packet = await self._retrieve_packet_for_hf(
            user_message,
            model_id=model_id,
            namespace=namespace,
            fast_mode=fast_mode,
        )
        runtime = self._get_runtime()
        resolved_tenant = _resolve_tenant_id(self.memory)
        result = dict(
            await asyncio.to_thread(
                runtime.generate_hf,
                model_id,
                user_message,
                packet,
                max_new_tokens=max_new_tokens,
                use_kv_injection=use_kv_injection,
                use_caa=use_caa,
                use_knn_lm=use_knn_lm,
                use_steering=use_steering,
                use_lora=use_lora,
                tenant_id=resolved_tenant,
                do_sample=do_sample,
                temperature=temperature,
            )
        )
        if store_turn:
            await self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=str(result.get("text", "") or ""),
                    session_id=session_id,
                    model=model_id,
                )
            )
        return result

    async def chat_openai(
        self,
        user_message: str,
        *,
        openai_client: Any,
        model: str,
        session_id: str | None = None,
        namespace: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        apply_logit_bias: bool = True,
        apply_apc_prefix: bool = True,
        vllm_lora_routing: bool = False,
        fast_mode: bool = False,
        store_turn: bool = True,
        **completion_kwargs: Any,
    ) -> str:
        """Async chat via OpenAI / vLLM / SGLang / OpenRouter with APC prefix and logit_bias."""
        read_res = await self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model,
                response_format="llm_context",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        effective_model, messages, call_kwargs = _build_openai_chat_args(
            read_res,
            user_message,
            model=model,
            system_prompt=system_prompt,
            apply_logit_bias=apply_logit_bias,
            apply_apc_prefix=apply_apc_prefix,
            vllm_lora_routing=vllm_lora_routing,
            completion_kwargs=completion_kwargs,
        )
        endpoint_key = _endpoint_cache_key(openai_client, effective_model)
        if "logit_bias" in call_kwargs and endpoint_key in _NO_LOGIT_BIAS_ENDPOINTS:
            call_kwargs.pop("logit_bias", None)
        try:
            response = openai_client.chat.completions.create(
                model=effective_model,
                messages=messages,
                **call_kwargs,
            )
            if inspect.isawaitable(response):
                response = await response
        except Exception as exc:
            if "logit_bias" in call_kwargs and _is_logit_bias_unsupported_error(exc):
                _NO_LOGIT_BIAS_ENDPOINTS.add(endpoint_key)
                retry_kwargs = dict(call_kwargs)
                retry_kwargs.pop("logit_bias", None)
                response = openai_client.chat.completions.create(
                    model=effective_model,
                    messages=messages,
                    **retry_kwargs,
                )
                if inspect.isawaitable(response):
                    response = await response
            else:
                raise
        assistant_message = str(response.choices[0].message.content or "")
        if store_turn:
            await self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=assistant_message,
                    session_id=session_id,
                    model=model,
                )
            )
        return assistant_message

    async def chat_anthropic(
        self,
        user_message: str,
        *,
        anthropic_client: Any,
        model: str,
        session_id: str | None = None,
        namespace: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_tokens: int = 1024,
        fast_mode: bool = False,
        store_turn: bool = True,
        **kwargs: Any,
    ) -> str:
        """Async chat via Anthropic Messages API with ephemeral cache_control memory blocks."""
        read_res = await self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model,
                response_format="llm_context",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        system_blocks = _build_anthropic_system_blocks(read_res, system_prompt)
        create_kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": user_message}],
            **kwargs,
        }
        if system_blocks:
            create_kwargs["system"] = system_blocks
        response = anthropic_client.messages.create(**create_kwargs)
        if inspect.isawaitable(response):
            response = await response
        assistant_message = _extract_anthropic_text(response)
        if store_turn:
            await self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=assistant_message,
                    session_id=session_id,
                    model=model,
                )
            )
        return assistant_message

    async def chat_gemini(
        self,
        user_message: str,
        *,
        gemini_client: Any,
        model: str,
        session_id: str | None = None,
        namespace: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        fast_mode: bool = False,
        store_turn: bool = True,
        **kwargs: Any,
    ) -> str:
        """Async chat via Google Gemini with system_instruction framing."""
        read_res = await self.memory.read(
            user_message,
            **_build_read_kwargs(
                target_model=model,
                response_format="llm_context",
                namespace=namespace,
                fast_mode=fast_mode,
            ),
        )
        system_instruction = _build_gemini_system_instruction(read_res, system_prompt)
        response = _invoke_gemini(gemini_client, model, user_message, system_instruction, kwargs)
        if inspect.isawaitable(response):
            response = await response
        assistant_message = _extract_gemini_text(response)
        if store_turn:
            await self.memory.turn(
                **_build_turn_kwargs(
                    self.memory,
                    user_message=user_message,
                    assistant_response=assistant_message,
                    session_id=session_id,
                    model=model,
                )
            )
        return assistant_message

    async def chat_subconscious(
        self,
        user_message: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> IntrinsicGenerateResponse:
        """Async subconscious memory-streamed generation via embedded orchestrator or HTTP."""
        effective_model = _resolve_effective_model(self.memory, target_model, model)
        orchestrator = getattr(self.memory, "_orchestrator", None)
        if orchestrator is not None:
            ensure_init = getattr(self.memory, "_ensure_initialized", None)
            if callable(ensure_init):
                ensure_init()
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                orchestrator,
                runtime=_resolve_optional_runtime(self._runtime),
            )
            llm_kwargs = _resolve_llm_transport_kwargs(self.memory)
            result = await stream_orch.generate(
                tenant_id=_resolve_tenant_id(self.memory) or "default",
                prompt=user_message,
                query=query,
                target_model=effective_model,
                provider=provider,
                system_prompt=system_prompt,
                session_id=session_id,
                namespace=namespace,
                max_results=max_results,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                fast_mode=fast_mode,
                store_turn=store_turn,
                subconscious_config=sub_cfg,
                **llm_kwargs,
            )
            return _subconscious_result_to_response(
                result,
                fallback_model=effective_model or "default",
                fallback_provider=provider,
            )

        return await self.memory.generate(
            user_message,
            query=query,
            target_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            fast_mode=fast_mode,
            store_turn=store_turn,
            subconscious=True,
            subconscious_mode=subconscious_mode,
            listener_mode=listener_mode,
            refractory_tokens=refractory_tokens,
            firing_threshold=firing_threshold,
            max_injections=max_injections,
            strip_recall_tags=strip_recall_tags,
        )

    async def stream_subconscious(
        self,
        user_message: str,
        *,
        query: str | None = None,
        target_model: str | None = None,
        model: str | None = None,
        provider: Literal[
            "auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"
        ] = "auto",
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Async stream of subconscious tokens and recall events via embedded or HTTP SSE."""
        effective_model = _resolve_effective_model(self.memory, target_model, model)
        orchestrator = getattr(self.memory, "_orchestrator", None)
        if orchestrator is not None:
            ensure_init = getattr(self.memory, "_ensure_initialized", None)
            if callable(ensure_init):
                ensure_init()
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                orchestrator,
                runtime=_resolve_optional_runtime(self._runtime),
            )
            llm_kwargs = _resolve_llm_transport_kwargs(self.memory)
            async for event in stream_orch.stream_generate(
                tenant_id=_resolve_tenant_id(self.memory) or "default",
                prompt=user_message,
                query=query,
                target_model=effective_model,
                provider=provider,
                system_prompt=system_prompt,
                session_id=session_id,
                namespace=namespace,
                max_results=max_results,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                fast_mode=fast_mode,
                store_turn=store_turn,
                subconscious_config=sub_cfg,
                **llm_kwargs,
            ):
                yield event
            return

        async for event in self.memory.generate_stream(
            user_message,
            query=query,
            target_model=effective_model,
            provider=provider,
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            fast_mode=fast_mode,
            store_turn=store_turn,
            subconscious=True,
            subconscious_mode=subconscious_mode,
            listener_mode=listener_mode,
            refractory_tokens=refractory_tokens,
            firing_threshold=firing_threshold,
            max_injections=max_injections,
            strip_recall_tags=strip_recall_tags,
        ):
            yield event

    async def chat_hf_subconscious(
        self,
        user_message: str,
        *,
        model_id: str,
        query: str | None = None,
        system_prompt: str = "You are a helpful assistant with persistent memory.",
        session_id: str | None = None,
        namespace: str | None = None,
        max_results: int = 10,
        max_new_tokens: int = 128,
        temperature: float = 0.2,
        fast_mode: bool = False,
        store_turn: bool = True,
        subconscious_mode: Literal[
            "auto", "explicit_cue", "latent_steering", "side_channel_only"
        ] = "auto",
        listener_mode: Literal["auto", "token_window", "hidden_state", "hybrid"] = "auto",
        refractory_tokens: int | None = None,
        firing_threshold: float | None = None,
        max_injections: int | None = None,
        strip_recall_tags: bool = True,
    ) -> dict[str, Any]:
        """Run async white-box HF subconscious generation via local runtime or HTTP."""
        orchestrator = getattr(self.memory, "_orchestrator", None)
        runtime = _resolve_optional_runtime(self._runtime)
        hf_models = getattr(runtime, "_hf_models", None)
        has_local_hf = isinstance(hf_models, dict) and model_id in hf_models

        if orchestrator is not None or has_local_hf:
            if orchestrator is not None:
                ensure_init = getattr(self.memory, "_ensure_initialized", None)
                if callable(ensure_init):
                    ensure_init()
            from src.subconscious.stream_orchestrator import SubconsciousStreamOrchestrator

            sub_cfg = _build_subconscious_config(
                subconscious_mode=subconscious_mode,
                listener_mode=listener_mode,
                refractory_tokens=refractory_tokens,
                firing_threshold=firing_threshold,
                max_injections=max_injections,
                strip_recall_tags=strip_recall_tags,
            )
            stream_orch = SubconsciousStreamOrchestrator(
                orchestrator,
                runtime=runtime,
                http_client=None if orchestrator is not None else self.memory,
            )
            llm_kwargs = _resolve_llm_transport_kwargs(self.memory)
            return dict(
                await stream_orch.generate(
                    tenant_id=_resolve_tenant_id(self.memory) or "default",
                    prompt=user_message,
                    query=query,
                    target_model=model_id,
                    provider="hf_whitebox",
                    system_prompt=system_prompt,
                    session_id=session_id,
                    namespace=namespace,
                    max_results=max_results,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    fast_mode=fast_mode,
                    store_turn=store_turn,
                    subconscious_config=sub_cfg,
                    **llm_kwargs,
                )
            )

        resp = await self.memory.generate(
            user_message,
            query=query,
            target_model=model_id,
            provider="hf_whitebox",
            system_prompt=system_prompt,
            session_id=session_id,
            namespace=namespace,
            max_results=max_results,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            fast_mode=fast_mode,
            store_turn=store_turn,
            subconscious=True,
            subconscious_mode=subconscious_mode,
            listener_mode=listener_mode,
            refractory_tokens=refractory_tokens,
            firing_threshold=firing_threshold,
            max_injections=max_injections,
            strip_recall_tags=strip_recall_tags,
        )
        return resp.model_dump()


__all__ = ["AsyncCMLIntrinsicClient", "CMLIntrinsicClient"]
