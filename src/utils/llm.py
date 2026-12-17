"""LLM client abstraction for chunking and extraction."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from openai import AsyncOpenAI

from ..core.config import get_settings
from .logging_config import get_logger

logger = get_logger(__name__)


# Default base URLs per OpenAI-compatible provider (used when base_url not set in config)
_OPENAI_DEFAULT_BASE = "https://api.openai.com/v1"
_OPENAI_COMPATIBLE_DEFAULT_BASE = "http://localhost:8000/v1"
_OLLAMA_DEFAULT_BASE = "http://localhost:11434/v1"


_REASONING_MODEL_TOKENS = ("qwen", "qwq", "deepseek", "nemotron", "r1")


class LLMClient(ABC):
    """Abstract LLM client interface."""

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
        system_prompt: str | None = None,
        disable_thinking: bool = False,
    ) -> str:
        """Return raw text completion."""
        ...

    @abstractmethod
    async def complete_json(
        self,
        prompt: str,
        schema: dict | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        """Return parsed JSON from completion."""
        ...


JSON_SYSTEM_PROMPT = "You are a JSON generator. Always respond with valid JSON only, no markdown."
JSON_ARRAY_SYSTEM_PROMPT = (
    "You are a JSON generator. Always respond with a valid JSON array only, no markdown."
)


async def _complete_json_via_complete(
    client: "LLMClient", prompt: str, temperature: float
) -> dict[str, Any]:
    """complete_json for providers with no native JSON mode: prompt, then parse.

    Shared by the Gemini and Claude adapters, which had byte-identical bodies.
    Unlike OpenAICompatibleClient there is no `response_format` to fall back from,
    so correctness rests entirely on the system prompt plus tolerant parsing.
    """
    response = await client.complete(
        prompt, temperature=temperature, system_prompt=JSON_SYSTEM_PROMPT
    )
    return _parse_json_from_response(response)


def _content_or_warn(response: Any, *, where: str, max_tokens: int) -> str:
    """Return message content, logging loudly when it comes back empty.

    A reasoning model whose thinking is parsed into a separate field spends the token
    budget on `reasoning_content` and returns `content=""` once it hits the cap. Callers
    then see an empty string that is indistinguishable from a genuine empty answer, which
    silently degrades into a wrong result (a judge scoring 0, an extractor finding
    nothing). Surface it instead: either raise max_tokens or disable thinking via
    LLM_*__EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}.
    """
    choice = response.choices[0]
    content = choice.message.content or ""
    if not content.strip():
        logger.warning(
            "llm_empty_content",
            extra={
                "where": where,
                "model": getattr(response, "model", "?"),
                "finish_reason": getattr(choice, "finish_reason", None),
                "max_tokens": max_tokens,
                "reasoning_chars": len(
                    getattr(choice.message, "reasoning_content", None)
                    or getattr(choice.message, "reasoning", None)
                    or ""
                ),
            },
        )
    return content


def _strip_thinking_blocks(text: str, *, salvage_json: bool = False) -> str:
    """Strip <think>...</think> reasoning blocks (or unclosed <think> spans) from text."""
    if not text:
        return text
    lower = text.lower()
    if "</think>" in lower:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        if "<think>" in cleaned.lower():
            m_tail = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
            if m_tail is not None:
                cleaned = cleaned[: m_tail.start()].strip()
        if cleaned:
            return cleaned
        tail = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()
        return tail
    if "<think>" in lower:
        m_open = re.search(r"<think>", text, flags=re.IGNORECASE)
        if m_open is not None:
            prefix = text[: m_open.start()].strip()
            if salvage_json:
                after = text[m_open.end() :]
                m_json = re.search(r"[\{\[]", after)
                if m_json is not None:
                    return (
                        f"{prefix} {after[m_json.start() :]}" if prefix else after[m_json.start() :]
                    ).strip()
            return prefix
    return text


def _is_extra_body_rejected_error(exc: Exception) -> bool:
    """Return True when an API error indicates auto-injected extra_body keys were rejected."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (400, 422):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "extra_body",
            "chat_template_kwargs",
            "enable_thinking",
            "reasoning",
            "unrecognized",
            "extra inputs",
        )
    )


def _parse_json_from_response(response: str) -> dict[str, Any]:
    """Extract and parse JSON from LLM response text."""
    cleaned = _strip_thinking_blocks(response, salvage_json=True)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(cleaned):
            if ch not in "{[":
                continue
            try:
                obj, _end = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, (dict, list)):
                    return obj  # type: ignore[return-value]
            except json.JSONDecodeError:
                continue
        match = re.search(r"\[.*\]|\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise


class OpenAICompatibleClient(LLMClient):
    """Single client for any OpenAI-compatible API (OpenAI, local server, Ollama, proxies)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        _provider: str | None = None,
        extra_body: dict | None = None,
    ) -> None:
        """Create client. Pass base_url/model/api_key, or leave None to use llm_internal config."""
        import os

        settings = get_settings()
        cfg = settings.llm_internal
        provider = _provider or cfg.provider
        self.model = model or cfg.model
        self._base_url = base_url
        self._api_key = api_key
        if base_url is None:
            self._base_url = cfg.base_url or (
                _OPENAI_DEFAULT_BASE
                if provider == "openai"
                else (
                    _OPENAI_COMPATIBLE_DEFAULT_BASE
                    if provider in ("openai_compatible", "vllm", "sglang")
                    else _OLLAMA_DEFAULT_BASE
                )
            )
        if self._api_key is None:
            if base_url is not None:
                self._api_key = "dummy"
            elif provider == "openai":
                self._api_key = (
                    cfg.api_key
                    or os.environ.get("OPENAI_API_KEY")
                    or os.environ.get("OPENROUTER_API_KEY")
                    or ""
                )
            else:
                self._api_key = (
                    cfg.api_key
                    or os.environ.get("OPENAI_API_KEY")
                    or os.environ.get("OPENROUTER_API_KEY")
                    or "dummy"
                )
        self.extra_body = extra_body if extra_body is not None else cfg.extra_body
        self._rejected_thinking_keys: set[str] = set()
        self.client = AsyncOpenAI(base_url=self._base_url, api_key=self._api_key)

    def _effective_extra_body(
        self, *, disable_thinking: bool
    ) -> tuple[dict[str, Any] | None, bool]:
        """Return effective extra_body with thinking disabled for reasoning models when requested."""
        if not disable_thinking or not any(
            tok in (self.model or "").lower() for tok in _REASONING_MODEL_TOKENS
        ):
            return self.extra_body, False
        orig = self.extra_body if isinstance(self.extra_body, dict) else {}
        base = dict(orig)
        if "chat_template_kwargs" not in self._rejected_thinking_keys:
            ctk = base.get("chat_template_kwargs")
            if not isinstance(ctk, dict) or "enable_thinking" not in ctk:
                base["chat_template_kwargs"] = {
                    **(ctk if isinstance(ctk, dict) else {}),
                    "enable_thinking": False,
                }
        if "reasoning" not in self._rejected_thinking_keys and "reasoning" not in base:
            base["reasoning"] = {"enabled": False}
        if not base:
            return self.extra_body, False
        return base, base != orig

    def _record_rejected_extra_body_keys(self, exc: Exception) -> dict[str, Any] | None:
        """Record which auto-injected thinking-suppression key(s) were rejected and return fallback extra_body."""
        msg_low = str(exc).lower()
        orig = self.extra_body if isinstance(self.extra_body, dict) else {}
        mentions_reasoning = "reasoning" in msg_low and "reasoning" not in orig
        mentions_ctk = (
            "chat_template_kwargs" in msg_low or "enable_thinking" in msg_low
        ) and "chat_template_kwargs" not in orig
        if (
            mentions_reasoning
            and not mentions_ctk
            and "reasoning" not in self._rejected_thinking_keys
        ):
            self._rejected_thinking_keys.add("reasoning")
        elif (
            mentions_ctk
            and not mentions_reasoning
            and "chat_template_kwargs" not in self._rejected_thinking_keys
        ):
            self._rejected_thinking_keys.add("chat_template_kwargs")
        else:
            self._rejected_thinking_keys.update({"chat_template_kwargs", "reasoning"})
        narrowed, _ = self._effective_extra_body(disable_thinking=True)
        return narrowed

    async def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
        system_prompt: str | None = None,
        disable_thinking: bool = False,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        eff_extra, auto_injected = self._effective_extra_body(disable_thinking=disable_thinking)
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=eff_extra,
            )
        except Exception as exc:
            if auto_injected and _is_extra_body_rejected_error(exc):
                narrowed = self._record_rejected_extra_body_keys(exc)
                try:
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_body=narrowed,
                    )
                except Exception as exc2:
                    if narrowed != self.extra_body and _is_extra_body_rejected_error(exc2):
                        self._rejected_thinking_keys.update({"chat_template_kwargs", "reasoning"})
                        response = await self.client.chat.completions.create(
                            model=self.model,
                            messages=messages,  # type: ignore[arg-type]
                            temperature=temperature,
                            max_tokens=max_tokens,
                            extra_body=self.extra_body,
                        )
                    else:
                        raise
            else:
                raise
        content = _content_or_warn(response, where="complete", max_tokens=max_tokens)
        if disable_thinking and ("<think>" in content.lower() or "</think>" in content.lower()):
            content = _strip_thinking_blocks(content)
        return content

    async def complete_json(
        self,
        prompt: str,
        schema: dict | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        # max_tokens caps runaway generation: without it, a degenerate completion under
        # guided JSON decoding can run until the model's context fills (observed 90KB+ /
        # 4+ minutes on a local vLLM). Callers degrade gracefully on truncated JSON.
        messages = [
            {
                "role": "system",
                "content": JSON_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ]
        eff_extra, auto_injected = self._effective_extra_body(disable_thinking=True)

        async def _call_chat(
            *,
            extra_body: dict[str, Any] | None,
            use_response_format: bool,
        ) -> Any:
            if use_response_format:
                return await self.client.chat.completions.create(  # type: ignore[call-overload]
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    extra_body=extra_body,
                )
            return await self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )

        try:
            response = await _call_chat(extra_body=eff_extra, use_response_format=True)
            text = _content_or_warn(response, where="complete_json", max_tokens=max_tokens) or "{}"
        except Exception as exc:
            msg_low = str(exc).lower()
            is_response_format_err = "response_format" in msg_low and not any(
                tok in msg_low
                for tok in ("extra_body", "chat_template_kwargs", "enable_thinking", "reasoning")
            )
            if auto_injected and _is_extra_body_rejected_error(exc) and not is_response_format_err:
                narrowed = self._record_rejected_extra_body_keys(exc)
                try:
                    response = await _call_chat(extra_body=narrowed, use_response_format=True)
                    text = (
                        _content_or_warn(response, where="complete_json", max_tokens=max_tokens)
                        or "{}"
                    )
                except Exception as exc2:
                    if (
                        narrowed != self.extra_body
                        and _is_extra_body_rejected_error(exc2)
                        and "response_format" not in str(exc2).lower()
                    ):
                        self._rejected_thinking_keys.update({"chat_template_kwargs", "reasoning"})
                        narrowed = self.extra_body
                        try:
                            response = await _call_chat(
                                extra_body=narrowed, use_response_format=True
                            )
                            text = (
                                _content_or_warn(
                                    response, where="complete_json", max_tokens=max_tokens
                                )
                                or "{}"
                            )
                        except Exception:
                            response = await _call_chat(
                                extra_body=self.extra_body, use_response_format=False
                            )
                            text = (
                                _content_or_warn(
                                    response,
                                    where="complete_json_fallback",
                                    max_tokens=max_tokens,
                                )
                                or "{}"
                            )
                    else:
                        response = await _call_chat(extra_body=narrowed, use_response_format=False)
                        text = (
                            _content_or_warn(
                                response, where="complete_json_fallback", max_tokens=max_tokens
                            )
                            or "{}"
                        )
            else:
                try:
                    response = await _call_chat(extra_body=eff_extra, use_response_format=False)
                    text = (
                        _content_or_warn(
                            response, where="complete_json_fallback", max_tokens=max_tokens
                        )
                        or "{}"
                    )
                except Exception as fb_exc:
                    if auto_injected and _is_extra_body_rejected_error(fb_exc):
                        narrowed = self._record_rejected_extra_body_keys(fb_exc)
                        try:
                            response = await _call_chat(
                                extra_body=narrowed, use_response_format=False
                            )
                        except Exception as fb_exc2:
                            if narrowed != self.extra_body and _is_extra_body_rejected_error(
                                fb_exc2
                            ):
                                self._rejected_thinking_keys.update(
                                    {"chat_template_kwargs", "reasoning"}
                                )
                                response = await _call_chat(
                                    extra_body=self.extra_body, use_response_format=False
                                )
                            else:
                                raise
                        text = (
                            _content_or_warn(
                                response, where="complete_json_fallback", max_tokens=max_tokens
                            )
                            or "{}"
                        )
                    else:
                        raise
        return _parse_json_from_response(text)


class MockLLMClient(LLMClient):
    """Mock LLM client for tests; returns fixed or programmable responses."""

    def __init__(
        self,
        fixed_response: str | None = None,
        fixed_json: dict[str, Any] | None = None,
    ) -> None:
        self.fixed_response = fixed_response or "[]"
        self.fixed_json = fixed_json

    async def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
        system_prompt: str | None = None,
        disable_thinking: bool = False,
    ) -> str:
        if disable_thinking and (
            "<think>" in self.fixed_response.lower() or "</think>" in self.fixed_response.lower()
        ):
            return _strip_thinking_blocks(self.fixed_response)
        return self.fixed_response

    async def complete_json(
        self,
        prompt: str,
        schema: dict | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        if self.fixed_json is not None:
            return self.fixed_json
        return json.loads(self.fixed_response)


def _gemini_client(api_key: str, model: str) -> LLMClient:
    """Lazy import and return a Gemini-backed LLMClient adapter."""
    try:
        import asyncio

        import google.generativeai as genai
    except ImportError as e:
        raise ImportError(
            "gemini provider requires the google-generativeai package. "
            "Install with: pip install google-generativeai"
        ) from e

    class _GeminiClient(LLMClient):
        def __init__(self, api_key: str, model: str) -> None:
            genai.configure(api_key=api_key)
            self._model_name = model
            self._model = genai.GenerativeModel(model)

        async def complete(
            self,
            prompt: str,
            temperature: float = 0.0,
            max_tokens: int = 500,
            system_prompt: str | None = None,
            disable_thinking: bool = False,
        ) -> str:
            loop = asyncio.get_running_loop()
            contents = prompt
            if system_prompt:
                contents = f"{system_prompt}\n\n{prompt}"
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            response = await loop.run_in_executor(
                None,
                lambda: self._model.generate_content(
                    contents,
                    generation_config=generation_config,
                ),
            )
            if not response or not response.text:
                return ""
            text = response.text
            return _strip_thinking_blocks(text) if disable_thinking else text

        async def complete_json(
            self,
            prompt: str,
            schema: dict | None = None,
            temperature: float = 0.0,
            max_tokens: int = 2000,
        ) -> dict[str, Any]:
            return await _complete_json_via_complete(self, prompt, temperature)

    return _GeminiClient(api_key, model)


def _claude_client(api_key: str, model: str) -> LLMClient:
    """Lazy import and return a Claude-backed LLMClient adapter."""
    try:
        from anthropic import AsyncAnthropic
    except ImportError as e:
        raise ImportError(
            "claude provider requires the anthropic package. Install with: pip install anthropic"
        ) from e

    class _ClaudeClient(LLMClient):
        def __init__(self, api_key: str, model: str) -> None:
            self._client = AsyncAnthropic(api_key=api_key)
            self._model = model

        async def complete(
            self,
            prompt: str,
            temperature: float = 0.0,
            max_tokens: int = 500,
            system_prompt: str | None = None,
            disable_thinking: bool = False,
        ) -> str:
            kwargs: dict[str, Any] = dict(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            if system_prompt:
                kwargs["system"] = system_prompt
            response = await self._client.messages.create(**kwargs)
            if not response.content or not response.content[0].text:
                return ""
            text = response.content[0].text
            return _strip_thinking_blocks(text) if disable_thinking else text

        async def complete_json(
            self,
            prompt: str,
            schema: dict | None = None,
            temperature: float = 0.0,
            max_tokens: int = 2000,
        ) -> dict[str, Any]:
            return await _complete_json_via_complete(self, prompt, temperature)

    return _ClaudeClient(api_key, model)


def _build_llm_client_from_config(
    provider: str,
    model: str,
    api_key: str | None,
    base_url: str | None,
    env_prefix: str = "LLM_INTERNAL",
    extra_body: dict | None = None,
) -> LLMClient:
    """Build LLM client from provider/model/api_key/base_url. Handles openai, ollama, anthropic, gemini, vllm, sglang, openai_compatible."""

    # anthropic is alias for claude
    if provider == "anthropic":
        provider = "claude"

    if provider in ("openai", "openai_compatible", "vllm", "sglang", "ollama"):
        if base_url is not None:
            url = base_url
        elif provider == "openai":
            url = _OPENAI_DEFAULT_BASE
        elif provider in ("openai_compatible", "vllm", "sglang"):
            url = _OPENAI_COMPATIBLE_DEFAULT_BASE
        else:
            url = _OLLAMA_DEFAULT_BASE
        key = (
            (api_key or ("dummy" if base_url is not None else ""))
            if provider == "openai"
            else (api_key or "dummy")
        )
        return OpenAICompatibleClient(base_url=url, model=model, api_key=key, extra_body=extra_body)

    if provider == "gemini":
        if not api_key:
            raise ValueError(
                f"{env_prefix}__API_KEY (or OPENAI_API_KEY) is required for provider=gemini"
            )
        return _gemini_client(api_key, model)

    if provider == "claude":
        if not api_key:
            raise ValueError(
                f"{env_prefix}__API_KEY (or OPENAI_API_KEY) is required for provider=claude/anthropic"
            )
        return _claude_client(api_key, model)

    raise ValueError(
        f"Unknown LLM provider: {provider}. Supported: openai, ollama, anthropic, gemini, vllm, sglang, openai_compatible"
    )


def get_internal_llm_client() -> LLMClient:
    """Factory for LLM client used by internal tasks. Reads LLM_INTERNAL__* (and OpenAI-compatible env keys)."""
    import os

    settings = get_settings()
    cfg = settings.llm_internal
    api_key = (
        cfg.api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or ""
    )
    return _build_llm_client_from_config(
        provider=cfg.provider,
        model=cfg.model,
        api_key=api_key,
        base_url=cfg.base_url,
        env_prefix="LLM_INTERNAL",
        extra_body=cfg.extra_body,
    )


def get_eval_llm_client() -> LLMClient:
    """Factory for LLM client used by evaluation (QA, judge). Reads LLM_EVAL__*; falls back to LLM_INTERNAL__*."""
    import os

    settings = get_settings()
    ev = settings.llm_eval
    cfg = settings.llm_internal
    provider = ev.provider if ev.provider is not None else cfg.provider
    model = ev.model if ev.model is not None else cfg.model
    base_url = (
        ev.base_url
        if ev.base_url is not None
        else (cfg.base_url or os.environ.get("OPENAI_BASE_URL") or None)
    )
    api_key = (
        ev.api_key
        if ev.api_key is not None
        else (
            cfg.api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or ""
        )
    )
    return _build_llm_client_from_config(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        env_prefix="LLM_EVAL",
        extra_body=ev.extra_body if ev.extra_body is not None else cfg.extra_body,
    )


# Backward-compatibility alias
