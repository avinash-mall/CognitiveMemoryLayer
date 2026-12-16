from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.utils import llm


def _settings(
    *,
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    base_url: str | None = None,
    eval_provider: str | None = None,
    eval_model: str | None = None,
    eval_api_key: str | None = None,
    eval_base_url: str | None = None,
    extra_body: dict | None = None,
    eval_extra_body: dict | None = None,
):
    return SimpleNamespace(
        llm_internal=SimpleNamespace(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
        ),
        llm_eval=SimpleNamespace(
            provider=eval_provider,
            model=eval_model,
            api_key=eval_api_key,
            base_url=eval_base_url,
            extra_body=eval_extra_body,
        ),
    )


def test_parse_json_from_response_handles_direct_and_embedded_json() -> None:
    assert llm._parse_json_from_response('{"ok": true}') == {"ok": True}
    assert llm._parse_json_from_response("prefix [1, 2, 3] suffix") == [1, 2, 3]


@pytest.mark.asyncio
async def test_mock_llm_client_returns_fixed_values() -> None:
    client = llm.MockLLMClient(fixed_response='{"answer": 1}')
    assert await client.complete("prompt") == '{"answer": 1}'
    assert await client.complete_json("prompt") == {"answer": 1}

    json_client = llm.MockLLMClient(fixed_json={"status": "ok"})
    assert await json_client.complete_json("prompt") == {"status": "ok"}


def test_openai_compatible_client_uses_provider_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    captures: list[tuple[str, str]] = []

    class _FakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            captures.append((base_url, api_key))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=AsyncMock()))

    monkeypatch.setattr(llm, "AsyncOpenAI", _FakeAsyncOpenAI)
    monkeypatch.setattr(
        llm, "get_settings", lambda: _settings(provider="openai", api_key="real-key")
    )
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    openai_client = llm.OpenAICompatibleClient(_provider="openai")

    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: _settings(provider="openai_compatible", api_key=None, base_url=None),
    )
    compat_client = llm.OpenAICompatibleClient(_provider="openai_compatible")

    monkeypatch.setattr(llm, "get_settings", lambda: _settings(provider="ollama"))
    ollama_client = llm.OpenAICompatibleClient(_provider="ollama")

    assert captures[0] == (llm._OPENAI_DEFAULT_BASE, "real-key")
    assert captures[1] == (llm._OPENAI_COMPATIBLE_DEFAULT_BASE, "env-key")
    assert captures[2] == (llm._OLLAMA_DEFAULT_BASE, "env-key")
    assert openai_client.model == "gpt-4o-mini"
    assert compat_client.model == "gpt-4o-mini"
    assert ollama_client.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_openai_compatible_client_complete_json_falls_back_without_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def _create(**kwargs):
        calls.append(kwargs)
        if "response_format" in kwargs:
            raise RuntimeError("unsupported")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"fallback": true}'))]
        )

    class _FakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    monkeypatch.setattr(llm, "AsyncOpenAI", _FakeAsyncOpenAI)
    monkeypatch.setattr(llm, "get_settings", lambda: _settings(api_key="key"))
    client = llm.OpenAICompatibleClient()

    assert await client.complete_json("prompt") == {"fallback": True}
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_build_llm_client_from_config_routes_supported_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai_ctor = MagicMock(return_value="openai-client")
    gemini_ctor = MagicMock(return_value="gemini-client")
    claude_ctor = MagicMock(return_value="claude-client")
    monkeypatch.setattr(llm, "OpenAICompatibleClient", openai_ctor)
    monkeypatch.setattr(llm, "_gemini_client", gemini_ctor)
    monkeypatch.setattr(llm, "_claude_client", claude_ctor)

    assert llm._build_llm_client_from_config("openai", "m", "k", None) == "openai-client"
    assert (
        llm._build_llm_client_from_config("openai_compatible", "m", None, None) == "openai-client"
    )
    assert llm._build_llm_client_from_config("gemini", "m", "k", None) == "gemini-client"
    assert llm._build_llm_client_from_config("anthropic", "m", "k", None) == "claude-client"

    with pytest.raises(ValueError, match="Unknown LLM provider"):
        llm._build_llm_client_from_config("bad", "m", None, None)


def test_build_llm_client_from_config_validates_required_keys() -> None:
    with pytest.raises(ValueError, match="LLM_INTERNAL__API_KEY"):
        llm._build_llm_client_from_config("gemini", "m", None, None)
    with pytest.raises(ValueError, match="LLM_INTERNAL__API_KEY"):
        llm._build_llm_client_from_config("claude", "m", None, None)


def test_build_llm_client_from_config_propagates_helper_import_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm, "_gemini_client", MagicMock(side_effect=ImportError("missing gemini")))
    monkeypatch.setattr(llm, "_claude_client", MagicMock(side_effect=ImportError("missing claude")))

    with pytest.raises(ImportError, match="missing gemini"):
        llm._build_llm_client_from_config("gemini", "m", "k", None)
    with pytest.raises(ImportError, match="missing claude"):
        llm._build_llm_client_from_config("claude", "m", "k", None)


def test_get_internal_llm_client_uses_internal_config_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = MagicMock(return_value="client")
    monkeypatch.setattr(llm, "_build_llm_client_from_config", builder)
    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: _settings(provider="openai", model="gpt-internal", api_key=None, base_url=None),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    assert llm.get_internal_llm_client() == "client"
    builder.assert_called_once_with(
        provider="openai",
        model="gpt-internal",
        api_key="env-key",
        base_url=None,
        env_prefix="LLM_INTERNAL",
        extra_body=None,
    )


def test_get_eval_llm_client_falls_back_to_internal_config(monkeypatch: pytest.MonkeyPatch) -> None:
    builder = MagicMock(return_value="eval-client")
    monkeypatch.setattr(llm, "_build_llm_client_from_config", builder)
    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: _settings(
            provider="openai_compatible",
            model="internal-model",
            api_key="internal-key",
            base_url="http://internal",
            eval_provider=None,
            eval_model="eval-model",
            eval_api_key=None,
            eval_base_url=None,
        ),
    )

    assert llm.get_eval_llm_client() == "eval-client"
    builder.assert_called_once_with(
        provider="openai_compatible",
        model="eval-model",
        api_key="internal-key",
        base_url="http://internal",
        env_prefix="LLM_EVAL",
        extra_body=None,
    )


@pytest.mark.asyncio
async def test_openai_compatible_client_forwards_extra_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def _create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )

    class _FakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    monkeypatch.setattr(llm, "AsyncOpenAI", _FakeAsyncOpenAI)
    monkeypatch.setattr(llm, "get_settings", lambda: _settings(extra_body=extra))

    client = llm.OpenAICompatibleClient(base_url="http://local/v1", model="x")
    await client.complete("prompt")
    await client.complete_json("prompt")

    assert len(calls) == 2
    assert all(c["extra_body"] == extra for c in calls)


def test_openai_compatible_client_uses_dummy_key_for_explicit_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures: list[tuple[str, str]] = []

    class _FakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            captures.append((base_url, api_key))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=AsyncMock()))

    monkeypatch.setattr(llm, "AsyncOpenAI", _FakeAsyncOpenAI)
    monkeypatch.setattr(llm, "get_settings", lambda: _settings())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = llm.OpenAICompatibleClient(base_url="http://local/v1", model="x")

    assert captures == [("http://local/v1", "dummy")]
    assert client.model == "x"
    assert os.environ.get("OPENAI_API_KEY") is None


@pytest.mark.asyncio
async def test_empty_content_from_reasoning_model_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reasoning model that burns its budget thinking returns content='' — never silently.

    Observed with Qwen3.6-27B at max_tokens=300: finish_reason='length', empty content,
    the whole budget in reasoning_content. Downstream that looked like a judge score of 0.
    """

    async def _create(**kwargs):
        return SimpleNamespace(
            model="reasoner",
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(content="", reasoning_content="x" * 1212),
                )
            ],
        )

    class _FakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(llm, "AsyncOpenAI", _FakeAsyncOpenAI)
    monkeypatch.setattr(llm, "get_settings", lambda: _settings())
    monkeypatch.setattr(
        llm.logger,
        "warning",
        lambda event, **kw: warnings.append((event, kw.get("extra", {}))),
    )
    client = llm.OpenAICompatibleClient(base_url="http://local/v1", model="reasoner")

    out = await client.complete("prompt", max_tokens=300)

    assert out == ""
    assert warnings, "empty completion must not pass silently"
    event, extra = warnings[0]
    assert event == "llm_empty_content"
    assert extra["finish_reason"] == "length"
    assert extra["reasoning_chars"] == 1212


def test_parse_json_from_response_strips_thinking_blocks() -> None:
    assert llm._parse_json_from_response('<think>[1]</think>{"selected": [1]}') == {"selected": [1]}
    assert llm._parse_json_from_response(
        '<think>Checking [1] and [4]...</think>\n{"selected": [1, 4]}'
    ) == {"selected": [1, 4]}
    assert llm._parse_json_from_response('<think>partial reasoning {"ok": true}') == {"ok": True}
    assert llm._strip_thinking_blocks("<think>unfinished reasoning cut off at max_tokens") == ""


@pytest.mark.asyncio
async def test_openai_compatible_reasoning_model_extra_body_and_400_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def _create(**kwargs):
        calls.append(kwargs)
        extra_body = kwargs.get("extra_body") or {}
        if "reasoning" in extra_body:
            err = RuntimeError("HTTP 400: extra inputs are not permitted: reasoning")
            err.status_code = 400  # type: ignore[attr-defined]
            raise err
        if "response_format" in kwargs:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='<think>[1]</think>{"selected": [1]}')
                    )
                ]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="<think>hmm</think>\nplain answer"))
            ]
        )

    class _FakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    initial_extra = {"top_k": 20}
    monkeypatch.setattr(llm, "AsyncOpenAI", _FakeAsyncOpenAI)
    monkeypatch.setattr(
        llm,
        "get_settings",
        lambda: _settings(model="qwen4-35b-a3b", extra_body=initial_extra),
    )

    client = llm.OpenAICompatibleClient(base_url="http://local/v1", model="qwen4-35b-a3b")
    assert client.extra_body == {"top_k": 20}

    # 1. disable_thinking=False leaves extra_body untouched (streaming <think> preserved)
    out_raw = await client.complete("prompt", disable_thinking=False)
    assert out_raw == "<think>hmm</think>\nplain answer"
    assert calls[0]["extra_body"] == {"top_k": 20}

    # 2. disable_thinking=True injects chat_template_kwargs + reasoning, narrows out rejected
    #    'reasoning' on 400 while preserving chat_template_kwargs, and strips <think>
    out_clean = await client.complete("prompt", disable_thinking=True)
    assert out_clean == "plain answer"
    assert calls[1]["extra_body"] == {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning": {"enabled": False},
    }
    assert calls[2]["extra_body"] == {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # 3. Subsequent complete_json remembers rejected 'reasoning' key (no redundant 400 retry)
    #    and never mutates client.extra_body
    parsed = await client.complete_json("prompt")
    assert parsed == {"selected": [1]}
    assert len(calls) == 4
    assert calls[3]["extra_body"] == {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert client.extra_body == {"top_k": 20}

    # 4. A backend that rejects ALL unknown extra_body keys falls back cleanly to client.extra_body
    strict_calls: list[dict[str, object]] = []

    async def _strict_create(**kwargs):
        strict_calls.append(kwargs)
        extra_body = kwargs.get("extra_body") or {}
        if "chat_template_kwargs" in extra_body or "reasoning" in extra_body:
            err = RuntimeError("HTTP 422: extra inputs are not permitted")
            err.status_code = 422  # type: ignore[attr-defined]
            raise err
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))]
        )

    class _StrictFakeAsyncOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_strict_create))

    monkeypatch.setattr(llm, "AsyncOpenAI", _StrictFakeAsyncOpenAI)
    strict_client = llm.OpenAICompatibleClient(base_url="http://local/v1", model="deepseek-r1")
    assert await strict_client.complete_json("prompt") == {"ok": 1}
    assert strict_calls[-1]["extra_body"] == {"top_k": 20}
    assert strict_client.extra_body == {"top_k": 20}

