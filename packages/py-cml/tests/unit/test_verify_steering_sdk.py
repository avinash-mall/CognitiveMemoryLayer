"""Unit and parity tests for verify_steering across contracts, FastAPI, and py-cml SDK."""

from __future__ import annotations

import inspect
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import cml
import cml.models as sdk_models
import cml.models.requests as sdk_requests
import cml.models.responses as sdk_responses
import cml_contracts.models as contracts_models
from cml import (
    AsyncCognitiveMemoryLayer,
    AsyncNamespacedClient,
    CMLConfig,
    CognitiveMemoryLayer,
    EmbeddedCognitiveMemoryLayer,
    EmbeddedConfig,
    LayerSteeringDelta,
    LogitDeltaItem,
    NamespacedClient,
    SteeringVerificationArmResult,
    SteeringVerificationRequest,
    SteeringVerificationResponse,
)
from cml._endpoints import build_verify_steering_body
from cml.embedded_config import (
    EmbeddedDatabaseConfig,
    EmbeddedEmbeddingConfig,
    EmbeddedLLMConfig,
)
from cml.exceptions import ValidationError


def _sample_verification_payload(**overrides: Any) -> dict[str, Any]:
    """Return a valid SteeringVerificationResponse payload dict."""
    payload: dict[str, Any] = {
        "prompt": "Where do I live?",
        "target_model": "qwen-9b",
        "provider_used": "hf_whitebox",
        "verification_mode": "whitebox_causal_steering",
        "thinking_steered": True,
        "sham_control_ignored": True,
        "whitebox_hidden_shifted": True,
        "whitebox_output_diverged": True,
        "first_divergent_step": 4,
        "kl_divergence": 0.42,
        "max_layer_l2_shift": 1.85,
        "mean_target_alignment_delta": 0.23,
        "baseline_arm": {
            "arm": "baseline",
            "thinking_text": "I do not have location context.",
            "pre_injection_thinking": "I do not have location context.",
            "post_injection_thinking": "",
            "visible_text": "I am not sure where you live.",
            "thinking_chars": 30,
            "stream_interrupts": 0,
            "subconscious_recalls": [],
            "matched_anchors_in_thinking": [],
            "matched_anchors_in_answer": [],
            "applied_mechanisms": [],
            "elapsed_ms": 10.5,
        },
        "steered_arm": {
            "arm": "steered",
            "thinking_text": "Thinking before recall... Recalled Zurich.",
            "pre_injection_thinking": "Thinking before recall...",
            "post_injection_thinking": " Recalled Zurich.",
            "visible_text": "You live in Zurich.",
            "thinking_chars": 42,
            "stream_interrupts": 1,
            "subconscious_recalls": [
                {
                    "memory_id": "mem-1",
                    "formatted_cue": "[Recalled: User lives in Zurich.]",
                    "raw_text": "User lives in Zurich.",
                    "memory_type": "semantic_fact",
                    "trigger_token_idx": 4,
                    "delivered_token_idx": 5,
                    "accumulated_energy": 0.78,
                    "converging_pathways": ["semantic", "lexical"],
                    "injection_style": "latent_steering",
                    "probe_latency_ms": 1.4,
                }
            ],
            "matched_anchors_in_thinking": ["Zurich"],
            "matched_anchors_in_answer": ["Zurich"],
            "applied_mechanisms": ["subconscious_latent_steering"],
            "elapsed_ms": 15.2,
        },
        "sham_arm": {
            "arm": "sham",
            "thinking_text": "Ignoring unrelated plant watering cue.",
            "visible_text": "I am not sure where you live.",
            "thinking_chars": 38,
            "stream_interrupts": 1,
            "subconscious_recalls": [],
            "matched_anchors_in_thinking": [],
            "matched_anchors_in_answer": [],
            "applied_mechanisms": ["subconscious_latent_steering"],
            "elapsed_ms": 14.0,
        },
        "layer_deltas": [
            {
                "layer_idx": 12,
                "is_steered_layer": True,
                "l2_perturbation_norm": 1.85,
                "cosine_similarity_base_vs_steered": 0.87,
                "target_alignment_before": 0.11,
                "target_alignment_after": 0.34,
                "target_alignment_delta": 0.23,
            }
        ],
        "top_promoted_tokens": [
            {
                "token_id": 42,
                "token_text": "Zurich",
                "logprob_base": -5.2,
                "logprob_steered": -0.8,
                "logprob_delta": 4.4,
                "prob_base": 0.0055,
                "prob_steered": 0.449,
            }
        ],
        "top_suppressed_tokens": [
            {
                "token_id": 99,
                "token_text": "unknown",
                "logprob_base": -1.1,
                "logprob_steered": -4.6,
                "logprob_delta": -3.5,
                "prob_base": 0.333,
                "prob_steered": 0.01,
            }
        ],
        "verdict_reasons": [
            "Steered arm recovered expected anchor 'Zurich' in thinking and answer.",
            "Sham control did not adopt irrelevant cue.",
        ],
        "report_markdown": "# Steering Verification\nPASS",
        "elapsed_ms": 41.3,
    }
    payload.update(overrides)
    return payload


def _install_fake_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    *,
    captured: list[dict[str, Any]],
    response_payload: dict[str, Any] | None = None,
) -> None:
    """Install a mock `src.subconscious.diagnostics` module for isolated tests."""
    fake_mod = ModuleType("src.subconscious.diagnostics")
    result_payload = response_payload or _sample_verification_payload()

    class _FakeSteeringDiagnosticVerifier:
        def __init__(self, orchestrator: Any, *, runtime: Any | None = None) -> None:
            self.orchestrator = orchestrator
            self.runtime = runtime

        async def verify(self, **kwargs: Any) -> dict[str, Any]:
            captured.append(
                {
                    "orchestrator": self.orchestrator,
                    "runtime": self.runtime,
                    "kwargs": kwargs,
                }
            )
            return dict(result_payload)

    fake_mod.SteeringDiagnosticVerifier = _FakeSteeringDiagnosticVerifier  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.subconscious.diagnostics", fake_mod)


def test_steering_contract_reexports_and_validation() -> None:
    """All 5 steering models share canonical identity across cml_contracts, src.api.schemas, and cml."""
    server_schemas: Any | None
    try:
        from src.api import schemas as server_schemas
    except ModuleNotFoundError:
        server_schemas = None

    for name in (
        "LayerSteeringDelta",
        "LogitDeltaItem",
        "SteeringVerificationArmResult",
        "SteeringVerificationRequest",
        "SteeringVerificationResponse",
    ):
        canonical = getattr(contracts_models, name)
        if server_schemas is not None:
            assert getattr(server_schemas, name) is canonical
            assert name in server_schemas.__all__
        assert getattr(sdk_models, name) is canonical
        assert getattr(cml, name) is canonical
        assert name in sdk_models.__all__
        assert name in cml.__all__

    assert sdk_requests.SteeringVerificationRequest is contracts_models.SteeringVerificationRequest
    assert "SteeringVerificationRequest" in sdk_requests.__all__
    for resp_name in (
        "LayerSteeringDelta",
        "LogitDeltaItem",
        "SteeringVerificationArmResult",
        "SteeringVerificationResponse",
    ):
        assert getattr(sdk_responses, resp_name) is getattr(contracts_models, resp_name)
        assert resp_name in sdk_responses.__all__

    assert cml.__all__ == sorted(cml.__all__)

    req = SteeringVerificationRequest(prompt="Where do I live?")
    assert req.provider == "auto"
    assert req.max_results == 2
    assert req.max_new_tokens == 512
    assert req.include_sham_control is True
    assert req.zero_prompt_ablation is True
    assert req.top_k_logits == 10
    assert req.fast_mode is True
    assert req.expected_anchors == []

    resp = SteeringVerificationResponse.model_validate(_sample_verification_payload())
    assert resp.thinking_steered is True
    assert isinstance(resp.baseline_arm, SteeringVerificationArmResult)
    assert isinstance(resp.steered_arm, SteeringVerificationArmResult)
    assert isinstance(resp.layer_deltas[0], LayerSteeringDelta)
    assert isinstance(resp.top_promoted_tokens[0], LogitDeltaItem)
    assert resp.steered_arm.subconscious_recalls[0].memory_id == "mem-1"


def test_build_verify_steering_body() -> None:
    """build_verify_steering_body applies defaults, overrides, and Pydantic validation."""
    default_body = build_verify_steering_body("Where do I live?")
    assert default_body["prompt"] == "Where do I live?"
    assert default_body["provider"] == "auto"
    assert default_body["expected_anchors"] == []
    assert default_body["max_results"] == 2
    assert default_body["max_new_tokens"] == 512
    assert default_body["include_sham_control"] is True
    assert default_body["zero_prompt_ablation"] is True
    assert default_body["top_k_logits"] == 10
    assert default_body["fast_mode"] is True

    custom_body = build_verify_steering_body(
        "Where do I live?",
        query="user city",
        target_model="qwen-9b",
        provider="hf_whitebox",
        system_prompt="Custom sys",
        namespace="work",
        session_id="sess-1",
        expected_anchors=["Zurich"],
        max_results=5,
        max_new_tokens=256,
        include_sham_control=False,
        sham_cue_text="Sham text",
        zero_prompt_ablation=False,
        top_k_logits=20,
        fast_mode=False,
    )
    assert custom_body == {
        "prompt": "Where do I live?",
        "query": "user city",
        "target_model": "qwen-9b",
        "provider": "hf_whitebox",
        "system_prompt": "Custom sys",
        "namespace": "work",
        "session_id": "sess-1",
        "expected_anchors": ["Zurich"],
        "max_results": 5,
        "max_new_tokens": 256,
        "include_sham_control": False,
        "sham_cue_text": "Sham text",
        "zero_prompt_ablation": False,
        "top_k_logits": 20,
        "fast_mode": False,
    }

    with pytest.raises(ValidationError):
        build_verify_steering_body("")
    with pytest.raises(ValidationError):
        build_verify_steering_body("hello", max_results=0)
    with pytest.raises(ValidationError):
        build_verify_steering_body("hello", top_k_logits=51)


def test_verify_steering_signature_parity() -> None:
    """verify_steering has 100% identical parameter signatures across sync/async/namespaced/embedded."""
    classes = [
        CognitiveMemoryLayer,
        AsyncCognitiveMemoryLayer,
        NamespacedClient,
        AsyncNamespacedClient,
        EmbeddedCognitiveMemoryLayer,
    ]
    baseline_sig = inspect.signature(CognitiveMemoryLayer.verify_steering)
    baseline_params = [(p.name, p.kind, p.default) for p in baseline_sig.parameters.values()]

    for cls in classes[1:]:
        sig = inspect.signature(cls.verify_steering)
        params = [(p.name, p.kind, p.default) for p in sig.parameters.values()]
        assert params == baseline_params, f"Parameter signature mismatch on {cls.__name__}"


def test_sync_and_namespaced_verify_steering(cml_config: CMLConfig) -> None:
    """CognitiveMemoryLayer and NamespacedClient post to /memory/verify_steering."""
    client = CognitiveMemoryLayer(config=cml_config)
    payload = _sample_verification_payload()
    client._transport.request = MagicMock(return_value=payload)  # type: ignore[method-assign]

    res = client.verify_steering(
        "Where do I live?",
        target_model="qwen-9b",
        provider="hf_whitebox",
        expected_anchors=["Zurich"],
        max_results=3,
    )
    assert isinstance(res, SteeringVerificationResponse)
    assert res.thinking_steered is True
    assert res.steered_arm.matched_anchors_in_answer == ["Zurich"]
    client._transport.request.assert_called_once()
    args, kwargs = client._transport.request.call_args
    assert args == ("POST", "/memory/verify_steering")
    assert kwargs["json"]["prompt"] == "Where do I live?"
    assert kwargs["json"]["target_model"] == "qwen-9b"
    assert kwargs["json"]["provider"] == "hf_whitebox"
    assert kwargs["json"]["expected_anchors"] == ["Zurich"]
    assert kwargs["json"]["max_results"] == 3

    ns = client.with_namespace("work")
    client._transport.request = MagicMock(return_value=payload)  # type: ignore[method-assign]
    ns_res = ns.verify_steering("Where do I live?")
    assert isinstance(ns_res, SteeringVerificationResponse)
    assert client._transport.request.call_args[1]["json"]["namespace"] == "work"

    client._transport.request = MagicMock(return_value=payload)  # type: ignore[method-assign]
    ns.verify_steering("Where do I live?", namespace="explicit-ns")
    assert client._transport.request.call_args[1]["json"]["namespace"] == "explicit-ns"


@pytest.mark.asyncio
async def test_async_and_namespaced_verify_steering(cml_config: CMLConfig) -> None:
    """AsyncCognitiveMemoryLayer and AsyncNamespacedClient post to /memory/verify_steering."""
    client = AsyncCognitiveMemoryLayer(config=cml_config)
    payload = _sample_verification_payload()
    client._transport.request = AsyncMock(return_value=payload)  # type: ignore[method-assign]

    res = await client.verify_steering(
        "Where do I live?",
        target_model="qwen-9b",
        expected_anchors=["Zurich"],
        top_k_logits=5,
    )
    assert isinstance(res, SteeringVerificationResponse)
    assert res.kl_divergence == 0.42
    client._transport.request.assert_awaited_once()
    args, kwargs = client._transport.request.call_args
    assert args == ("POST", "/memory/verify_steering")
    assert kwargs["json"]["top_k_logits"] == 5
    assert kwargs["json"]["expected_anchors"] == ["Zurich"]

    ns = client.with_namespace("personal")
    client._transport.request = AsyncMock(return_value=payload)  # type: ignore[method-assign]
    ns_res = await ns.verify_steering("Where do I live?")
    assert isinstance(ns_res, SteeringVerificationResponse)
    assert client._transport.request.call_args[1]["json"]["namespace"] == "personal"

    client._transport.request = AsyncMock(return_value=payload)  # type: ignore[method-assign]
    await ns.verify_steering("Where do I live?", namespace="override-ns")
    assert client._transport.request.call_args[1]["json"]["namespace"] == "override-ns"


@pytest.mark.asyncio
async def test_embedded_verify_steering(monkeypatch: pytest.MonkeyPatch) -> None:
    """EmbeddedCognitiveMemoryLayer.verify_steering delegates to SteeringDiagnosticVerifier."""
    captured: list[dict[str, Any]] = []
    _install_fake_diagnostics(monkeypatch, captured=captured)
    fake_runtime = object()
    monkeypatch.setattr(
        "cml.embedded._resolve_optional_intrinsic_runtime",
        lambda: fake_runtime,
    )

    emb_cfg = EmbeddedConfig(
        tenant_id="emb-tenant",
        database=EmbeddedDatabaseConfig(database_url="sqlite+aiosqlite:///:memory:"),
        embedding=EmbeddedEmbeddingConfig(provider="mock"),
        llm=EmbeddedLLMConfig(
            base_url="http://localhost:9999/v1",
            api_key="test-emb-key",
            model="qwen-emb",
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        ),
    )
    async with EmbeddedCognitiveMemoryLayer(config=emb_cfg) as memory:
        res = await memory.verify_steering(
            "Where do I live?",
            query="user city",
            provider="openai_compatible",
            namespace="ns-emb",
            session_id="sess-emb",
            expected_anchors=["Zurich"],
            max_results=4,
            max_new_tokens=128,
            include_sham_control=False,
            sham_cue_text="Sham cue",
            zero_prompt_ablation=False,
            top_k_logits=7,
            fast_mode=False,
        )

    assert isinstance(res, SteeringVerificationResponse)
    assert res.thinking_steered is True
    assert len(captured) == 1
    call = captured[0]
    assert call["runtime"] is fake_runtime
    assert call["kwargs"] == {
        "tenant_id": "emb-tenant",
        "prompt": "Where do I live?",
        "query": "user city",
        "target_model": "qwen-emb",
        "provider": "openai_compatible",
        "system_prompt": "You are a helpful assistant with persistent memory.",
        "namespace": "ns-emb",
        "session_id": "sess-emb",
        "expected_anchors": ["Zurich"],
        "max_results": 4,
        "max_new_tokens": 128,
        "include_sham_control": False,
        "sham_cue_text": "Sham cue",
        "zero_prompt_ablation": False,
        "top_k_logits": 7,
        "fast_mode": False,
        "llm_base_url": "http://localhost:9999/v1",
        "llm_api_key": "test-emb-key",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    }


def test_fastapi_verify_steering_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /api/v1/memory/verify_steering invokes SteeringDiagnosticVerifier and validates output."""
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api import routes

    captured: list[dict[str, Any]] = []
    _install_fake_diagnostics(monkeypatch, captured=captured)
    fake_runtime = object()
    monkeypatch.setattr(
        routes,
        "_resolve_intrinsic_symbol",
        lambda name, fallback_submodules=(): lambda: fake_runtime,
    )

    fake_orchestrator = SimpleNamespace(name="orch")
    mini_app = FastAPI()
    mini_app.include_router(routes.router, prefix="/api/v1")
    mini_app.dependency_overrides[routes.get_auth_context] = lambda: SimpleNamespace(
        tenant_id="api-tenant",
        can_write=True,
    )
    mini_app.dependency_overrides[routes.get_orchestrator] = lambda: fake_orchestrator

    with TestClient(mini_app) as client:
        resp = client.post(
            "/api/v1/memory/verify_steering",
            json={
                "prompt": "Where do I live?",
                "query": "city",
                "target_model": "qwen-api",
                "provider": "hf_whitebox",
                "namespace": "ns-api",
                "session_id": "sess-api",
                "expected_anchors": ["Zurich"],
                "max_results": 3,
                "max_new_tokens": 256,
                "include_sham_control": True,
                "zero_prompt_ablation": True,
                "top_k_logits": 8,
                "fast_mode": False,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    validated = SteeringVerificationResponse.model_validate(body)
    assert validated.thinking_steered is True
    assert validated.steered_arm.matched_anchors_in_answer == ["Zurich"]
    assert len(captured) == 1
    assert captured[0]["orchestrator"] is fake_orchestrator
    assert captured[0]["runtime"] is fake_runtime
    assert captured[0]["kwargs"]["tenant_id"] == "api-tenant"
    assert captured[0]["kwargs"]["target_model"] == "qwen-api"
    assert captured[0]["kwargs"]["expected_anchors"] == ["Zurich"]
    assert captured[0]["kwargs"]["top_k_logits"] == 8
