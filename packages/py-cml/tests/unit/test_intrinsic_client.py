"""Unit tests for Multi-Model ActiveCML SDK (`py-cml`) & `CMLIntrinsicClient`."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import cml
from cml import (
    AsyncCMLIntrinsicClient,
    AsyncCognitiveMemoryLayer,
    CMLIntrinsicClient,
    CMLOpenAIHelper,
    CognitiveMemoryLayer,
    EmbeddedCognitiveMemoryLayer,
)
from cml._endpoints import (
    build_intrinsic_calibrate_body,
    build_intrinsic_generate_body,
    build_read_body,
    build_read_stream_body,
    build_turn_body,
)
from cml.config import CMLConfig
from cml.integrations import (
    AsyncCMLIntrinsicClient as IntegrationsAsyncIntrinsic,
)
from cml.integrations import (
    CMLIntrinsicClient as IntegrationsSyncIntrinsic,
)
from cml.models import (
    DashboardIntrinsicOverviewResponse,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateResponse,
    ReadResponse,
)


class _TinyTokenizer:
    """Minimal deterministic tokenizer compatible with IntrinsicModelRuntime & SynapticKVInjector."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 3
        self.all_special_ids = {0, 1, 2, 3}
        self._word_to_id: dict[str, int] = {}
        self._id_to_word: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>"}

    def _token_id(self, word: str) -> int:
        clean = word.strip(".,!?:;\n\t")
        if not clean:
            return self.unk_token_id
        if clean in self._word_to_id:
            return self._word_to_id[clean]
        tid = 16 + (sum((i + 1) * ord(c) for i, c in enumerate(clean)) % (self.vocab_size - 16))
        self._word_to_id[clean] = tid
        self._id_to_word.setdefault(tid, clean)
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [self._token_id(tok) for tok in text.split() if tok.strip()]
        if add_special_tokens:
            return [self.bos_token_id, *ids]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for tid in token_ids:
            tid_i = int(tid)
            if skip_special_tokens and tid_i in self.all_special_ids:
                continue
            pieces.append(self._id_to_word.get(tid_i, f"tok{tid_i}"))
        return " ".join(pieces)

    def __call__(self, text: str, return_tensors: str | None = None) -> dict[str, object]:
        ids = self.encode(text, add_special_tokens=True)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def _tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_public_exports_and_model_reexports() -> None:
    """CMLIntrinsicClient and AsyncCMLIntrinsicClient are exported at top-level and integrations."""
    assert cml.CMLIntrinsicClient is IntegrationsSyncIntrinsic
    assert cml.AsyncCMLIntrinsicClient is IntegrationsAsyncIntrinsic
    assert IntrinsicGenerateResponse is not None
    assert IntrinsicCalibrateResponse is not None
    assert DashboardIntrinsicOverviewResponse is not None


def test_read_response_intrinsic_convenience_properties() -> None:
    """ReadResponse exposes typed intrinsic convenience properties with safe empty defaults."""
    empty = ReadResponse(query="q", memories=[], total_count=0, elapsed_ms=1.0)
    assert empty.synaptic_kv_prefix is None
    assert empty.logit_bias == {}
    assert empty.anthropic_system_blocks == []
    assert empty.intrinsic_selected_depths == []

    payload = {
        "canonical_kv_prefix": "<synaptic_memory_kv_prefix>\n[ENGRAM] User lives in Zurich.\n</synaptic_memory_kv_prefix>",
        "logit_bias": {"42": 2.5, "99": -3.0},
        "anthropic_system_blocks": [
            {
                "type": "text",
                "text": "<synaptic_memory_kv_prefix>...</synaptic_memory_kv_prefix>",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "selected_depths": ["synaptic_kv", "logit"],
    }
    resp = ReadResponse(
        query="Where do I live?",
        memories=[],
        total_count=0,
        elapsed_ms=2.0,
        retrieval_meta={"intrinsic_injection": payload},
    )
    assert resp.synaptic_kv_prefix == payload["canonical_kv_prefix"]
    assert resp.logit_bias == {"42": 2.5, "99": -3.0}
    assert resp.anthropic_system_blocks == payload["anthropic_system_blocks"]
    assert resp.intrinsic_selected_depths == ["synaptic_kv", "logit"]


def test_endpoint_builders_omit_target_model_when_none_and_include_when_set() -> None:
    """build_read_body, build_read_stream_body, build_turn_body omit target_model by default."""
    assert "target_model" not in build_read_body("hi")
    assert "target_model" not in build_read_stream_body("hi")
    assert "target_model" not in build_turn_body("hi")

    assert build_read_body("hi", target_model="gpt-4o")["target_model"] == "gpt-4o"
    assert (
        build_read_stream_body("hi", target_model="Qwen/Qwen3.5-9B")["target_model"]
        == "Qwen/Qwen3.5-9B"
    )
    assert (
        build_turn_body("hi", target_model="claude-sonnet-4-5")["target_model"]
        == "claude-sonnet-4-5"
    )

    gen_body = build_intrinsic_generate_body("hello", target_model="gpt-4o", store_turn=True)
    assert gen_body["prompt"] == "hello"
    assert gen_body["target_model"] == "gpt-4o"
    assert gen_body["store_turn"] is True

    cal_body = build_intrinsic_calibrate_body(
        "Qwen/Qwen3.5-9B",
        embeddings=[[0.1, 0.2]],
        hidden_by_layer={1: [[0.3, 0.4]]},
        rank=16,
    )
    assert cal_body["model_id"] == "Qwen/Qwen3.5-9B"
    assert cal_body["hidden_by_layer"] == {"1": [[0.3, 0.4]]}
    assert cal_body["rank"] == 16


def test_sync_client_target_model_forwarding_and_intrinsic_endpoints(cml_config: CMLConfig) -> None:
    """CognitiveMemoryLayer forwards target_model and supports generate/calibrate/overview."""
    client = CognitiveMemoryLayer(config=cml_config)
    client._transport.request = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            {"query": "q", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {"query": "q", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {
                "memory_context": "",
                "memories_retrieved": 0,
                "memories_stored": 1,
                "reconsolidation_applied": False,
            },
            {
                "text": "Zurich",
                "target_model": "gpt-4o",
                "provider_used": "openai_compatible",
                "memories_retrieved": 1,
                "selected_depths": ["synaptic_kv"],
                "applied_mechanisms": ["synaptic_kv"],
                "elapsed_ms": 5.0,
            },
            {
                "success": True,
                "model_id": "qwen-tiny",
                "embed_dim": 4,
                "hidden_dim": 32,
                "layers_calibrated": [0, 1],
                "rank": 16,
                "message": "ok",
            },
            {
                "enabled": True,
                "default_target_model": "gpt-4o",
                "vram_guardrail_allow_hf_load": False,
                "registered_hf_models": ["qwen-tiny"],
                "calibrated_projectors": ["qwen-tiny"],
                "domain_lora_adapters": {},
                "cache_stats": {},
                "supported_families": ["qwen", "openai"],
            },
        ]
    )

    client.read("q")
    assert "target_model" not in client._transport.request.call_args_list[0][1]["json"]

    client.read("q", target_model="gpt-4o")
    assert client._transport.request.call_args_list[1][1]["json"]["target_model"] == "gpt-4o"

    client.turn("hello", target_model="claude-sonnet-4-5")
    assert (
        client._transport.request.call_args_list[2][1]["json"]["target_model"]
        == "claude-sonnet-4-5"
    )

    gen_res = client.generate("Where?", target_model="gpt-4o")
    assert isinstance(gen_res, IntrinsicGenerateResponse)
    assert gen_res.text == "Zurich"
    assert client._transport.request.call_args_list[3][0] == ("POST", "/memory/generate")

    cal_res = client.calibrate_intrinsic(
        "qwen-tiny", embeddings=[[0.1, 0.2, 0.3, 0.4]], hidden_by_layer={"0": [[0.5] * 32]}, rank=16
    )
    assert isinstance(cal_res, IntrinsicCalibrateResponse)
    assert cal_res.layers_calibrated == [0, 1]
    assert client._transport.request.call_args_list[4][0] == ("POST", "/memory/intrinsic/calibrate")

    ov = client.dashboard_intrinsic_overview()
    assert isinstance(ov, DashboardIntrinsicOverviewResponse)
    assert ov.registered_hf_models == ["qwen-tiny"]
    assert client._transport.request.call_args_list[5][0] == (
        "GET",
        "/dashboard/intrinsic/overview",
    )
    assert client._transport.request.call_args_list[5][1]["use_admin_key"] is True


@pytest.mark.asyncio
async def test_async_client_target_model_and_intrinsic_endpoints(cml_config: CMLConfig) -> None:
    """AsyncCognitiveMemoryLayer forwards target_model and supports generate/calibrate/overview."""
    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport.request = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {"query": "q", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            {
                "memory_context": "",
                "memories_retrieved": 0,
                "memories_stored": 1,
                "reconsolidation_applied": False,
            },
            {
                "text": "ok",
                "target_model": "gpt-4o",
                "provider_used": "openai_compatible",
                "memories_retrieved": 0,
                "selected_depths": [],
                "applied_mechanisms": [],
                "elapsed_ms": 1.0,
            },
        ]
    )

    await client.read("q", target_model="gpt-4o")
    assert client._transport.request.call_args_list[0][1]["json"]["target_model"] == "gpt-4o"

    await client.turn("hi", target_model="gemini-2.5-flash")
    assert (
        client._transport.request.call_args_list[1][1]["json"]["target_model"] == "gemini-2.5-flash"
    )

    ns = client.with_namespace("work")
    res = await ns.generate("prompt", target_model="gpt-4o")
    assert res.text == "ok"
    assert client._transport.request.call_args_list[2][1]["json"]["namespace"] == "work"


def test_intrinsic_client_chat_openai_apc_logit_bias_and_vllm_lora(cml_config: CMLConfig) -> None:
    """CMLIntrinsicClient.chat_openai prepends APC prefix, passes logit_bias, and swaps LoRA model."""
    memory = CognitiveMemoryLayer(config=cml_config)
    prefix = "<synaptic_memory_kv_prefix>\n[ENGRAM:fact:city] User lives in Zurich.\n</synaptic_memory_kv_prefix>"
    memory._transport.request = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            {
                "query": "Where do I live?",
                "memories": [],
                "llm_context": "## Facts\n- User lives in Zurich.",
                "total_count": 1,
                "elapsed_ms": 2.0,
                "retrieval_meta": {
                    "intrinsic_injection": {
                        "canonical_kv_prefix": prefix,
                        "logit_bias": {"1001": 2.5},
                        "lora_adapter_id": "tenant-default-lora-v1",
                        "selected_depths": ["synaptic_kv", "logit", "weight_lora"],
                    }
                },
            },
            {
                "memory_context": "",
                "memories_retrieved": 1,
                "memories_stored": 1,
                "reconsolidation_applied": False,
            },
        ]
    )
    fake_openai = MagicMock()
    fake_openai.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="You live in Zurich."))]
    )

    intrinsic = CMLIntrinsicClient(memory)
    reply = intrinsic.chat_openai(
        "Where do I live?",
        openai_client=fake_openai,
        model="Qwen/Qwen3.5-9B",
        session_id="s1",
        system_prompt="Be concise.",
        vllm_lora_routing=True,
    )

    assert reply == "You live in Zurich."
    read_call = memory._transport.request.call_args_list[0]
    assert read_call[1]["json"]["target_model"] == "Qwen/Qwen3.5-9B"

    oai_call = fake_openai.chat.completions.create.call_args[1]
    assert oai_call["model"] == "tenant-default-lora-v1"
    assert oai_call["logit_bias"] == {"1001": 2.5}
    sys_msg = oai_call["messages"][0]["content"]
    assert sys_msg.startswith(prefix)
    assert sys_msg.index(prefix) < sys_msg.index("Be concise.") < sys_msg.index("## Facts")

    turn_call = memory._transport.request.call_args_list[1]
    assert turn_call[0] == ("POST", "/memory/turn")
    assert turn_call[1]["json"]["target_model"] == "Qwen/Qwen3.5-9B"


def test_intrinsic_client_chat_anthropic_ephemeral_cache_blocks(cml_config: CMLConfig) -> None:
    """CMLIntrinsicClient.chat_anthropic passes ephemeral cache_control system blocks."""
    memory = CognitiveMemoryLayer(config=cml_config)
    ephemeral_block = {
        "type": "text",
        "text": "<synaptic_memory_kv_prefix>\n[ENGRAM] Vegetarian.\n</synaptic_memory_kv_prefix>",
        "cache_control": {"type": "ephemeral"},
    }
    memory._transport.request = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            {
                "query": "Dinner?",
                "memories": [],
                "llm_context": "## Preferences\n- Vegetarian.",
                "total_count": 1,
                "elapsed_ms": 2.0,
                "retrieval_meta": {
                    "intrinsic_injection": {
                        "canonical_kv_prefix": ephemeral_block["text"],
                        "anthropic_system_blocks": [ephemeral_block],
                        "selected_depths": ["synaptic_kv"],
                    }
                },
            },
            {
                "memory_context": "",
                "memories_retrieved": 1,
                "memories_stored": 1,
                "reconsolidation_applied": False,
            },
        ]
    )
    fake_anthropic = MagicMock()
    fake_anthropic.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Try roasted vegetable risotto.")]
    )

    intrinsic = CMLIntrinsicClient(memory)
    reply = intrinsic.chat_anthropic(
        "Dinner?",
        anthropic_client=fake_anthropic,
        model="claude-sonnet-4-5",
        system_prompt="Suggest healthy meals.",
        max_tokens=256,
    )

    assert reply == "Try roasted vegetable risotto."
    anth_kwargs = fake_anthropic.messages.create.call_args[1]
    assert anth_kwargs["model"] == "claude-sonnet-4-5"
    assert anth_kwargs["max_tokens"] == 256
    assert anth_kwargs["system"][0] == ephemeral_block
    assert anth_kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Suggest healthy meals." in anth_kwargs["system"][1]["text"]
    assert "Vegetarian." in anth_kwargs["system"][1]["text"]


def test_intrinsic_client_chat_gemini_system_instruction(cml_config: CMLConfig) -> None:
    """CMLIntrinsicClient.chat_gemini passes system_instruction on google-genai mock clients."""
    memory = CognitiveMemoryLayer(config=cml_config)
    prefix = "<synaptic_memory_kv_prefix>\n[ENGRAM] Uses Neovim.\n</synaptic_memory_kv_prefix>"
    memory._transport.request = MagicMock(  # type: ignore[method-assign]
        return_value={
            "query": "Which editor?",
            "memories": [],
            "llm_context": "## Facts\n- Uses Neovim.",
            "total_count": 1,
            "elapsed_ms": 1.5,
            "retrieval_meta": {
                "intrinsic_injection": {
                    "canonical_kv_prefix": prefix,
                    "gemini_system_prefix": prefix,
                    "selected_depths": ["synaptic_kv"],
                }
            },
        }
    )
    fake_gemini = MagicMock()
    fake_gemini.models.generate_content.return_value = SimpleNamespace(text="You use Neovim.")

    intrinsic = CMLIntrinsicClient(memory)
    reply = intrinsic.chat_gemini(
        "Which editor?",
        gemini_client=fake_gemini,
        model="gemini-2.5-flash",
        system_prompt="Answer directly.",
        store_turn=False,
    )

    assert reply == "You use Neovim."
    gem_kwargs = fake_gemini.models.generate_content.call_args[1]
    assert gem_kwargs["model"] == "gemini-2.5-flash"
    assert gem_kwargs["contents"] == "Which editor?"
    sys_inst = gem_kwargs["config"]["system_instruction"]
    assert sys_inst.startswith(prefix)
    assert "Answer directly." in sys_inst
    assert "Uses Neovim." in sys_inst


def test_intrinsic_client_sync_chat_hf_over_http(cml_config: CMLConfig) -> None:
    """CMLIntrinsicClient.chat_hf reconstructs a packet from HTTP ReadResponse and runs HF runtime."""
    from src.intrinsic.runtime import IntrinsicModelRuntime

    runtime = IntrinsicModelRuntime()
    model = _tiny_qwen2()
    tok = _TinyTokenizer()
    model_id = f"tiny-qwen-sync-{uuid4().hex[:8]}"

    memory = CognitiveMemoryLayer(config=cml_config)
    mid = str(uuid4())
    memory._transport.request = MagicMock(  # type: ignore[method-assign]
        return_value={
            "query": "Where does user live?",
            "memories": [
                {
                    "id": mid,
                    "text": "User lives in Zurich and likes espresso.",
                    "type": "semantic_fact",
                    "confidence": 0.95,
                    "relevance": 0.9,
                    "timestamp": "2026-01-01T00:00:00Z",
                    "metadata": {"key": "fact:city"},
                }
            ],
            "facts": [
                {
                    "id": mid,
                    "text": "User lives in Zurich and likes espresso.",
                    "type": "semantic_fact",
                    "confidence": 0.95,
                    "relevance": 0.9,
                    "timestamp": "2026-01-01T00:00:00Z",
                    "metadata": {"key": "fact:city"},
                }
            ],
            "preferences": [],
            "episodes": [],
            "constraints": [],
            "total_count": 1,
            "elapsed_ms": 2.0,
        }
    )

    intrinsic = CMLIntrinsicClient(memory, runtime=runtime)
    intrinsic.register_hf_model(model_id, model, tok)
    out = intrinsic.chat_hf(
        "Where does user live?",
        model_id=model_id,
        max_new_tokens=4,
        use_caa=True,
        use_kv_injection=True,
        use_knn_lm=True,
        use_steering=True,
        store_turn=False,
    )

    assert isinstance(out["text"], str)
    assert len(out["generated_token_ids"]) <= 4
    assert "synaptic_kv" in out["depths_applied"]
    assert "activation" in out["depths_applied"]
    assert "knn_lm" in out["depths_applied"]


@pytest.mark.asyncio
async def test_async_intrinsic_client_and_embedded_chat_hf() -> None:
    """AsyncCMLIntrinsicClient.chat_hf and EmbeddedCognitiveMemoryLayer.generate run end-to-end with tiny Qwen2."""
    from src.intrinsic.runtime import get_intrinsic_runtime

    runtime = get_intrinsic_runtime()
    model = _tiny_qwen2()
    tok = _TinyTokenizer()
    model_id = f"tiny-qwen-embedded-{uuid4().hex[:8]}"

    async with EmbeddedCognitiveMemoryLayer(
        db_path=":memory:",
        embedding_provider="mock",
    ) as memory:
        await memory.write("User lives in Zurich and is strictly vegetarian.")

        intrinsic = AsyncCMLIntrinsicClient(memory, runtime=runtime)
        intrinsic.register_hf_model(model_id, model, tok)

        cal_info = await intrinsic.calibrate_hf_model(
            model_id,
            anchor_texts=[
                "User lives in Zurich.",
                "User is vegetarian.",
                "Always use metric units.",
                "Favorite tea is hojicha.",
            ],
            rank=4,
        )
        assert cal_info.model_id == model_id

        out = await intrinsic.chat_hf(
            "Where do I live?",
            model_id=model_id,
            max_new_tokens=4,
            use_caa=True,
            use_kv_injection=True,
            use_knn_lm=True,
            use_steering=True,
            store_turn=True,
        )
        assert isinstance(out["text"], str)
        assert len(out["generated_token_ids"]) <= 4
        assert "synaptic_kv" in out["depths_applied"]
        assert "activation" in out["depths_applied"]

        gen_res = await memory.generate(
            "What dietary constraint do I have?",
            target_model=model_id,
            provider="hf_whitebox",
            max_new_tokens=4,
        )
        assert isinstance(gen_res, IntrinsicGenerateResponse)
        assert gen_res.provider_used == "hf_whitebox"
        assert gen_res.target_model == model_id

        cal_res = await memory.calibrate_intrinsic(
            f"pairs-{uuid4().hex[:6]}",
            embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            hidden_by_layer={0: [[0.1] * 16, [0.2] * 16]},
            rank=2,
        )
        assert isinstance(cal_res, IntrinsicCalibrateResponse)
        assert cal_res.success is True
        assert cal_res.layers_calibrated == [0]


def test_openai_helper_intrinsic_disabled_vs_enabled(cml_config: CMLConfig) -> None:
    """CMLOpenAIHelper preserves legacy behavior by default and enables APC/logit_bias when opted in."""
    prefix = "<synaptic_memory_kv_prefix>\n[ENGRAM] Prefers tea.\n</synaptic_memory_kv_prefix>"
    read_payload = {
        "query": "Drink?",
        "memories": [],
        "llm_context": "## Preferences\n- Prefers tea.",
        "total_count": 1,
        "elapsed_ms": 1.0,
        "retrieval_meta": {
            "intrinsic_injection": {
                "canonical_kv_prefix": prefix,
                "logit_bias": {"77": 2.0},
                "lora_adapter_id": "tea-lora",
            }
        },
    }
    turn_payload = {"memory_context": "", "memories_retrieved": 1, "memories_stored": 1}

    # 1. Default enable_intrinsic=False
    mem_legacy = CognitiveMemoryLayer(config=cml_config)
    mem_legacy._transport.request = MagicMock(side_effect=[read_payload, turn_payload])  # type: ignore[method-assign]
    oai_legacy = MagicMock()
    oai_legacy.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Tea!"))]
    )
    helper_legacy = CMLOpenAIHelper(mem_legacy, oai_legacy, model="gpt-4o")
    assert helper_legacy.chat("Drink?") == "Tea!"
    assert "target_model" not in mem_legacy._transport.request.call_args_list[0][1]["json"]
    legacy_create_kw = oai_legacy.chat.completions.create.call_args[1]
    assert "logit_bias" not in legacy_create_kw
    assert not legacy_create_kw["messages"][0]["content"].startswith(prefix)

    # 2. enable_intrinsic=True
    mem_intr = CognitiveMemoryLayer(config=cml_config)
    mem_intr._transport.request = MagicMock(side_effect=[read_payload, turn_payload])  # type: ignore[method-assign]
    oai_intr = MagicMock()
    oai_intr.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Oolong tea!"))]
    )
    helper_intr = CMLOpenAIHelper(
        mem_intr,
        oai_intr,
        model="gpt-4o",
        enable_intrinsic=True,
        vllm_lora_routing=True,
    )
    assert helper_intr.chat("Drink?", session_id="s1") == "Oolong tea!"
    assert mem_intr._transport.request.call_args_list[0][1]["json"]["target_model"] == "gpt-4o"
    assert mem_intr._transport.request.call_args_list[1][1]["json"]["target_model"] == "gpt-4o"
    intr_create_kw = oai_intr.chat.completions.create.call_args[1]
    assert intr_create_kw["model"] == "tea-lora"
    assert intr_create_kw["logit_bias"] == {"77": 2.0}
    assert intr_create_kw["messages"][0]["content"].startswith(prefix)
