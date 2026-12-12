"""Unit tests for Wave 2B: py-cml subconscious SDK, embedded parity, and intrinsic client."""

from __future__ import annotations

import inspect
import sys
from collections.abc import AsyncIterator
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from cml import (
    AsyncCMLIntrinsicClient,
    AsyncCognitiveMemoryLayer,
    CMLConfig,
    CMLIntrinsicClient,
    CognitiveMemoryLayer,
    EmbeddedCognitiveMemoryLayer,
    EmbeddedConfig,
)
from cml._endpoints import (
    build_intrinsic_calibrate_body,
    build_intrinsic_generate_body,
)
from cml.embedded_config import (
    EmbeddedDatabaseConfig,
    EmbeddedEmbeddingConfig,
    EmbeddedLLMConfig,
)
from cml.exceptions import ValidationError
from cml.models import (
    IntrinsicCalibrateResponse,
    IntrinsicGenerateResponse,
    SubconsciousRecallItem,
)


class _TinyTokenizer:
    """Minimal deterministic tokenizer for white-box HF calibration tests."""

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
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for tid in token_ids:
            tid_i = int(tid)
            if skip_special_tokens and tid_i in self.all_special_ids:
                continue
            pieces.append(self._id_to_word.get(tid_i, f"tok{tid_i}"))
        return " ".join(pieces)


def _tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(11)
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


def _install_fake_stream_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    *,
    captured: list[dict[str, Any]],
) -> None:
    """Install a mock `src.subconscious.stream_orchestrator` module for isolated SDK tests."""
    fake_mod = ModuleType("src.subconscious.stream_orchestrator")

    class _FakeSubconsciousStreamOrchestrator:
        def __init__(
            self,
            orchestrator: Any,
            *,
            runtime: Any | None = None,
            probe_engine: Any | None = None,
            http_client: Any | None = None,
        ) -> None:
            self.orchestrator = orchestrator
            self.runtime = runtime
            self.probe_engine = probe_engine
            self.http_client = http_client

        async def stream_generate(self, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
            captured.append(
                {
                    "method": "stream_generate",
                    "init": {
                        "orchestrator": self.orchestrator,
                        "runtime": self.runtime,
                        "http_client": self.http_client,
                    },
                    "kwargs": kwargs,
                }
            )
            yield {"type": "token", "text": "Zurich"}
            yield {
                "type": "subconscious_recall",
                "recall": {
                    "memory_id": "mem-1",
                    "formatted_cue": "[Recalled: User lives in Zurich.]",
                    "raw_text": "User lives in Zurich.",
                    "memory_type": "semantic_fact",
                    "trigger_token_idx": 4,
                    "delivered_token_idx": 5,
                    "accumulated_energy": 0.72,
                    "converging_pathways": ["semantic", "lexical"],
                    "injection_style": "explicit_cue",
                    "probe_latency_ms": 1.8,
                },
            }
            yield {"type": "done", "text": "You live in Zurich."}

        async def generate(self, **kwargs: Any) -> dict[str, Any]:
            captured.append(
                {
                    "method": "generate",
                    "init": {
                        "orchestrator": self.orchestrator,
                        "runtime": self.runtime,
                        "http_client": self.http_client,
                    },
                    "kwargs": kwargs,
                }
            )
            return {
                "text": "You live in Zurich.",
                "thinking_text": "Checking user city.",
                "internal_context_text": "[Recalled: User lives in Zurich.]",
                "target_model": kwargs.get("target_model") or "default",
                "provider_used": kwargs.get("provider") or "auto",
                "memories_retrieved": 2,
                "selected_depths": ["synaptic_kv"],
                "applied_mechanisms": ["synaptic_kv", "subconscious_explicit_cue"],
                "intrinsic_injection": {"selected_depths": ["synaptic_kv"]},
                "subconscious_recalls": [
                    {
                        "memory_id": "mem-1",
                        "formatted_cue": "[Recalled: User lives in Zurich.]",
                        "raw_text": "User lives in Zurich.",
                        "memory_type": "semantic_fact",
                        "trigger_token_idx": 4,
                        "delivered_token_idx": 5,
                        "accumulated_energy": 0.72,
                        "converging_pathways": ["semantic", "lexical"],
                        "injection_style": "explicit_cue",
                        "probe_latency_ms": 1.8,
                    }
                ],
                "stream_interrupts": 1,
                "elapsed_ms": 12.4,
            }

    fake_mod.SubconsciousStreamOrchestrator = _FakeSubconsciousStreamOrchestrator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.subconscious.stream_orchestrator", fake_mod)


def test_endpoints_subconscious_and_calibrate_builders() -> None:
    """_endpoints builders preserve defaults and validate/serialize Wave 2B fields."""
    default_gen = build_intrinsic_generate_body("hello", target_model="gpt-4o")
    assert default_gen["prompt"] == "hello"
    assert default_gen["target_model"] == "gpt-4o"
    assert default_gen["subconscious"] is True
    assert default_gen["subconscious_mode"] == "auto"
    assert default_gen["listener_mode"] == "auto"
    assert default_gen["strip_recall_tags"] is True

    opted_out = build_intrinsic_generate_body("hello", subconscious=False)
    assert opted_out["subconscious"] is False

    sub_gen = build_intrinsic_generate_body(
        "hello",
        subconscious=True,
        subconscious_mode="latent_steering",
        listener_mode="hybrid",
        refractory_tokens=64,
        firing_threshold=0.45,
        max_injections=2,
        strip_recall_tags=False,
    )
    assert sub_gen["subconscious"] is True
    assert sub_gen["subconscious_mode"] == "latent_steering"
    assert sub_gen["listener_mode"] == "hybrid"
    assert sub_gen["refractory_tokens"] == 64
    assert sub_gen["firing_threshold"] == 0.45
    assert sub_gen["max_injections"] == 2
    assert sub_gen["strip_recall_tags"] is False

    with pytest.raises(ValidationError):
        build_intrinsic_generate_body("hello", refractory_tokens=2)

    default_cal = build_intrinsic_calibrate_body("qwen-9b")
    assert default_cal["model_id"] == "qwen-9b"
    assert default_cal["calibrate_reverse_projector"] is True
    assert default_cal["sample_tenant_memories"] is True
    assert default_cal["max_calibration_samples"] == 1024

    custom_cal = build_intrinsic_calibrate_body(
        "qwen-9b",
        calibrate_reverse_projector=False,
        sample_tenant_memories=False,
        max_calibration_samples=256,
    )
    assert custom_cal["calibrate_reverse_projector"] is False
    assert custom_cal["sample_tenant_memories"] is False
    assert custom_cal["max_calibration_samples"] == 256

    with pytest.raises(ValidationError):
        build_intrinsic_calibrate_body("qwen-9b", max_calibration_samples=2)


def test_sync_async_signature_parity_for_subconscious_methods() -> None:
    """Sync and async clients must expose identical parameter names for Wave 2B methods."""
    for method_name in ("generate", "generate_stream", "calibrate_intrinsic"):
        sync_params = list(inspect.signature(getattr(CognitiveMemoryLayer, method_name)).parameters)
        async_params = list(
            inspect.signature(getattr(AsyncCognitiveMemoryLayer, method_name)).parameters
        )
        assert sync_params == async_params


def test_sync_client_generate_subconscious_stream_and_calibrate(cml_config: CMLConfig) -> None:
    """CognitiveMemoryLayer forwards subconscious generate/stream/calibrate payloads over HTTP."""
    client = CognitiveMemoryLayer(config=cml_config)
    client._transport.request = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            {
                "text": "Zurich",
                "target_model": "gpt-4o",
                "provider_used": "openai_compatible",
                "memories_retrieved": 1,
                "selected_depths": ["synaptic_kv"],
                "applied_mechanisms": ["subconscious_explicit_cue"],
                "elapsed_ms": 8.0,
                "subconscious_recalls": [
                    {
                        "memory_id": "m1",
                        "formatted_cue": "[Recalled: Zurich]",
                        "raw_text": "Zurich",
                        "memory_type": "semantic_fact",
                        "trigger_token_idx": 3,
                        "delivered_token_idx": 4,
                        "accumulated_energy": 0.65,
                        "converging_pathways": ["semantic"],
                        "injection_style": "explicit_cue",
                        "probe_latency_ms": 1.2,
                    }
                ],
                "internal_context_text": "[Recalled: Zurich]",
                "stream_interrupts": 1,
            },
            {
                "success": True,
                "model_id": "qwen-9b",
                "embed_dim": 4,
                "hidden_dim": 32,
                "layers_calibrated": [0, 1],
                "rank": 16,
                "message": "ok",
                "reverse_projector_calibrated": True,
                "calibration_samples_used": 64,
            },
        ]
    )
    client._transport.stream_sse = MagicMock(  # type: ignore[method-assign]
        return_value=iter(
            [
                {"type": "token", "text": "Zurich"},
                {"type": "done", "text": "Zurich"},
            ]
        )
    )

    res = client.generate(
        "Where do I live?",
        target_model="gpt-4o",
        subconscious_mode="explicit_cue",
        listener_mode="hybrid",
        refractory_tokens=48,
        firing_threshold=0.4,
        max_injections=2,
        strip_recall_tags=False,
    )
    assert isinstance(res, IntrinsicGenerateResponse)
    assert res.stream_interrupts == 1
    assert res.internal_context_text == "[Recalled: Zurich]"
    assert len(res.subconscious_recalls) == 1
    assert isinstance(res.subconscious_recalls[0], SubconsciousRecallItem)

    gen_json = client._transport.request.call_args_list[0][1]["json"]
    assert gen_json["subconscious"] is True
    assert gen_json["refractory_tokens"] == 48
    assert gen_json["strip_recall_tags"] is False

    ns = client.with_namespace("work")
    events = list(ns.generate_stream("Where do I live?", target_model="gpt-4o"))
    assert events == [
        {"type": "token", "text": "Zurich"},
        {"type": "done", "text": "Zurich"},
    ]
    stream_call = client._transport.stream_sse.call_args
    assert stream_call[0] == ("/memory/generate/stream",)
    assert stream_call[1]["json_body"]["subconscious"] is True
    assert stream_call[1]["json_body"]["namespace"] == "work"

    cal_res = client.calibrate_intrinsic(
        "qwen-9b",
        calibrate_reverse_projector=True,
        sample_tenant_memories=False,
        max_calibration_samples=64,
    )
    assert isinstance(cal_res, IntrinsicCalibrateResponse)
    assert cal_res.reverse_projector_calibrated is True
    assert cal_res.calibration_samples_used == 64
    cal_json = client._transport.request.call_args_list[1][1]["json"]
    assert cal_json["calibrate_reverse_projector"] is True
    assert cal_json["sample_tenant_memories"] is False
    assert cal_json["max_calibration_samples"] == 64


@pytest.mark.asyncio
async def test_async_client_generate_subconscious_stream_and_calibrate(
    cml_config: CMLConfig,
) -> None:
    """AsyncCognitiveMemoryLayer forwards subconscious generate/stream/calibrate payloads."""
    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport.request = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {
                "text": "Zurich",
                "target_model": "gpt-4o",
                "provider_used": "openai_compatible",
                "memories_retrieved": 1,
                "selected_depths": [],
                "applied_mechanisms": [],
                "elapsed_ms": 4.0,
                "subconscious_recalls": [],
                "internal_context_text": "ctx",
                "stream_interrupts": 2,
            },
            {
                "success": True,
                "model_id": "qwen-9b",
                "embed_dim": 4,
                "hidden_dim": 32,
                "layers_calibrated": [0],
                "rank": 16,
                "message": "ok",
                "reverse_projector_calibrated": True,
                "calibration_samples_used": 128,
            },
        ]
    )

    async def _fake_stream(
        path: str, *, json_body: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        assert path == "/memory/generate/stream"
        assert json_body["subconscious"] is True
        assert json_body["namespace"] == "personal"
        yield {"type": "token", "text": "Matcha"}
        yield {"type": "done", "text": "Matcha"}

    client._transport.stream_sse = _fake_stream  # type: ignore[method-assign]

    res = await client.generate("City?", max_injections=1)
    assert client._transport.request.call_args_list[0][1]["json"]["subconscious"] is True
    assert res.stream_interrupts == 2
    assert res.internal_context_text == "ctx"

    ns = client.with_namespace("personal")
    stream_events = [ev async for ev in ns.generate_stream("Tea?")]
    assert stream_events == [
        {"type": "token", "text": "Matcha"},
        {"type": "done", "text": "Matcha"},
    ]

    cal = await client.calibrate_intrinsic("qwen-9b", max_calibration_samples=128)
    assert cal.reverse_projector_calibrated is True
    assert cal.calibration_samples_used == 128


@pytest.mark.asyncio
async def test_embedded_subconscious_generate_and_generate_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EmbeddedCognitiveMemoryLayer routes subconscious=True and generate_stream to orchestrator."""
    captured: list[dict[str, Any]] = []
    _install_fake_stream_orchestrator(monkeypatch, captured=captured)

    emb_cfg = EmbeddedConfig(
        database=EmbeddedDatabaseConfig(database_url="sqlite+aiosqlite:///:memory:"),
        embedding=EmbeddedEmbeddingConfig(provider="mock"),
        llm=EmbeddedLLMConfig(
            base_url="http://localhost:9999/v1",
            api_key="test-key",
            model="qwen-test",
        ),
    )
    async with EmbeddedCognitiveMemoryLayer(config=emb_cfg) as memory:
        res = await memory.generate(
            "Where do I live?",
            subconscious_mode="latent_steering",
            listener_mode="token_window",
            refractory_tokens=40,
            firing_threshold=0.5,
            max_injections=2,
            strip_recall_tags=False,
        )
        assert isinstance(res, IntrinsicGenerateResponse)
        assert res.text == "You live in Zurich."
        assert res.stream_interrupts == 1
        assert res.internal_context_text == "[Recalled: User lives in Zurich.]"
        assert len(res.subconscious_recalls) == 1
        assert res.subconscious_recalls[0].memory_id == "mem-1"

        gen_call = captured[0]
        assert gen_call["method"] == "generate"
        assert gen_call["kwargs"]["llm_base_url"] == "http://localhost:9999/v1"
        assert gen_call["kwargs"]["llm_api_key"] == "test-key"
        sub_cfg = gen_call["kwargs"]["subconscious_config"]
        assert sub_cfg.injection_style == "latent_steering"
        assert sub_cfg.listener_mode == "token_window"
        assert sub_cfg.refractory_tokens == 40
        assert sub_cfg.firing_threshold == 0.5
        assert sub_cfg.max_injections_per_turn == 2
        assert sub_cfg.strip_recall_tags is False

        events = [
            ev
            async for ev in memory.generate_stream(
                "Where do I live?",
                subconscious=False,
                strip_recall_tags=True,
            )
        ]
        assert len(events) == 3
        stream_call = captured[1]
        assert stream_call["method"] == "stream_generate"
        assert stream_call["kwargs"]["subconscious_config"].max_injections_per_turn == 0


@pytest.mark.asyncio
async def test_embedded_calibrate_intrinsic_reverse_projector_pairs_and_hf() -> None:
    """EmbeddedCognitiveMemoryLayer.calibrate_intrinsic fits reverse projectors for pairs and HF."""
    from src.intrinsic.runtime import get_intrinsic_runtime
    from src.intrinsic.tiered_store import get_tiered_intrinsic_store

    store = get_tiered_intrinsic_store()
    runtime = get_intrinsic_runtime()
    model = _tiny_qwen2()
    tok = _TinyTokenizer()
    hf_id = f"tiny-rev-{uuid4().hex[:8]}"
    pair_id = f"pair-rev-{uuid4().hex[:8]}"
    pair_no_rev_id = f"pair-norev-{uuid4().hex[:8]}"

    async with EmbeddedCognitiveMemoryLayer(
        db_path=":memory:",
        embedding_provider="mock",
    ) as memory:
        cal_pairs = await memory.calibrate_intrinsic(
            pair_id,
            embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            hidden_by_layer={0: [[0.1] * 16, [0.2] * 16]},
            rank=4,
            calibrate_reverse_projector=True,
        )
        assert cal_pairs.reverse_projector_calibrated is True
        assert cal_pairs.calibration_samples_used == 2
        assert store.get_reverse_projector(pair_id) is not None

        cal_no_rev = await memory.calibrate_intrinsic(
            pair_no_rev_id,
            embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            hidden_by_layer={0: [[0.1] * 16, [0.2] * 16]},
            rank=4,
            calibrate_reverse_projector=False,
        )
        assert cal_no_rev.reverse_projector_calibrated is False
        assert store.get_reverse_projector(pair_no_rev_id) is None

        await memory.write("User lives in Zurich and enjoys matcha.")
        await memory.write("User works on distributed databases.")
        runtime.register_hf_model(hf_id, model, tok)

        cal_hf = await memory.calibrate_intrinsic(
            hf_id,
            rank=4,
            calibrate_reverse_projector=True,
            sample_tenant_memories=True,
            max_calibration_samples=16,
        )
        assert cal_hf.success is True
        assert cal_hf.reverse_projector_calibrated is True
        assert cal_hf.calibration_samples_used == 16
        assert store.get_reverse_projector(hf_id) is not None


@pytest.mark.asyncio
async def test_embedded_calibrate_intrinsic_reuses_precomputed_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """calibrate_intrinsic reuses TenantResonanceIndex embeddings with 0 embed_batch calls when >=16."""
    import numpy as np

    from src.intrinsic.activation_hooks import CrossSpaceProjector, HiddenToEmbeddingProjector
    from src.intrinsic.tiered_store import get_tiered_intrinsic_store
    from src.subconscious.resonance_index import TenantResonanceEntry, TenantResonanceIndex

    store = get_tiered_intrinsic_store()
    n_facts = 5
    n_entries = 20
    fact_entries = [
        TenantResonanceEntry(
            memory_id=f"fact:key_{i}",
            text=f"Unembedded fact {i}",
            memory_type="semantic_fact",
        )
        for i in range(n_facts)
    ]
    episodic_entries = [
        TenantResonanceEntry(
            memory_id=f"mem-{i}",
            text=f"Tenant episodic memory number {i} about distributed systems.",
            memory_type="episodic_event",
        )
        for i in range(n_entries)
    ]
    entries = fact_entries + episodic_entries
    total = len(entries)
    embs_arr = np.ones((total, 4), dtype=np.float16) * 0.25
    has_emb = np.array([False] * n_facts + [True] * n_entries, dtype=bool)
    fake_index = TenantResonanceIndex(
        tenant_id="default",
        namespace=None,
        entries=entries,
        embeddings_f16=embs_arr,
        has_embedding=has_emb,
        id_to_row={e.memory_id: i for i, e in enumerate(entries)},
    )

    async def _fake_hydrate(*args: Any, **kwargs: Any) -> TenantResonanceIndex:
        return fake_index

    monkeypatch.setattr(TenantResonanceIndex, "hydrate_from_orchestrator", _fake_hydrate)

    async with EmbeddedCognitiveMemoryLayer(
        db_path=":memory:",
        embedding_provider="mock",
    ) as memory:
        emb_client = memory._orchestrator.hippocampal.embeddings
        embed_batch_spy = AsyncMock(
            side_effect=AssertionError(
                "embed_batch must not be called when >=16 precomputed embeddings exist"
            )
        )
        monkeypatch.setattr(emb_client, "embed_batch", embed_batch_spy)

        dummy_fwd = CrossSpaceProjector.fit_pairs(
            "both-model",
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            {0: [[0.1] * 8, [0.2] * 8]},
            rank=2,
        )
        dummy_rev = HiddenToEmbeddingProjector.fit_pairs(
            "both-model",
            {0: [[0.1] * 8, [0.2] * 8]},
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            rank=2,
        )

        # 1. Runtime exposing calibrate_both_projectors
        both_calls: list[dict[str, Any]] = []

        class _BothRuntime:
            _hf_models = {"both-model": object()}

            def calibrate_both_projectors(
                self,
                model_id: str,
                embed_fn: Any,
                *,
                sample_texts: list[str] | None = None,
                precomputed_embeddings: list[list[float]] | None = None,
                forward_rank: int = 32,
                reverse_rank: int = 64,
                reg: float = 1.0,
            ) -> tuple[CrossSpaceProjector, HiddenToEmbeddingProjector]:
                both_calls.append(
                    {
                        "model_id": model_id,
                        "sample_texts": sample_texts,
                        "precomputed_embeddings": precomputed_embeddings,
                        "forward_rank": forward_rank,
                        "reverse_rank": reverse_rank,
                        "reg": reg,
                    }
                )
                return dummy_fwd, dummy_rev

        monkeypatch.setattr("src.intrinsic.runtime.get_intrinsic_runtime", lambda: _BothRuntime())

        res_both = await memory.calibrate_intrinsic("both-model", rank=16, reg=0.5)
        assert res_both.success is True
        assert res_both.reverse_projector_calibrated is True
        assert res_both.calibration_samples_used == n_entries
        assert embed_batch_spy.call_count == 0
        assert len(both_calls) == 1
        assert len(both_calls[0]["sample_texts"]) == n_entries
        assert len(both_calls[0]["precomputed_embeddings"]) == n_entries
        assert both_calls[0]["forward_rank"] == 16
        assert both_calls[0]["reverse_rank"] == 64
        assert both_calls[0]["reg"] == 0.5
        assert store.get_projector("both-model") is dummy_fwd
        assert store.get_reverse_projector("both-model") is dummy_rev

        # 2. Legacy runtime defining only calibrate_model_projector & calibrate_reverse_projector
        legacy_fwd_texts: list[str] = []
        legacy_rev_texts: list[str] = []

        class _LegacyRuntime:
            _hf_models = {"legacy-model": object()}

            def calibrate_model_projector(
                self,
                model_id: str,
                embed_fn: Any,
                *,
                anchor_texts: list[str] | None = None,
                rank: int = 32,
            ) -> CrossSpaceProjector:
                texts = anchor_texts or []
                embs = embed_fn(texts)
                assert len(embs) == len(texts)
                legacy_fwd_texts.extend(texts)
                return dummy_fwd

            def calibrate_reverse_projector(
                self,
                model_id: str,
                embed_fn: Any,
                *,
                sample_texts: list[str] | None = None,
                rank: int = 64,
            ) -> HiddenToEmbeddingProjector:
                texts = sample_texts or []
                embs = embed_fn(texts)
                assert len(embs) == len(texts)
                legacy_rev_texts.extend(texts)
                return dummy_rev

        monkeypatch.setattr("src.intrinsic.runtime.get_intrinsic_runtime", lambda: _LegacyRuntime())

        res_legacy = await memory.calibrate_intrinsic("legacy-model", rank=8)
        assert res_legacy.success is True
        assert res_legacy.reverse_projector_calibrated is True
        assert res_legacy.calibration_samples_used == n_entries
        assert embed_batch_spy.call_count == 0
        assert len(legacy_fwd_texts) == n_entries
        assert len(legacy_rev_texts) == n_entries

        # 3. Fewer than 16 tenant memories -> embeds ONLY the missing anchors in a single batch
        small_index = TenantResonanceIndex(
            tenant_id="default",
            namespace=None,
            entries=episodic_entries[:2],
            embeddings_f16=embs_arr[n_facts : n_facts + 2],
            has_embedding=np.ones(2, dtype=bool),
            id_to_row={e.memory_id: i for i, e in enumerate(episodic_entries[:2])},
        )

        async def _fake_hydrate_small(*args: Any, **kwargs: Any) -> TenantResonanceIndex:
            return small_index

        monkeypatch.setattr(TenantResonanceIndex, "hydrate_from_orchestrator", _fake_hydrate_small)
        batched_calls: list[list[str]] = []

        async def _fake_embed_batch(texts: list[str]) -> list[list[float]]:
            batched_calls.append(list(texts))
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        monkeypatch.setattr(emb_client, "embed_batch", _fake_embed_batch)
        both_calls.clear()
        monkeypatch.setattr("src.intrinsic.runtime.get_intrinsic_runtime", lambda: _BothRuntime())

        res_small = await memory.calibrate_intrinsic("both-model", rank=8)
        assert len(batched_calls) == 1
        assert episodic_entries[0].text not in batched_calls[0]
        assert episodic_entries[1].text not in batched_calls[0]
        assert res_small.calibration_samples_used == 2 + len(batched_calls[0])
        assert len(both_calls[0]["precomputed_embeddings"]) == res_small.calibration_samples_used


@pytest.mark.asyncio
async def test_intrinsic_client_calibrate_hf_model_reverse_and_subconscious_methods(
    cml_config: CMLConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CMLIntrinsicClient & AsyncCMLIntrinsicClient support reverse calibration and subconscious."""
    # 1. calibrate_hf_model(calibrate_reverse=True vs False)
    sync_runtime = MagicMock()
    sync_runtime.calibrate_model_projector.return_value = MagicMock(model_id="m1")
    sync_client = CognitiveMemoryLayer(config=cml_config)
    sync_intr = CMLIntrinsicClient(sync_client, runtime=sync_runtime)

    def _embed_fn(texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    sync_intr.calibrate_hf_model(
        "m1",
        embed_fn=_embed_fn,
        anchor_texts=["a", "b"],
        sample_texts=["s1", "s2"],
        rank=16,
        calibrate_reverse=True,
    )
    sync_runtime.calibrate_model_projector.assert_called_once()
    sync_runtime.calibrate_reverse_projector.assert_called_once_with(
        "m1",
        _embed_fn,
        sample_texts=["s1", "s2"],
        rank=64,
    )

    sync_runtime.reset_mock()
    sync_intr.calibrate_hf_model(
        "m1",
        embed_fn=_embed_fn,
        anchor_texts=["a"],
        rank=16,
        calibrate_reverse=False,
    )
    sync_runtime.calibrate_reverse_projector.assert_not_called()

    # 2. Sync HTTP chat_subconscious & stream_subconscious
    sync_client.generate = MagicMock(  # type: ignore[method-assign]
        return_value=IntrinsicGenerateResponse(
            text="Zurich",
            target_model="gpt-4o",
            provider_used="openai_compatible",
            stream_interrupts=1,
        )
    )
    sync_client.generate_stream = MagicMock(  # type: ignore[method-assign]
        return_value=iter([{"type": "token", "text": "Zurich"}])
    )
    chat_res = sync_intr.chat_subconscious("Where?", model="gpt-4o", refractory_tokens=32)
    assert chat_res.text == "Zurich"
    assert sync_client.generate.call_args[1]["subconscious"] is True
    assert sync_client.generate.call_args[1]["refractory_tokens"] == 32

    stream_res = list(sync_intr.stream_subconscious("Where?", model="gpt-4o"))
    assert stream_res == [{"type": "token", "text": "Zurich"}]
    assert sync_client.generate_stream.call_args[1]["subconscious"] is True

    # 3. Async HTTP + Embedded chat_subconscious, stream_subconscious, chat_hf_subconscious
    async_runtime = MagicMock()
    async_runtime.calibrate_model_projector.return_value = MagicMock(model_id="m2")
    async_runtime._hf_models = {"m2": object()}
    async_client = AsyncCognitiveMemoryLayer(config=cml_config)
    async_intr = AsyncCMLIntrinsicClient(async_client, runtime=async_runtime)

    await async_intr.calibrate_hf_model(
        "m2",
        embed_fn=_embed_fn,
        anchor_texts=["anchor-1"],
        rank=8,
        calibrate_reverse=True,
    )
    async_runtime.calibrate_reverse_projector.assert_called_once_with(
        "m2",
        _embed_fn,
        sample_texts=["anchor-1"],
        rank=64,
    )

    async_client.generate = AsyncMock(  # type: ignore[method-assign]
        return_value=IntrinsicGenerateResponse(
            text="Async Zurich",
            target_model="gpt-4o",
            provider_used="openai_compatible",
        )
    )

    async def _fake_async_gen_stream(*args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        assert kwargs["subconscious"] is True
        yield {"type": "token", "text": "Async"}

    async_client.generate_stream = _fake_async_gen_stream  # type: ignore[method-assign]
    async_res = await async_intr.chat_subconscious("Where?", target_model="gpt-4o")
    assert async_res.text == "Async Zurich"
    async_events = [
        ev async for ev in async_intr.stream_subconscious("Where?", target_model="gpt-4o")
    ]
    assert async_events == [{"type": "token", "text": "Async"}]

    # 4. Embedded & local HF whitebox subconscious via SubconsciousStreamOrchestrator
    captured: list[dict[str, Any]] = []
    _install_fake_stream_orchestrator(monkeypatch, captured=captured)

    hf_out = await async_intr.chat_hf_subconscious("Where?", model_id="m2", max_injections=2)
    assert hf_out["text"] == "You live in Zurich."
    assert captured[-1]["init"]["http_client"] is async_client
    assert captured[-1]["kwargs"]["provider"] == "hf_whitebox"
    assert captured[-1]["kwargs"]["target_model"] == "m2"

    async with EmbeddedCognitiveMemoryLayer(
        db_path=":memory:",
        embedding_provider="mock",
    ) as embedded:
        emb_intr = AsyncCMLIntrinsicClient(embedded, runtime=async_runtime)
        emb_chat = await emb_intr.chat_subconscious("Where?", model="m2")
        assert isinstance(emb_chat, IntrinsicGenerateResponse)
        assert emb_chat.stream_interrupts == 1
        assert captured[-1]["init"]["orchestrator"] is embedded._orchestrator

        emb_stream = [ev async for ev in emb_intr.stream_subconscious("Where?", model="m2")]
        assert any(ev.get("type") == "subconscious_recall" for ev in emb_stream)

        sync_hf_intr = CMLIntrinsicClient(sync_client, runtime=async_runtime)
        sync_hf_out = sync_hf_intr.chat_hf_subconscious("Where?", model_id="m2")
        assert sync_hf_out["text"] == "You live in Zurich."
        assert captured[-1]["init"]["http_client"] is sync_client
