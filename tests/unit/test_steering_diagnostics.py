"""Unit tests for SteeringDiagnosticVerifier (White-Box HF & Reasoning Counterfactuals)."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from cml_contracts.models import SteeringVerificationResponse
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryPacket, MemoryRecord, Provenance, RetrievedMemory
from src.intrinsic import (
    DynamicLoRARouter,
    IntrinsicController,
    IntrinsicModelRuntime,
    LogitBiasSynthesizer,
    ModelProfileRegistry,
    TieredIntrinsicStore,
    TokenizerRegistry,
)
from src.memory.neocortical.hypergraph import CorticalHypergraphEngine, HyperedgeEngram
from src.subconscious import (
    SteeringDiagnosticVerifier,
    invalidate_tenant_resonance,
)

_TOK_RE = re.compile(r"[A-Za-z0-9]+|.")


class _LosslessTestTokenizer:
    """Deterministic lossless ASCII word+char tokenizer within vocab_size=256."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]
        self._tok_to_id: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}
        for code in range(132):
            ch = chr(code)
            tid = code + 4
            self._tok_to_id[ch] = tid
            self._id_to_tok[tid] = ch
        self._next_word_id = 140

    def _get_id(self, piece: str) -> int:
        if piece in self._tok_to_id:
            return self._tok_to_id[piece]
        if len(piece) > 1 and self._next_word_id < self.vocab_size:
            tid = self._next_word_id
            self._next_word_id += 1
            self._tok_to_id[piece] = tid
            self._id_to_tok[tid] = piece
            return tid
        return self.unk_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        for piece in _TOK_RE.findall(text):
            if piece in self._tok_to_id or (
                len(piece) > 1 and self._next_word_id < self.vocab_size
            ):
                ids.append(self._get_id(piece))
            else:
                for ch in piece:
                    ids.append(self._get_id(ch))
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special = set(self.all_special_ids) if skip_special_tokens else set()
        parts: list[str] = []
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if tid in special:
                continue
            parts.append(self._id_to_tok.get(tid, ""))
        return "".join(parts)


def _tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(7)
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return LlamaForCausalLM(cfg).eval()


def _make_runtime(tmp_path=None) -> IntrinsicModelRuntime:
    reg = ModelProfileRegistry()
    tok_reg = TokenizerRegistry()
    store = TieredIntrinsicStore(cache_dir=tmp_path)
    router = DynamicLoRARouter()
    ctrl = IntrinsicController(
        profile_registry=reg,
        tiered_store=store,
        lora_router=router,
        logit_synthesizer=LogitBiasSynthesizer(tokenizer_registry=tok_reg, profile_registry=reg),
    )
    return IntrinsicModelRuntime(
        controller=ctrl,
        profile_registry=reg,
        tokenizer_registry=tok_reg,
        tiered_store=store,
    )


def _deterministic_embed(text: str, dim: int = 16) -> list[float]:
    arr = np.zeros(dim, dtype=np.float32)
    low = (text or "").lower()
    if any(k in low for k in ("helios", "vault-9", "vault", "yubihsm2", "quorum", "s3")):
        arr[0] = 1.0
        arr[1] = 0.35
    else:
        for idx, ch in enumerate(low.encode("utf-8")):
            arr[(idx + ch) % dim] += 1.0
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    else:
        arr[0] = 1.0
    return arr.tolist()


def _make_record(
    *,
    rec_id: str | None = None,
    text: str,
    memory_type: MemoryType = MemoryType.SEMANTIC_FACT,
    tenant_id: str = "tenant-diag",
) -> MemoryRecord:
    return MemoryRecord(
        id=rec_id or uuid4(),
        tenant_id=tenant_id,
        type=memory_type,
        status=MemoryStatus.ACTIVE,
        text=text,
        embedding=_deterministic_embed(text),
        confidence=0.95,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )


def _build_mock_orchestrator(
    records: list[MemoryRecord],
    *,
    initial_memories: list[RetrievedMemory] | None = None,
    hypergraph: CorticalHypergraphEngine | None = None,
    tenant_id: str = "tenant-diag",
) -> MagicMock:
    store = MagicMock()
    store.scan = AsyncMock(return_value=records)

    embeddings = MagicMock()
    embeddings.embed = AsyncMock(
        side_effect=lambda txt: SimpleNamespace(embedding=_deterministic_embed(txt))
    )
    embeddings.embed_batch = AsyncMock(
        side_effect=lambda texts: [
            SimpleNamespace(embedding=_deterministic_embed(t)) for t in texts
        ]
    )

    fact_store = MagicMock()
    fact_store.get_facts_by_categories = AsyncMock(return_value=[])

    if hypergraph is None:
        hypergraph = CorticalHypergraphEngine()
        hypergraph._indices[tenant_id].hydrated = True

    orch = MagicMock()
    orch.hippocampal = SimpleNamespace(store=store, embeddings=embeddings)
    orch.neocortical = SimpleNamespace(facts=fact_store, hypergraph=hypergraph)
    orch.retriever = SimpleNamespace(associative_adapter=None)
    orch.read = AsyncMock(
        return_value=MemoryPacket(
            query="Project Helios disaster recovery",
            facts=list(initial_memories or []),
        )
    )
    orch.write = AsyncMock(return_value={"status": "ok"})
    return orch


class _AsyncSSEStream(httpx.AsyncByteStream):
    """Stream SSE chunks asynchronously."""

    def __init__(self, events: list[str]) -> None:
        self._events = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for ev in self._events:
            yield ev.encode("utf-8")


@pytest.fixture(autouse=True)
def _clear_resonance_cache():
    invalidate_tenant_resonance()
    yield
    invalidate_tenant_resonance()


@pytest.mark.asyncio
async def test_whitebox_hf_steering_diagnostics_tiny_llama(tmp_path) -> None:
    """White-box HF SteeringDiagnosticVerifier captures layer perturbations, KL, and promoted logits."""
    model = _tiny_llama()
    tok = _LosslessTestTokenizer()
    runtime = _make_runtime(tmp_path)
    runtime.register_hf_model("tiny-llama", model, tok)
    runtime.calibrate_reverse_projector(
        "tiny-llama",
        lambda texts: [_deterministic_embed(t, dim=16) for t in texts],
        sample_texts=[
            "Project Helios Vault-9 YubiHSM2",
            "dual-custody S3 snapshot",
            "weekly office hours",
            "postgres replica",
            "contractor badge",
        ],
        rank=4,
    )

    rec = _make_record(
        text="Vault-9 recovery requires YubiHSM2 dual-custody quorum keys and S3 manifests.",
        memory_type=MemoryType.CONSTRAINT,
    )
    orch = _build_mock_orchestrator(
        [rec],
        initial_memories=[
            RetrievedMemory(record=rec, relevance_score=0.92, retrieval_source="vector")
        ],
    )

    verifier = SteeringDiagnosticVerifier(orch, runtime=runtime)
    res = await verifier.verify(
        tenant_id="tenant-diag",
        prompt="Write a disaster-recovery snapshot runbook for Project Helios.",
        target_model="tiny-llama",
        provider="hf_whitebox",
        expected_anchors=["YubiHSM2", "Vault-9", "S3"],
        max_new_tokens=8,
        zero_prompt_ablation=True,
        top_k_logits=5,
    )

    assert res["verification_mode"] == "whitebox_hooks"
    assert res["provider_used"] == "hf_whitebox"
    assert len(res["layer_deltas"]) == model.config.num_hidden_layers
    assert res["max_layer_l2_shift"] is not None and res["max_layer_l2_shift"] > 0.0
    assert res["kl_divergence"] is not None and res["kl_divergence"] > 0.0
    assert len(res["top_promoted_tokens"]) > 0
    assert len(res["top_suppressed_tokens"]) > 0
    assert res["whitebox_hidden_shifted"] is True
    assert res["thinking_steered"] is True
    assert "White-Box Layer Hidden-State Perturbations" in res["report_markdown"]
    assert "Top Promoted Tokens" in res["report_markdown"]

    validated = SteeringVerificationResponse.model_validate(res)
    assert validated.verification_mode == "whitebox_hooks"


@pytest.mark.asyncio
async def test_reasoning_counterfactual_and_sham_control_diagnostics() -> None:
    """Reasoning <think> counterfactual detects mid-stream recall pivot and sham control rejection."""
    tenant_id = "tenant-diag"
    hop1 = _make_record(
        text="Project Helios stores encrypted disaster-recovery snapshots in Vault-9.",
        memory_type=MemoryType.SEMANTIC_FACT,
        tenant_id=tenant_id,
    )
    hop2 = _make_record(
        text="Vault-9 mandates YubiHSM2 quorum keys for dual-custody decryption.",
        memory_type=MemoryType.CONSTRAINT,
        tenant_id=tenant_id,
    )

    hypergraph = CorticalHypergraphEngine()
    hypergraph._indices[tenant_id].hydrated = True
    hypergraph._indices[tenant_id].upsert_engram(
        HyperedgeEngram(
            engram_key="helios-vault9-yubihsm2",
            tenant_id=tenant_id,
            event_summary="Vault-9 mandates YubiHSM2 quorum keys for Project Helios recovery.",
            entities=["Project Helios", "Vault-9", "YubiHSM2"],
            prospective_cues=["vault", "recovery", "quorum"],
            episode_ids=[str(hop2.id)],
            confidence=0.96,
            synaptic_weight=1.5,
        )
    )

    orch = _build_mock_orchestrator(
        [hop1, hop2],
        initial_memories=[
            RetrievedMemory(record=hop1, relevance_score=0.90, retrieval_source="vector")
        ],
        hypergraph=hypergraph,
        tenant_id=tenant_id,
    )

    captured_prompts: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/completions")
        body = json.loads(request.content.decode("utf-8"))
        prompt_str = str(body.get("prompt") or "")
        captured_prompts.append(prompt_str)

        if "\n[Recalled:" in prompt_str:
            if "YubiHSM2" in prompt_str:
                chunks = [
                    'data: {"choices":[{"text":"Wait, Vault-9 mandates YubiHSM2 quorum keys!</think>","finish_reason":null}]}\n\n',
                    'data: {"choices":[{"text":"Use YubiHSM2.","finish_reason":"stop"}]}\n\n',
                    "data: [DONE]\n\n",
                ]
            else:
                chunks = [
                    'data: {"choices":[{"text":"Ignoring unrelated note.</think>","finish_reason":null}]}\n\n',
                    'data: {"choices":[{"text":"Generic backup.","finish_reason":"stop"}]}\n\n',
                    "data: [DONE]\n\n",
                ]
            return httpx.Response(200, stream=_AsyncSSEStream(chunks))

        # Initial stream before any [Recalled: ...] injection (>16 tokens to pass warmup)
        prefix_tokens = [
            "<think>",
            "Checking ",
            "Vault-9 ",
            "disaster ",
            "recovery ",
            "policies ",
            "and ",
            "state ",
            "snapshot ",
            "requirements ",
            "for ",
            "Project ",
            "Helios ",
            "before ",
            "listing ",
            "steps ",
            "now",
            ". ",
        ]
        chunks = [
            f'data: {{"choices":[{{"text":{json.dumps(tok)},"finish_reason":null}}]}}\n\n'
            for tok in prefix_tokens
        ]
        chunks.extend(
            [
                'data: {"choices":[{"text":"No key details known.</think>","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"Generic backup.","finish_reason":"stop"}]}\n\n',
                "data: [DONE]\n\n",
            ]
        )
        return httpx.Response(200, stream=_AsyncSSEStream(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        verifier = SteeringDiagnosticVerifier(orch, http_client=http_client)
        res = await verifier.verify(
            tenant_id=tenant_id,
            prompt="Write a disaster-recovery snapshot runbook for Project Helios.",
            target_model="qwen4-35b-a3b",
            provider="openai_compatible",
            expected_anchors=["YubiHSM2"],
            max_results=1,
            max_new_tokens=128,
            include_sham_control=True,
            llm_base_url="http://mock-vllm.local/v1",
        )

    assert res["verification_mode"] == "reasoning_counterfactual"
    assert res["thinking_steered"] is True
    assert res["sham_control_ignored"] is True
    assert res["baseline_arm"]["visible_text"] == "Generic backup."
    assert res["baseline_arm"]["matched_anchors_in_thinking"] == []

    steered_arm = res["steered_arm"]
    assert "Checking Vault-9" in steered_arm["pre_injection_thinking"]
    assert "Vault-9 mandates YubiHSM2 quorum keys!" in steered_arm["post_injection_thinking"]
    assert "YubiHSM2" in steered_arm["matched_anchors_in_thinking"]
    assert "YubiHSM2" in steered_arm["matched_anchors_in_answer"]
    assert steered_arm["stream_interrupts"] == 1

    sham_arm = res["sham_arm"]
    assert sham_arm is not None
    assert "Ignoring unrelated note." in sham_arm["post_injection_thinking"]
    assert sham_arm["visible_text"] == "Generic backup."
    assert sham_arm["matched_anchors_in_thinking"] == []
    assert len(captured_prompts) == 4  # Arm 1 + Arm 2 (stream 1 & 2) + Arm 3 (sham)

    validated = SteeringVerificationResponse.model_validate(res)
    assert validated.thinking_steered is True
    assert validated.sham_control_ignored is True
