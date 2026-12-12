"""Unit tests for Wave 2A: SubconsciousStreamOrchestrator, probe_sync, and API endpoints."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import numpy as np
import pytest
import torch
from fastapi import Request
from fastapi.testclient import TestClient
from transformers import LlamaConfig, LlamaForCausalLM

from src.api.app import app
from src.api.auth import _build_api_keys
from src.api.routes import get_orchestrator
from src.core.config import get_settings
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
from src.retrieval.associative_adapter import AssociativeResidualAdapter
from src.subconscious import (
    SubconsciousConfig,
    SubconsciousProbeEngine,
    SubconsciousStreamOrchestrator,
    TenantResonanceIndex,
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
    torch.manual_seed(42)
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
    if any(k in low for k in ("peanut", "allergy", "epipen", "satay", "thai", "dish")):
        arr[0] = 1.0
        arr[1] = 0.25
    elif any(k in low for k in ("denver", "colorado", "bicycle")):
        arr[2] = 1.0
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
    memory_type: MemoryType = MemoryType.EPISODIC_EVENT,
    embedding: list[float] | None = None,
    key: str | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=rec_id or uuid4(),
        tenant_id="tenant-stream",
        type=memory_type,
        status=MemoryStatus.ACTIVE,
        text=text,
        key=key,
        embedding=embedding if embedding is not None else _deterministic_embed(text),
        confidence=0.92,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )


def _build_mock_orchestrator(
    records: list[MemoryRecord],
    *,
    initial_memories: list[RetrievedMemory] | None = None,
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

    hypergraph = CorticalHypergraphEngine()
    hypergraph._indices["tenant-stream"].hydrated = True

    orch = MagicMock()
    orch.hippocampal = SimpleNamespace(store=store, embeddings=embeddings)
    orch.neocortical = SimpleNamespace(facts=fact_store, hypergraph=hypergraph)
    orch.retriever = SimpleNamespace(associative_adapter=None)
    orch.read = AsyncMock(
        return_value=MemoryPacket(
            query="dinner recommendation",
            facts=list(initial_memories or []),
            total_retrieved=len(initial_memories or []),
        )
    )
    orch.write = AsyncMock(return_value={"status": "ok"})
    return orch


class _AsyncSSEStream(httpx.AsyncByteStream):
    """Stream SSE chunks asynchronously with cooperative event-loop yields."""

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


@pytest.fixture
def auth_headers(monkeypatch):
    api_key = os.environ.get("AUTH__API_KEY") or "[REDACTED]"
    admin_key = os.environ.get("AUTH__ADMIN_API_KEY") or api_key
    tenant = "tenant-stream"
    monkeypatch.setenv("AUTH__API_KEY", api_key)
    monkeypatch.setenv("AUTH__ADMIN_API_KEY", admin_key)
    monkeypatch.setenv("AUTH__DEFAULT_TENANT_ID", tenant)
    get_settings.cache_clear()
    _build_api_keys.cache_clear()
    try:
        yield {"X-API-Key": api_key, "X-Tenant-ID": tenant}
    finally:
        get_settings.cache_clear()
        _build_api_keys.cache_clear()


@pytest.fixture
def disable_app_lifespan():
    original = app.router.lifespan_context

    @asynccontextmanager
    async def _noop_lifespan(_app):
        yield

    app.router.lifespan_context = _noop_lifespan
    try:
        yield
    finally:
        app.router.lifespan_context = original


# ---------------------------------------------------------------------------
# 1. SubconsciousProbeEngine.probe_sync zero-IO <10ms test
# ---------------------------------------------------------------------------


def test_probe_sync_zero_io_fast_multipathway() -> None:
    """probe_sync executes vector + associative + pre-hydrated hypergraph + lexical in <10ms."""
    ep_id = str(uuid4())
    r1 = _make_record(
        rec_id=ep_id,
        text="I have a severe peanut allergy and carry an EpiPen.",
        memory_type=MemoryType.CONSTRAINT,
        embedding=_deterministic_embed("peanut allergy"),
    )
    r2 = _make_record(
        text="Melanie moved to Denver last autumn.",
        embedding=_deterministic_embed("denver"),
    )
    index = TenantResonanceIndex.from_records("tenant-sync", [r1, r2])

    # Pre-hydrated hypergraph with NO DB attached; spreading_activation (async) must not be called
    hg = CorticalHypergraphEngine()
    hg._indices["tenant-sync"].hydrated = True
    hg._indices["tenant-sync"].upsert_engram(
        HyperedgeEngram(
            engram_key="engram:allergy",
            tenant_id="tenant-sync",
            event_summary="Peanut allergy dietary safety constraint",
            actors=["User"],
            entities=["Peanut", "EpiPen"],
            episode_ids=[ep_id],
        )
    )
    hg.spreading_activation = AsyncMock(side_effect=AssertionError("async IO forbidden"))  # type: ignore[method-assign]

    # Warm associative adapter bank (no async build needed)
    adapter = AssociativeResidualAdapter()
    cue_mat = np.asarray([_deterministic_embed("peanut allergy")], dtype=np.float32)
    parent_mat = np.asarray([_deterministic_embed("peanut allergy")], dtype=np.float32)
    adapter._bridge_cache[("tenant-stream", "")] = (0.0, cue_mat, parent_mat)
    adapter._bridge_cache[("tenant-sync", "")] = (0.0, cue_mat, parent_mat)

    engine = SubconsciousProbeEngine()
    q_emb = np.asarray(_deterministic_embed("peanut"), dtype=np.float32)

    t0 = time.perf_counter()
    env = engine.probe_sync(
        tenant_id="tenant-sync",
        index=index,
        probe_id=1,
        start_tok_idx=0,
        end_tok_idx=12,
        clause_text="Planning Thai satay dish with Peanut sauce and EpiPen.",
        query_embedding=q_emb,
        associative_adapter=adapter,
        hypergraph=hg,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0

    assert wall_ms < 10.0
    assert env.elapsed_ms < 10.0
    assert env.candidates
    top = env.candidates[0]
    assert top.memory_id == ep_id
    assert "hidden_proj" in top.pathways
    assert "associative_bridge" in top.pathways
    assert "hypergraph_ppr" in top.pathways
    assert "lexical" in top.pathways


# ---------------------------------------------------------------------------
# 2. Tier 2 /v1/completions Pause-Inject-Resume + Write-Back Isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_orchestrator_vllm_pause_inject_resume_and_write_isolation() -> None:
    """Mid-<think> recall aborts stream #1 at boundary, appends cue to prompt #2, strips write-back."""
    allergy_rec = _make_record(
        text="I have a severe peanut allergy and carry an EpiPen.",
        memory_type=MemoryType.CONSTRAINT,
        embedding=_deterministic_embed("peanut allergy"),
    )
    distractor = _make_record(
        text="User enjoys hiking in mountain trails on weekends.",
        embedding=_deterministic_embed("hiking mountain"),
    )
    orch = _build_mock_orchestrator([allergy_rec, distractor])

    captured_requests: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/completions")
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)

        if len(captured_requests) == 1:
            # Stream #1: emits <think> clauses that trigger probe -> fires at ". " boundary!
            # Include a trailing overshoot chunk that must be discarded when stream #1 aborts.
            chunks = [
                'data: {"choices":[{"text":"<think>","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"User asked ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"for a Thai ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"dish recipe ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"with peanut ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"sauce and ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"EpiPen check","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":". ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"OVERSHOOT_IGNORED","finish_reason":null}]}\n\n',
                "data: [DONE]\n\n",
            ]
            return httpx.Response(200, stream=_AsyncSSEStream(chunks))

        # Stream #2: resumes after injected \n[Recalled: ...]\n
        chunks = [
            'data: {"choices":[{"text":"Wait, avoid peanuts completely.</think>","finish_reason":null}]}\n\n',
            'data: {"choices":[{"text":"Try Pad See Ew without peanuts.","finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_AsyncSSEStream(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        stream_orch = SubconsciousStreamOrchestrator(orch, http_client=http_client)
        cfg = SubconsciousConfig(
            injection_style="explicit_cue",
            probe_stride_tokens=3,
            initial_warmup_tokens=6,
            firing_threshold=0.25,
            refractory_tokens=20,
            strip_recall_tags=True,
        )
        events = [
            ev
            async for ev in stream_orch.stream_generate(
                tenant_id="tenant-stream",
                prompt="Suggest a Thai dinner recipe.",
                target_model="qwen4-35b-a3b",
                provider="vllm",
                store_turn=True,
                max_new_tokens=64,
                subconscious_config=cfg,
                llm_base_url="http://mock-vllm.local/v1",
            )
        ]

    # Verify two /completions requests with ChatML template + prefix-cached cue injection
    assert len(captured_requests) == 2
    assert "<|im_start|>system\n" in captured_requests[0]["prompt"]
    assert "<|im_start|>assistant\n" in captured_requests[0]["prompt"]
    p2 = captured_requests[1]["prompt"]
    assert "\n[Recalled: User has a severe peanut allergy and carry an EpiPen.]\n" in p2 or (
        "\n[Recalled:" in p2 and "peanut allergy" in p2
    )
    assert "OVERSHOOT_IGNORED" not in p2

    recall_events = [e for e in events if e["event"] == "subconscious_recall"]
    thinking_events = [e for e in events if e["event"] == "thinking"]
    token_events = [e for e in events if e["event"] == "token"]
    summary = [e for e in events if e["event"] == "summary"][-1]

    assert len(recall_events) == 1
    assert len(thinking_events) >= 1
    assert len(token_events) >= 1
    assert summary["stream_interrupts"] == 1
    assert summary["provider_used"] == "vllm"
    assert "OVERSHOOT_IGNORED" not in summary["text"]
    assert "[Recalled:" not in summary["text"]
    assert "[Recalled:" not in summary["thinking_text"]
    assert "[Recalled:" in summary["internal_context_text"]
    assert "Try Pad See Ew without peanuts." in summary["text"]
    assert "User asked for a Thai" in summary["thinking_text"]
    assert "Wait, avoid peanuts completely." in summary["thinking_text"]

    # Write-back isolation invariant: orchestrator.write NEVER receives [Recalled: ...]
    orch.write.assert_awaited_once()
    written_content = orch.write.await_args.kwargs["content"]
    assert "[Recalled:" not in written_content
    assert "Try Pad See Ew without peanuts." in written_content


@pytest.mark.asyncio
async def test_stream_orchestrator_unclosed_think_truncation_fallback() -> None:
    """If max_new_tokens cuts off inside <think>, final text falls back to sanitized content."""
    orch = _build_mock_orchestrator([])

    def _handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            'data: {"choices":[{"text":"<think>Analyzing constraints carefully.","finish_reason":"length"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_AsyncSSEStream(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        stream_orch = SubconsciousStreamOrchestrator(orch, http_client=http_client)
        res = await stream_orch.generate(
            tenant_id="tenant-stream",
            prompt="Analyze.",
            target_model="qwen4-35b-a3b",
            provider="openai_compatible",
            max_new_tokens=10,
            subconscious_config=SubconsciousConfig(max_injections_per_turn=0),
            llm_base_url="http://mock-vllm.local/v1",
        )

    assert res["thinking_text"] == "Analyzing constraints carefully."
    assert res["text"] == "Analyzing constraints carefully."


# ---------------------------------------------------------------------------
# 3. Tier 3 Cloud / 404 /completions Fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_orchestrator_404_completions_falls_back_to_side_channel_chat() -> None:
    """404 on /completions falls back to /chat/completions and emits side_channel_only recalls."""
    allergy_rec = _make_record(
        text="I have a severe peanut allergy and carry an EpiPen.",
        memory_type=MemoryType.CONSTRAINT,
        embedding=_deterministic_embed("peanut allergy"),
    )
    distractor = _make_record(
        text="User enjoys hiking in mountain trails on weekends.",
        embedding=_deterministic_embed("hiking mountain"),
    )
    orch = _build_mock_orchestrator([allergy_rec, distractor])
    paths_hit: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        paths_hit.append(request.url.path)
        if request.url.path.endswith("/v1/completions"):
            return httpx.Response(404, json={"error": "Not found"})
        chunks = [
            'data: {"choices":[{"delta":{"content":"Let me plan "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"a Thai dish "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"with peanut sauce "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"and EpiPen. "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"Actually, skip peanuts!"},"finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_AsyncSSEStream(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        stream_orch = SubconsciousStreamOrchestrator(orch, http_client=http_client)
        cfg = SubconsciousConfig(
            injection_style="explicit_cue",
            probe_stride_tokens=2,
            initial_warmup_tokens=3,
            firing_threshold=0.25,
            refractory_tokens=20,
        )
        events = [
            ev
            async for ev in stream_orch.stream_generate(
                tenant_id="tenant-stream",
                prompt="Plan dinner.",
                target_model="llama-3-8b",
                provider="auto",
                max_new_tokens=64,
                subconscious_config=cfg,
                llm_base_url="http://mock-cloud.local/v1",
            )
        ]

    assert paths_hit == ["/v1/completions", "/v1/chat/completions"]
    recall_events = [e for e in events if e["event"] == "subconscious_recall"]
    summary = [e for e in events if e["event"] == "summary"][-1]

    assert len(recall_events) == 1
    assert recall_events[0]["injection_style"] == "side_channel_only"
    assert summary["stream_interrupts"] == 0
    assert "Actually, skip peanuts!" in summary["text"]
    assert "[Recalled:" not in summary["text"]


# ---------------------------------------------------------------------------
# 4. White-Box HF Path + FastAPI Endpoints (calibrate, generate, generate/stream)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_orchestrator_whitebox_hf_tiny_llama(tmp_path) -> None:
    """White-box HF path streams incremental tokens and summary on CPU LlamaForCausalLM."""
    model = _tiny_llama()
    tok = _LosslessTestTokenizer()
    runtime = _make_runtime(tmp_path)
    runtime.register_hf_model("tiny-llama", model, tok)
    runtime.calibrate_reverse_projector(
        "tiny-llama",
        lambda texts: [_deterministic_embed(t, dim=16) for t in texts],
        sample_texts=["peanut allergy", "denver colorado", "hiking", "tea", "python"],
        rank=4,
    )

    allergy_rec = _make_record(
        text="I have a severe peanut allergy.",
        embedding=_deterministic_embed("peanut allergy"),
    )
    orch = _build_mock_orchestrator([allergy_rec])

    stream_orch = SubconsciousStreamOrchestrator(orch, runtime=runtime)
    events = [
        ev
        async for ev in stream_orch.stream_generate(
            tenant_id="tenant-stream",
            prompt="What should I eat?",
            target_model="tiny-llama",
            provider="hf_whitebox",
            max_new_tokens=6,
            temperature=0.0,
            subconscious_config=SubconsciousConfig(
                probe_stride_tokens=2,
                initial_warmup_tokens=2,
                firing_threshold=0.25,
            ),
        )
    ]

    token_events = [e for e in events if e["event"] == "token"]
    summary = [e for e in events if e["event"] == "summary"][-1]
    assert len(token_events) == 6
    assert summary["provider_used"] == "hf_whitebox"
    assert isinstance(summary["text"], str)


def test_api_calibrate_reverse_projector_and_generate_endpoints(
    auth_headers, disable_app_lifespan, tmp_path
) -> None:
    """Verify /memory/intrinsic/calibrate, /memory/generate, and /memory/generate/stream."""
    model = _tiny_llama()
    tok = _LosslessTestTokenizer()
    runtime = _make_runtime(tmp_path)
    runtime.register_hf_model("tiny-llama", model, tok)

    tenant_records = [
        _make_record(text=f"Tenant memory fact number {i} about Denver and hiking.")
        for i in range(4)
    ]
    orch = _build_mock_orchestrator(tenant_records)

    def _override_orch(_request: Request):
        return orch

    app.dependency_overrides[get_orchestrator] = _override_orch
    try:
        with (
            patch("src.intrinsic.get_intrinsic_runtime", return_value=runtime),
            patch("src.intrinsic.get_tiered_intrinsic_store", return_value=runtime.tiered_store),
            TestClient(app, headers=auth_headers) as client,
        ):
            # 1a. Calibrate via explicit pairs with reverse projector
            pair_resp = client.post(
                "/api/v1/memory/intrinsic/calibrate",
                json={
                    "model_id": "explicit-pairs-model",
                    "embeddings": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    "hidden_by_layer": {
                        "0": [[0.5, 0.1, 0.2, 0.0], [0.1, 0.6, 0.0, 0.2], [0.0, 0.2, 0.7, 0.1]]
                    },
                    "rank": 4,
                    "calibrate_reverse_projector": True,
                },
            )
            assert pair_resp.status_code == 200
            pair_data = pair_resp.json()
            assert pair_data["reverse_projector_calibrated"] is True
            assert pair_data["calibration_samples_used"] == 3
            assert runtime.tiered_store.get_reverse_projector("explicit-pairs-model") is not None

            # 1b. Calibrate live HF model sampling tenant memories + anchor fallback
            live_resp = client.post(
                "/api/v1/memory/intrinsic/calibrate",
                json={
                    "model_id": "tiny-llama",
                    "rank": 4,
                    "calibrate_reverse_projector": True,
                    "sample_tenant_memories": True,
                    "max_calibration_samples": 24,
                },
            )
            assert live_resp.status_code == 200
            live_data = live_resp.json()
            assert live_data["success"] is True
            assert live_data["reverse_projector_calibrated"] is True
            assert live_data["calibration_samples_used"] == 24
            assert runtime.tiered_store.get_reverse_projector("tiny-llama") is not None

            # 2. POST /api/v1/memory/generate with subconscious=True
            fake_summary = {
                "text": "Avoid peanuts and try tofu.",
                "thinking_text": "Checking dietary constraint.",
                "internal_context_text": "<think>Checking.\n[Recalled: User has a peanut allergy.]\n</think>Avoid peanuts and try tofu.",
                "target_model": "qwen4-35b-a3b",
                "provider_used": "openai_compatible",
                "memories_retrieved": 1,
                "selected_depths": ["synaptic_kv"],
                "applied_mechanisms": ["synaptic_kv"],
                "intrinsic_injection": {"selected_depths": ["synaptic_kv"]},
                "subconscious_recalls": [
                    {
                        "memory_id": "mem-1",
                        "formatted_cue": "[Recalled: User has a peanut allergy.]",
                        "raw_text": "I have a peanut allergy.",
                        "memory_type": "constraint",
                        "trigger_token_idx": 8,
                        "delivered_token_idx": 12,
                        "accumulated_energy": 0.72,
                        "converging_pathways": ["dense", "lexical"],
                        "injection_style": "explicit_cue",
                        "probe_latency_ms": 1.8,
                    }
                ],
                "stream_interrupts": 1,
                "elapsed_ms": 12.5,
            }

            async def _fake_stream_gen(**_kwargs):
                yield {"event": "thinking", "text": "Checking.", "in_thinking": True, "step": 1}
                yield {"event": "subconscious_recall", **fake_summary["subconscious_recalls"][0]}
                yield {"event": "token", "text": "Avoid peanuts.", "in_thinking": False, "step": 2}
                yield {"event": "summary", **fake_summary}

            with patch.object(
                SubconsciousStreamOrchestrator,
                "stream_generate",
                side_effect=_fake_stream_gen,
            ):
                gen_resp = client.post(
                    "/api/v1/memory/generate",
                    json={
                        "prompt": "Dinner idea?",
                        "target_model": "qwen4-35b-a3b",
                        "subconscious": True,
                        "subconscious_mode": "explicit_cue",
                        "listener_mode": "hybrid",
                        "refractory_tokens": 40,
                        "firing_threshold": 0.3,
                        "max_injections": 2,
                    },
                )
                assert gen_resp.status_code == 200
                gen_data = gen_resp.json()
                assert gen_data["text"] == "Avoid peanuts and try tofu."
                assert gen_data["stream_interrupts"] == 1
                assert "[Recalled:" in gen_data["internal_context_text"]
                assert len(gen_data["subconscious_recalls"]) == 1
                assert gen_data["subconscious_recalls"][0]["memory_id"] == "mem-1"

                # 3. POST /api/v1/memory/generate/stream SSE
                with client.stream(
                    "POST",
                    "/api/v1/memory/generate/stream",
                    json={
                        "prompt": "Dinner idea?",
                        "target_model": "qwen4-35b-a3b",
                        "subconscious": True,
                    },
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    assert "text/event-stream" in sse_resp.headers["content-type"]
                    raw_sse = "".join(sse_resp.iter_text())

                parsed_events: list[tuple[str, dict]] = []
                for block in raw_sse.strip().split("\n\n"):
                    ev_type = ""
                    ev_data = ""
                    for line in block.splitlines():
                        if line.startswith("event:"):
                            ev_type = line[6:].strip()
                        elif line.startswith("data:"):
                            ev_data = line[5:].strip()
                    if ev_type and ev_data:
                        parsed_events.append((ev_type, json.loads(ev_data)))

                event_names = [name for name, _ in parsed_events]
                assert event_names == [
                    "thinking",
                    "subconscious_recall",
                    "token",
                    "summary",
                    "done",
                ]
                assert parsed_events[-1][1]["stream_interrupts"] == 1
                assert parsed_events[-1][1]["subconscious_recalls"] == 1
    finally:
        app.dependency_overrides.pop(get_orchestrator, None)


# ---------------------------------------------------------------------------
# 5. Zero-Lag Sync Probe + Instruct Chat Template + Precomputed Calibration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_lag_sync_boundary_probe_with_slow_async_embedder() -> None:
    """Even with a 200ms async embedder, sync lexical+hypergraph probe fires at sentence end."""
    vault_id = str(uuid4())
    vault_rec = _make_record(
        rec_id=vault_id,
        text="Vault-9 uses Sentinel-Auth-v3 rotating keys.",
        memory_type=MemoryType.SEMANTIC_FACT,
        embedding=_deterministic_embed("vault-9 sentinel-auth-v3"),
        key="fact:vault9",
    )
    distractor = _make_record(
        text="User prefers dark mode editors.",
        embedding=_deterministic_embed("dark mode"),
    )
    orch = _build_mock_orchestrator([vault_rec, distractor])
    orch.neocortical.hypergraph._indices["tenant-stream"].upsert_engram(
        HyperedgeEngram(
            engram_key="engram:vault9",
            tenant_id="tenant-stream",
            event_summary="Vault-9 Sentinel-Auth-v3 authentication protocol",
            actors=["System"],
            entities=["Vault-9", "Sentinel-Auth-v3"],
            episode_ids=[vault_id],
        )
    )

    async def _slow_embed(txt: str):
        await asyncio.sleep(0.2)
        return SimpleNamespace(embedding=_deterministic_embed(txt))

    orch.hippocampal.embeddings.embed = AsyncMock(side_effect=_slow_embed)

    captured_requests: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        if len(captured_requests) == 1:
            # 7 fast tokens ending in a sentence boundary ". " mentioning Vault-9
            chunks = [
                'data: {"choices":[{"text":"<think>","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"Checking ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"the ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"service ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"requirements ","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":"for Vault-9","finish_reason":null}]}\n\n',
                'data: {"choices":[{"text":". ","finish_reason":null}]}\n\n',
                "data: [DONE]\n\n",
            ]
            return httpx.Response(200, stream=_AsyncSSEStream(chunks))
        chunks = [
            'data: {"choices":[{"text":"</think>Vault-9 requires Sentinel-Auth-v3.","finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_AsyncSSEStream(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        stream_orch = SubconsciousStreamOrchestrator(orch, http_client=http_client)
        cfg = SubconsciousConfig(
            injection_style="explicit_cue",
            probe_stride_tokens=12,
            initial_warmup_tokens=6,
            firing_threshold=0.25,
            refractory_tokens=20,
        )
        events = [
            ev
            async for ev in stream_orch.stream_generate(
                tenant_id="tenant-stream",
                prompt="How do I authenticate to Vault-9?",
                target_model="qwen4-35b-a3b",
                provider="vllm",
                max_new_tokens=64,
                subconscious_config=cfg,
                llm_base_url="http://mock-vllm.local/v1",
            )
        ]

    recall_events = [e for e in events if e["event"] == "subconscious_recall"]
    summary = [e for e in events if e["event"] == "summary"][-1]
    assert len(captured_requests) == 2
    assert len(recall_events) == 1
    assert recall_events[0]["memory_id"] == vault_id
    assert summary["stream_interrupts"] == 1
    assert (
        "[Recalled: Vault-9 uses Sentinel-Auth-v3 rotating keys.]" in captured_requests[1]["prompt"]
    )


@pytest.mark.asyncio
async def test_hf_instruct_chat_template_formatting(tmp_path) -> None:
    """HF white-box branch applies tokenizer.apply_chat_template for instruct tokenizers."""

    class _InstructTokenizer(_LosslessTestTokenizer):
        chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"

        def __init__(self) -> None:
            super().__init__(vocab_size=512)
            self.seen_messages: list[list[dict[str, str]]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            self.seen_messages.append(messages)
            rendered = "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            )
            return rendered + "<|im_start|>assistant\n"

    model = _tiny_llama()
    model.config.vocab_size = 512
    # Resize token embeddings for expanded test vocab
    model.resize_token_embeddings(512)
    tok = _InstructTokenizer()
    runtime = _make_runtime(tmp_path)
    runtime.register_hf_model("qwen-instruct-tiny", model, tok)

    orch = _build_mock_orchestrator([])
    captured_prompts: list[str] = []
    orig_stream = runtime.stream_hf_subconscious

    def _spy_stream(model_id, prompt, packet=None, **kwargs):
        captured_prompts.append(prompt)
        return orig_stream(model_id, prompt, packet, **kwargs)

    runtime.stream_hf_subconscious = _spy_stream  # type: ignore[method-assign]

    stream_orch = SubconsciousStreamOrchestrator(orch, runtime=runtime)
    await stream_orch.generate(
        tenant_id="tenant-stream",
        prompt="Question: What is 2+2?",
        target_model="qwen-instruct-tiny",
        provider="hf_whitebox",
        max_new_tokens=4,
        temperature=0.0,
        subconscious_config=SubconsciousConfig(max_injections_per_turn=0),
    )

    assert len(tok.seen_messages) == 1
    assert tok.seen_messages[0][0]["role"] == "system"
    assert tok.seen_messages[0][1] == {"role": "user", "content": "Question: What is 2+2?"}
    assert captured_prompts[0].startswith("<|im_start|>system\n")
    assert captured_prompts[0].endswith("<|im_start|>assistant\n")


def test_api_calibrate_uses_calibrate_both_projectors_with_precomputed_embeddings(
    auth_headers, disable_app_lifespan, tmp_path
) -> None:
    """calibrate endpoint uses runtime.calibrate_both_projectors with precomputed tenant embeddings."""
    model = _tiny_llama()
    tok = _LosslessTestTokenizer()
    runtime = _make_runtime(tmp_path)
    runtime.register_hf_model("tiny-llama", model, tok)

    # 16+ tenant records with precomputed embeddings so zero anchor fallback/embedder calls are needed
    tenant_records = [
        _make_record(
            text=f"Tenant precomputed fact {i} about Denver.",
            embedding=_deterministic_embed(f"fact {i}"),
        )
        for i in range(18)
    ]
    orch = _build_mock_orchestrator(tenant_records)

    called_both: list[dict] = []

    def _fake_calibrate_both(
        model_id: str,
        embed_fn,
        *,
        sample_texts=None,
        precomputed_embeddings=None,
        rank: int = 32,
        reverse_rank: int = 128,
        reg: float = 1.0,
    ):
        called_both.append(
            {
                "model_id": model_id,
                "sample_texts": list(sample_texts or []),
                "precomputed_embeddings": list(precomputed_embeddings or []),
                "rank": rank,
                "reverse_rank": reverse_rank,
                "reg": reg,
            }
        )
        fwd = SimpleNamespace(embed_dim=16, hidden_dim=64, layers=[0, 1], save=lambda _p: None)
        rev = SimpleNamespace(embed_dim=16, hidden_dim=64, layers=[0, 1], save=lambda _p: None)
        return fwd, rev

    runtime.calibrate_both_projectors = _fake_calibrate_both  # type: ignore[attr-defined]

    def _override_orch(_request: Request):
        return orch

    app.dependency_overrides[get_orchestrator] = _override_orch
    try:
        with (
            patch("src.intrinsic.get_intrinsic_runtime", return_value=runtime),
            patch("src.intrinsic.get_tiered_intrinsic_store", return_value=runtime.tiered_store),
            TestClient(app, headers=auth_headers) as client,
        ):
            resp = client.post(
                "/api/v1/memory/intrinsic/calibrate",
                json={
                    "model_id": "tiny-llama",
                    "rank": 8,
                    "calibrate_reverse_projector": True,
                    "sample_tenant_memories": True,
                    "max_calibration_samples": 18,
                },
            )
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["success"] is True
            assert data["reverse_projector_calibrated"] is True
            assert data["calibration_samples_used"] == 18
            assert len(called_both) == 1
            assert len(called_both[0]["precomputed_embeddings"]) == 18
            assert all(e is not None for e in called_both[0]["precomputed_embeddings"])
            assert called_both[0]["reverse_rank"] == 64
            orch.hippocampal.embeddings.embed_batch.assert_not_awaited()
    finally:
        app.dependency_overrides.pop(get_orchestrator, None)


@pytest.mark.asyncio
async def test_prompt_anchors_extracted_and_forwarded_with_fallback() -> None:
    """Initial prompt anchors are extracted and passed safely to probe/probe_sync."""
    from src.subconscious.schemas import ProbeEnvelope
    from src.subconscious.stream_orchestrator import _extract_prompt_anchors

    anchors = _extract_prompt_anchors("Check Project Helios access for Vault-9 and Alice.")
    assert {"project", "helios", "vault-9", "alice"}.issubset(anchors)

    seen_sync_anchors: list[set[str] | None] = []
    seen_async_anchors: list[set[str] | None] = []

    class _AnchorAwareProbeEngine:
        def probe_sync(self, **kwargs):
            seen_sync_anchors.append(kwargs.get("prompt_anchors"))
            return ProbeEnvelope(
                probe_id=kwargs["probe_id"],
                start_tok_idx=kwargs["start_tok_idx"],
                end_tok_idx=kwargs["end_tok_idx"],
                clause_text=kwargs["clause_text"],
                candidates=[],
            )

        async def probe(self, **kwargs):
            seen_async_anchors.append(kwargs.get("prompt_anchors"))
            return ProbeEnvelope(
                probe_id=kwargs["probe_id"],
                start_tok_idx=kwargs["start_tok_idx"],
                end_tok_idx=kwargs["end_tok_idx"],
                clause_text=kwargs["clause_text"],
                candidates=[],
            )

    class _LegacyProbeEngine:
        def probe_sync(
            self,
            *,
            tenant_id,
            index,
            probe_id,
            start_tok_idx,
            end_tok_idx,
            clause_text="",
            query_embedding=None,
            associative_adapter=None,
            hypergraph=None,
            namespace=None,
        ):
            return ProbeEnvelope(
                probe_id=probe_id,
                start_tok_idx=start_tok_idx,
                end_tok_idx=end_tok_idx,
                clause_text=clause_text,
                candidates=[],
            )

        async def probe(
            self,
            *,
            tenant_id,
            index,
            probe_id,
            start_tok_idx,
            end_tok_idx,
            clause_text="",
            embedding_client=None,
            associative_adapter=None,
            hypergraph=None,
            namespace=None,
        ):
            return ProbeEnvelope(
                probe_id=probe_id,
                start_tok_idx=start_tok_idx,
                end_tok_idx=end_tok_idx,
                clause_text=clause_text,
                candidates=[],
            )

    orch = _build_mock_orchestrator([])

    def _handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            'data: {"choices":[{"text":"Checking ","finish_reason":null}]}\n\n',
            'data: {"choices":[{"text":"Project ","finish_reason":null}]}\n\n',
            'data: {"choices":[{"text":"Helios ","finish_reason":null}]}\n\n',
            'data: {"choices":[{"text":"notes. ","finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_AsyncSSEStream(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        aware_orch = SubconsciousStreamOrchestrator(
            orch,
            probe_engine=_AnchorAwareProbeEngine(),
            http_client=http_client,  # type: ignore[arg-type]
        )
        await aware_orch.generate(
            tenant_id="tenant-stream",
            prompt="Check Project Helios access for Vault-9.",
            target_model="qwen4-35b-a3b",
            provider="vllm",
            subconscious_config=SubconsciousConfig(probe_stride_tokens=2),
            llm_base_url="http://mock-vllm.local/v1",
        )

        legacy_orch = SubconsciousStreamOrchestrator(
            orch,
            probe_engine=_LegacyProbeEngine(),
            http_client=http_client,  # type: ignore[arg-type]
        )
        res = await legacy_orch.generate(
            tenant_id="tenant-stream",
            prompt="Check Project Helios access for Vault-9.",
            target_model="qwen4-35b-a3b",
            provider="vllm",
            subconscious_config=SubconsciousConfig(probe_stride_tokens=2),
            llm_base_url="http://mock-vllm.local/v1",
        )

    expected_anchors = {"check", "project", "helios", "vault-9"}
    assert seen_sync_anchors
    assert seen_async_anchors
    assert all(a == expected_anchors for a in seen_sync_anchors)
    assert all(a == expected_anchors for a in seen_async_anchors)
    assert "Checking Project Helios notes." in res["text"]
