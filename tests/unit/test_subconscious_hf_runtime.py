"""CPU-only unit tests for Wave 1B HF hidden-state resonance & stepwise DynamicCache loop."""

from __future__ import annotations

import re
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from src.core.enums import MemorySource, MemoryType
from src.core.schemas import EntityMention, MemoryPacket, MemoryRecord, Provenance, RetrievedMemory
from src.intrinsic import (
    ActivationSteeringEngine,
    ActiveSteeringState,
    CrossSpaceProjector,
    DynamicLoRARouter,
    HiddenStatePooler,
    HiddenToEmbeddingProjector,
    IntrinsicController,
    IntrinsicDepth,
    IntrinsicModelRuntime,
    LogitBiasSynthesizer,
    ModelProfileRegistry,
    TieredIntrinsicStore,
    TokenizerRegistry,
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


def _tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(42)
    cfg = GPT2Config(
        n_embd=64,
        n_layer=4,
        n_head=4,
        vocab_size=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return GPT2LMHeadModel(cfg).eval()


def _make_runtime(tmp_path: Path | None = None) -> IntrinsicModelRuntime:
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


def _make_packet(
    query: str, text: str = "Melanie lives in Denver.", embed_dim: int = 16
) -> MemoryPacket:
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-wave1b",
        context_tags=[],
        type=MemoryType.SEMANTIC_FACT,
        text=text,
        key="fact:city",
        confidence=0.92,
        importance=0.85,
        embedding=[float(i + 1) / embed_dim for i in range(embed_dim)],
        entities=[EntityMention(text="Denver", normalized="denver", entity_type="LOCATION")],
        metadata={},
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    mem = RetrievedMemory(record=rec, relevance_score=0.9, retrieval_source="vector")
    return MemoryPacket(query=query, facts=[mem], total_retrieved=1)


def _deterministic_embed_fn(embed_dim: int = 16):
    def _embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            arr = np.zeros(embed_dim, dtype=np.float32)
            for idx, ch in enumerate(t.encode("utf-8")):
                arr[(idx + ch) % embed_dim] += 1.0
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8:
                arr = arr / norm
            vecs.append(arr.tolist())
        return vecs

    return _embed


class TestHiddenStatePooler:
    def test_punctuation_masking_recency_and_clause_reset(self) -> None:
        pooler = HiddenStatePooler(
            window_size=12,
            recency_decay=0.5,
            ema_alpha=0.1,
            clause_weight=0.75,
        )
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        v_punct = np.array([0.0, 0.0, 99.0, 0.0], dtype=np.float32)

        pooler.update({2: v1}, is_content_token=True)
        snap_after_v1 = pooler.pooled()[2].copy()
        assert np.allclose(snap_after_v1, v1, atol=1e-5)

        # Punctuation token must be masked once layer has >= 1 vector
        pooler.update({2: v_punct}, is_content_token=False, is_clause_boundary=False)
        assert np.allclose(pooler.pooled()[2], snap_after_v1, atol=1e-5)

        # Second content token demonstrates recency weighting (v2 gets weight 1.0 vs v1 0.5)
        pooler.update({2: v2}, is_content_token=True)
        pooled_2 = pooler.pooled()[2]
        # clause_mean = (0.5 * v1 + 1.0 * v2) / 1.5 = [1/3, 2/3, 0, 0]
        # ema = 0.9 * v1 + 0.1 * v2 = [0.9, 0.1, 0, 0]
        expected_2 = 0.75 * np.array([1 / 3, 2 / 3, 0.0, 0.0]) + 0.25 * np.array(
            [0.9, 0.1, 0.0, 0.0]
        )
        assert np.allclose(pooled_2, expected_2, atol=1e-5)

        # Add more tokens, then trigger clause boundary (punct-only "." still truncates window to 2)
        v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        v4 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        pooler.update({2: v3}, is_content_token=True)
        pooler.update({2: v4}, is_content_token=True)
        assert len(pooler._windows[2]) == 4

        pooler.update({2: v_punct}, is_content_token=False, is_clause_boundary=True)
        assert len(pooler._windows[2]) == 2
        # Punctuation vector was NOT added; remaining window is [v3, v4]
        assert np.allclose(pooler._windows[2][0], v3)
        assert np.allclose(pooler._windows[2][1], v4)
        # EMA preserves earlier topic continuity (component 0 > 0 from v1)
        assert pooler.pooled()[2][0] > 0.1


class TestHiddenToEmbeddingProjector:
    def test_fit_pairs_all_but_the_top_unit_norm_and_store_persistence(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(123)
        n_samples, d_h, d_e = 24, 32, 16
        # Inject strong common rank-1 anisotropy component into hidden states
        aniso_dir = np.ones((1, d_h), dtype=np.float32) / np.sqrt(d_h)
        h_signal = rng.standard_normal((n_samples, d_h)).astype(np.float32)
        h_mat = h_signal + 25.0 * (
            rng.standard_normal((n_samples, 1)).astype(np.float32) @ aniso_dir
        )
        true_w = rng.standard_normal((d_h, d_e)).astype(np.float32)
        e_mat = h_signal @ true_w
        e_mat /= np.linalg.norm(e_mat, axis=-1, keepdims=True)

        proj = HiddenToEmbeddingProjector.fit_pairs(
            "tiny-model",
            {1: h_mat, 2: h_mat * 0.5},
            e_mat,
            rank=16,
            reg=0.5,
            remove_top_pcs=2,
        )
        mu_h, top_pcs, proj_a, proj_b = proj.layers[1]
        assert mu_h.shape == (d_h,)
        assert top_pcs.shape == (2, d_h)
        assert proj_a.shape[0] == d_h
        assert proj_b.shape[1] == d_e

        # Projecting dict[int, vec] and single vector with layer_idx both yield unit-norm float32
        out_dict = proj.project({1: h_mat[0], 2: h_mat[0] * 0.5})
        out_single = proj.project(h_mat[0], layer_idx=99)  # falls back to nearest layer 2
        assert out_dict.dtype == np.float32
        assert out_dict.shape == (d_e,)
        assert float(np.linalg.norm(out_dict)) == pytest.approx(1.0, abs=1e-5)
        assert float(np.linalg.norm(out_single)) == pytest.approx(1.0, abs=1e-5)

        # TieredIntrinsicStore persistence round-trip (.npz, allow_pickle=False)
        store = TieredIntrinsicStore(cache_dir=tmp_path)
        store.register_reverse_projector("org/tiny-model", proj, persist=True)
        assert "org/tiny-model" in store.stats()["registered_reverse_projector_models"]

        reloaded_store = TieredIntrinsicStore(cache_dir=tmp_path)
        loaded = reloaded_store.get_reverse_projector("org/tiny-model")
        assert loaded is not None
        assert np.allclose(loaded.project({1: h_mat[3]}), proj.project({1: h_mat[3]}), atol=1e-5)

    @pytest.mark.parametrize(
        "model_factory,model_id", [(_tiny_llama, "tiny-llama"), (_tiny_gpt2, "tiny-gpt2")]
    )
    def test_fit_from_model_and_runtime_calibrate(
        self, model_factory, model_id: str, tmp_path: Path
    ) -> None:
        model = model_factory()
        tok = _LosslessTestTokenizer()
        runtime = _make_runtime(tmp_path)
        runtime.register_hf_model(model_id, model, tok)

        samples = [
            "Melanie lives in Denver and works in robotics.",
            "Always answer concisely without tables.",
            "The user enjoys roasted hojicha tea.",
            "Meeting is scheduled in Zurich.",
            "Prefer Python 3.12 with asyncio.",
            "Adopted a greyhound named Pepper.",
        ]
        rev_proj = runtime.calibrate_reverse_projector(
            model_id,
            _deterministic_embed_fn(16),
            sample_texts=samples,
            layer_indices=[1, 2],
            rank=8,
        )
        assert set(rev_proj.layers.keys()) == {1, 2}
        assert runtime.tiered_store.get_reverse_projector(model_id) is rev_proj
        pred = rev_proj.project(
            {1: np.ones(64, dtype=np.float32), 2: np.ones(64, dtype=np.float32)}
        )
        assert pred.shape == (16,)
        assert float(np.linalg.norm(pred)) == pytest.approx(1.0, abs=1e-5)

    def test_calibrate_both_projectors_with_precomputed_embeddings_and_layer_scoping(
        self, tmp_path: Path
    ) -> None:
        model = _tiny_llama()
        tok = _LosslessTestTokenizer()
        runtime = _make_runtime(tmp_path)
        runtime.register_hf_model("tiny-llama", model, tok)

        samples = [
            "Melanie lives in Denver and works in robotics.",
            "Always answer concisely without tables.",
            "The user enjoys roasted hojicha tea.",
            "Meeting is scheduled in Zurich.",
            "Prefer Python 3.12 with asyncio.",
            "Adopted a greyhound named Pepper.",
            "Commutes by bicycle on coastal trails.",
            "Primary database uses PostgreSQL 16.",
            "Favorite composer is Claude Debussy.",
            "Budget ceiling is 450 USD per month.",
        ]
        precomputed = _deterministic_embed_fn(16)(samples)

        def _fail_embed_fn(_texts: list[str]) -> list[list[float]]:
            raise AssertionError("embed_fn must not be called when precomputed_embeddings is full")

        # 1. Single-pass joint calibration with embed_fn=None on 4-layer model (calibrates all 4 layers)
        fwd_proj, rev_proj = runtime.calibrate_both_projectors(
            "tiny-llama",
            embed_fn=None,
            sample_texts=samples,
            precomputed_embeddings=precomputed,
            forward_rank=8,
            reverse_rank=8,
        )
        assert isinstance(fwd_proj, CrossSpaceProjector)
        assert isinstance(rev_proj, HiddenToEmbeddingProjector)
        assert set(fwd_proj.layers.keys()) == {0, 1, 2, 3}
        assert set(rev_proj.layers.keys()) == {0, 1, 2, 3}
        assert runtime.tiered_store.get_projector("tiny-llama") is fwd_proj
        assert runtime.tiered_store.get_reverse_projector("tiny-llama") is rev_proj

        fwd_vec, fwd_rms = fwd_proj.project(precomputed[0], layer_idx=2)
        assert fwd_vec.shape == (64,)
        assert float(np.linalg.norm(fwd_vec)) == pytest.approx(1.0, abs=1e-5)
        assert fwd_rms > 0.0

        rev_vec = rev_proj.project(
            {1: np.ones(64, dtype=np.float32), 2: np.ones(64, dtype=np.float32)}
        )
        assert rev_vec.shape == (16,)
        assert float(np.linalg.norm(rev_vec)) == pytest.approx(1.0, abs=1e-5)

        # 2. Standalone fit_from_model skips embed_fn when precomputed_embeddings provided
        fwd_single = CrossSpaceProjector.fit_from_model(
            model,
            tok,
            _fail_embed_fn,
            model_id="tiny-llama",
            anchor_texts=samples,
            precomputed_embeddings=precomputed,
            rank=8,
        )
        rev_single = HiddenToEmbeddingProjector.fit_from_model(
            model,
            tok,
            _fail_embed_fn,
            model_id="tiny-llama",
            sample_texts=samples,
            precomputed_embeddings=precomputed,
            rank=8,
        )
        # Batched joint pass must match standalone batched fit_from_model exactly
        fwd_s_vec, _ = fwd_single.project(precomputed[0], layer_idx=2)
        assert np.allclose(fwd_vec, fwd_s_vec, atol=1e-5)
        assert np.allclose(
            rev_vec,
            rev_single.project(
                {1: np.ones(64, dtype=np.float32), 2: np.ones(64, dtype=np.float32)}
            ),
            atol=1e-5,
        )

        # 3. Partial missing precomputed_embeddings calls embed_fn ONLY for missing items
        partial_calls: list[list[str]] = []

        def _partial_embed(missing_texts: list[str]) -> list[list[float]]:
            partial_calls.append(list(missing_texts))
            return _deterministic_embed_fn(16)(missing_texts)

        partial_pre: list[list[float] | None] = list(precomputed)
        partial_pre[2] = None
        partial_pre[7] = []
        runtime.calibrate_both_projectors(
            "tiny-llama",
            embed_fn=_partial_embed,
            sample_texts=samples,
            precomputed_embeddings=partial_pre,  # type: ignore[arg-type]
            forward_rank=8,
            reverse_rank=8,
        )
        assert partial_calls == [[samples[2], samples[7]]]

        # 4. >6-layer model defaults to scoped steering layers instead of all layers
        cfg_8 = LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model_8 = LlamaForCausalLM(cfg_8).eval()
        runtime.register_hf_model("tiny-llama-8", model_8, tok)
        fwd_8, rev_8 = runtime.calibrate_both_projectors(
            "tiny-llama-8",
            embed_fn=None,
            sample_texts=samples,
            precomputed_embeddings=precomputed,
            forward_rank=4,
            reverse_rank=4,
        )
        profile_8 = runtime.get_registered_model("tiny-llama-8")[2]
        expected_scoped = sorted(
            set(
                profile_8.resolve_steering_layers(memory_focus="factual")
                + profile_8.resolve_steering_layers(memory_focus="constraint")
            )
        )
        assert len(expected_scoped) < 8
        assert sorted(fwd_8.layers.keys()) == expected_scoped
        assert sorted(rev_8.layers.keys()) == expected_scoped

    def test_length_sorted_truncated_calibration_preserves_order_and_speed(
        self, tmp_path: Path
    ) -> None:
        from src.intrinsic.activation_hooks import _collect_calibration_hidden_states

        model = _tiny_llama()
        tok = _LosslessTestTokenizer()
        runtime = _make_runtime(tmp_path)
        runtime.register_hf_model("tiny-llama", model, tok)

        short_a = "Melanie lives in Denver."
        long_mid = " ".join(["Zurich"] * 300)  # ~600 tokens when spaces included
        short_b = "Prefer Python asyncio."
        long_end = " ".join(["Seattle"] * 300)
        mixed_texts = [
            long_mid,
            short_a,
            "Boston tea party.",
            long_end,
            short_b,
            "Paris France.",
            "Adopted Pepper.",
            "Hojicha 85C.",
            "PostgreSQL 16.",
            "Half marathon.",
        ]
        assert len(tok.encode(long_mid, add_special_tokens=True)) >= 550
        assert len(tok.encode(short_a, add_special_tokens=True)) <= 15

        # Verify order preservation against unbatched (batch_size=1) collection
        last_batched, pooled_batched = _collect_calibration_hidden_states(
            model,
            tok,
            mixed_texts,
            layer_indices=[2],
            collect_last=True,
            collect_pooled=True,
            batch_size=8,
            max_seq_tokens=96,
        )
        last_single, pooled_single = _collect_calibration_hidden_states(
            model,
            tok,
            mixed_texts,
            layer_indices=[2],
            collect_last=True,
            collect_pooled=True,
            batch_size=1,
            max_seq_tokens=96,
        )
        assert np.allclose(last_batched[2], last_single[2], atol=1e-5)
        assert np.allclose(pooled_batched[2], pooled_single[2], atol=1e-5)

        precomputed = _deterministic_embed_fn(16)(mixed_texts)
        t0 = time.perf_counter()
        fwd_proj, rev_proj = runtime.calibrate_both_projectors(
            "tiny-llama",
            embed_fn=None,
            sample_texts=mixed_texts,
            precomputed_embeddings=precomputed,
            forward_rank=8,
            reverse_rank=8,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0
        assert set(fwd_proj.layers.keys()) == {0, 1, 2, 3}
        assert set(rev_proj.layers.keys()) == {0, 1, 2, 3}


class TestPreSteeringCaptureAndHotSwap:
    def test_capture_records_pre_steering_hidden_and_hot_swap_resets_step(self) -> None:
        class _DummyLayer(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
                return (x + 1.0,)

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([_DummyLayer(), _DummyLayer()])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = x
                for layer in self.layers:
                    out = layer(out)[0]
                return out

        model = _DummyModel()
        engine = ActivationSteeringEngine(default_layers=[0, 1])

        x = torch.zeros((1, 1, 4), dtype=torch.float32)
        steer_vec = [10.0, 0.0, 0.0, 0.0]

        with (
            engine.steer_model_stateful(model, steer_vec, scale=5.0, layer_indices=[0]) as state,
            engine.capture_hidden_states(model, [0, 1]) as cap,
        ):
            assert isinstance(state, ActiveSteeringState)
            state.step_idx = 30  # Past step 24 cutoff -> eff_scale == 0.0
            _ = model(x)
            # Layer 0 captured pre-steering (x + 1.0 = [1, 1, 1, 1]); eff_scale was 0 anyway
            assert np.allclose(cap[0], [1.0, 1.0, 1.0, 1.0], atol=1e-5)

            # Hot-swap resets step_idx = 0 and activates new vector at layer 0
            state.hot_swap({0: [0.0, 1.0, 0.0, 0.0]}, scale=3.0)
            assert state.step_idx == 0
            assert state._tensor_cache == {}

            out_after = model(x)
            # Layer 0 pre-steering capture MUST still be [1, 1, 1, 1], NOT [1, 4, 1, 1]
            assert np.allclose(cap[0], [1.0, 1.0, 1.0, 1.0], atol=1e-5)
            # Layer 1 received layer 0's steered output ([1, 4, 1, 1]) + 1.0 = [2, 5, 2, 2]
            assert np.allclose(cap[1], [2.0, 5.0, 2.0, 2.0], atol=1e-5)
            assert np.allclose(out_after[0, 0].detach().numpy(), [2.0, 5.0, 2.0, 2.0], atol=1e-5)
            assert state.step_idx == 1


class TestSubconsciousHFDecodingLoop:
    def test_explicit_cue_incremental_dynamic_cache_and_visible_stripping_llama(
        self, tmp_path: Path
    ) -> None:
        model = _tiny_llama()
        tok = _LosslessTestTokenizer()
        runtime = _make_runtime(tmp_path)
        runtime.register_hf_model("tiny-llama", model, tok)
        runtime.calibrate_reverse_projector(
            "tiny-llama",
            _deterministic_embed_fn(16),
            sample_texts=[
                "Denver Colorado",
                "Seattle Washington",
                "Paris France",
                "Zurich",
                "Boston",
            ],
            rank=4,
        )

        prompt = "Where does Melanie live?"
        prompt_len = len(tok.encode(prompt, add_special_tokens=True))
        cue_text = "\n[Recalled: Denver]\n"
        cue_ids = tok.encode(cue_text, add_special_tokens=False)

        seen_payloads: list[dict] = []

        def _hook(payload: dict) -> dict | None:
            seen_payloads.append(payload)
            if payload["step"] == 1:
                return {
                    "type": "explicit_cue",
                    "cue_text": cue_text,
                    "strip_from_visible": True,
                }
            return None

        events = list(
            runtime.stream_hf_subconscious(
                "tiny-llama",
                prompt,
                packet=None,
                max_new_tokens=5,
                use_kv_injection=False,
                use_caa=False,
                use_knn_lm=False,
                use_steering=False,
                use_lora=False,
                subconscious_hook=_hook,
            )
        )
        token_events = [e for e in events if e["event"] == "token"]
        recall_events = [e for e in events if e["event"] == "subconscious_recall"]
        done_event = [e for e in events if e["event"] == "done"][-1]

        assert len(recall_events) == 1
        assert recall_events[0]["type"] == "explicit_cue"
        # Hook received non-empty pooled_hidden and unit-norm projected_embedding
        assert len(seen_payloads) >= 2
        assert seen_payloads[0]["pooled_hidden"]
        proj_emb = seen_payloads[0]["projected_embedding"]
        assert proj_emb is not None
        assert float(np.linalg.norm(proj_emb)) == pytest.approx(1.0, abs=1e-5)

        # kv_seq_len = prompt_len + len(generated_tokens) + len(cue_ids)
        gen_count = len(done_event["generated_token_ids"])
        assert gen_count == len(token_events)
        assert done_event["kv_seq_len"] == prompt_len + gen_count + len(cue_ids)

        # Visible text strips [Recalled: Denver], while internal_context_text preserves it
        assert "[Recalled: Denver]" not in done_event["text"]
        assert cue_text in done_event["internal_context_text"]

    def test_latent_steering_hot_swap_and_logit_bias_mutates_output_llama(
        self, tmp_path: Path
    ) -> None:
        model = _tiny_llama()
        tok = _LosslessTestTokenizer()
        runtime = _make_runtime(tmp_path)
        runtime.register_hf_model("tiny-llama", model, tok)
        runtime.calibrate_model_projector(
            "tiny-llama",
            _deterministic_embed_fn(16),
            anchor_texts=["Denver", "Seattle", "Paris", "Boston", "Zurich"],
            rank=4,
        )

        prompt = "Favorite city is"
        target_tid = tok.encode("Zurich", add_special_tokens=False)[0]
        packet = _make_packet(prompt, embed_dim=16)

        baseline = runtime.generate_hf_subconscious(
            "tiny-llama",
            prompt,
            packet=packet,
            max_new_tokens=4,
            use_kv_injection=True,
            use_caa=False,
            use_knn_lm=False,
            use_steering=True,
            use_lora=False,
        )

        # Mid-stream latent_steering via memory_embedding + CrossSpaceProjector + logit_bias
        def _steer_hook(payload: dict) -> dict | None:
            if payload["step"] == 0:
                return {
                    "type": "latent_steering",
                    "memory_embedding": _deterministic_embed_fn(16)(["Zurich"])[0],
                    "scale": 1.2,
                    "logit_bias": {str(target_tid): 50.0},
                }
            return None

        steered = runtime.generate_hf_subconscious(
            "tiny-llama",
            prompt,
            packet=packet,
            max_new_tokens=4,
            use_kv_injection=True,
            use_caa=False,
            use_knn_lm=False,
            use_steering=True,
            use_lora=False,
            subconscious_hook=_steer_hook,
        )

        assert len(steered["subconscious_recalls"]) == 1
        assert steered["subconscious_recalls"][0]["type"] == "latent_steering"
        # Step 1+ must pick target_tid due to hot-swapped steering + merged logit_bias
        assert steered["generated_token_ids"][1] == target_tid
        assert steered["generated_token_ids"] != baseline["generated_token_ids"]
        assert IntrinsicDepth.SYNAPTIC_KV.value in steered["depths_applied"]
        assert IntrinsicDepth.ACTIVATION.value in steered["depths_applied"]
        assert IntrinsicDepth.LOGIT.value in steered["depths_applied"]

        # Pure activation-steering hot-swap (no logit_bias, no initial packet) also mutates tokens
        base_no_pkt = runtime.generate_hf_subconscious(
            "tiny-llama",
            prompt,
            packet=None,
            max_new_tokens=4,
            use_kv_injection=False,
            use_caa=False,
            use_knn_lm=False,
            use_steering=False,
            use_lora=False,
        )

        def _pure_steer_hook(payload: dict) -> dict | None:
            if payload["step"] == 0:
                return {
                    "type": "latent_steering",
                    "vectors_by_layer": {2: [1.0 if i % 2 == 0 else -1.0 for i in range(64)]},
                    "scale": 15.0,
                }
            return None

        pure_steered = runtime.generate_hf_subconscious(
            "tiny-llama",
            prompt,
            packet=None,
            max_new_tokens=4,
            use_kv_injection=False,
            use_caa=False,
            use_knn_lm=False,
            use_steering=True,
            use_lora=False,
            subconscious_hook=_pure_steer_hook,
        )
        assert pure_steered["generated_token_ids"][0] == base_no_pkt["generated_token_ids"][0]
        assert pure_steered["generated_token_ids"][1:] != base_no_pkt["generated_token_ids"][1:]

    def test_gpt2_incremental_cue_and_stop_strings(self, tmp_path: Path) -> None:
        model = _tiny_gpt2()
        tok = _LosslessTestTokenizer()
        runtime = _make_runtime(tmp_path)
        runtime.register_hf_model("tiny-gpt2", model, tok)

        cue_text = " [Recalled: tea]"
        cue_ids = tok.encode(cue_text, add_special_tokens=False)
        prompt = "Preferred tea:"
        prompt_len = len(tok.encode(prompt, add_special_tokens=True))

        def _hook(payload: dict) -> dict | None:
            if payload["step"] == 0:
                return {
                    "type": "explicit_cue",
                    "cue_text": cue_text,
                    "strip_from_visible": False,
                }
            return None

        res = runtime.generate_hf_subconscious(
            "tiny-gpt2",
            prompt,
            packet=None,
            max_new_tokens=4,
            use_kv_injection=False,
            use_caa=False,
            use_knn_lm=False,
            use_steering=False,
            use_lora=False,
            subconscious_hook=_hook,
        )
        assert cue_text in res["text"]
        assert cue_text in res["internal_context_text"]
        assert res["kv_seq_len"] == prompt_len + 4 + len(cue_ids)

        # Verify stop_strings halts early
        first_tok_text = tok.decode([res["generated_token_ids"][0]], skip_special_tokens=True)
        if first_tok_text:
            stopped = runtime.generate_hf_subconscious(
                "tiny-gpt2",
                prompt,
                packet=None,
                max_new_tokens=6,
                use_kv_injection=False,
                use_caa=False,
                use_knn_lm=False,
                use_steering=False,
                use_lora=False,
                stop_strings=[first_tok_text],
            )
            assert len(stopped["generated_token_ids"]) == 1
