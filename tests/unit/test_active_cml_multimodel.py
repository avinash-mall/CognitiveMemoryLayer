"""Comprehensive white-box multi-architecture unit tests for ActiveCML Intrinsic Engine."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from src.core.enums import MemorySource, MemoryType
from src.core.schemas import EntityMention, MemoryRecord, Provenance, RetrievedMemory
from src.intrinsic import (
    ActivationSteeringEngine,
    BackendKind,
    ContrastiveSteeringExtractor,
    CrossSpaceProjector,
    DynamicLoRARouter,
    IntrinsicController,
    IntrinsicDepth,
    IntrinsicLoRAManager,
    IntrinsicModelRuntime,
    KNNMemoryDatastore,
    KNNMemoryLogitsProcessor,
    LogitBiasSynthesizer,
    ModelFamily,
    ModelProfileRegistry,
    SynapticKVInjector,
    SynapticKVManager,
    TieredIntrinsicStore,
    TokenizerRegistry,
)


class TinyWordTokenizer:
    """Fast deterministic word-level tokenizer compatible with HuggingFace models."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]
        self._word_to_id: dict[str, int] = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
        }
        self._id_to_word: dict[int, str] = {v: k for k, v in self._word_to_id.items()}
        seed_words = [
            "Melanie",
            "Rome",
            "Paris",
            "Denver",
            "Boston",
            "Seattle",
            "2023",
            "2024",
            "2026",
            "visited",
            "lives",
            "prefers",
            "espresso",
            "matcha",
            "painting",
            "quiet",
            "tenant",
            "alpha",
            "beta",
            "context",
            "query",
            "memory",
            "favorite",
            "city",
            "answer",
            "constraint",
            "vegetarian",
            "peanuts",
            "engineer",
            "bicycle",
        ]
        for idx, w in enumerate(seed_words, start=10):
            self._word_to_id[w] = idx
            self._id_to_word[idx] = w

    def _token_id(self, word: str) -> int:
        clean = word.strip(".,!?:;\n\t")
        if not clean:
            return self.unk_token_id
        if clean in self._word_to_id:
            return self._word_to_id[clean]
        # Deterministic slot in [64, vocab_size - 1]
        tid = 64 + (sum((i + 1) * ord(c) for i, c in enumerate(clean)) % (self.vocab_size - 64))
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


def _make_memory(
    text: str,
    *,
    mem_type: MemoryType = MemoryType.SEMANTIC_FACT,
    key: str | None = None,
    embedding: list[float] | None = None,
    entities: list[EntityMention] | None = None,
    metadata: dict[str, object] | None = None,
    relevance: float = 0.88,
    confidence: float = 0.92,
) -> RetrievedMemory:
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="tenant-test",
        context_tags=["test"],
        type=mem_type,
        text=text,
        key=key or f"key:{abs(hash(text)) % 10000}",
        embedding=embedding or [0.25, -0.5, 0.75, 0.1],
        entities=entities or [],
        metadata=metadata or {},
        confidence=confidence,
        importance=0.8,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    return RetrievedMemory(record=rec, relevance_score=relevance, retrieval_source="facts")


def _make_packet(query: str = "Where did Melanie visit?", embed_dim: int = 4) -> SimpleNamespace:
    vec1 = [float((i % 3) - 1) * 0.4 + 0.1 for i in range(embed_dim)]
    vec2 = [float(((i + 1) % 3) - 1) * 0.3 + 0.2 for i in range(embed_dim)]
    m1 = _make_memory(
        "Melanie visited Rome in 2023.",
        key="fact:melanie:rome",
        embedding=vec1,
        entities=[
            EntityMention(text="Melanie", normalized="melanie", entity_type="PERSON"),
            EntityMention(text="Rome", normalized="rome", entity_type="LOCATION"),
        ],
        metadata={"belief_evolution": {"previous_belief": "Melanie visited Madrid."}},
    )
    m2 = _make_memory(
        "Melanie prefers espresso over matcha.",
        mem_type=MemoryType.PREFERENCE,
        key="pref:melanie:drink",
        embedding=vec2,
    )
    return SimpleNamespace(
        query=query,
        facts=[m1],
        preferences=[m2],
        constraints=[],
        recent_episodes=[],
        all_memories=[m1, m2],
        sufficiency={"evidence_strength": 0.9},
    )


def _tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def _tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(11)
    cfg = LlamaConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def _tiny_mistral() -> MistralForCausalLM:
    torch.manual_seed(13)
    cfg = MistralConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=32,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = MistralForCausalLM(cfg)
    model.eval()
    return model


def _tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(17)
    cfg = GPT2Config(
        vocab_size=512,
        n_embd=64,
        n_layer=4,
        n_head=4,
        n_positions=256,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = GPT2LMHeadModel(cfg)
    model.eval()
    return model


class TestMultiFamilyProfilesAndTokenizers:
    def test_profile_resolution_across_cloud_and_open_weight_families(self) -> None:
        reg = ModelProfileRegistry()

        p_4o = reg.resolve("gpt-4o")
        assert p_4o.family == ModelFamily.OPENAI
        assert p_4o.backend == BackendKind.OPENAI_CLOUD
        assert p_4o.tokenizer_id == "o200k_base"
        assert p_4o.capabilities.logit_bias_integer_only is True
        assert p_4o.capabilities.logit_bias_max_keys == 300

        p_gpt4 = reg.resolve("gpt-4-turbo")
        assert p_gpt4.family == ModelFamily.OPENAI
        assert p_gpt4.tokenizer_id == "cl100k_base"

        p_claude = reg.resolve("claude-sonnet-4-5")
        assert p_claude.family == ModelFamily.ANTHROPIC
        assert p_claude.backend == BackendKind.ANTHROPIC_CLOUD
        assert p_claude.capabilities.supports_logit_bias is False
        assert p_claude.capabilities.supports_apc_prefix is False
        assert p_claude.capabilities.supports_anthropic_cache_control is True

        p_gemini = reg.resolve("gemini-2.5-flash")
        assert p_gemini.family == ModelFamily.GEMINI
        assert p_gemini.backend == BackendKind.GEMINI_CLOUD
        assert p_gemini.capabilities.supports_logit_bias is False
        assert p_gemini.capabilities.supports_gemini_context_cache is True

        p_qwen = reg.resolve("qwen3.5-9b")
        assert p_qwen.family == ModelFamily.QWEN
        assert p_qwen.tokenizer_id == "Qwen/Qwen3.5-9B"
        assert p_qwen.target_lora_modules == ("q_proj", "v_proj")
        assert p_qwen.capabilities.supports_vllm_lora_model_routing is True

        assert reg.resolve("meta-llama/Llama-3.1-8B-Instruct").family == ModelFamily.LLAMA
        assert reg.resolve("mistralai/Mistral-7B-Instruct-v0.3").family == ModelFamily.MISTRAL
        assert reg.resolve("google/gemma-2-9b-it").family == ModelFamily.GEMMA

        p_phi = reg.resolve("microsoft/Phi-3.5-mini-instruct")
        assert p_phi.family == ModelFamily.PHI
        assert "qkv_proj" in p_phi.target_lora_modules

        p_neox = reg.resolve("EleutherAI/pythia-1b")
        assert p_neox.family == ModelFamily.GPT_NEOX
        assert p_neox.target_lora_modules == ("query_key_value",)

        p_gpt2 = reg.resolve("gpt2", backend_hint="hf_whitebox")
        assert p_gpt2.family == ModelFamily.GPT2
        assert p_gpt2.target_lora_modules == ("c_attn",)
        assert p_gpt2.capabilities.supports_rope_shift is False

        # Layer resolution clamping & focus shift
        assert p_qwen.resolve_steering_layers(num_layers_override=0) == []
        factual_layers = p_qwen.resolve_steering_layers(
            num_layers_override=24, memory_focus="factual"
        )
        constraint_layers = p_qwen.resolve_steering_layers(
            num_layers_override=24, memory_focus="constraint"
        )
        assert factual_layers == [12, 16]
        assert constraint_layers == [9, 13]
        assert p_qwen.resolve_steering_layers(num_layers_override=1) == [0]

    def test_provider_specific_specs_and_logit_bias_synthesis(self) -> None:
        reg = ModelProfileRegistry()
        tok_reg = TokenizerRegistry()
        synth = LogitBiasSynthesizer(tokenizer_registry=tok_reg, profile_registry=reg)
        ctrl = IntrinsicController(
            logit_synthesizer=synth,
            profile_registry=reg,
            lora_router=DynamicLoRARouter(),
        )
        packet = _make_packet("When did Melanie visit Paris?")

        # OpenAI gpt-4o: integer biases clamped in [-5, 4], superseded "Madrid" & "Paris" suppressed
        spec_oai = ctrl.compute_spec(packet, target_model="gpt-4o", intent="temporal_query")
        assert spec_oai.logit_bias
        assert all(float(v).is_integer() and -5 <= v <= 4 for v in spec_oai.logit_bias.values())
        assert "Paris" in spec_oai.suppressed_terms
        assert "Madrid" in spec_oai.suppressed_terms
        assert IntrinsicDepth.ACTIVATION.value in spec_oai.skipped_depths
        assert spec_oai.lora_adapter_id is None

        # Anthropic: no logit_bias, ephemeral system block emitted
        spec_ant = ctrl.compute_spec(packet, target_model="claude-sonnet-4-5")
        assert spec_ant.logit_bias == {}
        assert spec_ant.provider_cache_format == "anthropic_ephemeral"
        assert IntrinsicDepth.LOGIT.value in spec_ant.skipped_depths
        blocks = spec_ant.to_anthropic_system_blocks("Be helpful.")
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert blocks[1]["text"] == "Be helpful."

        # Gemini: no logit_bias, gemini_system prefix emitted
        spec_gem = ctrl.compute_spec(packet, target_model="gemini-2.5-flash")
        assert spec_gem.logit_bias == {}
        assert spec_gem.provider_cache_format == "gemini_system"
        sys_inst = spec_gem.to_gemini_system_instruction("Stay concise.")
        assert "<synaptic_memory_kv_prefix>" in sys_inst
        assert "Stay concise." in sys_inst

        # Uncached open-weight model (offline): returns None tokenizer, never fabricates fake hash IDs
        qwen_profile = reg.resolve("Qwen/Qwen3.5-9B")
        if tok_reg.get_tokenizer(qwen_profile) is None:
            bias, boosted, suppressed = synth.synthesize(packet, target_model="Qwen/Qwen3.5-9B")
            assert bias == {}
            assert boosted == []
            assert suppressed == []

    def test_logit_bias_filters_ui_noise_observations_and_calibrates_weights(self) -> None:
        reg = ModelProfileRegistry()
        tok_reg = TokenizerRegistry()
        tok = TinyWordTokenizer()
        tok_reg.register_hf_tokenizer("Qwen/tiny-noise-test", tok)
        synth = LogitBiasSynthesizer(tokenizer_registry=tok_reg, profile_registry=reg)

        obs_mem = _make_memory(
            "StaticText RootWebArea click button on Dashboard Page Summary",
            mem_type=MemoryType.OBSERVATION,
            key="obs:ui:1",
            entities=[
                EntityMention(text="StaticText", normalized="statictext", entity_type="CONCEPT"),
                EntityMention(text="RootWebArea", normalized="rootwebarea", entity_type="CONCEPT"),
                EntityMention(text="click", normalized="click", entity_type="CONCEPT"),
                EntityMention(text="Helios", normalized="helios", entity_type="PROJECT"),
            ],
        )
        proc_mem = _make_memory(
            "Deploy Kubernetes cluster in Zurich",
            mem_type=MemoryType.PROCEDURE,
            key="proc:deploy:1",
            entities=[
                EntityMention(text="Kubernetes", normalized="kubernetes", entity_type="TOOL")
            ],
        )
        fact_mem = _make_memory(
            "Melanie visited Rome in 2023.",
            key="fact:melanie:rome",
            entities=[EntityMention(text="Rome", normalized="rome", entity_type="LOCATION")],
            metadata={"belief_evolution": {"previous_belief": "Madrid"}},
        )
        packet = SimpleNamespace(
            query="Why did Melanie use a Chromebook in Madrid?",
            facts=[fact_mem],
            preferences=[],
            constraints=[],
            procedures=[proc_mem],
            recent_episodes=[obs_mem],
            all_memories=[fact_mem, proc_mem, obs_mem],
            superseded_values=["Madrid"],
        )

        # Float bias model (Qwen): UI noise/observation free-text excluded; superseded >> presupposition
        bias_qwen, boosted_qwen, suppressed_qwen = synth.synthesize(
            packet,
            gate_strength=0.7,
            unverified_presuppositions=["Chromebook"],
            superseded_values=["Madrid"],
            target_model="Qwen/tiny-noise-test",
        )
        for noisy in ("StaticText", "RootWebArea", "click", "Dashboard", "Summary", "Page"):
            assert noisy not in boosted_qwen
        assert "Helios" in boosted_qwen
        assert "Kubernetes" in boosted_qwen
        assert "Rome" in boosted_qwen
        assert "Madrid" in suppressed_qwen
        assert "Chromebook" in suppressed_qwen

        madrid_tid = str(tok.encode("Madrid")[0])
        chromebook_tid = str(tok.encode("Chromebook")[0])
        rome_tid = str(tok.encode("Rome")[0])
        assert bias_qwen[rome_tid] <= 1.45
        assert bias_qwen[madrid_tid] == -3.9
        assert bias_qwen[chromebook_tid] == -0.9

        # Integer-only gpt-4o: Chromebook rounds to -1 while Madrid remains -4
        bias_oai, _, suppressed_oai = synth.synthesize(
            packet,
            gate_strength=0.7,
            unverified_presuppositions=["Chromebook"],
            superseded_values=["Madrid"],
            target_model="gpt-4o",
        )
        assert "Chromebook" in suppressed_oai
        assert "Madrid" in suppressed_oai
        assert any(v == -1.0 for v in bias_oai.values())
        assert any(v == -4.0 for v in bias_oai.values())

    def test_synaptic_kv_manager_prefers_durable_memories_and_compacts_text(self) -> None:
        mgr = SynapticKVManager()
        long_fact = "Melanie   visited\n\nRome   " + ("detail " * 50)
        fact_mem = _make_memory(long_fact, key="fact:1")
        proc_mem = _make_memory("Check   Helm   chart", mem_type=MemoryType.PROCEDURE, key="proc:1")
        obs_mem = _make_memory(
            "StaticText RootWebArea observation noise",
            mem_type=MemoryType.OBSERVATION,
            key="obs:1",
        )

        pkt_mixed = SimpleNamespace(
            facts=[fact_mem],
            preferences=[],
            constraints=[],
            procedures=[proc_mem],
            recent_episodes=[obs_mem],
        )
        prefix, prefix_hash, eids = mgr.build_canonical_prefix(pkt_mixed)
        assert prefix_hash
        assert str(obs_mem.record.id) not in eids
        assert str(fact_mem.record.id) in eids
        assert str(proc_mem.record.id) in eids
        assert "RootWebArea" not in prefix
        assert "Check Helm chart" in prefix
        for line in prefix.splitlines()[1:-1]:
            body = line.split("] ", 1)[1]
            assert len(body) <= 240
            assert "  " not in body

        # Falls back to observation memories only when no durable memories exist
        pkt_obs_only = SimpleNamespace(
            facts=[],
            preferences=[],
            constraints=[],
            procedures=[],
            recent_episodes=[obs_mem],
        )
        obs_prefix, _, obs_eids = mgr.build_canonical_prefix(pkt_obs_only)
        assert str(obs_mem.record.id) in obs_eids
        assert "StaticText RootWebArea observation noise" in obs_prefix


class TestTieredIntrinsicStore:
    def test_projector_disk_roundtrip_and_kv_vram_demotion(self, tmp_path, monkeypatch) -> None:
        import src.intrinsic.tiered_store as ts_mod

        monkeypatch.setattr(ts_mod, "_cuda_low_free_memory", lambda *_a, **_kw: False)
        store = TieredIntrinsicStore(max_vram_bytes=200, max_ram_bytes=500, cache_dir=tmp_path)
        rng = np.random.default_rng(42)
        emb = rng.normal(size=(16, 8)).astype(np.float32)
        hid = {0: rng.normal(size=(16, 16)).astype(np.float32)}
        proj = CrossSpaceProjector.fit_pairs("test-qwen", emb, hid, rank=4)
        store.register_projector("test-qwen", proj, persist=True)

        # Fresh store lazy-loads from cold disk .npz
        store2 = TieredIntrinsicStore(max_vram_bytes=200, max_ram_bytes=500, cache_dir=tmp_path)
        loaded = store2.get_projector("test-qwen")
        assert loaded is not None
        v1, rms1 = proj.project(emb[0], 0)
        v2, rms2 = loaded.project(emb[0], 0)
        assert np.allclose(v1, v2, atol=1e-5)
        assert rms1 == pytest.approx(rms2)

        # KV cache hot -> warm demotion under budget pressure
        store.put_kv_cache("test-qwen", "hash1", {"k": 1}, byte_size=150)
        store.put_kv_cache("test-qwen", "hash2", {"k": 2}, byte_size=150)
        st = store.stats()
        assert st["hot_kv_count"] == 1
        assert st["warm_kv_count"] == 1
        assert st["demotions"] == 1
        assert store.get_kv_cache("test-qwen", "hash1") == {"k": 1}

        # CUDA low-free-memory pressure demotes hot entries to warm
        monkeypatch.setattr(ts_mod, "_cuda_low_free_memory", lambda *_a, **_kw: True)
        store.put_kv_cache("test-qwen", "hash3", {"k": 3}, byte_size=50)
        st2 = store.stats()
        assert st2["hot_kv_count"] == 0
        assert st2["warm_kv_count"] == 3


class TestWhiteBoxKNNLM:
    def test_knn_lm_boosts_memory_continuation_token(self) -> None:
        model = _tiny_qwen2()
        tok = TinyWordTokenizer()
        memory_text = "Melanie visited Rome"
        target_id = tok.encode("Rome")[0]

        ds = KNNMemoryDatastore.build(model, tok, [(memory_text, 1.0)], max_tokens=128)
        assert len(ds) >= 1

        # Trigger forward pass on prefix "Melanie visited" so _LAST_LM_HEAD_HIDDEN matches datastore key
        prompt_ids = torch.tensor([tok.encode("Melanie visited")], dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=prompt_ids, use_cache=False)
            raw_logits = out.logits[:, -1, :].clone()

        proc = KNNMemoryLogitsProcessor(
            ds,
            base_lambda=0.45,
            temperature=0.05,
            min_similarity=0.5,
            static_logit_bias={str(target_id): 1.5},
        )
        adjusted_logits = proc(prompt_ids, raw_logits)

        raw_prob = float(torch.softmax(raw_logits, dim=-1)[0, target_id])
        adj_prob = float(torch.softmax(adjusted_logits, dim=-1)[0, target_id])
        assert adj_prob > raw_prob


class TestWhiteBoxActivationSteering:
    @pytest.mark.asyncio
    async def test_projector_caa_and_persistent_hook_concurrency_isolation(self) -> None:
        model = _tiny_qwen2()
        tok = TinyWordTokenizer()

        def _embed_fn(texts: list[str]) -> list[list[float]]:
            vecs: list[list[float]] = []
            for idx, txt in enumerate(texts):
                vecs.append([((idx + j + len(txt)) % 7) * 0.25 - 0.5 for j in range(12)])
            return vecs

        proj = CrossSpaceProjector.fit_from_model(
            model,
            tok,
            _embed_fn,
            model_id="tiny-qwen2",
            anchor_texts=[
                "Melanie visited Rome in 2023.",
                "Always respond concisely without filler.",
                "The user lives in Denver.",
                "Favorite coffee is iced espresso.",
                "Meeting scheduled for Tuesday morning.",
                "Prefer strict Python type annotations.",
                "Allergic to peanuts and shellfish.",
                "Project Helios launches next quarter.",
            ],
            rank=4,
        )
        v_proj, rms = proj.project([0.2] * 12, layer_idx=2)
        assert v_proj.shape == (64,)
        assert np.linalg.norm(v_proj) == pytest.approx(1.0, abs=1e-4)
        assert rms > 0.0

        caa = ContrastiveSteeringExtractor.extract(
            model,
            tok,
            query="Where did Melanie go?",
            memory_summary="Melanie visited Rome.",
            layer_indices=[1, 2],
        )
        assert set(caa.keys()) == {1, 2}
        assert len(caa[2][0]) == 64

        engine = ActivationSteeringEngine(default_layers=[1, 2])
        prompt_ids = torch.tensor([tok.encode("Melanie visited")], dtype=torch.long)

        with torch.no_grad():
            baseline_logits = model(input_ids=prompt_ids, use_cache=False).logits.detach().clone()

        def _run_steered() -> torch.Tensor:
            with (
                engine.steer_model(
                    model,
                    {1: caa[1][0], 2: caa[2][0]},
                    scale=0.8,
                    layer_indices=[1, 2],
                    last_token_only_prefill=True,
                ),
                torch.no_grad(),
            ):
                return model(input_ids=prompt_ids, use_cache=False).logits.detach()

        def _run_unsteered() -> torch.Tensor:
            with torch.no_grad():
                return model(input_ids=prompt_ids, use_cache=False).logits.detach()

        # Run multiple sequential + concurrent calls and verify persistent hook count stays 1
        steered_1, unsteered_1, steered_2 = await asyncio.gather(
            asyncio.to_thread(_run_steered),
            asyncio.to_thread(_run_unsteered),
            asyncio.to_thread(_run_steered),
        )
        for layer_idx in (1, 2):
            cml_hooks = [
                fn
                for fn in model.model.layers[layer_idx]._forward_hooks.values()
                if "ActivationSteeringEngine" in getattr(fn, "__qualname__", "")
            ]
            assert len(cml_hooks) == 1
        assert torch.allclose(unsteered_1, baseline_logits, atol=1e-5)
        assert not torch.allclose(steered_1, baseline_logits, atol=1e-4)
        assert torch.allclose(steered_1, steered_2, atol=1e-5)


class TestWhiteBoxSynapticKVCache:
    @pytest.mark.parametrize(
        "model_factory,supports_rope",
        [
            (_tiny_qwen2, True),
            (_tiny_llama, True),
            (_tiny_gpt2, False),
        ],
    )
    def test_kv_injection_generate_and_delta_rope_composition(
        self,
        model_factory,
        supports_rope: bool,
    ) -> None:
        model = model_factory()
        tok = TinyWordTokenizer()
        prefix_text = "Melanie visited Rome in 2023"
        prompt_text = "Where did Melanie go"

        prefix_cache, l_mem = SynapticKVInjector.encode_prefix_cache(model, tok, prefix_text)
        assert l_mem == len(tok.encode(prefix_text, add_special_tokens=True))

        prompt_ids = torch.tensor([tok.encode(prompt_text)], dtype=torch.long)
        prep = SynapticKVInjector.prepare_inputs_with_kv_cache(model, prompt_ids, prefix_cache)
        assert "cache_position" not in prep
        assert prep["attention_mask"].shape == (1, l_mem + prompt_ids.shape[1])
        assert int(prep["position_ids"][0, 0]) == l_mem

        # 1. Verify cached-prefix next-token logits match full single-pass logits!
        full_ids = torch.cat(
            [torch.tensor([tok.encode(prefix_text, add_special_tokens=True)]), prompt_ids], dim=1
        )
        with torch.no_grad():
            full_logits = model(input_ids=full_ids, use_cache=False).logits[:, -1, :]
            cached_logits = model(**prep).logits[:, -1, :]
        assert torch.allclose(cached_logits, full_logits, atol=1e-4)

        # 2. Verify model.generate() with cloned cache + num_beams=2 works cleanly
        prep_gen = SynapticKVInjector.prepare_inputs_with_kv_cache(model, prompt_ids, prefix_cache)
        with torch.no_grad():
            gen_out = model.generate(**prep_gen, max_new_tokens=6, do_sample=False, pad_token_id=0)
        assert gen_out.shape == (1, prompt_ids.shape[1] + 6)

        prep_beam = SynapticKVInjector.prepare_inputs_with_kv_cache(
            model, prompt_ids, prefix_cache, num_beams=2
        )
        with torch.no_grad():
            beam_out = model.generate(
                **prep_beam, max_new_tokens=4, num_beams=2, do_sample=False, pad_token_id=0
            )
        assert beam_out.shape == (1, prompt_ids.shape[1] + 4)

        # Original cached prefix must remain unmutated
        assert prefix_cache.get_seq_length() == l_mem

        # 3. Verify Case B delta-RoPE composition
        c1, l1 = SynapticKVInjector.encode_prefix_cache(model, tok, "Melanie visited Rome")
        c2, l2 = SynapticKVInjector.encode_prefix_cache(model, tok, "Denver Seattle")
        composed = SynapticKVInjector.compose_chunk_caches_with_rope(model, [c1, c2])
        if supports_rope:
            assert composed is not None
            assert composed.get_seq_length() == l1 + l2
            # Second chunk's rotated keys differ from unrotated c2 keys
            assert not torch.allclose(composed.layers[0].keys[:, :, l1:, :], c2.layers[0].keys)
        else:
            assert composed is None

    def test_mistral_sliding_window_kv_injection(self) -> None:
        model = _tiny_mistral()
        tok = TinyWordTokenizer()
        prefix_cache, l_mem = SynapticKVInjector.encode_prefix_cache(
            model, tok, "Melanie visited Rome"
        )
        prompt_ids = torch.tensor([tok.encode("Where did Melanie")], dtype=torch.long)
        prep = SynapticKVInjector.prepare_inputs_with_kv_cache(model, prompt_ids, prefix_cache)
        with torch.no_grad():
            out = model.generate(**prep, max_new_tokens=4, do_sample=False, pad_token_id=0)
        assert out.shape == (1, prompt_ids.shape[1] + 4)
        assert l_mem > 0


class TestWhiteBoxMultiTenantLoRA:
    @pytest.mark.parametrize(
        "model_factory,target_modules",
        [
            (_tiny_qwen2, ("q_proj", "v_proj")),
            (_tiny_gpt2, ("c_attn",)),
        ],
    )
    def test_distillation_isolation_and_peft_roundtrip(
        self,
        model_factory,
        target_modules: tuple[str, ...],
        tmp_path,
    ) -> None:
        model = model_factory()
        tok = TinyWordTokenizer()
        mgr = IntrinsicLoRAManager()

        # Snapshot original base projection weight to verify freeze
        wrapped_paths = mgr.ensure_lora_modules(model, target_modules=target_modules)
        assert len(wrapped_paths) > 0
        first_mod = dict(model.named_modules())[wrapped_paths[0]]
        orig_weight = first_mod.base_layer.weight.detach().clone()

        m_a = mgr.distill_memories(
            model,
            tok,
            [{"prompt": "Melanie favorite city", "completion": "Rome"}],
            adapter_id="tenant_a",
            rank=4,
            steps=10,
            lr=5e-3,
            target_modules=target_modules,
        )
        assert m_a["final_loss"] < m_a["initial_loss"]

        m_b = mgr.distill_memories(
            model,
            tok,
            [{"prompt": "Melanie favorite city", "completion": "Denver"}],
            adapter_id="tenant_b",
            rank=4,
            steps=10,
            lr=5e-3,
            target_modules=target_modules,
        )
        assert m_b["final_loss"] < m_b["initial_loss"]
        assert torch.allclose(first_mod.base_layer.weight, orig_weight)

        test_ids = torch.tensor([tok.encode("Melanie favorite city")], dtype=torch.long)
        with torch.no_grad():
            with mgr.activate_adapter("tenant_a"):
                logits_a = model(input_ids=test_ids, use_cache=False).logits.detach()
            with mgr.activate_adapter("tenant_b"):
                logits_b = model(input_ids=test_ids, use_cache=False).logits.detach()
        assert not torch.allclose(logits_a, logits_b, atol=1e-4)

        # Save PEFT and load under a new adapter name -> identical logits
        peft_dir = mgr.save_peft_adapter(model, "tenant_a", tmp_path / "peft_a")
        assert (peft_dir / "adapter_config.json").is_file()
        assert (peft_dir / "adapter_model.safetensors").is_file()

        mgr.load_peft_adapter(model, "tenant_a_reloaded", peft_dir)
        with torch.no_grad(), mgr.activate_adapter("tenant_a_reloaded"):
            logits_reloaded = model(input_ids=test_ids, use_cache=False).logits.detach()
        assert torch.allclose(logits_a, logits_reloaded, atol=1e-5)


class TestIntrinsicModelRuntimeEndToEnd:
    @pytest.mark.parametrize(
        "model_factory,model_id", [(_tiny_qwen2, "tiny-qwen2"), (_tiny_gpt2, "tiny-gpt2")]
    )
    def test_runtime_four_depth_generation(self, model_factory, model_id: str) -> None:
        model = model_factory()
        tok = TinyWordTokenizer()
        reg = ModelProfileRegistry()
        tok_reg = TokenizerRegistry()
        store = TieredIntrinsicStore()
        router = DynamicLoRARouter()
        ctrl = IntrinsicController(
            profile_registry=reg,
            tiered_store=store,
            lora_router=router,
            logit_synthesizer=LogitBiasSynthesizer(
                tokenizer_registry=tok_reg, profile_registry=reg
            ),
        )
        runtime = IntrinsicModelRuntime(
            controller=ctrl,
            profile_registry=reg,
            tokenizer_registry=tok_reg,
            tiered_store=store,
        )
        runtime.register_hf_model(model_id, model, tok)
        runtime.calibrate_model_projector(
            model_id,
            lambda texts: [[0.25, -0.5, 0.75, 0.1] for _ in texts],
            anchor_texts=["Melanie visited Rome", "Melanie prefers espresso", "Denver Seattle"],
            rank=2,
        )
        runtime.distill_model_lora(
            model_id,
            "tenant-test-lora",
            ["Melanie visited Rome in 2023"],
            rank=4,
            steps=4,
            tenant_id="tenant-test",
        )

        packet = _make_packet("Where did Melanie visit?", embed_dim=4)
        res = runtime.generate_hf(
            model_id,
            "Where did Melanie visit",
            packet,
            max_new_tokens=5,
            tenant_id="tenant-test",
        )
        assert len(res["generated_token_ids"]) == 5
        assert IntrinsicDepth.SYNAPTIC_KV.value in res["depths_applied"]
        assert IntrinsicDepth.ACTIVATION.value in res["depths_applied"]
        assert IntrinsicDepth.KNN_LM.value in res["depths_applied"]
        assert IntrinsicDepth.LOGIT.value in res["depths_applied"]
        assert IntrinsicDepth.WEIGHT_LORA.value in res["depths_applied"]

        # Provider request formatters
        oai_req = runtime.prepare_openai_chat_request(
            ctrl.compute_spec(packet, target_model="gpt-4o"),
            [{"role": "user", "content": "Hi"}],
            base_model="gpt-4o",
            system_prompt="Answer briefly.",
        )
        assert "logit_bias" in oai_req
        assert oai_req["messages"][0]["role"] == "system"

        ant_req = runtime.prepare_anthropic_messages_request(
            ctrl.compute_spec(packet, target_model="claude-sonnet-4-5"),
            [{"role": "user", "content": "Hi"}],
            model="claude-sonnet-4-5",
            system_prompt="Answer briefly.",
        )
        assert ant_req["system"][0]["cache_control"] == {"type": "ephemeral"}

        gem_req = runtime.prepare_gemini_generate_request(
            ctrl.compute_spec(packet, target_model="gemini-2.5-flash"),
            [{"role": "user", "parts": [{"text": "Hi"}]}],
            system_prompt="Answer briefly.",
        )
        assert "<synaptic_memory_kv_prefix>" in gem_req["system_instruction"]
