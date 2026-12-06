"""Multi-model ActiveCML intrinsic memory example (cloud profiles + white-box HF)."""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from typing import Any

import torch
from _shared import print_header
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from cml import EmbeddedCognitiveMemoryLayer, MemoryType, WriteBatchTurn

REPO_ROOT = Path(__file__).resolve().parents[1]

EXAMPLE_META = {
    "name": "active_cml_multimodel",
    "kind": "python",
    "summary": "Multi-model ActiveCML intrinsic memory across white-box HF (Qwen/Llama/GPT-2) and OpenAI/Anthropic/Gemini profiles.",
    "requires_api": False,
    "requires_api_key": False,
    "requires_base_url": False,
    "requires_admin_key": False,
    "requires_embedded": True,
    "requires_openai": False,
    "requires_anthropic": False,
    "interactive": False,
    "timeout_sec": 90,
}


class _DemoWordTokenizer:
    """Deterministic word-level tokenizer for tiny local white-box HF demos."""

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

    def _token_id(self, word: str) -> int:
        clean = word.strip(".,!?:;\n\t\"'()[]<>")
        if not clean:
            return self.unk_token_id
        if clean in self._word_to_id:
            return self._word_to_id[clean]
        digest = hashlib.sha256(clean.encode("utf-8")).digest()
        tid = 16 + (int.from_bytes(digest[:4], "little") % (self.vocab_size - 16))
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
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    model.eval()
    return model


def _tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(17)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=512,
            n_embd=64,
            n_layer=4,
            n_head=4,
            n_positions=256,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    model.eval()
    return model


async def main_async() -> int:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.intrinsic import IntrinsicController, IntrinsicModelRuntime, TieredIntrinsicStore

    print_header("ActiveCML Multi-Model Intrinsic Memory Demo")

    async with EmbeddedCognitiveMemoryLayer(db_path=":memory:") as memory:
        await memory.write(
            "User is strictly vegetarian and allergic to peanuts.",
            session_id="s1",
            memory_type=MemoryType.CONSTRAINT,
        )
        await memory.write_batch(
            [
                WriteBatchTurn(
                    content="User relocated from Boston to Zurich in October 2025.",
                    memory_type=MemoryType.STATE_TRANSITION,
                ),
                WriteBatchTurn(
                    content="Project Helios uses PostgreSQL 16 with pgvector and metric units.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                ),
            ],
            session_id="s1",
        )

        query = "Where does the user live now, and what dietary or database constraints apply?"
        read_res = await memory.read(query, response_format="llm_context", fast_mode=True)
        print(f"Embedded read returned {read_res.total_count} memories")

        # Obtain full MemoryPacket from the in-process orchestrator for intrinsic synthesis
        assert memory._orchestrator is not None
        packet = await memory._orchestrator.read(
            tenant_id=memory._config.tenant_id,
            query=query,
            max_results=10,
        )

        # 1. Model-targeted specs for cloud & vLLM profiles
        print_header("1. Cloud & vLLM IntrinsicInjectionSpec Synthesis")
        controller = IntrinsicController()

        spec_gpt4o = controller.compute_spec(packet, target_model="gpt-4o")
        openai_kwargs = spec_gpt4o.to_openai_extra_kwargs(base_model="gpt-4o")
        print(
            f"[gpt-4o] backend={spec_gpt4o.backend_kind} depths={spec_gpt4o.selected_depths} "
            f"logit_bias_keys={len(openai_kwargs.get('logit_bias', {}))} "
            f"prefix_hash={spec_gpt4o.synaptic_prefix_hash}"
        )

        spec_claude = controller.compute_spec(packet, target_model="claude-sonnet-4-5")
        claude_blocks = spec_claude.to_anthropic_system_blocks(
            base_system_prompt="Answer concisely."
        )
        print(
            f"[claude-sonnet-4-5] backend={spec_claude.backend_kind} "
            f"cache_format={spec_claude.provider_cache_format} "
            f"blocks={len(claude_blocks)} first_cache_control={claude_blocks[0].get('cache_control')}"
        )

        spec_gemini = controller.compute_spec(packet, target_model="gemini-2.5-flash")
        gemini_sys = spec_gemini.to_gemini_system_instruction(
            base_system_prompt="Answer concisely."
        )
        print(
            f"[gemini-2.5-flash] backend={spec_gemini.backend_kind} "
            f"cache_format={spec_gemini.provider_cache_format} "
            f"system_instruction_chars={len(gemini_sys)}"
        )

        spec_qwen_vllm = controller.compute_spec(packet, target_model="Qwen/Qwen3.5-9B")
        print(
            f"[Qwen/Qwen3.5-9B] backend={spec_qwen_vllm.backend_kind} "
            f"depths={spec_qwen_vllm.selected_depths} "
            f"skipped={spec_qwen_vllm.skipped_depths}"
        )

        # 2. White-box HF models: calibrate CrossSpaceProjector, distill LoRA, and 4-depth generate_hf
        print_header("2. White-Box HF 4-Depth Intrinsic Execution (Qwen2 & GPT-2)")
        runtime = IntrinsicModelRuntime(tiered_store=TieredIntrinsicStore())
        tokenizer = _DemoWordTokenizer(vocab_size=512)
        qwen_model = _tiny_qwen2()
        gpt2_model = _tiny_gpt2()

        emb_client = memory._orchestrator.hippocampal.embeddings
        loop = asyncio.get_running_loop()

        def _sync_embed_fn(texts: list[str]) -> list[list[float]]:
            async def _embed_all() -> list[list[float]]:
                if hasattr(emb_client, "embed_batch"):
                    res = await emb_client.embed_batch(texts)
                    return [list(getattr(r, "embedding", r)) for r in res]
                out: list[list[float]] = []
                for t in texts:
                    item = await emb_client.embed(t)
                    out.append(list(getattr(item, "embedding", item)))
                return out

            return asyncio.run_coroutine_threadsafe(_embed_all(), loop).result()

        distill_items: list[dict[str, str]] = [
            {"prompt": "Where does the user live?", "completion": "Zurich since October 2025."},
            {"prompt": "What diet constraint applies?", "completion": "vegetarian and no peanuts."},
        ]

        hf_targets: list[tuple[str, Any]] = [
            ("Qwen/tiny-qwen2-demo", qwen_model),
            ("openai-community/tiny-gpt2-demo", gpt2_model),
        ]
        for model_id, hf_model in hf_targets:
            profile = runtime.register_hf_model(model_id, hf_model, tokenizer)
            projector = await asyncio.to_thread(
                runtime.calibrate_model_projector,
                model_id,
                _sync_embed_fn,
                rank=16,
            )
            lora_metrics = runtime.distill_model_lora(
                model_id,
                adapter_id=f"tenant-{profile.family.value}",
                items=distill_items,
                rank=8,
                steps=8,
                lr=2e-3,
                tenant_id=memory._config.tenant_id,
            )
            gen_result = runtime.generate_hf(
                model_id,
                query,
                packet,
                max_new_tokens=6,
                tenant_id=memory._config.tenant_id,
            )
            print(
                f"[{model_id}] family={profile.family.value} "
                f"projector=({projector.embed_dim}->{projector.hidden_dim}, layers={sorted(projector.layers)}) "
                f"lora_loss={lora_metrics['initial_loss']:.4f}->{lora_metrics['final_loss']:.4f} "
                f"depths_applied={gen_result['depths_applied']}"
            )

    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
