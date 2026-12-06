#!/usr/bin/env python3
"""Calibrate a Multi-Model ActiveCML CrossSpaceProjector (and optional LoRA adapter).

Examples:
  # Offline synthetic verification (<1s, zero model downloads)
  EMBEDDING_INTERNAL__PROVIDER=mock python scripts/calibrate_active_cml.py --synthetic-demo

  # Live HuggingFace model calibration
  python scripts/calibrate_active_cml.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --output-dir .cache/cml_intrinsic \
    --rank 32
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.intrinsic import CrossSpaceProjector, IntrinsicLoRAManager, TieredIntrinsicStore


class _SyntheticTokenizer:
    """Fast deterministic word-level tokenizer for --synthetic-demo."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]
        self._id_to_word: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>"}

    def _token_id(self, word: str) -> int:
        clean = word.strip(".,!?:;\n\t")
        if not clean:
            return self.unk_token_id
        digest = hashlib.sha256(clean.encode("utf-8")).digest()
        tid = 16 + (int.from_bytes(digest[:4], "little") % (self.vocab_size - 16))
        self._id_to_word.setdefault(tid, clean)
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [self._token_id(tok) for tok in text.split() if tok.strip()]
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in token_ids:
            t = int(tid)
            if skip_special_tokens and t in self.all_special_ids:
                continue
            out.append(self._id_to_word.get(t, f"tok{t}"))
        return " ".join(out)


def _synthetic_embed_fn(dim: int = 64):
    import numpy as np

    def _embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            v = rng.normal(size=dim).astype(np.float32)
            norm = float(np.linalg.norm(v))
            if norm > 1e-8:
                v = v / norm
            vecs.append(v.tolist())
        return vecs

    return _embed


def _build_synthetic_qwen() -> tuple[Any, _SyntheticTokenizer]:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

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
    return model, _SyntheticTokenizer(vocab_size=512)


def _load_real_embed_fn():
    from src.utils.embeddings import get_embedding_client

    client = get_embedding_client()

    def _embed(texts: list[str]) -> list[list[float]]:
        async def _run() -> list[list[float]]:
            if hasattr(client, "embed_batch"):
                res = await client.embed_batch(texts)
                return [list(getattr(r, "embedding", r)) for r in res]
            out: list[list[float]] = []
            for t in texts:
                item = await client.embed(t)
                out.append(list(getattr(item, "embedding", item)))
            return out

        return asyncio.run(_run())

    return _embed


def _load_anchor_texts(anchor_file: Path | None) -> list[str] | None:
    if anchor_file is None:
        return None
    raw = anchor_file.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    if anchor_file.suffix.lower() == ".json":
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    return [line.strip() for line in raw.splitlines() if line.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calibrate a CrossSpaceProjector (and optional LoRA adapter) for ActiveCML."
    )
    p.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace CausalLM model ID or local path",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/cml_intrinsic"),
        help="Directory for TieredIntrinsicStore cold persistence",
    )
    p.add_argument("--rank", type=int, default=32, help="Truncated SVD projector rank")
    p.add_argument("--reg", type=float, default=1.0, help="Ridge regularization lambda")
    p.add_argument(
        "--anchor-file",
        type=Path,
        default=None,
        help="Optional newline-delimited or JSON list of calibration anchor texts",
    )
    p.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run offline using an in-memory tiny Qwen2ForCausalLM + mock embeddings",
    )
    p.add_argument(
        "--distill-lora",
        action="store_true",
        help="Also run micro-sleep LoRA distillation and export a PEFT adapter directory",
    )
    p.add_argument("--adapter-id", type=str, default="default-calibrated-lora")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-steps", type=int, default=10)
    p.add_argument("--device", type=str, default="auto", help="Device map / torch device")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    anchor_texts = _load_anchor_texts(args.anchor_file)

    if args.synthetic_demo:
        model_id = (
            args.model if args.model != "Qwen/Qwen2.5-0.5B-Instruct" else "synthetic/tiny-qwen2"
        )
        model, tokenizer = _build_synthetic_qwen()
        embed_fn = _synthetic_embed_fn(dim=64)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = args.model
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_kwargs: dict[str, Any] = {}
        if args.device != "auto":
            load_kwargs["device_map"] = args.device
        elif torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        model.eval()
        embed_fn = _load_real_embed_fn()

    projector = CrossSpaceProjector.fit_from_model(
        model,
        tokenizer,
        embed_fn,
        model_id=model_id,
        anchor_texts=anchor_texts,
        rank=args.rank,
        reg=args.reg,
    )

    store = TieredIntrinsicStore(cache_dir=output_dir)
    store.register_projector(model_id, projector, persist=True)
    saved_path = store._projector_path(model_id)

    summary: dict[str, Any] = {
        "model_id": projector.model_id,
        "embed_dim": projector.embed_dim,
        "hidden_dim": projector.hidden_dim,
        "layers": sorted(projector.layers.keys()),
        "rank": args.rank,
        "saved_path": str(saved_path) if saved_path is not None else None,
        "synthetic_demo": bool(args.synthetic_demo),
    }

    if args.distill_lora:
        distill_items = anchor_texts or [
            "User is strictly vegetarian and allergic to peanuts.",
            "Primary database uses PostgreSQL 16 with pgvector HNSW.",
            "Project Helios targets Q3 2026 launch with metric units.",
        ]
        lora_mgr = IntrinsicLoRAManager()
        metrics = lora_mgr.distill_memories(
            model,
            tokenizer,
            distill_items,
            adapter_id=args.adapter_id,
            rank=args.lora_rank,
            steps=args.lora_steps,
        )
        peft_dir = IntrinsicLoRAManager.save_peft_adapter(
            model,
            args.adapter_id,
            output_dir / "lora" / args.adapter_id,
        )
        summary["lora"] = {**metrics, "peft_dir": str(peft_dir)}

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
