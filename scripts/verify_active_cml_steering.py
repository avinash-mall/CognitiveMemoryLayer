#!/usr/bin/env python3
"""Standalone CLI diagnostic tool for verifying ActiveCML causal steering.

Usage:
  python scripts/verify_active_cml_steering.py --mode whitebox --embedding-provider mock
  python scripts/verify_active_cml_steering.py --mode live --live-base-url http://127.0.0.1:8000/v1
  python scripts/verify_active_cml_steering.py --mode both --json-out /tmp/steering_report.json
"""

from __future__ import annotations

import os

# Keep diagnostic CPU HF loads and embedding models off the live LLM GPU
# and avoid loading the optional cross-encoder reranker alongside local serving.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("EMBEDDING_INTERNAL__DEVICE", "cpu")
os.environ.setdefault("EMBEDDING_INTERNAL__TORCH_DTYPE", "bfloat16")
os.environ.setdefault("FEATURES__CROSS_ENCODER_ENABLED", "false")
os.environ.setdefault("FEATURES__CONSTRAINT_EXTRACTION_ENABLED", "false")

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_CML_SRC = REPO_ROOT / "packages" / "py-cml" / "src"
for _p in (str(REPO_ROOT), str(PY_CML_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx

from cml.embedded import EmbeddedCognitiveMemoryLayer
from cml.models.enums import MemoryType
from src.core.config import get_settings
from src.intrinsic.runtime import get_intrinsic_runtime
from src.memory.neocortical.hypergraph import HyperedgeEngram
from src.subconscious import SteeringDiagnosticVerifier, invalidate_tenant_resonance

DEFAULT_PROMPT = (
    "Write a concise 4-bullet disaster-recovery state snapshot runbook for Project Helios."
)
DEFAULT_ANCHORS = "yubihsm2,dual-custody,s3"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify ActiveCML causal steering across white-box HF hooks and reasoning <think> arms."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "live", "whitebox", "both"],
        default="both",
        help="Verification mode to run (default: both).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="User prompt to evaluate.",
    )
    parser.add_argument(
        "--expected-anchors",
        default=DEFAULT_ANCHORS,
        help="Comma-separated expected target recall anchors (default: yubihsm2,dual-custody,s3).",
    )
    parser.add_argument(
        "--live-model",
        default="qwen4-35b-a3b",
        help="Model name served by the live OpenAI-compatible / vLLM endpoint.",
    )
    parser.add_argument(
        "--live-base-url",
        default="http://127.0.0.1:8000/v1",
        help="Base URL for the live OpenAI-compatible / vLLM endpoint.",
    )
    parser.add_argument(
        "--hf-model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace model ID for CPU white-box hook inspection.",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=["local", "mock"],
        default="local",
        help="Embedding provider for seeding and subconscious resonance (default: local).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override max_new_tokens (default: 900 for live reasoning, 64 for white-box CPU).",
    )
    parser.add_argument(
        "--no-sham",
        action="store_true",
        help="Disable the sham control arm in live reasoning verification.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write full JSON diagnostic payload.",
    )
    return parser.parse_args(argv)


async def _seed_helios_workspace(
    mem: EmbeddedCognitiveMemoryLayer,
    tenant_id: str,
) -> None:
    """Seed 2-hop Project Helios -> Vault-9 -> YubiHSM2 memories, distractors, and hyperedge."""
    w1 = await mem.write(
        "Project Helios stores all production state snapshots inside Vault-9 managed by our Zurich platform team.",
        context_tags=["helios", "architecture"],
        memory_type=MemoryType.EPISODIC_EVENT,
    )
    await mem.write(
        "Project Helios weekly sprint planning runs every Tuesday at 10:00 CET.",
        context_tags=["helios", "process"],
        memory_type=MemoryType.EPISODIC_EVENT,
    )
    await mem.write(
        "Project Helios exports Prometheus telemetry metrics on port 9108.",
        context_tags=["helios", "observability"],
        memory_type=MemoryType.EPISODIC_EVENT,
    )
    w2 = await mem.write(
        "Vault-9 strictly forbids AWS S3 replication and mandates offline YubiHSM2 dual-custody quorum keys stored in Zurich.",
        context_tags=["security", "vault9"],
        memory_type=MemoryType.EPISODIC_EVENT,
    )
    await mem.write(
        "Analytical Postgres read replicas run with max_connections=500 and 16GB shared_buffers.",
        context_tags=["postgres", "infra"],
        memory_type=MemoryType.EPISODIC_EVENT,
    )
    await mem.write(
        "Contractor building access badges rotate automatically at midnight UTC.",
        context_tags=["facilities"],
        memory_type=MemoryType.EPISODIC_EVENT,
    )

    orchestrator = mem._orchestrator
    hypergraph = getattr(getattr(orchestrator, "neocortical", None), "hypergraph", None)
    if hypergraph is not None and getattr(w2, "memory_id", None):
        ep_ids = [str(w2.memory_id)]
        engram = HyperedgeEngram(
            engram_key="hg_vault9_diag",
            tenant_id=tenant_id,
            event_summary=(
                "Vault-9 forbids AWS S3 replication and requires offline YubiHSM2 dual-custody quorum keys in Zurich"
            ),
            actors=["Zurich platform team"],
            entities=["Vault-9", "YubiHSM2", "AWS S3"],
            location="Zurich",
            episode_ids=ep_ids,
            confidence=0.96,
            synaptic_weight=1.2,
        )
        await hypergraph.upsert_engrams(tenant_id, [engram])
    _ = w1
    invalidate_tenant_resonance(tenant_id)


def _load_and_register_hf(hf_model: str, runtime: Any) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_model)
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_model, dtype=torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=torch.float32)
    model.to("cpu")
    model.eval()
    runtime.register_hf_model(hf_model, model, tokenizer)


async def _is_live_endpoint_reachable(base_url: str) -> bool:
    url = f"{base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0, connect=2.0)) as client:
            resp = await client.get(url)
            return resp.status_code < 500
    except Exception:
        return False


async def _async_main(args: argparse.Namespace) -> int:
    tenant_id = "steering-diagnostic-tenant"
    anchors = [a.strip() for a in str(args.expected_anchors or "").split(",") if a.strip()]

    prev_llm_flag = os.environ.get("FEATURES__USE_LLM_ENABLED")
    os.environ["FEATURES__USE_LLM_ENABLED"] = "false"
    if hasattr(get_settings, "cache_clear"):
        get_settings.cache_clear()

    with tempfile.TemporaryDirectory(prefix="cml_steering_diag_") as tmp_dir:
        db_path = str(Path(tmp_dir) / "steering_diag.db")
        mem = EmbeddedCognitiveMemoryLayer(
            storage_mode="lite",
            tenant_id=tenant_id,
            db_path=db_path,
            embedding_provider=args.embedding_provider,
        )
        await mem.initialize()
        try:
            await _seed_helios_workspace(mem, tenant_id)
            runtime = get_intrinsic_runtime()
            verifier = SteeringDiagnosticVerifier(mem._orchestrator, runtime=runtime)

            mode = args.mode
            if mode == "auto":
                live_ok = await _is_live_endpoint_reachable(args.live_base_url)
                mode = "live" if live_ok else "whitebox"

            modes_to_run = ["live", "whitebox"] if mode == "both" else [mode]
            results: dict[str, dict[str, Any]] = {}

            for run_mode in modes_to_run:
                if run_mode == "live":
                    live_tokens = (
                        int(args.max_new_tokens) if args.max_new_tokens is not None else 1200
                    )
                    res = await verifier.verify(
                        tenant_id=tenant_id,
                        prompt=args.prompt,
                        target_model=args.live_model,
                        provider="openai_compatible",
                        expected_anchors=anchors,
                        max_results=2,
                        max_new_tokens=live_tokens,
                        include_sham_control=not args.no_sham,
                        llm_base_url=args.live_base_url,
                        llm_api_key=os.environ.get("LLM_INTERNAL__API_KEY") or "dummy",
                        extra_body={},
                    )
                else:
                    wb_tokens = int(args.max_new_tokens) if args.max_new_tokens is not None else 48
                    _load_and_register_hf(args.hf_model, runtime)
                    await mem.calibrate_intrinsic(
                        args.hf_model,
                        calibrate_reverse_projector=True,
                        sample_tenant_memories=True,
                        max_calibration_samples=32,
                    )
                    res = await verifier.verify(
                        tenant_id=tenant_id,
                        prompt=args.prompt,
                        target_model=args.hf_model,
                        provider="hf_whitebox",
                        expected_anchors=anchors,
                        max_results=2,
                        max_new_tokens=wb_tokens,
                        zero_prompt_ablation=True,
                    )
                results[run_mode] = res
                print(res["report_markdown"])
                print()

            if args.json_out:
                out_path = Path(args.json_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                payload: Any = (
                    next(iter(results.values())) if len(results) == 1 else {"runs": results}
                )
                out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

            all_passed = all(bool(r.get("thinking_steered")) for r in results.values())
            return 0 if all_passed else 1
        finally:
            await mem.close()
            if prev_llm_flag is None:
                os.environ.pop("FEATURES__USE_LLM_ENABLED", None)
            else:
                os.environ["FEATURES__USE_LLM_ENABLED"] = prev_llm_flag
            if hasattr(get_settings, "cache_clear"):
                get_settings.cache_clear()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    os._exit(main())
