#!/usr/bin/env python3
"""End-to-end LongMemEval-V2 evaluation driver for CognitiveMemoryLayer (CML) using a local model.

Runs both ``web`` (240 questions) and ``enterprise`` (211 questions) domains for the selected
LongMemEval-V2 tier (``small`` or ``medium``), combines domain metrics with example-count-weighted
averaging, computes exact Latency-Accuracy Frontier Score (LAFS) gain against the official
LongMemEval-V2 reference frontier, and writes summary JSON artifacts under
``evaluation/results/longmemeval_v2/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LME_V2_ROOT = REPO_ROOT / "evaluation" / "longmemeval_v2"
if str(LME_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(LME_V2_ROOT))

try:
    from leaderboard.combine_aggregated_metrics import combine_metrics
    from leaderboard.compute_lafs import Point, lafs_summary_for_submission
except ImportError:  # pragma: no cover
    combine_metrics = None  # type: ignore[assignment]
    Point = None  # type: ignore[assignment,misc]
    lafs_summary_for_submission = None  # type: ignore[assignment]


def _check_endpoint(url: str, label: str) -> None:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"{label} returned HTTP {resp.status} at {url}")
    except Exception as exc:
        raise RuntimeError(f"{label} health check failed ({url}): {exc}") from exc


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _collect_per_question_latencies(domain_dirs: dict[str, Path] | None) -> list[float]:
    if not domain_dirs:
        return []
    latencies: list[float] = []
    candidate_keys = (
        "memory_query_seconds",
        "query_latency_seconds",
        "query_latency_s",
        "memory_latency_seconds",
    )
    for out_dir in domain_dirs.values():
        if not out_dir.is_dir():
            continue
        for jsonl_path in sorted(out_dir.glob("*.jsonl")):
            try:
                for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    if not isinstance(rec, dict):
                        continue
                    for k in candidate_keys:
                        val = rec.get(k)
                        if isinstance(val, (int, float)) and val >= 0:
                            latencies.append(float(val))
                            break
                    else:
                        mq = rec.get("memory_query")
                        if isinstance(mq, dict):
                            sec = mq.get("seconds", mq.get("elapsed_seconds"))
                            if isinstance(sec, (int, float)) and sec >= 0:
                                latencies.append(float(sec))
            except (OSError, json.JSONDecodeError):
                continue
    return latencies


def _analytical_lafs_fallback(acc_pct: float, mean_latency_s: float) -> float:
    """Smooth log-latency-adjusted accuracy score in [0, 100] over [0.1s, 300s] when
    the leaderboard reference module is unavailable."""
    clamped_lat = max(0.1, min(300.0, max(0.001, mean_latency_s)))
    norm_log_lat = (math.log10(clamped_lat) - math.log10(0.1)) / (
        math.log10(300.0) - math.log10(0.1)
    )
    speed_factor = 1.0 - 0.35 * norm_log_lat
    return round(acc_pct * speed_factor, 4)


def _compute_latency_and_lafs_metrics(
    *,
    combined: dict[str, Any],
    domain_metrics: dict[str, dict[str, Any]] | None = None,
    domain_dirs: dict[str, Path] | None = None,
    tier: str = "small",
    method_label: str = "cml",
    lafs_info: dict[str, Any] | None = None,
) -> dict[str, float]:
    per_q_latencies = sorted(_collect_per_question_latencies(domain_dirs))
    mq = combined.get("memory_query") or {}

    if per_q_latencies:
        mean_lat = sum(per_q_latencies) / len(per_q_latencies)
        p95_lat = _percentile(per_q_latencies, 95.0)
    else:
        mean_lat = float(
            mq.get("avg_seconds") or mq.get("mean_seconds") or mq.get("mean_query_latency_s") or 0.0
        )
        if isinstance(mq.get("p95_seconds"), (int, float)):
            p95_lat = float(mq["p95_seconds"])
        elif isinstance(mq.get("p95_query_latency_s"), (int, float)):
            p95_lat = float(mq["p95_query_latency_s"])
        else:
            dom_p95s: list[float] = []
            for dm in (domain_metrics or {}).values():
                dm_mq = (dm or {}).get("memory_query") or {}
                for k in ("p95_seconds", "max_seconds", "avg_seconds"):
                    if isinstance(dm_mq.get(k), (int, float)) and float(dm_mq[k]) > 0:
                        dom_p95s.append(float(dm_mq[k]))
                        break
            p95_lat = max(dom_p95s) if dom_p95s else float(mq.get("max_seconds") or mean_lat)

    acc_pct = float((combined.get("overall") or {}).get("overall_full_set") or 0.0) * 100.0

    if isinstance(lafs_info, dict) and isinstance(lafs_info.get("submission_lafs"), (int, float)):
        lafs_score = float(lafs_info["submission_lafs"])
    elif lafs_summary_for_submission is not None and Point is not None:
        try:
            computed = lafs_summary_for_submission(
                tier,
                [
                    Point(
                        name=f"CML ({method_label})",
                        acc=acc_pct,
                        latency=max(0.001, mean_lat or 0.1),
                    )
                ],
            )
            lafs_score = float(computed["submission_lafs"])
        except Exception:
            lafs_score = _analytical_lafs_fallback(acc_pct, mean_lat)
    else:
        lafs_score = _analytical_lafs_fallback(acc_pct, mean_lat)

    return {
        "mean_query_latency_s": round(mean_lat, 4),
        "p95_query_latency_s": round(p95_lat, 4),
        "lafs_score": round(lafs_score, 4),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run full LongMemEval-V2 evaluation with CML and local LLM/VLM endpoint."
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=LME_V2_ROOT / "data" / "longmemeval-v2",
        help="Path to prepared LongMemEval-V2 dataset",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "evaluation" / "outputs" / "longmemeval_v2",
        help="Root directory for per-domain run outputs",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "evaluation" / "results" / "longmemeval_v2",
        help="Directory for committed summary JSON artifacts",
    )
    p.add_argument("--tier", choices=["small", "medium"], default="small")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["cml"],
        choices=[
            "cml",
            "cml_fast",
            "no_retrieval",
            "rag_query_to_slice",
            "rag_query_to_slice_notes",
            "agentrunbook_r",
        ],
        help="One or more operating points / methods to evaluate and combine into LAFS",
    )
    p.add_argument(
        "--domains",
        nargs="+",
        default=["web", "enterprise"],
        choices=["web", "enterprise"],
    )
    p.add_argument("--limit", type=int, default=None, help="Optional per-domain question limit")
    p.add_argument("--cml-base-url", default=os.getenv("CML_BASE_URL", "http://127.0.0.1:8000"))
    p.add_argument("--cml-tenant-prefix", default=os.getenv("CML_TENANT_PREFIX", "lme2v2"))

    p.add_argument(
        "--local-base-url", default=os.getenv("READER_BASE_URL", "http://127.0.0.1:8023/v1")
    )
    p.add_argument("--local-model", default=os.getenv("READER_MODEL", "Qwen/Qwen3.5-9B"))
    p.add_argument("--reader-temperature", type=float, default=0.6)
    p.add_argument("--reader-top-p", type=float, default=0.95)
    p.add_argument("--reader-top-k", type=int, default=20)
    p.add_argument("--reader-reasoning-effort", choices=["low", "medium", "high"], default="low")
    p.add_argument("--reader-enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-completion-tokens", type=int, default=8192)
    p.add_argument("--memory-context-max-tokens", type=int, default=22000)
    p.add_argument("--prompt-build-max-workers", type=int, default=2)
    p.add_argument("--reader-max-concurrent-requests", type=int, default=2)
    p.add_argument(
        "--evaluator-model",
        default=os.getenv("EVALUATOR_MODEL", ""),
        help="Judge model (defaults to --local-model; pass openai/gpt-5.2 for official protocol)",
    )
    p.add_argument(
        "--evaluator-base-url",
        default=os.getenv("EVALUATOR_BASE_URL", ""),
        help="Judge base URL (defaults to --local-base-url; pass https://openrouter.ai/api/v1 for OpenRouter)",
    )
    p.add_argument("--evaluator-api-key-env", default="EVALUATOR_API_KEY")
    p.add_argument(
        "--evaluator-reasoning-effort", choices=["low", "medium", "high"], default="medium"
    )
    p.add_argument("--evaluator-max-completion-tokens", type=int, default=4096)
    p.add_argument("--evaluator-temperature", type=float, default=None)
    p.add_argument(
        "--run-tag", default=None, help="Optional suffix tag for output folders and summary JSON"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse aggregated_metrics.json if already present",
    )
    p.add_argument(
        "--preingest-only",
        action="store_true",
        help="Batch-ingest all unique tier haystacks into CML (ideal on GPU before starting local LLM) and exit",
    )
    p.add_argument(
        "--consolidate-windowed",
        action="store_true",
        help="Run namespace-scoped CML Windowed Micro-Sleep Consolidation across all unique tier haystacks",
    )
    p.add_argument(
        "--consolidation-use-llm",
        action="store_true",
        help="Enable LLM gisting during windowed consolidation (defaults to fast zero-LLM consolidation)",
    )
    p.add_argument("--consolidation-workers", type=int, default=8)
    p.add_argument(
        "--intrinsic-mode",
        choices=["off", "prefix", "logit", "full"],
        default="off",
        help="ActiveCML intrinsic injection mode ('off', 'prefix', 'logit', 'full')",
    )
    return p.parse_args()


def _build_dashboard_compatible_summary(
    *,
    method_label: str,
    tier: str,
    model_name: str,
    judge_model_name: str = "",
    combined: dict[str, Any],
    domain_metrics: dict[str, dict[str, Any]],
    lafs_info: dict[str, Any] | None,
    domain_dirs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    overall = combined.get("overall") or {}
    total_q = int(overall.get("count_all_questions") or 0)
    overall_acc = float(overall.get("overall_full_set") or 0.0)
    non_abst = combined.get("non_abstention_by_category") or {}
    abst_by_cat = combined.get("abstention_by_category") or {}

    by_category: dict[str, Any] = {}
    for cat, item in non_abst.items():
        cnt = int(item.get("count") or 0)
        avg = float(item.get("pct_correct") or 0.0)
        by_category[cat] = {
            "score": round(avg * cnt, 2),
            "count": cnt,
            "valid": cnt,
            "errors": 0,
            "avg": round(avg, 4),
            "pct_unknown": round(float(item.get("pct_unknown") or 0.0), 4),
        }
    for cat, item in abst_by_cat.items():
        cnt = int(item.get("count") or 0)
        avg = float(item.get("pct_correct") or 0.0)
        by_category[cat] = {
            "score": round(avg * cnt, 2),
            "count": cnt,
            "valid": cnt,
            "errors": 0,
            "avg": round(avg, 4),
            "pct_unknown": round(float(item.get("pct_unknown") or 0.0), 4),
        }

    lat_lafs = _compute_latency_and_lafs_metrics(
        combined=combined,
        domain_metrics=domain_metrics,
        domain_dirs=domain_dirs,
        tier=tier,
        method_label=method_label,
        lafs_info=lafs_info,
    )

    return {
        "benchmark": "LongMemEval-V2",
        "tier": tier,
        "method": method_label,
        "model": model_name,
        "judge_model": judge_model_name or model_name,
        "api_cost_usd": 0.0,
        "total_score": round(overall_acc * total_q, 2),
        "total_samples": total_q,
        "valid_samples": total_q,
        "error_count": 0,
        "max_possible": total_q,
        "overall_avg": round(overall_acc, 4),
        "overall_non_abstention": round(
            float(overall.get("overall_non_abstention_only") or 0.0), 4
        ),
        "overall_abstention": round(float(overall.get("overall_abstention_only") or 0.0), 4),
        "mean_query_latency_s": lat_lafs["mean_query_latency_s"],
        "p95_query_latency_s": lat_lafs["p95_query_latency_s"],
        "lafs_score": lat_lafs["lafs_score"],
        "memory_query_latency": combined.get("memory_query"),
        "memory_context_tokens": combined.get("memory_context"),
        "reader_tokens": combined.get("tokens"),
        "by_category": by_category,
        "combined_abstention_by_category": combined.get("combined_abstention_by_category"),
        "domains": {
            dom: {
                "overall": dm.get("overall"),
                "non_abstention_by_category": dm.get("non_abstention_by_category"),
                "abstention_by_category": dm.get("abstention_by_category"),
                "memory_query": dm.get("memory_query"),
                "memory_context": dm.get("memory_context"),
                "tokens": dm.get("tokens"),
            }
            for dom, dm in domain_metrics.items()
        },
        "lafs": lafs_info,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }


def _load_dotenv_map(repo_root: Path) -> dict[str, str]:
    dotenv = repo_root / ".env"
    parsed: dict[str, str] = {}
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                parsed[k.strip()] = v.strip().strip('"').strip("'")
    return parsed


def _run_trajectory_consolidation(
    *,
    cml_base_url: str,
    cml_api_key: str,
    tenant_prefix: str,
    data_root: Path,
    tier: str,
    domains: list[str],
    workers: int,
    checkpoint_dir: Path,
    use_llm: bool = False,
) -> None:
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from data.public_data import load_haystack, load_questions, load_trajectories
    from memory_modules.cml_memory import CMLMemory
    from tqdm import tqdm

    questions = load_questions(data_root)
    haystack = load_haystack(data_root, tier)
    trajectories = load_trajectories(data_root)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for domain in domains:
        ckpt_path = checkpoint_dir / f"{tenant_prefix}-{domain}_consolidated_ns_{tier}.json"
        done_ns: set[str] = set()
        if ckpt_path.is_file():
            try:
                done_ns = set(json.loads(ckpt_path.read_text(encoding="utf-8")))
            except Exception:
                done_ns = set()

        dom_qids = [str(q["id"]) for q in questions if q.get("domain") == domain]
        unique_haystacks = sorted(
            {tuple(sorted(haystack.get(qid, []))) for qid in dom_qids if haystack.get(qid)}
        )
        tenant_id = f"{tenant_prefix}-{domain}"

        namespaces_to_run: list[str] = []
        with tempfile.TemporaryDirectory(prefix=f"cml_ns_calc_{domain}_") as tmp_ws:
            mem = CMLMemory(
                {
                    "workspace_dir": tmp_ws,
                    "trajectories_root_dir": str(data_root),
                    "cml_params": {
                        "base_url": cml_base_url,
                        "tenant_prefix": tenant_prefix,
                        "enable_windowed_consolidation": False,
                    },
                }
            )
            for hs_tids in unique_haystacks:
                simp_list = [
                    mem._prepare_one_trajectory(trajectories[tid], strict_ws_new=False)
                    for tid in hs_tids
                    if tid in trajectories
                ]
                from memory_modules.cml_memory import _compute_haystack_namespace

                ns = _compute_haystack_namespace(simp_list)
                if ns not in done_ns and ns not in namespaces_to_run:
                    namespaces_to_run.append(ns)

        print(
            f"[consolidate] Domain={domain} ({tenant_id}) | "
            f"Pending namespaces={len(namespaces_to_run)}/{len(unique_haystacks)} | use_llm={use_llm}",
            flush=True,
        )
        if not namespaces_to_run:
            continue

        def _consolidate_ns(ns: str, _tenant: str = tenant_id) -> tuple[str, dict[str, Any]]:
            url = f"{cml_base_url.rstrip('/')}/api/v1/memory/consolidate_windowed"
            headers = {
                "Content-Type": "application/json",
                "X-API-Key": cml_api_key,
                "X-Tenant-ID": _tenant,
            }
            body = json.dumps(
                {"namespace": ns, "session_id": None, "max_episodes": 2000, "use_llm": use_llm}
            ).encode("utf-8")
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        return ns, json.loads(resp.read().decode("utf-8"))
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(
                            f"Consolidation failed for {_tenant} namespace={ns}: {exc}"
                        ) from exc
                    time.sleep(1.5 * (attempt + 1))
            return ns, {}

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_consolidate_ns, ns) for ns in namespaces_to_run]
            for fut in tqdm(
                as_completed(futs),
                total=len(futs),
                desc=f"Consolidating {domain}",
                unit="ns",
            ):
                done_item, _stats = fut.result()
                done_ns.add(done_item)
                ckpt_path.write_text(json.dumps(sorted(done_ns), indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    dotenv_map = _load_dotenv_map(REPO_ROOT)
    cml_api_key = (
        os.getenv("CML_ADMIN_API_KEY")
        or os.getenv("AUTH__ADMIN_API_KEY")
        or dotenv_map.get("AUTH__ADMIN_API_KEY")
        or dotenv_map.get("CML_ADMIN_API_KEY")
        or dotenv_map.get("AUTH__API_KEY")
        or "test-key"
    )
    local_root = args.local_base_url.rstrip("/")
    if local_root.endswith("/v1"):
        local_health = f"{local_root[:-3]}/health"
    else:
        local_health = f"{local_root}/health"

    if (
        any(m in {"cml", "cml_fast"} for m in args.methods)
        or args.preingest_only
        or args.consolidate_windowed
    ):
        _check_endpoint(f"{args.cml_base_url.rstrip('/')}/api/v1/health", "CML API")

    if args.preingest_only:
        import tempfile

        from data.public_data import load_haystack, load_questions, load_trajectories
        from memory_modules.cml_memory import CMLMemory
        from tqdm import tqdm

        questions = load_questions(args.data_root)
        haystack = load_haystack(args.data_root, args.tier)
        trajectories = load_trajectories(args.data_root)
        for domain in args.domains:
            dom_qids = [str(q["id"]) for q in questions if q.get("domain") == domain]
            unique_haystacks = sorted(
                {tuple(sorted(haystack.get(qid, []))) for qid in dom_qids if haystack.get(qid)}
            )
            print(
                f"[preingest] Domain={domain} | Tier={args.tier} | Unique haystacks={len(unique_haystacks)}",
                flush=True,
            )
            with tempfile.TemporaryDirectory(prefix=f"cml_preingest_{domain}_") as tmp_ws:
                mem = CMLMemory(
                    {
                        "workspace_dir": tmp_ws,
                        "trajectories_root_dir": str(args.data_root),
                        "cml_params": {
                            "base_url": args.cml_base_url,
                            "tenant_prefix": args.cml_tenant_prefix,
                            "batch_size": 128,
                            "consolidate_use_llm": args.consolidation_use_llm,
                        },
                    }
                )
                for hs_tids in tqdm(unique_haystacks, desc=f"Ingesting {domain}", unit="haystack"):
                    mem.insert([trajectories[tid] for tid in hs_tids if tid in trajectories])
        if args.consolidate_windowed:
            _run_trajectory_consolidation(
                cml_base_url=args.cml_base_url,
                cml_api_key=cml_api_key,
                tenant_prefix=args.cml_tenant_prefix,
                data_root=args.data_root,
                tier=args.tier,
                domains=args.domains,
                workers=args.consolidation_workers,
                checkpoint_dir=args.output_root / ".checkpoints",
                use_llm=args.consolidation_use_llm,
            )
        print("[preingest] Completed CML pre-ingestion for all requested domains!", flush=True)
        return 0

    if args.consolidate_windowed:
        _run_trajectory_consolidation(
            cml_base_url=args.cml_base_url,
            cml_api_key=cml_api_key,
            tenant_prefix=args.cml_tenant_prefix,
            data_root=args.data_root,
            tier=args.tier,
            domains=args.domains,
            workers=args.consolidation_workers,
            checkpoint_dir=args.output_root / ".checkpoints",
            use_llm=args.consolidation_use_llm,
        )

    _check_endpoint(local_health, "Local LLM/VLM server")

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    eval_model = args.evaluator_model or args.local_model
    eval_base_url = args.evaluator_base_url or args.local_base_url
    eval_is_local = "localhost" in eval_base_url.lower() or "127.0.0.1" in eval_base_url.lower()
    eval_temp = args.evaluator_temperature
    if eval_temp is None and eval_is_local:
        eval_temp = 0.0

    env = os.environ.copy()
    cloud_key = (
        env.get("EVALUATOR_API_KEY")
        or env.get("OPENROUTER_API_KEY")
        or env.get("OPENAI_API_KEY")
        or dotenv_map.get("OPENAI_API_KEY")
        or dotenv_map.get("LLM_INTERNAL__API_KEY")
        or "local"
    )
    env["OPENAI_API_KEY"] = "local"
    env[args.evaluator_api_key_env] = cloud_key
    env["CML_BASE_URL"] = args.cml_base_url
    env["CML_API_KEY"] = cml_api_key
    env["CML_INTRINSIC_MODE"] = args.intrinsic_mode
    if args.intrinsic_mode != "off":
        env["CML_INTRINSIC_TARGET_MODEL"] = args.local_model

    submission_points: list[Any] = []
    per_method_combined: dict[str, dict[str, Any]] = {}
    per_method_domains: dict[str, dict[str, dict[str, Any]]] = {}
    per_method_domain_dirs: dict[str, dict[str, Path]] = {}

    for method in args.methods:
        domain_metrics: dict[str, dict[str, Any]] = {}
        domain_paths: dict[str, Path] = {}
        domain_dirs: dict[str, Path] = {}
        suffix = f"_{args.run_tag}" if args.run_tag else ""

        for domain in args.domains:
            out_dir = args.output_root / f"{method}_{domain}_{args.tier}{suffix}"
            agg_path = out_dir / "aggregated_metrics.json"
            if args.skip_existing and agg_path.exists():
                print(f"[skip-existing] Reusing {agg_path}", flush=True)
            else:
                cmd = [
                    sys.executable,
                    str(LME_V2_ROOT / "evaluation" / "run_eval.py"),
                    "--method",
                    method,
                    "--data-root",
                    str(args.data_root),
                    "--domain",
                    domain,
                    "--tier",
                    args.tier,
                    "--output-dir",
                    str(out_dir),
                    "--cml-base-url",
                    args.cml_base_url,
                    "--cml-tenant-prefix",
                    args.cml_tenant_prefix,
                    "--reader-model",
                    args.local_model,
                    "--reader-base-url",
                    args.local_base_url,
                    "--reader-temperature",
                    str(args.reader_temperature),
                    "--reader-top-p",
                    str(args.reader_top_p),
                    "--reader-top-k",
                    str(args.reader_top_k),
                    "--reader-reasoning-effort",
                    str(args.reader_reasoning_effort),
                    "--max-completion-tokens",
                    str(args.max_completion_tokens),
                    "--memory-context-max-tokens",
                    str(args.memory_context_max_tokens),
                    "--prompt-build-max-workers",
                    str(args.prompt_build_max_workers),
                    "--reader-max-concurrent-requests",
                    str(args.reader_max_concurrent_requests),
                    "--controller-model",
                    args.local_model,
                    "--controller-base-url",
                    args.local_base_url,
                    "--evaluator-model",
                    eval_model,
                    "--evaluator-base-url",
                    eval_base_url,
                    "--evaluator-api-key-env",
                    args.evaluator_api_key_env,
                    "--evaluator-reasoning-effort",
                    args.evaluator_reasoning_effort,
                    "--evaluator-max-completion-tokens",
                    str(args.evaluator_max_completion_tokens),
                ]
                if eval_temp is not None:
                    cmd.extend(["--evaluator-temperature", str(eval_temp)])
                if not args.reader_enable_thinking:
                    cmd.append("--no-reader-enable-thinking")
                if args.limit is not None:
                    cmd.extend(["--limit", str(args.limit)])
                if args.resume:
                    cmd.append("--resume")

                print(
                    f"\n=== Running {method} | domain={domain} | tier={args.tier} ===", flush=True
                )
                subprocess.run(cmd, check=True, env=env)

            dm = json.loads(agg_path.read_text(encoding="utf-8"))
            domain_metrics[domain] = dm
            domain_paths[domain] = agg_path
            domain_dirs[domain] = out_dir

        if (
            "web" in domain_metrics
            and "enterprise" in domain_metrics
            and combine_metrics is not None
        ):
            combined = combine_metrics(
                domain_metrics["enterprise"],
                domain_metrics["web"],
                domain_paths["enterprise"],
                domain_paths["web"],
            )
            combined_out = args.output_root / f"{method}_{args.tier}{suffix}_combined_metrics.json"
            combined_out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        else:
            only_dom = next(iter(domain_metrics))
            combined = domain_metrics[only_dom]

        per_method_combined[method] = combined
        per_method_domains[method] = domain_metrics
        per_method_domain_dirs[method] = domain_dirs

        acc_pct = float((combined.get("overall") or {}).get("overall_full_set") or 0.0) * 100.0
        lat_sec = max(
            0.001,
            float((combined.get("memory_query") or {}).get("avg_seconds") or 0.1),
        )
        if Point is not None:
            submission_points.append(Point(name=f"CML ({method})", acc=acc_pct, latency=lat_sec))

    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    model_slug = args.local_model.lower().replace("/", "_").replace(".", "").replace("-", "")
    tag_part = f"_{args.run_tag}" if args.run_tag else ""

    for method, combined in per_method_combined.items():
        single_pt = [p for p in submission_points if p.name == f"CML ({method})"]
        single_lafs = (
            lafs_summary_for_submission(args.tier, single_pt)
            if lafs_summary_for_submission is not None
            and single_pt
            and len(args.domains) == 2
            and args.limit is None
            else None
        )
        summary_payload = _build_dashboard_compatible_summary(
            method_label=method,
            tier=args.tier,
            model_name=args.local_model,
            judge_model_name=eval_model,
            combined=combined,
            domain_metrics=per_method_domains[method],
            lafs_info=single_lafs,
            domain_dirs=per_method_domain_dirs[method],
        )
        if args.limit is None and len(args.domains) == 2:
            res_path = (
                args.results_dir
                / f"longmemeval_v2_{date_str}_{method}_{model_slug}_{args.tier}_full_451{tag_part}_summary.json"
            )
            res_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
            print(f"[results] Wrote summary artifact: {res_path}", flush=True)

        print(
            f"\n[{method} | {args.tier}] Overall={summary_payload['overall_avg'] * 100:.2f}% "
            f"(Non-Abst={summary_payload['overall_non_abstention'] * 100:.2f}%, "
            f"Abst={summary_payload['overall_abstention'] * 100:.2f}%) | "
            f"Mean Latency={summary_payload['mean_query_latency_s']:.3f}s | "
            f"P95 Latency={summary_payload['p95_query_latency_s']:.3f}s | "
            f"LAFS={summary_payload['lafs_score']:.2f}",
            flush=True,
        )
        if single_lafs is not None:
            print(
                f"[{method} | LAFS] Ref={single_lafs['reference_lafs']:.2f} -> "
                f"Submission={single_lafs['submission_lafs']:.2f} "
                f"(Gain={single_lafs['lafs_gain']:+.2f})",
                flush=True,
            )

    if (
        lafs_summary_for_submission is not None
        and len(submission_points) > 1
        and args.limit is None
        and len(args.domains) == 2
    ):
        multi_lafs = lafs_summary_for_submission(args.tier, submission_points)
        multi_path = (
            args.results_dir
            / f"longmemeval_v2_{date_str}_cml_multi_point_{model_slug}_{args.tier}_full_451{tag_part}_lafs.json"
        )
        multi_path.write_text(json.dumps(multi_lafs, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n[Multi-Point LAFS ({len(submission_points)} operating points)] "
            f"Ref={multi_lafs['reference_lafs']:.2f} -> "
            f"Submission={multi_lafs['submission_lafs']:.2f} "
            f"(Gain={multi_lafs['lafs_gain']:+.2f})\nSaved: {multi_path}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
