"""CLI entrypoints for cml.eval."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cml.eval.config import INTRINSIC_MODE_CHOICES, SUMMARY_FILENAME, find_repo_root


def _import_eval_module(name: str):
    """Lazy-import an eval submodule's main function, with a clear error on missing deps."""
    try:
        if name == "compare":
            from cml.eval.compare import main

            return main
        if name == "locomo":
            from cml.eval.locomo import main

            return main
        if name == "pipeline":
            from cml.eval.pipeline import main

            return main
        if name == "report":
            from cml.eval.report import main

            return main
        if name == "validate":
            from cml.eval.validate import main

            return main
    except ImportError as exc:
        print(
            f"Evaluation dependency missing: {exc}\n"
            'Install with: pip install "cognitive-memory-layer[eval]"',
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    raise ValueError(f"Unknown eval module: {name}")


def _default_repo_root() -> Path | None:
    return find_repo_root(Path.cwd())


def _default_unified_file() -> Path | None:
    root = _default_repo_root()
    if root is None:
        return None
    return root / "evaluation" / "locomo_plus" / "data" / "unified_input_samples_v2.json"


def _default_out_dir() -> Path | None:
    root = _default_repo_root()
    if root is None:
        return None
    return root / "evaluation" / "outputs" / "locomo_plus"


def _add_run_full_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("run-full", help="Run full LoCoMo evaluation pipeline")
    parser.add_argument("--repo-root", type=Path, default=_default_repo_root())
    parser.add_argument("--skip-docker", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--ingestion-workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Allow evaluation to proceed if CML health or components report degraded status",
    )


def _add_run_locomo_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("run-locomo", help="Run Locomo-Plus CML-backed evaluation")
    parser.add_argument("--unified-file", type=Path, default=_default_unified_file())
    parser.add_argument("--out-dir", type=Path, default=_default_out_dir())
    parser.add_argument(
        "--cml-url", type=str, default=os.environ.get("CML_BASE_URL", "http://localhost:8000")
    )
    parser.add_argument(
        "--cml-api-key", type=str, default=os.environ.get("CML_API_KEY", "test-key")
    )
    parser.add_argument("--max-results", type=int, default=25)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--tenant-prefix", type=str, default=None)
    parser.add_argument("--skip-ingestion", action="store_true")
    parser.add_argument("--skip-consolidation", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Allow evaluation to proceed if CML health or components report degraded status",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.environ.get("LLM_EVAL__MODEL")
        or os.environ.get("LLM_INTERNAL__MODEL", "gpt-4o-mini"),
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--ingestion-workers", type=int, default=10)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from where a previous run left off (skip ingestion + consolidation)",
    )
    parser.add_argument(
        "--intrinsic-mode",
        type=str,
        default="off",
        choices=list(INTRINSIC_MODE_CHOICES),
        help="ActiveCML intrinsic injection mode ('off', 'prefix', 'logit', 'full')",
    )


def _add_validate_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("validate", help="Validate eval outputs")
    parser.add_argument("--outputs-dir", type=Path, default=_default_out_dir())


def _add_report_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("report", help="Generate LoCoMo / Locomo-Plus report")
    default_out_dir = _default_out_dir()
    parser.add_argument(
        "--summary",
        type=Path,
        default=default_out_dir / SUMMARY_FILENAME if default_out_dir is not None else None,
    )
    parser.add_argument("--method", type=str, default="CML")
    parser.add_argument("--no-title", action="store_true")


def _add_compare_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("compare", help="Compare scores with paper baselines")
    default_out_dir = _default_out_dir()
    parser.add_argument(
        "--summary",
        type=Path,
        default=default_out_dir / SUMMARY_FILENAME if default_out_dir is not None else None,
    )
    parser.add_argument("--method", type=str, default="CML")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cml-eval", description="Evaluation tools for CML")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_run_full_parser(subparsers)
    _add_run_locomo_parser(subparsers)
    _add_validate_parser(subparsers)
    _add_report_parser(subparsers)
    _add_compare_parser(subparsers)
    return parser


def _require_path(val: Path | None, flag_name: str) -> Path:
    if val is None:
        print(
            f"Error: could not auto-detect repo root. "
            f"Pass --{flag_name} explicitly or run from the repository.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return val


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run-full":
        args.repo_root = _require_path(args.repo_root, "repo-root")
        pipeline_main = _import_eval_module("pipeline")
        return pipeline_main(
            [
                "--repo-root",
                str(args.repo_root),
                *(["--skip-docker"] if args.skip_docker else []),
                *(
                    ["--limit-samples", str(args.limit_samples)]
                    if args.limit_samples is not None
                    else []
                ),
                "--ingestion-workers",
                str(args.ingestion_workers),
                *(["--resume"] if args.resume else []),
                *(["--score-only"] if args.score_only else []),
                *(["--skip-judge"] if args.skip_judge else []),
                *(["--allow-degraded"] if args.allow_degraded else []),
            ]
        )

    if args.command == "run-locomo":
        args.unified_file = _require_path(args.unified_file, "unified-file")
        args.out_dir = _require_path(args.out_dir, "out-dir")
        locomo_main = _import_eval_module("locomo")
        return locomo_main(
            [
                "--unified-file",
                str(args.unified_file),
                "--out-dir",
                str(args.out_dir),
                "--cml-url",
                str(args.cml_url),
                "--cml-api-key",
                str(args.cml_api_key),
                "--max-results",
                str(args.max_results),
                *(
                    ["--limit-samples", str(args.limit_samples)]
                    if args.limit_samples is not None
                    else []
                ),
                *(
                    ["--tenant-prefix", str(args.tenant_prefix)]
                    if args.tenant_prefix is not None
                    else []
                ),
                *(["--skip-ingestion"] if args.skip_ingestion or args.resume else []),
                *(["--skip-consolidation"] if args.skip_consolidation or args.resume else []),
                *(["--skip-judge"] if args.skip_judge else []),
                *(["--score-only"] if args.score_only else []),
                *(["--allow-degraded"] if args.allow_degraded else []),
                "--judge-model",
                str(args.judge_model),
                *(["--verbose"] if args.verbose else []),
                "--ingestion-workers",
                str(args.ingestion_workers),
                "--intrinsic-mode",
                str(args.intrinsic_mode),
            ]
        )

    if args.command == "validate":
        args.outputs_dir = _require_path(args.outputs_dir, "outputs-dir")
        validate_main = _import_eval_module("validate")
        return validate_main(["--outputs-dir", str(args.outputs_dir)])

    if args.command == "report":
        args.summary = _require_path(args.summary, "summary")
        report_main = _import_eval_module("report")
        report_argv = ["--summary", str(args.summary), "--method", str(args.method)]
        if args.no_title:
            report_argv.append("--no-title")
        return report_main(report_argv)

    if args.command == "compare":
        args.summary = _require_path(args.summary, "summary")
        compare_main = _import_eval_module("compare")
        return compare_main(["--summary", str(args.summary), "--method", str(args.method)])

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
