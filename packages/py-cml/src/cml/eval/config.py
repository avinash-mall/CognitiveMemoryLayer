"""Shared helpers for evaluation modules."""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.request
from contextlib import contextmanager
from pathlib import Path

LOCOMO10_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
UNIFIED_INPUT_FILENAME = "unified_input_samples_v2.json"
LOCOMO_PLUS_DIRNAME = "locomo_plus"
SUMMARY_FILENAME = "locomo_plus_qa_cml_summary.json"
LEGACY_JUDGE_SUMMARY_FILENAME = "locomo_plus_qa_cml_judge_summary.json"
WRITE_GATE_AUDIT_FILENAME = "write_gate_audit.json"
INTRINSIC_MODE_CHOICES: tuple[str, ...] = ("off", "prefix", "logit", "full")


def extract_intrinsic_injection(read_json: dict | None) -> dict:
    """Extract the ActiveCML ``intrinsic_injection`` payload from a /memory/read JSON response."""
    if not isinstance(read_json, dict):
        return {}
    meta = read_json.get("retrieval_meta")
    if isinstance(meta, dict) and isinstance(meta.get("intrinsic_injection"), dict):
        return dict(meta["intrinsic_injection"])
    direct = read_json.get("intrinsic_injection")
    if isinstance(direct, dict):
        return dict(direct)
    return {}


def apply_intrinsic_prompt_prefix(prompt: str, spec: dict, intrinsic_mode: str) -> str:
    """Prepend ``canonical_kv_prefix`` when ``intrinsic_mode`` enables prefix injection."""
    if intrinsic_mode not in ("prefix", "full"):
        return prompt
    prefix = str(spec.get("canonical_kv_prefix") or "").strip()
    if not prefix:
        return prompt
    return f"{prefix}\n\n{prompt}" if prompt else prefix


def resolve_summary_path(summary_path: Path) -> Path:
    """Resolve summary JSON path, falling back to legacy judge summary name if needed."""
    target = Path(summary_path)
    if target.is_dir():
        primary = target / SUMMARY_FILENAME
        if primary.exists():
            return primary
        legacy = target / LEGACY_JUDGE_SUMMARY_FILENAME
        if legacy.exists():
            return legacy
        return primary
    if target.exists():
        return target
    if target.name == SUMMARY_FILENAME:
        legacy = target.with_name(LEGACY_JUDGE_SUMMARY_FILENAME)
        if legacy.exists():
            return legacy
    return target


def find_repo_root(start: Path | None = None) -> Path | None:
    """Detect repo root by scanning parents for known project markers."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        # Every marker must exist, so a stale one silently disables detection and
        # every caller's default (out-dir, unified-file, dotenv loading) becomes None.
        # `packages/models/model_pipeline.toml` was such a marker until it was removed
        # with the modelpack in 51afd15 — do not add a marker that can be deleted
        # independently of the eval tooling.
        markers = (
            candidate / "docker" / "docker-compose.yml",
            candidate / "evaluation" / "locomo_plus",
        )
        if all(marker.exists() for marker in markers):
            return candidate
    return None


def load_repo_dotenv(repo_root: Path) -> None:
    """Load repo .env if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    env_file = repo_root / ".env"
    if env_file.exists():
        load_dotenv(env_file)


def eval_data_dir(repo_root: Path) -> Path:
    return repo_root / "evaluation" / LOCOMO_PLUS_DIRNAME / "data"


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


@contextmanager
def _prepend_sys_path(path: Path):
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        try:
            sys.path.remove(path_str)
        except ValueError:
            pass


def _load_build_unified_samples(data_dir: Path):
    unified_input_path = data_dir / "unified_input.py"
    spec = importlib.util.spec_from_file_location("cml_eval_unified_input", unified_input_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load unified input builder from {unified_input_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    build_fn = getattr(module, "build_unified_samples", None)
    if not callable(build_fn):
        raise AttributeError(f"{unified_input_path} does not expose build_unified_samples()")
    return build_fn


def ensure_unified_eval_data(unified_file: Path, repo_root: Path | None = None) -> Path:
    """Ensure the unified Locomo input exists, downloading/building it when possible."""
    target = Path(unified_file)
    if target.exists():
        return target

    root = repo_root or find_repo_root(target.parent) or find_repo_root(Path.cwd())
    if root is None:
        raise FileNotFoundError(
            f"Unified input file not found: {target}. "
            "Run from a CML checkout or pass an existing --unified-file."
        )

    data_dir = eval_data_dir(root)
    expected_default = data_dir / UNIFIED_INPUT_FILENAME
    if target.resolve(strict=False) != expected_default.resolve(strict=False):
        raise FileNotFoundError(
            f"Unified input file not found: {target}. "
            f"Automatic download/build currently supports only {expected_default}."
        )

    locomo_plus_path = data_dir / "locomo_plus.json"
    if not locomo_plus_path.exists():
        raise FileNotFoundError(
            f"Required Locomo-Plus data is missing: {locomo_plus_path}. "
            "Automatic rebuild needs the repository evaluation assets."
        )

    locomo10_path = data_dir / "locomo10.json"
    if not locomo10_path.exists():
        print(f"Missing {locomo10_path.name}; downloading from upstream LoCoMo repo...", flush=True)
        _download_file(LOCOMO10_URL, locomo10_path)
        print(f"Downloaded {locomo10_path}", flush=True)

    print(f"Building {target.name} from repository evaluation data...", flush=True)
    with _prepend_sys_path(data_dir):
        build_unified_samples = _load_build_unified_samples(data_dir)
        samples = build_unified_samples(data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} samples to {target}", flush=True)
    return target
