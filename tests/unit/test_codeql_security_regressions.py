"""Regression unit tests for CodeQL security alerts (#41-#48)."""

from __future__ import annotations

import ast
import hashlib
import os
import re
import time
from pathlib import Path

import numpy as np

from src.intrinsic.activation_hooks import CrossSpaceProjector
from src.intrinsic.tiered_store import TieredIntrinsicStore
from src.retrieval.reality_monitor import _is_what_said_query


def _load_camel_case_re() -> re.Pattern[str]:
    """Extract CAMEL_CASE_RE directly from cml_memory.py AST without heavy eval imports."""
    module_path = (
        Path(__file__).resolve().parents[2]
        / "evaluation"
        / "longmemeval_v2"
        / "memory_modules"
        / "cml_memory.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "CAMEL_CASE_RE"
                    and isinstance(node.value, ast.Call)
                    and node.value.args
                    and isinstance(node.value.args[0], ast.Constant)
                    and isinstance(node.value.args[0].value, str)
                ):
                    return re.compile(node.value.args[0].value)
    raise AssertionError("CAMEL_CASE_RE definition not found in cml_memory.py")


def test_tiered_store_projector_path_confinement(tmp_path: Path) -> None:
    store = TieredIntrinsicStore(cache_dir=tmp_path)
    expected_root = os.path.realpath(str(tmp_path / "projectors")) + os.sep

    for adversarial_id in (
        "../../etc/passwd",
        "../outside_model",
        "org/Qwen2.5-7B-Instruct",
        "..\\..\\windows\\win.ini",
        "...",
    ):
        proj_path = store._projector_path(adversarial_id)
        assert proj_path is not None
        resolved = os.path.realpath(str(proj_path))
        assert resolved.startswith(expected_root)
        assert ".." not in proj_path.name

    rng = np.random.default_rng(7)
    projector = CrossSpaceProjector.fit_pairs(
        model_id="../../etc/shadow",
        embeddings=rng.standard_normal((8, 16)).astype(np.float32),
        hidden_by_layer={0: rng.standard_normal((8, 12)).astype(np.float32)},
        rank=4,
    )
    store.register_projector("../../etc/shadow", projector, persist=True)

    reloaded_store = TieredIntrinsicStore(cache_dir=tmp_path)
    loaded = reloaded_store.get_projector("../../etc/shadow")
    assert loaded is not None
    assert loaded.embed_dim == 16
    assert loaded.hidden_dim == 12


def test_reality_monitor_what_said_query_no_polynomial_redos() -> None:
    assert _is_what_said_query("What did Alice say about the trip?") is True
    assert _is_what_said_query("  what has Bob said? no wait say now") is True
    assert _is_what_said_query("What does Charlie say?") is True
    assert _is_what_said_query("What did Alice eat for lunch?") is False
    assert _is_what_said_query("What did Alice\nsay on the second line?") is False
    assert _is_what_said_query("Where did Alice say she went?") is False

    # Pathological input flagged by CodeQL py/polynomial-redos:
    adversarial = "what did " + (" " * 50_000) + "happen?"
    t0 = time.perf_counter()
    assert _is_what_said_query(adversarial) is False
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 100.0


def test_camel_case_re_no_exponential_redos() -> None:
    camel_re = _load_camel_case_re()
    assert camel_re.findall("Use CrossSpaceProjector and Qwen2Model in GitHubActions.") == [
        "CrossSpaceProjector",
        "Qwen2Model",
        "GitHubActions",
    ]
    assert camel_re.findall("Plain Title ALLCAPS lowercase 12345") == []

    # Pathological input flagged by CodeQL py/redos ('0A' repetitions failing trailing \b via '_'):
    adversarial = "Foo" + ("0A" * 5_000) + "_"
    t0 = time.perf_counter()
    assert camel_re.findall(adversarial) == []
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 100.0


def test_windowed_consolidator_uses_sha256_not_md5_for_session_tag() -> None:
    src_path = (
        Path(__file__).resolve().parents[2] / "src" / "consolidation" / "windowed_consolidator.py"
    )
    source = src_path.read_text(encoding="utf-8")
    assert "val_hash = hashlib.sha256(" in source
    expected = hashlib.sha256(b"hiking|sess-42|2026-12-07").hexdigest()[:6]
    assert len(expected) == 6
