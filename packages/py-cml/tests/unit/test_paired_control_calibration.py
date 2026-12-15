"""Pure-SDK unit tests for paired-control calibration harness (no src.* imports)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cml.eval.paired_control_calibration import (
    CalibrationArmOutcome,
    CalibrationEpisodeSpec,
    PairedControlCalibrationHarness,
    compute_ece,
    compute_mean_brier,
)


def _episodes(n: int = 8) -> list[CalibrationEpisodeSpec]:
    return [
        CalibrationEpisodeSpec(
            episode_id=f"ep-{idx}",
            prompt=f"prompt-{idx}",
            ground_truth=f"truth-{idx}",
            base_seed=1000 + idx,
        )
        for idx in range(n)
    ]


def test_compute_ece_and_brier_known_values() -> None:
    assert compute_ece([], num_bins=10) == 0.0
    assert compute_mean_brier([]) == 0.0
    with pytest.raises(ValueError, match="num_bins"):
        compute_ece([], num_bins=0)

    outcomes = [
        CalibrationArmOutcome("e1", "arm_a", 1, 0.8, 1.0, 0.04),
        CalibrationArmOutcome("e2", "arm_a", 2, 0.8, 0.0, 0.64),
    ]
    # Single occupied bin [0.8, 0.9): avg_conf = 0.8, avg_acc = 0.5 -> ECE = 0.3
    assert compute_ece(outcomes, num_bins=10) == pytest.approx(0.3)
    assert compute_mean_brier(outcomes) == pytest.approx(0.34)


def test_run_paired_uses_exact_same_seed_for_both_arms() -> None:
    harness = PairedControlCalibrationHarness(num_bins=5)
    eps = _episodes(4)
    seen_calls: list[tuple[str, int, bool]] = []

    def runner(ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool) -> tuple[float, float]:
        seen_calls.append((ep.episode_id, seed, memory_enabled))
        if memory_enabled:
            return (0.9, 0.6)
        return (0.6, 0.6)

    report = harness.run_paired(eps, runner, replicate_seeds=(11, 22))
    paired_calls = [(eid, seed, mem) for (eid, seed, mem) in seen_calls if 1000 <= seed < 1010]
    for idx, ep in enumerate(eps):
        assert (ep.episode_id, ep.base_seed, True) in paired_calls
        assert (ep.episode_id, ep.base_seed, False) in paired_calls
        delta = report.episode_deltas[idx]
        assert delta.seed == ep.base_seed
        assert delta.marginal_overconfidence_delta == pytest.approx(0.3)
        assert delta.marginal_brier_delta == pytest.approx(0.09 - 0.0)


def test_generator_baseline_miscalibration_not_blamed_on_compaction() -> None:
    harness = PairedControlCalibrationHarness(num_bins=10, min_noise_floor=0.005)
    eps = _episodes(6)

    def generator_biased_runner(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        # Both arms exhibit identical generator overconfidence (conf=0.85, acc=0.50 -> ECE=0.35).
        return (0.85, 0.50)

    report = harness.run_paired(eps, generator_biased_runner)
    assert report.arm_a_ece == pytest.approx(0.35)
    assert report.arm_b_ece == pytest.approx(0.35)
    assert report.generator_baseline_ece == pytest.approx(0.35)
    assert report.marginal_ece_delta == pytest.approx(0.0)
    assert report.compaction_attributable_drift is False


def test_compaction_attributable_drift_detected_beyond_seed_noise_band() -> None:
    harness = PairedControlCalibrationHarness(num_bins=10, min_noise_floor=0.01)
    eps = _episodes(6)

    def hedge_loss_runner(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        # Slight deterministic seed jitter on accuracy, plus large hedge-loss jump on memory_enabled.
        jitter = ((seed % 5) - 2) * 0.002
        acc = 0.5 + jitter
        conf = 0.92 if memory_enabled else 0.52
        return (conf, acc)

    report = harness.run_paired(eps, hedge_loss_runner, replicate_seeds=(101, 202, 303))
    assert report.marginal_ece_delta > report.seed_noise_band
    assert report.compaction_attributable_drift is True


def test_estimate_seed_noise_band_measures_replicate_spread() -> None:
    harness = PairedControlCalibrationHarness(num_bins=10, min_noise_floor=0.005)
    eps = _episodes(4)

    def seed_varying_runner(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        # Produce distinct Arm-B ECE across replicate seeds (101, 202, 303).
        bucket = (seed - ep.base_seed) % 400
        if bucket == 101:
            return (0.50, 0.50)
        if bucket == 202:
            return (0.56, 0.50)
        return (0.52, 0.50)

    band = harness.estimate_seed_noise_band(
        eps, seed_varying_runner, replicate_seeds=(101, 202, 303)
    )
    assert band == pytest.approx(0.06)


def test_gate_mitigation_rejects_absolute_only_generator_shift() -> None:
    harness = PairedControlCalibrationHarness(num_bins=10, min_noise_floor=0.005)
    eps = _episodes(6)

    # Unmitigated: Arm B ECE = 0.20, Arm A ECE = 0.30 -> marginal = 0.10
    def unmitigated_fn(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        return (0.80, 0.50) if memory_enabled else (0.70, 0.50)

    # Bogus mitigation: improves generator baseline only (Arm B = 0.05, Arm A = 0.15)
    # Absolute Arm-A ECE dropped from 0.30 -> 0.15, BUT |A - B| stayed 0.10!
    def absolute_shift_only_fn(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        return (0.65, 0.50) if memory_enabled else (0.55, 0.50)

    unmit = harness.run_paired(eps, unmitigated_fn)
    shifted = harness.run_paired(eps, absolute_shift_only_fn)
    verdict = harness.gate_mitigation(unmitigated_report=unmit, mitigated_report=shifted)

    assert shifted.arm_a_ece < unmit.arm_a_ece
    assert verdict.accepted is False
    assert verdict.marginal_delta_reduction == pytest.approx(0.0, abs=1e-12)
    assert "absolute-only" in verdict.reason


def test_gate_mitigation_accepts_marginal_delta_reduction() -> None:
    harness = PairedControlCalibrationHarness(num_bins=10, min_noise_floor=0.005)
    eps = _episodes(6)

    def unmitigated_fn(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        return (0.82, 0.50) if memory_enabled else (0.70, 0.50)

    def real_mitigation_fn(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        return (0.71, 0.50) if memory_enabled else (0.70, 0.50)

    unmit = harness.run_paired(eps, unmitigated_fn)
    mitigated = harness.run_paired(eps, real_mitigation_fn)
    verdict = harness.gate_mitigation(unmitigated_report=unmit, mitigated_report=mitigated)

    assert verdict.accepted is True
    assert verdict.marginal_delta_reduction == pytest.approx(0.11)


def test_gate_mitigation_rejects_subthreshold_noise_reduction() -> None:
    harness = PairedControlCalibrationHarness(num_bins=10, min_noise_floor=0.01)
    eps = _episodes(6)

    def unmitigated_fn(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        return (0.80, 0.50) if memory_enabled else (0.70, 0.50)

    # Shrinks marginal delta by 0.003 (< min_noise_floor 0.01) and remains well outside noise band.
    def negligible_fn(
        ep: CalibrationEpisodeSpec, seed: int, memory_enabled: bool
    ) -> tuple[float, float]:
        return (0.797, 0.50) if memory_enabled else (0.70, 0.50)

    unmit = harness.run_paired(eps, unmitigated_fn)
    negligible = harness.run_paired(eps, negligible_fn)
    verdict = harness.gate_mitigation(unmitigated_report=unmit, mitigated_report=negligible)

    assert verdict.accepted is False
    assert "did not exceed" in verdict.reason


def test_pure_sdk_boundary_no_src_imports() -> None:
    mod_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "cml"
        / "eval"
        / "paired_control_calibration.py"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    forbidden_roots = {
        "src",
        "fastapi",
        "asyncpg",
        "neo4j",
        "redis",
        "cryptography",
        "numpy",
        "scipy",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots
