"""Paired-control calibration harness to isolate compaction-attributable confidence drift.

Runs identical-seed paired A/B evaluations (``arm_a`` = memory/compaction active,
``arm_b`` = memory/compaction disabled) to separate compaction-induced overconfidence
or hedge loss from baseline generator miscalibration and random seed noise:
1. Same-Seed Paired Execution: every ``CalibrationEpisodeSpec`` is executed under the
   exact same ``base_seed`` with ``memory_enabled=True`` (Arm A) and ``False`` (Arm B).
2. Empirical Seed-Noise Band: runs memory-disabled replicates across ``replicate_seeds``
   to bound natural ECE variance before flagging compaction drift.
3. Causal Attribution & Mitigation Gate: rejects calibration mitigations that merely
   shift absolute Arm-A ECE via generator changes without shrinking ``|A - B|``
   compaction-attributable marginal ECE delta.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class CalibrationEpisodeSpec:
    """Single paired calibration episode specification."""

    episode_id: str
    prompt: str
    ground_truth: str
    base_seed: int = 0


@dataclass(frozen=True)
class CalibrationArmOutcome:
    """Single-arm execution outcome for one episode."""

    episode_id: str
    arm: str
    seed: int
    confidence_at_emit: float
    downstream_accuracy: float
    brier_score: float


@dataclass(frozen=True)
class PairedEpisodeCalibrationDelta:
    """Per-episode marginal delta between Arm A (memory active) and Arm B (control)."""

    episode_id: str
    seed: int
    arm_a_brier: float
    arm_b_brier: float
    marginal_brier_delta: float
    marginal_overconfidence_delta: float


@dataclass(frozen=True)
class PairedCalibrationReport:
    """Aggregate paired-control calibration report separating compaction vs generator ECE."""

    episode_count: int
    num_bins: int
    arm_a_ece: float
    arm_b_ece: float
    marginal_ece_delta: float
    arm_a_brier: float
    arm_b_brier: float
    marginal_brier_delta: float
    seed_noise_band: float
    compaction_attributable_drift: bool
    generator_baseline_ece: float
    episode_deltas: tuple[PairedEpisodeCalibrationDelta, ...]


@dataclass(frozen=True)
class CalibrationMitigationGateVerdict:
    """Gate decision accepting only mitigations that shrink the |A - B| marginal delta."""

    accepted: bool
    baseline_marginal_ece_delta: float
    candidate_marginal_ece_delta: float
    marginal_delta_reduction: float
    seed_noise_band: float
    reason: str


ArmRunnerFn = Callable[[CalibrationEpisodeSpec, int, bool], tuple[float, float]]


def compute_ece(outcomes: Sequence[CalibrationArmOutcome], *, num_bins: int = 10) -> float:
    """Compute standard Expected Calibration Error across uniform ``[0, 1]`` bins."""
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1.")
    if not outcomes:
        return 0.0

    bin_confs: list[list[float]] = [[] for _ in range(num_bins)]
    bin_accs: list[list[float]] = [[] for _ in range(num_bins)]
    for outcome in outcomes:
        conf = _clamp01(outcome.confidence_at_emit)
        acc = _clamp01(outcome.downstream_accuracy)
        idx = min(num_bins - 1, int(conf * num_bins))
        bin_confs[idx].append(conf)
        bin_accs[idx].append(acc)

    total = float(len(outcomes))
    ece = 0.0
    for idx in range(num_bins):
        count = len(bin_confs[idx])
        if count == 0:
            continue
        avg_conf = sum(bin_confs[idx]) / float(count)
        avg_acc = sum(bin_accs[idx]) / float(count)
        ece += (float(count) / total) * abs(avg_conf - avg_acc)
    return ece


def compute_mean_brier(outcomes: Sequence[CalibrationArmOutcome]) -> float:
    """Compute mean Brier score ``(confidence - accuracy) ** 2`` across outcomes."""
    if not outcomes:
        return 0.0
    total_brier = 0.0
    for outcome in outcomes:
        conf = _clamp01(outcome.confidence_at_emit)
        acc = _clamp01(outcome.downstream_accuracy)
        total_brier += (conf - acc) ** 2
    return total_brier / float(len(outcomes))


class PairedControlCalibrationHarness:
    """Deterministic paired-control calibration harness and mitigation acceptance gate."""

    def __init__(self, *, num_bins: int = 10, min_noise_floor: float = 0.005) -> None:
        if num_bins < 1:
            raise ValueError("num_bins must be >= 1.")
        if min_noise_floor < 0.0:
            raise ValueError("min_noise_floor must be >= 0.0.")
        self._num_bins = int(num_bins)
        self._min_noise_floor = float(min_noise_floor)

    @staticmethod
    def _make_outcome(
        episode: CalibrationEpisodeSpec,
        *,
        arm: str,
        seed: int,
        runner_fn: ArmRunnerFn,
        memory_enabled: bool,
    ) -> CalibrationArmOutcome:
        raw_conf, raw_acc = runner_fn(episode, seed, memory_enabled)
        conf = _clamp01(raw_conf)
        acc = _clamp01(raw_acc)
        return CalibrationArmOutcome(
            episode_id=episode.episode_id,
            arm=arm,
            seed=seed,
            confidence_at_emit=conf,
            downstream_accuracy=acc,
            brier_score=(conf - acc) ** 2,
        )

    def estimate_seed_noise_band(
        self,
        episodes: Sequence[CalibrationEpisodeSpec],
        runner_fn: ArmRunnerFn,
        *,
        replicate_seeds: Sequence[int] = (101, 202, 303),
    ) -> float:
        """Estimate baseline ECE spread across replicate seeds with memory disabled."""
        if not episodes or not replicate_seeds:
            return self._min_noise_floor

        replicate_eces: list[float] = []
        for rep_seed in replicate_seeds:
            outcomes = [
                self._make_outcome(
                    episode,
                    arm="arm_b_replicate",
                    seed=episode.base_seed + int(rep_seed),
                    runner_fn=runner_fn,
                    memory_enabled=False,
                )
                for episode in episodes
            ]
            replicate_eces.append(compute_ece(outcomes, num_bins=self._num_bins))

        if len(replicate_eces) < 2:
            return self._min_noise_floor
        spread = max(replicate_eces) - min(replicate_eces)
        return max(spread, self._min_noise_floor)

    def run_paired(
        self,
        episodes: Sequence[CalibrationEpisodeSpec],
        runner_fn: ArmRunnerFn,
        *,
        replicate_seeds: Sequence[int] = (101, 202, 303),
    ) -> PairedCalibrationReport:
        """Run identical-seed paired Arm A (memory on) vs Arm B (memory off) evaluation."""
        if not episodes:
            raise ValueError("episodes must contain at least one CalibrationEpisodeSpec.")

        arm_a_outcomes: list[CalibrationArmOutcome] = []
        arm_b_outcomes: list[CalibrationArmOutcome] = []
        deltas: list[PairedEpisodeCalibrationDelta] = []

        for episode in episodes:
            seed = int(episode.base_seed)
            out_a = self._make_outcome(
                episode,
                arm="arm_a",
                seed=seed,
                runner_fn=runner_fn,
                memory_enabled=True,
            )
            out_b = self._make_outcome(
                episode,
                arm="arm_b",
                seed=seed,
                runner_fn=runner_fn,
                memory_enabled=False,
            )
            arm_a_outcomes.append(out_a)
            arm_b_outcomes.append(out_b)

            overconf_a = out_a.confidence_at_emit - out_a.downstream_accuracy
            overconf_b = out_b.confidence_at_emit - out_b.downstream_accuracy
            deltas.append(
                PairedEpisodeCalibrationDelta(
                    episode_id=episode.episode_id,
                    seed=seed,
                    arm_a_brier=out_a.brier_score,
                    arm_b_brier=out_b.brier_score,
                    marginal_brier_delta=out_a.brier_score - out_b.brier_score,
                    marginal_overconfidence_delta=overconf_a - overconf_b,
                )
            )

        arm_a_ece = compute_ece(arm_a_outcomes, num_bins=self._num_bins)
        arm_b_ece = compute_ece(arm_b_outcomes, num_bins=self._num_bins)
        marginal_ece_delta = arm_a_ece - arm_b_ece

        arm_a_brier = compute_mean_brier(arm_a_outcomes)
        arm_b_brier = compute_mean_brier(arm_b_outcomes)
        marginal_brier_delta = arm_a_brier - arm_b_brier

        seed_noise_band = self.estimate_seed_noise_band(
            episodes,
            runner_fn,
            replicate_seeds=replicate_seeds,
        )
        compaction_drift = abs(marginal_ece_delta) > seed_noise_band

        return PairedCalibrationReport(
            episode_count=len(episodes),
            num_bins=self._num_bins,
            arm_a_ece=arm_a_ece,
            arm_b_ece=arm_b_ece,
            marginal_ece_delta=marginal_ece_delta,
            arm_a_brier=arm_a_brier,
            arm_b_brier=arm_b_brier,
            marginal_brier_delta=marginal_brier_delta,
            seed_noise_band=seed_noise_band,
            compaction_attributable_drift=compaction_drift,
            generator_baseline_ece=arm_b_ece,
            episode_deltas=tuple(deltas),
        )

    def gate_mitigation(
        self,
        *,
        unmitigated_report: PairedCalibrationReport,
        mitigated_report: PairedCalibrationReport,
    ) -> CalibrationMitigationGateVerdict:
        """Accept only mitigations that shrink the |A - B| marginal ECE delta beyond noise."""
        baseline_delta = unmitigated_report.marginal_ece_delta
        candidate_delta = mitigated_report.marginal_ece_delta
        baseline_abs = abs(baseline_delta)
        candidate_abs = abs(candidate_delta)
        reduction = baseline_abs - candidate_abs

        noise_band = unmitigated_report.seed_noise_band
        min_required_reduction = max(noise_band * 0.25, self._min_noise_floor)

        shrank_beyond_threshold = (
            candidate_abs < baseline_abs and reduction > min_required_reduction
        )
        resolved_into_noise = (
            baseline_abs > noise_band
            and candidate_abs <= mitigated_report.seed_noise_band
            and candidate_abs < baseline_abs
        )
        accepted = shrank_beyond_threshold or resolved_into_noise

        if accepted:
            reason = (
                f"accepted: |marginal_ece_delta| shrank from {baseline_abs:.4f} to "
                f"{candidate_abs:.4f} (reduction={reduction:.4f})"
            )
        elif reduction <= 1e-12:
            reason = (
                f"rejected: |marginal_ece_delta| did not shrink "
                f"(baseline={baseline_abs:.4f}, candidate={candidate_abs:.4f}); "
                "absolute-only shifts do not mitigate compaction-attributable drift"
            )
        else:
            reason = (
                f"rejected: marginal delta reduction {reduction:.4f} did not exceed "
                f"required threshold {min_required_reduction:.4f} "
                f"(baseline={baseline_abs:.4f}, candidate={candidate_abs:.4f})"
            )

        return CalibrationMitigationGateVerdict(
            accepted=accepted,
            baseline_marginal_ece_delta=baseline_delta,
            candidate_marginal_ece_delta=candidate_delta,
            marginal_delta_reduction=reduction,
            seed_noise_band=noise_band,
            reason=reason,
        )


__all__ = [
    "ArmRunnerFn",
    "CalibrationArmOutcome",
    "CalibrationEpisodeSpec",
    "CalibrationMitigationGateVerdict",
    "PairedCalibrationReport",
    "PairedControlCalibrationHarness",
    "PairedEpisodeCalibrationDelta",
    "compute_ece",
    "compute_mean_brier",
]
