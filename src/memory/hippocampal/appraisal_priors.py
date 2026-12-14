"""Appraisal-Derived Importance Priors: emergent affect from discrepancy * expectancy.

Pure-CPU write-time OCC/PAD cognitive appraisal estimator replacing ad-hoc salience
heuristics with a theory-derived importance & arousal prior in ``[0.05, 1.0]``:
1. Cognitive Appraisal Vector: computes
   ``{discrepancy, expectancy, goal_congruence, controllability, agency}`` from
   existing RPE / preplay discrepancy telemetry, metadata cues, and fast lexical
   token matching (zero LLM calls, zero polynomial regexes).
2. Emergent Affect Salience: derives ``discrepancy * expectancy`` coupled with
   goal congruence and controllability to capture anticipatory lift, failure crash,
   and routine neutral states.
3. Write-Time Priors & Anomaly Lane: outputs calibrated ``importance_prior`` and
   ``arousal_prior`` in ``[0.05, 1.0]``, plus ``anomaly_lane_recommended`` and
   ``preserve_hedged_verbatim`` flags for downstream write gating and forgetting.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SIGNATURE_ANTICIPATORY_LIFT = "anticipatory_lift"
SIGNATURE_FAILURE_CRASH = "failure_crash"
SIGNATURE_ANOMALY_ALERT = "anomaly_alert"
SIGNATURE_ROUTINE_NEUTRAL = "routine_neutral"

_THREAT_OR_CRASH_TOKENS = frozenset(
    {
        "failed",
        "failure",
        "error",
        "crash",
        "outage",
        "breach",
        "violated",
        "violation",
        "regression",
        "broken",
        "deadline",
        "blocked",
        "incident",
        "rollback",
        "mismatch",
        "corrupt",
        "warning",
        "critical",
        "urgent",
        "denied",
    }
)

_LIFT_OR_GOAL_TOKENS = frozenset(
    {
        "achieved",
        "goal",
        "milestone",
        "resolved",
        "verified",
        "shipped",
        "success",
        "succeeded",
        "approved",
        "confirmed",
        "must",
        "required",
        "mandatory",
        "never",
        "always",
        "commit",
        "committed",
        "target",
    }
)

_LOW_CONTROL_TOKENS = frozenset(
    {
        "uncertain",
        "unknown",
        "unpredictable",
        "external",
        "outage",
        "blocked",
        "helpless",
        "cannot",
        "unable",
        "irreversible",
        "maybe",
        "tentative",
    }
)

_HIGH_CONTROL_TOKENS = frozenset(
    {
        "mitigated",
        "fixed",
        "controlled",
        "reversible",
        "configured",
        "patched",
        "retried",
        "handled",
        "reverted",
    }
)

_SELF_AGENCY_TOKENS = frozenset(
    {
        "i",
        "we",
        "agent",
        "executed",
        "wrote",
        "deployed",
        "decided",
        "committed",
        "verified",
    }
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _tokenize_ascii_words(text: str) -> set[str]:
    cleaned = []
    for ch in str(text or "").lower():
        cleaned.append(ch if ch.isalnum() or ch == "_" else " ")
    return {tok for tok in "".join(cleaned).split() if tok}


@dataclass(frozen=True)
class AppraisalVector:
    """5-axis OCC/PAD cognitive appraisal vector computed at write time."""

    discrepancy: float
    expectancy: float
    goal_congruence: float
    controllability: float
    agency: float

    def to_dict(self) -> dict[str, float]:
        return {
            "discrepancy": round(self.discrepancy, 6),
            "expectancy": round(self.expectancy, 6),
            "goal_congruence": round(self.goal_congruence, 6),
            "controllability": round(self.controllability, 6),
            "agency": round(self.agency, 6),
        }


@dataclass(frozen=True)
class AppraisalPriorResult:
    """Calibrated importance & arousal priors derived from cognitive appraisal."""

    appraisal: AppraisalVector
    discrepancy_expectancy_product: float
    importance_prior: float
    arousal_prior: float
    affect_signature: str
    anomaly_lane_recommended: bool
    preserve_hedged_verbatim: bool

    def to_metadata(self) -> dict[str, Any]:
        return {
            "appraisal": self.appraisal.to_dict(),
            "discrepancy_expectancy_product": round(self.discrepancy_expectancy_product, 6),
            "importance_prior": round(self.importance_prior, 6),
            "arousal_prior": round(self.arousal_prior, 6),
            "affect_signature": self.affect_signature,
            "anomaly_lane_recommended": self.anomaly_lane_recommended,
            "preserve_hedged_verbatim": self.preserve_hedged_verbatim,
        }


class AppraisalImportanceEstimator:
    """Pure-CPU estimator mapping RPE/preplay telemetry + lexical cues to OCC/PAD priors."""

    def __init__(
        self,
        *,
        anomaly_product_threshold: float = 0.35,
        baseline_importance: float = 0.20,
    ) -> None:
        self._anomaly_threshold = _clamp(anomaly_product_threshold, 0.05, 0.95)
        self._baseline_importance = _clamp(baseline_importance, 0.05, 0.5)

    def estimate(
        self,
        text: str,
        *,
        rpe_delta: float | None = None,
        preplay_discrepancy: float | None = None,
        expectancy: float | None = None,
        goal_congruence: float | None = None,
        controllability: float | None = None,
        agency: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AppraisalPriorResult:
        """Compute OCC/PAD appraisal vector and calibrated [0.05, 1.0] priors."""
        tokens = _tokenize_ascii_words(text)
        meta = metadata or {}

        threat_hits = len(tokens & _THREAT_OR_CRASH_TOKENS)
        lift_hits = len(tokens & _LIFT_OR_GOAL_TOKENS)
        low_ctrl_hits = len(tokens & _LOW_CONTROL_TOKENS)
        high_ctrl_hits = len(tokens & _HIGH_CONTROL_TOKENS)
        self_hits = len(tokens & _SELF_AGENCY_TOKENS)

        # 1. Discrepancy [0.0, 1.0]: from RPE delta / preplay discrepancy + lexical shock
        raw_rpe = (
            abs(float(rpe_delta))
            if rpe_delta is not None
            else abs(float(meta.get("rpe_delta", 0.0) or 0.0))
        )
        raw_preplay = (
            abs(float(preplay_discrepancy))
            if preplay_discrepancy is not None
            else abs(float(meta.get("preplay_discrepancy", 0.0) or 0.0))
        )
        lexical_disc = min(0.55, 0.18 * threat_hits + 0.08 * lift_hits)
        discrepancy = _clamp(max(raw_rpe, raw_preplay, lexical_disc), 0.0, 1.0)
        if raw_rpe > 0.0 and raw_preplay > 0.0:
            discrepancy = _clamp(0.5 * raw_rpe + 0.5 * raw_preplay + 0.1 * threat_hits, 0.0, 1.0)

        # 2. Expectancy [0.0, 1.0]: action-selection certainty / stake anticipation
        if expectancy is not None:
            exp_val = _clamp(expectancy, 0.0, 1.0)
        elif "expectancy" in meta and meta["expectancy"] is not None:
            exp_val = _clamp(float(meta["expectancy"]), 0.0, 1.0)
        else:
            has_stakes = bool(
                lift_hits or threat_hits or meta.get("deontic") or meta.get("goal_id")
            )
            exp_val = _clamp(
                0.30 + (0.35 if has_stakes else 0.0) + 0.10 * min(3, lift_hits + threat_hits),
                0.1,
                1.0,
            )

        # 3. Goal congruence [-1.0, 1.0]
        if goal_congruence is not None:
            congruence = _clamp(goal_congruence, -1.0, 1.0)
        elif "goal_congruence" in meta and meta["goal_congruence"] is not None:
            congruence = _clamp(float(meta["goal_congruence"]), -1.0, 1.0)
        else:
            raw_cong = 0.28 * lift_hits - 0.35 * threat_hits
            if rpe_delta is not None and float(rpe_delta) != 0.0:
                raw_cong += (
                    0.35 * (1.0 if float(rpe_delta) > 0 else -1.0) * min(1.0, abs(float(rpe_delta)))
                )
            congruence = _clamp(raw_cong, -1.0, 1.0)

        # 4. Controllability [0.0, 1.0]
        if controllability is not None:
            ctrl = _clamp(controllability, 0.0, 1.0)
        elif "controllability" in meta and meta["controllability"] is not None:
            ctrl = _clamp(float(meta["controllability"]), 0.0, 1.0)
        else:
            ctrl = _clamp(0.60 + 0.15 * high_ctrl_hits - 0.20 * low_ctrl_hits, 0.05, 1.0)

        # 5. Agency [0.0, 1.0] (1.0 = internal/self agency, 0.0 = external)
        if agency is not None:
            agency_val = _clamp(agency, 0.0, 1.0)
        elif "agency" in meta and meta["agency"] is not None:
            agency_val = _clamp(float(meta["agency"]), 0.0, 1.0)
        else:
            agency_val = _clamp(
                0.45 + 0.15 * min(3, self_hits) - 0.10 * min(2, low_ctrl_hits), 0.1, 1.0
            )

        appraisal = AppraisalVector(
            discrepancy=discrepancy,
            expectancy=exp_val,
            goal_congruence=congruence,
            controllability=ctrl,
            agency=agency_val,
        )

        # Emergent affect salience = f(discrepancy * expectancy, congruence, controllability)
        product = discrepancy * exp_val
        threat_amplification = (1.0 - ctrl) * max(0.0, -congruence) * 0.25
        congruence_intensity = abs(congruence) * 0.22
        agency_boost = agency_val * 0.08 * (1.0 if discrepancy > 0.2 else 0.0)

        arousal = _clamp(
            0.08 + 0.68 * product + 0.18 * discrepancy + threat_amplification,
            0.05,
            1.0,
        )
        importance = _clamp(
            self._baseline_importance
            + 0.55 * product
            + congruence_intensity
            + threat_amplification
            + agency_boost,
            0.05,
            1.0,
        )

        if product >= self._anomaly_threshold and congruence < -0.15:
            signature = SIGNATURE_FAILURE_CRASH
        elif product >= self._anomaly_threshold and congruence > 0.15:
            signature = SIGNATURE_ANTICIPATORY_LIFT
        elif product >= self._anomaly_threshold:
            signature = SIGNATURE_ANOMALY_ALERT
        else:
            signature = SIGNATURE_ROUTINE_NEUTRAL

        anomaly_lane = product >= self._anomaly_threshold or (
            discrepancy >= 0.70 and threat_hits > 0
        )
        preserve_hedged = (importance >= 0.55 and ctrl <= 0.40) or bool(
            low_ctrl_hits and (threat_hits or lift_hits)
        )

        return AppraisalPriorResult(
            appraisal=appraisal,
            discrepancy_expectancy_product=product,
            importance_prior=round(importance, 6),
            arousal_prior=round(arousal, 6),
            affect_signature=signature,
            anomaly_lane_recommended=anomaly_lane,
            preserve_hedged_verbatim=preserve_hedged,
        )


__all__ = [
    "SIGNATURE_ANOMALY_ALERT",
    "SIGNATURE_ANTICIPATORY_LIFT",
    "SIGNATURE_FAILURE_CRASH",
    "SIGNATURE_ROUTINE_NEUTRAL",
    "AppraisalImportanceEstimator",
    "AppraisalPriorResult",
    "AppraisalVector",
]
