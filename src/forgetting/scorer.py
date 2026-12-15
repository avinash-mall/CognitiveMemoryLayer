"""Relevance scoring for active forgetting."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..core.enums import MemoryType
from ..core.schemas import MemoryRecord
from ..utils.retention import frequency_score, retention
from .reuse_horizon import ReuseHorizonEstimator
from .rule_version_ledger import RuleStamp, RuleVersionLedger


@dataclass
class RelevanceWeights:
    """Weights for relevance score components."""

    importance: float = 0.25
    recency: float = 0.20
    frequency: float = 0.20
    confidence: float = 0.15
    type_bonus: float = 0.10
    dependency: float = 0.10

    def validate(self) -> None:
        total = (
            self.importance
            + self.recency
            + self.frequency
            + self.confidence
            + self.type_bonus
            + self.dependency
        )
        assert abs(total - 1.0) < 0.01, f"Weights must sum to 1.0, got {total}"


@dataclass
class RelevanceScore:
    """Detailed relevance score breakdown."""

    memory_id: str
    total_score: float

    importance_score: float
    recency_score: float
    frequency_score: float
    confidence_score: float
    type_bonus_score: float
    dependency_score: float

    computed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    suggested_action: str = "keep"  # keep, decay, silence, compress, delete
    epistemic_role: str = "narrative"
    rule_id: str = "relevance_scorer"
    rule_version: str = "v3.4"
    scorer_config_hash: str = ""
    pinned_by_reuse_horizon: bool = False


@dataclass
class ScorerConfig:
    """Configuration for RelevanceScorer."""

    weights: RelevanceWeights = field(default_factory=RelevanceWeights)
    # Aging is per-record now (MemoryRecord.decay_rate via utils.retention), so there
    # is deliberately no global half-life knob here any more.
    frequency_log_base: float = 10.0
    type_bonuses: dict[str, float] = field(
        default_factory=lambda: {
            MemoryType.CONSTRAINT.value: 1.0,
            MemoryType.GOTCHA.value: 1.0,
            MemoryType.PREFERENCE.value: 0.8,
            MemoryType.SEMANTIC_FACT.value: 0.7,
            MemoryType.PROCEDURE.value: 0.6,
            MemoryType.STATE_TRANSITION.value: 0.55,
            MemoryType.EPISODIC_EVENT.value: 0.3,
            MemoryType.HYPOTHESIS.value: 0.2,
            MemoryType.TASK_STATE.value: 0.1,
        }
    )
    keep_threshold: float = 0.7
    decay_threshold: float = 0.4
    silence_threshold: float = 0.2
    compress_threshold: float = 0.1
    rule_id: str = "relevance_scorer"
    rule_version: str = "v3.4"


class RelevanceScorer:
    """
    Calculates relevance scores for memories.

    Mimics biological forgetting where important, frequently accessed,
    recent, and high-confidence things are remembered.
    """

    def __init__(
        self,
        config: ScorerConfig | None = None,
        *,
        rule_ledger: RuleVersionLedger | None = None,
        reuse_horizon_estimator: ReuseHorizonEstimator | None = None,
    ) -> None:
        self.config = config or ScorerConfig()
        self.config.weights.validate()
        self.rule_ledger = rule_ledger
        self.reuse_horizon_estimator = reuse_horizon_estimator

    @property
    def rule_stamp(self) -> RuleStamp:
        """Deterministic (rule_id, rule_version, scorer_config_hash) stamp."""
        return RuleVersionLedger.build_stamp(
            self.config.rule_id,
            self.config.rule_version,
            self.config,
        )

    def score(
        self,
        record: MemoryRecord,
        dependency_count: int = 0,
    ) -> RelevanceScore:
        """Calculate relevance score for a memory."""
        rec_meta = record.metadata if isinstance(record.metadata, dict) else {}
        record_type = record.type if isinstance(record.type, str) else record.type.value
        dependency = min(dependency_count / 10.0, 1.0)

        if rec_meta.get("dmn_prospective"):
            stamp = self.rule_stamp
            result = RelevanceScore(
                memory_id=str(record.id),
                total_score=1.0,
                importance_score=record.importance,
                recency_score=1.0,
                frequency_score=frequency_score(
                    record.access_count, self.config.frequency_log_base
                ),
                confidence_score=record.confidence,
                type_bonus_score=1.0,
                dependency_score=dependency,
                suggested_action="keep",
                epistemic_role="constraint",
                rule_id=stamp.rule_id,
                rule_version=stamp.rule_version,
                scorer_config_hash=stamp.scorer_config_hash,
                pinned_by_reuse_horizon=False,
            )
            if self.rule_ledger is not None:
                self.rule_ledger.record_grade(
                    str(record.id),
                    rule_stamp=stamp,
                    score=1.0,
                    verdict="keep",
                    input_payload={
                        "text": record.text,
                        "type": record_type,
                        "importance": record.importance,
                        "confidence": record.confidence,
                        "access_count": record.access_count,
                        "decay_rate": record.decay_rate,
                        "dependency_count": dependency_count,
                    },
                    tenant_id=record.tenant_id,
                    judged_at=result.computed_at,
                )
            return result

        importance = record.importance

        ts = record.timestamp
        now = datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        age_days = (now - ts).total_seconds() / 86400
        # Per-record rate, not a global half-life: the write path assigns each memory
        # a decay_rate (0.01 stable .. 0.5 ephemeral) and this is what reads it.
        recency = retention(age_days, record.decay_rate)

        frequency = frequency_score(record.access_count, self.config.frequency_log_base)

        confidence = record.confidence

        type_bonus = self.config.type_bonuses.get(record_type, 0.5)

        w = self.config.weights
        total = (
            w.importance * importance
            + w.recency * recency
            + w.frequency * frequency
            + w.confidence * confidence
            + w.type_bonus * type_bonus
            + w.dependency * dependency
        )

        try:
            rpe_surprise = float(rec_meta.get("rpe_surprise") or 0.0)
        except (TypeError, ValueError):
            rpe_surprise = 0.0

        if record_type in self._PROTECTED_TYPES or bool(rec_meta.get("constraints")):
            epistemic_role = "constraint"
        elif (
            bool(rec_meta.get("anomaly_lane"))
            or bool(rec_meta.get("anomaly_flag"))
            or bool(rec_meta.get("exception_flag"))
            or rpe_surprise >= 0.35
        ):
            epistemic_role = "anomaly"
        elif record_type == MemoryType.SEMANTIC_FACT.value:
            epistemic_role = "fact"
        else:
            epistemic_role = "narrative"

        if epistemic_role not in {"constraint", "anomaly"}:
            attn_delta = str(rec_meta.get("attention_delta") or "").strip().lower()
            if attn_delta == "no_effect":
                total *= 0.65
            elif attn_delta == "observed_only":
                total *= 0.88

        suggested = self._suggest_action(
            total,
            record_type,
            text=record.text,
            metadata={
                "memory_type": record_type,
                "importance": importance,
                "confidence": confidence,
                "access_count": record.access_count,
                "age_days": int(max(0.0, age_days)),
                "dependency_count": dependency_count,
                "context_tags": list(record.context_tags or []),
                "namespace": record.namespace,
                "anomaly_lane": bool(rec_meta.get("anomaly_lane")),
                "anomaly_flag": bool(rec_meta.get("anomaly_flag")),
                "exception_flag": bool(rec_meta.get("exception_flag")),
                "rpe_surprise": rpe_surprise,
                "constraints": rec_meta.get("constraints"),
                "epistemic_role": epistemic_role,
            },
        )

        pinned_by_horizon = False
        if self.reuse_horizon_estimator is not None:
            pin_dec = self.reuse_horizon_estimator.evaluate_pin(record, now=now)
            if pin_dec.should_pin:
                suggested = "keep"
                pinned_by_horizon = True

        stamp = self.rule_stamp
        result = RelevanceScore(
            memory_id=str(record.id),
            total_score=total,
            importance_score=importance,
            recency_score=recency,
            frequency_score=frequency,
            confidence_score=confidence,
            type_bonus_score=type_bonus,
            dependency_score=dependency,
            suggested_action=suggested,
            epistemic_role=epistemic_role,
            rule_id=stamp.rule_id,
            rule_version=stamp.rule_version,
            scorer_config_hash=stamp.scorer_config_hash,
            pinned_by_reuse_horizon=pinned_by_horizon,
        )
        if self.rule_ledger is not None:
            self.rule_ledger.record_grade(
                str(record.id),
                rule_stamp=stamp,
                score=total,
                verdict=suggested,
                input_payload={
                    "text": record.text,
                    "type": record_type,
                    "importance": importance,
                    "confidence": confidence,
                    "access_count": record.access_count,
                    "decay_rate": record.decay_rate,
                    "dependency_count": dependency_count,
                },
                tenant_id=record.tenant_id,
                judged_at=result.computed_at,
            )
        return result

    def score_batch(
        self,
        records: list[MemoryRecord],
        dependency_counts: dict[str, int] | None = None,
        *,
        observe_reuse_horizons: bool = True,
    ) -> list[RelevanceScore]:
        """Score multiple records."""
        if observe_reuse_horizons and self.reuse_horizon_estimator is not None:
            self.reuse_horizon_estimator.observe_sweep_records(records)
        dep_counts = dependency_counts or {}
        return [self.score(r, dep_counts.get(str(r.id), 0)) for r in records]

    _PROTECTED_TYPES = frozenset(
        {
            MemoryType.CONSTRAINT.value,
            MemoryType.GOTCHA.value,
            MemoryType.PREFERENCE.value,
            MemoryType.PROCEDURE.value,
        }
    )

    _VALID_ACTIONS = frozenset({"keep", "decay", "silence", "compress", "delete"})

    def _suggest_action(
        self,
        score: float,
        memory_type: str,
        *,
        text: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Suggest forgetting action based on score.

        Constraints, gotchas, preferences, and procedures are shielded from confidence
        erosion, compression, and deletion — only explicit belief revision / supersession
        deactivates them.
        """
        _ = text
        meta = metadata or {}
        if memory_type in self._PROTECTED_TYPES:
            return "keep"
        try:
            rpe_surprise = float(meta.get("rpe_surprise") or 0.0)
        except (TypeError, ValueError):
            rpe_surprise = 0.0
        if (
            meta.get("epistemic_role") in ("constraint", "anomaly")
            or bool(meta.get("anomaly_lane"))
            or bool(meta.get("anomaly_flag"))
            or bool(meta.get("exception_flag"))
            or rpe_surprise >= 0.35
            or bool(meta.get("constraints"))
        ):
            return "keep"
        if score >= self.config.keep_threshold:
            return "keep"
        if score >= self.config.decay_threshold:
            return "decay"
        if score >= self.config.silence_threshold:
            return "silence"

        # Safety guard for high-risk actions: never compress/delete a memory that
        # is depended on, important, or high-value-and-recent, regardless of score.
        try:
            imp = float(meta.get("importance") or 0.0)
            acc = int(meta.get("access_count") or 0)
            age_raw = meta.get("age_days")
            age = int(age_raw) if age_raw is not None else 999
            dep = int(meta.get("dependency_count") or 0)
        except (TypeError, ValueError):
            imp, acc, age, dep = 0.0, 0, 999, 0
        if dep > 0 or imp >= 0.7 or (acc >= 5 and age <= 30):
            return "keep"
        if score >= self.config.compress_threshold:
            return "compress"
        return "delete"
