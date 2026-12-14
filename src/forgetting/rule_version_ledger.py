"""Rule-version ledger for graded forgetting, consolidation, and eval rows (v3.4+ frontier).

Every graded/scored row carries the deterministic `(rule_id, rule_version, scorer_config_hash)`
tuple (`RuleStamp`) that judged it, paired with an `input_digest` of the graded inputs:
1. Prevents silent history rewriting: rule changes append new `GradedVerdictRow` records
   rather than overwriting historical verdicts in place.
2. Distinguishes `rule_change` (new rule + same inputs) from `input_change`
   (same rule + new inputs) and `rule_and_input_change`.
3. Identifies stale cohorts (`identify_regrade_cohort`) requiring re-grading whenever
   scoring rules, weights, or thresholds change.
4. Refuses undeclared cross-rule-version cohort comparisons (`CrossRuleVersionMismatchError`)
   unless an explicit `allow_rule_delta=True` flag is supplied.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from typing import Any


def _to_canonical_obj(obj: Any) -> Any:
    """Convert dataclasses, mappings, sets, and primitives into a canonical JSON-able tree."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_canonical_obj(asdict(obj))
    if isinstance(obj, Mapping):
        return {
            str(k): _to_canonical_obj(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, list | tuple):
        return [_to_canonical_obj(v) for v in obj]
    if isinstance(obj, set | frozenset):
        return sorted(_to_canonical_obj(v) for v in obj)
    if isinstance(obj, float):
        return round(obj, 8)
    if isinstance(obj, datetime):
        ts = obj if obj.tzinfo is not None else obj.replace(tzinfo=UTC)
        return ts.isoformat()
    return obj


def compute_scorer_config_hash(config: Any) -> str:
    """Compute deterministic SHA-256 hex digest over a scorer/grader rule configuration."""
    canonical = _to_canonical_obj(config)
    # Exclude purely descriptive version strings if embedded in config so config hash
    # specifically fingerprints the executable scoring math & thresholds.
    if isinstance(canonical, dict):
        canonical = {k: v for k, v in canonical.items() if k not in {"rule_id", "rule_version"}}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def compute_graded_input_digest(input_payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest over the inputs judged by a rule."""
    canonical = _to_canonical_obj(input_payload)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class CrossRuleVersionMismatchError(ValueError):
    """Raised when comparing graded rows across different rule versions without declaring delta."""


@dataclass(frozen=True)
class RuleStamp:
    """Deterministic identity of a scoring/grading rule configuration."""

    rule_id: str
    rule_version: str
    scorer_config_hash: str

    def to_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
            "scorer_config_hash": self.scorer_config_hash,
        }


@dataclass(frozen=True)
class GradedVerdictRow:
    """Immutable append-only verdict row pinned to the rule stamp and input digest."""

    verdict_seq: int
    row_id: str
    tenant_id: str
    rule_stamp: RuleStamp
    input_digest: str
    score: float
    verdict: str
    regrade_cause: str
    judged_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict_seq": self.verdict_seq,
            "row_id": self.row_id,
            "tenant_id": self.tenant_id,
            "rule_id": self.rule_stamp.rule_id,
            "rule_version": self.rule_stamp.rule_version,
            "scorer_config_hash": self.rule_stamp.scorer_config_hash,
            "input_digest": self.input_digest,
            "score": self.score,
            "verdict": self.verdict,
            "regrade_cause": self.regrade_cause,
            "judged_at": self.judged_at.isoformat(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RegradeCohortReport:
    """Audit summary identifying rows whose latest verdict used a stale rule version/hash."""

    active_rule_stamp: RuleStamp
    stale_row_ids: tuple[str, ...]
    current_row_ids: tuple[str, ...]
    stale_rule_stamps_seen: tuple[RuleStamp, ...] = field(default_factory=tuple)

    @property
    def needs_regrade_count(self) -> int:
        return len(self.stale_row_ids)


@dataclass(frozen=True)
class CrossRuleComparisonSummary:
    """Comparison summary between two graded cohorts with explicit rule-delta disclosure."""

    cohort_a_count: int
    cohort_b_count: int
    mean_score_delta: float
    verdict_flip_ids: tuple[str, ...]
    mixed_rule_versions_flagged: bool
    distinct_rule_stamps: tuple[RuleStamp, ...]


class RuleVersionLedger:
    """Append-only ledger stamping rule versions on graded rows and auditing re-grades."""

    def __init__(self) -> None:
        self._verdicts: list[GradedVerdictRow] = []
        self._by_row_rule: dict[tuple[str, str], list[GradedVerdictRow]] = {}

    def __len__(self) -> int:
        return len(self._verdicts)

    @property
    def verdicts(self) -> tuple[GradedVerdictRow, ...]:
        return tuple(self._verdicts)

    @staticmethod
    def build_stamp(
        rule_id: str,
        rule_version: str,
        scorer_config: Any,
    ) -> RuleStamp:
        r_id = (rule_id or "").strip()
        r_ver = (rule_version or "").strip()
        if not r_id or not r_ver:
            raise ValueError("rule_id and rule_version must be non-empty")
        return RuleStamp(
            rule_id=r_id,
            rule_version=r_ver,
            scorer_config_hash=compute_scorer_config_hash(scorer_config),
        )

    def record_grade(
        self,
        row_id: str,
        *,
        rule_stamp: RuleStamp,
        score: float,
        verdict: str,
        input_payload: Any = None,
        input_digest: str | None = None,
        tenant_id: str = "default",
        judged_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GradedVerdictRow:
        """Append a graded row pinned to `rule_stamp` without overwriting older verdicts."""
        norm_row_id = str(row_id).strip()
        if not norm_row_id:
            raise ValueError("row_id must be non-empty")
        ts = judged_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        resolved_input_digest = (
            str(input_digest).strip()
            if input_digest
            else compute_graded_input_digest(input_payload)
        )
        key = (norm_row_id, rule_stamp.rule_id)
        prior_list = self._by_row_rule.get(key, [])
        if not prior_list:
            cause = "initial_grade"
        else:
            prev = prior_list[-1]
            same_rule = prev.rule_stamp == rule_stamp
            same_input = prev.input_digest == resolved_input_digest
            if same_rule and same_input:
                cause = "repeat_identical"
            elif not same_rule and same_input:
                cause = "rule_change"
            elif same_rule and not same_input:
                cause = "input_change"
            else:
                cause = "rule_and_input_change"

        seq = len(self._verdicts) + 1
        entry = GradedVerdictRow(
            verdict_seq=seq,
            row_id=norm_row_id,
            tenant_id=(tenant_id or "default").strip() or "default",
            rule_stamp=rule_stamp,
            input_digest=resolved_input_digest,
            score=round(float(score), 6),
            verdict=str(verdict).strip(),
            regrade_cause=cause,
            judged_at=ts,
            metadata=dict(metadata or {}),
        )
        self._verdicts.append(entry)
        self._by_row_rule.setdefault(key, []).append(entry)
        return entry

    def history_for_row(
        self,
        row_id: str,
        *,
        rule_id: str | None = None,
    ) -> tuple[GradedVerdictRow, ...]:
        """Return chronological append-only grading history for `row_id`."""
        norm_row = str(row_id).strip()
        if rule_id is not None:
            return tuple(self._by_row_rule.get((norm_row, rule_id.strip()), ()))
        return tuple(v for v in self._verdicts if v.row_id == norm_row)

    def latest_for_row(
        self,
        row_id: str,
        *,
        rule_id: str,
    ) -> GradedVerdictRow | None:
        hist = self._by_row_rule.get((str(row_id).strip(), rule_id.strip()))
        return hist[-1] if hist else None

    def identify_regrade_cohort(
        self,
        active_stamp: RuleStamp,
        *,
        tenant_id: str | None = None,
    ) -> RegradeCohortReport:
        """Identify rows whose latest verdict for `active_stamp.rule_id` is outdated."""
        stale_ids: list[str] = []
        current_ids: list[str] = []
        stale_stamps: dict[tuple[str, str, str], RuleStamp] = {}

        for (row_id, r_id), hist in sorted(self._by_row_rule.items()):
            if r_id != active_stamp.rule_id or not hist:
                continue
            latest = hist[-1]
            if tenant_id is not None and latest.tenant_id != tenant_id:
                continue
            if latest.rule_stamp == active_stamp:
                current_ids.append(row_id)
            else:
                stale_ids.append(row_id)
                s_key = (
                    latest.rule_stamp.rule_id,
                    latest.rule_stamp.rule_version,
                    latest.rule_stamp.scorer_config_hash,
                )
                stale_stamps[s_key] = latest.rule_stamp

        return RegradeCohortReport(
            active_rule_stamp=active_stamp,
            stale_row_ids=tuple(stale_ids),
            current_row_ids=tuple(current_ids),
            stale_rule_stamps_seen=tuple(stale_stamps.values()),
        )

    def detect_silent_in_place_regrades(
        self,
        external_rows: Sequence[Mapping[str, Any]],
        *,
        rule_id: str,
    ) -> tuple[str, ...]:
        """Detect rows mutated externally in place without appending a matching rule verdict."""
        anomalies: list[str] = []
        for ext in external_rows:
            row_id = str(ext.get("row_id") or ext.get("memory_id") or "").strip()
            if not row_id:
                continue
            hist = self._by_row_rule.get((row_id, rule_id.strip()))
            if not hist:
                anomalies.append(row_id)
                continue
            ext_ver = str(ext.get("rule_version") or "").strip()
            ext_hash = str(ext.get("scorer_config_hash") or "").strip()
            ext_verdict = str(ext.get("verdict") or ext.get("suggested_action") or "").strip()
            ext_score_raw = ext.get("score", ext.get("total_score"))

            matched = [
                v
                for v in hist
                if (not ext_ver or v.rule_stamp.rule_version == ext_ver)
                and (not ext_hash or v.rule_stamp.scorer_config_hash == ext_hash)
            ]
            if not matched:
                anomalies.append(row_id)
                continue
            latest_match = matched[-1]
            score_mismatch = (
                ext_score_raw is not None and abs(float(ext_score_raw) - latest_match.score) > 1e-4
            )
            verdict_mismatch = bool(ext_verdict) and ext_verdict != latest_match.verdict
            if score_mismatch or verdict_mismatch:
                anomalies.append(row_id)

        return tuple(sorted(set(anomalies)))

    @staticmethod
    def compare_cohorts(
        cohort_a: Sequence[GradedVerdictRow],
        cohort_b: Sequence[GradedVerdictRow],
        *,
        allow_rule_delta: bool = False,
    ) -> CrossRuleComparisonSummary:
        """Compare two verdict cohorts, refusing mixed rule stamps unless explicitly declared."""
        all_rows = [*cohort_a, *cohort_b]
        stamps_map: dict[tuple[str, str, str], RuleStamp] = {}
        for row in all_rows:
            st = row.rule_stamp
            stamps_map[(st.rule_id, st.rule_version, st.scorer_config_hash)] = st

        distinct_stamps = tuple(stamps_map.values())
        mixed = len(distinct_stamps) > 1
        if mixed and not allow_rule_delta:
            raise CrossRuleVersionMismatchError(
                f"Refusing undeclared cross-rule comparison across {len(distinct_stamps)} "
                "distinct (rule_id, rule_version, scorer_config_hash) stamps; "
                "pass allow_rule_delta=True to compare across rule changes."
            )

        mean_a = sum(r.score for r in cohort_a) / len(cohort_a) if cohort_a else 0.0
        mean_b = sum(r.score for r in cohort_b) / len(cohort_b) if cohort_b else 0.0

        verdicts_a = {r.row_id: r.verdict for r in cohort_a}
        verdicts_b = {r.row_id: r.verdict for r in cohort_b}
        shared_ids = sorted(set(verdicts_a) & set(verdicts_b))
        flips = tuple(rid for rid in shared_ids if verdicts_a[rid] != verdicts_b[rid])

        return CrossRuleComparisonSummary(
            cohort_a_count=len(cohort_a),
            cohort_b_count=len(cohort_b),
            mean_score_delta=round(mean_b - mean_a, 6),
            verdict_flip_ids=flips,
            mixed_rule_versions_flagged=mixed,
            distinct_rule_stamps=distinct_stamps,
        )
