"""Condition-Carrying Read-Side Guards and Promotion Portability Tests.

Protects scope-keyed corrections from three residual failure modes using strictly
safe declarative predicates (ZERO ``eval`` / ``exec``):
1. Ternary Condition State: every read-side guard distinguishes
   ``verified_present``, ``verified_absent``, and ``unknown`` so a missing
   environment key never collapses into ``verified_absent``. Unknown and absent
   conditions keep the scoped correction dormant and surface its qualified form.
2. Rejustification Clock: tracks reuse-without-rejustification counts on
   condition-carrying corrections and requires fresh condition evidence once
   the reuse budget is exceeded.
3. Promotion Portability Gate: ``PromotionPortabilityTester`` evaluates a scoped
   rule across counterfactual target-scope states before allowing promotion to
   global scope.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

CONDITION_VERIFIED_PRESENT = "verified_present"
CONDITION_VERIFIED_ABSENT = "verified_absent"
CONDITION_UNKNOWN = "unknown"

OP_EQ = "eq"
OP_NE = "ne"
OP_IN = "in"
OP_NOT_IN = "not_in"
OP_GT = "gt"
OP_GTE = "gte"
OP_LT = "lt"
OP_LTE = "lte"
OP_PRESENT = "present"
OP_ABSENT = "absent"


def _op_eq(actual: Any, expected: Any) -> bool:
    return bool(actual == expected)


def _op_ne(actual: Any, expected: Any) -> bool:
    return bool(actual != expected)


def _op_in(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (str, bytes)):
        return str(actual) in expected
    if isinstance(expected, (list, tuple, set, frozenset)):
        return actual in expected
    return False


def _op_not_in(actual: Any, expected: Any) -> bool:
    return not _op_in(actual, expected)


def _op_gt(actual: Any, expected: Any) -> bool:
    return bool(actual > expected)


def _op_gte(actual: Any, expected: Any) -> bool:
    return bool(actual >= expected)


def _op_lt(actual: Any, expected: Any) -> bool:
    return bool(actual < expected)


def _op_lte(actual: Any, expected: Any) -> bool:
    return bool(actual <= expected)


def _op_present(actual: Any, _expected: Any) -> bool:
    return actual is not None and actual != ""


def _op_absent(actual: Any, _expected: Any) -> bool:
    return actual is None or actual == ""


_SAFE_PREDICATE_OPS: dict[str, Callable[[Any, Any], bool]] = {
    OP_EQ: _op_eq,
    OP_NE: _op_ne,
    OP_IN: _op_in,
    OP_NOT_IN: _op_not_in,
    OP_GT: _op_gt,
    OP_GTE: _op_gte,
    OP_LT: _op_lt,
    OP_LTE: _op_lte,
    OP_PRESENT: _op_present,
    OP_ABSENT: _op_absent,
}

VALID_GUARD_OPERATORS = frozenset(_SAFE_PREDICATE_OPS.keys())


@dataclass(frozen=True)
class EnvironmentalPredicate:
    """Declarative environmental predicate `{env_key, operator, expected_value}`."""

    env_key: str
    operator: str
    expected_value: Any = None

    def __post_init__(self) -> None:
        if not str(self.env_key or "").strip():
            raise ValueError("env_key must be non-empty.")
        op = str(self.operator or "").strip().lower()
        if op not in _SAFE_PREDICATE_OPS:
            raise ValueError(
                f"Unsupported declarative operator {self.operator!r}; "
                f"allowed={sorted(VALID_GUARD_OPERATORS)}"
            )
        object.__setattr__(self, "operator", op)

    def evaluate_ternary(self, env_context: Mapping[str, Any]) -> str:
        """Evaluate predicate into ternary state without collapsing absent/unknown."""
        if self.env_key not in env_context:
            return CONDITION_UNKNOWN
        actual = env_context[self.env_key]
        if actual is None and self.operator not in (OP_PRESENT, OP_ABSENT, OP_EQ, OP_NE):
            return CONDITION_UNKNOWN
        op_fn = _SAFE_PREDICATE_OPS[self.operator]
        try:
            matched = op_fn(actual, self.expected_value)
        except TypeError:
            return CONDITION_UNKNOWN
        return CONDITION_VERIFIED_PRESENT if matched else CONDITION_VERIFIED_ABSENT


@dataclass
class GuardedScopedCorrection:
    """Scope-keyed correction guarded by declarative environmental predicates."""

    rule_id: str
    preference: str
    source_scope: str
    predicates: tuple[EnvironmentalPredicate, ...]
    source_words: str
    expires_when: str = ""
    max_unrejustified_reuses: int = 3
    reuse_without_rejustification: int = 0
    rejustification_required: bool = False
    last_rejustified_at: datetime | None = None


@dataclass(frozen=True)
class ReadGuardEvaluation:
    """Read-side evaluation outcome for a condition-carrying correction."""

    rule_id: str
    fires: bool
    condition_state: str
    predicate_states: dict[str, str]
    surfaced_qualified_form: str
    rejustification_required: bool
    reuse_count: int
    reason: str


class ConditionCarryingGuard:
    """Evaluates declarative read-side guards with ternary states & rejustification clocks."""

    def __init__(self) -> None:
        self._rules: dict[str, GuardedScopedCorrection] = {}

    def register_correction(
        self,
        *,
        rule_id: str,
        preference: str,
        source_scope: str,
        predicates: Sequence[EnvironmentalPredicate | Mapping[str, Any]],
        source_words: str,
        expires_when: str = "",
        max_unrejustified_reuses: int = 3,
    ) -> GuardedScopedCorrection:
        parsed_preds = tuple(
            p
            if isinstance(p, EnvironmentalPredicate)
            else EnvironmentalPredicate(
                env_key=str(p["env_key"]),
                operator=str(p["operator"]),
                expected_value=p.get("expected_value"),
            )
            for p in predicates
        )
        if not parsed_preds:
            raise ValueError("ConditionCarryingGuard requires at least one declarative predicate.")
        rule = GuardedScopedCorrection(
            rule_id=rule_id,
            preference=preference,
            source_scope=source_scope,
            predicates=parsed_preds,
            source_words=source_words,
            expires_when=expires_when,
            max_unrejustified_reuses=max(1, int(max_unrejustified_reuses)),
        )
        self._rules[rule_id] = rule
        return rule

    def rejustify(
        self,
        rule_id: str,
        env_context: Mapping[str, Any],
        *,
        at: datetime | None = None,
    ) -> bool:
        """Reset rejustification clock when fresh environmental evidence confirms predicates."""
        rule = self._rules[rule_id]
        states = [p.evaluate_ternary(env_context) for p in rule.predicates]
        if all(s == CONDITION_VERIFIED_PRESENT for s in states):
            rule.reuse_without_rejustification = 0
            rule.rejustification_required = False
            rule.last_rejustified_at = at or datetime.now(UTC)
            return True
        return False

    def evaluate_read(
        self,
        rule_id: str,
        env_context: Mapping[str, Any],
        *,
        fresh_evidence_provided: bool = False,
    ) -> ReadGuardEvaluation:
        """Evaluate read-side guard, blocking on unknown, absent, or stale justification."""
        rule = self._rules[rule_id]
        pred_states: dict[str, str] = {}
        raw_states: list[str] = []
        for idx, pred in enumerate(rule.predicates):
            st = pred.evaluate_ternary(env_context)
            key_label = f"{pred.env_key}#{idx}" if pred.env_key in pred_states else pred.env_key
            pred_states[key_label] = st
            raw_states.append(st)

        # Aggregate ternary state: absent dominates, else unknown, else verified_present.
        if CONDITION_VERIFIED_ABSENT in raw_states:
            agg_state = CONDITION_VERIFIED_ABSENT
        elif CONDITION_UNKNOWN in raw_states:
            agg_state = CONDITION_UNKNOWN
        else:
            agg_state = CONDITION_VERIFIED_PRESENT

        qualified_form = f"{rule.preference} [only while: {rule.source_words}]"

        if agg_state != CONDITION_VERIFIED_PRESENT:
            return ReadGuardEvaluation(
                rule_id=rule.rule_id,
                fires=False,
                condition_state=agg_state,
                predicate_states=pred_states,
                surfaced_qualified_form=qualified_form,
                rejustification_required=rule.rejustification_required,
                reuse_count=rule.reuse_without_rejustification,
                reason=f"dormant_condition_{agg_state}",
            )

        if fresh_evidence_provided:
            rule.reuse_without_rejustification = 0
            rule.rejustification_required = False
            rule.last_rejustified_at = datetime.now(UTC)
        else:
            if rule.rejustification_required or (
                rule.reuse_without_rejustification >= rule.max_unrejustified_reuses
            ):
                rule.rejustification_required = True
                return ReadGuardEvaluation(
                    rule_id=rule.rule_id,
                    fires=False,
                    condition_state=CONDITION_VERIFIED_PRESENT,
                    predicate_states=pred_states,
                    surfaced_qualified_form=qualified_form,
                    rejustification_required=True,
                    reuse_count=rule.reuse_without_rejustification,
                    reason="rejustification_clock_expired",
                )
            rule.reuse_without_rejustification += 1
            if rule.reuse_without_rejustification >= rule.max_unrejustified_reuses:
                rule.rejustification_required = True

        return ReadGuardEvaluation(
            rule_id=rule.rule_id,
            fires=True,
            condition_state=CONDITION_VERIFIED_PRESENT,
            predicate_states=pred_states,
            surfaced_qualified_form=qualified_form,
            rejustification_required=rule.rejustification_required,
            reuse_count=rule.reuse_without_rejustification,
            reason="condition_verified_present",
        )


@dataclass(frozen=True)
class CounterfactualTargetScope:
    """Counterfactual target-scope state used to test cross-context rule portability."""

    scope_id: str
    env_context: dict[str, Any]
    rule_should_hold: bool = True


@dataclass(frozen=True)
class PortabilityTestResult:
    """Result of testing whether a scoped rule is safe to promote globally."""

    rule_id: str
    promoted_to_global: bool
    portability_score: float
    total_scopes_tested: int
    passing_scope_ids: tuple[str, ...]
    failing_scope_ids: tuple[str, ...]
    durable_part: str
    rejection_reason: str = ""


class PromotionPortabilityTester:
    """Tests scoped corrections across counterfactual target scopes before global promotion."""

    def __init__(self, *, min_portability_score: float = 1.0) -> None:
        self._min_portability_score = max(0.0, min(1.0, float(min_portability_score)))

    def test_promotion(
        self,
        rule: GuardedScopedCorrection,
        target_scopes: Sequence[CounterfactualTargetScope],
    ) -> PortabilityTestResult:
        """Verify predicates hold across counterfactual target scopes before promoting."""
        if not target_scopes:
            return PortabilityTestResult(
                rule_id=rule.rule_id,
                promoted_to_global=False,
                portability_score=0.0,
                total_scopes_tested=0,
                passing_scope_ids=(),
                failing_scope_ids=(),
                durable_part=f"scoped:{rule.source_scope}:{rule.source_words}",
                rejection_reason="no_counterfactual_scopes_provided",
            )

        passing: list[str] = []
        failing: list[str] = []

        for scope in target_scopes:
            states = [p.evaluate_ternary(scope.env_context) for p in rule.predicates]
            holds = all(s == CONDITION_VERIFIED_PRESENT for s in states)
            if holds and scope.rule_should_hold:
                passing.append(scope.scope_id)
            else:
                failing.append(scope.scope_id)

        score = len(passing) / float(len(target_scopes))
        promoted = score >= self._min_portability_score and len(failing) == 0

        if promoted:
            return PortabilityTestResult(
                rule_id=rule.rule_id,
                promoted_to_global=True,
                portability_score=round(score, 6),
                total_scopes_tested=len(target_scopes),
                passing_scope_ids=tuple(passing),
                failing_scope_ids=tuple(failing),
                durable_part=rule.preference,
                rejection_reason="",
            )

        return PortabilityTestResult(
            rule_id=rule.rule_id,
            promoted_to_global=False,
            portability_score=round(score, 6),
            total_scopes_tested=len(target_scopes),
            passing_scope_ids=tuple(passing),
            failing_scope_ids=tuple(failing),
            durable_part=f"scoped_condition:{rule.source_words}",
            rejection_reason="failed_counterfactual_portability_gate",
        )


__all__ = [
    "CONDITION_UNKNOWN",
    "CONDITION_VERIFIED_ABSENT",
    "CONDITION_VERIFIED_PRESENT",
    "OP_ABSENT",
    "OP_EQ",
    "OP_GT",
    "OP_GTE",
    "OP_IN",
    "OP_LT",
    "OP_LTE",
    "OP_NE",
    "OP_NOT_IN",
    "OP_PRESENT",
    "VALID_GUARD_OPERATORS",
    "ConditionCarryingGuard",
    "CounterfactualTargetScope",
    "EnvironmentalPredicate",
    "GuardedScopedCorrection",
    "PortabilityTestResult",
    "PromotionPortabilityTester",
    "ReadGuardEvaluation",
]
