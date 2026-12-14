"""Declarative TTL-bound structured falsifiers for negative and rationale-bearing records.

Evaluates structured falsifiers passively at recall and consolidation time using
PURE DECLARATIVE DATA PREDICATES ONLY (zero `eval`, zero `exec`, zero regexes):
1. Schema: `{field, operator, threshold_value, stale_after, falsifier_written_at, observation_at}`.
2. Pre-registration ordering: enforces `falsifier_written_at <= observation_at`,
   flagging post-hoc rationalizations as `confirmation_not_check`.
3. Context-diff deferral ban: ignores `context_looks_unchanged` heuristics; once
   `now > stale_after` (and not already verified in `current_cycle`), forces demotion
   to `stale_hypothesis_recheck_required`.
4. Live-state overturning: when the declarative predicate matches `live_state`, marks
   the negative/rationale record `falsified_overturned`.
"""

from __future__ import annotations

from collections.abc import Container, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

SUPPORTED_FALSIFIER_OPERATORS: frozenset[str] = frozenset(
    {
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "in",
        "not_in",
        "exists",
        "not_exists",
        "contains",
    }
)

_MISSING_SENTINEL = object()


def _parse_utc(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _resolve_field_path(state: Mapping[str, Any], field_path: str) -> Any:
    """Safely traverse dotted keys in `state` in O(depth) with zero code execution."""
    if field_path in state:
        return state[field_path]
    current: Any = state
    for part in field_path.split("."):
        if not part:
            return _MISSING_SENTINEL
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return _MISSING_SENTINEL
    return current


def _evaluate_declarative_operator(operator: str, observed: Any, threshold: Any) -> bool:
    """Evaluate a whitelisted declarative comparison operator safely."""
    if operator == "exists":
        return observed is not _MISSING_SENTINEL and observed is not None
    if operator == "not_exists":
        return observed is _MISSING_SENTINEL or observed is None

    if observed is _MISSING_SENTINEL:
        return False

    if operator == "==":
        return bool(observed == threshold)
    if operator == "!=":
        return bool(observed != threshold)
    if operator in {"<", "<=", ">", ">="}:
        if observed is None or threshold is None:
            return False
        if isinstance(observed, bool) or isinstance(threshold, bool):
            return False
        try:
            if operator == "<":
                return bool(observed < threshold)
            if operator == "<=":
                return bool(observed <= threshold)
            if operator == ">":
                return bool(observed > threshold)
            return bool(observed >= threshold)
        except TypeError:
            return False
    if operator == "in":
        return isinstance(threshold, Container) and observed in threshold
    if operator == "not_in":
        return isinstance(threshold, Container) and observed not in threshold
    if operator == "contains":
        return isinstance(observed, Container) and threshold in observed
    raise ValueError(f"Unsupported falsifier operator: {operator!r}")


@dataclass(frozen=True)
class StructuredFalsifier:
    """Declarative falsifier attached to a negative assertion or rationale record."""

    field: str
    operator: str
    threshold_value: Any = None
    stale_after: datetime | None = None
    falsifier_written_at: datetime | None = None
    observation_at: datetime | None = None
    then_framing: str = ""
    last_verified_cycle: str | None = None

    def __post_init__(self) -> None:
        norm_field = (self.field or "").strip()
        if not norm_field:
            raise ValueError("StructuredFalsifier.field must be non-empty")
        norm_op = (self.operator or "").strip()
        if norm_op not in SUPPORTED_FALSIFIER_OPERATORS:
            raise ValueError(
                f"Unsupported StructuredFalsifier.operator={norm_op!r}; "
                f"allowed={sorted(SUPPORTED_FALSIFIER_OPERATORS)}"
            )
        object.__setattr__(self, "field", norm_field)
        object.__setattr__(self, "operator", norm_op)
        if self.falsifier_written_at is None:
            object.__setattr__(self, "falsifier_written_at", datetime.now(UTC))
        else:
            object.__setattr__(self, "falsifier_written_at", _parse_utc(self.falsifier_written_at))
        if self.stale_after is not None:
            object.__setattr__(self, "stale_after", _parse_utc(self.stale_after))
        if self.observation_at is not None:
            object.__setattr__(self, "observation_at", _parse_utc(self.observation_at))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StructuredFalsifier:
        written_at = _parse_utc(data.get("falsifier_written_at") or data.get("asserted_at"))
        stale_after = _parse_utc(data.get("stale_after"))
        if stale_after is None and data.get("ttl_seconds") is not None and written_at is not None:
            stale_after = written_at + timedelta(seconds=max(0.0, float(data["ttl_seconds"])))
        obs_at = _parse_utc(data.get("observation_at"))
        last_cycle = data.get("last_verified_cycle")
        return cls(
            field=str(data.get("field") or ""),
            operator=str(data.get("operator") or ""),
            threshold_value=data.get("threshold_value"),
            stale_after=stale_after,
            falsifier_written_at=written_at or datetime.now(UTC),
            observation_at=obs_at,
            then_framing=str(data.get("then_framing") or ""),
            last_verified_cycle=str(last_cycle) if last_cycle is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "operator": self.operator,
            "threshold_value": self.threshold_value,
            "stale_after": self.stale_after.isoformat() if self.stale_after else None,
            "falsifier_written_at": (
                self.falsifier_written_at.isoformat() if self.falsifier_written_at else None
            ),
            "observation_at": self.observation_at.isoformat() if self.observation_at else None,
            "then_framing": self.then_framing,
            "last_verified_cycle": self.last_verified_cycle,
        }


@dataclass(frozen=True)
class FalsifierEvaluationVerdict:
    """Outcome of passively evaluating a `StructuredFalsifier` against live state and TTL."""

    status: str
    falsified: bool
    expired: bool
    post_hoc_rationalization: bool
    demoted_to_hypothesis: bool
    observed_value: Any = None
    age_seconds: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "falsified": self.falsified,
            "expired": self.expired,
            "post_hoc_rationalization": self.post_hoc_rationalization,
            "demoted_to_hypothesis": self.demoted_to_hypothesis,
            "observed_value": None
            if self.observed_value is _MISSING_SENTINEL
            else self.observed_value,
            "age_seconds": round(self.age_seconds, 3),
            "reason": self.reason,
        }


def evaluate_structured_falsifier(
    falsifier: StructuredFalsifier,
    live_state: Mapping[str, Any] | None = None,
    *,
    observation_at: datetime | str | None = None,
    now: datetime | str | None = None,
    current_cycle: str | None = None,
    context_looks_unchanged: bool = False,
) -> FalsifierEvaluationVerdict:
    """Evaluate pre-registration order, declarative predicate, and hard TTL without deferral."""
    # Context-diff-based heuristic deferral is strictly forbidden.
    _ = context_looks_unchanged

    eval_now = _parse_utc(now) or datetime.now(UTC)
    written_at = falsifier.falsifier_written_at or eval_now
    age_s = max(0.0, (eval_now - written_at).total_seconds())
    eff_obs_at = _parse_utc(observation_at) or falsifier.observation_at

    # 1. Pre-registration ordering check: falsifier_written_at <= observation_at
    if eff_obs_at is not None and written_at > eff_obs_at:
        return FalsifierEvaluationVerdict(
            status="confirmation_not_check",
            falsified=False,
            expired=False,
            post_hoc_rationalization=True,
            demoted_to_hypothesis=True,
            age_seconds=age_s,
            reason=(
                f"Post-hoc rationalization detected: falsifier_written_at="
                f"{written_at.isoformat()} > observation_at={eff_obs_at.isoformat()}"
            ),
        )

    # 2. Declarative live-state predicate evaluation
    observed_val: Any = None
    if live_state is not None:
        raw_obs = _resolve_field_path(live_state, falsifier.field)
        observed_val = None if raw_obs is _MISSING_SENTINEL else raw_obs
        if _evaluate_declarative_operator(
            falsifier.operator,
            raw_obs,
            falsifier.threshold_value,
        ):
            return FalsifierEvaluationVerdict(
                status="falsified_overturned",
                falsified=True,
                expired=False,
                post_hoc_rationalization=False,
                demoted_to_hypothesis=True,
                observed_value=observed_val,
                age_seconds=age_s,
                reason=(
                    f"Falsifier predicate matched live state: "
                    f"{falsifier.field} {falsifier.operator} {falsifier.threshold_value!r} "
                    f"(observed={observed_val!r})"
                ),
            )

    # 3. Hard TTL / stale_after check (skip only if already verified in current_cycle within TTL)
    already_verified_this_cycle = bool(
        current_cycle is not None
        and falsifier.last_verified_cycle is not None
        and current_cycle == falsifier.last_verified_cycle
    )
    if (
        falsifier.stale_after is not None
        and eval_now > falsifier.stale_after
        and not already_verified_this_cycle
    ):
        return FalsifierEvaluationVerdict(
            status="stale_hypothesis_recheck_required",
            falsified=False,
            expired=True,
            post_hoc_rationalization=False,
            demoted_to_hypothesis=True,
            observed_value=observed_val,
            age_seconds=age_s,
            reason=(
                f"Negative/rationale record exceeded hard stale_after="
                f"{falsifier.stale_after.isoformat()}"
            ),
        )

    return FalsifierEvaluationVerdict(
        status="active_standing",
        falsified=False,
        expired=False,
        post_hoc_rationalization=False,
        demoted_to_hypothesis=False,
        observed_value=observed_val,
        age_seconds=age_s,
        reason="Falsifier pre-registered, un-triggered, and within TTL",
    )


def evaluate_metadata_falsifier(
    metadata: Mapping[str, Any] | None,
    *,
    live_state: Mapping[str, Any] | None = None,
    now: datetime | str | None = None,
    current_cycle: str | None = None,
) -> FalsifierEvaluationVerdict | None:
    """Extract and evaluate optional `structured_falsifier` / `falsifier_predicate` metadata."""
    if not isinstance(metadata, Mapping):
        return None
    raw_spec = metadata.get("structured_falsifier") or metadata.get("falsifier_predicate")
    if isinstance(raw_spec, StructuredFalsifier):
        spec = raw_spec
    elif isinstance(raw_spec, Mapping):
        try:
            spec = StructuredFalsifier.from_dict(raw_spec)
        except (TypeError, ValueError) as exc:
            return FalsifierEvaluationVerdict(
                status="invalid_predicate",
                falsified=False,
                expired=False,
                post_hoc_rationalization=False,
                demoted_to_hypothesis=True,
                reason=str(exc),
            )
    else:
        return None

    return evaluate_structured_falsifier(
        spec,
        live_state=live_state,
        now=now,
        current_cycle=current_cycle,
    )
