"""Premise Ledger: tracks foundational basis memories and world-state predicates for decisions.

Implements Doyle-style Truth Maintenance System (TMS) dependency tracking for derived
decisions, directives, and facts:
1. Indexes `basis_memory_ids` (typed by provenance: `documented`, `inferred_later`,
   `future_scenario`), declarative `premise_predicates`, and `assumed_unverified`
   presumptions per decision.
2. Emits `PremiseResistanceEvent` telemetry when decisions are written without a
   named basis, blocking `"settled"` status until `>= 1` basis premise is recorded.
3. Computes cycle-safe transitive `invalidated_dependents` when a foundational
   premise is forgotten/superseded or violated by a world-state delta, transitioning
   dependents to `unpriceable_with_trigger` and surfacing `premise_invalidated` at recall.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..forgetting.structured_falsifiers import (
    SUPPORTED_FALSIFIER_OPERATORS,
    _evaluate_declarative_operator,
    _resolve_field_path,
)

VALID_PREMISE_KINDS: frozenset[str] = frozenset({"documented", "inferred_later", "future_scenario"})


def _ensure_utc(val: datetime | str | None) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=UTC)
    raw = str(val).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


@dataclass(frozen=True)
class PremiseBasisRef:
    """Typed citation linking a derived decision/fact to a foundational memory."""

    premise_id: str
    premise_version: int = 1
    kind: str = "documented"
    cited_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        pid = (self.premise_id or "").strip()
        if not pid:
            raise ValueError("PremiseBasisRef.premise_id must be non-empty")
        norm_kind = (self.kind or "documented").strip().lower()
        if norm_kind not in VALID_PREMISE_KINDS:
            raise ValueError(
                f"Invalid PremiseBasisRef.kind={norm_kind!r}; allowed={sorted(VALID_PREMISE_KINDS)}"
            )
        object.__setattr__(self, "premise_id", pid)
        object.__setattr__(self, "kind", norm_kind)


@dataclass(frozen=True)
class PremisePredicateSpec:
    """Declarative world-state invariant that must hold for a decision to stay valid."""

    field: str
    operator: str
    expected_value: Any = None

    def __post_init__(self) -> None:
        norm_field = (self.field or "").strip()
        if not norm_field:
            raise ValueError("PremisePredicateSpec.field must be non-empty")
        norm_op = (self.operator or "").strip()
        if norm_op not in SUPPORTED_FALSIFIER_OPERATORS:
            raise ValueError(f"Unsupported PremisePredicateSpec.operator={norm_op!r}")
        object.__setattr__(self, "field", norm_field)
        object.__setattr__(self, "operator", norm_op)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PremisePredicateSpec:
        expected = (
            data["expected_value"]
            if "expected_value" in data
            else data.get("value", data.get("threshold_value"))
        )
        return cls(
            field=str(data.get("field") or ""),
            operator=str(data.get("operator") or "=="),
            expected_value=expected,
        )

    def holds_in(self, world_state: Mapping[str, Any]) -> bool:
        observed = _resolve_field_path(world_state, self.field)
        return _evaluate_declarative_operator(self.operator, observed, self.expected_value)


@dataclass(frozen=True)
class AssumedUnverifiedPresumption:
    """Uncited presumption carrying a named checker and expiry timestamp."""

    text: str
    checker: str
    expires_at: datetime | None = None


@dataclass(frozen=True)
class PremiseResistanceEvent:
    """Diagnostic emitted when a decision omits basis citations or assumed_unverified slots."""

    event_id: str
    tenant_id: str
    decision_id: str
    skipped_field: str
    author: str
    relitigation_audit_weight: float = 2.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": "premise_resistance",
            "event_id": self.event_id,
            "tenant_id": self.tenant_id,
            "decision_id": self.decision_id,
            "skipped_field": self.skipped_field,
            "author": self.author,
            "relitigation_audit_weight": self.relitigation_audit_weight,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class DecisionPremiseNode:
    """Registered premise dependencies and validity state for a derived decision/fact."""

    tenant_id: str
    decision_id: str
    basis: tuple[PremiseBasisRef, ...]
    premise_predicates: tuple[PremisePredicateSpec, ...]
    assumed_unverified: tuple[AssumedUnverifiedPresumption, ...]
    author: str = "system"
    decision_state: str = "settled"
    fallen_premises: list[str] = field(default_factory=list)
    invalidation_reason: str = ""


@dataclass(frozen=True)
class PremiseInvalidationResult:
    """Outcome of propagating fallen premises or world-state deltas through the ledger."""

    tenant_id: str
    trigger_premises: tuple[str, ...]
    invalidated_dependents: tuple[str, ...]
    cycles_detected: tuple[tuple[str, ...], ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "trigger_premises": list(self.trigger_premises),
            "invalidated_dependents": list(self.invalidated_dependents),
            "cycles_detected": [list(c) for c in self.cycles_detected],
            "reason": self.reason,
        }


class PremiseLedger:
    """Indexes decision premise graphs, propagates transitive invalidations, and checks deltas."""

    def __init__(self) -> None:
        self._nodes: dict[tuple[str, str], DecisionPremiseNode] = {}
        # Reverse edges: (tenant_id, premise_id) -> set of dependent decision_ids
        self._dependents_by_premise: dict[tuple[str, str], set[str]] = {}
        self._fallen_premise_ids: dict[str, set[str]] = {}
        self._resistance_events: list[PremiseResistanceEvent] = []

    @property
    def resistance_events(self) -> tuple[PremiseResistanceEvent, ...]:
        return tuple(self._resistance_events)

    def register_decision(
        self,
        tenant_id: str,
        decision_id: str,
        *,
        basis_memory_ids: Sequence[str | PremiseBasisRef] | None = None,
        premise_predicates: Sequence[PremisePredicateSpec | Mapping[str, Any]] | None = None,
        assumed_unverified: Sequence[AssumedUnverifiedPresumption | Mapping[str, Any]]
        | None = None,
        author: str = "agent",
        now: datetime | None = None,
    ) -> DecisionPremiseNode:
        """Register a decision's basis memories and predicates, emitting resistance telemetry if empty."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        d_id = str(decision_id).strip()
        if not d_id:
            raise ValueError("decision_id must be non-empty")

        parsed_basis: list[PremiseBasisRef] = []
        for item in basis_memory_ids or ():
            if isinstance(item, PremiseBasisRef):
                parsed_basis.append(item)
            else:
                pid = str(item).strip()
                if pid:
                    parsed_basis.append(PremiseBasisRef(premise_id=pid, cited_at=eval_now))

        parsed_preds: list[PremisePredicateSpec] = []
        for pred in premise_predicates or ():
            if isinstance(pred, PremisePredicateSpec):
                parsed_preds.append(pred)
            elif isinstance(pred, Mapping):
                parsed_preds.append(PremisePredicateSpec.from_dict(pred))

        if assumed_unverified is None:
            self._resistance_events.append(
                PremiseResistanceEvent(
                    event_id=f"pre-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    decision_id=d_id,
                    skipped_field="assumed_unverified",
                    author=author,
                    timestamp=eval_now,
                )
            )
            parsed_assumed: list[AssumedUnverifiedPresumption] = []
        else:
            parsed_assumed = []
            for raw_a in assumed_unverified:
                if isinstance(raw_a, AssumedUnverifiedPresumption):
                    parsed_assumed.append(raw_a)
                elif isinstance(raw_a, Mapping):
                    parsed_assumed.append(
                        AssumedUnverifiedPresumption(
                            text=str(raw_a.get("text") or ""),
                            checker=str(raw_a.get("checker") or "unassigned"),
                            expires_at=_ensure_utc(raw_a.get("expires_at")),
                        )
                    )

        has_basis = bool(parsed_basis or parsed_preds)
        if not has_basis:
            self._resistance_events.append(
                PremiseResistanceEvent(
                    event_id=f"pre-{uuid4().hex[:10]}",
                    tenant_id=t_key,
                    decision_id=d_id,
                    skipped_field="basis",
                    author=author,
                    timestamp=eval_now,
                )
            )

        initial_state = "settled" if has_basis else "unsettled_missing_basis"
        fallen_for_tenant = self._fallen_premise_ids.get(t_key, set())
        already_fallen = [b.premise_id for b in parsed_basis if b.premise_id in fallen_for_tenant]
        invalidation_reason = ""
        if already_fallen:
            initial_state = "unpriceable_with_trigger"
            invalidation_reason = f"Registered against already-fallen premise(s): {already_fallen}"

        node = DecisionPremiseNode(
            tenant_id=t_key,
            decision_id=d_id,
            basis=tuple(parsed_basis),
            premise_predicates=tuple(parsed_preds),
            assumed_unverified=tuple(parsed_assumed),
            author=author,
            decision_state=initial_state,
            fallen_premises=list(already_fallen),
            invalidation_reason=invalidation_reason,
        )
        self._nodes[(t_key, d_id)] = node
        for b in parsed_basis:
            self._dependents_by_premise.setdefault((t_key, b.premise_id), set()).add(d_id)
        return node

    def get_node(self, tenant_id: str, decision_id: str) -> DecisionPremiseNode | None:
        t_key = (tenant_id or "global").strip() or "global"
        return self._nodes.get((t_key, str(decision_id).strip()))

    def invalidate_premises(
        self,
        tenant_id: str,
        fallen_premise_ids: Sequence[str],
        *,
        reason: str = "premise_forgotten_or_superseded",
    ) -> PremiseInvalidationResult:
        """Walk reverse basis edges (cycle-safe) and transition all transitive dependents."""
        t_key = (tenant_id or "global").strip() or "global"
        seeds = tuple(
            dict.fromkeys(str(pid).strip() for pid in fallen_premise_ids if str(pid).strip())
        )
        fallen_bucket = self._fallen_premise_ids.setdefault(t_key, set())
        fallen_bucket.update(seeds)

        visited_premises: set[str] = set(seeds)
        invalidated_dependents: list[str] = []
        invalidated_set: set[str] = set()
        cycles_detected: list[tuple[str, ...]] = []

        # Queue entries: (current_premise_id, ancestor_path_tuple)
        queue: deque[tuple[str, tuple[str, ...]]] = deque((s, (s,)) for s in seeds)

        while queue:
            curr_id, path = queue.popleft()
            direct_deps = sorted(self._dependents_by_premise.get((t_key, curr_id), set()))
            for dep_id in direct_deps:
                if dep_id in path:
                    cycle_start = path.index(dep_id)
                    cycle = (*path[cycle_start:], dep_id)
                    if cycle not in cycles_detected:
                        cycles_detected.append(cycle)
                    continue

                node = self._nodes.get((t_key, dep_id))
                if node is not None:
                    node.decision_state = "unpriceable_with_trigger"
                    if curr_id not in node.fallen_premises:
                        node.fallen_premises.append(curr_id)
                    node.invalidation_reason = reason

                if dep_id not in invalidated_set:
                    invalidated_set.add(dep_id)
                    invalidated_dependents.append(dep_id)

                fallen_bucket.add(dep_id)
                if dep_id not in visited_premises:
                    visited_premises.add(dep_id)
                    queue.append((dep_id, (*path, dep_id)))
                else:
                    # Check if any downstream edge closes a cycle back into `path`
                    for next_dep in sorted(self._dependents_by_premise.get((t_key, dep_id), set())):
                        if next_dep in (*path, dep_id):
                            ext_path = (*path, dep_id)
                            c_idx = ext_path.index(next_dep)
                            cycle = (*ext_path[c_idx:], next_dep)
                            if cycle not in cycles_detected:
                                cycles_detected.append(cycle)

        return PremiseInvalidationResult(
            tenant_id=t_key,
            trigger_premises=seeds,
            invalidated_dependents=tuple(invalidated_dependents),
            cycles_detected=tuple(cycles_detected),
            reason=reason,
        )

    def evaluate_world_state_delta(
        self,
        tenant_id: str,
        world_state: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> PremiseInvalidationResult:
        """Query world-state deltas against registered premise predicates and propagate flips."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        directly_violated: list[str] = []

        for (node_tenant, dec_id), node in list(self._nodes.items()):
            if node_tenant != t_key:
                continue
            pred_failed = any(not pred.holds_in(world_state) for pred in node.premise_predicates)
            presumption_expired = any(
                a.expires_at is not None and eval_now > a.expires_at
                for a in node.assumed_unverified
            )
            if pred_failed or presumption_expired:
                node.decision_state = "unpriceable_with_trigger"
                why = (
                    "world_state_predicate_violated"
                    if pred_failed
                    else "assumed_unverified_expired"
                )
                node.invalidation_reason = why
                if why not in node.fallen_premises:
                    node.fallen_premises.append(why)
                directly_violated.append(dec_id)

        if not directly_violated:
            return PremiseInvalidationResult(
                tenant_id=t_key,
                trigger_premises=(),
                invalidated_dependents=(),
                cycles_detected=(),
                reason="world_state_consistent",
            )

        transitive = self.invalidate_premises(
            t_key,
            directly_violated,
            reason="world_state_delta_invalidation",
        )
        combined = tuple(dict.fromkeys([*directly_violated, *transitive.invalidated_dependents]))
        return PremiseInvalidationResult(
            tenant_id=t_key,
            trigger_premises=tuple(directly_violated),
            invalidated_dependents=combined,
            cycles_detected=transitive.cycles_detected,
            reason="world_state_delta_invalidation",
        )

    def evaluate_recall_status(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        world_state: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether a recalled decision/fact rests on an invalidated premise."""
        eval_now = now or datetime.now(UTC)
        t_key = (tenant_id or "global").strip() or "global"
        m_id = str(memory_id).strip()
        meta = metadata or {}

        fallen: list[str] = []
        reason = ""
        fallen_set = self._fallen_premise_ids.get(t_key, set())

        node = self._nodes.get((t_key, m_id))
        if node is not None:
            if node.decision_state == "unpriceable_with_trigger":
                fallen.extend(node.fallen_premises)
                reason = node.invalidation_reason or "ledger_premise_invalidated"
            for b in node.basis:
                if b.premise_id in fallen_set and b.premise_id not in fallen:
                    fallen.append(b.premise_id)
                    reason = reason or "basis_memory_forgotten_or_superseded"
            if world_state is not None:
                for pred in node.premise_predicates:
                    if not pred.holds_in(world_state):
                        tag = f"{pred.field}{pred.operator}{pred.expected_value!r}"
                        if tag not in fallen:
                            fallen.append(tag)
                        reason = reason or "world_state_predicate_violated"
                for asum in node.assumed_unverified:
                    if asum.expires_at is not None and eval_now > asum.expires_at:
                        tag = f"expired:{asum.text}"
                        if tag not in fallen:
                            fallen.append(tag)
                        reason = reason or "assumed_unverified_expired"

        # Also inspect inline metadata `basis_memory_ids` / `premise_predicates`
        raw_basis = meta.get("basis_memory_ids")
        if isinstance(raw_basis, Sequence) and not isinstance(raw_basis, (str, bytes)):
            for b_id in raw_basis:
                b_str = str(b_id).strip()
                if b_str and b_str in fallen_set and b_str not in fallen:
                    fallen.append(b_str)
                    reason = reason or "basis_memory_forgotten_or_superseded"

        raw_preds = meta.get("premise_predicates")
        if (
            world_state is not None
            and isinstance(raw_preds, Sequence)
            and not isinstance(raw_preds, (str, bytes))
        ):
            for p_raw in raw_preds:
                if isinstance(p_raw, Mapping):
                    try:
                        spec = PremisePredicateSpec.from_dict(p_raw)
                        if not spec.holds_in(world_state):
                            tag = f"{spec.field}{spec.operator}{spec.expected_value!r}"
                            if tag not in fallen:
                                fallen.append(tag)
                            reason = reason or "world_state_predicate_violated"
                    except (TypeError, ValueError):
                        continue

        if meta.get("premise_invalidated") is True and not fallen:
            fallen.append("explicit_metadata_flag")
            reason = str(meta.get("premise_invalidation_reason") or "explicit_metadata_flag")

        invalidated = len(fallen) > 0
        return {
            "premise_invalidated": invalidated,
            "decision_state": (
                "unpriceable_with_trigger"
                if invalidated
                else (node.decision_state if node is not None else "standing")
            ),
            "fallen_premises": fallen,
            "reason": reason,
            "serve_status_marker": "premise_invalidated" if invalidated else "",
        }
