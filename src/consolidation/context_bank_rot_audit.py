"""Context Bank Rot Audit: batch consistency checks across SemanticFact/context banks.

Individually plausible memory entries can pass per-entry validation yet disagree as a
set (e.g. counting the same entity differently, drifting in units/conventions, or
forming transitive cycles). ``ContextBankRotAuditor`` executes idle micro-sleep batch
sweeps:
1. Entity-Clustered Grouping: clusters ``SemanticFact`` or context-bank entries by
   canonical ``(entity, predicate)`` and inspects relational graphs per bank.
2. Pairwise Contradiction & Opposite-Counting Sweep: flags pairwise disagreements on
   normalized values, booleans, polarity, and numeric counts.
3. Unit & Convention-Drift Sweep: detects mixed units (e.g. ``ms`` vs ``s``,
   ``usd`` vs ``eur``), mixed scale conventions (e.g. ratio vs percent), or mixed
   counting conventions (e.g. inclusive vs exclusive).
4. Transitive Cycle Sweep: detects directed cycles across ordering/dependency/causal
   edges (``A -> B -> C -> A``) using iterative DFS without recursion-depth risk.
5. Minority Quarantine & Rejection Stubs: picks the majority value/convention per
   cluster, quarantines minority outliers (``epistemic_state='quarantined'``), and
   logs structured ``RejectionReasonStub`` records instead of deleting entries.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..memory.neocortical.schemas import SemanticFact

DRIFT_PAIRWISE_CONTRADICTION = "pairwise_contradiction"
DRIFT_OPPOSITE_COUNTING = "opposite_counting"
DRIFT_UNIT_CONVENTION = "unit_or_convention_drift"
DRIFT_TRANSITIVE_CYCLE = "transitive_cycle"

EPISTEMIC_ACTIVE = "active"
EPISTEMIC_QUARANTINED = "quarantined"

_ORDERING_PREDICATES = frozenset(
    {
        "precedes",
        "before",
        "blocks",
        "depends_on",
        "requires",
        "causes",
        "parent_of",
        "greater_than",
        "supersedes",
        "ordered_before",
    }
)

_TRUE_TOKENS = frozenset({"true", "yes", "enabled", "allow", "allowed", "active", "on", "1"})
_FALSE_TOKENS = frozenset({"false", "no", "disabled", "deny", "denied", "inactive", "off", "0"})


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def _try_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _normalize_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "bool:true" if value else "bool:false"
    num = _try_float(value)
    if num is not None:
        return f"num:{num:g}"
    low = _norm(value)
    if low in _TRUE_TOKENS:
        return "bool:true"
    if low in _FALSE_TOKENS:
        return "bool:false"
    return f"str:{low}"


@dataclass(frozen=True)
class ContextBankEntry:
    """Normalized view of a ``SemanticFact`` or raw context-bank entry."""

    entry_id: str
    bank_id: str
    entity: str
    predicate: str
    value: Any
    unit: str = ""
    convention: str = ""
    confidence: float = 0.8
    evidence_count: int = 1
    epistemic_state: str = EPISTEMIC_ACTIVE
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cluster_key(self) -> tuple[str, str]:
        return (_norm(self.entity), _norm(self.predicate))

    @classmethod
    def coerce(
        cls,
        item: ContextBankEntry | SemanticFact | Mapping[str, Any],
        *,
        default_bank_id: str = "default",
    ) -> ContextBankEntry:
        if isinstance(item, cls):
            return item
        if isinstance(item, SemanticFact):
            tags = [str(t) for t in item.context_tags]
            unit = ""
            convention = ""
            for tag in tags:
                low = tag.lower()
                if low.startswith("unit:"):
                    unit = low[5:]
                elif low.startswith("convention:"):
                    convention = low[11:]
            return cls(
                entry_id=item.id,
                bank_id=item.tenant_id or default_bank_id,
                entity=_norm(item.subject) or _norm(item.key),
                predicate=_norm(item.predicate) or "value",
                value=item.value,
                unit=unit,
                convention=convention,
                confidence=float(item.confidence),
                evidence_count=int(item.evidence_count),
                epistemic_state=EPISTEMIC_ACTIVE if item.is_current else EPISTEMIC_QUARANTINED,
                metadata={"key": item.key, "category": str(item.category)},
            )
        if isinstance(item, Mapping):
            meta = dict(item.get("metadata") or {})
            return cls(
                entry_id=str(item.get("entry_id") or item.get("id") or ""),
                bank_id=str(item.get("bank_id") or item.get("tenant_id") or default_bank_id),
                entity=_norm(item.get("entity") or item.get("subject") or item.get("key")),
                predicate=_norm(item.get("predicate") or "value"),
                value=item.get("value"),
                unit=_norm(item.get("unit") or meta.get("unit")),
                convention=_norm(item.get("convention") or meta.get("convention")),
                confidence=float(item.get("confidence", 0.8)),
                evidence_count=int(item.get("evidence_count", 1)),
                epistemic_state=str(item.get("epistemic_state") or EPISTEMIC_ACTIVE),
                metadata=meta,
            )
        raise TypeError(f"Unsupported context bank entry type: {type(item)!r}")


@dataclass(frozen=True)
class PairwiseRotFinding:
    """Pairwise disagreement detected inside an entity cluster."""

    cluster_key: str
    entry_a_id: str
    entry_b_id: str
    drift_type: str
    detail: str


@dataclass(frozen=True)
class TransitiveCycleFinding:
    """Directed cycle across relational entries in a context bank."""

    predicate_group: str
    cycle_entities: tuple[str, ...]
    edge_entry_ids: tuple[str, ...]
    quarantined_entry_id: str


@dataclass(frozen=True)
class RejectionReasonStub:
    """Structured rejection stub logged when quarantining an inconsistent entry."""

    entry_id: str
    bank_id: str
    cluster_key: str
    drift_type: str
    majority_signature: str
    observed_signature: str
    reason: str
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class QuarantinedBankEntry:
    """Quarantined outlier entry emitted alongside active majority survivors."""

    entry: ContextBankEntry
    epistemic_state: str
    drift_type: str
    stub: RejectionReasonStub


@dataclass(frozen=True)
class ContextBankRotReport:
    """Batch consistency audit report for a context bank / SemanticFact set."""

    bank_id: str
    total_entries: int
    flagged_count: int
    rot_score: float
    flagged_entry_ids: tuple[str, ...]
    quarantined_entry_ids: tuple[str, ...]
    surviving_entry_ids: tuple[str, ...]
    pairwise_findings: tuple[PairwiseRotFinding, ...]
    transitive_cycles: tuple[TransitiveCycleFinding, ...]
    quarantined_entries: tuple[QuarantinedBankEntry, ...]
    rejection_stubs: tuple[RejectionReasonStub, ...]
    cluster_majorities: dict[str, str]


class ContextBankRotAuditor:
    """Runs entity-clustered batch consistency audits over context banks."""

    def __init__(
        self,
        *,
        ordering_predicates: Iterable[str] | None = None,
        numeric_tolerance: float = 1e-6,
    ) -> None:
        self._ordering_predicates: frozenset[str] = (
            frozenset(_norm(p) for p in ordering_predicates if _norm(p))
            if ordering_predicates is not None
            else _ORDERING_PREDICATES
        )
        self._numeric_tolerance = max(0.0, float(numeric_tolerance))

    def _values_contradict(self, a: ContextBankEntry, b: ContextBankEntry) -> str | None:
        num_a = _try_float(a.value)
        num_b = _try_float(b.value)
        if num_a is not None and num_b is not None:
            if abs(num_a - num_b) > self._numeric_tolerance:
                return DRIFT_OPPOSITE_COUNTING
            return None
        sig_a = _normalize_scalar(a.value)
        sig_b = _normalize_scalar(b.value)
        if sig_a != sig_b:
            return DRIFT_PAIRWISE_CONTRADICTION
        return None

    @staticmethod
    def _convention_signature(entry: ContextBankEntry) -> str:
        return f"unit={_norm(entry.unit)}|conv={_norm(entry.convention)}"

    @staticmethod
    def _entry_rank_key(entry: ContextBankEntry) -> tuple[int, float, str]:
        return (int(entry.evidence_count), float(entry.confidence), entry.entry_id)

    def _pick_majority_signature(
        self,
        cluster: Sequence[ContextBankEntry],
        signature_fn: Any,
    ) -> str:
        counts: dict[str, int] = defaultdict(int)
        evidence_sums: dict[str, int] = defaultdict(int)
        conf_sums: dict[str, float] = defaultdict(float)
        for item in cluster:
            sig = signature_fn(item)
            counts[sig] += 1
            evidence_sums[sig] += int(item.evidence_count)
            conf_sums[sig] += float(item.confidence)
        return max(
            counts.keys(),
            key=lambda s: (counts[s], evidence_sums[s], conf_sums[s], s),
        )

    def _detect_transitive_cycles(
        self,
        entries: Sequence[ContextBankEntry],
    ) -> list[TransitiveCycleFinding]:
        by_pred: dict[str, list[ContextBankEntry]] = defaultdict(list)
        for entry in entries:
            pred = _norm(entry.predicate)
            if pred in self._ordering_predicates:
                target = _norm(entry.value)
                if target:
                    by_pred[pred].append(entry)

        findings: list[TransitiveCycleFinding] = []
        seen_cycle_keys: set[tuple[str, tuple[str, ...]]] = set()

        for pred, pred_entries in sorted(by_pred.items()):
            adj: dict[str, list[tuple[str, ContextBankEntry]]] = defaultdict(list)
            for item in pred_entries:
                src = _norm(item.entity)
                dst = _norm(item.value)
                if src and dst:
                    adj[src].append((dst, item))

            # Iterative cycle search from sorted nodes
            nodes = sorted(adj.keys())
            for start in nodes:
                stack: list[tuple[str, list[str], list[ContextBankEntry]]] = [(start, [start], [])]
                visited_local: set[tuple[str, str]] = set()
                while stack:
                    curr, path, edge_path = stack.pop()
                    for nxt, edge_entry in adj.get(curr, ()):
                        if nxt == start and edge_path:
                            full_edges = [*edge_path, edge_entry]
                            cycle_nodes = tuple([*path, start])
                            # Canonical rotation key over inner cycle nodes
                            inner = cycle_nodes[:-1]
                            min_idx = min(range(len(inner)), key=lambda idx: inner[idx])
                            canon = tuple(inner[min_idx:] + inner[:min_idx])
                            if (pred, canon) not in seen_cycle_keys:
                                seen_cycle_keys.add((pred, canon))
                                weakest = min(full_edges, key=self._entry_rank_key)
                                findings.append(
                                    TransitiveCycleFinding(
                                        predicate_group=pred,
                                        cycle_entities=cycle_nodes,
                                        edge_entry_ids=tuple(e.entry_id for e in full_edges),
                                        quarantined_entry_id=weakest.entry_id,
                                    )
                                )
                        elif nxt not in path and (curr, nxt) not in visited_local:
                            visited_local.add((curr, nxt))
                            stack.append((nxt, [*path, nxt], [*edge_path, edge_entry]))
        return findings

    def audit_bank(
        self,
        entries: Iterable[ContextBankEntry | SemanticFact | Mapping[str, Any]],
        *,
        bank_id: str = "default",
    ) -> ContextBankRotReport:
        """Execute entity-clustered pairwise, unit/convention, and cycle sweeps."""
        normalized = [ContextBankEntry.coerce(e, default_bank_id=bank_id) for e in entries]
        if not normalized:
            return ContextBankRotReport(
                bank_id=bank_id,
                total_entries=0,
                flagged_count=0,
                rot_score=0.0,
                flagged_entry_ids=(),
                quarantined_entry_ids=(),
                surviving_entry_ids=(),
                pairwise_findings=(),
                transitive_cycles=(),
                quarantined_entries=(),
                rejection_stubs=(),
                cluster_majorities={},
            )

        clusters: dict[tuple[str, str], list[ContextBankEntry]] = defaultdict(list)
        for item in normalized:
            clusters[item.cluster_key].append(item)

        pairwise_findings: list[PairwiseRotFinding] = []
        flagged_ids: set[str] = set()
        quarantined_map: dict[str, QuarantinedBankEntry] = {}
        rejection_stubs: list[RejectionReasonStub] = []
        cluster_majorities: dict[str, str] = {}

        for (entity, pred), cluster in sorted(clusters.items()):
            cluster_str = f"{entity}:{pred}"
            # Skip multi-edge ordering graphs during pairwise scalar contradiction checks
            # unless two entries actually carry identical scalar signatures? No, ordering
            # edges naturally have distinct targets (A->B, A->C). Only audit pairwise
            # scalar contradiction when predicate is non-ordering.
            if pred in self._ordering_predicates:
                continue

            # 1) Convention / unit drift check across cluster
            conv_sigs = {self._convention_signature(c) for c in cluster}
            has_unit_or_conv = any(c.unit or c.convention for c in cluster)
            if has_unit_or_conv and len(conv_sigs) > 1:
                maj_conv = self._pick_majority_signature(cluster, self._convention_signature)
                cluster_majorities[f"{cluster_str}#convention"] = maj_conv
                for i in range(len(cluster)):
                    for j in range(i + 1, len(cluster)):
                        sig_i = self._convention_signature(cluster[i])
                        sig_j = self._convention_signature(cluster[j])
                        if sig_i != sig_j:
                            pairwise_findings.append(
                                PairwiseRotFinding(
                                    cluster_key=cluster_str,
                                    entry_a_id=cluster[i].entry_id,
                                    entry_b_id=cluster[j].entry_id,
                                    drift_type=DRIFT_UNIT_CONVENTION,
                                    detail=f"{sig_i} vs {sig_j}",
                                )
                            )
                for item in cluster:
                    obs_conv = self._convention_signature(item)
                    if obs_conv != maj_conv:
                        flagged_ids.add(item.entry_id)
                        if item.entry_id not in quarantined_map:
                            stub = RejectionReasonStub(
                                entry_id=item.entry_id,
                                bank_id=bank_id,
                                cluster_key=cluster_str,
                                drift_type=DRIFT_UNIT_CONVENTION,
                                majority_signature=maj_conv,
                                observed_signature=obs_conv,
                                reason="minority_unit_or_convention_quarantined",
                            )
                            rejection_stubs.append(stub)
                            quarantined_map[item.entry_id] = QuarantinedBankEntry(
                                entry=item,
                                epistemic_state=EPISTEMIC_QUARANTINED,
                                drift_type=DRIFT_UNIT_CONVENTION,
                                stub=stub,
                            )

            # 2) Pairwise contradiction & opposite-counting sweep
            if len(cluster) > 1:
                cluster_drifts: list[str] = []
                for i in range(len(cluster)):
                    for j in range(i + 1, len(cluster)):
                        drift = self._values_contradict(cluster[i], cluster[j])
                        if drift is not None:
                            cluster_drifts.append(drift)
                            flagged_ids.add(cluster[i].entry_id)
                            flagged_ids.add(cluster[j].entry_id)
                            pairwise_findings.append(
                                PairwiseRotFinding(
                                    cluster_key=cluster_str,
                                    entry_a_id=cluster[i].entry_id,
                                    entry_b_id=cluster[j].entry_id,
                                    drift_type=drift,
                                    detail=f"{cluster[i].value!r} vs {cluster[j].value!r}",
                                )
                            )
                if cluster_drifts:
                    maj_val = self._pick_majority_signature(
                        cluster, lambda e: _normalize_scalar(e.value)
                    )
                    cluster_majorities[cluster_str] = maj_val
                    dominant_drift = (
                        DRIFT_OPPOSITE_COUNTING
                        if DRIFT_OPPOSITE_COUNTING in cluster_drifts
                        else DRIFT_PAIRWISE_CONTRADICTION
                    )
                    # Determine majority entry ids; if a tie occurs, keep the highest-ranked
                    # entry with maj_val and quarantine conflicting minority/tie outliers.
                    maj_candidates = [c for c in cluster if _normalize_scalar(c.value) == maj_val]
                    keep_ids = {c.entry_id for c in maj_candidates}
                    for item in cluster:
                        obs_val = _normalize_scalar(item.value)
                        if item.entry_id not in keep_ids and item.entry_id not in quarantined_map:
                            stub = RejectionReasonStub(
                                entry_id=item.entry_id,
                                bank_id=bank_id,
                                cluster_key=cluster_str,
                                drift_type=dominant_drift,
                                majority_signature=maj_val,
                                observed_signature=obs_val,
                                reason="minority_contradiction_outlier_quarantined",
                            )
                            rejection_stubs.append(stub)
                            quarantined_map[item.entry_id] = QuarantinedBankEntry(
                                entry=item,
                                epistemic_state=EPISTEMIC_QUARANTINED,
                                drift_type=dominant_drift,
                                stub=stub,
                            )

        # 3) Transitive cycle sweep
        cycle_findings = self._detect_transitive_cycles(normalized)
        entry_lookup = {e.entry_id: e for e in normalized}
        for cyc in cycle_findings:
            for eid in cyc.edge_entry_ids:
                flagged_ids.add(eid)
            q_id = cyc.quarantined_entry_id
            if q_id in entry_lookup and q_id not in quarantined_map:
                q_entry = entry_lookup[q_id]
                stub = RejectionReasonStub(
                    entry_id=q_id,
                    bank_id=bank_id,
                    cluster_key=f"{q_entry.entity}:{cyc.predicate_group}",
                    drift_type=DRIFT_TRANSITIVE_CYCLE,
                    majority_signature="acyclic_dag",
                    observed_signature=" -> ".join(cyc.cycle_entities),
                    reason="weakest_edge_in_transitive_cycle_quarantined",
                )
                rejection_stubs.append(stub)
                quarantined_map[q_id] = QuarantinedBankEntry(
                    entry=q_entry,
                    epistemic_state=EPISTEMIC_QUARANTINED,
                    drift_type=DRIFT_TRANSITIVE_CYCLE,
                    stub=stub,
                )

        total = len(normalized)
        flagged_sorted = tuple(sorted(flagged_ids))
        quarantined_sorted = tuple(sorted(quarantined_map.keys()))
        surviving_sorted = tuple(
            sorted(e.entry_id for e in normalized if e.entry_id not in quarantined_map)
        )
        rot_score = round(len(flagged_sorted) / float(total), 6) if total > 0 else 0.0

        return ContextBankRotReport(
            bank_id=bank_id,
            total_entries=total,
            flagged_count=len(flagged_sorted),
            rot_score=rot_score,
            flagged_entry_ids=flagged_sorted,
            quarantined_entry_ids=quarantined_sorted,
            surviving_entry_ids=surviving_sorted,
            pairwise_findings=tuple(pairwise_findings),
            transitive_cycles=tuple(cycle_findings),
            quarantined_entries=tuple(quarantined_map[k] for k in quarantined_sorted),
            rejection_stubs=tuple(rejection_stubs),
            cluster_majorities=cluster_majorities,
        )


__all__ = [
    "DRIFT_OPPOSITE_COUNTING",
    "DRIFT_PAIRWISE_CONTRADICTION",
    "DRIFT_TRANSITIVE_CYCLE",
    "DRIFT_UNIT_CONVENTION",
    "EPISTEMIC_ACTIVE",
    "EPISTEMIC_QUARANTINED",
    "ContextBankEntry",
    "ContextBankRotAuditor",
    "ContextBankRotReport",
    "PairwiseRotFinding",
    "QuarantinedBankEntry",
    "RejectionReasonStub",
    "TransitiveCycleFinding",
]
