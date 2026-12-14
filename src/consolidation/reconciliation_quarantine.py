"""Reconciliation-Bearing Quarantine: delta ledgers and micro-sleep re-admission probes.

Prevents multi-agent memory quarantine from turning divergent agent branches into
permanent, unmergeable forks:
1. Non-Terminal Quarantine Delta Ledger: every quarantined multi-agent branch carries a
   ``QuarantineDeltaLedger`` tracking learned deltas, causal anchor refs, and a live
   ``readmission_score``.
2. Novelty-Ranked Scheduling: ranks agent sources by record novelty (fraction of unseen
   content/claim digests relative to the shared store) rather than mere online availability,
   preventing stale-but-online agents from starving novel divergent branches.
3. Declarative Readmission Probes: micro-sleep consolidation evaluates safe declarative
   ``ReadmissionProbe`` predicates (conflict resolution, required shared anchors, multi-agent
   corroboration, or named registered callables) and re-admits passing deltas with explicit
   merge lineage and ``0.5 ** fork_depth`` provenance confidence discounting.
4. Age-Based Horizon Escalation: ledgers exceeding ``max_quarantine_horizon`` without full
   reconciliation force an explicit provenance-logged decision instead of silent drift.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

BRANCH_QUARANTINED_ACTIVE = "quarantined_active"
BRANCH_PARTIALLY_RECONCILED = "partially_reconciled"
BRANCH_READMITTED_MERGED = "readmitted_merged"
BRANCH_ESCALATED_PERMANENT_FORK = "escalated_permanent_fork"
BRANCH_ESCALATED_ABSORBED_TOMBSTONED = "escalated_absorbed_with_tombstones"

ESCALATION_DECLARE_PERMANENT_FORK = "declare_permanent_fork"
ESCALATION_ABSORB_WITH_TOMBSTONES = "absorb_with_tombstones"


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def compute_delta_content_hash(claim_key: str, content_text: str) -> str:
    """Compute 16-hex SHA-256 content digest for novelty & conflict comparison."""
    norm = f"{claim_key.strip().lower()}|{' '.join(content_text.strip().lower().split())}"
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def _extract_shared_snapshot(
    shared_records: Sequence[Any],
) -> tuple[dict[str, set[str]], set[str]]:
    """Build ``(values_by_key, content_hashes)`` index over shared store records in O(N)."""
    values_by_key: dict[str, set[str]] = {}
    hashes: set[str] = set()

    for item in shared_records:
        rec = getattr(item, "record", item)
        if isinstance(rec, Mapping):
            key = str(rec.get("key") or rec.get("claim_key") or "").strip().lower()
            text = str(rec.get("text") or rec.get("value") or "").strip()
        else:
            key = str(getattr(rec, "key", None) or "").strip().lower()
            val = getattr(rec, "value", None)
            text = str(val if val is not None else (getattr(rec, "text", None) or "")).strip()
        norm_text = " ".join(text.lower().split())
        if key:
            values_by_key.setdefault(key, set()).add(norm_text)
        hashes.add(compute_delta_content_hash(key, text))
    return values_by_key, hashes


@dataclass(frozen=True)
class ReadmissionProbe:
    """Declarative condition gating re-admission of a quarantined delta into shared memory."""

    probe_id: str = field(default_factory=lambda: f"prb-{uuid4().hex[:10]}")
    required_shared_keys: tuple[str, ...] = ()
    forbid_conflicting_key: bool = True
    min_corroborating_agents: int = 1
    predicate_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "required_shared_keys": list(self.required_shared_keys),
            "forbid_conflicting_key": self.forbid_conflicting_key,
            "min_corroborating_agents": self.min_corroborating_agents,
            "predicate_name": self.predicate_name,
        }


@dataclass(frozen=True)
class QuarantineDeltaEntry:
    """Single learned record or state delta accumulated on a quarantined agent branch."""

    delta_id: str
    memory_id: str
    claim_key: str
    content_text: str
    content_hash: str
    confidence: float = 0.85
    causal_anchor_refs: tuple[str, ...] = ()
    corroborating_agents: tuple[str, ...] = ()
    readmission_probe: ReadmissionProbe = field(default_factory=ReadmissionProbe)
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_id": self.delta_id,
            "memory_id": self.memory_id,
            "claim_key": self.claim_key,
            "content_text": self.content_text,
            "content_hash": self.content_hash,
            "confidence": round(self.confidence, 6),
            "causal_anchor_refs": list(self.causal_anchor_refs),
            "corroborating_agents": list(self.corroborating_agents),
            "readmission_probe": self.readmission_probe.to_dict(),
            "recorded_at": self.recorded_at.isoformat(),
        }


@dataclass(frozen=True)
class ReconciledMergeRecord:
    """Lineage-bearing merge record emitted when a quarantined delta reconciles into shared memory."""

    merge_id: str
    tenant_id: str
    branch_id: str
    source_agent_id: str
    delta_id: str
    memory_id: str
    claim_key: str
    content_text: str
    content_hash: str
    fork_depth: int
    provenance_discount: float
    merged_confidence: float
    causal_anchor_refs: tuple[str, ...]
    corroborating_agents: tuple[str, ...]
    merged_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "merge_id": self.merge_id,
            "tenant_id": self.tenant_id,
            "branch_id": self.branch_id,
            "source_agent_id": self.source_agent_id,
            "delta_id": self.delta_id,
            "memory_id": self.memory_id,
            "claim_key": self.claim_key,
            "content_text": self.content_text,
            "content_hash": self.content_hash,
            "fork_depth": self.fork_depth,
            "provenance_discount": round(self.provenance_discount, 6),
            "merged_confidence": round(self.merged_confidence, 6),
            "causal_anchor_refs": list(self.causal_anchor_refs),
            "corroborating_agents": list(self.corroborating_agents),
            "merged_at": self.merged_at.isoformat(),
        }


@dataclass(frozen=True)
class EscalationDecisionRecord:
    """Explicit provenance decision forced when a quarantined ledger exceeds age horizon."""

    escalation_id: str
    tenant_id: str
    branch_id: str
    source_agent_id: str
    action_taken: str
    age_seconds: float
    unresolved_delta_ids: tuple[str, ...]
    tombstoned_conflict_keys: tuple[str, ...]
    decided_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "escalation_id": self.escalation_id,
            "tenant_id": self.tenant_id,
            "branch_id": self.branch_id,
            "source_agent_id": self.source_agent_id,
            "action_taken": self.action_taken,
            "age_seconds": round(self.age_seconds, 3),
            "unresolved_delta_ids": list(self.unresolved_delta_ids),
            "tombstoned_conflict_keys": list(self.tombstoned_conflict_keys),
            "decided_at": self.decided_at.isoformat(),
        }


@dataclass(frozen=True)
class SourceNoveltyScore:
    """Novelty-vs-availability ranking entry for multi-agent reconciliation scheduling."""

    source_agent_id: str
    branch_id: str
    total_records: int
    unseen_records: int
    novelty_fraction: float
    availability_score: float
    scheduling_priority: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_agent_id": self.source_agent_id,
            "branch_id": self.branch_id,
            "total_records": self.total_records,
            "unseen_records": self.unseen_records,
            "novelty_fraction": round(self.novelty_fraction, 6),
            "availability_score": round(self.availability_score, 6),
            "scheduling_priority": round(self.scheduling_priority, 6),
        }


@dataclass
class QuarantineDeltaLedger:
    """Per-branch non-terminal quarantine delta ledger with probe history."""

    branch_id: str
    tenant_id: str
    source_agent_id: str
    diverged_at: datetime
    fork_depth: int = 1
    availability_score: float = 0.5
    state: str = BRANCH_QUARANTINED_ACTIVE
    deltas: list[QuarantineDeltaEntry] = field(default_factory=list)
    reconciled_merges: list[ReconciledMergeRecord] = field(default_factory=list)
    causal_anchor_refs: set[str] = field(default_factory=set)
    readmission_score: float = 0.0
    last_probe_at: datetime | None = None
    probe_outcomes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "tenant_id": self.tenant_id,
            "source_agent_id": self.source_agent_id,
            "diverged_at": self.diverged_at.isoformat(),
            "fork_depth": self.fork_depth,
            "availability_score": round(self.availability_score, 6),
            "state": self.state,
            "pending_delta_count": len(self.deltas),
            "reconciled_merge_count": len(self.reconciled_merges),
            "deltas": [d.to_dict() for d in self.deltas],
            "causal_anchor_refs": sorted(self.causal_anchor_refs),
            "readmission_score": round(self.readmission_score, 6),
            "last_probe_at": self.last_probe_at.isoformat() if self.last_probe_at else None,
            "probe_outcomes": list(self.probe_outcomes),
        }


@dataclass(frozen=True)
class ReconciliationPassReport:
    """Summary of a micro-sleep reconciliation & re-admission probe cycle."""

    tenant_id: str
    novelty_ranking: tuple[SourceNoveltyScore, ...]
    branches_probed: int
    branches_fully_readmitted: int
    deltas_merged: int
    deltas_remaining_quarantined: int
    merges: tuple[ReconciledMergeRecord, ...]
    escalations: tuple[EscalationDecisionRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "novelty_ranking": [n.to_dict() for n in self.novelty_ranking],
            "branches_probed": self.branches_probed,
            "branches_fully_readmitted": self.branches_fully_readmitted,
            "deltas_merged": self.deltas_merged,
            "deltas_remaining_quarantined": self.deltas_remaining_quarantined,
            "merges": [m.to_dict() for m in self.merges],
            "escalations": [e.to_dict() for e in self.escalations],
        }


class ReconciliationQuarantineManager:
    """Manages novelty-ranked ``QuarantineDeltaLedger``s and micro-sleep ``ReadmissionProbe`` passes."""

    def __init__(
        self,
        *,
        max_quarantine_horizon: timedelta = timedelta(days=14),
        default_escalation_policy: str = ESCALATION_DECLARE_PERMANENT_FORK,
        novelty_weight: float = 0.85,
    ) -> None:
        self.max_quarantine_horizon = max_quarantine_horizon
        if default_escalation_policy not in {
            ESCALATION_DECLARE_PERMANENT_FORK,
            ESCALATION_ABSORB_WITH_TOMBSTONES,
        }:
            raise ValueError(f"Unsupported escalation policy: {default_escalation_policy!r}")
        self.default_escalation_policy = default_escalation_policy
        self.novelty_weight = max(0.5, min(1.0, float(novelty_weight)))

        self._ledgers: dict[tuple[str, str], QuarantineDeltaLedger] = {}
        self._predicates: dict[
            str, Callable[[QuarantineDeltaEntry, dict[str, set[str]]], bool]
        ] = {}
        self._escalations: list[EscalationDecisionRecord] = []
        self._all_merges: list[ReconciledMergeRecord] = []

    @property
    def escalations(self) -> tuple[EscalationDecisionRecord, ...]:
        return tuple(self._escalations)

    @property
    def merges(self) -> tuple[ReconciledMergeRecord, ...]:
        return tuple(self._all_merges)

    def register_probe_predicate(
        self,
        name: str,
        fn: Callable[[QuarantineDeltaEntry, dict[str, set[str]]], bool],
    ) -> None:
        """Register a named pure-Python predicate callable for ``ReadmissionProbe``."""
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("predicate name must be non-empty")
        self._predicates[cleaned] = fn

    def quarantine_branch(
        self,
        tenant_id: str,
        *,
        branch_id: str,
        source_agent_id: str,
        fork_depth: int = 1,
        availability_score: float = 0.5,
        diverged_at: datetime | None = None,
    ) -> QuarantineDeltaLedger:
        """Create or retrieve a non-terminal ``QuarantineDeltaLedger`` for a divergent agent branch."""
        key = (tenant_id, branch_id.strip())
        existing = self._ledgers.get(key)
        if existing is not None:
            return existing
        ledger = QuarantineDeltaLedger(
            branch_id=branch_id.strip(),
            tenant_id=tenant_id,
            source_agent_id=source_agent_id.strip(),
            diverged_at=_ensure_utc(diverged_at),
            fork_depth=max(1, int(fork_depth)),
            availability_score=max(0.0, min(1.0, float(availability_score))),
        )
        self._ledgers[key] = ledger
        return ledger

    def get_ledger(self, tenant_id: str, branch_id: str) -> QuarantineDeltaLedger | None:
        return self._ledgers.get((tenant_id, branch_id.strip()))

    def append_delta(
        self,
        tenant_id: str,
        branch_id: str,
        *,
        memory_id: str,
        claim_key: str,
        content_text: str,
        confidence: float = 0.85,
        causal_anchor_refs: Sequence[str] = (),
        corroborating_agents: Sequence[str] = (),
        readmission_probe: ReadmissionProbe | None = None,
        source_agent_id: str = "agent_unknown",
        recorded_at: datetime | None = None,
    ) -> QuarantineDeltaEntry:
        """Append a learned delta + declarative ``ReadmissionProbe`` to a quarantined branch."""
        ledger = self._ledgers.get((tenant_id, branch_id.strip()))
        if ledger is None:
            ledger = self.quarantine_branch(
                tenant_id,
                branch_id=branch_id,
                source_agent_id=source_agent_id,
                diverged_at=recorded_at,
            )

        anchors = tuple(dict.fromkeys(str(a).strip() for a in causal_anchor_refs if str(a).strip()))
        corroborators = tuple(
            dict.fromkeys(
                [
                    ledger.source_agent_id,
                    *(str(c).strip() for c in corroborating_agents if str(c).strip()),
                ]
            )
        )
        c_hash = compute_delta_content_hash(claim_key, content_text)
        entry = QuarantineDeltaEntry(
            delta_id=f"dlt-{uuid4().hex[:10]}",
            memory_id=str(memory_id).strip(),
            claim_key=claim_key.strip(),
            content_text=content_text.strip(),
            content_hash=c_hash,
            confidence=max(0.0, min(1.0, float(confidence))),
            causal_anchor_refs=anchors,
            corroborating_agents=corroborators,
            readmission_probe=readmission_probe or ReadmissionProbe(),
            recorded_at=_ensure_utc(recorded_at),
        )
        ledger.deltas.append(entry)
        ledger.causal_anchor_refs.update(anchors)
        if ledger.state == BRANCH_READMITTED_MERGED:
            ledger.state = BRANCH_PARTIALLY_RECONCILED
        return entry

    def rank_sources_by_novelty(
        self,
        tenant_id: str,
        shared_records: Sequence[Any],
    ) -> tuple[SourceNoveltyScore, ...]:
        """Rank quarantined/participating branches by unseen record novelty over availability."""
        _, shared_hashes = _extract_shared_snapshot(shared_records)
        scores: list[SourceNoveltyScore] = []

        for (t_id, _), ledger in self._ledgers.items():
            if t_id != tenant_id or not ledger.deltas:
                continue
            if ledger.state in {
                BRANCH_READMITTED_MERGED,
                BRANCH_ESCALATED_PERMANENT_FORK,
                BRANCH_ESCALATED_ABSORBED_TOMBSTONED,
            }:
                continue
            total = len(ledger.deltas)
            unseen = sum(1 for d in ledger.deltas if d.content_hash not in shared_hashes)
            nov_frac = unseen / total if total > 0 else 0.0
            avail_w = 1.0 - self.novelty_weight
            priority = (self.novelty_weight * nov_frac) + (avail_w * ledger.availability_score)
            ledger.readmission_score = nov_frac
            scores.append(
                SourceNoveltyScore(
                    source_agent_id=ledger.source_agent_id,
                    branch_id=ledger.branch_id,
                    total_records=total,
                    unseen_records=unseen,
                    novelty_fraction=nov_frac,
                    availability_score=ledger.availability_score,
                    scheduling_priority=priority,
                )
            )

        scores.sort(key=lambda s: (s.scheduling_priority, s.novelty_fraction), reverse=True)
        return tuple(scores)

    def _evaluate_probe(
        self,
        delta: QuarantineDeltaEntry,
        shared_values_by_key: dict[str, set[str]],
    ) -> tuple[bool, str]:
        probe = delta.readmission_probe
        norm_key = delta.claim_key.strip().lower()
        norm_val = " ".join(delta.content_text.strip().lower().split())

        for req_key in probe.required_shared_keys:
            if req_key.strip().lower() not in shared_values_by_key:
                return False, f"missing_required_shared_key:{req_key}"

        if len(delta.corroborating_agents) < probe.min_corroborating_agents:
            return (
                False,
                f"insufficient_corroboration:{len(delta.corroborating_agents)}<{probe.min_corroborating_agents}",
            )

        if probe.forbid_conflicting_key and norm_key in shared_values_by_key:
            existing_vals = shared_values_by_key[norm_key]
            if existing_vals and norm_val not in existing_vals:
                return False, f"active_conflict_on_key:{delta.claim_key}"

        if probe.predicate_name is not None:
            pred_fn = self._predicates.get(probe.predicate_name)
            if pred_fn is None:
                return False, f"unregistered_predicate:{probe.predicate_name}"
            if not pred_fn(delta, shared_values_by_key):
                return False, f"predicate_rejected:{probe.predicate_name}"

        return True, "probe_passed"

    def run_micro_sleep_reconciliation_pass(
        self,
        tenant_id: str,
        shared_records: Sequence[Any],
        *,
        max_branches: int | None = None,
        escalation_policy: str | None = None,
        now: datetime | None = None,
    ) -> ReconciliationPassReport:
        """Probe quarantined branches in novelty order, merging passing deltas with lineage."""
        ref_now = _ensure_utc(now)
        eff_policy = escalation_policy or self.default_escalation_policy
        ranking = self.rank_sources_by_novelty(tenant_id, shared_records)
        shared_by_key, _ = _extract_shared_snapshot(shared_records)

        selected = ranking[:max_branches] if max_branches is not None else ranking
        pass_merges: list[ReconciledMergeRecord] = []
        pass_escalations: list[EscalationDecisionRecord] = []
        fully_readmitted = 0

        for ranked_item in selected:
            ledger = self._ledgers[(tenant_id, ranked_item.branch_id)]
            ledger.last_probe_at = ref_now
            discount = 0.5**ledger.fork_depth

            remaining: list[QuarantineDeltaEntry] = []
            merged_in_branch = 0

            for delta in ledger.deltas:
                ok, reason = self._evaluate_probe(delta, shared_by_key)
                ledger.probe_outcomes.append(
                    {
                        "delta_id": delta.delta_id,
                        "passed": ok,
                        "reason": reason,
                        "probed_at": ref_now.isoformat(),
                    }
                )
                if ok:
                    merge_rec = ReconciledMergeRecord(
                        merge_id=f"mrg-{uuid4().hex[:12]}",
                        tenant_id=tenant_id,
                        branch_id=ledger.branch_id,
                        source_agent_id=ledger.source_agent_id,
                        delta_id=delta.delta_id,
                        memory_id=delta.memory_id,
                        claim_key=delta.claim_key,
                        content_text=delta.content_text,
                        content_hash=delta.content_hash,
                        fork_depth=ledger.fork_depth,
                        provenance_discount=discount,
                        merged_confidence=round(delta.confidence * discount, 6),
                        causal_anchor_refs=delta.causal_anchor_refs,
                        corroborating_agents=delta.corroborating_agents,
                        merged_at=ref_now,
                    )
                    ledger.reconciled_merges.append(merge_rec)
                    pass_merges.append(merge_rec)
                    self._all_merges.append(merge_rec)
                    merged_in_branch += 1
                    # Update working shared_by_key view so subsequent dependent deltas in the pass see it!
                    norm_k = delta.claim_key.strip().lower()
                    norm_v = " ".join(delta.content_text.strip().lower().split())
                    if norm_k:
                        shared_by_key.setdefault(norm_k, set()).add(norm_v)
                else:
                    remaining.append(delta)

            ledger.deltas = remaining
            total_ever = len(ledger.reconciled_merges) + len(ledger.deltas)
            ledger.readmission_score = (
                (len(ledger.reconciled_merges) / total_ever) if total_ever > 0 else 1.0
            )

            if not ledger.deltas:
                ledger.state = BRANCH_READMITTED_MERGED
                fully_readmitted += 1
                continue

            # Check age-based escalation horizon on remaining unresolved deltas
            age = ref_now - ledger.diverged_at
            if age > self.max_quarantine_horizon:
                unresolved_ids = tuple(d.delta_id for d in ledger.deltas)
                conflict_keys = tuple(dict.fromkeys(d.claim_key for d in ledger.deltas))
                if eff_policy == ESCALATION_ABSORB_WITH_TOMBSTONES:
                    for delta in ledger.deltas:
                        merge_rec = ReconciledMergeRecord(
                            merge_id=f"mrg-esc-{uuid4().hex[:10]}",
                            tenant_id=tenant_id,
                            branch_id=ledger.branch_id,
                            source_agent_id=ledger.source_agent_id,
                            delta_id=delta.delta_id,
                            memory_id=delta.memory_id,
                            claim_key=delta.claim_key,
                            content_text=delta.content_text,
                            content_hash=delta.content_hash,
                            fork_depth=ledger.fork_depth,
                            provenance_discount=discount,
                            merged_confidence=round(delta.confidence * discount, 6),
                            causal_anchor_refs=delta.causal_anchor_refs,
                            corroborating_agents=delta.corroborating_agents,
                            merged_at=ref_now,
                        )
                        ledger.reconciled_merges.append(merge_rec)
                        pass_merges.append(merge_rec)
                        self._all_merges.append(merge_rec)
                    ledger.deltas = []
                    ledger.state = BRANCH_ESCALATED_ABSORBED_TOMBSTONED
                else:
                    ledger.state = BRANCH_ESCALATED_PERMANENT_FORK

                esc = EscalationDecisionRecord(
                    escalation_id=f"esc-{uuid4().hex[:12]}",
                    tenant_id=tenant_id,
                    branch_id=ledger.branch_id,
                    source_agent_id=ledger.source_agent_id,
                    action_taken=eff_policy,
                    age_seconds=age.total_seconds(),
                    unresolved_delta_ids=unresolved_ids,
                    tombstoned_conflict_keys=conflict_keys
                    if eff_policy == ESCALATION_ABSORB_WITH_TOMBSTONES
                    else (),
                    decided_at=ref_now,
                )
                pass_escalations.append(esc)
                self._escalations.append(esc)
            elif merged_in_branch > 0 or ledger.reconciled_merges:
                ledger.state = BRANCH_PARTIALLY_RECONCILED
            else:
                ledger.state = BRANCH_QUARANTINED_ACTIVE

        remaining_total = sum(
            len(ldg.deltas)
            for (t_id, _), ldg in self._ledgers.items()
            if t_id == tenant_id
            and ldg.state in {BRANCH_QUARANTINED_ACTIVE, BRANCH_PARTIALLY_RECONCILED}
        )
        return ReconciliationPassReport(
            tenant_id=tenant_id,
            novelty_ranking=ranking,
            branches_probed=len(selected),
            branches_fully_readmitted=fully_readmitted,
            deltas_merged=len(pass_merges),
            deltas_remaining_quarantined=remaining_total,
            merges=tuple(pass_merges),
            escalations=tuple(pass_escalations),
        )
