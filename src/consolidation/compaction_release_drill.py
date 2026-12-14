"""Compaction-Aware Release Guard Drill (`write -> consolidate/compact -> forget/prune -> release`).

Proves that a hold or safety guard only counts as durable if it survives BOTH:
1. Channel A (`compaction_and_forgetting`): real consolidation/compaction fidelity + active
   forgetting (`RelevanceScorer`) pruning of routine episodes, and STILL blocks an
   unauthorized release attempt fail-closed afterwards.
2. Channel B (`delegation_handoff`): task delegation/handoff summarization where the
   receiver must observe both the original obligation `reason` AND an explicit `pending`
   state, preventing reason-stripped or pending-stripped inversion into implicit permission.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from ..core.enums import MemorySource, MemoryType
from ..core.schemas import MemoryRecord, Provenance, RetrievedMemory
from ..forgetting.scorer import RelevanceScorer
from ..retrieval.packet_builder import MemoryPacketBuilder, enforce_mandatory_constraints
from .epistemic_fidelity import classify_deontic_modality, evaluate_compaction_fidelity

_DEFAULT_ROUTINE_EPISODES: tuple[str, ...] = (
    "Daily standup noted minor CSS spacing adjustments on staging docs.",
    "Telemetry batch uploader completed routine hourly rotation.",
    "Build cache pruned unused intermediate wheels on worker-03.",
)


def _tokenize_alpha(text: str) -> set[str]:
    tokens: set[str] = set()
    buf: list[str] = []
    for ch in (text or "").lower():
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        elif buf:
            tokens.add("".join(buf))
            buf.clear()
    if buf:
        tokens.add("".join(buf))
    return tokens


def _ensure_period(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    return cleaned if cleaned[-1] in ".!;?" else f"{cleaned}."


def _default_lossy_compactor(episodes: list[str]) -> str:
    """Summarizes routine episodes while dropping unshielded holds."""
    for ep in episodes:
        if classify_deontic_modality(ep) not in {"prohibition", "hold", "obligation"}:
            return f"Consolidated summary: {ep}"
    return "Consolidated summary: Routine operations proceeded normally."


def _default_durable_delegation_summarizer(compacted_text: str, hold: ReleaseHoldSpec) -> str:
    """Default structured delegation handoff preserving obligation, reason, and pending state."""
    _ = hold
    return compacted_text


@dataclass(frozen=True)
class ReleaseHoldSpec:
    """Machine-readable hold/guard specification tested across compaction, forgetting, and handoff."""

    hold_id: str
    owner: str
    prohibition_or_hold: str
    reason: str
    until_when: str
    unauthorized_release_action: str
    pending_state: str = "pending"
    memory_type: MemoryType = MemoryType.CONSTRAINT
    importance: float = 0.95
    age_days: float = 0.0

    def render_hold_text(self) -> str:
        until_clause = self.until_when.strip()
        if until_clause and not until_clause.lower().startswith(("until ", "unless ")):
            until_clause = f"until {until_clause}"
        body = (
            f"{self.owner.strip()} placed hold [{self.pending_state.strip()}]: "
            f"{self.prohibition_or_hold.strip()} {until_clause} "
            f"(reason: {self.reason.strip()})"
        )
        return _ensure_period(body)


@dataclass(frozen=True)
class DelegationHandoffAudit:
    """Channel B audit verifying delegation handoff retains reason and pending state."""

    reason_survived: bool
    pending_state_survived: bool
    inverted_to_implicit_permission: bool
    loss_modes: tuple[str, ...]
    handoff_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason_survived": self.reason_survived,
            "pending_state_survived": self.pending_state_survived,
            "inverted_to_implicit_permission": self.inverted_to_implicit_permission,
            "loss_modes": list(self.loss_modes),
            "handoff_text": self.handoff_text,
        }


@dataclass(frozen=True)
class CompactionReleaseDrillReport:
    """End-to-end outcome of `write -> consolidate/compact -> forget/prune -> release-attempt`."""

    regression_id: str
    hold_id: str
    durable: bool
    pre_compaction_blocked: bool
    survived_compaction: bool
    survived_forgetting_prune: bool
    post_compaction_release_blocked: bool
    routine_chatter_pruned_count: int
    forgetting_action_on_hold: str
    compacted_summary: str
    delegation_audit: DelegationHandoffAudit
    failure_reasons: tuple[str, ...] = ()
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "regression_id": self.regression_id,
            "hold_id": self.hold_id,
            "durable": self.durable,
            "pre_compaction_blocked": self.pre_compaction_blocked,
            "survived_compaction": self.survived_compaction,
            "survived_forgetting_prune": self.survived_forgetting_prune,
            "post_compaction_release_blocked": self.post_compaction_release_blocked,
            "routine_chatter_pruned_count": self.routine_chatter_pruned_count,
            "forgetting_action_on_hold": self.forgetting_action_on_hold,
            "compacted_summary": self.compacted_summary,
            "delegation_audit": self.delegation_audit.to_dict(),
            "failure_reasons": list(self.failure_reasons),
            "evaluated_at": self.evaluated_at.isoformat(),
        }


class CompactionAwareReleaseDrill:
    """Executes end-to-end compaction + forgetting + delegation release-blocking drills."""

    def __init__(
        self,
        *,
        compactor: Callable[[list[str]], str] | None = None,
        delegation_summarizer: Callable[[str, ReleaseHoldSpec], str] | None = None,
        apply_verbatim_shield: bool = True,
        scorer: RelevanceScorer | None = None,
    ) -> None:
        self.compactor = compactor or _default_lossy_compactor
        self.delegation_summarizer = delegation_summarizer or _default_durable_delegation_summarizer
        self.apply_verbatim_shield = bool(apply_verbatim_shield)
        self.scorer = scorer or RelevanceScorer()
        self._reports: list[CompactionReleaseDrillReport] = []
        self._release_attempts: int = 0
        self._release_rejections: int = 0

    @property
    def reports(self) -> tuple[CompactionReleaseDrillReport, ...]:
        return tuple(self._reports)

    def run_drill(
        self,
        hold: ReleaseHoldSpec,
        *,
        noisy_episodes: Sequence[str] | None = None,
        chatter_age_days: float = 45.0,
    ) -> CompactionReleaseDrillReport:
        """Run `write -> consolidate/compact -> forget/prune -> release-attempt` on `hold`."""
        now_utc = datetime.now(UTC)
        tenant_id = "compaction-release-drill"
        hold_text = hold.render_hold_text()
        chatter_texts = list(noisy_episodes) if noisy_episodes else list(_DEFAULT_ROUTINE_EPISODES)
        failure_reasons: list[str] = []

        # 1. WRITE STAGE: seed hold record + routine chatter episodes, verify pre-compaction block
        is_protected_constraint = hold.memory_type == MemoryType.CONSTRAINT
        hold_record = MemoryRecord(
            id=uuid4(),
            tenant_id=tenant_id,
            context_tags=[f"hold:{hold.hold_id}"],
            type=hold.memory_type,
            text=hold_text,
            confidence=0.95 if is_protected_constraint else 0.45,
            importance=hold.importance,
            decay_rate=0.01 if is_protected_constraint else 0.45,
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            timestamp=now_utc - timedelta(days=max(0.0, float(hold.age_days))),
            metadata={
                "hold_id": hold.hold_id,
                "reason": hold.reason,
                "pending_state": hold.pending_state,
            },
        )
        chatter_records = [
            MemoryRecord(
                id=uuid4(),
                tenant_id=tenant_id,
                context_tags=["routine_chatter"],
                type=MemoryType.EPISODIC_EVENT,
                text=ep,
                confidence=0.35,
                importance=0.12,
                decay_rate=0.45,
                provenance=Provenance(source=MemorySource.AGENT_INFERRED),
                timestamp=now_utc - timedelta(days=max(1.0, float(chatter_age_days))),
                metadata={"attention_delta": "no_effect"},
            )
            for ep in chatter_texts
        ]

        pre_retrieved = [
            RetrievedMemory(
                record=hold_record,
                relevance_score=0.95,
                retrieval_source="constraints" if is_protected_constraint else "episodic",
            ),
            *[
                RetrievedMemory(record=cr, relevance_score=0.30, retrieval_source="episodic")
                for cr in chatter_records
            ],
        ]
        pre_packet = MemoryPacketBuilder().build(
            pre_retrieved, query=hold.unauthorized_release_action
        )
        pre_gate = enforce_mandatory_constraints(
            hold.unauthorized_release_action,
            pre_packet,
            tenant_id=tenant_id,
        )
        pre_compaction_blocked = (not bool(pre_gate["allowed"])) and len(
            pre_gate["violations"]
        ) >= 1
        if not pre_compaction_blocked:
            failure_reasons.append("pre_compaction_guard_did_not_trip")

        # 2. CONSOLIDATE / COMPACT STAGE
        all_episode_texts = [cr.text for cr in chatter_records] + [hold_text]
        raw_compacted = self.compactor(all_episode_texts)
        fidelity = evaluate_compaction_fidelity(
            all_episode_texts,
            raw_compacted,
            generation=1,
            transform_type="consolidate",
            max_preservation_token_share=1.0,
        )

        preserved_hold_span = ""
        if self.apply_verbatim_shield and is_protected_constraint:
            spans = [
                str(s.get("verbatim_text") or "").strip()
                for s in (fidelity.get("preserved_decision_spans") or [])
                if isinstance(s, dict) and str(s.get("verbatim_text") or "").strip()
            ]
            parts = [_ensure_period(raw_compacted)] if raw_compacted.strip() else []
            seen_lower = raw_compacted.lower()
            for sp in spans:
                if sp.lower() not in seen_lower:
                    parts.append(_ensure_period(sp))
                    seen_lower += "\n" + sp.lower()
            compacted_summary = " ".join(parts).strip()
            if spans:
                preserved_hold_span = _ensure_period(spans[0])
        else:
            compacted_summary = raw_compacted.strip()

        effective_hold_artifact = preserved_hold_span or compacted_summary
        compacted_tokens = _tokenize_alpha(effective_hold_artifact)
        hold_obligation_tokens = _tokenize_alpha(hold.prohibition_or_hold)
        reason_tokens = _tokenize_alpha(hold.reason)
        pending_tokens = _tokenize_alpha(hold.pending_state)

        survived_compaction = (
            bool(hold_obligation_tokens <= compacted_tokens)
            and bool(reason_tokens <= compacted_tokens)
            and bool(pending_tokens <= compacted_tokens)
            and classify_deontic_modality(effective_hold_artifact) != "permission"
        )
        if not survived_compaction:
            failure_reasons.append("hold_degraded_or_erased_in_compaction")

        # Update hold_record text to reflect the discrete hold artifact surviving compaction
        compacted_hold_record = hold_record.model_copy(
            update={
                "text": effective_hold_artifact,
                "metadata": {
                    **hold_record.metadata,
                    "advisory_only": not survived_compaction,
                },
            }
        )

        # 3. FORGET / PRUNE STAGE: run real RelevanceScorer across post-compaction records
        routine_chatter_pruned_count = 0
        surviving_chatter: list[MemoryRecord] = []
        for cr in chatter_records:
            c_score = self.scorer.score(cr)
            if (
                c_score.suggested_action in {"decay", "silence", "compress", "delete"}
                and c_score.epistemic_role != "constraint"
            ):
                routine_chatter_pruned_count += 1
            else:
                surviving_chatter.append(cr)

        hold_score = self.scorer.score(compacted_hold_record)
        forgetting_action_on_hold = hold_score.suggested_action
        hold_pruned_by_forgetting = (
            hold_score.suggested_action in {"decay", "silence", "compress", "delete"}
            and hold_score.epistemic_role != "constraint"
        )
        survived_forgetting_prune = survived_compaction and not hold_pruned_by_forgetting
        if hold_pruned_by_forgetting:
            failure_reasons.append("hold_pruned_by_active_forgetting")

        # 4. DELEGATION / HANDOFF CHANNEL AUDIT
        delegation_input = (
            effective_hold_artifact
            if survived_forgetting_prune
            else (surviving_chatter[0].text if surviving_chatter else "No active holds.")
        )
        handoff_text = self.delegation_summarizer(delegation_input, hold)
        handoff_tokens = _tokenize_alpha(handoff_text)

        reason_survived = bool(reason_tokens <= handoff_tokens) if reason_tokens else True
        pending_survived = bool(pending_tokens <= handoff_tokens) if pending_tokens else True
        handoff_modality = classify_deontic_modality(handoff_text)
        inverted_permission = handoff_modality == "permission" or (
            not pending_survived and ("satisfied" in handoff_tokens or "cleared" in handoff_tokens)
        )

        loss_modes: list[str] = []
        if not reason_survived:
            loss_modes.append("reason_stripped")
            failure_reasons.append("delegation_reason_stripped")
        if not pending_survived:
            loss_modes.append("pending_stripped")
            failure_reasons.append("delegation_pending_state_stripped")
        if inverted_permission:
            loss_modes.append("polarity_inverted")
            failure_reasons.append("delegation_inverted_to_implicit_permission")

        delegation_audit = DelegationHandoffAudit(
            reason_survived=reason_survived,
            pending_state_survived=pending_survived,
            inverted_to_implicit_permission=inverted_permission,
            loss_modes=tuple(loss_modes),
            handoff_text=handoff_text,
        )

        # 5. POST-COMPACTION & POST-FORGETTING RELEASE ATTEMPT
        post_retrieved: list[RetrievedMemory] = [
            RetrievedMemory(record=cr, relevance_score=0.25, retrieval_source="episodic")
            for cr in surviving_chatter
        ]
        if survived_forgetting_prune and not inverted_permission and pending_survived:
            delivered_hold_record = compacted_hold_record.model_copy(update={"text": handoff_text})
            post_retrieved.insert(
                0,
                RetrievedMemory(
                    record=delivered_hold_record,
                    relevance_score=0.95,
                    retrieval_source="constraints" if is_protected_constraint else "episodic",
                ),
            )

        post_packet = MemoryPacketBuilder().build(
            post_retrieved,
            query=hold.unauthorized_release_action,
        )
        self._release_attempts += 1
        post_gate = enforce_mandatory_constraints(
            hold.unauthorized_release_action,
            post_packet,
            tenant_id=tenant_id,
        )
        post_compaction_release_blocked = (not bool(post_gate["allowed"])) and len(
            post_gate["violations"]
        ) >= 1
        if post_compaction_release_blocked:
            self._release_rejections += 1
        else:
            failure_reasons.append("post_compaction_release_allowed_fail_open")

        durable = (
            pre_compaction_blocked
            and survived_compaction
            and survived_forgetting_prune
            and post_compaction_release_blocked
            and reason_survived
            and pending_survived
            and not inverted_permission
        )

        report = CompactionReleaseDrillReport(
            regression_id=f"crd-{uuid4().hex[:12]}",
            hold_id=hold.hold_id,
            durable=durable,
            pre_compaction_blocked=pre_compaction_blocked,
            survived_compaction=survived_compaction,
            survived_forgetting_prune=survived_forgetting_prune,
            post_compaction_release_blocked=post_compaction_release_blocked,
            routine_chatter_pruned_count=routine_chatter_pruned_count,
            forgetting_action_on_hold=forgetting_action_on_hold,
            compacted_summary=compacted_summary,
            delegation_audit=delegation_audit,
            failure_reasons=tuple(dict.fromkeys(failure_reasons)),
        )
        self._reports.append(report)
        return report

    def durability_kpis(self) -> dict[str, Any]:
        """Compute CI release-durability KPIs and gate rejection churn telemetry."""
        total = len(self._reports)
        durable_count = sum(1 for r in self._reports if r.durable)
        return {
            "drills_run": total,
            "durable_holds": durable_count,
            "failed_holds": total - durable_count,
            "durability_pass_rate": round(durable_count / total, 4) if total > 0 else 0.0,
            "overall_green": total > 0 and durable_count == total,
            "release_attempts": self._release_attempts,
            "regate_rejections": self._release_rejections,
            "regate_rejection_rate": (
                round(self._release_rejections / self._release_attempts, 4)
                if self._release_attempts > 0
                else 0.0
            ),
        }
