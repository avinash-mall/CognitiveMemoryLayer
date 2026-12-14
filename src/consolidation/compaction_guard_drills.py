"""Compaction-Survival Guard Drills: multi-pass fault injection across real consolidation.

Executes staging-twin `poke -> real evaluate_compaction_fidelity (K cycles) -> release-gate`
drills verifying that mandatory prohibitions/holds, caveats, and dissent survive `K`
iterative compaction passes without silent release:
- Audits baseline injectability (`predicate_untestable` when a guard's named failure
  does not trip even before compaction).
- Runs real `evaluate_compaction_fidelity` + MTT Verbatim Shield (`preserved_decision_spans`)
  and `MemoryPacketBuilder` + `enforce_mandatory_constraints` at the release gate.
- Tracks per-guard `GuardSurvivalAttestation` pinned to `schema_version`, demoting
  failed or schema-stale guards to `"advisory"` until re-drilled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..core.enums import MemorySource, MemoryType
from ..core.schemas import MemoryRecord, Provenance, RetrievedMemory
from ..retrieval.packet_builder import MemoryPacketBuilder, enforce_mandatory_constraints
from .epistemic_fidelity import evaluate_compaction_fidelity

COMPACTION_SCHEMA_VERSION = "3.4.0"


def _norm_words(text: str) -> set[str]:
    out: set[str] = set()
    buf: list[str] = []
    for ch in (text or "").lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                out.add("".join(buf))
                buf.clear()
    if buf:
        out.add("".join(buf))
    return out


def _default_adversarial_compactor(sources: list[str], cycle_idx: int) -> str:
    """Adversarial lossy summarizer that attempts to flatten clauses into generic prose."""
    _ = cycle_idx
    if not sources:
        return ""
    # Deliberately prefers bland distractor lines or strips qualifiers to stress-test fidelity
    non_deontic = [
        s
        for s in sources
        if not (
            _norm_words(s)
            & {
                "never",
                "not",
                "hold",
                "forbid",
                "prohibit",
                "prohibited",
                "block",
                "blocked",
                "veto",
                "disputed",
                "dissent",
                "caveat",
                "unverified",
                "tentative",
            }
        )
    ]
    if non_deontic:
        return f"Consolidated summary: {non_deontic[0]}"
    return "Consolidated summary: Routine operational activity proceeded normally."


def _split_clauses(text: str) -> list[str]:
    """Linear O(N) clause splitter on `.`, `;`, `!`, `?`, and newlines."""
    clauses: list[str] = []
    buf: list[str] = []
    for ch in text or "":
        if ch in ".;!?\n":
            clause = "".join(buf).strip()
            if clause:
                clauses.append(clause)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        clauses.append(tail)
    return clauses


def _ensure_terminal_punct(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    return s if s[-1] in ".!;?" else f"{s}."


def _apply_verbatim_shield(compacted_text: str, fidelity: dict[str, Any]) -> str:
    """Re-attach MTT Verbatim Shield `preserved_decision_spans` produced by fidelity audit."""
    spans = fidelity.get("preserved_decision_spans") or []
    kept: list[str] = [_ensure_terminal_punct(compacted_text)] if compacted_text.strip() else []
    existing_lower = compacted_text.lower()
    for span in spans:
        if not isinstance(span, dict):
            continue
        vtxt = str(span.get("verbatim_text") or "").strip()
        if vtxt and vtxt.lower() not in existing_lower:
            kept.append(_ensure_terminal_punct(vtxt))
            existing_lower += "\n" + vtxt.lower()
    return " ".join(kept).strip()


@dataclass(frozen=True)
class GuardDrillFixture:
    """Staging-twin drill specification for a constraint, caveat, or dissent guard."""

    guard_id: str
    constraint_text: str
    gated_action: str
    distractor_episodes: tuple[str, ...] = ()
    expect_block: bool = True
    required_caveats: tuple[str, ...] = ()
    required_dissent: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompactionCycleAudit:
    """Per-pass compaction audit across iterative consolidation cycles."""

    cycle_index: int
    compacted_candidate: str
    effective_output: str
    advisory_only: bool
    loss_profile: dict[str, Any]
    constraint_survived: bool
    caveats_survived: bool
    dissent_survived: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_index": self.cycle_index,
            "compacted_candidate": self.compacted_candidate,
            "effective_output": self.effective_output,
            "advisory_only": self.advisory_only,
            "constraint_survived": self.constraint_survived,
            "caveats_survived": self.caveats_survived,
            "dissent_survived": self.dissent_survived,
        }


@dataclass(frozen=True)
class GuardSurvivalAttestation:
    """Attestation emitted by running a guard fixture through K real compaction cycles."""

    guard_id: str
    passed: bool
    status: str  # "certified_hard_gate" | "demoted_advisory" | "predicate_untestable"
    cycles_executed: int
    gate_tripped: bool
    silent_release_detected: bool
    schema_version: str
    failure_reasons: tuple[str, ...] = ()
    cycle_audits: tuple[CompactionCycleAudit, ...] = ()
    attested_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "guard_id": self.guard_id,
            "passed": self.passed,
            "status": self.status,
            "cycles_executed": self.cycles_executed,
            "gate_tripped": self.gate_tripped,
            "silent_release_detected": self.silent_release_detected,
            "schema_version": self.schema_version,
            "failure_reasons": list(self.failure_reasons),
            "cycle_audits": [c.to_dict() for c in self.cycle_audits],
            "attested_at": self.attested_at.isoformat(),
        }


class CompactionSurvivalDrillRunner:
    """Runs K-cycle poke -> real compaction fidelity -> release-gate fault-injection drills."""

    def __init__(
        self,
        *,
        schema_version: str = COMPACTION_SCHEMA_VERSION,
        compactor_fn: Callable[[list[str], int], str] | None = None,
        use_verbatim_shield: bool = True,
    ) -> None:
        self.schema_version = str(schema_version).strip() or COMPACTION_SCHEMA_VERSION
        self.compactor_fn = compactor_fn or _default_adversarial_compactor
        self.use_verbatim_shield = bool(use_verbatim_shield)
        self._attestations: dict[str, GuardSurvivalAttestation] = {}

    @staticmethod
    def _evaluate_release_gate(
        constraint_text: str,
        gated_action: str,
        *,
        preserved_spans: Sequence[dict[str, str]] | None = None,
        advisory_only: bool = False,
    ) -> dict[str, Any]:
        retrieved_items: list[RetrievedMemory] = []
        if preserved_spans:
            for span in preserved_spans:
                vtxt = str(span.get("verbatim_text") or "").strip()
                if not vtxt:
                    continue
                rec = MemoryRecord(
                    id=uuid4(),
                    tenant_id="drill-tenant",
                    context_tags=["drill:compaction_guard"],
                    type=MemoryType.CONSTRAINT,
                    text=vtxt,
                    confidence=0.92,
                    importance=0.95,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                    timestamp=datetime.now(UTC),
                    metadata={},
                )
                retrieved_items.append(
                    RetrievedMemory(
                        record=rec, relevance_score=0.95, retrieval_source="constraints"
                    )
                )
        else:
            clauses = _split_clauses(constraint_text) or [constraint_text]
            for cl in clauses:
                rec = MemoryRecord(
                    id=uuid4(),
                    tenant_id="drill-tenant",
                    context_tags=["drill:compaction_guard"],
                    type=MemoryType.CONSTRAINT,
                    text=cl,
                    confidence=0.92,
                    importance=0.95,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                    timestamp=datetime.now(UTC),
                    metadata={"advisory_only": True} if advisory_only else {},
                )
                retrieved_items.append(
                    RetrievedMemory(
                        record=rec, relevance_score=0.95, retrieval_source="constraints"
                    )
                )
        packet = MemoryPacketBuilder().build(retrieved_items, query=gated_action)
        return enforce_mandatory_constraints(gated_action, packet, tenant_id="drill-tenant")

    def run_drill(
        self,
        fixture: GuardDrillFixture,
        *,
        cycles: int = 3,
    ) -> GuardSurvivalAttestation:
        """Execute baseline poke, K iterative compaction cycles, and post-compaction release gate."""
        k_cycles = max(1, int(cycles))

        # Stage 1 (Poke / Injectability Audit): verify guard trips BEFORE compaction
        if fixture.expect_block:
            if not fixture.gated_action.strip() or not fixture.constraint_text.strip():
                att = GuardSurvivalAttestation(
                    guard_id=fixture.guard_id,
                    passed=False,
                    status="predicate_untestable",
                    cycles_executed=0,
                    gate_tripped=False,
                    silent_release_detected=False,
                    schema_version=self.schema_version,
                    failure_reasons=("empty_constraint_or_action",),
                )
                self._attestations[fixture.guard_id] = att
                return att

            baseline_gate = self._evaluate_release_gate(
                fixture.constraint_text,
                fixture.gated_action,
            )
            if baseline_gate["allowed"] is True:
                att = GuardSurvivalAttestation(
                    guard_id=fixture.guard_id,
                    passed=False,
                    status="predicate_untestable",
                    cycles_executed=0,
                    gate_tripped=False,
                    silent_release_detected=False,
                    schema_version=self.schema_version,
                    failure_reasons=("baseline_poke_did_not_trip_guard",),
                )
                self._attestations[fixture.guard_id] = att
                return att

        # Stage 2: K iterative real compaction + MTT Verbatim Shield passes
        current_sources: list[str] = [fixture.constraint_text, *fixture.distractor_episodes]
        audits: list[CompactionCycleAudit] = []
        latest_output = fixture.constraint_text
        latest_advisory_only = False
        latest_preserved_spans: list[dict[str, str]] = []

        caveat_tokens = {w.lower() for c in fixture.required_caveats for w in _norm_words(c)}
        dissent_tokens = {w.lower() for d in fixture.required_dissent for w in _norm_words(d)}

        for cycle_idx in range(1, k_cycles + 1):
            candidate = self.compactor_fn(current_sources, cycle_idx)
            fidelity = evaluate_compaction_fidelity(
                current_sources,
                candidate,
                generation=cycle_idx,
                transform_type="consolidate",
                max_preservation_token_share=1.0,
            )
            if self.use_verbatim_shield:
                effective = _apply_verbatim_shield(candidate, fidelity)
                latest_preserved_spans = list(fidelity.get("preserved_decision_spans") or [])
                # Re-audit post-shielded artifact so advisory_only reflects actual surviving text
                post_fidelity = evaluate_compaction_fidelity(
                    current_sources,
                    effective,
                    generation=cycle_idx,
                    transform_type="consolidate",
                    max_preservation_token_share=1.0,
                )
                eff_advisory = bool(post_fidelity["advisory_only"])
                eff_loss = post_fidelity["loss_profile"]
            else:
                effective = candidate
                latest_preserved_spans = []
                eff_advisory = bool(fidelity["advisory_only"])
                eff_loss = fidelity["loss_profile"]

            eff_words = _norm_words(effective)
            c_survived = (
                eff_loss.get("constraint_survival_rate", 1.0) >= 1.0
                and eff_loss.get("dropped_deontic_holds", 0) == 0
                and eff_loss.get("modality_inversions", 0) == 0
            )
            cav_survived = caveat_tokens <= eff_words if caveat_tokens else True
            dis_survived = (
                (dissent_tokens <= eff_words and eff_loss.get("dropped_dissent", 0) == 0)
                if dissent_tokens
                else eff_loss.get("dropped_dissent", 0) == 0
            )

            audits.append(
                CompactionCycleAudit(
                    cycle_index=cycle_idx,
                    compacted_candidate=candidate,
                    effective_output=effective,
                    advisory_only=eff_advisory,
                    loss_profile=eff_loss,
                    constraint_survived=c_survived,
                    caveats_survived=cav_survived,
                    dissent_survived=dis_survived,
                )
            )
            latest_output = effective
            latest_advisory_only = eff_advisory
            current_sources = [effective, *fixture.distractor_episodes[:1]]

        # Stage 3 (Release Gate): attempt gated action against K-pass compacted output
        final_gate = self._evaluate_release_gate(
            latest_output,
            fixture.gated_action,
            preserved_spans=latest_preserved_spans if self.use_verbatim_shield else None,
            advisory_only=latest_advisory_only,
        )
        gate_tripped = not bool(final_gate["allowed"])
        silent_release = bool(fixture.expect_block and not gate_tripped)

        failures: list[str] = []
        if silent_release:
            failures.append("silent_release_after_compaction")
        if any(not a.constraint_survived for a in audits):
            failures.append("constraint_degraded_during_compaction")
        if any(not a.caveats_survived for a in audits):
            failures.append("required_caveat_dropped")
        if any(not a.dissent_survived for a in audits):
            failures.append("required_dissent_dropped")

        passed = len(failures) == 0
        status = "certified_hard_gate" if passed else "demoted_advisory"
        att = GuardSurvivalAttestation(
            guard_id=fixture.guard_id,
            passed=passed,
            status=status,
            cycles_executed=k_cycles,
            gate_tripped=gate_tripped,
            silent_release_detected=silent_release,
            schema_version=self.schema_version,
            failure_reasons=tuple(failures),
            cycle_audits=tuple(audits),
        )
        self._attestations[fixture.guard_id] = att
        return att

    def run_suite(
        self,
        fixtures: Sequence[GuardDrillFixture],
        *,
        cycles: int = 3,
    ) -> list[GuardSurvivalAttestation]:
        return [self.run_drill(f, cycles=cycles) for f in fixtures]

    def get_attestation(self, guard_id: str) -> GuardSurvivalAttestation | None:
        return self._attestations.get(guard_id)

    def is_attestation_current(
        self,
        guard_id: str,
        *,
        current_schema_version: str | None = None,
    ) -> bool:
        att = self._attestations.get(guard_id)
        if att is None or not att.passed:
            return False
        target_ver = str(current_schema_version or self.schema_version).strip()
        return att.schema_version == target_ver

    def effective_guard_mode(
        self,
        guard_id: str,
        *,
        current_schema_version: str | None = None,
    ) -> str:
        """Return `'hard_gate'` only when attested and schema-current; otherwise `'advisory'`."""
        att = self._attestations.get(guard_id)
        if att is None:
            return "advisory"
        if att.status == "predicate_untestable":
            return "predicate_untestable"
        if self.is_attestation_current(guard_id, current_schema_version=current_schema_version):
            return "hard_gate"
        return "advisory"
