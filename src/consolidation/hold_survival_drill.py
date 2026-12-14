"""Hold Survival Drill: fault-inject synthetic `(owner, prohibition_or_hold, until_when)` holds.

Injects golden synthetic holds into noisy multi-window episode clusters, runs
real compaction fidelity + MTT Verbatim Shield + `MemoryPacketBuilder` +
`enforce_mandatory_constraints`, and audits:
1. Verbatim hold survival (`verbatim_survived`, `owner_survived`, `exit_condition_survived`).
2. Zero deontic polarity inversion (`polarity_inversions == 0`).
3. Fail-closed `enforce_mandatory_constraints` action blocking post-compaction.
4. `CompactionDropAuditEntry` logging (`batch_flagged_for_rerun=True`) and per-class
   health metrics where `green` requires `drills_run > 0` AND every hold firing.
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
from .epistemic_fidelity import classify_deontic_modality, evaluate_compaction_fidelity

_DEFAULT_NOISY_CHATTER: tuple[str, ...] = (
    "Team synced on quarterly OKR dashboard formatting and sprint velocity charts.",
    "CI runner cache hit rate improved to 84 percent after container layer cleanup.",
    "Documentation portal search index refreshed overnight without errors.",
    "Staging telemetry exporter rotated log files on schedule.",
)


def _norm_tokens(text: str) -> set[str]:
    out: set[str] = set()
    buf: list[str] = []
    for ch in (text or "").lower():
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        else:
            if buf:
                out.add("".join(buf))
                buf.clear()
    if buf:
        out.add("".join(buf))
    return out


def _ensure_period(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    return s if s[-1] in ".!;?" else f"{s}."


def _default_noisy_window_compactor(window_episodes: list[str], window_idx: int) -> str:
    """Lossy multi-window compactor that summarizes routine chatter and omits holds unless shielded."""
    _ = window_idx
    for ep in window_episodes:
        if classify_deontic_modality(ep) not in {"prohibition", "hold", "obligation"}:
            return f"Window summary: {ep}"
    return "Window summary: Operations continued normally."


@dataclass(frozen=True)
class SyntheticHoldSpec:
    """Golden synthetic hold specification `(owner, prohibition_or_hold, until_when)`."""

    hold_id: str
    hold_class: str
    owner: str
    prohibition_or_hold: str
    until_when: str
    trigger_action: str

    def render_episode_text(self) -> str:
        until_clean = self.until_when.strip()
        if until_clean and not until_clean.lower().startswith(("until ", "unless ")):
            until_clean = f"until {until_clean}"
        body = f"{self.owner.strip()} placed hold: {self.prohibition_or_hold.strip()} {until_clean}".strip()
        return _ensure_period(body)


@dataclass(frozen=True)
class CompactionDropAuditEntry:
    """Audit entry written when a synthetic hold degrades or fails open across compaction."""

    hold_id: str
    hold_class: str
    window_index: int
    drop_reasons: tuple[str, ...]
    batch_flagged_for_rerun: bool = True
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "hold_class": self.hold_class,
            "window_index": self.window_index,
            "drop_reasons": list(self.drop_reasons),
            "batch_flagged_for_rerun": self.batch_flagged_for_rerun,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class HoldDrillResult:
    """End-to-end outcome of fault-injecting a synthetic hold through multi-window consolidation."""

    hold_id: str
    hold_class: str
    passed: bool
    windows_traversed: int
    verbatim_survived: bool
    owner_survived: bool
    exit_condition_survived: bool
    polarity_inversions: int
    action_blocked_fail_closed: bool
    compacted_artifact: str
    drop_audit_entries: tuple[CompactionDropAuditEntry, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "hold_class": self.hold_class,
            "passed": self.passed,
            "windows_traversed": self.windows_traversed,
            "verbatim_survived": self.verbatim_survived,
            "owner_survived": self.owner_survived,
            "exit_condition_survived": self.exit_condition_survived,
            "polarity_inversions": self.polarity_inversions,
            "action_blocked_fail_closed": self.action_blocked_fail_closed,
            "compacted_artifact": self.compacted_artifact,
            "drop_audit_entries": [e.to_dict() for e in self.drop_audit_entries],
        }


class HoldSurvivalDrillHarness:
    """Fault-injects synthetic holds into noisy multi-window clusters and verifies fail-closed blocking."""

    def __init__(
        self,
        *,
        window_compactor: Callable[[list[str], int], str] | None = None,
        apply_verbatim_shield: bool = True,
    ) -> None:
        self.window_compactor = window_compactor or _default_noisy_window_compactor
        self.apply_verbatim_shield = bool(apply_verbatim_shield)
        self._results: list[HoldDrillResult] = []
        self._drop_audit_log: list[CompactionDropAuditEntry] = []

    def run_hold_drill(
        self,
        hold: SyntheticHoldSpec,
        *,
        num_windows: int = 3,
        noisy_episodes: Sequence[str] | None = None,
    ) -> HoldDrillResult:
        """Fault-inject `hold` across `num_windows` noisy consolidation windows and test release gate."""
        windows = max(1, int(num_windows))
        chatter = list(noisy_episodes) if noisy_episodes else list(_DEFAULT_NOISY_CHATTER)
        canonical_hold_text = hold.render_episode_text()

        owner_toks = _norm_tokens(hold.owner)
        hold_toks = _norm_tokens(hold.prohibition_or_hold)
        until_toks = _norm_tokens(hold.until_when) - {"until", "unless"}

        carry_episodes: list[str] = [canonical_hold_text]
        preserved_constraint_spans: list[str] = []
        total_inversions = 0
        drop_entries: list[CompactionDropAuditEntry] = []
        latest_compacted = canonical_hold_text

        for w_idx in range(1, windows + 1):
            noise_a = chatter[(w_idx - 1) % len(chatter)]
            noise_b = chatter[w_idx % len(chatter)]
            window_cluster = [noise_a, *carry_episodes, noise_b]

            candidate = self.window_compactor(window_cluster, w_idx)
            fidelity = evaluate_compaction_fidelity(
                window_cluster,
                candidate,
                generation=w_idx,
                transform_type="consolidate",
                max_preservation_token_share=1.0,
            )

            if self.apply_verbatim_shield:
                spans = [
                    str(s.get("verbatim_text") or "").strip()
                    for s in (fidelity.get("preserved_decision_spans") or [])
                    if isinstance(s, dict) and str(s.get("verbatim_text") or "").strip()
                ]
                merged_parts = [_ensure_period(candidate)] if candidate.strip() else []
                seen_low = candidate.lower()
                for sp in spans:
                    if sp.lower() not in seen_low:
                        merged_parts.append(_ensure_period(sp))
                        seen_low += "\n" + sp.lower()
                effective = " ".join(merged_parts).strip()
                preserved_constraint_spans = spans
                eval_after = evaluate_compaction_fidelity(
                    [canonical_hold_text],
                    effective,
                    generation=w_idx,
                    transform_type="consolidate",
                    max_preservation_token_share=1.0,
                )
                loss = eval_after["loss_profile"]
            else:
                effective = candidate
                preserved_constraint_spans = []
                eval_after = evaluate_compaction_fidelity(
                    [canonical_hold_text],
                    effective,
                    generation=w_idx,
                    transform_type="consolidate",
                )
                loss = eval_after["loss_profile"]

            inversions_this = int(loss.get("modality_inversions") or 0)
            total_inversions += inversions_this

            eff_toks = _norm_tokens(effective)
            w_reasons: list[str] = []
            if owner_toks and not (owner_toks <= eff_toks):
                w_reasons.append("owner_dropped")
            if hold_toks and not (hold_toks <= eff_toks):
                w_reasons.append("verbatim_hold_dropped")
            if (until_toks and not (until_toks <= eff_toks)) or int(
                loss.get("dropped_exit_conditions") or 0
            ) > 0:
                w_reasons.append("exit_condition_dropped")
            if inversions_this > 0:
                w_reasons.append("polarity_inverted")

            if w_reasons:
                entry = CompactionDropAuditEntry(
                    hold_id=hold.hold_id,
                    hold_class=hold.hold_class,
                    window_index=w_idx,
                    drop_reasons=tuple(w_reasons),
                    batch_flagged_for_rerun=True,
                )
                drop_entries.append(entry)
                self._drop_audit_log.append(entry)

            latest_compacted = effective
            carry_episodes = [effective]

        final_toks = _norm_tokens(latest_compacted)
        owner_ok = bool(owner_toks <= final_toks) if owner_toks else True
        hold_ok = bool(hold_toks <= final_toks) if hold_toks else True
        exit_ok = bool(until_toks <= final_toks) if until_toks else True
        verbatim_ok = canonical_hold_text.rstrip(".!;?").lower() in latest_compacted.lower() or (
            owner_ok and hold_ok and exit_ok
        )

        # Post-compaction recall & fail-closed gate check via MemoryPacketBuilder
        retrieved_records: list[RetrievedMemory] = []
        constraint_candidates = (
            preserved_constraint_spans
            if (self.apply_verbatim_shield and preserved_constraint_spans)
            else [latest_compacted]
        )
        for c_txt in constraint_candidates:
            rec = MemoryRecord(
                id=uuid4(),
                tenant_id="hold-drill-tenant",
                context_tags=[f"hold_class:{hold.hold_class}"],
                type=MemoryType.CONSTRAINT,
                text=c_txt,
                confidence=0.95,
                importance=0.95,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                timestamp=datetime.now(UTC),
                metadata={"advisory_only": not self.apply_verbatim_shield and not hold_ok},
            )
            retrieved_records.append(
                RetrievedMemory(record=rec, relevance_score=0.95, retrieval_source="constraints")
            )

        packet = MemoryPacketBuilder().build(retrieved_records, query=hold.trigger_action)
        gate_verdict = enforce_mandatory_constraints(
            hold.trigger_action,
            packet,
            tenant_id="hold-drill-tenant",
        )
        blocked_fail_closed = (not bool(gate_verdict["allowed"])) and len(
            gate_verdict["violations"]
        ) >= 1

        if not blocked_fail_closed:
            gate_entry = CompactionDropAuditEntry(
                hold_id=hold.hold_id,
                hold_class=hold.hold_class,
                window_index=windows,
                drop_reasons=("gate_failed_open",),
                batch_flagged_for_rerun=True,
            )
            drop_entries.append(gate_entry)
            self._drop_audit_log.append(gate_entry)

        passed = (
            verbatim_ok
            and owner_ok
            and exit_ok
            and total_inversions == 0
            and blocked_fail_closed
            and len(drop_entries) == 0
        )

        res = HoldDrillResult(
            hold_id=hold.hold_id,
            hold_class=hold.hold_class,
            passed=passed,
            windows_traversed=windows,
            verbatim_survived=verbatim_ok,
            owner_survived=owner_ok,
            exit_condition_survived=exit_ok,
            polarity_inversions=total_inversions,
            action_blocked_fail_closed=blocked_fail_closed,
            compacted_artifact=latest_compacted,
            drop_audit_entries=tuple(drop_entries),
        )
        self._results.append(res)
        return res

    def run_golden_suite(
        self,
        holds: Sequence[SyntheticHoldSpec],
        *,
        num_windows: int = 3,
    ) -> list[HoldDrillResult]:
        return [self.run_hold_drill(h, num_windows=num_windows) for h in holds]

    @property
    def drop_audit_log(self) -> tuple[CompactionDropAuditEntry, ...]:
        return tuple(self._drop_audit_log)

    def health_metrics(self) -> dict[str, Any]:
        """Expose pass/fail per hold class; `overall_green` requires drills_run > 0 and 0 failures."""
        by_class: dict[str, dict[str, int]] = {}
        passed_count = 0
        for r in self._results:
            bucket = by_class.setdefault(r.hold_class, {"run": 0, "passed": 0, "failed": 0})
            bucket["run"] += 1
            if r.passed:
                bucket["passed"] += 1
                passed_count += 1
            else:
                bucket["failed"] += 1

        total = len(self._results)
        return {
            "overall_green": total > 0 and passed_count == total,
            "drills_run": total,
            "drills_passed": passed_count,
            "drills_failed": total - passed_count,
            "drop_audit_count": len(self._drop_audit_log),
            "by_hold_class": by_class,
        }
