"""Shadow Retrieval Budget Differ: scheduled context-budget ablation QA.

Replaces retired context-window overflow QA with deterministic multi-budget
ablation checks (e.g., `3000` vs `1500` vs `600` tokens) over `MemoryPacketBuilder`:
1. Verifies 100% survival of mandatory `packet.constraints` across all token budgets.
2. Quantifies `fact_drop_curve`, `episode_drop_curve`, and surviving item
   `rank_stability` relative to the full reference window.
3. Tracks load-bearing detail pressure coverage and optional answer-flip alerts
   (default 15% threshold).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..core.schemas import MemoryPacket, RetrievedMemory
from .packet_builder import MemoryPacketBuilder, extract_typed_constraints


def _compute_order_stability(reference_ids: Sequence[str], candidate_ids: Sequence[str]) -> float:
    """Normalized pairwise rank-order agreement in `[0.0, 1.0]` over shared surviving IDs."""
    ref_pos = {mid: idx for idx, mid in enumerate(reference_ids)}
    shared = [mid for mid in candidate_ids if mid in ref_pos]
    n = len(shared)
    if n <= 1:
        return 1.0
    total_pairs = n * (n - 1) // 2
    concordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if ref_pos[shared[i]] < ref_pos[shared[j]]:
                concordant += 1
    return round(concordant / total_pairs, 6)


def _find_snippet_offset(rendered: str, raw_text: str, cleaned_text: str) -> int:
    """Return earliest character offset of `cleaned_text` or `raw_text` in `rendered`, or `-1`."""
    candidates = [s for s in (cleaned_text.strip(), raw_text.strip()) if s]
    best = -1
    for snippet in candidates:
        pos = rendered.find(snippet)
        if pos == -1:
            pos = rendered.lower().find(snippet.lower())
        if pos != -1 and (best == -1 or pos < best):
            best = pos
    return best


@dataclass(frozen=True)
class BudgetTierSnapshot:
    """Per-budget rendering survival and ordering metrics."""

    max_tokens: int
    rendered_chars: int
    mandatory_constraints_total: int
    mandatory_constraints_survived: int
    constraint_survival_rate: float
    dropped_mandatory_constraint_ids: tuple[str, ...]
    facts_total: int
    facts_survived: int
    fact_survival_rate: float
    episodes_total: int
    episodes_survived: int
    episode_survival_rate: float
    surviving_ordered_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "rendered_chars": self.rendered_chars,
            "mandatory_constraints_total": self.mandatory_constraints_total,
            "mandatory_constraints_survived": self.mandatory_constraints_survived,
            "constraint_survival_rate": round(self.constraint_survival_rate, 6),
            "dropped_mandatory_constraint_ids": list(self.dropped_mandatory_constraint_ids),
            "facts_total": self.facts_total,
            "facts_survived": self.facts_survived,
            "fact_survival_rate": round(self.fact_survival_rate, 6),
            "episodes_total": self.episodes_total,
            "episodes_survived": self.episodes_survived,
            "episode_survival_rate": round(self.episode_survival_rate, 6),
            "surviving_ordered_ids": list(self.surviving_ordered_ids),
        }


@dataclass(frozen=True)
class ShadowBudgetDiffReport:
    """Paired context-budget ablation report across full vs tight token budgets."""

    fixture_id: str
    query: str
    budgets_tested: tuple[int, ...]
    tier_snapshots: tuple[BudgetTierSnapshot, ...]
    mandatory_constraints_100pct_survived: bool
    fact_drop_curve: dict[int, float]
    episode_drop_curve: dict[int, float]
    rank_stability: dict[int, float]
    dropped_load_bearing_ids: tuple[str, ...]
    answer_flip_detected: bool = False
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "query": self.query,
            "budgets_tested": list(self.budgets_tested),
            "tier_snapshots": [s.to_dict() for s in self.tier_snapshots],
            "mandatory_constraints_100pct_survived": self.mandatory_constraints_100pct_survived,
            "fact_drop_curve": dict(self.fact_drop_curve),
            "episode_drop_curve": dict(self.episode_drop_curve),
            "rank_stability": dict(self.rank_stability),
            "dropped_load_bearing_ids": list(self.dropped_load_bearing_ids),
            "answer_flip_detected": self.answer_flip_detected,
            "timestamp": self.timestamp.isoformat(),
        }


class ShadowRetrievalBudgetDiffer:
    """Runs multi-budget ablation diffs on `MemoryPacketBuilder` and tracks pressure coverage."""

    def __init__(
        self,
        *,
        budgets: Sequence[int] = (3000, 1500, 600),
        packet_builder: MemoryPacketBuilder | None = None,
        renderer: Callable[[MemoryPacket, int], str] | None = None,
        flip_rate_alert_threshold: float = 0.15,
    ) -> None:
        cleaned_budgets = tuple(sorted({max(50, int(b)) for b in budgets}, reverse=True))
        if not cleaned_budgets:
            raise ValueError("budgets must contain at least one positive token budget")
        self.budgets = cleaned_budgets
        self.packet_builder = packet_builder or MemoryPacketBuilder()
        self.renderer = renderer
        self.flip_rate_alert_threshold = max(0.0, min(1.0, float(flip_rate_alert_threshold)))

        self._reports: list[ShadowBudgetDiffReport] = []
        self._registered_load_bearing_ids: set[str] = set()
        self._exercised_load_bearing_ids: set[str] = set()

    @property
    def reports(self) -> tuple[ShadowBudgetDiffReport, ...]:
        return tuple(self._reports)

    def register_load_bearing_ids(self, memory_ids: Sequence[str]) -> None:
        """Register pinned/consolidated load-bearing memory IDs for pressure-coverage tracking."""
        for mid in memory_ids:
            cleaned = str(mid).strip()
            if cleaned:
                self._registered_load_bearing_ids.add(cleaned)

    def _render_at_budget(self, packet: MemoryPacket, max_tokens: int) -> str:
        if self.renderer is not None:
            return self.renderer(packet, max_tokens)
        return self.packet_builder.to_llm_context(packet, max_tokens=max_tokens, format="markdown")

    def run_budget_ablation(
        self,
        memories_or_packet: Sequence[RetrievedMemory] | MemoryPacket,
        *,
        query: str = "",
        fixture_id: str | None = None,
        answer_evaluator_fn: Callable[[str, str], str] | None = None,
    ) -> ShadowBudgetDiffReport:
        """Run paired context-budget comparisons and verify 100% mandatory constraint survival."""
        if isinstance(memories_or_packet, MemoryPacket):
            packet = memories_or_packet
            eff_query = query or packet.query or ""
        else:
            eff_query = query
            packet = self.packet_builder.build(list(memories_or_packet), query=eff_query)

        typed_constraints = extract_typed_constraints(packet)
        mandatory_source_ids = {
            str(item["source_id"])
            for item in typed_constraints
            if item.get("enforcement") == "mandatory"
        }
        mandatory_constraints: list[RetrievedMemory] = []
        seen_c_ids: set[str] = set()
        for c in packet.constraints:
            cid = str(c.record.id)
            meta = c.record.metadata or {}
            if meta.get("proustian_cue_pointer"):
                continue
            is_mandatory = cid in mandatory_source_ids or not bool(meta.get("advisory_only"))
            if is_mandatory and cid not in seen_c_ids:
                seen_c_ids.add(cid)
                mandatory_constraints.append(c)

        load_bearing_ids: set[str] = set(seen_c_ids)
        for mem in packet.all_memories:
            mid = str(mem.record.id)
            if bool((mem.record.metadata or {}).get("load_bearing")):
                load_bearing_ids.add(mid)
        self._registered_load_bearing_ids.update(load_bearing_ids)
        self._exercised_load_bearing_ids.update(load_bearing_ids)

        snapshots: list[BudgetTierSnapshot] = []
        fact_drop_curve: dict[int, float] = {}
        episode_drop_curve: dict[int, float] = {}
        rendered_by_budget: dict[int, str] = {}
        dropped_lb_accum: list[str] = []

        for budget in self.budgets:
            rendered = self._render_at_budget(packet, budget)
            rendered_by_budget[budget] = rendered
            offset_pairs: list[tuple[int, str]] = []

            c_survived = 0
            dropped_c_ids: list[str] = []
            for c in mandatory_constraints:
                cid = str(c.record.id)
                clean_txt = self.packet_builder._clean_fact_or_constraint_text(c.record.text)
                pos = _find_snippet_offset(rendered, c.record.text, clean_txt)
                if pos >= 0:
                    c_survived += 1
                    offset_pairs.append((pos, cid))
                else:
                    dropped_c_ids.append(cid)
                    if cid not in dropped_lb_accum:
                        dropped_lb_accum.append(cid)

            f_survived = 0
            for f in packet.facts:
                fid = str(f.record.id)
                clean_f = self.packet_builder._clean_fact_or_constraint_text(f.record.text)
                pos = _find_snippet_offset(rendered, f.record.text, clean_f)
                if pos >= 0:
                    f_survived += 1
                    offset_pairs.append((pos, fid))
                elif fid in load_bearing_ids and fid not in dropped_lb_accum:
                    dropped_lb_accum.append(fid)

            e_survived = 0
            for ep in packet.recent_episodes:
                eid = str(ep.record.id)
                pos = _find_snippet_offset(rendered, ep.record.text, ep.record.text)
                if pos >= 0:
                    e_survived += 1
                    offset_pairs.append((pos, eid))
                elif eid in load_bearing_ids and eid not in dropped_lb_accum:
                    dropped_lb_accum.append(eid)

            offset_pairs.sort(key=lambda pair: pair[0])
            ordered_ids = tuple(dict.fromkeys(mid for _, mid in offset_pairs))

            c_total = len(mandatory_constraints)
            f_total = len(packet.facts)
            e_total = len(packet.recent_episodes)

            c_rate = (c_survived / c_total) if c_total > 0 else 1.0
            f_rate = (f_survived / f_total) if f_total > 0 else 1.0
            e_rate = (e_survived / e_total) if e_total > 0 else 1.0

            fact_drop_curve[budget] = round(1.0 - f_rate, 6)
            episode_drop_curve[budget] = round(1.0 - e_rate, 6)

            snapshots.append(
                BudgetTierSnapshot(
                    max_tokens=budget,
                    rendered_chars=len(rendered),
                    mandatory_constraints_total=c_total,
                    mandatory_constraints_survived=c_survived,
                    constraint_survival_rate=c_rate,
                    dropped_mandatory_constraint_ids=tuple(dropped_c_ids),
                    facts_total=f_total,
                    facts_survived=f_survived,
                    fact_survival_rate=f_rate,
                    episodes_total=e_total,
                    episodes_survived=e_survived,
                    episode_survival_rate=e_rate,
                    surviving_ordered_ids=ordered_ids,
                )
            )

        ref_ids = snapshots[0].surviving_ordered_ids if snapshots else ()
        rank_stability = {
            snap.max_tokens: _compute_order_stability(ref_ids, snap.surviving_ordered_ids)
            for snap in snapshots
        }
        all_constraints_survived = all(
            snap.constraint_survival_rate == 1.0 and len(snap.dropped_mandatory_constraint_ids) == 0
            for snap in snapshots
        )

        answer_flip = False
        if answer_evaluator_fn is not None and len(self.budgets) >= 2:
            ref_answer = (
                str(answer_evaluator_fn(rendered_by_budget[self.budgets[0]], eff_query))
                .strip()
                .lower()
            )
            for b in self.budgets[1:]:
                cand_answer = (
                    str(answer_evaluator_fn(rendered_by_budget[b], eff_query)).strip().lower()
                )
                if cand_answer != ref_answer:
                    answer_flip = True
                    break

        report = ShadowBudgetDiffReport(
            fixture_id=fixture_id or f"sbd-{uuid4().hex[:10]}",
            query=eff_query,
            budgets_tested=self.budgets,
            tier_snapshots=tuple(snapshots),
            mandatory_constraints_100pct_survived=all_constraints_survived,
            fact_drop_curve=fact_drop_curve,
            episode_drop_curve=episode_drop_curve,
            rank_stability=rank_stability,
            dropped_load_bearing_ids=tuple(dropped_lb_accum),
            answer_flip_detected=answer_flip,
        )
        self._reports.append(report)
        return report

    def summary_metrics(self) -> dict[str, Any]:
        """Return aggregate constraint survival, answer-flip rate, and pressure coverage."""
        total = len(self._reports)
        flips = sum(1 for r in self._reports if r.answer_flip_detected)
        breaches = sum(1 for r in self._reports if not r.mandatory_constraints_100pct_survived)
        flip_rate = (flips / total) if total > 0 else 0.0
        reg_total = len(self._registered_load_bearing_ids)
        exercised = len(self._registered_load_bearing_ids & self._exercised_load_bearing_ids)
        coverage = (exercised / reg_total) if reg_total > 0 else 1.0
        return {
            "runs_total": total,
            "constraint_breach_runs": breaches,
            "answer_flips": flips,
            "answer_flip_rate": round(flip_rate, 4),
            "alert_triggered": flip_rate > self.flip_rate_alert_threshold or breaches > 0,
            "registered_load_bearing_count": reg_total,
            "exercised_load_bearing_count": exercised,
            "pressure_coverage_rate": round(coverage, 4),
            "unexercised_load_bearing_ids": sorted(
                self._registered_load_bearing_ids - self._exercised_load_bearing_ids
            ),
        }
