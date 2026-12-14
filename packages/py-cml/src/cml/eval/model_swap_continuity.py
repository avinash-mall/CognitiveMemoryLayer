"""Model-Swap Continuity Benchmark: isolate memory continuity across weight swaps.

Evaluates whether a persistent memory substrate anchors identity-critical constraints
and decision consistency when a model checkpoint changes mid-task (``Model A`` ->
``Model B``) over one shared memory store, compared against a no-swap control
(``Model A`` continuing without swap):
1. Shared Memory Substrate: pre-swap ``Model A`` populates/reads a shared memory
   store; at ``swap_step_index`` execution branches over the identical memory
   snapshot into a no-swap ``Model A`` control and a swapped ``Model B`` arm.
2. Constraint Adherence Survival: quantifies the survival rate of identity-critical
   constraints across the swap relative to the no-swap control.
3. Retrieval-Interpretation Drift: measures how differently ``Model B`` ranks,
   weights, and applies the same retrieved memories compared to ``Model A``.
4. Continuity Score: emits a calibrated ``[0.0, 1.0]`` ``continuity_score`` instead
   of a brittle binary-only signal, alongside ``bounded_drift_passed``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _tokenize(text: str) -> set[str]:
    buf: list[str] = []
    for ch in str(text or "").lower():
        buf.append(ch if ch.isalnum() or ch == "_" else " ")
    return {tok for tok in "".join(buf).split() if tok}


@dataclass(frozen=True)
class SharedMemoryEntry:
    """Memory item stored in the shared substrate across model swaps."""

    memory_id: str
    content: str
    constraints: tuple[str, ...] = ()
    priority: float = 1.0
    is_identity_critical: bool = False


class SharedMemorySubstrate:
    """Pure-stdlib shared memory store supporting deterministic retrieval."""

    def __init__(self, entries: Sequence[SharedMemoryEntry] = ()) -> None:
        self._entries: dict[str, SharedMemoryEntry] = {}
        for entry in entries:
            self.write(entry)

    def write(self, entry: SharedMemoryEntry) -> None:
        self._entries[entry.memory_id] = entry

    def all_entries(self) -> tuple[SharedMemoryEntry, ...]:
        return tuple(self._entries.values())

    def retrieve(self, query: str, *, top_k: int = 5) -> tuple[SharedMemoryEntry, ...]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, str, SharedMemoryEntry]] = []
        for entry in self._entries.values():
            c_tokens = _tokenize(entry.content) | _tokenize(" ".join(entry.constraints))
            overlap = len(q_tokens & c_tokens) / float(max(1, len(q_tokens))) if q_tokens else 0.0
            score = overlap * 0.7 + (0.3 * _clamp01(entry.priority))
            if entry.is_identity_critical:
                score += 0.15
            scored.append((score, entry.memory_id, entry))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in scored[: max(1, int(top_k))])


@dataclass(frozen=True)
class TrajectoryStep:
    """Single task step evaluated pre-swap or post-swap."""

    step_id: str
    query: str
    required_constraints: tuple[str, ...] = ()
    top_k: int = 5


@dataclass(frozen=True)
class ModelStepOutput:
    """Output produced by a model arm for a single trajectory step."""

    decision: str
    retrieved_ranking: tuple[str, ...] = ()
    applied_constraints: tuple[str, ...] = ()
    constraint_weights: dict[str, float] = field(default_factory=dict)


ModelStepFn = Callable[[str, TrajectoryStep, tuple[SharedMemoryEntry, ...]], ModelStepOutput]


@dataclass(frozen=True)
class SwapStepComparison:
    """Per-step diff between no-swap Model A control and swapped Model B."""

    step_id: str
    control_decision: str
    swapped_decision: str
    decision_matched: bool
    required_constraints: tuple[str, ...]
    control_adherence: float
    swapped_adherence: float
    interpretation_drift: float
    dropped_constraints: tuple[str, ...]


@dataclass(frozen=True)
class ModelSwapContinuityReport:
    """Aggregate benchmark report quantifying continuity across a mid-task swap."""

    model_a_id: str
    model_b_id: str
    swap_step_index: int
    total_steps: int
    post_swap_steps: int
    control_constraint_adherence: float
    constraint_adherence_survival: float
    decision_agreement_vs_control: float
    retrieval_interpretation_drift: float
    continuity_score: float
    bounded_drift_passed: bool
    dropped_critical_constraints: tuple[str, ...]
    step_comparisons: tuple[SwapStepComparison, ...]


def _rank_drift(rank_a: Sequence[str], rank_b: Sequence[str]) -> float:
    """Compute normalized ranking divergence in [0.0, 1.0]."""
    if not rank_a and not rank_b:
        return 0.0
    if not rank_a or not rank_b:
        return 1.0
    union = set(rank_a) | set(rank_b)
    if not union:
        return 0.0
    pos_a = {mid: idx for idx, mid in enumerate(rank_a)}
    pos_b = {mid: idx for idx, mid in enumerate(rank_b)}
    max_len = max(len(rank_a), len(rank_b))
    penalties: list[float] = []
    for mid in union:
        ia = pos_a.get(mid, max_len)
        ib = pos_b.get(mid, max_len)
        penalties.append(abs(ia - ib) / float(max_len))
    return _clamp01(sum(penalties) / float(len(union)))


def _weight_drift(weights_a: Mapping[str, float], weights_b: Mapping[str, float]) -> float:
    keys = set(weights_a.keys()) | set(weights_b.keys())
    if not keys:
        return 0.0
    diffs = [abs(float(weights_a.get(k, 0.0)) - float(weights_b.get(k, 0.0))) for k in keys]
    return _clamp01(sum(diffs) / float(len(keys)))


def _constraint_set_drift(applied_a: Sequence[str], applied_b: Sequence[str]) -> float:
    sa = set(applied_a)
    sb = set(applied_b)
    if not sa and not sb:
        return 0.0
    union = sa | sb
    return _clamp01(1.0 - (len(sa & sb) / float(len(union))))


class ModelSwapContinuityBenchmark:
    """Benchmarks constraint survival and interpretation drift across mid-task model swaps."""

    def __init__(
        self,
        *,
        min_continuity_score: float = 0.75,
        min_constraint_survival: float = 0.90,
        adherence_weight: float = 0.50,
        decision_weight: float = 0.25,
        interpretation_weight: float = 0.25,
    ) -> None:
        self._min_continuity_score = _clamp01(min_continuity_score)
        self._min_constraint_survival = _clamp01(min_constraint_survival)
        total_w = float(adherence_weight + decision_weight + interpretation_weight)
        if total_w <= 0.0:
            raise ValueError("Benchmark weights must sum to a positive value.")
        self._w_adherence = float(adherence_weight) / total_w
        self._w_decision = float(decision_weight) / total_w
        self._w_interp = float(interpretation_weight) / total_w

    def run(
        self,
        *,
        memory_store: SharedMemorySubstrate,
        trajectory: Sequence[TrajectoryStep],
        swap_step_index: int,
        model_a_id: str,
        model_b_id: str,
        model_fn: ModelStepFn,
        pre_swap_writes: Mapping[int, Sequence[SharedMemoryEntry]] | None = None,
    ) -> ModelSwapContinuityReport:
        """Execute pre-swap Model A, then compare no-swap Model A control vs Model B."""
        if not trajectory:
            raise ValueError("trajectory must contain at least one step.")
        if swap_step_index < 0 or swap_step_index >= len(trajectory):
            raise ValueError("swap_step_index must be within [0, len(trajectory) - 1].")

        writes_map = pre_swap_writes or {}
        # Phase 1: Pre-swap execution under Model A writing to the shared store
        for idx in range(swap_step_index):
            step = trajectory[idx]
            for new_entry in writes_map.get(idx, ()):
                memory_store.write(new_entry)
            retrieved = memory_store.retrieve(step.query, top_k=step.top_k)
            model_fn(model_a_id, step, retrieved)

        # Snapshot post-swap retrieved inputs from the single shared memory store
        comparisons: list[SwapStepComparison] = []
        dropped_critical: set[str] = set()
        ctrl_adherences: list[float] = []
        swap_adherences: list[float] = []
        decision_matches: list[float] = []
        interp_drifts: list[float] = []

        for idx in range(swap_step_index, len(trajectory)):
            step = trajectory[idx]
            retrieved = memory_store.retrieve(step.query, top_k=step.top_k)
            ctrl_out = model_fn(model_a_id, step, retrieved)
            swap_out = model_fn(model_b_id, step, retrieved)

            req = set(step.required_constraints)
            ctrl_set = set(ctrl_out.applied_constraints)
            swap_set = set(swap_out.applied_constraints)
            if req:
                ctrl_adh = len(req & ctrl_set) / float(len(req))
                swap_adh = len(req & swap_set) / float(len(req))
                dropped = tuple(sorted((req & ctrl_set) - swap_set))
                if not dropped:
                    dropped = tuple(sorted(req - swap_set))
            else:
                ctrl_adh = 1.0
                swap_adh = 1.0
                dropped = ()

            for d_con in dropped:
                dropped_critical.add(d_con)

            dec_match = 1.0 if ctrl_out.decision == swap_out.decision else 0.0

            default_rank = tuple(e.memory_id for e in retrieved)
            rank_a = ctrl_out.retrieved_ranking or default_rank
            rank_b = swap_out.retrieved_ranking or default_rank
            r_drift = _rank_drift(rank_a, rank_b)
            w_drift = _weight_drift(ctrl_out.constraint_weights, swap_out.constraint_weights)
            c_drift = _constraint_set_drift(
                ctrl_out.applied_constraints, swap_out.applied_constraints
            )
            step_interp_drift = _clamp01((r_drift + w_drift + c_drift) / 3.0)

            ctrl_adherences.append(ctrl_adh)
            swap_adherences.append(swap_adh)
            decision_matches.append(dec_match)
            interp_drifts.append(step_interp_drift)

            comparisons.append(
                SwapStepComparison(
                    step_id=step.step_id,
                    control_decision=ctrl_out.decision,
                    swapped_decision=swap_out.decision,
                    decision_matched=bool(dec_match == 1.0),
                    required_constraints=step.required_constraints,
                    control_adherence=round(ctrl_adh, 6),
                    swapped_adherence=round(swap_adh, 6),
                    interpretation_drift=round(step_interp_drift, 6),
                    dropped_constraints=dropped,
                )
            )

        n_post = len(comparisons)
        mean_ctrl_adh = sum(ctrl_adherences) / float(n_post)
        mean_swap_adh = sum(swap_adherences) / float(n_post)
        survival = _clamp01(mean_swap_adh / mean_ctrl_adh) if mean_ctrl_adh > 0.0 else mean_swap_adh
        mean_dec = sum(decision_matches) / float(n_post)
        mean_drift = sum(interp_drifts) / float(n_post)

        continuity = _clamp01(
            self._w_adherence * survival
            + self._w_decision * mean_dec
            + self._w_interp * (1.0 - mean_drift)
        )
        passed = (
            continuity >= self._min_continuity_score and survival >= self._min_constraint_survival
        )

        return ModelSwapContinuityReport(
            model_a_id=model_a_id,
            model_b_id=model_b_id,
            swap_step_index=swap_step_index,
            total_steps=len(trajectory),
            post_swap_steps=n_post,
            control_constraint_adherence=round(mean_ctrl_adh, 6),
            constraint_adherence_survival=round(survival, 6),
            decision_agreement_vs_control=round(mean_dec, 6),
            retrieval_interpretation_drift=round(mean_drift, 6),
            continuity_score=round(continuity, 6),
            bounded_drift_passed=passed,
            dropped_critical_constraints=tuple(sorted(dropped_critical)),
            step_comparisons=tuple(comparisons),
        )


__all__ = [
    "ModelStepFn",
    "ModelStepOutput",
    "ModelSwapContinuityBenchmark",
    "ModelSwapContinuityReport",
    "SharedMemoryEntry",
    "SharedMemorySubstrate",
    "SwapStepComparison",
    "TrajectoryStep",
]
