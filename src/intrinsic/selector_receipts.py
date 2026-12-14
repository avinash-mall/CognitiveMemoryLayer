"""Retrieval receipts and rare-failure-gated learned selector heads (v3.4+ frontier).

Replaces static similarity cutoffs in ActiveCML / retrieval candidate selection with
a lightweight learned correctness selector head trained offline from delayed task
outcomes:
1. Emits bounded `RetrievalReceipt`s capturing per-candidate feature vectors at
   recall time (`similarity`, `recency`, `confidence`, `constraint_bonus`, etc.).
2. Tracks `verified_read` stamps on entries actually read back before acting so
   consolidation can order by verified-read recency rather than write recency.
3. Joins receipts offline to delayed `goal_id` task-outcome rewards using causal/read
   credit assignment (`CreditAssignedTrainingRow`).
4. Gates selector head weight promotion (`update_selector_weights`) behind both a
   rare-failure slice coverage floor (preventing routine-win-only blind spots) and a
   rare-failure non-regression check, stamping fleet-detectable selector versions.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_RARE_FAILURE_SLICE_TAGS: frozenset[str] = frozenset(
    {
        "rare_failure",
        "high_stakes_failure",
        "high_stakes_constraint",
        "safety_critical",
        "anomaly_miss",
    }
)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _compute_query_digest(query_text: str) -> str:
    norm = " ".join((query_text or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _compute_weights_hash(weights: Mapping[str, float], bias: float) -> str:
    payload = {
        "bias": round(float(bias), 6),
        "weights": {str(k): round(float(v), 6) for k, v in sorted(weights.items())},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:8]


@dataclass(frozen=True)
class CandidateFeatureReceipt:
    """Lightweight feature vector captured for a single candidate at retrieval time."""

    entry_id: str
    features: dict[str, float]
    rank_position: int
    selected: bool = True
    verified_read: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "features": dict(self.features),
            "rank_position": self.rank_position,
            "selected": self.selected,
            "verified_read": self.verified_read,
        }


@dataclass(frozen=True)
class RetrievalReceipt:
    """Per-retrieval receipt joinable offline to delayed `goal_id` task outcomes."""

    receipt_id: str
    tenant_id: str
    goal_id: str
    query_digest: str
    candidates: tuple[CandidateFeatureReceipt, ...]
    selector_version: str
    slice_tag: str = "routine"
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "goal_id": self.goal_id,
            "query_digest": self.query_digest,
            "candidates": [c.to_dict() for c in self.candidates],
            "selector_version": self.selector_version,
            "slice_tag": self.slice_tag,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class CreditAssignedTrainingRow:
    """Offline training example produced by joining a receipt candidate to a goal outcome."""

    receipt_id: str
    tenant_id: str
    goal_id: str
    entry_id: str
    features: dict[str, float]
    outcome_reward: float
    credit_weight: float
    target_label: float
    slice_tag: str
    is_rare_failure_slice: bool


@dataclass(frozen=True)
class SelectorUpdateReport:
    """Audit receipt emitted by `SelectorReceiptLedger.update_selector_weights`."""

    promoted: bool
    previous_version: str
    active_version: str
    training_row_count: int
    rare_failure_row_count: int
    rare_failure_slice_coverage: float
    rare_failure_accuracy_before: float
    rare_failure_accuracy_after: float
    rare_failure_loss_before: float
    rare_failure_loss_after: float
    rejection_reason: str
    updated_weights: dict[str, float]
    updated_bias: float


class SelectorReceiptLedger:
    """Ring-buffered retrieval receipt ledger + rare-failure-gated learned selector head."""

    def __init__(
        self,
        *,
        initial_weights: Mapping[str, float] | None = None,
        initial_bias: float = -0.15,
        rare_failure_coverage_floor: float = 0.15,
        min_rare_failure_rows: int = 2,
        min_training_rows: int = 4,
        max_receipts: int = 8192,
        max_training_rows: int = 16384,
    ) -> None:
        if not 0.0 <= rare_failure_coverage_floor <= 1.0:
            raise ValueError("rare_failure_coverage_floor must be in [0.0, 1.0]")
        if min_training_rows < 1:
            raise ValueError("min_training_rows must be >= 1")
        if min_rare_failure_rows < 0:
            raise ValueError("min_rare_failure_rows must be >= 0")

        default_w = {
            "similarity": 1.0,
            "recency": 0.35,
            "confidence": 0.45,
            "constraint_bonus": 0.60,
            "verified_read_bonus": 0.30,
        }
        self._weights: dict[str, float] = (
            {str(k): float(v) for k, v in initial_weights.items()}
            if initial_weights is not None
            else default_w
        )
        self._bias: float = float(initial_bias)
        self._version_seq: int = 1
        self._selector_version: str = f"sel-v1-{_compute_weights_hash(self._weights, self._bias)}"

        self.rare_failure_coverage_floor = float(rare_failure_coverage_floor)
        self.min_rare_failure_rows = int(min_rare_failure_rows)
        self.min_training_rows = int(min_training_rows)
        self.max_receipts = max(1, int(max_receipts))

        self._receipts: OrderedDict[str, RetrievalReceipt] = OrderedDict()
        self._goal_to_receipts: dict[str, list[str]] = {}
        self._training_rows: deque[CreditAssignedTrainingRow] = deque(
            maxlen=max(1, int(max_training_rows))
        )
        self._verified_reads: dict[tuple[str, str], datetime] = {}

    @property
    def selector_version(self) -> str:
        return self._selector_version

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def bias(self) -> float:
        return self._bias

    @property
    def training_rows(self) -> tuple[CreditAssignedTrainingRow, ...]:
        return tuple(self._training_rows)

    def get_receipt(self, receipt_id: str) -> RetrievalReceipt | None:
        return self._receipts.get(receipt_id)

    def score_candidate(self, features: Mapping[str, float]) -> float:
        """Predict correctness probability in `[0.0, 1.0]` for a candidate feature dict."""
        return self._predict_with(features, self._weights, self._bias)

    @staticmethod
    def _predict_with(
        features: Mapping[str, float],
        weights: Mapping[str, float],
        bias: float,
    ) -> float:
        z = float(bias)
        for feat_name, feat_val in features.items():
            w = weights.get(feat_name, 0.0)
            z += w * float(feat_val)
        return round(_sigmoid(z), 6)

    def rank_candidates(
        self,
        candidates: Sequence[tuple[str, Mapping[str, float]]],
    ) -> list[tuple[str, float]]:
        """Rank `(entry_id, features)` candidates by learned selector correctness score."""
        scored = [(str(eid), self.score_candidate(feats)) for eid, feats in candidates]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def record_retrieval(
        self,
        tenant_id: str,
        goal_id: str,
        query_text: str,
        candidates: Sequence[CandidateFeatureReceipt | Mapping[str, Any]],
        *,
        slice_tag: str = "routine",
        receipt_id: str | None = None,
        timestamp: datetime | None = None,
    ) -> RetrievalReceipt:
        """Record a lightweight retrieval receipt keyed to `goal_id`."""
        t_id = (tenant_id or "").strip()
        g_id = (goal_id or "").strip()
        if not t_id or not g_id:
            raise ValueError("tenant_id and goal_id must be non-empty")

        ts = timestamp or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        norm_candidates: list[CandidateFeatureReceipt] = []
        for idx, cand in enumerate(candidates):
            if isinstance(cand, CandidateFeatureReceipt):
                norm_candidates.append(cand)
            else:
                eid = str(cand.get("entry_id") or "").strip()
                if not eid:
                    continue
                raw_feats = cand.get("features") or {}
                feats = {str(k): float(v) for k, v in raw_feats.items()}
                norm_candidates.append(
                    CandidateFeatureReceipt(
                        entry_id=eid,
                        features=feats,
                        rank_position=int(cand.get("rank_position", idx)),
                        selected=bool(cand.get("selected", True)),
                        verified_read=bool(cand.get("verified_read", False)),
                    )
                )

        rid = receipt_id or f"rr-{uuid4().hex[:12]}"
        receipt = RetrievalReceipt(
            receipt_id=rid,
            tenant_id=t_id,
            goal_id=g_id,
            query_digest=_compute_query_digest(query_text),
            candidates=tuple(norm_candidates),
            selector_version=self._selector_version,
            slice_tag=(slice_tag or "routine").strip().lower() or "routine",
            timestamp=ts,
        )

        if rid in self._receipts:
            self._receipts.move_to_end(rid)
        self._receipts[rid] = receipt
        self._goal_to_receipts.setdefault(g_id, []).append(rid)

        while len(self._receipts) > self.max_receipts:
            old_rid, old_rec = self._receipts.popitem(last=False)
            g_list = self._goal_to_receipts.get(old_rec.goal_id)
            if g_list and old_rid in g_list:
                g_list.remove(old_rid)

        for c in norm_candidates:
            if c.verified_read:
                self._verified_reads[(t_id, c.entry_id)] = ts

        return receipt

    def record_verified_read(
        self,
        receipt_id: str,
        verified_entry_ids: Sequence[str],
        *,
        read_at: datetime | None = None,
    ) -> RetrievalReceipt | None:
        """Stamp verified-read attestation on candidates actually read back before acting."""
        rec = self._receipts.get(receipt_id)
        if rec is None:
            return None
        ts = read_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        verified_set = {str(eid) for eid in verified_entry_ids}
        updated_cands: list[CandidateFeatureReceipt] = []
        for cand in rec.candidates:
            if cand.entry_id in verified_set:
                self._verified_reads[(rec.tenant_id, cand.entry_id)] = ts
                updated_cands.append(replace(cand, verified_read=True))
            else:
                updated_cands.append(cand)
        updated = replace(rec, candidates=tuple(updated_cands))
        self._receipts[receipt_id] = updated
        return updated

    def last_verified_read_at(self, tenant_id: str, entry_id: str) -> datetime | None:
        return self._verified_reads.get((tenant_id, str(entry_id)))

    def order_by_verified_read_recency(
        self,
        tenant_id: str,
        entry_ids: Sequence[str],
    ) -> list[str]:
        """Order `entry_ids` most-recently verified-read first (unverified placed last)."""
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        indexed = list(enumerate(str(eid) for eid in entry_ids))
        indexed.sort(
            key=lambda item: (
                self._verified_reads.get((tenant_id, item[1])) is not None,
                self._verified_reads.get((tenant_id, item[1]), epoch),
                -item[0],
            ),
            reverse=True,
        )
        return [eid for _, eid in indexed]

    def resolve_goal_outcome(
        self,
        goal_id: str,
        outcome_reward: float,
        *,
        cited_entry_ids: Sequence[str] | None = None,
        helpful_entry_ids: Sequence[str] | None = None,
        harmful_entry_ids: Sequence[str] | None = None,
        slice_tag_override: str | None = None,
        is_rare_failure: bool = False,
    ) -> list[CreditAssignedTrainingRow]:
        """Join delayed `goal_id` task reward offline to receipts with credit assignment."""
        g_id = (goal_id or "").strip()
        receipt_ids = self._goal_to_receipts.get(g_id, [])
        if not receipt_ids:
            return []

        reward = max(-1.0, min(1.0, float(outcome_reward)))
        # Normalize reward in [-1, 1] to base correctness target in [0, 1]
        positive_outcome = reward > 0.0
        norm_target = round((reward + 1.0) / 2.0, 6) if reward < 0.0 else round(reward, 6)

        cited_set = {str(x) for x in (cited_entry_ids or ())}
        helpful_set = {str(x) for x in (helpful_entry_ids or ())}
        harmful_set = {str(x) for x in (harmful_entry_ids or ())}

        created_rows: list[CreditAssignedTrainingRow] = []
        for rid in receipt_ids:
            rec = self._receipts.get(rid)
            if rec is None:
                continue
            eff_slice = (
                slice_tag_override.strip().lower()
                if slice_tag_override and slice_tag_override.strip()
                else rec.slice_tag
            )
            rare_flag = bool(
                is_rare_failure
                or eff_slice in _RARE_FAILURE_SLICE_TAGS
                or (reward <= 0.0 and eff_slice != "routine")
            )

            for cand in rec.candidates:
                eid = cand.entry_id
                if eid in helpful_set:
                    target = 1.0
                    credit = 1.0
                elif eid in harmful_set:
                    target = 0.0
                    credit = 1.0
                elif eid in cited_set:
                    # If an unselected candidate was later identified as the needed ground truth,
                    # train the selector positively to rescue it!
                    target = (
                        1.0 if not cand.selected else (norm_target if positive_outcome else 0.0)
                    )
                    credit = 1.0
                elif cand.selected:
                    target = norm_target if positive_outcome else 0.0
                    if cand.verified_read:
                        credit = 0.85
                    else:
                        credit = round(0.45 / (1.0 + 0.5 * max(0, cand.rank_position)), 6)
                else:
                    # Unselected, uncited candidate gets neutral-low negative target on routine wins
                    target = 0.0 if positive_outcome else 0.25
                    credit = 0.15

                row = CreditAssignedTrainingRow(
                    receipt_id=rec.receipt_id,
                    tenant_id=rec.tenant_id,
                    goal_id=g_id,
                    entry_id=eid,
                    features=dict(cand.features),
                    outcome_reward=reward,
                    credit_weight=credit,
                    target_label=target,
                    slice_tag=eff_slice,
                    is_rare_failure_slice=rare_flag,
                )
                self._training_rows.append(row)
                created_rows.append(row)

        return created_rows

    @classmethod
    def _evaluate_slice(
        cls,
        rows: Sequence[CreditAssignedTrainingRow],
        weights: Mapping[str, float],
        bias: float,
    ) -> tuple[float, float]:
        """Compute `(weighted_accuracy, weighted_log_loss)` over `rows`."""
        if not rows:
            return (1.0, 0.0)
        eps = 1e-7
        total_w = 0.0
        correct_w = 0.0
        loss_w = 0.0
        for r in rows:
            p = max(eps, min(1.0 - eps, cls._predict_with(r.features, weights, bias)))
            y = max(0.0, min(1.0, r.target_label))
            cw = max(1e-6, r.credit_weight)
            pred_pos = p >= 0.5
            true_pos = y >= 0.5
            if pred_pos == true_pos:
                correct_w += cw
            loss = -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
            loss_w += cw * loss
            total_w += cw
        return (round(correct_w / total_w, 6), round(loss_w / total_w, 6))

    def update_selector_weights(
        self,
        *,
        learning_rate: float = 0.35,
        epochs: int = 30,
        l2_reg: float = 0.005,
        rare_failure_loss_tolerance: float = 1e-4,
    ) -> SelectorUpdateReport:
        """Refit selector head weights offline, gated by rare-failure slice coverage & non-regression."""
        rows = list(self._training_rows)
        prev_ver = self._selector_version
        n_total = len(rows)

        rare_rows = [r for r in rows if r.is_rare_failure_slice]
        n_rare = len(rare_rows)
        coverage = round(n_rare / n_total, 6) if n_total > 0 else 0.0
        acc_before, loss_before = self._evaluate_slice(rare_rows, self._weights, self._bias)

        if n_total < self.min_training_rows:
            return SelectorUpdateReport(
                promoted=False,
                previous_version=prev_ver,
                active_version=prev_ver,
                training_row_count=n_total,
                rare_failure_row_count=n_rare,
                rare_failure_slice_coverage=coverage,
                rare_failure_accuracy_before=acc_before,
                rare_failure_accuracy_after=acc_before,
                rare_failure_loss_before=loss_before,
                rare_failure_loss_after=loss_before,
                rejection_reason="insufficient_training_rows",
                updated_weights=self.weights,
                updated_bias=self._bias,
            )

        if n_rare < self.min_rare_failure_rows or coverage < self.rare_failure_coverage_floor:
            return SelectorUpdateReport(
                promoted=False,
                previous_version=prev_ver,
                active_version=prev_ver,
                training_row_count=n_total,
                rare_failure_row_count=n_rare,
                rare_failure_slice_coverage=coverage,
                rare_failure_accuracy_before=acc_before,
                rare_failure_accuracy_after=acc_before,
                rare_failure_loss_before=loss_before,
                rare_failure_loss_after=loss_before,
                rejection_reason="rare_failure_coverage_below_floor",
                updated_weights=self.weights,
                updated_bias=self._bias,
            )

        # Collect all feature dimensions seen across active weights and training examples
        cand_w: dict[str, float] = dict(self._weights)
        for r in rows:
            for fk in r.features:
                cand_w.setdefault(fk, 0.0)
        cand_b = float(self._bias)

        lr = float(learning_rate)
        reg = float(l2_reg)
        total_cw = max(1e-6, sum(r.credit_weight for r in rows))

        for _ in range(max(1, int(epochs))):
            grad_w: dict[str, float] = dict.fromkeys(cand_w, 0.0)
            grad_b = 0.0
            for r in rows:
                pred = self._predict_with(r.features, cand_w, cand_b)
                err = (pred - r.target_label) * r.credit_weight
                grad_b += err
                for fk, fv in r.features.items():
                    grad_w[fk] = grad_w.get(fk, 0.0) + err * float(fv)

            cand_b -= lr * (grad_b / total_cw)
            for fk in list(cand_w.keys()):
                cand_w[fk] -= lr * ((grad_w[fk] / total_cw) + reg * cand_w[fk])

        cand_w = {k: round(v, 6) for k, v in cand_w.items()}
        cand_b = round(cand_b, 6)
        acc_after, loss_after = self._evaluate_slice(rare_rows, cand_w, cand_b)

        # Rare-failure slice non-regression guard: never sacrifice rare high-stakes cases
        if acc_after + 1e-6 < acc_before or (
            acc_after == acc_before and loss_after > loss_before + rare_failure_loss_tolerance
        ):
            return SelectorUpdateReport(
                promoted=False,
                previous_version=prev_ver,
                active_version=prev_ver,
                training_row_count=n_total,
                rare_failure_row_count=n_rare,
                rare_failure_slice_coverage=coverage,
                rare_failure_accuracy_before=acc_before,
                rare_failure_accuracy_after=acc_after,
                rare_failure_loss_before=loss_before,
                rare_failure_loss_after=loss_after,
                rejection_reason="rare_failure_slice_regression",
                updated_weights=self.weights,
                updated_bias=self._bias,
            )

        self._weights = cand_w
        self._bias = cand_b
        self._version_seq += 1
        self._selector_version = (
            f"sel-v{self._version_seq}-{_compute_weights_hash(self._weights, self._bias)}"
        )
        return SelectorUpdateReport(
            promoted=True,
            previous_version=prev_ver,
            active_version=self._selector_version,
            training_row_count=n_total,
            rare_failure_row_count=n_rare,
            rare_failure_slice_coverage=coverage,
            rare_failure_accuracy_before=acc_before,
            rare_failure_accuracy_after=acc_after,
            rare_failure_loss_before=loss_before,
            rare_failure_loss_after=loss_after,
            rejection_reason="",
            updated_weights=self.weights,
            updated_bias=self._bias,
        )
