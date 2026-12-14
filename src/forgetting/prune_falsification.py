"""Prune-policy falsification ledger for active forgetting (v3.4+ frontier).

Access-frequency retention metrics (R, recency, hit rate) otherwise act as
self-confirming ratchets: once low-scored memories are deleted/archived/compressed,
they leave the active retrieval distribution and can no longer generate counter-evidence.

`PrunePolicyFalsificationLedger` makes frequency-based pruning falsifiable by:
1. Recording bounded lexical + optional vector sketches/digests of pruned, archived,
   silenced, or compressed records (zero raw-text retention required after digesting).
2. Logging tombstone `near_hit` events into a bounded latent-demand ledger when future
   queries match pruned items above a similarity threshold `tau`.
3. Computing `false_prune_rate` and gating cold-tier rehydration promotion with a
   `demand_evidence_bonus` so falsely pruned rare-but-critical memories recover option value.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from .regrowth_ledger import compute_content_digest

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


def _extract_linear_tokens(text: str, *, max_tokens: int = 64) -> list[str]:
    """Linear O(N) alphanumeric token extractor (zero regex / zero ReDoS risk)."""
    if not text:
        return []
    chars: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch in ("_", "-"):
            chars.append(ch)
        else:
            chars.append(" ")
    raw_tokens = "".join(chars).split()
    filtered: list[str] = []
    for tok in raw_tokens:
        stripped = tok.strip("_-")
        if len(stripped) >= 2 and stripped not in _STOPWORDS:
            filtered.append(stripped)
            if len(filtered) >= max_tokens:
                break
    return filtered


def build_token_shingle_sketch(text: str, *, max_shingles: int = 64) -> frozenset[str]:
    """Build a bounded lexical unigram + bigram sketch hashed to short fixed tags."""
    tokens = _extract_linear_tokens(text, max_tokens=max_shingles)
    if not tokens:
        return frozenset()
    features: list[str] = []
    for tok in tokens:
        h = hashlib.blake2b(f"u:{tok}".encode(), digest_size=4).hexdigest()
        features.append(f"u:{h}")
    for idx in range(len(tokens) - 1):
        bg = f"{tokens[idx]}_{tokens[idx + 1]}"
        h = hashlib.blake2b(f"b:{bg}".encode(), digest_size=4).hexdigest()
        features.append(f"b:{h}")
    # Deduplicate deterministically while bounding size
    seen: list[str] = []
    seen_set: set[str] = set()
    for feat in features:
        if feat not in seen_set:
            seen_set.add(feat)
            seen.append(feat)
            if len(seen) >= max_shingles:
                break
    return frozenset(seen)


def build_embedding_sketch(
    embedding: Sequence[float] | None,
    *,
    max_dims: int = 64,
) -> tuple[float, ...] | None:
    """Project or truncate an embedding into a unit-normalized bounded float sketch."""
    if not embedding:
        return None
    n = len(embedding)
    if n <= max_dims:
        vec = [float(x) for x in embedding]
    else:
        # Deterministic block-average pooling into max_dims buckets
        vec = [0.0] * max_dims
        counts = [0] * max_dims
        for idx, val in enumerate(embedding):
            bucket = (idx * max_dims) // n
            vec[bucket] += float(val)
            counts[bucket] += 1
        for b in range(max_dims):
            if counts[b] > 0:
                vec[b] /= counts[b]
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return None
    return tuple(round(v / norm, 6) for v in vec)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    return max(-1.0, min(1.0, float(dot)))


def _lexical_sketch_similarity(
    query_shingles: frozenset[str],
    target_shingles: frozenset[str],
) -> float:
    """Compute asymmetric query-recall + Jaccard blend over hashed token/bigram sketches."""
    if not query_shingles or not target_shingles:
        return 0.0
    inter = len(query_shingles & target_shingles)
    if inter == 0:
        return 0.0
    union = len(query_shingles | target_shingles)
    query_coverage = inter / len(query_shingles)
    jaccard = inter / union if union > 0 else 0.0
    return round(0.65 * query_coverage + 0.35 * jaccard, 6)


@dataclass(frozen=True)
class PrunedTombstoneSketch:
    """Bounded sketch of a pruned/archived/compressed/silenced memory record."""

    tombstone_id: str
    tenant_id: str
    memory_id: str
    namespace: str
    action: str
    prune_reason: str
    prune_score_snapshot: float
    content_digest: str
    token_shingles: frozenset[str]
    embedding_sketch: tuple[float, ...] | None = None
    pruned_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    rehydrated: bool = False
    demand_evidence_bonus: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tombstone_id": self.tombstone_id,
            "tenant_id": self.tenant_id,
            "memory_id": self.memory_id,
            "namespace": self.namespace,
            "action": self.action,
            "prune_reason": self.prune_reason,
            "prune_score_snapshot": self.prune_score_snapshot,
            "content_digest": self.content_digest,
            "shingle_count": len(self.token_shingles),
            "has_embedding_sketch": self.embedding_sketch is not None,
            "pruned_at": self.pruned_at.isoformat(),
            "rehydrated": self.rehydrated,
            "demand_evidence_bonus": self.demand_evidence_bonus,
        }


@dataclass(frozen=True)
class TombstoneNearHitEvent:
    """Latent-demand signal emitted when a future query near-matches a pruned item."""

    event_id: str
    tenant_id: str
    tombstone_id: str
    memory_id: str
    query_digest: str
    similarity: float
    match_channel: str
    action_at_prune: str
    prune_score_snapshot: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "tenant_id": self.tenant_id,
            "tombstone_id": self.tombstone_id,
            "memory_id": self.memory_id,
            "query_digest": self.query_digest,
            "similarity": self.similarity,
            "match_channel": self.match_channel,
            "action_at_prune": self.action_at_prune,
            "prune_score_snapshot": self.prune_score_snapshot,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class PromotionCandidateVerdict:
    """Tombstone-hit-gated cold-tier rehydration promotion decision."""

    tombstone_id: str
    tenant_id: str
    memory_id: str
    action_at_prune: str
    near_hit_count: int
    max_similarity: float
    eligible_for_rehydration: bool
    demand_evidence_bonus: float


@dataclass(frozen=True)
class PruneFalsificationReport:
    """Summary metrics quantifying false-low prune error rate across policies."""

    tenant_id: str | None
    total_pruned_tracked: int
    falsified_tombstone_count: int
    near_hit_event_count: int
    false_prune_rate: float
    rehydration_candidates: tuple[str, ...]
    action_false_prune_rates: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "total_pruned_tracked": self.total_pruned_tracked,
            "falsified_tombstone_count": self.falsified_tombstone_count,
            "near_hit_event_count": self.near_hit_event_count,
            "false_prune_rate": self.false_prune_rate,
            "rehydration_candidates": list(self.rehydration_candidates),
            "action_false_prune_rates": dict(self.action_false_prune_rates),
        }


class PrunePolicyFalsificationLedger:
    """Bounded latent-demand ledger tracking near-hits against pruned tombstones."""

    def __init__(
        self,
        *,
        near_hit_threshold: float = 0.55,
        promotion_min_hits: int = 2,
        promotion_window_seconds: float = 86400.0 * 30,
        demand_bonus_per_hit: float = 0.15,
        max_demand_bonus: float = 0.45,
        max_tombstones: int = 4096,
        max_events: int = 8192,
        max_sketch_dims: int = 64,
        max_shingles: int = 64,
    ) -> None:
        if not 0.0 < near_hit_threshold <= 1.0:
            raise ValueError("near_hit_threshold must be in (0.0, 1.0]")
        if promotion_min_hits < 1:
            raise ValueError("promotion_min_hits must be >= 1")
        self.near_hit_threshold = float(near_hit_threshold)
        self.promotion_min_hits = int(promotion_min_hits)
        self.promotion_window_seconds = float(promotion_window_seconds)
        self.demand_bonus_per_hit = float(demand_bonus_per_hit)
        self.max_demand_bonus = float(max_demand_bonus)
        self.max_tombstones = max(1, int(max_tombstones))
        self.max_events = max(1, int(max_events))
        self.max_sketch_dims = max(4, int(max_sketch_dims))
        self.max_shingles = max(8, int(max_shingles))

        self._tombstones: OrderedDict[tuple[str, str], PrunedTombstoneSketch] = OrderedDict()
        self._events: deque[TombstoneNearHitEvent] = deque(maxlen=self.max_events)

    @property
    def tombstone_count(self) -> int:
        return len(self._tombstones)

    @property
    def near_hit_events(self) -> list[TombstoneNearHitEvent]:
        return list(self._events)

    def get_tombstone(self, tenant_id: str, memory_id: str) -> PrunedTombstoneSketch | None:
        return self._tombstones.get((tenant_id, str(memory_id)))

    def record_pruned(
        self,
        tenant_id: str,
        memory_id: str,
        text: str,
        *,
        action: str = "archive",
        namespace: str = "",
        prune_reason: str = "",
        prune_score_snapshot: float = 0.0,
        embedding: Sequence[float] | None = None,
        pruned_at: datetime | None = None,
    ) -> PrunedTombstoneSketch:
        """Record a bounded tombstone sketch when an item is pruned/archived/compressed."""
        ts = pruned_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        mem_key = str(memory_id)
        ns = (namespace or "").strip()
        digest = compute_content_digest(text, namespace=ns)
        shingles = build_token_shingle_sketch(text, max_shingles=self.max_shingles)
        emb_sketch = build_embedding_sketch(embedding, max_dims=self.max_sketch_dims)
        tombstone = PrunedTombstoneSketch(
            tombstone_id=f"tomb-{mem_key}",
            tenant_id=tenant_id,
            memory_id=mem_key,
            namespace=ns,
            action=str(action).strip().lower() or "archive",
            prune_reason=prune_reason or "active_forgetting",
            prune_score_snapshot=round(float(prune_score_snapshot), 6),
            content_digest=digest,
            token_shingles=shingles,
            embedding_sketch=emb_sketch,
            pruned_at=ts,
            rehydrated=False,
            demand_evidence_bonus=0.0,
        )
        key = (tenant_id, mem_key)
        if key in self._tombstones:
            self._tombstones.move_to_end(key)
        self._tombstones[key] = tombstone
        while len(self._tombstones) > self.max_tombstones:
            self._tombstones.popitem(last=False)
        return tombstone

    def probe_query(
        self,
        tenant_id: str,
        query_text: str,
        *,
        query_embedding: Sequence[float] | None = None,
        namespace: str | None = None,
        threshold: float | None = None,
        now: datetime | None = None,
    ) -> list[TombstoneNearHitEvent]:
        """Probe tombstones on a retrieval miss/recall and log near-hits >= tau."""
        tau = self.near_hit_threshold if threshold is None else float(threshold)
        ts = now or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        ns_filter = None if namespace is None else namespace.strip()
        query_digest = compute_content_digest(query_text, namespace=ns_filter or "")
        q_shingles = build_token_shingle_sketch(query_text, max_shingles=self.max_shingles)
        q_emb = build_embedding_sketch(query_embedding, max_dims=self.max_sketch_dims)

        hits: list[TombstoneNearHitEvent] = []
        for (t_id, _), tomb in self._tombstones.items():
            if t_id != tenant_id or tomb.rehydrated:
                continue
            if ns_filter is not None and tomb.namespace != ns_filter:
                continue

            lex_sim = _lexical_sketch_similarity(q_shingles, tomb.token_shingles)
            emb_sim = 0.0
            if (
                q_emb is not None
                and tomb.embedding_sketch is not None
                and len(q_emb) == len(tomb.embedding_sketch)
            ):
                emb_sim = _cosine_similarity(q_emb, tomb.embedding_sketch)

            if q_emb is not None and tomb.embedding_sketch is not None:
                if lex_sim > 0.0 and emb_sim > 0.0:
                    sim = max(emb_sim, lex_sim, 0.6 * emb_sim + 0.4 * lex_sim)
                    channel = "hybrid"
                elif emb_sim >= lex_sim:
                    sim = emb_sim
                    channel = "embedding"
                else:
                    sim = lex_sim
                    channel = "lexical_sketch"
            else:
                sim = lex_sim
                channel = "lexical_sketch"

            sim = round(float(sim), 6)
            if sim >= tau:
                ev = TombstoneNearHitEvent(
                    event_id=f"nh-{uuid4().hex[:12]}",
                    tenant_id=tenant_id,
                    tombstone_id=tomb.tombstone_id,
                    memory_id=tomb.memory_id,
                    query_digest=query_digest,
                    similarity=sim,
                    match_channel=channel,
                    action_at_prune=tomb.action,
                    prune_score_snapshot=tomb.prune_score_snapshot,
                    timestamp=ts,
                )
                self._events.append(ev)
                hits.append(ev)

        hits.sort(key=lambda e: e.similarity, reverse=True)
        return hits

    def _window_events_by_tombstone(
        self,
        tenant_id: str | None,
        *,
        now: datetime,
    ) -> dict[tuple[str, str], list[TombstoneNearHitEvent]]:
        grouped: dict[tuple[str, str], list[TombstoneNearHitEvent]] = {}
        for ev in self._events:
            if tenant_id is not None and ev.tenant_id != tenant_id:
                continue
            age_s = (now - ev.timestamp).total_seconds()
            if 0.0 <= age_s <= self.promotion_window_seconds:
                grouped.setdefault((ev.tenant_id, ev.memory_id), []).append(ev)
        return grouped

    def evaluate_promotion_gate(
        self,
        tenant_id: str | None = None,
        *,
        now: datetime | None = None,
    ) -> list[PromotionCandidateVerdict]:
        """Evaluate which cold-tier tombstones earned rehydration via post-prune demand."""
        ts = now or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        grouped = self._window_events_by_tombstone(tenant_id, now=ts)

        verdicts: list[PromotionCandidateVerdict] = []
        for (t_id, mem_id), tomb in self._tombstones.items():
            if tenant_id is not None and t_id != tenant_id:
                continue
            if tomb.rehydrated:
                continue
            evs = grouped.get((t_id, mem_id), [])
            hit_count = len(evs)
            max_sim = max((e.similarity for e in evs), default=0.0)
            eligible = hit_count >= self.promotion_min_hits
            bonus = (
                round(min(self.max_demand_bonus, hit_count * self.demand_bonus_per_hit), 6)
                if eligible
                else 0.0
            )
            verdicts.append(
                PromotionCandidateVerdict(
                    tombstone_id=tomb.tombstone_id,
                    tenant_id=t_id,
                    memory_id=mem_id,
                    action_at_prune=tomb.action,
                    near_hit_count=hit_count,
                    max_similarity=max_sim,
                    eligible_for_rehydration=eligible,
                    demand_evidence_bonus=bonus,
                )
            )
        verdicts.sort(key=lambda v: (v.near_hit_count, v.max_similarity), reverse=True)
        return verdicts

    def mark_rehydrated(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        now: datetime | None = None,
    ) -> float:
        """Mark a cold-tier item rehydrated and return its demand-evidence score bonus."""
        ts = now or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        key = (tenant_id, str(memory_id))
        tomb = self._tombstones.get(key)
        if tomb is None:
            return 0.0
        grouped = self._window_events_by_tombstone(tenant_id, now=ts)
        hit_count = len(grouped.get(key, []))
        bonus = round(min(self.max_demand_bonus, max(1, hit_count) * self.demand_bonus_per_hit), 6)
        self._tombstones[key] = replace(
            tomb,
            rehydrated=True,
            demand_evidence_bonus=bonus,
        )
        return bonus

    def compute_report(
        self,
        tenant_id: str | None = None,
        *,
        now: datetime | None = None,
    ) -> PruneFalsificationReport:
        """Compute `false_prune_rate` across tracked tombstones to audit scorer thresholds."""
        ts = now or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        tracked = [
            tomb
            for (t_id, _), tomb in self._tombstones.items()
            if tenant_id is None or t_id == tenant_id
        ]
        total = len(tracked)
        relevant_events = [
            ev for ev in self._events if tenant_id is None or ev.tenant_id == tenant_id
        ]
        hit_keys = {(ev.tenant_id, ev.memory_id) for ev in relevant_events}
        falsified = [
            tomb
            for tomb in tracked
            if (tomb.tenant_id, tomb.memory_id) in hit_keys or tomb.rehydrated
        ]
        false_rate = round(len(falsified) / total, 6) if total > 0 else 0.0

        # Per-action false-prune rate breakdown
        action_totals: dict[str, int] = {}
        action_falsified: dict[str, int] = {}
        for tomb in tracked:
            action_totals[tomb.action] = action_totals.get(tomb.action, 0) + 1
            if (tomb.tenant_id, tomb.memory_id) in hit_keys or tomb.rehydrated:
                action_falsified[tomb.action] = action_falsified.get(tomb.action, 0) + 1
        action_rates = {
            act: round(action_falsified.get(act, 0) / cnt, 6)
            for act, cnt in sorted(action_totals.items())
            if cnt > 0
        }

        verdicts = self.evaluate_promotion_gate(tenant_id=tenant_id, now=ts)
        candidates = tuple(v.memory_id for v in verdicts if v.eligible_for_rehydration)

        return PruneFalsificationReport(
            tenant_id=tenant_id,
            total_pruned_tracked=total,
            falsified_tombstone_count=len(falsified),
            near_hit_event_count=len(relevant_events),
            false_prune_rate=false_rate,
            rehydration_candidates=candidates,
            action_false_prune_rates=action_rates,
        )
