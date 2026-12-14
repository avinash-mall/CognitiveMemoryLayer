"""Per-route recall floors and canary probes for silent retrieval-loss detection.

Implements four-pathway (`vector`, `bm25`, `ppr`, `facts`) and per-query-class
(`entity_exact`, `broad_semantic`) recall floor evaluation, pooled-score mask
detection, and scheduled/offline canary probes classifying misses into
`never_scored` (index/mask failure) vs `scored_below_cutoff` (ranking/cutoff loss).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

CANONICAL_ROUTES: tuple[str, ...] = ("vector", "bm25", "ppr", "facts")
QUERY_CLASSES: tuple[str, ...] = ("entity_exact", "broad_semantic")

_ROUTE_ALIASES: dict[str, str] = {
    "vector": "vector",
    "dense": "vector",
    "bm25": "bm25",
    "sparse_bm25": "bm25",
    "lexical": "bm25",
    "ppr": "ppr",
    "hypergraph_ppr": "ppr",
    "graph": "ppr",
    "facts": "facts",
    "cues": "facts",
    "prospective": "facts",
    "prospective_parent": "facts",
}


def normalize_route_name(route: str) -> str:
    """Map internal retrieval source / diagnostic keys onto canonical pathway names."""
    key = (route or "").strip().lower()
    return _ROUTE_ALIASES.get(key, key)


def classify_query_recall_band(query: str) -> str:
    """Classify a query into `entity_exact` vs `broad_semantic` without regex backtracking."""
    text = (query or "").strip()
    if not text:
        return "broad_semantic"
    if "CML-CANARY-" in text or '"' in text or "'" in text:
        return "entity_exact"
    raw_tokens = text.split()
    for idx, tok in enumerate(raw_tokens):
        cleaned = tok.strip(".,;:!?()[]{}")
        if not cleaned:
            continue
        has_digit = any(ch.isdigit() for ch in cleaned)
        has_alpha = any(ch.isalpha() for ch in cleaned)
        if has_digit and has_alpha:
            return "entity_exact"
        if "-" in cleaned or "_" in cleaned or "/" in cleaned:
            if len(cleaned) >= 4 and (has_digit or any(ch.isupper() for ch in cleaned)):
                return "entity_exact"
        # Non-leading capitalized identifier / proper noun
        if idx > 0 and len(cleaned) >= 3 and cleaned[0].isupper():
            return "entity_exact"
        # All-caps acronym / ticket identifier
        if len(cleaned) >= 3 and cleaned.isupper() and has_alpha:
            return "entity_exact"
    return "broad_semantic"


@dataclass(frozen=True)
class RecallFloorConfig:
    """Configurable per-route and per-query-class recall floors.

    `reference_pooled_floor` is strictly diagnostic for detecting when a pooled
    average would have masked a per-route or per-class floor breach; pooled
    recall never gates `passed`.
    """

    per_route_floors: dict[str, float] = field(
        default_factory=lambda: {
            "vector": 0.70,
            "bm25": 0.75,
            "ppr": 0.60,
            "facts": 0.70,
        }
    )
    per_class_floors: dict[str, float] = field(
        default_factory=lambda: {
            "entity_exact": 0.80,
            "broad_semantic": 0.70,
        }
    )
    per_route_class_floors: dict[tuple[str, str], float] = field(default_factory=dict)
    reference_pooled_floor: float = 0.75


@dataclass(frozen=True)
class CanaryEntity:
    """Synthetic canary memory probe injected into pathway indices during offline/micro-sleep passes."""

    canary_id: str
    tenant_id: str
    surface_token: str
    content: str
    target_routes: tuple[str, ...] = CANONICAL_ROUTES
    expected_memory_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_metadata(self) -> dict[str, Any]:
        """Return metadata payload suitable for storing alongside a canary memory."""
        return {
            "is_canary_probe": True,
            "canary_id": self.canary_id,
            "canary_token": self.surface_token,
            "canary_target_routes": list(self.target_routes),
            "canary_created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True)
class CanaryProbeEvent:
    """Per-route canary probe outcome with miss attribution."""

    canary_id: str
    tenant_id: str
    route: str
    query_class: str
    query_time: datetime
    hit: bool
    miss_classification: str | None = None
    score_observed: float | None = None
    cutoff_threshold: float | None = None
    diagnostic_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "canary_id": self.canary_id,
            "tenant_id": self.tenant_id,
            "route": self.route,
            "query_class": self.query_class,
            "query_time": self.query_time.isoformat(),
            "hit": self.hit,
            "miss_classification": self.miss_classification,
            "score_observed": self.score_observed,
            "cutoff_threshold": self.cutoff_threshold,
            "diagnostic_status": self.diagnostic_status,
        }


@dataclass(frozen=True)
class RouteRecallEvaluation:
    """Evaluation snapshot separating per-route and per-class floors from pooled averages."""

    per_route_recall: dict[str, float]
    per_class_recall: dict[str, float]
    per_route_class_recall: dict[str, float]
    pooled_recall: float
    total_observations: int
    failed_routes: list[str]
    failed_classes: list[str]
    failed_route_classes: list[str]
    pooled_masked_failure: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_route_recall": dict(self.per_route_recall),
            "per_class_recall": dict(self.per_class_recall),
            "per_route_class_recall": dict(self.per_route_class_recall),
            "pooled_recall": round(self.pooled_recall, 4),
            "total_observations": self.total_observations,
            "failed_routes": list(self.failed_routes),
            "failed_classes": list(self.failed_classes),
            "failed_route_classes": list(self.failed_route_classes),
            "pooled_masked_failure": self.pooled_masked_failure,
            "passed": self.passed,
        }


class PerRouteRecallEvaluator:
    """Evaluates recall per pathway and per query class, flagging pooled-score masking."""

    def __init__(self, config: RecallFloorConfig | None = None) -> None:
        self.config = config or RecallFloorConfig()
        self._route_counts: dict[str, list[int]] = {}
        self._class_counts: dict[str, list[int]] = {}
        self._route_class_counts: dict[tuple[str, str], list[int]] = {}
        self._total_hits: int = 0
        self._total_obs: int = 0

    def record_observation(self, route: str, query_class: str, hit: bool) -> None:
        """Record a single (route, query_class) recall observation."""
        norm_route = normalize_route_name(route)
        norm_class = (query_class or "broad_semantic").strip().lower()
        hit_int = 1 if hit else 0

        r_pair = self._route_counts.setdefault(norm_route, [0, 0])
        r_pair[0] += hit_int
        r_pair[1] += 1

        c_pair = self._class_counts.setdefault(norm_class, [0, 0])
        c_pair[0] += hit_int
        c_pair[1] += 1

        rc_pair = self._route_class_counts.setdefault((norm_route, norm_class), [0, 0])
        rc_pair[0] += hit_int
        rc_pair[1] += 1

        self._total_hits += hit_int
        self._total_obs += 1

    def record_from_pathway_diagnostics(
        self,
        pathway_diagnostics: Mapping[str, str],
        *,
        query: str = "",
        query_class: str | None = None,
        served_routes: Iterable[str] | None = None,
    ) -> dict[str, bool]:
        """Ingest a `MemoryPacket.retrieval_meta['pathway_diagnostics']` snapshot."""
        q_cls = query_class or classify_query_recall_band(query)
        served_norm = (
            {normalize_route_name(r) for r in served_routes} if served_routes is not None else None
        )
        outcomes: dict[str, bool] = {}
        for raw_key, status_val in pathway_diagnostics.items():
            norm_route = normalize_route_name(raw_key)
            if norm_route not in CANONICAL_ROUTES:
                continue
            status_upper = str(status_val or "").strip().upper()
            diag_hit = status_upper.startswith("HIT:")
            is_hit = diag_hit and (served_norm is None or norm_route in served_norm)
            outcomes[norm_route] = is_hit
            self.record_observation(norm_route, q_cls, is_hit)
        return outcomes

    def evaluate(self) -> RouteRecallEvaluation:
        """Compute per-route, per-class, and pooled recall and detect masked failures."""
        per_route: dict[str, float] = {
            r: pair[0] / pair[1] for r, pair in self._route_counts.items() if pair[1] > 0
        }
        per_class: dict[str, float] = {
            c: pair[0] / pair[1] for c, pair in self._class_counts.items() if pair[1] > 0
        }
        per_rc: dict[str, float] = {
            f"{r}:{c}": pair[0] / pair[1]
            for (r, c), pair in self._route_class_counts.items()
            if pair[1] > 0
        }
        pooled = (self._total_hits / self._total_obs) if self._total_obs > 0 else 0.0

        failed_routes: list[str] = []
        for r, floor in self.config.per_route_floors.items():
            norm_r = normalize_route_name(r)
            if norm_r in per_route and per_route[norm_r] < floor:
                failed_routes.append(norm_r)

        failed_classes: list[str] = []
        for c, floor in self.config.per_class_floors.items():
            if c in per_class and per_class[c] < floor:
                failed_classes.append(c)

        failed_rc: list[str] = []
        for (r, c), floor in self.config.per_route_class_floors.items():
            key = f"{normalize_route_name(r)}:{c}"
            if key in per_rc and per_rc[key] < floor:
                failed_rc.append(key)

        has_any_failure = bool(failed_routes or failed_classes or failed_rc)
        pooled_masked = (
            self._total_obs > 0 and pooled >= self.config.reference_pooled_floor and has_any_failure
        )
        passed = self._total_obs > 0 and not has_any_failure

        return RouteRecallEvaluation(
            per_route_recall=per_route,
            per_class_recall=per_class,
            per_route_class_recall=per_rc,
            pooled_recall=pooled,
            total_observations=self._total_obs,
            failed_routes=sorted(failed_routes),
            failed_classes=sorted(failed_classes),
            failed_route_classes=sorted(failed_rc),
            pooled_masked_failure=pooled_masked,
            passed=passed,
        )


def _memory_matches_canary(item: Any, canary: CanaryEntity) -> bool:
    """Return True if a RetrievedMemory / MemoryRecord / dict matches `canary`."""
    if item is None:
        return False
    rec = getattr(item, "record", item)
    rec_id = getattr(rec, "id", None) if not isinstance(rec, dict) else rec.get("id")
    if canary.expected_memory_id and rec_id is not None:
        if str(rec_id) == str(canary.expected_memory_id):
            return True
    meta = getattr(rec, "metadata", None) if not isinstance(rec, dict) else rec.get("metadata")
    if isinstance(meta, dict):
        if meta.get("canary_id") == canary.canary_id:
            return True
        if meta.get("canary_token") == canary.surface_token:
            return True
    text = getattr(rec, "text", None) if not isinstance(rec, dict) else rec.get("text")
    return bool(isinstance(text, str) and canary.surface_token in text)


def _extract_item_score(item: Any) -> float | None:
    score = getattr(item, "relevance_score", None)
    if isinstance(score, int | float):
        return float(score)
    if isinstance(item, dict) and isinstance(item.get("score"), int | float):
        return float(item["score"])
    return None


def _item_matches_route(item: Any, norm_route: str) -> bool:
    """Return True if `item` originated from or co-activated `norm_route`."""
    src = getattr(item, "retrieval_source", None)
    if isinstance(src, str) and normalize_route_name(src) == norm_route:
        return True
    rec = getattr(item, "record", item)
    meta = getattr(rec, "metadata", None) if not isinstance(rec, dict) else rec.get("metadata")
    if isinstance(meta, dict):
        conv = meta.get("_converging_sources")
        if isinstance(conv, list | tuple | set):
            return any(normalize_route_name(str(s)) == norm_route for s in conv)
    return False


class CanaryProbeMonitor:
    """Offline/scheduled canary entity injector and per-route probe evaluator."""

    def __init__(
        self,
        config: RecallFloorConfig | None = None,
        *,
        max_events: int = 1024,
    ) -> None:
        self.evaluator = PerRouteRecallEvaluator(config=config)
        self._canaries_by_id: dict[str, CanaryEntity] = {}
        self._canaries_by_token: dict[tuple[str, str], CanaryEntity] = {}
        self._events: deque[CanaryProbeEvent] = deque(maxlen=max(16, max_events))

    def register_canary(
        self,
        tenant_id: str,
        *,
        surface_token: str | None = None,
        content: str | None = None,
        target_routes: Iterable[str] | None = None,
        expected_memory_id: str | None = None,
    ) -> CanaryEntity:
        """Create and register a distinctive canary entity for scheduled pathway probing."""
        canary_id = f"canary-{uuid4().hex[:12]}"
        token = surface_token or f"CML-CANARY-{uuid4().hex[:10].upper()}"
        routes = (
            tuple(
                dict.fromkeys(
                    normalize_route_name(r)
                    for r in (target_routes or CANONICAL_ROUTES)
                    if normalize_route_name(r) in CANONICAL_ROUTES
                )
            )
            or CANONICAL_ROUTES
        )
        body = (
            content
            or f"Diagnostic recall canary sentinel {token} for retrieval floor verification."
        )
        entity = CanaryEntity(
            canary_id=canary_id,
            tenant_id=tenant_id,
            surface_token=token,
            content=body,
            target_routes=routes,
            expected_memory_id=expected_memory_id,
        )
        self._canaries_by_id[canary_id] = entity
        self._canaries_by_token[(tenant_id, token)] = entity
        return entity

    def match_canary_query(self, tenant_id: str, query: str) -> CanaryEntity | None:
        """Fast O(1) lookup when `query` is an exact canary surface token, else token scan."""
        q_clean = (query or "").strip()
        if not q_clean:
            return None
        direct = self._canaries_by_token.get((tenant_id, q_clean))
        if direct is not None:
            return direct
        if "CML-CANARY-" not in q_clean:
            for (t_id, tok), ent in self._canaries_by_token.items():
                if t_id == tenant_id and tok in q_clean:
                    return ent
            return None
        for (t_id, tok), ent in self._canaries_by_token.items():
            if t_id == tenant_id and tok in q_clean:
                return ent
        return None

    def evaluate_probe(
        self,
        canary: CanaryEntity,
        *,
        served_memories: Sequence[Any],
        raw_route_candidates: Mapping[str, Sequence[Any]] | None = None,
        pathway_diagnostics: Mapping[str, str] | None = None,
        cutoff_threshold: float | None = None,
        query_class: str = "entity_exact",
        now: datetime | None = None,
    ) -> list[CanaryProbeEvent]:
        """Evaluate a canary probe across target pathways and classify misses.

        Miss attribution:
        - `never_scored`: canary absent from the pathway's raw candidate stream / index
          (or pathway reported `MISS:*` in `pathway_diagnostics`).
        - `scored_below_cutoff`: canary was scored by the pathway in `raw_route_candidates`
          (or pathway reported `HIT:*` when raw lists are unavailable) yet dropped before
          the served memory set.
        """
        probe_ts = now or datetime.now(UTC)
        norm_raw: dict[str, list[Any]] = {}
        if raw_route_candidates is not None:
            for r_key, items in raw_route_candidates.items():
                norm_raw.setdefault(normalize_route_name(r_key), []).extend(items)

        norm_diag: dict[str, str] = {}
        if pathway_diagnostics is not None:
            for d_key, d_val in pathway_diagnostics.items():
                norm_diag[normalize_route_name(d_key)] = str(d_val or "")

        served_canary_items = [m for m in served_memories if _memory_matches_canary(m, canary)]
        events: list[CanaryProbeEvent] = []

        for route in canary.target_routes:
            norm_route = normalize_route_name(route)
            diag_val = norm_diag.get(norm_route)
            has_raw_for_route = raw_route_candidates is not None and norm_route in norm_raw
            raw_matches = (
                [m for m in norm_raw.get(norm_route, []) if _memory_matches_canary(m, canary)]
                if has_raw_for_route
                else []
            )

            route_served_match = any(
                _item_matches_route(m, norm_route) for m in served_canary_items
            )
            if (
                not route_served_match
                and served_canary_items
                and has_raw_for_route
                and raw_matches
                and all(not getattr(m, "retrieval_source", None) for m in served_canary_items)
            ):
                route_served_match = True

            obs_score: float | None = None
            if raw_matches:
                obs_score = _extract_item_score(raw_matches[0])
            elif route_served_match and served_canary_items:
                obs_score = _extract_item_score(served_canary_items[0])

            if (
                cutoff_threshold is not None
                and obs_score is not None
                and obs_score < cutoff_threshold
                and not any(_item_matches_route(m, norm_route) for m in served_canary_items)
            ):
                route_served_match = False

            if route_served_match:
                miss_cls: str | None = None
                hit = True
            else:
                hit = False
                if has_raw_for_route:
                    miss_cls = "scored_below_cutoff" if raw_matches else "never_scored"
                elif diag_val and diag_val.upper().startswith("HIT:"):
                    miss_cls = "scored_below_cutoff"
                else:
                    miss_cls = "never_scored"

            event = CanaryProbeEvent(
                canary_id=canary.canary_id,
                tenant_id=canary.tenant_id,
                route=norm_route,
                query_class=query_class,
                query_time=probe_ts,
                hit=hit,
                miss_classification=miss_cls,
                score_observed=obs_score,
                cutoff_threshold=cutoff_threshold,
                diagnostic_status=diag_val,
            )
            self._events.append(event)
            self.evaluator.record_observation(norm_route, query_class, hit)
            events.append(event)

        return events

    def health_report(self) -> dict[str, Any]:
        """Return per-route recall floors, canary hit rates, miss breakdown, and drift timeline."""
        eval_snap = self.evaluator.evaluate()
        route_stats: dict[str, dict[str, Any]] = {}
        for r in CANONICAL_ROUTES:
            r_events = [e for e in self._events if e.route == r]
            if not r_events:
                continue
            hits = sum(1 for e in r_events if e.hit)
            never_scored = sum(1 for e in r_events if e.miss_classification == "never_scored")
            below_cutoff = sum(
                1 for e in r_events if e.miss_classification == "scored_below_cutoff"
            )
            route_stats[r] = {
                "probes": len(r_events),
                "hits": hits,
                "hit_rate": round(hits / len(r_events), 4),
                "never_scored": never_scored,
                "scored_below_cutoff": below_cutoff,
                "floor": self.evaluator.config.per_route_floors.get(r),
            }
        drift_timeline = [e.to_dict() for e in list(self._events)[-50:] if not e.hit]
        return {
            "registered_canaries": len(self._canaries_by_id),
            "total_probe_events": len(self._events),
            "per_route_canaries": route_stats,
            "evaluation": eval_snap.to_dict(),
            "drift_timeline": drift_timeline,
        }


__all__ = [
    "CANONICAL_ROUTES",
    "QUERY_CLASSES",
    "CanaryEntity",
    "CanaryProbeEvent",
    "CanaryProbeMonitor",
    "PerRouteRecallEvaluator",
    "RecallFloorConfig",
    "RouteRecallEvaluation",
    "classify_query_recall_band",
    "normalize_route_name",
]
