"""Cohort-level aggregate memory tiers promoting repeated cross-entity corroborations.

Clusters per-entity observations by declared `cohort_key` (e.g. street, zip,
company, segment) and synthesizes a support-counted `CohortAggregate` group node
when `>= min_distinct_entities` (default 3) distinct entities independently
corroborate the same attribute/obstacle:
- Derives confidence from corroboration count and exponential recency decay.
- Demotes stale cohort aggregates back to per-entity episodes on decay passes.
- Serves cohort-scoped queries group-first before falling back to per-entity episodes,
  and materializes `HyperedgeEngram`s so CA3 PPR propagates group priors to members.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from .hypergraph import HyperedgeEngram


def _norm_key(val: str) -> str:
    return " ".join((val or "").strip().lower().split())


@dataclass(frozen=True)
class CohortObservation:
    """Single entity observation under a declared `cohort_key`."""

    entity_id: str
    cohort_key: str
    attribute: str
    episode_id: str
    observed_at: datetime
    statement: str = ""


@dataclass(frozen=True)
class CohortAggregate:
    """Support-counted group node promoted from >= 3 distinct corroborating entities."""

    aggregate_id: str
    tenant_id: str
    cohort_key: str
    attribute: str
    summary: str
    support_count: int
    corroborating_entities: tuple[str, ...]
    member_episode_ids: tuple[str, ...]
    first_seen: datetime
    last_corroborated: datetime
    decay_tau_hours: float = 336.0
    status: str = "active"  # "active" | "demoted_to_episodes"

    def compute_confidence(self, *, now: datetime | None = None) -> float:
        """Compute confidence from independent entity support count and recency decay."""
        ref_now = now or datetime.now(UTC)
        last_utc = (
            self.last_corroborated
            if self.last_corroborated.tzinfo is not None
            else self.last_corroborated.replace(tzinfo=UTC)
        )
        age_hours = max(0.0, (ref_now - last_utc).total_seconds() / 3600.0)
        corroboration_base = min(0.96, 0.55 + 0.11 * max(0, self.support_count - 1))
        tau = max(1.0, float(self.decay_tau_hours))
        decay_factor = math.exp(-age_hours / tau)
        return round(corroboration_base * decay_factor, 4)

    def to_hyperedge_engram(self, *, now: datetime | None = None) -> HyperedgeEngram:
        """Materialize a backward-compatible `HyperedgeEngram` linking cohort and member entities."""
        seed = f"{self.tenant_id}:cohort:{self.cohort_key}:{self.attribute}"
        engram_key = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:32]
        conf = self.compute_confidence(now=now)
        weight = round(min(2.2, 1.0 + 0.18 * max(0, self.support_count - 2)), 3)
        return HyperedgeEngram(
            engram_key=engram_key,
            tenant_id=self.tenant_id,
            event_summary=self.summary,
            actors=list(self.corroborating_entities),
            entities=[f"cohort:{self.cohort_key}", self.cohort_key, *self.corroborating_entities],
            prospective_cues=[self.cohort_key, self.attribute],
            episode_ids=list(self.member_episode_ids),
            confidence=conf,
            synaptic_weight=weight,
        )

    def to_dict(self, *, now: datetime | None = None) -> dict[str, Any]:
        return {
            "aggregate_id": self.aggregate_id,
            "tenant_id": self.tenant_id,
            "cohort_key": self.cohort_key,
            "attribute": self.attribute,
            "summary": self.summary,
            "support_count": self.support_count,
            "corroborating_entities": list(self.corroborating_entities),
            "member_episode_ids": list(self.member_episode_ids),
            "first_seen": self.first_seen.isoformat(),
            "last_corroborated": self.last_corroborated.isoformat(),
            "decay_tau_hours": self.decay_tau_hours,
            "confidence": self.compute_confidence(now=now),
            "status": self.status,
        }


@dataclass(frozen=True)
class CohortQueryResult:
    """Cohort-first retrieval result with automatic per-entity episode fallback."""

    cohort_key: str
    served_from_tier: str  # "cohort_aggregate" | "per_entity_fallback"
    aggregates: tuple[CohortAggregate, ...]
    fallback_episode_ids: tuple[str, ...]
    ppr_prior_entities: tuple[str, ...]


class CohortAggregateEngine:
    """Promotes >= 3 distinct entity corroborations into `CohortAggregate` tiers and handles decay."""

    def __init__(
        self,
        *,
        min_distinct_entities: int = 3,
        decay_tau_hours: float = 336.0,
        demotion_confidence_floor: float = 0.35,
    ) -> None:
        self.min_distinct_entities = max(2, int(min_distinct_entities))
        self.decay_tau_hours = max(1.0, float(decay_tau_hours))
        self.demotion_confidence_floor = float(demotion_confidence_floor)

        # (tenant_id, cohort_key, attribute) -> list[CohortObservation]
        self._observations: dict[tuple[str, str, str], list[CohortObservation]] = {}
        # (tenant_id, cohort_key, attribute) -> CohortAggregate
        self._aggregates: dict[tuple[str, str, str], CohortAggregate] = {}

    def ingest_observation(
        self,
        tenant_id: str,
        *,
        cohort_key: str,
        entity_id: str,
        attribute: str,
        episode_id: str,
        statement: str = "",
        observed_at: datetime | None = None,
    ) -> CohortAggregate | None:
        """Record a per-entity cohort observation and promote if distinct entity support >= threshold."""
        c_key = _norm_key(cohort_key)
        e_id = _norm_key(entity_id)
        attr = _norm_key(attribute)
        if not c_key or not e_id or not attr:
            return None

        ts = observed_at or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        obs = CohortObservation(
            entity_id=e_id,
            cohort_key=c_key,
            attribute=attr,
            episode_id=str(episode_id),
            observed_at=ts,
            statement=statement,
        )
        bucket_key = (tenant_id, c_key, attr)
        bucket = self._observations.setdefault(bucket_key, [])
        bucket.append(obs)

        distinct_entities = tuple(dict.fromkeys(o.entity_id for o in bucket))
        if len(distinct_entities) < self.min_distinct_entities:
            return None

        ep_ids = tuple(dict.fromkeys(o.episode_id for o in bucket))
        first_seen = min(o.observed_at for o in bucket)
        last_seen = max(o.observed_at for o in bucket)
        agg_hash = hashlib.sha256(f"{tenant_id}|{c_key}|{attr}".encode()).hexdigest()[:12]
        summary = (
            f"Cohort '{c_key}' corroborated '{attr}' across "
            f"{len(distinct_entities)} distinct entities ({', '.join(distinct_entities[:5])})."
        )
        agg = CohortAggregate(
            aggregate_id=f"cohort-{agg_hash}",
            tenant_id=tenant_id,
            cohort_key=c_key,
            attribute=attr,
            summary=summary,
            support_count=len(distinct_entities),
            corroborating_entities=distinct_entities,
            member_episode_ids=ep_ids,
            first_seen=first_seen,
            last_corroborated=last_seen,
            decay_tau_hours=self.decay_tau_hours,
            status="active",
        )
        self._aggregates[bucket_key] = agg
        return agg

    def ingest_records(
        self,
        tenant_id: str,
        records: Sequence[Any],
        *,
        now: datetime | None = None,
    ) -> list[CohortAggregate]:
        """Extract cohort observations from `MemoryRecord` / `RetrievedMemory` items and promote."""
        promoted: dict[str, CohortAggregate] = {}
        for item in records:
            rec = getattr(item, "record", item)
            meta = getattr(rec, "metadata", None)
            if not isinstance(meta, Mapping):
                continue
            cohort_key = str(meta.get("cohort_key") or "").strip()
            attribute = str(meta.get("cohort_attribute") or meta.get("attribute") or "").strip()
            entity_id = str(meta.get("entity_id") or meta.get("subject") or "").strip()
            if not entity_id:
                ents = getattr(rec, "entities", None) or []
                if ents:
                    first_ent = ents[0]
                    entity_id = str(
                        getattr(first_ent, "normalized", None)
                        or getattr(first_ent, "text", None)
                        or first_ent
                    ).strip()
            if not cohort_key or not attribute or not entity_id:
                continue
            rec_ts = getattr(rec, "timestamp", None)
            obs_ts = rec_ts if isinstance(rec_ts, datetime) else (now or datetime.now(UTC))
            agg = self.ingest_observation(
                tenant_id,
                cohort_key=cohort_key,
                entity_id=entity_id,
                attribute=attribute,
                episode_id=str(getattr(rec, "id", "")),
                statement=str(getattr(rec, "text", "") or ""),
                observed_at=obs_ts,
            )
            if agg is not None:
                promoted[agg.aggregate_id] = agg
        return list(promoted.values())

    def apply_decay_cycle(
        self,
        tenant_id: str,
        *,
        now: datetime | None = None,
    ) -> list[CohortAggregate]:
        """Demote stale cohort aggregates back to per-entity episodes when confidence decays below floor."""
        ref_now = now or datetime.now(UTC)
        demoted: list[CohortAggregate] = []
        for b_key, agg in list(self._aggregates.items()):
            if b_key[0] != tenant_id or agg.status != "active":
                continue
            conf = agg.compute_confidence(now=ref_now)
            if conf < self.demotion_confidence_floor:
                updated = replace(agg, status="demoted_to_episodes")
                self._aggregates[b_key] = updated
                demoted.append(updated)
        return demoted

    def query_cohort(
        self,
        tenant_id: str,
        cohort_key: str,
        *,
        attribute_query: str = "",
        now: datetime | None = None,
    ) -> CohortQueryResult:
        """Resolve a cohort-scoped query against active group nodes first, else fall back to episodes."""
        ref_now = now or datetime.now(UTC)
        c_key = _norm_key(cohort_key)
        q_norm = _norm_key(attribute_query)
        q_tokens = set(q_norm.split()) if q_norm else set()

        # Refresh decay check lazily for queried cohort
        active_matches: list[CohortAggregate] = []
        for (t_id, ck, _attr), agg in list(self._aggregates.items()):
            if t_id != tenant_id or ck != c_key:
                continue
            if (
                agg.status == "active"
                and agg.compute_confidence(now=ref_now) < self.demotion_confidence_floor
            ):
                agg = replace(agg, status="demoted_to_episodes")
                self._aggregates[(t_id, ck, _attr)] = agg
            if agg.status != "active":
                continue
            if q_tokens:
                attr_tokens = set(agg.attribute.replace("_", " ").split()) | set(
                    agg.attribute.split()
                )
                if q_norm not in agg.attribute and not (q_tokens & attr_tokens):
                    continue
            active_matches.append(agg)

        if active_matches:
            active_matches.sort(
                key=lambda a: (a.compute_confidence(now=ref_now), a.support_count),
                reverse=True,
            )
            prior_entities = tuple(
                dict.fromkeys(ent for a in active_matches for ent in a.corroborating_entities)
            )
            return CohortQueryResult(
                cohort_key=c_key,
                served_from_tier="cohort_aggregate",
                aggregates=tuple(active_matches),
                fallback_episode_ids=(),
                ppr_prior_entities=prior_entities,
            )

        # Fallback to per-entity episodes for that cohort
        fallback_eps: list[str] = []
        seen_eps: set[str] = set()
        for (t_id, ck, attr), obs_list in self._observations.items():
            if t_id != tenant_id or ck != c_key:
                continue
            if q_tokens:
                attr_tokens = set(attr.replace("_", " ").split()) | set(attr.split())
                if q_norm not in attr and not (q_tokens & attr_tokens):
                    continue
            for o in obs_list:
                if o.episode_id not in seen_eps:
                    seen_eps.add(o.episode_id)
                    fallback_eps.append(o.episode_id)

        return CohortQueryResult(
            cohort_key=c_key,
            served_from_tier="per_entity_fallback",
            aggregates=(),
            fallback_episode_ids=tuple(fallback_eps),
            ppr_prior_entities=(),
        )


__all__ = [
    "CohortAggregate",
    "CohortAggregateEngine",
    "CohortObservation",
    "CohortQueryResult",
]
