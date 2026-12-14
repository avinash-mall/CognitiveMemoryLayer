"""Delete-Ack Generation Barrier: fence in-flight retrievals and lagging replicas on forget.

Prevents two post-delete disclosure races that survive static tombstone propagation:
1. In-flight retrieval race: a query that began at ``read_start_gen`` before a delete commit
   and finishes after ``current_delete_gen > read_start_gen`` revalidates its candidate set
   at serve time, scrubbing newly forgotten records (and derived summaries citing them) into
   ``tombstones_hidden`` so ``completeness_manifest["population_conserved"] == True``.
2. Replica lag & failover promotion race: tracks replica ``observed_gen`` watermarks so delete
   acknowledgments degrade to ``"pending_replication"`` when readable replicas lag, and stale
   failover candidates cannot be promoted to serve memory reads until caught up.

Tracks staged deletion lifecycle:
``primary_committed -> barrier_enforced -> propagation_verified``.
Imposes zero hot-path overhead when ``delete_gen`` has not advanced during a read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

STAGE_PRIMARY_COMMITTED = "primary_committed"
STAGE_BARRIER_ENFORCED = "barrier_enforced"
STAGE_PROPAGATION_VERIFIED = "propagation_verified"

VALID_DELETION_STAGES: tuple[str, ...] = (
    STAGE_PRIMARY_COMMITTED,
    STAGE_BARRIER_ENFORCED,
    STAGE_PROPAGATION_VERIFIED,
)

_STAGE_ORDER: dict[str, int] = {
    STAGE_PRIMARY_COMMITTED: 0,
    STAGE_BARRIER_ENFORCED: 1,
    STAGE_PROPAGATION_VERIFIED: 2,
}

ACK_COMMITTED = "committed"
ACK_PENDING_REPLICATION = "pending_replication"

_DERIVED_PROVENANCE_KEYS: tuple[str, ...] = (
    "source_episode_ids",
    "source_ids",
    "evidence_ids",
    "episode_ids",
)


def _extract_candidate_id_and_provenance(cand: Any) -> tuple[str, set[str]]:
    """Extract record ID and any derived/consolidated source episode IDs in O(K)."""
    rec = getattr(cand, "record", cand)
    if isinstance(rec, Mapping):
        cid = str(rec.get("id") or rec.get("memory_id") or "").strip()
        raw_meta = rec.get("metadata")
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    else:
        cid = str(getattr(rec, "id", None) or getattr(rec, "memory_id", None) or "").strip()
        raw_meta = getattr(rec, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}

    prov_ids: set[str] = set()
    for key in _DERIVED_PROVENANCE_KEYS:
        val = meta.get(key)
        if isinstance(val, Sequence) and not isinstance(val, str):
            for entry in val:
                s_ent = str(entry).strip()
                if s_ent:
                    prov_ids.add(s_ent)
    for single_key in ("parent_id", "source_id", "derived_from_id"):
        s_val = meta.get(single_key)
        if s_val:
            prov_ids.add(str(s_val).strip())
    return cid, prov_ids


@dataclass
class DeletionGenerationRecord:
    """Per-generation staged delete watermark entry for a tenant."""

    tenant_id: str
    delete_gen: int
    action: str
    forgotten_ids: frozenset[str]
    stage: str = STAGE_PRIMARY_COMMITTED
    stage_history: list[str] = field(default_factory=lambda: [STAGE_PRIMARY_COMMITTED])
    verified_stores: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def advance_stage(self, new_stage: str, *, now: datetime | None = None) -> None:
        if new_stage not in _STAGE_ORDER:
            raise ValueError(f"Unknown deletion stage: {new_stage!r}")
        cur_ord = _STAGE_ORDER[self.stage]
        next_ord = _STAGE_ORDER[new_stage]
        if next_ord < cur_ord:
            raise ValueError(f"Cannot regress deletion stage from {self.stage!r} to {new_stage!r}")
        if next_ord == cur_ord:
            return
        # Ensure intermediate stage is recorded if advancing from primary_committed -> propagation_verified
        if cur_ord == 0 and next_ord == 2 and STAGE_BARRIER_ENFORCED not in self.stage_history:
            self.stage_history.append(STAGE_BARRIER_ENFORCED)
        self.stage = new_stage
        self.stage_history.append(new_stage)
        self.updated_at = now or datetime.now(UTC)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "delete_gen": self.delete_gen,
            "action": self.action,
            "forgotten_ids": sorted(self.forgotten_ids),
            "stage": self.stage,
            "stage_history": list(self.stage_history),
            "verified_stores": list(self.verified_stores),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class ReplicaWatermark:
    """Observed commit generation watermark for a read-serving replica."""

    replica_id: str
    observed_gen: int = 0
    can_serve_reads: bool = True
    lag_budget_seconds: float = 5.0
    last_heartbeat_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "observed_gen": self.observed_gen,
            "can_serve_reads": self.can_serve_reads,
            "lag_budget_seconds": self.lag_budget_seconds,
            "last_heartbeat_at": self.last_heartbeat_at.isoformat(),
        }


@dataclass(frozen=True)
class DeleteAckEvaluation:
    """Delete acknowledgment verdict accounting for propagation stage and replica watermarks."""

    tenant_id: str
    delete_gen: int
    stage: str
    ack_status: str
    all_replicas_caught_up: bool
    lagging_replicas: tuple[str, ...]
    lag_budget_seconds: float
    page_if_exceeded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "delete_gen": self.delete_gen,
            "stage": self.stage,
            "ack": self.ack_status,
            "all_replicas_caught_up": self.all_replicas_caught_up,
            "lagging_replicas": list(self.lagging_replicas),
            "lag_budget_s": self.lag_budget_seconds,
            "page_if_exceeded": self.page_if_exceeded,
        }


@dataclass(frozen=True)
class FailoverPromotionVerdict:
    """Gate decision when promoting a read replica to primary or read-serving role."""

    replica_id: str
    allowed: bool
    observed_gen: int
    required_gen: int
    gen_deficit: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "allowed": self.allowed,
            "observed_gen": self.observed_gen,
            "required_gen": self.required_gen,
            "gen_deficit": self.gen_deficit,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class BarrierRevalidationResult:
    """Outcome of revalidating an in-flight retrieval candidate batch against delete watermarks."""

    tenant_id: str
    read_start_gen: int
    serve_gen: int
    revalidated: bool
    scrubbed_ids: tuple[str, ...]
    newly_hidden_tombstones: int
    active_candidates: list[Any]
    reranked_candidates: list[Any]
    quarantined_candidates: list[Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "read_start_gen": self.read_start_gen,
            "serve_gen": self.serve_gen,
            "revalidated": self.revalidated,
            "scrubbed_ids": list(self.scrubbed_ids),
            "newly_hidden_tombstones": self.newly_hidden_tombstones,
        }


class DeleteGenerationBarrier:
    """Per-tenant monotonic delete generation tracker and in-flight retrieval barrier."""

    def __init__(self, *, default_lag_budget_seconds: float = 5.0) -> None:
        self.default_lag_budget_seconds = max(0.1, float(default_lag_budget_seconds))
        self._tenant_gen: dict[str, int] = {}
        self._global_gen: int = 0
        self._forgotten_ids_by_gen: dict[str, dict[int, frozenset[str]]] = {}
        self._id_latest_gen: dict[str, dict[str, int]] = {}
        self._records_by_gen: dict[str, dict[int, DeletionGenerationRecord]] = {}
        self._replicas: dict[str, ReplicaWatermark] = {}

    def current_generation(self, tenant_id: str) -> int:
        """O(1) read of the tenant's latest monotonic ``delete_gen`` (0 if none)."""
        return self._tenant_gen.get(tenant_id, 0)

    @property
    def global_generation(self) -> int:
        return self._global_gen

    def forgotten_ids_by_generation(self, tenant_id: str) -> dict[int, frozenset[str]]:
        """Return copy of ``{delete_gen: frozenset(memory_ids)}`` for ``tenant_id``."""
        return dict(self._forgotten_ids_by_gen.get(tenant_id, {}))

    def get_generation_record(
        self, tenant_id: str, delete_gen: int
    ) -> DeletionGenerationRecord | None:
        return self._records_by_gen.get(tenant_id, {}).get(int(delete_gen))

    def record_primary_commit(
        self,
        tenant_id: str,
        target_ids: Sequence[Any],
        *,
        action: str = "delete",
        now: datetime | None = None,
    ) -> DeletionGenerationRecord:
        """Allocate next monotonic ``delete_gen`` at stage ``primary_committed``."""
        ref_now = now or datetime.now(UTC)
        cleaned_ids = frozenset(str(tid).strip() for tid in target_ids if str(tid).strip())
        next_gen = self._tenant_gen.get(tenant_id, 0) + 1
        self._tenant_gen[tenant_id] = next_gen
        self._global_gen += 1

        by_gen = self._forgotten_ids_by_gen.setdefault(tenant_id, {})
        by_gen[next_gen] = cleaned_ids

        id_map = self._id_latest_gen.setdefault(tenant_id, {})
        for mid in cleaned_ids:
            id_map[mid] = next_gen

        rec = DeletionGenerationRecord(
            tenant_id=tenant_id,
            delete_gen=next_gen,
            action=action,
            forgotten_ids=cleaned_ids,
            stage=STAGE_PRIMARY_COMMITTED,
            stage_history=[STAGE_PRIMARY_COMMITTED],
            created_at=ref_now,
            updated_at=ref_now,
        )
        self._records_by_gen.setdefault(tenant_id, {})[next_gen] = rec
        return rec

    def enforce_barrier(
        self,
        tenant_id: str,
        delete_gen: int,
        *,
        now: datetime | None = None,
    ) -> DeletionGenerationRecord:
        """Transition generation ``delete_gen`` to ``barrier_enforced``."""
        rec = self._require_record(tenant_id, delete_gen)
        rec.advance_stage(STAGE_BARRIER_ENFORCED, now=now)
        return rec

    def commit_and_enforce(
        self,
        tenant_id: str,
        target_ids: Sequence[Any],
        *,
        action: str = "delete",
        now: datetime | None = None,
    ) -> DeletionGenerationRecord:
        """Record ``primary_committed`` and immediately transition to ``barrier_enforced``."""
        rec = self.record_primary_commit(tenant_id, target_ids, action=action, now=now)
        rec.advance_stage(STAGE_BARRIER_ENFORCED, now=now)
        return rec

    def mark_propagation_verified(
        self,
        tenant_id: str,
        delete_gen: int,
        *,
        verified_stores: Sequence[str] = (),
        now: datetime | None = None,
    ) -> DeletionGenerationRecord:
        """Transition generation ``delete_gen`` to ``propagation_verified``."""
        rec = self._require_record(tenant_id, delete_gen)
        rec.verified_stores = tuple(dict.fromkeys(str(s) for s in verified_stores if s))
        rec.advance_stage(STAGE_PROPAGATION_VERIFIED, now=now)
        return rec

    def _require_record(self, tenant_id: str, delete_gen: int) -> DeletionGenerationRecord:
        rec = self.get_generation_record(tenant_id, delete_gen)
        if rec is None:
            raise KeyError(f"Unknown delete_gen={delete_gen} for tenant_id={tenant_id!r}")
        return rec

    def forgotten_ids_since(
        self,
        tenant_id: str,
        read_start_gen: int,
        *,
        up_to_gen: int | None = None,
    ) -> frozenset[str]:
        """Return union of forgotten memory IDs committed in ``(read_start_gen, up_to_gen]``."""
        cur_gen = self._tenant_gen.get(tenant_id, 0) if up_to_gen is None else int(up_to_gen)
        if cur_gen <= read_start_gen:
            return frozenset()
        by_gen = self._forgotten_ids_by_gen.get(tenant_id)
        if not by_gen:
            return frozenset()
        acc: set[str] = set()
        for gen in range(int(read_start_gen) + 1, cur_gen + 1):
            ids = by_gen.get(gen)
            if ids:
                acc.update(ids)
        return frozenset(acc)

    def matches_forgotten(self, candidate: Any, forgotten_ids: frozenset[str]) -> bool:
        """Return True if candidate's own ID or derived source provenance is in ``forgotten_ids``."""
        if not forgotten_ids:
            return False
        cid, prov_ids = _extract_candidate_id_and_provenance(candidate)
        if cid and cid in forgotten_ids:
            return True
        return bool(prov_ids & forgotten_ids)

    def revalidate_candidates(
        self,
        tenant_id: str,
        *,
        read_start_gen: int,
        active_candidates: Sequence[Any],
        reranked_candidates: Sequence[Any] | None = None,
        quarantined_candidates: Sequence[Any] | None = None,
        include_pending: bool = False,
    ) -> BarrierRevalidationResult:
        """Revalidate in-flight retrieval buffers before serving, conserving total population."""
        serve_gen = self._tenant_gen.get(tenant_id, 0)
        act_list = list(active_candidates)
        rerank_list = (
            list(reranked_candidates) if reranked_candidates is not None else list(act_list)
        )
        quar_list = list(quarantined_candidates) if quarantined_candidates is not None else []

        if serve_gen <= read_start_gen:
            return BarrierRevalidationResult(
                tenant_id=tenant_id,
                read_start_gen=read_start_gen,
                serve_gen=serve_gen,
                revalidated=False,
                scrubbed_ids=(),
                newly_hidden_tombstones=0,
                active_candidates=act_list,
                reranked_candidates=rerank_list,
                quarantined_candidates=quar_list,
            )

        forgotten = self.forgotten_ids_since(tenant_id, read_start_gen, up_to_gen=serve_gen)
        if not forgotten:
            return BarrierRevalidationResult(
                tenant_id=tenant_id,
                read_start_gen=read_start_gen,
                serve_gen=serve_gen,
                revalidated=True,
                scrubbed_ids=(),
                newly_hidden_tombstones=0,
                active_candidates=act_list,
                reranked_candidates=rerank_list,
                quarantined_candidates=quar_list,
            )

        scrubbed_ids: list[str] = []
        seen_scrubbed: set[str] = set()

        kept_active: list[Any] = []
        removed_active_count = 0
        for cand in act_list:
            if self.matches_forgotten(cand, forgotten):
                removed_active_count += 1
                cid, _ = _extract_candidate_id_and_provenance(cand)
                if cid and cid not in seen_scrubbed:
                    seen_scrubbed.add(cid)
                    scrubbed_ids.append(cid)
            else:
                kept_active.append(cand)

        kept_reranked = [
            cand for cand in rerank_list if not self.matches_forgotten(cand, forgotten)
        ]

        kept_quarantined: list[Any] = []
        removed_quar_count = 0
        for q_cand in quar_list:
            if self.matches_forgotten(q_cand, forgotten):
                removed_quar_count += 1
                cid, _ = _extract_candidate_id_and_provenance(q_cand)
                if cid and cid not in seen_scrubbed:
                    seen_scrubbed.add(cid)
                    scrubbed_ids.append(cid)
            else:
                kept_quarantined.append(q_cand)

        newly_hidden = removed_active_count + (0 if include_pending else removed_quar_count)
        return BarrierRevalidationResult(
            tenant_id=tenant_id,
            read_start_gen=read_start_gen,
            serve_gen=serve_gen,
            revalidated=True,
            scrubbed_ids=tuple(scrubbed_ids),
            newly_hidden_tombstones=newly_hidden,
            active_candidates=kept_active,
            reranked_candidates=kept_reranked,
            quarantined_candidates=kept_quarantined,
        )

    # ------------------------------------------------------------------
    # Multi-replica observed_gen tracking & failover promotion gate
    # ------------------------------------------------------------------

    def register_replica(
        self,
        replica_id: str,
        *,
        observed_gen: int = 0,
        can_serve_reads: bool = True,
        lag_budget_seconds: float | None = None,
        now: datetime | None = None,
    ) -> ReplicaWatermark:
        wm = ReplicaWatermark(
            replica_id=replica_id,
            observed_gen=max(0, int(observed_gen)),
            can_serve_reads=can_serve_reads,
            lag_budget_seconds=(
                self.default_lag_budget_seconds
                if lag_budget_seconds is None
                else max(0.1, float(lag_budget_seconds))
            ),
            last_heartbeat_at=now or datetime.now(UTC),
        )
        self._replicas[replica_id] = wm
        return wm

    def update_replica_observed_gen(
        self,
        replica_id: str,
        observed_gen: int,
        *,
        now: datetime | None = None,
    ) -> ReplicaWatermark:
        wm = self._replicas.get(replica_id)
        if wm is None:
            return self.register_replica(replica_id, observed_gen=observed_gen, now=now)
        wm.observed_gen = max(wm.observed_gen, int(observed_gen))
        wm.last_heartbeat_at = now or datetime.now(UTC)
        return wm

    def evaluate_delete_ack(
        self,
        tenant_id: str,
        delete_gen: int,
        *,
        now: datetime | None = None,
    ) -> DeleteAckEvaluation:
        """Issue ``committed`` only when propagation is verified and all serving replicas caught up."""
        rec = self._require_record(tenant_id, delete_gen)
        ref_now = now or datetime.now(UTC)

        lagging: list[str] = []
        min_budget = self.default_lag_budget_seconds
        page_exceeded = False

        serving_replicas = [r for r in self._replicas.values() if r.can_serve_reads]
        for rep in serving_replicas:
            min_budget = min(min_budget, rep.lag_budget_seconds)
            if rep.observed_gen < delete_gen:
                lagging.append(rep.replica_id)
                elapsed = (ref_now - rec.created_at).total_seconds()
                if elapsed > rep.lag_budget_seconds:
                    page_exceeded = True

        caught_up = len(lagging) == 0
        is_committed = caught_up and rec.stage == STAGE_PROPAGATION_VERIFIED
        return DeleteAckEvaluation(
            tenant_id=tenant_id,
            delete_gen=delete_gen,
            stage=rec.stage,
            ack_status=ACK_COMMITTED if is_committed else ACK_PENDING_REPLICATION,
            all_replicas_caught_up=caught_up,
            lagging_replicas=tuple(sorted(lagging)),
            lag_budget_seconds=min_budget,
            page_if_exceeded=page_exceeded or not is_committed,
        )

    def can_promote_replica(
        self,
        replica_id: str,
        *,
        tenant_id: str | None = None,
        required_gen: int | None = None,
    ) -> FailoverPromotionVerdict:
        """Refuse failover promotion until ``replica.observed_gen >= required_gen``."""
        wm = self._replicas.get(replica_id)
        target_gen = (
            int(required_gen)
            if required_gen is not None
            else (
                self.current_generation(tenant_id)
                if tenant_id is not None
                else max(self._tenant_gen.values(), default=0)
            )
        )
        if wm is None:
            return FailoverPromotionVerdict(
                replica_id=replica_id,
                allowed=False,
                observed_gen=0,
                required_gen=target_gen,
                gen_deficit=max(0, target_gen),
                reason="unregistered_replica",
            )
        deficit = max(0, target_gen - wm.observed_gen)
        if deficit > 0:
            return FailoverPromotionVerdict(
                replica_id=replica_id,
                allowed=False,
                observed_gen=wm.observed_gen,
                required_gen=target_gen,
                gen_deficit=deficit,
                reason=f"replica_lags_delete_gen_by_{deficit}",
            )
        return FailoverPromotionVerdict(
            replica_id=replica_id,
            allowed=True,
            observed_gen=wm.observed_gen,
            required_gen=target_gen,
            gen_deficit=0,
            reason="caught_up",
        )
