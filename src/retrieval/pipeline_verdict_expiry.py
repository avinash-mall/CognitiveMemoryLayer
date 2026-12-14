"""Pipeline-version verdict expiry with rotating canary re-baselining probes.

Prevents silent cross-version comparability bugs when embedding models, rerankers,
indices, or ActiveCML calibrators change:
1. Stamps every cached verification, corroboration, and calibration verdict with a
   resolved `PipelineManifestStamp` (`pipeline_version`, `calibrator_fingerprint`, etc.).
2. Preserves historical verdicts append-only per manifest family (never rewriting
   history), while auto-downgrading cross-version recall lookups to
   `stale_verdict_reverify` and queueing re-baselining probes.
3. Emits a `resolved_identity_drift` alarm when the declared route label is unchanged
   but the resolved manifest fingerprint shifted.
4. Requires a linked `CrossVersionRebaselineRecord` (with hashed live-workload canary
   draws) before accepting cross-version comparability claims.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def _sha256_short(payload: Any) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PipelineManifestStamp:
    """Resolved execution pipeline manifest stamped onto verification/calibration verdicts."""

    pipeline_version: str
    embedding_model_version: str = "nomic-embed-v2"
    reranker_version: str = "rrf-ce-v1"
    index_version: str = "pgvector-hnsw-v1"
    calibrator_fingerprint: str = "active-cml-v1"
    declared_route_label: str = "default"

    @property
    def manifest_fingerprint(self) -> str:
        return _sha256_short(
            {
                "pipeline_version": self.pipeline_version.strip(),
                "embedding_model_version": self.embedding_model_version.strip(),
                "reranker_version": self.reranker_version.strip(),
                "index_version": self.index_version.strip(),
                "calibrator_fingerprint": self.calibrator_fingerprint.strip(),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_version": self.pipeline_version,
            "embedding_model_version": self.embedding_model_version,
            "reranker_version": self.reranker_version,
            "index_version": self.index_version,
            "calibrator_fingerprint": self.calibrator_fingerprint,
            "declared_route_label": self.declared_route_label,
            "manifest_fingerprint": self.manifest_fingerprint,
        }


@dataclass(frozen=True)
class VersionedVerdictEntry:
    """Cached verification or ActiveCML calibration verdict bound to a pipeline manifest."""

    verdict_id: str
    memory_id: str
    verdict_kind: str
    verdict_status: str
    score: float
    stamp: PipelineManifestStamp
    expires_on_pipeline_change: bool = True
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "memory_id": self.memory_id,
            "verdict_kind": self.verdict_kind,
            "verdict_status": self.verdict_status,
            "score": self.score,
            "stamp": self.stamp.to_dict(),
            "expires_on_pipeline_change": self.expires_on_pipeline_change,
            "recorded_at": self.recorded_at.isoformat(),
        }


@dataclass(frozen=True)
class RebaselineProbeTask:
    """Queued re-verification / re-baselining probe triggered on pipeline-version drift."""

    probe_id: str
    memory_id: str
    verdict_kind: str
    old_manifest_fingerprint: str
    new_manifest_fingerprint: str
    queued_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class VerdictLookupOutcome:
    """Recall-time resolution of a pipeline-versioned verdict."""

    found: bool
    expired_by_pipeline_upgrade: bool
    effective_status: str
    entry: VersionedVerdictEntry | None = None
    rebaseline_probe_queued: bool = False
    resolved_identity_drift_alarm: bool = False


@dataclass(frozen=True)
class CrossVersionRebaselineRecord:
    """Rotating live-canary re-baselining bridge across two pipeline manifest versions."""

    rebaseline_id: str
    old_manifest_fingerprint: str
    new_manifest_fingerprint: str
    old_pipeline_version: str
    new_pipeline_version: str
    canary_count: int
    canary_batch_hash: str
    rotation_policy: str
    old_mean_score: float
    new_mean_score: float
    mean_score_delta: float
    drawn_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rebaseline_id": self.rebaseline_id,
            "old_manifest_fingerprint": self.old_manifest_fingerprint,
            "new_manifest_fingerprint": self.new_manifest_fingerprint,
            "old_pipeline_version": self.old_pipeline_version,
            "new_pipeline_version": self.new_pipeline_version,
            "canary_count": self.canary_count,
            "canary_batch_hash": self.canary_batch_hash,
            "rotation_policy": self.rotation_policy,
            "old_mean_score": round(self.old_mean_score, 6),
            "new_mean_score": round(self.new_mean_score, 6),
            "mean_score_delta": round(self.mean_score_delta, 6),
            "drawn_at": self.drawn_at.isoformat(),
        }


class PipelineVersionedVerdictStore:
    """Stores pipeline-stamped verdicts, expires stale versions on upgrade, and manages rebaselining."""

    def __init__(
        self,
        active_stamp: PipelineManifestStamp,
        *,
        max_probe_queue: int = 4096,
    ) -> None:
        self._active_stamp = active_stamp
        # Family-forked history: (memory_id, verdict_kind, manifest_fingerprint) -> VersionedVerdictEntry
        self._by_family: dict[tuple[str, str, str], VersionedVerdictEntry] = {}
        # Latest recorded verdict per (memory_id, verdict_kind)
        self._latest_by_key: dict[tuple[str, str], VersionedVerdictEntry] = {}
        self._probe_queue: deque[RebaselineProbeTask] = deque(maxlen=max(32, int(max_probe_queue)))
        self._queued_probe_keys: set[tuple[str, str, str, str]] = set()
        self._identity_drift_alarms: list[dict[str, Any]] = []
        self._rebaselines: dict[str, CrossVersionRebaselineRecord] = {}
        self._rebaseline_pairs: dict[tuple[str, str], str] = {}

    @property
    def active_stamp(self) -> PipelineManifestStamp:
        return self._active_stamp

    @property
    def identity_drift_alarms(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._identity_drift_alarms)

    @property
    def pending_probes(self) -> list[RebaselineProbeTask]:
        return list(self._probe_queue)

    def upgrade_pipeline(
        self,
        new_stamp: PipelineManifestStamp,
        *,
        now: datetime | None = None,
    ) -> int:
        """Advance active pipeline stamp, preserve family history, and queue probes for expiring verdicts."""
        eval_now = now or datetime.now(UTC)
        old_stamp = self._active_stamp
        if (
            old_stamp.declared_route_label == new_stamp.declared_route_label
            and old_stamp.manifest_fingerprint != new_stamp.manifest_fingerprint
        ):
            self._identity_drift_alarms.append(
                {
                    "declared_route_label": new_stamp.declared_route_label,
                    "old_manifest_fingerprint": old_stamp.manifest_fingerprint,
                    "new_manifest_fingerprint": new_stamp.manifest_fingerprint,
                    "old_pipeline_version": old_stamp.pipeline_version,
                    "new_pipeline_version": new_stamp.pipeline_version,
                    "detected_at": eval_now.isoformat(),
                }
            )

        self._active_stamp = new_stamp
        queued = 0
        new_fp = new_stamp.manifest_fingerprint
        for entry in self._latest_by_key.values():
            old_fp = entry.stamp.manifest_fingerprint
            if entry.expires_on_pipeline_change and old_fp != new_fp:
                if self._enqueue_probe(
                    memory_id=entry.memory_id,
                    verdict_kind=entry.verdict_kind,
                    old_fp=old_fp,
                    new_fp=new_fp,
                    eval_now=eval_now,
                ):
                    queued += 1
        return queued

    def _enqueue_probe(
        self,
        *,
        memory_id: str,
        verdict_kind: str,
        old_fp: str,
        new_fp: str,
        eval_now: datetime,
    ) -> bool:
        dedup_key = (memory_id, verdict_kind, old_fp, new_fp)
        if dedup_key in self._queued_probe_keys:
            return False
        self._queued_probe_keys.add(dedup_key)
        self._probe_queue.append(
            RebaselineProbeTask(
                probe_id=f"rbp-{uuid4().hex[:10]}",
                memory_id=memory_id,
                verdict_kind=verdict_kind,
                old_manifest_fingerprint=old_fp,
                new_manifest_fingerprint=new_fp,
                queued_at=eval_now,
            )
        )
        return True

    def record_verdict(
        self,
        memory_id: str,
        *,
        verdict_kind: str = "verification",
        verdict_status: str = "verified",
        score: float = 1.0,
        stamp: PipelineManifestStamp | None = None,
        expires_on_pipeline_change: bool = True,
        now: datetime | None = None,
    ) -> VersionedVerdictEntry:
        """Record a pipeline-versioned verdict without overwriting verdicts from other manifests."""
        eff_stamp = stamp or self._active_stamp
        eval_now = now or datetime.now(UTC)
        entry = VersionedVerdictEntry(
            verdict_id=f"pvv-{uuid4().hex[:12]}",
            memory_id=str(memory_id),
            verdict_kind=verdict_kind,
            verdict_status=verdict_status,
            score=float(score),
            stamp=eff_stamp,
            expires_on_pipeline_change=bool(expires_on_pipeline_change),
            recorded_at=eval_now,
        )
        self._by_family[(entry.memory_id, verdict_kind, eff_stamp.manifest_fingerprint)] = entry
        self._latest_by_key[(entry.memory_id, verdict_kind)] = entry
        return entry

    def get_historical_verdict(
        self,
        memory_id: str,
        verdict_kind: str,
        stamp: PipelineManifestStamp,
    ) -> VersionedVerdictEntry | None:
        """Retrieve the unmodified verdict recorded under a specific historical pipeline family."""
        return self._by_family.get((str(memory_id), verdict_kind, stamp.manifest_fingerprint))

    def lookup_verdict(
        self,
        memory_id: str,
        *,
        verdict_kind: str = "verification",
        current_stamp: PipelineManifestStamp | None = None,
        now: datetime | None = None,
    ) -> VerdictLookupOutcome:
        """Look up a verdict under `current_stamp`, expiring stale versions and queueing probes."""
        eff_stamp = current_stamp or self._active_stamp
        eval_now = now or datetime.now(UTC)
        mem_key = str(memory_id)
        cur_fp = eff_stamp.manifest_fingerprint

        exact = self._by_family.get((mem_key, verdict_kind, cur_fp))
        if exact is not None:
            return VerdictLookupOutcome(
                found=True,
                expired_by_pipeline_upgrade=False,
                effective_status=exact.verdict_status,
                entry=exact,
                rebaseline_probe_queued=False,
                resolved_identity_drift_alarm=False,
            )

        latest = self._latest_by_key.get((mem_key, verdict_kind))
        if latest is None:
            return VerdictLookupOutcome(
                found=False,
                expired_by_pipeline_upgrade=False,
                effective_status="missing",
            )

        drift_alarm = (
            latest.stamp.declared_route_label == eff_stamp.declared_route_label
            and latest.stamp.manifest_fingerprint != cur_fp
        )
        if drift_alarm:
            self._identity_drift_alarms.append(
                {
                    "memory_id": mem_key,
                    "declared_route_label": eff_stamp.declared_route_label,
                    "old_manifest_fingerprint": latest.stamp.manifest_fingerprint,
                    "new_manifest_fingerprint": cur_fp,
                    "detected_at": eval_now.isoformat(),
                }
            )

        if not latest.expires_on_pipeline_change:
            return VerdictLookupOutcome(
                found=True,
                expired_by_pipeline_upgrade=False,
                effective_status=latest.verdict_status,
                entry=latest,
                rebaseline_probe_queued=False,
                resolved_identity_drift_alarm=drift_alarm,
            )

        queued = self._enqueue_probe(
            memory_id=mem_key,
            verdict_kind=verdict_kind,
            old_fp=latest.stamp.manifest_fingerprint,
            new_fp=cur_fp,
            eval_now=eval_now,
        )
        return VerdictLookupOutcome(
            found=True,
            expired_by_pipeline_upgrade=True,
            effective_status="stale_verdict_reverify",
            entry=latest,
            rebaseline_probe_queued=queued,
            resolved_identity_drift_alarm=drift_alarm,
        )

    def drain_rebaseline_probes(self, max_items: int | None = None) -> list[RebaselineProbeTask]:
        """Pop up to `max_items` queued re-baselining probes for background execution."""
        limit = len(self._probe_queue) if max_items is None else max(0, int(max_items))
        drained: list[RebaselineProbeTask] = []
        while self._probe_queue and len(drained) < limit:
            drained.append(self._probe_queue.popleft())
        return drained

    def run_rebaseline_canaries(
        self,
        old_stamp: PipelineManifestStamp,
        new_stamp: PipelineManifestStamp,
        live_queries: Sequence[str],
        evaluator_fn: Callable[[PipelineManifestStamp, str], float],
        *,
        sample_size: int | None = None,
        rotation_offset: int = 0,
        rotation_policy: str = "rotating_live_workload_window",
        drawn_at: datetime | None = None,
    ) -> CrossVersionRebaselineRecord:
        """Draw rotating live-query canaries, evaluate old vs new pipeline, and record delta."""
        if not live_queries:
            raise ValueError("live_queries must contain at least one canary query")
        eval_now = drawn_at or datetime.now(UTC)
        total = len(live_queries)
        n = min(total, max(1, int(sample_size))) if sample_size is not None else total
        offset = int(rotation_offset) % total
        sampled = [live_queries[(offset + idx) % total] for idx in range(n)]

        canary_batch_hash = _sha256_short(
            {
                "queries": sampled,
                "drawn_at": eval_now.isoformat(),
                "rotation_policy": rotation_policy,
            }
        )
        old_scores = [float(evaluator_fn(old_stamp, q)) for q in sampled]
        new_scores = [float(evaluator_fn(new_stamp, q)) for q in sampled]
        old_mean = sum(old_scores) / len(old_scores)
        new_mean = sum(new_scores) / len(new_scores)

        rec = CrossVersionRebaselineRecord(
            rebaseline_id=f"rbl-{uuid4().hex[:12]}",
            old_manifest_fingerprint=old_stamp.manifest_fingerprint,
            new_manifest_fingerprint=new_stamp.manifest_fingerprint,
            old_pipeline_version=old_stamp.pipeline_version,
            new_pipeline_version=new_stamp.pipeline_version,
            canary_count=len(sampled),
            canary_batch_hash=canary_batch_hash,
            rotation_policy=rotation_policy,
            old_mean_score=old_mean,
            new_mean_score=new_mean,
            mean_score_delta=new_mean - old_mean,
            drawn_at=eval_now,
        )
        self._rebaselines[rec.rebaseline_id] = rec
        self._rebaseline_pairs[(old_stamp.manifest_fingerprint, new_stamp.manifest_fingerprint)] = (
            rec.rebaseline_id
        )
        return rec

    def validate_comparability_claim(
        self,
        old_stamp: PipelineManifestStamp,
        new_stamp: PipelineManifestStamp,
        *,
        cited_rebaseline_id: str | None = None,
    ) -> tuple[bool, str]:
        """Verify that cross-version metric comparisons cite a valid rotating-canary rebaseline."""
        old_fp = old_stamp.manifest_fingerprint
        new_fp = new_stamp.manifest_fingerprint
        if old_fp == new_fp:
            return True, "same_pipeline_manifest"

        if cited_rebaseline_id is not None:
            rec = self._rebaselines.get(cited_rebaseline_id)
            if (
                rec is not None
                and rec.old_manifest_fingerprint == old_fp
                and rec.new_manifest_fingerprint == new_fp
            ):
                return True, f"rebaselined:{rec.rebaseline_id}"
            return False, "invalid_or_mismatched_rebaseline_citation"

        linked_id = self._rebaseline_pairs.get((old_fp, new_fp))
        if linked_id is not None:
            return True, f"rebaselined:{linked_id}"
        return False, "missing_rebaseline_across_pipeline_boundary"
