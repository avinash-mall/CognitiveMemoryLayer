"""Resolved execution manifests with verdict-input retention and context-fingerprint forking.

Splits stable memory/verdict identity (`stable_id`) from resolved runtime execution
context (`model_id`, `extractor_version`, `backend_kind`, `dispatch_path`,
`config_fingerprint`, `verdict_inputs_hash`). On context divergence across model,
extractor, backend, or precision-fallback drift, cached verdicts are invalidated
for recomputation and forked append-only rather than silently served or overwritten.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def _canonical_sha256(payload: Any) -> str:
    """Deterministic SHA-256 hex prefix (16 chars) over arbitrary JSON-like data."""
    if payload is None:
        return "none"
    try:
        rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    except TypeError:
        rendered = str(payload)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ExecutionManifest:
    """Resolved runtime execution manifest attached to calibrated verdicts and memories."""

    manifest_id: str
    model_id: str
    extractor_version: str
    backend_kind: str = "openai_cloud"
    dispatch_path: str = "default"
    tool_schemas_hash: str = "none"
    config_fingerprint: str = ""
    verdict_inputs_hash: str = "none"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def build(
        cls,
        *,
        model_id: str,
        extractor_version: str = "v3.4",
        backend_kind: str = "openai_cloud",
        dispatch_path: str = "default",
        tool_schemas: Any = None,
        verdict_inputs: Any = None,
        extra_config: Mapping[str, Any] | None = None,
        created_at: datetime | None = None,
    ) -> ExecutionManifest:
        """Build a resolved `ExecutionManifest` with deterministic `config_fingerprint`."""
        norm_model = (model_id or "unknown").strip()
        norm_ext = (extractor_version or "v3.4").strip()
        norm_backend = (backend_kind or "openai_cloud").strip()
        norm_dispatch = (dispatch_path or "default").strip()
        tools_hash = (
            tool_schemas
            if isinstance(tool_schemas, str) and len(tool_schemas) == 16
            else _canonical_sha256(tool_schemas)
        )
        fp_payload: dict[str, Any] = {
            "model_id": norm_model,
            "extractor_version": norm_ext,
            "backend_kind": norm_backend,
            "dispatch_path": norm_dispatch,
            "tool_schemas_hash": tools_hash,
        }
        if extra_config:
            fp_payload["extra"] = dict(extra_config)
        cfg_fp = _canonical_sha256(fp_payload)
        v_hash = _canonical_sha256(verdict_inputs)
        return cls(
            manifest_id=f"man-{uuid4().hex[:12]}",
            model_id=norm_model,
            extractor_version=norm_ext,
            backend_kind=norm_backend,
            dispatch_path=norm_dispatch,
            tool_schemas_hash=tools_hash,
            config_fingerprint=cfg_fp,
            verdict_inputs_hash=v_hash,
            created_at=created_at or datetime.now(UTC),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "model_id": self.model_id,
            "extractor_version": self.extractor_version,
            "backend_kind": self.backend_kind,
            "dispatch_path": self.dispatch_path,
            "tool_schemas_hash": self.tool_schemas_hash,
            "config_fingerprint": self.config_fingerprint,
            "verdict_inputs_hash": self.verdict_inputs_hash,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ExecutionManifest | None:
        if not isinstance(data, Mapping) or not data.get("model_id"):
            return None
        raw_ts = data.get("created_at")
        ts = datetime.now(UTC)
        if isinstance(raw_ts, str) and raw_ts:
            try:
                parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                ts = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                pass
        model_id = str(data.get("model_id") or "unknown")
        extractor_version = str(data.get("extractor_version") or "v3.4")
        backend_kind = str(data.get("backend_kind") or "openai_cloud")
        dispatch_path = str(data.get("dispatch_path") or "default")
        tool_schemas_hash = str(data.get("tool_schemas_hash") or "none")
        cfg_fp = str(data.get("config_fingerprint") or "")
        if not cfg_fp:
            cfg_fp = _canonical_sha256(
                {
                    "model_id": model_id,
                    "extractor_version": extractor_version,
                    "backend_kind": backend_kind,
                    "dispatch_path": dispatch_path,
                    "tool_schemas_hash": tool_schemas_hash,
                }
            )
        return cls(
            manifest_id=str(data.get("manifest_id") or f"man-{uuid4().hex[:12]}"),
            model_id=model_id,
            extractor_version=extractor_version,
            backend_kind=backend_kind,
            dispatch_path=dispatch_path,
            tool_schemas_hash=tool_schemas_hash,
            config_fingerprint=cfg_fp,
            verdict_inputs_hash=str(data.get("verdict_inputs_hash") or "none"),
            created_at=ts,
        )


@dataclass(frozen=True)
class ManifestDivergenceReport:
    """Comparison between a stored execution manifest and active runtime context."""

    diverged: bool
    divergent_dimensions: tuple[str, ...]
    stored_fingerprint: str
    active_fingerprint: str
    confidence_multiplier: float
    requires_revalidation: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "diverged": self.diverged,
            "divergent_dimensions": list(self.divergent_dimensions),
            "stored_fingerprint": self.stored_fingerprint,
            "active_fingerprint": self.active_fingerprint,
            "confidence_multiplier": self.confidence_multiplier,
            "requires_revalidation": self.requires_revalidation,
        }


def evaluate_manifest_divergence(
    stored: ExecutionManifest,
    active: ExecutionManifest,
) -> ManifestDivergenceReport:
    """Detect validity-affecting runtime drift across model, extractor, backend, or precision path."""
    diffs: list[str] = []
    if stored.model_id != active.model_id:
        diffs.append("model_id")
    if stored.extractor_version != active.extractor_version:
        diffs.append("extractor_version")
    if stored.backend_kind != active.backend_kind:
        diffs.append("backend_kind")
    if stored.dispatch_path != active.dispatch_path:
        diffs.append("dispatch_path")
    if stored.tool_schemas_hash != active.tool_schemas_hash:
        diffs.append("tool_schemas_hash")
    if not diffs and stored.config_fingerprint != active.config_fingerprint:
        diffs.append("extra_config")

    diverged = len(diffs) > 0
    multiplier = round(max(0.40, 1.0 - 0.18 * len(diffs)), 4) if diverged else 1.0
    return ManifestDivergenceReport(
        diverged=diverged,
        divergent_dimensions=tuple(diffs),
        stored_fingerprint=stored.config_fingerprint,
        active_fingerprint=active.config_fingerprint,
        confidence_multiplier=multiplier,
        requires_revalidation=diverged,
    )


@dataclass(frozen=True)
class ForkedVerdictRecord:
    """Append-only verdict branch pinned to a stable identity and resolved manifest fingerprint."""

    stable_id: str
    branch_id: str
    verdict: Any
    confidence: float
    manifest: ExecutionManifest
    verdict_inputs: Any = None
    forked_from_fingerprint: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_id": self.stable_id,
            "branch_id": self.branch_id,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "config_fingerprint": self.manifest.config_fingerprint,
            "forked_from_fingerprint": self.forked_from_fingerprint,
            "manifest": self.manifest.to_dict(),
            "created_at": self.created_at.isoformat(),
        }


class ManifestForkedVerdictCache:
    """Append-only verdict registry that invalidates on drift and forks rather than overwriting."""

    def __init__(self) -> None:
        # stable_id -> Ordered mapping of config_fingerprint -> ForkedVerdictRecord
        self._branches: dict[str, dict[str, ForkedVerdictRecord]] = {}

    def put_verdict(
        self,
        stable_id: str,
        verdict: Any,
        *,
        manifest: ExecutionManifest,
        confidence: float = 0.9,
        verdict_inputs: Any = None,
        forked_from_fingerprint: str | None = None,
    ) -> ForkedVerdictRecord:
        """Store or fork a verdict under `(stable_id, manifest.config_fingerprint)` without overwriting prior branches."""
        bucket = self._branches.setdefault(stable_id, {})
        parent_fp = forked_from_fingerprint
        if parent_fp is None and bucket and manifest.config_fingerprint not in bucket:
            # Automatically link fork lineage to most recent prior fingerprint
            parent_fp = list(bucket.keys())[-1]

        record = ForkedVerdictRecord(
            stable_id=stable_id,
            branch_id=f"{stable_id}@{manifest.config_fingerprint[:8]}",
            verdict=verdict,
            confidence=confidence,
            manifest=manifest,
            verdict_inputs=verdict_inputs,
            forked_from_fingerprint=parent_fp,
        )
        bucket[manifest.config_fingerprint] = record
        return record

    def resolve_for_context(
        self,
        stable_id: str,
        active_manifest: ExecutionManifest,
    ) -> dict[str, Any]:
        """Resolve a cached verdict against `active_manifest`, invalidating across context drift."""
        bucket = self._branches.get(stable_id)
        if not bucket:
            return {
                "status": "miss",
                "stable_id": stable_id,
                "invalidated": False,
                "requires_revalidation": True,
                "verdict": None,
                "fork_lineage": [],
            }

        lineage = [
            {
                "branch_id": rec.branch_id,
                "config_fingerprint": fp,
                "forked_from_fingerprint": rec.forked_from_fingerprint,
                "model_id": rec.manifest.model_id,
                "extractor_version": rec.manifest.extractor_version,
                "dispatch_path": rec.manifest.dispatch_path,
            }
            for fp, rec in bucket.items()
        ]

        exact = bucket.get(active_manifest.config_fingerprint)
        if exact is not None:
            return {
                "status": "exact_match",
                "stable_id": stable_id,
                "branch_id": exact.branch_id,
                "invalidated": False,
                "requires_revalidation": False,
                "verdict": exact.verdict,
                "confidence": exact.confidence,
                "manifest": exact.manifest.to_dict(),
                "fork_lineage": lineage,
            }

        latest_prior = list(bucket.values())[-1]
        div = evaluate_manifest_divergence(latest_prior.manifest, active_manifest)
        adjusted_conf = round(latest_prior.confidence * div.confidence_multiplier, 4)
        return {
            "status": "context_diverged_recompute_required",
            "stable_id": stable_id,
            "invalidated": True,
            "requires_revalidation": True,
            "verdict": None,
            "stale_candidate_verdict": latest_prior.verdict,
            "prior_branch_id": latest_prior.branch_id,
            "adjusted_confidence": adjusted_conf,
            "divergence": div.to_dict(),
            "fork_lineage": lineage,
        }

    def get_branches(self, stable_id: str) -> list[ForkedVerdictRecord]:
        """Return all retained context branches for `stable_id` in creation order."""
        return list(self._branches.get(stable_id, {}).values())


__all__ = [
    "ExecutionManifest",
    "ForkedVerdictRecord",
    "ManifestDivergenceReport",
    "ManifestForkedVerdictCache",
    "evaluate_manifest_divergence",
]
