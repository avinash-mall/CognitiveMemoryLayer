"""Migration of consolidated gists to semantic store."""

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog

from ..core.enums import MemoryStatus
from ..memory.neocortical.store import NeocorticalStore
from ..storage.base import MemoryStoreBase
from .schema_aligner import AlignmentResult

_logger = structlog.get_logger(__name__)


def _stable_fact_key(prefix: str, text: str) -> str:
    """Generate a stable, deterministic key for a semantic fact.

    Uses SHA256 (not Python ``hash()``) so the key is identical across
    different Python processes, workers, deployments, and restarts.

    Format: ``{prefix}:{sha256_hex[:16]}``
    Collision probability: ~1 in 2^64 (negligible).
    """
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{h}"


@dataclass
class MigrationResult:
    """Result of migrating consolidated knowledge."""

    gists_processed: int
    facts_created: int
    facts_updated: int
    episodes_marked: int
    errors: list[str]
    fenced_voided: int = 0
    cycle_state: str = "committed"
    stale_receipts: list[dict[str, Any]] = field(default_factory=list)


class ConsolidationMigrator:
    """Migrates consolidated gists to semantic store. Marks source episodes as consolidated."""

    def __init__(
        self,
        neocortical: NeocorticalStore,
        episodic_store: MemoryStoreBase,
        generation_fence: Any | None = None,
    ):
        self.semantic = neocortical
        self.episodic = episodic_store
        self.generation_fence = generation_fence

    async def migrate(
        self,
        tenant_id: str,
        alignments: list[AlignmentResult],
        mark_episodes_consolidated: bool = True,
        compress_episodes: bool = False,
        *,
        run_generation: int | None = None,
        run_id: str = "",
    ) -> MigrationResult:
        """Migrate aligned gists to semantic store with optional commit-point generation CAS."""
        result = MigrationResult(
            gists_processed=0,
            facts_created=0,
            facts_updated=0,
            episodes_marked=0,
            errors=[],
        )

        for alignment in alignments:
            try:
                if self.generation_fence is not None and run_generation is not None:
                    cas_ok, receipt = self.generation_fence.validate_commit(
                        tenant_id,
                        run_generation,
                        run_id=run_id,
                        operation="migrate_gist",
                    )
                    if not cas_ok:
                        result.fenced_voided += 1
                        if receipt is not None:
                            result.stale_receipts.append(receipt.to_dict())
                        continue

                gist = alignment.gist

                if alignment.can_integrate_rapidly and alignment.integration_key:
                    fact_key = await self._update_existing_fact(tenant_id, alignment)
                    result.facts_updated += 1
                else:
                    fact_key = await self._create_new_fact(tenant_id, alignment)
                    result.facts_created += 1

                result.gists_processed += 1

                if mark_episodes_consolidated:
                    marked = await self._mark_episodes_consolidated(
                        gist.supporting_episode_ids,
                        compress_episodes,
                        fact_key=fact_key,
                    )
                    result.episodes_marked += marked

            except Exception as e:
                gist_preview = "unknown"
                try:
                    if alignment and getattr(alignment, "gist", None):
                        gist_preview = (getattr(alignment.gist, "text", None) or "unknown")[:50]
                except Exception:
                    _logger.debug("gist_preview_extraction_failed")
                result.errors.append(f"Failed to migrate gist '{gist_preview}': {e}")

        committed = result.facts_created + result.facts_updated
        if self.generation_fence is not None and run_generation is not None:
            liveness = self.generation_fence.record_cycle_outcome(
                tenant_id,
                run_id=run_id or "migrate",
                run_generation=run_generation,
                committed_writes=committed,
                voided_writes=result.fenced_voided,
            )
            result.cycle_state = liveness.cycle_state
        else:
            result.cycle_state = "committed" if committed > 0 else "quiet"

        return result

    async def _store_fact_with_fidelity(
        self,
        tenant_id: str,
        key: str,
        alignment: AlignmentResult,
    ) -> str:
        """Persist a semantic fact and attach advisory tag only when fidelity flags loss."""
        gist = alignment.gist
        kwargs: dict[str, Any] = {
            "tenant_id": tenant_id,
            "key": key,
            "value": gist.value if gist.value is not None else gist.text,
            "confidence": gist.confidence,
            "evidence_ids": gist.supporting_episode_ids,
        }
        fmeta = getattr(gist, "fidelity_meta", None) or {}
        tags: list[str] = []
        if fmeta.get("advisory_only"):
            tags.append("epistemic:advisory_only")
        if fmeta.get("provenance_kind") == "reconstructed":
            tags.append("epistemic:reconstructed")
        if tags:
            kwargs["context_tags"] = tags
        await self.semantic.store_fact(**kwargs)
        return key

    async def _update_existing_fact(
        self,
        tenant_id: str,
        alignment: AlignmentResult,
    ) -> str:
        """Update an existing semantic fact and return its key."""
        gist = alignment.gist
        key = alignment.integration_key or gist.key or "user:custom:unknown"
        return await self._store_fact_with_fidelity(tenant_id, key, alignment)

    async def _create_new_fact(
        self,
        tenant_id: str,
        alignment: AlignmentResult,
    ) -> str:
        """Create a new semantic fact and return its key."""
        gist = alignment.gist
        schema = alignment.suggested_schema or {}
        key = schema.get("key") or gist.key or _stable_fact_key("user:custom", gist.text)
        return await self._store_fact_with_fidelity(tenant_id, key, alignment)

    async def _mark_episodes_consolidated(
        self,
        episode_ids: list[str],
        compress: bool = False,
        fact_key: str | None = None,
    ) -> int:
        marked = 0
        now_iso = datetime.now(UTC).isoformat()
        for ep_id in episode_ids:
            try:
                ep_uuid = UUID(ep_id)
                episode = await self.episodic.get_by_id(ep_uuid)
                if not episode:
                    continue
                # BUG-03: merge with existing metadata instead of replacing
                merged_metadata = {
                    **(episode.metadata or {}),
                    "consolidated": True,
                    "consolidated_at": now_iso,
                }
                if fact_key:
                    merged_metadata["consolidated_into_fact_key"] = fact_key
                patch: dict = {"metadata": merged_metadata}
                if compress:
                    patch["status"] = MemoryStatus.COMPRESSED.value
                await self.episodic.update(ep_uuid, patch, increment_version=False)
                marked += 1
            except Exception as e:
                _logger.warning(
                    "mark_episode_consolidated_failed",
                    extra={"episode_id": ep_id, "error": str(e)},
                )
                continue
        return marked
