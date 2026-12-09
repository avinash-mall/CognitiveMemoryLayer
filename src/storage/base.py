"""Abstract storage interfaces for memory and graph backends."""

from abc import ABC, abstractmethod
from typing import Any
from uuid import UUID

from ..core.schemas import MemoryRecord, MemoryRecordCreate


class MemoryStoreBase(ABC):
    """Abstract base for memory storage backends."""

    @abstractmethod
    async def upsert(self, record: MemoryRecordCreate) -> MemoryRecord:
        """Insert or update a memory record."""
        ...

    @abstractmethod
    async def get_by_id(self, record_id: UUID) -> MemoryRecord | None:
        """Get a single record by ID."""
        ...

    async def get_by_ids_batch(self, record_ids: list[UUID]) -> list[MemoryRecord]:
        """Get multiple records by IDs in a single query. Default: sequential get_by_id; override for batch."""
        out: list[MemoryRecord] = []
        for rid in record_ids:
            rec = await self.get_by_id(rid)
            if rec is not None:
                out.append(rec)
        return out

    @abstractmethod
    async def get_by_key(
        self,
        tenant_id: str,
        key: str,
        context_filter: list[str] | None = None,
    ) -> MemoryRecord | None:
        """Get a record by its unique key (for facts/preferences). Holistic: tenant-only."""
        ...

    @abstractmethod
    async def delete(self, record_id: UUID, hard: bool = False) -> bool:
        """Delete (soft or hard) a record."""
        ...

    @abstractmethod
    async def update(
        self,
        record_id: UUID,
        patch: dict[str, Any],
        increment_version: bool = True,
    ) -> MemoryRecord | None:
        """Partial update with optimistic locking."""
        ...

    @abstractmethod
    async def vector_search(
        self,
        tenant_id: str,
        embedding: list[float],
        top_k: int = 10,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        min_similarity: float = -1.0,
    ) -> list[MemoryRecord]:
        """Search by vector similarity. Holistic: tenant-only, optional context_tags filter."""
        ...

    async def sparse_lexical_search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 15,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[MemoryRecord, float]]:
        """Dentate Gyrus sparse pattern-separated lexical search (BM25 / tsvector / FTS5).

        Default fallback computes in-memory IDF-weighted token overlap over ``scan()``
        so custom/mock stores inherit sparse recall without extra boilerplate.
        """
        import math
        import re

        tokens = [
            t
            for t in re.findall(r"[a-zA-Z0-9]{2,}", (query or "").lower())
            if t
            not in {
                "the",
                "and",
                "for",
                "that",
                "this",
                "with",
                "what",
                "when",
                "where",
                "who",
                "which",
                "how",
                "did",
                "does",
                "was",
                "were",
                "are",
                "have",
                "has",
                "had",
                "from",
                "about",
                "into",
                "would",
                "could",
                "should",
            }
        ]
        if not tokens:
            return []
        scan_filters = dict(filters or {})
        scan_filters.setdefault("status", "active")
        candidates = await self.scan(tenant_id, filters=scan_filters, limit=500)
        if not candidates:
            return []
        n_docs = len(candidates)
        doc_tokens = [
            set(re.findall(r"[a-zA-Z0-9]{2,}", (r.text or "").lower())) for r in candidates
        ]
        df = {tok: sum(1 for dt in doc_tokens if tok in dt) for tok in set(tokens)}
        scored: list[tuple[float, MemoryRecord]] = []
        max_possible = (
            sum(math.log(1.0 + (n_docs + 1.0) / (df[tok] + 1.0)) for tok in set(tokens)) or 1.0
        )
        for rec, dt in zip(candidates, doc_tokens, strict=False):
            if context_filter and not (set(rec.context_tags or []) & set(context_filter)):
                continue
            hit_weight = sum(
                math.log(1.0 + (n_docs + 1.0) / (df[tok] + 1.0)) for tok in set(tokens) if tok in dt
            )
            if hit_weight > 0:
                norm_score = min(0.95, 0.45 + 0.50 * (hit_weight / max_possible))
                scored.append((norm_score, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(rec, sc) for sc, rec in scored[:top_k]]

    @abstractmethod
    async def scan(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
        order_by: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        """Scan records with filters. Holistic: tenant-only."""
        ...

    @abstractmethod
    async def count(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Count records matching filters. Holistic: tenant-only."""
        ...

    @abstractmethod
    async def delete_by_filter(
        self,
        tenant_id: str,
        filters: dict[str, Any],
    ) -> int:
        """Delete records matching filters. Holistic: tenant-only. Returns count of deleted records."""
        ...

    async def unconsolidated_counts_by_tenant(
        self,
        min_count: int,
        types: list[str] | None = None,
    ) -> list[tuple[str, int]]:
        """Tenants holding at least ``min_count`` un-consolidated active records.

        Cross-tenant on purpose: the consolidation sweep has no tenant to scope to
        until this answers. Not abstract — a store that cannot answer it just yields
        no sweep candidates rather than breaking the worker.
        """
        return []

    async def scan_texts_for_gate(
        self,
        tenant_id: str,
        limit: int = 50,
    ) -> list[str]:
        """Return recent active memory texts for the write-gate novelty check.

        Default falls back to full scan; PostgresMemoryStore overrides with a
        text-only query to avoid fetching 150KB of unused embedding vectors.
        """
        records = await self.scan(
            tenant_id,
            filters={"status": "active"},
            order_by="-timestamp",
            limit=limit + 20,
        )
        out: list[str] = []
        for r in records:
            rk = str(getattr(r, "key", None) or "")
            if rk.startswith(("prospective:", "proustian:", "chapter:")):
                continue
            out.append(r.text)
            if len(out) >= limit:
                break
        return out

    async def count_references_to(self, record_id: UUID) -> int:
        """
        Count how many other records reference this one (e.g. supersedes_id, evidence_refs).
        Default returns 0; override in stores that track references.
        """
        return 0

    async def propagate_tombstones(
        self,
        tenant_id: str,
        forgotten_ids: list[str],
        action: str = "delete",
    ) -> int:
        """Propagate deletion/invalidation tombstones to derived records. Default no-op."""
        return 0


class GraphStoreBase(ABC):
    """Abstract base for knowledge graph storage."""

    @abstractmethod
    async def merge_node(
        self,
        tenant_id: str,
        scope_id: str,
        entity: str,
        entity_type: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str:
        """Create or update a node, return node ID."""
        ...

    async def merge_nodes_batch(
        self,
        tenant_id: str,
        scope_id: str,
        nodes: list[dict[str, Any]],
    ) -> int:
        """Batch-merge multiple entity nodes. Default falls back to per-node calls."""
        count = 0
        for node in nodes:
            await self.merge_node(
                tenant_id=tenant_id,
                scope_id=scope_id,
                entity=node["entity"],
                entity_type=node["entity_type"],
                properties=node.get("properties"),
            )
            count += 1
        return count

    @abstractmethod
    async def merge_edge(
        self,
        tenant_id: str,
        scope_id: str,
        subject: str,
        predicate: str,
        object: str,
        properties: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> str:
        """Create or update an edge."""
        ...

    @abstractmethod
    async def personalized_pagerank(
        self,
        tenant_id: str,
        scope_id: str,
        seed_entities: list[str],
        top_k: int = 20,
        damping: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Run PPR from seed entities."""
        ...
