"""System-1 Query-Side Associative Residual Adapter.

Bridges cue-trigger semantic disconnects (e.g., LoCoMo-Plus implicit causal, state,
goal, and value triggers) at read time with zero LLM calls and zero memory re-indexing:

1. **Low-Rank Query Residual Projection**: ``q_assoc = normalize(q + (q @ A) @ B)``
   trained via reduced-rank ridge regression + SVD over ``(trigger_embedding, cue_embedding)``
   pairs while keeping stored memory embeddings strictly frozen.
2. **Cortical Associative Transport Bank**: per-``(tenant_id, namespace)`` bridge vectors
   ``(c_i -> e_i)`` built from consolidated Proustian / prospective cue pointers and their
   parent verbatim episodes, transporting ``q`` across distant cue-trigger manifolds.
3. **Associative Residual Scoring**: ``s(q, m) = cos(q, m) + alpha * max(0, cos(q_assoc, m) - cos(q, m))``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return mat / norms


class AssociativeResidualAdapter:
    """Fast CPU query-side associative residual projection and cortical bridge scorer."""

    _BRIDGE_TTL_SECONDS = 30.0

    def __init__(
        self,
        *,
        alpha: float = 0.45,
        bridge_beta: float = 0.65,
        low_rank_scale: float = 0.55,
        temperature: float = 0.08,
        min_cue_similarity: float = 0.30,
    ) -> None:
        self.alpha = alpha
        self.bridge_beta = bridge_beta
        self.low_rank_scale = low_rank_scale
        self.temperature = max(1e-3, temperature)
        self.min_cue_similarity = min_cue_similarity
        self.proj_a: np.ndarray | None = None  # (D, rank)
        self.proj_b: np.ndarray | None = None  # (rank, D)
        # (tenant_id, namespace_or_empty) -> (timestamp, cue_matrix (N,D), parent_matrix (N,D), parent_ids)
        self._bridge_cache: dict[
            tuple[str, str],
            tuple[float, np.ndarray | None, np.ndarray | None, list[str]],
        ] = {}

    @property
    def has_trained_projection(self) -> bool:
        return self.proj_a is not None and self.proj_b is not None

    def fit_pairs(
        self,
        trigger_embeddings: list[list[float]] | np.ndarray,
        target_embeddings: list[list[float]] | np.ndarray,
        *,
        rank: int = 32,
        reg: float = 1e-2,
    ) -> dict[str, float]:
        """Fit low-rank residual matrices ``A (D, r), B (r, D)`` mapping triggers toward target cues."""
        q_mat = _l2_normalize_rows(np.asarray(trigger_embeddings, dtype=np.float32))
        m_mat = _l2_normalize_rows(np.asarray(target_embeddings, dtype=np.float32))
        if q_mat.ndim != 2 or m_mat.ndim != 2 or q_mat.shape != m_mat.shape or len(q_mat) == 0:
            raise ValueError(
                "trigger_embeddings and target_embeddings must have matching (N, D) shape"
            )

        n_samples, dim = q_mat.shape
        eff_rank = max(1, min(rank, dim, n_samples))
        residuals = m_mat - q_mat  # (N, D)

        # Solve (Q^T Q + reg * I) W = Q^T R, then factor W ≈ A @ B via truncated SVD
        gram = q_mat.T @ q_mat + float(reg) * np.eye(dim, dtype=np.float32)
        rhs = q_mat.T @ residuals
        w_full = np.linalg.solve(gram, rhs)  # (D, D)
        u_mat, s_vals, vt_mat = np.linalg.svd(w_full, full_matrices=False)
        u_r = u_mat[:, :eff_rank]
        s_sqrt = np.sqrt(np.maximum(s_vals[:eff_rank], 0.0))
        vt_r = vt_mat[:eff_rank, :]

        self.proj_a = (u_r * s_sqrt[None, :]).astype(np.float32)
        self.proj_b = (s_sqrt[:, None] * vt_r).astype(np.float32)

        before_cos = float(np.mean(np.sum(q_mat * m_mat, axis=1)))
        adapted = _l2_normalize_rows(q_mat + (q_mat @ self.proj_a) @ self.proj_b)
        after_cos = float(np.mean(np.sum(adapted * m_mat, axis=1)))
        return {
            "samples": float(n_samples),
            "dim": float(dim),
            "rank": float(eff_rank),
            "mean_cosine_before": round(before_cos, 4),
            "mean_cosine_after": round(after_cos, 4),
        }

    def save(self, path: str | Path) -> None:
        """Persist learned low-rank residual projection to disk."""
        if not self.has_trained_projection:
            raise ValueError("Adapter has no trained projection to save")
        assert self.proj_a is not None and self.proj_b is not None
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "low_rank_scale": self.low_rank_scale,
            "proj_a": self.proj_a.tolist(),
            "proj_b": self.proj_b.tolist(),
        }
        out.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> AssociativeResidualAdapter:
        """Load learned low-rank residual projection from disk."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        adapter = cls(
            alpha=float(raw.get("alpha", 0.45)),
            low_rank_scale=float(raw.get("low_rank_scale", 0.55)),
        )
        adapter.proj_a = np.asarray(raw["proj_a"], dtype=np.float32)
        adapter.proj_b = np.asarray(raw["proj_b"], dtype=np.float32)
        return adapter

    def invalidate_tenant_cache(self, tenant_id: str | None = None) -> None:
        if tenant_id is None:
            self._bridge_cache.clear()
            return
        stale = [k for k in self._bridge_cache if k[0] == tenant_id]
        for k in stale:
            self._bridge_cache.pop(k, None)

    @staticmethod
    def _is_eligible_bridge_record(rec: Any) -> bool:
        """Return True iff record is active, non-expired, and not epistemically quarantined."""
        status = getattr(rec, "status", "active")
        status_val = str(getattr(status, "value", status)).lower()
        if status_val != "active":
            return False
        meta = getattr(rec, "metadata", None) or {}
        ep_state = str(meta.get("epistemic_state") or "").strip().lower()
        if ep_state in {"pending", "unverified", "quarantined"}:
            return False
        valid_to = getattr(rec, "valid_to", None)
        if valid_to is not None:
            from datetime import UTC, datetime

            from ..storage.utils import naive_utc

            vt_utc = naive_utc(valid_to)
            now_utc = naive_utc(datetime.now(UTC))
            if vt_utc is not None and now_utc is not None and vt_utc <= now_utc:
                return False
        return True

    async def _get_bridge_bank(
        self,
        store: Any,
        tenant_id: str,
        namespace: str | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
        """Load or return cached ``(cue_embeddings, parent_embeddings, parent_ids)`` for tenant."""
        cache_key = (tenant_id, namespace or "")
        now = time.monotonic()
        cached = self._bridge_cache.get(cache_key)
        if cached and (now - cached[0]) < self._BRIDGE_TTL_SECONDS:
            return cached[1], cached[2], cached[3]

        scan_fn = getattr(store, "scan", None)
        get_batch_fn = getattr(store, "get_by_ids_batch", None)
        if not callable(scan_fn) or not callable(get_batch_fn):
            return None, None, []

        filters: dict[str, Any] = {"status": "active", "pointer_only": True}
        if namespace:
            filters["namespace"] = namespace

        try:
            maybe_rows = scan_fn(tenant_id, filters=filters, limit=400)
            if not hasattr(maybe_rows, "__await__"):
                return None, None, []
            rows = await maybe_rows
        except Exception:
            return None, None, []

        cue_pairs: list[tuple[list[float], str]] = []
        parent_uuids: set[UUID] = set()
        for r in rows or []:
            if not self._is_eligible_bridge_record(r):
                continue
            meta = getattr(r, "metadata", None) or {}
            if not (meta.get("proustian_cue_pointer") or meta.get("is_prospective_index")):
                continue
            emb = getattr(r, "embedding", None)
            pid = (
                meta.get("parent_episode_id")
                or meta.get("parent_id")
                or meta.get("prospective_source_id")
            )
            if emb and pid:
                try:
                    parent_uuids.add(UUID(str(pid)))
                    cue_pairs.append((emb, str(pid)))
                except (ValueError, TypeError):
                    continue

        if not cue_pairs or not parent_uuids:
            self._bridge_cache[cache_key] = (now, None, None, [])
            return None, None, []

        try:
            maybe_parents = get_batch_fn(list(parent_uuids)[:200])
            if not hasattr(maybe_parents, "__await__"):
                return None, None, []
            parents = await maybe_parents
        except Exception:
            return None, None, []

        parent_emb_by_id = {
            str(p.id): p.embedding
            for p in (parents or [])
            if getattr(p, "embedding", None)
            and getattr(p, "tenant_id", None) == tenant_id
            and self._is_eligible_bridge_record(p)
        }

        c_list: list[list[float]] = []
        p_list: list[list[float]] = []
        pid_list: list[str] = []
        dim_expected: int | None = None
        for c_emb, pid_str in cue_pairs:
            p_emb = parent_emb_by_id.get(pid_str)
            if not p_emb or len(c_emb) != len(p_emb):
                continue
            if dim_expected is None:
                dim_expected = len(c_emb)
            elif len(c_emb) != dim_expected:
                continue
            c_list.append(c_emb)
            p_list.append(p_emb)
            pid_list.append(pid_str)

        if not c_list:
            self._bridge_cache[cache_key] = (now, None, None, [])
            return None, None, []

        c_mat = _l2_normalize_rows(np.asarray(c_list, dtype=np.float32))
        p_mat = _l2_normalize_rows(np.asarray(p_list, dtype=np.float32))
        self._bridge_cache[cache_key] = (now, c_mat, p_mat, pid_list)
        return c_mat, p_mat, pid_list

    def transform_query_vector(
        self,
        query_embedding: list[float],
        *,
        cue_matrix: np.ndarray | None = None,
        parent_matrix: np.ndarray | None = None,
    ) -> tuple[list[float] | None, float]:
        """Compute associatively transported query vector ``q_assoc`` and peak bridge strength."""
        q = _l2_normalize(np.asarray(query_embedding, dtype=np.float32))
        delta = np.zeros_like(q)
        peak_sim = 0.0
        applied = False

        if (
            self.proj_a is not None
            and self.proj_b is not None
            and self.proj_a.shape[0] == q.shape[0]
        ):
            delta = delta + self.low_rank_scale * ((q @ self.proj_a) @ self.proj_b)
            applied = True
            peak_sim = max(peak_sim, 0.5)

        if (
            cue_matrix is not None
            and parent_matrix is not None
            and cue_matrix.ndim == 2
            and cue_matrix.shape[1] == q.shape[0]
            and len(cue_matrix) > 0
        ):
            sims = cue_matrix @ q  # (N,)
            max_sim = float(np.max(sims))
            if max_sim >= self.min_cue_similarity:
                top_mask = sims >= max(self.min_cue_similarity, max_sim - 0.15)
                active_sims = sims[top_mask]
                logits = (active_sims - float(np.max(active_sims))) / self.temperature
                weights = np.exp(logits)
                weights = weights / max(float(np.sum(weights)), 1e-9)
                residuals = parent_matrix[top_mask] - cue_matrix[top_mask]
                bridge_vec = weights @ residuals
                delta = delta + self.bridge_beta * bridge_vec
                applied = True
                peak_sim = max(peak_sim, max_sim)

        if not applied:
            return None, 0.0

        q_assoc = _l2_normalize(q + delta)
        return q_assoc.tolist(), round(peak_sim, 4)

    async def augment_and_rescore(
        self,
        *,
        store: Any,
        tenant_id: str,
        query_embedding: list[float] | None,
        candidates: list[Any],
        context_filter: list[str] | None = None,
        namespace: str | None = None,
        source_session_id: str | None = None,
        memory_types: list[str] | None = None,
        top_k: int = 10,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Run System-1 associative query transport, optional vector recall, and residual rescoring."""
        if not query_embedding:
            return [], {}

        c_mat, p_mat, _pids = await self._get_bridge_bank(store, tenant_id, namespace=namespace)
        q_assoc, peak_cue_sim = self.transform_query_vector(
            query_embedding,
            cue_matrix=c_mat,
            parent_matrix=p_mat,
        )
        if q_assoc is None:
            return [], {}

        q_orig_np = _l2_normalize(np.asarray(query_embedding, dtype=np.float32))
        q_assoc_np = _l2_normalize(np.asarray(q_assoc, dtype=np.float32))

        # 1. Residual rescoring over already-retrieved candidates that carry embeddings
        boosted_count = 0
        for mem in candidates:
            emb = getattr(mem.record, "embedding", None)
            if not emb or len(emb) != len(q_assoc_np):
                continue
            m_vec = _l2_normalize(np.asarray(emb, dtype=np.float32))
            cos_orig = float(np.dot(q_orig_np, m_vec))
            cos_assoc = float(np.dot(q_assoc_np, m_vec))
            residual_gain = max(0.0, cos_assoc - max(cos_orig, 0.0))
            if residual_gain > 0.02:
                new_score = min(
                    0.96, max(mem.relevance_score, cos_orig) + self.alpha * residual_gain
                )
                if new_score > mem.relevance_score:
                    mem.relevance_score = round(new_score, 4)
                    meta = dict(mem.record.metadata or {})
                    meta["_associative_boosted"] = True
                    meta["_associative_gain"] = round(self.alpha * residual_gain, 4)
                    mem.record.metadata = meta
                    boosted_count += 1

        # 2. Fast associative vector search for distant episodes missed by raw query embedding
        assoc_hits: list[Any] = []
        vsearch = getattr(store, "vector_search", None)
        if callable(vsearch):
            filters: dict[str, Any] = {"status": "active", "exclude_expired": True}
            if namespace:
                filters["namespace"] = namespace
            if source_session_id:
                filters["source_session_id"] = source_session_id
            if memory_types:
                filters["type"] = memory_types
            try:
                maybe_recs = vsearch(
                    tenant_id,
                    embedding=q_assoc,
                    top_k=top_k,
                    context_filter=context_filter,
                    filters=filters,
                )
                if hasattr(maybe_recs, "__await__"):
                    from ..core.schemas import RetrievedMemory

                    recs = await maybe_recs
                    for rec in recs or []:
                        rmeta = dict(rec.metadata or {})
                        if rmeta.get("proustian_cue_pointer") or rmeta.get("is_prospective_index"):
                            continue
                        sim_assoc = float(rmeta.get("_similarity", 0.65) or 0.65)
                        rmeta["_associative_boosted"] = True
                        rec.metadata = rmeta
                        assoc_hits.append(
                            RetrievedMemory(
                                record=rec,
                                relevance_score=round(min(0.92, max(0.56, sim_assoc)), 4),
                                retrieval_source="associative_adapter",
                            )
                        )
            except Exception:
                pass

        meta_info = {
            "peak_cue_similarity": peak_cue_sim,
            "candidates_boosted": boosted_count,
            "associative_hits": len(assoc_hits),
            "bridge_pairs": len(c_mat) if c_mat is not None else 0,
            "trained_projection": self.has_trained_projection,
        }
        return assoc_hits, meta_info
