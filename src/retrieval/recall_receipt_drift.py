"""Recall Receipt Drift Ledger: passive zero-IO identity and top-K rank drift detection.

Computes a deterministic zero-IO `config_fingerprint` over the resolved retrieval
configuration (retriever version, embedding model, reranker build, feature flags)
and passively compares consecutive `RecallReceipt`s within each `query_family_hash`:
- `identity_drift` (`alert_worthy=True`, `trigger_recanary=True`): same query family
  resolved under a different `config_fingerprint`.
- `within_identity_rank_drift` (`alert_worthy=False`): top-K Jaccard or rank-order
  displacement within a stable `config_fingerprint` (variance, not identity shift).
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_QUERY_FAMILY_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "please",
        "tell",
        "me",
        "about",
        "of",
        "in",
        "on",
        "for",
        "to",
    }
)


def compute_query_family_hash(query: str) -> str:
    """Linear O(N) normalized query-family digest grouping surface paraphrases of a query."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in (query or "").lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                tok = "".join(buf)
                tokens.append(tok)
                buf.clear()
    if buf:
        tokens.append("".join(buf))

    filtered = [t for t in tokens if t not in _QUERY_FAMILY_STOPWORDS]
    canonical = " ".join(sorted(filtered if filtered else tokens))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_retrieval_config_fingerprint(
    *,
    embedding_model: str = "default",
    reranker_build: str = "default",
    retriever_version: str = "v3.4",
    extra_context: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic zero-IO 16-hex-char `config_fingerprint` for `retrieval_meta`."""
    parts = [
        f"ret={retriever_version.strip().lower()}",
        f"emb={embedding_model.strip().lower()}",
        f"rerank={reranker_build.strip().lower()}",
    ]
    if isinstance(extra_context, Mapping) and extra_context:
        for k in sorted(extra_context.keys()):
            parts.append(f"{str(k).strip().lower()}={str(extra_context[k]).strip().lower()}")
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_topk_jaccard_and_rank_drift(
    prev_ids: Sequence[str],
    curr_ids: Sequence[str],
    *,
    top_k: int = 10,
) -> tuple[float, float]:
    """Compute `(topk_jaccard, rank_displacement)` in `[0.0, 1.0]` over top-K trace IDs."""
    k = max(1, int(top_k))
    prev_slice = [str(x) for x in list(prev_ids)[:k] if x]
    curr_slice = [str(x) for x in list(curr_ids)[:k] if x]

    if not prev_slice and not curr_slice:
        return 1.0, 0.0
    if not prev_slice or not curr_slice:
        return 0.0, 1.0

    prev_set = set(prev_slice)
    curr_set = set(curr_slice)
    union = prev_set | curr_set
    inter = prev_set & curr_set
    jaccard = round(len(inter) / float(len(union)), 4) if union else 1.0

    if len(inter) <= 1:
        rank_disp = 0.0 if inter else 1.0
        return jaccard, rank_disp

    prev_pos = {mid: idx for idx, mid in enumerate(prev_slice)}
    curr_pos = {mid: idx for idx, mid in enumerate(curr_slice)}
    max_shift_per_item = float(max(1, max(len(prev_slice), len(curr_slice)) - 1))
    total_norm_shift = sum(abs(prev_pos[mid] - curr_pos[mid]) / max_shift_per_item for mid in inter)
    rank_disp = round(min(1.0, total_norm_shift / float(len(inter))), 4)
    return jaccard, rank_disp


@dataclass(frozen=True)
class RecallReceipt:
    """Lightweight passive receipt summarizing a single 4-pathway recall execution."""

    receipt_id: str
    tenant_id: str
    query_family_hash: str
    config_fingerprint: str
    top_k_ids: tuple[str, ...]
    trace_set_fingerprint: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "query_family_hash": self.query_family_hash,
            "config_fingerprint": self.config_fingerprint,
            "top_k_ids": list(self.top_k_ids),
            "trace_set_fingerprint": self.trace_set_fingerprint,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class RecallDriftEvent:
    """Event emitted when consecutive recalls of a query family exhibit identity or rank drift."""

    event_id: str
    tenant_id: str
    query_family_hash: str
    drift_classification: str  # "identity_drift" | "within_identity_rank_drift"
    alert_worthy: bool
    trigger_recanary: bool
    previous_config_fingerprint: str
    current_config_fingerprint: str
    topk_jaccard: float
    rank_displacement: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "tenant_id": self.tenant_id,
            "query_family_hash": self.query_family_hash,
            "drift_classification": self.drift_classification,
            "alert_worthy": self.alert_worthy,
            "trigger_recanary": self.trigger_recanary,
            "previous_config_fingerprint": self.previous_config_fingerprint,
            "current_config_fingerprint": self.current_config_fingerprint,
            "topk_jaccard": self.topk_jaccard,
            "rank_displacement": self.rank_displacement,
            "timestamp": self.timestamp.isoformat(),
        }


class RecallReceiptDriftLedger:
    """Passive drift detector comparing consecutive `RecallReceipt`s per query family."""

    def __init__(
        self,
        *,
        top_k: int = 10,
        jaccard_drift_floor: float = 0.50,
        rank_drift_ceiling: float = 0.35,
    ) -> None:
        self._lock = threading.RLock()
        self.top_k = max(1, int(top_k))
        self.jaccard_drift_floor = float(jaccard_drift_floor)
        self.rank_drift_ceiling = float(rank_drift_ceiling)
        self._latest_by_family: dict[tuple[str, str], RecallReceipt] = {}
        self._events: list[RecallDriftEvent] = []

    def record_recall(
        self,
        tenant_id: str,
        *,
        query: str,
        memory_ids: Sequence[str],
        config_fingerprint: str,
        query_family_hash: str | None = None,
    ) -> tuple[RecallReceipt, RecallDriftEvent | None]:
        """Record a recall receipt and compare against the prior receipt for `(tenant, family)`."""
        t_id = str(tenant_id or "global").strip() or "global"
        q_fam = query_family_hash or compute_query_family_hash(query)
        cfg_fp = str(config_fingerprint or "").strip() or "unknown"
        sliced_ids = tuple(str(mid) for mid in list(memory_ids)[: self.top_k] if mid)
        trace_fp = hashlib.sha256("|".join(sliced_ids).encode("utf-8")).hexdigest()[:16]

        receipt = RecallReceipt(
            receipt_id=f"rrcpt-{uuid4().hex[:10]}",
            tenant_id=t_id,
            query_family_hash=q_fam,
            config_fingerprint=cfg_fp,
            top_k_ids=sliced_ids,
            trace_set_fingerprint=trace_fp,
        )

        key = (t_id, q_fam)
        with self._lock:
            prev = self._latest_by_family.get(key)
            self._latest_by_family[key] = receipt
            if prev is None:
                return receipt, None

            jaccard, rank_disp = compute_topk_jaccard_and_rank_drift(
                prev.top_k_ids,
                receipt.top_k_ids,
                top_k=self.top_k,
            )

            if prev.config_fingerprint != receipt.config_fingerprint:
                ev = RecallDriftEvent(
                    event_id=f"rdrift-{uuid4().hex[:10]}",
                    tenant_id=t_id,
                    query_family_hash=q_fam,
                    drift_classification="identity_drift",
                    alert_worthy=True,
                    trigger_recanary=True,
                    previous_config_fingerprint=prev.config_fingerprint,
                    current_config_fingerprint=receipt.config_fingerprint,
                    topk_jaccard=jaccard,
                    rank_displacement=rank_disp,
                )
                self._events.append(ev)
                return receipt, ev

            if jaccard < self.jaccard_drift_floor or rank_disp > self.rank_drift_ceiling:
                ev = RecallDriftEvent(
                    event_id=f"rdrift-{uuid4().hex[:10]}",
                    tenant_id=t_id,
                    query_family_hash=q_fam,
                    drift_classification="within_identity_rank_drift",
                    alert_worthy=False,
                    trigger_recanary=False,
                    previous_config_fingerprint=prev.config_fingerprint,
                    current_config_fingerprint=receipt.config_fingerprint,
                    topk_jaccard=jaccard,
                    rank_displacement=rank_disp,
                )
                self._events.append(ev)
                return receipt, ev

            return receipt, None

    def events(
        self,
        *,
        tenant_id: str | None = None,
        alert_only: bool = False,
    ) -> list[RecallDriftEvent]:
        with self._lock:
            out = list(self._events)
        if tenant_id is not None:
            out = [e for e in out if e.tenant_id == tenant_id]
        if alert_only:
            out = [e for e in out if e.alert_worthy]
        return out
