"""Tenant subconscious resonance index, lexical/vector search, and multi-pathway probe engine."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ..utils.logging_config import get_logger
from ..utils.ner import extract_fast_entities_and_relations
from .schemas import ProbeEnvelope, ResonanceCandidate

_logger = get_logger(__name__)

_DEFAULT_EMBEDDING_DIM = 768
_QUARANTINED_STATES = frozenset({"pending", "unverified", "quarantined"})
_DIALOGUE_LINE_RE = re.compile(r"(?im)(?:^|\n)\s*(?:user|assistant|human|ai)\s*:")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")


def _iter_alnum_codes(text: str) -> list[str]:
    """Extract lowercased alpha-digit identifier tokens in O(N) time without regex backtracking."""
    out: list[str] = []
    if not text:
        return out
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if (
            ch.isascii()
            and ch.isalpha()
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            j = i + 1
            while j < n and text[j].isascii() and text[j].isalpha():
                j += 1
            sep_j = j + 1 if (j < n and text[j] in "-_") else j
            if sep_j < n and text[sep_j].isascii() and text[sep_j].isdigit():
                k = sep_j + 1
                while k < n and ((text[k].isascii() and text[k].isalnum()) or text[k] in "_-"):
                    k += 1
                while k > sep_j and text[k - 1] == "-":
                    k -= 1
                out.append(text[i:k].lower())
                i = k
                continue
            i = j
            continue
        i += 1
    return out


_LEXICAL_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "did",
        "does",
        "do",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "has",
        "have",
        "had",
        "been",
        "being",
        "about",
        "into",
        "onto",
        "over",
        "under",
        "your",
        "their",
        "his",
        "her",
        "our",
        "its",
        "you",
        "they",
        "she",
        "him",
        "them",
        "user",
        "assistant",
        "stated",
        "said",
        "just",
        "also",
        "very",
        "more",
        "some",
        "than",
        "then",
        "only",
        "really",
        "actually",
        "however",
        "wait",
        "hmm",
        "yes",
        "not",
        "but",
        "all",
        "any",
        "use",
        "using",
    }
)


def _parse_utc_dt(val: Any) -> datetime | None:
    """Parse an optional datetime or ISO-8601 string into timezone-aware UTC."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=UTC)
    raw = str(val).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _is_expired(valid_to: Any, now_utc: datetime) -> bool:
    dt = _parse_utc_dt(valid_to)
    return dt is not None and dt <= now_utc


def _is_raw_dialogue_dump(text: str, meta: dict[str, Any]) -> bool:
    if not meta.get("is_gist"):
        return False
    if len(text) <= 350:
        return False
    return len(_DIALOGUE_LINE_RE.findall(text)) >= 2


_GENERIC_TECH_ACRONYMS = frozenset(
    {
        "http",
        "https",
        "tls",
        "ssl",
        "tcp",
        "udp",
        "nat",
        "dns",
        "jwt",
        "api",
        "sdk",
        "cli",
        "sql",
        "json",
        "yaml",
        "utc",
        "cet",
        "pst",
        "est",
        "aws",
        "gcp",
        "ssh",
        "url",
        "uri",
        "cpu",
        "gpu",
        "ram",
    }
)


def _extract_lexical_features(text: str) -> tuple[set[str], set[str]]:
    """Extract normalized content tokens/stems and proper-noun/identifier anchors."""
    tokens: set[str] = set()
    anchors: set[str] = set()

    for m in _PROPER_NOUN_RE.finditer(text or ""):
        low = m.group(0).lower()
        if low not in _LEXICAL_STOPWORDS:
            anchors.add(low)

    for code in _iter_alnum_codes(text or ""):
        anchors.add(code)

    for raw in _TOKEN_RE.findall(text or ""):
        low = raw.lower()
        if len(low) < 2 or low in _LEXICAL_STOPWORDS:
            continue
        tokens.add(low)
        if "-" in low or "_" in low:
            # Treat snake_case identifiers or capitalized/digit-bearing hyphenated names as anchors,
            # while keeping lowercase English compound adjectives (e.g. "life-threatening") as tokens.
            if "_" in raw or any(ch.isupper() or ch.isdigit() for ch in raw):
                anchors.add(low)
            for part in re.split(r"[-_]+", low):
                if len(part) >= 2 and part not in _LEXICAL_STOPWORDS:
                    tokens.add(part)
                    if len(part) > 5:
                        tokens.add(part[:5])
        elif len(low) > 5:
            tokens.add(low[:5])

    return tokens, anchors


def extract_prompt_anchors(text: str) -> set[str]:
    """Extract normalized entity/identifier anchor tokens from an initial prompt."""
    _, anchors = _extract_lexical_features(text or "")
    expanded = set(anchors)
    for anc in anchors:
        if "-" in anc or "_" in anc:
            for part in re.split(r"[-_]+", anc):
                if len(part) >= 3 and part not in _LEXICAL_STOPWORDS:
                    expanded.add(part)
    return expanded


def _l2_normalize_f32(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def _field_get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class TenantResonanceEntry:
    """Lightweight active memory entry stored inside a tenant's resonance index."""

    memory_id: str
    text: str
    memory_type: str
    key: str = ""
    parent_id: str = ""
    confidence: float = 0.8
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TenantResonanceIndex:
    """In-memory hybrid vector + lexical index of active eligible memories for a tenant."""

    tenant_id: str
    namespace: str | None
    entries: list[TenantResonanceEntry]
    embeddings_f16: np.ndarray
    has_embedding: np.ndarray
    id_to_row: dict[str, int]
    built_at: float = field(default_factory=time.monotonic)
    _entry_tokens: list[set[str]] = field(default_factory=list, repr=False)
    _entry_anchors: list[set[str]] = field(default_factory=list, repr=False)
    _idf: dict[str, float] = field(default_factory=dict, repr=False)
    _postings: dict[str, list[int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self._entry_tokens and self.entries:
            self._build_lexical_index()

    def _build_lexical_index(self) -> None:
        n_docs = len(self.entries)
        df: dict[str, int] = defaultdict(int)
        postings: dict[str, list[int]] = defaultdict(list)
        entry_tokens: list[set[str]] = []
        entry_anchors: list[set[str]] = []

        for idx, entry in enumerate(self.entries):
            toks, anchors = _extract_lexical_features(entry.text)
            if entry.key:
                key_toks, key_anchors = _extract_lexical_features(entry.key.replace(":", " "))
                toks |= key_toks
                anchors |= key_anchors
            cond_cue = str(entry.metadata.get("condition_cue") or "").strip()
            if cond_cue:
                cue_toks, cue_anchors = _extract_lexical_features(cond_cue)
                toks |= cue_toks
                anchors |= cue_anchors
            entry_tokens.append(toks)
            entry_anchors.append(anchors)
            for tok in toks:
                df[tok] += 1
                postings[tok].append(idx)

        self._entry_tokens = entry_tokens
        self._entry_anchors = entry_anchors
        self._idf = {tok: math.log((n_docs + 1.0) / (freq + 0.5)) + 1.0 for tok, freq in df.items()}
        self._postings = dict(postings)

    def get_embedding(self, memory_id: str) -> list[float] | None:
        """Return float32 embedding list for a memory ID if present."""
        row = self.id_to_row.get(memory_id)
        if row is None or row >= len(self.has_embedding) or not bool(self.has_embedding[row]):
            return None
        return self.embeddings_f16[row].astype(np.float32).tolist()

    @classmethod
    def from_records(
        cls,
        tenant_id: str,
        records: Iterable[Any],
        facts: Iterable[Any] | None = None,
        namespace: str | None = None,
    ) -> TenantResonanceIndex:
        """Build a filtered resonance index from memory records and optional semantic facts."""
        now_utc = datetime.now(UTC)
        raw_records = list(records or [])

        eligible_records: list[
            tuple[Any, str, str, str, str, float, dict[str, Any], bool, bool]
        ] = []
        active_text_by_id: dict[str, str] = {}
        active_emb_by_id: dict[str, Any] = {}
        excluded_ids: set[str] = set()

        for rec in raw_records:
            rec_id = str(_field_get(rec, "id", "") or "").strip()
            if not rec_id:
                continue

            rec_ns = _field_get(rec, "namespace", None)
            if namespace and rec_ns and str(rec_ns) != namespace:
                excluded_ids.add(rec_id)
                continue

            raw_status = _field_get(rec, "status", "active")
            status_val = str(getattr(raw_status, "value", raw_status) or "active").strip().lower()
            if status_val != "active":
                excluded_ids.add(rec_id)
                continue

            meta = dict(_field_get(rec, "metadata", None) or {})
            ep_state = str(meta.get("epistemic_state") or "").strip().lower()
            if (
                ep_state in _QUARANTINED_STATES
                or bool(meta.get("tombstone_hidden"))
                or bool(meta.get("caveat_superseded_by"))
                or bool(meta.get("prospective_consumed"))
            ):
                excluded_ids.add(rec_id)
                continue

            if _is_expired(_field_get(rec, "valid_to", None), now_utc):
                excluded_ids.add(rec_id)
                continue

            text = str(_field_get(rec, "text", "") or "").strip()
            if not text or _is_raw_dialogue_dump(text, meta):
                excluded_ids.add(rec_id)
                continue

            raw_type = _field_get(rec, "type", "episodic_event")
            mem_type = str(getattr(raw_type, "value", raw_type) or "episodic_event")
            key = str(_field_get(rec, "key", "") or "")
            conf = float(_field_get(rec, "confidence", 0.8) or 0.8)
            is_dmn_prospective = bool(
                meta.get("dmn_prospective") or key.startswith("prospective_dmn:")
            )
            is_pointer = (not is_dmn_prospective) and bool(
                meta.get("proustian_cue_pointer")
                or meta.get("is_prospective_index")
                or key.startswith(("proustian:", "prospective:"))
            )

            if not is_pointer and not is_dmn_prospective:
                active_text_by_id[rec_id] = text
                emb_raw = _field_get(rec, "embedding", None)
                if emb_raw is not None and len(emb_raw) > 0:
                    active_emb_by_id[rec_id] = emb_raw

            eligible_records.append(
                (rec, rec_id, text, mem_type, key, conf, meta, is_pointer, is_dmn_prospective)
            )

        entries: list[TenantResonanceEntry] = []
        raw_embeddings: list[np.ndarray | None] = []
        id_to_row: dict[str, int] = {}
        emb_dim: int | None = None

        for (
            rec,
            rec_id,
            text,
            mem_type,
            key,
            conf,
            meta,
            is_pointer,
            is_dmn_prospective,
        ) in eligible_records:
            parent_id = ""
            resolved_text = text
            emb_raw = _field_get(rec, "embedding", None)

            if is_dmn_prospective:
                raw_ev_ids = meta.get("evidence_ids")
                if isinstance(raw_ev_ids, list) and raw_ev_ids:
                    episodic_ev_ids = [
                        str(eid).strip()
                        for eid in raw_ev_ids
                        if str(eid).strip()
                        and not str(eid).strip().startswith(("fact:", "engram:"))
                    ]
                    if episodic_ev_ids and all(eid in excluded_ids for eid in episodic_ev_ids):
                        continue
                parent_id = ""
                resolved_text = str(meta.get("insight_summary") or text).strip()
                if not resolved_text:
                    continue
            elif is_pointer:
                parent_id = str(
                    meta.get("parent_episode_id")
                    or meta.get("target_episode_id")
                    or meta.get("parent_id")
                    or meta.get("prospective_source_id")
                    or ""
                ).strip()
                if parent_id and parent_id in excluded_ids:
                    continue
                if parent_id and parent_id in active_text_by_id:
                    resolved_text = active_text_by_id[parent_id]
                if (emb_raw is None or len(emb_raw) == 0) and parent_id in active_emb_by_id:
                    emb_raw = active_emb_by_id[parent_id]

            entry = TenantResonanceEntry(
                memory_id=rec_id,
                text=resolved_text,
                memory_type=mem_type,
                key=key,
                parent_id=parent_id,
                confidence=conf,
                metadata=meta,
            )
            row_idx = len(entries)
            entries.append(entry)
            id_to_row[rec_id] = row_idx

            if emb_raw is not None and len(emb_raw) > 0:
                norm_vec = _l2_normalize_f32(np.asarray(emb_raw, dtype=np.float32))
                if float(np.linalg.norm(norm_vec)) > 0.0:
                    if emb_dim is None:
                        emb_dim = int(norm_vec.shape[0])
                    if int(norm_vec.shape[0]) == emb_dim:
                        raw_embeddings.append(norm_vec)
                    else:
                        raw_embeddings.append(None)
                else:
                    raw_embeddings.append(None)
            else:
                raw_embeddings.append(None)

        # Include current, non-expired semantic facts
        for fact in facts or []:
            if not bool(_field_get(fact, "is_current", True)):
                continue
            if _is_expired(_field_get(fact, "valid_to", None), now_utc):
                continue

            fact_id = str(_field_get(fact, "id", "") or "").strip()
            fact_key = str(_field_get(fact, "key", "") or "").strip()
            entry_id = f"fact:{fact_id}" if fact_id else (f"fact:{fact_key}" if fact_key else "")
            if not entry_id or entry_id in id_to_row:
                continue

            subject = str(_field_get(fact, "subject", "") or "").strip()
            predicate = str(_field_get(fact, "predicate", "") or "").replace("_", " ").strip()
            value = _field_get(fact, "value", "")
            if isinstance(value, (dict, list)):
                val_str = json.dumps(value, ensure_ascii=False)
            else:
                val_str = str(value or "").strip()
            if not val_str:
                continue

            if subject and predicate:
                fact_text = f"{subject} {predicate}: {val_str}".strip()
            else:
                fact_text = val_str

            evidence_ids = list(_field_get(fact, "evidence_ids", None) or [])
            parent_ev = str(evidence_ids[0]) if evidence_ids else ""
            raw_cat = _field_get(fact, "category", "")
            cat_val = str(getattr(raw_cat, "value", raw_cat) or "")
            fact_meta = {
                "category": cat_val,
                "fact_id": fact_id,
                "evidence_ids": evidence_ids,
            }

            row_idx = len(entries)
            entries.append(
                TenantResonanceEntry(
                    memory_id=entry_id,
                    text=fact_text,
                    memory_type="semantic_fact",
                    key=fact_key,
                    parent_id=parent_ev,
                    confidence=float(_field_get(fact, "confidence", 0.8) or 0.8),
                    metadata=fact_meta,
                )
            )
            id_to_row[entry_id] = row_idx
            raw_embeddings.append(None)

        n_rows = len(entries)
        dim = emb_dim or _DEFAULT_EMBEDDING_DIM
        if n_rows == 0:
            embeddings_f16 = np.zeros((0, dim), dtype=np.float16)
            has_embedding = np.zeros((0,), dtype=bool)
        else:
            embeddings_f16 = np.zeros((n_rows, dim), dtype=np.float16)
            has_embedding = np.zeros((n_rows,), dtype=bool)
            for idx, vec in enumerate(raw_embeddings):
                if vec is not None and vec.shape[0] == dim:
                    embeddings_f16[idx] = vec.astype(np.float16)
                    has_embedding[idx] = True

        return cls(
            tenant_id=tenant_id,
            namespace=namespace,
            entries=entries,
            embeddings_f16=embeddings_f16,
            has_embedding=has_embedding,
            id_to_row=id_to_row,
            built_at=time.monotonic(),
        )

    @classmethod
    async def hydrate_from_orchestrator(
        cls,
        orchestrator: Any,
        tenant_id: str,
        namespace: str | None = None,
    ) -> TenantResonanceIndex:
        """Hydrate a TenantResonanceIndex from an orchestrator (Postgres, SQLite, or mock)."""
        records: list[Any] = []
        facts: list[Any] = []

        hippocampal = getattr(orchestrator, "hippocampal", None)
        store = getattr(hippocampal, "store", None) or getattr(hippocampal, "vector_store", None)
        scan_fn = getattr(store, "scan", None) if store is not None else None

        if callable(scan_fn):
            filters: dict[str, Any] = {"status": "active"}
            if namespace:
                filters["namespace"] = namespace

            try:
                sig = inspect.signature(scan_fn)
                params: dict[str, inspect.Parameter] = dict(sig.parameters)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                params = {}
                accepts_var_kw = True

            page_size = 1500
            max_records = 4500
            offset = 0
            seen_ids: set[str] = set()

            while len(records) < max_records:
                kwargs: dict[str, Any] = {}
                if accepts_var_kw or "filters" in params:
                    kwargs["filters"] = filters
                if accepts_var_kw or "order_by" in params:
                    kwargs["order_by"] = "-timestamp"
                if accepts_var_kw or "limit" in params:
                    kwargs["limit"] = page_size
                if (accepts_var_kw or "offset" in params) and offset > 0:
                    kwargs["offset"] = offset
                if accepts_var_kw or "lightweight" in params:
                    kwargs["lightweight"] = False

                try:
                    maybe_batch = scan_fn(tenant_id, **kwargs)
                    batch = await maybe_batch if inspect.isawaitable(maybe_batch) else maybe_batch
                except Exception as exc:
                    _logger.debug("subconscious_scan_failed", error=str(exc))
                    break

                batch_list = list(batch or [])
                if not batch_list:
                    break

                added = 0
                for item in batch_list:
                    item_id = str(_field_get(item, "id", "") or "")
                    if item_id and item_id in seen_ids:
                        continue
                    if item_id:
                        seen_ids.add(item_id)
                    records.append(item)
                    added += 1

                if (
                    added == 0
                    or len(batch_list) < page_size
                    or not (accepts_var_kw or "offset" in params)
                ):
                    break
                offset += page_size

        neocortical = getattr(orchestrator, "neocortical", None)
        fact_store = getattr(neocortical, "facts", None) if neocortical is not None else None
        if fact_store is not None:
            get_by_cats = getattr(fact_store, "get_facts_by_categories", None)
            if callable(get_by_cats):
                try:
                    from ..memory.neocortical.schemas import FactCategory

                    maybe_facts = get_by_cats(
                        tenant_id, list(FactCategory), current_only=True, limit=500
                    )
                    loaded = await maybe_facts if inspect.isawaitable(maybe_facts) else maybe_facts
                    facts = list(loaded or [])
                except Exception as exc:
                    _logger.debug("subconscious_fact_hydrate_failed", error=str(exc))
            elif callable(getattr(fact_store, "list_facts", None)):
                try:
                    maybe_facts = fact_store.list_facts(tenant_id)
                    loaded = await maybe_facts if inspect.isawaitable(maybe_facts) else maybe_facts
                    facts = list(loaded or [])
                except Exception as exc:
                    _logger.debug("subconscious_fact_list_failed", error=str(exc))

        hypergraph = getattr(neocortical, "hypergraph", None) if neocortical is not None else None
        ensure_hydrated = (
            getattr(hypergraph, "_ensure_hydrated", None) if hypergraph is not None else None
        )
        if callable(ensure_hydrated):
            try:
                maybe_hg = ensure_hydrated(tenant_id)
                if inspect.isawaitable(maybe_hg):
                    await maybe_hg
            except Exception as exc:
                _logger.debug("subconscious_hypergraph_hydrate_failed", error=str(exc))

        return cls.from_records(
            tenant_id=tenant_id,
            records=records,
            facts=facts,
            namespace=namespace,
        )

    def search_vector(
        self,
        query_vec: np.ndarray | list[float],
        top_k: int = 20,
    ) -> tuple[list[tuple[TenantResonanceEntry, float, np.ndarray]], float]:
        """Search vectorized L2-normalized float16 index; return top-k and mean_top20 baseline."""
        if len(self.entries) == 0 or not bool(np.any(self.has_embedding)):
            return [], 0.58

        q_norm = _l2_normalize_f32(np.asarray(query_vec, dtype=np.float32))
        if q_norm.shape[0] == 0 or q_norm.shape[0] != self.embeddings_f16.shape[1]:
            return [], 0.58
        if float(np.linalg.norm(q_norm)) <= 0.0:
            return [], 0.58

        sims = self.embeddings_f16.astype(np.float32) @ q_norm
        sims = np.where(self.has_embedding, sims, -2.0)

        valid_indices = np.flatnonzero(self.has_embedding)
        if len(valid_indices) == 0:
            return [], 0.58

        k_base = min(20, len(valid_indices))
        k_out = min(max(1, top_k), len(valid_indices))
        k_sel = max(k_base, k_out)

        if k_sel >= len(valid_indices):
            order = valid_indices[np.argsort(-sims[valid_indices])]
        else:
            part = np.argpartition(sims, -k_sel)[-k_sel:]
            order = part[np.argsort(-sims[part])]

        top20_scores = [max(0.0, float(sims[i])) for i in order[:k_base]]
        mean_top20 = float(sum(top20_scores) / len(top20_scores)) if top20_scores else 0.58

        results: list[tuple[TenantResonanceEntry, float, np.ndarray]] = []
        for idx in order[:k_out]:
            row_i = int(idx)
            score = float(sims[row_i])
            if score <= -1.5:
                continue
            row_vec = self.embeddings_f16[row_i].astype(np.float32)
            results.append((self.entries[row_i], score, row_vec))

        return results, mean_top20

    def search_lexical(
        self,
        clause_text: str,
        top_k: int = 12,
        *,
        prompt_anchors: set[str] | None = None,
    ) -> list[tuple[TenantResonanceEntry, float]]:
        """Fast pure-Python IDF-weighted content-stem & anchor overlap search (<1ms)."""
        if not self.entries or not (clause_text or "").strip():
            return []

        p_anchors = {a.lower() for a in (prompt_anchors or set()) if a}
        q_tokens, q_anchors = _extract_lexical_features(clause_text)
        if not q_tokens and not q_anchors:
            return []

        emergent_q_anchors = q_anchors - p_anchors

        candidate_rows: set[int] = set()
        for tok in q_tokens | q_anchors:
            rows = self._postings.get(tok)
            if rows:
                candidate_rows.update(rows)

        if not candidate_rows:
            return []

        default_idf = math.log(len(self.entries) + 1.0) + 1.0
        total_q_idf = sum(self._idf.get(tok, default_idf) for tok in q_tokens) or 1.0

        scored: list[tuple[float, int]] = []
        for row_idx in candidate_rows:
            e_tokens = self._entry_tokens[row_idx]
            e_anchors = self._entry_anchors[row_idx]

            matched_tokens = q_tokens & e_tokens
            matched_anchors = q_anchors & e_anchors
            if not matched_tokens and not matched_anchors:
                continue

            emergent_matched_anchors = matched_anchors - p_anchors
            specific_emergent_anchors = emergent_matched_anchors - _GENERIC_TECH_ACRONYMS
            emergent_matched_tokens = matched_tokens - p_anchors

            matched_idf = sum(self._idf.get(tok, 1.0) for tok in matched_tokens)
            max_matched_idf = max(
                (self._idf.get(tok, 1.0) for tok in (matched_tokens | matched_anchors)),
                default=0.0,
            )
            idf_ratio = min(1.0, matched_idf / total_q_idf)

            is_strong_match = bool(
                specific_emergent_anchors
                or (
                    len(emergent_matched_tokens) >= 3
                    and idf_ratio >= 0.28
                    and max_matched_idf >= 2.1
                )
            )
            if not is_strong_match:
                score = min(0.52, 0.35 + 0.40 * idf_ratio)
            elif specific_emergent_anchors:
                denom_anchors = max(1, len(emergent_q_anchors - _GENERIC_TECH_ACRONYMS))
                anchor_ratio = min(1.0, len(specific_emergent_anchors) / denom_anchors)
                signal = (
                    0.30 * idf_ratio + 0.50 * anchor_ratio + 0.20 * min(1.0, max_matched_idf / 3.5)
                )
                score = min(0.88, max(0.72, 0.65 + 0.23 * signal))
            else:
                signal = 0.65 * idf_ratio + 0.35 * min(1.0, max_matched_idf / 4.2)
                score = min(0.88, max(0.58, 0.55 + 0.33 * signal))

            scored.append((score, row_idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [(self.entries[row_idx], round(score, 6)) for score, row_idx in scored[:top_k]]


class TenantResonanceRegistry:
    """Thread-safe TTL cache for per-(tenant, namespace) TenantResonanceIndex instances."""

    def __init__(self, ttl_seconds: float = 45.0) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str], TenantResonanceIndex] = {}
        self._hydrate_locks: dict[tuple[str, str], asyncio.Lock] = {}

    @staticmethod
    def _key(tenant_id: str, namespace: str | None) -> tuple[str, str]:
        return (tenant_id, namespace or "")

    def get(
        self,
        tenant_id: str,
        namespace: str | None = None,
        *,
        ttl_seconds: float | None = None,
    ) -> TenantResonanceIndex | None:
        key = self._key(tenant_id, namespace)
        eff_ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        with self._lock:
            idx = self._cache.get(key)
            if idx is None:
                return None
            if (time.monotonic() - idx.built_at) >= eff_ttl:
                self._cache.pop(key, None)
                return None
            return idx

    def put(self, index: TenantResonanceIndex) -> None:
        key = self._key(index.tenant_id, index.namespace)
        with self._lock:
            self._cache[key] = index

    def invalidate(self, tenant_id: str | None = None) -> None:
        with self._lock:
            if tenant_id is None:
                self._cache.clear()
                return
            stale = [k for k in self._cache if k[0] == tenant_id]
            for k in stale:
                self._cache.pop(k, None)

    async def get_or_hydrate(
        self,
        orchestrator: Any,
        tenant_id: str,
        namespace: str | None = None,
        *,
        ttl_seconds: float | None = None,
        force_refresh: bool = False,
    ) -> TenantResonanceIndex:
        if not force_refresh:
            cached = self.get(tenant_id, namespace, ttl_seconds=ttl_seconds)
            if cached is not None:
                return cached

        key = self._key(tenant_id, namespace)
        with self._lock:
            async_lock = self._hydrate_locks.get(key)
            if async_lock is None:
                async_lock = asyncio.Lock()
                self._hydrate_locks[key] = async_lock

        async with async_lock:
            if not force_refresh:
                cached = self.get(tenant_id, namespace, ttl_seconds=ttl_seconds)
                if cached is not None:
                    return cached
            idx = await TenantResonanceIndex.hydrate_from_orchestrator(
                orchestrator, tenant_id, namespace=namespace
            )
            self.put(idx)
            return idx


_DEFAULT_REGISTRY = TenantResonanceRegistry()


def get_tenant_resonance_registry() -> TenantResonanceRegistry:
    """Return the process-wide TenantResonanceRegistry singleton."""
    return _DEFAULT_REGISTRY


get_default_resonance_registry = get_tenant_resonance_registry


def invalidate_tenant_resonance(tenant_id: str | None = None) -> None:
    """Invalidate cached resonance indices for one tenant or all tenants."""
    _DEFAULT_REGISTRY.invalidate(tenant_id)


class SingleFlightEmbedCoalescer:
    """Coalesce concurrent clause embedding requests so only the latest clause is embedded."""

    def __init__(self, embedding_client: Any) -> None:
        self._client = embedding_client
        self._lock = asyncio.Lock()
        self._latest_text: str = ""
        self._shared_future: asyncio.Future[tuple[str, Any, BaseException | None]] | None = None

    async def embed_text(self, text: str) -> tuple[str, list[float] | None]:
        """Embed text while coalescing concurrent callers to the latest pending clause."""
        loop = asyncio.get_running_loop()
        if self._shared_future is None or self._shared_future.done():
            self._shared_future = loop.create_future()

        self._latest_text = text
        my_future = self._shared_future

        async with self._lock:
            if not my_future.done():
                target_text = self._latest_text
                self._shared_future = loop.create_future()
                try:
                    raw = await self._client.embed(target_text)
                    vec = raw.embedding if hasattr(raw, "embedding") else raw
                    emb_list = list(vec) if vec is not None else None
                    my_future.set_result((target_text, emb_list, None))
                except BaseException as exc:
                    my_future.set_result((target_text, None, exc))

        actual_text, emb_list, err = my_future.result()
        if err is not None:
            raise err
        return actual_text, emb_list

    async def embed(self, text: str) -> Any:
        """EmbeddingClient-compatible wrapper returning EmbeddingResult-like or list."""
        actual_text, emb_list = await self.embed_text(text)
        from ..utils.embeddings import EmbeddingResult

        return EmbeddingResult(
            embedding=emb_list or [],
            model=getattr(self._client, "model", "coalesced"),
            dimensions=len(emb_list or []),
            tokens_used=max(1, len(actual_text.split())),
        )


class SubconsciousProbeEngine:
    """Multi-pathway fast CPU probe engine combining vector, associative, hypergraph, and lexical recall."""

    @staticmethod
    def _register_hit(
        index: TenantResonanceIndex,
        pathway_scores: dict[str, dict[str, float]],
        resolved_entries: dict[str, TenantResonanceEntry],
        resolved_embeddings: dict[str, list[float] | None],
        entry: TenantResonanceEntry,
        score: float,
        pathway: str,
        emb_vec: np.ndarray | list[float] | None = None,
    ) -> None:
        if score <= 0.0:
            return
        is_dmn_prospective = bool(
            entry.metadata.get("dmn_prospective") or entry.key.startswith("prospective_dmn:")
        )
        is_pointer = (not is_dmn_prospective) and bool(
            entry.metadata.get("proustian_cue_pointer")
            or entry.metadata.get("is_prospective_index")
            or entry.key.startswith(("proustian:", "prospective:"))
        )
        resolved_id = entry.parent_id if (is_pointer and entry.parent_id) else entry.memory_id
        if resolved_id not in resolved_entries:
            parent_row = (
                index.id_to_row.get(resolved_id) if resolved_id != entry.memory_id else None
            )
            if parent_row is not None:
                resolved_entries[resolved_id] = index.entries[parent_row]
            else:
                resolved_entries[resolved_id] = entry

        prev = pathway_scores[resolved_id].get(pathway, 0.0)
        if score > prev:
            pathway_scores[resolved_id][pathway] = float(score)

        if resolved_id not in resolved_embeddings or resolved_embeddings[resolved_id] is None:
            if emb_vec is not None:
                resolved_embeddings[resolved_id] = (
                    emb_vec.tolist() if isinstance(emb_vec, np.ndarray) else list(emb_vec)
                )
            else:
                resolved_embeddings[resolved_id] = index.get_embedding(resolved_id)

    @staticmethod
    def _extract_seed_entities(clause_text: str) -> list[str]:
        ents, _ = extract_fast_entities_and_relations(clause_text)
        return [
            str(getattr(e, "normalized", "") or getattr(e, "text", "")).strip()
            for e in ents
            if getattr(e, "normalized", None) or getattr(e, "text", None)
        ]

    @staticmethod
    def _run_hypergraph_ppr_sync(
        hypergraph: Any,
        tenant_id: str,
        clause_text: str,
        seed_entities: list[str],
        *,
        top_k: int,
        prompt_anchors: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Run zero-IO synchronous bipartite PPR on pre-hydrated in-memory hypergraph."""
        p_anchors = {a.lower() for a in (prompt_anchors or set()) if a}

        sync_fn = getattr(hypergraph, "spreading_activation_sync", None)
        if callable(sync_fn):
            ep_hits, _ = sync_fn(
                tenant_id,
                clause_text,
                seed_entities=seed_entities,
                top_k_episodes=top_k,
            )
            return [(str(ep_id), float(sc)) for ep_id, sc in (ep_hits or [])]

        indices = getattr(hypergraph, "_indices", None)
        if not isinstance(indices, dict) or tenant_id not in indices:
            return []
        idx = indices[tenant_id]
        if not getattr(idx, "engrams", None):
            return []

        from ..memory.neocortical.hypergraph import _extract_cue_nodes, _norm_node

        clause_norm = _norm_node(clause_text or "")
        restart: dict[str, float] = {}
        matched_entity_nodes: set[str] = set()

        def _activate_entity_node(node_key: str, raw_label: str, base_weight: float) -> None:
            if (
                not raw_label
                or raw_label in _GENERIC_TECH_ACRONYMS
                or raw_label in _LEXICAL_STOPWORDS
            ):
                return
            w_mult = 0.25 if raw_label in p_anchors else 1.0
            restart[node_key] = restart.get(node_key, 0.0) + base_weight * w_mult
            matched_entity_nodes.add(node_key)

        for ent in seed_entities:
            ne = _norm_node(ent)
            if f"ent:{ne}" in idx.node_to_hedges:
                _activate_entity_node(f"ent:{ne}", ne, 2.0)
            if f"loc:{ne}" in idx.node_to_hedges:
                _activate_entity_node(f"loc:{ne}", ne, 1.5)

        for m in re.finditer(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", clause_text or ""):
            cand = _norm_node(m.group(0))
            if f"ent:{cand}" in idx.node_to_hedges:
                _activate_entity_node(f"ent:{cand}", cand, 1.8)
            if f"loc:{cand}" in idx.node_to_hedges:
                _activate_entity_node(f"loc:{cand}", cand, 1.4)

        if clause_norm:
            for node_key in idx.node_to_hedges:
                if not node_key.startswith(("ent:", "loc:")):
                    continue
                raw_name = node_key.split(":", 1)[1]
                if len(raw_name) < 3 or raw_name not in clause_norm:
                    continue
                if re.search(rf"(?<![a-z0-9]){re.escape(raw_name)}(?![a-z0-9])", clause_norm):
                    _activate_entity_node(
                        node_key, raw_name, 2.2 if " " in raw_name or "-" in raw_name else 1.5
                    )

        for cnode in _extract_cue_nodes([clause_text or ""], max_terms=20):
            raw_tok = cnode.removeprefix("cue:")
            w_mult = 0.25 if raw_tok in p_anchors else 1.0
            if f"ent:{raw_tok}" in idx.node_to_hedges:
                _activate_entity_node(f"ent:{raw_tok}", raw_tok, 1.2)
            elif cnode in idx.node_to_hedges:
                restart[cnode] = restart.get(cnode, 0.0) + 0.15 * w_mult

        # Require at least one grounded entity/location anchor match so generic verbs/cues
        # ("requires", "keys", "seconds") never fabricate a 0.92 max-normalized PPR score.
        if not restart or not matched_entity_nodes:
            return []

        total_p = sum(restart.values())
        p_vec = {k: v / total_p for k, v in restart.items()}
        node_scores: dict[str, float] = dict(p_vec)
        hedge_scores: dict[str, float] = defaultdict(float)
        damping = 0.82
        iterations = 10

        for _ in range(iterations):
            next_hedges: dict[str, float] = defaultdict(float)
            for node, n_mass in node_scores.items():
                if n_mass < 1e-6:
                    continue
                incident = idx.node_to_hedges.get(node)
                if not incident:
                    continue
                denom = sum(incident.values()) or 1.0
                for h_key, w in incident.items():
                    next_hedges[h_key] += n_mass * (w / denom)

            hedge_scores = next_hedges
            next_nodes: dict[str, float] = {k: (1.0 - damping) * v for k, v in p_vec.items()}
            for h_key, h_mass in hedge_scores.items():
                if h_mass < 1e-6:
                    continue
                h_nodes = idx.hedge_to_nodes.get(h_key)
                if not h_nodes:
                    continue
                denom = sum(h_nodes.values()) or 1.0
                for node, w in h_nodes.items():
                    next_nodes[node] = next_nodes.get(node, 0.0) + damping * h_mass * (w / denom)
            node_scores = next_nodes

        if not hedge_scores:
            return []

        max_h = max(hedge_scores.values()) or 1.0
        ranked_hedges = sorted(hedge_scores.items(), key=lambda x: x[1], reverse=True)
        episode_acc: dict[str, float] = defaultdict(float)
        for h_key, raw_h in ranked_hedges[: 8 * 3]:
            ratio = raw_h / max_h
            if ratio < 0.30:
                continue
            eng = idx.engrams.get(h_key)
            if eng is None:
                continue
            norm_h = min(0.92, 0.54 + 0.38 * ratio) * min(1.15, max(0.75, eng.synaptic_weight))
            norm_h = min(0.94, norm_h)
            for ep_id in eng.episode_ids:
                prev = episode_acc.get(ep_id, 0.0)
                episode_acc[ep_id] = max(prev, norm_h) + (0.04 if prev > 0 else 0.0)

        return sorted(
            ((ep_id, min(0.95, sc)) for ep_id, sc in episode_acc.items()),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

    def _run_cpu_pathways(
        self,
        *,
        tenant_id: str,
        index: TenantResonanceIndex,
        clause_text: str,
        q_vec: list[float] | np.ndarray | None,
        vec_pathway: str,
        associative_adapter: Any | None,
        hg_hits: list[tuple[str, float]],
        namespace: str | None,
        top_k: int,
        prompt_anchors: set[str] | None = None,
    ) -> tuple[
        dict[str, dict[str, float]],
        dict[str, TenantResonanceEntry],
        dict[str, list[float] | None],
        float,
    ]:
        pathway_scores: dict[str, dict[str, float]] = defaultdict(dict)
        resolved_entries: dict[str, TenantResonanceEntry] = {}
        resolved_embeddings: dict[str, list[float] | None] = {}
        noise_baseline = 0.58

        # Pathway 1: Dense / hidden-projected vector search
        if q_vec is not None and len(index.entries) > 0:
            vec_hits, mean_top20 = index.search_vector(q_vec, top_k=max(top_k, 20))
            if vec_hits:
                noise_baseline = mean_top20
            vec_qual_floor = max(0.38, min(0.85, mean_top20 + 0.055))
            for entry, sc, row_vec in vec_hits[:top_k]:
                if sc >= vec_qual_floor:
                    self._register_hit(
                        index,
                        pathway_scores,
                        resolved_entries,
                        resolved_embeddings,
                        entry,
                        sc,
                        vec_pathway,
                        row_vec,
                    )

        # Pathway 2: Associative bridge transport (warm bank / trained projection only)
        if associative_adapter is not None and q_vec is not None and len(index.entries) > 0:
            try:
                bridge_cache = getattr(associative_adapter, "_bridge_cache", None)
                cached = (
                    bridge_cache.get((tenant_id, namespace or ""))
                    if isinstance(bridge_cache, dict)
                    else None
                )
                cue_mat = cached[1] if cached and len(cached) >= 3 else None
                parent_mat = cached[2] if cached and len(cached) >= 3 else None
                has_proj = bool(getattr(associative_adapter, "has_trained_projection", False))

                if has_proj or (cue_mat is not None and parent_mat is not None):
                    q_list = q_vec.tolist() if isinstance(q_vec, np.ndarray) else list(q_vec)
                    q_assoc, _ = associative_adapter.transform_query_vector(
                        q_list,
                        cue_matrix=cue_mat,
                        parent_matrix=parent_mat,
                    )
                    if q_assoc is not None:
                        assoc_hits, assoc_mean_top20 = index.search_vector(q_assoc, top_k=top_k)
                        assoc_qual_floor = max(0.38, min(0.85, assoc_mean_top20 + 0.055))
                        for entry, sc, row_vec in assoc_hits:
                            if sc >= assoc_qual_floor:
                                self._register_hit(
                                    index,
                                    pathway_scores,
                                    resolved_entries,
                                    resolved_embeddings,
                                    entry,
                                    sc,
                                    "associative_bridge",
                                    row_vec,
                                )
            except Exception as exc:
                _logger.debug("subconscious_assoc_bridge_failed", error=str(exc))

        # Pathway 3: Precomputed hypergraph PPR episode hits
        for ep_id, sc in hg_hits:
            row_idx = index.id_to_row.get(str(ep_id))
            if row_idx is not None:
                self._register_hit(
                    index,
                    pathway_scores,
                    resolved_entries,
                    resolved_embeddings,
                    index.entries[row_idx],
                    float(sc),
                    "hypergraph_ppr",
                )

        # Pathway 4: Pure-Python IDF-weighted lexical overlap (<1ms)
        if (clause_text or "").strip():
            for entry, sc in index.search_lexical(
                clause_text, top_k=min(12, top_k), prompt_anchors=prompt_anchors
            ):
                self._register_hit(
                    index,
                    pathway_scores,
                    resolved_entries,
                    resolved_embeddings,
                    entry,
                    sc,
                    "lexical",
                )

        return pathway_scores, resolved_entries, resolved_embeddings, noise_baseline

    @staticmethod
    def _finalize_envelope(
        *,
        probe_id: int,
        start_tok_idx: int,
        end_tok_idx: int,
        clause_text: str,
        top_k: int,
        t0: float,
        pathway_scores: dict[str, dict[str, float]],
        resolved_entries: dict[str, TenantResonanceEntry],
        resolved_embeddings: dict[str, list[float] | None],
        noise_baseline: float,
    ) -> ProbeEnvelope:
        candidates: list[ResonanceCandidate] = []
        for resolved_id, p_scores in pathway_scores.items():
            if not p_scores:
                continue
            entry = resolved_entries[resolved_id]
            max_sc = max(p_scores.values())
            synergy = 0.03 * max(0, len(p_scores) - 1)
            combined_score = min(0.98, max_sc + synergy)
            candidates.append(
                ResonanceCandidate(
                    memory_id=resolved_id,
                    text=entry.text,
                    memory_type=entry.memory_type,
                    key=entry.key,
                    parent_id=entry.parent_id,
                    confidence=entry.confidence,
                    score=round(combined_score, 6),
                    pathways=set(p_scores.keys()),
                    embedding=resolved_embeddings.get(resolved_id),
                    metadata=dict(entry.metadata),
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ProbeEnvelope(
            probe_id=probe_id,
            start_tok_idx=start_tok_idx,
            end_tok_idx=end_tok_idx,
            clause_text=clause_text,
            candidates=candidates[:top_k],
            noise_baseline=round(noise_baseline, 6),
            elapsed_ms=round(elapsed_ms, 3),
        )

    def probe_sync(
        self,
        *,
        tenant_id: str,
        index: TenantResonanceIndex,
        probe_id: int,
        start_tok_idx: int,
        end_tok_idx: int,
        clause_text: str = "",
        query_embedding: list[float] | np.ndarray | None = None,
        associative_adapter: Any | None = None,
        hypergraph: Any | None = None,
        namespace: str | None = None,
        top_k: int = 16,
        prompt_anchors: set[str] | None = None,
    ) -> ProbeEnvelope:
        """Pure-CPU, zero-IO synchronous probe for PyTorch decode threads (<3ms)."""
        t0 = time.perf_counter()
        hg_hits: list[tuple[str, float]] = []
        if hypergraph is not None and (clause_text or "").strip():
            try:
                seed_entities = self._extract_seed_entities(clause_text)
                hg_hits = self._run_hypergraph_ppr_sync(
                    hypergraph,
                    tenant_id,
                    clause_text,
                    seed_entities,
                    top_k=top_k,
                    prompt_anchors=prompt_anchors,
                )
            except Exception as exc:
                _logger.debug("subconscious_hypergraph_sync_failed", error=str(exc))

        pathway_scores, resolved_entries, resolved_embeddings, noise_baseline = (
            self._run_cpu_pathways(
                tenant_id=tenant_id,
                index=index,
                clause_text=clause_text,
                q_vec=query_embedding,
                vec_pathway="hidden_proj",
                associative_adapter=associative_adapter,
                hg_hits=hg_hits,
                namespace=namespace,
                top_k=top_k,
                prompt_anchors=prompt_anchors,
            )
        )
        return self._finalize_envelope(
            probe_id=probe_id,
            start_tok_idx=start_tok_idx,
            end_tok_idx=end_tok_idx,
            clause_text=clause_text,
            top_k=top_k,
            t0=t0,
            pathway_scores=pathway_scores,
            resolved_entries=resolved_entries,
            resolved_embeddings=resolved_embeddings,
            noise_baseline=noise_baseline,
        )

    async def probe(
        self,
        *,
        tenant_id: str,
        index: TenantResonanceIndex,
        probe_id: int,
        start_tok_idx: int,
        end_tok_idx: int,
        clause_text: str = "",
        query_embedding: list[float] | np.ndarray | None = None,
        embedding_client: Any | None = None,
        associative_adapter: Any | None = None,
        hypergraph: Any | None = None,
        namespace: str | None = None,
        top_k: int = 16,
        prompt_anchors: set[str] | None = None,
    ) -> ProbeEnvelope:
        t0 = time.perf_counter()

        q_vec: list[float] | np.ndarray | None = query_embedding
        vec_pathway = "hidden_proj" if query_embedding is not None else "dense"
        if q_vec is None and embedding_client is not None and (clause_text or "").strip():
            try:
                if isinstance(embedding_client, SingleFlightEmbedCoalescer):
                    _, q_vec = await embedding_client.embed_text(clause_text)
                else:
                    raw_emb = await embedding_client.embed(clause_text)
                    q_vec = raw_emb.embedding if hasattr(raw_emb, "embedding") else raw_emb
            except Exception as exc:
                _logger.debug("subconscious_embed_failed", error=str(exc))
                q_vec = None

        hg_hits: list[tuple[str, float]] = []
        if hypergraph is not None and (clause_text or "").strip():
            try:
                seed_entities = self._extract_seed_entities(clause_text)
                if prompt_anchors:
                    p_low = {a.lower() for a in prompt_anchors if a}
                    emergent_seeds = [s for s in seed_entities if s.lower() not in p_low]
                    if emergent_seeds:
                        seed_entities = emergent_seeds
                # Prefer sync in-memory PPR when pre-hydrated so prompt_anchors 0.25x weighting applies
                indices = getattr(hypergraph, "_indices", None)
                if (
                    isinstance(indices, dict)
                    and tenant_id in indices
                    and getattr(indices[tenant_id], "hydrated", False)
                ):
                    hg_hits = self._run_hypergraph_ppr_sync(
                        hypergraph,
                        tenant_id,
                        clause_text,
                        seed_entities,
                        top_k=top_k,
                        prompt_anchors=prompt_anchors,
                    )
                else:
                    ep_hits, _ = await hypergraph.spreading_activation(
                        tenant_id,
                        clause_text,
                        seed_entities=seed_entities,
                        top_k_episodes=top_k,
                    )
                    hg_hits = [(str(ep_id), float(sc)) for ep_id, sc in (ep_hits or [])]
            except Exception as exc:
                _logger.debug("subconscious_hypergraph_failed", error=str(exc))

        pathway_scores, resolved_entries, resolved_embeddings, noise_baseline = (
            self._run_cpu_pathways(
                tenant_id=tenant_id,
                index=index,
                clause_text=clause_text,
                q_vec=q_vec,
                vec_pathway=vec_pathway,
                associative_adapter=associative_adapter,
                hg_hits=hg_hits,
                namespace=namespace,
                top_k=top_k,
                prompt_anchors=prompt_anchors,
            )
        )
        return self._finalize_envelope(
            probe_id=probe_id,
            start_tok_idx=start_tok_idx,
            end_tok_idx=end_tok_idx,
            clause_text=clause_text,
            top_k=top_k,
            t0=t0,
            pathway_scores=pathway_scores,
            resolved_entries=resolved_entries,
            resolved_embeddings=resolved_embeddings,
            noise_baseline=noise_baseline,
        )
