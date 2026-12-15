"""DMN Mind-Wandering: bipartite sampling, null-first synthesis, and anti-apophenia validation."""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..utils.logging_config import get_logger
from ..utils.similarity import cosine_similarity
from .activity_tracker import SaliencePreemptionToken

logger = get_logger(__name__)

_ALLOWED_EPISODIC_TYPES = frozenset(
    {
        "episodic_event",
        "preference",
        "observation",
        "task",
        "task_state",
        "constraint",
        "hypothesis",
        "gotcha",
    }
)
_EXCLUDED_EPISTEMIC = frozenset({"pending", "unverified", "quarantined"})
_EXCLUDED_COMMIT = frozenset({"simulated", "expired_intention"})
_EXCLUDED_TIERS = frozenset({"chapter_gist", "dmn_self"})

_ALLOWED_VERDICTS = frozenset(
    {
        "prospective_trigger",
        "unfinished_task",
        "recurring_pattern",
        "contradiction_candidate",
    }
)
_ALLOWED_URGENCIES = frozenset({"low", "medium", "high"})
_BOILERPLATE_PHRASES = (
    "both memories",
    "unrelated",
    "no connection",
    "might possibly",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "should",
        "so",
        "some",
        "such",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_NULL_FIRST_SYSTEM_PROMPT = (
    "You are an associative memory synthesis module running during idle Default Mode Network "
    "(DMN) consolidation.\n"
    "Most juxtaposed memory pairs (~80%) have NO genuine causal interaction, hidden "
    "contradiction, recurring pattern, or actionable dependency. Default to "
    '"verdict": "none". Only emit a non-none verdict when BOTH memories provide concrete, '
    "verifiable evidence documented by exact verbatim substrings "
    "(evidence_quote_a, evidence_quote_b).\n"
    "Respond ONLY with valid JSON containing an 'analyses' array."
)


def _normalize_dt(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _content_tokens(text: str, *, min_len: int = 2) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall((text or "").lower())
        if len(tok) >= min_len and tok not in _STOPWORDS
    }


def _all_tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return max(0.0, min(1.0, v))


def compute_pair_hash(id_a: str, id_b: str) -> str:
    """Compute canonical order-independent SHA-256 prefix for a node pair."""
    lo, hi = (id_a, id_b) if id_a <= id_b else (id_b, id_a)
    return hashlib.sha256(f"{lo}|{hi}".encode()).hexdigest()[:32]


def is_record_eligible(record: Any, *, now: datetime | None = None) -> bool:
    """Return True if an episodic/semantic memory record passes DMN pre-filters."""
    ref_now = _normalize_dt(now) or datetime.now(UTC)
    status = getattr(record, "status", "active")
    status_val = str(getattr(status, "value", status)).lower()
    if status_val != "active":
        return False

    valid_to = _normalize_dt(getattr(record, "valid_to", None))
    if valid_to is not None and valid_to <= ref_now:
        return False

    text = str(getattr(record, "text", "") or "").strip()
    if not text:
        return False

    meta = getattr(record, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}

    if meta.get("source_trust") == "untrusted_external":
        return False
    if str(meta.get("epistemic_state") or "").lower() in _EXCLUDED_EPISTEMIC:
        return False
    if str(meta.get("commit_status") or "").lower() in _EXCLUDED_COMMIT:
        return False
    if meta.get("evidence_class") == "ACK_ONLY":
        return False
    if meta.get("tombstone_hidden"):
        return False
    if meta.get("caveat_superseded_by"):
        return False
    if (
        meta.get("proustian_cue_pointer")
        or meta.get("is_prospective_index")
        or meta.get("dmn_prospective")
        or meta.get("prospective_implication")
    ):
        return False
    return str(meta.get("conway_tier") or "").lower() not in _EXCLUDED_TIERS


def _extract_record_entities(record: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        s = str(val or "").strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    for ent in getattr(record, "entities", None) or []:
        if isinstance(ent, dict):
            _add(ent.get("normalized") or ent.get("text"))
        else:
            _add(getattr(ent, "normalized", None) or getattr(ent, "text", None))

    for rel in getattr(record, "relations", None) or []:
        if isinstance(rel, dict):
            _add(rel.get("subject"))
            _add(rel.get("object"))
        else:
            _add(getattr(rel, "subject", None))
            _add(getattr(rel, "object", None))

    meta = getattr(record, "metadata", None)
    if isinstance(meta, dict):
        for item in meta.get("entities") or []:
            if isinstance(item, dict):
                _add(item.get("normalized") or item.get("text"))
            else:
                _add(item)
    return out


def _compute_record_salience(record: Any) -> float:
    meta = getattr(record, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
    importance = _clamp01(getattr(record, "importance", 0.5), 0.5)

    somatic_raw = meta.get("somatic_arousal")
    if somatic_raw is None:
        somatic_raw = meta.get("arousal")
    if somatic_raw is None and isinstance(meta.get("somatic"), dict):
        somatic_raw = meta["somatic"].get("arousal")
    somatic_arousal = _clamp01(somatic_raw, 0.0)

    rpe_raw = meta.get("rpe_surprise")
    if rpe_raw is None:
        rpe_raw = meta.get("surprise")
    rpe_surprise = _clamp01(rpe_raw, 0.0)

    n_entities = len(getattr(record, "entities", None) or [])
    n_relations = len(getattr(record, "relations", None) or [])
    unlinked_bonus = 1.0 / (1.0 + n_entities + n_relations)

    return 0.40 * importance + 0.25 * somatic_arousal + 0.20 * rpe_surprise + 0.15 * unlinked_bonus


@dataclass
class MemoryNode:
    """Normalized memory unit used in bipartite DMN association sampling."""

    node_id: str
    source_kind: str  # "episode" | "fact" | "engram"
    text: str
    namespace: str = ""
    embedding: list[float] | None = None
    timestamp: datetime | None = None
    source_session_id: str | None = None
    entities: list[str] = field(default_factory=list)
    relations: list[tuple[str, str]] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    salience: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryPair:
    """A candidate (Partition A, Partition B) memory pair for DMN synthesis."""

    node_a: MemoryNode
    node_b: MemoryNode
    pair_hash: str
    pairing_strategy: str  # "goldilocks_cosine" | "two_hop_bridge" | "random_serendipity"
    cosine_sim: float | None = None
    bridge_entities: list[str] = field(default_factory=list)


@dataclass
class SynthesizedInsight:
    """Validated non-none associative synthesis emitted by DMNMindWanderer."""

    pair: MemoryPair
    verdict: str
    confidence: float
    urgency: str
    evidence_quote_a: str
    evidence_quote_b: str
    shared_mechanism: str
    condition_cue: str
    insight_summary: str
    source_episode_ids: list[str] = field(default_factory=list)


@dataclass
class MindWanderResult:
    """Outcome of a mind-wandering synthesis pass."""

    insights: list[SynthesizedInsight] = field(default_factory=list)
    evaluated_pairs: list[tuple[str, str]] = field(default_factory=list)
    rejected_reasons: list[str] = field(default_factory=list)
    llm_calls: int = 0
    tokens_used: int = 0


class BipartiteMemorySampler:
    """Samples high-value distant associative pairs using a 70/20/10 bipartite strategy."""

    def __init__(
        self,
        *,
        goldilocks_min_cos: float = 0.12,
        goldilocks_max_cos: float = 0.48,
        hub_max_doc_freq_ratio: float = 0.40,
        seed: int | None = None,
    ) -> None:
        self.goldilocks_min_cos = goldilocks_min_cos
        self.goldilocks_max_cos = goldilocks_max_cos
        self.hub_max_doc_freq_ratio = hub_max_doc_freq_ratio
        self._rng = random.Random(seed)

    @staticmethod
    def _record_to_node(record: Any) -> MemoryNode:
        ts = _normalize_dt(
            getattr(record, "timestamp", None) or getattr(record, "written_at", None)
        )
        rels: list[tuple[str, str]] = []
        for rel in getattr(record, "relations", None) or []:
            if isinstance(rel, dict):
                s, o = str(rel.get("subject") or "").lower(), str(rel.get("object") or "").lower()
            else:
                s = str(getattr(rel, "subject", "") or "").lower()
                o = str(getattr(rel, "object", "") or "").lower()
            if s and o and s != o:
                rels.append((s, o))

        rid = str(getattr(record, "id", ""))
        emb = getattr(record, "embedding", None)
        meta = getattr(record, "metadata", None)
        return MemoryNode(
            node_id=rid,
            source_kind="episode",
            text=str(getattr(record, "text", "") or "").strip(),
            namespace=str(getattr(record, "namespace", None) or ""),
            embedding=list(emb) if emb else None,
            timestamp=ts,
            source_session_id=getattr(record, "source_session_id", None),
            entities=_extract_record_entities(record),
            relations=rels,
            evidence_ids=[rid] if rid else [],
            salience=_compute_record_salience(record),
            metadata=dict(meta) if isinstance(meta, dict) else {},
        )

    @staticmethod
    def _fact_to_node(fact: Any, *, now: datetime) -> MemoryNode | None:
        if getattr(fact, "is_current", True) is False:
            return None
        valid_to = _normalize_dt(getattr(fact, "valid_to", None))
        if valid_to is not None and valid_to <= now:
            return None
        key = str(getattr(fact, "key", "") or "").strip()
        value = getattr(fact, "value", "")
        text = f"Fact [{key}]: {value}".strip() if key else f"Fact: {value}".strip()
        if not text:
            return None
        subject = str(getattr(fact, "subject", "") or "").strip().lower()
        entities = [subject] if subject else []
        fid = str(getattr(fact, "id", key))
        emb = getattr(fact, "embedding", None)
        return MemoryNode(
            node_id=f"fact:{fid}",
            source_kind="fact",
            text=text,
            namespace=str(getattr(fact, "namespace", None) or ""),
            embedding=list(emb) if emb else None,
            timestamp=_normalize_dt(
                getattr(fact, "updated_at", None) or getattr(fact, "created_at", None)
            ),
            entities=entities,
            evidence_ids=[str(eid) for eid in (getattr(fact, "evidence_ids", None) or [])],
            salience=_clamp01(getattr(fact, "confidence", 0.8), 0.8),
        )

    @staticmethod
    def _engram_to_node(engram: Any) -> MemoryNode | None:
        summary = str(
            getattr(engram, "summary", None) or getattr(engram, "event_summary", "") or ""
        ).strip()
        if not summary:
            return None
        eid = str(getattr(engram, "id", None) or getattr(engram, "engram_key", ""))
        ents: list[str] = []
        seen: set[str] = set()
        for raw in list(getattr(engram, "actors", None) or []) + list(
            getattr(engram, "entities", None) or []
        ):
            s = str(raw or "").strip().lower()
            if s and s not in seen:
                seen.add(s)
                ents.append(s)
        emb = getattr(engram, "embedding", None)
        return MemoryNode(
            node_id=f"engram:{eid}",
            source_kind="engram",
            text=f"Event: {summary}",
            namespace=str(getattr(engram, "namespace", None) or ""),
            embedding=list(emb) if emb else None,
            entities=ents,
            evidence_ids=[str(x) for x in (getattr(engram, "episode_ids", None) or [])],
            salience=_clamp01(getattr(engram, "confidence", 0.85), 0.85),
        )

    @staticmethod
    def _compute_non_hub_entities(
        nodes: list[MemoryNode], *, max_ratio: float
    ) -> dict[str, set[str]]:
        if not nodes:
            return {}
        df: Counter[str] = Counter()
        raw_sets: dict[str, set[str]] = {}
        for node in nodes:
            ents = {e.strip().lower() for e in node.entities if e and e.strip()}
            raw_sets[node.node_id] = ents
            for ent in ents:
                df[ent] += 1

        n_nodes = len(nodes)
        hubs = {ent for ent, count in df.items() if n_nodes >= 3 and (count / n_nodes) > max_ratio}
        return {nid: ents - hubs for nid, ents in raw_sets.items()}

    def _find_two_hop_bridge(
        self,
        node_a: MemoryNode,
        node_b: MemoryNode,
        *,
        non_hub_entities: dict[str, set[str]],
        entity_to_nodes: dict[str, set[str]],
        rel_adj: dict[str, set[str]],
        node_ns: dict[str, str],
    ) -> list[str]:
        ents_a = non_hub_entities.get(node_a.node_id, set())
        ents_b = non_hub_entities.get(node_b.node_id, set())
        if not ents_a or not ents_b or (ents_a & ents_b):
            return []

        bridges: list[str] = []
        # 2-hop via shared intermediate memory node M
        for ea in ents_a:
            for mid_id in entity_to_nodes.get(ea, ()):
                if mid_id == node_a.node_id or mid_id == node_b.node_id:
                    continue
                if node_ns.get(mid_id, "") != node_a.namespace:
                    continue
                ents_m = non_hub_entities.get(mid_id, set())
                shared_b = ents_m & ents_b
                if shared_b:
                    bridges.append(ea)
                    bridges.extend(sorted(shared_b))
                    return list(dict.fromkeys(bridges))

        # 2-hop via direct entity-relation edge between ea and eb
        for ea in ents_a:
            neighbors = rel_adj.get(ea, set())
            hit = neighbors & ents_b
            if hit:
                return [ea, *sorted(hit)]
        return []

    @staticmethod
    def _allocate_quotas(max_pairs: int, *, include_random: bool) -> tuple[int, int, int]:
        if max_pairs <= 0:
            return 0, 0, 0
        if not include_random:
            n_gold = round(max_pairs * (0.70 / 0.90))
            n_two = max(0, max_pairs - n_gold)
            return n_gold, n_two, 0
        n_gold = round(max_pairs * 0.70)
        n_two = round(max_pairs * 0.20)
        n_rand = max(0, max_pairs - n_gold - n_two)
        if max_pairs >= 5 and n_rand == 0 and n_gold > 1:
            n_gold -= 1
            n_rand = 1
        return n_gold, n_two, n_rand

    def sample_pairs(
        self,
        records: list[Any],
        *,
        facts: list[Any] | None = None,
        engrams: list[Any] | None = None,
        sampled_pair_hashes: set[str] | None = None,
        max_pairs: int = 10,
        now: datetime | None = None,
        include_random: bool = True,
    ) -> list[MemoryPair]:
        """Sample up to ``max_pairs`` distant associative pairs with 70/20/10 mix."""
        if max_pairs <= 0:
            return []
        ref_now = _normalize_dt(now) or datetime.now(UTC)
        seen_hashes = set(sampled_pair_hashes or set())

        eligible_episodes: list[MemoryNode] = []
        for rec in records:
            if not is_record_eligible(rec, now=ref_now):
                continue
            rtype = str(
                getattr(getattr(rec, "type", ""), "value", getattr(rec, "type", ""))
            ).lower()
            if rtype and rtype not in _ALLOWED_EPISODIC_TYPES:
                continue
            eligible_episodes.append(self._record_to_node(rec))

        if not eligible_episodes:
            return []

        # Sort Partition A by salience + recency
        epoch_zero = datetime(1970, 1, 1, tzinfo=UTC)
        max_ts = max((n.timestamp or epoch_zero for n in eligible_episodes), default=epoch_zero)

        def _recency_score(node: MemoryNode) -> float:
            if node.timestamp is None:
                return 0.0
            age_days = max(0.0, (max_ts - node.timestamp).total_seconds() / 86400.0)
            return 1.0 / (1.0 + age_days / 7.0)

        part_a = sorted(
            eligible_episodes,
            key=lambda n: (n.salience + 0.10 * _recency_score(n), n.timestamp or epoch_zero),
            reverse=True,
        )[: max(4, max_pairs * 2)]

        # Partition B: older episodes + Neocortical facts + HyperedgeEngrams
        older_episodes = sorted(
            eligible_episodes,
            key=lambda n: n.timestamp or epoch_zero,
        )
        part_b: list[MemoryNode] = list(older_episodes)
        for fact in facts or []:
            fnode = self._fact_to_node(fact, now=ref_now)
            if fnode is not None:
                part_b.append(fnode)
        for engram in engrams or []:
            enode = self._engram_to_node(engram)
            if enode is not None:
                part_b.append(enode)

        all_nodes_by_id: dict[str, MemoryNode] = {}
        for node in part_a + part_b:
            all_nodes_by_id[node.node_id] = node
        all_nodes = list(all_nodes_by_id.values())

        non_hub_entities = self._compute_non_hub_entities(
            all_nodes, max_ratio=self.hub_max_doc_freq_ratio
        )
        entity_to_nodes: dict[str, set[str]] = defaultdict(set)
        rel_adj: dict[str, set[str]] = defaultdict(set)
        node_ns = {n.node_id: n.namespace for n in all_nodes}
        for n in all_nodes:
            for ent in non_hub_entities.get(n.node_id, ()):
                entity_to_nodes[ent].add(n.node_id)
            for subj, obj in n.relations:
                if subj in non_hub_entities.get(n.node_id, set()) or obj in non_hub_entities.get(
                    n.node_id, set()
                ):
                    rel_adj[subj].add(obj)
                    rel_adj[obj].add(subj)

        # Build deduplicated candidate pairs
        goldilocks_candidates: list[tuple[float, MemoryPair]] = []
        two_hop_candidates: list[tuple[float, MemoryPair]] = []
        remaining_candidates: list[MemoryPair] = []
        seen_candidate_hashes: set[str] = set()

        for na in part_a:
            for nb in part_b:
                if na.node_id == nb.node_id:
                    continue
                if na.namespace != nb.namespace:
                    continue
                phash = compute_pair_hash(na.node_id, nb.node_id)
                if phash in seen_hashes or phash in seen_candidate_hashes:
                    continue
                seen_candidate_hashes.add(phash)

                diff_session_bonus = (
                    0.05
                    if (
                        na.source_session_id
                        and nb.source_session_id
                        and na.source_session_id != nb.source_session_id
                    )
                    else 0.0
                )
                cos: float | None = None
                if na.embedding and nb.embedding and len(na.embedding) == len(nb.embedding):
                    cos = cosine_similarity(na.embedding, nb.embedding)

                if cos is not None and self.goldilocks_min_cos <= cos <= self.goldilocks_max_cos:
                    band_mid = 0.5 * (self.goldilocks_min_cos + self.goldilocks_max_cos)
                    score = (
                        0.5 * (na.salience + nb.salience)
                        - 0.4 * abs(cos - band_mid)
                        + diff_session_bonus
                    )
                    goldilocks_candidates.append(
                        (
                            score,
                            MemoryPair(
                                node_a=na,
                                node_b=nb,
                                pair_hash=phash,
                                pairing_strategy="goldilocks_cosine",
                                cosine_sim=cos,
                            ),
                        )
                    )
                    continue

                bridges = self._find_two_hop_bridge(
                    na,
                    nb,
                    non_hub_entities=non_hub_entities,
                    entity_to_nodes=entity_to_nodes,
                    rel_adj=rel_adj,
                    node_ns=node_ns,
                )
                if bridges:
                    score = 0.5 * (na.salience + nb.salience) + diff_session_bonus
                    two_hop_candidates.append(
                        (
                            score,
                            MemoryPair(
                                node_a=na,
                                node_b=nb,
                                pair_hash=phash,
                                pairing_strategy="two_hop_bridge",
                                cosine_sim=cos,
                                bridge_entities=bridges,
                            ),
                        )
                    )
                    continue

                remaining_candidates.append(
                    MemoryPair(
                        node_a=na,
                        node_b=nb,
                        pair_hash=phash,
                        pairing_strategy="random_serendipity",
                        cosine_sim=cos,
                    )
                )

        goldilocks_candidates.sort(key=lambda item: item[0], reverse=True)
        two_hop_candidates.sort(key=lambda item: item[0], reverse=True)

        n_gold, n_two, n_rand = self._allocate_quotas(max_pairs, include_random=include_random)

        selected: list[MemoryPair] = []
        used_hashes: set[str] = set()

        for _sc, pair in goldilocks_candidates[:n_gold]:
            selected.append(pair)
            used_hashes.add(pair.pair_hash)

        for _sc, pair in two_hop_candidates:
            if len([p for p in selected if p.pairing_strategy == "two_hop_bridge"]) >= n_two:
                break
            if pair.pair_hash not in used_hashes:
                selected.append(pair)
                used_hashes.add(pair.pair_hash)

        # If Goldilocks fell short (e.g. records lack embeddings), allow extra 2-hop bridges
        if len(selected) < (n_gold + n_two):
            for _sc, pair in two_hop_candidates:
                if len(selected) >= (n_gold + n_two):
                    break
                if pair.pair_hash not in used_hashes:
                    selected.append(pair)
                    used_hashes.add(pair.pair_hash)

        if include_random and n_rand > 0 and len(selected) < max_pairs:
            pool = [p for p in remaining_candidates if p.pair_hash not in used_hashes]
            take = min(n_rand, max_pairs - len(selected), len(pool))
            if take > 0:
                for pair in self._rng.sample(pool, take):
                    selected.append(pair)
                    used_hashes.add(pair.pair_hash)

        # Backfill unfilled quota slots on small/sparse stores so cross-session collisions
        # outside the Goldilocks band are still explored up to max_pairs.
        if len(selected) < max_pairs:
            for _sc, pair in goldilocks_candidates:
                if len(selected) >= max_pairs:
                    break
                if pair.pair_hash not in used_hashes:
                    selected.append(pair)
                    used_hashes.add(pair.pair_hash)

        if include_random and len(selected) < max_pairs:
            leftover = [p for p in remaining_candidates if p.pair_hash not in used_hashes]
            leftover.sort(
                key=lambda p: (
                    1
                    if (
                        p.node_a.source_session_id
                        and p.node_b.source_session_id
                        and p.node_a.source_session_id != p.node_b.source_session_id
                    )
                    else 0,
                    len(
                        non_hub_entities.get(p.node_a.node_id, set())
                        & non_hub_entities.get(p.node_b.node_id, set())
                    ),
                    p.node_a.salience + p.node_b.salience,
                ),
                reverse=True,
            )
            for pair in leftover[: max_pairs - len(selected)]:
                selected.append(pair)
                used_hashes.add(pair.pair_hash)

        return selected[:max_pairs]


class AntiApopheniaValidator:
    """Deterministic guard rejecting hallucinated quotes, circular cues, and weak filler."""

    @staticmethod
    def _quote_is_grounded(quote: str, source_text: str) -> bool:
        q = quote.strip()
        if len(q) < 8:
            return False
        if q.lower() in source_text.lower():
            return True
        q_tokens = _content_tokens(q, min_len=2)
        if not q_tokens:
            return False
        src_tokens = _content_tokens(source_text, min_len=2)
        overlap = len(q_tokens & src_tokens) / len(q_tokens)
        return overlap >= 0.75

    def validate(
        self,
        item: dict[str, Any],
        pair: MemoryPair,
        *,
        min_confidence: float = 0.68,
        random_serendipity_min_confidence: float = 0.78,
    ) -> tuple[bool, str | None]:
        """Validate a single LLM synthesis item against the paired source texts."""
        verdict = str(item.get("verdict") or "none").strip()
        if verdict == "none" or verdict not in _ALLOWED_VERDICTS:
            return False, f"verdict_rejected:{verdict}"

        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            return False, "invalid_confidence"

        eff_threshold = (
            max(min_confidence, random_serendipity_min_confidence)
            if pair.pairing_strategy == "random_serendipity"
            else min_confidence
        )
        if confidence < eff_threshold:
            return False, f"low_confidence:{confidence:.2f}<{eff_threshold:.2f}"

        quote_a = str(item.get("evidence_quote_a") or "").strip()
        quote_b = str(item.get("evidence_quote_b") or "").strip()
        if not self._quote_is_grounded(quote_a, pair.node_a.text):
            return False, "ungrounded_quote_a"
        if not self._quote_is_grounded(quote_b, pair.node_b.text):
            return False, "ungrounded_quote_b"

        insight_summary = str(item.get("insight_summary") or "").strip()
        shared_mechanism = str(item.get("shared_mechanism") or "").strip()
        if len(insight_summary) < 15:
            return False, "insight_too_short"

        combined_lower = f"{insight_summary} {shared_mechanism}".lower()
        for phrase in _BOILERPLATE_PHRASES:
            if phrase in combined_lower:
                return False, f"boilerplate:{phrase}"

        src_content = _content_tokens(pair.node_a.text, min_len=3) | _content_tokens(
            pair.node_b.text, min_len=3
        )
        insight_content = _content_tokens(f"{insight_summary} {shared_mechanism}", min_len=3)
        if src_content and not (src_content & insight_content):
            return False, "no_source_anchor_tokens"

        condition_cue = str(item.get("condition_cue") or "").strip()
        if verdict in {"prospective_trigger", "unfinished_task"}:
            cue_words = condition_cue.split()
            if len(cue_words) < 2 or len(cue_words) > 20:
                return False, "invalid_condition_cue_length"

        if condition_cue:
            cue_toks = _all_tokens(condition_cue)
            ins_toks = _all_tokens(insight_summary)
            if cue_toks and ins_toks:
                union = len(cue_toks | ins_toks)
                jacc = len(cue_toks & ins_toks) / union if union else 0.0
                if jacc >= 0.65:
                    return False, f"circular_condition_cue:{jacc:.2f}"

        return True, None


class DMNMindWanderer:
    """Runs null-first associative synthesis over bipartite memory pairs."""

    def __init__(
        self,
        llm_client: Any | None = None,
        *,
        sampler: BipartiteMemorySampler | None = None,
        validator: AntiApopheniaValidator | None = None,
        min_synthesis_confidence: float = 0.68,
        random_serendipity_min_confidence: float = 0.78,
        batch_size: int = 4,
        max_llm_calls_per_cycle: int = 4,
    ) -> None:
        self.llm_client = llm_client
        self.sampler = sampler or BipartiteMemorySampler()
        self.validator = validator or AntiApopheniaValidator()
        self.min_synthesis_confidence = float(min_synthesis_confidence)
        self.random_serendipity_min_confidence = float(random_serendipity_min_confidence)
        self.batch_size = min(4, max(1, int(batch_size)))
        self.max_llm_calls_per_cycle = max(1, int(max_llm_calls_per_cycle))

    @staticmethod
    def build_synthesis_prompt(pairs: list[MemoryPair]) -> str:
        """Build the null-first batched JSON synthesis prompt for 1-4 memory pairs."""
        lines = [
            _NULL_FIRST_SYSTEM_PROMPT,
            "",
            "Evaluate each numbered memory pair independently.",
            "Allowed verdicts: none, prospective_trigger, unfinished_task, "
            "recurring_pattern, contradiction_candidate.",
            "For each pair return an object with:",
            "- pair_index (int)",
            "- verdict (string)",
            "- confidence (float 0.0..1.0)",
            '- urgency ("low" | "medium" | "high")',
            "- evidence_quote_a (exact verbatim substring from Memory A, >= 8 chars)",
            "- evidence_quote_b (exact verbatim substring from Memory B, >= 8 chars)",
            "- shared_mechanism (concise mechanism linking A and B)",
            "- condition_cue (future topic X, 3-14 words, required for prospective_trigger / "
            "unfinished_task)",
            "- insight_summary (declarative insight Y, <= 220 chars)",
            "",
            'Return JSON: {"analyses": [...]}',
            "",
            "Memory Pairs:",
        ]
        for idx, pair in enumerate(pairs):
            lines.append(
                f"[{idx}] strategy={pair.pairing_strategy}\n"
                f"  Memory A ({pair.node_a.source_kind}): {pair.node_a.text}\n"
                f"  Memory B ({pair.node_b.source_kind}): {pair.node_b.text}"
            )
        return "\n".join(lines)

    @staticmethod
    def _extract_analyses(raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict):
            for key in ("analyses", "results", "items", "pairs"):
                val = raw.get(key)
                if isinstance(val, list):
                    return [x for x in val if isinstance(x, dict)]
            if "verdict" in raw:
                return [raw]
        return []

    async def wander(
        self,
        tenant_id: str,
        pairs: list[MemoryPair],
        *,
        preemption_token: SaliencePreemptionToken | None = None,
        use_llm: bool = True,
        batch_size: int | None = None,
        max_llm_calls: int | None = None,
    ) -> MindWanderResult:
        """Synthesize insights across ``pairs`` with preemption and anti-apophenia gates."""
        result = MindWanderResult()
        if not pairs or not use_llm or self.llm_client is None:
            return result

        eff_batch = min(4, max(1, batch_size if batch_size is not None else self.batch_size))
        eff_max_calls = max(
            1, max_llm_calls if max_llm_calls is not None else self.max_llm_calls_per_cycle
        )

        for start in range(0, len(pairs), eff_batch):
            if result.llm_calls >= eff_max_calls:
                break
            if preemption_token is not None:
                preemption_token.raise_if_preempted()

            batch = pairs[start : start + eff_batch]
            prompt = self.build_synthesis_prompt(batch)
            coro = self.llm_client.complete_json(prompt, temperature=0.0, max_tokens=1600)
            if preemption_token is not None:
                raw_resp = await preemption_token.run_preemptible(coro)
            else:
                raw_resp = await coro

            result.llm_calls += 1
            result.tokens_used += max(1, len(prompt) // 4) + max(1, len(str(raw_resp)) // 4)

            analyses = self._extract_analyses(raw_resp)
            by_idx: dict[int, dict[str, Any]] = {}
            for pos, item in enumerate(analyses):
                try:
                    pidx = int(item.get("pair_index", pos))
                except (TypeError, ValueError):
                    pidx = pos
                if 0 <= pidx < len(batch):
                    by_idx[pidx] = item

            for idx, pair in enumerate(batch):
                matched = by_idx.get(idx)
                if matched is None:
                    result.evaluated_pairs.append((pair.pair_hash, "none"))
                    continue

                ok, reason = self.validator.validate(
                    matched,
                    pair,
                    min_confidence=self.min_synthesis_confidence,
                    random_serendipity_min_confidence=self.random_serendipity_min_confidence,
                )
                if not ok:
                    result.evaluated_pairs.append((pair.pair_hash, "none"))
                    if reason:
                        result.rejected_reasons.append(reason)
                    continue

                verdict = str(matched["verdict"]).strip()
                urgency = str(matched.get("urgency") or "low").strip().lower()
                if urgency not in _ALLOWED_URGENCIES:
                    urgency = "low"
                insight_summary = str(matched.get("insight_summary") or "").strip()[:220]
                condition_cue = str(matched.get("condition_cue") or "").strip()
                shared_mechanism = str(matched.get("shared_mechanism") or "").strip()
                source_ids = list(
                    dict.fromkeys(pair.node_a.evidence_ids + pair.node_b.evidence_ids)
                )

                result.evaluated_pairs.append((pair.pair_hash, verdict))
                result.insights.append(
                    SynthesizedInsight(
                        pair=pair,
                        verdict=verdict,
                        confidence=float(matched["confidence"]),
                        urgency=urgency,
                        evidence_quote_a=str(matched.get("evidence_quote_a") or "").strip(),
                        evidence_quote_b=str(matched.get("evidence_quote_b") or "").strip(),
                        shared_mechanism=shared_mechanism,
                        condition_cue=condition_cue,
                        insight_summary=insight_summary,
                        source_episode_ids=source_ids,
                    )
                )

        logger.debug(
            "dmn_mind_wander_complete",
            tenant_id=tenant_id,
            pairs_in=len(pairs),
            evaluated=len(result.evaluated_pairs),
            insights=len(result.insights),
            llm_calls=result.llm_calls,
        )
        return result


__all__ = [
    "AntiApopheniaValidator",
    "BipartiteMemorySampler",
    "DMNMindWanderer",
    "MemoryNode",
    "MemoryPair",
    "MindWanderResult",
    "SynthesizedInsight",
    "compute_pair_hash",
    "is_record_eligible",
]
