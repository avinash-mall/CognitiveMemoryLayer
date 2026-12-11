"""Reranker for retrieved memories."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..core.enums import MemoryType
from ..core.schemas import RetrievedMemory
from ..utils.retention import retention
from ..utils.similarity import jaccard, word_set

try:
    from ..consolidation.epistemic_fidelity import (
        MTT_EPISTEMIC_TOKENS as _MTT_EPISTEMIC_TOKENS,
    )
except ImportError:
    _MTT_EPISTEMIC_TOKENS = frozenset(
        {
            "not",
            "no",
            "never",
            "neither",
            "nor",
            "none",
            "without",
            "cannot",
            "cant",
            "wont",
            "dont",
            "doesnt",
            "didnt",
            "isnt",
            "arent",
            "wasnt",
            "werent",
            "shouldnt",
            "wouldnt",
            "couldnt",
            "mustnt",
            "hold",
            "holds",
            "held",
            "veto",
            "vetoed",
            "block",
            "blocked",
            "forbid",
            "forbidden",
            "prohibit",
            "prohibited",
            "ban",
            "banned",
            "refuse",
            "refused",
            "reject",
            "rejected",
            "deny",
            "denied",
            "defer",
            "deferred",
            "postpone",
            "postponed",
            "revisit",
            "pause",
            "paused",
            "freeze",
            "frozen",
            "cancel",
            "cancelled",
            "canceled",
            "revoke",
            "revoked",
            "suspend",
            "suspended",
            "abort",
            "aborted",
            "unless",
            "until",
            "except",
            "only",
            "might",
            "maybe",
            "perhaps",
            "possibly",
            "uncertain",
            "unsure",
            "unconfirmed",
            "unverified",
            "pending",
            "tentative",
            "provisional",
            "disputed",
            "contested",
            "disagree",
            "disagreed",
            "objection",
            "caveat",
            "warning",
            "caution",
        }
    )

# Recency weights by memory type stability
_STABLE_TYPES = {MemoryType.CONSTRAINT, MemoryType.GOTCHA}
_STABLE_CONSTRAINT_TYPES = {"value", "policy", "identity", "causal", "gotcha"}
_SEMI_STABLE_CONSTRAINT_TYPES = {"state", "goal"}
_MTT_TEMPORAL_TOKENS = frozenset(
    {
        "weekend",
        "weekends",
        "ago",
        "yesterday",
        "morning",
        "evening",
        "tonight",
        "before",
        "after",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    }
)
_MTT_STOPWORDS = frozenset(
    {
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "they",
        "them",
        "it",
        "its",
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "from",
        "by",
        "as",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "did",
        "does",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "so",
        "very",
        "just",
        "really",
        "also",
    }
)


@dataclass
class RerankerConfig:
    """Reranker configuration."""

    relevance_weight: float = 0.5
    recency_weight: float = 0.1  # BUG-04: reduced from 0.2 to limit recency bias
    confidence_weight: float = 0.2
    diversity_weight: float = 0.1
    diversity_threshold: float = 0.8
    max_results: int = 20
    # Fraction of its own score a consolidated episode loses when the gist fact it
    # was folded into is also in the result set. Demotion, not exclusion.
    consolidated_penalty: float = 0.4


class MemoryReranker:
    """Reranks retrieved memories by relevance, recency, confidence, and diversity."""

    def __init__(self, config: RerankerConfig | None = None):
        self.config = config or RerankerConfig()

    async def rerank(
        self,
        memories: list[RetrievedMemory],
        query: str,
        max_results: int | None = None,
        *,
        ce_temperature: float = 1.0,
        skip_cross_encoder: bool = False,
    ) -> list[RetrievedMemory]:
        """Rerank memories by combined score, Cross-Encoder discrimination, and diversity."""
        ranked, _ = await self.rerank_with_breakdown(
            memories,
            query,
            max_results=max_results,
            ce_temperature=ce_temperature,
            skip_cross_encoder=skip_cross_encoder,
        )
        return ranked

    async def rerank_with_breakdown(
        self,
        memories: list[RetrievedMemory],
        query: str,
        max_results: int | None = None,
        *,
        ce_temperature: float = 1.0,
        skip_cross_encoder: bool = False,
    ) -> tuple[list[RetrievedMemory], list[dict[str, Any]]]:
        """Rerank memories and return score breakdowns for explain mode."""
        if not memories:
            return [], []
        max_results = max_results or self.config.max_results

        word_sets = {i: word_set(mem.record.text) for i, mem in enumerate(memories)}
        breakdowns = {
            i: self._score_components(mem, memories, word_sets, i, query=query)
            for i, mem in enumerate(memories)
        }
        base_scores = {i: breakdowns[i]["base_score"] for i in breakdowns}

        # Prefrontal / Perirhinal Cross-Encoder discrimination over top-64 candidates
        if query and query.strip() and not skip_cross_encoder:
            try:
                from ..core.config import get_settings

                s = get_settings()
                ce_enabled = bool(getattr(s.features, "cross_encoder_enabled", True))
                ce_weight = float(getattr(s.retrieval, "cross_encoder_weight", 0.42))
            except Exception:
                ce_enabled = True
                ce_weight = 0.42

            if ce_enabled and ce_weight > 0.0:
                try:
                    import asyncio

                    from .cross_encoder import get_cross_encoder

                    ce_scorer = get_cross_encoder()
                    ce_scorer._ensure_loaded()
                    ce_cap = 40 if ce_scorer.device == "cpu" else 64
                    top_indices = sorted(
                        base_scores.keys(), key=lambda k: base_scores[k], reverse=True
                    )[:ce_cap]

                    def _format_ce_doc(m: RetrievedMemory) -> str:
                        rec = m.record
                        meta = rec.metadata or {}
                        said = (
                            rec.timestamp.strftime("%Y-%m-%d")
                            if hasattr(rec.timestamp, "strftime")
                            else ""
                        )
                        ev_disp = str(
                            meta.get("event_date_display") or meta.get("event_date") or ""
                        )[:72]
                        date_hdr = ""
                        if said and ev_disp and ev_disp != said:
                            date_hdr = f"[{said}, refers to {ev_disp}] "
                        elif said:
                            date_hdr = f"[{said}] "
                        spk = str(meta.get("speaker") or "").strip()
                        txt = rec.text or ""
                        spk_hdr = f"{spk}: " if spk and not txt.startswith(f"{spk}:") else ""
                        return f"{date_hdr}{spk_hdr}{txt}"

                    pair_texts = [_format_ce_doc(memories[i]) for i in top_indices]
                    ce_scores = await asyncio.to_thread(
                        ce_scorer.score_pairs,
                        query,
                        pair_texts,
                        temperature=ce_temperature,
                    )
                    eff_w = min(0.32, ce_weight)
                    for idx_pos, ce_prob in zip(top_indices, ce_scores, strict=False):
                        mem = memories[idx_pos]
                        meta = mem.record.metadata
                        if not isinstance(meta, dict):
                            meta = {}
                            mem.record.metadata = meta
                        ce_rounded = round(ce_prob, 4)
                        meta["_ce_score"] = ce_rounded
                        breakdowns[idx_pos]["cross_encoder"] = ce_rounded
                        blended = (1.0 - eff_w) * base_scores[idx_pos] + eff_w * ce_prob
                        if (
                            meta.get("_proustian_promoted")
                            or meta.get("_hyde_promoted")
                            or meta.get("_llm_selected")
                            or meta.get("_associative_boosted")
                            or mem.record.type in _STABLE_TYPES
                            or mem.retrieval_source in ("temporal_contiguity", "contiguity")
                        ):
                            # Protect indirect cues, stable constraints & contiguity neighbours from literal-match drop
                            base_scores[idx_pos] = max(base_scores[idx_pos], blended)
                        else:
                            # Soft floor so strong vector/BM25/PPR recall is re-ordered, never zeroed
                            base_scores[idx_pos] = max(0.72 * base_scores[idx_pos], blended)
                            if ce_prob > mem.relevance_score:
                                mem.relevance_score = round(
                                    0.55 * mem.relevance_score + 0.45 * ce_prob, 4
                                )
                except Exception:
                    pass

        # Calibrated constraint boost: preserves TestRerankerConstraintWeights ordering on
        # small/comparable sets while preventing off-topic [Value]/[State] turns from dominating
        # the top of every factual packet when both Cross-Encoder and associative relevance are low.
        for idx, mem in enumerate(memories):
            if mem.record.type in _STABLE_TYPES:
                meta_c = mem.record.metadata or {}
                is_promoted_c = bool(
                    meta_c.get("_proustian_promoted")
                    or meta_c.get("_hyde_promoted")
                    or meta_c.get("_llm_selected")
                    or meta_c.get("_associative_boosted")
                )
                ce_val = breakdowns[idx].get("cross_encoder")
                if not is_promoted_c and (
                    (
                        len(memories) > 6
                        and ce_val is not None
                        and ce_val < 0.10
                        and mem.relevance_score < 0.68
                    )
                    or (mem.retrieval_source == "constraints" and mem.relevance_score < 0.60)
                ):
                    boost = 0.0
                else:
                    boost = max(0.0, min(1.0, mem.relevance_score)) * 0.18
                breakdowns[idx]["constraint_boost"] = boost
                base_scores[idx] += boost

        # Consolidation is additive: migrating a cluster of episodes into a gist fact
        # leaves every source episode active and embedded, so a query can match both
        # halves and the packet carries the same content twice. Demote the source when
        # its gist is present in this same result set. Demote, not drop — detail that
        # survives only in the episode would otherwise become unreachable.
        gist_words_by_key: dict[str, frozenset[str]] = {}
        gist_idx_by_key: dict[str, int] = {}
        gist_meta_by_key: dict[str, dict[str, Any]] = {}
        gist_has_q_by_key: dict[str, bool] = {}
        for i_g, mem in enumerate(memories):
            if mem.retrieval_source in ("facts", "constraints") and mem.record.key:
                gist_words_by_key[mem.record.key] = word_sets.get(i_g, frozenset())
                gist_idx_by_key[mem.record.key] = i_g
                gist_meta_by_key[mem.record.key] = dict(mem.record.metadata or {})
                gist_has_q_by_key[mem.record.key] = "?" in (mem.record.text or "")

        if gist_words_by_key:
            q_ws = word_set(query) if query else frozenset()
            q_clean = {tok.strip(".,!?;:\"'()[]{}") for tok in q_ws} - {""}
            demoted_gists: set[int] = set()
            for idx, mem in enumerate(memories):
                ep_meta = mem.record.metadata or {}
                fact_key = ep_meta.get("consolidated_into_fact_key")
                if fact_key and fact_key in gist_words_by_key:
                    ep_ws = word_sets.get(idx, frozenset())
                    gist_ws = gist_words_by_key[fact_key]
                    gist_idx = gist_idx_by_key[fact_key]
                    gist_meta = gist_meta_by_key.get(fact_key, {})
                    gist_has_q = gist_has_q_by_key.get(fact_key, False)
                    # Multiple-Trace Complementary Shield: preserve verbatim source
                    # episodes carrying epistemic/deontic/anomaly signals, query-relevant
                    # tokens, temporal/numeric specificity, or >=4 extra content tokens.
                    ep_extra = ep_ws - gist_ws
                    ep_extra_clean = {tok.strip(".,!?;:\"'()[]{}") for tok in ep_extra} - {""}
                    ep_extra_norm = {
                        tok.replace("'", "").replace("\u2019", "") for tok in ep_extra_clean
                    }
                    ep_extra_content = {tok for tok in ep_extra_clean if tok not in _MTT_STOPWORDS}
                    has_temporal_or_num = any(
                        any(ch.isdigit() for ch in tok) or tok in _MTT_TEMPORAL_TOKENS
                        for tok in ep_extra_clean
                    )
                    has_epistemic_delta = (
                        bool(ep_extra_norm & _MTT_EPISTEMIC_TOKENS)
                        or any("n't" in tok or "n\u2019t" in tok for tok in ep_extra)
                        or ("?" in (mem.record.text or "") and not gist_has_q)
                    )
                    has_advisory_or_drift = bool(
                        gist_meta.get("advisory_only") or gist_meta.get("modality_drift")
                    )
                    has_anomaly = bool(
                        ep_meta.get("anomaly_lane")
                        or ep_meta.get("anomaly_flag")
                        or ep_meta.get("exception_flag")
                    )
                    if has_epistemic_delta or has_advisory_or_drift or has_anomaly:
                        penalty = 0.0
                        breakdowns[idx]["notes"].append("multiple_trace_epistemic_shield")
                        if has_epistemic_delta and gist_idx not in demoted_gists:
                            demoted_gists.add(gist_idx)
                            base_scores[gist_idx] -= 0.22 * base_scores[gist_idx]
                            breakdowns[gist_idx]["notes"].append("epistemic_loss_demoted")
                    elif (
                        (q_ws & ep_extra)
                        or (q_clean & ep_extra_clean)
                        or has_temporal_or_num
                        or len(ep_extra_content) >= 4
                    ):
                        penalty = 0.0
                        breakdowns[idx]["notes"].append("multiple_trace_detail_preserved")
                    else:
                        penalty = base_scores[idx] * self.config.consolidated_penalty
                        base_scores[idx] -= penalty
                        breakdowns[idx]["notes"].append("demoted_superseded_by_gist")

        scored = [(score, memories[idx], idx) for idx, score in base_scores.items()]

        scored.sort(key=lambda x: x[0], reverse=True)
        diverse = self._apply_diversity_with_indices(scored, max_results, word_sets=word_sets)

        ranked_memories: list[RetrievedMemory] = []
        ranked_breakdowns: list[dict[str, Any]] = []
        for rank, (score, mem, idx) in enumerate(diverse, start=1):
            ranked_memories.append(mem)
            ranked_breakdowns.append(
                {
                    # Keys must match RetrievalExplainRerankItem (src/api/schemas.py),
                    # which is also what the dashboard's rerank list renders.
                    "rank": rank,
                    "id": mem.record.id,
                    "text": mem.record.text,
                    "source_type": mem.record.type.value,
                    "retrieval_source": mem.retrieval_source,
                    "final_score": score,
                    "breakdown": {
                        "relevance": breakdowns[idx]["relevance"],
                        "recency": breakdowns[idx]["recency"],
                        "confidence": breakdowns[idx]["confidence"],
                        "diversity": breakdowns[idx]["diversity"],
                        "recency_weight": breakdowns[idx]["recency_weight"],
                        "constraint_boost": breakdowns[idx].get("constraint_boost", 0.0),
                    },
                    "notes": list(breakdowns[idx].get("notes", [])),
                }
            )
        return ranked_memories, ranked_breakdowns

    def _get_recency_weight(self, memory: RetrievedMemory) -> float:
        """Determine recency weight based on memory type stability.

        Stable constraints (value/policy) and preference/value facts (BUG-04)
        should not be heavily penalised for age.
        """
        recency_weight = self.config.recency_weight
        key = getattr(memory.record, "key", None) or ""
        if key.startswith(("user:preference:", "user:value:")):
            recency_weight = min(recency_weight, 0.1)  # Semi-stable: preferences/values age slowly
        if memory.record.type in _STABLE_TYPES:
            # Check constraint sub-type from metadata
            meta = memory.record.metadata or {}
            constraints_meta = meta.get("constraints", [])
            if constraints_meta and isinstance(constraints_meta, list):
                ctype = constraints_meta[0].get("constraint_type", "")
                if ctype in _STABLE_CONSTRAINT_TYPES:
                    recency_weight = 0.0  # Stable: age does not affect score
                if ctype in _SEMI_STABLE_CONSTRAINT_TYPES:
                    recency_weight = min(recency_weight, 0.15)
            else:
                recency_weight = min(recency_weight, 0.10)  # Generic constraint: moderate stability

        return recency_weight

    def _score_components(
        self,
        memory: RetrievedMemory,
        all_memories: list[RetrievedMemory],
        word_sets: dict[int, frozenset[str]] | None = None,
        mem_index: int = -1,
        query: str = "",
    ) -> dict[str, Any]:
        """Calculate score components for a memory."""
        _ = query
        notes: list[str] = []
        # Clamp to [0,1]: retrieval sources do not share a scale. Vector/fact prongs
        # emit cosine-like 0..1, but the graph prong passes through a raw Neo4j
        # co-occurrence score that is unbounded (observed 245.5), which would let a
        # single graph hit dominate every other signal in the weighted sum below.
        relevance = max(0.0, min(1.0, memory.relevance_score))
        if memory.relevance_score > 1.0:
            notes.append(f"relevance_clamped_from_{memory.relevance_score:.3g}")
        ts = memory.record.timestamp
        if isinstance(ts, datetime):
            now = datetime.now(UTC)
            tz_ts = ts if ts.tzinfo else ts.replace(tzinfo=UTC)
            age_days = (now - tz_ts).days
        else:
            age_days = 0
        # Same curve the forgetting scorer uses, reading the same per-record rate.
        # These were two different functions until now, so a memory aged at one speed
        # when deciding what to delete and another when deciding what to show.
        recency = retention(age_days, getattr(memory.record, "decay_rate", None))
        meta = getattr(memory.record, "metadata", None) or {}
        effective_conf = memory.record.confidence
        if isinstance(meta, dict) and meta.get("confidence_ceiling") is not None:
            try:
                effective_conf = min(effective_conf, float(meta["confidence_ceiling"]))
            except (TypeError, ValueError):
                pass
        if isinstance(meta, dict) and meta.get("orphaned_provenance"):
            try:
                depth = max(1, int(meta.get("derivation_depth") or 1))
            except (TypeError, ValueError):
                depth = 1
            raw_ratio = meta.get("orphan_ratio")
            try:
                orphan_ratio = max(
                    0.0, min(1.0, float(raw_ratio if raw_ratio is not None else 1.0))
                )
            except (TypeError, ValueError):
                orphan_ratio = 1.0
            prov_discount = (0.5**depth) * orphan_ratio + (1.0 - orphan_ratio)
            relevance *= prov_discount
            effective_conf *= prov_discount
            notes.append("provenance_discounted")
        if isinstance(meta, dict) and meta:
            if "commit_status" in meta:
                from .packet_builder import evaluate_commit_status

                cs_state = evaluate_commit_status(meta)
                if cs_state == "simulated_intent":
                    relevance *= 0.68
                    effective_conf *= 0.68
                    notes.append("simulated_intent_discounted")
                elif cs_state == "expired_intention":
                    relevance *= 0.45
                    effective_conf *= 0.45
                    notes.append("expired_intention_discounted")
            if "verification_pin" in meta:
                from .packet_builder import evaluate_verification_pin

                pin_info = evaluate_verification_pin(meta)
                if pin_info["pinned"] and pin_info["expired"]:
                    relevance *= 0.78
                    effective_conf *= 0.78
                    notes.append("expired_verification_pin_discounted")
            ev_class_upper = str(meta.get("evidence_class") or "").strip().upper()
            if meta.get("evidence_kind") == "silence_inference" or ev_class_upper == "ACK_ONLY":
                raw_ver_ts = meta.get("last_verified_ts")
                ver_dt: datetime | None = None
                if isinstance(raw_ver_ts, datetime):
                    ver_dt = raw_ver_ts if raw_ver_ts.tzinfo else raw_ver_ts.replace(tzinfo=UTC)
                elif isinstance(raw_ver_ts, str) and raw_ver_ts.strip():
                    try:
                        s_ver = raw_ver_ts.strip()
                        if s_ver.endswith("Z"):
                            s_ver = s_ver[:-1] + "+00:00"
                        parsed_ver = datetime.fromisoformat(s_ver)
                        ver_dt = parsed_ver if parsed_ver.tzinfo else parsed_ver.replace(tzinfo=UTC)
                    except ValueError:
                        ver_dt = None
                if ver_dt is None and isinstance(ts, datetime):
                    ver_dt = ts if ts.tzinfo else ts.replace(tzinfo=UTC)
                age_hours = (
                    max(0.0, (datetime.now(UTC) - ver_dt).total_seconds() / 3600.0)
                    if ver_dt is not None
                    else 0.0
                )
                try:
                    half_life = max(1.0, float(meta.get("silence_half_life_hours") or 24.0))
                except (TypeError, ValueError):
                    half_life = 24.0
                decay = max(0.25, 0.5 ** (age_hours / half_life))
                if ev_class_upper == "ACK_ONLY":
                    decay = min(0.80, decay)
                relevance *= decay
                effective_conf *= decay
                notes.append("silence_inference_decayed")
            if str(meta.get("evidence_depth") or "").strip().lower() in {
                "api_status",
                "never_checked",
            }:
                relevance *= 0.85
                effective_conf *= 0.85
                notes.append("shallow_evidence_depth_discounted")
            if "checked_at" in meta and "claim_volatility" in meta:
                raw_chk = meta.get("checked_at")
                chk_dt: datetime | None = None
                if isinstance(raw_chk, datetime):
                    chk_dt = raw_chk if raw_chk.tzinfo else raw_chk.replace(tzinfo=UTC)
                elif isinstance(raw_chk, str) and raw_chk.strip():
                    try:
                        s_chk = raw_chk.strip()
                        if s_chk.endswith("Z"):
                            s_chk = s_chk[:-1] + "+00:00"
                        parsed_chk = datetime.fromisoformat(s_chk)
                        chk_dt = parsed_chk if parsed_chk.tzinfo else parsed_chk.replace(tzinfo=UTC)
                    except ValueError:
                        chk_dt = None
                if chk_dt is not None:
                    chk_age_hours = max(0.0, (datetime.now(UTC) - chk_dt).total_seconds() / 3600.0)
                    vol_key = str(meta.get("claim_volatility") or "").strip().lower()
                    vol_half_life = {
                        "volatile": 6.0,
                        "slowly_moving": 72.0,
                        "stable": 720.0,
                    }.get(vol_key, 72.0)
                    vol_decay = max(0.35, 0.5 ** (chk_age_hours / vol_half_life))
                    relevance *= vol_decay
                    effective_conf *= vol_decay
                    notes.append("volatility_freshness_decayed")
            if meta.get("negative_scope_status") == "unscoped_negative":
                relevance *= 0.76
                effective_conf *= 0.76
                notes.append("unscoped_negative_discounted")
            if "attention_delta" in meta:
                attn = str(meta.get("attention_delta") or "").strip().lower()
                if attn == "no_effect":
                    relevance *= 0.62
                    effective_conf *= 0.62
                    notes.append("zero_attention_delta_demoted")
                elif attn == "observed_only":
                    relevance *= 0.88
                    effective_conf *= 0.88
                    notes.append("observed_only_attention_demoted")
            if meta.get("cost_stripped") is True:
                relevance *= 0.78
                effective_conf *= 0.78
                notes.append("cost_stripped_correction_discounted")
            actor_lin = str(meta.get("actor_lineage") or "").strip().lower()
            verifier_lin = str(meta.get("verifier_lineage") or "").strip().lower()
            if actor_lin and verifier_lin and actor_lin == verifier_lin:
                relevance *= 0.72
                effective_conf *= 0.72
                notes.append("same_lineage_echo_discounted")
            if meta.get("validator_runs") is not None:
                try:
                    runs = int(meta.get("validator_runs") or 0)
                    disagreements = int(meta.get("validator_disagreements") or 0)
                except (TypeError, ValueError):
                    runs, disagreements = 0, 0
                if runs >= 3 and disagreements == 0:
                    cap = max(0.35, 1.0 - 3.0 / (runs + 1.0))
                    effective_conf = min(effective_conf, cap)
                    relevance *= 0.88
                    notes.append("zero_disagreement_witness_capped")
            if (
                meta.get("provenance_kind") == "reconstructed"
                or meta.get("refill_source") == "inferred_rebuild"
            ):
                relevance *= 0.75
                effective_conf *= 0.75
                notes.append("reconstructed_provenance_discounted")
            addr_status = meta.get("addressability_status")
            if addr_status in {"stale_witness", "dangling_pointer"}:
                relevance *= 0.75
                effective_conf *= 0.75
                notes.append(f"{addr_status}_discounted")
        confidence = effective_conf
        # There is deliberately no access_count term here. One was tried (the testing
        # effect: what you retrieve often should get easier to find) and removed again
        # for two reasons, neither of which is "it measurably hurt" -- see below.
        #
        # 1. Only the vector prong increments access_count (hippocampal/store.py), and
        #    semantic_facts has no such column at all, so any weight on it
        #    systematically favours vector hits over fact- and graph-sourced ones.
        # 2. The counter grows every time a corpus is queried, so ranking stops being
        #    a function of the query alone and starts depending on probe history.
        #
        # It could not be shown to help either: scripts/test_memory_quality.py is not
        # reproducible enough to resolve a 0.05-weight effect. Three identical runs of
        # identical code over frozen data gave MISS/PASS/PASS on one semantic_disconnect
        # probe (97%/100%/100% recall) -- HyDE generates a hypothetical document per
        # query through the LLM, so retrieval varies run to run. Any future attempt
        # needs per-source normalisation and a harness that can tell signal from that
        # noise; a single before/after pair cannot.

        diversity_cap = min(len(all_memories), 20)
        if len(all_memories) <= 5:
            diversity = 1.0
        elif len(all_memories) > 1:
            my_ws = word_sets[mem_index] if word_sets and mem_index >= 0 else None
            total_sim = 0.0
            count = 0
            for j, other in enumerate(all_memories[:diversity_cap]):
                if other is memory:
                    continue
                if my_ws is not None and word_sets:
                    total_sim += jaccard(my_ws, word_sets.get(j, frozenset()))
                else:
                    total_sim += jaccard(memory.record.text, other.record.text)
                count += 1
            avg_sim = total_sim / count if count > 0 else 0.0
            diversity = 1.0 - avg_sim
        else:
            diversity = 1.0

        recency_weight = self._get_recency_weight(memory)
        score = (
            self.config.relevance_weight * relevance
            + self.config.confidence_weight * confidence
            + self.config.diversity_weight * diversity
        )
        if recency_weight > 0:
            score += recency_weight * recency

        # Synaptic Co-Activation Resonance: memories reached by >1 independent retrieval
        # pathway (e.g., vector + graph index or vector + contiguity) get a convergence bonus.
        coact_count = int(meta.get("_coactivation_count", 1) or 1)
        if coact_count > 1:
            coact_boost = min(0.18, 0.07 * (coact_count - 1))
            score += coact_boost
            notes.append(f"coactivation_resonance_x{coact_count}")

        # Amygdala State-Congruent Somatic Resonance
        if query and isinstance(meta, dict) and "somatic_marker" in meta:
            from ..memory.somatic import SomaticMarkerAnalyzer

            somatic_boost = SomaticMarkerAnalyzer.query_affective_resonance(query, meta)
            if somatic_boost > 0:
                score += somatic_boost
                notes.append("somatic_affective_resonance")

        return {
            "relevance": relevance,
            "recency": recency,
            "confidence": confidence,
            "diversity": diversity,
            "recency_weight": recency_weight,
            "base_score": score,
            "notes": notes,
        }

    def _apply_diversity_with_indices(
        self,
        scored: list[tuple[float, RetrievedMemory, int]],
        max_results: int,
        word_sets: dict[int, frozenset[str]] | None = None,
    ) -> list[tuple[float, RetrievedMemory, int]]:
        """Apply the same diversity strategy while preserving original indices."""
        if len(scored) <= max_results:
            return scored
        selected: list[tuple[float, RetrievedMemory, int]] = []
        candidates = list(scored)
        while len(selected) < max_results and candidates:
            if not selected:
                selected.append(candidates.pop(0))
            else:
                best_idx = 0
                best_mmr = float("-inf")
                for i, (score, mem, idx) in enumerate(candidates):
                    if word_sets is not None:
                        mem_ws = word_sets.get(idx, frozenset())
                        max_sim = max(
                            jaccard(mem_ws, word_sets.get(s[2], frozenset())) for s in selected
                        )
                    else:
                        max_sim = max(jaccard(mem.record.text, s[1].record.text) for s in selected)
                    mmr = score - self.config.diversity_threshold * max_sim
                    if mmr > best_mmr:
                        best_mmr = mmr
                        best_idx = i
                selected.append(candidates.pop(best_idx))
        return selected
