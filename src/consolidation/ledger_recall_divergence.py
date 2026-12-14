"""Ledger-Recall Divergence as a Consolidation Health Signal.

Distinguishes metadata-only *existence* in the consolidation ledger
(``metadata["consolidated"] == True``) from *substance* recallability:
1. Window Sampling: samples episode windows marked consolidated in the ledger.
2. Substance Anchor Extraction: extracts causal, decision, and initiator anchors
   from the window's raw episodes in linear O(N) time.
3. Consolidated-Only Probing: checks whether the generated ``chapter_gist`` and
   ``SemanticFact`` artifacts (or a consolidated-only recall callback) still answer
   who initiated/decided what and why — flagging hollow metadata-only gists.
4. Health Signal & Re-Ingest Queue: computes ``substance_divergence_rate``, flags
   retention policies as ``"record_optimizing"`` vs ``"substance_preserving"``, and
   queues failed windows' raw episode IDs for substance-preserving re-consolidation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from .causal_anchors import extract_causal_anchor

POLICY_SUBSTANCE_PRESERVING = "substance_preserving"
POLICY_RECORD_OPTIMIZING = "record_optimizing"

_CAUSAL_MARKERS: tuple[str, ...] = (
    "because",
    "caused",
    "triggered",
    "therefore",
    "consequently",
    "reason",
)

_DECISION_VERBS: frozenset[str] = frozenset(
    {
        "decided",
        "chose",
        "selected",
        "approved",
        "vetoed",
        "rejected",
        "agreed",
        "committed",
        "migrated",
        "switched",
        "prohibited",
        "forbade",
        "mandated",
        "authorized",
        "aborted",
        "cancelled",
        "canceled",
    }
)

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "no",
        "prohibited",
        "forbade",
        "forbid",
        "vetoed",
        "rejected",
        "aborted",
        "cancelled",
        "canceled",
        "disabled",
        "avoid",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "we",
        "they",
        "our",
        "their",
        "user",
        "said",
        "discussed",
        "talked",
        "about",
        "thread",
        "session",
        "episode",
        "because",
    }
)


def _linear_tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens in linear O(N) time without regex."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf.clear()
    if buf:
        tokens.append("".join(buf))
    return tokens


def _unwrap_record(item: Any) -> Any:
    rec = getattr(item, "record", None)
    return rec if rec is not None else item


def _extract_id(item: Any) -> str:
    raw = _unwrap_record(item)
    if isinstance(raw, Mapping):
        return str(raw.get("id") or raw.get("memory_id") or "").strip()
    return str(getattr(raw, "id", None) or getattr(raw, "memory_id", None) or "").strip()


def _extract_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    raw = _unwrap_record(item)
    if isinstance(raw, Mapping):
        parts = [
            str(raw.get("text") or ""),
            str(raw.get("subject") or ""),
            str(raw.get("predicate") or ""),
            str(raw.get("value") or ""),
        ]
    else:
        parts = [
            str(getattr(raw, "text", "") or ""),
            str(getattr(raw, "subject", "") or ""),
            str(getattr(raw, "predicate", "") or ""),
            str(getattr(raw, "value", "") or ""),
        ]
    return " ".join(p for p in parts if p).strip()


def _extract_metadata(item: Any) -> dict[str, Any]:
    raw = _unwrap_record(item)
    if isinstance(raw, Mapping):
        m = raw.get("metadata")
        return dict(m) if isinstance(m, Mapping) else {}
    m = getattr(raw, "metadata", None)
    return dict(m) if isinstance(m, Mapping) else {}


def is_ledger_consolidated(episode: Any) -> bool:
    """Return True if an episode is marked consolidated in the consolidation ledger."""
    meta = _extract_metadata(episode)
    if bool(meta.get("consolidated")) or bool(meta.get("window_consolidated")):
        return True
    if meta.get("consolidated_into_fact_key") or meta.get("consolidation_window_id"):
        return True
    raw = _unwrap_record(episode)
    st = raw.get("status") if isinstance(raw, Mapping) else getattr(raw, "status", None)
    st_val = str(getattr(st, "value", st) or "").strip().lower()
    return st_val == "compressed"


def _content_tokens(text: str) -> tuple[str, ...]:
    toks = [
        t
        for t in _linear_tokenize(text)
        if (len(t) >= 4 or any(c.isdigit() for c in t))
        and t not in _STOPWORDS
        and t not in _DECISION_VERBS
        and t not in _NEGATION_TOKENS
    ]
    return tuple(dict.fromkeys(toks))


@dataclass(frozen=True)
class SubstanceAnchor:
    """Causal, decision, or initiator substance claim extracted from a raw episode."""

    anchor_id: str
    episode_id: str
    kind: str  # "causal" | "decision" | "initiator" | "key_substance"
    probe_question: str
    required_tokens: tuple[str, ...]
    initiator: str | None = None
    requires_negative_polarity: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "episode_id": self.episode_id,
            "kind": self.kind,
            "probe_question": self.probe_question,
            "required_tokens": list(self.required_tokens),
            "initiator": self.initiator,
            "requires_negative_polarity": self.requires_negative_polarity,
        }


@dataclass(frozen=True)
class ConsolidatedWindowSample:
    """A consolidated episode window paired with its consolidated gist/fact artifacts."""

    window_id: str
    episodes: tuple[Any, ...]
    consolidated_artifacts: tuple[Any, ...]


@dataclass(frozen=True)
class WindowSubstanceProbeResult:
    """Substance-vs-existence evaluation for a single consolidated episode window."""

    window_id: str
    ledger_claimed_consolidated: bool
    anchors_total: int
    anchors_substantiated: int
    substance_score: float
    substance_retained: bool
    failed_anchors: tuple[SubstanceAnchor, ...]
    reingest_episode_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "ledger_claimed_consolidated": self.ledger_claimed_consolidated,
            "anchors_total": self.anchors_total,
            "anchors_substantiated": self.anchors_substantiated,
            "substance_score": round(self.substance_score, 6),
            "substance_retained": self.substance_retained,
            "failed_anchors": [a.to_dict() for a in self.failed_anchors],
            "reingest_episode_ids": list(self.reingest_episode_ids),
        }


@dataclass(frozen=True)
class LedgerRecallDivergenceReport:
    """Period consolidation health report comparing ledger claims vs provable substance."""

    report_id: str
    tenant_id: str
    windows_evaluated: int
    ledger_claimed_count: int
    substance_provable_count: int
    substance_recall_rate: float
    substance_divergence_rate: float
    policy_classification: str
    health_alert_triggered: bool
    window_results: tuple[WindowSubstanceProbeResult, ...]
    reingest_queue_episode_ids: tuple[str, ...]
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "tenant_id": self.tenant_id,
            "windows_evaluated": self.windows_evaluated,
            "ledger_claimed_count": self.ledger_claimed_count,
            "substance_provable_count": self.substance_provable_count,
            "substance_recall_rate": round(self.substance_recall_rate, 6),
            "substance_divergence_rate": round(self.substance_divergence_rate, 6),
            "policy_classification": self.policy_classification,
            "health_alert_triggered": self.health_alert_triggered,
            "window_results": [w.to_dict() for w in self.window_results],
            "reingest_queue_episode_ids": list(self.reingest_queue_episode_ids),
            "created_at": self.created_at.isoformat(),
        }


def extract_window_substance_anchors(
    episodes: Sequence[Any],
    *,
    max_anchors: int = 8,
) -> tuple[SubstanceAnchor, ...]:
    """Extract causal, decision, and initiator substance anchors from raw window episodes."""
    anchors: list[SubstanceAnchor] = []
    fallback_candidates: list[tuple[str, tuple[str, ...], str]] = []

    for idx, ep in enumerate(episodes):
        ep_id = _extract_id(ep) or f"ep-{idx}"
        text = _extract_text(ep)
        if not text:
            continue
        raw_tokens = _linear_tokenize(text)
        tok_set = set(raw_tokens)
        has_neg = bool(tok_set & _NEGATION_TOKENS)
        content_toks = _content_tokens(text)

        # 1. Initiator / causal anchor via causal_anchors.py
        c_anchor = extract_causal_anchor(text, episode_id=ep_id)
        if c_anchor is not None and c_anchor.initiator:
            target_toks = _content_tokens(c_anchor.target)[:5] or content_toks[:4]
            anchors.append(
                SubstanceAnchor(
                    anchor_id=f"anc-init-{ep_id[:10]}",
                    episode_id=ep_id,
                    kind="initiator",
                    probe_question=(f"Who {c_anchor.action} {c_anchor.target or 'the action'}?"),
                    required_tokens=target_toks,
                    initiator=c_anchor.initiator.lower(),
                    requires_negative_polarity=bool(c_anchor.verbatim_prohibition) or has_neg,
                )
            )
            if len(anchors) >= max_anchors:
                break

        # 2. Causal reason anchor ("because ...", "due to ...", "triggered ...")
        low_text = text.lower()
        matched_causal = next((m for m in _CAUSAL_MARKERS if m in tok_set), None)
        if matched_causal is not None:
            pos = low_text.find(matched_causal)
            after_clause = text[pos + len(matched_causal) :] if pos >= 0 else text
            reason_toks = _content_tokens(after_clause)[:5] or content_toks[:5]
            if reason_toks:
                anchors.append(
                    SubstanceAnchor(
                        anchor_id=f"anc-caus-{ep_id[:10]}",
                        episode_id=ep_id,
                        kind="causal",
                        probe_question=f"Why did episode {ep_id} occur ({' '.join(reason_toks[:3])})?",
                        required_tokens=reason_toks,
                        requires_negative_polarity=False,
                    )
                )
                if len(anchors) >= max_anchors:
                    break

        # 3. Decision / commitment anchor
        matched_dec = next((v for v in raw_tokens if v in _DECISION_VERBS), None)
        if matched_dec is not None and content_toks:
            anchors.append(
                SubstanceAnchor(
                    anchor_id=f"anc-dec-{ep_id[:10]}",
                    episode_id=ep_id,
                    kind="decision",
                    probe_question=f"What decision was {matched_dec} regarding {' '.join(content_toks[:3])}?",
                    required_tokens=content_toks[:5],
                    requires_negative_polarity=has_neg,
                )
            )
            if len(anchors) >= max_anchors:
                break

        if content_toks:
            fallback_candidates.append((ep_id, content_toks[:5], text))

    # Ensure every non-empty consolidated window has at least one substance anchor
    if not anchors and fallback_candidates:
        ep_id, req_toks, _ = max(fallback_candidates, key=lambda item: len(item[1]))
        anchors.append(
            SubstanceAnchor(
                anchor_id=f"anc-sub-{ep_id[:10]}",
                episode_id=ep_id,
                kind="key_substance",
                probe_question=f"What specific details were established about {' '.join(req_toks[:3])}?",
                required_tokens=req_toks,
            )
        )

    return tuple(anchors[:max_anchors])


class LedgerRecallDivergenceAuditor:
    """Audits whether consolidated ``chapter_gist`` and ``SemanticFact`` outputs retain substance."""

    def __init__(
        self,
        *,
        min_anchor_token_coverage: float = 0.60,
        window_pass_threshold: float = 0.67,
        divergence_alert_threshold: float = 0.35,
        sample_size: int = 25,
        falsification_ledger: Any | None = None,
    ) -> None:
        self.min_anchor_token_coverage = max(0.1, min(1.0, float(min_anchor_token_coverage)))
        self.window_pass_threshold = max(0.1, min(1.0, float(window_pass_threshold)))
        self.divergence_alert_threshold = max(0.0, min(1.0, float(divergence_alert_threshold)))
        self.sample_size = max(1, int(sample_size))
        self.falsification_ledger = falsification_ledger

        self._reports: list[LedgerRecallDivergenceReport] = []

    @property
    def reports(self) -> tuple[LedgerRecallDivergenceReport, ...]:
        return tuple(self._reports)

    def _deterministic_sample(
        self,
        tenant_id: str,
        windows: Sequence[ConsolidatedWindowSample],
    ) -> list[ConsolidatedWindowSample]:
        if len(windows) <= self.sample_size:
            return list(windows)
        scored = sorted(
            windows,
            key=lambda w: hashlib.sha256(f"{tenant_id}|{w.window_id}".encode()).hexdigest(),
        )
        return scored[: self.sample_size]

    def _anchor_is_substantiated(
        self,
        anchor: SubstanceAnchor,
        consolidated_tokens: set[str],
    ) -> bool:
        if not consolidated_tokens:
            return False
        if anchor.initiator and anchor.initiator.lower() not in consolidated_tokens:
            return False
        if anchor.requires_negative_polarity and not (consolidated_tokens & _NEGATION_TOKENS):
            return False
        if not anchor.required_tokens:
            return True
        hits = sum(1 for tok in anchor.required_tokens if tok in consolidated_tokens)
        coverage = hits / len(anchor.required_tokens)
        return coverage >= self.min_anchor_token_coverage

    def probe_window(
        self,
        tenant_id: str,
        window: ConsolidatedWindowSample,
        *,
        consolidated_recall_fn: Callable[[str], Sequence[Any]] | None = None,
    ) -> WindowSubstanceProbeResult:
        """Probe whether ``window.consolidated_artifacts`` substantiate ``window.episodes``."""
        claimed = any(is_ledger_consolidated(ep) for ep in window.episodes)
        anchors = extract_window_substance_anchors(window.episodes)

        base_texts = [_extract_text(art) for art in window.consolidated_artifacts]
        base_corpus_tokens = set(_linear_tokenize(" ".join(t for t in base_texts if t)))

        substantiated = 0
        failed: list[SubstanceAnchor] = []
        reingest_ids: list[str] = []
        seen_reingest: set[str] = set()

        for anchor in anchors:
            eff_tokens = set(base_corpus_tokens)
            if consolidated_recall_fn is not None:
                recalled_items = consolidated_recall_fn(anchor.probe_question)
                for r_item in recalled_items:
                    eff_tokens.update(_linear_tokenize(_extract_text(r_item)))

            if self._anchor_is_substantiated(anchor, eff_tokens):
                substantiated += 1
            else:
                failed.append(anchor)
                if anchor.episode_id and anchor.episode_id not in seen_reingest:
                    seen_reingest.add(anchor.episode_id)
                    reingest_ids.append(anchor.episode_id)
                if self.falsification_ledger is not None and hasattr(
                    self.falsification_ledger, "probe_query"
                ):
                    self.falsification_ledger.probe_query(tenant_id, anchor.probe_question)

        total_anc = len(anchors)
        score = (substantiated / total_anc) if total_anc > 0 else (1.0 if not claimed else 0.0)
        retained = bool(score >= self.window_pass_threshold) if claimed else True
        if retained:
            reingest_ids.clear()

        return WindowSubstanceProbeResult(
            window_id=window.window_id,
            ledger_claimed_consolidated=claimed,
            anchors_total=total_anc,
            anchors_substantiated=substantiated,
            substance_score=score,
            substance_retained=retained,
            failed_anchors=tuple(failed),
            reingest_episode_ids=tuple(reingest_ids),
        )

    def audit_windows(
        self,
        tenant_id: str,
        windows: Sequence[ConsolidatedWindowSample],
        *,
        consolidated_recall_fn: Callable[[str], Sequence[Any]] | None = None,
        now: datetime | None = None,
    ) -> LedgerRecallDivergenceReport:
        """Sample consolidated windows and compute ``substance_divergence_rate`` health alert."""
        ref_now = now or datetime.now(UTC)
        claimed_windows = [
            w for w in windows if any(is_ledger_consolidated(ep) for ep in w.episodes)
        ]
        sampled = self._deterministic_sample(tenant_id, claimed_windows)

        results: list[WindowSubstanceProbeResult] = []
        reingest_queue: list[str] = []
        seen_queue: set[str] = set()
        provable_count = 0

        for win in sampled:
            res = self.probe_window(
                tenant_id,
                win,
                consolidated_recall_fn=consolidated_recall_fn,
            )
            results.append(res)
            if res.substance_retained:
                provable_count += 1
            else:
                for eid in res.reingest_episode_ids:
                    if eid not in seen_queue:
                        seen_queue.add(eid)
                        reingest_queue.append(eid)

        claimed_cnt = len(sampled)
        recall_rate = (provable_count / claimed_cnt) if claimed_cnt > 0 else 1.0
        divergence_rate = (1.0 - recall_rate) if claimed_cnt > 0 else 0.0
        alert = bool(claimed_cnt > 0 and divergence_rate > self.divergence_alert_threshold)
        policy_cls = POLICY_RECORD_OPTIMIZING if alert else POLICY_SUBSTANCE_PRESERVING

        report = LedgerRecallDivergenceReport(
            report_id=f"lrd-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            windows_evaluated=len(results),
            ledger_claimed_count=claimed_cnt,
            substance_provable_count=provable_count,
            substance_recall_rate=recall_rate,
            substance_divergence_rate=divergence_rate,
            policy_classification=policy_cls,
            health_alert_triggered=alert,
            window_results=tuple(results),
            reingest_queue_episode_ids=tuple(reingest_queue),
            created_at=ref_now,
        )
        self._reports.append(report)
        return report

    def audit_store_records(
        self,
        tenant_id: str,
        episodic_records: Sequence[Any],
        semantic_facts: Sequence[Any] = (),
        *,
        now: datetime | None = None,
    ) -> LedgerRecallDivergenceReport:
        """Auto-group consolidated episodes with their ``chapter_gist`` and ``SemanticFact`` outputs."""
        chapter_gists: list[Any] = []
        raw_consolidated_by_win: dict[str, list[Any]] = {}

        for rec in episodic_records:
            meta = _extract_metadata(rec)
            if meta.get("conway_tier") == "chapter_gist" or meta.get("proustian_cue_pointer"):
                if meta.get("conway_tier") == "chapter_gist":
                    chapter_gists.append(rec)
                continue
            if not is_ledger_consolidated(rec):
                continue
            raw_obj = _unwrap_record(rec)
            sess_id = (
                raw_obj.get("source_session_id")
                if isinstance(raw_obj, Mapping)
                else getattr(raw_obj, "source_session_id", None)
            )
            win_key = str(
                meta.get("consolidation_window_id")
                or meta.get("window_id")
                or meta.get("consolidated_into_fact_key")
                or sess_id
                or _extract_id(rec)
                or "default_window"
            )
            raw_consolidated_by_win.setdefault(win_key, []).append(rec)

        windows: list[ConsolidatedWindowSample] = []
        for win_id, eps in sorted(raw_consolidated_by_win.items()):
            ep_ids = {_extract_id(e) for e in eps if _extract_id(e)}
            fact_keys = {
                str(_extract_metadata(e).get("consolidated_into_fact_key") or "") for e in eps
            } - {""}
            matched_artifacts: list[Any] = []

            for gist in chapter_gists:
                g_meta = _extract_metadata(gist)
                src_eps = set(str(x) for x in (g_meta.get("source_episode_ids") or ()))
                g_win = str(g_meta.get("consolidation_window_id") or g_meta.get("window_id") or "")
                if (ep_ids and (src_eps & ep_ids)) or (g_win and g_win == win_id):
                    matched_artifacts.append(gist)

            for fact in semantic_facts:
                f_raw = _unwrap_record(fact)
                ev_ids = (
                    f_raw.get("evidence_ids")
                    if isinstance(f_raw, Mapping)
                    else getattr(f_raw, "evidence_ids", None)
                ) or ()
                f_key = str(
                    (f_raw.get("key") if isinstance(f_raw, Mapping) else getattr(f_raw, "key", ""))
                    or ""
                )
                if (ep_ids and (set(str(x) for x in ev_ids) & ep_ids)) or (
                    f_key and f_key in fact_keys
                ):
                    matched_artifacts.append(fact)

            windows.append(
                ConsolidatedWindowSample(
                    window_id=win_id,
                    episodes=tuple(eps),
                    consolidated_artifacts=tuple(matched_artifacts),
                )
            )

        return self.audit_windows(tenant_id, windows, now=now)
