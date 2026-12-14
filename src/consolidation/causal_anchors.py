"""Causal Anchor Records preserving initiator edges and machine-usable resume tokens.

Before an initiating episode is compressed or dropped during micro-sleep
consolidation, emits an immutable `(initiator, action, target, timestamp,
resume_tokens, verbatim_prohibition)` anchor stub into a high-fidelity retention
zone and audits compacted summaries for passive-voice initiator erasure,
prohibition polarity inversion (`corruption_suspect`), and lost resume cursors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_INITIATING_ACTIONS: frozenset[str] = frozenset(
    {
        "requested",
        "triggered",
        "initiated",
        "invoked",
        "vetoed",
        "forbade",
        "forbid",
        "prohibited",
        "ordered",
        "instructed",
        "blocked",
        "halted",
        "approved",
        "authorized",
        "escalated",
        "dispatched",
        "launched",
        "aborted",
        "cancelled",
        "canceled",
        "mandated",
    }
)

_PASSIVE_ERASURE_PHRASES: tuple[str, ...] = (
    "was raised",
    "was requested",
    "was triggered",
    "was initiated",
    "was invoked",
    "was vetoed",
    "was forbidden",
    "was prohibited",
    "was ordered",
    "was instructed",
    "was blocked",
    "was halted",
    "was approved",
    "was authorized",
    "was escalated",
    "was dispatched",
    "was launched",
    "was aborted",
    "was cancelled",
    "was canceled",
    "were made",
    "were triggered",
    "were requested",
    "is approved",
    "is permitted",
    "is allowed",
    "is blocked",
    "is halted",
)

_NON_ACTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "when",
        "while",
        "after",
        "before",
        "because",
        "since",
        "although",
        "however",
        "therefore",
        "system",
        "issue",
        "request",
        "event",
        "error",
        "job",
        "task",
        "run",
        "alert",
    }
)

_RESUME_KV_KEYS: frozenset[str] = frozenset(
    {
        "cursor",
        "resume_token",
        "resume_cursor",
        "checkpoint",
        "checkpoint_id",
        "offset",
        "page_token",
        "next_token",
        "continuation_token",
        "stream_id",
    }
)

_RESUME_PREFIXES: tuple[str, ...] = (
    "cur_",
    "cursor_",
    "chk_",
    "ckpt_",
    "res_",
    "rtok_",
    "tok_",
)

_PROHIBITION_CUES: frozenset[str] = frozenset(
    {
        "never",
        "not",
        "dont",
        "cannot",
        "cant",
        "forbid",
        "forbade",
        "forbidden",
        "prohibit",
        "prohibited",
        "veto",
        "vetoed",
        "block",
        "blocked",
        "halt",
        "halted",
    }
)

_OPPOSITE_PERMISSION_CUES: frozenset[str] = frozenset(
    {
        "approved",
        "permitted",
        "allowed",
        "proceed",
        "coordinate",
        "granted",
        "authorized",
        "enabled",
    }
)


def _clean_punct(tok: str) -> str:
    return tok.strip(".,;:!?()[]{}\"'`")


def extract_resume_tokens(
    text: str,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Extract machine-usable cursor/checkpoint resume tokens without regex backtracking."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip()
        if len(v) >= 4 and v not in seen:
            seen.add(v)
            found.append(v)

    if isinstance(metadata, Mapping):
        raw_list = metadata.get("resume_tokens")
        if isinstance(raw_list, Sequence) and not isinstance(raw_list, str):
            for item in raw_list:
                if item:
                    _add(str(item))
        for k in ("cursor", "resume_token", "checkpoint", "checkpoint_id"):
            val = metadata.get(k)
            if isinstance(val, str | int) and str(val).strip():
                _add(f"{k}={val}")

    for raw_tok in (text or "").split():
        cleaned = _clean_punct(raw_tok)
        if not cleaned:
            continue
        low = cleaned.lower()
        if "=" in cleaned:
            k_part, v_part = cleaned.split("=", 1)
            if k_part.lower() in _RESUME_KV_KEYS and v_part:
                _add(f"{k_part.lower()}={v_part}")
                continue
        if ":" in cleaned:
            k_part, v_part = cleaned.split(":", 1)
            if k_part.lower() in _RESUME_KV_KEYS and v_part:
                _add(f"{k_part.lower()}={v_part}")
                continue
        if any(low.startswith(pref) for pref in _RESUME_PREFIXES) and any(
            ch.isdigit() or ch.isalpha() for ch in cleaned[4:]
        ):
            _add(cleaned)

    return tuple(found)


def _extract_verbatim_prohibition(text: str) -> str | None:
    """Return verbatim clause when `text` contains an explicit prohibition or veto."""
    for raw_clause in (text or "").replace("\n", ".").split("."):
        clause = raw_clause.strip()
        if not clause:
            continue
        words = {
            _clean_punct(w).lower().replace("n't", "nt").replace("n\u2019t", "nt")
            for w in clause.split()
        }
        if words & _PROHIBITION_CUES:
            return clause
    return None


def extract_causal_anchor(
    text: str,
    *,
    episode_id: str = "",
    tenant_id: str = "",
    timestamp: datetime | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> CausalAnchorRecord | None:
    """Extract an immutable `CausalAnchorRecord` from an initiating episode."""
    raw = (text or "").strip()
    if not raw and not metadata:
        return None

    resume_tokens = extract_resume_tokens(raw, metadata)
    verbatim_prohibition = _extract_verbatim_prohibition(raw)

    initiator = ""
    action = ""
    target = ""

    if isinstance(metadata, Mapping):
        for k in ("initiator", "initiator_ref", "actor", "tool_caller"):
            v = metadata.get(k)
            if isinstance(v, str) and v.strip():
                initiator = v.strip()
                break
        if isinstance(metadata.get("causal_action"), str):
            action = str(metadata["causal_action"]).strip()
        if isinstance(metadata.get("causal_target"), str):
            target = str(metadata["causal_target"]).strip()

    tokens = raw.split()
    for idx, raw_tok in enumerate(tokens):
        w_low = _clean_punct(raw_tok).lower()
        if w_low in _INITIATING_ACTIONS:
            # Guard against passive voice ("was requested") being mistaken for an active initiator
            prev_tok = _clean_punct(tokens[idx - 1]) if idx > 0 else ""
            if prev_tok.lower() in {"was", "were", "been", "is", "are", "be"}:
                continue
            if not initiator and idx > 0:
                cand = prev_tok
                if (
                    cand.startswith("@")
                    or ":" in cand
                    or (cand[:1].isupper() and cand.lower() not in _NON_ACTOR_STOPWORDS)
                ):
                    initiator = cand
            if initiator:
                if not action:
                    action = w_low
                if not target and idx + 1 < len(tokens):
                    rest = [_clean_punct(t) for t in tokens[idx + 1 : idx + 6]]
                    target = " ".join(t for t in rest if t).strip()
                break

    if not initiator and not resume_tokens:
        return None

    return CausalAnchorRecord(
        anchor_id=f"anchor-{uuid4().hex[:12]}",
        episode_id=episode_id or f"ep-{uuid4().hex[:10]}",
        tenant_id=tenant_id,
        initiator=initiator or "unspecified_actor",
        action=action or "recorded_checkpoint",
        target=target or "episode_state",
        timestamp=timestamp or datetime.now(UTC),
        resume_tokens=resume_tokens,
        verbatim_prohibition=verbatim_prohibition,
        immutable=True,
    )


@dataclass(frozen=True)
class CausalAnchorRecord:
    """Immutable causal anchor stub surviving episode compaction and archival."""

    anchor_id: str
    episode_id: str
    initiator: str
    action: str
    target: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    tenant_id: str = ""
    resume_tokens: tuple[str, ...] = field(default_factory=tuple)
    verbatim_prohibition: str | None = None
    immutable: bool = True

    def render_verbatim_span(self) -> str:
        """Render compact quote-not-summarize preservation span for compaction fidelity."""
        parts = [
            f"[CausalAnchor initiator={self.initiator} action={self.action} target={self.target}]"
        ]
        if self.verbatim_prohibition:
            parts.append(f'"{self.verbatim_prohibition}"')
        if self.resume_tokens:
            parts.append(f"resume_tokens=[{', '.join(self.resume_tokens)}]")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "episode_id": self.episode_id,
            "tenant_id": self.tenant_id,
            "initiator": self.initiator,
            "action": self.action,
            "target": self.target,
            "timestamp": self.timestamp.isoformat(),
            "resume_tokens": list(self.resume_tokens),
            "verbatim_prohibition": self.verbatim_prohibition,
            "immutable": self.immutable,
        }


def audit_causal_anchor_survival(
    source_texts: Sequence[str],
    target_text: str,
    *,
    source_ids: Sequence[str] | None = None,
    source_metadata: Sequence[Mapping[str, Any]] | None = None,
    explicit_anchors: Sequence[CausalAnchorRecord] | None = None,
) -> dict[str, Any]:
    """Audit compacted summary text against source causal anchors and resume cursors."""
    anchors: list[CausalAnchorRecord] = list(explicit_anchors or [])
    if not anchors:
        for idx, src in enumerate(source_texts):
            if not isinstance(src, str) or not src.strip():
                continue
            sid = str(source_ids[idx]) if source_ids and idx < len(source_ids) else f"src-{idx}"
            smeta = (
                source_metadata[idx]
                if source_metadata
                and idx < len(source_metadata)
                and isinstance(source_metadata[idx], Mapping)
                else None
            )
            extracted = extract_causal_anchor(src, episode_id=sid, metadata=smeta)
            if extracted is not None:
                anchors.append(extracted)

    tgt_raw = target_text or ""
    tgt_low = tgt_raw.lower()
    tgt_words = {
        _clean_punct(w).lower().replace("n't", "nt").replace("n\u2019t", "nt")
        for w in tgt_raw.split()
    }
    has_passive_phrase = any(phrase in tgt_low for phrase in _PASSIVE_ERASURE_PHRASES)

    erased_initiators: list[str] = []
    dropped_resume_tokens: list[str] = []
    preserved_spans: list[str] = []
    corruption_suspect = False

    for anc in anchors:
        anchor_flagged = False
        if anc.initiator and anc.initiator != "unspecified_actor":
            init_norm = anc.initiator.lstrip("@").lower()
            init_present = anc.initiator.lower() in tgt_low or (
                len(init_norm) >= 3 and init_norm in tgt_low
            )
            has_explicit_meta_initiator = any(
                isinstance(sm, Mapping)
                and str(sm.get("initiator") or sm.get("initiator_ref") or "").strip()
                == anc.initiator
                for sm in (source_metadata or [])
            )
            if not init_present and (
                has_passive_phrase or has_explicit_meta_initiator or explicit_anchors is not None
            ):
                erased_initiators.append(anc.initiator)
                anchor_flagged = True
                if has_passive_phrase:
                    corruption_suspect = True

        if anc.verbatim_prohibition:
            tgt_has_neg = bool(tgt_words & _PROHIBITION_CUES)
            tgt_has_perm = bool(tgt_words & _OPPOSITE_PERMISSION_CUES)
            if not tgt_has_neg and tgt_has_perm:
                corruption_suspect = True
                anchor_flagged = True

        for r_tok in anc.resume_tokens:
            val_only = r_tok.split("=", 1)[1] if "=" in r_tok else r_tok
            if r_tok.lower() not in tgt_low and val_only.lower() not in tgt_low:
                if r_tok not in dropped_resume_tokens:
                    dropped_resume_tokens.append(r_tok)
                anchor_flagged = True

        if anchor_flagged:
            preserved_spans.append(anc.render_verbatim_span())

    return {
        "anchors": [a.to_dict() for a in anchors],
        "passive_initiator_erasure": len(erased_initiators) > 0,
        "erased_initiators": erased_initiators,
        "dropped_resume_tokens": dropped_resume_tokens,
        "corruption_suspect": corruption_suspect,
        "causal_anchor_spans": preserved_spans,
    }


class CausalAnchorStore:
    """Append-only immutable retention store for causal anchors emitted before episode drop."""

    def __init__(self) -> None:
        self._by_id: dict[str, CausalAnchorRecord] = {}
        self._by_episode: dict[str, CausalAnchorRecord] = {}

    def emit_before_drop(self, episode: Any) -> CausalAnchorRecord | None:
        """Synchronously extract and store an immutable anchor stub before archiving/dropping an episode."""
        rec = getattr(episode, "record", episode)
        ep_id = str(getattr(rec, "id", "") or f"ep-{uuid4().hex[:10]}")
        if ep_id in self._by_episode:
            return self._by_episode[ep_id]
        text = str(getattr(rec, "text", "") or "")
        tenant_id = str(getattr(rec, "tenant_id", "") or "")
        ts = getattr(rec, "timestamp", None)
        meta = getattr(rec, "metadata", None)
        anchor = extract_causal_anchor(
            text,
            episode_id=ep_id,
            tenant_id=tenant_id,
            timestamp=ts if isinstance(ts, datetime) else None,
            metadata=meta if isinstance(meta, Mapping) else None,
        )
        if anchor is not None:
            self._by_id[anchor.anchor_id] = anchor
            self._by_episode[ep_id] = anchor
        return anchor

    def list_anchors(self, *, tenant_id: str | None = None) -> list[CausalAnchorRecord]:
        """Return immutable causal anchors to seed incident timeline root nodes."""
        items = list(self._by_id.values())
        if tenant_id:
            items = [a for a in items if a.tenant_id == tenant_id]
        return sorted(items, key=lambda a: a.timestamp)

    def audit_summary(self, summary_text: str, *, tenant_id: str | None = None) -> dict[str, Any]:
        """Diff retained compaction-exempt causal anchors against a post-consolidation summary."""
        scoped = self.list_anchors(tenant_id=tenant_id)
        return audit_causal_anchor_survival([], summary_text, explicit_anchors=scoped)


__all__ = [
    "CausalAnchorRecord",
    "CausalAnchorStore",
    "audit_causal_anchor_survival",
    "extract_causal_anchor",
    "extract_resume_tokens",
]
