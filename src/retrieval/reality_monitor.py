"""CA1 Comparator & Orbitofrontal Reality Monitoring (False-Premise Immune System).

In the hippocampal-prefrontal circuit, region CA1 acts as a comparator between
incoming cues/presuppositions and reinstated CA3/neocortical traces, while the
orbitofrontal cortex performs reality monitoring (distinguishing externally
experienced facts from fabricated or presupposed premises).

Instead of thresholding scalar retrieval scores (which docs/STATE.md proved
cannot separate adversarial from answerable queries: 0.624 vs 0.638 cosine),
this module performs structural presupposition verification:
1. Detects when a query anchors on a known subject/topic present in retrieved
   memories but presupposes a specific proper noun, location, year, or quoted
   entity that is completely absent from the retrieved evidence.
2. Detects explicit negation/antonym contradictions between query presuppositions
   and high-confidence retrieved facts/constraints.
"""

from __future__ import annotations

import re
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_CONTRADICTION_JOURNAL_LOCK = threading.Lock()
CONTRADICTION_JOURNAL: deque[dict[str, Any]] = deque(maxlen=256)
_CONTRADICTION_TOTAL_RECORDED: int = 0
_CONTRADICTION_EVICTED_COUNT: int = 0
_CONTRADICTION_LAST_EVICTION_TS: str | None = None


def clear_contradiction_journal() -> None:
    """Clear the contradiction journal and reset retention counters."""
    global \
        _CONTRADICTION_TOTAL_RECORDED, \
        _CONTRADICTION_EVICTED_COUNT, \
        _CONTRADICTION_LAST_EVICTION_TS
    with _CONTRADICTION_JOURNAL_LOCK:
        CONTRADICTION_JOURNAL.clear()
        _CONTRADICTION_TOTAL_RECORDED = 0
        _CONTRADICTION_EVICTED_COUNT = 0
        _CONTRADICTION_LAST_EVICTION_TS = None


def _parse_utc_datetime(val: datetime | str | None) -> datetime | None:
    """Normalize an optional datetime or ISO-8601 string into timezone-aware UTC."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=UTC)
    raw = str(val).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def record_contradiction(
    tenant_id: str | None,
    query: str,
    conflict_type: str,
    detail: str,
    memory_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Append a bounded, zero-IO contradiction entry to the in-memory journal."""
    global \
        _CONTRADICTION_TOTAL_RECORDED, \
        _CONTRADICTION_EVICTED_COUNT, \
        _CONTRADICTION_LAST_EVICTION_TS
    now_iso = datetime.now(UTC).isoformat()
    entry: dict[str, Any] = {
        "timestamp": now_iso,
        "tenant_id": tenant_id or "",
        "query": (query or "")[:200],
        "conflict_type": conflict_type,
        "detail": (detail or "")[:300],
        "memory_ids": [str(mid) for mid in (memory_ids or [])[:10]],
    }
    with _CONTRADICTION_JOURNAL_LOCK:
        if len(CONTRADICTION_JOURNAL) == 0 and (
            _CONTRADICTION_TOTAL_RECORDED > 0 or _CONTRADICTION_EVICTED_COUNT > 0
        ):
            _CONTRADICTION_TOTAL_RECORDED = 0
            _CONTRADICTION_EVICTED_COUNT = 0
            _CONTRADICTION_LAST_EVICTION_TS = None
        if (
            CONTRADICTION_JOURNAL.maxlen is not None
            and len(CONTRADICTION_JOURNAL) >= CONTRADICTION_JOURNAL.maxlen
        ):
            _CONTRADICTION_EVICTED_COUNT += 1
            _CONTRADICTION_LAST_EVICTION_TS = now_iso
        _CONTRADICTION_TOTAL_RECORDED += 1
        CONTRADICTION_JOURNAL.append(entry)
    return entry


def get_recent_contradictions(
    tenant_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return recent contradiction entries (newest first), optionally filtered by tenant_id."""
    if limit <= 0:
        return []
    with _CONTRADICTION_JOURNAL_LOCK:
        items = list(CONTRADICTION_JOURNAL)
    if tenant_id is not None:
        items = [e for e in items if e.get("tenant_id") == tenant_id]
    items.reverse()
    return items[:limit]


def get_contradiction_journal_coverage(
    window_start: datetime | str | None = None,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Report contradiction counts along with ring-buffer retention-boundary coverage."""
    with _CONTRADICTION_JOURNAL_LOCK:
        items = list(CONTRADICTION_JOURNAL)
        evicted = _CONTRADICTION_EVICTED_COUNT if items else 0
        last_eviction_ts = (
            _CONTRADICTION_LAST_EVICTION_TS if items and _CONTRADICTION_EVICTED_COUNT > 0 else None
        )
        capacity = CONTRADICTION_JOURNAL.maxlen

    earliest_retained_ts: str | None = items[0]["timestamp"] if items else None
    earliest_retained_dt = _parse_utc_datetime(earliest_retained_ts)
    window_start_dt = _parse_utc_datetime(window_start)
    window_start_iso = window_start_dt.isoformat() if window_start_dt is not None else None

    matched = [e for e in items if tenant_id is None or e.get("tenant_id") == tenant_id]
    if window_start_dt is not None:
        matched = [
            e
            for e in matched
            if (e_dt := _parse_utc_datetime(e.get("timestamp"))) is not None
            and e_dt >= window_start_dt
        ]

    if evicted > 0 and (
        window_start_dt is None
        or (earliest_retained_dt is not None and earliest_retained_dt > window_start_dt)
    ):
        coverage = "lower_bound"
        coverage_lapse = True
    else:
        coverage = "full"
        coverage_lapse = False

    return {
        "count": len(matched),
        "retained_total": len(items),
        "capacity": capacity,
        "evicted_count": evicted,
        "last_eviction_ts": last_eviction_ts,
        "earliest_retained_ts": earliest_retained_ts,
        "window_start": window_start_iso,
        "coverage": coverage,
        "coverage_lapse": coverage_lapse,
    }


def attest_audit_window(
    window_start: datetime | str | None = None,
    window_end: datetime | str | None = None,
    tenant_id: str | None = None,
    *,
    quiesced: bool = False,
) -> dict[str, Any]:
    """Issue a pure-CPU O(1) audit-window retention attestation over CONTRADICTION_JOURNAL."""
    cov = get_contradiction_journal_coverage(window_start=window_start, tenant_id=tenant_id)
    start_dt = _parse_utc_datetime(window_start)
    if start_dt is None:
        start_dt = _parse_utc_datetime(cov["earliest_retained_ts"]) or datetime.now(UTC)
    end_dt = _parse_utc_datetime(window_end) or datetime.now(UTC)

    if cov["coverage_lapse"]:
        status = "provisional"
        downgrade_reason = "window_start_precedes_earliest_retained"
    else:
        status = "durable"
        downgrade_reason = ""

    return {
        "snapshot_id": uuid4().hex[:12],
        "tenant_id": tenant_id or "",
        "window_start_ts": start_dt.isoformat(),
        "window_end_ts": end_dt.isoformat(),
        "earliest_retained_ts": cov["earliest_retained_ts"],
        "evicted_count_at_claim": cov["evicted_count"],
        "retained_total_at_claim": cov["retained_total"],
        "quiesced": bool(quiesced),
        "coverage": cov["coverage"],
        "status": status,
        "downgrade_reason": downgrade_reason,
        "attested_at": datetime.now(UTC).isoformat(),
    }


def verify_window_attestation(
    attestation: dict[str, Any],
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Verify whether a prior audit-window attestation remains durable or lapsed to provisional."""
    eff_tenant = tenant_id if tenant_id is not None else (attestation.get("tenant_id") or None)
    win_start = attestation.get("window_start_ts")
    cov = get_contradiction_journal_coverage(window_start=win_start, tenant_id=eff_tenant)

    win_start_dt = _parse_utc_datetime(win_start)
    cur_earliest_dt = _parse_utc_datetime(cov["earliest_retained_ts"])
    evicted_at_claim = int(attestation.get("evicted_count_at_claim") or 0)

    if attestation.get("status") == "provisional":
        status = "provisional"
        downgrade_reason = str(attestation.get("downgrade_reason") or "already_provisional")
    elif attestation.get("quiesced") is True and cov["evicted_count"] == evicted_at_claim:
        status = "durable"
        downgrade_reason = ""
    elif cov["coverage_lapse"] or (
        cov["evicted_count"] > evicted_at_claim
        and (cur_earliest_dt is None or win_start_dt is None or cur_earliest_dt > win_start_dt)
    ):
        status = "provisional"
        downgrade_reason = "window_evicted_beyond_claim_start"
    else:
        status = "durable"
        downgrade_reason = ""

    return {
        **attestation,
        "status": status,
        "downgrade_reason": downgrade_reason,
        "current_earliest_retained_ts": cov["earliest_retained_ts"],
        "current_evicted_count": cov["evicted_count"],
        "verified_at": datetime.now(UTC).isoformat(),
    }


# Question words and sentence-initial auxiliaries that are capitalized by position
# rather than because they are proper-noun entities.
_QUESTION_STARTERS = frozenset(
    {
        "what",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "which",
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
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "with",
        "about",
        "if",
        "tell",
        "describe",
        "explain",
        "list",
        "name",
        "give",
    }
)

_STOPWORDS = _QUESTION_STARTERS | frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "of",
        "by",
        "as",
        "into",
        "like",
        "through",
        "after",
        "over",
        "between",
        "out",
        "against",
        "during",
        "without",
        "before",
        "under",
        "around",
        "among",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "me",
        "you",
        "him",
        "she",
        "he",
        "they",
        "them",
        "we",
        "us",
        "this",
        "that",
        "these",
        "those",
        "any",
        "some",
        "all",
        "both",
        "each",
        "ever",
        "much",
        "many",
        "kind",
        "type",
        "time",
        "day",
        "year",
        "week",
        "month",
        "user",
    }
)

_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]{2,}\b")
_ACRONYM_RE = re.compile(r"^[A-Z0-9]{2,}$")
_CALENDAR_WORDS = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "spring",
        "summer",
        "autumn",
        "fall",
        "winter",
    }
)
_HYPOTHETICAL_RE = re.compile(
    r"(?:^\s*(?:would|could|might|should|is\s+it\s+likely|do\s+you\s+think)\b|"
    r"\b(?:likely|probably|might\s+\w+|considered\s+(?:a\s+|an\s+)?\w+|financial\s+status|personality\s+traits)\b)",
    re.IGNORECASE,
)
_COGNITIVE_CUE_RE = re.compile(r"^\s*(?:[AB]|Speaker\s*[AB]|User|Assistant)\s*:", re.IGNORECASE)
_SELF_REFLECTION_CUE_RE = re.compile(
    r"^\s*(?:do\s+you\s+think\s+i(?:'m|\s+am|\s+was|\s+should|\s+might|\s+can|\s+could|\s+have)?\b|"
    r"should\s+i\b|would\s+you\s+recommend\s+(?:i|me)\b|"
    r"am\s+i\s+(?:being|overreacting|too|wrong|crazy)\b|"
    r"why\s+do\s+i\s+(?:feel|keep|always|never|get|hate|avoid|worry)\b|"
    r"how\s+(?:do|can|should)\s+i\s+(?:deal|cope|handle|stop|avoid|feel|decide|manage)\b|"
    r"what\s+should\s+i\b|"
    r"is\s+it\s+(?:normal|weird|okay|ok|bad|wrong)\s+(?:that|for\s+me|if\s+i)\b|"
    r"have\s+you\s+ever\s+felt\b)",
    re.IGNORECASE,
)
_FACTUAL_WH_RE = re.compile(
    r"^\s*(?:when\s+(?:did|was|were|will|has|have|had)\b|"
    r"what\s+(?:did|was|were|books?|activities|hobbies|places|things|projects|items|"
    r"countries|events|instruments|sports|movies|songs|pets|time|date|year|month|kind|type)\b|"
    r"where\s+(?:did|was|were|has|have|is|are)\b|"
    r"who\s+(?:did|was|were|is|are|has|have)\b|"
    r"which\s+|how\s+(?:many|long|much|often|old|far)\b)",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:never|not|no\s+longer|didn't|did\s+not|don't|do\s+not|doesn't|does\s+not|"
    r"haven't|have\s+not|hasn't|has\s+not|won't|will\s+not|can't|cannot|couldn't|"
    r"could\s+not|stopped|quit|avoid|refuse|refused)\b",
    re.IGNORECASE,
)
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("married", "divorced"),
    ("married", "single"),
    ("married", "unmarried"),
    ("vegetarian", "meat"),
    ("vegan", "dairy"),
    ("love", "hate"),
    ("loves", "hates"),
    ("like", "dislike"),
    ("likes", "dislikes"),
    ("bought", "sold"),
    ("buy", "sold"),
    ("kept", "sold"),
    ("alive", "died"),
    ("alive", "deceased"),
    ("employed", "unemployed"),
    ("hired", "fired"),
    ("won", "lost"),
    ("started", "stopped"),
    ("started", "quit"),
    ("accepted", "rejected"),
    ("accepted", "declined"),
    ("always", "never"),
)
_SPEAKER_TEXT_RE = re.compile(r"^\s*([A-Z][a-zA-Z0-9]{1,20})\s*(?::|said\b)")
_YEAR_RE = re.compile(r"\b(?:19\d{2}|20\d{2})\b")
_QUOTED_RE = re.compile(r"['\"]([^'\"]{3,40})['\"]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_WHAT_SAID_PREFIX_RE = re.compile(r"^\s*what\s+(?:did|does|has)\s+", re.IGNORECASE)
_SAY_WORD_RE = re.compile(r"\bsay\b", re.IGNORECASE)


def _is_what_said_query(query: str) -> bool:
    """Linear-time check for 'what did/does/has ... say' queries without ReDoS backtracking."""
    first_line = query.split("\n", 1)[0]
    prefix_match = _WHAT_SAID_PREFIX_RE.match(first_line)
    return bool(prefix_match and _SAY_WORD_RE.search(first_line, prefix_match.end()))


@dataclass
class RealityMonitorVerdict:
    """Result of CA1 / Orbitofrontal presupposition verification."""

    has_mismatch: bool = False
    grounded_anchors: list[str] = field(default_factory=list)
    unverified_presuppositions: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verification_status: str = "supported"
    mismatch_evidence: list[str] = field(default_factory=list)
    unanchored_verified_ids: list[str] = field(default_factory=list)


class CA1RealityMonitor:
    """Verifies query presuppositions against retrieved CA3/Neocortical memory traces."""

    @classmethod
    def inspect(cls, query: str, memories: list[Any]) -> RealityMonitorVerdict:
        """Compare query presuppositions against retrieved memories."""
        from .span_verification import is_unanchored_verified_metadata

        verdict = RealityMonitorVerdict()
        if memories:
            for m in memories:
                rec = getattr(m, "record", m)
                meta = getattr(rec, "metadata", None)
                if is_unanchored_verified_metadata(meta):
                    verdict.unanchored_verified_ids.append(str(getattr(rec, "id", "")))
            if len(verdict.unanchored_verified_ids) == len(memories):
                verdict.verification_status = "unanchored_verified"
        if not query or not memories or len(query.strip()) < 12:
            return verdict

        # Never emit false-premise warnings on open-ended Cognitive dialogue or self-reflection cues
        q_stripped = query.strip()
        if _COGNITIVE_CUE_RE.match(q_stripped):
            body_q = _COGNITIVE_CUE_RE.sub("", q_stripped, count=1).strip()
            if (
                not body_q.endswith("?")
                or _SELF_REFLECTION_CUE_RE.match(body_q)
                or not _FACTUAL_WH_RE.match(body_q)
            ):
                return verdict
        elif _SELF_REFLECTION_CUE_RE.match(q_stripped):
            return verdict

        corpus_parts: list[str] = []
        for m in memories:
            rec = getattr(m, "record", m)
            txt = str(getattr(rec, "text", "") or "")
            meta = getattr(rec, "metadata", None) or {}
            ts = getattr(rec, "timestamp", None)
            ts_str = (
                ts.strftime("%Y-%m-%d %B %Y") if ts is not None and hasattr(ts, "strftime") else ""
            )
            ev_disp = str(meta.get("event_date_display") or meta.get("event_date") or "")
            spk_meta = str(meta.get("speaker") or "")
            corpus_parts.append(f"{txt} {ts_str} {ev_disp} {spk_meta}")
        combined_lower = " \n ".join(corpus_parts).lower()
        corpus_words = set(_WORD_RE.findall(combined_lower))
        if not corpus_words:
            return verdict

        is_hypothetical = bool(_HYPOTHETICAL_RE.search(query))

        # 1. Extract specific presupposed anchors from the query:
        #    - non-initial capitalized proper nouns (excluding acronyms & calendar month/season words)
        #    - 4-digit years (e.g., 2022, 2024)
        #    - quoted phrases
        proper_candidates: list[str] = []
        tokens_raw = query.strip().split()
        for match in _PROPER_NOUN_RE.finditer(query):
            word = match.group(0)
            w_low = word.lower()
            if w_low in _STOPWORDS or w_low in _CALENDAR_WORDS or _ACRONYM_RE.match(word):
                continue
            # If it's the very first word of the query, only treat it as a proper anchor
            # if it isn't a common verb/noun starter
            if match.start() == 0 and tokens_raw and w_low in _QUESTION_STARTERS:
                continue
            if word not in proper_candidates:
                proper_candidates.append(word)

        years = _YEAR_RE.findall(query)
        quoted = [q.strip() for q in _QUOTED_RE.findall(query) if len(q.strip()) >= 3]

        specific_anchors = list(dict.fromkeys([*proper_candidates, *years, *quoted]))
        q_content_words = [
            w for w in _WORD_RE.findall(query.lower()) if w not in _STOPWORDS and len(w) > 3
        ]
        grounded_content = [w for w in q_content_words if w in corpus_words]

        grounded: list[str] = []
        unverified: list[str] = []
        for anchor in specific_anchors:
            a_low = anchor.lower()
            anchor_tokens = _WORD_RE.findall(a_low)
            # Match exact, token-subset, or nickname prefix (e.g. "Mel" -> "Melanie")
            is_prefix_match = len(a_low) >= 3 and any(
                w.startswith(a_low) and len(w) <= len(a_low) + 6 for w in corpus_words
            )
            if (
                a_low in combined_lower
                or is_prefix_match
                or (anchor_tokens and all(t in corpus_words for t in anchor_tokens))
            ):
                grounded.append(anchor)
            else:
                unverified.append(anchor)

        # Skip Stage 1 presupposition warnings on hypothetical / common-sense questions
        # ("Would Caroline likely have Dr. Seuss books?") where the entity is intentionally
        # introduced by the question to test world-knowledge inference rather than a trap.
        if (
            specific_anchors
            and not is_hypothetical
            and unverified
            and (grounded or (grounded_content and len(memories) >= 2))
        ):
            verdict.has_mismatch = True
            verdict.grounded_anchors = grounded or grounded_content[:3]
            verdict.unverified_presuppositions = unverified
            unv_str = ", ".join(f"'{u}'" for u in unverified[:3])
            grd_str = ", ".join(f"'{g}'" for g in verdict.grounded_anchors[:3])
            verdict.warnings.append(
                f"Reality Monitoring (CA1 Presupposition Note): {unv_str} is not explicitly "
                f"named in retrieved memories matching {grd_str}. Verify carefully before "
                f"confirming {unv_str}; if related evidence supports an answer, use it without "
                f"fabricating unsupported details."
            )

        # 2. Hippocampal Relational Speaker-Topic Binding (detects speaker-swap traps where
        #    both Person A and Person B appear in the conversation, the query asks about
        #    Person A doing Topic X, but every retrieved memory about Topic X is spoken by
        #    or attributed to Person B rather than Person A).
        query_persons = [p for p in proper_candidates if len(p) >= 3]
        topic_words = [
            w
            for w in q_content_words
            if w not in {p.lower() for p in query_persons} and len(w) >= 4
        ]
        if not is_hypothetical and len(query_persons) == 1 and topic_words:
            target_person = query_persons[0]
            target_low = target_person.lower()
            topic_hits_target = 0
            topic_hits_other_speakers: dict[str, int] = {}
            top_hit_other_speakers: dict[str, int] = {}
            top_hit_target = 0
            matched_topics: set[str] = set()

            for mem_idx, mem in enumerate(memories):
                rec = getattr(mem, "record", mem)
                text = str(getattr(rec, "text", "") or "")
                meta = getattr(rec, "metadata", None) or {}
                t_low = text.lower()
                hit_kws = [w for w in topic_words if w in t_low]
                if not hit_kws:
                    continue
                matched_topics.update(hit_kws)
                # Extract speaker from metadata first (Postgres records store speaker in metadata
                # and/or prefix text with "Melanie said, ..."), then fall back to text prefix.
                speaker = str(meta.get("speaker") or "").strip()
                if not speaker:
                    m_spk = _SPEAKER_TEXT_RE.match(text)
                    speaker = m_spk.group(1) if m_spk else ""
                spk_low = speaker.lower()
                # Check if target person is the speaker (including nickname prefix Mel -> Melanie)
                is_target_speaker = bool(
                    spk_low
                    and (
                        spk_low == target_low
                        or (len(target_low) >= 3 and spk_low.startswith(target_low))
                        or (len(spk_low) >= 3 and target_low.startswith(spk_low))
                    )
                )
                # Also check if text talks ABOUT target_person (ignoring salutation "Thanks, Caroline!"
                # or "Hey Caroline," at the start/end of another speaker's turn)
                body_no_salutation = re.sub(
                    r"\b(?:hey|hi|thanks|thank you|wow|yep|yeah|haha|oh)\s*,?\s*"
                    + re.escape(target_low)
                    + r"\b",
                    "",
                    t_low,
                )
                # Strip leading "Speaker said," before checking body mentions
                body_clean = re.sub(r"^\s*[a-z]+\s+said\s*,\s*", "", body_no_salutation)
                mentions_target_substantively = target_low in body_clean
                if is_target_speaker:
                    topic_hits_target += 1
                    if mem_idx < 6:
                        top_hit_target += 1
                elif speaker and not mentions_target_substantively:
                    topic_hits_other_speakers[speaker] = (
                        topic_hits_other_speakers.get(speaker, 0) + 1
                    )
                    if mem_idx < 6:
                        top_hit_other_speakers[speaker] = top_hit_other_speakers.get(speaker, 0) + 1

            total_other = sum(topic_hits_other_speakers.values())
            top_other = sum(top_hit_other_speakers.values())
            if (topic_hits_target == 0 and total_other >= 2) or (
                top_hit_target == 0 and top_other >= 2
            ):
                src_map = top_hit_other_speakers if top_other >= 2 else topic_hits_other_speakers
                other_spk = max(src_map.items(), key=lambda kv: kv[1])[0]
                topics_str = ", ".join(f"'{t}'" for t in sorted(matched_topics)[:3])
                verdict.has_mismatch = True
                verdict.contradictions.append(f"speaker_swap:{target_person}->{other_spk}")
                verdict.mismatch_evidence.append(
                    f"Speaker attribution mismatch: memories about {topics_str} belong to "
                    f"{other_spk}, not {target_person}."
                )
                verdict.warnings.append(
                    f"Reality Monitoring (CA1 Speaker-Attribution Alert): Top retrieved memories "
                    f"about {topics_str} are by {other_spk}, NOT {target_person}. "
                    f"Do NOT answer using {other_spk}'s actions, items, or plans as if they were "
                    f"{target_person}'s; if there is no record of {target_person} doing this, "
                    f'reply ONLY: "I don\'t have information about that from our previous conversations."'
                )

        # 3. Explicit negation / antonym contradiction against a matched entity anchor
        matched_anchors = [g.lower() for g in grounded] if grounded else grounded_content[:3]
        if not is_hypothetical and matched_anchors and not _NEGATION_RE.search(query):
            q_word_tokens = set(_WORD_RE.findall(query.lower()))
            mem_texts = [
                str(getattr(getattr(m, "record", m), "text", "") or "").strip() for m in memories
            ]
            # Check antonym contradictions on matched anchors
            for w_a, w_b in _ANTONYM_PAIRS:
                for q_ant, m_ant in ((w_a, w_b), (w_b, w_a)):
                    if q_ant not in q_word_tokens:
                        continue
                    has_affirming_mem = False
                    contradicting_mems: list[tuple[str, str]] = []
                    for m_txt in mem_texts:
                        m_low = m_txt.lower()
                        m_toks = set(_WORD_RE.findall(m_low))
                        anchor_hit = next((a for a in matched_anchors if a in m_low), None)
                        if not anchor_hit:
                            continue
                        if q_ant in m_toks and m_ant not in m_toks:
                            has_affirming_mem = True
                        elif m_ant in m_toks and q_ant not in m_toks:
                            contradicting_mems.append((anchor_hit, m_txt))
                    if contradicting_mems and not has_affirming_mem:
                        anc, sample_txt = contradicting_mems[0]
                        proof = (
                            f"Antonym conflict ('{q_ant}' vs '{m_ant}') for '{anc}': "
                            f"{sample_txt[:140]}"
                        )
                        verdict.has_mismatch = True
                        verdict.contradictions.append(f"antonym_contradiction:{q_ant}->{m_ant}")
                        verdict.mismatch_evidence.append(proof)
                        verdict.warnings.append(
                            f"Reality Monitoring (CA1 Contradiction Alert): {proof}"
                        )
                        break

            # Check explicit negation polarity flip on matched entity + topic/anchor
            if not verdict.contradictions and not _is_what_said_query(query):
                for anc in matched_anchors:
                    neg_hits: list[str] = []
                    pos_hits = 0
                    shared_targets = [
                        w
                        for w in (q_content_words or [anc])
                        if w != anc and w not in _STOPWORDS and len(w) >= 4
                    ]
                    check_targets = shared_targets or [anc]
                    for m_txt in mem_texts:
                        m_low = m_txt.lower()
                        if anc not in m_low:
                            continue
                        m_words = _WORD_RE.findall(m_low)
                        if not any(t in m_words for t in check_targets):
                            continue
                        m_neg = _NEGATION_RE.search(m_low)
                        if m_neg:
                            # Verify negation precedes a matched target or anchor within 6 words
                            neg_pos = m_neg.start()
                            tail_words = _WORD_RE.findall(m_low[neg_pos:])[:7]
                            if anc in tail_words or any(t in tail_words for t in check_targets):
                                neg_hits.append(m_txt)
                        else:
                            pos_hits += 1
                    if neg_hits and pos_hits == 0:
                        proof = f"Negation contradiction on '{anc}': {neg_hits[0][:140]}"
                        verdict.has_mismatch = True
                        verdict.contradictions.append(f"negation_contradiction:{anc}")
                        verdict.mismatch_evidence.append(proof)
                        verdict.warnings.append(
                            f"Reality Monitoring (CA1 Contradiction Alert): {proof}"
                        )
                        break

        if verdict.contradictions or verdict.mismatch_evidence:
            verdict.verification_status = "diagnostic_contradiction"
        elif verdict.unverified_presuppositions or verdict.has_mismatch:
            verdict.verification_status = "unverified_incomplete"
        elif len(verdict.unanchored_verified_ids) == len(memories):
            verdict.verification_status = "unanchored_verified"
        else:
            verdict.verification_status = "supported"

        return verdict
