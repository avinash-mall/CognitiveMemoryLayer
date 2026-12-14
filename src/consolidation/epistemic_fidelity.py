"""Pure-CPU, zero-IO epistemic & deontic compaction fidelity evaluator.

Detects loss of negations, hedges, deontic holds/prohibitions, numbers, open
questions, and deontic modality drift during memory consolidation and forgetting
compression, producing bounded preserved decision spans, confidence ceilings,
compaction lineage, and fidelity watermarks.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

_NEGATION_TOKENS: frozenset[str] = frozenset(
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
    }
)

_HOLD_DEONTIC_TOKENS: frozenset[str] = frozenset(
    {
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
    }
)

_HEDGE_TOKENS: frozenset[str] = frozenset(
    {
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

_DISSENT_TOKENS: frozenset[str] = frozenset(
    {
        "disputed",
        "contested",
        "disagree",
        "disagreed",
        "objection",
        "dissent",
        "dissented",
        "veto",
        "vetoed",
        "counterproposal",
        "pushback",
    }
)

MTT_EPISTEMIC_TOKENS: frozenset[str] = (
    _NEGATION_TOKENS | _HOLD_DEONTIC_TOKENS | _HEDGE_TOKENS | _DISSENT_TOKENS
)

_CONTRACTION_RE = re.compile(r"([a-z])['\u2019]t\b")
_WORD_RE = re.compile(r"[a-z0-9]+")
_DIGIT_TOKEN_RE = re.compile(r"\b\w*\d\w*\b")
_OPEN_QUESTION_RE = re.compile(
    r"\b(?:whether|tbd|under\s+review|open\s+question|undecided)\b",
    re.IGNORECASE,
)
_EXIT_CONDITION_RE = re.compile(
    r"\b(?:until\s+[^.,;!?]{3,60}|revert\s+(?:when|after|if)\s+[^.,;!?]{3,60}|expires?\s+(?:when|after|at|on)\s+[^.,;!?]{3,60}|temporary\b[^.,;!?]{0,40}\b(?:until|while|for)\b[^.,;!?]{3,60})",
    re.IGNORECASE,
)
_DISSENT_RE = re.compile(
    r"\b(?:disputed|contested|disagreed?|objection|dissented?|dissent|pushback|counterproposal|refused\s+to\s+agree)\b",
    re.IGNORECASE,
)
_EXIT_TRIGGER_TOKENS: frozenset[str] = frozenset(
    {"until", "revert", "expire", "expires", "temporary", "while", "for"}
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+|\s*[;\n]+\s*")
_EXPLICIT_RESOLUTION_RE = re.compile(
    r"\b(?:resolved\s+by|superseded\s+by|overruled\s+by|agreed\s+to\s+drop|explicitly\s+waived|retired\s+after)\b",
    re.IGNORECASE,
)
_NUMERIC_LITERAL_RE = re.compile(r"\d+(?:\.\d+)?")
_NUMBER_WORD_MAP: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "once": "1",
    "two": "2",
    "twice": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "twenty": "20",
    "thirty": "30",
    "fifty": "50",
    "hundred": "100",
    "thousand": "1000",
}
_GENERIC_DEONTIC_AUXILIARIES: frozenset[str] = frozenset(
    {
        "must",
        "shall",
        "required",
        "mandatory",
        "should",
        "cannot",
        "never",
        "will",
        "dont",
        "hold",
        "held",
        "holds",
    }
)
_STRONG_DEONTIC_MARKERS: frozenset[str] = (
    _NEGATION_TOKENS | _HOLD_DEONTIC_TOKENS | frozenset({"must", "required", "mandatory", "shall"})
)
_INVERSION_EXCLUDE_TOKENS: frozenset[str] = (
    _GENERIC_DEONTIC_AUXILIARIES
    | _NEGATION_TOKENS
    | _HOLD_DEONTIC_TOKENS
    | frozenset({"before", "after", "until", "unless", "directly"})
)
_VAGUE_HINT_TOKENS: frozenset[str] = frozenset(
    {
        "avoid",
        "soon",
        "periodically",
        "briefly",
        "careful",
        "carefully",
        "occasionally",
        "generally",
        "try",
    }
)
_TEMPORAL_UNIT_TOKENS: frozenset[str] = frozenset(
    {
        "utc",
        "gmt",
        "days",
        "day",
        "hours",
        "hour",
        "minutes",
        "minute",
        "seconds",
        "second",
        "requests",
        "request",
        "friday",
        "fridays",
        "monday",
        "mondays",
        "tuesday",
        "wednesday",
        "thursday",
        "saturday",
        "sunday",
    }
)
_URI_REF_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://\S+$")
_PATH_REF_RE = re.compile(r"^(?:/|\./|\.\./)\S+$")
_TYPED_ID_REF_RE = re.compile(r"^(?:sha256:|urn:|uuid:|msg:|doc:|ep:|fact:)\S+$", re.IGNORECASE)
_UUID_REF_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HEX_HASH_REF_RE = re.compile(r"^[0-9a-fA-F]{12,}$")
_COMPLETED_OUTCOMES: frozenset[str] = frozenset({"succeeded", "completed", "success", "done"})
_CANCELLED_OUTCOMES: frozenset[str] = frozenset(
    {"cancelled", "canceled", "rolled_back", "rollback", "aborted"}
)
_NEGATIVE_CLAIM_RE = re.compile(
    r"\b(?:no\s+matching|not\s+found|none\s+of|found\s+(?:0|zero)|"
    r"no\s+[a-z0-9_-]+\s+(?:found|exist|matched)|0\s+errors?|zero\s+results?)\b",
    re.IGNORECASE,
)
_SCOPE_RADIUS_ANCHOR_RE = re.compile(
    r"\b(?:in\s+first\s+\d+|first\s+\d+\s+rows?|across\s+\d+\s+pages?|checked\s+\d+|"
    r"within\s+[a-z0-9._-]+|in\s+[a-z0-9]+-[a-z0-9_-]+|page_size|rows_examined)\b",
    re.IGNORECASE,
)
_PARAM_FLAG_KV_RE = re.compile(
    r"(?:--?[a-zA-Z0-9][a-zA-Z0-9._-]*(?:=[a-zA-Z0-9._/-]+)?|\b[a-zA-Z][a-zA-Z0-9_]{2,}=\S+)"
)
_PARAM_SEMVER_RE = re.compile(r"\bv?\d+\.\d+\.\d+(?:-[a-zA-Z0-9._-]+)?\b")
_PARAM_HYPHEN_VER_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*-[a-zA-Z0-9]+-v?\d+[a-zA-Z0-9._-]*\b")
_SEMVER_STEM_RE = re.compile(r"^(v?\d+\.\d+)\.\d+")
_HYPHEN_VER_STEM_RE = re.compile(r"-v?\d+[a-zA-Z0-9._-]*$")
_CONSEQUENCE_COST_RE = re.compile(
    r"\b(?:retry\s+storm|outage|burned\s+\d+|tokens?\s+burned|blast\s+radius|"
    r"corrupt(?:ed|ion)|downtime|incident|rolled\s+back|data\s+loss|\d+-hour)\b",
    re.IGNORECASE,
)
_CHOICE_SLASH_RE = re.compile(
    r"(?<![:/.\w])([A-Za-z0-9_-]{2,24}(?:/[A-Za-z0-9_-]{2,24}){2,})(?![/\w])"
)
_CHOICE_COLON_LIST_RE = re.compile(r"\b[A-Za-z0-9 _-]{3,40}:\s*([^.;!?\n]{5,120})")
_CHOICE_CUE_LIST_RE = re.compile(
    r"(?=\b(?:are|include|includes|including|either|between|among|from|supports?|"
    r"allowed|valid|available)\s+([^.;!?\n]{5,120}))",
    re.IGNORECASE,
)
_CHOICE_SPLIT_RE = re.compile(
    r"\s*,\s*(?:and/or\s+|and\s+|or\s+)?|\s+(?:and/or|and|or)\s+",
    re.IGNORECASE,
)
_CLAUSE_VERB_TOKENS: frozenset[str] = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "fixed",
        "updated",
        "must",
        "should",
        "shall",
        "will",
        "would",
        "can",
        "could",
        "may",
        "might",
    }
)
_FAILED_TRACE_RE = re.compile(
    r"\b(?:(?:exit\s+code|exit\s+status|return\s+code|rc)\s*[=:]?\s*(?!0\b)-?[1-9]\d*|"
    r"sigkill|sigterm|sigsegv|sigabrt|oom-?killed|"
    r"timed?\s+out|timeout\s+after|partial\s+stdout|truncated\s+output|"
    r"dying\s+with|killed\s+before|traceback\s*:|[a-z0-9_]+(?:error|exception))\b",
    re.IGNORECASE,
)
_TARGET_FAILURE_CONTEXT_RE = re.compile(
    r"\b(?:failed|aborted|partial|incomplete|unverified\s+trace|non-?zero\s+exit)\b",
    re.IGNORECASE,
)
_CONTRA_NEG_TOKENS: frozenset[str] = _NEGATION_TOKENS | frozenset(
    {"avoid", "forbid", "forbidden", "prohibit", "prohibited", "disable", "disabled"}
)
_CONTRA_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "and",
        "or",
        "then",
        "if",
        "when",
        "once",
        "always",
        "must",
        "should",
        "shall",
        "do",
        "is",
        "are",
        "be",
        "that",
        "this",
        "it",
        "by",
        "from",
        "as",
        "at",
        "only",
        "silently",
    }
)
_CORE_PRESCRIPTION_VERBS: frozenset[str] = frozenset(
    {
        "retry",
        "retries",
        "retrying",
        "cache",
        "cached",
        "caching",
        "fallback",
        "batch",
        "lock",
        "migrate",
        "deploy",
        "delete",
        "overwrite",
        "ignore",
        "silence",
        "suppress",
        "trust",
        "promote",
        "merge",
        "skip",
        "abort",
        "enable",
        "disable",
    }
)
_SCOPE_BOUND_PROSE_CUES: tuple[str, ...] = (
    "subtask",
    "branch-local",
    "for bulk-import",
    "for migration",
    "during import",
    "temporarily override",
    "override for",
    "only during",
    "scoped to",
    "within branch",
    "local override",
)
_SCOPE_QUALIFYING_TOKENS: frozenset[str] = frozenset(
    {
        "subtask",
        "temporary",
        "temporarily",
        "override",
        "overrides",
        "overridden",
        "during",
        "scoped",
        "scope",
        "branch",
        "local",
        "migration",
        "import",
        "bulk",
    }
)
_DEFAULT_SCOPE_TOKENS: frozenset[str] = frozenset(
    {"default", "global", "parent", "baseline", "standard", "root", "normal"}
)
_EXEMPT_SCOPE_IDS: frozenset[str] = frozenset({"", "global", "root", "default", "tenant", "user"})
_MEASUREMENT_TOPIC_STOPWORDS: frozenset[str] = (
    _GENERIC_DEONTIC_AUXILIARIES
    | _NEGATION_TOKENS
    | frozenset(
        {
            "the",
            "and",
            "for",
            "with",
            "had",
            "was",
            "were",
            "are",
            "has",
            "have",
            "from",
            "into",
            "that",
            "this",
            "per",
            "can",
            "all",
            "one",
            "two",
        }
    )
)


def _extract_choice_items(clause: str) -> list[str]:
    """Extract >=3 concrete enumerated option items from *clause*, or return empty list."""
    slash_m = _CHOICE_SLASH_RE.search(clause)
    if slash_m:
        items = [x.strip(".,;:)\"' ") for x in slash_m.group(1).split("/") if x.strip()]
        if len(items) >= 3:
            return items

    pos = 0
    while True:
        open_idx = clause.find("(", pos)
        if open_idx == -1:
            break
        close_idx = clause.find(")", open_idx + 1)
        if close_idx == -1:
            break
        inner = clause[open_idx + 1 : close_idx].strip()
        if "," in inner:
            parts = [p.strip(".,;:)\"' ") for p in _CHOICE_SPLIT_RE.split(inner)]
            items = [p for p in parts if p]
            if (
                len(items) >= 3
                and all(1 <= len(it.split()) <= 3 for it in items)
                and not any(_tokenize(it) & _CLAUSE_VERB_TOKENS for it in items)
            ):
                return items
        pos = close_idx + 1

    for raw_list in (
        *(m.group(1).strip() for m in _CHOICE_COLON_LIST_RE.finditer(clause)),
        *(m.group(1).strip() for m in _CHOICE_CUE_LIST_RE.finditer(clause) if "," in m.group(1)),
    ):
        parts = [p.strip(".,;:)\"' ") for p in _CHOICE_SPLIT_RE.split(raw_list)]
        items = [p for p in parts if p]
        if (
            len(items) >= 3
            and all(1 <= len(it.split()) <= 3 for it in items)
            and not any(_tokenize(it) & _CLAUSE_VERB_TOKENS for it in items)
        ):
            return items
    return []


# Ordered highest-precedence deontic modality first so e.g. "must not" -> prohibition
_PROHIBITION_RE = re.compile(
    r"\b(?:"
    r"do\s+not|don['\u2019]?t|must\s+not|mustn['\u2019]?t|should\s+not|shouldn['\u2019]?t|"
    r"cannot|can['\u2019]?t|will\s+not|won['\u2019]?t|never|"
    r"forbid(?:den)?|prohibit(?:ed)?|veto(?:ed)?|refus(?:e|ed|ing)|ban(?:ned)?|"
    r"reject(?:ed)?|den(?:y|ied)|cancel(?:led|ed)?|revok(?:e|ed)|abort(?:ed)?"
    r")\b",
    re.IGNORECASE,
)
_HOLD_RE = re.compile(
    r"\b(?:"
    r"on\s+hold|hold|holds|held|defer(?:red)?|postpon(?:e|ed)|paus(?:e|ed)|"
    r"freez(?:e|en|ing)|frozen|revisit|wait\s+until|pending\s+review|under\s+review|"
    r"suspend(?:ed)?"
    r")\b",
    re.IGNORECASE,
)
_OBLIGATION_RE = re.compile(
    r"\b(?:must|required|mandatory|shall)\b",
    re.IGNORECASE,
)
_PERMISSION_RE = re.compile(
    r"\b(?:approved|permitted|allowed|may\s+proceed|granted)\b",
    re.IGNORECASE,
)
_INTENTION_RE = re.compile(
    r"\b(?:plan(?:ning)?\s+to|targeting|scheduled|intend(?:ing|s)?)\b",
    re.IGNORECASE,
)

_STRONG_MODALITIES: frozenset[str] = frozenset({"prohibition", "hold", "obligation"})
_WEAK_MODALITIES: frozenset[str] = frozenset({"permission", "intention", "factual"})
_PRESERVABLE_MODALITIES: frozenset[str] = frozenset(
    {"prohibition", "hold", "obligation", "permission", "refusal"}
)


def _normalize_contractions(text: str) -> str:
    """Normalize English n't contractions (e.g. don't -> dont, can't -> cant)."""
    lowered = text.lower()
    if "'" not in lowered and "\u2019" not in lowered:
        return lowered
    # Handle "can't" -> "cant", "won't" -> "wont", "don't" -> "dont", etc.
    normalized = _CONTRACTION_RE.sub(r"\1t", lowered)
    return normalized


def _tokenize(text: str) -> set[str]:
    if not text:
        return set()
    return set(_WORD_RE.findall(_normalize_contractions(text)))


def _extract_digit_tokens(text: str) -> set[str]:
    if not text:
        return set()
    return set(_DIGIT_TOKEN_RE.findall(text.lower()))


def _normalize_numeric_literal(literal: str) -> str:
    """Strip leading zeros from integer part while preserving decimal precision."""
    if "." in literal:
        int_part, frac_part = literal.split(".", 1)
        return f"{int_part.lstrip('0') or '0'}.{frac_part}"
    return literal.lstrip("0") or "0"


def _extract_numeric_literals(text: str, *, include_decimal_int_part: bool = False) -> set[str]:
    """Extract normalized pure numeric literals from *text*."""
    if not text:
        return set()
    literals: set[str] = set()
    for raw in _NUMERIC_LITERAL_RE.findall(text):
        norm = _normalize_numeric_literal(raw)
        literals.add(raw)
        literals.add(norm)
        if include_decimal_int_part and "." in norm:
            literals.add(norm.split(".", 1)[0])
    return literals


def classify_deontic_modality(text: str) -> str:
    """Classify the dominant deontic modality of *text* using precompiled regexes."""
    if not text:
        return "factual"
    if _PROHIBITION_RE.search(text):
        return "prohibition"
    if _HOLD_RE.search(text):
        return "hold"
    if _OBLIGATION_RE.search(text):
        return "obligation"
    if _PERMISSION_RE.search(text):
        return "permission"
    if _INTENTION_RE.search(text):
        return "intention"
    return "factual"


def _extract_open_question_cues(text: str) -> set[str]:
    cues: set[str] = set()
    if "?" in text:
        cues.add("?")
    for m in _OPEN_QUESTION_RE.finditer(text):
        cues.add(m.group(0).lower())
    return cues


def _count_dropped_exit_conditions(clean_sources: list[str], tgt_tokens: set[str]) -> int:
    """Count source exit conditions whose trigger or condition tokens were dropped."""
    dropped = 0
    for src in clean_sources:
        for m in _EXIT_CONDITION_RE.finditer(src):
            m_tokens = _tokenize(m.group(0))
            if not m_tokens:
                continue
            missing_triggers = bool((m_tokens & _EXIT_TRIGGER_TOKENS) - tgt_tokens)
            cond_tokens = m_tokens - _EXIT_TRIGGER_TOKENS
            cond_overlap = (
                (len(cond_tokens & tgt_tokens) / len(cond_tokens)) if cond_tokens else 1.0
            )
            if missing_triggers or cond_overlap < 0.5:
                dropped += 1
    return dropped


def evaluate_compaction_fidelity(
    source_texts: list[str],
    target_text: str,
    *,
    source_ids: list[str] | None = None,
    source_confidences: list[float] | None = None,
    source_metadata: list[dict[str, Any]] | None = None,
    base_target_confidence: float = 0.8,
    transform_type: str = "consolidate",
    generation: int = 1,
    max_preservation_token_share: float = 0.25,
    stage_name: str | None = None,
    stage_version: str | None = None,
    prior_stage_links: list[dict[str, Any]] | None = None,
    author_agent: str | None = None,
    session_id: str | None = None,
    check_caring_subject: bool = True,
) -> dict[str, Any]:
    """Evaluate epistemic and deontic fidelity of a compacted/consolidated target text."""
    clean_sources = [s for s in source_texts if isinstance(s, str) and s]
    tgt_str = target_text or ""

    src_tokens: set[str] = set()
    src_digits: set[str] = set()
    src_num_literals: set[str] = set()
    src_q_cues: set[str] = set()
    source_modalities: list[str] = []
    strong_source_clauses: list[str] = []
    seen_strong_clauses: set[str] = set()
    source_clause_tokens: list[tuple[str, set[str]]] = []

    for src in clean_sources:
        src_tokens |= _tokenize(src)
        src_digits |= _extract_digit_tokens(src)
        src_num_literals |= _extract_numeric_literals(src, include_decimal_int_part=True)
        src_q_cues |= _extract_open_question_cues(src)
        if src.strip():
            source_modalities.append(classify_deontic_modality(src))
        source_clause_tokens.append((src, _tokenize(src)))
        for raw_clause in _CLAUSE_SPLIT_RE.split(src):
            clause = raw_clause.strip()
            if not clause:
                continue
            if classify_deontic_modality(clause) in _STRONG_MODALITIES:
                c_low = clause.lower()
                if c_low not in seen_strong_clauses:
                    seen_strong_clauses.add(c_low)
                    strong_source_clauses.append(clause)

    tgt_tokens = _tokenize(tgt_str)
    tgt_digits = _extract_digit_tokens(tgt_str)
    tgt_num_literals = {
        _normalize_numeric_literal(raw) for raw in _NUMERIC_LITERAL_RE.findall(tgt_str)
    }
    tgt_num_literals_all = _extract_numeric_literals(tgt_str)
    tgt_q_cues = _extract_open_question_cues(tgt_str)
    target_modality = classify_deontic_modality(tgt_str)
    tgt_clause_info: list[tuple[str, str, set[str]]] = []
    for raw_tc in _CLAUSE_SPLIT_RE.split(tgt_str):
        tc = raw_tc.strip()
        if tc:
            tgt_clause_info.append((tc, classify_deontic_modality(tc), _tokenize(tc)))
    if not tgt_clause_info and tgt_str.strip():
        tgt_clause_info.append((tgt_str.strip(), target_modality, tgt_tokens))

    dropped_tokens = src_tokens - tgt_tokens
    dropped_negations = len(dropped_tokens & _NEGATION_TOKENS)
    dropped_hedges = len(dropped_tokens & _HEDGE_TOKENS)
    dropped_deontic_holds = len(dropped_tokens & _HOLD_DEONTIC_TOKENS)
    dropped_numbers = len(src_digits - tgt_digits)
    dropped_open_questions = len(src_q_cues - tgt_q_cues)
    dropped_exit_conditions = _count_dropped_exit_conditions(clean_sources, tgt_tokens)
    dropped_dissent = len(dropped_tokens & _DISSENT_TOKENS)

    # Multi-constraint priority drift / live-tension flattening (#81)
    unsustained_strong_clauses: set[str] = set()
    dropped_constraint_tensions = 0
    priority_drift = False
    silently_resolved = False
    if len(strong_source_clauses) >= 2 and not _EXPLICIT_RESOLUTION_RE.search(tgt_str):
        tgt_strong_clauses: list[set[str]] = [
            _tokenize(tc.strip())
            for tc in _CLAUSE_SPLIT_RE.split(tgt_str)
            if tc.strip() and classify_deontic_modality(tc.strip()) in _STRONG_MODALITIES
        ]
        surviving_strong_clauses = 0
        for s_clause in strong_source_clauses:
            c_tokens = _tokenize(s_clause)
            content_words = {w for w in c_tokens if len(w) >= 4} - _GENERIC_DEONTIC_AUXILIARIES
            match_pool = content_words if content_words else c_tokens
            survived_in_clause = any(
                (len(match_pool & tc_toks) / max(1, len(match_pool))) >= 0.4
                for tc_toks in tgt_strong_clauses
            )
            marker_tokens = c_tokens & _STRONG_DEONTIC_MARKERS
            survived_globally = (
                (len(match_pool & tgt_tokens) / max(1, len(match_pool))) >= 0.5
                and bool(marker_tokens)
                and marker_tokens <= tgt_tokens
            )
            if survived_in_clause or survived_globally:
                surviving_strong_clauses += 1
            else:
                unsustained_strong_clauses.add(s_clause.lower())
        dropped_constraint_tensions = len(strong_source_clauses) - surviving_strong_clauses
        if surviving_strong_clauses < len(strong_source_clauses):
            priority_drift = True
            silently_resolved = True

    # Minted / unreferenced numbers guard (#82 rev 2 / #49 rev 15)
    allowed_num_literals = (
        src_num_literals
        | {_NUMBER_WORD_MAP[w] for w in src_tokens if w in _NUMBER_WORD_MAP}
        | {str(len(clean_sources))}
    )
    minted_num_set = {n for n in tgt_num_literals if n not in allowed_num_literals}
    minted_numbers = len(minted_num_set)

    modality_drift = any(m in _STRONG_MODALITIES for m in source_modalities) and (
        target_modality in _WEAK_MODALITIES
    )

    # Deontic constraint ledger: modality inversions & hint degradations (#88 + #86)
    modality_inversions = 0
    hint_degradations = 0
    total_deontic_clauses = 0
    intact_deontic_clauses = 0
    force_preserve_clauses: set[str] = set()
    deontic_audit_mods = {"prohibition", "hold", "obligation", "permission"}

    for src in clean_sources:
        for raw_clause in _CLAUSE_SPLIT_RE.split(src):
            clause = raw_clause.strip()
            if not clause:
                continue
            mod = classify_deontic_modality(clause)
            if mod not in deontic_audit_mods:
                continue
            total_deontic_clauses += 1
            c_tokens = _tokenize(clause)
            content_tokens = {w for w in c_tokens if len(w) >= 4} - _INVERSION_EXCLUDE_TOKENS
            inverted_this = False
            degraded_this = False

            if mod in {"prohibition", "hold"} and content_tokens:
                for _tc_str, tc_mod, tc_toks in tgt_clause_info:
                    shared = len(content_tokens & tc_toks)
                    matched_topic = (
                        shared >= 1
                        if len(content_tokens) <= 2
                        else (shared / len(content_tokens)) >= 0.4
                    )
                    if (
                        matched_topic
                        and tc_mod not in {"prohibition", "hold"}
                        and not (tc_toks & _NEGATION_TOKENS)
                        and not (tc_toks & _HOLD_DEONTIC_TOKENS)
                    ):
                        inverted_this = True
                        break

            if mod in _STRONG_MODALITIES and content_tokens:
                c_nums = _extract_numeric_literals(clause)
                c_digits = _extract_digit_tokens(clause)
                c_exit = bool(_EXIT_CONDITION_RE.search(clause))
                c_temporal = c_tokens & _TEMPORAL_UNIT_TOKENS
                has_anchors = bool(c_nums or c_digits or c_exit or c_temporal)
                if has_anchors and (len(content_tokens & tgt_tokens) / len(content_tokens)) >= 0.25:
                    dropped_anchor = (
                        (bool(c_nums) and not (c_nums <= tgt_num_literals_all))
                        or (bool(c_digits) and not (c_digits <= tgt_digits))
                        or (c_exit and _count_dropped_exit_conditions([clause], tgt_tokens) > 0)
                        or (bool(c_temporal) and not (c_temporal <= tgt_tokens))
                    )
                    softened_to_hint = (target_modality not in _STRONG_MODALITIES) or bool(
                        tgt_tokens & _VAGUE_HINT_TOKENS
                    )
                    if dropped_anchor or (softened_to_hint and not inverted_this):
                        degraded_this = True

            if inverted_this:
                modality_inversions += 1
                force_preserve_clauses.add(clause.lower())
            if degraded_this:
                hint_degradations += 1
                force_preserve_clauses.add(clause.lower())

            is_intact = (
                not inverted_this
                and not degraded_this
                and clause.lower() not in unsustained_strong_clauses
                and (mod not in _STRONG_MODALITIES or target_modality in _STRONG_MODALITIES)
            )
            if is_intact:
                intact_deontic_clauses += 1

    constraint_survival_rate = (
        round(intact_deontic_clauses / total_deontic_clauses, 4)
        if total_deontic_clauses > 0
        else 1.0
    )

    # Reconstructed provenance copy-forward (#90)
    is_reconstructed_provenance = any(
        isinstance(sm, dict)
        and (
            sm.get("provenance_kind") == "reconstructed"
            or sm.get("refill_source") == "inferred_rebuild"
        )
        for sm in (source_metadata or [])
    )

    # Derivation-time modality inheritance / anti trust-laundering (#100)
    src_has_hedges = bool(src_tokens & _HEDGE_TOKENS)
    nonempty_sources = [s for s in clean_sources if s.strip()]
    unhedged_strong_sources = sum(
        1
        for s, m in zip(nonempty_sources, source_modalities, strict=False)
        if m in _STRONG_MODALITIES and not (_tokenize(s) & _HEDGE_TOKENS)
    )
    modality_hardening = (target_modality in _STRONG_MODALITIES) and (
        (all(m in _WEAK_MODALITIES for m in source_modalities) and bool(source_modalities))
        or (src_has_hedges and dropped_hedges > 0 and unhedged_strong_sources == 0)
    )
    if modality_hardening or (src_has_hedges and unhedged_strong_sources == 0):
        inherited_modality = "tentative"
    elif len(clean_sources) >= 2:
        inherited_modality = "corroborated"
    else:
        inherited_modality = "confirmed"

    # Search-radius ledger for negative claims (#105)
    dropped_search_radius = 0
    scoped_negative_spans: list[str] = []
    tgt_asserts_negative = (
        bool(tgt_tokens & _NEGATION_TOKENS) or "0" in tgt_tokens or "zero" in tgt_tokens
    )
    for idx, src in enumerate(clean_sources):
        sm_sr = (
            source_metadata[idx].get("search_radius")
            if source_metadata
            and idx < len(source_metadata)
            and isinstance(source_metadata[idx], dict)
            else None
        )
        has_sr_meta = isinstance(sm_sr, dict) and bool(sm_sr)
        scope_matches = list(_SCOPE_RADIUS_ANCHOR_RE.finditer(src))
        if _NEGATIVE_CLAIM_RE.search(src) and (scope_matches or has_sr_meta):
            src_digits_in_clause = _extract_digit_tokens(src)
            radius_anchor_tokens = set(src_digits_in_clause)
            for m in scope_matches:
                radius_anchor_tokens |= {
                    tok
                    for tok in _tokenize(m.group(0))
                    if len(tok) >= 4 or any(c.isdigit() for c in tok)
                }
            if has_sr_meta and isinstance(sm_sr, dict):
                for sk, sv in sm_sr.items():
                    for tok in _tokenize(str(sk)) | _tokenize(str(sv)):
                        if len(tok) >= 4 or any(c.isdigit() for c in tok):
                            radius_anchor_tokens.add(tok)
            if tgt_asserts_negative and (
                bool(src_digits_in_clause - tgt_digits)
                or len(radius_anchor_tokens - tgt_tokens) >= 1
            ):
                dropped_search_radius += 1
                if src.strip():
                    scoped_negative_spans.append(src.strip())

    # Value-distinctness preservation (#114)
    param_families: dict[str, dict[str, list[str]]] = {}
    for src in clean_sources:
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(src) if c.strip()] or [src.strip()]
        for clause in clauses:
            covered_spans: list[tuple[int, int]] = []
            for m in _PARAM_FLAG_KV_RE.finditer(clause):
                covered_spans.append((m.start(), m.end()))
                val_raw = m.group(0).rstrip(".,;:)")
                val_low = val_raw.lower()
                stem = val_low.split("=", 1)[0] if "=" in val_low else val_low
                param_families.setdefault(stem, {}).setdefault(val_low, []).append(clause)
            for m in _PARAM_SEMVER_RE.finditer(clause):
                if any(s <= m.start() < e or s < m.end() <= e for s, e in covered_spans):
                    continue
                covered_spans.append((m.start(), m.end()))
                val_low = m.group(0).rstrip(".,;:)").lower()
                sm_match = _SEMVER_STEM_RE.match(val_low)
                stem = sm_match.group(1) if sm_match else val_low
                param_families.setdefault(stem, {}).setdefault(val_low, []).append(clause)
            for m in _PARAM_HYPHEN_VER_RE.finditer(clause):
                if any(s <= m.start() < e or s < m.end() <= e for s, e in covered_spans):
                    continue
                val_low = m.group(0).rstrip(".,;:)").lower()
                stem = _HYPHEN_VER_STEM_RE.sub("", val_low)
                param_families.setdefault(stem, {}).setdefault(val_low, []).append(clause)

    conflated_parameters = 0
    conflation_stubs: list[dict[str, Any]] = []
    parameter_value_spans: list[str] = []
    tgt_lower = tgt_str.lower()
    for stem, val_map in param_families.items():
        if len(val_map) < 2:
            continue
        missing_vals: list[str] = []
        present_vals: list[str] = []
        for val_low in sorted(val_map):
            if re.search(rf"(?<![a-z0-9_.-]){re.escape(val_low)}(?![a-z0-9_.-])", tgt_lower):
                present_vals.append(val_low)
            else:
                missing_vals.append(val_low)
        if missing_vals:
            conflated_parameters += len(missing_vals)
            conflation_stubs.append(
                {
                    "parameter_family": stem,
                    "source_values": sorted(val_map.keys()),
                    "dropped_values": missing_vals,
                    "surviving_values": present_vals,
                }
            )
            for mv in missing_vals:
                for cl in val_map[mv]:
                    parameter_value_spans.append(cl)

    # Cost-anchored corrections (#118)
    cost_anchors: list[dict[str, Any]] = [
        dict(sm["cost_anchor"])
        for sm in (source_metadata or [])
        if isinstance(sm, dict) and isinstance(sm.get("cost_anchor"), dict) and sm["cost_anchor"]
    ]
    is_correction_src = any(
        isinstance(sm, dict)
        and (sm.get("is_correction") or sm.get("write_intent") == "repair" or sm.get("cost_anchor"))
        for sm in (source_metadata or [])
    )
    cost_stripped = bool(
        is_correction_src
        and not cost_anchors
        and any(_CONSEQUENCE_COST_RE.search(s) for s in clean_sources)
        and not _CONSEQUENCE_COST_RE.search(tgt_str)
    )

    # Choice-set enumeration preservation (#128)
    dropped_choice_sets = 0
    choice_set_spans: list[str] = []
    choice_sets_preserved: list[dict[str, Any]] = []
    explicit_resolved = bool(_EXPLICIT_RESOLUTION_RE.search(tgt_str))
    for src in clean_sources:
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(src) if c.strip()] or [src.strip()]
        for clause in clauses:
            opt_items = _extract_choice_items(clause)
            if len(opt_items) < 3:
                continue
            missing_opts = [
                opt
                for opt in opt_items
                if not re.search(
                    rf"(?<![a-z0-9_-]){re.escape(opt.lower())}(?![a-z0-9_-])", tgt_lower
                )
            ]
            if missing_opts and not explicit_resolved:
                dropped_choice_sets += 1
                choice_set_spans.append(clause)
                choice_sets_preserved.append(
                    {
                        "clause": clause,
                        "options": opt_items,
                        "missing_options": missing_opts,
                    }
                )

    # Typed evidence envelopes / failed-trace laundering guard (#132)
    src_failed_clauses: list[str] = []
    for src in clean_sources:
        matched_in_clause = False
        for raw_c in _CLAUSE_SPLIT_RE.split(src):
            cl = raw_c.strip()
            if cl and _FAILED_TRACE_RE.search(cl):
                src_failed_clauses.append(cl)
                matched_in_clause = True
        if not matched_in_clause and _FAILED_TRACE_RE.search(src):
            src_failed_clauses.append(src.strip())

    meta_failed_trace = False
    failed_exit_code: Any = None
    for sm in source_metadata or []:
        if not isinstance(sm, dict):
            continue
        ec = sm.get("exit_code")
        if ec is not None:
            try:
                if int(ec) != 0:
                    meta_failed_trace = True
                    failed_exit_code = ec
            except (TypeError, ValueError):
                pass
        rc = str(sm.get("record_class") or "").strip().lower()
        outcome_str = str(sm.get("outcome") or sm.get("status") or "").strip().lower()
        if rc in {"failed_trace", "partial_trace", "aborted_trace"} or (
            rc == "trace" and outcome_str in {"failed", "error", "timeout", "killed", "partial"}
        ):
            meta_failed_trace = True

    target_preserves_failure = bool(
        _FAILED_TRACE_RE.search(tgt_str) or _TARGET_FAILURE_CONTEXT_RE.search(tgt_str)
    )
    laundered_trace_to_result = bool(
        (src_failed_clauses or meta_failed_trace) and not target_preserves_failure
    )

    # Averaged contradiction pairs (#159)
    averaged_contradiction_pairs: list[dict[str, Any]] = []
    contradiction_pair_spans: list[str] = []
    if len(clean_sources) >= 2:
        src_prescriptions: list[tuple[int, str, set[str], bool]] = []
        for s_idx, src in enumerate(clean_sources):
            for raw_c in _CLAUSE_SPLIT_RE.split(src):
                cl = raw_c.strip()
                if not cl:
                    continue
                cl_toks = _tokenize(cl)
                has_neg = bool(cl_toks & _CONTRA_NEG_TOKENS)
                content_t = cl_toks - _CONTRA_NEG_TOKENS - _CONTRA_STOPWORDS
                if content_t:
                    src_prescriptions.append((s_idx, cl, content_t, has_neg))

        tgt_subclauses: list[tuple[bool, set[str]]] = []
        for raw_tc in _CLAUSE_SPLIT_RE.split(tgt_str):
            for part in (
                raw_tc.replace(" versus ", ",")
                .replace(" vs ", ",")
                .replace(" but ", ",")
                .split(",")
            ):
                p_str = part.strip()
                if not p_str:
                    continue
                p_toks = _tokenize(p_str)
                tgt_subclauses.append((bool(p_toks & _CONTRA_NEG_TOKENS), p_toks))

        seen_contra_pairs: set[tuple[str, str]] = set()
        for i in range(len(src_prescriptions)):
            idx_a, cl_a, cont_a, neg_a = src_prescriptions[i]
            for j in range(i + 1, len(src_prescriptions)):
                idx_b, cl_b, cont_b, neg_b = src_prescriptions[j]
                if idx_a == idx_b or neg_a == neg_b:
                    continue
                shared_toks = cont_a & cont_b
                if not ((shared_toks & _CORE_PRESCRIPTION_VERBS) or len(shared_toks) >= 2):
                    continue
                cl_aff, cont_aff, cl_neg, cont_neg = (
                    (cl_b, cont_b, cl_a, cont_a) if neg_a else (cl_a, cont_a, cl_b, cont_b)
                )
                key_p = (cl_aff.lower(), cl_neg.lower())
                if key_p in seen_contra_pairs:
                    continue
                seen_contra_pairs.add(key_p)

                aff_ok = any(
                    not t_neg and (len(cont_aff & t_toks) / max(1, len(cont_aff))) >= 0.5
                    for t_neg, t_toks in tgt_subclauses
                )
                neg_ok = any(
                    t_neg and (len(cont_neg & t_toks) / max(1, len(cont_neg))) >= 0.5
                    for t_neg, t_toks in tgt_subclauses
                )
                if not (aff_ok and neg_ok) and not explicit_resolved:
                    averaged_contradiction_pairs.append(
                        {"pair": [cl_aff, cl_neg], "shared_tokens": sorted(shared_toks)}
                    )
                    contradiction_pair_spans.extend([cl_aff, cl_neg])

    # Scope-bound override retention (#154)
    promoted_scoped_overrides: list[dict[str, Any]] = []
    scoped_override_spans: list[str] = []
    scoped_override_entries: list[tuple[str, set[str], set[str], set[str], str]] = []
    parent_default_entries: list[tuple[str, set[str], set[str], bool]] = []

    for s_idx, src in enumerate(clean_sources):
        sm = (
            source_metadata[s_idx]
            if source_metadata
            and s_idx < len(source_metadata)
            and isinstance(source_metadata[s_idx], dict)
            else {}
        )
        sm_scope_id = str(sm.get("scope_id") or sm.get("override_scope") or "").strip().lower()
        sm_scoped = (
            sm_scope_id not in _EXEMPT_SCOPE_IDS
            or bool(sm.get("is_scoped_override"))
            or bool(sm.get("parent_scope_id"))
        )
        for raw_c in _CLAUSE_SPLIT_RE.split(src):
            cl = raw_c.strip()
            if not cl:
                continue
            cl_low = cl.lower()
            matched_cue = next((cue for cue in _SCOPE_BOUND_PROSE_CUES if cue in cl_low), None)
            cl_vals = _extract_numeric_literals(cl) | _extract_digit_tokens(cl)
            cl_toks = _tokenize(cl)
            topic_toks = {
                w
                for w in cl_toks
                if len(w) >= 4
                and not any(c.isdigit() for c in w)
                and w not in _SCOPE_QUALIFYING_TOKENS
                and w not in _DEFAULT_SCOPE_TOKENS
            }
            if (sm_scoped or matched_cue is not None) and cl_vals:
                qual_toks = cl_toks & _SCOPE_QUALIFYING_TOKENS
                if sm_scope_id and sm_scope_id not in _EXEMPT_SCOPE_IDS:
                    qual_toks |= _tokenize(sm_scope_id)
                scope_label = sm_scope_id or matched_cue or "scoped"
                scoped_override_entries.append((cl, cl_vals, qual_toks, topic_toks, scope_label))
            elif cl_vals:
                is_exp_default = bool(cl_toks & _DEFAULT_SCOPE_TOKENS)
                if is_exp_default or not sm_scoped:
                    parent_default_entries.append((cl, cl_vals, topic_toks, is_exp_default))

    tgt_all_nums = tgt_num_literals_all | tgt_digits
    for ov_clause, ov_vals, ov_qual, ov_topic, ov_scope in scoped_override_entries:
        if ov_vals & tgt_all_nums:
            retains_qual = bool(ov_qual & tgt_tokens)
            matching_parents = [
                (p_cl, p_vals)
                for p_cl, p_vals, p_topic, p_exp_def in parent_default_entries
                if p_exp_def or bool(ov_topic & p_topic)
            ]
            dropped_parent = any(
                bool(p_vals) and not (p_vals & tgt_all_nums) for _p_cl, p_vals in matching_parents
            )
            if not retains_qual or dropped_parent:
                promoted_scoped_overrides.append(
                    {
                        "scope": ov_scope,
                        "override_values": sorted(ov_vals),
                        "clause": ov_clause,
                    }
                )
                scoped_override_spans.append(ov_clause)
                for p_cl, _ in matching_parents:
                    scoped_override_spans.append(p_cl)

    # Per-source observation retention / anti-synthesized measurement collapse (#157)
    synthesized_collapsed_numbers: list[str] = []
    per_source_measurement_spans: list[str] = []
    if len(clean_sources) >= 2:
        per_src_info: list[tuple[str, set[str], set[str]]] = []
        all_src_nums_norm: set[str] = set()
        for src in clean_sources:
            s_nums = {_normalize_numeric_literal(raw) for raw in _NUMERIC_LITERAL_RE.findall(src)}
            all_src_nums_norm |= s_nums
            s_topic = {
                w
                for w in (_tokenize(src) - _MEASUREMENT_TOPIC_STOPWORDS)
                if len(w) >= 3 and not any(ch.isdigit() for ch in w)
            }
            per_src_info.append((src.strip(), s_nums, s_topic))

        raw_novel = tgt_num_literals - all_src_nums_norm
        non_trivial_novel = {n for n in raw_novel if n not in {"0", "1"}}
        novel_tgt_nums = sorted(non_trivial_novel if non_trivial_novel else raw_novel)

        if novel_tgt_nums:
            disagreeing_indices: set[int] = set()
            for i in range(len(per_src_info)):
                _, nums_i, topic_i = per_src_info[i]
                if not nums_i:
                    continue
                for j in range(i + 1, len(per_src_info)):
                    _, nums_j, topic_j = per_src_info[j]
                    if not nums_j or nums_i == nums_j:
                        continue
                    if len(topic_i & topic_j) < 2:
                        continue
                    dropped_some_src_num = not (nums_i <= tgt_num_literals) or not (
                        nums_j <= tgt_num_literals
                    )
                    if dropped_some_src_num:
                        disagreeing_indices.add(i)
                        disagreeing_indices.add(j)

            if disagreeing_indices:
                synthesized_collapsed_numbers = novel_tgt_nums
                for idx_d in sorted(disagreeing_indices):
                    src_txt_d = per_src_info[idx_d][0]
                    if src_txt_d:
                        matched_clauses = [
                            cl.strip()
                            for cl in _CLAUSE_SPLIT_RE.split(src_txt_d)
                            if cl.strip() and _NUMERIC_LITERAL_RE.search(cl)
                        ]
                        per_source_measurement_spans.extend(matched_clauses or [src_txt_d])

    # Causal Anchor Records: passive-voice initiator erasure & resume token loss (v3.4 frontier 3/66)
    from .causal_anchors import audit_causal_anchor_survival

    causal_audit = audit_causal_anchor_survival(
        clean_sources,
        tgt_str,
        source_ids=source_ids,
        source_metadata=source_metadata,
    )
    passive_initiator_erasure = bool(causal_audit["passive_initiator_erasure"])
    erased_initiators: list[str] = list(causal_audit["erased_initiators"])
    dropped_resume_tokens: list[str] = list(causal_audit["dropped_resume_tokens"])
    causal_corruption_suspect = bool(causal_audit["corruption_suspect"])
    causal_anchor_spans: list[str] = list(causal_audit["causal_anchor_spans"])

    # Multi-anchor caring-subject & stakeholder attribution check (v3.4+ frontier 38/66)
    caring_subject_dropped = False
    dropped_caring_subjects: list[str] = []
    caring_anchor_stubs: list[str] = []
    caring_identity_loss = "none"
    if check_caring_subject and source_metadata:
        from .caring_subject_fidelity import (
            evaluate_caring_subject_fidelity,
            has_structured_caring_metadata,
        )

        if has_structured_caring_metadata(source_metadata):
            caring_verdict = evaluate_caring_subject_fidelity(
                clean_sources,
                tgt_str,
                source_ids=source_ids,
                source_metadata=source_metadata,
            )
            caring_subject_dropped = caring_verdict.identity_drift_detected
            dropped_caring_subjects = list(caring_verdict.dropped_subjects)
            caring_anchor_stubs = list(caring_verdict.retained_anchor_stubs)
            caring_identity_loss = caring_verdict.identity_loss

    advisory_only = (
        dropped_negations > 0
        or dropped_deontic_holds > 0
        or dropped_hedges > 0
        or dropped_open_questions > 0
        or dropped_exit_conditions > 0
        or dropped_dissent > 0
        or modality_drift
        or priority_drift
        or minted_numbers > 0
        or modality_inversions > 0
        or hint_degradations > 0
        or is_reconstructed_provenance
        or modality_hardening
        or dropped_search_radius > 0
        or conflated_parameters > 0
        or cost_stripped
        or dropped_choice_sets > 0
        or laundered_trace_to_result
        or bool(averaged_contradiction_pairs)
        or bool(promoted_scoped_overrides)
        or bool(synthesized_collapsed_numbers)
        or passive_initiator_erasure
        or bool(dropped_resume_tokens)
        or causal_corruption_suspect
        or caring_subject_dropped
    )

    max_src = max(source_confidences) if source_confidences else base_target_confidence
    avg_src = (
        sum(source_confidences) / len(source_confidences)
        if source_confidences
        else base_target_confidence
    )
    penalty = min(
        0.45,
        0.15 * bool(dropped_negations)
        + 0.15 * bool(dropped_deontic_holds)
        + 0.12 * bool(modality_drift)
        + 0.12 * bool(priority_drift)
        + 0.12 * bool(dropped_exit_conditions)
        + 0.10 * bool(dropped_dissent)
        + 0.10 * bool(minted_numbers)
        + 0.08 * bool(dropped_hedges)
        + 0.05 * bool(dropped_open_questions)
        + 0.18 * bool(modality_inversions)
        + 0.12 * bool(hint_degradations)
        + 0.15 * bool(modality_hardening)
        + 0.12 * bool(dropped_search_radius)
        + 0.12 * bool(conflated_parameters)
        + 0.10 * bool(cost_stripped)
        + 0.12 * bool(dropped_choice_sets)
        + 0.18 * bool(laundered_trace_to_result)
        + 0.18 * bool(averaged_contradiction_pairs)
        + 0.18 * bool(promoted_scoped_overrides)
        + 0.20 * bool(synthesized_collapsed_numbers)
        + 0.18 * bool(passive_initiator_erasure or causal_corruption_suspect)
        + 0.15 * bool(dropped_resume_tokens)
        + 0.15 * bool(caring_subject_dropped),
    )
    confidence_ceiling = round(
        max(
            0.15,
            min(
                base_target_confidence,
                max_src,
                avg_src - penalty if penalty > 0 else max_src,
            ),
        ),
        4,
    )

    # Extract omitted decision spans bounded by max_preservation_token_share
    total_source_words = sum(len(s.split()) for s in clean_sources)
    word_budget = max(12, int(total_source_words * max_preservation_token_share))

    candidates: list[tuple[int, str, str]] = []
    seen_clauses: set[str] = set()
    if laundered_trace_to_result:
        added_trace_span = False
        for span_txt in src_failed_clauses:
            s_low = span_txt.lower()
            if s_low not in seen_clauses and s_low not in tgt_lower:
                seen_clauses.add(s_low)
                candidates.append((0, span_txt, "failed_trace"))
                added_trace_span = True
        if not added_trace_span and meta_failed_trace and clean_sources:
            synth_span = f"[failed_trace exit_code={failed_exit_code}] {clean_sources[0].strip()}"
            seen_clauses.add(synth_span.lower())
            candidates.append((0, synth_span, "failed_trace"))
    for span_txt in contradiction_pair_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((0, span_txt, "contradiction_pair"))
    for span_txt in scoped_override_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((0, span_txt, "scoped_override"))
    for span_txt in per_source_measurement_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((0, span_txt, "per_source_measurement"))
    for span_txt in causal_anchor_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((0, span_txt, "causal_anchor"))
    for span_txt in caring_anchor_stubs:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((0, span_txt, "caring_subject_anchor"))
    for span_txt in scoped_negative_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((0, span_txt, "scoped_negative"))
    for span_txt in choice_set_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((1, span_txt, "choice_set"))
    for span_txt in parameter_value_spans:
        s_low = span_txt.lower()
        if s_low not in seen_clauses and s_low not in tgt_lower:
            seen_clauses.add(s_low)
            candidates.append((1, span_txt, "parameter_value"))
    modality_priority = {
        "prohibition": 0,
        "hold": 1,
        "obligation": 1,
        "refusal": 2,
        "permission": 3,
    }

    for src in clean_sources:
        for raw_clause in _CLAUSE_SPLIT_RE.split(src):
            clause = raw_clause.strip()
            if not clause:
                continue
            mod = classify_deontic_modality(clause)
            if _DISSENT_RE.search(clause):
                span_mod = "dissent"
                span_prio = 1
            elif mod in _PRESERVABLE_MODALITIES:
                span_mod = mod
                span_prio = modality_priority.get(mod, 9)
            elif _EXIT_CONDITION_RE.search(clause):
                span_mod = "exit_condition"
                span_prio = 1
            elif "?" in clause or _OPEN_QUESTION_RE.search(clause):
                span_mod = "open_branch"
                span_prio = 2
            else:
                continue
            clause_lower = clause.lower()
            if clause_lower in seen_clauses or clause_lower in tgt_lower:
                continue
            clause_tokens = _tokenize(clause)
            if not clause_tokens:
                continue
            epistemic_missing = bool((clause_tokens & MTT_EPISTEMIC_TOKENS) - tgt_tokens)
            exit_missing = span_mod == "exit_condition" and bool(
                (clause_tokens & _EXIT_TRIGGER_TOKENS) - tgt_tokens
            )
            q_missing = span_mod == "open_branch" and bool(
                _extract_open_question_cues(clause) - tgt_q_cues
            )
            overlap_ratio = len(clause_tokens & tgt_tokens) / len(clause_tokens)
            forced_preserve = clause_lower in force_preserve_clauses
            if (
                forced_preserve
                or epistemic_missing
                or exit_missing
                or q_missing
                or overlap_ratio < 0.65
                or clause_lower in unsustained_strong_clauses
            ):
                seen_clauses.add(clause_lower)
                candidates.append((0 if forced_preserve else span_prio, clause, span_mod))

    candidates.sort(key=lambda item: item[0])

    preserved_decision_spans: list[dict[str, str]] = []
    used_words = 0
    over_pinning_capped = False
    per_source_kept = 0

    for prio, clause, mod in candidates:
        c_words = len(clause.split())
        if used_words + c_words <= word_budget:
            preserved_decision_spans.append({"verbatim_text": clause, "modality": mod})
            used_words += c_words
            if mod == "per_source_measurement":
                per_source_kept += 1
        elif mod == "per_source_measurement" and c_words <= 30 and per_source_kept < 2:
            preserved_decision_spans.append({"verbatim_text": clause, "modality": mod})
            used_words += c_words
            per_source_kept += 1
        elif used_words == 0 and c_words <= 30 and (len(clean_sources) == 1 or prio == 0):
            # Ensure critical single-sentence or priority-0 clauses are never dropped by budget
            preserved_decision_spans.append({"verbatim_text": clause, "modality": mod})
            used_words += c_words
        else:
            over_pinning_capped = True

    src_joined = "\n".join(clean_sources)
    pre_hash = hashlib.sha256(src_joined.encode("utf-8")).hexdigest()[:16]
    span_hash = hashlib.sha256(tgt_str.encode("utf-8")).hexdigest()[:16]
    total_src_chars = max(1, sum(len(s) for s in clean_sources))

    drift_polarities: list[str] = []
    if (
        (dropped_hedges + dropped_numbers + dropped_negations) > 0
        or conflated_parameters > 0
        or dropped_choice_sets > 0
    ):
        drift_polarities.append("COMPRESSED")
    if conflated_parameters > 0 and "CONFLATED" not in drift_polarities:
        drift_polarities.append("CONFLATED")
    if (
        modality_drift
        or dropped_deontic_holds > 0
        or dropped_exit_conditions > 0
        or hint_degradations > 0
    ):
        if "SOFTENED" not in drift_polarities:
            drift_polarities.append("SOFTENED")
    if modality_inversions > 0:
        if "INVERTED" not in drift_polarities:
            drift_polarities.append("INVERTED")
    if modality_hardening and "HARDENED" not in drift_polarities:
        drift_polarities.append("HARDENED")
    if base_target_confidence > max_src + 0.02 or minted_numbers > 0 or modality_hardening:
        if "INFLATED" not in drift_polarities:
            drift_polarities.append("INFLATED")
    if (dropped_open_questions + dropped_dissent) > 0 or silently_resolved:
        if "RESOLVED_AMBIGUITY" not in drift_polarities:
            drift_polarities.append("RESOLVED_AMBIGUITY")
    if laundered_trace_to_result and "LAUNDERED_TRACE" not in drift_polarities:
        drift_polarities.append("LAUNDERED_TRACE")
    if averaged_contradiction_pairs and "AVERAGED_CONTRADICTION" not in drift_polarities:
        drift_polarities.append("AVERAGED_CONTRADICTION")
    if promoted_scoped_overrides and "SCOPE_PROMOTED" not in drift_polarities:
        drift_polarities.append("SCOPE_PROMOTED")
    if synthesized_collapsed_numbers and "COLLAPSED_MEASUREMENT" not in drift_polarities:
        drift_polarities.append("COLLAPSED_MEASUREMENT")
    if passive_initiator_erasure and "CAUSAL_INITIATOR_ERASED" not in drift_polarities:
        drift_polarities.append("CAUSAL_INITIATOR_ERASED")
    if dropped_resume_tokens and "DROPPED_RESUME_CURSOR" not in drift_polarities:
        drift_polarities.append("DROPPED_RESUME_CURSOR")
    if caring_subject_dropped and "CARING_SUBJECT_ERASED" not in drift_polarities:
        drift_polarities.append("CARING_SUBJECT_ERASED")

    loss_profile: dict[str, Any] = {
        "dropped_negations": dropped_negations,
        "dropped_hedges": dropped_hedges,
        "dropped_deontic_holds": dropped_deontic_holds,
        "dropped_numbers": dropped_numbers,
        "dropped_open_questions": dropped_open_questions,
        "dropped_exit_conditions": dropped_exit_conditions,
        "dropped_dissent": dropped_dissent,
        "dropped_constraint_tensions": dropped_constraint_tensions,
        "minted_numbers": minted_numbers,
        "synthesized_collapsed_numbers": synthesized_collapsed_numbers,
        "passive_initiator_erasure": passive_initiator_erasure,
        "erased_initiators": erased_initiators,
        "dropped_resume_tokens": dropped_resume_tokens,
        "corruption_suspect": causal_corruption_suspect,
        "caring_subject_dropped": caring_subject_dropped,
        "dropped_caring_subjects": dropped_caring_subjects,
        "identity_loss": caring_identity_loss,
        "modality_inversions": modality_inversions,
        "hint_degradations": hint_degradations,
        "constraint_survival_rate": constraint_survival_rate,
        "modality_drift": modality_drift,
        "modality_hardening": modality_hardening,
        "dropped_search_radius": dropped_search_radius,
        "conflated_parameters": conflated_parameters,
        "cost_stripped": cost_stripped,
        "dropped_choice_sets": dropped_choice_sets,
        "laundered_trace_to_result": laundered_trace_to_result,
        "averaged_contradiction_pairs": averaged_contradiction_pairs,
        "promoted_scoped_overrides": promoted_scoped_overrides,
        "priority_drift": priority_drift,
        "silently_resolved": silently_resolved,
        "drift_polarities": drift_polarities,
        "source_modalities": source_modalities,
        "target_modality": target_modality,
        "over_pinning_capped": over_pinning_capped,
    }

    # Per-claim addressability pointers (#102)
    clean_source_ids = [str(sid) for sid in (source_ids or [])]
    source_content_hashes: dict[str, str] = {}
    paired_sources: list[tuple[str, set[str]]] = []
    for idx, (_s_txt, s_toks) in enumerate(source_clause_tokens):
        sid = clean_source_ids[idx] if idx < len(clean_source_ids) else f"src-{idx}"
        if idx < len(clean_source_ids):
            source_content_hashes[sid] = hashlib.sha256(_s_txt.strip().encode("utf-8")).hexdigest()[
                :16
            ]
        paired_sources.append((sid, s_toks))

    claim_pointers: list[dict[str, Any]] = []
    for tc_str, _tc_mod, c_toks in tgt_clause_info:
        if not c_toks:
            continue
        overlaps: list[tuple[str, float]] = [
            (sid, len(c_toks & s_toks) / max(1, len(c_toks))) for sid, s_toks in paired_sources
        ]
        max_ov = max((ov for _, ov in overlaps), default=0.0)
        if max_ov >= 0.70:
            prov_cls = "observed"
        elif max_ov >= 0.30:
            prov_cls = "compressed"
        else:
            prov_cls = "inferred"
        matched_sids = [sid for sid, ov in overlaps if ov >= 0.25 and sid in source_content_hashes]
        if not matched_sids and clean_source_ids:
            matched_sids = list(clean_source_ids)
        claim_src_hashes = {
            sid: source_content_hashes[sid] for sid in matched_sids if sid in source_content_hashes
        }
        claim_pointers.append(
            {
                "claim_text": tc_str,
                "claim_hash": hashlib.sha256(tc_str.encode("utf-8")).hexdigest()[:16],
                "provenance_class": prov_cls,
                "source_episode_ids": matched_sids,
                "source_content_hashes": claim_src_hashes,
            }
        )

    compaction_lineage: dict[str, Any] = {
        "transform_type": transform_type,
        "source_ids": list(source_ids or []),
        "pre_hash": pre_hash,
        "confidence_delta": round(confidence_ceiling - avg_src, 4),
        "generation": generation,
        "timestamp": datetime.now(UTC).isoformat(),
    }

    if stage_name is not None or prior_stage_links is not None:
        from .link_provenance import LinkProvenanceChain, StageLink, dominant_stage_modality

        chain = LinkProvenanceChain.from_lineage_metadata({"stage_links": prior_stage_links or []})
        if stage_name is not None:
            chain.append_link(
                StageLink(
                    stage_name=str(stage_name).strip().lower(),
                    stage_version=str(stage_version or "v1").strip(),
                    input_hash=pre_hash,
                    output_hash=span_hash,
                    input_modality=dominant_stage_modality(clean_sources),
                    output_modality=target_modality,
                    author_agent=str(author_agent or "system").strip(),
                    session_id=str(session_id or "").strip(),
                    decision="compress" if transform_type == "compress" else "keep",
                )
            )
        chain_meta = chain.to_lineage_metadata()
        compaction_lineage["stage_links"] = chain_meta["stage_links"]
        compaction_lineage["link_disagreements"] = chain_meta["link_disagreements"]
        compaction_lineage["needs_reconsolidation"] = chain_meta["needs_reconsolidation"]
        if chain_meta["confidence_discount"] > 0.0:
            confidence_ceiling = chain.apply_confidence_discount(confidence_ceiling)
            compaction_lineage["confidence_delta"] = round(confidence_ceiling - avg_src, 4)

    fidelity_watermark: dict[str, Any] = {
        "tier": transform_type,
        "compression_ratio": round(len(tgt_str) / total_src_chars, 4),
        "span_hash": span_hash,
        "over_pinning_capped": over_pinning_capped,
    }

    out: dict[str, Any] = {
        "loss_profile": loss_profile,
        "advisory_only": advisory_only,
        "confidence_ceiling": confidence_ceiling,
        "preserved_decision_spans": preserved_decision_spans,
        "compaction_lineage": compaction_lineage,
        "fidelity_watermark": fidelity_watermark,
        "claim_pointers": claim_pointers,
        "source_content_hashes": source_content_hashes,
        "inherited_modality": inherited_modality,
        "conflation_stubs": conflation_stubs,
        "cost_anchors": cost_anchors,
        "cost_stripped": cost_stripped,
        "choice_sets_preserved": choice_sets_preserved,
        "causal_anchors": causal_audit["anchors"],
    }
    if caring_anchor_stubs:
        out["caring_anchor_stubs"] = caring_anchor_stubs
        out["identity_drift"] = True
        out["identity_loss"] = caring_identity_loss
    if is_reconstructed_provenance:
        out["provenance_kind"] = "reconstructed"
    return out


def resolve_scoped_binding(
    bindings: list[dict[str, Any]],
    setting_key: str,
    active_scope_chain: list[str] | None = None,
) -> Any:
    """Resolve the innermost live binding for *setting_key*, ignoring popped/expired scopes."""
    target_key = str(setting_key or "").strip().lower()
    if not target_key or not bindings:
        return None
    live_by_scope: dict[str, Any] = {}
    for binding in bindings:
        if not isinstance(binding, dict):
            continue
        if str(binding.get("setting_key") or "").strip().lower() != target_key:
            continue
        if binding.get("popped_at") is not None or binding.get("expired") is True:
            continue
        sc = str(binding.get("scope_id") or "global").strip().lower() or "global"
        live_by_scope[sc] = binding.get("value")

    if not live_by_scope:
        return None

    chain = [str(s).strip().lower() for s in (active_scope_chain or []) if str(s).strip()]
    if (
        len(chain) >= 2
        and chain[0] in {"global", "root", "default"}
        and chain[-1] not in {"global", "root", "default"}
    ):
        chain = list(reversed(chain))
    for sc in chain:
        if sc in live_by_scope:
            return live_by_scope[sc]
    for fallback_sc in ("parent", "default", "global", "root"):
        if fallback_sc in live_by_scope:
            return live_by_scope[fallback_sc]
    return next(iter(live_by_scope.values()))


def verify_claim_addressability(
    fidelity_or_meta: dict[str, Any],
    live_sources_by_id: dict[str, str],
) -> dict[str, Any]:
    """Verify claim-level source_content_hashes against live source texts."""
    pinned: dict[str, str] = {}
    raw_hashes = fidelity_or_meta.get("source_content_hashes")
    if isinstance(raw_hashes, dict):
        for sid, h in raw_hashes.items():
            if sid and h:
                pinned[str(sid)] = str(h)
    for ptr in fidelity_or_meta.get("claim_pointers") or []:
        if isinstance(ptr, dict):
            p_hashes = ptr.get("source_content_hashes")
            if isinstance(p_hashes, dict):
                for sid, h in p_hashes.items():
                    if sid and h:
                        pinned.setdefault(str(sid), str(h))

    if not pinned:
        return {"status": "untracked", "dangling_ids": [], "stale_ids": []}

    dangling_ids: list[str] = []
    stale_ids: list[str] = []
    for sid, pinned_hash in pinned.items():
        if sid not in live_sources_by_id or live_sources_by_id[sid] is None:
            dangling_ids.append(sid)
            continue
        live_val = str(live_sources_by_id[sid]).strip()
        live_hash = hashlib.sha256(live_val.encode("utf-8")).hexdigest()[:16]
        if live_val != pinned_hash and live_hash != pinned_hash:
            stale_ids.append(sid)

    if stale_ids:
        status = "stale_witness"
    elif dangling_ids:
        status = "dangling_pointer"
    else:
        status = "valid"
    return {"status": status, "dangling_ids": dangling_ids, "stale_ids": stale_ids}


def is_addressable_source_ref(val: Any) -> bool:
    """Return True if *val* is a machine-addressable URI, path, typed ID, UUID, or hex hash."""
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    return bool(
        _URI_REF_RE.match(s)
        or _PATH_REF_RE.match(s)
        or _TYPED_ID_REF_RE.match(s)
        or _UUID_REF_RE.match(s)
        or _HEX_HASH_REF_RE.match(s)
    )


def normalize_write_provenance_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Enforce zero-IO addressable citation and reconstructed-provenance gate at write time."""
    if not meta:
        return {} if meta is None else meta
    is_cited = (
        meta.get("cited") is True
        or str(meta.get("provenance_kind") or "").strip().lower() == "cited"
    )
    is_inferred_rebuild = meta.get("refill_source") == "inferred_rebuild"
    is_neg_claim = (
        str(meta.get("claim_polarity") or "").strip().lower() == "negative"
        or meta.get("is_negative_claim") is True
    )
    if not is_cited and not is_inferred_rebuild and not is_neg_claim:
        return meta

    out = dict(meta)
    if is_inferred_rebuild:
        out["provenance_kind"] = "reconstructed"
        out["advisory_only"] = True

    if is_neg_claim:
        sr = out.get("search_radius")
        if (isinstance(sr, dict) and bool(sr)) or (isinstance(sr, str) and bool(sr.strip())):
            out["negative_scope_status"] = "scoped_negative"
        else:
            out["negative_scope_status"] = "unscoped_negative"
            out["advisory_only"] = True

    if is_cited:
        src_ref = out.get("source_ref")
        src_ref_prose = (
            isinstance(src_ref, str)
            and bool(src_ref.strip())
            and not is_addressable_source_ref(src_ref)
        )
        has_handle = False
        if not src_ref_prose:
            if is_addressable_source_ref(src_ref) or is_addressable_source_ref(out.get("citation")):
                has_handle = True
            else:
                for key in ("artifact_hash", "source_uri", "source_id", "receipt_hash"):
                    val = out.get(key)
                    if (
                        isinstance(val, str)
                        and val.strip()
                        and not any(ch.isspace() for ch in val.strip())
                    ):
                        has_handle = True
                        break
        if not has_handle:
            out["provenance_kind"] = "reconstructed"
            out["cited"] = False
            out["advisory_only"] = True
            out["citation_demotion_reason"] = "unresolvable_source_ref"

    return out


def detect_attempt_identity_collisions(items: list[Any]) -> list[dict[str, Any]]:
    """Detect duplicate attempt identities and cancel-after-success ordering anomalies."""
    normalized_rows: list[tuple[int, str, str, str, str, str]] = []
    for idx, item in enumerate(items):
        if isinstance(item, dict):
            raw_meta = item.get("metadata")
            meta_dict: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            merged: dict[str, Any] = {**meta_dict, **item}
            ts = str(merged.get("timestamp") or "")
        else:
            raw_meta = getattr(item, "metadata", None)
            merged = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            ts_obj = getattr(item, "timestamp", None)
            ts = (
                ts_obj.isoformat()
                if ts_obj is not None and hasattr(ts_obj, "isoformat")
                else str(ts_obj or "")
            )

        logical_id = str(merged.get("logical_id") or "").strip()
        if not logical_id:
            continue
        attempt_id = str(merged.get("attempt_id") or "").strip()
        outcome = (
            str(merged.get("outcome") or merged.get("attempt_status") or merged.get("status") or "")
            .strip()
            .lower()
        )
        worker_id = str(
            merged.get("worker_id")
            or merged.get("lease_token")
            or merged.get("identity_fingerprint")
            or ""
        ).strip()
        normalized_rows.append((idx, logical_id, attempt_id, outcome, worker_id, ts))

    by_logical: dict[str, list[tuple[int, str, str, str, str]]] = {}
    for idx, lid, aid, outcome, wid, ts in normalized_rows:
        by_logical.setdefault(lid, []).append((idx, aid, outcome, wid, ts))

    collisions: list[dict[str, Any]] = []
    for lid, rows in by_logical.items():
        # Preserve chronological order by timestamp when parseable, breaking ties by input index
        def _sort_key(row: tuple[int, str, str, str, str]) -> tuple[int, float, int]:
            r_idx, _, _, _, r_ts = row
            if r_ts:
                try:
                    dt = datetime.fromisoformat(r_ts.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=UTC)
                    return (0, dt.timestamp(), r_idx)
                except ValueError:
                    pass
            return (1, 0.0, r_idx)

        ordered = sorted(rows, key=_sort_key)
        seen_workers_by_attempt: dict[str, str] = {}
        emitted_dup_attempts: set[str] = set()
        succeeded_attempt_id: str | None = None

        for _, aid, outcome, wid, _ in ordered:
            if aid and wid:
                prev_wid = seen_workers_by_attempt.get(aid)
                if prev_wid is None:
                    seen_workers_by_attempt[aid] = wid
                elif prev_wid != wid and aid not in emitted_dup_attempts:
                    emitted_dup_attempts.add(aid)
                    collisions.append(
                        {
                            "logical_id": lid,
                            "attempt_id": aid,
                            "collision_type": "duplicate_attempt_identity",
                            "workers": [prev_wid, wid],
                        }
                    )
            if outcome in _COMPLETED_OUTCOMES:
                if succeeded_attempt_id is None:
                    succeeded_attempt_id = aid or "unknown"
            elif outcome in _CANCELLED_OUTCOMES and succeeded_attempt_id is not None:
                collisions.append(
                    {
                        "logical_id": lid,
                        "attempt_id": aid,
                        "collision_type": "cancel_after_success",
                        "prior_succeeded_attempt": succeeded_attempt_id,
                    }
                )

    return collisions
