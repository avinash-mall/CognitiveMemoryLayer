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
    {"prohibition", "hold", "permission", "refusal"}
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
    base_target_confidence: float = 0.8,
    transform_type: str = "consolidate",
    generation: int = 1,
    max_preservation_token_share: float = 0.25,
) -> dict[str, Any]:
    """Evaluate epistemic and deontic fidelity of a compacted/consolidated target text."""
    clean_sources = [s for s in source_texts if isinstance(s, str) and s]
    tgt_str = target_text or ""

    src_tokens: set[str] = set()
    src_digits: set[str] = set()
    src_q_cues: set[str] = set()
    source_modalities: list[str] = []

    for src in clean_sources:
        src_tokens |= _tokenize(src)
        src_digits |= _extract_digit_tokens(src)
        src_q_cues |= _extract_open_question_cues(src)
        if src.strip():
            source_modalities.append(classify_deontic_modality(src))

    tgt_tokens = _tokenize(tgt_str)
    tgt_digits = _extract_digit_tokens(tgt_str)
    tgt_q_cues = _extract_open_question_cues(tgt_str)
    target_modality = classify_deontic_modality(tgt_str)

    dropped_tokens = src_tokens - tgt_tokens
    dropped_negations = len(dropped_tokens & _NEGATION_TOKENS)
    dropped_hedges = len(dropped_tokens & _HEDGE_TOKENS)
    dropped_deontic_holds = len(dropped_tokens & _HOLD_DEONTIC_TOKENS)
    dropped_numbers = len(src_digits - tgt_digits)
    dropped_open_questions = len(src_q_cues - tgt_q_cues)
    dropped_exit_conditions = _count_dropped_exit_conditions(clean_sources, tgt_tokens)
    dropped_dissent = len(dropped_tokens & _DISSENT_TOKENS)

    modality_drift = any(m in _STRONG_MODALITIES for m in source_modalities) and (
        target_modality in _WEAK_MODALITIES
    )

    advisory_only = (
        dropped_negations > 0
        or dropped_deontic_holds > 0
        or dropped_hedges > 0
        or dropped_open_questions > 0
        or dropped_exit_conditions > 0
        or dropped_dissent > 0
        or modality_drift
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
        + 0.12 * bool(dropped_exit_conditions)
        + 0.10 * bool(dropped_dissent)
        + 0.08 * bool(dropped_hedges)
        + 0.05 * bool(dropped_open_questions),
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
    tgt_lower = tgt_str.lower()

    candidates: list[tuple[int, str, str]] = []
    seen_clauses: set[str] = set()
    modality_priority = {"prohibition": 0, "hold": 1, "refusal": 2, "permission": 3}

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
            if epistemic_missing or exit_missing or q_missing or overlap_ratio < 0.65:
                seen_clauses.add(clause_lower)
                candidates.append((span_prio, clause, span_mod))

    candidates.sort(key=lambda item: item[0])

    preserved_decision_spans: list[dict[str, str]] = []
    used_words = 0
    over_pinning_capped = False

    for _, clause, mod in candidates:
        c_words = len(clause.split())
        if used_words + c_words <= word_budget:
            preserved_decision_spans.append({"verbatim_text": clause, "modality": mod})
            used_words += c_words
        elif used_words == 0 and len(clean_sources) == 1 and c_words <= 30:
            # Ensure short 1-sentence episodes still preserve their single critical clause
            preserved_decision_spans.append({"verbatim_text": clause, "modality": mod})
            used_words += c_words
        else:
            over_pinning_capped = True

    src_joined = "\n".join(clean_sources)
    pre_hash = hashlib.sha256(src_joined.encode("utf-8")).hexdigest()[:16]
    span_hash = hashlib.sha256(tgt_str.encode("utf-8")).hexdigest()[:16]
    total_src_chars = max(1, sum(len(s) for s in clean_sources))

    drift_polarities: list[str] = []
    if (dropped_hedges + dropped_numbers + dropped_negations) > 0:
        drift_polarities.append("COMPRESSED")
    if modality_drift or dropped_deontic_holds > 0 or dropped_exit_conditions > 0:
        drift_polarities.append("SOFTENED")
    if base_target_confidence > max_src + 0.02:
        drift_polarities.append("INFLATED")
    if (dropped_open_questions + dropped_dissent) > 0:
        drift_polarities.append("RESOLVED_AMBIGUITY")

    loss_profile: dict[str, Any] = {
        "dropped_negations": dropped_negations,
        "dropped_hedges": dropped_hedges,
        "dropped_deontic_holds": dropped_deontic_holds,
        "dropped_numbers": dropped_numbers,
        "dropped_open_questions": dropped_open_questions,
        "dropped_exit_conditions": dropped_exit_conditions,
        "dropped_dissent": dropped_dissent,
        "modality_drift": modality_drift,
        "drift_polarities": drift_polarities,
        "source_modalities": source_modalities,
        "target_modality": target_modality,
        "over_pinning_capped": over_pinning_capped,
    }

    compaction_lineage: dict[str, Any] = {
        "transform_type": transform_type,
        "source_ids": list(source_ids or []),
        "pre_hash": pre_hash,
        "confidence_delta": round(confidence_ceiling - avg_src, 4),
        "generation": generation,
        "timestamp": datetime.now(UTC).isoformat(),
    }

    fidelity_watermark: dict[str, Any] = {
        "tier": transform_type,
        "compression_ratio": round(len(tgt_str) / total_src_chars, 4),
        "span_hash": span_hash,
        "over_pinning_capped": over_pinning_capped,
    }

    return {
        "loss_profile": loss_profile,
        "advisory_only": advisory_only,
        "confidence_ceiling": confidence_ceiling,
        "preserved_decision_spans": preserved_decision_spans,
        "compaction_lineage": compaction_lineage,
        "fidelity_watermark": fidelity_watermark,
    }
