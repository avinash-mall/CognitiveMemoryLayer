"""Pure-Python entity normalization and regex PII helpers.

The spaCy NER machinery was removed; entity/relation extraction now comes from
the LLM unified extractor. What remains is used by constraint scope matching
and the PII redactor.
"""

from __future__ import annotations

import re

_COREFERENCE_ALIAS_MAP = {
    "i": "user",
    "me": "user",
    "my": "user",
    "mine": "user",
    "myself": "user",
    "we": "user",
    "us": "user",
    "our": "user",
    "ours": "user",
    "ourselves": "user",
    "you": "assistant",
    "your": "assistant",
    "yours": "assistant",
}

_ENTITY_ALIAS_MAP = {
    "nyc": "new york city",
    "new york": "new york city",
    "new york, ny": "new york city",
    "sf": "san francisco",
    "sfo": "san francisco",
    "la": "los angeles",
    "u.s.": "united states",
    "u.s.a.": "united states",
    "usa": "united states",
    "uk": "united kingdom",
    "u.k.": "united kingdom",
}

_ENTITY_CANONICAL_TYPES = {"PERSON", "ORGANIZATION", "LOCATION", "CONCEPT", "ATTRIBUTE"}
_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s\.\-]+")

_US_STREET_SUFFIX = (
    "street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|"
    "court|ct|way|terrace|ter|place|pl|parkway|pkwy"
)

_PII_REGEX_PATTERNS: dict[str, str] = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "PHONE": r"(?<!\w)(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}(?!\w)",
    "PHONE_INTL": r"(?<!\w)\+\d{1,3}[\s.\-]?(?:\(?\d{1,4}\)?[\s.\-]?){2,5}\d{2,4}(?!\w)",
    "ADDRESS_US": (
        rf"\b\d{{1,6}}[A-Za-z]?\s+[A-Za-z0-9][A-Za-z0-9\s\.\-]{{1,50}}?\s+(?:{_US_STREET_SUFFIX})\b"
        r"(?:,\s*[A-Za-z\.\-\s]+)?(?:,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?"
    ),
    "ADDRESS_UK": (
        r"\b\d{1,4}[A-Za-z]?\s+[A-Za-z][A-Za-z0-9\s\.\-]{1,50}?\s+"
        r"(?:road|rd|street|st|lane|ln|avenue|ave|close|cl|drive|dr)\b"
        r"(?:,\s*[A-Za-z\.\-\s]+)?(?:,\s*[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})?"
    ),
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "CREDIT_CARD": r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",
    "IP_ADDRESS": r"\b\d{1,3}(?:\.\d{1,3}){3}\b",
}

_PII_REGEX_COMPILED = {
    pii_type: re.compile(pattern, re.IGNORECASE)
    for pii_type, pattern in _PII_REGEX_PATTERNS.items()
}


def normalize_entity_name(text: str, entity_type: str | None = None) -> str:
    """Normalize entities for alias/coreference matching across turns."""
    raw = text.strip()
    if not raw:
        return ""

    collapsed = _WHITESPACE_RE.sub(" ", raw)
    cleaned = _NON_WORD_RE.sub(" ", collapsed).strip().lower()
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)

    if entity_type in {None, "PERSON", "CONCEPT", "ATTRIBUTE"}:
        mapped_coref = _COREFERENCE_ALIAS_MAP.get(cleaned)
        if mapped_coref:
            return mapped_coref

    mapped_alias = _ENTITY_ALIAS_MAP.get(cleaned)
    if mapped_alias:
        return mapped_alias

    if entity_type is None or entity_type in _ENTITY_CANONICAL_TYPES:
        return cleaned

    return collapsed


def normalize_scope_values(values: list[str]) -> list[str]:
    """Canonicalize and deduplicate scope values while preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = normalize_entity_name(value)
        if not normalized:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        out.append(normalized)
    return out


def extract_pii_spans(text: str) -> list[tuple[int, int, str]]:
    """Regex-based PII span detection (emails, phones, addresses, SSNs, cards, IPs)."""
    spans: list[tuple[int, int, str]] = []
    for pii_type, pattern in _PII_REGEX_COMPILED.items():
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end(), pii_type))

    spans.sort(key=lambda item: (item[0], item[1], item[2]))
    deduped: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int, str]] = set()
    for span in spans:
        if span in seen:
            continue
        seen.add(span)
        deduped.append(span)
    return deduped


_FAST_STOP_ENTITIES = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "here",
        "there",
        "when",
        "where",
        "what",
        "which",
        "who",
        "why",
        "how",
        "today",
        "yesterday",
        "tomorrow",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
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
        "user",
        "assistant",
        "speaker",
        "yeah",
        "yes",
        "hey",
        "hello",
        "thanks",
        "well",
        "actually",
        "just",
        "really",
        "also",
        "statictext",
        "rootwebarea",
        "inlinetextbox",
        "labeltext",
        "rowgroup",
        "listitem",
        "disclosuretriangle",
        "combobox",
        "textbox",
        "checkbox",
    }
)

_FAST_REL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:works?|working)\s+(?:at|for)\s+([A-Z][A-Za-z0-9&\.\-]*(?:\s+[A-Z][A-Za-z0-9&\.\-]*){0,3})"
        ),
        "WORKS_AT",
    ),
    (
        re.compile(
            r"\b(?:lives?|living|moved)\s+(?:in|to)\s+([A-Z][A-Za-z0-9\.\-]*(?:\s+[A-Z][A-Za-z0-9\.\-]*){0,2})"
        ),
        "LIVES_IN",
    ),
    (
        re.compile(
            r"\b(?:allergic|intolerant)\s+to\s+([a-zA-Z][a-zA-Z0-9\s\-]{2,28}?)(?:[.,;!?]|$)"
        ),
        "ALLERGIC_TO",
    ),
    (
        re.compile(r"\b(?:prefers?|loves?|enjoys?)\s+([A-Z][A-Za-z0-9\s\-]{2,30}?)(?:[.,;!?]|$)"),
        "PREFERS",
    ),
    (
        re.compile(
            r"\b(?:studying|studied|researching)\s+([A-Za-z][A-Za-z0-9\s\-]{2,30}?)(?:[.,;!?]|$)"
        ),
        "STUDIES",
    ),
)


def extract_fast_entities_and_relations(
    text: str,
    *,
    speaker: str | None = None,
    metadata: dict | None = None,
) -> tuple[list, list]:
    """Fast deterministic System-1 entity & relation extraction for non-LLM / batch writes."""
    from ..core.schemas import EntityMention, Relation

    entities: list[EntityMention] = []
    relations: list[Relation] = []
    seen_ents: set[str] = set()

    def _add_ent(raw_txt: str, etype: str = "CONCEPT") -> str | None:
        clean = (raw_txt or "").strip(" ,.;:!?\"'()[]{}")
        if len(clean) < 2 or len(clean) > 80:
            return None
        norm = normalize_entity_name(clean, etype)
        if not norm or norm in _FAST_STOP_ENTITIES:
            return None
        key = norm.lower()
        if key not in seen_ents:
            seen_ents.add(key)
            entities.append(EntityMention(text=clean, normalized=clean, entity_type=etype))
        return clean

    meta = metadata or {}
    eff_speaker = str(speaker or meta.get("speaker") or "").strip()
    if eff_speaker and eff_speaker.lower() not in (
        "user",
        "assistant",
        "system",
        "tool",
        "speaker",
    ):
        _add_ent(eff_speaker, "PERSON")
    subj_anchor = eff_speaker or "user"

    for raw_e in meta.get("entities") or []:
        if isinstance(raw_e, dict):
            _add_ent(
                str(raw_e.get("normalized") or raw_e.get("text") or ""),
                str(raw_e.get("type") or raw_e.get("entity_type") or "CONCEPT"),
            )
        elif isinstance(raw_e, str):
            _add_ent(raw_e, "CONCEPT")

    for raw_r in meta.get("relations") or []:
        if isinstance(raw_r, dict):
            s = str(raw_r.get("subject") or "").strip()
            p = str(raw_r.get("predicate") or "RELATED_TO").strip()
            o = str(raw_r.get("object") or "").strip()
            if s and o:
                _add_ent(s, "CONCEPT")
                _add_ent(o, "CONCEPT")
                relations.append(
                    Relation(
                        subject=s[:120],
                        predicate=p[:64] or "RELATED_TO",
                        object=o[:120],
                        confidence=float(raw_r.get("confidence", 0.85)),
                    )
                )

    if not text:
        return entities, relations

    body = text
    colon_idx = body.find(":")
    if 0 < colon_idx < 28 and body[:colon_idx].strip().lower() == eff_speaker.lower():
        body = body[colon_idx + 1 :].strip()

    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9&\.\-]+(?:\s+[A-Z][a-zA-Z0-9&\.\-]+){0,3})\b", body):
        cand = m.group(1).strip()
        if cand.lower() in _FAST_STOP_ENTITIES:
            continue
        if " " not in cand and m.start() == 0 and len(cand) <= 4:
            continue
        _add_ent(cand, "CONCEPT")
        if len(entities) >= 12:
            break

    for pat, pred in _FAST_REL_PATTERNS:
        for pm in pat.finditer(body):
            obj_val = pm.group(1).strip(" ,.;:!?\"'")
            if 2 <= len(obj_val) <= 60:
                _add_ent(obj_val, "CONCEPT")
                relations.append(
                    Relation(
                        subject=subj_anchor[:80],
                        predicate=pred,
                        object=obj_val[:80],
                        confidence=0.8,
                    )
                )

    if not relations and eff_speaker and entities:
        for ent in entities[:4]:
            if ent.normalized.lower() != eff_speaker.lower():
                relations.append(
                    Relation(
                        subject=eff_speaker[:80],
                        predicate="MENTIONED",
                        object=ent.normalized[:80],
                        confidence=0.72,
                    )
                )

    return entities[:12], relations[:12]
