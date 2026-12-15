"""Intent fidelity anchor and drift auditing during query/task compaction.

Prevents summarization and compaction passes from silently rewriting hesitant,
open-scope, or exploratory user queries into crisper, metric-swapped,
entity-swapped, or scope-narrowed questions ("intent-fidelity drift").

All tokenization and scanning uses strictly linear O(N) character/token loops
with zero backtracking regular expressions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

DRIFT_METRIC_SUBSTITUTION = "metric_substitution"
DRIFT_ENTITY_SUBSTITUTION = "entity_substitution"
DRIFT_SCOPE_NARROWING = "scope_narrowing"
DRIFT_HESITATION_ERASURE = "hesitation_erasure"

VALID_INTENT_DRIFT_KINDS: frozenset[str] = frozenset(
    {
        DRIFT_METRIC_SUBSTITUTION,
        DRIFT_ENTITY_SUBSTITUTION,
        DRIFT_SCOPE_NARROWING,
        DRIFT_HESITATION_ERASURE,
    }
)

_HESITATION_MARKERS: frozenset[str] = frozenset(
    {
        "roughly",
        "approx",
        "approximately",
        "around",
        "maybe",
        "perhaps",
        "might",
        "unsure",
        "unclear",
        "explore",
        "whether",
        "any",
        "possible",
        "tentative",
        "estimate",
        "broadly",
    }
)

_METRIC_KEYWORDS: frozenset[str] = frozenset(
    {
        "latency",
        "p50",
        "p95",
        "p99",
        "throughput",
        "qps",
        "rps",
        "error_rate",
        "errors",
        "memory",
        "ram",
        "cpu",
        "cost",
        "tokens",
        "accuracy",
        "recall",
        "precision",
        "f1",
        "ece",
        "brier",
        "revenue",
        "churn",
        "retention",
        "ttl",
        "timeout",
    }
)

_SCOPE_QUALIFIERS: frozenset[str] = frozenset(
    {
        "all",
        "every",
        "across",
        "only",
        "production",
        "staging",
        "local",
        "tenant",
        "global",
        "canary",
        "read",
        "write",
    }
)

_OPEN_SCOPE_HESITATION_CUES: frozenset[str] = frozenset(
    {"any", "broadly", "whether", "explore", "possible"}
)

_NARROW_SCOPE_QUALIFIERS: frozenset[str] = frozenset(
    {"only", "production", "staging", "local", "tenant", "canary", "read", "write"}
)

_UNIT_SUFFIXES: frozenset[str] = frozenset(
    {
        "%",
        "ms",
        "us",
        "ns",
        "s",
        "sec",
        "secs",
        "min",
        "mins",
        "h",
        "hr",
        "hrs",
        "d",
        "kb",
        "mb",
        "gb",
        "tb",
        "pb",
        "b",
        "bytes",
        "qps",
        "rps",
        "fps",
        "hz",
        "khz",
        "mhz",
        "ghz",
        "bps",
        "kbps",
        "mbps",
        "gbps",
        "usd",
        "k",
        "m",
        "pct",
    }
)

_ORDINAL_SUFFIXES: frozenset[str] = frozenset({"st", "nd", "rd", "th"})

_FILLER_PHRASES: tuple[str, ...] = (
    "not sure",
    "kind of",
    "sort of",
    "or something",
    "i think",
    "i guess",
)

_UPPER_METRIC_ABBREVS: frozenset[str] = frozenset(
    {"QPS", "RPS", "RAM", "CPU", "F1", "ECE", "TTL", "P50", "P95", "P99"}
)

_EDGE_PUNCT = ".,;:!?()[]{}\"'`"


@dataclass(frozen=True)
class IntentSubstitutionFinding:
    """Single detected intent drift or substitution between query and summary."""

    kind: str
    original_term: str
    substituted_term: str | None
    detail: str


@dataclass(frozen=True)
class IntentFidelityAnchor:
    """Audit record anchoring a compacted summary back to the verbatim original query."""

    anchor_id: str
    original_query_verbatim: str
    compressed_summary: str
    original_fluency_score: float
    summary_fluency_score: float
    fluency_delta: float
    answerability_divergence: float
    substitutions: tuple[IntentSubstitutionFinding, ...]
    requires_regrounding: bool
    preserved_hesitation_cues: tuple[str, ...]
    recorded_at: datetime


@dataclass(frozen=True)
class _ScannedTokens:
    words_lower: tuple[str, ...]
    hesitation_cues: frozenset[str]
    metrics: frozenset[str]
    entities: frozenset[str]
    scope_terms: frozenset[str]


def _strip_edge_punct(token: str, *, keep_trailing_pct: bool = False) -> str:
    start = 0
    end = len(token)
    while start < end and token[start] in _EDGE_PUNCT:
        start += 1
    while end > start and token[end - 1] in _EDGE_PUNCT:
        if keep_trailing_pct and token[end - 1] == "%":
            break
        end -= 1
    return token[start:end]


def _is_numeric_unit_token(raw_token: str) -> bool:
    """Linear O(N) check for numeric+unit tokens such as `50ms`, `99%`, `30s`, `4gb`."""
    tok = _strip_edge_punct(raw_token, keep_trailing_pct=True).lower()
    if len(tok) < 2 or not tok[0].isdigit():
        return False
    idx = 0
    saw_digit = False
    n = len(tok)
    while idx < n:
        ch = tok[idx]
        if ch.isdigit():
            saw_digit = True
            idx += 1
        elif ch == "." and idx + 1 < n and tok[idx + 1].isdigit() and saw_digit:
            idx += 1
        else:
            break
    if not saw_digit or idx >= n:
        return False
    unit = tok[idx:]
    if unit in _UNIT_SUFFIXES:
        return True
    if unit in _ORDINAL_SUFFIXES:
        return False
    return unit.isalpha() and 1 <= len(unit) <= 4


def _extract_quoted_spans(text: str) -> list[str]:
    """Linear O(N) scan for backtick, double-quoted, and standalone single-quoted spans."""
    spans: list[str] = []
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if ch in ('"', "`"):
            close = text.find(ch, idx + 1)
            if close != -1:
                inner = " ".join(text[idx + 1 : close].strip().split())
                if inner:
                    spans.append(inner)
                idx = close + 1
                continue
        elif ch == "'":
            prev_ok = idx == 0 or text[idx - 1].isspace() or text[idx - 1] in "([:,;"
            if prev_ok:
                close = text.find("'", idx + 1)
                if close != -1:
                    after_ok = (
                        close + 1 == n
                        or text[close + 1].isspace()
                        or text[close + 1] in ".,;:!?)]}"
                    )
                    inner = " ".join(text[idx + 1 : close].strip().split())
                    if after_ok and inner:
                        spans.append(inner)
                        idx = close + 1
                        continue
        idx += 1
    return spans


def _is_identifier_token(clean: str) -> bool:
    """Return True for `snake_case` or `kebab-case` identifier tokens."""
    if "_" not in clean and "-" not in clean:
        return False
    if clean.startswith(("-", "_")) or clean.endswith(("-", "_")):
        return False
    has_alpha = False
    for ch in clean:
        if ch.isalpha():
            has_alpha = True
        elif not (ch.isdigit() or ch in ("_", "-")):
            return False
    return has_alpha


def _is_camel_or_acronym(clean: str) -> bool:
    if len(clean) < 2:
        return False
    if clean in _UPPER_METRIC_ABBREVS:
        return False
    if clean.isupper() and any(ch.isalpha() for ch in clean):
        return True
    has_lower = False
    has_internal_upper = False
    for idx, ch in enumerate(clean):
        if ch.islower():
            has_lower = True
        elif ch.isupper() and idx > 0 and has_lower:
            has_internal_upper = True
    return has_internal_upper


def _scan_text(
    text: str,
    *,
    extra_metrics: Sequence[str] = (),
    extra_entities: Sequence[str] = (),
    extra_scope_terms: Sequence[str] = (),
) -> _ScannedTokens:
    """Tokenize and extract hesitation, metric, entity, and scope markers in O(N)."""
    words_lower: list[str] = []
    hesitation: set[str] = set()
    metrics: set[str] = set()
    entities: set[str] = set()
    scope_terms: set[str] = set()

    normalized_extra_metrics = {
        " ".join(m.strip().lower().split()) for m in extra_metrics if m and m.strip()
    }
    normalized_extra_entities = {
        " ".join(e.strip().lower().split()) for e in extra_entities if e and e.strip()
    }
    normalized_extra_scope = {
        " ".join(s.strip().lower().split()) for s in extra_scope_terms if s and s.strip()
    }

    for span in _extract_quoted_spans(text):
        span_low = span.lower()
        if span_low in _METRIC_KEYWORDS or span_low in normalized_extra_metrics:
            metrics.add(span_low)
        elif span_low in _SCOPE_QUALIFIERS or span_low in normalized_extra_scope:
            scope_terms.add(span_low)
        elif span_low not in _HESITATION_MARKERS:
            entities.add(span_low)

    raw_parts = text.split()
    sentence_start = True
    for raw in raw_parts:
        clean = _strip_edge_punct(raw, keep_trailing_pct=True)
        clean_no_pct = _strip_edge_punct(raw, keep_trailing_pct=False)
        lower = clean.lower()
        lower_no_pct = clean_no_pct.lower()

        if lower_no_pct:
            words_lower.append(lower_no_pct)

        if lower_no_pct in _HESITATION_MARKERS:
            hesitation.add(lower_no_pct)
        if lower in _METRIC_KEYWORDS or _is_numeric_unit_token(raw):
            metrics.add(lower)
        if lower_no_pct in _SCOPE_QUALIFIERS:
            scope_terms.add(lower_no_pct)

        # Entity extraction (avoid tagging known metrics/hesitation/scope as entities)
        if (
            clean_no_pct
            and lower_no_pct not in _METRIC_KEYWORDS
            and lower_no_pct not in _HESITATION_MARKERS
            and lower_no_pct not in _SCOPE_QUALIFIERS
            and not _is_numeric_unit_token(raw)
        ):
            if (
                _is_identifier_token(clean_no_pct)
                or _is_camel_or_acronym(clean_no_pct)
                or (
                    not sentence_start
                    and clean_no_pct[0].isalpha()
                    and clean_no_pct[0].isupper()
                    and len(clean_no_pct) >= 2
                )
            ):
                entities.add(lower_no_pct)

        # Update sentence boundary flag based on trailing character of raw token
        sentence_start = raw.endswith((".", "!", "?"))

    lowered_full = " ".join(text.lower().split())
    words_set = set(words_lower)
    for m in normalized_extra_metrics:
        if m in words_set or (" " in m and m in lowered_full):
            metrics.add(m)
    for e in normalized_extra_entities:
        if e in words_set or (" " in e and e in lowered_full):
            entities.add(e)
    for s in normalized_extra_scope:
        if s in words_set or (" " in s and s in lowered_full):
            scope_terms.add(s)

    return _ScannedTokens(
        words_lower=tuple(words_lower),
        hesitation_cues=frozenset(hesitation),
        metrics=frozenset(metrics),
        entities=frozenset(entities),
        scope_terms=frozenset(scope_terms),
    )


def _term_present_in_text(term: str, scanned: _ScannedTokens, text_lower: str) -> bool:
    if (
        term in scanned.words_lower
        or term in scanned.metrics
        or term in scanned.entities
        or term in scanned.scope_terms
    ):
        return True
    return bool(" " in term and term in text_lower)


class IntentFidelityAuditor:
    """Audits compacted task/query summaries against verbatim original queries."""

    def fluency_score(self, text: str) -> float:
        """Compute deterministic fluency score in `[0.0, 1.0]`.

        Penalizes hesitation markers, question marks/fragments, and uncertainty
        filler cues; rewards crisp declarative/imperative phrasing.
        """
        stripped = text.strip()
        if not stripped:
            return 0.0

        scanned = _scan_text(stripped)
        words = scanned.words_lower
        word_count = max(len(words), 1)
        hesitation_count = sum(1 for w in words if w in _HESITATION_MARKERS)
        hes_ratio = hesitation_count / word_count

        score = 0.78
        score -= min(0.45, 0.12 * hesitation_count + 0.35 * hes_ratio)

        q_count = stripped.count("?")
        score -= min(0.16, 0.08 * q_count)

        if "..." in stripped or "--" in stripped:
            score -= 0.08

        lowered = " ".join(stripped.lower().split())
        filler_hits = sum(1 for phrase in _FILLER_PHRASES if phrase in lowered)
        score -= min(0.18, 0.06 * filler_hits)

        if hesitation_count == 0 and q_count == 0:
            if 3 <= len(words) <= 24 and stripped.endswith("."):
                score += 0.12
            elif len(words) >= 3:
                score += 0.08
            if filler_hits == 0:
                score += 0.05

        clamped = max(0.0, min(1.0, score))
        return round(clamped, 4)

    def evaluate(
        self,
        original_query: str,
        compressed_summary: str,
        *,
        original_metrics: Sequence[str] = (),
        original_entities: Sequence[str] = (),
        original_scope_terms: Sequence[str] = (),
        recorded_at: datetime | None = None,
    ) -> IntentFidelityAnchor:
        """Evaluate intent-fidelity drift between an original query and its summary."""
        orig_scan = _scan_text(
            original_query,
            extra_metrics=original_metrics,
            extra_entities=original_entities,
            extra_scope_terms=original_scope_terms,
        )
        # Ensure caller-supplied constraints are always part of original anchor sets
        caller_metrics = frozenset(
            " ".join(m.strip().lower().split()) for m in original_metrics if m and m.strip()
        )
        caller_entities = frozenset(
            " ".join(e.strip().lower().split()) for e in original_entities if e and e.strip()
        )
        caller_scope = frozenset(
            " ".join(s.strip().lower().split()) for s in original_scope_terms if s and s.strip()
        )

        orig_metrics = orig_scan.metrics | caller_metrics
        orig_entities = orig_scan.entities | caller_entities
        orig_scope = orig_scan.scope_terms | caller_scope

        sum_scan = _scan_text(
            compressed_summary,
            extra_metrics=tuple(orig_metrics),
            extra_entities=tuple(orig_entities),
            extra_scope_terms=tuple(orig_scope),
        )
        summary_lower = " ".join(compressed_summary.lower().split())

        orig_fluency = self.fluency_score(original_query)
        sum_fluency = self.fluency_score(compressed_summary)
        fluency_delta = round(sum_fluency - orig_fluency, 4)

        preserved_hes = tuple(sorted(orig_scan.hesitation_cues & sum_scan.hesitation_cues))
        erased_hes = sorted(orig_scan.hesitation_cues - sum_scan.hesitation_cues)

        findings: list[IntentSubstitutionFinding] = []

        # 1. Metric substitution / missing required metrics
        dropped_metrics = sorted(
            m for m in orig_metrics if not _term_present_in_text(m, sum_scan, summary_lower)
        )
        new_metrics = sorted(sum_scan.metrics - orig_metrics)
        for idx, orig_m in enumerate(dropped_metrics):
            sub_m = (
                new_metrics[idx]
                if idx < len(new_metrics)
                else (new_metrics[0] if new_metrics else None)
            )
            detail = (
                f"Original metric {orig_m!r} replaced by {sub_m!r}."
                if sub_m is not None
                else f"Original metric {orig_m!r} omitted from summary."
            )
            findings.append(
                IntentSubstitutionFinding(
                    kind=DRIFT_METRIC_SUBSTITUTION,
                    original_term=orig_m,
                    substituted_term=sub_m,
                    detail=detail,
                )
            )

        # 2. Entity substitution / dropped original entities
        dropped_entities = sorted(
            e for e in orig_entities if not _term_present_in_text(e, sum_scan, summary_lower)
        )
        new_entities = sorted(sum_scan.entities - orig_entities)
        for idx, orig_e in enumerate(dropped_entities):
            sub_e = (
                new_entities[idx]
                if idx < len(new_entities)
                else (new_entities[0] if new_entities else None)
            )
            detail = (
                f"Original entity {orig_e!r} replaced by {sub_e!r}."
                if sub_e is not None
                else f"Original entity {orig_e!r} omitted from summary."
            )
            findings.append(
                IntentSubstitutionFinding(
                    kind=DRIFT_ENTITY_SUBSTITUTION,
                    original_term=orig_e,
                    substituted_term=sub_e,
                    detail=detail,
                )
            )

        # 3. Scope narrowing
        dropped_scope = sorted(
            s for s in orig_scope if not _term_present_in_text(s, sum_scan, summary_lower)
        )
        new_scope = sorted(sum_scan.scope_terms - orig_scope)
        narrow_new_scope = [s for s in new_scope if s in _NARROW_SCOPE_QUALIFIERS]
        for idx, orig_s in enumerate(dropped_scope):
            pool = narrow_new_scope or new_scope
            sub_s = pool[idx] if idx < len(pool) else (pool[0] if pool else None)
            detail = (
                f"Original scope qualifier {orig_s!r} narrowed to {sub_s!r}."
                if sub_s is not None
                else f"Original scope qualifier {orig_s!r} dropped from summary."
            )
            findings.append(
                IntentSubstitutionFinding(
                    kind=DRIFT_SCOPE_NARROWING,
                    original_term=orig_s,
                    substituted_term=sub_s,
                    detail=detail,
                )
            )

        if not dropped_scope and narrow_new_scope:
            open_erased = sorted(h for h in erased_hes if h in _OPEN_SCOPE_HESITATION_CUES)
            if open_erased:
                findings.append(
                    IntentSubstitutionFinding(
                        kind=DRIFT_SCOPE_NARROWING,
                        original_term=open_erased[0],
                        substituted_term=narrow_new_scope[0],
                        detail=(
                            f"Open-scope cue {open_erased[0]!r} collapsed into "
                            f"narrow qualifier {narrow_new_scope[0]!r}."
                        ),
                    )
                )

        # 4. Hesitation erasure
        hesitation_erased = bool(orig_scan.hesitation_cues) and not preserved_hes
        if hesitation_erased and fluency_delta > 0.0:
            findings.append(
                IntentSubstitutionFinding(
                    kind=DRIFT_HESITATION_ERASURE,
                    original_term=", ".join(sorted(orig_scan.hesitation_cues)),
                    substituted_term=None,
                    detail=(
                        "All hesitation/open-scope markers were stripped while summary "
                        f"fluency increased by {fluency_delta:+.4f}."
                    ),
                )
            )

        has_substitution = any(
            f.kind
            in {
                DRIFT_METRIC_SUBSTITUTION,
                DRIFT_ENTITY_SUBSTITUTION,
                DRIFT_SCOPE_NARROWING,
            }
            for f in findings
        )
        requires_regrounding = has_substitution or (hesitation_erased and fluency_delta > 0.05)

        # Answerability divergence in [0.0, 1.0]
        total_anchors = (
            len(orig_scan.hesitation_cues)
            + len(orig_metrics)
            + len(orig_entities)
            + len(orig_scope)
        )
        if total_anchors == 0:
            divergence = min(1.0, 0.25 * len(findings))
        else:
            lost_anchors = (
                len(erased_hes) + len(dropped_metrics) + len(dropped_entities) + len(dropped_scope)
            )
            divergence = min(1.0, lost_anchors / total_anchors)

        return IntentFidelityAnchor(
            anchor_id=f"ifa-{uuid4().hex[:12]}",
            original_query_verbatim=original_query,
            compressed_summary=compressed_summary,
            original_fluency_score=orig_fluency,
            summary_fluency_score=sum_fluency,
            fluency_delta=fluency_delta,
            answerability_divergence=round(divergence, 4),
            substitutions=tuple(findings),
            requires_regrounding=requires_regrounding,
            preserved_hesitation_cues=preserved_hes,
            recorded_at=recorded_at or datetime.now(UTC),
        )

    def batch_rewritten_question_rate(
        self,
        anchors: Sequence[IntentFidelityAnchor],
    ) -> float:
        """Return fraction of evaluated anchors that require re-grounding."""
        if not anchors:
            return 0.0
        flagged = sum(1 for anchor in anchors if anchor.requires_regrounding)
        return round(flagged / len(anchors), 4)
