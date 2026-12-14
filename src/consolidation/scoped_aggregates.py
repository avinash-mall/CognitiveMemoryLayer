"""Scope-Bound Aggregate Encoding: bind cohort filters to numeric aggregates and gate widened recall.

Prevents lossy compaction and retrieval from turning cohort-scoped statistics (e.g.
"29% weight loss in obesity WITHOUT T2D, n=312") into universal claims by:
1. Binding `(cohort_filter, namespace, activation_scope, sample_size)` directly to
   numeric aggregate metadata (`ScopedAggregateFact`).
2. Quarantining compacted summaries that keep an aggregate number while dropping its
   cohort predicate (`scope_orphan`).
3. Flagging `aggregate_scope_mismatch` (`[scope-mismatch — cohort extrapolation blocked]`)
   at recall time when a wider, unscoped, or mismatched cohort queries a cohort-bound number.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

_UNIVERSAL_SCOPE_CUES: tuple[str, ...] = (
    "overall",
    "everyone",
    "universal",
    "universally",
    "across all",
    "all users",
    "all patients",
    "all participants",
    "all cohorts",
    "all tenants",
    "entire population",
    "general population",
    "globally",
)

_COHORT_STOPWORDS: frozenset[str] = frozenset(
    {"the", "and", "for", "in", "of", "to", "a", "an", "on", "at", "by"}
)


def _norm_token_words(text: str) -> list[str]:
    """Linear O(N) lowercase alphanumeric/underscore tokenizer without regex backtracking."""
    out: list[str] = []
    buf: list[str] = []
    for ch in (text or "").lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                out.append("".join(buf))
                buf.clear()
    if buf:
        out.append("".join(buf))
    return out


def _format_number_tokens(val: float) -> tuple[str, ...]:
    """Return canonical string representations of a numeric value for linear containment checks."""
    if float(val).is_integer():
        iv = str(int(val))
        return (iv, f"{val:.1f}")
    s = f"{val:g}"
    return (s, str(round(val, 4)))


@dataclass(frozen=True)
class ScopedAggregateFact:
    """Structured cohort-bound numeric aggregate metadata."""

    metric_name: str
    numeric_value: float
    cohort_filter: str
    namespace: str = "default"
    activation_scope: str = "cohort_only"
    sample_size: int = 0
    unit: str = ""
    time_window: str = ""
    as_of: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "numeric_value": float(self.numeric_value),
            "cohort_filter": self.cohort_filter,
            "namespace": self.namespace,
            "activation_scope": self.activation_scope,
            "sample_size": int(self.sample_size),
            "unit": self.unit,
            "time_window": self.time_window,
            "as_of": self.as_of.isoformat(),
        }

    def to_metadata(self) -> dict[str, Any]:
        """Return non-compressible metadata payload binding scope predicate to aggregate."""
        return {
            "is_numeric_aggregate": True,
            "scoped_aggregate": self.to_dict(),
        }

    def to_context_tags(self) -> list[str]:
        """Encode scope bindings as `SemanticFact` context tags."""
        tags = [
            "aggregate:scoped",
            f"cohort:{self.cohort_filter.strip().lower()}",
            f"namespace:{self.namespace.strip().lower() or 'default'}",
            f"activation:{self.activation_scope.strip().lower() or 'cohort_only'}",
        ]
        if self.sample_size > 0:
            tags.append(f"sample_size:{self.sample_size}")
        return tags

    def format_qualified_claim(self, claim_text: str) -> str:
        """Re-attach cohort filter and sample size to a bare aggregate statement."""
        base = (claim_text or "").strip()
        qual = f"[cohort: {self.cohort_filter}"
        if self.sample_size > 0:
            qual += f", n={self.sample_size}"
        if self.namespace and self.namespace != "default":
            qual += f", ns={self.namespace}"
        qual += "]"
        if self.cohort_filter.lower() in base.lower():
            return base
        return f"{base} {qual}".strip()

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any] | None) -> ScopedAggregateFact | None:
        if not isinstance(meta, Mapping):
            return None
        raw = meta.get("scoped_aggregate")
        src: Mapping[str, Any]
        if isinstance(raw, Mapping):
            src = raw
        elif "cohort_filter" in meta and "numeric_value" in meta:
            src = meta
        else:
            return None

        cohort = str(src.get("cohort_filter") or "").strip()
        if not cohort:
            return None
        try:
            num_val = float(src.get("numeric_value", 0.0))
        except (TypeError, ValueError):
            return None
        try:
            n_size = int(src.get("sample_size") or 0)
        except (TypeError, ValueError):
            n_size = 0

        raw_as_of = src.get("as_of")
        as_of_dt = datetime.now(UTC)
        if isinstance(raw_as_of, datetime):
            as_of_dt = raw_as_of if raw_as_of.tzinfo is not None else raw_as_of.replace(tzinfo=UTC)
        elif isinstance(raw_as_of, str) and raw_as_of.strip():
            try:
                parsed = datetime.fromisoformat(raw_as_of.strip().replace("Z", "+00:00"))
                as_of_dt = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                as_of_dt = datetime.now(UTC)

        return cls(
            metric_name=str(src.get("metric_name") or "aggregate_metric").strip(),
            numeric_value=num_val,
            cohort_filter=cohort,
            namespace=str(src.get("namespace") or "default").strip() or "default",
            activation_scope=str(src.get("activation_scope") or "cohort_only").strip()
            or "cohort_only",
            sample_size=max(0, n_size),
            unit=str(src.get("unit") or "").strip(),
            time_window=str(src.get("time_window") or "").strip(),
            as_of=as_of_dt,
        )


@dataclass(frozen=True)
class AggregateScopeVerdict:
    """Result of evaluating a query scope against a cohort-bound numeric aggregate."""

    matched: bool
    status: str  # "scope_matched" | "aggregate_scope_mismatch" | "scope_orphan" | "not_scoped_aggregate"
    reason: str
    bound_cohort: str = ""
    requested_cohort: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "status": self.status,
            "reason": self.reason,
            "bound_cohort": self.bound_cohort,
            "requested_cohort": self.requested_cohort,
        }


def verify_compaction_aggregate_preservation(
    source_facts: Sequence[ScopedAggregateFact],
    compacted_text: str,
    compacted_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check that every source aggregate number surviving compaction retains its cohort_filter."""
    if not source_facts:
        return {
            "status": "intact",
            "orphaned_cohorts": [],
            "quarantine_required": False,
        }

    txt_words = set(_norm_token_words(compacted_text))
    meta_cohorts: set[str] = set()
    if isinstance(compacted_metadata, Mapping):
        single = ScopedAggregateFact.from_metadata(compacted_metadata)
        if single is not None:
            meta_cohorts.add(single.cohort_filter.strip().lower())
        raw_list = compacted_metadata.get("scoped_aggregates")
        if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
            for item in raw_list:
                if isinstance(item, Mapping):
                    c_val = str(item.get("cohort_filter") or "").strip().lower()
                    if c_val:
                        meta_cohorts.add(c_val)

    orphaned: list[str] = []
    for fact in source_facts:
        num_reps = _format_number_tokens(fact.numeric_value)
        number_present = any(rep in compacted_text or rep in txt_words for rep in num_reps)
        if not number_present:
            continue

        cohort_norm = fact.cohort_filter.strip().lower()
        if cohort_norm in meta_cohorts:
            continue

        cohort_tokens = [
            tok for tok in _norm_token_words(cohort_norm) if tok not in _COHORT_STOPWORDS
        ]
        if cohort_tokens and all(tok in txt_words for tok in cohort_tokens):
            continue

        orphaned.append(fact.cohort_filter)

    if orphaned:
        return {
            "status": "scope_orphan",
            "orphaned_cohorts": orphaned,
            "quarantine_required": True,
        }
    return {
        "status": "intact",
        "orphaned_cohorts": [],
        "quarantine_required": False,
    }


def evaluate_aggregate_scope_match(
    meta: Mapping[str, Any] | None,
    *,
    query: str = "",
    query_cohort: str | None = None,
    query_namespace: str | None = None,
    query_activation_scope: str | None = None,
) -> AggregateScopeVerdict:
    """Evaluate whether a recall query/scope is permitted to extrapolate a scoped aggregate."""
    if not isinstance(meta, Mapping) or not meta:
        return AggregateScopeVerdict(
            matched=True,
            status="not_scoped_aggregate",
            reason="no_metadata",
        )

    explicit_status = str(meta.get("aggregate_scope_status") or "").strip().lower()
    if explicit_status == "scope_orphan":
        return AggregateScopeVerdict(
            matched=False,
            status="scope_orphan",
            reason="missing_cohort_predicate",
        )
    if (
        explicit_status == "aggregate_scope_mismatch"
        or meta.get("aggregate_scope_mismatch") is True
    ):
        return AggregateScopeVerdict(
            matched=False,
            status="aggregate_scope_mismatch",
            reason="pre_flagged_scope_mismatch",
        )

    fact = ScopedAggregateFact.from_metadata(meta)
    if fact is None:
        if meta.get("is_numeric_aggregate") is True:
            return AggregateScopeVerdict(
                matched=False,
                status="scope_orphan",
                reason="numeric_aggregate_without_cohort_filter",
            )
        return AggregateScopeVerdict(
            matched=True,
            status="not_scoped_aggregate",
            reason="not_aggregate",
        )

    bound_cohort = fact.cohort_filter.strip().lower()
    bound_ns = fact.namespace.strip().lower()
    bound_act = fact.activation_scope.strip().lower()

    # 1. Namespace boundary check
    if (
        query_namespace is not None
        and query_namespace.strip()
        and bound_ns not in {"", "default", "global", "*"}
        and query_namespace.strip().lower() != bound_ns
    ):
        return AggregateScopeVerdict(
            matched=False,
            status="aggregate_scope_mismatch",
            reason="namespace_mismatch",
            bound_cohort=fact.cohort_filter,
            requested_cohort=f"namespace:{query_namespace.strip()}",
        )

    # Globally valid aggregates never trigger cohort mismatch
    if bound_act == "global" or bound_cohort in {"", "all", "global", "*"}:
        return AggregateScopeVerdict(
            matched=True,
            status="scope_matched",
            reason="global_aggregate",
            bound_cohort=fact.cohort_filter,
        )

    # 2. Explicit activation scope widening check
    if query_activation_scope is not None and query_activation_scope.strip().lower() == "global":
        return AggregateScopeVerdict(
            matched=False,
            status="aggregate_scope_mismatch",
            reason="global_activation_on_cohort_bound_aggregate",
            bound_cohort=fact.cohort_filter,
            requested_cohort="activation:global",
        )

    # 3. Explicit query_cohort filter check
    if query_cohort is not None:
        req_cohort = query_cohort.strip().lower()
        if (
            req_cohort in {"", "all", "global", "*", "overall", "everyone"}
            or req_cohort != bound_cohort
        ):
            return AggregateScopeVerdict(
                matched=False,
                status="aggregate_scope_mismatch",
                reason="cohort_filter_mismatch",
                bound_cohort=fact.cohort_filter,
                requested_cohort=query_cohort.strip() or "unscoped",
            )
        return AggregateScopeVerdict(
            matched=True,
            status="scope_matched",
            reason="explicit_cohort_match",
            bound_cohort=fact.cohort_filter,
            requested_cohort=query_cohort.strip(),
        )

    # 4. Natural-language query scope-widening & polarity-inversion check
    q_low = (query or "").strip().lower()
    if q_low:
        q_words = set(_norm_token_words(q_low))
        cohort_words = [w for w in _norm_token_words(bound_cohort) if w not in _COHORT_STOPWORDS]
        cohort_word_set = set(cohort_words)

        # Polarity inversion between WITH and WITHOUT (e.g. "without T2D" vs "with T2D")
        if "without" in cohort_word_set and "with" in q_words and "without" not in q_words:
            return AggregateScopeVerdict(
                matched=False,
                status="aggregate_scope_mismatch",
                reason="cohort_polarity_inverted_without_vs_with",
                bound_cohort=fact.cohort_filter,
                requested_cohort=query.strip(),
            )
        if "with" in cohort_word_set and "without" not in cohort_word_set and "without" in q_words:
            return AggregateScopeVerdict(
                matched=False,
                status="aggregate_scope_mismatch",
                reason="cohort_polarity_inverted_with_vs_without",
                bound_cohort=fact.cohort_filter,
                requested_cohort=query.strip(),
            )

        # Universal population extrapolation cues without matching the full cohort filter
        if any(cue in q_low for cue in _UNIVERSAL_SCOPE_CUES) and not (
            cohort_word_set and cohort_word_set <= q_words
        ):
            return AggregateScopeVerdict(
                matched=False,
                status="aggregate_scope_mismatch",
                reason="universal_query_on_cohort_bound_aggregate",
                bound_cohort=fact.cohort_filter,
                requested_cohort="universal",
            )

    return AggregateScopeVerdict(
        matched=True,
        status="scope_matched",
        reason="compatible_scope",
        bound_cohort=fact.cohort_filter,
    )
