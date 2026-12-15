"""Asymmetric audit baseline preserving original and unverified constraints.

Prevents self-referential rewrite validation loops where a consolidation pass
improves a heuristic working-memory score while silently dropping an original
(often unverified) constraint, caveat, or negation polarity recorded at ingestion.

All constraint scanning uses strictly linear O(N) tokenizers without regexes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

_EDGE_PUNCT = ".,;:!?()[]{}\"'`"

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "and",
        "or",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "as",
        "it",
        "this",
        "that",
        "these",
        "those",
        "from",
        "into",
        "if",
        "then",
        "than",
        "so",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "should",
        "could",
        "can",
        "may",
        "might",
        "must",
        "we",
        "you",
        "they",
        "he",
        "she",
        "our",
        "your",
        "their",
    }
)

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "never",
        "not",
        "no",
        "without",
        "cannot",
        "can't",
        "cant",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "won't",
        "wont",
        "wouldn't",
        "wouldnt",
        "shouldn't",
        "shouldnt",
        "mustn't",
        "mustnt",
        "neither",
        "nor",
        "forbid",
        "forbidden",
        "prohibit",
        "prohibited",
        "disallow",
        "disallowed",
        "exclude",
        "excluded",
        "avoid",
    }
)

_CLAUSE_DELIMITERS = frozenset({".", "!", "?", ";", "\n"})


@dataclass(frozen=True)
class BaselineClaimRecord:
    """Immutable baseline claim or constraint captured at ingestion."""

    tenant_id: str
    namespace: str
    claim_id: str
    claim_text: str
    key_terms: tuple[str, ...]
    is_verified: bool
    recorded_at: datetime
    superseded_by: str | None = None
    content_digest: str = ""


@dataclass(frozen=True)
class RewriteConstraintAuditVerdict:
    """Result of auditing a rewrite candidate against the immutable baseline."""

    accepted: bool
    candidate_score: float
    prior_working_score: float
    score_improved: bool
    active_baseline_count: int
    preserved_claim_ids: tuple[str, ...]
    dropped_unverified_claim_ids: tuple[str, ...]
    dropped_verified_claim_ids: tuple[str, ...]
    rejection_reason: str | None


def _strip_edge_punct(token: str) -> str:
    start = 0
    end = len(token)
    while start < end and token[start] in _EDGE_PUNCT:
        start += 1
    while end > start and token[end - 1] in _EDGE_PUNCT:
        end -= 1
    return token[start:end]


def _tokenize_linear(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in text.split():
        clean = _strip_edge_punct(raw).lower()
        if clean:
            tokens.append(clean)
    return tokens


def _split_clauses_linear(text: str) -> list[list[str]]:
    clauses: list[list[str]] = []
    start = 0
    for idx, ch in enumerate(text):
        if ch in _CLAUSE_DELIMITERS:
            chunk = text[start:idx]
            toks = _tokenize_linear(chunk)
            if toks:
                clauses.append(toks)
            start = idx + 1
    tail = _tokenize_linear(text[start:])
    if tail:
        clauses.append(tail)
    return clauses


def _extract_key_terms(claim_text: str, required_terms: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    if required_terms:
        for raw in required_terms:
            norm = " ".join(raw.strip().lower().split())
            if norm and norm not in seen:
                seen.add(norm)
                ordered.append(norm)
        return tuple(ordered)

    for tok in _tokenize_linear(claim_text):
        is_neg = tok in _NEGATION_TOKENS
        has_digit = any(ch.isdigit() for ch in tok)
        is_ident = "_" in tok or "-" in tok
        if is_neg or has_digit or is_ident or (len(tok) >= 2 and tok not in _STOPWORDS):
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
    return tuple(ordered)


def _compute_claim_digest(
    *,
    tenant_id: str,
    namespace: str,
    claim_id: str,
    claim_text: str,
    key_terms: tuple[str, ...],
    is_verified: bool,
) -> str:
    canonical = json.dumps(
        {
            "tenant_id": tenant_id,
            "namespace": namespace,
            "claim_id": claim_id,
            "claim_text": claim_text,
            "key_terms": list(key_terms),
            "is_verified": is_verified,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _text_has_negation(tokens: Sequence[str]) -> bool:
    return any(tok in _NEGATION_TOKENS for tok in tokens)


def _negation_preserved(
    *,
    claim_text: str,
    key_terms: tuple[str, ...],
    candidate_tokens: list[str],
    candidate_clauses: list[list[str]],
    candidate_lower: str,
) -> bool:
    claim_tokens = _tokenize_linear(claim_text)
    if not _text_has_negation(claim_tokens):
        return True

    non_neg_terms = [t for t in key_terms if t not in _NEGATION_TOKENS]
    if not non_neg_terms:
        return _text_has_negation(candidate_tokens)

    # Check within each clause independently so negations never bleed across sentence boundaries.
    for clause in candidate_clauses:
        if not _text_has_negation(clause):
            continue
        clause_str = " ".join(clause)
        for idx, tok in enumerate(clause):
            if tok in non_neg_terms:
                lo = max(0, idx - 8)
                hi = min(len(clause), idx + 9)
                if _text_has_negation(clause[lo:hi]):
                    return True
        for term in non_neg_terms:
            if " " in term and term in clause_str:
                return True

    return False


class AsymmetricAuditBaseline:
    """Append-only ingestion baseline ledger for constraint-preserving rewrite audits."""

    def __init__(self) -> None:
        self._claims: dict[tuple[str, str], list[BaselineClaimRecord]] = {}
        self._by_id: dict[tuple[str, str], dict[str, BaselineClaimRecord]] = {}
        self._supersessions: dict[tuple[str, str], dict[str, str]] = {}

    def record_ingestion_claim(
        self,
        *,
        tenant_id: str,
        namespace: str,
        claim_id: str,
        claim_text: str,
        required_terms: Sequence[str] = (),
        is_verified: bool = False,
        recorded_at: datetime | None = None,
    ) -> BaselineClaimRecord:
        """Append an immutable baseline claim at ingestion time.

        Idempotent if an identical `(tenant_id, namespace, claim_id, claim_text)`
        is re-recorded; raises `ValueError` if `claim_text` differs.
        """
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        if not namespace or not namespace.strip():
            raise ValueError("namespace must be non-empty")
        if not claim_id or not claim_id.strip():
            raise ValueError("claim_id must be non-empty")
        if not claim_text or not claim_text.strip():
            raise ValueError("claim_text must be non-empty")

        key = (tenant_id, namespace)
        existing = self._by_id.get(key, {}).get(claim_id)
        if existing is not None:
            if existing.claim_text == claim_text:
                return existing
            raise ValueError(
                f"Baseline claim {claim_id!r} in ({tenant_id!r}, {namespace!r}) is immutable "
                "and cannot be mutated."
            )

        terms = _extract_key_terms(claim_text, required_terms)
        digest = _compute_claim_digest(
            tenant_id=tenant_id,
            namespace=namespace,
            claim_id=claim_id,
            claim_text=claim_text,
            key_terms=terms,
            is_verified=is_verified,
        )
        record = BaselineClaimRecord(
            tenant_id=tenant_id,
            namespace=namespace,
            claim_id=claim_id,
            claim_text=claim_text,
            key_terms=terms,
            is_verified=is_verified,
            recorded_at=recorded_at or datetime.now(UTC),
            superseded_by=None,
            content_digest=digest,
        )
        self._claims.setdefault(key, []).append(record)
        self._by_id.setdefault(key, {})[claim_id] = record
        return record

    def record_explicit_supersession(
        self,
        *,
        tenant_id: str,
        namespace: str,
        old_claim_id: str,
        new_claim_id: str,
        new_claim_text: str,
        operator_authorized: bool,
        required_terms: Sequence[str] = (),
        is_verified: bool = False,
        recorded_at: datetime | None = None,
    ) -> BaselineClaimRecord:
        """Supersede an existing baseline claim via an operator-authorized append event."""
        if not operator_authorized:
            raise PermissionError(
                "Superseding a baseline claim requires explicit operator_authorized=True."
            )
        if not new_claim_id or not new_claim_id.strip():
            raise ValueError("new_claim_id must be non-empty")
        if new_claim_id == old_claim_id:
            raise ValueError("new_claim_id must differ from old_claim_id")

        key = (tenant_id, namespace)
        old_record = self._by_id.get(key, {}).get(old_claim_id)
        if old_record is None:
            raise ValueError(
                f"Unknown baseline claim {old_claim_id!r} in ({tenant_id!r}, {namespace!r})."
            )
        supersessions = self._supersessions.setdefault(key, {})
        if old_claim_id in supersessions:
            raise ValueError(
                f"Baseline claim {old_claim_id!r} was already superseded by "
                f"{supersessions[old_claim_id]!r}."
            )

        new_record = self.record_ingestion_claim(
            tenant_id=tenant_id,
            namespace=namespace,
            claim_id=new_claim_id,
            claim_text=new_claim_text,
            required_terms=required_terms,
            is_verified=is_verified,
            recorded_at=recorded_at,
        )
        supersessions[old_claim_id] = new_claim_id
        return new_record

    def active_claims(self, tenant_id: str, namespace: str) -> tuple[BaselineClaimRecord, ...]:
        """Return all non-superseded baseline claims for `(tenant_id, namespace)`."""
        key = (tenant_id, namespace)
        records = self._claims.get(key, ())
        supersessions = self._supersessions.get(key, {})
        return tuple(rec for rec in records if rec.claim_id not in supersessions)

    def validate_rewrite_candidate(
        self,
        *,
        tenant_id: str,
        namespace: str,
        candidate_text: str,
        candidate_score: float,
        prior_working_score: float = 0.0,
        min_term_coverage: float = 0.75,
    ) -> RewriteConstraintAuditVerdict:
        """Audit a candidate rewrite against every active baseline claim."""
        if not 0.0 <= min_term_coverage <= 1.0:
            raise ValueError("min_term_coverage must be within [0.0, 1.0]")

        active = self.active_claims(tenant_id, namespace)
        score_improved = candidate_score > prior_working_score

        if not active:
            return RewriteConstraintAuditVerdict(
                accepted=True,
                candidate_score=candidate_score,
                prior_working_score=prior_working_score,
                score_improved=score_improved,
                active_baseline_count=0,
                preserved_claim_ids=(),
                dropped_unverified_claim_ids=(),
                dropped_verified_claim_ids=(),
                rejection_reason=None,
            )

        candidate_tokens = _tokenize_linear(candidate_text)
        candidate_token_set = set(candidate_tokens)
        candidate_clauses = _split_clauses_linear(candidate_text)
        candidate_lower = " ".join(candidate_tokens)

        preserved: list[str] = []
        dropped_unverified: list[str] = []
        dropped_verified: list[str] = []

        for claim in active:
            if not candidate_tokens:
                term_ok = False
                neg_ok = False
            else:
                if claim.key_terms:
                    matched = sum(
                        1
                        for term in claim.key_terms
                        if (term in candidate_lower if " " in term else term in candidate_token_set)
                    )
                    coverage = matched / len(claim.key_terms)
                    term_ok = matched > 0 and coverage >= min_term_coverage
                else:
                    term_ok = claim.claim_text.strip().lower() in candidate_lower

                neg_ok = _negation_preserved(
                    claim_text=claim.claim_text,
                    key_terms=claim.key_terms,
                    candidate_tokens=candidate_tokens,
                    candidate_clauses=candidate_clauses,
                    candidate_lower=candidate_lower,
                )

            if term_ok and neg_ok:
                preserved.append(claim.claim_id)
            elif claim.is_verified:
                dropped_verified.append(claim.claim_id)
            else:
                dropped_unverified.append(claim.claim_id)

        has_dropped = bool(dropped_unverified or dropped_verified)
        return RewriteConstraintAuditVerdict(
            accepted=not has_dropped,
            candidate_score=candidate_score,
            prior_working_score=prior_working_score,
            score_improved=score_improved,
            active_baseline_count=len(active),
            preserved_claim_ids=tuple(preserved),
            dropped_unverified_claim_ids=tuple(dropped_unverified),
            dropped_verified_claim_ids=tuple(dropped_verified),
            rejection_reason="dropped_baseline_constraints" if has_dropped else None,
        )
