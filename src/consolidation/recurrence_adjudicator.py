"""Contradiction Recurrence Adjudication: protect curated SemanticFacts from 1-shot noise.

Replaces naive last-write-wins overwrites during episodic-to-neocortical consolidation
with a distinct-episode / distinct-session recurrence gate:
1. Conflict Detection: compares incoming episodic claims against protected high-confidence
   curated ``SemanticFact`` entries and computes a deterministic ``conflict_signature``.
2. Recurrence Gate: requires ``recurrence_count >= min_recurrences`` (default ``3``) from
   distinct episodes/sessions within ``recurrence_window`` before promoting a rule change.
3. Scoped Episodic Exceptions: singletons and sub-quorum contradictions (``< 3``) leave the
   curated ``SemanticFact`` untouched and file an expiring ``ScopedEpisodicExceptionRecord``.
4. Governance & Loudness Attestation: every rule promotion records which heuristic fired and
   audits source concentration so frequency math never hides single-source loudness.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from ..memory.neocortical.schemas import SemanticFact

DECISION_ALLOW_DIRECT_UPDATE = "allow_direct_update"
DECISION_SCOPED_EPISODIC_EXCEPTION = "scoped_episodic_exception"
DECISION_PROMOTE_RULE_CHANGE = "promote_rule_change"

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "forbidden",
        "prohibited",
        "disallow",
        "disallowed",
        "disabled",
        "disable",
        "false",
        "off",
        "avoid",
        "without",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "and"}
)


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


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


def _canonical_claim_fingerprint(value: Any) -> str:
    tokens = [tok for tok in _linear_tokenize(str(value or "")) if tok not in _STOPWORDS]
    if not tokens:
        return "empty"
    has_neg = any(tok in _NEGATION_TOKENS for tok in tokens)
    content = sorted(set(tokens) - _NEGATION_TOKENS)
    prefix = "neg:" if has_neg else "pos:"
    return prefix + "_".join(content)


def compute_conflict_signature(tenant_id: str, fact_key: str, claim_value: Any) -> str:
    """Compute stable 16-hex SHA-256 signature for ``(tenant_id, fact_key, claim_value)``."""
    fp = _canonical_claim_fingerprint(claim_value)
    payload = f"{tenant_id.strip()}|{fact_key.strip().lower()}|{fp}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_contradictory_value(
    curated_value: Any,
    incoming_value: Any,
    *,
    compatible_jaccard_threshold: float = 0.75,
) -> bool:
    """Return True if ``incoming_value`` contradicts ``curated_value`` in O(N) time."""
    cur_str = str(curated_value or "").strip()
    inc_str = str(incoming_value or "").strip()
    if not cur_str or not inc_str:
        return False
    if cur_str.lower() == inc_str.lower():
        return False

    cur_tokens = [t for t in _linear_tokenize(cur_str) if t not in _STOPWORDS]
    inc_tokens = [t for t in _linear_tokenize(inc_str) if t not in _STOPWORDS]
    if not cur_tokens or not inc_tokens:
        return cur_str.lower() != inc_str.lower()

    cur_neg = any(t in _NEGATION_TOKENS for t in cur_tokens)
    inc_neg = any(t in _NEGATION_TOKENS for t in inc_tokens)
    if cur_neg != inc_neg:
        return True

    cur_set = set(cur_tokens) - _NEGATION_TOKENS
    inc_set = set(inc_tokens) - _NEGATION_TOKENS
    if not cur_set or not inc_set:
        return cur_neg != inc_neg

    union = cur_set | inc_set
    inter = cur_set & inc_set
    jaccard_sim = len(inter) / len(union) if union else 1.0
    return jaccard_sim < compatible_jaccard_threshold


@dataclass(frozen=True)
class ScopedEpisodicExceptionRecord:
    """Episodic-only exception tag filed when a contradiction is below recurrence quorum."""

    exception_id: str
    tenant_id: str
    curated_fact_id: str
    curated_key: str
    curated_value: str
    episodic_claim_value: str
    conflict_signature: str
    episode_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    recurrence_count: int
    required_recurrences: int
    created_at: datetime
    expires_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "exception_id": self.exception_id,
            "kind": DECISION_SCOPED_EPISODIC_EXCEPTION,
            "tenant_id": self.tenant_id,
            "curated_fact_id": self.curated_fact_id,
            "curated_key": self.curated_key,
            "curated_value": self.curated_value,
            "episodic_claim_value": self.episodic_claim_value,
            "conflict_signature": self.conflict_signature,
            "episode_ids": list(self.episode_ids),
            "session_ids": list(self.session_ids),
            "recurrence_count": self.recurrence_count,
            "required_recurrences": self.required_recurrences,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
        }


@dataclass(frozen=True)
class GovernancePromotionAttestation:
    """Inspectable governance and loudness audit emitted when an episodic rule change promotes."""

    attestation_id: str
    tenant_id: str
    curated_key: str
    superseded_fact_id: str
    superseded_version: int
    promoted_value: str
    conflict_signature: str
    heuristic_fired: str
    trigger_source: str
    observed_recurrences: int
    min_recurrences: int
    distinct_episode_ids: tuple[str, ...]
    distinct_session_ids: tuple[str, ...]
    loudness_audit: dict[str, Any]
    promoted_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "attestation_id": self.attestation_id,
            "tenant_id": self.tenant_id,
            "curated_key": self.curated_key,
            "superseded_fact_id": self.superseded_fact_id,
            "superseded_version": self.superseded_version,
            "promoted_value": self.promoted_value,
            "conflict_signature": self.conflict_signature,
            "heuristic_fired": self.heuristic_fired,
            "trigger_source": self.trigger_source,
            "observed_recurrences": self.observed_recurrences,
            "min_recurrences": self.min_recurrences,
            "distinct_episode_ids": list(self.distinct_episode_ids),
            "distinct_session_ids": list(self.distinct_session_ids),
            "loudness_audit": dict(self.loudness_audit),
            "promoted_at": self.promoted_at.isoformat(),
        }


@dataclass(frozen=True)
class _ConflictSighting:
    recurrence_unit: str
    episode_id: str
    session_id: str | None
    trigger_source: str
    observed_at: datetime


@dataclass(frozen=True)
class AdjudicationOutcome:
    """Decision returned by ``ContradictionRecurrenceAdjudicator.adjudicate``."""

    decision: str
    is_contradiction: bool
    conflict_signature: str | None
    recurrence_count: int
    min_recurrences: int
    exception_record: ScopedEpisodicExceptionRecord | None = None
    attestation: GovernancePromotionAttestation | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "is_contradiction": self.is_contradiction,
            "conflict_signature": self.conflict_signature,
            "recurrence_count": self.recurrence_count,
            "min_recurrences": self.min_recurrences,
            "exception_record": (
                self.exception_record.to_dict() if self.exception_record is not None else None
            ),
            "attestation": self.attestation.to_dict() if self.attestation is not None else None,
        }


class ContradictionRecurrenceAdjudicator:
    """Requires N distinct episodic/session recurrences before overwriting curated SemanticFacts."""

    def __init__(
        self,
        *,
        min_recurrences: int = 3,
        curated_confidence_floor: float = 0.75,
        curated_min_evidence_count: int = 2,
        recurrence_window: timedelta = timedelta(days=30),
        exception_ttl: timedelta = timedelta(days=14),
        require_distinct_sessions_when_present: bool = True,
    ) -> None:
        if min_recurrences < 2:
            raise ValueError("min_recurrences must be >= 2 to prevent single-shot overwrite")
        self.min_recurrences = int(min_recurrences)
        self.curated_confidence_floor = float(curated_confidence_floor)
        self.curated_min_evidence_count = max(1, int(curated_min_evidence_count))
        self.recurrence_window = recurrence_window
        self.exception_ttl = exception_ttl
        self.require_distinct_sessions_when_present = bool(require_distinct_sessions_when_present)

        self._sightings: dict[tuple[str, str], list[_ConflictSighting]] = {}
        self._exceptions: list[ScopedEpisodicExceptionRecord] = []
        self._attestations: list[GovernancePromotionAttestation] = []

    @property
    def exceptions(self) -> tuple[ScopedEpisodicExceptionRecord, ...]:
        return tuple(self._exceptions)

    @property
    def attestations(self) -> tuple[GovernancePromotionAttestation, ...]:
        return tuple(self._attestations)

    def is_protected_curated_fact(self, fact: SemanticFact | None) -> bool:
        """Return True if ``fact`` is an active curated rule protected by recurrence gating."""
        if fact is None or not fact.is_current:
            return False
        tags_low = {str(t).strip().lower() for t in (fact.context_tags or [])}
        if "curated" in tags_low or "pinned" in tags_low:
            return True
        if float(fact.confidence) >= self.curated_confidence_floor:
            return True
        return int(fact.evidence_count) >= self.curated_min_evidence_count

    def adjudicate(
        self,
        tenant_id: str,
        *,
        existing_fact: SemanticFact | None,
        incoming_value: Any,
        supporting_episode_ids: Sequence[str],
        session_ids: Sequence[str] | None = None,
        trigger_source: str = "micro_sleep_consolidation",
        now: datetime | None = None,
    ) -> AdjudicationOutcome:
        """Adjudicate an incoming episodic claim against an existing ``SemanticFact``."""
        ref_now = _ensure_utc(now or datetime.now(UTC))

        if existing_fact is None or not self.is_protected_curated_fact(existing_fact):
            return AdjudicationOutcome(
                decision=DECISION_ALLOW_DIRECT_UPDATE,
                is_contradiction=False,
                conflict_signature=None,
                recurrence_count=0,
                min_recurrences=self.min_recurrences,
            )

        if not is_contradictory_value(existing_fact.value, incoming_value):
            return AdjudicationOutcome(
                decision=DECISION_ALLOW_DIRECT_UPDATE,
                is_contradiction=False,
                conflict_signature=None,
                recurrence_count=0,
                min_recurrences=self.min_recurrences,
            )

        sig = compute_conflict_signature(tenant_id, existing_fact.key, incoming_value)
        bucket_key = (tenant_id, sig)

        ep_ids = [str(e).strip() for e in supporting_episode_ids if str(e).strip()]
        if not ep_ids:
            ep_ids = [f"anon-ep-{uuid4().hex[:8]}"]
        sess_ids = [str(s).strip() for s in (session_ids or ()) if str(s).strip()]

        cutoff = ref_now - self.recurrence_window
        prior = [s for s in self._sightings.get(bucket_key, []) if s.observed_at >= cutoff]
        known_units = {s.recurrence_unit for s in prior}

        if self.require_distinct_sessions_when_present and sess_ids:
            for idx, sid in enumerate(dict.fromkeys(sess_ids)):
                unit = f"session:{sid}"
                if unit not in known_units:
                    ep_ref = ep_ids[min(idx, len(ep_ids) - 1)]
                    prior.append(
                        _ConflictSighting(
                            recurrence_unit=unit,
                            episode_id=ep_ref,
                            session_id=sid,
                            trigger_source=trigger_source,
                            observed_at=ref_now,
                        )
                    )
                    known_units.add(unit)
        else:
            for eid in dict.fromkeys(ep_ids):
                unit = f"episode:{eid}"
                if unit not in known_units:
                    prior.append(
                        _ConflictSighting(
                            recurrence_unit=unit,
                            episode_id=eid,
                            session_id=None,
                            trigger_source=trigger_source,
                            observed_at=ref_now,
                        )
                    )
                    known_units.add(unit)

        self._sightings[bucket_key] = prior
        rec_count = len(known_units)
        all_distinct_eps = tuple(dict.fromkeys(s.episode_id for s in prior if s.episode_id))
        all_distinct_sess = tuple(
            dict.fromkeys(s.session_id for s in prior if s.session_id is not None)
        )

        if rec_count < self.min_recurrences:
            exc_rec = ScopedEpisodicExceptionRecord(
                exception_id=f"exc-{uuid4().hex[:12]}",
                tenant_id=tenant_id,
                curated_fact_id=str(existing_fact.id),
                curated_key=existing_fact.key,
                curated_value=str(existing_fact.value),
                episodic_claim_value=str(incoming_value),
                conflict_signature=sig,
                episode_ids=tuple(dict.fromkeys(ep_ids)),
                session_ids=tuple(dict.fromkeys(sess_ids)),
                recurrence_count=rec_count,
                required_recurrences=self.min_recurrences,
                created_at=ref_now,
                expires_at=ref_now + self.exception_ttl,
            )
            self._exceptions.append(exc_rec)
            return AdjudicationOutcome(
                decision=DECISION_SCOPED_EPISODIC_EXCEPTION,
                is_contradiction=True,
                conflict_signature=sig,
                recurrence_count=rec_count,
                min_recurrences=self.min_recurrences,
                exception_record=exc_rec,
            )

        # Quorum reached -> emit governance promotion attestation with loudness audit
        source_counts: dict[str, int] = {}
        for s in prior:
            source_counts[s.trigger_source] = source_counts.get(s.trigger_source, 0) + 1
        dominant_src, dominant_cnt = max(source_counts.items(), key=lambda kv: kv[1])
        loudness_audit = {
            "source_distribution": source_counts,
            "dominant_trigger_source": dominant_src,
            "dominant_source_share": round(dominant_cnt / max(1, len(prior)), 4),
            "distinct_episodes_count": len(all_distinct_eps),
            "distinct_sessions_count": len(all_distinct_sess),
        }
        attestation = GovernancePromotionAttestation(
            attestation_id=f"gov-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            curated_key=existing_fact.key,
            superseded_fact_id=str(existing_fact.id),
            superseded_version=int(existing_fact.version),
            promoted_value=str(incoming_value),
            conflict_signature=sig,
            heuristic_fired="distinct_recurrence_quorum",
            trigger_source=trigger_source,
            observed_recurrences=rec_count,
            min_recurrences=self.min_recurrences,
            distinct_episode_ids=all_distinct_eps,
            distinct_session_ids=all_distinct_sess,
            loudness_audit=loudness_audit,
            promoted_at=ref_now,
        )
        self._attestations.append(attestation)
        return AdjudicationOutcome(
            decision=DECISION_PROMOTE_RULE_CHANGE,
            is_contradiction=True,
            conflict_signature=sig,
            recurrence_count=rec_count,
            min_recurrences=self.min_recurrences,
            attestation=attestation,
        )
