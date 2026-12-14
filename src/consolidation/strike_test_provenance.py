"""Strike-Test Provenance: pure-CPU claim ablation and load-bearing exclusion records.

Separates genuinely ``used`` claims from ``read_not_used`` citations by ablating each
cited source claim against summary sentences and pending-action dependencies, while
promoting invisible structural work into first-class records feeding ``OmissionLedger``:
1. Counterfactual Claim Ablation: removing each cited claim checks whether every
   summary sentence and pending action still retains support; claims whose removal
   breaks nothing are tagged ``read_not_used``.
2. First-Class Invisible Work Records:
   - ``ExclusionRecord{claim_id, claim, reason, date, excluded_section}``
   - ``RuledOutRecord{claim_id, claim, rival_explanation, disqualifying_evidence}``
   - ``FramingRecord{claim_id, frame_claim, absorbed_into}``
3. ``OmissionLedger`` Integration: feeds exclusions and ruled-out alternatives directly
   into ``OmissionLedger`` with explicit ``retirement_condition`` values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .omission_ledger import (
    CLAIM_TYPE_CAVEAT,
    CLAIM_TYPE_REJECTED_ALTERNATIVE,
    LIFECYCLE_AGING,
    OmissionLedger,
)

TAG_USED = "used"
TAG_READ_NOT_USED = "read_not_used"


def _tokenize_words(text: str) -> frozenset[str]:
    buf: list[str] = []
    for ch in str(text or "").lower():
        buf.append(ch if ch.isalnum() or ch == "_" else " ")
    return frozenset(tok for tok in "".join(buf).split() if len(tok) > 2)


@dataclass(frozen=True)
class CitedSourceClaim:
    """Source claim cited or consulted when building a consolidated summary."""

    claim_id: str
    text: str
    excluded_section: str | None = None
    exclusion_reason: str = ""
    rival_explanation: str | None = None
    disqualifying_evidence: str | None = None
    framing_absorbed_into: str | None = None
    retirement_condition: str = "recheck if underlying source or action state changes"


@dataclass(frozen=True)
class SummarySentenceSupport:
    """Summary sentence with explicit or lexical claim dependencies."""

    sentence_id: str
    text: str
    cited_claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PendingActionDependency:
    """Pending action depending on source claims even if omitted from prose summary."""

    action_id: str
    description: str
    required_claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExclusionRecord:
    """First-class record for claims that caused a section/candidate to be excluded."""

    claim_id: str
    claim: str
    reason: str
    date: datetime
    excluded_section: str
    retirement_condition: str


@dataclass(frozen=True)
class RuledOutRecord:
    """First-class record for load-bearing exclusions that disqualified a rival theory."""

    claim_id: str
    claim: str
    rival_explanation: str
    disqualifying_evidence: str
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class FramingRecord:
    """First-class record for claims absorbed into summary structure rather than prose."""

    claim_id: str
    frame_claim: str
    absorbed_into: str
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class StrikeClaimVerdict:
    """Per-claim strike-test ablation classification."""

    claim_id: str
    provenance_tag: str
    broken_sentence_ids: tuple[str, ...]
    broken_action_ids: tuple[str, ...]
    load_bearing_role: str


@dataclass(frozen=True)
class StrikeTestReport:
    """Consolidated strike-test audit output and emitted first-class records."""

    claim_verdicts: tuple[StrikeClaimVerdict, ...]
    used_claim_ids: tuple[str, ...]
    read_not_used_claim_ids: tuple[str, ...]
    exclusion_records: tuple[ExclusionRecord, ...]
    ruled_out_records: tuple[RuledOutRecord, ...]
    framing_records: tuple[FramingRecord, ...]
    omission_ledger_ids: tuple[str, ...]


class StrikeTestAuditor:
    """Pure-CPU strike-test auditor ablating claims against summary & action graphs."""

    def __init__(self, *, min_lexical_overlap: float = 0.50) -> None:
        self._min_lexical_overlap = max(0.1, min(1.0, float(min_lexical_overlap)))

    def _sentence_supported_without(
        self,
        sentence: SummarySentenceSupport,
        removed_claim_id: str,
        remaining_claims: dict[str, CitedSourceClaim],
        remaining_tokens: dict[str, frozenset[str]],
    ) -> bool:
        if sentence.cited_claim_ids:
            surviving_explicit = [
                cid
                for cid in sentence.cited_claim_ids
                if cid != removed_claim_id and cid in remaining_claims
            ]
            return len(surviving_explicit) > 0

        s_tokens = _tokenize_words(sentence.text)
        if not s_tokens:
            return True
        union_tokens: set[str] = set()
        for cid, c_toks in remaining_tokens.items():
            if cid != removed_claim_id:
                union_tokens.update(c_toks)
        coverage = len(s_tokens & union_tokens) / float(len(s_tokens))
        return coverage >= self._min_lexical_overlap

    @staticmethod
    def _action_supported_without(
        action: PendingActionDependency,
        removed_claim_id: str,
        remaining_claims: dict[str, CitedSourceClaim],
        remaining_tokens: dict[str, frozenset[str]],
    ) -> bool:
        if action.required_claim_ids:
            return all(
                cid != removed_claim_id and cid in remaining_claims
                for cid in action.required_claim_ids
            )
        a_tokens = _tokenize_words(action.description)
        if not a_tokens:
            return True
        union_tokens: set[str] = set()
        for cid, c_toks in remaining_tokens.items():
            if cid != removed_claim_id:
                union_tokens.update(c_toks)
        return len(a_tokens & union_tokens) / float(len(a_tokens)) >= 0.50

    def strike_audit(
        self,
        *,
        claims: Sequence[CitedSourceClaim],
        sentences: Sequence[SummarySentenceSupport] = (),
        pending_actions: Sequence[PendingActionDependency] = (),
        omission_ledger: OmissionLedger | None = None,
        audit_time: datetime | None = None,
    ) -> StrikeTestReport:
        """Ablate each claim and emit used/read-not-used tags + invisible work records."""
        now = audit_time or datetime.now(UTC)
        claim_map = {c.claim_id: c for c in claims}
        token_map = {c.claim_id: _tokenize_words(c.text) for c in claims}

        verdicts: list[StrikeClaimVerdict] = []
        used_ids: list[str] = []
        read_not_used_ids: list[str] = []
        exclusions: list[ExclusionRecord] = []
        ruled_outs: list[RuledOutRecord] = []
        framings: list[FramingRecord] = []
        ledger_ids: list[str] = []

        for claim in claims:
            cid = claim.claim_id
            remaining = {k: v for k, v in claim_map.items() if k != cid}
            remaining_toks = {k: v for k, v in token_map.items() if k != cid}

            broken_sents = tuple(
                s.sentence_id
                for s in sentences
                if not self._sentence_supported_without(s, cid, remaining, remaining_toks)
            )
            broken_acts = tuple(
                a.action_id
                for a in pending_actions
                if not self._action_supported_without(a, cid, remaining, remaining_toks)
            )

            roles: list[str] = []
            if broken_sents:
                roles.append("summary_support")
            if broken_acts:
                roles.append("pending_action_dependency")

            if claim.excluded_section:
                roles.append("exclusion")
                ex_rec = ExclusionRecord(
                    claim_id=cid,
                    claim=claim.text,
                    reason=claim.exclusion_reason or f"excluded:{claim.excluded_section}",
                    date=now,
                    excluded_section=claim.excluded_section,
                    retirement_condition=claim.retirement_condition,
                )
                exclusions.append(ex_rec)
                if omission_ledger is not None:
                    fid = f"strike-exclusion:{cid}"
                    omission_ledger.record_omission(
                        fact_id=fid,
                        claim_text=claim.text,
                        claim_type=CLAIM_TYPE_CAVEAT,
                        reason=ex_rec.reason,
                        retirement_condition=ex_rec.retirement_condition,
                        lifecycle=LIFECYCLE_AGING,
                        recorded_at=now,
                        metadata={"excluded_section": claim.excluded_section},
                    )
                    ledger_ids.append(fid)

            if claim.rival_explanation and claim.disqualifying_evidence:
                roles.append("ruled_out_rival")
                ro_rec = RuledOutRecord(
                    claim_id=cid,
                    claim=claim.text,
                    rival_explanation=claim.rival_explanation,
                    disqualifying_evidence=claim.disqualifying_evidence,
                    recorded_at=now,
                )
                ruled_outs.append(ro_rec)
                if omission_ledger is not None:
                    fid = f"strike-ruled-out:{cid}"
                    omission_ledger.record_omission(
                        fact_id=fid,
                        claim_text=claim.rival_explanation,
                        claim_type=CLAIM_TYPE_REJECTED_ALTERNATIVE,
                        reason=claim.disqualifying_evidence,
                        retirement_condition=claim.retirement_condition,
                        lifecycle=LIFECYCLE_AGING,
                        recorded_at=now,
                        metadata={"disqualified_by_claim_id": cid},
                    )
                    ledger_ids.append(fid)

            if claim.framing_absorbed_into:
                roles.append("absorbed_framing")
                framings.append(
                    FramingRecord(
                        claim_id=cid,
                        frame_claim=claim.text,
                        absorbed_into=claim.framing_absorbed_into,
                        recorded_at=now,
                    )
                )

            if roles:
                tag = TAG_USED
                used_ids.append(cid)
            else:
                tag = TAG_READ_NOT_USED
                read_not_used_ids.append(cid)
                if omission_ledger is not None:
                    fid = f"strike-unused:{cid}"
                    omission_ledger.record_omission(
                        fact_id=fid,
                        claim_text=claim.text,
                        claim_type=CLAIM_TYPE_CAVEAT,
                        reason="read_not_used_in_ablation",
                        retirement_condition=claim.retirement_condition,
                        lifecycle=LIFECYCLE_AGING,
                        recorded_at=now,
                    )
                    ledger_ids.append(fid)

            verdicts.append(
                StrikeClaimVerdict(
                    claim_id=cid,
                    provenance_tag=tag,
                    broken_sentence_ids=broken_sents,
                    broken_action_ids=broken_acts,
                    load_bearing_role=",".join(roles) if roles else "none",
                )
            )

        return StrikeTestReport(
            claim_verdicts=tuple(verdicts),
            used_claim_ids=tuple(used_ids),
            read_not_used_claim_ids=tuple(read_not_used_ids),
            exclusion_records=tuple(exclusions),
            ruled_out_records=tuple(ruled_outs),
            framing_records=tuple(framings),
            omission_ledger_ids=tuple(ledger_ids),
        )


__all__ = [
    "TAG_READ_NOT_USED",
    "TAG_USED",
    "CitedSourceClaim",
    "ExclusionRecord",
    "FramingRecord",
    "PendingActionDependency",
    "RuledOutRecord",
    "StrikeClaimVerdict",
    "StrikeTestAuditor",
    "StrikeTestReport",
    "SummarySentenceSupport",
]
