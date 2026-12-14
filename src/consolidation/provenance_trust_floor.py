"""Fetch-time provenance minting with monotonic downgrade-only trust floor propagation.

Prevents consolidation passes and downstream packet/intrinsic stages from elevating
epistemic trust above the weakest source evidence or self-asserting `'verified'`:
1. `TrustTier` total-order lattice:
   `VERIFIED > CORROBORATED > ADVISORY > QUARANTINED > UNTRUSTED`.
2. Read-path fetch-time provenance minting (`mint_fetch_provenance`), never writable
   by compressors to self-upgrade summaries.
3. Monotonic `downgrade_only_merge` computing the weakest-link trust floor across
   upstream inputs and rejecting elevation attempts.
4. `RecheckDemotionTracker` tracking per-class source recheck mismatch rates (default
   12.5% threshold) and auto-demoting classes in memory with zero write-back I/O.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class TrustTier(StrEnum):
    """Strict total-order epistemic trust lattice (`VERIFIED > ... > UNTRUSTED`)."""

    VERIFIED = "verified"
    CORROBORATED = "corroborated"
    ADVISORY = "advisory"
    QUARANTINED = "quarantined"
    UNTRUSTED = "untrusted"

    @property
    def rank(self) -> int:
        return _TRUST_TIER_RANK[self]

    def demote_one_step(self) -> TrustTier:
        order = (
            TrustTier.UNTRUSTED,
            TrustTier.QUARANTINED,
            TrustTier.ADVISORY,
            TrustTier.CORROBORATED,
            TrustTier.VERIFIED,
        )
        idx = order.index(self)
        return order[max(0, idx - 1)]

    def __lt__(self, other: object) -> bool:
        if isinstance(other, TrustTier):
            return self.rank < other.rank
        return NotImplemented

    def __le__(self, other: object) -> bool:
        if isinstance(other, TrustTier):
            return self.rank <= other.rank
        return NotImplemented

    def __gt__(self, other: object) -> bool:
        if isinstance(other, TrustTier):
            return self.rank > other.rank
        return NotImplemented

    def __ge__(self, other: object) -> bool:
        if isinstance(other, TrustTier):
            return self.rank >= other.rank
        return NotImplemented


_TRUST_TIER_RANK: dict[TrustTier, int] = {
    TrustTier.UNTRUSTED: 1,
    TrustTier.QUARANTINED: 2,
    TrustTier.ADVISORY: 3,
    TrustTier.CORROBORATED: 4,
    TrustTier.VERIFIED: 5,
}


def parse_trust_tier(
    raw: str | TrustTier | None, *, default: TrustTier = TrustTier.ADVISORY
) -> TrustTier:
    """Parse an optional string or `TrustTier` into a canonical `TrustTier`."""
    if isinstance(raw, TrustTier):
        return raw
    norm = str(raw or "").strip().lower()
    for tier in TrustTier:
        if tier.value == norm:
            return tier
    return default


def downgrade_only_merge(*tiers: TrustTier | Iterable[TrustTier]) -> TrustTier:
    """Return the strict weakest-link `TrustTier` across one or more inputs."""
    flattened: list[TrustTier] = []
    for item in tiers:
        if isinstance(item, TrustTier):
            flattened.append(item)
        else:
            flattened.extend(item)
    if not flattened:
        return TrustTier.UNTRUSTED
    return min(flattened, key=lambda t: t.rank)


@dataclass(frozen=True)
class FetchProvenanceToken:
    """Read-path-minted provenance tuple certifying fetch context and initial trust tier."""

    memory_id: str
    origin_class: str
    trust_tier: TrustTier
    retrieval_context_hash: str
    fetched_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    minted_by: str = "read_path"
    self_assertion_clamped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "origin_class": self.origin_class,
            "trust_tier": self.trust_tier.value,
            "retrieval_context_hash": self.retrieval_context_hash,
            "fetched_at": self.fetched_at.isoformat(),
            "minted_by": self.minted_by,
            "self_assertion_clamped": self.self_assertion_clamped,
        }


@dataclass(frozen=True)
class TrustPropagationVerdict:
    """Validation outcome when a consolidation or downstream stage proposes an output tier."""

    allowed: bool
    input_floor: TrustTier
    proposed_tier: TrustTier
    effective_tier: TrustTier
    violation: str = ""


def validate_downgrade_only_propagation(
    input_tiers: Sequence[TrustTier],
    proposed_output_tier: TrustTier,
    *,
    writer_role: str = "consolidator",
) -> TrustPropagationVerdict:
    """Ensure downstream stages inherit or downgrade trust, never elevating above input floor."""
    floor = downgrade_only_merge(input_tiers)
    if proposed_output_tier.rank > floor.rank:
        return TrustPropagationVerdict(
            allowed=False,
            input_floor=floor,
            proposed_tier=proposed_output_tier,
            effective_tier=floor,
            violation=(
                f"{writer_role} attempted forbidden trust elevation "
                f"{floor.value} -> {proposed_output_tier.value}"
            ),
        )
    return TrustPropagationVerdict(
        allowed=True,
        input_floor=floor,
        proposed_tier=proposed_output_tier,
        effective_tier=proposed_output_tier,
    )


class RecheckDemotionTracker:
    """Tracks per-origin-class source recheck outcomes and demotes classes without write-back I/O."""

    def __init__(
        self,
        *,
        mismatch_threshold: float = 0.125,
        min_samples: int = 4,
    ) -> None:
        self.mismatch_threshold = max(0.0, min(1.0, float(mismatch_threshold)))
        self.min_samples = max(1, int(min_samples))
        self._checks: dict[str, int] = {}
        self._mismatches: dict[str, int] = {}

    def record_recheck(self, origin_class: str, *, matched_source: bool) -> None:
        key = (origin_class or "unknown").strip().lower() or "unknown"
        self._checks[key] = self._checks.get(key, 0) + 1
        if not matched_source:
            self._mismatches[key] = self._mismatches.get(key, 0) + 1

    def mismatch_rate(self, origin_class: str) -> float:
        key = (origin_class or "unknown").strip().lower() or "unknown"
        total = self._checks.get(key, 0)
        if total <= 0:
            return 0.0
        return self._mismatches.get(key, 0) / total

    def is_class_demoted(self, origin_class: str) -> bool:
        key = (origin_class or "unknown").strip().lower() or "unknown"
        total = self._checks.get(key, 0)
        if total < self.min_samples:
            return False
        return self.mismatch_rate(key) > self.mismatch_threshold

    def apply_measured_demotion(self, origin_class: str, tier: TrustTier) -> TrustTier:
        """Demote `tier` in memory when `origin_class` exceeds the recheck mismatch threshold."""
        if self.is_class_demoted(origin_class):
            return tier.demote_one_step()
        return tier

    def stats(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for cls_key, total in self._checks.items():
            mismatches = self._mismatches.get(cls_key, 0)
            rate = mismatches / total if total > 0 else 0.0
            out[cls_key] = {
                "total_rechecks": total,
                "mismatches": mismatches,
                "mismatch_rate": round(rate, 4),
                "demoted": self.is_class_demoted(cls_key),
            }
        return out


def classify_fetch_trust_tier(
    memory: Any,
    *,
    serve_status_marker: str = "",
    demotion_tracker: RecheckDemotionTracker | None = None,
) -> tuple[str, str, TrustTier, bool]:
    """Zero-hash fast path returning `(memory_id, origin_class, trust_tier, self_assertion_clamped)`."""
    rec = getattr(memory, "record", memory)
    mem_id = str(getattr(rec, "id", "unknown"))
    meta: dict[str, Any] = getattr(rec, "metadata", None) or {}
    conf = float(getattr(rec, "confidence", 0.5) or 0.0)

    prov = getattr(rec, "provenance", None)
    raw_src = getattr(prov, "source", "") if prov is not None else ""
    src_val = str(getattr(raw_src, "value", raw_src) or "").strip().lower()

    is_compressed = (
        bool(meta.get("consolidated"))
        or bool(meta.get("compaction_lineage"))
        or str(meta.get("origin_class") or "").strip().lower() in {"compressed", "summary"}
    )
    origin_class = (
        str(
            meta.get("origin_class")
            or (
                "compressed"
                if is_compressed
                else ("witnessed" if src_val == "user_explicit" else "reported")
            )
        )
        .strip()
        .lower()
    )

    marker = (serve_status_marker or "").strip().lower()
    raw_declared_tier = str(meta.get("trust_tier") or "").strip().lower()
    minted_by_meta = str(meta.get("provenance_minted_by") or "").strip().lower()
    self_assertion_clamped = False

    if raw_declared_tier == "untrusted" or conf < 0.2:
        tier = TrustTier.UNTRUSTED
    elif (
        marker.startswith("quarantined:")
        or marker in {"dangling_pointer", "evidence_unrecoverable", "provenance_orphaned"}
        or raw_declared_tier == "quarantined"
    ):
        tier = TrustTier.QUARANTINED
    elif is_compressed:
        # Summaries written by consolidation cannot self-assert VERIFIED/CORROBORATED
        if raw_declared_tier in {"verified", "corroborated"} and minted_by_meta != "read_path":
            self_assertion_clamped = True
        tier = TrustTier.ADVISORY
    elif marker in {
        "stale_witness",
        "revision_drifted",
        "reconstructed_provenance",
        "echo_verified",
        "unanchored_verified",
        "provenance_discounted",
        "premise_invalidated",
        "falsified_overturned",
        "stale_hypothesis_recheck_required",
        "confirmation_not_check",
        "invalid_predicate",
    }:
        tier = TrustTier.ADVISORY
    elif raw_declared_tier:
        tier = parse_trust_tier(raw_declared_tier, default=TrustTier.ADVISORY)
    elif src_val == "user_explicit" and conf >= 0.8:
        tier = TrustTier.VERIFIED
    elif int(meta.get("corroboration_count") or 0) >= 2 or (
        src_val in {"user_implicit", "observation", "tool_result"} and conf >= 0.75
    ):
        tier = TrustTier.CORROBORATED
    else:
        tier = TrustTier.ADVISORY

    if demotion_tracker is not None:
        tier = demotion_tracker.apply_measured_demotion(origin_class, tier)
    return mem_id, origin_class, tier, self_assertion_clamped


def mint_fetch_provenance(
    memory: Any,
    *,
    query: str = "",
    serve_status_marker: str = "",
    demotion_tracker: RecheckDemotionTracker | None = None,
    fetched_at: datetime | None = None,
) -> FetchProvenanceToken:
    """Mint a read-path provenance token and initial `TrustTier` for a retrieved memory."""
    ts = fetched_at or datetime.now(UTC)
    mem_id, origin_class, tier, self_assertion_clamped = classify_fetch_trust_tier(
        memory,
        serve_status_marker=serve_status_marker,
        demotion_tracker=demotion_tracker,
    )
    retrieval_source = str(getattr(memory, "retrieval_source", "") or "episodic").strip().lower()

    ctx_digest = hashlib.sha256(
        json.dumps(
            {
                "memory_id": mem_id,
                "query": (query or "").strip(),
                "retrieval_source": retrieval_source,
                "fetched_at": ts.isoformat(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    return FetchProvenanceToken(
        memory_id=mem_id,
        origin_class=origin_class,
        trust_tier=tier,
        retrieval_context_hash=ctx_digest,
        fetched_at=ts,
        minted_by="read_path",
        self_assertion_clamped=self_assertion_clamped,
    )
