"""Grounded-Condition Re-Attestation Chains: append-only precondition attestation.

Instead of mutating a grounded condition's state label in place, stores an
append-only chain of ``(attested_at, verdict, witness_ref)`` observations, folds
the active vs resolved state on read, and surfaces explicit ``unattested_since``
staleness when a condition's TTL lapses:
1. Append-Only Chain: ``ConditionAttestationChain`` only appends new
   ``AttestationObservation`` entries with ``verdict in {'still_blocks', 'resolved'}``
   and never edits prior observations or state labels in place.
2. On-Read State Folding: ``read_folded_state`` reduces the chain on read,
   exposing ``is_stale``, ``unattested_since``, and a human-readable
   ``unattested since <ts>`` status when elapsed time exceeds ``ttl_seconds``.
3. Micro-Sleep Recheck Scheduling: ``list_due_for_recheck`` and
   ``recheck_condition`` support cheap re-evaluation of external precondition
   callables and append fresh attestations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

VERDICT_STILL_BLOCKS = "still_blocks"
VERDICT_RESOLVED = "resolved"
VALID_ATTESTATION_VERDICTS = frozenset({VERDICT_STILL_BLOCKS, VERDICT_RESOLVED})

DERIVED_STATE_STILL_BLOCKS = "still_blocks"
DERIVED_STATE_RESOLVED = "resolved"
DERIVED_STATE_UNATTESTED_STALE = "unattested_stale"


def _ensure_utc(ts: datetime | None) -> datetime:
    if ts is None:
        return datetime.now(UTC)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


@dataclass(frozen=True)
class AttestationObservation:
    """Immutable append-only attestation event for a grounded condition."""

    attested_at: datetime
    verdict: str
    witness_ref: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in VALID_ATTESTATION_VERDICTS:
            raise ValueError(
                f"Invalid verdict {self.verdict!r}; expected one of "
                f"{sorted(VALID_ATTESTATION_VERDICTS)}"
            )
        if not str(self.witness_ref or "").strip():
            raise ValueError("witness_ref must be non-empty.")


@dataclass(frozen=True)
class GroundedConditionSpec:
    """Metadata describing a grounded precondition tracked by an attestation chain."""

    condition_id: str
    description: str
    ttl_seconds: float
    created_at: datetime


@dataclass(frozen=True)
class FoldedConditionState:
    """Derived condition state folded on read from the append-only attestation chain."""

    condition_id: str
    derived_state: str
    latest_verdict: str
    latest_attested_at: datetime
    latest_witness_ref: str
    is_stale: bool
    unattested_since: datetime | None
    staleness_message: str
    attestation_count: int
    chain: tuple[AttestationObservation, ...]


class ConditionAttestationChain:
    """Persists append-only precondition attestations and folds state on read."""

    def __init__(self, *, default_ttl_seconds: float = 3600.0) -> None:
        self._default_ttl_seconds = max(1.0, float(default_ttl_seconds))
        self._specs: dict[str, GroundedConditionSpec] = {}
        self._chains: dict[str, list[AttestationObservation]] = {}

    def register_condition(
        self,
        *,
        condition_id: str,
        description: str,
        ttl_seconds: float | None = None,
        initial_verdict: str = VERDICT_STILL_BLOCKS,
        witness_ref: str = "initial_grounding",
        attested_at: datetime | None = None,
        note: str = "",
    ) -> AttestationObservation:
        """Register a grounded condition and record its initial attestation."""
        if condition_id in self._specs:
            raise ValueError(f"Condition {condition_id!r} already registered.")
        ts = _ensure_utc(attested_at)
        ttl = max(1.0, float(ttl_seconds)) if ttl_seconds is not None else self._default_ttl_seconds
        obs = AttestationObservation(
            attested_at=ts,
            verdict=initial_verdict,
            witness_ref=witness_ref,
            note=note,
        )
        self._specs[condition_id] = GroundedConditionSpec(
            condition_id=condition_id,
            description=description,
            ttl_seconds=ttl,
            created_at=ts,
        )
        self._chains[condition_id] = [obs]
        return obs

    def append_attestation(
        self,
        condition_id: str,
        *,
        verdict: str,
        witness_ref: str,
        attested_at: datetime | None = None,
        note: str = "",
    ) -> AttestationObservation:
        """Append a new observation without mutating any existing attestation."""
        if condition_id not in self._chains:
            raise KeyError(f"Unknown condition_id: {condition_id!r}")
        chain = self._chains[condition_id]
        ts = _ensure_utc(attested_at)
        if chain and ts < chain[-1].attested_at:
            raise ValueError(
                "Appended attestation timestamp cannot precede the latest attestation."
            )
        obs = AttestationObservation(
            attested_at=ts,
            verdict=verdict,
            witness_ref=witness_ref,
            note=note,
        )
        chain.append(obs)
        return obs

    def recheck_condition(
        self,
        condition_id: str,
        *,
        recheck_fn: Callable[[], bool | str],
        witness_ref: str,
        at: datetime | None = None,
        note: str = "",
    ) -> AttestationObservation:
        """Execute precondition callable and append resulting attestation."""
        raw = recheck_fn()
        if isinstance(raw, bool):
            verdict = VERDICT_STILL_BLOCKS if raw else VERDICT_RESOLVED
        else:
            verdict = str(raw).strip().lower()
        return self.append_attestation(
            condition_id,
            verdict=verdict,
            witness_ref=witness_ref,
            attested_at=at,
            note=note,
        )

    def get_chain(self, condition_id: str) -> tuple[AttestationObservation, ...]:
        if condition_id not in self._chains:
            raise KeyError(f"Unknown condition_id: {condition_id!r}")
        return tuple(self._chains[condition_id])

    def read_folded_state(
        self,
        condition_id: str,
        *,
        as_of: datetime | None = None,
    ) -> FoldedConditionState:
        """Fold append-only observations into derived active/resolved/stale state."""
        if condition_id not in self._chains:
            raise KeyError(f"Unknown condition_id: {condition_id!r}")
        spec = self._specs[condition_id]
        chain = tuple(self._chains[condition_id])
        latest = chain[-1]
        now = _ensure_utc(as_of)
        age_seconds = max(0.0, (now - latest.attested_at).total_seconds())
        is_stale = age_seconds > spec.ttl_seconds

        if is_stale:
            derived = DERIVED_STATE_UNATTESTED_STALE
            unattested_since: datetime | None = latest.attested_at
            staleness_msg = f"unattested since {latest.attested_at.isoformat()}"
        elif latest.verdict == VERDICT_RESOLVED:
            derived = DERIVED_STATE_RESOLVED
            unattested_since = None
            staleness_msg = ""
        else:
            derived = DERIVED_STATE_STILL_BLOCKS
            unattested_since = None
            staleness_msg = ""

        return FoldedConditionState(
            condition_id=condition_id,
            derived_state=derived,
            latest_verdict=latest.verdict,
            latest_attested_at=latest.attested_at,
            latest_witness_ref=latest.witness_ref,
            is_stale=is_stale,
            unattested_since=unattested_since,
            staleness_message=staleness_msg,
            attestation_count=len(chain),
            chain=chain,
        )

    def list_due_for_recheck(
        self,
        *,
        as_of: datetime | None = None,
        include_resolved: bool = False,
    ) -> tuple[str, ...]:
        """Return condition IDs whose attestation TTL has lapsed."""
        now = _ensure_utc(as_of)
        due: list[str] = []
        for cid in sorted(self._chains.keys()):
            folded = self.read_folded_state(cid, as_of=now)
            if not folded.is_stale:
                continue
            if not include_resolved and folded.latest_verdict == VERDICT_RESOLVED:
                continue
            due.append(cid)
        return tuple(due)


__all__ = [
    "DERIVED_STATE_RESOLVED",
    "DERIVED_STATE_STILL_BLOCKS",
    "DERIVED_STATE_UNATTESTED_STALE",
    "VALID_ATTESTATION_VERDICTS",
    "VERDICT_RESOLVED",
    "VERDICT_STILL_BLOCKS",
    "AttestationObservation",
    "ConditionAttestationChain",
    "FoldedConditionState",
    "GroundedConditionSpec",
]
