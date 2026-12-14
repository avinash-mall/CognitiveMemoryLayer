"""Correction-event substrate and disposable semantic preference projection (v3.4+ frontier).

Persists operator preference/correction signals as an immutable, hash-chained,
append-only episodic stream (`PreferenceCorrectionEvent`) while treating
neocortical `SemanticFact` preference profiles as disposable, watermarked caches.

Because conclusions are never edited in place—only deterministically folded from
the episodic correction stream—wiping the semantic profile cache and rebuilding
from scratch produces a byte-identical `DisposablePreferenceProfile`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from ..core.schemas import MemoryRecord
from ..memory.neocortical.schemas import FactCategory, SemanticFact


class CorrectionEventType(StrEnum):
    """Canonical operator preference-correction signal types."""

    INTERRUPT = "interrupt"
    REREAD = "re_read"
    ACCEPTED_UNCERTAINTY = "accepted_uncertainty"
    SKIPPED_SCAN = "skipped_scan"
    EXPLICIT_REPAIR = "explicit_repair"
    RETRACT = "retract"


def _canonical_value_json(value: Any) -> str:
    """Deterministic JSON representation for hash-chaining and grouping candidate values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _infer_value_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, list | tuple):
        return "list"
    if isinstance(value, dict):
        return "object"
    return "string"


def _serialize_semantic_fact(fact: SemanticFact) -> dict[str, Any]:
    return {
        "id": fact.id,
        "tenant_id": fact.tenant_id,
        "category": fact.category.value
        if isinstance(fact.category, FactCategory)
        else str(fact.category),
        "key": fact.key,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "value": fact.value,
        "value_type": fact.value_type,
        "context_tags": list(fact.context_tags),
        "confidence": fact.confidence,
        "evidence_count": fact.evidence_count,
        "evidence_ids": list(fact.evidence_ids),
        "valid_from": fact.valid_from.isoformat() if fact.valid_from else None,
        "valid_to": fact.valid_to.isoformat() if fact.valid_to else None,
        "is_current": fact.is_current,
        "created_at": fact.created_at.isoformat(),
        "updated_at": fact.updated_at.isoformat(),
        "version": fact.version,
        "supersedes_id": fact.supersedes_id,
    }


@dataclass(frozen=True)
class PreferenceCorrectionEvent:
    """Immutable append-only episodic preference-correction observation."""

    event_id: str
    sequence_no: int
    tenant_id: str
    scope: str
    subject: str
    preference_key: str
    preferred_value: Any
    event_type: str
    observed_context_fingerprint: str
    token_position: int
    weight: float
    outcome: str
    write_intent: str
    timestamp: datetime
    prev_event_digest: str
    event_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "sequence_no": self.sequence_no,
            "tenant_id": self.tenant_id,
            "scope": self.scope,
            "subject": self.subject,
            "preference_key": self.preference_key,
            "preferred_value": self.preferred_value,
            "event_type": self.event_type,
            "observed_context_fingerprint": self.observed_context_fingerprint,
            "token_position": self.token_position,
            "weight": self.weight,
            "outcome": self.outcome,
            "write_intent": self.write_intent,
            "timestamp": self.timestamp.isoformat(),
            "prev_event_digest": self.prev_event_digest,
            "event_digest": self.event_digest,
        }


@dataclass(frozen=True)
class DisposablePreferenceProfile:
    """Watermarked, disposable `SemanticFact` projection folded from episodic corrections."""

    tenant_id: str
    scope: str | None
    watermark_seq: int
    reference_time: datetime
    facts: tuple[SemanticFact, ...] = field(default_factory=tuple)
    profile_bytes: bytes = b""
    profile_digest: str = ""

    def staleness_events_behind(self, current_max_seq: int) -> int:
        return max(0, int(current_max_seq) - self.watermark_seq)

    def is_stale(self, current_max_seq: int, *, max_watermark_lag: int = 0) -> bool:
        return self.staleness_events_behind(current_max_seq) > max(0, int(max_watermark_lag))

    def get_fact(self, key: str) -> SemanticFact | None:
        for fact in self.facts:
            if fact.key == key:
                return fact
        return None


def _compute_event_digest(
    *,
    sequence_no: int,
    tenant_id: str,
    scope: str,
    subject: str,
    preference_key: str,
    preferred_value: Any,
    event_type: str,
    observed_context_fingerprint: str,
    token_position: int,
    weight: float,
    outcome: str,
    write_intent: str,
    timestamp: datetime,
    prev_event_digest: str,
) -> str:
    payload = "|".join(
        [
            str(sequence_no),
            tenant_id,
            scope,
            subject,
            preference_key,
            _canonical_value_json(preferred_value),
            event_type,
            observed_context_fingerprint,
            str(token_position),
            f"{weight:.6f}",
            outcome,
            write_intent,
            timestamp.isoformat(),
            prev_event_digest,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CorrectionEventSubstrate:
    """Append-only episodic preference-correction log with deterministic profile rebuild."""

    _GENESIS_DIGEST = "0" * 64

    def __init__(
        self,
        *,
        half_life_seconds: float = 86400.0 * 7,
        window_seconds: float | None = 86400.0 * 90,
        min_effective_confidence: float = 0.15,
        max_watermark_lag: int = 0,
    ) -> None:
        if half_life_seconds <= 0:
            raise ValueError("half_life_seconds must be > 0")
        if window_seconds is not None and window_seconds <= 0:
            raise ValueError("window_seconds must be > 0 when provided")
        self.half_life_seconds = float(half_life_seconds)
        self.window_seconds = None if window_seconds is None else float(window_seconds)
        self.min_effective_confidence = float(min_effective_confidence)
        self.max_watermark_lag = max(0, int(max_watermark_lag))

        self._events: list[PreferenceCorrectionEvent] = []
        self._cache: dict[tuple[str, str | None], DisposablePreferenceProfile] = {}

    @property
    def latest_sequence_no(self) -> int:
        return self._events[-1].sequence_no if self._events else 0

    @property
    def cached_profile_count(self) -> int:
        return len(self._cache)

    def tenant_watermark(self, tenant_id: str, *, scope: str | None = None) -> int:
        norm_scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
        max_seq = 0
        for ev in self._events:
            if ev.tenant_id != tenant_id:
                continue
            if norm_scope is not None and ev.scope != norm_scope:
                continue
            if ev.sequence_no > max_seq:
                max_seq = ev.sequence_no
        return max_seq

    def events(
        self,
        tenant_id: str | None = None,
        *,
        scope: str | None = None,
    ) -> tuple[PreferenceCorrectionEvent, ...]:
        """Return an immutable snapshot of persisted correction episodes."""
        norm_scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
        return tuple(
            ev
            for ev in self._events
            if (tenant_id is None or ev.tenant_id == tenant_id)
            and (norm_scope is None or ev.scope == norm_scope)
        )

    def append_event(
        self,
        tenant_id: str,
        preference_key: str,
        preferred_value: Any,
        *,
        event_type: str = CorrectionEventType.EXPLICIT_REPAIR.value,
        scope: str = "global",
        subject: str = "user",
        observed_context_fingerprint: str = "ctx:default",
        token_position: int = 0,
        weight: float = 1.0,
        outcome: str = "observed",
        write_intent: str = "repair",
        timestamp: datetime | None = None,
        event_id: str | None = None,
    ) -> PreferenceCorrectionEvent:
        """Append an immutable preference-correction episode to the substrate."""
        t_id = (tenant_id or "").strip()
        p_key = (preference_key or "").strip()
        if not t_id or not p_key:
            raise ValueError("tenant_id and preference_key must be non-empty")
        if weight <= 0:
            raise ValueError("weight must be > 0")

        norm_scope = (scope or "global").strip() or "global"
        norm_subj = (subject or "user").strip() or "user"
        ev_type = str(event_type).strip().lower() or CorrectionEventType.EXPLICIT_REPAIR.value
        ts = timestamp or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        seq = len(self._events) + 1
        prev_digest = self._events[-1].event_digest if self._events else self._GENESIS_DIGEST
        norm_weight = round(float(weight), 6)
        digest = _compute_event_digest(
            sequence_no=seq,
            tenant_id=t_id,
            scope=norm_scope,
            subject=norm_subj,
            preference_key=p_key,
            preferred_value=preferred_value,
            event_type=ev_type,
            observed_context_fingerprint=observed_context_fingerprint,
            token_position=int(token_position),
            weight=norm_weight,
            outcome=outcome,
            write_intent=write_intent,
            timestamp=ts,
            prev_event_digest=prev_digest,
        )
        det_id = event_id or f"pce-{seq:06d}-{digest[:12]}"
        ev = PreferenceCorrectionEvent(
            event_id=det_id,
            sequence_no=seq,
            tenant_id=t_id,
            scope=norm_scope,
            subject=norm_subj,
            preference_key=p_key,
            preferred_value=preferred_value,
            event_type=ev_type,
            observed_context_fingerprint=observed_context_fingerprint,
            token_position=int(token_position),
            weight=norm_weight,
            outcome=outcome,
            write_intent=write_intent,
            timestamp=ts,
            prev_event_digest=prev_digest,
            event_digest=digest,
        )
        self._events.append(ev)
        return ev

    def ingest_memory_record_episode(
        self,
        record: MemoryRecord,
    ) -> PreferenceCorrectionEvent | None:
        """Project an episodic `MemoryRecord` carrying repair/preference metadata onto substrate."""
        meta = record.metadata or {}
        corr = meta.get("preference_correction")
        write_intent = str(meta.get("write_intent") or "").strip().lower()
        if not isinstance(corr, dict) and write_intent != "repair":
            return None

        corr_dict = corr if isinstance(corr, dict) else {}
        pref_key = str(
            corr_dict.get("preference_key") or record.key or meta.get("preference_key") or ""
        ).strip()
        if not pref_key:
            return None

        ev_type = str(
            corr_dict.get("event_type") or CorrectionEventType.EXPLICIT_REPAIR.value
        ).strip()
        pref_val = corr_dict.get("preferred_value", record.text)
        scope = str(corr_dict.get("scope") or record.namespace or "global").strip() or "global"
        subject = str(corr_dict.get("subject") or meta.get("actor") or "user").strip() or "user"
        ctx_fp = str(
            corr_dict.get("observed_context_fingerprint")
            or meta.get("context_fingerprint")
            or f"session:{record.source_session_id or 'none'}"
        )
        weight = float(corr_dict.get("weight", max(0.1, float(record.confidence))))
        return self.append_event(
            record.tenant_id,
            pref_key,
            pref_val,
            event_type=ev_type,
            scope=scope,
            subject=subject,
            observed_context_fingerprint=ctx_fp,
            token_position=int(corr_dict.get("token_position", 0)),
            weight=weight,
            outcome=str(corr_dict.get("outcome") or "episodic_ingest"),
            write_intent=write_intent or "repair",
            timestamp=record.timestamp,
            event_id=f"pce-rec-{record.id}",
        )

    def verify_chain_integrity(self) -> bool:
        """Verify append-only sequence monotonicity and SHA-256 hash-chain links."""
        expected_prev = self._GENESIS_DIGEST
        for idx, ev in enumerate(self._events, start=1):
            if ev.sequence_no != idx:
                return False
            if ev.prev_event_digest != expected_prev:
                return False
            recomputed = _compute_event_digest(
                sequence_no=ev.sequence_no,
                tenant_id=ev.tenant_id,
                scope=ev.scope,
                subject=ev.subject,
                preference_key=ev.preference_key,
                preferred_value=ev.preferred_value,
                event_type=ev.event_type,
                observed_context_fingerprint=ev.observed_context_fingerprint,
                token_position=ev.token_position,
                weight=ev.weight,
                outcome=ev.outcome,
                write_intent=ev.write_intent,
                timestamp=ev.timestamp,
                prev_event_digest=ev.prev_event_digest,
            )
            if recomputed != ev.event_digest:
                return False
            expected_prev = ev.event_digest
        return True

    def wipe_disposable_cache(self, tenant_id: str | None = None) -> int:
        """Evict disposable semantic preference profiles without touching the event substrate."""
        if tenant_id is None:
            removed = len(self._cache)
            self._cache.clear()
            return removed
        keys = [k for k in self._cache if k[0] == tenant_id]
        for k in keys:
            del self._cache[k]
        return len(keys)

    def fold_profile(
        self,
        tenant_id: str,
        *,
        scope: str | None = None,
        as_of: datetime | None = None,
        up_to_seq: int | None = None,
        use_cache: bool = True,
    ) -> DisposablePreferenceProfile:
        """Deterministically fold disposable `SemanticFact` preference profile from episodes."""
        norm_scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
        cache_key = (tenant_id, norm_scope)
        current_watermark = self.tenant_watermark(tenant_id, scope=norm_scope)

        norm_as_of: datetime | None = None
        if as_of is not None:
            norm_as_of = as_of if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)

        if use_cache and up_to_seq is None and cache_key in self._cache:
            cached = self._cache[cache_key]
            if not cached.is_stale(
                current_watermark, max_watermark_lag=self.max_watermark_lag
            ) and (norm_as_of is None or cached.reference_time == norm_as_of):
                return cached
            # Stale or mismatched horizon -> evict and rebuild from scratch (never edit in place)
            del self._cache[cache_key]

        matching = [
            ev
            for ev in self._events
            if ev.tenant_id == tenant_id
            and (norm_scope is None or ev.scope == norm_scope)
            and (up_to_seq is None or ev.sequence_no <= up_to_seq)
            and (norm_as_of is None or ev.timestamp <= norm_as_of)
        ]

        ref_time = (
            norm_as_of
            if norm_as_of is not None
            else (
                max((ev.timestamp for ev in matching), default=None)
                or datetime(1970, 1, 1, tzinfo=UTC)
            )
        )
        if self.window_seconds is not None:
            windowed = [
                ev
                for ev in matching
                if (ref_time - ev.timestamp).total_seconds() <= self.window_seconds
            ]
        else:
            windowed = matching

        watermark = max((ev.sequence_no for ev in matching), default=0)
        facts = self._fold_events_to_semantic_facts(tenant_id, windowed, ref_time=ref_time)

        envelope = {
            "tenant_id": tenant_id,
            "scope": norm_scope,
            "watermark_seq": watermark,
            "reference_time": ref_time.isoformat(),
            "facts": [_serialize_semantic_fact(f) for f in facts],
        }
        profile_bytes = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        profile_digest = hashlib.sha256(profile_bytes).hexdigest()

        profile = DisposablePreferenceProfile(
            tenant_id=tenant_id,
            scope=norm_scope,
            watermark_seq=watermark,
            reference_time=ref_time,
            facts=facts,
            profile_bytes=profile_bytes,
            profile_digest=profile_digest,
        )
        if use_cache and up_to_seq is None and norm_as_of is None:
            self._cache[cache_key] = profile
        return profile

    def _fold_events_to_semantic_facts(
        self,
        tenant_id: str,
        events: list[PreferenceCorrectionEvent],
        *,
        ref_time: datetime,
    ) -> tuple[SemanticFact, ...]:
        grouped: dict[tuple[str, str, str], list[PreferenceCorrectionEvent]] = {}
        for ev in events:
            grouped.setdefault((ev.scope, ev.subject, ev.preference_key), []).append(ev)

        built_facts: list[SemanticFact] = []
        for (grp_scope, grp_subj, pref_key), grp_events in sorted(grouped.items()):
            ordered = sorted(grp_events, key=lambda e: e.sequence_no)
            active_epoch: list[PreferenceCorrectionEvent] = []
            distinct_value_transitions = 0
            last_val_json: str | None = None

            for ev in ordered:
                if ev.event_type == CorrectionEventType.RETRACT.value or ev.preferred_value is None:
                    active_epoch.clear()
                    if last_val_json is not None:
                        distinct_value_transitions += 1
                        last_val_json = None
                    continue
                val_json = _canonical_value_json(ev.preferred_value)
                if last_val_json != val_json:
                    distinct_value_transitions += 1
                    last_val_json = val_json
                active_epoch.append(ev)

            if not active_epoch:
                continue

            # Compute recency + frequency decayed support per candidate value in active epoch
            weights_by_val: dict[str, float] = {}
            events_by_val: dict[str, list[PreferenceCorrectionEvent]] = {}
            rep_val_by_json: dict[str, Any] = {}
            latest_seq_by_val: dict[str, int] = {}

            for ev in active_epoch:
                v_json = _canonical_value_json(ev.preferred_value)
                age_s = max(0.0, (ref_time - ev.timestamp).total_seconds())
                decay = 0.5 ** (age_s / self.half_life_seconds)
                type_mult = (
                    1.25 if ev.event_type == CorrectionEventType.EXPLICIT_REPAIR.value else 1.0
                )
                eff_w = ev.weight * type_mult * decay
                weights_by_val[v_json] = weights_by_val.get(v_json, 0.0) + eff_w
                events_by_val.setdefault(v_json, []).append(ev)
                rep_val_by_json[v_json] = ev.preferred_value
                latest_seq_by_val[v_json] = ev.sequence_no

            total_weight = sum(weights_by_val.values())
            winning_json = max(
                weights_by_val,
                key=lambda vj: (round(weights_by_val[vj], 9), latest_seq_by_val[vj]),
            )
            winning_weight = weights_by_val[winning_json]
            confidence = round(min(0.99, winning_weight / (total_weight + 0.35)), 6)
            if confidence < self.min_effective_confidence:
                continue

            winning_events = events_by_val[winning_json]
            winning_val = rep_val_by_json[winning_json]
            version = max(1, distinct_value_transitions)
            fact_key = f"{grp_subj}:preference:{grp_scope}:{pref_key}"
            fact_id = (
                "pref-"
                + hashlib.sha256(f"{tenant_id}|{fact_key}|v{version}".encode()).hexdigest()[:16]
            )
            supersedes_id = (
                "pref-"
                + hashlib.sha256(f"{tenant_id}|{fact_key}|v{version - 1}".encode()).hexdigest()[:16]
                if version > 1
                else None
            )
            grp_max_seq = ordered[-1].sequence_no
            fact = SemanticFact(
                id=fact_id,
                tenant_id=tenant_id,
                category=FactCategory.PREFERENCE,
                key=fact_key,
                subject=grp_subj,
                predicate=f"prefers_{pref_key}",
                value=winning_val,
                value_type=_infer_value_type(winning_val),
                context_tags=[
                    f"scope:{grp_scope}",
                    f"watermark:{grp_max_seq}",
                    "disposable_projection",
                ],
                confidence=confidence,
                evidence_count=len(winning_events),
                evidence_ids=[e.event_id for e in winning_events],
                valid_from=winning_events[0].timestamp,
                valid_to=None,
                is_current=True,
                created_at=winning_events[0].timestamp,
                updated_at=ordered[-1].timestamp,
                version=version,
                supersedes_id=supersedes_id,
            )
            built_facts.append(fact)

        built_facts.sort(key=lambda f: (f.key, f.id))
        return tuple(built_facts)
