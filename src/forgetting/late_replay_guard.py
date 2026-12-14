"""Tombstone-guarded late replay protection for active forgetting and write gating.

Ensures dedup/idempotency windows never outlive forgotten records or allow late
queue replays to silently resurrect deleted/archived memories:
1. Retention alignment: aligns dedup key TTL with `max(default_ttl, retry_horizon + margin)`.
2. Pre-dedup tombstone watermark check: probes `(tenant_id, content_hash / logical_id,
   tombstoned_at)` BEFORE dedup window fast-paths.
3. Explicit restore ordering: blocks all post-tombstone replays as
   `late_replay_after_tombstone` unless `write_intent == "restore"` AND
   `write_timestamp > tombstoned_at`.
4. Observable audit trail & compaction safety: logs `LateReplayBlockEvent` entries
   and only compacts tombstones after a proven quiet window with zero replay hits.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from .regrowth_ledger import compute_content_digest


def _ensure_utc(ts: datetime | str | None, *, fallback: datetime) -> datetime:
    """Normalize optional datetime or ISO-8601 timestamp into timezone-aware UTC."""
    if ts is None:
        return fallback
    if isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            return fallback
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        parsed = datetime.fromisoformat(raw)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)


@dataclass
class TombstoneWatermark:
    """Authoritative tombstone watermark preventing late replay resurrection."""

    tenant_id: str
    content_hash: str
    logical_id: str | None
    tombstoned_at: datetime
    forget_pathway: str = "active_forgetting"
    superseded_by: str | None = None
    original_write_at: datetime | None = None
    last_late_replay_hit_at: datetime | None = None
    late_replay_hit_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "content_hash": self.content_hash,
            "logical_id": self.logical_id,
            "tombstoned_at": self.tombstoned_at.isoformat(),
            "forget_pathway": self.forget_pathway,
            "superseded_by": self.superseded_by,
            "original_write_at": (
                self.original_write_at.isoformat() if self.original_write_at else None
            ),
            "last_late_replay_hit_at": (
                self.last_late_replay_hit_at.isoformat() if self.last_late_replay_hit_at else None
            ),
            "late_replay_hit_count": self.late_replay_hit_count,
        }


@dataclass(frozen=True)
class DedupWindowRecord:
    """Retention-aligned idempotency/dedup key entry."""

    tenant_id: str
    idempotency_key: str
    content_hash: str
    logical_id: str | None
    created_at: datetime
    expires_at: datetime
    declared_retry_horizon_seconds: float


@dataclass(frozen=True)
class LateReplayBlockEvent:
    """Audit event emitted whenever a late replay collides with a forget tombstone."""

    event_id: str
    event_type: str
    tenant_id: str
    content_hash: str
    logical_id: str | None
    idempotency_key: str | None
    original_write_at: datetime | None
    tombstoned_at: datetime
    replay_arrived_at: datetime
    write_timestamp: datetime
    elapsed_since_tombstone_seconds: float
    write_intent: str
    forget_pathway: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "tenant_id": self.tenant_id,
            "content_hash": self.content_hash,
            "logical_id": self.logical_id,
            "idempotency_key": self.idempotency_key,
            "original_write_at": (
                self.original_write_at.isoformat() if self.original_write_at else None
            ),
            "tombstoned_at": self.tombstoned_at.isoformat(),
            "replay_arrived_at": self.replay_arrived_at.isoformat(),
            "write_timestamp": self.write_timestamp.isoformat(),
            "elapsed_since_tombstone_seconds": round(self.elapsed_since_tombstone_seconds, 6),
            "write_intent": self.write_intent,
            "forget_pathway": self.forget_pathway,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LateReplayGuardVerdict:
    """Outcome of checking a candidate write against tombstones and dedup windows."""

    allowed: bool
    status: str
    content_hash: str
    logical_id: str | None = None
    tombstoned_at: datetime | None = None
    dedup_expires_at: datetime | None = None
    superseded_by: str | None = None
    reason: str = ""
    audit_event: LateReplayBlockEvent | None = field(default=None)


class TombstoneLateReplayGuard:
    """Guards write paths against post-forgetting resurrection after dedup TTL expiry."""

    def __init__(
        self,
        *,
        default_dedup_ttl_seconds: float = 300.0,
        safety_margin_seconds: float = 60.0,
        max_entries: int = 8192,
    ) -> None:
        self.default_dedup_ttl_seconds = max(1.0, float(default_dedup_ttl_seconds))
        self.safety_margin_seconds = max(0.0, float(safety_margin_seconds))
        self._max_entries = max(32, int(max_entries))
        self._tombstones_by_hash: OrderedDict[tuple[str, str], TombstoneWatermark] = OrderedDict()
        self._tombstones_by_id: OrderedDict[tuple[str, str], TombstoneWatermark] = OrderedDict()
        self._dedup_windows: OrderedDict[tuple[str, str], DedupWindowRecord] = OrderedDict()
        self._blocked_events: deque[LateReplayBlockEvent] = deque(maxlen=self._max_entries)

    @property
    def blocked_events(self) -> list[LateReplayBlockEvent]:
        return list(self._blocked_events)

    def compute_aligned_ttl_seconds(self, retry_horizon_seconds: float | None = None) -> float:
        """Align dedup retention to `max(default_ttl, declared_retry_horizon + margin)`."""
        if retry_horizon_seconds is None:
            return self.default_dedup_ttl_seconds
        aligned = max(0.0, float(retry_horizon_seconds)) + self.safety_margin_seconds
        return max(self.default_dedup_ttl_seconds, aligned)

    def _put_bounded(
        self,
        mapping: OrderedDict[tuple[str, str], Any],
        key: tuple[str, str],
        value: Any,
    ) -> None:
        if key in mapping:
            mapping.move_to_end(key)
        mapping[key] = value
        while len(mapping) > self._max_entries:
            mapping.popitem(last=False)

    def record_tombstone(
        self,
        tenant_id: str,
        text: str = "",
        *,
        content_hash: str | None = None,
        logical_id: str | None = None,
        namespace: str = "",
        tombstoned_at: datetime | str | None = None,
        forget_pathway: str = "active_forgetting",
        superseded_by: str | None = None,
        original_write_at: datetime | str | None = None,
    ) -> TombstoneWatermark:
        """Record a forget tombstone watermark for content_hash and/or logical_id."""
        now_utc = datetime.now(UTC)
        ts = _ensure_utc(tombstoned_at, fallback=now_utc)
        orig_ts = (
            _ensure_utc(original_write_at, fallback=ts) if original_write_at is not None else None
        )
        resolved_hash = (
            content_hash.strip()
            if content_hash and content_hash.strip()
            else compute_content_digest(text, namespace=namespace)
        )
        norm_tenant = (tenant_id or "").strip()
        norm_id = (
            str(logical_id).strip() if logical_id is not None and str(logical_id).strip() else None
        )

        existing = self._tombstones_by_hash.get((norm_tenant, resolved_hash))
        if existing is None and norm_id is not None:
            existing = self._tombstones_by_id.get((norm_tenant, norm_id))

        effective_ts = max(ts, existing.tombstoned_at) if existing is not None else ts
        watermark = TombstoneWatermark(
            tenant_id=norm_tenant,
            content_hash=resolved_hash,
            logical_id=norm_id or (existing.logical_id if existing is not None else None),
            tombstoned_at=effective_ts,
            forget_pathway=forget_pathway or "active_forgetting",
            superseded_by=superseded_by,
            original_write_at=orig_ts or (existing.original_write_at if existing else None),
            last_late_replay_hit_at=(existing.last_late_replay_hit_at if existing else None),
            late_replay_hit_count=(existing.late_replay_hit_count if existing else 0),
        )
        self._put_bounded(self._tombstones_by_hash, (norm_tenant, resolved_hash), watermark)
        if watermark.logical_id is not None:
            self._put_bounded(
                self._tombstones_by_id, (norm_tenant, watermark.logical_id), watermark
            )
        return watermark

    def _lookup_tombstone(
        self,
        tenant_id: str,
        content_hash: str,
        logical_id: str | None,
    ) -> TombstoneWatermark | None:
        candidates: list[TombstoneWatermark] = []
        if logical_id is not None:
            by_id = self._tombstones_by_id.get((tenant_id, logical_id))
            if by_id is not None:
                candidates.append(by_id)
        by_hash = self._tombstones_by_hash.get((tenant_id, content_hash))
        if by_hash is not None:
            candidates.append(by_hash)
        if not candidates:
            return None
        return max(candidates, key=lambda wm: wm.tombstoned_at)

    def _clear_tombstone(
        self,
        tenant_id: str,
        watermark: TombstoneWatermark,
        content_hash: str,
        logical_id: str | None,
    ) -> None:
        self._tombstones_by_hash.pop((tenant_id, watermark.content_hash), None)
        self._tombstones_by_hash.pop((tenant_id, content_hash), None)
        if watermark.logical_id is not None:
            self._tombstones_by_id.pop((tenant_id, watermark.logical_id), None)
        if logical_id is not None:
            self._tombstones_by_id.pop((tenant_id, logical_id), None)

    def check_write(
        self,
        tenant_id: str,
        text: str = "",
        *,
        content_hash: str | None = None,
        logical_id: str | None = None,
        idempotency_key: str | None = None,
        namespace: str = "",
        write_intent: str = "",
        write_timestamp: datetime | str | None = None,
        retry_horizon_seconds: float | None = None,
        now: datetime | str | None = None,
    ) -> LateReplayGuardVerdict:
        """Evaluate incoming write: tombstone watermark check FIRST, dedup fast-path SECOND."""
        eval_now = _ensure_utc(now, fallback=datetime.now(UTC))
        effective_write_ts = _ensure_utc(write_timestamp, fallback=eval_now)
        norm_tenant = (tenant_id or "").strip()
        norm_intent = (write_intent or "").strip().lower()
        norm_id = (
            str(logical_id).strip() if logical_id is not None and str(logical_id).strip() else None
        )
        norm_idem = (
            str(idempotency_key).strip()
            if idempotency_key is not None and str(idempotency_key).strip()
            else None
        )
        resolved_hash = (
            content_hash.strip()
            if content_hash and content_hash.strip()
            else compute_content_digest(text, namespace=namespace)
        )

        # 1. Check tombstone watermark BEFORE any dedup window fast-path.
        watermark = self._lookup_tombstone(norm_tenant, resolved_hash, norm_id)
        if watermark is not None:
            if norm_intent == "restore" and effective_write_ts > watermark.tombstoned_at:
                self._clear_tombstone(norm_tenant, watermark, resolved_hash, norm_id)
                dedup_exp = self._register_dedup_window(
                    tenant_id=norm_tenant,
                    idempotency_key=norm_idem,
                    content_hash=resolved_hash,
                    logical_id=norm_id,
                    eval_now=eval_now,
                    retry_horizon_seconds=retry_horizon_seconds,
                )
                return LateReplayGuardVerdict(
                    allowed=True,
                    status="restored_after_tombstone",
                    content_hash=resolved_hash,
                    logical_id=norm_id,
                    tombstoned_at=watermark.tombstoned_at,
                    dedup_expires_at=dedup_exp,
                    reason=(
                        "Explicit write_intent='restore' with timestamp > tombstoned_at "
                        "authorized tombstone clearance"
                    ),
                )

            watermark.late_replay_hit_count += 1
            watermark.last_late_replay_hit_at = eval_now
            elapsed_s = (eval_now - watermark.tombstoned_at).total_seconds()
            if norm_intent == "restore":
                reason = (
                    f"Rejected stale restore replay after tombstone "
                    f"(write_timestamp={effective_write_ts.isoformat()} <= "
                    f"tombstoned_at={watermark.tombstoned_at.isoformat()})"
                )
            else:
                reason = (
                    f"Rejected late replay of tombstoned memory "
                    f"(tombstoned_at={watermark.tombstoned_at.isoformat()}, "
                    f"pathway={watermark.forget_pathway})"
                )
            event = LateReplayBlockEvent(
                event_id=f"lrb-{uuid4().hex[:12]}",
                event_type="late_replay_blocked",
                tenant_id=norm_tenant,
                content_hash=resolved_hash,
                logical_id=norm_id or watermark.logical_id,
                idempotency_key=norm_idem,
                original_write_at=watermark.original_write_at,
                tombstoned_at=watermark.tombstoned_at,
                replay_arrived_at=eval_now,
                write_timestamp=effective_write_ts,
                elapsed_since_tombstone_seconds=elapsed_s,
                write_intent=norm_intent,
                forget_pathway=watermark.forget_pathway,
                reason=reason,
            )
            self._blocked_events.append(event)
            return LateReplayGuardVerdict(
                allowed=False,
                status="late_replay_after_tombstone",
                content_hash=resolved_hash,
                logical_id=norm_id or watermark.logical_id,
                tombstoned_at=watermark.tombstoned_at,
                superseded_by=watermark.superseded_by,
                reason=reason,
                audit_event=event,
            )

        # 2. Retention-aligned dedup window fast-path for non-tombstoned writes.
        if norm_idem is not None:
            existing_dedup = self._dedup_windows.get((norm_tenant, norm_idem))
            if existing_dedup is not None and existing_dedup.expires_at > eval_now:
                return LateReplayGuardVerdict(
                    allowed=False,
                    status="dedup_hit",
                    content_hash=resolved_hash,
                    logical_id=norm_id,
                    dedup_expires_at=existing_dedup.expires_at,
                    reason=(
                        f"Duplicate idempotency_key={norm_idem!r} within aligned dedup window "
                        f"(expires_at={existing_dedup.expires_at.isoformat()})"
                    ),
                )

        dedup_exp = self._register_dedup_window(
            tenant_id=norm_tenant,
            idempotency_key=norm_idem,
            content_hash=resolved_hash,
            logical_id=norm_id,
            eval_now=eval_now,
            retry_horizon_seconds=retry_horizon_seconds,
        )
        return LateReplayGuardVerdict(
            allowed=True,
            status="allow",
            content_hash=resolved_hash,
            logical_id=norm_id,
            dedup_expires_at=dedup_exp,
            reason="Write permitted by tombstone late-replay guard",
        )

    def _register_dedup_window(
        self,
        *,
        tenant_id: str,
        idempotency_key: str | None,
        content_hash: str,
        logical_id: str | None,
        eval_now: datetime,
        retry_horizon_seconds: float | None,
    ) -> datetime | None:
        if idempotency_key is None:
            return None
        ttl_s = self.compute_aligned_ttl_seconds(retry_horizon_seconds)
        expires_at = eval_now + timedelta(seconds=ttl_s)
        rec = DedupWindowRecord(
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            content_hash=content_hash,
            logical_id=logical_id,
            created_at=eval_now,
            expires_at=expires_at,
            declared_retry_horizon_seconds=float(retry_horizon_seconds or 0.0),
        )
        self._put_bounded(self._dedup_windows, (tenant_id, idempotency_key), rec)
        return expires_at

    def compact_tombstones(
        self,
        *,
        now: datetime | str | None = None,
        proven_quiet_window_seconds: float = 86400.0,
    ) -> int:
        """Drop tombstones only after a proven quiet window with zero late-replay hits."""
        eval_now = _ensure_utc(now, fallback=datetime.now(UTC))
        quiet_window = max(0.0, float(proven_quiet_window_seconds))

        to_drop: list[TombstoneWatermark] = []
        seen_ids: set[int] = set()
        for wm in list(self._tombstones_by_hash.values()) + list(self._tombstones_by_id.values()):
            if id(wm) in seen_ids:
                continue
            seen_ids.add(id(wm))
            anchor = wm.tombstoned_at
            if wm.last_late_replay_hit_at is not None and wm.last_late_replay_hit_at > anchor:
                anchor = wm.last_late_replay_hit_at
            if (eval_now - anchor).total_seconds() >= quiet_window:
                to_drop.append(wm)

        for wm in to_drop:
            self._clear_tombstone(wm.tenant_id, wm, wm.content_hash, wm.logical_id)
        return len(to_drop)
