"""DMN Prospective Trigger Queue, Proactive Outreach Dispatcher, and SSRF-safe Webhook Delivery."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import ipaddress
import json
import re
import socket
import time
import weakref
from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel

from cml_contracts.models import DMNOutreachItem

from ..core.enums import MemorySource, MemoryStatus, MemoryType
from ..core.schemas import MemoryRecordCreate, Provenance
from ..utils.logging_config import get_logger
from ..utils.similarity import cosine_similarity
from .resource_probe import resolve_dmn_settings

logger = get_logger(__name__)


def _invalidate_resonance(tenant_id: str) -> None:
    try:
        from ..subconscious import resonance_index as ri

        getter = getattr(ri, "get_default_resonance_registry", None) or getattr(
            ri, "get_tenant_resonance_registry", None
        )
        if getter is not None:
            getter().invalidate(tenant_id)
    except Exception:
        pass


async def _embed_text(embedding_client: Any | None, text: str) -> list[float] | None:
    if embedding_client is None or not text.strip():
        return None
    try:
        if hasattr(embedding_client, "embed_single"):
            res = await embedding_client.embed_single(text)
            return list(res.embedding) if hasattr(res, "embedding") else list(res)
        if hasattr(embedding_client, "embed"):
            res = await embedding_client.embed(text)
            return list(res.embedding) if hasattr(res, "embedding") else list(res)
        if hasattr(embedding_client, "embed_batch"):
            res_list = await embedding_client.embed_batch([text])
            if res_list:
                first = res_list[0]
                return list(first.embedding) if hasattr(first, "embedding") else list(first)
    except Exception as exc:
        logger.warning("dmn_embed_cue_failed", error=str(exc))
    return None


@dataclass
class _TriggerEntry:
    tenant_id: str
    memory_id: str
    namespace: str | None
    condition_cue: str
    insight_summary: str
    evidence_ids: list[str]
    max_fires: int
    fire_count: int
    expires_at: datetime


@dataclass
class _InMemoryDMNState:
    write_seq: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    explored_seq: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tokens_used_hour: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    hour_window_started_at: dict[str, datetime] = field(default_factory=dict)
    last_cycle_at: dict[str, datetime] = field(default_factory=dict)
    cycles_completed: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    preemptions_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    sampled_pairs: dict[str, dict[str, str]] = field(default_factory=lambda: defaultdict(dict))
    triggers: dict[str, _TriggerEntry] = field(default_factory=dict)
    outreach: dict[str, list[tuple[str, DMNOutreachItem]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    outreach_dedup: dict[str, dict[str, DMNOutreachItem]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    leases: dict[str, tuple[str, int, float]] = field(default_factory=dict)
    lease_epochs: dict[str, int] = field(default_factory=lambda: defaultdict(int))


_STORE_FALLBACK_STATES: weakref.WeakKeyDictionary[Any, _InMemoryDMNState] = (
    weakref.WeakKeyDictionary()
)


def _get_fallback_state(store: Any | None) -> _InMemoryDMNState:
    if store is None:
        return _InMemoryDMNState()
    try:
        state = _STORE_FALLBACK_STATES.get(store)
        if state is None:
            state = _InMemoryDMNState()
            _STORE_FALLBACK_STATES[store] = state
        return state
    except TypeError:
        state = getattr(store, "_dmn_fallback_state", None)
        if state is None:
            state = _InMemoryDMNState()
            try:
                store._dmn_fallback_state = state
            except Exception:
                pass
        return state


def _dict_to_outreach_item(row: dict[str, Any] | DMNOutreachItem) -> DMNOutreachItem:
    if isinstance(row, DMNOutreachItem):
        return row
    return DMNOutreachItem(
        id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        namespace=row.get("namespace"),
        trigger_memory_id=row.get("trigger_memory_id"),
        insight_type=str(row.get("insight_type") or "prospective_trigger"),
        title=str(row.get("title") or ""),
        message=str(row.get("message") or ""),
        urgency=row.get("urgency", "high"),
        confidence=float(row.get("confidence", 0.0)),
        status=row.get("status", "pending"),
        evidence_ids=[str(e) for e in (row.get("evidence_ids") or [])],
        snooze_until=row.get("snooze_until"),
        created_at=row.get("created_at") or datetime.now(UTC),
        acked_at=row.get("acked_at"),
    )


class DMNStoreAdapter:
    """Adapter delegating ``dmn_*`` persistence to SQL stores with in-memory fallback."""

    def __init__(self, store: Any | None = None) -> None:
        self.store = store
        self._mem = _get_fallback_state(store)

    async def _call_store(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(self.store, method_name)
        res = fn(*args, **kwargs)
        return await res if inspect.isawaitable(res) else res

    async def get_state(self, tenant_id: str) -> dict[str, Any]:
        if self.store is not None and hasattr(self.store, "dmn_get_or_init_state"):
            try:
                res = await self._call_store("dmn_get_or_init_state", tenant_id)
                if isinstance(res, dict):
                    return res
            except Exception as exc:
                logger.debug("dmn_get_or_init_state_fallback", error=str(exc))

        return {
            "tenant_id": tenant_id,
            "write_seq": self._mem.write_seq.get(tenant_id, 0),
            "last_explored_seq": self._mem.explored_seq.get(tenant_id, 0),
            "tokens_used_hour": self._mem.tokens_used_hour.get(tenant_id, 0),
            "hour_window_started_at": self._mem.hour_window_started_at.get(tenant_id),
            "last_cycle_at": self._mem.last_cycle_at.get(tenant_id),
            "cycles_completed": self._mem.cycles_completed.get(tenant_id, 0),
            "preemptions_count": self._mem.preemptions_count.get(tenant_id, 0),
        }

    async def update_state(
        self,
        tenant_id: str,
        *,
        last_explored_seq: int | None = None,
        last_cycle_at: datetime | None = None,
        tokens_delta: int = 0,
        cycles_delta: int = 0,
        preemptions_delta: int = 0,
    ) -> dict[str, Any]:
        if self.store is not None and hasattr(self.store, "dmn_update_state"):
            try:
                res = await self._call_store(
                    "dmn_update_state",
                    tenant_id,
                    last_explored_seq=last_explored_seq,
                    last_cycle_at=last_cycle_at,
                    tokens_delta=tokens_delta,
                    cycles_delta=cycles_delta,
                    preemptions_delta=preemptions_delta,
                )
                if isinstance(res, dict):
                    return res
            except Exception as exc:
                logger.debug("dmn_update_state_fallback", error=str(exc))

        now_utc = datetime.now(UTC)
        win_start = self._mem.hour_window_started_at.get(tenant_id)
        if win_start is None or (now_utc - win_start).total_seconds() >= 3600:
            self._mem.tokens_used_hour[tenant_id] = max(0, int(tokens_delta))
            self._mem.hour_window_started_at[tenant_id] = now_utc
        else:
            self._mem.tokens_used_hour[tenant_id] = max(
                0, self._mem.tokens_used_hour.get(tenant_id, 0) + int(tokens_delta)
            )
        if last_explored_seq is not None:
            self._mem.explored_seq[tenant_id] = max(
                self._mem.explored_seq.get(tenant_id, 0), int(last_explored_seq)
            )
        if last_cycle_at is not None:
            self._mem.last_cycle_at[tenant_id] = last_cycle_at
        self._mem.cycles_completed[tenant_id] = self._mem.cycles_completed.get(tenant_id, 0) + int(
            cycles_delta
        )
        self._mem.preemptions_count[tenant_id] = self._mem.preemptions_count.get(
            tenant_id, 0
        ) + int(preemptions_delta)
        return await self.get_state(tenant_id)

    async def get_write_seq(self, tenant_id: str) -> int:
        state = await self.get_state(tenant_id)
        return int(state.get("write_seq", 0) or 0)

    async def bump_write_seq(self, tenant_id: str) -> int:
        self._mem.write_seq[tenant_id] = self._mem.write_seq.get(tenant_id, 0) + 1
        if self.store is not None and hasattr(self.store, "dmn_bump_write_seq"):
            try:
                val = await self._call_store("dmn_bump_write_seq", tenant_id)
                if val is not None:
                    self._mem.write_seq[tenant_id] = int(val)
                    return int(val)
            except Exception as exc:
                logger.debug("dmn_bump_write_seq_fallback", error=str(exc))
        return self._mem.write_seq[tenant_id]

    async def get_explored_seq(self, tenant_id: str) -> int:
        state = await self.get_state(tenant_id)
        return int(state.get("last_explored_seq", 0) or 0)

    async def set_explored_seq(self, tenant_id: str, seq: int) -> None:
        await self.update_state(tenant_id, last_explored_seq=seq)

    async def get_sampled_pair_hashes(self, tenant_id: str) -> set[str]:
        if self.store is not None and hasattr(self.store, "dmn_get_sampled_pair_hashes"):
            try:
                res = await self._call_store("dmn_get_sampled_pair_hashes", tenant_id)
                return set(res or ())
            except Exception as exc:
                logger.debug("dmn_get_sampled_pair_hashes_fallback", error=str(exc))
        return set(self._mem.sampled_pairs.get(tenant_id, {}).keys())

    async def record_sampled_pairs(self, tenant_id: str, pairs: list[tuple[str, str]]) -> None:
        if not pairs:
            return
        bucket = self._mem.sampled_pairs[tenant_id]
        for phash, verdict in pairs:
            bucket[phash] = verdict
        if self.store is not None and hasattr(self.store, "dmn_record_sampled_pairs"):
            try:
                await self._call_store("dmn_record_sampled_pairs", tenant_id, pairs)
            except Exception as exc:
                logger.debug("dmn_record_sampled_pairs_fallback", error=str(exc))

    async def register_prospective_trigger(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        namespace: str | None,
        condition_cue: str,
        insight_summary: str,
        evidence_ids: list[str],
        max_fires: int,
        expires_at: datetime,
    ) -> None:
        self._mem.triggers[memory_id] = _TriggerEntry(
            tenant_id=tenant_id,
            memory_id=memory_id,
            namespace=namespace,
            condition_cue=condition_cue,
            insight_summary=insight_summary,
            evidence_ids=list(evidence_ids),
            max_fires=max_fires,
            fire_count=0,
            expires_at=expires_at,
        )
        if self.store is not None and hasattr(self.store, "dmn_register_prospective_trigger"):
            try:
                await self._call_store(
                    "dmn_register_prospective_trigger",
                    memory_id=memory_id,
                    tenant_id=tenant_id,
                    namespace=namespace,
                    condition_cue=condition_cue,
                    insight_summary=insight_summary,
                    evidence_ids=list(evidence_ids),
                    max_fires=max_fires,
                    expires_at=expires_at,
                )
            except Exception as exc:
                logger.debug("dmn_register_prospective_trigger_fallback", error=str(exc))

    async def count_armed_triggers(self, tenant_id: str) -> int:
        if self.store is not None and hasattr(self.store, "dmn_count_armed_triggers"):
            try:
                val = await self._call_store("dmn_count_armed_triggers", tenant_id)
                return int(val or 0)
            except Exception as exc:
                logger.debug("dmn_count_armed_triggers_fallback", error=str(exc))

        now = datetime.now(UTC)
        return sum(
            1
            for t in self._mem.triggers.values()
            if t.tenant_id == tenant_id and t.fire_count < t.max_fires and t.expires_at > now
        )

    async def try_consume_trigger(self, tenant_id: str, memory_id: str) -> bool:
        if self.store is not None and hasattr(self.store, "dmn_try_consume_trigger"):
            try:
                res = await self._call_store("dmn_try_consume_trigger", memory_id)
                return res is not None
            except Exception as exc:
                logger.debug("dmn_try_consume_trigger_fallback", error=str(exc))

        entry = self._mem.triggers.get(memory_id)
        if entry is None:
            return False
        now = datetime.now(UTC)
        if entry.expires_at <= now or entry.fire_count >= entry.max_fires:
            return False
        entry.fire_count += 1
        if (
            entry.fire_count >= entry.max_fires
            and self.store is not None
            and hasattr(self.store, "update")
        ):
            try:
                await self.store.update(
                    UUID(memory_id), {"status": MemoryStatus.ARCHIVED}, increment_version=False
                )
            except Exception:
                pass
        return True

    async def enqueue_outreach(
        self,
        item: DMNOutreachItem,
        *,
        dedup_key: str,
        max_per_day: int,
        cooldown_hours: float,
    ) -> DMNOutreachItem | None:
        if self.store is not None and hasattr(self.store, "dmn_enqueue_outreach"):
            try:
                res = await self._call_store(
                    "dmn_enqueue_outreach",
                    item_id=item.id,
                    tenant_id=item.tenant_id,
                    namespace=item.namespace,
                    dedup_key=dedup_key,
                    trigger_memory_id=item.trigger_memory_id,
                    insight_type=item.insight_type,
                    title=item.title,
                    message=item.message,
                    urgency=item.urgency,
                    confidence=item.confidence,
                    evidence_ids=list(item.evidence_ids),
                    cooldown_hours=cooldown_hours,
                    max_per_day=max_per_day,
                )
                if res is None:
                    return None
                return _dict_to_outreach_item(res)
            except Exception as exc:
                logger.debug("dmn_enqueue_outreach_fallback", error=str(exc))

        tid = item.tenant_id
        now = datetime.now(UTC)
        day_cutoff = now - timedelta(hours=24)
        daily_count = sum(1 for _dk, x in self._mem.outreach[tid] if x.created_at >= day_cutoff)
        if daily_count >= max_per_day:
            return None

        existing = self._mem.outreach_dedup[tid].get(dedup_key)
        if existing is not None:
            if existing.status in ("pending", "delivered", "snoozed"):
                return None
            if (
                existing.status in ("acked", "dismissed")
                and existing.acked_at is not None
                and (now - existing.acked_at).total_seconds() < cooldown_hours * 3600.0
            ):
                return None

        self._mem.outreach_dedup[tid][dedup_key] = item
        self._mem.outreach[tid].append((dedup_key, item))
        return item

    async def list_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        status: str | None = "pending",
        include_acked: bool = False,
        limit: int = 50,
    ) -> list[DMNOutreachItem]:
        eff_status = "all" if include_acked else status
        if self.store is not None and hasattr(self.store, "dmn_list_outreach"):
            try:
                rows = await self._call_store(
                    "dmn_list_outreach",
                    tenant_id,
                    namespace=namespace,
                    status=eff_status,
                    limit=limit,
                )
                return [_dict_to_outreach_item(r) for r in (rows or ())]
            except Exception as exc:
                logger.debug("dmn_list_outreach_fallback", error=str(exc))

        now = datetime.now(UTC)
        items: list[DMNOutreachItem] = []
        for _dk, item in self._mem.outreach.get(tenant_id, []):
            if item.status == "snoozed" and item.snooze_until and item.snooze_until <= now:
                item.status = "pending"
                item.snooze_until = None
            if namespace is not None and item.namespace != namespace:
                continue
            if eff_status is not None and eff_status != "all" and item.status != eff_status:
                continue
            items.append(item)
        items.sort(key=lambda x: x.created_at, reverse=True)
        return items[:limit]

    async def count_pending_outreach(self, tenant_id: str) -> int:
        if self.store is not None and hasattr(self.store, "dmn_count_pending_outreach"):
            try:
                val = await self._call_store("dmn_count_pending_outreach", tenant_id)
                return int(val or 0)
            except Exception as exc:
                logger.debug("dmn_count_pending_outreach_fallback", error=str(exc))

        now = datetime.now(UTC)
        return sum(
            1
            for _dk, x in self._mem.outreach.get(tenant_id, [])
            if x.status == "pending"
            or (x.status == "snoozed" and x.snooze_until is not None and x.snooze_until <= now)
        )

    async def ack_outreach(
        self,
        tenant_id: str,
        outreach_id: str,
        *,
        action: str = "ack",
        snooze_seconds: int | None = None,
        feedback_note: str | None = None,
    ) -> DMNOutreachItem | None:
        if self.store is not None and hasattr(self.store, "dmn_ack_outreach"):
            try:
                res = await self._call_store(
                    "dmn_ack_outreach",
                    tenant_id,
                    outreach_id,
                    action=action,
                    snooze_seconds=snooze_seconds,
                    feedback_note=feedback_note,
                )
                return _dict_to_outreach_item(res) if res is not None else None
            except Exception as exc:
                logger.debug("dmn_ack_outreach_fallback", error=str(exc))

        act = action.strip().lower()
        now = datetime.now(UTC)
        status_map: dict[str, Literal["acked", "dismissed", "snoozed", "delivered"]] = {
            "ack": "acked",
            "acked": "acked",
            "dismiss": "dismissed",
            "dismissed": "dismissed",
            "snooze": "snoozed",
            "snoozed": "snoozed",
            "delivered": "delivered",
        }
        new_status = status_map.get(act)
        if new_status is None:
            raise ValueError(f"Unsupported outreach action: {action}")

        for _dk, item in self._mem.outreach.get(tenant_id, []):
            if item.id == outreach_id:
                item.status = new_status
                if new_status in ("acked", "dismissed"):
                    item.acked_at = now
                    item.snooze_until = None
                elif new_status == "snoozed":
                    dur = max(0, int(snooze_seconds if snooze_seconds is not None else 3600))
                    item.snooze_until = now + timedelta(seconds=dur)
                return item
        return None

    async def mark_outreach_webhook_delivered(self, tenant_id: str, outreach_id: str) -> None:
        if self.store is not None and hasattr(self.store, "dmn_mark_outreach_webhook_delivered"):
            try:
                await self._call_store(
                    "dmn_mark_outreach_webhook_delivered", tenant_id, outreach_id
                )
            except Exception as exc:
                logger.debug("dmn_mark_outreach_webhook_delivered_fallback", error=str(exc))

    async def acquire_lease(self, lease_key: str, owner_id: str, ttl_seconds: float) -> int | None:
        if self.store is not None and hasattr(self.store, "dmn_try_acquire_lease"):
            try:
                epoch = await self._call_store(
                    "dmn_try_acquire_lease", lease_key, owner_id, ttl_seconds=ttl_seconds
                )
                return int(epoch) if epoch is not None else None
            except Exception as exc:
                logger.debug("dmn_try_acquire_lease_fallback", error=str(exc))

        now_mono = time.monotonic()
        existing = self._mem.leases.get(lease_key)
        if existing is not None:
            holder, _ep, exp = existing
            if holder != owner_id and exp > now_mono:
                return None
        next_epoch = self._mem.lease_epochs.get(lease_key, 0) + 1
        self._mem.lease_epochs[lease_key] = next_epoch
        self._mem.leases[lease_key] = (owner_id, next_epoch, now_mono + max(1.0, ttl_seconds))
        return next_epoch

    async def release_lease(self, lease_key: str, owner_id: str, lease_epoch: int) -> None:
        if self.store is not None and hasattr(self.store, "dmn_release_lease"):
            try:
                await self._call_store("dmn_release_lease", lease_key, owner_id, lease_epoch)
                return
            except Exception as exc:
                logger.debug("dmn_release_lease_fallback", error=str(exc))

        existing = self._mem.leases.get(lease_key)
        if existing is not None and existing[0] == owner_id and existing[1] == lease_epoch:
            self._mem.leases.pop(lease_key, None)


class DMNProspectiveStore:
    """Arms, deduplicates, and consumes BA10-style prospective DMN triggers."""

    def __init__(
        self,
        store: Any,
        embedding_client: Any | None = None,
        *,
        hippocampal_store: Any | None = None,
        settings: Any | None = None,
        adapter: DMNStoreAdapter | None = None,
    ) -> None:
        self.store = store
        self.episodic_store = hippocampal_store or store
        self.embedding_client = embedding_client
        self.settings, _enabled = resolve_dmn_settings(settings)
        self.adapter = adapter or DMNStoreAdapter(store)

    async def _is_semantic_duplicate(
        self,
        tenant_id: str,
        *,
        namespace: str | None,
        condition_cue: str,
        insight_summary: str,
        cue_embedding: list[float] | None,
    ) -> bool:
        scan_store = self.episodic_store if hasattr(self.episodic_store, "scan") else self.store
        if scan_store is None or not hasattr(scan_store, "scan"):
            return False
        dedup_threshold = float(getattr(self.settings, "prospective_dedup_cosine", 0.85))
        try:
            active = await scan_store.scan(
                tenant_id,
                filters={"status": MemoryStatus.ACTIVE.value},
                limit=250,
            )
        except Exception:
            return False

        ns_norm = namespace or ""
        cue_norm = condition_cue.strip().lower()
        insight_norm = insight_summary.strip().lower()

        for rec in active:
            meta = getattr(rec, "metadata", None)
            if not isinstance(meta, dict) or not meta.get("dmn_prospective"):
                continue
            if (getattr(rec, "namespace", None) or "") != ns_norm:
                continue
            existing_emb = getattr(rec, "embedding", None)
            if cue_embedding and existing_emb and len(cue_embedding) == len(existing_emb):
                if cosine_similarity(cue_embedding, existing_emb) >= dedup_threshold:
                    return True
            existing_cue = str(meta.get("condition_cue") or "").strip().lower()
            existing_ins = str(getattr(rec, "text", "") or "").strip().lower()
            if existing_cue == cue_norm and existing_ins == insight_norm:
                return True
        return False

    async def arm_trigger(
        self,
        tenant_id: str,
        *,
        condition_cue: str,
        insight_summary: str,
        verdict: str,
        confidence: float,
        source_episode_ids: list[str],
        shared_mechanism: str = "",
        urgency: str = "low",
        namespace: str | None = None,
    ) -> Any | None:
        """Embed ``condition_cue``, deduplicate, persist prospective record, and register trigger."""
        cue_embedding = await _embed_text(self.embedding_client, condition_cue)
        if await self._is_semantic_duplicate(
            tenant_id,
            namespace=namespace,
            condition_cue=condition_cue,
            insight_summary=insight_summary,
            cue_embedding=cue_embedding,
        ):
            logger.debug(
                "dmn_prospective_duplicate_skipped", tenant_id=tenant_id, cue=condition_cue
            )
            return None

        hash16 = hashlib.sha256(
            f"{tenant_id}:{namespace or ''}:{condition_cue}:{insight_summary}".encode()
        ).hexdigest()[:16]

        from ..core.schemas import EntityMention

        cue_entities = [
            EntityMention(text=tok, normalized=tok.lower(), entity_type="PROSPECTIVE_CUE")
            for tok in dict.fromkeys(re.findall(r"[A-Za-z0-9_-]{3,}", condition_cue))
        ][:16]

        record_create = MemoryRecordCreate(
            tenant_id=tenant_id,
            namespace=namespace,
            type=MemoryType.HYPOTHESIS,
            text=insight_summary,
            key=f"prospective_dmn:{hash16}",
            embedding=cue_embedding,
            entities=cue_entities,
            confidence=confidence,
            importance=max(0.75, confidence),
            decay_rate=0.0,
            provenance=Provenance(
                source=MemorySource.AGENT_INFERRED,
                evidence_refs=list(source_episode_ids),
            ),
            metadata={
                "is_prospective_index": True,
                "dmn_prospective": True,
                "dmn_origin": True,
                "dmn_verdict": verdict,
                "condition_cue": condition_cue,
                "insight_summary": insight_summary,
                "shared_mechanism": shared_mechanism,
                "evidence_ids": list(source_episode_ids),
                "urgency": urgency,
            },
        )
        created = await self.episodic_store.upsert(record_create)
        max_fires = int(getattr(self.settings, "prospective_default_max_fires", 3))
        ttl_days = int(getattr(self.settings, "prospective_ttl_days", 30))
        expires_at = datetime.now(UTC) + timedelta(days=ttl_days)
        await self.adapter.register_prospective_trigger(
            tenant_id,
            str(created.id),
            namespace=namespace,
            condition_cue=condition_cue,
            insight_summary=insight_summary,
            evidence_ids=list(source_episode_ids),
            max_fires=max_fires,
            expires_at=expires_at,
        )
        _invalidate_resonance(tenant_id)
        return created

    async def try_consume_on_delivery(self, tenant_id: str, memory_id: str | UUID) -> bool:
        """Atomically consume one fire budget for ``memory_id`` and invalidate resonance cache."""
        consumed = await self.adapter.try_consume_trigger(tenant_id, str(memory_id))
        if consumed:
            _invalidate_resonance(tenant_id)
        return consumed


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_disallowed_ip(ip_obj.ipv4_mapped)
    return False


def validate_webhook_url_ssrf(
    url: str,
    *,
    allow_http_dev: bool = False,
    allowed_hosts: Sequence[str] | None = None,
) -> str:
    """Validate webhook URL against SSRF vectors (schemes, credentials, allowlist, private IPs)."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Webhook URL cannot be empty")

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme != "https" and not (allow_http_dev and scheme == "http"):
        raise ValueError(f"Disallowed webhook URL scheme: {scheme!r}")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Webhook URL must not contain embedded credentials")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Webhook URL missing hostname")

    if allowed_hosts:
        normalized_allow = {h.strip().lower() for h in allowed_hosts if h and h.strip()}
        if host not in normalized_allow:
            raise ValueError(f"Webhook host {host!r} not in allowed_hosts")

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Failed to resolve webhook host {host!r}: {exc}") from exc

    if not addr_infos:
        raise ValueError(f"No IP addresses resolved for webhook host {host!r}")

    for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
        ip_str = str(sockaddr[0]).split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if _is_disallowed_ip(ip_obj):
            raise ValueError(f"Webhook host {host!r} resolved to disallowed IP {ip_str}")

    return raw


async def dispatch_webhook(
    url: str,
    payload: DMNOutreachItem | dict[str, Any],
    *,
    secret: str | None = None,
    allow_http_dev: bool = False,
    allowed_hosts: Sequence[str] | None = None,
    delivery_id: str | None = None,
) -> bool:
    """Send an SSRF-validated, HMAC-signed webhook POST without raising on failure."""
    try:
        validated_url = validate_webhook_url_ssrf(
            url,
            allow_http_dev=allow_http_dev,
            allowed_hosts=allowed_hosts,
        )
    except Exception as exc:
        logger.warning("dmn_webhook_ssrf_blocked", url=url, error=str(exc))
        return False

    deliv_id = delivery_id or str(uuid4())
    body_dict = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else dict(payload)

    body_bytes = json.dumps(body_dict, separators=(",", ":"), sort_keys=True, default=str).encode(
        "utf-8"
    )
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "X-CML-Delivery-ID": deliv_id,
    }
    if secret:
        ts = str(int(time.time()))
        signed_payload = f"{ts}.".encode() + body_bytes
        sig = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        headers["X-CML-Signature"] = f"t={ts},v1={sig}"

    try:
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as client:
            resp = await client.post(validated_url, content=body_bytes, headers=headers)
        if 200 <= resp.status_code < 300:
            return True
        logger.warning(
            "dmn_webhook_non_2xx",
            status_code=resp.status_code,
            delivery_id=deliv_id,
        )
        return False
    except Exception as exc:
        logger.warning("dmn_webhook_delivery_failed", delivery_id=deliv_id, error=str(exc))
        return False


class ProactiveOutreachDispatcher:
    """Enqueues deduplicated/rate-limited proactive insights, streams SSE, and dispatches webhooks."""

    def __init__(
        self,
        store: Any | None = None,
        *,
        settings: Any | None = None,
        adapter: DMNStoreAdapter | None = None,
    ) -> None:
        self.store = store
        self.settings, _enabled = resolve_dmn_settings(settings)
        self.adapter = adapter or DMNStoreAdapter(store)
        self._subscribers: dict[str, set[tuple[str | None, asyncio.Queue[DMNOutreachItem]]]] = (
            defaultdict(set)
        )

    def should_enqueue(self, *, urgency: str, confidence: float, verdict: str) -> bool:
        """Return True if an insight meets confidence/urgency thresholds for proactive outreach."""
        min_conf = float(getattr(self.settings, "outreach_min_confidence", 0.75))
        if confidence < min_conf:
            return False
        return urgency == "high" or verdict == "contradiction_candidate"

    @staticmethod
    def compute_dedup_key(
        tenant_id: str,
        *,
        namespace: str | None,
        verdict: str,
        source_ids: Sequence[str],
    ) -> str:
        """Compute deterministic outreach deduplication key."""
        sorted_ids = ",".join(sorted(str(s) for s in source_ids))
        raw = f"{tenant_id}:{namespace or ''}:{verdict}:{sorted_ids}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    async def enqueue(
        self,
        tenant_id: str,
        *,
        verdict: str,
        urgency: str,
        confidence: float,
        insight_summary: str,
        source_ids: Sequence[str],
        trigger_memory_id: str | None = None,
        condition_cue: str | None = None,
        shared_mechanism: str | None = None,
        namespace: str | None = None,
        force: bool = False,
    ) -> DMNOutreachItem | None:
        """Persist outreach item if eligible/not rate-limited, broadcast SSE, and fire webhook."""
        if not force and not self.should_enqueue(
            urgency=urgency, confidence=confidence, verdict=verdict
        ):
            return None

        dedup_key = self.compute_dedup_key(
            tenant_id, namespace=namespace, verdict=verdict, source_ids=source_ids
        )
        eff_urgency: Literal["low", "medium", "high"] = (
            urgency if urgency in ("low", "medium", "high") else "high"  # type: ignore[assignment]
        )
        title = (condition_cue or verdict.replace("_", " ").title())[:120]
        candidate = DMNOutreachItem(
            id=str(uuid4()),
            tenant_id=tenant_id,
            namespace=namespace,
            trigger_memory_id=trigger_memory_id,
            insight_type=verdict,
            title=title,
            message=insight_summary,
            urgency=eff_urgency,
            confidence=confidence,
            status="pending",
            evidence_ids=[str(s) for s in source_ids],
            created_at=datetime.now(UTC),
        )
        max_per_day = int(getattr(self.settings, "max_outreach_per_day", 5))
        cooldown_hours = float(getattr(self.settings, "outreach_cooldown_hours", 48.0))
        stored = await self.adapter.enqueue_outreach(
            candidate,
            dedup_key=dedup_key,
            max_per_day=max_per_day,
            cooldown_hours=cooldown_hours,
        )
        if stored is None:
            return None

        for sub_ns, queue in list(self._subscribers.get(tenant_id, ())):
            if sub_ns is None or sub_ns == stored.namespace:
                queue.put_nowait(stored)

        webhook_url = getattr(self.settings, "outreach_webhook_url", None)
        if webhook_url:
            allow_http = bool(
                getattr(
                    self.settings,
                    "outreach_webhook_allow_http_dev",
                    getattr(self.settings, "webhook_allow_http_dev", False),
                )
            )
            allowed_hosts = getattr(
                self.settings,
                "outreach_webhook_allowed_hosts",
                getattr(self.settings, "webhook_allowed_hosts", None),
            )
            delivered = await dispatch_webhook(
                webhook_url,
                stored,
                secret=getattr(self.settings, "outreach_webhook_secret", None),
                allow_http_dev=allow_http,
                allowed_hosts=allowed_hosts,
                delivery_id=stored.id,
            )
            if delivered:
                await self.adapter.mark_outreach_webhook_delivered(tenant_id, stored.id)

        return stored

    async def subscribe(
        self, tenant_id: str, namespace: str | None = None
    ) -> AsyncIterator[DMNOutreachItem]:
        """Yield live DMNOutreachItem notifications for SSE subscribers."""
        queue: asyncio.Queue[DMNOutreachItem] = asyncio.Queue()
        entry = (namespace, queue)
        self._subscribers[tenant_id].add(entry)
        try:
            while True:
                item = await queue.get()
                yield item
        finally:
            self._subscribers[tenant_id].discard(entry)
            if not self._subscribers[tenant_id]:
                self._subscribers.pop(tenant_id, None)

    async def list_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        status: str | None = "pending",
        include_acked: bool = False,
        limit: int = 50,
    ) -> list[DMNOutreachItem]:
        """List queued proactive outreach items for ``tenant_id``."""
        return await self.adapter.list_outreach(
            tenant_id,
            namespace=namespace,
            status=status,
            include_acked=include_acked,
            limit=limit,
        )

    async def ack_outreach(
        self,
        tenant_id: str,
        outreach_id: str,
        *,
        action: str = "ack",
        snooze_seconds: int | None = None,
        feedback_note: str | None = None,
    ) -> DMNOutreachItem | None:
        """Acknowledge, dismiss, or snooze an outreach item."""
        return await self.adapter.ack_outreach(
            tenant_id,
            outreach_id,
            action=action,
            snooze_seconds=snooze_seconds,
            feedback_note=feedback_note,
        )


__all__ = [
    "DMNOutreachItem",
    "DMNProspectiveStore",
    "DMNStoreAdapter",
    "ProactiveOutreachDispatcher",
    "dispatch_webhook",
    "validate_webhook_url_ssrf",
]
