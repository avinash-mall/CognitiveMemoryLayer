"""PostgreSQL memory store with pgvector."""

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import and_, case, delete, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError, ProgrammingError
from sqlalchemy.orm import defer

from ..consolidation.epistemic_fidelity import normalize_write_provenance_metadata
from ..core.enums import MemorySource, MemoryStatus, MemoryType
from ..core.schemas import EntityMention, MemoryRecord, MemoryRecordCreate, Provenance, Relation
from ..utils.logging_config import get_logger
from .base import MemoryStoreBase
from .models import (
    DMNDrivesModel,
    DMNOutreachQueueModel,
    DMNProspectiveTriggerModel,
    DMNSampledPairModel,
    DMNStateModel,
    DMNWorkerLeaseModel,
    MemoryRecordModel,
)
from .utils import naive_utc as _naive_utc

_logger = get_logger(__name__)

_DATETIME_KEYS = frozenset(
    {"last_accessed_at", "timestamp", "written_at", "valid_from", "valid_to"}
)


def _time_column(filters: dict[str, Any] | None):
    """The column ``since``/``until`` compare against.

    Defaults to ``timestamp`` — turn time — which is what every caller meant before
    ``event_date`` was queryable, and what temporal contiguity still means: it anchors a
    window on a seed's own ``record.timestamp`` to pull neighbouring turns, so resolving
    that window against event time would drop exactly the neighbours whose turn recalls
    a distant event.

    ``time_basis="event"`` — set by the planner, whose filters come from a *question*
    about when something happened — coalesces to event time where it is known. Coalesce
    rather than a plain compare because only 4.3% of stored records carry an
    ``event_date``; filtering on the bare column would hide the other 95.7%.
    """
    if filters and filters.get("time_basis") == "event":
        return func.coalesce(MemoryRecordModel.event_date, MemoryRecordModel.timestamp)
    return MemoryRecordModel.timestamp


def _parse_event_date(metadata: dict[str, Any] | None) -> datetime | None:
    """Read ``metadata['event_date']`` into a column value.

    The extractor writes ISO strings, date-only or full. Anything unparseable is
    dropped rather than raised on: a bad event_date must not fail a write, because the
    turn text is the thing worth keeping and the metadata copy survives regardless.
    """
    if not metadata:
        return None
    raw = metadata.get("event_date")
    if isinstance(raw, datetime):
        return _naive_utc(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return _naive_utc(datetime.fromisoformat(raw.strip()))
    except ValueError:
        return None


def _unconsolidated_clause():
    """Records neither ConsolidationMigrator nor WindowedMicroSleepConsolidator has absorbed."""
    marker = MemoryRecordModel.meta.op("->>")("consolidated")
    win_marker = MemoryRecordModel.meta.op("->>")("window_consolidated")
    return and_(
        or_(marker.is_(None), marker != "true"),
        or_(win_marker.is_(None), win_marker != "true"),
    )


def _lightweight_options() -> tuple[Any, ...]:
    """Defer heavy JSONB/vector columns when caller only needs metadata/text/timestamps."""
    return (
        defer(cast("Any", MemoryRecordModel.embedding)),
        defer(cast("Any", MemoryRecordModel.entities)),
        defer(cast("Any", MemoryRecordModel.relations)),
        defer(cast("Any", MemoryRecordModel.provenance)),
    )


class PostgresMemoryStore(MemoryStoreBase):
    """PostgreSQL-based memory store with pgvector."""

    def __init__(self, session_factory: Any) -> None:
        self.session_factory = session_factory
        self._retired_hashes: OrderedDict[tuple[str, str], tuple[str, str]] = OrderedDict()

    def _record_retired_hash(
        self, tenant_id: str, content_hash: str | None, retired_id: str, status: str
    ) -> None:
        if not tenant_id or not content_hash:
            return
        k = (tenant_id, content_hash)
        self._retired_hashes.pop(k, None)
        self._retired_hashes[k] = (retired_id, status)
        if len(self._retired_hashes) > 4096:
            self._retired_hashes.popitem(last=False)

    async def _supersede_caveats(
        self,
        session: Any,
        *,
        tenant_id: str,
        target_id: UUID,
        meta_dict: dict[str, Any],
        now_iso: str,
    ) -> None:
        sup_key = str(meta_dict.get("supersession_key") or "").strip()
        caveat_state = str(meta_dict.get("caveat_state") or "").strip().lower()
        if not sup_key or caveat_state not in {"resolved", "succeeded", "confirmed", "cleared"}:
            return
        res = await session.execute(
            select(MemoryRecordModel).where(
                and_(
                    MemoryRecordModel.tenant_id == tenant_id,
                    MemoryRecordModel.status == MemoryStatus.ACTIVE.value,
                    MemoryRecordModel.id != target_id,
                )
            )
        )
        for old_model in res.scalars().all():
            old_meta = dict(old_model.meta or {})
            if old_meta.get("supersession_key") != sup_key:
                continue
            old_state = str(old_meta.get("caveat_state") or "").strip().lower()
            if old_state in {"failed", "open", "caveat", "pending", "unresolved", ""}:
                old_meta["caveat_superseded_by"] = str(target_id)
                old_meta["caveat_superseded_at"] = now_iso
                old_meta["tombstone_hidden"] = True
                old_model.status = MemoryStatus.ARCHIVED.value
                old_model.meta = old_meta

    async def _link_superseded_parent(
        self,
        session: Any,
        *,
        tenant_id: str,
        parent_id: Any,
        target_id: UUID,
        meta_dict: dict[str, Any],
        now_iso: str,
    ) -> None:
        if not parent_id or str(parent_id) == str(target_id):
            return
        ep_state_low = str(meta_dict.get("epistemic_state") or "").strip().lower()
        if ep_state_low in {"pending", "unverified", "quarantined"}:
            return
        res = await session.execute(
            select(MemoryRecordModel).where(
                and_(
                    MemoryRecordModel.tenant_id == tenant_id,
                    MemoryRecordModel.id == parent_id,
                )
            )
        )
        parent = res.scalar_one_or_none()
        if parent is not None:
            p_meta = dict(parent.meta or {})
            p_meta["superseded_by_id"] = str(target_id)
            p_meta["superseded_at"] = now_iso
            parent.meta = p_meta

    async def upsert(self, record: MemoryRecordCreate) -> MemoryRecord:
        meta_dict = normalize_write_provenance_metadata(dict(record.metadata or {}))
        write_intent = (
            str(meta_dict.get("write_intent") or meta_dict.get("intent") or "").strip().lower()
        )
        ns = str(record.namespace or "").strip()
        actor = str(record.agent_id or meta_dict.get("actor") or "").strip()
        logical_id = str(meta_dict.get("logical_id") or "").strip()
        attempt_id = str(meta_dict.get("attempt_id") or "").strip()
        base_hash = self._hash_content(record.text, record.tenant_id)
        content_hash = (
            base_hash
            if (not write_intent and not ns and not logical_id and not attempt_id)
            else self._hash_content(
                record.text,
                record.tenant_id,
                namespace=ns,
                write_intent=write_intent,
                actor=actor,
                logical_id=logical_id,
                attempt_id=attempt_id,
            )
        )
        async with self.session_factory() as session:
            # Single SELECT prioritizing active rows, while still detecting retired matches
            # for swap-time resurrection quarantine (#82).
            status_prio = case((MemoryRecordModel.status == MemoryStatus.ACTIVE.value, 0), else_=1)
            existing_record = None
            if record.key:
                existing_result = await session.execute(
                    select(MemoryRecordModel)
                    .where(
                        and_(
                            MemoryRecordModel.tenant_id == record.tenant_id,
                            or_(
                                MemoryRecordModel.key == record.key,
                                MemoryRecordModel.content_hash == content_hash,
                            ),
                        )
                    )
                    .order_by(status_prio, MemoryRecordModel.written_at.desc())
                    .limit(1)
                )
                existing_record = existing_result.scalar_one_or_none()
            else:
                existing_hash = await session.execute(
                    select(MemoryRecordModel)
                    .where(
                        and_(
                            MemoryRecordModel.tenant_id == record.tenant_id,
                            MemoryRecordModel.content_hash == content_hash,
                        )
                    )
                    .order_by(status_prio, MemoryRecordModel.written_at.desc())
                    .limit(1)
                )
                existing_record = existing_hash.scalar_one_or_none()

            version_conflict = False
            conflict_existing_id = ""
            conflict_cur_ver = 1
            conflict_exp_ver: int | None = None
            if (
                existing_record
                and existing_record.status == MemoryStatus.ACTIVE.value
                and meta_dict.get("expected_version") is not None
            ):
                try:
                    conflict_exp_ver = int(meta_dict["expected_version"])
                except (TypeError, ValueError):
                    conflict_exp_ver = None
                conflict_cur_ver = int(existing_record.version or 1)
                if conflict_exp_ver is not None and conflict_exp_ver != conflict_cur_ver:
                    version_conflict = True
                    conflict_existing_id = str(existing_record.id)

            if (
                existing_record
                and existing_record.status == MemoryStatus.ACTIVE.value
                and not version_conflict
            ):
                # Update existing active record
                existing_record.access_count += 1
                existing_record.last_accessed_at = _naive_utc(datetime.now(UTC))
                existing_record.confidence = max(existing_record.confidence, record.confidence)

                # If we found it by key and content changed or CAS version was validated, update & bump version
                if (
                    record.key
                    and existing_record.key == record.key
                    and (
                        existing_record.content_hash != content_hash
                        or meta_dict.get("expected_version") is not None
                    )
                ):
                    existing_record.text = record.text
                    existing_record.content_hash = content_hash
                    existing_record.embedding = record.embedding
                    existing_record.meta = meta_dict
                    existing_record.version = int(existing_record.version or 1) + 1

                if "supersession_key" in meta_dict:
                    await self._supersede_caveats(
                        session,
                        tenant_id=record.tenant_id,
                        target_id=cast("UUID", existing_record.id),
                        meta_dict=meta_dict,
                        now_iso=datetime.now(UTC).isoformat(),
                    )
                await session.commit()
                return cast("MemoryRecord", self._to_schema(existing_record))

            retired_match: tuple[str, str] | None = None
            if not version_conflict:
                if existing_record and existing_record.status != MemoryStatus.ACTIVE.value:
                    retired_match = (str(existing_record.id), str(existing_record.status))
                elif existing_record is None:
                    retired_match = self._retired_hashes.get(
                        (record.tenant_id, content_hash)
                    ) or self._retired_hashes.get((record.tenant_id, base_hash))
                if (
                    retired_match is not None
                    and not write_intent
                    and not meta_dict.get("allow_resurrect")
                ):
                    meta_dict["epistemic_state"] = "quarantined"
                    meta_dict["resurrection_detected"] = True
                    meta_dict["swap_clause"] = {
                        "intent_tag": "none",
                        "transition": "resurrection_quarantined",
                        "prior_retired_id": retired_match[0],
                        "prior_retired_status": retired_match[1],
                        "actor": actor,
                        "timestamp": datetime.now(UTC).isoformat(),
                    }

            new_id = uuid4()
            eff_supersedes_id = record.supersedes_id
            insert_key = record.key
            insert_hash = content_hash
            if version_conflict:
                insert_key = (
                    f"{record.key}:version_conflict:{uuid4().hex[:8]}" if record.key else None
                )
                insert_hash = self._hash_content(
                    f"{record.text}|vc|{uuid4().hex}", record.tenant_id
                )
                meta_dict["version_conflict"] = True
                meta_dict["epistemic_state"] = "quarantined"
                meta_dict["actual_version"] = conflict_cur_ver
                meta_dict["expected_version"] = conflict_exp_ver
                meta_dict["conflict_target_key"] = record.key or ""
                try:
                    from ..retrieval.reality_monitor import record_contradiction

                    record_contradiction(
                        record.tenant_id,
                        record.key or record.text[:80],
                        "stale_version_write_rejected",
                        f"expected_version={conflict_exp_ver} != actual_version={conflict_cur_ver}",
                        memory_ids=[conflict_existing_id],
                    )
                except Exception:
                    pass
            elif write_intent in {"repair", "retry", "reverify", "backfill"}:
                norm_text = record.text.lower().strip()
                prior_res = await session.execute(
                    select(MemoryRecordModel.id)
                    .where(
                        and_(
                            MemoryRecordModel.tenant_id == record.tenant_id,
                            MemoryRecordModel.status == MemoryStatus.ACTIVE.value,
                            or_(
                                MemoryRecordModel.content_hash == base_hash,
                                func.lower(func.trim(MemoryRecordModel.text)) == norm_text,
                            ),
                        )
                    )
                    .order_by(
                        MemoryRecordModel.written_at.desc(),
                        MemoryRecordModel.timestamp.desc(),
                    )
                    .limit(1)
                )
                prior_id = prior_res.scalar_one_or_none()
                if prior_id is not None and str(prior_id) != str(new_id):
                    meta_dict["prior_episode_id"] = str(prior_id)
                    meta_dict["write_intent"] = write_intent
                    if write_intent == "repair" and eff_supersedes_id is None:
                        eff_supersedes_id = prior_id
            elif write_intent in {"revert", "deliberate_revert", "restore"}:
                norm_text = record.text.lower().strip()
                retired_first = case(
                    (MemoryRecordModel.status != MemoryStatus.ACTIVE.value, 0), else_=1
                )
                prior_rev_res = await session.execute(
                    select(MemoryRecordModel.id, MemoryRecordModel.status)
                    .where(
                        and_(
                            MemoryRecordModel.tenant_id == record.tenant_id,
                            or_(
                                MemoryRecordModel.content_hash == base_hash,
                                func.lower(func.trim(MemoryRecordModel.text)) == norm_text,
                            ),
                        )
                    )
                    .order_by(
                        retired_first,
                        MemoryRecordModel.written_at.desc(),
                        MemoryRecordModel.timestamp.desc(),
                    )
                    .limit(1)
                )
                prior_rev_row = prior_rev_res.first()
                mem_retired = self._retired_hashes.get((record.tenant_id, base_hash))
                if prior_rev_row:
                    prior_rev_id_str = str(prior_rev_row[0])
                    prior_rev_status = str(prior_rev_row[1])
                elif mem_retired is not None:
                    prior_rev_id_str, prior_rev_status = mem_retired
                else:
                    prior_rev_id_str, prior_rev_status = "", ""
                self._retired_hashes.pop((record.tenant_id, base_hash), None)
                self._retired_hashes.pop((record.tenant_id, content_hash), None)
                meta_dict["write_intent"] = write_intent
                if prior_rev_id_str and prior_rev_id_str != str(new_id):
                    meta_dict["prior_episode_id"] = prior_rev_id_str
                if meta_dict.get("epistemic_state") == "quarantined":
                    meta_dict.pop("epistemic_state", None)
                meta_dict["swap_clause"] = {
                    "intent_tag": write_intent,
                    "transition": "deliberate_revert",
                    "prior_retired_id": prior_rev_id_str,
                    "prior_retired_status": prior_rev_status,
                    "actor": actor,
                    "reason": str(meta_dict.get("swap_reason") or meta_dict.get("reason") or ""),
                    "timestamp": datetime.now(UTC).isoformat(),
                }

            ts = _naive_utc(record.timestamp or datetime.now(UTC))
            now_naive = _naive_utc(datetime.now(UTC))
            model = MemoryRecordModel(
                id=new_id,
                tenant_id=record.tenant_id,
                agent_id=record.agent_id,
                context_tags=record.context_tags or [],
                source_session_id=record.source_session_id,
                namespace=record.namespace,
                type=record.type.value,
                text=record.text,
                key=insert_key,
                embedding=record.embedding if record.embedding else None,
                entities=[e.model_dump() for e in record.entities],
                relations=[r.model_dump() for r in record.relations],
                meta=meta_dict,
                timestamp=ts,
                written_at=now_naive,
                event_date=_parse_event_date(meta_dict),
                valid_from=_naive_utc(record.valid_from),
                valid_to=_naive_utc(record.valid_to),
                supersedes_id=eff_supersedes_id,
                confidence=record.confidence,
                importance=record.importance,
                decay_rate=record.decay_rate if record.decay_rate is not None else 0.01,
                provenance=record.provenance.model_dump(),
                content_hash=insert_hash,
            )
            session.add(model)
            if not version_conflict and eff_supersedes_id is not None:
                await self._link_superseded_parent(
                    session,
                    tenant_id=record.tenant_id,
                    parent_id=eff_supersedes_id,
                    target_id=new_id,
                    meta_dict=meta_dict,
                    now_iso=datetime.now(UTC).isoformat(),
                )
            if not version_conflict and "supersession_key" in meta_dict:
                await self._supersede_caveats(
                    session,
                    tenant_id=record.tenant_id,
                    target_id=new_id,
                    meta_dict=meta_dict,
                    now_iso=datetime.now(UTC).isoformat(),
                )
            await session.commit()
            return cast("MemoryRecord", self._to_schema(model))

    async def get_by_id(self, record_id: UUID) -> MemoryRecord | None:
        async with self.session_factory() as session:
            r = await session.execute(
                select(MemoryRecordModel).where(MemoryRecordModel.id == record_id)
            )
            model = r.scalar_one_or_none()
            return self._to_schema(model) if model else None

    async def get_by_ids_batch(
        self,
        record_ids: list[UUID],
        lightweight: bool = False,
    ) -> list[MemoryRecord]:
        """Get multiple records by IDs in a single query."""
        if not record_ids:
            return []
        async with self.session_factory() as session:
            q = select(MemoryRecordModel).where(MemoryRecordModel.id.in_(record_ids))
            if lightweight:
                q = q.options(*_lightweight_options())
            r = await session.execute(q)
            models = r.scalars().all()
            return [rec for m in models if (rec := self._to_schema(m)) is not None]

    async def get_by_key(
        self,
        tenant_id: str,
        key: str,
        context_filter: list[str] | None = None,
    ) -> MemoryRecord | None:
        async with self.session_factory() as session:
            q = select(MemoryRecordModel).where(
                and_(
                    MemoryRecordModel.tenant_id == tenant_id,
                    MemoryRecordModel.key == key,
                    MemoryRecordModel.status == MemoryStatus.ACTIVE.value,
                )
            )
            if context_filter:
                q = q.where(MemoryRecordModel.context_tags.overlap(context_filter))
            r = await session.execute(q)
            model = r.scalar_one_or_none()
            return self._to_schema(model) if model else None

    async def delete(self, record_id: UUID, hard: bool = False) -> bool:
        async with self.session_factory() as session:
            if hard:
                r_del = await session.execute(
                    delete(MemoryRecordModel)
                    .where(MemoryRecordModel.id == record_id)
                    .returning(
                        MemoryRecordModel.tenant_id,
                        MemoryRecordModel.content_hash,
                        MemoryRecordModel.text,
                    )
                )
                del_rows = r_del.fetchall()
                for t_id, c_hash, r_txt in del_rows:
                    t_str = str(t_id or "")
                    self._record_retired_hash(
                        t_str, str(c_hash or ""), str(record_id), MemoryStatus.DELETED.value
                    )
                    if r_txt:
                        self._record_retired_hash(
                            t_str,
                            self._hash_content(str(r_txt), t_str),
                            str(record_id),
                            MemoryStatus.DELETED.value,
                        )
                await session.commit()
                return len(del_rows) > 0
            r = await session.execute(
                update(MemoryRecordModel)
                .where(MemoryRecordModel.id == record_id)
                .values(status=MemoryStatus.DELETED.value)
            )
            await session.commit()
            return r.rowcount > 0

    async def update(
        self,
        record_id: UUID,
        patch: dict[str, Any],
        increment_version: bool = True,
    ) -> MemoryRecord | None:
        async with self.session_factory() as session:
            r = await session.execute(
                select(MemoryRecordModel).where(MemoryRecordModel.id == record_id)
            )
            model = r.scalar_one_or_none()
            if not model:
                return None
            key_allow = {
                "access_count",
                "last_accessed_at",
                "confidence",
                "importance",
                "status",
                "labile",
                "decay_rate",
                "supersedes_id",
                "valid_from",
                "event_date",
                "meta",
                "text",
                "embedding",
                "valid_to",
                "entities",
                "relations",
                "context_tags",
                "source_session_id",
            }
            for key, value in patch.items():
                if key == "metadata":
                    model.meta = value
                elif key in key_allow and hasattr(model, key):
                    if key in _DATETIME_KEYS and isinstance(value, datetime):
                        value = _naive_utc(value)
                    setattr(model, key, value)
            if increment_version:
                model.version += 1
            await session.commit()
            await session.refresh(model)
            return self._to_schema(model)

    async def vector_search(
        self,
        tenant_id: str,
        embedding: list[float],
        top_k: int = 10,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        min_similarity: float = -1.0,
    ) -> list[MemoryRecord]:
        async with self.session_factory() as session:
            # Phase 6.1: Set HNSW ef_search for this query transaction
            ecphory_enabled = True
            try:
                from ..core.config import get_settings

                settings = get_settings()
                ecphory_enabled = bool(
                    getattr(settings.features, "ecphory_reactivation_enabled", True)
                )
                if settings.features.hnsw_ef_search_tuning:
                    ef_search = max(settings.retrieval.hnsw_ef_search, top_k)
                    sf_kw = getattr(self.session_factory, "kw", None)
                    bind = sf_kw.get("bind") if isinstance(sf_kw, dict) else None
                    from .connection import get_engine_default_ef_search

                    default_ef = get_engine_default_ef_search(bind)
                    if default_ef != ef_search:
                        await session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))
            except Exception as exc:
                _logger.debug("hnsw_ef_search_set_failed", error=str(exc))

            base = and_(
                MemoryRecordModel.tenant_id == tenant_id,
                MemoryRecordModel.embedding.isnot(None),
            )
            if context_filter:
                base = and_(base, MemoryRecordModel.context_tags.overlap(context_filter))

            explicit_status = (filters or {}).get("status")
            if explicit_status:
                status_clause = MemoryRecordModel.status == explicit_status
            elif ecphory_enabled:
                status_clause = MemoryRecordModel.status.in_(
                    [MemoryStatus.ACTIVE.value, MemoryStatus.SILENT.value]
                )
            else:
                status_clause = MemoryRecordModel.status == MemoryStatus.ACTIVE.value

            q = select(
                MemoryRecordModel,
                (1 - MemoryRecordModel.embedding.cosine_distance(embedding)).label("similarity"),
            ).where(
                and_(
                    base,
                    status_clause,
                )
            )
            if filters:
                if "type" in filters:
                    t = filters["type"]
                    if isinstance(t, list):
                        q = q.where(MemoryRecordModel.type.in_(t))
                    else:
                        q = q.where(MemoryRecordModel.type == t)
                if "source_session_id" in filters:
                    source_session_id = filters["source_session_id"]
                    if isinstance(source_session_id, list):
                        q = q.where(MemoryRecordModel.source_session_id.in_(source_session_id))
                    else:
                        q = q.where(MemoryRecordModel.source_session_id == source_session_id)
                if filters.get("namespace"):
                    ns = filters["namespace"]
                    if isinstance(ns, list):
                        q = q.where(MemoryRecordModel.namespace.in_(ns))
                    else:
                        q = q.where(MemoryRecordModel.namespace == ns)
                time_col = _time_column(filters)
                if "since" in filters:
                    since = _naive_utc(filters["since"])
                    if since is not None:
                        q = q.where(time_col >= since)
                if "until" in filters:
                    until = _naive_utc(filters["until"])
                    if until is not None:
                        q = q.where(time_col <= until)
                if "min_confidence" in filters:
                    q = q.where(MemoryRecordModel.confidence >= filters["min_confidence"])
                if filters.get("exclude_expired"):
                    now = datetime.now(UTC).replace(tzinfo=None)
                    q = q.where(
                        or_(
                            MemoryRecordModel.valid_to.is_(None),
                            cast("Any", MemoryRecordModel.valid_to) >= now,
                        )
                    )
            fetch_k = top_k + 4 if (ecphory_enabled and not explicit_status) else top_k
            q = q.order_by(MemoryRecordModel.embedding.cosine_distance(embedding)).limit(fetch_k)
            result = await session.execute(q)
            records: list[MemoryRecord] = []
            reactivated_any = False
            for row in result:
                if len(records) >= top_k:
                    break
                model, similarity = row[0], row[1]
                # Bjork Dual-Strength Ecphory: a dormant (SILENT) memory has low retrieval
                # strength and stays hidden from broad/noisy queries, but reactivates when
                # a highly specific cue (similarity >= 0.75) arrives (unless it was
                # permanently closed by a valid_to supersession timestamp).
                if getattr(model, "status", "active") == MemoryStatus.SILENT.value:
                    meta_dict = getattr(model, "meta", None) or {}
                    if (
                        not ecphory_enabled
                        or getattr(model, "valid_to", None) is not None
                        or "silenced_at" not in meta_dict
                        or similarity < 0.75
                    ):
                        continue
                    model.status = MemoryStatus.ACTIVE.value
                    new_meta = dict(meta_dict)
                    new_meta["ecphory_reactivated_at"] = datetime.now(UTC).isoformat()
                    model.meta = new_meta
                    reactivated_any = True

                # Cosine similarity is valid on [-1, 1], so the "no threshold" default
                # must be -1.0. It used to be 0.0, which silently dropped every
                # negatively-correlated row: invisible with embedding models whose vectors
                # are effectively non-negative (nomic), but with hashed/mock embeddings —
                # what CI runs — legitimate results just vanished from the result set.
                if similarity >= min_similarity:
                    rec = self._to_schema(model)
                    if rec is not None:
                        rec.metadata["_similarity"] = similarity
                        records.append(rec)
            if reactivated_any:
                await session.commit()
            return records

    async def sparse_lexical_search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 15,
        context_filter: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[MemoryRecord, float]]:
        """Dentate Gyrus sparse pattern-separated search using Postgres GIN tsvector + ts_rank_cd."""
        import re

        stopwords = {
            "the",
            "and",
            "for",
            "that",
            "this",
            "with",
            "what",
            "when",
            "where",
            "who",
            "which",
            "how",
            "did",
            "does",
            "was",
            "were",
            "are",
            "have",
            "has",
            "had",
            "from",
            "about",
            "into",
            "would",
            "could",
            "should",
            "your",
            "their",
            "there",
        }
        tokens = [
            t for t in re.findall(r"[a-zA-Z0-9]{2,}", (query or "").lower()) if t not in stopwords
        ]
        if not tokens:
            return []
        # Deduplicate preserving order, cap at 16 terms
        unique_tokens = list(dict.fromkeys(tokens))[:16]
        tsquery_str = " | ".join(unique_tokens)

        try:
            import math

            from sqlalchemy import func

            async with self.session_factory() as session:
                ts_vec = func.to_tsvector("english", func.coalesce(MemoryRecordModel.text, ""))
                ts_q = func.to_tsquery("english", tsquery_str)
                and_q = func.plainto_tsquery("english", " ".join(unique_tokens[:6]))

                def _apply_lex_filters(stmt: Any) -> Any:
                    stmt = stmt.where(
                        MemoryRecordModel.tenant_id == tenant_id,
                        MemoryRecordModel.status
                        == (filters or {}).get("status", MemoryStatus.ACTIVE.value),
                    )
                    if context_filter:
                        stmt = stmt.where(MemoryRecordModel.context_tags.overlap(context_filter))
                    if filters:
                        if "type" in filters:
                            t = filters["type"]
                            if isinstance(t, list):
                                stmt = stmt.where(MemoryRecordModel.type.in_(t))
                            else:
                                stmt = stmt.where(MemoryRecordModel.type == t)
                        if "source_session_id" in filters:
                            ssid = filters["source_session_id"]
                            if isinstance(ssid, list):
                                stmt = stmt.where(MemoryRecordModel.source_session_id.in_(ssid))
                            else:
                                stmt = stmt.where(MemoryRecordModel.source_session_id == ssid)
                        if filters.get("namespace"):
                            ns_l = filters["namespace"]
                            if isinstance(ns_l, list):
                                stmt = stmt.where(MemoryRecordModel.namespace.in_(ns_l))
                            else:
                                stmt = stmt.where(MemoryRecordModel.namespace == ns_l)
                        time_col = _time_column(filters)
                        if "since" in filters:
                            since = _naive_utc(filters["since"])
                            if since is not None:
                                stmt = stmt.where(time_col >= since)
                        if "until" in filters:
                            until = _naive_utc(filters["until"])
                            if until is not None:
                                stmt = stmt.where(time_col <= until)
                        if filters.get("exclude_expired"):
                            now = datetime.now(UTC).replace(tzinfo=None)
                            stmt = stmt.where(
                                or_(
                                    MemoryRecordModel.valid_to.is_(None),
                                    cast("Any", MemoryRecordModel.valid_to) >= now,
                                )
                            )
                    return stmt

                # Bounded two-stage GIN candidate selection BEFORE computing expensive ts_rank_cd
                # over TOASTed text (prevents 40k-row re-tokenization stalls on large tenants).
                # Short-circuit tiered tsquery so selective multi-term hits skip broad OR scans.
                fetch_k = max(top_k * 4, 80)
                cand_cap = max(fetch_k * 2, 200)
                cand_ids: list[Any] = []
                seen_cids: set[Any] = set()

                if len(unique_tokens) >= 2:
                    specific_terms = sorted(unique_tokens, key=len, reverse=True)[:3]
                    tight_q = func.to_tsquery("english", " & ".join(specific_terms))
                    q_tight = (
                        _apply_lex_filters(select(MemoryRecordModel.id))
                        .where(ts_vec.op("@@")(tight_q))
                        .limit(cand_cap)
                    )
                    for r_id in (await session.execute(q_tight)).scalars():
                        if r_id not in seen_cids:
                            seen_cids.add(r_id)
                            cand_ids.append(r_id)

                if len(cand_ids) < top_k * 2 and len(unique_tokens) >= 3:
                    pair_terms = sorted(unique_tokens, key=len, reverse=True)[:4]
                    pairs = [
                        f"({pair_terms[i]} & {pair_terms[j]})"
                        for i in range(len(pair_terms))
                        for j in range(i + 1, len(pair_terms))
                    ]
                    if pairs:
                        pair_q = func.to_tsquery("english", " | ".join(pairs))
                        q_pair = (
                            _apply_lex_filters(select(MemoryRecordModel.id))
                            .where(ts_vec.op("@@")(pair_q))
                            .limit(cand_cap - len(cand_ids))
                        )
                        for r_id in (await session.execute(q_pair)).scalars():
                            if r_id not in seen_cids:
                                seen_cids.add(r_id)
                                cand_ids.append(r_id)

                if len(cand_ids) < top_k * 2:
                    q_broad = (
                        _apply_lex_filters(select(MemoryRecordModel.id))
                        .where(ts_vec.op("@@")(ts_q))
                        .limit(cand_cap - len(cand_ids))
                    )
                    for r_id in (await session.execute(q_broad)).scalars():
                        if r_id not in seen_cids:
                            seen_cids.add(r_id)
                            cand_ids.append(r_id)

                if not cand_ids:
                    return []

                # Boost multi-term conjunction matches over single hub-speaker token matches
                rank_expr = (
                    func.ts_rank_cd(ts_vec, ts_q, 32) + 4.0 * func.ts_rank_cd(ts_vec, and_q, 32)
                ).label("lex_rank")

                q = (
                    select(MemoryRecordModel.id, MemoryRecordModel.text, rank_expr)
                    .where(MemoryRecordModel.id.in_(cand_ids))
                    .order_by(rank_expr.desc())
                    .limit(fetch_k)
                )
                res = await session.execute(q)
                raw_rows: list[tuple[Any, str, float]] = [
                    (row[0], row[1] or "", float(row[2] or 0.0)) for row in res
                ]

                if not raw_rows:
                    return []

                # IDF re-scoring across fetched pool so hub speaker names ("Caroline") never outrank rare terms ("researching")
                n_docs = len(raw_rows)
                stems = [t[:5] if len(t) > 5 else t for t in unique_tokens]
                doc_texts = [r_text.lower() for _, r_text, _ in raw_rows]
                df = {st: sum(1 for dt in doc_texts if st in dt) for st in stems}
                idf = {st: math.log(1.0 + (n_docs + 1.0) / (df[st] + 0.5)) for st in stems}
                total_idf = max(sum(idf.values()), 1e-6)

                rescored: list[tuple[float, Any]] = []
                for (r_id, _, raw_rank), dt in zip(raw_rows, doc_texts, strict=False):
                    matched_idf = sum(w for st, w in idf.items() if st in dt)
                    idf_cov = matched_idf / total_idf
                    combined = 0.65 * idf_cov + 0.35 * min(1.0, raw_rank)
                    calibrated = min(0.94, 0.48 + 0.46 * combined)
                    rescored.append((calibrated, r_id))

                rescored.sort(key=lambda item: item[0], reverse=True)
                winners = rescored[:top_k]
                top_ids = [r_id for _, r_id in winners]
                if not top_ids:
                    return []

                hyd_q = (
                    select(MemoryRecordModel)
                    .options(defer(cast("Any", MemoryRecordModel.embedding)))
                    .where(MemoryRecordModel.id.in_(top_ids))
                )
                hyd_res = await session.execute(hyd_q)
                by_id: dict[Any, MemoryRecord] = {}
                for model in hyd_res.scalars().all():
                    rec = self._to_schema(model)
                    if rec is not None:
                        by_id[model.id] = rec

                out: list[tuple[MemoryRecord, float]] = []
                for calibrated, r_id in winners:
                    rec = by_id.get(r_id)
                    if rec is not None:
                        rec.metadata["_lexical_score"] = round(calibrated, 4)
                        out.append((rec, calibrated))
                return out
        except Exception as exc:
            _logger.debug("postgres_sparse_lexical_fallback", error=str(exc))
            return await super().sparse_lexical_search(
                tenant_id, query, top_k=top_k, context_filter=context_filter, filters=filters
            )

    async def scan(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
        order_by: str | None = None,
        limit: int = 100,
        offset: int = 0,
        lightweight: bool = False,
    ) -> list[MemoryRecord]:
        async with self.session_factory() as session:
            q = select(MemoryRecordModel).where(MemoryRecordModel.tenant_id == tenant_id)
            if lightweight:
                q = q.options(*_lightweight_options())
            if filters and "context_tags" in filters:
                q = q.where(MemoryRecordModel.context_tags.overlap(filters["context_tags"]))
            if filters and "source_session_id" in filters:
                source_session_id = filters["source_session_id"]
                if isinstance(source_session_id, list):
                    q = q.where(MemoryRecordModel.source_session_id.in_(source_session_id))
                else:
                    q = q.where(MemoryRecordModel.source_session_id == source_session_id)
            if filters and filters.get("namespace"):
                ns = filters["namespace"]
                if isinstance(ns, list):
                    q = q.where(MemoryRecordModel.namespace.in_(ns))
                else:
                    q = q.where(MemoryRecordModel.namespace == ns)
            if filters:
                if "status" in filters:
                    q = q.where(MemoryRecordModel.status == filters["status"])
                if "type" in filters:
                    t = filters["type"]
                    if isinstance(t, list):
                        q = q.where(MemoryRecordModel.type.in_(t))
                    else:
                        q = q.where(MemoryRecordModel.type == t)
                time_col = _time_column(filters)
                if "since" in filters:
                    since = _naive_utc(filters["since"])
                    if since is not None:
                        q = q.where(time_col >= since)
                if "until" in filters:
                    until = _naive_utc(filters["until"])
                    if until is not None:
                        q = q.where(time_col <= until)
                if filters.get("unconsolidated"):
                    q = q.where(_unconsolidated_clause())
                if filters.get("pointer_only"):
                    q = q.where(
                        or_(
                            MemoryRecordModel.key.like("proustian:%"),
                            MemoryRecordModel.key.like("prospective:%"),
                        )
                    )
            if order_by:
                col_name = order_by.lstrip("-")
                col = getattr(MemoryRecordModel, col_name, None)
                if col is not None:
                    q = q.order_by(col.desc() if order_by.startswith("-") else col)
            q = q.offset(offset).limit(limit)
            r = await session.execute(q)
            return [rec for m in r.scalars().all() if (rec := self._to_schema(m)) is not None]

    async def scan_texts_for_gate(
        self,
        tenant_id: str,
        limit: int = 50,
    ) -> list[str]:
        """Fetch only text column for write-gate novelty check.

        Avoids transferring 768-dim embedding vectors (150KB per 50 records)
        that the gate discards immediately.

        Prospective-index rows are excluded. They are LLM-written paraphrases of a real
        memory, and with several per chunk they would quickly fill this 10-row window —
        the gate would then measure the next genuine turn's novelty against machine
        paraphrases of itself, which are high-similarity by construction, and start
        skipping real input.

        The ``or_`` is load-bearing: most episodic rows have ``key IS NULL``, and
        ``NULL NOT LIKE 'x'`` evaluates to NULL, which SQL treats as false. A bare
        ``notlike`` would therefore drop nearly every row and blind the gate entirely.
        """
        async with self.session_factory() as session:
            q: Any = (
                select(MemoryRecordModel.text)
                .where(
                    MemoryRecordModel.tenant_id == tenant_id,
                    MemoryRecordModel.status == "active",
                    or_(
                        MemoryRecordModel.key.is_(None),
                        and_(
                            ~MemoryRecordModel.key.like("prospective:%"),
                            ~MemoryRecordModel.key.like("proustian:%"),
                            ~MemoryRecordModel.key.like("chapter:%"),
                            ~MemoryRecordModel.key.like("prospective_dmn:%"),
                        ),
                    ),
                )
                .order_by(MemoryRecordModel.timestamp.desc())
                .limit(limit)
            )
            r = await session.execute(q)
            return [row[0] for row in r.all()]

    async def count(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
    ) -> int:
        async with self.session_factory() as session:
            q = select(func.count(MemoryRecordModel.id)).where(
                MemoryRecordModel.tenant_id == tenant_id
            )
            if filters and "context_tags" in filters:
                q = q.where(MemoryRecordModel.context_tags.overlap(filters["context_tags"]))
            if filters and "source_session_id" in filters:
                source_session_id = filters["source_session_id"]
                if isinstance(source_session_id, list):
                    q = q.where(MemoryRecordModel.source_session_id.in_(source_session_id))
                else:
                    q = q.where(MemoryRecordModel.source_session_id == source_session_id)
            if filters and filters.get("namespace"):
                ns = filters["namespace"]
                if isinstance(ns, list):
                    q = q.where(MemoryRecordModel.namespace.in_(ns))
                else:
                    q = q.where(MemoryRecordModel.namespace == ns)
            if filters and "status" in filters:
                q = q.where(MemoryRecordModel.status == filters["status"])
            if filters and "type" in filters:
                t = filters["type"]
                if isinstance(t, list):
                    q = q.where(MemoryRecordModel.type.in_(t))
                else:
                    q = q.where(MemoryRecordModel.type == t)
            time_col = _time_column(filters)
            if filters and "since" in filters:
                since = _naive_utc(filters["since"])
                if since is not None:
                    q = q.where(time_col >= since)
            if filters and "until" in filters:
                until = _naive_utc(filters["until"])
                if until is not None:
                    q = q.where(time_col <= until)
            if filters and filters.get("unconsolidated"):
                q = q.where(_unconsolidated_clause())
            r = await session.execute(q)
            return r.scalar() or 0

    async def unconsolidated_counts_by_tenant(
        self,
        min_count: int,
        types: list[str] | None = None,
    ) -> list[tuple[str, int]]:
        """Tenants holding at least ``min_count`` un-consolidated active records.

        One GROUP BY rather than a count per tenant: the sweep runs on an interval
        against every tenant in the database, and N round-trips would scale with
        tenant count for a question a single aggregate answers.
        """
        async with self.session_factory() as session:
            q: Any = (
                select(MemoryRecordModel.tenant_id, func.count(MemoryRecordModel.id).label("n"))
                .where(
                    and_(
                        MemoryRecordModel.status == MemoryStatus.ACTIVE.value,
                        _unconsolidated_clause(),
                    )
                )
                .group_by(MemoryRecordModel.tenant_id)
                .having(func.count(MemoryRecordModel.id) >= min_count)
                .order_by(func.count(MemoryRecordModel.id).desc())
            )
            if types:
                q = q.where(MemoryRecordModel.type.in_(types))
            r = await session.execute(q)
            return [(row[0], int(row[1])) for row in r.all()]

    async def delete_by_filter(
        self,
        tenant_id: str,
        filters: dict[str, Any],
    ) -> int:
        """Delete records matching filters. Used for efficient ScratchPad clearing (BUG-07)."""
        async with self.session_factory() as session:
            q = delete(MemoryRecordModel).where(MemoryRecordModel.tenant_id == tenant_id)
            if "context_tags" in filters:
                q = q.where(MemoryRecordModel.context_tags.overlap(filters["context_tags"]))
            if "source_session_id" in filters:
                source_session_id = filters["source_session_id"]
                if isinstance(source_session_id, list):
                    q = q.where(MemoryRecordModel.source_session_id.in_(source_session_id))
                else:
                    q = q.where(MemoryRecordModel.source_session_id == source_session_id)
            if "status" in filters:
                q = q.where(MemoryRecordModel.status == filters["status"])
            if "type" in filters:
                t = filters["type"]
                if isinstance(t, list):
                    q = q.where(MemoryRecordModel.type.in_(t))
                else:
                    q = q.where(MemoryRecordModel.type == t)

            has_specific_filter = any(
                k in filters for k in ("context_tags", "source_session_id", "status", "type")
            )
            if not has_specific_filter:
                _logger.warning(
                    "delete_by_filter_blocked_no_specific_filter",
                    extra={"tenant_id": tenant_id, "filters": list(filters.keys())},
                )
                return 0

            r = await session.execute(q)
            await session.commit()
            return r.rowcount

    async def count_references_to(self, record_id: UUID) -> int:
        """
        Count how many active records, semantic facts, hyperedges, and DMN artifacts
        reference this memory record. Used to pin evidence against destructive forgetting.
        """
        rid = str(record_id)
        total = 0
        async with self.session_factory() as session:
            mem_sql = text(
                """
                SELECT COUNT(*) FROM memory_records
                WHERE status = 'active'
                  AND CAST(id AS text) != :rid
                  AND (
                      CAST(supersedes_id AS text) = :rid
                      OR (metadata::jsonb)->>'parent_episode_id' = :rid
                      OR EXISTS (
                          SELECT 1 FROM jsonb_array_elements_text(
                              CASE WHEN jsonb_typeof((provenance::jsonb)->'evidence_refs') = 'array'
                                   THEN (provenance::jsonb)->'evidence_refs'
                                   ELSE '[]'::jsonb END
                          ) AS e WHERE e = :rid
                      )
                      OR EXISTS (
                          SELECT 1 FROM jsonb_array_elements_text(
                              CASE WHEN jsonb_typeof((metadata::jsonb)->'evidence_refs') = 'array'
                                   THEN (metadata::jsonb)->'evidence_refs'
                                   ELSE '[]'::jsonb END
                          ) AS e WHERE e = :rid
                      )
                      OR EXISTS (
                          SELECT 1 FROM jsonb_array_elements_text(
                              CASE WHEN jsonb_typeof((metadata::jsonb)->'evidence_ids') = 'array'
                                   THEN (metadata::jsonb)->'evidence_ids'
                                   ELSE '[]'::jsonb END
                          ) AS e WHERE e = :rid
                      )
                  )
                """
            )
            res = await session.execute(mem_sql, {"rid": rid})
            total += int(res.scalar() or 0)

            optional_queries = (
                "SELECT COUNT(*) FROM semantic_facts WHERE is_current IS TRUE AND :rid = ANY(evidence_ids)",
                """
                SELECT COUNT(*) FROM hyperedge_engrams
                WHERE EXISTS (
                    SELECT 1 FROM jsonb_array_elements_text(
                        CASE WHEN jsonb_typeof(episode_ids::jsonb) = 'array'
                             THEN episode_ids::jsonb ELSE '[]'::jsonb END
                    ) AS e WHERE e = :rid
                )
                """,
                """
                SELECT COUNT(*) FROM dmn_prospective_triggers
                WHERE state IN ('armed', 'surfaced')
                  AND EXISTS (
                      SELECT 1 FROM jsonb_array_elements_text(
                          CASE WHEN jsonb_typeof(evidence_ids::jsonb) = 'array'
                               THEN evidence_ids::jsonb ELSE '[]'::jsonb END
                      ) AS e WHERE e = :rid
                  )
                """,
                """
                SELECT COUNT(*) FROM dmn_outreach_queue
                WHERE status IN ('pending', 'snoozed')
                  AND EXISTS (
                      SELECT 1 FROM jsonb_array_elements_text(
                          CASE WHEN jsonb_typeof(evidence_ids::jsonb) = 'array'
                               THEN evidence_ids::jsonb ELSE '[]'::jsonb END
                      ) AS e WHERE e = :rid
                  )
                """,
            )
            for sql in optional_queries:
                try:
                    async with session.begin_nested():
                        r = await session.execute(text(sql), {"rid": rid})
                        total += int(r.scalar() or 0)
                except (ProgrammingError, DBAPIError):
                    pass

        return total

    async def increment_access_counts(
        self, record_ids: list[UUID], last_accessed_at: datetime | None = None
    ) -> None:
        """Atomic increment of access_count for given records (BUG-02: avoid lost update)."""
        if not record_ids:
            return
        now = _naive_utc(last_accessed_at or datetime.now(UTC))
        async with self.session_factory() as session:
            await session.execute(
                update(MemoryRecordModel)
                .where(MemoryRecordModel.id.in_(record_ids))
                .values(
                    access_count=MemoryRecordModel.access_count + 1,
                    last_accessed_at=now,
                )
            )
            await session.commit()

    async def deactivate_constraints_by_key(
        self,
        tenant_id: str,
        constraint_key: str,
        superseded_by_key: str | None = None,
    ) -> int:
        """Deactivate episodic CONSTRAINT records with the given fact key.

        When ``superseded_by_key`` is provided, append lightweight lineage
        metadata so retrieval and audits can trace which newer constraint
        superseded the old one.
        """
        async with self.session_factory() as session:
            result = await session.execute(
                select(MemoryRecordModel).where(
                    and_(
                        MemoryRecordModel.tenant_id == tenant_id,
                        MemoryRecordModel.type == MemoryType.CONSTRAINT.value,
                        MemoryRecordModel.key == constraint_key,
                        MemoryRecordModel.status == MemoryStatus.ACTIVE.value,
                    )
                )
            )
            rows = result.scalars().all()
            if not rows:
                return 0

            now = _naive_utc(datetime.now(UTC))
            assert now is not None
            for row in rows:
                row.status = MemoryStatus.SILENT.value
                row.valid_to = now
                if superseded_by_key:
                    meta = dict(getattr(row, "meta", {}) or {})
                    lineage = meta.get("supersession_lineage", [])
                    if not isinstance(lineage, list):
                        lineage = []
                    lineage.append(
                        {
                            "superseded_by_key": superseded_by_key,
                            "superseded_at": now.isoformat(),
                        }
                    )
                    meta["supersession_lineage"] = lineage[-5:]
                    row.meta = meta
            await session.commit()
            return len(rows)

    async def propagate_tombstones(
        self,
        tenant_id: str,
        forgotten_ids: list[str],
        action: str = "delete",
    ) -> int:
        """Propagate deletions/invalidations to derived hippocampal records."""
        forgotten_set = {str(fid) for fid in forgotten_ids if fid}
        if not forgotten_set:
            return 0
        async with self.session_factory() as session:
            q = (
                select(MemoryRecordModel)
                .options(*_lightweight_options())
                .where(
                    and_(
                        MemoryRecordModel.tenant_id == tenant_id,
                        MemoryRecordModel.status == MemoryStatus.ACTIVE.value,
                        or_(
                            MemoryRecordModel.key.like("chapter:%"),
                            MemoryRecordModel.key.like("proustian:%"),
                            MemoryRecordModel.key.like("prospective:%"),
                            MemoryRecordModel.meta.op("->>")("conway_tier") == "chapter_gist",
                            MemoryRecordModel.meta.op("->>")("memory_tier").in_(
                                ("proustian_cue", "prospective_index")
                            ),
                        ),
                    )
                )
            )
            result = await session.execute(q)
            rows = result.scalars().all()
            affected = 0
            for row in rows:
                meta = dict(getattr(row, "meta", None) or {})
                if meta.get("parent_episode_id"):
                    support_ids = [str(meta["parent_episode_id"])]
                elif meta.get("child_episode_ids"):
                    support_ids = [str(x) for x in meta["child_episode_ids"] if x]
                elif meta.get("prospective_source_id"):
                    support_ids = [str(meta["prospective_source_id"])]
                elif meta.get("parent_id"):
                    support_ids = [str(meta["parent_id"])]
                else:
                    rec_key = str(getattr(row, "key", None) or "")
                    parts = [p for p in rec_key.split(":")[1:] if p]
                    support_ids = [p for p in parts if p in forgotten_set]

                hit_ids = [sid for sid in support_ids if sid in forgotten_set]
                if not hit_ids:
                    continue

                all_tombstoned = sorted(set(meta.get("tombstone_origin") or []) | set(hit_ids))
                orphan_ratio = min(
                    1.0,
                    len(set(support_ids) & set(all_tombstoned)) / max(1, len(support_ids)),
                )
                meta["orphaned_provenance"] = True
                meta["tombstone_origin"] = all_tombstoned
                meta["orphan_ratio"] = round(orphan_ratio, 4)
                meta["derivation_depth"] = int(meta.get("derivation_depth") or 1)
                row.meta = meta

                cur_conf = float(row.confidence if row.confidence is not None else 0.5)
                if orphan_ratio >= 1.0:
                    if action in ("delete", "incorrect"):
                        row.status = MemoryStatus.DELETED.value
                        row.confidence = 0.0
                    elif action == "archive":
                        row.status = MemoryStatus.ARCHIVED.value
                        row.confidence = round(cur_conf * 0.5, 4)
                    elif action == "silence":
                        row.status = MemoryStatus.SILENT.value
                        row.confidence = round(cur_conf * 0.5, 4)
                    else:
                        row.status = MemoryStatus.DELETED.value
                        row.confidence = 0.0
                else:
                    row.confidence = round(cur_conf * (1.0 - 0.5 * orphan_ratio), 4)
                affected += 1

            if affected:
                await session.commit()
            return affected

    def _hash_content(
        self,
        text: str,
        tenant_id: str,
        *,
        namespace: str | None = None,
        write_intent: str | None = None,
        actor: str | None = None,
        logical_id: str | None = None,
        attempt_id: str | None = None,
    ) -> str:
        normalized_text = text.lower().strip()
        ns = str(namespace or "").strip()
        intent = str(write_intent or "").strip().lower()
        lid = str(logical_id or "").strip()
        aid = str(attempt_id or "").strip()
        if not intent and not ns and not lid and not aid:
            content = f"{tenant_id}:{normalized_text}"
        else:
            act = str(actor or "").strip()
            if lid or aid:
                content = f"{tenant_id}|{ns}|{intent}|{act}|{lid}|{aid}:{normalized_text}"
            else:
                content = f"{tenant_id}|{ns}|{intent}|{act}:{normalized_text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def _to_schema(self, model: MemoryRecordModel | None) -> MemoryRecord | None:
        if model is None:
            return None
        unloaded: set[str] = set()
        try:
            from sqlalchemy import inspect as sa_inspect

            insp = sa_inspect(model)
            if insp is not None:
                unloaded = set(insp.unloaded)
        except Exception:
            unloaded = set()
        try:
            mem_type = MemoryType(cast("str", model.type))
        except ValueError:
            _logger.warning(
                "unknown_memory_type_in_db record_id=%s value=%s",
                model.id,
                model.type,
            )
            mem_type = MemoryType.EPISODIC_EVENT
        try:
            status = MemoryStatus(cast("str", model.status))
        except ValueError:
            _logger.warning(
                "unknown_memory_status_in_db record_id=%s value=%s",
                model.id,
                model.status,
            )
            status = MemoryStatus.ACTIVE
        if "provenance" in unloaded:
            provenance = Provenance(source=MemorySource.USER_EXPLICIT)
        else:
            try:
                provenance = Provenance(**(cast("dict", model.provenance) or {}))
            except (TypeError, ValueError):
                provenance = Provenance(source=MemorySource.AGENT_INFERRED)
        context_tags = getattr(model, "context_tags", None) or []
        source_session_id = getattr(model, "source_session_id", None)
        raw_embedding = None if "embedding" in unloaded else model.embedding
        raw_entities = None if "entities" in unloaded else model.entities
        raw_relations = None if "relations" in unloaded else model.relations
        return MemoryRecord(
            id=cast("UUID", model.id),
            tenant_id=cast("str", model.tenant_id),
            context_tags=list(context_tags),
            source_session_id=source_session_id,
            agent_id=cast("str | None", model.agent_id),
            namespace=getattr(model, "namespace", None),
            type=mem_type,
            text=cast("str", model.text),
            key=cast("str | None", model.key),
            embedding=list(raw_embedding) if raw_embedding is not None else None,
            entities=[EntityMention(**e) for e in (cast("list", raw_entities) or [])],
            relations=[Relation(**r) for r in (cast("list", raw_relations) or [])],
            metadata=cast("dict", model.meta) or {},
            timestamp=cast("datetime", model.timestamp),
            written_at=cast("datetime", model.written_at),
            valid_from=cast("datetime | None", model.valid_from),
            valid_to=cast("datetime | None", model.valid_to),
            confidence=cast("float", model.confidence),
            importance=cast("float", model.importance),
            access_count=cast("int", model.access_count),
            last_accessed_at=cast("datetime | None", model.last_accessed_at),
            decay_rate=cast("float", model.decay_rate),
            status=status,
            labile=cast("bool", model.labile),
            provenance=provenance,
            version=cast("int", model.version),
            supersedes_id=cast("UUID | None", model.supersedes_id),
            content_hash=cast("str | None", model.content_hash),
        )

    # ── Phase 4.1: Bulk dependency counts ──────────────────────────

    async def bulk_dependency_counts(
        self,
        tenant_id: str,
        memory_ids: list[str],
    ) -> dict[str, int]:
        """Count cross-store references to each memory ID for ``tenant_id``."""
        if not memory_ids:
            return {}

        counts: dict[str, int] = {str(mid): 0 for mid in memory_ids if mid}
        ids_list = list(counts.keys())
        if not ids_list:
            return {}

        mem_query = """
        WITH mem_refs AS (
            SELECT CAST(supersedes_id AS text) AS target_id, CAST(id AS text) AS src_id
            FROM memory_records
            WHERE tenant_id = :tenant_id
              AND status = 'active'
              AND supersedes_id IS NOT NULL
              AND CAST(supersedes_id AS text) = ANY(:ids)
              AND CAST(id AS text) != CAST(supersedes_id AS text)
            UNION
            SELECT (metadata::jsonb)->>'parent_episode_id' AS target_id, CAST(id AS text) AS src_id
            FROM memory_records
            WHERE tenant_id = :tenant_id
              AND status = 'active'
              AND (metadata::jsonb)->>'parent_episode_id' = ANY(:ids)
              AND CAST(id AS text) != (metadata::jsonb)->>'parent_episode_id'
            UNION
            SELECT ref.val AS target_id, CAST(id AS text) AS src_id
            FROM memory_records,
                 jsonb_array_elements_text(
                     CASE WHEN jsonb_typeof((provenance::jsonb)->'evidence_refs') = 'array'
                          THEN (provenance::jsonb)->'evidence_refs'
                          ELSE '[]'::jsonb END
                 ) AS ref(val)
            WHERE tenant_id = :tenant_id
              AND status = 'active'
              AND ref.val = ANY(:ids)
              AND CAST(id AS text) != ref.val
            UNION
            SELECT ref.val AS target_id, CAST(id AS text) AS src_id
            FROM memory_records,
                 jsonb_array_elements_text(
                     CASE WHEN jsonb_typeof((metadata::jsonb)->'evidence_refs') = 'array'
                          THEN (metadata::jsonb)->'evidence_refs'
                          ELSE '[]'::jsonb END
                 ) AS ref(val)
            WHERE tenant_id = :tenant_id
              AND status = 'active'
              AND ref.val = ANY(:ids)
              AND CAST(id AS text) != ref.val
            UNION
            SELECT ref.val AS target_id, CAST(id AS text) AS src_id
            FROM memory_records,
                 jsonb_array_elements_text(
                     CASE WHEN jsonb_typeof((metadata::jsonb)->'evidence_ids') = 'array'
                          THEN (metadata::jsonb)->'evidence_ids'
                          ELSE '[]'::jsonb END
                 ) AS ref(val)
            WHERE tenant_id = :tenant_id
              AND status = 'active'
              AND ref.val = ANY(:ids)
              AND CAST(id AS text) != ref.val
        )
        SELECT target_id, COUNT(*) AS cnt
        FROM mem_refs
        GROUP BY target_id
        """

        cross_queries = (
            """
            SELECT elem AS target_id, COUNT(*) AS cnt
            FROM semantic_facts, unnest(evidence_ids) AS elem
            WHERE tenant_id = :tenant_id
              AND is_current IS TRUE
              AND elem = ANY(:ids)
            GROUP BY elem
            """,
            """
            SELECT elem AS target_id, COUNT(*) AS cnt
            FROM hyperedge_engrams,
                 jsonb_array_elements_text(
                     CASE WHEN jsonb_typeof(episode_ids::jsonb) = 'array'
                          THEN episode_ids::jsonb ELSE '[]'::jsonb END
                 ) AS elem
            WHERE tenant_id = :tenant_id
              AND elem = ANY(:ids)
            GROUP BY elem
            """,
            """
            SELECT elem AS target_id, COUNT(*) AS cnt
            FROM dmn_prospective_triggers,
                 jsonb_array_elements_text(
                     CASE WHEN jsonb_typeof(evidence_ids::jsonb) = 'array'
                          THEN evidence_ids::jsonb ELSE '[]'::jsonb END
                 ) AS elem
            WHERE tenant_id = :tenant_id
              AND state IN ('armed', 'surfaced')
              AND elem = ANY(:ids)
            GROUP BY elem
            """,
            """
            SELECT elem AS target_id, COUNT(*) AS cnt
            FROM dmn_outreach_queue,
                 jsonb_array_elements_text(
                     CASE WHEN jsonb_typeof(evidence_ids::jsonb) = 'array'
                          THEN evidence_ids::jsonb ELSE '[]'::jsonb END
                 ) AS elem
            WHERE tenant_id = :tenant_id
              AND status IN ('pending', 'snoozed')
              AND elem = ANY(:ids)
            GROUP BY elem
            """,
        )

        async with self.session_factory() as session:
            result = await session.execute(
                text(mem_query),
                {"tenant_id": tenant_id, "ids": ids_list},
            )
            for row in result:
                if row.target_id in counts:
                    counts[row.target_id] += int(row.cnt or 0)

            for sql in cross_queries:
                try:
                    async with session.begin_nested():
                        res = await session.execute(
                            text(sql),
                            {"tenant_id": tenant_id, "ids": ids_list},
                        )
                        for row in res:
                            if row.target_id in counts:
                                counts[row.target_id] += int(row.cnt or 0)
                except (ProgrammingError, DBAPIError):
                    pass

        return counts

    # ── DMN Idle Mind-Wandering, Prospective Triggers & Outreach Queue ──────

    @staticmethod
    def _aware_utc(dt: datetime | None) -> datetime | None:
        if dt is None:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    def _dmn_state_to_dict(self, row: DMNStateModel) -> dict[str, Any]:
        return {
            "tenant_id": str(row.tenant_id),
            "write_seq": int(row.write_seq or 0),
            "last_explored_seq": int(row.last_explored_seq or 0),
            "last_cycle_at": self._aware_utc(row.last_cycle_at),
            "tokens_used_hour": int(row.tokens_used_hour or 0),
            "hour_window_started_at": self._aware_utc(row.hour_window_started_at),
            "cycles_completed": int(row.cycles_completed or 0),
            "preemptions_count": int(row.preemptions_count or 0),
        }

    def _dmn_trigger_to_dict(self, row: DMNProspectiveTriggerModel) -> dict[str, Any]:
        return {
            "memory_id": str(row.memory_id),
            "tenant_id": str(row.tenant_id),
            "namespace": row.namespace,
            "condition_cue": str(row.condition_cue),
            "insight_summary": str(row.insight_summary),
            "state": str(row.state),
            "fire_count": int(row.fire_count or 0),
            "max_fires": int(row.max_fires or 1),
            "cooldown_until": self._aware_utc(row.cooldown_until),
            "expires_at": self._aware_utc(row.expires_at),
            "evidence_ids": [str(x) for x in (row.evidence_ids or [])],
            "last_fired_at": self._aware_utc(row.last_fired_at),
            "created_at": self._aware_utc(row.created_at) or datetime.now(UTC),
        }

    def _dmn_outreach_to_dict(self, row: DMNOutreachQueueModel) -> dict[str, Any]:
        return {
            "id": str(row.id),
            "tenant_id": str(row.tenant_id),
            "namespace": row.namespace,
            "dedup_key": str(row.dedup_key),
            "trigger_memory_id": row.trigger_memory_id,
            "insight_type": str(row.insight_type),
            "title": str(row.title),
            "message": str(row.message),
            "urgency": str(row.urgency),
            "confidence": float(row.confidence),
            "status": str(row.status),
            "evidence_ids": [str(x) for x in (row.evidence_ids or [])],
            "feedback_note": row.feedback_note,
            "snooze_until": self._aware_utc(row.snooze_until),
            "webhook_delivered_at": self._aware_utc(row.webhook_delivered_at),
            "created_at": self._aware_utc(row.created_at) or datetime.now(UTC),
            "acked_at": self._aware_utc(row.acked_at),
        }

    async def dmn_get_or_init_state(self, tenant_id: str) -> dict[str, Any]:
        async with self.session_factory() as session:
            stmt = (
                pg_insert(DMNStateModel)
                .values(
                    tenant_id=tenant_id,
                    write_seq=0,
                    last_explored_seq=0,
                    tokens_used_hour=0,
                    cycles_completed=0,
                    preemptions_count=0,
                )
                .on_conflict_do_nothing(index_elements=[DMNStateModel.tenant_id])
            )
            await session.execute(stmt)
            await session.commit()
            res = await session.execute(
                select(DMNStateModel).where(DMNStateModel.tenant_id == tenant_id)
            )
            row = res.scalar_one()
            return self._dmn_state_to_dict(row)

    async def dmn_bump_write_seq(self, tenant_id: str, delta: int = 1) -> int:
        async with self.session_factory() as session:
            stmt = (
                pg_insert(DMNStateModel)
                .values(
                    tenant_id=tenant_id,
                    write_seq=int(delta),
                    last_explored_seq=0,
                    tokens_used_hour=0,
                    cycles_completed=0,
                    preemptions_count=0,
                )
                .on_conflict_do_update(
                    index_elements=[DMNStateModel.tenant_id],
                    set_={"write_seq": DMNStateModel.write_seq + int(delta)},
                )
                .returning(DMNStateModel.write_seq)
            )
            res = await session.execute(stmt)
            new_seq = int(res.scalar_one())
            await session.commit()
            return new_seq

    async def dmn_update_state(
        self,
        tenant_id: str,
        *,
        last_explored_seq: int | None = None,
        last_cycle_at: datetime | None = None,
        tokens_delta: int = 0,
        cycles_delta: int = 0,
        preemptions_delta: int = 0,
    ) -> dict[str, Any]:
        now_utc = datetime.now(UTC)
        async with self.session_factory() as session:
            await session.execute(
                pg_insert(DMNStateModel)
                .values(
                    tenant_id=tenant_id,
                    write_seq=0,
                    last_explored_seq=0,
                    tokens_used_hour=0,
                    cycles_completed=0,
                    preemptions_count=0,
                )
                .on_conflict_do_nothing(index_elements=[DMNStateModel.tenant_id])
            )
            res = await session.execute(
                select(DMNStateModel).where(DMNStateModel.tenant_id == tenant_id).with_for_update()
            )
            row = res.scalar_one()

            win_start = self._aware_utc(row.hour_window_started_at)
            if win_start is None or (now_utc - win_start).total_seconds() >= 3600:
                row.tokens_used_hour = max(0, int(tokens_delta))
                row.hour_window_started_at = _naive_utc(now_utc)
            else:
                row.tokens_used_hour = max(0, int(row.tokens_used_hour or 0) + int(tokens_delta))

            if last_explored_seq is not None:
                row.last_explored_seq = int(last_explored_seq)
            if last_cycle_at is not None:
                row.last_cycle_at = _naive_utc(last_cycle_at)
            row.cycles_completed = max(0, int(row.cycles_completed or 0) + int(cycles_delta))
            row.preemptions_count = max(0, int(row.preemptions_count or 0) + int(preemptions_delta))

            await session.commit()
            await session.refresh(row)
            return self._dmn_state_to_dict(row)

    async def dmn_get_sampled_pair_hashes(
        self,
        tenant_id: str,
        pair_hashes: list[str] | None = None,
        limit: int = 10000,
    ) -> set[str]:
        async with self.session_factory() as session:
            if pair_hashes is not None:
                if not pair_hashes:
                    return set()
                q = select(DMNSampledPairModel.pair_hash).where(
                    DMNSampledPairModel.tenant_id == tenant_id,
                    DMNSampledPairModel.pair_hash.in_([str(h) for h in pair_hashes]),
                )
            else:
                q = (
                    select(DMNSampledPairModel.pair_hash)
                    .where(DMNSampledPairModel.tenant_id == tenant_id)
                    .order_by(DMNSampledPairModel.created_at.desc())
                    .limit(int(limit))
                )
            res = await session.execute(q)
            return {str(r[0]) for r in res.all()}

    async def dmn_record_sampled_pairs(
        self,
        tenant_id: str,
        pairs: list[tuple[str, str]],
        max_retained: int = 10000,
    ) -> int:
        if not pairs:
            return 0
        now_naive = _naive_utc(datetime.now(UTC))
        assert now_naive is not None
        async with self.session_factory() as session:
            values = [
                {
                    "tenant_id": tenant_id,
                    "pair_hash": str(pair_hash),
                    "verdict": str(verdict),
                    "created_at": now_naive,
                }
                for pair_hash, verdict in pairs
            ]
            stmt = pg_insert(DMNSampledPairModel).values(values)
            stmt = stmt.on_conflict_do_update(
                index_elements=[DMNSampledPairModel.tenant_id, DMNSampledPairModel.pair_hash],
                set_={
                    "verdict": stmt.excluded.verdict,
                    "created_at": stmt.excluded.created_at,
                },
            )
            await session.execute(stmt)
            if max_retained >= 0:
                keep_subq = (
                    select(DMNSampledPairModel.pair_hash)
                    .where(DMNSampledPairModel.tenant_id == tenant_id)
                    .order_by(DMNSampledPairModel.created_at.desc())
                    .limit(int(max_retained))
                )
                await session.execute(
                    delete(DMNSampledPairModel).where(
                        DMNSampledPairModel.tenant_id == tenant_id,
                        ~DMNSampledPairModel.pair_hash.in_(keep_subq),
                    )
                )
            await session.commit()
        return len(pairs)

    async def dmn_register_prospective_trigger(
        self,
        *,
        memory_id: str,
        tenant_id: str,
        namespace: str | None,
        condition_cue: str,
        insight_summary: str,
        evidence_ids: list[str],
        max_fires: int = 1,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        now_naive = _naive_utc(datetime.now(UTC))
        assert now_naive is not None
        exp_naive = _naive_utc(expires_at)
        eids = [str(e) for e in (evidence_ids or [])]
        mid = str(memory_id)
        async with self.session_factory() as session:
            stmt = pg_insert(DMNProspectiveTriggerModel).values(
                memory_id=mid,
                tenant_id=tenant_id,
                namespace=namespace,
                condition_cue=condition_cue,
                insight_summary=insight_summary,
                state="armed",
                fire_count=0,
                max_fires=max(1, int(max_fires)),
                cooldown_until=None,
                expires_at=exp_naive,
                evidence_ids=eids,
                last_fired_at=None,
                created_at=now_naive,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=[DMNProspectiveTriggerModel.memory_id],
                set_={
                    "tenant_id": stmt.excluded.tenant_id,
                    "namespace": stmt.excluded.namespace,
                    "condition_cue": stmt.excluded.condition_cue,
                    "insight_summary": stmt.excluded.insight_summary,
                    "state": "armed",
                    "fire_count": 0,
                    "max_fires": stmt.excluded.max_fires,
                    "cooldown_until": None,
                    "expires_at": stmt.excluded.expires_at,
                    "evidence_ids": stmt.excluded.evidence_ids,
                    "last_fired_at": None,
                    "created_at": stmt.excluded.created_at,
                },
            )
            await session.execute(stmt)
            await session.commit()
            res = await session.execute(
                select(DMNProspectiveTriggerModel).where(
                    DMNProspectiveTriggerModel.memory_id == mid
                )
            )
            row = res.scalar_one()
            return self._dmn_trigger_to_dict(row)

    async def dmn_list_active_trigger_states(
        self,
        tenant_id: str,
        memory_ids: list[str] | None = None,
        now: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        if memory_ids is not None and not memory_ids:
            return {}
        now_naive = _naive_utc(now or datetime.now(UTC))
        assert now_naive is not None
        async with self.session_factory() as session:
            await session.execute(
                update(DMNProspectiveTriggerModel)
                .where(
                    DMNProspectiveTriggerModel.tenant_id == tenant_id,
                    DMNProspectiveTriggerModel.state.in_(("armed", "surfaced")),
                    DMNProspectiveTriggerModel.expires_at.is_not(None),
                    DMNProspectiveTriggerModel.expires_at <= now_naive,
                )
                .values(state="expired")
            )
            await session.commit()

            q = select(DMNProspectiveTriggerModel).where(
                DMNProspectiveTriggerModel.tenant_id == tenant_id,
                DMNProspectiveTriggerModel.state.in_(("armed", "surfaced")),
                DMNProspectiveTriggerModel.fire_count < DMNProspectiveTriggerModel.max_fires,
                or_(
                    DMNProspectiveTriggerModel.expires_at.is_(None),
                    DMNProspectiveTriggerModel.expires_at > now_naive,
                ),
                or_(
                    DMNProspectiveTriggerModel.cooldown_until.is_(None),
                    DMNProspectiveTriggerModel.cooldown_until <= now_naive,
                ),
            )
            if memory_ids is not None:
                q = q.where(DMNProspectiveTriggerModel.memory_id.in_([str(m) for m in memory_ids]))
            res = await session.execute(q)
            rows = res.scalars().all()
            return {str(r.memory_id): self._dmn_trigger_to_dict(r) for r in rows}

    async def dmn_count_armed_triggers(
        self,
        tenant_id: str,
        now: datetime | None = None,
    ) -> int:
        now_naive = _naive_utc(now or datetime.now(UTC))
        assert now_naive is not None
        async with self.session_factory() as session:
            res = await session.execute(
                select(func.count(DMNProspectiveTriggerModel.memory_id)).where(
                    DMNProspectiveTriggerModel.tenant_id == tenant_id,
                    DMNProspectiveTriggerModel.state.in_(("armed", "surfaced")),
                    DMNProspectiveTriggerModel.fire_count < DMNProspectiveTriggerModel.max_fires,
                    or_(
                        DMNProspectiveTriggerModel.expires_at.is_(None),
                        DMNProspectiveTriggerModel.expires_at > now_naive,
                    ),
                )
            )
            return int(res.scalar() or 0)

    async def dmn_try_consume_trigger(
        self,
        memory_id: str,
        *,
        cooldown_seconds: float = 0.0,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        now_utc = self._aware_utc(now) or datetime.now(UTC)
        now_naive = _naive_utc(now_utc)
        assert now_naive is not None
        cd_naive = (
            _naive_utc(now_utc + timedelta(seconds=float(cooldown_seconds)))
            if cooldown_seconds > 0
            else None
        )
        mid = str(memory_id)
        async with self.session_factory() as session:
            next_state = case(
                (
                    DMNProspectiveTriggerModel.fire_count + 1
                    >= DMNProspectiveTriggerModel.max_fires,
                    "consumed",
                ),
                else_="surfaced",
            )
            next_cd = case(
                (
                    DMNProspectiveTriggerModel.fire_count + 1
                    >= DMNProspectiveTriggerModel.max_fires,
                    None,
                ),
                else_=cd_naive,
            )
            stmt = (
                update(DMNProspectiveTriggerModel)
                .where(
                    DMNProspectiveTriggerModel.memory_id == mid,
                    DMNProspectiveTriggerModel.state.in_(("armed", "surfaced")),
                    DMNProspectiveTriggerModel.fire_count < DMNProspectiveTriggerModel.max_fires,
                    or_(
                        DMNProspectiveTriggerModel.cooldown_until.is_(None),
                        DMNProspectiveTriggerModel.cooldown_until <= now_naive,
                    ),
                    or_(
                        DMNProspectiveTriggerModel.expires_at.is_(None),
                        DMNProspectiveTriggerModel.expires_at > now_naive,
                    ),
                )
                .values(
                    fire_count=DMNProspectiveTriggerModel.fire_count + 1,
                    state=next_state,
                    last_fired_at=now_naive,
                    cooldown_until=next_cd,
                )
                .returning(DMNProspectiveTriggerModel)
            )
            res = await session.execute(stmt)
            row = res.scalar_one_or_none()
            if row is None:
                await session.commit()
                return None
            if row.state == "consumed":
                try:
                    mem_uuid = UUID(mid)
                except ValueError:
                    mem_uuid = None
                if mem_uuid is not None:
                    await session.execute(
                        update(MemoryRecordModel)
                        .where(MemoryRecordModel.id == mem_uuid)
                        .values(status=MemoryStatus.ARCHIVED.value)
                    )
            await session.commit()
            return self._dmn_trigger_to_dict(row)

    async def dmn_enqueue_outreach(
        self,
        *,
        item_id: str,
        tenant_id: str,
        namespace: str | None,
        dedup_key: str,
        trigger_memory_id: str | None,
        insight_type: str,
        title: str,
        message: str,
        urgency: str,
        confidence: float,
        evidence_ids: list[str],
        cooldown_hours: float = 48.0,
        max_per_day: int = 5,
    ) -> dict[str, Any] | None:
        now_utc = datetime.now(UTC)
        now_naive = _naive_utc(now_utc)
        day_ago_naive = _naive_utc(now_utc - timedelta(hours=24))
        cooldown_cutoff = now_utc - timedelta(hours=float(cooldown_hours))
        assert now_naive is not None and day_ago_naive is not None
        eids = [str(e) for e in (evidence_ids or [])]

        async with self.session_factory() as session:
            cnt_res = await session.execute(
                select(func.count(DMNOutreachQueueModel.id)).where(
                    DMNOutreachQueueModel.tenant_id == tenant_id,
                    DMNOutreachQueueModel.created_at >= day_ago_naive,
                )
            )
            if int(cnt_res.scalar() or 0) >= int(max_per_day):
                return None

            ex_res = await session.execute(
                select(DMNOutreachQueueModel)
                .where(
                    DMNOutreachQueueModel.tenant_id == tenant_id,
                    DMNOutreachQueueModel.dedup_key == dedup_key,
                )
                .with_for_update()
            )
            existing = ex_res.scalar_one_or_none()

            if existing is not None:
                if existing.status in ("pending", "delivered", "snoozed"):
                    return None
                acked_aware = self._aware_utc(existing.acked_at)
                if (
                    existing.status in ("acked", "dismissed")
                    and acked_aware is not None
                    and acked_aware > cooldown_cutoff
                ):
                    return None
                existing.id = str(item_id)
                existing.namespace = namespace
                existing.trigger_memory_id = trigger_memory_id
                existing.insight_type = insight_type
                existing.title = title
                existing.message = message
                existing.urgency = urgency
                existing.confidence = float(confidence)
                existing.status = "pending"
                existing.evidence_ids = eids
                existing.feedback_note = None
                existing.snooze_until = None
                existing.webhook_delivered_at = None
                existing.created_at = now_naive
                existing.acked_at = None
                await session.commit()
                await session.refresh(existing)
                return self._dmn_outreach_to_dict(existing)

            new_row = DMNOutreachQueueModel(
                id=str(item_id),
                tenant_id=tenant_id,
                namespace=namespace,
                dedup_key=dedup_key,
                trigger_memory_id=trigger_memory_id,
                insight_type=insight_type,
                title=title,
                message=message,
                urgency=urgency,
                confidence=float(confidence),
                status="pending",
                evidence_ids=eids,
                feedback_note=None,
                snooze_until=None,
                webhook_delivered_at=None,
                created_at=now_naive,
                acked_at=None,
            )
            session.add(new_row)
            await session.commit()
            await session.refresh(new_row)
            return self._dmn_outreach_to_dict(new_row)

    async def dmn_list_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        status: str | None = "pending",
        limit: int = 20,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        now_naive = _naive_utc(now or datetime.now(UTC))
        assert now_naive is not None
        async with self.session_factory() as session:
            await session.execute(
                update(DMNOutreachQueueModel)
                .where(
                    DMNOutreachQueueModel.tenant_id == tenant_id,
                    DMNOutreachQueueModel.status == "snoozed",
                    DMNOutreachQueueModel.snooze_until.is_not(None),
                    DMNOutreachQueueModel.snooze_until <= now_naive,
                )
                .values(status="pending", snooze_until=None)
            )
            await session.commit()

            q = select(DMNOutreachQueueModel).where(DMNOutreachQueueModel.tenant_id == tenant_id)
            if namespace is not None:
                q = q.where(DMNOutreachQueueModel.namespace == namespace)
            if status is not None and status != "all":
                q = q.where(DMNOutreachQueueModel.status == status)
            q = q.order_by(DMNOutreachQueueModel.created_at.desc()).limit(int(limit))
            res = await session.execute(q)
            return [self._dmn_outreach_to_dict(r) for r in res.scalars().all()]

    async def dmn_count_pending_outreach(
        self,
        tenant_id: str,
        now: datetime | None = None,
    ) -> int:
        now_naive = _naive_utc(now or datetime.now(UTC))
        assert now_naive is not None
        async with self.session_factory() as session:
            res = await session.execute(
                select(func.count(DMNOutreachQueueModel.id)).where(
                    DMNOutreachQueueModel.tenant_id == tenant_id,
                    or_(
                        DMNOutreachQueueModel.status == "pending",
                        and_(
                            DMNOutreachQueueModel.status == "snoozed",
                            DMNOutreachQueueModel.snooze_until.is_not(None),
                            DMNOutreachQueueModel.snooze_until <= now_naive,
                        ),
                    ),
                )
            )
            return int(res.scalar() or 0)

    async def dmn_ack_outreach(
        self,
        tenant_id: str,
        outreach_id: str,
        *,
        action: str = "ack",
        snooze_seconds: int | None = None,
        feedback_note: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        now_utc = self._aware_utc(now) or datetime.now(UTC)
        now_naive = _naive_utc(now_utc)
        act = action.strip().lower()
        if act in ("ack", "acked"):
            new_status = "acked"
            acked_val: datetime | None = now_naive
            snooze_val: datetime | None = None
        elif act in ("dismiss", "dismissed"):
            new_status = "dismissed"
            acked_val = now_naive
            snooze_val = None
        elif act in ("snooze", "snoozed"):
            new_status = "snoozed"
            acked_val = None
            dur = max(0, int(snooze_seconds if snooze_seconds is not None else 3600))
            snooze_val = _naive_utc(now_utc + timedelta(seconds=dur))
        elif act == "delivered":
            new_status = "delivered"
            acked_val = None
            snooze_val = None
        else:
            raise ValueError(f"Unsupported outreach action: {action}")

        async with self.session_factory() as session:
            res = await session.execute(
                select(DMNOutreachQueueModel).where(
                    DMNOutreachQueueModel.tenant_id == tenant_id,
                    DMNOutreachQueueModel.id == str(outreach_id),
                )
            )
            row = res.scalar_one_or_none()
            if row is None:
                return None
            row.status = new_status
            row.acked_at = acked_val
            row.snooze_until = snooze_val
            if feedback_note is not None:
                row.feedback_note = feedback_note
            await session.commit()
            await session.refresh(row)
            return self._dmn_outreach_to_dict(row)

    async def dmn_mark_outreach_webhook_delivered(
        self,
        tenant_id: str,
        outreach_id: str,
        delivered_at: datetime | None = None,
    ) -> None:
        del_naive = _naive_utc(delivered_at or datetime.now(UTC))
        async with self.session_factory() as session:
            await session.execute(
                update(DMNOutreachQueueModel)
                .where(
                    DMNOutreachQueueModel.tenant_id == tenant_id,
                    DMNOutreachQueueModel.id == str(outreach_id),
                )
                .values(webhook_delivered_at=del_naive)
            )
            await session.commit()

    async def dmn_try_acquire_lease(
        self,
        lease_key: str,
        worker_id: str,
        ttl_seconds: float = 60.0,
    ) -> int | None:
        now_utc = datetime.now(UTC)
        now_naive = _naive_utc(now_utc)
        exp_naive = _naive_utc(now_utc + timedelta(seconds=float(ttl_seconds)))
        assert now_naive is not None and exp_naive is not None
        async with self.session_factory() as session:
            base_stmt = pg_insert(DMNWorkerLeaseModel).values(
                lease_key=lease_key,
                worker_id=worker_id,
                lease_epoch=1,
                acquired_at=now_naive,
                expires_at=exp_naive,
            )
            upsert_stmt = base_stmt.on_conflict_do_update(
                index_elements=[DMNWorkerLeaseModel.lease_key],
                set_={
                    "worker_id": base_stmt.excluded.worker_id,
                    "lease_epoch": DMNWorkerLeaseModel.lease_epoch + 1,
                    "acquired_at": base_stmt.excluded.acquired_at,
                    "expires_at": base_stmt.excluded.expires_at,
                },
                where=or_(
                    DMNWorkerLeaseModel.expires_at <= now_naive,
                    DMNWorkerLeaseModel.worker_id == worker_id,
                ),
            ).returning(DMNWorkerLeaseModel.lease_epoch)
            res = await session.execute(upsert_stmt)
            epoch = res.scalar_one_or_none()
            await session.commit()
            return int(epoch) if epoch is not None else None

    async def dmn_renew_lease(
        self,
        lease_key: str,
        worker_id: str,
        lease_epoch: int,
        ttl_seconds: float = 60.0,
    ) -> bool:
        now_utc = datetime.now(UTC)
        now_naive = _naive_utc(now_utc)
        exp_naive = _naive_utc(now_utc + timedelta(seconds=float(ttl_seconds)))
        assert now_naive is not None and exp_naive is not None
        async with self.session_factory() as session:
            res = await session.execute(
                update(DMNWorkerLeaseModel)
                .where(
                    DMNWorkerLeaseModel.lease_key == lease_key,
                    DMNWorkerLeaseModel.worker_id == worker_id,
                    DMNWorkerLeaseModel.lease_epoch == int(lease_epoch),
                    DMNWorkerLeaseModel.expires_at > now_naive,
                )
                .values(expires_at=exp_naive)
            )
            await session.commit()
            return bool(res.rowcount and res.rowcount == 1)

    async def dmn_release_lease(
        self,
        lease_key: str,
        worker_id: str,
        lease_epoch: int,
    ) -> bool:
        async with self.session_factory() as session:
            res = await session.execute(
                delete(DMNWorkerLeaseModel).where(
                    DMNWorkerLeaseModel.lease_key == lease_key,
                    DMNWorkerLeaseModel.worker_id == worker_id,
                    DMNWorkerLeaseModel.lease_epoch == int(lease_epoch),
                )
            )
            await session.commit()
            return bool(res.rowcount and res.rowcount == 1)

    # ── DMN Homeostatic Drives ─────────────────────────────────────────────

    @staticmethod
    def _clamp_drive(value: Any) -> float:
        try:
            num = float(0.0 if value is None else value)
        except (TypeError, ValueError):
            return 0.0
        if math.isnan(num):
            return 0.0
        if math.isinf(num):
            return 1.0 if num > 0 else 0.0
        return max(0.0, min(1.0, num))

    @staticmethod
    def _normalize_conflict_ids(raw: Any) -> list[str]:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw or "[]")
            except Exception:
                raw = []
        if not isinstance(raw, list):
            return []
        return [str(x) for x in raw if x is not None][-128:]

    @staticmethod
    def _normalize_goal_watermarks(raw: Any) -> dict[str, int]:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw or "{}")
            except Exception:
                raw = {}
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, int] = {}
        for k, v in raw.items():
            if k is None:
                continue
            try:
                cleaned[str(k)] = max(0, int(v))
            except (TypeError, ValueError):
                continue
        if len(cleaned) <= 64:
            return cleaned
        top = sorted(cleaned.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:64]
        return dict(top)

    def _parse_drive_dt(self, val: Any) -> datetime | None:
        if val is None:
            return None
        if isinstance(val, datetime):
            return self._aware_utc(val)
        try:
            parsed = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
        return self._aware_utc(parsed)

    def _normalize_drives_payload(
        self,
        tenant_id: str,
        payload: dict[str, Any],
        *,
        updated_at: datetime,
    ) -> dict[str, Any]:
        return {
            "tenant_id": str(tenant_id),
            "epistemic_uncertainty": self._clamp_drive(payload.get("epistemic_uncertainty")),
            "unconsolidated_load": self._clamp_drive(payload.get("unconsolidated_load")),
            "goal_urgency": self._clamp_drive(payload.get("goal_urgency")),
            "social_inhibition": self._clamp_drive(payload.get("social_inhibition")),
            "last_consolidated_seq": max(0, int(payload.get("last_consolidated_seq") or 0)),
            "open_goal_count": max(0, int(payload.get("open_goal_count") or 0)),
            "open_goals_anchor_at": self._parse_drive_dt(payload.get("open_goals_anchor_at")),
            "addressed_conflict_ids": self._normalize_conflict_ids(
                payload.get("addressed_conflict_ids")
            ),
            "prepared_goal_watermarks": self._normalize_goal_watermarks(
                payload.get("prepared_goal_watermarks")
            ),
            "updated_at": self._aware_utc(updated_at) or datetime.now(UTC),
        }

    def _dmn_drives_to_dict(self, row: DMNDrivesModel) -> dict[str, Any]:
        updated_at = self._aware_utc(row.updated_at) or datetime.now(UTC)
        return self._normalize_drives_payload(
            str(row.tenant_id),
            {
                "epistemic_uncertainty": row.epistemic_uncertainty,
                "unconsolidated_load": row.unconsolidated_load,
                "goal_urgency": row.goal_urgency,
                "social_inhibition": row.social_inhibition,
                "last_consolidated_seq": row.last_consolidated_seq,
                "open_goal_count": row.open_goal_count,
                "open_goals_anchor_at": row.open_goals_anchor_at,
                "addressed_conflict_ids": row.addressed_conflict_ids,
                "prepared_goal_watermarks": row.prepared_goal_watermarks,
            },
            updated_at=updated_at,
        )

    async def dmn_get_or_init_drives(self, tenant_id: str) -> dict[str, Any]:
        now_naive = _naive_utc(datetime.now(UTC))
        async with self.session_factory() as session:
            stmt = (
                pg_insert(DMNDrivesModel)
                .values(
                    tenant_id=tenant_id,
                    epistemic_uncertainty=0.0,
                    unconsolidated_load=0.0,
                    goal_urgency=0.0,
                    social_inhibition=0.0,
                    last_consolidated_seq=0,
                    open_goal_count=0,
                    open_goals_anchor_at=None,
                    addressed_conflict_ids=[],
                    prepared_goal_watermarks={},
                    updated_at=now_naive,
                )
                .on_conflict_do_nothing(index_elements=[DMNDrivesModel.tenant_id])
            )
            await session.execute(stmt)
            await session.commit()
            res = await session.execute(
                select(DMNDrivesModel).where(DMNDrivesModel.tenant_id == tenant_id)
            )
            row = res.scalar_one()
            return self._dmn_drives_to_dict(row)

    async def dmn_apply_drive_mutation(
        self,
        tenant_id: str,
        mutator_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        now_naive = _naive_utc(datetime.now(UTC))
        async with self.session_factory() as session:
            await session.execute(
                pg_insert(DMNDrivesModel)
                .values(
                    tenant_id=tenant_id,
                    epistemic_uncertainty=0.0,
                    unconsolidated_load=0.0,
                    goal_urgency=0.0,
                    social_inhibition=0.0,
                    last_consolidated_seq=0,
                    open_goal_count=0,
                    open_goals_anchor_at=None,
                    addressed_conflict_ids=[],
                    prepared_goal_watermarks={},
                    updated_at=now_naive,
                )
                .on_conflict_do_nothing(index_elements=[DMNDrivesModel.tenant_id])
            )
            res = await session.execute(
                select(DMNDrivesModel)
                .where(DMNDrivesModel.tenant_id == tenant_id)
                .with_for_update()
            )
            row = res.scalar_one()
            current = self._dmn_drives_to_dict(row)
            prev_updated_at = current["updated_at"]
            mutator_input = {
                **current,
                "addressed_conflict_ids": list(current["addressed_conflict_ids"]),
                "prepared_goal_watermarks": dict(current["prepared_goal_watermarks"]),
            }
            updated = mutator_fn(mutator_input)
            if updated is None:
                updated = mutator_input
            raw_updated_at = updated.get("updated_at")
            if raw_updated_at is None or raw_updated_at is prev_updated_at:
                resolved_updated_at = datetime.now(UTC)
            else:
                resolved_updated_at = self._parse_drive_dt(raw_updated_at) or datetime.now(UTC)
            merged = {**current, **updated}
            normalized = self._normalize_drives_payload(
                tenant_id,
                merged,
                updated_at=resolved_updated_at,
            )

            row.epistemic_uncertainty = normalized["epistemic_uncertainty"]
            row.unconsolidated_load = normalized["unconsolidated_load"]
            row.goal_urgency = normalized["goal_urgency"]
            row.social_inhibition = normalized["social_inhibition"]
            row.last_consolidated_seq = normalized["last_consolidated_seq"]
            row.open_goal_count = normalized["open_goal_count"]
            row.open_goals_anchor_at = _naive_utc(normalized["open_goals_anchor_at"])
            row.addressed_conflict_ids = normalized["addressed_conflict_ids"]
            row.prepared_goal_watermarks = normalized["prepared_goal_watermarks"]
            row.updated_at = _naive_utc(normalized["updated_at"]) or now_naive

            await session.commit()
            await session.refresh(row)
            return self._dmn_drives_to_dict(row)

    async def dmn_list_known_tenants(self, limit: int = 100) -> list[str]:
        if limit <= 0:
            return []
        async with self.session_factory() as session:
            state_q = select(DMNStateModel.tenant_id).where(
                DMNStateModel.write_seq > DMNStateModel.last_explored_seq
            )
            drives_q = select(DMNDrivesModel.tenant_id).where(
                or_(
                    DMNDrivesModel.open_goal_count > 0,
                    DMNDrivesModel.epistemic_uncertainty > 0.05,
                    DMNDrivesModel.unconsolidated_load > 0.05,
                    DMNDrivesModel.goal_urgency > 0.05,
                )
            )
            union_sq = state_q.union(drives_q).subquery()
            stmt = (
                select(union_sq.c.tenant_id).order_by(union_sq.c.tenant_id.asc()).limit(int(limit))
            )
            res = await session.execute(stmt)
            return [str(t) for t in res.scalars().all()]
