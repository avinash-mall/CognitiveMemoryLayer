"""Semantic fact store with versioning and schema alignment."""

import contextlib
import json
from datetime import UTC, datetime
from typing import Any
from typing import cast as typing_cast
from uuid import UUID, uuid4

from sqlalchemy import String, and_, cast, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ...storage.models import SemanticFactModel
from ...storage.utils import naive_utc
from .schemas import DEFAULT_FACT_SCHEMAS, FactCategory, FactSchema, SemanticFact


def _norm_utc(dt: datetime) -> datetime:
    """Normalize a datetime to UTC-aware for safe chronological comparison."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _already_ended(valid_to: datetime | None) -> bool:
    """Whether a stated validity end has already passed.

    A fact can arrive already over — "I was vegetarian until June 2024" — and then
    ``is_current`` and the reader's ``valid_to`` filter have to agree: a fact filtered
    out of reads while still flagged current would block its own successor.
    """
    end = naive_utc(valid_to) if valid_to else None
    now = naive_utc(datetime.now(UTC))
    return end is not None and now is not None and end <= now


def _extract_fact_qualifiers(tags: list[str] | None) -> tuple[str | None, str | None, bool]:
    """Extract ``(scope, axis, explicit_composes)`` qualifiers from fact ``context_tags``."""
    scope: str | None = None
    axis: str | None = None
    explicit_composes = False
    for raw_tag in tags or []:
        t_low = str(raw_tag or "").strip().lower()
        if t_low.startswith("scope:") and scope is None:
            val = t_low[6:].strip()
            if val:
                scope = val
        elif t_low.startswith("axis:") and axis is None:
            val = t_low[5:].strip()
            if val:
                axis = val
        elif t_low == "relation:composes":
            explicit_composes = True
    return scope, axis, explicit_composes


def _append_unique_tag(tags: list[str] | None, tag: str) -> list[str]:
    out = [str(t) for t in (tags or []) if t]
    if tag not in out:
        out.append(tag)
    return out


class SemanticFactStore:
    """
    Stores and manages semantic facts.
    Handles versioning, temporal validity, and schema alignment.
    """

    def __init__(
        self,
        session_factory: Any,
        schemas: dict[str, FactSchema] | None = None,
        *,
        invalidation_fence: Any | None = None,
    ):
        self.session_factory = session_factory
        self.schemas = schemas or DEFAULT_FACT_SCHEMAS
        self.invalidation_fence = invalidation_fence

    async def upsert_fact(
        self,
        tenant_id: str,
        key: str,
        value: Any,
        confidence: float = 0.8,
        evidence_ids: list[str] | None = None,
        valid_from: datetime | None = None,
        context_tags: list[str] | None = None,
        valid_to: datetime | None = None,
        *,
        write_generation: int | None = None,
        plan_generation: int | None = None,
    ) -> SemanticFact:
        """Insert or update a semantic fact with typed-triple scoping and retirement."""
        if self.invalidation_fence is not None:
            from ...forgetting.invalidation_fence import extract_generation_tags

            tag_wgen, tag_pgen = extract_generation_tags(context_tags)
            eff_wgen = write_generation if write_generation is not None else tag_wgen
            eff_pgen = plan_generation if plan_generation is not None else tag_pgen
            if eff_wgen is not None or eff_pgen is not None:
                allowed, receipt = self.invalidation_fence.validate_write(
                    tenant_id,
                    key,
                    write_generation=eff_wgen,
                    plan_generation=eff_pgen,
                    operation="upsert_fact",
                )
                if not allowed and receipt is not None:
                    raise receipt.as_error()
        async with self.session_factory() as session:
            category, predicate = self._parse_key(key)
            schema = self._get_schema(key)
            current_rows = await self._get_existing_facts(session, tenant_id, key)
            in_scope, in_axis, in_composes = _extract_fact_qualifiers(context_tags)

            matched: SemanticFactModel | None = None
            for row in current_rows:
                ex_scope, ex_axis, _ = _extract_fact_qualifiers(
                    typing_cast("list[str] | None", getattr(row, "context_tags", None))
                )
                if (not in_composes or in_axis is not None) and (ex_scope, ex_axis) == (
                    in_scope,
                    in_axis,
                ):
                    matched = row
                    break
                elif in_composes and in_axis is None and (ex_scope, ex_axis) == (in_scope, None):
                    if self._model_to_fact(row).value == value:
                        matched = row
                        break

            if matched is not None:
                return await self._update_fact(
                    session,
                    matched,
                    value,
                    confidence,
                    evidence_ids,
                    schema,
                    valid_from,
                    valid_to,
                    context_tags=context_tags,
                )

            new_tags = list(context_tags or [])
            if current_rows:
                same_scope_sibling = any(
                    _extract_fact_qualifiers(
                        typing_cast("list[str] | None", getattr(sib, "context_tags", None))
                    )[0]
                    == in_scope
                    for sib in current_rows
                )
                rel_tag = (
                    "relation:composes"
                    if (same_scope_sibling or in_composes)
                    else "relation:scoped_parallel"
                )
                for sib in current_rows:
                    sib_tags = _append_unique_tag(
                        typing_cast("list[str] | None", getattr(sib, "context_tags", None)),
                        rel_tag,
                    )
                    setattr(sib, "context_tags", sib_tags)
                await session.flush()
                new_tags = _append_unique_tag(new_tags, rel_tag)

            return await self._create_fact(
                session,
                tenant_id,
                key,
                category,
                predicate,
                value,
                confidence,
                evidence_ids,
                valid_from,
                new_tags,
                valid_to,
            )

    async def get_fact(
        self,
        tenant_id: str,
        key: str,
        include_historical: bool = False,
        *,
        scope: str | None = None,
    ) -> SemanticFact | None:
        """Get a fact by key (optionally filtered to a ``scope:<value>`` tag). Holistic: tenant-only."""
        scope_tag: str | None = None
        if scope is not None and scope.strip():
            s_low = scope.strip().lower()
            scope_tag = s_low if s_low.startswith("scope:") else f"scope:{s_low}"

        async with self.session_factory() as session:
            q = select(SemanticFactModel).where(
                and_(
                    SemanticFactModel.tenant_id == tenant_id,
                    SemanticFactModel.key == key,
                )
            )
            if not include_historical:
                now = datetime.now(UTC).replace(tzinfo=None)
                q = q.where(
                    and_(
                        SemanticFactModel.is_current.is_(True),
                        or_(
                            SemanticFactModel.valid_to.is_(None),
                            typing_cast("Any", SemanticFactModel.valid_to) >= now,
                        ),
                    )
                )
            q = q.order_by(SemanticFactModel.version.desc(), SemanticFactModel.updated_at.desc())
            if scope_tag is None:
                q = q.limit(1)
                result = await session.execute(q)
                model = result.scalar_one_or_none()
                return self._model_to_fact(model) if model else None

            result = await session.execute(q)
            for row in result.scalars().all():
                row_tags = [str(t).strip().lower() for t in (row.context_tags or [])]
                if scope_tag in row_tags:
                    return self._model_to_fact(row)
            return None

    async def get_facts_by_category(
        self,
        tenant_id: str,
        category: FactCategory,
        current_only: bool = True,
        limit: int = 50,
    ) -> list[SemanticFact]:
        """Get facts in a category. Holistic: tenant-only."""
        async with self.session_factory() as session:
            q = select(SemanticFactModel).where(
                and_(
                    SemanticFactModel.tenant_id == tenant_id,
                    SemanticFactModel.category == category.value,
                )
            )
            if current_only:
                q = q.where(SemanticFactModel.is_current.is_(True))
                now = datetime.now(UTC).replace(tzinfo=None)
                q = q.where(
                    or_(
                        SemanticFactModel.valid_to.is_(None),
                        typing_cast("Any", SemanticFactModel.valid_to) >= now,
                    )
                )
            q = q.order_by(
                SemanticFactModel.confidence.desc(),
                SemanticFactModel.updated_at.desc(),
            ).limit(limit)
            result = await session.execute(q)
            rows = result.scalars().all()
            return [self._model_to_fact(r) for r in rows]

    async def get_facts_by_categories(
        self,
        tenant_id: str,
        categories: list[FactCategory],
        current_only: bool = True,
        limit: int = 200,
    ) -> list[SemanticFact]:
        """Get facts across multiple categories in a single query.

        Uses ``WHERE category IN (...)`` to avoid one query per category on
        the hot retrieval path.
        """
        if not categories:
            return []

        category_values = list(dict.fromkeys(c.value for c in categories))
        async with self.session_factory() as session:
            q = select(SemanticFactModel).where(
                and_(
                    SemanticFactModel.tenant_id == tenant_id,
                    SemanticFactModel.category.in_(category_values),
                )
            )
            if current_only:
                q = q.where(SemanticFactModel.is_current.is_(True))
                now = datetime.now(UTC).replace(tzinfo=None)
                q = q.where(
                    or_(
                        SemanticFactModel.valid_to.is_(None),
                        typing_cast("Any", SemanticFactModel.valid_to) >= now,
                    )
                )
            q = q.order_by(
                SemanticFactModel.confidence.desc(),
                SemanticFactModel.updated_at.desc(),
            ).limit(limit)
            result = await session.execute(q)
            rows = result.scalars().all()
            return [self._model_to_fact(r) for r in rows]

    async def get_tenant_profile(self, tenant_id: str) -> dict[str, Any]:
        """Get complete profile as structured dict by category. Holistic: tenant-only."""
        profile: dict[str, Any] = {}
        for category in FactCategory:
            facts = await self.get_facts_by_category(tenant_id, category)
            if facts:
                profile[category.value] = {f.predicate: f.value for f in facts}
        return profile

    async def search_facts(
        self,
        tenant_id: str,
        query: str,
        limit: int = 20,
        namespace: str | None = None,
        include_superseded: bool = False,
    ) -> list[SemanticFact]:
        """Search facts by tokenized keywords + phrase match across key, subject, predicate, value."""
        import re as _re

        _stop = {
            "the",
            "and",
            "for",
            "that",
            "this",
            "with",
            "from",
            "what",
            "when",
            "where",
            "which",
            "who",
            "whom",
            "whose",
            "why",
            "how",
            "did",
            "does",
            "are",
            "was",
            "were",
            "have",
            "has",
            "had",
            "will",
            "would",
            "could",
            "should",
            "can",
            "about",
            "into",
            "your",
            "their",
            "his",
            "her",
            "user",
        }
        tokens = [
            tok
            for tok in _re.findall(r"[a-zA-Z0-9_]{3,}", (query or "").lower())
            if tok not in _stop
        ][:8]

        clauses = [
            SemanticFactModel.key.ilike(f"%{query}%"),
            SemanticFactModel.subject.ilike(f"%{query}%"),
            cast(SemanticFactModel.value, String).ilike(f"%{query}%"),
        ]
        for tok in tokens:
            clauses.extend(
                [
                    SemanticFactModel.key.ilike(f"%{tok}%"),
                    SemanticFactModel.subject.ilike(f"%{tok}%"),
                    SemanticFactModel.predicate.ilike(f"%{tok}%"),
                    cast(SemanticFactModel.value, String).ilike(f"%{tok}%"),
                ]
            )

        fetch_limit = max(limit, min(limit * 3, 60)) if tokens else limit
        if namespace:
            fetch_limit = max(fetch_limit, limit * 4, 80)
        now = datetime.now(UTC).replace(tzinfo=None)
        where_clauses = [
            SemanticFactModel.tenant_id == tenant_id,
            or_(*clauses),
        ]
        if not include_superseded:
            where_clauses.extend(
                [
                    SemanticFactModel.is_current.is_(True),
                    or_(
                        SemanticFactModel.valid_to.is_(None),
                        typing_cast("Any", SemanticFactModel.valid_to) >= now,
                    ),
                ]
            )
            order_cols: tuple[Any, ...] = (
                SemanticFactModel.confidence.desc(),
                SemanticFactModel.updated_at.desc(),
            )
        else:
            order_cols = (
                SemanticFactModel.is_current.desc(),
                SemanticFactModel.updated_at.desc(),
            )
        async with self.session_factory() as session:
            q = (
                select(SemanticFactModel)
                .where(and_(*where_clauses))
                .order_by(*order_cols)
                .limit(fetch_limit)
            )
            result = await session.execute(q)
            rows = result.scalars().all()
            facts = [self._model_to_fact(r) for r in rows]

        if namespace:
            ns_tag = f"ns:{namespace}"
            facts = [
                f
                for f in facts
                if not f.context_tags
                or ns_tag in f.context_tags
                or not any(str(t).startswith("ns:") for t in f.context_tags)
            ]

        if len(facts) > 1 and tokens:
            q_low = (query or "").lower().strip()

            def _fact_match_score(f: SemanticFact) -> tuple[float, int, float]:
                blob = f"{f.key} {f.subject} {f.predicate} {f.value}".lower()
                exact = 1.0 if q_low and q_low in blob else 0.0
                hits = sum(1 for t in tokens if t in blob)
                coverage = hits / len(tokens)
                curr_rank = 1 if f.is_current else 0
                return (exact + coverage, curr_rank, float(f.confidence or 0.5))

            facts.sort(key=_fact_match_score, reverse=True)

        return facts[:limit]

    async def search_facts_batch(
        self,
        tenant_id: str,
        entity_names: list[str],
        limit_per_entity: int = 5,
    ) -> dict[str, list[SemanticFact]]:
        """Fetch facts for multiple entities in one query (exact subject match).

        Uses ``subject IN (entity_names)`` instead of the ILIKE text search
        that :meth:`search_facts` performs.  This is more precise and faster
        for the multi-hop use case where we want facts *about* specific
        PPR-ranked entities.

        Returns a mapping ``entity_name -> list[SemanticFact]``, at most
        *limit_per_entity* per entity, ordered by confidence descending.
        Entities with no matching facts are absent from the dict.
        """
        if not entity_names:
            return {}

        from sqlalchemy import func

        lower_to_orig = {e.strip().lower(): e for e in entity_names if e and e.strip()}
        if not lower_to_orig:
            return {}
        now = datetime.now(UTC).replace(tzinfo=None)

        async with self.session_factory() as session:
            q = (
                select(SemanticFactModel)
                .where(
                    and_(
                        SemanticFactModel.tenant_id == tenant_id,
                        SemanticFactModel.is_current.is_(True),
                        or_(
                            SemanticFactModel.valid_to.is_(None),
                            typing_cast("Any", SemanticFactModel.valid_to) >= now,
                        ),
                        func.lower(SemanticFactModel.subject).in_(list(lower_to_orig.keys())),
                    )
                )
                .order_by(
                    SemanticFactModel.confidence.desc(),
                    SemanticFactModel.updated_at.desc(),
                )
                .limit(len(entity_names) * limit_per_entity)
            )
            result = await session.execute(q)
            rows = result.scalars().all()

        # Group by requested entity name (case-insensitive) and cap per entity
        grouped: dict[str, list[SemanticFact]] = {}
        for row in rows:
            fact = self._model_to_fact(row)
            key_name = lower_to_orig.get((fact.subject or "").lower(), fact.subject)
            bucket = grouped.setdefault(key_name, [])
            if len(bucket) < limit_per_entity:
                bucket.append(fact)
        return grouped

    async def get_fact_lineage(
        self,
        tenant_id: str,
        *,
        key: str | None = None,
        fact_id: str | None = None,
    ) -> list[dict]:
        """Return the full supersession chain for a fact.

        Walks backwards from the most recent version through ``supersedes_id``
        links, then reverses the list so the oldest ancestor comes first.

        Returns a list of dicts ordered from oldest to newest:
        [{"fact_id": ..., "key": ..., "value": ..., "supersedes_id": ..., "created_at": ...}, ...]
        """
        if not key and not fact_id:
            return []

        async with self.session_factory() as session:
            query = select(SemanticFactModel).where(SemanticFactModel.tenant_id == tenant_id)
            if fact_id:
                query = query.where(SemanticFactModel.id == fact_id)
            elif key:
                query = query.where(SemanticFactModel.key == key)

            result = await session.execute(
                query.order_by(SemanticFactModel.created_at.desc()).limit(1)
            )
            current = result.scalar_one_or_none()
            if current is None:
                return []

            chain: list[dict] = []
            visited: set[str] = set()
            while current is not None and str(current.id) not in visited:
                visited.add(str(current.id))
                chain.append(
                    {
                        "fact_id": str(current.id),
                        "key": typing_cast("str", current.key),
                        "value": current.value,
                        "supersedes_id": (
                            str(current.supersedes_id) if current.supersedes_id else None
                        ),
                        "created_at": (
                            current.created_at.isoformat() if current.created_at else None
                        ),
                        "is_current": typing_cast("bool", current.is_current),
                        "version": typing_cast("int", current.version),
                    }
                )
                if not current.supersedes_id:
                    break
                result = await session.execute(
                    select(SemanticFactModel).where(SemanticFactModel.id == current.supersedes_id)
                )
                current = result.scalar_one_or_none()

            chain.reverse()
            return chain

    async def get_superseded_chain(
        self,
        tenant_id: str,
        fact_id: str,
    ) -> list[dict]:
        """Return all facts that were superseded by the given fact (forward chain).

        Starting from *fact_id*, walks forward by finding the fact whose
        ``supersedes_id`` equals the current id, repeating until no successor
        is found.
        """
        async with self.session_factory() as session:
            chain: list[dict] = []
            visited: set[str] = set()

            current_id = fact_id
            while current_id and current_id not in visited:
                visited.add(current_id)
                result = await session.execute(
                    select(SemanticFactModel).where(
                        and_(
                            SemanticFactModel.tenant_id == tenant_id,
                            SemanticFactModel.supersedes_id == current_id,
                        )
                    )
                )
                successor = result.scalar_one_or_none()
                if successor is None:
                    break
                chain.append(
                    {
                        "fact_id": str(successor.id),
                        "key": typing_cast("str", successor.key),
                        "value": successor.value,
                        "supersedes_id": (
                            str(successor.supersedes_id) if successor.supersedes_id else None
                        ),
                        "created_at": (
                            successor.created_at.isoformat() if successor.created_at else None
                        ),
                        "is_current": typing_cast("bool", successor.is_current),
                        "version": typing_cast("int", successor.version),
                    }
                )
                current_id = str(successor.id)

            return chain

    async def invalidate_fact(
        self,
        tenant_id: str,
        key: str,
        reason: str = "superseded",
    ) -> bool:
        """Mark a fact as no longer current. Holistic: tenant-only."""
        async with self.session_factory() as session:
            now = naive_utc(datetime.now(UTC))
            stmt = (
                update(SemanticFactModel)
                .where(
                    and_(
                        SemanticFactModel.tenant_id == tenant_id,
                        SemanticFactModel.key == key,
                        SemanticFactModel.is_current.is_(True),
                    )
                )
                .values(is_current=False, valid_to=now)
            )
            result = await session.execute(stmt)
            await session.commit()
            if self.invalidation_fence is not None:
                self.invalidation_fence.bump_invalidation(tenant_id, key, reason=reason)
            return result.rowcount > 0

    async def propagate_tombstones(
        self,
        tenant_id: str,
        forgotten_ids: list[str],
        action: str = "delete",
    ) -> int:
        """Propagate forgotten/invalidated episode tombstones to semantic facts."""
        forgotten_set = {str(fid) for fid in forgotten_ids if fid}
        if not forgotten_set:
            return 0
        async with self.session_factory() as session:
            q = select(SemanticFactModel).where(
                and_(
                    SemanticFactModel.tenant_id == tenant_id,
                    SemanticFactModel.is_current.is_(True),
                    SemanticFactModel.evidence_ids.overlap(list(forgotten_set)),
                )
            )
            result = await session.execute(q)
            facts = result.scalars().all()
            if not facts:
                return 0

            now = naive_utc(datetime.now(UTC))
            affected = 0
            for fact in facts:
                orig_ev = [str(x) for x in (fact.evidence_ids or []) if x]
                remaining_ev = [x for x in orig_ev if x not in forgotten_set]
                if len(remaining_ev) == len(orig_ev):
                    continue
                orphan_ratio = (
                    1.0
                    if not remaining_ev
                    else (len(orig_ev) - len(remaining_ev)) / max(1, len(orig_ev))
                )
                if not remaining_ev and action in ("delete", "incorrect"):
                    fact.is_current = False
                    fact.valid_to = now
                    fact.evidence_ids = []
                    fact.evidence_count = 0
                    fact.updated_at = now
                    if self.invalidation_fence is not None:
                        self.invalidation_fence.bump_invalidation(
                            tenant_id,
                            str(fact.key),
                            reason=f"tombstone:{action}",
                        )
                else:
                    fact.evidence_ids = remaining_ev
                    fact.evidence_count = len(remaining_ev)
                    fact.confidence = round(
                        float(fact.confidence or 0.0)
                        * (0.5 if not remaining_ev else (1.0 - 0.5 * orphan_ratio)),
                        4,
                    )
                    tags = [
                        str(t)
                        for t in (fact.context_tags or [])
                        if not str(t).startswith("tombstone:ratio:")
                        and str(t) != "tombstone:orphaned"
                    ]
                    tags.append("tombstone:orphaned")
                    tags.append(f"tombstone:ratio:{orphan_ratio:.2f}")
                    fact.context_tags = tags
                    fact.updated_at = now
                affected += 1

            if affected:
                await session.commit()
            return affected

    async def _get_existing_facts(
        self,
        session: AsyncSession,
        tenant_id: str,
        key: str,
    ) -> list[SemanticFactModel]:
        """Get all existing current facts for *(tenant_id, key)* ordered newest first."""
        q = (
            select(SemanticFactModel)
            .where(
                and_(
                    SemanticFactModel.tenant_id == tenant_id,
                    SemanticFactModel.key == key,
                    SemanticFactModel.is_current.is_(True),
                )
            )
            .order_by(SemanticFactModel.version.desc(), SemanticFactModel.updated_at.desc())
        )
        result = await session.execute(q)
        return list(result.scalars().all())

    async def _get_existing_fact(
        self,
        session: AsyncSession,
        tenant_id: str,
        key: str,
    ) -> SemanticFactModel | None:
        """Get highest-version existing current fact as the ORM model."""
        rows = await self._get_existing_facts(session, tenant_id, key)
        return rows[0] if rows else None

    async def _update_fact(
        self,
        session: AsyncSession,
        existing_model: SemanticFactModel,
        new_value: Any,
        confidence: float,
        evidence_ids: list[str] | None,
        schema: FactSchema | None,
        valid_from: datetime | None,
        valid_to: datetime | None = None,
        context_tags: list[str] | None = None,
    ) -> SemanticFact:
        """Update existing fact (reinforce or new version).

        Receives the ORM model directly to avoid a redundant DB round-trip (LOW-10).
        """
        model = existing_model
        existing = self._model_to_fact(model)

        # A multi-valued schema accumulates rather than supersedes. Without this the one
        # schema declared multi_valued (user:preference:cuisine) lost "Italian" the
        # moment the user also said "Thai" — the `schema` argument was accepted here and
        # never read.
        if schema is not None and schema.multi_valued and existing.value != new_value:
            merged = list(existing.value) if isinstance(existing.value, list) else [existing.value]
            incoming = new_value if isinstance(new_value, list) else [new_value]
            for item in incoming:
                if item not in merged:
                    merged.append(item)
            # Equal means the incoming values were already known — fall through to the
            # reinforcement branch below rather than writing a new version.
            new_value = merged if merged != existing.value else existing.value

        if existing.value == new_value:
            setattr(
                model,
                "confidence",
                min(1.0, typing_cast("float", model.confidence) + 0.1),
            )
            setattr(
                model,
                "evidence_count",
                typing_cast("int", model.evidence_count) + 1,
            )
            setattr(
                model,
                "evidence_ids",
                list(typing_cast("list", model.evidence_ids) or []) + (evidence_ids or []),
            )
            # A restatement that now carries an end date closes the interval — "I'm
            # vegetarian" then "I was vegetarian until June" is the same value with new
            # temporal information, so it must not be treated as pure reinforcement.
            if valid_to is not None:
                setattr(model, "valid_to", naive_utc(valid_to))
                if _already_ended(valid_to):
                    setattr(model, "is_current", False)
            setattr(model, "updated_at", naive_utc(datetime.now(UTC)))
            await session.commit()
            await session.refresh(model)
            return self._model_to_fact(model)
        else:
            value_type = "str" if new_value is None else type(new_value).__name__.lower()
            effective_tags = (
                list(context_tags)
                if context_tags is not None
                else [str(t) for t in existing.context_tags if not str(t).startswith("retirement:")]
            )
            if (
                valid_from is not None
                and existing.valid_from is not None
                and _norm_utc(valid_from) < _norm_utc(existing.valid_from)
            ):
                # Out-of-order historical backfill: preserve existing current fact untouched
                older_fact = SemanticFact(
                    id=str(uuid4()),
                    tenant_id=existing.tenant_id,
                    context_tags=effective_tags,
                    category=existing.category,
                    key=existing.key,
                    subject=existing.subject,
                    predicate=existing.predicate,
                    value=new_value,
                    value_type=value_type,
                    confidence=confidence,
                    evidence_count=1,
                    evidence_ids=evidence_ids or [],
                    valid_from=naive_utc(valid_from),
                    valid_to=naive_utc(existing.valid_from),
                    is_current=False,
                    version=1,
                    supersedes_id=None,
                )
                await self._insert_fact(session, older_fact)
                return older_fact

            # Chronological progression: distinguish warranted time-expiry vs contradiction
            eff_valid_from_dt = valid_from or datetime.now(UTC)
            eff_valid_from = naive_utc(eff_valid_from_dt)
            prior_tags = list(existing.context_tags or [])
            setattr(model, "is_current", False)
            if existing.valid_to is not None and _norm_utc(existing.valid_to) <= _norm_utc(
                eff_valid_from_dt
            ):
                setattr(
                    model, "context_tags", _append_unique_tag(prior_tags, "retirement:time_expired")
                )
                new_tags = _append_unique_tag(effective_tags, "retirement:time_warranted")
            else:
                setattr(model, "valid_to", eff_valid_from)
                setattr(
                    model,
                    "context_tags",
                    _append_unique_tag(prior_tags, "retirement:contradiction"),
                )
                new_tags = effective_tags
            await session.flush()
            new_fact = SemanticFact(
                id=str(uuid4()),
                tenant_id=existing.tenant_id,
                context_tags=new_tags,
                category=existing.category,
                key=existing.key,
                subject=existing.subject,
                predicate=existing.predicate,
                value=new_value,
                value_type=value_type,
                confidence=confidence,
                evidence_count=1,
                evidence_ids=evidence_ids or [],
                valid_from=eff_valid_from,
                valid_to=naive_utc(valid_to) if valid_to else None,
                is_current=not _already_ended(valid_to),
                version=existing.version + 1,
                supersedes_id=existing.id,
            )
            await self._insert_fact(session, new_fact)
            return new_fact

    async def _create_fact(
        self,
        session: AsyncSession,
        tenant_id: str,
        key: str,
        category: FactCategory,
        predicate: str,
        value: Any,
        confidence: float,
        evidence_ids: list[str] | None,
        valid_from: datetime | None,
        context_tags: list[str],
        valid_to: datetime | None = None,
    ) -> SemanticFact:
        """Create new fact."""
        value_type = "str" if value is None else type(value).__name__.lower()
        parsed_subject = "user"
        if ":" in (key or ""):
            prefix = key.split(":", 1)[0].strip()
            if prefix:
                parsed_subject = prefix
        fact = SemanticFact(
            id=str(uuid4()),
            tenant_id=tenant_id,
            context_tags=context_tags,
            category=category,
            key=key,
            subject=parsed_subject,
            predicate=predicate,
            value=value,
            value_type=value_type,
            confidence=confidence,
            evidence_count=1,
            evidence_ids=evidence_ids or [],
            valid_from=naive_utc(valid_from or datetime.now(UTC)),
            valid_to=naive_utc(valid_to) if valid_to else None,
            # A fact stated as already over ("I was vegetarian until 2024") is history
            # the moment it is written; the reader's valid_to filter would hide it, but
            # is_current is what supersession and the fact prong key off.
            is_current=not _already_ended(valid_to),
            version=1,
        )
        await self._insert_fact(session, fact)
        return fact

    async def _insert_fact(self, session: AsyncSession, fact: SemanticFact) -> None:
        """Insert fact row."""
        payload = fact.value
        if not isinstance(payload, (str, int, float, bool, type(None))):
            payload = json.loads(json.dumps(payload, default=str))
        model = SemanticFactModel(
            id=UUID(fact.id),
            tenant_id=fact.tenant_id,
            context_tags=fact.context_tags or [],
            category=fact.category.value,
            key=fact.key,
            subject=fact.subject,
            predicate=fact.predicate,
            value=payload,
            value_type=fact.value_type,
            confidence=fact.confidence,
            evidence_count=fact.evidence_count,
            evidence_ids=fact.evidence_ids,
            valid_from=naive_utc(fact.valid_from),
            valid_to=naive_utc(fact.valid_to),
            is_current=fact.is_current,
            created_at=naive_utc(fact.created_at),
            updated_at=naive_utc(fact.updated_at),
            version=fact.version,
            supersedes_id=UUID(fact.supersedes_id) if fact.supersedes_id else None,
        )
        session.add(model)
        await session.commit()

    def _parse_key(self, key: str) -> tuple:
        """Parse key into category and predicate."""
        parts = key.split(":")
        if len(parts) >= 3:
            try:
                category = FactCategory(parts[1])
            except ValueError:
                category = FactCategory.CUSTOM
            predicate = ":".join(parts[2:])
        else:
            category = FactCategory.CUSTOM
            predicate = key
        return category, predicate

    def _get_schema(self, key: str) -> FactSchema | None:
        """Get schema for a key."""
        if key in self.schemas:
            return self.schemas[key]
        for pattern, schema in self.schemas.items():
            if "*" in pattern:
                prefix = pattern.split("*")[0]
                if key.startswith(prefix):
                    return schema
        return None

    def _model_to_fact(self, model: SemanticFactModel) -> SemanticFact:
        """Convert ORM model to SemanticFact."""
        val = model.value
        if isinstance(val, str) and val.strip().startswith(("{", "[")):
            with contextlib.suppress(json.JSONDecodeError):
                val = json.loads(val)
        context_tags = getattr(model, "context_tags", None) or []
        return SemanticFact(
            id=str(model.id),
            tenant_id=typing_cast("str", model.tenant_id),
            context_tags=list(context_tags),
            category=FactCategory(typing_cast("str", model.category)),
            key=typing_cast("str", model.key),
            subject=typing_cast("str", model.subject),
            predicate=typing_cast("str", model.predicate),
            value=val,
            value_type=typing_cast("str", model.value_type),
            confidence=typing_cast("float", model.confidence),
            evidence_count=typing_cast("int", model.evidence_count),
            evidence_ids=list(typing_cast("list", model.evidence_ids) or []),
            valid_from=typing_cast("datetime | None", model.valid_from),
            valid_to=typing_cast("datetime | None", model.valid_to),
            is_current=typing_cast("bool", model.is_current),
            created_at=typing_cast("datetime", model.created_at),
            updated_at=typing_cast("datetime", model.updated_at),
            version=typing_cast("int", model.version),
            supersedes_id=str(model.supersedes_id) if model.supersedes_id else None,
        )
