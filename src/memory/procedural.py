"""Basal Ganglia & Cerebellar Procedural Skill Memory ("Knowing How").

Compiles repeated agent action-outcome trajectories, tool workflows, and user
corrections into reusable ``ProceduralSkill`` playbooks stored in Postgres or SQLite,
with synaptic weights modulated by Dopaminergic Reward Prediction Error (RPE).
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..core.enums import MemoryType
from ..utils.similarity import cosine_similarity, jaccard, word_set

_NEGATIVE_RPE_RE = re.compile(
    r"\b(?:gotcha|fail(?:ure|ed)?|error|readonly|read-only|disabled|blocked|forbidden)\b",
    re.IGNORECASE,
)
_NEG_POLARITY_TOKENS: frozenset[str] = frozenset(
    {
        "never",
        "not",
        "dont",
        "do_not",
        "avoid",
        "forbid",
        "forbids",
        "forbidden",
        "prohibit",
        "prohibits",
        "prohibited",
        "disable",
        "disabled",
        "off",
        "skip",
        "no",
    }
)
_STEP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "and",
        "or",
        "then",
        "if",
        "when",
        "once",
        "always",
        "do",
        "is",
        "are",
        "be",
        "that",
        "this",
        "it",
        "by",
        "from",
        "as",
        "at",
        "only",
    }
)
_CORE_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "retry",
        "retries",
        "retrying",
        "cache",
        "caches",
        "cached",
        "caching",
        "fallback",
        "batch",
        "lock",
        "locks",
        "migrate",
        "deploy",
        "delete",
        "overwrite",
        "ignore",
        "silence",
        "suppress",
        "trust",
        "promote",
        "merge",
        "skip",
        "abort",
        "mark",
        "log",
        "fail",
    }
)
_CONTRA_PAIR_PREFIX = "[contra_pair:"
_EVENT_REF_PREFIX = "[event_ref:"
_ORIGIN_IDS_PREFIX = "[origin_ids:"
_ORIGIN_UNVERIFIED_TAG = "[origin_unverified]"


def _tokenize_prescription(clause: str) -> tuple[bool, frozenset[str]]:
    norm = (
        (clause or "")
        .lower()
        .replace("don't", "dont")
        .replace("don\u2019t", "dont")
        .replace("do not", "do_not")
    )
    toks = word_set(norm)
    has_neg = bool(toks & _NEG_POLARITY_TOKENS)
    content = toks - _NEG_POLARITY_TOKENS - _STEP_STOPWORDS
    return has_neg, content


def _detect_prescription_conflict(
    existing_steps: list[str],
    existing_pitfalls: list[str],
    incoming_steps: list[str],
    incoming_pitfalls: list[str],
) -> str | None:
    """Detect opposing prescriptions or step-vs-pitfall collisions linearly."""
    ex_step_toks = [_tokenize_prescription(s) for s in existing_steps if s]
    in_step_toks = [_tokenize_prescription(s) for s in incoming_steps if s]
    ex_pf_toks = [_tokenize_prescription(p) for p in existing_pitfalls if p]
    in_pf_toks = [_tokenize_prescription(p) for p in incoming_pitfalls if p]

    for in_neg, in_c in in_step_toks:
        if not in_c:
            continue
        for ex_neg, ex_c in ex_step_toks:
            if in_neg != ex_neg:
                shared = in_c & ex_c
                if (shared & _CORE_ACTION_VERBS) or len(shared) >= 2:
                    return f"opposing_prescription:{','.join(sorted(shared)[:3])}"
        for _, pf_c in ex_pf_toks:
            shared = in_c & pf_c
            if len(shared) >= 2 or ((shared & _CORE_ACTION_VERBS) and len(shared) >= 1):
                return f"step_vs_pitfall:{','.join(sorted(shared)[:3])}"

    for _, in_pf_c in in_pf_toks:
        if not in_pf_c:
            continue
        for _, ex_c in ex_step_toks:
            shared = in_pf_c & ex_c
            if len(shared) >= 2 or ((shared & _CORE_ACTION_VERBS) and len(shared) >= 1):
                return f"step_vs_pitfall:{','.join(sorted(shared)[:3])}"
    return None


def _encode_pitfalls_for_storage(
    pitfalls: list[str],
    contradiction_pair_key: str | None,
    event_ref: str | None,
    origin_episode_ids: list[str] | None = None,
    origin_unverified: bool = False,
) -> list[str]:
    out = [
        p
        for p in pitfalls
        if p
        and not p.startswith(_CONTRA_PAIR_PREFIX)
        and not p.startswith(_EVENT_REF_PREFIX)
        and not p.startswith(_ORIGIN_IDS_PREFIX)
        and p != _ORIGIN_UNVERIFIED_TAG
    ]
    if contradiction_pair_key:
        out.append(f"{_CONTRA_PAIR_PREFIX}{contradiction_pair_key}]")
    if event_ref:
        out.append(f"{_EVENT_REF_PREFIX}{event_ref}]")
    dedup_origins: list[str] = []
    seen_o: set[str] = set()
    for oid in origin_episode_ids or []:
        s_oid = str(oid).strip()
        if s_oid and s_oid not in seen_o:
            seen_o.add(s_oid)
            dedup_origins.append(s_oid)
    if dedup_origins:
        out.append(f"{_ORIGIN_IDS_PREFIX}{','.join(dedup_origins)}]")
    if origin_unverified:
        out.append(_ORIGIN_UNVERIFIED_TAG)
    return out


def _decode_pitfalls_from_storage(
    raw_pitfalls: list[str] | None,
) -> tuple[list[str], str | None, str | None, list[str], bool]:
    clean: list[str] = []
    pair_key: str | None = None
    ev_ref: str | None = None
    origin_ids: list[str] = []
    seen_o: set[str] = set()
    origin_unverified = False
    for p in raw_pitfalls or []:
        s = str(p or "")
        if s.startswith(_CONTRA_PAIR_PREFIX) and s.endswith("]"):
            pair_key = s[len(_CONTRA_PAIR_PREFIX) : -1] or None
        elif s.startswith(_EVENT_REF_PREFIX) and s.endswith("]"):
            ev_ref = s[len(_EVENT_REF_PREFIX) : -1] or None
        elif s.startswith(_ORIGIN_IDS_PREFIX) and s.endswith("]"):
            raw_ids = s[len(_ORIGIN_IDS_PREFIX) : -1]
            for part in raw_ids.split(","):
                o = part.strip()
                if o and o not in seen_o:
                    seen_o.add(o)
                    origin_ids.append(o)
        elif s == _ORIGIN_UNVERIFIED_TAG:
            origin_unverified = True
        elif s:
            clean.append(s)
    return clean, pair_key, ev_ref, origin_ids, origin_unverified


@dataclass
class ProceduralSkill:
    """Reusable procedural skill / guardrail playbook."""

    skill_key: str
    tenant_id: str
    trigger_pattern: str
    steps: list[str] = field(default_factory=list)
    pitfalls: list[str] = field(default_factory=list)
    success_count: int = 1
    failure_count: int = 0
    synaptic_weight: float = 1.0
    embedding: list[float] | None = None
    contradiction_pair_key: str | None = None
    event_ref: str | None = None
    origin_episode_ids: list[str] = field(default_factory=list)
    origin_unverified: bool = False

    def format_playbook_line(self, max_steps: int = 10, max_pitfalls: int = 5) -> str:
        parts = [f"When: {self.trigger_pattern}"]
        if self.steps:
            parts.append(f"Do: {'; '.join(self.steps[:max_steps])}")
        if self.pitfalls:
            parts.append(f"Avoid: {'; '.join(self.pitfalls[:max_pitfalls])}")
        if self.contradiction_pair_key:
            parts.append(f"ConflictPair: {self.contradiction_pair_key}")
        if self.event_ref:
            parts.append(f"EventRef: {self.event_ref}")
        if self.origin_unverified:
            parts.append("OriginStatus: origin-unverified")
        total = max(1, self.success_count + self.failure_count)
        rate = self.success_count / total
        parts.append(f"(weight={self.synaptic_weight:.2f}, reliability={rate:.0%})")
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_key": self.skill_key,
            "trigger_pattern": self.trigger_pattern,
            "steps": self.steps,
            "pitfalls": self.pitfalls,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "synaptic_weight": self.synaptic_weight,
            "embedding": self.embedding,
            "contradiction_pair_key": self.contradiction_pair_key,
            "event_ref": self.event_ref,
            "origin_episode_ids": self.origin_episode_ids,
            "origin_unverified": self.origin_unverified,
        }


class ProceduralMemoryEngine:
    """Manages Basal Ganglia / Cerebellar Procedural Skills across Postgres & SQLite."""

    def __init__(
        self,
        embedding_client: Any | None = None,
        pg_session_factory: Any | None = None,
        sqlite_store: Any | None = None,
    ) -> None:
        self.embedding_client = embedding_client
        self.pg_session_factory = pg_session_factory
        self.sqlite_store = sqlite_store
        self._cache: dict[str, dict[str, ProceduralSkill]] = {}
        self._hydrated: set[str] = set()
        self._hydrate_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @staticmethod
    def make_skill_key(trigger_pattern: str) -> str:
        norm = " ".join((trigger_pattern or "").strip().lower().split())
        return f"skill:{hashlib.sha1(norm.encode('utf-8')).hexdigest()[:20]}"

    async def _ensure_hydrated(self, tenant_id: str) -> dict[str, ProceduralSkill]:
        if tenant_id in self._hydrated:
            return self._cache.setdefault(tenant_id, {})
        async with self._hydrate_locks[tenant_id]:
            if tenant_id in self._hydrated:
                return self._cache.setdefault(tenant_id, {})
            bucket = self._cache.setdefault(tenant_id, {})

            if self.pg_session_factory is not None:
                try:
                    from sqlalchemy import select

                    from ..storage.models import ProceduralSkillModel

                    async with self.pg_session_factory() as session:
                        res = await session.execute(
                            select(ProceduralSkillModel)
                            .where(ProceduralSkillModel.tenant_id == tenant_id)
                            .limit(500)
                        )
                        for row in res.scalars().all():
                            clean_pf, pair_k, ev_ref, origin_ids, origin_unv = (
                                _decode_pitfalls_from_storage(list(row.pitfalls or []))
                            )
                            bucket[row.skill_key] = ProceduralSkill(
                                skill_key=row.skill_key,
                                tenant_id=tenant_id,
                                trigger_pattern=row.trigger_pattern,
                                steps=list(row.steps or []),
                                pitfalls=clean_pf,
                                success_count=int(row.success_count or 1),
                                failure_count=int(row.failure_count or 0),
                                synaptic_weight=float(row.synaptic_weight or 1.0),
                                embedding=list(row.embedding_json) if row.embedding_json else None,
                                contradiction_pair_key=pair_k,
                                event_ref=ev_ref,
                                origin_episode_ids=origin_ids,
                                origin_unverified=origin_unv,
                            )
                except Exception:
                    pass

            if self.sqlite_store is not None and hasattr(
                self.sqlite_store, "load_procedural_skills"
            ):
                try:
                    rows = await self.sqlite_store.load_procedural_skills(tenant_id)
                    for r in rows:
                        clean_pf, pair_k, ev_ref, origin_ids, origin_unv = (
                            _decode_pitfalls_from_storage(list(r.get("pitfalls") or []))
                        )
                        bucket[r["skill_key"]] = ProceduralSkill(
                            skill_key=r["skill_key"],
                            tenant_id=tenant_id,
                            trigger_pattern=r["trigger_pattern"],
                            steps=list(r.get("steps") or []),
                            pitfalls=clean_pf,
                            success_count=int(r.get("success_count", 1)),
                            failure_count=int(r.get("failure_count", 0)),
                            synaptic_weight=float(r.get("synaptic_weight", 1.0)),
                            embedding=r.get("embedding"),
                            contradiction_pair_key=r.get("contradiction_pair_key") or pair_k,
                            event_ref=r.get("event_ref") or ev_ref,
                            origin_episode_ids=list(r.get("origin_episode_ids") or origin_ids),
                            origin_unverified=bool(r.get("origin_unverified", origin_unv)),
                        )
                except Exception:
                    pass

            self._hydrated.add(tenant_id)
        return bucket

    @staticmethod
    def _merge_origin_ids(
        existing_ids: list[str] | None,
        incoming_ids: list[str] | None,
        event_ref: str | None,
    ) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for raw in [*(existing_ids or []), *(incoming_ids or []), event_ref]:
            s = str(raw or "").strip()
            if s and s not in seen:
                seen.add(s)
                merged.append(s)
        return merged

    async def upsert_skill(
        self,
        tenant_id: str,
        trigger_pattern: str,
        *,
        steps: list[str] | None = None,
        pitfalls: list[str] | None = None,
        weight_delta: float = 0.0,
        is_success: bool = True,
        skill_key: str | None = None,
        event_ref: str | None = None,
        origin_episode_ids: list[str] | None = None,
    ) -> ProceduralSkill:
        bucket = await self._ensure_hydrated(tenant_id)
        skey = skill_key or self.make_skill_key(trigger_pattern)
        existing = bucket.get(skey)
        clean_steps = [str(st).strip() for st in (steps or []) if str(st).strip()]
        clean_pitfalls = [str(pf).strip() for pf in (pitfalls or []) if str(pf).strip()]
        clean_incoming_origins = [
            str(oid).strip() for oid in (origin_episode_ids or []) if str(oid).strip()
        ]
        has_rederivation_origins = bool(clean_incoming_origins)

        if existing is not None:
            conflict = _detect_prescription_conflict(
                existing.steps,
                existing.pitfalls,
                clean_steps,
                clean_pitfalls,
            )
            if conflict:
                sig_src = "::".join(
                    sorted(s.lower() for s in (clean_steps or clean_pitfalls or ["contra"]))
                )
                pair_hash = hashlib.sha1(sig_src.encode("utf-8")).hexdigest()[:8]
                pair_key = f"{skey}:contra:{pair_hash}"
                existing.contradiction_pair_key = pair_key
                await self._persist_skill(tenant_id, existing)

                pair_existing = bucket.get(pair_key)
                if pair_existing is not None:
                    for st in clean_steps:
                        if st not in pair_existing.steps:
                            pair_existing.steps.append(st)
                    for pf in clean_pitfalls:
                        if pf not in pair_existing.pitfalls:
                            pair_existing.pitfalls.append(pf)
                    if is_success:
                        pair_existing.success_count += 1
                    else:
                        pair_existing.failure_count += 1
                    pair_existing.synaptic_weight = max(
                        0.2, min(2.5, pair_existing.synaptic_weight + weight_delta)
                    )
                    if event_ref:
                        pair_existing.event_ref = event_ref
                    pair_existing.origin_episode_ids = self._merge_origin_ids(
                        pair_existing.origin_episode_ids, clean_incoming_origins, event_ref
                    )
                    if has_rederivation_origins:
                        pair_existing.origin_unverified = False
                    pair_skill = pair_existing
                else:
                    emb: list[float] | None = existing.embedding
                    if emb is None and self.embedding_client is not None:
                        try:
                            emb_txt = f"{trigger_pattern} {' '.join(clean_steps)} {' '.join(clean_pitfalls)}"
                            emb = (await self.embedding_client.embed(emb_txt.strip())).embedding
                        except Exception:
                            emb = None
                    pair_skill = ProceduralSkill(
                        skill_key=pair_key,
                        tenant_id=tenant_id,
                        trigger_pattern=trigger_pattern.strip(),
                        steps=clean_steps,
                        pitfalls=clean_pitfalls,
                        success_count=1 if is_success else 0,
                        failure_count=0 if is_success else 1,
                        synaptic_weight=max(0.2, min(2.5, 1.0 + weight_delta)),
                        embedding=emb,
                        contradiction_pair_key=skey,
                        event_ref=event_ref,
                        origin_episode_ids=self._merge_origin_ids(
                            None, clean_incoming_origins, event_ref
                        ),
                    )
                    bucket[pair_key] = pair_skill
                await self._persist_skill(tenant_id, pair_skill)
                return pair_skill

            for st in clean_steps:
                if st not in existing.steps:
                    existing.steps.append(st)
            for pf in clean_pitfalls:
                if pf not in existing.pitfalls:
                    existing.pitfalls.append(pf)
            if is_success:
                existing.success_count += 1
            else:
                existing.failure_count += 1
            existing.synaptic_weight = max(0.2, min(2.5, existing.synaptic_weight + weight_delta))
            if event_ref:
                existing.event_ref = event_ref
            existing.origin_episode_ids = self._merge_origin_ids(
                existing.origin_episode_ids, clean_incoming_origins, event_ref
            )
            if has_rederivation_origins:
                existing.origin_unverified = False
            skill = existing
        else:
            emb = None
            if self.embedding_client is not None:
                try:
                    emb_txt = (
                        f"{trigger_pattern} {' '.join(clean_steps)} {' '.join(clean_pitfalls)}"
                    )
                    emb = (await self.embedding_client.embed(emb_txt.strip())).embedding
                except Exception:
                    emb = None
            skill = ProceduralSkill(
                skill_key=skey,
                tenant_id=tenant_id,
                trigger_pattern=trigger_pattern.strip(),
                steps=clean_steps,
                pitfalls=clean_pitfalls,
                success_count=1 if is_success else 0,
                failure_count=0 if is_success else 1,
                synaptic_weight=max(0.2, min(2.5, 1.0 + weight_delta)),
                embedding=emb,
                event_ref=event_ref,
                origin_episode_ids=self._merge_origin_ids(None, clean_incoming_origins, event_ref),
            )
            bucket[skey] = skill

        await self._persist_skill(tenant_id, skill)
        return skill

    async def propagate_tombstones(
        self,
        tenant_id: str,
        forgotten_ids: list[str],
        action: str = "delete",
    ) -> int:
        """Mark or discount procedural skills whose origin episodes were forgotten."""
        _ = action
        bucket = await self._ensure_hydrated(tenant_id)
        if not bucket or not forgotten_ids:
            return 0
        forgotten_set = {str(fid).strip() for fid in forgotten_ids if str(fid).strip()}
        if not forgotten_set:
            return 0

        affected = 0
        for skill in list(bucket.values()):
            linked_origins = set(skill.origin_episode_ids) | (
                {str(skill.event_ref).strip()} if skill.event_ref else set()
            )
            if not (linked_origins & forgotten_set):
                continue

            remaining_origins = [
                oid for oid in skill.origin_episode_ids if oid not in forgotten_set
            ]
            skill.origin_episode_ids = remaining_origins
            if not remaining_origins:
                skill.origin_unverified = True
                skill.synaptic_weight = max(0.2, round(skill.synaptic_weight * 0.5, 4))
            else:
                skill.synaptic_weight = max(0.2, round(skill.synaptic_weight * 0.8, 4))
            await self._persist_skill(tenant_id, skill)
            affected += 1
        return affected

    async def _persist_skill(self, tenant_id: str, skill: ProceduralSkill) -> None:
        encoded_pitfalls = _encode_pitfalls_for_storage(
            skill.pitfalls,
            skill.contradiction_pair_key,
            skill.event_ref,
            skill.origin_episode_ids,
            skill.origin_unverified,
        )
        if self.pg_session_factory is not None:
            try:
                from sqlalchemy import and_, select

                from ..storage.models import ProceduralSkillModel

                now = datetime.now(UTC).replace(tzinfo=None)
                async with self.pg_session_factory() as session:
                    res = await session.execute(
                        select(ProceduralSkillModel).where(
                            and_(
                                ProceduralSkillModel.tenant_id == tenant_id,
                                ProceduralSkillModel.skill_key == skill.skill_key,
                            )
                        )
                    )
                    row = res.scalar_one_or_none()
                    if row is not None:
                        row.trigger_pattern = skill.trigger_pattern
                        row.steps = skill.steps
                        row.pitfalls = encoded_pitfalls
                        row.success_count = skill.success_count
                        row.failure_count = skill.failure_count
                        row.synaptic_weight = skill.synaptic_weight
                        row.embedding_json = skill.embedding
                        row.updated_at = now
                    else:
                        session.add(
                            ProceduralSkillModel(
                                tenant_id=tenant_id,
                                skill_key=skill.skill_key,
                                trigger_pattern=skill.trigger_pattern,
                                steps=skill.steps,
                                pitfalls=encoded_pitfalls,
                                success_count=skill.success_count,
                                failure_count=skill.failure_count,
                                synaptic_weight=skill.synaptic_weight,
                                embedding_json=skill.embedding,
                                updated_at=now,
                            )
                        )
                    await session.commit()
            except Exception:
                pass

        if self.sqlite_store is not None and hasattr(self.sqlite_store, "save_procedural_skill"):
            try:
                payload = skill.to_dict()
                payload["pitfalls"] = encoded_pitfalls
                await self.sqlite_store.save_procedural_skill(tenant_id, payload)
            except Exception:
                pass

    async def retrieve_skills(
        self,
        tenant_id: str,
        query: str,
        query_embedding: list[float] | None = None,
        top_k: int = 3,
    ) -> list[ProceduralSkill]:
        bucket = await self._ensure_hydrated(tenant_id)
        if not bucket:
            return []
        q_ws = word_set(query or "")
        scored: list[tuple[float, ProceduralSkill]] = []
        for sk in bucket.values():
            s_ws = word_set(f"{sk.trigger_pattern} {' '.join(sk.pitfalls)}")
            inter = len(q_ws & s_ws)
            lex = (
                0.70 * (inter / len(q_ws)) + 0.30 * jaccard(q_ws, s_ws) if (q_ws and s_ws) else 0.0
            )
            cos = (
                cosine_similarity(query_embedding, sk.embedding)
                if (query_embedding and sk.embedding and len(query_embedding) == len(sk.embedding))
                else 0.0
            )
            rel = max(lex, cos)
            if rel >= 0.22:
                scored.append((rel * sk.synaptic_weight, sk))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [sk for _, sk in scored[:top_k]]
        out: list[ProceduralSkill] = []
        seen_keys: set[str] = set()
        pulled_pair = False
        for sk in top:
            if sk.skill_key not in seen_keys:
                out.append(sk)
                seen_keys.add(sk.skill_key)
            pair_k = sk.contradiction_pair_key
            if pair_k and pair_k in bucket and pair_k not in seen_keys:
                out.append(bucket[pair_k])
                seen_keys.add(pair_k)
                pulled_pair = True
        limit = top_k + 1 if pulled_pair else top_k
        return out[:limit]

    @staticmethod
    def _is_procedural_record(record: Any) -> bool:
        rec_type = getattr(record, "type", None)
        if rec_type in (MemoryType.PROCEDURE, MemoryType.GOTCHA) or str(rec_type) in (
            "procedure",
            "gotcha",
        ):
            return True
        raw_meta = getattr(record, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        if meta.get("memory_kind") in ("workflow", "transition", "gotcha"):
            return True
        return any(meta.get(k) for k in ("action_sequence", "steps", "action"))

    @staticmethod
    def _extract_trigger_from_record(record: Any, meta: dict[str, Any]) -> str:
        for key in ("trigger_pattern", "goal", "task", "title", "workflow"):
            val = str(meta.get(key) or "").strip()
            if val:
                return val[:160]
        text = str(getattr(record, "text", "") or "").strip()
        for raw_line in text.splitlines():
            cleaned = raw_line.strip().lstrip("#*-• ").strip()
            if cleaned:
                return cleaned[:160]
        return ""

    @staticmethod
    def _is_gotcha_record(record: Any, meta: dict[str, Any]) -> bool:
        rec_type = getattr(record, "type", None)
        return (
            rec_type == MemoryType.GOTCHA
            or str(rec_type) == "gotcha"
            or meta.get("memory_kind") == "gotcha"
        )

    @classmethod
    def _compile_record_group(
        cls, group: list[tuple[int, Any]]
    ) -> tuple[str, list[str], list[str], bool] | None:
        def _order_key(item: tuple[int, Any]) -> tuple[int, float, int]:
            orig_idx, r = item
            rm = getattr(r, "metadata", None)
            m = rm if isinstance(rm, dict) else {}
            raw_step = m.get("state_index", m.get("step_index", m.get("turn_index")))
            step_num = int(raw_step) if isinstance(raw_step, int) else orig_idx
            ts_obj = getattr(r, "timestamp", None)
            ts_val = (
                float(ts_obj.timestamp())
                if ts_obj is not None and hasattr(ts_obj, "timestamp")
                else 0.0
            )
            return (step_num, ts_val, orig_idx)

        ordered_recs = [r for _, r in sorted(group, key=_order_key)]

        trigger_pattern = ""
        fallback_trigger = ""
        steps: list[str] = []
        seen_steps: set[str] = set()
        pitfalls: list[str] = []
        seen_pitfalls: set[str] = set()
        outcome = ""

        def _add_step(raw_step: Any) -> None:
            s = str(raw_step or "").strip()
            if s and s not in seen_steps and len(steps) < 16:
                seen_steps.add(s)
                steps.append(s)

        def _add_pitfall(raw_pf: Any) -> None:
            p = str(raw_pf or "").strip()
            if p and p not in seen_pitfalls:
                seen_pitfalls.add(p)
                pitfalls.append(p)

        for rec in ordered_recs:
            raw_meta = getattr(rec, "metadata", None)
            meta = raw_meta if isinstance(raw_meta, dict) else {}
            is_gotcha = cls._is_gotcha_record(rec, meta)

            cand_trig = cls._extract_trigger_from_record(rec, meta)
            if cand_trig:
                if not fallback_trigger:
                    fallback_trigger = cand_trig
                has_explicit_goal = any(
                    str(meta.get(k) or "").strip()
                    for k in ("trigger_pattern", "goal", "task", "title", "workflow")
                )
                if (has_explicit_goal or not is_gotcha) and not trigger_pattern:
                    trigger_pattern = cand_trig

            added_meta_step = False
            for list_key in ("action_sequence", "steps"):
                seq = meta.get(list_key)
                if isinstance(seq, list):
                    for item in seq:
                        _add_step(item)
                        added_meta_step = True
                elif isinstance(seq, str) and seq.strip():
                    for part in re.split(r"[;\n]+", seq):
                        _add_step(part)
                        added_meta_step = True

            if meta.get("action"):
                _add_step(meta["action"])
                added_meta_step = True

            text = str(getattr(rec, "text", "") or "").strip()
            if not is_gotcha and not added_meta_step and text:
                lines = [
                    ln.strip().lstrip("-*• ").strip() for ln in text.splitlines() if ln.strip()
                ]
                if len(lines) > 1 and cand_trig and lines[0].lstrip("# ").strip() == cand_trig:
                    lines = lines[1:]
                for ln in lines:
                    if not _NEGATIVE_RPE_RE.search(ln):
                        _add_step(ln)

            if is_gotcha:
                _add_pitfall(meta.get("pitfall") or meta.get("reason") or meta.get("error") or text)

            if isinstance(meta.get("pitfalls"), list):
                for pf in meta["pitfalls"]:
                    _add_pitfall(pf)
            for err_key in ("error", "failure_reason", "warning"):
                if meta.get(err_key):
                    _add_pitfall(meta[err_key])

            if text and _NEGATIVE_RPE_RE.search(text):
                matched_lines = [
                    ln.strip().lstrip("-*• ").strip()
                    for ln in text.splitlines()
                    if ln.strip() and _NEGATIVE_RPE_RE.search(ln)
                ]
                if matched_lines:
                    for mln in matched_lines:
                        _add_pitfall(mln)
                else:
                    _add_pitfall(text)

            rec_outcome = str(meta.get("outcome") or meta.get("status") or "").strip().lower()
            if rec_outcome:
                outcome = rec_outcome
            elif meta.get("success") is False:
                outcome = "failure"

        final_trigger = trigger_pattern or fallback_trigger
        if not final_trigger or (not steps and not pitfalls):
            return None
        return final_trigger, steps, pitfalls, outcome != "failure"

    async def compile_from_records(self, tenant_id: str, records: list[Any]) -> int:
        """Compile procedural records, transitions, and gotchas into ProceduralSkills."""
        if not records:
            return 0

        grouped: dict[str, list[tuple[int, Any]]] = defaultdict(list)
        for idx, rec in enumerate(records):
            if not self._is_procedural_record(rec):
                continue
            raw_meta = getattr(rec, "metadata", None)
            meta = raw_meta if isinstance(raw_meta, dict) else {}
            if meta.get("trajectory_id"):
                gkey = f"traj:{meta['trajectory_id']}"
            elif getattr(rec, "source_session_id", None):
                gkey = f"sess:{rec.source_session_id}"
            else:
                trig = self._extract_trigger_from_record(rec, meta)
                if not trig:
                    continue
                gkey = f"trig:{' '.join(trig.lower().split())}"
            grouped[gkey].append((idx, rec))

        compiled = 0
        for group in grouped.values():
            result = self._compile_record_group(group)
            if result is None:
                continue
            final_trigger, steps, pitfalls, is_success = result
            origin_ids = [str(r.id) for _, r in group if getattr(r, "id", None) is not None]
            await self.upsert_skill(
                tenant_id,
                final_trigger,
                steps=steps,
                pitfalls=pitfalls,
                is_success=is_success,
                origin_episode_ids=origin_ids or None,
            )
            compiled += 1

        return compiled
