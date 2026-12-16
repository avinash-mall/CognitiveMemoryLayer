"""DMN Background Worker & 3-Stage REM Consolidation / Mind-Wandering Coordinator."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from cml_contracts.models import (
    DMNEffectorKind,
    DMNOutreachItem,
    DMNRunResponse,
    DMNStatusResponse,
    DMNSynthesizedInsight,
    HomeostaticDriveState,
)

from ..core.enums import MemorySource, MemoryStatus, MemoryType
from ..core.schemas import MemoryRecordCreate, Provenance
from ..utils.logging_config import get_logger
from .activity_tracker import (
    DMNPreemptedError,
    SalienceActivityTracker,
    SaliencePreemptionToken,
)
from .homeostasis import HomeostaticDriveController, compute_goal_hash
from .mind_wanderer import DMNMindWanderer, MindWanderResult, SynthesizedInsight
from .prospective_queue import (
    DMNProspectiveStore,
    DMNStoreAdapter,
    ProactiveOutreachDispatcher,
)
from .resource_probe import ResourceProbe, ResourceSnapshot, resolve_dmn_settings

logger = get_logger(__name__)

_RunStatus = Literal[
    "completed",
    "quiescent",
    "preempted",
    "cooldown",
    "resource_busy",
    "budget_exhausted",
    "lease_busy",
    "disabled",
]
_WorkerState = Literal[
    "idle",
    "running",
    "quiescent",
    "cooldown",
    "active_foreground",
    "disabled",
]
_InsightVerdict = Literal[
    "prospective_trigger",
    "unfinished_task",
    "recurring_pattern",
    "contradiction_candidate",
    "cross_episode_link",
]
_UrgencyLevel = Literal["low", "medium", "high"]
_LOCAL_APC_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0"})
_CUE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "was",
        "were",
        "are",
        "but",
        "not",
        "you",
        "your",
        "about",
        "into",
        "when",
        "what",
        "which",
        "there",
        "their",
        "they",
        "them",
        "will",
        "would",
        "could",
        "should",
        "been",
        "being",
        "also",
        "only",
        "more",
        "than",
        "then",
    }
)


def _latest_utc(*dts: datetime | None) -> datetime | None:
    normalized = [dt if dt.tzinfo else dt.replace(tzinfo=UTC) for dt in dts if dt is not None]
    return max(normalized) if normalized else None


def _extract_anchor_words(text: str, *, min_words: int = 3, max_words: int = 10) -> list[str]:
    seen: set[str] = set()
    anchors: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9_-]{3,}", text or ""):
        low = tok.lower()
        if low in _CUE_STOPWORDS or low in seen:
            continue
        seen.add(low)
        anchors.append(tok)
        if len(anchors) >= max_words:
            break
    if len(anchors) < min_words:
        for tok in re.findall(r"[A-Za-z0-9_-]{2,}", text or ""):
            low = tok.lower()
            if low in seen:
                continue
            seen.add(low)
            anchors.append(tok)
            if len(anchors) >= min_words:
                break
    return anchors


class DMNWorker:
    """Orchestrates idle DMN scheduling, REM consolidation, mind-wandering, and outreach."""

    def __init__(
        self,
        store: Any,
        *,
        activity_tracker: SalienceActivityTracker | None = None,
        resource_probe: ResourceProbe | None = None,
        mind_wanderer: DMNMindWanderer | None = None,
        prospective_store: DMNProspectiveStore | None = None,
        outreach_dispatcher: ProactiveOutreachDispatcher | None = None,
        llm_client: Any | None = None,
        embedding_client: Any | None = None,
        settings: Any | None = None,
        windowed_consolidator: Any | None = None,
        consolidation_worker: Any | None = None,
        forgetting_worker: Any | None = None,
        neocortical_store: Any | None = None,
        graph_store: Any | None = None,
        fact_store: Any | None = None,
        on_tombstones_propagated: Callable[[str], Any] | None = None,
        working_memory: Any | None = None,
        retriever: Any | None = None,
        debt_ledger: Any | None = None,
        obligation_ledger: Any | None = None,
        intrinsic_controller: Any | None = None,
        drive_controller: HomeostaticDriveController | None = None,
    ) -> None:
        self.store = store
        self.settings, self._enabled_override = resolve_dmn_settings(settings)
        self.adapter = DMNStoreAdapter(store)
        self.activity_tracker = activity_tracker or SalienceActivityTracker()
        self.resource_probe = resource_probe or ResourceProbe(settings=settings)
        self.llm_client = llm_client
        self.embedding_client = embedding_client
        self.mind_wanderer = mind_wanderer or DMNMindWanderer(
            llm_client=llm_client,
            min_synthesis_confidence=float(
                getattr(self.settings, "min_synthesis_confidence", 0.72)
            ),
            random_serendipity_min_confidence=float(
                getattr(self.settings, "random_serendipity_min_confidence", 0.78)
            ),
            batch_size=int(getattr(self.settings, "batch_size", 4)),
            max_llm_calls_per_cycle=int(getattr(self.settings, "max_llm_calls_per_cycle", 4)),
        )
        self.prospective_store = prospective_store or DMNProspectiveStore(
            store,
            embedding_client=embedding_client,
            settings=settings,
            adapter=self.adapter,
        )
        self.outreach_dispatcher = outreach_dispatcher or ProactiveOutreachDispatcher(
            store,
            settings=settings,
            adapter=self.adapter,
        )

        self.windowed_consolidator = windowed_consolidator
        self.consolidation_worker = consolidation_worker
        self.forgetting_worker = forgetting_worker
        self.neocortical_store = neocortical_store
        self.graph_store = graph_store or (
            getattr(neocortical_store, "graph", None) if neocortical_store else None
        )
        self.fact_store = fact_store or (
            getattr(neocortical_store, "facts", None) if neocortical_store else None
        )
        self.on_tombstones_propagated = on_tombstones_propagated
        self.working_memory = working_memory
        self.retriever = retriever
        self.debt_ledger = debt_ledger
        self.obligation_ledger = obligation_ledger
        self.intrinsic_controller = intrinsic_controller
        self.drive_controller = drive_controller or HomeostaticDriveController(
            store,
            settings=settings,
            adapter=self.adapter,
            activity_tracker=self.activity_tracker,
            debt_ledger=debt_ledger,
        )

        self.worker_id = f"dmn-{uuid4().hex[:12]}"
        self._bg_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._active_tenants: set[str] = set()
        self._eval_frozen_tenants: set[str] = set()
        self._last_run_at: dict[str, datetime] = {}
        # Alias _last_reflex_at to _last_run_at so callers/tests backdating _last_run_at
        # also backdate reflex cooldown without affecting _last_full_rem_at.
        self._last_reflex_at: dict[str, datetime] = self._last_run_at
        self._last_full_rem_at: dict[str, datetime] = {}
        self._last_status: dict[str, str] = {}
        self._hourly_tokens: deque[tuple[float, int]] = deque()

    def _is_enabled(self) -> bool:
        if hasattr(self.settings, "enabled"):
            return bool(self.settings.enabled)
        return self._enabled_override

    def mark_eval_frozen(self, tenant_id: str) -> None:
        """Freeze background DMN polling for an eval tenant without blocking explicit run_cycle."""
        clean = (tenant_id or "").strip()
        if clean:
            self._eval_frozen_tenants.add(clean)

    def unmark_eval_frozen(self, tenant_id: str) -> None:
        """Restore background DMN polling eligibility for a tenant."""
        clean = (tenant_id or "").strip()
        if clean:
            self._eval_frozen_tenants.discard(clean)

    def is_eval_frozen(self, tenant_id: str) -> bool:
        """Return whether a tenant is currently frozen from background DMN polling."""
        return (tenant_id or "").strip() in self._eval_frozen_tenants

    def _cooldown_seconds(self) -> float:
        return float(
            getattr(
                self.settings,
                "cooldown_seconds",
                getattr(self.settings, "tenant_cooldown_seconds", 300.0),
            )
        )

    def _hourly_token_budget(self) -> int:
        return int(
            getattr(
                self.settings,
                "max_tokens_per_hour",
                getattr(self.settings, "hourly_token_budget", 20_000),
            )
        )

    def _prune_hourly_tokens(self) -> int:
        cutoff = time.monotonic() - 3600.0
        while self._hourly_tokens and self._hourly_tokens[0][0] < cutoff:
            self._hourly_tokens.popleft()
        return sum(tok for _ts, tok in self._hourly_tokens)

    def _record_tokens(self, tokens: int) -> None:
        if tokens > 0:
            self._hourly_tokens.append((time.monotonic(), int(tokens)))
        self._prune_hourly_tokens()

    async def _get_write_seq(self, tenant_id: str) -> int:
        store_seq = await self.adapter.get_write_seq(tenant_id)
        tracker_seq = self.activity_tracker.get_write_seq(tenant_id)
        return max(store_seq, tracker_seq)

    @staticmethod
    async def _run_preemptible(coro: Any, token: SaliencePreemptionToken | None) -> Any:
        if token is None:
            return await coro
        return await token.run_preemptible(coro)

    async def start_background_worker(self) -> None:
        """Start the idle DMN polling loop if not already running."""
        if self._bg_task is not None and not self._bg_task.done():
            return
        self._stop_event = asyncio.Event()
        self._bg_task = asyncio.create_task(self._poll_loop())

    async def stop_background_worker(self) -> None:
        """Stop the idle DMN polling loop and wait for task cleanup."""
        self._stop_event.set()
        if self._bg_task is not None:
            if not self._bg_task.done():
                self._bg_task.cancel()
                await asyncio.gather(self._bg_task, return_exceptions=True)
            self._bg_task = None

    async def _poll_loop(self) -> None:
        poll_interval = max(0.05, float(getattr(self.settings, "poll_interval_seconds", 15.0)))
        while not self._stop_event.is_set():
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("dmn_poll_loop_error", error=str(exc))
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=poll_interval)
            except TimeoutError:
                continue

    async def poll_once(self) -> list[DMNRunResponse]:
        """Inspect known idle tenants and execute targeted/full DMN cycles for eligible candidates."""
        if not self._is_enabled():
            return []
        drive_quiet = float(getattr(self.settings, "drive_min_quiet_seconds", 30.0))
        idle_quiet = float(getattr(self.settings, "idle_quiet_seconds", 300.0))
        drives_enabled = self.drive_controller.is_enabled()

        known_from_store = await self.adapter.list_known_tenants(limit=50)
        candidate_tenants = sorted(
            set(self.activity_tracker.known_tenants()) | set(known_from_store)
        )

        results: list[DMNRunResponse] = []
        for tenant_id in candidate_tenants:
            if self.activity_tracker.is_foreground_active():
                break
            if self.is_eval_frozen(tenant_id):
                continue
            if self.activity_tracker.in_flight_count(tenant_id) > 0:
                continue
            quiet = self.activity_tracker.quiet_seconds(tenant_id)
            if drives_enabled and quiet >= drive_quiet:
                drives = await self.get_drives(tenant_id)
                if drives.above_threshold and drives.recommended_effector != "none":
                    resp = await self.run_cycle(
                        tenant_id,
                        force=False,
                        effector=drives.recommended_effector,
                    )
                    if resp.status not in {"cooldown", "quiescent"} or quiet < idle_quiet:
                        results.append(resp)
                        continue
            if quiet >= idle_quiet:
                full_resp = await self.run_cycle(tenant_id, force=False, effector="full_rem_cycle")
                results.append(full_resp)
        return results

    async def _scan_active_records(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        limit: int = 200,
    ) -> list[Any]:
        if self.store is None or not hasattr(self.store, "scan"):
            return []
        scan_filters: dict[str, Any] = {"status": MemoryStatus.ACTIVE.value}
        if namespace is not None:
            scan_filters["namespace"] = namespace
        try:
            res = self.store.scan(tenant_id, filters=scan_filters, limit=limit)
            records = await res if inspect.isawaitable(res) else res
        except Exception as exc:
            logger.debug("dmn_scan_active_records_failed", tenant_id=tenant_id, error=str(exc))
            return []
        out = list(records or ())
        if namespace is not None:
            out = [r for r in out if (getattr(r, "namespace", None) or "") == namespace]
        return out

    async def _extract_open_goals(
        self,
        tenant_id: str,
        records: list[Any],
        facts: list[Any],
    ) -> list[str]:
        goals: list[str] = []
        seen: set[str] = set()

        def _add_goal(raw: Any) -> None:
            text = str(raw or "").strip()
            if not text:
                return
            norm = " ".join(text.lower().split())
            if norm and norm not in seen:
                seen.add(norm)
                goals.append(text)

        if self.working_memory is not None and hasattr(self.working_memory, "_get_tenant_states"):
            try:
                res = self.working_memory._get_tenant_states(tenant_id)
                wm_states = await res if inspect.isawaitable(res) else res
                for st in wm_states or ():
                    for g in getattr(st, "active_goals", None) or ():
                        _add_goal(g)
                    for sub in getattr(st, "active_subtasks", None) or ():
                        _add_goal(sub)
            except Exception as exc:
                logger.debug("dmn_wm_goals_failed", tenant_id=tenant_id, error=str(exc))

        for fact in facts:
            if not getattr(fact, "is_current", True):
                continue
            cat = getattr(fact, "category", None)
            cat_val = str(getattr(cat, "value", cat) or "").strip().lower()
            if cat_val == "goal":
                val = getattr(fact, "value", None)
                if val is not None and str(val).strip():
                    _add_goal(val)
                else:
                    subj = str(getattr(fact, "subject", "") or "").strip()
                    pred = str(getattr(fact, "predicate", "") or "").strip()
                    _add_goal(f"{subj} {pred}".strip())

        for rec in records:
            key = str(getattr(rec, "key", "") or "").strip()
            meta = getattr(rec, "metadata", None)
            meta_dict = meta if isinstance(meta, dict) else {}
            if (
                meta_dict.get("dmn_prospective")
                or meta_dict.get("is_prospective_index")
                or meta_dict.get("proustian_cue_pointer")
                or key.startswith(("prospective_dmn:", "prospective:", "proustian:"))
                or meta_dict.get("prospective_consumed")
                or meta_dict.get("tombstone_hidden")
                or str(meta_dict.get("epistemic_state") or "").lower()
                in {"superseded", "invalidated", "retracted"}
            ):
                continue
            text = str(getattr(rec, "text", "") or "").strip()
            low = text.lower()
            rtype = getattr(rec, "type", None)
            rtype_val = str(getattr(rtype, "value", rtype) or "").strip().lower()
            verdict = str(meta_dict.get("dmn_verdict") or "").strip().lower()
            if (
                "[goal]" in low
                or low.startswith("goal:")
                or rtype_val == "goal"
                or bool(meta_dict.get("is_goal"))
                or verdict == "unfinished_task"
            ):
                _add_goal(meta_dict.get("goal") or text)
            elif meta_dict.get("goal"):
                _add_goal(meta_dict.get("goal"))

        if self.obligation_ledger is not None:
            try:
                obs = getattr(self.obligation_ledger, "_obligations", None)
                if isinstance(obs, dict):
                    for ob in obs.values():
                        if getattr(ob, "tenant_id", None) != tenant_id:
                            continue
                        status = str(getattr(ob, "status", "") or "").lower()
                        if status in {"owed", "recheck_due", "orphaned_unassigned"} or (
                            getattr(ob, "closed_at", None) is None and status != "closed"
                        ):
                            okey = str(getattr(ob, "obligation_key", "") or "").strip()
                            artifact = str(getattr(ob, "expected_artifact_id", "") or "").strip()
                            _add_goal(f"{okey}: {artifact}" if artifact else okey)
            except Exception as exc:
                logger.debug("dmn_obligation_goals_failed", tenant_id=tenant_id, error=str(exc))

        return goals

    def _extract_conflict_items(
        self,
        tenant_id: str,
        records: list[Any],
    ) -> list[tuple[str, str, list[str]]]:
        items: list[tuple[str, str, list[str]]] = []
        seen_cids: set[str] = set()

        def _add(cid: str, text: str, ev_ids: list[str]) -> None:
            if not cid or cid in seen_cids:
                return
            seen_cids.add(cid)
            items.append((cid, text.strip() or cid, ev_ids))

        for rec in records:
            rid = str(getattr(rec, "id", "") or "").strip()
            if not rid:
                continue
            text = str(getattr(rec, "text", "") or "").strip()
            key = str(getattr(rec, "key", "") or "").strip()
            meta = getattr(rec, "metadata", None)
            meta_dict = meta if isinstance(meta, dict) else {}
            if (
                meta_dict.get("dmn_prospective")
                or meta_dict.get("is_prospective_index")
                or key.startswith(("prospective_dmn:", "prospective:"))
            ):
                continue

            if bool(getattr(rec, "labile", False)) or bool(meta_dict.get("labile")):
                _add(f"labile:{rid}", text, [rid])

            is_contra = key.startswith("dmn_contradiction:") or bool(
                meta_dict.get("dmn_contradiction_candidate")
            )
            ep_state = str(meta_dict.get("epistemic_state") or "pending").strip().lower()
            if is_contra and ep_state == "pending":
                ev = [str(e) for e in (meta_dict.get("evidence_ids") or []) if e] or [rid]
                _add(f"contra:{rid}", text, ev)

        try:
            from ..retrieval.reality_monitor import get_recent_contradictions

            rm_entries = get_recent_contradictions(tenant_id=tenant_id, limit=50)
            for entry in rm_entries:
                ctype = str(entry.get("conflict_type") or "conflict")
                query_str = str(entry.get("query") or "")
                detail = str(entry.get("detail") or "")
                mem_ids = [str(m) for m in (entry.get("memory_ids") or []) if m]
                sig = f"{ctype}|{query_str}|{detail}|{','.join(mem_ids)}"
                rm_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
                desc = f"{ctype}: {detail or query_str}".strip(": ")
                _add(f"rm:{rm_hash}", desc, mem_ids)
        except Exception as exc:
            logger.debug("dmn_rm_contradictions_failed", tenant_id=tenant_id, error=str(exc))

        return items

    async def get_drives(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        now: datetime | None = None,
    ) -> HomeostaticDriveState:
        """Compute current continuous homeostatic drive tensions and effector recommendation."""
        write_seq = await self._get_write_seq(tenant_id)
        records = await self._scan_active_records(tenant_id, namespace=namespace, limit=200)
        facts = await self._fetch_facts(tenant_id)
        open_goals = await self._extract_open_goals(tenant_id, records, facts)
        conflict_items = self._extract_conflict_items(tenant_id, records)
        return await self.drive_controller.evaluate(
            tenant_id,
            write_seq=write_seq,
            open_goals=open_goals,
            unaddressed_conflict_ids=[cid for cid, _txt, _ev in conflict_items],
            now=now,
        )

    async def _fetch_facts(self, tenant_id: str) -> list[Any]:
        if self.fact_store is None:
            return []
        try:
            if hasattr(self.fact_store, "get_facts_by_categories"):
                from ..memory.neocortical.schemas import FactCategory

                return list(
                    await self.fact_store.get_facts_by_categories(
                        tenant_id, list(FactCategory), current_only=True, limit=200
                    )
                )
            if hasattr(self.fact_store, "search_facts"):
                return list(await self.fact_store.search_facts(tenant_id, "", limit=200))
        except Exception as exc:
            logger.debug("dmn_fetch_facts_failed", tenant_id=tenant_id, error=str(exc))
        return []

    async def _fetch_engrams(self, tenant_id: str) -> list[Any]:
        hyper = (
            getattr(self.neocortical_store, "hypergraph", None)
            if self.neocortical_store is not None
            else None
        )
        if hyper is None:
            return []
        try:
            if hasattr(hyper, "load_engrams"):
                await hyper.load_engrams(tenant_id)
            engrams = getattr(hyper, "engrams", None)
            if isinstance(engrams, dict):
                return [
                    e for e in engrams.values() if getattr(e, "tenant_id", tenant_id) == tenant_id
                ]
        except Exception as exc:
            logger.debug("dmn_fetch_engrams_failed", tenant_id=tenant_id, error=str(exc))
        return []

    async def _run_stage1_rem_consolidation(
        self,
        tenant_id: str,
        *,
        namespace: str | None,
        token: SaliencePreemptionToken | None,
    ) -> tuple[int, int, int]:
        episodes_consolidated = 0
        facts_created = 0
        swr_links = 0
        if self.windowed_consolidator is not None:
            if token is not None:
                token.raise_if_preempted()
            try:
                sig = inspect.signature(self.windowed_consolidator.consolidate_tenant)
                if "namespace" in sig.parameters:
                    coro = self.windowed_consolidator.consolidate_tenant(
                        tenant_id, namespace=namespace
                    )
                else:
                    coro = self.windowed_consolidator.consolidate_tenant(tenant_id)
            except (TypeError, ValueError):
                coro = self.windowed_consolidator.consolidate_tenant(tenant_id)
            wc_res = await self._run_preemptible(coro, token)
            if isinstance(wc_res, dict):
                episodes_consolidated += int(
                    wc_res.get("episodes_consolidated", 0)
                    or wc_res.get("windows_processed", 0)
                    or 0
                )
                facts_created += int(wc_res.get("facts_created", 0) or 0)

        if self.consolidation_worker is not None:
            if token is not None:
                token.raise_if_preempted()
            cw_res = await self._run_preemptible(
                self.consolidation_worker.consolidate(tenant_id, tenant_id), token
            )
            episodes_consolidated += int(getattr(cw_res, "episodes_sampled", 0) or 0)
            facts_created += int(getattr(cw_res, "facts_created", 0) or 0)
            swr_links += int(getattr(cw_res, "swr_links_created", 0) or 0)
        return episodes_consolidated, facts_created, swr_links

    async def _persist_observation_and_graph(
        self,
        tenant_id: str,
        insight: SynthesizedInsight,
        *,
        namespace: str | None,
    ) -> None:
        digest = hashlib.sha256(
            f"{tenant_id}:{insight.pair.pair_hash}:{insight.insight_summary}".encode()
        ).hexdigest()[:16]
        record_create = MemoryRecordCreate(
            tenant_id=tenant_id,
            namespace=namespace,
            type=MemoryType.OBSERVATION,
            text=insight.insight_summary,
            key=f"dmn_observation:{digest}",
            confidence=insight.confidence,
            importance=max(0.65, insight.confidence),
            provenance=Provenance(
                source=MemorySource.AGENT_INFERRED,
                evidence_refs=list(insight.source_episode_ids),
            ),
            metadata={
                "dmn_origin": True,
                "dmn_verdict": insight.verdict,
                "shared_mechanism": insight.shared_mechanism,
                "evidence_ids": list(insight.source_episode_ids),
                "evidence_quote_a": insight.evidence_quote_a,
                "evidence_quote_b": insight.evidence_quote_b,
            },
        )
        if self.store is not None and hasattr(self.store, "upsert"):
            await self.store.upsert(record_create)

        if self.graph_store is not None and hasattr(self.graph_store, "merge_edge"):
            subj = (
                insight.pair.node_a.entities[0]
                if insight.pair.node_a.entities
                else insight.pair.node_a.node_id
            )
            obj = (
                insight.pair.node_b.entities[0]
                if insight.pair.node_b.entities
                else insight.pair.node_b.node_id
            )
            try:
                await self.graph_store.merge_edge(
                    tenant_id=tenant_id,
                    scope_id=tenant_id,
                    subject=subj,
                    predicate="CO_DISCOVERED_WITH",
                    object=obj,
                    properties={
                        "dmn_origin": True,
                        "verdict": insight.verdict,
                        "confidence": insight.confidence,
                        "shared_mechanism": insight.shared_mechanism,
                        "insight_summary": insight.insight_summary,
                    },
                    namespace=namespace,
                )
            except Exception as exc:
                logger.debug("dmn_graph_merge_edge_failed", error=str(exc))

    async def _persist_contradiction_candidate(
        self,
        tenant_id: str,
        insight: SynthesizedInsight,
        *,
        namespace: str | None,
    ) -> None:
        digest = hashlib.sha256(
            f"{tenant_id}:contradiction:{insight.pair.pair_hash}".encode()
        ).hexdigest()[:16]
        record_create = MemoryRecordCreate(
            tenant_id=tenant_id,
            namespace=namespace,
            type=MemoryType.HYPOTHESIS,
            text=insight.insight_summary,
            key=f"dmn_contradiction:{digest}",
            confidence=insight.confidence,
            importance=max(0.75, insight.confidence),
            provenance=Provenance(
                source=MemorySource.AGENT_INFERRED,
                evidence_refs=list(insight.source_episode_ids),
            ),
            metadata={
                "epistemic_state": "pending",
                "dmn_contradiction_candidate": True,
                "dmn_origin": True,
                "dmn_verdict": insight.verdict,
                "shared_mechanism": insight.shared_mechanism,
                "evidence_ids": list(insight.source_episode_ids),
                "evidence_quote_a": insight.evidence_quote_a,
                "evidence_quote_b": insight.evidence_quote_b,
            },
        )
        if self.store is not None and hasattr(self.store, "upsert"):
            await self.store.upsert(record_create)

    async def _run_stage3_forgetting(
        self,
        tenant_id: str,
        *,
        token: SaliencePreemptionToken | None,
    ) -> int:
        if self.forgetting_worker is None:
            return 0
        if token is not None:
            token.raise_if_preempted()
        grace_days = int(getattr(self.settings, "forgetting_grace_days", 7))
        try:
            sig = inspect.signature(self.forgetting_worker.run_forgetting)
            if "only_consolidated_older_than_days" in sig.parameters:
                coro = self.forgetting_worker.run_forgetting(
                    tenant_id,
                    tenant_id,
                    only_consolidated_older_than_days=grace_days,
                )
            else:
                coro = self.forgetting_worker.run_forgetting(tenant_id, tenant_id)
        except (TypeError, ValueError):
            coro = self.forgetting_worker.run_forgetting(tenant_id, tenant_id)

        report = await self._run_preemptible(coro, token)
        if self.on_tombstones_propagated is not None:
            cb_res = self.on_tombstones_propagated(tenant_id)
            if inspect.isawaitable(cb_res):
                await cb_res
        res_obj = getattr(report, "result", None)
        return int(getattr(res_obj, "memories_deleted", 0) or 0) + int(
            getattr(res_obj, "memories_archived", 0) or 0
        )

    async def _run_sleep_consolidation_effector(
        self,
        tenant_id: str,
        *,
        namespace: str | None,
        write_seq: int,
        run_rem_chain: bool,
        token: SaliencePreemptionToken | None,
    ) -> tuple[int, int, int, int]:
        rem_consolidated = 0
        rem_facts = 0
        rem_swr = 0
        forgetting_compressed = 0

        if run_rem_chain and getattr(self.settings, "run_rem_consolidation", True):
            rem_consolidated, rem_facts, rem_swr = await self._run_stage1_rem_consolidation(
                tenant_id, namespace=namespace, token=token
            )

        if run_rem_chain and getattr(self.settings, "run_rem_forgetting", True):
            forgetting_compressed = await self._run_stage3_forgetting(tenant_id, token=token)

        if self.drive_controller.is_enabled():
            await self.drive_controller.apply_sleep_relief(tenant_id, consolidated_seq=write_seq)

        now_utc = datetime.now(UTC)
        await self.adapter.update_state(
            tenant_id,
            cycles_delta=1,
        )
        self._last_reflex_at[tenant_id] = now_utc
        self._last_run_at[tenant_id] = now_utc
        return rem_consolidated, rem_facts, rem_swr, forgetting_compressed

    async def _run_epistemic_verification_effector(
        self,
        tenant_id: str,
        *,
        namespace: str | None,
        conflict_items: list[tuple[str, str, list[str]]],
        records: list[Any],
        facts: list[Any],
        effective_use_llm: bool,
        max_items: int,
        social_inhibition: float,
        token: SaliencePreemptionToken | None,
    ) -> tuple[list[DMNSynthesizedInsight], int, int, int, int, int]:
        drive_row = await self.adapter.get_drives(tenant_id)
        addressed = set(drive_row.get("addressed_conflict_ids") or ())
        unaddressed = [(cid, txt, ev) for cid, txt, ev in conflict_items if cid not in addressed]
        target_conflicts = unaddressed[: max(1, max_items)]

        contract_insights: list[DMNSynthesizedInsight] = []
        triggers_armed = 0
        clarifications_armed = 0
        contradictions_flagged = 0
        outreach_queued = 0
        tokens_used = 0
        processed_cids: list[str] = []

        context_lines: list[str] = []
        for fact in facts[:6]:
            subj = str(getattr(fact, "subject", "") or "").strip()
            pred = str(getattr(fact, "predicate", "") or "").strip()
            val = str(getattr(fact, "value", "") or "").strip()
            if val:
                context_lines.append(f"Fact: {subj} {pred}: {val}".strip())
        for rec in records[:6]:
            txt = str(getattr(rec, "text", "") or "").strip()
            if txt:
                context_lines.append(f"Memory: {txt[:160]}")

        for cid, conflict_text, ev_ids in target_conflicts:
            if token is not None:
                token.raise_if_preempted()

            anchors = _extract_anchor_words(conflict_text, min_words=3, max_words=8)
            topic = " ".join(anchors) if anchors else "memory discrepancy"
            cue = " ".join(anchors[:6]) if len(anchors) >= 3 else f"checking {topic} status"
            clarifying_question = (
                f"Please clarify conflicting detail regarding {topic}: {conflict_text[:140]}?"
            )
            conf = 0.85
            urgency: _UrgencyLevel = "high"

            if effective_use_llm and self.llm_client is not None:
                prompt = (
                    "You are verifying an epistemic discrepancy in user memory.\n"
                    f"Conflict: {conflict_text}\n"
                    f"Related Context:\n" + "\n".join(context_lines[:8]) + "\n\n"
                    'Respond ONLY with JSON: {"condition_cue": "<3-10 anchor words>", '
                    '"clarifying_question": "<concise question <= 200 chars>", '
                    '"confidence": 0.0-1.0, "urgency": "high"}'
                )
                try:
                    raw = await self._run_preemptible(self.llm_client.complete_json(prompt), token)
                    est_tok = max(120, len(prompt) // 4)
                    tokens_used += est_tok
                    self._record_tokens(est_tok)
                    if isinstance(raw, dict):
                        llm_cue = str(raw.get("condition_cue") or "").strip()
                        llm_q = str(raw.get("clarifying_question") or "").strip()
                        if len(llm_cue.split()) >= 3:
                            cue = " ".join(llm_cue.split()[:10])
                        if len(llm_q) >= 12:
                            clarifying_question = llm_q[:220]
                        if "confidence" in raw:
                            try:
                                conf = max(0.0, min(1.0, float(raw["confidence"])))
                            except (TypeError, ValueError):
                                pass
                        raw_urg = str(raw.get("urgency") or "high").lower()
                        if raw_urg in ("low", "medium", "high"):
                            urgency = raw_urg  # type: ignore[assignment]
                except DMNPreemptedError:
                    raise
                except Exception as exc:
                    logger.debug("dmn_epistemic_llm_fallback", error=str(exc))

            armed = await self.prospective_store.arm_trigger(
                tenant_id,
                condition_cue=cue,
                insight_summary=clarifying_question,
                verdict="contradiction_candidate",
                confidence=conf,
                source_episode_ids=list(ev_ids),
                shared_mechanism="homeostatic_epistemic_verification",
                urgency=urgency,
                namespace=namespace,
            )
            pm_id: str | None = None
            if armed is not None:
                triggers_armed += 1
                clarifications_armed += 1
                pm_id = str(armed.id)

            outreach_item = await self.outreach_dispatcher.enqueue(
                tenant_id,
                verdict="contradiction_candidate",
                urgency=urgency,
                confidence=conf,
                insight_summary=clarifying_question,
                source_ids=list(ev_ids) or [cid],
                trigger_memory_id=pm_id,
                condition_cue=cue,
                shared_mechanism="homeostatic_epistemic_verification",
                namespace=namespace,
                social_inhibition=social_inhibition,
            )
            outreach_id: str | None = None
            if outreach_item is not None:
                outreach_queued += 1
                outreach_id = outreach_item.id

            processed_cids.append(cid)
            contradictions_flagged += 1
            insight_id = hashlib.sha256(f"{tenant_id}:epistemic:{cid}".encode()).hexdigest()[:16]
            contract_insights.append(
                DMNSynthesizedInsight(
                    insight_id=insight_id,
                    verdict="contradiction_candidate",
                    confidence=conf,
                    urgency=urgency,
                    condition_cue=cue,
                    insight_summary=clarifying_question,
                    shared_mechanism="homeostatic_epistemic_verification",
                    source_ids=list(ev_ids),
                    prospective_memory_id=pm_id,
                    outreach_id=outreach_id,
                )
            )

        if self.drive_controller.is_enabled():
            await self.drive_controller.apply_epistemic_relief(
                tenant_id,
                addressed_ids=processed_cids,
                outreach_count=outreach_queued,
            )

        now_utc = datetime.now(UTC)
        await self.adapter.update_state(
            tenant_id,
            tokens_delta=tokens_used,
            cycles_delta=1,
        )
        self._last_reflex_at[tenant_id] = now_utc
        self._last_run_at[tenant_id] = now_utc
        return (
            contract_insights,
            triggers_armed,
            clarifications_armed,
            contradictions_flagged,
            outreach_queued,
            tokens_used,
        )

    async def _retrieve_goal_packet(
        self,
        tenant_id: str,
        goal_text: str,
        *,
        namespace: str | None,
        records: list[Any],
        token: SaliencePreemptionToken | None,
    ) -> Any:
        if self.retriever is not None:
            kwargs: dict[str, Any] = {
                "tenant_id": tenant_id,
                "query": goal_text,
                "max_results": 8,
                "namespace": namespace,
                "skip_llm_probing": True,
                "record_access": False,
            }
            for _ in range(4):
                try:
                    return await self._run_preemptible(self.retriever.retrieve(**kwargs), token)
                except DMNPreemptedError:
                    raise
                except TypeError as exc:
                    msg = str(exc)
                    removed = False
                    for key in ("skip_llm_probing", "record_access", "namespace"):
                        if key in msg and key in kwargs:
                            kwargs.pop(key, None)
                            removed = True
                    if removed:
                        continue
                    break
                except Exception as exc:
                    logger.debug("dmn_goal_retrieve_fallback", error=str(exc))
                    break

        return SimpleNamespace(
            constraints=[],
            facts=[],
            preferences=[],
            recent_episodes=[SimpleNamespace(record=r) for r in records[:6]],
        )

    def _warm_resonance_best_effort(
        self,
        tenant_id: str,
        records: list[Any],
        *,
        facts: list[Any],
        namespace: str | None,
    ) -> None:
        try:
            from ..subconscious.resonance_index import (
                TenantResonanceIndex,
                get_tenant_resonance_registry,
            )

            reg = get_tenant_resonance_registry()
            if hasattr(reg, "get_or_build"):
                reg.get_or_build(tenant_id, records, namespace=namespace)
            elif reg.get(tenant_id, namespace) is None:
                idx = TenantResonanceIndex.from_records(
                    tenant_id, records, facts=facts, namespace=namespace
                )
                reg.put(idx)
        except Exception as exc:
            logger.debug("dmn_goal_resonance_warm_skipped", error=str(exc))

    async def _prewarm_localhost_apc(self, canonical_prefix: str) -> None:
        if not canonical_prefix or not bool(
            getattr(self.settings, "prewarm_inference_kv_cache", False)
        ):
            return
        base_url = getattr(self.settings, "llm_base_url", None)
        if not base_url:
            try:
                from ..core.config import get_settings

                base_url = getattr(get_settings().llm_internal, "base_url", None)
            except Exception:
                base_url = None
        if not base_url:
            return
        parsed = urlparse(str(base_url))
        host = (parsed.hostname or "").strip().lower()
        if host not in _LOCAL_APC_HOSTS:
            return
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                await client.post(
                    f"{str(base_url).rstrip('/')}/completions",
                    json={"prompt": canonical_prefix, "max_tokens": 1, "temperature": 0.0},
                )
        except Exception:
            pass

    async def _run_goal_preparation_effector(
        self,
        tenant_id: str,
        *,
        namespace: str | None,
        write_seq: int,
        all_open_goals: list[str],
        records: list[Any],
        facts: list[Any],
        force: bool,
        effective_use_llm: bool,
        social_inhibition: float,
        token: SaliencePreemptionToken | None,
    ) -> tuple[list[DMNSynthesizedInsight], int, int, int, int, int]:
        drive_row = await self.adapter.get_drives(tenant_id)
        watermarks: dict[str, int] = dict(drive_row.get("prepared_goal_watermarks") or {})
        unprepared_goals = [
            g
            for g in all_open_goals
            if (gh := compute_goal_hash(g)) not in watermarks
            or int(write_seq) > int(watermarks[gh])
        ]
        target_goals = (
            unprepared_goals[:2] if unprepared_goals else (all_open_goals[:2] if force else [])
        )

        ic = self.intrinsic_controller
        if ic is None:
            try:
                from ..intrinsic.controller import get_intrinsic_controller

                ic = get_intrinsic_controller()
            except Exception:
                ic = None

        contract_insights: list[DMNSynthesizedInsight] = []
        triggers_armed = 0
        goals_prepared = 0
        kv_prefixes_warmed = 0
        outreach_queued = 0
        tokens_used = 0
        prepared_hashes: list[str] = []
        source_ep_ids = [str(getattr(r, "id", "")) for r in records[:3] if getattr(r, "id", None)]

        if target_goals:
            self._warm_resonance_best_effort(tenant_id, records, facts=facts, namespace=namespace)

        for goal_text in target_goals:
            if token is not None:
                token.raise_if_preempted()

            packet = await self._retrieve_goal_packet(
                tenant_id, goal_text, namespace=namespace, records=records, token=token
            )

            canonical_prefix = ""
            if ic is not None and hasattr(ic, "synaptic_kv"):
                try:
                    canonical_prefix, _prefix_hash, _engram_ids = (
                        ic.synaptic_kv.build_canonical_prefix(packet)
                    )
                    if canonical_prefix:
                        kv_prefixes_warmed += 1
                except Exception as exc:
                    logger.debug("dmn_goal_kv_prefix_failed", error=str(exc))

            if canonical_prefix:
                await self._prewarm_localhost_apc(canonical_prefix)

            anchors = _extract_anchor_words(goal_text, min_words=2, max_words=6)
            cue = f"working on {' '.join(anchors)}" if anchors else f"resuming {goal_text[:48]}"
            reminder = (
                f"Prepared context for goal: {goal_text[:120]}. "
                "Next step: review linked constraints and proceed."
            )
            conf = 0.84

            if effective_use_llm and self.llm_client is not None:
                prompt = (
                    "Prepare a concise proactive next-step reminder for this open user goal.\n"
                    f"Goal: {goal_text}\n"
                    f"Warmed Context:\n{canonical_prefix[:800]}\n\n"
                    'Respond ONLY with JSON: {"condition_cue": "<3-10 trigger words>", '
                    '"next_step": "<concise actionable reminder <= 200 chars>", '
                    '"confidence": 0.0-1.0}'
                )
                try:
                    raw = await self._run_preemptible(self.llm_client.complete_json(prompt), token)
                    est_tok = max(120, len(prompt) // 4)
                    tokens_used += est_tok
                    self._record_tokens(est_tok)
                    if isinstance(raw, dict):
                        llm_cue = str(raw.get("condition_cue") or "").strip()
                        llm_step = str(raw.get("next_step") or "").strip()
                        if len(llm_cue.split()) >= 2:
                            cue = " ".join(llm_cue.split()[:10])
                        if len(llm_step) >= 12:
                            reminder = llm_step[:220]
                        if "confidence" in raw:
                            try:
                                conf = max(0.0, min(1.0, float(raw["confidence"])))
                            except (TypeError, ValueError):
                                pass
                except DMNPreemptedError:
                    raise
                except Exception as exc:
                    logger.debug("dmn_goal_llm_fallback", error=str(exc))

            ghash = compute_goal_hash(goal_text)
            armed = await self.prospective_store.arm_trigger(
                tenant_id,
                condition_cue=cue,
                insight_summary=reminder,
                verdict="unfinished_task",
                confidence=conf,
                source_episode_ids=source_ep_ids,
                shared_mechanism="homeostatic_goal_preparation",
                urgency="high",
                namespace=namespace,
            )
            goals_prepared += 1
            pm_id: str | None = None
            if armed is not None:
                triggers_armed += 1
                pm_id = str(armed.id)

            outreach_item = await self.outreach_dispatcher.enqueue(
                tenant_id,
                verdict="unfinished_task",
                urgency="high",
                confidence=conf,
                insight_summary=reminder,
                source_ids=[ghash],
                trigger_memory_id=pm_id,
                condition_cue=cue,
                shared_mechanism="homeostatic_goal_preparation",
                namespace=namespace,
                social_inhibition=social_inhibition,
            )
            outreach_id: str | None = None
            if outreach_item is not None:
                outreach_queued += 1
                outreach_id = outreach_item.id

            prepared_hashes.append(ghash)
            contract_insights.append(
                DMNSynthesizedInsight(
                    insight_id=ghash[:16],
                    verdict="unfinished_task",
                    confidence=conf,
                    urgency="high",
                    condition_cue=cue,
                    insight_summary=reminder,
                    shared_mechanism="homeostatic_goal_preparation",
                    source_ids=[ghash],
                    prospective_memory_id=pm_id,
                    outreach_id=outreach_id,
                )
            )

        if self.drive_controller.is_enabled():
            all_watermarked = list(
                dict.fromkeys([*prepared_hashes, *(compute_goal_hash(g) for g in unprepared_goals)])
            )
            await self.drive_controller.apply_goal_relief(
                tenant_id,
                prepared_goal_hashes=all_watermarked,
                write_seq=write_seq,
                open_goal_count=len(all_open_goals),
                outreach_count=outreach_queued,
            )

        now_utc = datetime.now(UTC)
        await self.adapter.update_state(
            tenant_id,
            tokens_delta=tokens_used,
            cycles_delta=1,
        )
        self._last_reflex_at[tenant_id] = now_utc
        self._last_run_at[tenant_id] = now_utc
        return (
            contract_insights,
            triggers_armed,
            goals_prepared,
            kv_prefixes_warmed,
            outreach_queued,
            tokens_used,
        )

    async def run_cycle(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        force: bool = False,
        use_llm: bool | None = None,
        run_rem_chain: bool = True,
        max_pairs: int | None = None,
        effector: DMNEffectorKind | None = None,
    ) -> DMNRunResponse:
        """Execute a targeted homeostatic effector or full 3-stage DMN cycle."""
        started_mono = time.monotonic()
        self.activity_tracker.register_tenant(tenant_id)
        state = await self.adapter.get_state(tenant_id)
        write_seq = max(
            int(state.get("write_seq", 0) or 0),
            self.activity_tracker.get_write_seq(tenant_id),
        )
        explored_seq = int(state.get("last_explored_seq", 0) or 0)

        def _make_response(
            status: _RunStatus,
            *,
            preempted: bool = False,
            block_reason: str | None = None,
            wander_res: MindWanderResult | None = None,
            contract_insights: list[DMNSynthesizedInsight] | None = None,
            triggers_armed: int = 0,
            contradictions_flagged: int = 0,
            outreach_queued: int = 0,
            rem_episodes_consolidated: int = 0,
            rem_facts_created: int = 0,
            rem_swr_links: int = 0,
            forgetting_compressed: int = 0,
            selected_effector: str | None = None,
            kv_prefixes_warmed: int = 0,
            clarifications_armed: int = 0,
            goals_prepared: int = 0,
            drives_before: HomeostaticDriveState | None = None,
            drives_after: HomeostaticDriveState | None = None,
            tokens_used_override: int | None = None,
        ) -> DMNRunResponse:
            self._last_status[tenant_id] = status
            tok_used = (
                tokens_used_override
                if tokens_used_override is not None
                else (wander_res.tokens_used if wander_res else 0)
            )
            return DMNRunResponse(
                tenant_id=tenant_id,
                status=status,
                preempted=preempted,
                block_reason=block_reason,
                rem_episodes_consolidated=rem_episodes_consolidated,
                rem_facts_created=rem_facts_created,
                rem_swr_links=rem_swr_links,
                pairs_evaluated=len(wander_res.evaluated_pairs) if wander_res else 0,
                insights_created=(
                    len(contract_insights)
                    if contract_insights
                    else (len(wander_res.insights) if wander_res else 0)
                ),
                prospective_triggers_armed=triggers_armed,
                contradictions_flagged=contradictions_flagged,
                outreach_queued=outreach_queued,
                forgetting_compressed=forgetting_compressed,
                tokens_used=tok_used,
                elapsed_ms=round((time.monotonic() - started_mono) * 1000.0, 2),
                insights=contract_insights or [],
                selected_effector=selected_effector,
                kv_prefixes_warmed=kv_prefixes_warmed,
                clarifications_armed=clarifications_armed,
                goals_prepared=goals_prepared,
                drives_before=drives_before,
                drives_after=drives_after,
            )

        if not force:
            if not self._is_enabled():
                return _make_response("disabled", block_reason="dmn_disabled")
            if self.activity_tracker.is_foreground_active():
                return _make_response(
                    "preempted", preempted=True, block_reason="foreground_in_flight"
                )

        drives_enabled = self.drive_controller.is_enabled()
        drives_before: HomeostaticDriveState | None = None
        prefetched_records: list[Any] | None = None
        prefetched_facts: list[Any] | None = None
        prefetched_goals: list[str] | None = None
        prefetched_conflicts: list[tuple[str, str, list[str]]] | None = None

        if drives_enabled:
            prefetched_records = await self._scan_active_records(
                tenant_id, namespace=namespace, limit=200
            )
            prefetched_facts = await self._fetch_facts(tenant_id)
            prefetched_goals = await self._extract_open_goals(
                tenant_id, prefetched_records, prefetched_facts
            )
            prefetched_conflicts = self._extract_conflict_items(tenant_id, prefetched_records)
            drives_before = await self.drive_controller.evaluate(
                tenant_id,
                write_seq=write_seq,
                open_goals=prefetched_goals,
                unaddressed_conflict_ids=[cid for cid, _t, _e in prefetched_conflicts],
            )

        if effector is None:
            if force:
                resolved_effector = "full_rem_cycle"
            elif (
                drives_before is not None
                and drives_before.above_threshold
                and drives_before.recommended_effector != "none"
            ):
                resolved_effector = drives_before.recommended_effector
            else:
                resolved_effector = "full_rem_cycle"
        elif effector == "auto":
            if (
                drives_before is not None
                and drives_before.above_threshold
                and drives_before.recommended_effector != "none"
            ):
                resolved_effector = drives_before.recommended_effector
            else:
                resolved_effector = "full_rem_cycle"
        else:
            resolved_effector = effector

        acquired_leases: list[tuple[str, int]] = []
        lease_ttl = float(getattr(self.settings, "lease_ttl_seconds", 120.0))

        if not force:
            act_thresh = float(getattr(self.settings, "drive_activation_threshold", 0.65))
            if resolved_effector == "full_rem_cycle":
                if write_seq <= explored_seq:
                    return _make_response(
                        "quiescent",
                        selected_effector=resolved_effector,
                        drives_before=drives_before,
                    )
                cooldown = self._cooldown_seconds()
            elif resolved_effector == "sleep_consolidation":
                if (
                    drives_before is not None
                    and drives_before.unconsolidated_delta <= 0
                    and drives_before.unconsolidated_load < act_thresh
                ):
                    return _make_response(
                        "quiescent",
                        selected_effector=resolved_effector,
                        drives_before=drives_before,
                    )
                cooldown = float(getattr(self.settings, "drive_reflex_cooldown_seconds", 45.0))
            elif resolved_effector == "epistemic_verification":
                unaddressed_cnt = (
                    drives_before.unaddressed_conflict_count if drives_before is not None else 0
                )
                epi_val = drives_before.epistemic_uncertainty if drives_before is not None else 0.0
                if unaddressed_cnt <= 0 and epi_val < act_thresh:
                    return _make_response(
                        "quiescent",
                        selected_effector=resolved_effector,
                        drives_before=drives_before,
                    )
                cooldown = float(getattr(self.settings, "drive_reflex_cooldown_seconds", 45.0))
            else:  # goal_preparation
                if prefetched_goals is None:
                    prefetched_records = await self._scan_active_records(
                        tenant_id, namespace=namespace, limit=200
                    )
                    prefetched_facts = await self._fetch_facts(tenant_id)
                    prefetched_goals = await self._extract_open_goals(
                        tenant_id, prefetched_records, prefetched_facts
                    )
                drive_row = await self.adapter.get_drives(tenant_id)
                wms = dict(drive_row.get("prepared_goal_watermarks") or {})
                unprep_cnt = sum(
                    1
                    for g in prefetched_goals
                    if (gh := compute_goal_hash(g)) not in wms or write_seq > int(wms[gh])
                )
                goal_val = drives_before.goal_urgency if drives_before is not None else 0.0
                if unprep_cnt <= 0 and goal_val < act_thresh:
                    return _make_response(
                        "quiescent",
                        selected_effector=resolved_effector,
                        drives_before=drives_before,
                    )
                cooldown = float(getattr(self.settings, "drive_reflex_cooldown_seconds", 45.0))

            if resolved_effector == "full_rem_cycle":
                last_run = _latest_utc(
                    self._last_full_rem_at.get(tenant_id), state.get("last_cycle_at")
                )
            else:
                last_run = _latest_utc(
                    self._last_reflex_at.get(tenant_id), self._last_run_at.get(tenant_id)
                )
            if last_run is not None and (datetime.now(UTC) - last_run).total_seconds() < cooldown:
                return _make_response(
                    "cooldown",
                    block_reason="tenant_cooldown_active",
                    selected_effector=resolved_effector,
                    drives_before=drives_before,
                )

            budget = self._hourly_token_budget()
            if (
                max(self._prune_hourly_tokens(), int(state.get("tokens_used_hour", 0) or 0))
                >= budget
            ):
                return _make_response(
                    "budget_exhausted",
                    block_reason="hourly_token_budget",
                    selected_effector=resolved_effector,
                    drives_before=drives_before,
                )

            snapshot: ResourceSnapshot = await self.resource_probe.probe()
            if not snapshot.eligible:
                return _make_response(
                    "resource_busy",
                    block_reason=snapshot.block_reason,
                    selected_effector=resolved_effector,
                    drives_before=drives_before,
                )

            if snapshot.has_local_gpu:
                gpu_epoch = await self.adapter.acquire_lease(
                    "__dmn_gpu_host__", self.worker_id, lease_ttl
                )
                if gpu_epoch is None:
                    return _make_response(
                        "lease_busy",
                        block_reason="gpu_host_lease_busy",
                        selected_effector=resolved_effector,
                        drives_before=drives_before,
                    )
                acquired_leases.append(("__dmn_gpu_host__", gpu_epoch))

            tenant_lease = f"dmn_tenant:{tenant_id}"
            t_epoch = await self.adapter.acquire_lease(tenant_lease, self.worker_id, lease_ttl)
            if t_epoch is None:
                for lkey, lepoch in reversed(acquired_leases):
                    await self.adapter.release_lease(lkey, self.worker_id, lepoch)
                return _make_response(
                    "lease_busy",
                    block_reason="tenant_lease_busy",
                    selected_effector=resolved_effector,
                    drives_before=drives_before,
                )
            acquired_leases.append((tenant_lease, t_epoch))

        preemption_token = (
            None if force else self.activity_tracker.create_preemption_token(tenant_id)
        )
        effective_use_llm = (self.llm_client is not None) if use_llm is None else bool(use_llm)
        effective_max_pairs = (
            max_pairs
            if max_pairs is not None
            else int(getattr(self.settings, "max_pairs_per_cycle", 6))
        )
        current_si = float(drives_before.social_inhibition) if drives_before is not None else 0.0

        rem_consolidated = 0
        rem_facts = 0
        rem_swr = 0
        forgetting_compressed = 0
        triggers_armed = 0
        contradictions_flagged = 0
        outreach_queued = 0
        kv_prefixes_warmed = 0
        clarifications_armed = 0
        goals_prepared = 0
        effector_tokens_used = 0
        wander_res = MindWanderResult()
        contract_insights: list[DMNSynthesizedInsight] = []

        self._active_tenants.add(tenant_id)
        try:
            if resolved_effector == "sleep_consolidation":
                (
                    rem_consolidated,
                    rem_facts,
                    rem_swr,
                    forgetting_compressed,
                ) = await self._run_sleep_consolidation_effector(
                    tenant_id,
                    namespace=namespace,
                    write_seq=write_seq,
                    run_rem_chain=run_rem_chain,
                    token=preemption_token,
                )
            elif resolved_effector == "epistemic_verification":
                eff_records = (
                    prefetched_records
                    if prefetched_records is not None
                    else await self._scan_active_records(tenant_id, namespace=namespace, limit=200)
                )
                eff_facts = (
                    prefetched_facts
                    if prefetched_facts is not None
                    else await self._fetch_facts(tenant_id)
                )
                eff_conflicts = (
                    prefetched_conflicts
                    if prefetched_conflicts is not None
                    else self._extract_conflict_items(tenant_id, eff_records)
                )
                (
                    contract_insights,
                    triggers_armed,
                    clarifications_armed,
                    contradictions_flagged,
                    outreach_queued,
                    effector_tokens_used,
                ) = await self._run_epistemic_verification_effector(
                    tenant_id,
                    namespace=namespace,
                    conflict_items=eff_conflicts,
                    records=eff_records,
                    facts=eff_facts,
                    effective_use_llm=effective_use_llm,
                    max_items=effective_max_pairs,
                    social_inhibition=current_si,
                    token=preemption_token,
                )
            elif resolved_effector == "goal_preparation":
                eff_records = (
                    prefetched_records
                    if prefetched_records is not None
                    else await self._scan_active_records(tenant_id, namespace=namespace, limit=200)
                )
                eff_facts = (
                    prefetched_facts
                    if prefetched_facts is not None
                    else await self._fetch_facts(tenant_id)
                )
                eff_goals = (
                    prefetched_goals
                    if prefetched_goals is not None
                    else await self._extract_open_goals(tenant_id, eff_records, eff_facts)
                )
                (
                    contract_insights,
                    triggers_armed,
                    goals_prepared,
                    kv_prefixes_warmed,
                    outreach_queued,
                    effector_tokens_used,
                ) = await self._run_goal_preparation_effector(
                    tenant_id,
                    namespace=namespace,
                    write_seq=write_seq,
                    all_open_goals=eff_goals,
                    records=eff_records,
                    facts=eff_facts,
                    force=force,
                    effective_use_llm=effective_use_llm,
                    social_inhibition=current_si,
                    token=preemption_token,
                )
            else:
                # Full 3-stage REM + Mind-Wandering + Forgetting cycle
                # Stage 1: REM Distillation
                if run_rem_chain and getattr(self.settings, "run_rem_consolidation", True):
                    rem_consolidated, rem_facts, rem_swr = await self._run_stage1_rem_consolidation(
                        tenant_id, namespace=namespace, token=preemption_token
                    )

                # Stage 2: Mind-Wandering & Graph Synthesis
                if preemption_token is not None:
                    preemption_token.raise_if_preempted()

                scan_filters: dict[str, Any] = {"status": MemoryStatus.ACTIVE.value}
                if namespace is not None:
                    scan_filters["namespace"] = namespace
                records = await self.store.scan(tenant_id, filters=scan_filters, limit=500)
                if namespace is not None:
                    records = [
                        r for r in records if (getattr(r, "namespace", None) or "") == namespace
                    ]

                facts = (
                    prefetched_facts
                    if prefetched_facts is not None
                    else await self._fetch_facts(tenant_id)
                )
                engrams = await self._fetch_engrams(tenant_id)
                sampled_hashes = await self.adapter.get_sampled_pair_hashes(tenant_id)

                pairs = self.mind_wanderer.sampler.sample_pairs(
                    records,
                    facts=facts,
                    engrams=engrams,
                    sampled_pair_hashes=sampled_hashes,
                    max_pairs=effective_max_pairs,
                )

                wander_res = await self.mind_wanderer.wander(
                    tenant_id,
                    pairs,
                    preemption_token=preemption_token,
                    use_llm=effective_use_llm,
                )
                self._record_tokens(wander_res.tokens_used)

                if wander_res.evaluated_pairs:
                    await self.adapter.record_sampled_pairs(tenant_id, wander_res.evaluated_pairs)

                for insight in wander_res.insights:
                    if preemption_token is not None:
                        preemption_token.raise_if_preempted()

                    prospective_memory_id: str | None = None
                    outreach_id: str | None = None

                    if insight.verdict in {"prospective_trigger", "unfinished_task"} or (
                        insight.verdict in {"recurring_pattern", "contradiction_candidate"}
                        and bool(insight.condition_cue)
                    ):
                        armed = await self.prospective_store.arm_trigger(
                            tenant_id,
                            condition_cue=insight.condition_cue or insight.insight_summary[:80],
                            insight_summary=insight.insight_summary,
                            verdict=insight.verdict,
                            confidence=insight.confidence,
                            source_episode_ids=insight.source_episode_ids,
                            shared_mechanism=insight.shared_mechanism,
                            urgency=insight.urgency,
                            namespace=namespace,
                        )
                        if armed is not None:
                            triggers_armed += 1
                            prospective_memory_id = str(armed.id)

                    if insight.verdict in {"recurring_pattern", "cross_episode_link"}:
                        await self._persist_observation_and_graph(
                            tenant_id, insight, namespace=namespace
                        )
                    elif insight.verdict == "contradiction_candidate":
                        await self._persist_contradiction_candidate(
                            tenant_id, insight, namespace=namespace
                        )
                        contradictions_flagged += 1

                    outreach_item = await self.outreach_dispatcher.enqueue(
                        tenant_id,
                        verdict=insight.verdict,
                        urgency=insight.urgency,
                        confidence=insight.confidence,
                        insight_summary=insight.insight_summary,
                        source_ids=insight.source_episode_ids,
                        trigger_memory_id=prospective_memory_id,
                        condition_cue=insight.condition_cue,
                        shared_mechanism=insight.shared_mechanism,
                        namespace=namespace,
                        social_inhibition=current_si,
                    )
                    if outreach_item is not None:
                        outreach_queued += 1
                        outreach_id = outreach_item.id

                    eff_verdict: _InsightVerdict = (
                        insight.verdict  # type: ignore[assignment]
                        if insight.verdict
                        in (
                            "prospective_trigger",
                            "unfinished_task",
                            "recurring_pattern",
                            "contradiction_candidate",
                            "cross_episode_link",
                        )
                        else "recurring_pattern"
                    )
                    eff_urgency: _UrgencyLevel = (
                        insight.urgency if insight.urgency in ("low", "medium", "high") else "low"  # type: ignore[assignment]
                    )
                    contract_insights.append(
                        DMNSynthesizedInsight(
                            insight_id=insight.pair.pair_hash,
                            verdict=eff_verdict,
                            confidence=insight.confidence,
                            urgency=eff_urgency,
                            condition_cue=insight.condition_cue or None,
                            insight_summary=insight.insight_summary,
                            shared_mechanism=insight.shared_mechanism,
                            source_ids=list(insight.source_episode_ids),
                            prospective_memory_id=prospective_memory_id,
                            outreach_id=outreach_id,
                        )
                    )

                # Advance quiescence watermark ONLY if Stage 2 completed without preemption
                now_utc = datetime.now(UTC)
                await self.adapter.update_state(
                    tenant_id,
                    last_explored_seq=write_seq,
                    last_cycle_at=now_utc,
                    tokens_delta=wander_res.tokens_used,
                    cycles_delta=1,
                )

                # Stage 3: Evidence-Pinned Forgetting
                if run_rem_chain and getattr(self.settings, "run_rem_forgetting", True):
                    forgetting_compressed = await self._run_stage3_forgetting(
                        tenant_id, token=preemption_token
                    )

                self._last_full_rem_at[tenant_id] = now_utc
                if drives_enabled:
                    await self.drive_controller.apply_sleep_relief(
                        tenant_id, consolidated_seq=write_seq
                    )
                    if outreach_queued > 0:
                        self.drive_controller.record_outreach_dispatched(
                            tenant_id, count=outreach_queued
                        )

            drives_after = (
                await self.get_drives(tenant_id, namespace=namespace) if drives_enabled else None
            )
            return _make_response(
                "completed",
                wander_res=wander_res,
                contract_insights=contract_insights,
                triggers_armed=triggers_armed,
                contradictions_flagged=contradictions_flagged,
                outreach_queued=outreach_queued,
                rem_episodes_consolidated=rem_consolidated,
                rem_facts_created=rem_facts,
                rem_swr_links=rem_swr,
                forgetting_compressed=forgetting_compressed,
                selected_effector=resolved_effector,
                kv_prefixes_warmed=kv_prefixes_warmed,
                clarifications_armed=clarifications_armed,
                goals_prepared=goals_prepared,
                drives_before=drives_before,
                drives_after=drives_after,
                tokens_used_override=(
                    effector_tokens_used
                    if resolved_effector != "full_rem_cycle"
                    else wander_res.tokens_used
                ),
            )
        except DMNPreemptedError:
            if wander_res.evaluated_pairs:
                await self.adapter.record_sampled_pairs(tenant_id, wander_res.evaluated_pairs)
            await self.adapter.update_state(
                tenant_id,
                tokens_delta=wander_res.tokens_used + effector_tokens_used,
                preemptions_delta=1,
            )
            return _make_response(
                "preempted",
                preempted=True,
                block_reason="foreground_salience_preempted",
                wander_res=wander_res,
                contract_insights=contract_insights,
                triggers_armed=triggers_armed,
                contradictions_flagged=contradictions_flagged,
                outreach_queued=outreach_queued,
                rem_episodes_consolidated=rem_consolidated,
                rem_facts_created=rem_facts,
                rem_swr_links=rem_swr,
                forgetting_compressed=forgetting_compressed,
                selected_effector=resolved_effector,
                kv_prefixes_warmed=kv_prefixes_warmed,
                clarifications_armed=clarifications_armed,
                goals_prepared=goals_prepared,
                drives_before=drives_before,
                tokens_used_override=(
                    effector_tokens_used
                    if resolved_effector != "full_rem_cycle"
                    else wander_res.tokens_used
                ),
            )
        finally:
            self._active_tenants.discard(tenant_id)
            for lkey, lepoch in reversed(acquired_leases):
                await self.adapter.release_lease(lkey, self.worker_id, lepoch)

    async def get_status(self, tenant_id: str) -> DMNStatusResponse:
        """Return live DMN status, quiescence state, budget usage, and host resource telemetry."""
        enabled = self._is_enabled()
        state_dict = await self.adapter.get_state(tenant_id)
        write_seq = max(
            int(state_dict.get("write_seq", 0) or 0),
            self.activity_tracker.get_write_seq(tenant_id),
        )
        explored_seq = int(state_dict.get("last_explored_seq", 0) or 0)
        pending_count = await self.adapter.count_pending_outreach(tenant_id)
        armed_count = await self.adapter.count_armed_triggers(tenant_id)
        snapshot = await self.resource_probe.probe(single_sample=True)
        fg_count = self.activity_tracker.in_flight_count(tenant_id)
        quiet = self.activity_tracker.quiet_seconds(tenant_id)
        quiet_val: float | None = None if quiet == float("inf") else round(quiet, 2)
        last_full_rem = _latest_utc(
            self._last_full_rem_at.get(tenant_id), state_dict.get("last_cycle_at")
        )
        last_cycle_at = _latest_utc(
            last_full_rem,
            self._last_reflex_at.get(tenant_id),
            self._last_run_at.get(tenant_id),
        )
        last_reflex = _latest_utc(
            self._last_reflex_at.get(tenant_id), self._last_run_at.get(tenant_id)
        )
        now_utc = datetime.now(UTC)
        full_rem_in_cooldown = (
            last_full_rem is not None
            and (now_utc - last_full_rem).total_seconds() < self._cooldown_seconds()
        )
        reflex_cooldown = float(getattr(self.settings, "drive_reflex_cooldown_seconds", 45.0))
        drives = await self.get_drives(tenant_id) if self.drive_controller.is_enabled() else None
        reflex_ready = (
            drives is not None
            and drives.above_threshold
            and (last_reflex is None or (now_utc - last_reflex).total_seconds() >= reflex_cooldown)
        )

        worker_state: _WorkerState
        if not enabled:
            worker_state = "disabled"
        elif tenant_id in self._active_tenants:
            worker_state = "running"
        elif fg_count > 0:
            worker_state = "active_foreground"
        elif write_seq <= explored_seq:
            worker_state = "quiescent"
        elif full_rem_in_cooldown and not reflex_ready:
            worker_state = "cooldown"
        else:
            worker_state = "idle"

        return DMNStatusResponse(
            tenant_id=tenant_id,
            enabled=enabled,
            scheduler_running=self._bg_task is not None and not self._bg_task.done(),
            state=worker_state,
            active_foreground_requests=fg_count,
            tenant_quiet_seconds=quiet_val,
            quiescent=write_seq <= explored_seq,
            write_seq=write_seq,
            last_explored_seq=explored_seq,
            tokens_used_last_hour=max(
                self._prune_hourly_tokens(), int(state_dict.get("tokens_used_hour", 0) or 0)
            ),
            cycles_completed=int(state_dict.get("cycles_completed", 0) or 0),
            preemptions_count=int(state_dict.get("preemptions_count", 0) or 0),
            armed_triggers_count=armed_count,
            pending_outreach_count=pending_count,
            last_cycle_at=last_cycle_at,
            resource_probe=snapshot,
            drives=drives,
        )

    async def list_outreach(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        status: str | None = "pending",
        include_acked: bool = False,
        limit: int = 50,
    ) -> list[DMNOutreachItem]:
        """List proactive DMN outreach items for ``tenant_id``."""
        return await self.outreach_dispatcher.list_outreach(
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
        """Acknowledge, dismiss, or snooze a proactive DMN outreach item."""
        item = await self.outreach_dispatcher.ack_outreach(
            tenant_id,
            outreach_id,
            action=action,
            snooze_seconds=snooze_seconds,
            feedback_note=feedback_note,
        )
        if item is not None and self.drive_controller.is_enabled():
            self.drive_controller.record_outreach_feedback(tenant_id, action=action)
            await self.get_drives(tenant_id)
        return item

    def subscribe_outreach(
        self, tenant_id: str, namespace: str | None = None
    ) -> AsyncIterator[DMNOutreachItem]:
        """Subscribe to real-time DMN outreach events for SSE streaming."""
        return self.outreach_dispatcher.subscribe(tenant_id, namespace=namespace)


__all__ = [
    "DMNRunResponse",
    "DMNStatusResponse",
    "DMNWorker",
]
