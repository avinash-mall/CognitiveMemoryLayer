"""DMN Background Worker & 3-Stage REM Consolidation / Mind-Wandering Coordinator."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from cml_contracts.models import (
    DMNOutreachItem,
    DMNRunResponse,
    DMNStatusResponse,
    DMNSynthesizedInsight,
)

from ..core.enums import MemorySource, MemoryStatus, MemoryType
from ..core.schemas import MemoryRecordCreate, Provenance
from ..utils.logging_config import get_logger
from .activity_tracker import (
    DMNPreemptedError,
    SalienceActivityTracker,
    SaliencePreemptionToken,
)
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

        self.worker_id = f"dmn-{uuid4().hex[:12]}"
        self._bg_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._active_tenants: set[str] = set()
        self._last_run_at: dict[str, datetime] = {}
        self._last_status: dict[str, str] = {}
        self._hourly_tokens: deque[tuple[float, int]] = deque()

    def _is_enabled(self) -> bool:
        if hasattr(self.settings, "enabled"):
            return bool(self.settings.enabled)
        return self._enabled_override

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
        """Inspect known idle tenants and execute a DMN cycle for eligible candidates."""
        if not self._is_enabled():
            return []
        quiet_threshold = float(getattr(self.settings, "idle_quiet_seconds", 300.0))
        results: list[DMNRunResponse] = []
        for tenant_id in self.activity_tracker.known_tenants():
            if self.activity_tracker.is_foreground_active():
                break
            if self.activity_tracker.in_flight_count(tenant_id) > 0:
                continue
            if self.activity_tracker.quiet_seconds(tenant_id) < quiet_threshold:
                continue
            resp = await self.run_cycle(tenant_id, force=False)
            results.append(resp)
        return results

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

    async def run_cycle(
        self,
        tenant_id: str,
        *,
        namespace: str | None = None,
        force: bool = False,
        use_llm: bool | None = None,
        run_rem_chain: bool = True,
        max_pairs: int | None = None,
    ) -> DMNRunResponse:
        """Execute a single 3-stage DMN idle consolidation and mind-wandering cycle."""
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
        ) -> DMNRunResponse:
            self._last_status[tenant_id] = status
            return DMNRunResponse(
                tenant_id=tenant_id,
                status=status,
                preempted=preempted,
                block_reason=block_reason,
                rem_episodes_consolidated=rem_episodes_consolidated,
                rem_facts_created=rem_facts_created,
                rem_swr_links=rem_swr_links,
                pairs_evaluated=len(wander_res.evaluated_pairs) if wander_res else 0,
                insights_created=len(wander_res.insights) if wander_res else 0,
                prospective_triggers_armed=triggers_armed,
                contradictions_flagged=contradictions_flagged,
                outreach_queued=outreach_queued,
                forgetting_compressed=forgetting_compressed,
                tokens_used=wander_res.tokens_used if wander_res else 0,
                elapsed_ms=round((time.monotonic() - started_mono) * 1000.0, 2),
                insights=contract_insights or [],
            )

        acquired_leases: list[tuple[str, int]] = []
        lease_ttl = float(getattr(self.settings, "lease_ttl_seconds", 120.0))

        if not force:
            if not self._is_enabled():
                return _make_response("disabled", block_reason="dmn_disabled")
            if self.activity_tracker.is_foreground_active():
                return _make_response(
                    "preempted", preempted=True, block_reason="foreground_in_flight"
                )

            if write_seq <= explored_seq:
                return _make_response("quiescent")

            cooldown = self._cooldown_seconds()
            last_run = self._last_run_at.get(tenant_id) or state.get("last_cycle_at")
            if last_run is not None:
                ref_last = last_run if last_run.tzinfo else last_run.replace(tzinfo=UTC)
                if (datetime.now(UTC) - ref_last).total_seconds() < cooldown:
                    return _make_response("cooldown", block_reason="tenant_cooldown_active")

            budget = self._hourly_token_budget()
            if (
                max(self._prune_hourly_tokens(), int(state.get("tokens_used_hour", 0) or 0))
                >= budget
            ):
                return _make_response("budget_exhausted", block_reason="hourly_token_budget")

            snapshot: ResourceSnapshot = await self.resource_probe.probe()
            if not snapshot.eligible:
                return _make_response("resource_busy", block_reason=snapshot.block_reason)

            if snapshot.has_local_gpu:
                gpu_epoch = await self.adapter.acquire_lease(
                    "__dmn_gpu_host__", self.worker_id, lease_ttl
                )
                if gpu_epoch is None:
                    return _make_response("lease_busy", block_reason="gpu_host_lease_busy")
                acquired_leases.append(("__dmn_gpu_host__", gpu_epoch))

            tenant_lease = f"dmn_tenant:{tenant_id}"
            t_epoch = await self.adapter.acquire_lease(tenant_lease, self.worker_id, lease_ttl)
            if t_epoch is None:
                for lkey, lepoch in reversed(acquired_leases):
                    await self.adapter.release_lease(lkey, self.worker_id, lepoch)
                return _make_response("lease_busy", block_reason="tenant_lease_busy")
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

        rem_consolidated = 0
        rem_facts = 0
        rem_swr = 0
        forgetting_compressed = 0
        triggers_armed = 0
        contradictions_flagged = 0
        outreach_queued = 0
        wander_res = MindWanderResult()
        contract_insights: list[DMNSynthesizedInsight] = []

        self._active_tenants.add(tenant_id)
        try:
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
                records = [r for r in records if (getattr(r, "namespace", None) or "") == namespace]

            facts = await self._fetch_facts(tenant_id)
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

            self._last_run_at[tenant_id] = now_utc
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
            )
        except DMNPreemptedError:
            if wander_res.evaluated_pairs:
                await self.adapter.record_sampled_pairs(tenant_id, wander_res.evaluated_pairs)
            await self.adapter.update_state(
                tenant_id,
                tokens_delta=wander_res.tokens_used,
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
        last_cycle_at = self._last_run_at.get(tenant_id) or state_dict.get("last_cycle_at")

        worker_state: _WorkerState
        if not enabled:
            worker_state = "disabled"
        elif tenant_id in self._active_tenants:
            worker_state = "running"
        elif fg_count > 0:
            worker_state = "active_foreground"
        elif write_seq <= explored_seq:
            worker_state = "quiescent"
        elif (
            last_cycle_at is not None
            and (
                datetime.now(UTC)
                - (last_cycle_at if last_cycle_at.tzinfo else last_cycle_at.replace(tzinfo=UTC))
            ).total_seconds()
            < self._cooldown_seconds()
        ):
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
        return await self.outreach_dispatcher.ack_outreach(
            tenant_id,
            outreach_id,
            action=action,
            snooze_seconds=snooze_seconds,
            feedback_note=feedback_note,
        )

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
