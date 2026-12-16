"""Unit tests for DMN Homeostatic Drives, Effector Routing, Prospective Prep & Orchestrator Hooks."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from cml.storage.sqlite_neocortical import SQLiteFactStore, SQLiteGraphStore
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation.debt_ledger import ConsolidationDebtLedger
from src.core.enums import MemorySource, MemoryType
from src.core.schemas import EntityMention, MemoryRecordCreate, Provenance
from src.dmn.activity_tracker import SalienceActivityTracker
from src.dmn.homeostasis import (
    HomeostaticDriveController,
    _clamp01,
    _ensure_utc,
    compute_goal_hash,
)
from src.dmn.prospective_queue import (
    DMNStoreAdapter,
    ProactiveOutreachDispatcher,
)
from src.dmn.resource_probe import ResourceSnapshot
from src.dmn.worker import DMNWorker, _extract_anchor_words
from src.intrinsic.controller import IntrinsicController
from src.intrinsic.prefix_synaptic import SynapticKVManager
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.working.manager import WorkingMemoryManager
from src.utils.embeddings import MockEmbeddingClient


def _drive_settings(**overrides: Any) -> SimpleNamespace:
    defaults: dict[str, Any] = {
        "enabled": True,
        "drives_enabled": True,
        "drive_min_quiet_seconds": 30.0,
        "idle_quiet_seconds": 300.0,
        "cooldown_seconds": 0.0,
        "drive_reflex_cooldown_seconds": 45.0,
        "drive_activation_threshold": 0.65,
        "drive_satiation_threshold": 0.25,
        "unconsolidated_full_load_episodes": 16,
        "goal_urgency_rise_half_life_seconds": 3600.0,
        "epistemic_decay_half_life_seconds": 86400.0,
        "social_inhibition_half_life_seconds": 7200.0,
        "social_inhibition_suppress_threshold": 0.85,
        "outreach_min_confidence": 0.80,
        "max_outreach_per_day": 5,
        "outreach_cooldown_hours": 48.0,
        "prospective_default_max_fires": 1,
        "prospective_ttl_days": 30,
        "prospective_dedup_cosine": 0.85,
        "max_pairs_per_cycle": 6,
        "max_llm_calls_per_cycle": 4,
        "max_tokens_per_hour": 20000,
        "min_synthesis_confidence": 0.72,
        "random_serendipity_min_confidence": 0.78,
        "run_rem_consolidation": True,
        "run_rem_forgetting": True,
        "forgetting_grace_days": 7,
        "batch_size": 4,
        "prewarm_inference_kv_cache": False,
        "llm_base_url": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(
        dmn=SimpleNamespace(**defaults),
        features=SimpleNamespace(
            dmn_idle_enabled=bool(defaults["enabled"]),
            dmn_homeostatic_drives_enabled=bool(defaults["drives_enabled"]),
        ),
    )


def _eligible_probe(*, eligible: bool = True, block_reason: str | None = None) -> SimpleNamespace:
    snap = ResourceSnapshot(
        eligible=eligible,
        block_reason=block_reason,
        has_local_gpu=not eligible and (block_reason or "").startswith("gpu_busy"),
        mem_available_mb=16384.0,
    )
    return SimpleNamespace(probe=AsyncMock(return_value=snap))


async def _make_sqlite_store() -> SQLiteMemoryStore:
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    return store


async def _seed_episode(
    store: SQLiteMemoryStore,
    tenant_id: str,
    text: str,
    *,
    embedding: list[float] | None = None,
    entities: list[str] | None = None,
    key: str | None = None,
    session_id: str | None = None,
    labile: bool = False,
    metadata: dict[str, Any] | None = None,
    namespace: str | None = "default",
    age_hours: float = 1.0,
) -> Any:
    ts = datetime.now(UTC) - timedelta(hours=age_hours)
    ents = [
        EntityMention(text=e, entity_type="CONCEPT", normalized=e.lower()) for e in (entities or [])
    ]
    rec = MemoryRecordCreate(
        tenant_id=tenant_id,
        namespace=namespace,
        source_session_id=session_id,
        type=MemoryType.EPISODIC_EVENT,
        text=text,
        key=key,
        embedding=embedding,
        entities=ents,
        metadata=dict(metadata or {}),
        timestamp=ts,
        confidence=0.88,
        importance=0.80,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )
    created = await store.upsert(rec)
    if labile:
        await store.update(created.id, {"labile": True}, increment_version=False)
        created = await store.get_by_id(created.id)
    return created


class TestAnalyticalDrivesAndZeroIdleWriteChurn:
    @pytest.mark.asyncio
    async def test_social_inhibition_exponential_decay_and_foreground_bump(self) -> None:
        store = await _make_sqlite_store()
        try:
            tracker = SalienceActivityTracker()
            ctrl = HomeostaticDriveController(
                store,
                settings=_drive_settings(),
                activity_tracker=tracker,
            )
            t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
            await ctrl.adapter.apply_drive_mutation(
                "t_soc",
                lambda cur: {**cur, "social_inhibition": 0.80, "updated_at": t0},
            )

            s0 = await ctrl.evaluate("t_soc", now=t0)
            assert s0.social_inhibition == pytest.approx(0.80, abs=1e-4)

            s2h = await ctrl.evaluate("t_soc", now=t0 + timedelta(hours=2))
            assert s2h.social_inhibition == pytest.approx(0.40, abs=1e-4)

            s6h = await ctrl.evaluate("t_soc", now=t0 + timedelta(hours=6))
            assert s6h.social_inhibition == pytest.approx(0.10, abs=1e-4)

            async with tracker.track_foreground("t_soc"):
                assert tracker.in_flight_count("t_soc") == 1
                s_fg = await ctrl.evaluate("t_soc", now=t0 + timedelta(hours=6))
                assert s_fg.social_inhibition == pytest.approx(0.45, abs=1e-4)
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_unconsolidated_load_scales_with_seq_and_fuses_debt_ledger(self) -> None:
        store = await _make_sqlite_store()
        try:
            ctrl_no_debt = HomeostaticDriveController(store, settings=_drive_settings())
            s_half = await ctrl_no_debt.evaluate("t_debt", write_seq=8)
            assert s_half.unconsolidated_load == pytest.approx(0.5, abs=1e-4)
            assert s_half.unconsolidated_delta == 8

            ledger = ConsolidationDebtLedger(count_threshold=10, age_threshold_seconds=600.0)
            t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
            for idx in range(8):
                ledger.record_pending_episode(
                    "t_debt",
                    "default",
                    episode_id=f"ep_{idx}",
                    created_at=t0 - timedelta(minutes=15),
                )
            ledger.record_skipped_window("t_debt", "default", now=t0)
            snap = ledger.get_snapshot("t_debt", "default", now=t0)
            assert snap.debt_score > 0.0

            ctrl_with_debt = HomeostaticDriveController(
                store,
                settings=_drive_settings(),
                debt_ledger=ledger,
            )
            s_fused = await ctrl_with_debt.evaluate("t_debt", write_seq=4, now=t0)
            expected = min(1.0, 0.75 * (4.0 / 16.0) + 0.25 * min(1.0, snap.debt_score))
            assert s_fused.unconsolidated_load == pytest.approx(expected, abs=1e-4)

            # Retained previous unconsolidated_load decays slowly when uncons_delta > 0
            await ctrl_with_debt.adapter.apply_drive_mutation(
                "t_debt",
                lambda cur: {**cur, "unconsolidated_load": 0.90, "updated_at": t0},
            )
            s_retained = await ctrl_with_debt.evaluate(
                "t_debt",
                write_seq=1,
                now=t0 + timedelta(minutes=10),
            )
            assert s_retained.unconsolidated_load > 0.75
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_idle_evaluate_performs_zero_writes_and_handles_flags_and_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _make_sqlite_store()
        try:
            ctrl = HomeostaticDriveController(store, settings=_drive_settings())
            mut_calls = 0
            orig_mut = ctrl.adapter.apply_drive_mutation

            async def _spy_mut(tenant_id: str, fn: Any) -> dict[str, Any]:
                nonlocal mut_calls
                mut_calls += 1
                return await orig_mut(tenant_id, fn)

            monkeypatch.setattr(ctrl.adapter, "apply_drive_mutation", _spy_mut)

            # Repeated idle evaluate(flush_pending=True) with no pending impulses -> 0 writes
            for _ in range(5):
                st = await ctrl.evaluate("t_idle", write_seq=0, open_goals=[], flush_pending=True)
                assert st.dominant_drive == "none"
                assert st.recommended_effector == "none"
                assert st.above_threshold is False
            assert mut_calls == 0

            # flush_pending=False previews pending impulse without mutating persisted row
            ctrl.record_write_impulse(
                "t_idle",
                chunks_stored=2,
                new_goals=["Prepare migration plan"],
                has_pending_conflict=True,
                has_error=True,
            )
            preview = await ctrl.evaluate("t_idle", write_seq=1, flush_pending=False)
            assert mut_calls == 0
            assert preview.social_inhibition > 0.0
            assert preview.epistemic_uncertainty > 0.0
            assert preview.open_goal_count >= 1

            # Flush once, then idle evaluate again -> exactly 1 write total
            await ctrl.evaluate("t_idle", write_seq=1, flush_pending=True)
            assert mut_calls == 1
            await ctrl.evaluate("t_idle", write_seq=1, flush_pending=True)
            assert mut_calls == 1

            # Requeue pending impulses if apply_drive_mutation raises
            ctrl.record_contradiction_impulse("t_err", count=2)
            ctrl.record_write_impulse("t_err", new_goals=["Recover state"])
            ctrl.record_rpe_impulse("t_err", rpe_delta=-0.5, labile_count=1, memory_ids=["m1"])

            async def _failing_mut(_tid: str, _fn: Any) -> dict[str, Any]:
                raise RuntimeError("transient db error")

            monkeypatch.setattr(ctrl.adapter, "apply_drive_mutation", _failing_mut)
            with pytest.raises(RuntimeError, match="transient db error"):
                await ctrl.evaluate("t_err", write_seq=1, flush_pending=True)

            # Pending impulses were preserved via _requeue_pending
            ctrl.record_outreach_dispatched("t_err", count=1)
            monkeypatch.setattr(ctrl.adapter, "apply_drive_mutation", _spy_mut)
            recovered = await ctrl.evaluate("t_err", write_seq=1, flush_pending=True)
            assert recovered.epistemic_uncertainty > 0.5
            assert recovered.social_inhibition > 0.2

            # Feature/env flag toggles & utility helpers
            assert ctrl.is_enabled() is True
            monkeypatch.setenv("FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED", "false")
            assert ctrl.is_enabled() is False
            monkeypatch.delenv("FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED")
            ctrl_off = HomeostaticDriveController(
                store, settings=_drive_settings(drives_enabled=False)
            )
            assert ctrl_off.is_enabled() is False
            ctrl_feat_off = HomeostaticDriveController(
                store,
                settings=SimpleNamespace(
                    dmn=SimpleNamespace(drives_enabled=True),
                    features=SimpleNamespace(dmn_homeostatic_drives_enabled=False),
                ),
            )
            assert ctrl_feat_off.is_enabled() is False
            assert _clamp01("bad", default=0.3) == 0.3
            assert _clamp01(float("nan"), default=0.2) == 0.2
            assert _ensure_utc(None) is None
            naive = datetime(2026, 1, 1, 0, 0)
            assert _ensure_utc(naive).tzinfo == UTC
        finally:
            await store.close()


class TestFocusCappedWritesVsOutreachSocialInhibition:
    @pytest.mark.asyncio
    async def test_25_consecutive_write_impulses_cap_focus_social_inhibition_at_035(self) -> None:
        store = await _make_sqlite_store()
        try:
            ctrl = HomeostaticDriveController(store, settings=_drive_settings())
            # 25 batched write impulses
            for _ in range(25):
                ctrl.record_write_impulse("t_focus", chunks_stored=4)
            state_batched = await ctrl.evaluate("t_focus", write_seq=25)
            assert state_batched.social_inhibition <= 0.35
            assert state_batched.outreach_suppressed is False

            # 25 more flushed individually across turns
            t0 = state_batched.updated_at
            for idx in range(25):
                ctrl.record_write_impulse("t_focus", chunks_stored=4)
                st = await ctrl.evaluate(
                    "t_focus",
                    write_seq=26 + idx,
                    now=t0 + timedelta(seconds=idx + 1),
                )
                assert st.social_inhibition <= 0.35
                assert st.outreach_suppressed is False
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_dismiss_snooze_suppresses_outreach_and_ack_reduces_by_030(self) -> None:
        store = await _make_sqlite_store()
        try:
            settings = _drive_settings()
            ctrl = HomeostaticDriveController(store, settings=settings)
            dispatcher = ProactiveOutreachDispatcher(store, settings=settings, adapter=ctrl.adapter)

            # dismiss (+0.65) + snooze (+0.40) -> clamped to 1.0 >= 0.85
            ctrl.record_outreach_feedback("t_out", action="dismiss")
            ctrl.record_outreach_feedback("t_out", action="snooze")
            st_suppressed = await ctrl.evaluate("t_out", write_seq=1)
            assert st_suppressed.social_inhibition >= 0.85
            assert st_suppressed.outreach_suppressed is True

            suppressed_item = await dispatcher.enqueue(
                "t_out",
                verdict="contradiction_candidate",
                urgency="high",
                confidence=0.95,
                insight_summary="Conflict detected in deployment schedule.",
                source_ids=["ep-1"],
                social_inhibition=st_suppressed.social_inhibition,
            )
            assert suppressed_item is None

            # ack reduces social_inhibition by -0.30 (1.0 -> 0.70, < 0.85)
            t_ack = st_suppressed.updated_at
            ctrl.record_outreach_feedback("t_out", action="ack")
            st_acked = await ctrl.evaluate("t_out", write_seq=1, now=t_ack)
            assert st_acked.social_inhibition == pytest.approx(0.70, abs=1e-4)
            assert st_acked.outreach_suppressed is False

            suppressed_flag, eff_conf, eff_max = ctrl.compute_outreach_modulation(
                st_acked.social_inhibition
            )
            assert suppressed_flag is False
            assert eff_conf > 0.80
            assert eff_max >= 1

            # Enqueue succeeds once confidence clears modulated eff_min_conf
            allowed_item = await dispatcher.enqueue(
                "t_out",
                verdict="contradiction_candidate",
                urgency="high",
                confidence=0.98,
                insight_summary="Confirmed scheduling conflict needs attention.",
                source_ids=["ep-2"],
                social_inhibition=st_acked.social_inhibition,
            )
            assert allowed_item is not None

            # Worker ack_outreach updates drive controller via record_outreach_feedback
            worker = DMNWorker(
                store,
                settings=settings,
                resource_probe=_eligible_probe(),
                drive_controller=ctrl,
                outreach_dispatcher=dispatcher,
            )
            acked = await worker.ack_outreach("t_out", allowed_item.id, action="ack")
            assert acked is not None
            assert acked.status == "acked"
        finally:
            await store.close()


class TestSeparateConsolidatedVsExploredSeqInvariant:
    @pytest.mark.asyncio
    async def test_16_episodes_trigger_sleep_consolidation_and_preserve_last_explored_seq(
        self,
    ) -> None:
        store = await _make_sqlite_store()
        try:
            settings = _drive_settings(cooldown_seconds=0.0, drive_reflex_cooldown_seconds=45.0)
            tracker = SalienceActivityTracker()

            windowed = SimpleNamespace(
                consolidate_tenant=AsyncMock(
                    return_value={"episodes_consolidated": 16, "facts_created": 3}
                )
            )
            forgetting = SimpleNamespace(
                run_forgetting=AsyncMock(
                    return_value=SimpleNamespace(
                        result=SimpleNamespace(memories_deleted=0, memories_archived=2)
                    )
                )
            )
            llm = SimpleNamespace(
                complete_json=AsyncMock(
                    return_value={
                        "verdict": "cross_episode_link",
                        "confidence": 0.86,
                        "urgency": "low",
                        "evidence_quote_a": "Episode zero covered Redis cluster latency spikes",
                        "evidence_quote_b": "Episode fifteen covered connection pool exhaustion",
                        "shared_mechanism": "Redis pool saturation amplifies tail latency",
                        "condition_cue": "debugging Redis connection pool latency spikes",
                        "insight_summary": "Redis pool saturation linked to cluster latency spikes.",
                    }
                )
            )

            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=_eligible_probe(),
                llm_client=llm,
                settings=settings,
                windowed_consolidator=windowed,
                forgetting_worker=forgetting,
            )

            tid = "t_sleep"
            for i in range(16):
                async with tracker.track_foreground(tid, is_mutation=True, store=store):
                    angle_vec = [
                        1.0 if i % 4 == 0 else 0.25,
                        1.0 if i % 4 == 1 else 0.25,
                        1.0 if i % 4 == 2 else 0.25,
                        1.0 if i % 4 == 3 else 0.25,
                    ]
                    text = (
                        "Episode zero covered Redis cluster latency spikes"
                        if i == 0
                        else (
                            "Episode fifteen covered connection pool exhaustion"
                            if i == 15
                            else f"Routine service observation number {i} for subsystem {i % 5}"
                        )
                    )
                    await _seed_episode(
                        store,
                        tid,
                        text,
                        embedding=angle_vec,
                        entities=[f"Service{i % 5}", f"Tag{i}"],
                        session_id=f"sess_{i}",
                        age_hours=float(16 - i),
                    )

            drives_before = await worker.get_drives(tid)
            assert drives_before.unconsolidated_load == pytest.approx(1.0, abs=1e-4)
            assert drives_before.recommended_effector == "sleep_consolidation"

            # auto / force=False selects sleep_consolidation and drops unconsolidated_load < 0.25
            resp_sleep = await worker.run_cycle(tid, force=False, effector="auto")
            assert resp_sleep.status == "completed"
            assert resp_sleep.selected_effector == "sleep_consolidation"
            assert resp_sleep.rem_episodes_consolidated == 16
            assert resp_sleep.rem_facts_created == 3
            assert resp_sleep.forgetting_compressed == 2
            assert resp_sleep.drives_after is not None
            assert resp_sleep.drives_after.unconsolidated_load < 0.25

            # Critical invariant: last_explored_seq remains 0!
            state_after_sleep = await worker.adapter.get_state(tid)
            assert state_after_sleep["write_seq"] == 16
            assert state_after_sleep["last_explored_seq"] == 0

            # Subsequent deep-idle full_rem_cycle still runs Stage-2 Mind-Wandering (NOT quiescent)
            resp_rem = await worker.run_cycle(tid, force=False, effector="full_rem_cycle")
            assert resp_rem.status == "completed"
            assert resp_rem.selected_effector == "full_rem_cycle"
            assert resp_rem.pairs_evaluated >= 1

            state_after_rem = await worker.adapter.get_state(tid)
            assert state_after_rem["last_explored_seq"] == 16

            # Now repeat full_rem_cycle is quiescent
            resp_quiescent = await worker.run_cycle(tid, force=False, effector="full_rem_cycle")
            assert resp_quiescent.status == "quiescent"
        finally:
            await store.close()


class TestEpistemicVerificationAndHabituationGuard:
    @pytest.mark.asyncio
    async def test_epistemic_verification_under_high_si_and_habituation_guard(self) -> None:
        store = await _make_sqlite_store()
        try:
            settings = _drive_settings(drive_reflex_cooldown_seconds=5.0)
            llm = SimpleNamespace(
                complete_json=AsyncMock(
                    return_value={
                        "condition_cue": "checking production database failover region setting",
                        "clarifying_question": "Should primary failover target us-east-1 or us-west-2?",
                        "confidence": 0.91,
                        "urgency": "high",
                    }
                )
            )
            worker = DMNWorker(
                store,
                resource_probe=_eligible_probe(),
                llm_client=llm,
                settings=settings,
            )

            tid = "t_epi"
            labile_rec = await _seed_episode(
                store,
                tid,
                "Production failover uses us-east-1 secondary cluster.",
                labile=True,
                entities=["failover", "us-east-1"],
            )
            contra_rec = await _seed_episode(
                store,
                tid,
                "Conflicting hypothesis: failover was migrated to us-west-2.",
                key="dmn_contradiction:failover_region",
                metadata={
                    "epistemic_state": "pending",
                    "dmn_contradiction_candidate": True,
                    "evidence_ids": [str(labile_rec.id)],
                },
                entities=["failover", "us-west-2"],
            )

            # Negative RPE + high social_inhibition (0.90)
            worker.drive_controller.record_rpe_impulse(
                tid,
                rpe_delta=-0.65,
                labile_count=1,
                memory_ids=[str(labile_rec.id)],
            )
            await worker.adapter.apply_drive_mutation(
                tid,
                lambda cur: {**cur, "social_inhibition": 0.90, "updated_at": datetime.now(UTC)},
            )

            drives_before = await worker.get_drives(tid)
            assert drives_before.epistemic_uncertainty >= 0.65
            assert drives_before.recommended_effector == "epistemic_verification"
            assert drives_before.social_inhibition >= 0.85

            resp1 = await worker.run_cycle(tid, force=False)
            assert resp1.status == "completed"
            assert resp1.selected_effector == "epistemic_verification"
            assert resp1.clarifications_armed >= 1
            assert resp1.prospective_triggers_armed >= 1
            assert resp1.outreach_queued == 0
            assert resp1.drives_after is not None
            assert resp1.drives_after.epistemic_uncertainty < 0.25

            drive_row = await worker.adapter.get_drives(tid)
            addressed = set(drive_row["addressed_conflict_ids"])
            assert f"labile:{labile_rec.id}" in addressed
            assert f"contra:{contra_rec.id}" in addressed

            calls_after_first = llm.complete_json.await_count
            assert calls_after_first >= 1

            # Advance past reflex cooldown -> habituation guard returns quiescent with 0 LLM calls
            worker._last_run_at[tid] = datetime.now(UTC) - timedelta(seconds=60)
            resp2 = await worker.run_cycle(tid, force=False, effector="epistemic_verification")
            assert resp2.status == "quiescent"
            assert llm.complete_json.await_count == calls_after_first

            # New unaddressed conflict inside cooldown window triggers reflex cooldown
            await _seed_episode(
                store,
                tid,
                "Fresh contradiction inside cooldown window.",
                key="dmn_contradiction:fresh_cd",
                metadata={"epistemic_state": "pending", "dmn_contradiction_candidate": True},
            )
            worker._last_run_at[tid] = datetime.now(UTC)
            resp_cd = await worker.run_cycle(tid, force=False, effector="epistemic_verification")
            assert resp_cd.status == "cooldown"
            assert llm.complete_json.await_count == calls_after_first
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_epistemic_verification_low_si_queues_outreach_and_handles_llm_fallback(
        self,
    ) -> None:
        store = await _make_sqlite_store()
        try:
            settings = _drive_settings()
            failing_llm = SimpleNamespace(
                complete_json=AsyncMock(side_effect=RuntimeError("llm timeout"))
            )
            worker = DMNWorker(
                store,
                resource_probe=_eligible_probe(),
                llm_client=failing_llm,
                settings=settings,
            )
            tid = "t_epi_low_si"
            await _seed_episode(
                store,
                tid,
                "API token rotation policy specifies 30 days vs 90 days.",
                key="dmn_contradiction:token_ttl",
                metadata={"epistemic_state": "pending", "dmn_contradiction_candidate": True},
            )
            resp = await worker.run_cycle(tid, force=True, effector="epistemic_verification")
            assert resp.status == "completed"
            assert resp.clarifications_armed == 1
            assert resp.outreach_queued == 1
            assert len(_extract_anchor_words("API token rotation")) >= 2
        finally:
            await store.close()


class TestGoalPreparationSynapticKVAndVacationGuard:
    @pytest.mark.asyncio
    async def test_goal_preparation_warms_synaptic_kv_without_access_and_14day_vacation_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await _make_sqlite_store()
        try:
            goal_text = "Finalize Kubernetes zero-downtime rollout checklist"
            ep = await _seed_episode(
                store,
                "t_goal",
                "Blue-green ingress drain timeout must be 45 seconds before pod termination.",
                key="k8s_drain_policy",
                entities=["Kubernetes", "ingress"],
            )
            await _seed_episode(
                store,
                "t_goal",
                f"[Goal] {goal_text}",
                key="goal_k8s_rollout",
                metadata={"is_goal": True, "goal": goal_text},
            )
            assert ep.access_count == 0

            wm = WorkingMemoryManager()
            wm_state = await wm.get_state("t_goal", "default")
            wm_state.active_goals.append(goal_text)
            await wm._persist_state("t_goal", "default", wm_state)

            ic = IntrinsicController(synaptic_kv=SynapticKVManager())

            retrieve_calls: list[dict[str, Any]] = []

            async def _fake_retrieve(**kwargs: Any) -> SimpleNamespace:
                retrieve_calls.append(dict(kwargs))
                return SimpleNamespace(
                    constraints=[],
                    facts=[],
                    preferences=[],
                    recent_episodes=[SimpleNamespace(record=ep)],
                )

            retriever = SimpleNamespace(retrieve=_fake_retrieve)
            settings = _drive_settings(
                prewarm_inference_kv_cache=True,
                llm_base_url="http://127.0.0.1:8001/v1",
            )
            apc_posts: list[tuple[str, dict[str, Any]]] = []

            class _FakeHTTPClient:
                def __init__(self, **_kwargs: Any) -> None:
                    pass

                async def __aenter__(self) -> _FakeHTTPClient:
                    return self

                async def __aexit__(self, *_exc: Any) -> None:
                    return None

                async def post(self, url: str, json: dict[str, Any]) -> SimpleNamespace:
                    apc_posts.append((url, json))
                    return SimpleNamespace(status_code=200)

            monkeypatch.setattr(httpx, "AsyncClient", _FakeHTTPClient)

            fact_store = SQLiteFactStore(store)
            worker = DMNWorker(
                store,
                resource_probe=_eligible_probe(),
                settings=settings,
                working_memory=wm,
                retriever=retriever,
                intrinsic_controller=ic,
                fact_store=fact_store,
            )
            await worker.adapter.bump_write_seq("t_goal")
            t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
            await worker.adapter.apply_drive_mutation(
                "t_goal",
                lambda cur: {
                    **cur,
                    "open_goal_count": 1,
                    "open_goals_anchor_at": t0,
                    "updated_at": t0,
                },
            )

            # Evaluate at t0 + 2h -> goal_urgency >= 0.65 -> goal_preparation
            drives_2h = await worker.get_drives("t_goal", now=t0 + timedelta(hours=2))
            assert drives_2h.goal_urgency >= 0.65
            assert drives_2h.recommended_effector == "goal_preparation"

            resp = await worker.run_cycle("t_goal", force=False, effector="goal_preparation")
            assert resp.status == "completed"
            assert resp.selected_effector == "goal_preparation"
            assert resp.kv_prefixes_warmed >= 1
            assert resp.goals_prepared >= 1
            assert resp.prospective_triggers_armed >= 1

            # Verify record_access=False was passed and episodic access_count remained 0
            assert len(retrieve_calls) >= 1
            assert all(call.get("record_access") is False for call in retrieve_calls)
            ep_after = await store.get_by_id(ep.id)
            assert ep_after is not None
            assert ep_after.access_count == 0

            # SynapticKVManager warmed engram entries into hot cache + localhost APC prewarmed
            assert len(ic.synaptic_kv._hot_cache) >= 1
            assert any(
                entry.canonical_text.startswith("[ENGRAM:")
                for entry in ic.synaptic_kv._hot_cache.values()
            )
            assert len(apc_posts) >= 1
            assert apc_posts[0][0] == "http://127.0.0.1:8001/v1/completions"
            assert "<synaptic_memory_kv_prefix>" in apc_posts[0][1]["prompt"]
            assert "</synaptic_memory_kv_prefix>" in apc_posts[0][1]["prompt"]

            # Watermark stamped at write_seq == 1
            drive_row = await worker.adapter.get_drives("t_goal")
            ghash = compute_goal_hash(goal_text)
            assert drive_row["prepared_goal_watermarks"][ghash] == 1
            prepared_at = drive_row["updated_at"]

            # 14-day vacation guard: NO new writes -> goal_urgency <= 0.15, above_threshold False
            vac_time = prepared_at + timedelta(days=14)
            drives_vac = await worker.drive_controller.evaluate(
                "t_goal",
                write_seq=1,
                open_goals=[goal_text],
                now=vac_time,
            )
            assert drives_vac.goal_urgency <= 0.15
            assert drives_vac.above_threshold is False

            # Repeat cycle past cooldown without new writes -> quiescent
            worker._last_run_at["t_goal"] = datetime.now(UTC) - timedelta(seconds=120)
            resp_vac = await worker.run_cycle("t_goal", force=False, effector="goal_preparation")
            assert resp_vac.status == "quiescent"

            # New write_seq bump re-enables upward drift
            drives_rearmed = await worker.drive_controller.evaluate(
                "t_goal",
                write_seq=2,
                open_goals=[goal_text],
                now=vac_time + timedelta(hours=2),
            )
            assert drives_rearmed.goal_urgency >= 0.65
            assert drives_rearmed.above_threshold is True
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_retrieve_goal_packet_typeerror_fallback(self) -> None:
        store = await _make_sqlite_store()
        try:

            async def _legacy_retrieve(tenant_id: str, query: str, max_results: int = 8) -> Any:
                return SimpleNamespace(
                    constraints=[],
                    facts=[],
                    preferences=[],
                    recent_episodes=[],
                    query=f"{tenant_id}:{query}:{max_results}",
                )

            worker = DMNWorker(
                store,
                settings=_drive_settings(),
                retriever=SimpleNamespace(retrieve=_legacy_retrieve),
            )
            pkt = await worker._retrieve_goal_packet(
                "t_legacy",
                "Ship docs",
                namespace="ns",
                records=[],
                token=None,
            )
            assert pkt.query == "t_legacy:Ship docs:8"
        finally:
            await store.close()


class TestTwoTierPollColdStartPreemptionAndResourceVeto:
    @pytest.mark.asyncio
    async def test_two_tier_poll_once_tier_a_vs_tier_b_and_resource_probe_veto(self) -> None:
        store = await _make_sqlite_store()
        try:
            tracker = SalienceActivityTracker()
            settings = _drive_settings(
                drive_min_quiet_seconds=30.0,
                idle_quiet_seconds=300.0,
                run_rem_consolidation=False,
                run_rem_forgetting=False,
            )
            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=_eligible_probe(eligible=True),
                settings=settings,
            )

            # Tier A tenant: quiet 45s (< 300s) + high unconsolidated_load
            for i in range(16):
                await worker.adapter.bump_write_seq("t_tier_a")
                await _seed_episode(store, "t_tier_a", f"Tier A event {i}")
            tracker.register_tenant("t_tier_a")
            tracker._last_activity_at["t_tier_a"] = datetime.now(UTC) - timedelta(seconds=45)

            # Calm tenant: quiet 45s (< 300s), below threshold -> skipped
            await worker.adapter.bump_write_seq("t_calm")
            tracker.register_tenant("t_calm")
            tracker._last_activity_at["t_calm"] = datetime.now(UTC) - timedelta(seconds=45)

            results_tier_a = await worker.poll_once()
            assert len(results_tier_a) == 1
            assert results_tier_a[0].tenant_id == "t_tier_a"
            assert results_tier_a[0].selected_effector == "sleep_consolidation"

            # Calm tenant reaches Tier B deep idle (>= 300s) -> full_rem_cycle
            tracker._last_activity_at["t_calm"] = datetime.now(UTC) - timedelta(seconds=350)
            results_tier_b = await worker.poll_once()
            tier_b_by_tid = {r.tenant_id: r for r in results_tier_b}
            assert "t_calm" in tier_b_by_tid
            assert tier_b_by_tid["t_calm"].selected_effector == "full_rem_cycle"

            # ResourceProbe(eligible=False) hard-vetoes even 1.0 drive tension
            worker_busy = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=_eligible_probe(eligible=False, block_reason="gpu_busy:92.0%"),
                settings=settings,
            )
            for _ in range(16):
                await worker_busy.adapter.bump_write_seq("t_veto")
            resp_veto = await worker_busy.run_cycle("t_veto", force=False)
            assert resp_veto.status == "resource_busy"
            assert resp_veto.block_reason == "gpu_busy:92.0%"
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_salience_preemption_cancels_mid_llm_epistemic_verification(self) -> None:
        store = await _make_sqlite_store()
        try:
            tracker = SalienceActivityTracker()
            llm_entered = asyncio.Event()

            async def _slow_llm(_prompt: str) -> dict[str, Any]:
                llm_entered.set()
                await asyncio.sleep(5.0)
                return {}

            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=_eligible_probe(eligible=True),
                llm_client=SimpleNamespace(complete_json=_slow_llm),
                settings=_drive_settings(),
            )
            await _seed_episode(
                store,
                "t_preempt",
                "Contradiction waiting on slow LLM check.",
                key="dmn_contradiction:slow",
                metadata={"epistemic_state": "pending", "dmn_contradiction_candidate": True},
            )
            await _seed_episode(
                store,
                "t_preempt",
                "Second labile conflict.",
                labile=True,
            )

            cycle_task = asyncio.create_task(
                worker.run_cycle("t_preempt", force=False, effector="epistemic_verification")
            )
            await asyncio.wait_for(llm_entered.wait(), timeout=2.0)

            async with tracker.track_foreground("t_preempt"):
                pass

            resp = await asyncio.wait_for(cycle_task, timeout=2.0)
            assert resp.status == "preempted"
            assert resp.preempted is True
            assert resp.block_reason == "foreground_salience_preempted"
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_cold_start_worker_discovers_persisted_tenants(self) -> None:
        store = await _make_sqlite_store()
        try:
            # Persist active tenants directly in SQLite before worker exists
            await store.dmn_bump_write_seq("cold_tenant_a")
            await store.dmn_apply_drive_mutation(
                "cold_tenant_b",
                lambda cur: {
                    **cur,
                    "epistemic_uncertainty": 0.75,
                    "updated_at": datetime.now(UTC),
                },
            )
            await _seed_episode(
                store,
                "cold_tenant_b",
                "Unresolved contradiction discovered after restart.",
                key="dmn_contradiction:cold",
                metadata={"epistemic_state": "pending", "dmn_contradiction_candidate": True},
            )

            cold_tracker = SalienceActivityTracker()
            assert cold_tracker.known_tenants() == []

            worker = DMNWorker(
                store,
                activity_tracker=cold_tracker,
                resource_probe=_eligible_probe(eligible=True),
                settings=_drive_settings(run_rem_consolidation=False, run_rem_forgetting=False),
            )
            discovered = await worker.adapter.list_known_tenants(limit=50)
            assert {"cold_tenant_a", "cold_tenant_b"}.issubset(set(discovered))

            results = await worker.poll_once()
            by_tid = {r.tenant_id: r for r in results}
            assert by_tid["cold_tenant_a"].status == "completed"
            assert by_tid["cold_tenant_b"].status == "completed"
            assert by_tid["cold_tenant_b"].selected_effector == "epistemic_verification"
        finally:
            await store.close()


class TestOrchestratorHooksAndInMemoryAdapterFallback:
    @pytest.mark.asyncio
    async def test_orchestrator_write_feedback_and_dmn_drives_hooks(self) -> None:
        store = await _make_sqlite_store()
        try:
            emb = MockEmbeddingClient(dimensions=64)
            orch = await MemoryOrchestrator.create_lite(store, emb, llm_client=None)
            tid = "t_orch"

            w1 = await orch.write(
                tid,
                "Complete SOC2 compliance evidence collection by Friday.",
                metadata={"goal": "Complete SOC2 compliance evidence collection"},
            )
            assert w1["chunks_created"] >= 1

            drives_after_write = await orch.dmn_drives(tid)
            assert drives_after_write.open_goal_count >= 1
            assert drives_after_write.goal_urgency > 0.0
            assert drives_after_write.unconsolidated_delta >= 1
            assert 0.0 < drives_after_write.social_inhibition <= 0.35

            ep = await _seed_episode(store, tid, "Staging endpoint uses port 8443.")

            # Negative RPE elevates epistemic_uncertainty
            await orch.feedback(
                tid,
                outcome_reward=0.0,
                expected_reward=1.0,
                query="What port does staging use?",
                memory_ids=[str(ep.id)],
            )
            drives_neg_rpe = await orch.dmn_drives(tid)
            assert drives_neg_rpe.epistemic_uncertainty > 0.35
            assert drives_neg_rpe.unaddressed_conflict_count >= 1

            # Positive RPE trims epistemic_uncertainty and social_inhibition
            prev_epi = drives_neg_rpe.epistemic_uncertainty
            prev_soc = drives_neg_rpe.social_inhibition
            await orch.feedback(
                tid,
                outcome_reward=1.0,
                expected_reward=0.1,
                query="Confirm staging port",
            )
            drives_pos_rpe = await orch.dmn_drives(tid)
            assert drives_pos_rpe.epistemic_uncertainty <= prev_epi
            assert drives_pos_rpe.social_inhibition <= prev_soc
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_in_memory_dmn_store_adapter_drive_methods(self) -> None:
        adapter = DMNStoreAdapter(store=None)

        initial = await adapter.get_drives("mem_t1")
        assert initial["tenant_id"] == "mem_t1"
        assert initial["epistemic_uncertainty"] == 0.0
        assert initial["addressed_conflict_ids"] == []
        assert initial["prepared_goal_watermarks"] == {}
        assert initial["updated_at"].tzinfo == UTC

        many_cids = [f"cid_{i}" for i in range(140)]
        many_wms = {f"gh_{i}": i for i in range(75)}
        many_wms["bad"] = "not-an-int"  # type: ignore[assignment]
        mutated = await adapter.apply_drive_mutation(
            "mem_t1",
            lambda cur: {
                **cur,
                "epistemic_uncertainty": 1.8,
                "social_inhibition": -0.4,
                "last_consolidated_seq": 5,
                "open_goal_count": 2,
                "addressed_conflict_ids": many_cids,
                "prepared_goal_watermarks": many_wms,
            },
        )
        assert mutated["epistemic_uncertainty"] == 1.0
        assert mutated["social_inhibition"] == 0.0
        assert mutated["last_consolidated_seq"] == 5
        assert len(mutated["addressed_conflict_ids"]) == 128
        assert len(mutated["prepared_goal_watermarks"]) == 64

        await adapter.bump_write_seq("mem_t2")
        await adapter.apply_drive_mutation(
            "mem_t3",
            lambda cur: {**cur, "goal_urgency": 0.4},
        )

        assert await adapter.list_known_tenants(limit=0) == []
        known = await adapter.list_known_tenants(limit=10)
        assert set(known) == {"mem_t1", "mem_t2", "mem_t3"}

        # Ensure broken store methods gracefully fall back to in-memory drives
        broken_store = MagicMock()
        broken_store.dmn_get_or_init_drives = AsyncMock(side_effect=RuntimeError("boom"))
        broken_store.dmn_apply_drive_mutation = AsyncMock(side_effect=RuntimeError("boom"))
        broken_store.dmn_list_known_tenants = AsyncMock(side_effect=RuntimeError("boom"))
        fb_adapter = DMNStoreAdapter(broken_store)
        await fb_adapter.apply_drive_mutation("fb_t", lambda cur: {**cur, "goal_urgency": 0.5})
        assert (await fb_adapter.get_drives("fb_t"))["goal_urgency"] == 0.5
        assert "fb_t" in await fb_adapter.list_known_tenants(limit=10)


class TestWorkerGoalSourcesAndGatesCoverage:
    @pytest.mark.asyncio
    async def test_goal_preparation_with_llm_obligations_facts_and_graph_store(self) -> None:
        store = await _make_sqlite_store()
        try:
            graph_store = SQLiteGraphStore(store)
            obligation_ledger = SimpleNamespace(
                _obligations={
                    "ob1": SimpleNamespace(
                        tenant_id="t_cov",
                        status="owed",
                        closed_at=None,
                        obligation_key="deliver_report",
                        expected_artifact_id="q4_summary",
                    ),
                    "ob_other": SimpleNamespace(
                        tenant_id="other_tenant",
                        status="owed",
                        closed_at=None,
                        obligation_key="ignored",
                        expected_artifact_id="",
                    ),
                }
            )
            fact_store = SimpleNamespace(
                get_facts_by_categories=AsyncMock(
                    return_value=[
                        SimpleNamespace(
                            is_current=True,
                            category="goal",
                            subject="user",
                            predicate="wants",
                            value="Audit IAM permissions",
                        ),
                        SimpleNamespace(
                            is_current=False,
                            category="goal",
                            subject="user",
                            predicate="wanted",
                            value="Old goal",
                        ),
                    ]
                )
            )
            llm = SimpleNamespace(
                complete_json=AsyncMock(
                    return_value={
                        "condition_cue": "reviewing IAM role permissions",
                        "next_step": "Check least-privilege policies for prod roles.",
                        "confidence": 0.89,
                    }
                )
            )
            cw = SimpleNamespace(
                consolidate=AsyncMock(
                    return_value=SimpleNamespace(
                        episodes_sampled=2, facts_created=1, swr_links_created=1
                    )
                )
            )
            tomb_calls: list[str] = []
            worker = DMNWorker(
                store,
                resource_probe=_eligible_probe(),
                llm_client=llm,
                settings=_drive_settings(run_rem_consolidation=True, run_rem_forgetting=True),
                consolidation_worker=cw,
                forgetting_worker=SimpleNamespace(
                    run_forgetting=AsyncMock(
                        return_value=SimpleNamespace(
                            result=SimpleNamespace(memories_deleted=1, memories_archived=0)
                        )
                    )
                ),
                graph_store=graph_store,
                fact_store=fact_store,
                obligation_ledger=obligation_ledger,
                on_tombstones_propagated=lambda tid: tomb_calls.append(tid),
            )
            await _seed_episode(store, "t_cov", "Baseline security context episode.")
            await worker.adapter.bump_write_seq("t_cov")

            resp_goal = await worker.run_cycle("t_cov", force=True, effector="goal_preparation")
            assert resp_goal.status == "completed"
            assert resp_goal.goals_prepared >= 2
            assert llm.complete_json.await_count >= 1

            resp_sleep = await worker.run_cycle("t_cov", force=True, effector="sleep_consolidation")
            assert resp_sleep.status == "completed"
            assert resp_sleep.rem_episodes_consolidated == 2
            assert resp_sleep.rem_swr_links == 1
            assert resp_sleep.forgetting_compressed == 1
            assert tomb_calls == ["t_cov"]

            # Status reflects drives and quiescent/idle state
            status = await worker.get_status("t_cov")
            assert status.drives is not None
            assert status.tenant_id == "t_cov"

            # Disabled, foreground active, budget exhausted, and lease busy gates
            worker_off = DMNWorker(
                store,
                resource_probe=_eligible_probe(),
                settings=_drive_settings(enabled=False),
            )
            assert (await worker_off.run_cycle("t_cov", force=False)).status == "disabled"
            assert (await worker_off.get_status("t_cov")).state == "disabled"

            await worker.adapter.bump_write_seq("t_cov")
            worker._last_run_at["t_cov"] = datetime.now(UTC) - timedelta(seconds=120)
            await worker.adapter.update_state("t_cov", tokens_delta=25000)
            resp_budget = await worker.run_cycle("t_cov", force=False, effector="goal_preparation")
            assert resp_budget.status == "budget_exhausted"

            # GPU host lease busy gate
            await worker.adapter.acquire_lease("__dmn_gpu_host__", "other-worker", 60.0)
            gpu_busy_probe = SimpleNamespace(
                probe=AsyncMock(
                    return_value=ResourceSnapshot(
                        eligible=True, has_local_gpu=True, mem_available_mb=16384.0
                    )
                )
            )
            worker_lease = DMNWorker(
                store,
                resource_probe=gpu_busy_probe,
                settings=_drive_settings(max_tokens_per_hour=100000),
            )
            await worker_lease.adapter.bump_write_seq("t_lease")
            resp_lease = await worker_lease.run_cycle(
                "t_lease", force=False, effector="sleep_consolidation"
            )
            assert resp_lease.status == "lease_busy"
            assert resp_lease.block_reason == "gpu_host_lease_busy"
        finally:
            await store.close()


class TestRealModelRegressionGuards:
    @pytest.mark.asyncio
    async def test_synthetic_prospective_records_excluded_from_open_goals_and_conflicts(
        self,
    ) -> None:
        store = await _make_sqlite_store()
        try:
            worker = DMNWorker(
                store,
                resource_probe=_eligible_probe(),
                settings=_drive_settings(),
            )
            tid = "t_no_self_witness"
            real_goal = await _seed_episode(
                store,
                tid,
                "[Goal] Migrate HSM mTLS root cert before Friday",
                key="goal:real_hsm",
                metadata={"goal": "Migrate HSM mTLS root cert before Friday"},
            )
            synth_goal = await _seed_episode(
                store,
                tid,
                "[Prospective Trigger] Prepare next step for HSM cert migration",
                key="prospective_dmn:goal_prep_1",
                metadata={"dmn_prospective": True, "dmn_verdict": "unfinished_task"},
            )
            synth_conflict = await _seed_episode(
                store,
                tid,
                "[Prospective Trigger] Clarify node-1 port 5432 vs 5433",
                key="prospective_dmn:epi_1",
                labile=True,
                metadata={
                    "dmn_prospective": True,
                    "dmn_contradiction_candidate": True,
                    "epistemic_state": "pending",
                },
            )
            records = [real_goal, synth_goal, synth_conflict]
            goals = await worker._extract_open_goals(tid, records, [])
            conflicts = worker._extract_conflict_items(tid, records)
            assert goals == ["Migrate HSM mTLS root cert before Friday"]
            assert conflicts == []
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_relief_mutations_preserve_passive_social_and_epistemic_decay(self) -> None:
        adapter = DMNStoreAdapter(store=None)
        ctrl = HomeostaticDriveController(adapter=adapter, settings=_drive_settings())
        t0 = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        await adapter.apply_drive_mutation(
            "t_decay_anchor",
            lambda cur: {
                **cur,
                "social_inhibition": 1.0,
                "epistemic_uncertainty": 0.8,
                "updated_at": t0,
            },
        )
        # 8 hours later (= 4 social half-lives of 2h -> 1.0 / 16 = 0.0625),
        # relieving goal_urgency must NOT resurrect social_inhibition back to 1.0.
        t_8h = t0 + timedelta(hours=8)
        goal_text = "Prepare cutover runbook"
        await ctrl.apply_goal_relief(
            "t_decay_anchor",
            prepared_goal_hashes=[compute_goal_hash(goal_text)],
            write_seq=3,
            open_goal_count=1,
            now=t_8h,
        )
        row = await adapter.get_drives("t_decay_anchor")
        assert row["social_inhibition"] == pytest.approx(0.0625, abs=1e-4)
        assert row["epistemic_uncertainty"] == pytest.approx(0.8 * (0.5 ** (8.0 / 24.0)), abs=1e-4)

    @pytest.mark.asyncio
    async def test_probe_only_read_preserves_quiet_timer_access_count_prospective_budget_and_contradiction_journal(
        self,
    ) -> None:
        from src.retrieval.reality_monitor import get_recent_contradictions

        store = await _make_sqlite_store()
        try:
            emb = MockEmbeddingClient(dimensions=64)
            orch = await MemoryOrchestrator.create_lite(store, emb, llm_client=None)
            tid = "t_probe_only_guard"
            cue_query = "Did Alice deploy billing-api on Mars?"
            cue_emb = (await emb.embed(cue_query)).embedding

            ep = await _seed_episode(
                store,
                tid,
                "Bob deployed billing-api to staging on port 8080.",
                embedding=cue_emb,
                namespace=None,
            )
            assert ep.access_count == 0

            assert orch.dmn_worker is not None
            trig = await orch.dmn_worker.prospective_store.arm_trigger(
                tid,
                condition_cue=cue_query,
                insight_summary="Verify TLS certificate bundle before promoting billing-api.",
                verdict="prospective_trigger",
                confidence=0.92,
                source_episode_ids=[str(ep.id)],
            )
            assert trig is not None
            assert (await orch.dmn_worker.get_status(tid)).armed_triggers_count == 1

            orch.activity_tracker.register_tenant(tid)
            orch.activity_tracker._last_activity_at[tid] = datetime.now(UTC) - timedelta(
                seconds=180
            )
            assert orch.activity_tracker.quiet_seconds(tid) >= 175.0
            initial_contradictions = len(get_recent_contradictions(tenant_id=tid))

            # Side-effect-free probe_only=True read
            await orch.read(tid, cue_query, skip_llm_probing=True, probe_only=True)
            await asyncio.sleep(0.02)

            assert orch.activity_tracker.quiet_seconds(tid) >= 175.0
            ep_after_probe = await store.get_by_id(ep.id)
            assert ep_after_probe is not None
            assert ep_after_probe.access_count == 0
            assert (await orch.dmn_worker.get_status(tid)).armed_triggers_count == 1
            assert len(get_recent_contradictions(tenant_id=tid)) == initial_contradictions

            # Subsequent committed read resets quiet timer, consumes trigger, and records side effects
            await orch.read(tid, cue_query, skip_llm_probing=True, probe_only=False)
            await asyncio.sleep(0.02)

            assert orch.activity_tracker.quiet_seconds(tid) < 5.0
            assert (await orch.dmn_worker.get_status(tid)).armed_triggers_count == 0
            ep_after_commit = await store.get_by_id(ep.id)
            assert ep_after_commit is not None
            assert ep_after_commit.access_count >= 1
            assert len(get_recent_contradictions(tenant_id=tid)) > initial_contradictions
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_tier_a_reflex_does_not_delay_tier_b_full_rem_cycle_and_poll_once_falls_through(
        self,
    ) -> None:
        store = await _make_sqlite_store()
        try:
            tracker = SalienceActivityTracker()
            settings = _drive_settings(
                cooldown_seconds=900.0,
                drive_reflex_cooldown_seconds=45.0,
                drive_min_quiet_seconds=30.0,
                idle_quiet_seconds=300.0,
                run_rem_consolidation=True,
                run_rem_forgetting=False,
            )
            cw = SimpleNamespace(
                consolidate=AsyncMock(
                    return_value=SimpleNamespace(
                        episodes_sampled=16, facts_created=1, swr_links_created=2
                    )
                )
            )
            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=_eligible_probe(eligible=True),
                consolidation_worker=cw,
                settings=settings,
            )

            tid = "t_tier_a_b_decoupled"
            for i in range(16):
                await _seed_episode(store, tid, f"Unconsolidated event {i}")
                await worker.adapter.bump_write_seq(tid)

            tracker.register_tenant(tid)
            tracker._last_activity_at[tid] = datetime.now(UTC) - timedelta(seconds=40)

            res_tier_a = await worker.poll_once()
            assert len(res_tier_a) == 1
            assert res_tier_a[0].status == "completed"
            assert res_tier_a[0].selected_effector == "sleep_consolidation"
            assert res_tier_a[0].rem_episodes_consolidated == 16

            state_after_tier_a = await worker.adapter.get_state(tid)
            assert state_after_tier_a.get("last_cycle_at") is None
            assert int(state_after_tier_a.get("last_explored_seq", 0) or 0) == 0

            # Advance past idle_quiet_seconds=300s immediately after Tier-A reflex, and seed a fresh
            # unaddressed conflict + high epistemic_uncertainty so Tier-A hits its 45s reflex
            # cooldown and poll_once() must fall through to Tier-B full_rem_cycle.
            tracker._last_activity_at[tid] = datetime.now(UTC) - timedelta(seconds=305)
            await _seed_episode(
                store,
                tid,
                "Fresh unaddressed port discrepancy.",
                key="dmn_contradiction:fresh",
                metadata={"epistemic_state": "pending", "dmn_contradiction_candidate": True},
            )
            await worker.adapter.apply_drive_mutation(
                tid,
                lambda cur: {
                    **cur,
                    "epistemic_uncertainty": 0.75,
                    "updated_at": datetime.now(UTC),
                },
            )

            results = await worker.poll_once()
            completed_full_rem = [
                r
                for r in results
                if r.tenant_id == tid
                and r.status == "completed"
                and r.selected_effector == "full_rem_cycle"
            ]
            assert len(completed_full_rem) == 1
        finally:
            await store.close()
