"""Unit tests for Wave 1C: Subconscious config, API/SDK contracts, and cache invalidation."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cml.models import SubconsciousRecallItem as SdkInitSubconsciousRecallItem
from cml.models.responses import SubconsciousRecallItem as SdkRespSubconsciousRecallItem
from cml_contracts.models import (
    IntrinsicCalibrateRequest,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateRequest,
    IntrinsicGenerateResponse,
    SubconsciousRecallItem,
)
from src.api.schemas import SubconsciousRecallItem as ApiSubconsciousRecallItem
from src.core.config import FeatureFlags, Settings, SubconsciousSettings
from src.memory.orchestrator import MemoryOrchestrator, _invalidate_subconscious_cache


class TestSubconsciousConfig:
    """Verify FeatureFlags.subconscious_recall_enabled and SubconsciousSettings."""

    def test_feature_flag_default_and_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FEATURES__SUBCONSCIOUS_RECALL_ENABLED", raising=False)
        assert FeatureFlags().subconscious_recall_enabled is True
        assert Settings().features.subconscious_recall_enabled is True

        monkeypatch.setenv("FEATURES__SUBCONSCIOUS_RECALL_ENABLED", "false")
        assert Settings().features.subconscious_recall_enabled is False

    def test_subconscious_settings_defaults(self) -> None:
        settings = Settings()
        sub = settings.subconscious
        assert isinstance(sub, SubconsciousSettings)
        assert sub.listener_mode == "hybrid"
        assert sub.injection_style == "explicit_cue"
        assert sub.probe_stride_tokens == 12
        assert sub.window_clauses == 2
        assert sub.firing_threshold == pytest.approx(0.36)
        assert sub.noise_floor == pytest.approx(0.58)
        assert sub.decay_lambda == pytest.approx(0.965)
        assert sub.convergence_bonus == pytest.approx(0.14)
        assert sub.refractory_tokens == 80
        assert sub.initial_warmup_tokens == 16
        assert sub.max_injections_per_turn == 3
        assert sub.novelty_max_cosine == pytest.approx(0.82)
        assert sub.novelty_max_jaccard == pytest.approx(0.45)
        assert sub.strip_recall_tags is True
        assert sub.resonance_cache_ttl_seconds == pytest.approx(60.0)

    def test_subconscious_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SUBCONSCIOUS__LISTENER_MODE", "hidden_state")
        monkeypatch.setenv("SUBCONSCIOUS__INJECTION_STYLE", "latent_steering")
        monkeypatch.setenv("SUBCONSCIOUS__PROBE_STRIDE_TOKENS", "24")
        monkeypatch.setenv("SUBCONSCIOUS__WINDOW_CLAUSES", "4")
        monkeypatch.setenv("SUBCONSCIOUS__FIRING_THRESHOLD", "0.52")
        monkeypatch.setenv("SUBCONSCIOUS__NOISE_FLOOR", "0.65")
        monkeypatch.setenv("SUBCONSCIOUS__DECAY_LAMBDA", "0.9")
        monkeypatch.setenv("SUBCONSCIOUS__CONVERGENCE_BONUS", "0.25")
        monkeypatch.setenv("SUBCONSCIOUS__REFRACTORY_TOKENS", "120")
        monkeypatch.setenv("SUBCONSCIOUS__INITIAL_WARMUP_TOKENS", "32")
        monkeypatch.setenv("SUBCONSCIOUS__MAX_INJECTIONS_PER_TURN", "5")
        monkeypatch.setenv("SUBCONSCIOUS__NOVELTY_MAX_COSINE", "0.75")
        monkeypatch.setenv("SUBCONSCIOUS__NOVELTY_MAX_JACCARD", "0.35")
        monkeypatch.setenv("SUBCONSCIOUS__STRIP_RECALL_TAGS", "false")
        monkeypatch.setenv("SUBCONSCIOUS__RESONANCE_CACHE_TTL_SECONDS", "120.5")

        sub = Settings().subconscious
        assert sub.listener_mode == "hidden_state"
        assert sub.injection_style == "latent_steering"
        assert sub.probe_stride_tokens == 24
        assert sub.window_clauses == 4
        assert sub.firing_threshold == pytest.approx(0.52)
        assert sub.noise_floor == pytest.approx(0.65)
        assert sub.decay_lambda == pytest.approx(0.9)
        assert sub.convergence_bonus == pytest.approx(0.25)
        assert sub.refractory_tokens == 120
        assert sub.initial_warmup_tokens == 32
        assert sub.max_injections_per_turn == 5
        assert sub.novelty_max_cosine == pytest.approx(0.75)
        assert sub.novelty_max_jaccard == pytest.approx(0.35)
        assert sub.strip_recall_tags is False
        assert sub.resonance_cache_ttl_seconds == pytest.approx(120.5)

    def test_subconscious_settings_validation_bounds(self) -> None:
        with pytest.raises(ValidationError):
            SubconsciousSettings(probe_stride_tokens=1)
        with pytest.raises(ValidationError):
            SubconsciousSettings(firing_threshold=0.01)
        with pytest.raises(ValidationError):
            SubconsciousSettings(listener_mode="invalid_mode")  # type: ignore[arg-type]


class TestSubconsciousContracts:
    """Verify backward-compatible API/SDK contract schemas and re-exports."""

    def test_reexports_share_canonical_class(self) -> None:
        assert ApiSubconsciousRecallItem is SubconsciousRecallItem
        assert SdkRespSubconsciousRecallItem is SubconsciousRecallItem
        assert SdkInitSubconsciousRecallItem is SubconsciousRecallItem

    def test_subconscious_recall_item_roundtrip(self) -> None:
        item = SubconsciousRecallItem(
            memory_id="mem-1",
            formatted_cue="[RECALL] User is allergic to peanuts",
            raw_text="I have a peanut allergy.",
            memory_type="constraint",
            trigger_token_idx=18,
            delivered_token_idx=24,
            accumulated_energy=0.62,
            converging_pathways=["dense", "hypergraph"],
            injection_style="explicit_cue",
            probe_latency_ms=3.4,
        )
        dumped = item.model_dump(mode="json")
        restored = SubconsciousRecallItem.model_validate(dumped)
        assert restored == item

        minimal = SubconsciousRecallItem(memory_id="m2", formatted_cue="cue")
        assert minimal.raw_text == ""
        assert minimal.memory_type == "episodic_event"
        assert minimal.trigger_token_idx == 0
        assert minimal.delivered_token_idx == 0
        assert minimal.accumulated_energy == 0.0
        assert minimal.converging_pathways == []
        assert minimal.injection_style == "explicit_cue"
        assert minimal.probe_latency_ms == 0.0

    def test_intrinsic_generate_request_backward_compat_and_subconscious_fields(self) -> None:
        legacy = IntrinsicGenerateRequest(prompt="What should I eat?")
        assert legacy.subconscious is True
        assert legacy.subconscious_mode == "auto"
        assert legacy.listener_mode == "auto"
        assert legacy.refractory_tokens is None
        assert legacy.firing_threshold is None
        assert legacy.max_injections is None
        assert legacy.strip_recall_tags is True

        opted_out = IntrinsicGenerateRequest(prompt="Static only", subconscious=False)
        assert opted_out.subconscious is False

        configured = IntrinsicGenerateRequest(
            prompt="Plan dinner",
            subconscious=True,
            subconscious_mode="latent_steering",
            listener_mode="hybrid",
            refractory_tokens=64,
            firing_threshold=0.45,
            max_injections=2,
            strip_recall_tags=False,
        )
        data = configured.model_dump(mode="json")
        assert IntrinsicGenerateRequest.model_validate(data) == configured

        with pytest.raises(ValidationError):
            IntrinsicGenerateRequest(prompt="hi", refractory_tokens=4)
        with pytest.raises(ValidationError):
            IntrinsicGenerateRequest(prompt="hi", firing_threshold=3.0)
        with pytest.raises(ValidationError):
            IntrinsicGenerateRequest(prompt="hi", max_injections=20)
        with pytest.raises(ValidationError):
            IntrinsicGenerateRequest(prompt="hi", subconscious_mode="bogus")  # type: ignore[arg-type]

    def test_intrinsic_generate_response_backward_compat_and_recalls(self) -> None:
        legacy = IntrinsicGenerateResponse(
            text="Try a salad.",
            target_model="Qwen/Qwen2.5-7B-Instruct",
            provider_used="hf_whitebox",
        )
        assert legacy.subconscious_recalls == []
        assert legacy.internal_context_text is None
        assert legacy.stream_interrupts == 0

        full = IntrinsicGenerateResponse.model_validate(
            {
                "text": "Try a nut-free salad.",
                "target_model": "Qwen/Qwen2.5-7B-Instruct",
                "provider_used": "hf_whitebox",
                "subconscious_recalls": [
                    {
                        "memory_id": "m-42",
                        "formatted_cue": "Avoid peanuts",
                        "accumulated_energy": 0.71,
                    }
                ],
                "internal_context_text": "Try a <recall>Avoid peanuts</recall> nut-free salad.",
                "stream_interrupts": 1,
            }
        )
        assert len(full.subconscious_recalls) == 1
        assert full.subconscious_recalls[0].memory_id == "m-42"
        assert full.stream_interrupts == 1
        assert "<recall>" in (full.internal_context_text or "")

    def test_intrinsic_calibrate_contracts(self) -> None:
        req_legacy = IntrinsicCalibrateRequest(model_id="meta-llama/Llama-3.1-8B-Instruct")
        assert req_legacy.calibrate_reverse_projector is True
        assert req_legacy.sample_tenant_memories is True
        assert req_legacy.max_calibration_samples == 1024

        with pytest.raises(ValidationError):
            IntrinsicCalibrateRequest(model_id="m", max_calibration_samples=4)
        with pytest.raises(ValidationError):
            IntrinsicCalibrateRequest(model_id="m", max_calibration_samples=10_000)

        resp_legacy = IntrinsicCalibrateResponse(
            success=True,
            model_id="m",
            embed_dim=768,
            hidden_dim=4096,
            rank=32,
        )
        assert resp_legacy.reverse_projector_calibrated is False
        assert resp_legacy.calibration_samples_used == 0

        resp_full = IntrinsicCalibrateResponse(
            success=True,
            model_id="m",
            embed_dim=768,
            hidden_dim=4096,
            rank=32,
            reverse_projector_calibrated=True,
            calibration_samples_used=256,
        )
        assert IntrinsicCalibrateResponse.model_validate(resp_full.model_dump()) == resp_full


class TestSubconsciousCacheInvalidation:
    """Verify _invalidate_subconscious_cache safety and orchestrator call sites."""

    def test_invalidate_helper_handles_missing_module_and_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # None / empty tenant_id should be a safe no-op
        _invalidate_subconscious_cache(None)
        _invalidate_subconscious_cache("")

        # Module raising on call must never propagate
        failing_mod = types.ModuleType("src.subconscious")

        def _boom(_tenant_id: str) -> None:
            raise RuntimeError("cache boom")

        failing_mod.invalidate_tenant_resonance = _boom  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "src.subconscious", failing_mod)
        _invalidate_subconscious_cache("tenant-a")

        # Working module receives exact tenant_id
        seen: list[str] = []
        ok_mod = types.ModuleType("src.subconscious")
        ok_mod.invalidate_tenant_resonance = seen.append  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "src.subconscious", ok_mod)
        _invalidate_subconscious_cache("tenant-b")
        assert seen == ["tenant-b"]

    @staticmethod
    def _make_orchestrator() -> MemoryOrchestrator:
        working_memory = MagicMock()
        working_memory.record_stored_records = AsyncMock()
        working_memory.clear_tenant = AsyncMock()

        hippocampal = MagicMock()
        hippocampal.store = MagicMock()
        hippocampal.store.get_by_id = AsyncMock()
        hippocampal.store.update = AsyncMock(return_value=SimpleNamespace(version=2))
        hippocampal.store.scan = AsyncMock(return_value=[])
        hippocampal.store.delete = AsyncMock()
        hippocampal.store.propagate_tombstones = AsyncMock(return_value=1)
        hippocampal.embeddings = MagicMock()
        hippocampal.embeddings.embed = AsyncMock(return_value=SimpleNamespace(embedding=[0.1, 0.2]))
        hippocampal.unified_extractor = None

        neocortical = MagicMock()
        neocortical.facts = MagicMock()
        neocortical.facts.propagate_tombstones = AsyncMock(return_value=0)
        neocortical.hypergraph = None

        retriever = MagicMock()
        retriever.associative_adapter = MagicMock()
        retriever.associative_adapter.invalidate_tenant_cache = MagicMock()

        return MemoryOrchestrator(
            working_memory=working_memory,
            hippocampal=hippocampal,
            neocortical=neocortical,
            retriever=retriever,
            reconsolidation=MagicMock(),
            consolidation=MagicMock(),
            forgetting=MagicMock(),
        )

    @pytest.mark.asyncio
    async def test_orchestrator_write_invalidates_cache(self) -> None:
        orch = self._make_orchestrator()
        chunk = SimpleNamespace(id="c1", text="hello")
        orch._phase_ingest = AsyncMock(return_value=[chunk])  # type: ignore[method-assign]
        orch._phase_unified_extraction = AsyncMock(return_value=None)  # type: ignore[method-assign]
        orch._phase_deactivate_constraints = AsyncMock()  # type: ignore[method-assign]
        orch._phase_encode_and_store = AsyncMock(  # type: ignore[method-assign]
            return_value=([SimpleNamespace(id=uuid4())], [], None, [chunk])
        )
        orch._sync_to_graph = AsyncMock()  # type: ignore[method-assign]
        orch._phase_write_time_facts = AsyncMock()  # type: ignore[method-assign]
        orch._phase_write_constraints = AsyncMock()  # type: ignore[method-assign]
        orch._build_write_response = MagicMock(return_value={"success": True, "chunks_created": 1})  # type: ignore[method-assign]

        with patch("src.memory.orchestrator._invalidate_subconscious_cache") as mock_inv:
            res = await orch.write("t-write", "User lives in Kyoto.")

        assert res["success"] is True
        mock_inv.assert_called_with("t-write")

    @pytest.mark.asyncio
    async def test_orchestrator_write_batch_invalidates_cache(self) -> None:
        orch = self._make_orchestrator()
        orch.write = AsyncMock(return_value={"memory_id": "m1", "chunks_created": 1})  # type: ignore[method-assign]

        with patch("src.memory.orchestrator._invalidate_subconscious_cache") as mock_inv:
            res = await orch.write_batch("t-batch", [{"content": "Turn 1"}])

        assert res["success"] is True
        mock_inv.assert_called_with("t-batch")

    @pytest.mark.asyncio
    async def test_orchestrator_update_invalidates_cache(self) -> None:
        orch = self._make_orchestrator()
        mid = uuid4()
        orch.hippocampal.store.get_by_id = AsyncMock(
            return_value=SimpleNamespace(id=mid, tenant_id="t-upd", confidence=0.8)
        )

        with patch("src.memory.orchestrator._invalidate_subconscious_cache") as mock_inv:
            res = await orch.update("t-upd", mid, text="Updated text")

        assert res["version"] == 2
        mock_inv.assert_called_once_with("t-upd")

    @pytest.mark.asyncio
    async def test_orchestrator_tombstone_and_delete_all_invalidate_cache(self) -> None:
        orch = self._make_orchestrator()
        mid = uuid4()

        with patch("src.memory.orchestrator._invalidate_subconscious_cache") as mock_inv:
            await orch._propagate_tombstones_safe("t-tomb", [mid], action="delete")
        mock_inv.assert_called_once_with("t-tomb")

        orch.hippocampal.store.scan = AsyncMock(side_effect=[[SimpleNamespace(id=mid)], []])
        with patch("src.memory.orchestrator._invalidate_subconscious_cache") as mock_inv:
            affected = await orch.delete_all("t-del")
        assert affected == 1
        mock_inv.assert_called_once_with("t-del")

    @pytest.mark.asyncio
    async def test_orchestrator_consolidate_windowed_invalidates_cache(self) -> None:
        orch = self._make_orchestrator()
        fake_consolidator = MagicMock()
        fake_consolidator.llm_client = None
        fake_consolidator.consolidate_tenant = AsyncMock(return_value={"windows_processed": 1})
        orch.windowed_consolidator = fake_consolidator

        with patch("src.memory.orchestrator._invalidate_subconscious_cache") as mock_inv:
            res = await orch.consolidate_windowed("t-cons")

        assert res == {"windows_processed": 1}
        mock_inv.assert_called_once_with("t-cons")
