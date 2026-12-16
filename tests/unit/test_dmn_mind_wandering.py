"""Unit tests for DMN mind-wandering, resource probing, preemption, sampling, and anti-apophenia."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from cml.storage.sqlite_neocortical import SQLiteFactStore
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import EntityMention, MemoryRecord, MemoryRecordCreate, Provenance
from src.dmn.activity_tracker import (
    DMNPreemptedError,
    SalienceActivityTracker,
)
from src.dmn.mind_wanderer import (
    AntiApopheniaValidator,
    BipartiteMemorySampler,
    MemoryNode,
    MemoryPair,
    compute_pair_hash,
    is_record_eligible,
)
from src.dmn.resource_probe import ResourceProbe, ResourceSnapshot
from src.dmn.worker import DMNWorker


def _make_record(
    text: str,
    *,
    tenant_id: str = "t1",
    namespace: str = "default",
    embedding: list[float] | None = None,
    entities: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    importance: float = 0.7,
    confidence: float = 0.85,
    age_hours: float = 1.0,
    source_session_id: str | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> MemoryRecord:
    ts = datetime.now(UTC) - timedelta(hours=age_hours)
    ents = [
        EntityMention(text=e, entity_type="CONCEPT", normalized=e.lower()) for e in (entities or [])
    ]
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        namespace=namespace,
        context_tags=[],
        source_session_id=source_session_id,
        type=MemoryType.EPISODIC_EVENT,
        text=text,
        embedding=embedding,
        entities=ents,
        metadata=dict(metadata or {}),
        timestamp=ts,
        written_at=ts,
        confidence=confidence,
        importance=importance,
        status=status,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )


def _dmn_test_settings(**overrides: Any) -> SimpleNamespace:
    defaults: dict[str, Any] = {
        "enabled": True,
        "idle_quiet_seconds": 0.0,
        "cooldown_seconds": 0.0,
        "max_pairs_per_cycle": 6,
        "max_llm_calls_per_cycle": 4,
        "max_tokens_per_hour": 50000,
        "min_synthesis_confidence": 0.68,
        "random_serendipity_min_confidence": 0.78,
        "outreach_min_confidence": 0.75,
        "max_outreach_per_day": 5,
        "outreach_cooldown_hours": 48.0,
        "prospective_default_max_fires": 1,
        "prospective_ttl_days": 30,
        "prospective_dedup_cosine": 0.85,
        "run_rem_consolidation": False,
        "run_rem_forgetting": False,
        "batch_size": 4,
    }
    defaults.update(overrides)
    return SimpleNamespace(
        dmn=SimpleNamespace(**defaults),
        features=SimpleNamespace(dmn_idle_enabled=True),
    )


class _FakeSubprocess:
    def __init__(self, stdout: bytes, returncode: int = 0) -> None:
        self._stdout = stdout
        self.returncode = returncode

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""

    def kill(self) -> None:
        self.returncode = -9


def _write_proc_files(
    tmp_path: Any,
    *,
    mem_available_mb: int = 16384,
    loadavg_1m: float = 0.1,
) -> tuple[str, str]:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal:       32768000 kB\nMemAvailable:   {mem_available_mb * 1024} kB\n",
        encoding="utf-8",
    )
    loadavg = tmp_path / "loadavg"
    loadavg.write_text(f"{loadavg_1m:.2f} 0.10 0.05 1/100 1234\n", encoding="utf-8")
    return str(meminfo), str(loadavg)


class TestResourceProbe:
    @pytest.mark.asyncio
    async def test_low_mem_available_fails_closed(self, tmp_path: Any) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=1024)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            check_inference_metrics=False,
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        snap = await probe.probe(force_refresh=True)
        assert snap.eligible is False
        assert snap.block_reason is not None
        assert snap.block_reason.startswith("low_mem_available")

    @pytest.mark.asyncio
    async def test_gpu_two_sample_confirmation_passes_when_idle(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=16384)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            max_gpu_utilization_pct=15.0,
            gpu_sample_delay_seconds=0.001,
            check_inference_metrics=False,
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        monkeypatch.setattr(probe, "_sample_pynvml", lambda: None)
        samples = iter([b"8\n", b"14.5\n"])
        calls = 0

        async def _fake_exec(*_args: Any, **_kwargs: Any) -> _FakeSubprocess:
            nonlocal calls
            calls += 1
            return _FakeSubprocess(next(samples))

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
        snap = await probe.probe(force_refresh=True)
        assert calls == 2
        assert snap.eligible is True
        assert snap.has_local_gpu is True
        assert snap.gpu_utilization_pct == pytest.approx(14.5)
        assert snap.block_reason is None

    @pytest.mark.asyncio
    async def test_gpu_blocks_when_busy_on_first_or_second_sample(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=16384)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            max_gpu_utilization_pct=15.0,
            gpu_sample_delay_seconds=0.001,
            check_inference_metrics=False,
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        monkeypatch.setattr(probe, "_sample_pynvml", lambda: None)

        # Case 1: first sample > 15.0%
        async def _busy_first(*_args: Any, **_kwargs: Any) -> _FakeSubprocess:
            return _FakeSubprocess(b"24.0\n")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _busy_first)
        snap1 = await probe.probe(force_refresh=True)
        assert snap1.eligible is False
        assert snap1.has_local_gpu is True
        assert snap1.block_reason is not None
        assert snap1.block_reason.startswith("gpu_busy:")

        # Case 2: first sample <= 15.0%, second sample > 15.0%
        two_samples = iter([b"10.0\n", b"33.0\n"])

        async def _busy_second(*_args: Any, **_kwargs: Any) -> _FakeSubprocess:
            return _FakeSubprocess(next(two_samples))

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _busy_second)
        snap2 = await probe.probe(force_refresh=True)
        assert snap2.eligible is False
        assert snap2.has_local_gpu is True
        assert snap2.gpu_utilization_pct == pytest.approx(33.0)
        assert snap2.block_reason is not None
        assert snap2.block_reason.startswith("gpu_busy:")

    @pytest.mark.asyncio
    async def test_gpu_circuit_breaks_cleanly_on_file_not_found(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=16384)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            check_inference_metrics=False,
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        monkeypatch.setattr(probe, "_sample_pynvml", lambda: None)
        calls = 0

        async def _no_nvidia_smi(*_args: Any, **_kwargs: Any) -> _FakeSubprocess:
            nonlocal calls
            calls += 1
            raise FileNotFoundError("nvidia-smi not found")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _no_nvidia_smi)
        snap1 = await probe.probe(force_refresh=True)
        assert snap1.has_local_gpu is False
        assert snap1.eligible is True
        assert probe._gpu_unavailable is True

        # Second probe must short-circuit without invoking nvidia-smi again
        snap2 = await probe.probe(force_refresh=True)
        assert snap2.has_local_gpu is False
        assert snap2.eligible is True
        assert calls == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("running", "waiting", "expected_eligible"),
        [
            (2, 0, False),
            (0, 1, False),
            (0, 0, True),
        ],
    )
    async def test_inference_metrics_prometheus_queue_check(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
        running: int,
        waiting: int,
        expected_eligible: bool,
    ) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=16384)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            check_inference_metrics=True,
            llm_base_url="http://127.0.0.1:8001/v1",
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        probe._gpu_unavailable = True

        prom_body = (
            "# HELP vllm:num_requests_running Number of requests currently running\n"
            f'vllm:num_requests_running{{model="qwen"}} {running}\n'
            "# HELP vllm:num_requests_waiting Number of requests waiting\n"
            f'vllm:num_requests_waiting{{model="qwen"}} {waiting}\n'
        )
        seen_urls: list[str] = []

        class _FakeAsyncClient:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeAsyncClient:
                return self

            async def __aexit__(self, *_exc: Any) -> None:
                return None

            async def get(self, url: str) -> SimpleNamespace:
                seen_urls.append(url)
                return SimpleNamespace(status_code=200, text=prom_body)

        monkeypatch.setattr("src.dmn.resource_probe.httpx.AsyncClient", _FakeAsyncClient)
        snap = await probe.probe(force_refresh=True)
        assert seen_urls == ["http://127.0.0.1:8001/metrics"]
        assert snap.eligible is expected_eligible
        assert snap.inference_running == running
        assert snap.inference_waiting == waiting
        if not expected_eligible:
            assert snap.block_reason is not None
            assert snap.block_reason.startswith("inference_queue_busy:")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("running", "waiting", "expected_eligible"),
        [
            (1, 0, False),
            (0, 2, False),
            (0, 0, True),
        ],
    )
    async def test_inference_metrics_basalt_prometheus_gauges_and_accept_header(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
        running: int,
        waiting: int,
        expected_eligible: bool,
    ) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=16384)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            check_inference_metrics=True,
            llm_base_url="http://127.0.0.1:8001/v1",
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        probe._gpu_unavailable = True

        prom_body = (
            "# HELP basalt_requests_running Active requests\n"
            f'basalt_requests_running{{model_name="qwen4-35b-a3b"}} {running}\n'
            "# HELP basalt_requests_waiting Queued requests\n"
            f'basalt_requests_waiting{{model_name="qwen4-35b-a3b"}} {waiting}\n'
        )
        seen_client_kwargs: list[dict[str, Any]] = []
        seen_urls: list[str] = []

        class _FakeAsyncClient:
            def __init__(self, **kwargs: Any) -> None:
                seen_client_kwargs.append(kwargs)

            async def __aenter__(self) -> _FakeAsyncClient:
                return self

            async def __aexit__(self, *_exc: Any) -> None:
                return None

            async def get(self, url: str) -> SimpleNamespace:
                seen_urls.append(url)
                return SimpleNamespace(status_code=200, text=prom_body)

        monkeypatch.setattr("src.dmn.resource_probe.httpx.AsyncClient", _FakeAsyncClient)
        snap = await probe.probe(force_refresh=True)
        assert seen_urls == ["http://127.0.0.1:8001/metrics"]
        assert len(seen_client_kwargs) == 1
        assert seen_client_kwargs[0].get("headers") == {"Accept": "text/plain"}
        assert snap.eligible is expected_eligible
        assert snap.inference_running == running
        assert snap.inference_waiting == waiting
        if expected_eligible:
            assert snap.block_reason is None
        else:
            assert snap.block_reason is not None
            assert snap.block_reason.startswith("inference_queue_busy:")

    @pytest.mark.asyncio
    async def test_inference_metrics_json_fallback(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        meminfo, loadavg = _write_proc_files(tmp_path, mem_available_mb=16384)
        probe = ResourceProbe(
            min_mem_available_mb=4096,
            max_cpu_load_ratio=None,
            check_inference_metrics=True,
            llm_base_url="http://127.0.0.1:8001/v1",
            cache_ttl_seconds=0.0,
            proc_meminfo_path=meminfo,
            proc_loadavg_path=loadavg,
        )
        probe._gpu_unavailable = True

        payloads = iter(
            [
                json.dumps(
                    {
                        "engine": {"running": 0},
                        "live": {"queued": 2, "slots": {"active": 1, "queue_depth": 2}},
                    }
                ),
                json.dumps(
                    {
                        "engine": {"running": 0},
                        "live": {"queued": 0, "slots": {"active": 0, "queue_depth": 0}},
                    }
                ),
            ]
        )

        class _FakeAsyncClient:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeAsyncClient:
                return self

            async def __aexit__(self, *_exc: Any) -> None:
                return None

            async def get(self, _url: str) -> SimpleNamespace:
                return SimpleNamespace(status_code=200, text=next(payloads))

        monkeypatch.setattr("src.dmn.resource_probe.httpx.AsyncClient", _FakeAsyncClient)

        snap_busy = await probe.probe(force_refresh=True)
        assert snap_busy.eligible is False
        assert snap_busy.inference_running == 1
        assert snap_busy.inference_waiting == 2
        assert snap_busy.block_reason is not None
        assert snap_busy.block_reason.startswith("inference_queue_busy:")

        snap_idle = await probe.probe(force_refresh=True)
        assert snap_idle.eligible is True
        assert snap_idle.inference_running == 0
        assert snap_idle.inference_waiting == 0
        assert snap_idle.block_reason is None


class TestSalienceActivityAndPreemption:
    @pytest.mark.asyncio
    async def test_track_foreground_counts_quiet_seconds_and_write_seq(self) -> None:
        tracker = SalienceActivityTracker()
        assert tracker.in_flight_count("t1") == 0
        assert tracker.quiet_seconds("t1") == float("inf")
        assert tracker.get_write_seq("t1") == 0

        async with tracker.track_foreground("t1", is_mutation=True):
            assert tracker.in_flight_count("t1") == 1
            assert tracker.in_flight_count() == 1
            assert tracker.is_foreground_active("t1") is True
            assert tracker.quiet_seconds("t1") == 0.0
            assert tracker.get_write_seq("t1") == 1

        assert tracker.in_flight_count("t1") == 0
        assert tracker.is_foreground_active("t1") is False
        assert 0.0 <= tracker.quiet_seconds("t1") < 5.0
        assert tracker.get_write_seq("t1") == 1

        # Read-only foreground call must not bump write_seq
        async with tracker.track_foreground("t1", is_mutation=False):
            assert tracker.in_flight_count("t1") == 1
        assert tracker.get_write_seq("t1") == 1

    @pytest.mark.asyncio
    async def test_preemption_token_aborts_in_flight_coroutine_immediately(self) -> None:
        tracker = SalienceActivityTracker()
        token = tracker.create_preemption_token("t1")
        started = asyncio.Event()
        cancelled = False

        async def _slow_llm() -> str:
            nonlocal cancelled
            started.set()
            try:
                await asyncio.sleep(30.0)
                return "done"
            except asyncio.CancelledError:
                cancelled = True
                raise

        async def _trigger_foreground() -> None:
            await started.wait()
            async with tracker.track_foreground("t1", is_mutation=False):
                await asyncio.sleep(0)

        fg_task = asyncio.create_task(_trigger_foreground())
        with pytest.raises(DMNPreemptedError):
            await token.run_preemptible(_slow_llm())
        await fg_task
        assert cancelled is True

    @pytest.mark.asyncio
    async def test_worker_run_cycle_preempted_does_not_advance_last_explored_seq(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Alpha pipeline failed during Friday night HSM rotation check.",
                    embedding=[1.0, 0.0, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.9,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Kubernetes deployment scheduled for Friday evening release window.",
                    embedding=[0.3, 0.9539, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.9,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            tracker = SalienceActivityTracker()
            await tracker.bump_write_seq("t1", store=store)

            probe = MagicMock()
            probe.probe = AsyncMock(
                return_value=ResourceSnapshot(eligible=True, has_local_gpu=False)
            )

            llm_started = asyncio.Event()

            class _SlowLLM:
                async def complete_json(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                    llm_started.set()
                    await asyncio.sleep(30.0)
                    return {"analyses": []}

            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=probe,
                llm_client=_SlowLLM(),
                settings=_dmn_test_settings(),
            )

            cycle_task = asyncio.create_task(worker.run_cycle("t1", namespace="ns", force=False))
            await llm_started.wait()
            async with tracker.track_foreground("t1", is_mutation=False, store=store):
                await asyncio.sleep(0)

            resp = await cycle_task
            assert resp.status == "preempted"
            assert resp.preempted is True

            state = await store.dmn_get_or_init_state("t1")
            assert state["write_seq"] == 1
            assert state["last_explored_seq"] == 0
            assert state["preemptions_count"] == 1
        finally:
            await store.close()


class TestBipartiteSamplerAndQuiescence:
    def test_hygiene_prefilter_and_cross_namespace_exclusion(self) -> None:
        untrusted = _make_record(
            "External untrusted note about secrets.",
            embedding=[1.0, 0.0],
            metadata={"source_trust": "untrusted_external"},
        )
        pending = _make_record(
            "Pending unverified hypothesis.",
            embedding=[0.3, 0.95],
            metadata={"epistemic_state": "pending"},
        )
        tombstone = _make_record(
            "Hidden tombstone record.",
            embedding=[0.3, 0.95],
            metadata={"tombstone_hidden": True},
        )
        synth_idx = _make_record(
            "Prospective index pointer.",
            embedding=[0.3, 0.95],
            metadata={"is_prospective_index": True},
        )
        synth_dmn = _make_record(
            "DMN prospective pointer.",
            embedding=[0.3, 0.95],
            metadata={"dmn_prospective": True},
        )
        synth_proust = _make_record(
            "Proustian cue pointer.",
            embedding=[0.3, 0.95],
            metadata={"proustian_cue_pointer": True},
        )

        for bad in (untrusted, pending, tombstone, synth_idx, synth_dmn, synth_proust):
            assert is_record_eligible(bad) is False

        ns_a_rec = _make_record(
            "Record in namespace alpha with sufficient text length.",
            namespace="alpha",
            embedding=[1.0, 0.0, 0.0],
        )
        ns_b_rec = _make_record(
            "Record in namespace beta with sufficient text length.",
            namespace="beta",
            embedding=[0.3, 0.9539, 0.0],
        )
        assert is_record_eligible(ns_a_rec) is True
        assert is_record_eligible(ns_b_rec) is True

        sampler = BipartiteMemorySampler(seed=42)
        assert (
            sampler.sample_pairs(
                [untrusted, pending, tombstone, synth_idx, synth_dmn, synth_proust]
            )
            == []
        )
        assert sampler.sample_pairs([ns_a_rec, ns_b_rec]) == []

        same_ns_rec = _make_record(
            "Second record in namespace alpha for pairing.",
            namespace="alpha",
            embedding=[0.3, 0.9539, 0.0],
        )
        pairs = sampler.sample_pairs([ns_a_rec, same_ns_rec])
        assert len(pairs) == 1
        assert pairs[0].pairing_strategy == "goldilocks_cosine"

    def test_samples_goldilocks_two_hop_non_hub_and_random_serendipity(self) -> None:
        # 6 records in same namespace so hub threshold (0.40 * 6 = 2.4) treats >2 occurrences as hub.
        # "common_hub" appears in 4/6 nodes (filtered as hub); "vault9" & "hsm" appear in 2/6 (non-hub).
        r_gold_a = _make_record(
            "Production deploy uses Kubernetes manifests.",
            embedding=[1.0, 0.0, 0.0, 0.0],
            entities=["common_hub", "k8s"],
            importance=0.95,
            source_session_id="s1",
        )
        r_gold_b = _make_record(
            "Vault-9 freezes secrets every Friday afternoon.",
            embedding=[0.3, 0.9539, 0.0, 0.0],
            entities=["common_hub", "vault9"],
            importance=0.60,
            age_hours=20.0,
            source_session_id="s2",
        )
        # 2-hop non-hub bridge: r_hop_a (ent: alpha_svc) <-> r_mid (ent: alpha_svc, beta_key) <-> r_hop_b (ent: beta_key)
        # Embeddings orthogonal (cos=0.0) so they do not qualify for Goldilocks cosine.
        r_hop_a = _make_record(
            "Alpha service restart requires fresh TLS certs.",
            embedding=[0.0, 0.0, 1.0, 0.0],
            entities=["common_hub", "alpha_svc"],
            importance=0.92,
            source_session_id="s3",
        )
        r_mid = _make_record(
            "Alpha service depends on beta_key signing daemon.",
            embedding=[0.0, 0.0, 0.0, 1.0],
            entities=["alpha_svc", "beta_key"],
            importance=0.50,
            age_hours=10.0,
            source_session_id="s4",
        )
        r_hop_b = _make_record(
            "Beta key daemon rotates during maintenance.",
            embedding=[0.0, 0.0, -1.0, 0.0],
            entities=["common_hub", "beta_key"],
            importance=0.45,
            age_hours=30.0,
            source_session_id="s5",
        )
        # Disconnected record for random_serendipity (orthogonal, no shared non-hub bridge)
        r_rand = _make_record(
            "Cafeteria menu switches to winter soup schedule.",
            embedding=[0.0, -1.0, 0.0, 0.0],
            entities=["cafeteria"],
            importance=0.40,
            age_hours=40.0,
            source_session_id="s6",
        )

        records = [r_gold_a, r_gold_b, r_hop_a, r_mid, r_hop_b, r_rand]
        sampler = BipartiteMemorySampler(seed=7)
        pairs = sampler.sample_pairs(records, max_pairs=10, include_random=True)
        strategies = {p.pairing_strategy for p in pairs}
        assert "goldilocks_cosine" in strategies
        assert "two_hop_bridge" in strategies
        assert "random_serendipity" in strategies

        two_hop = [p for p in pairs if p.pairing_strategy == "two_hop_bridge"]
        assert any("common_hub" not in p.bridge_entities for p in two_hop)
        assert any({"alpha_svc", "beta_key"}.issubset(set(p.bridge_entities)) for p in two_hop)

        # Already-sampled pair hashes in dmn_sampled_pairs must be skipped
        all_hashes = {p.pair_hash for p in pairs}
        next_pairs = sampler.sample_pairs(
            records, sampled_pair_hashes=all_hashes, max_pairs=10, include_random=True
        )
        assert all(p.pair_hash not in all_hashes for p in next_pairs)

    @pytest.mark.asyncio
    async def test_quiescence_watermark_skips_llm_on_repeat_cycle_without_writes(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Deploy microservice to production Kubernetes on Friday.",
                    embedding=[1.0, 0.0, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.9,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Vault-9 HSM key rotation freezes production secrets on Fridays.",
                    embedding=[0.3, 0.9539, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.9,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            tracker = SalienceActivityTracker()
            await tracker.bump_write_seq("t1", store=store)

            probe = MagicMock()
            probe.probe = AsyncMock(
                return_value=ResourceSnapshot(eligible=True, has_local_gpu=False)
            )
            llm_client = MagicMock()
            llm_client.complete_json = AsyncMock(return_value={"analyses": []})

            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=probe,
                llm_client=llm_client,
                settings=_dmn_test_settings(),
            )

            first = await worker.run_cycle("t1", namespace="ns", force=False)
            assert first.status == "completed"
            assert llm_client.complete_json.call_count == 1

            llm_client.complete_json.reset_mock()
            second = await worker.run_cycle("t1", namespace="ns", force=False)
            assert second.status == "quiescent"
            assert llm_client.complete_json.call_count == 0
        finally:
            await store.close()


class TestAntiApopheniaAndContradictions:
    @pytest.mark.asyncio
    async def test_none_verdict_dropped_and_pair_hash_recorded_in_dmn_sampled_pairs(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            r1 = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Memory one about database migrations in staging.",
                    embedding=[1.0, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.8,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            r2 = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Memory two about team lunch preferences on Tuesday.",
                    embedding=[0.3, 0.9539, 0.0],
                    confidence=0.9,
                    importance=0.8,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            tracker = SalienceActivityTracker()
            await tracker.bump_write_seq("t1", store=store)
            probe = MagicMock()
            probe.probe = AsyncMock(
                return_value=ResourceSnapshot(eligible=True, has_local_gpu=False)
            )
            llm_client = MagicMock()
            llm_client.complete_json = AsyncMock(
                return_value={
                    "analyses": [
                        {
                            "pair_index": 0,
                            "verdict": "none",
                            "confidence": 0.92,
                        }
                    ]
                }
            )
            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=probe,
                llm_client=llm_client,
                settings=_dmn_test_settings(),
            )
            resp = await worker.run_cycle("t1", namespace="ns", force=False)
            assert resp.status == "completed"
            assert resp.insights_created == 0

            expected_hash = compute_pair_hash(str(r1.id), str(r2.id))
            recorded = await store.dmn_get_sampled_pair_hashes("t1")
            assert expected_hash in recorded
        finally:
            await store.close()

    def test_fabricated_quotes_rejected_even_with_high_confidence(self) -> None:
        node_a = MemoryNode(
            node_id="a",
            source_kind="episode",
            text="Deploying payment service to Kubernetes production cluster.",
        )
        node_b = MemoryNode(
            node_id="b",
            source_kind="episode",
            text="Vault-9 HSM rotation freezes production secrets on Fridays.",
        )
        pair = MemoryPair(
            node_a=node_a,
            node_b=node_b,
            pair_hash=compute_pair_hash("a", "b"),
            pairing_strategy="goldilocks_cosine",
            cosine_sim=0.30,
        )
        validator = AntiApopheniaValidator()
        ok_a, reason_a = validator.validate(
            {
                "verdict": "prospective_trigger",
                "confidence": 0.95,
                "urgency": "high",
                "evidence_quote_a": "totally fabricated quote from nowhere",
                "evidence_quote_b": "Vault-9 HSM rotation freezes",
                "shared_mechanism": "Kubernetes deploy reads Vault-9 secrets",
                "condition_cue": "deploying payment service to Kubernetes",
                "insight_summary": "Vault-9 HSM rotation blocks Kubernetes secret updates on Fridays.",
            },
            pair,
        )
        assert ok_a is False
        assert reason_a == "ungrounded_quote_a"

        ok_b, reason_b = validator.validate(
            {
                "verdict": "prospective_trigger",
                "confidence": 0.95,
                "urgency": "high",
                "evidence_quote_a": "Deploying payment service",
                "evidence_quote_b": "invented non-existent hardware sentence",
                "shared_mechanism": "Kubernetes deploy reads Vault-9 secrets",
                "condition_cue": "deploying payment service to Kubernetes",
                "insight_summary": "Vault-9 HSM rotation blocks Kubernetes secret updates on Fridays.",
            },
            pair,
        )
        assert ok_b is False
        assert reason_b == "ungrounded_quote_b"

    def test_random_serendipity_confidence_floor(self) -> None:
        node_a = MemoryNode(
            node_id="a",
            source_kind="episode",
            text="Deploying microservice to production Kubernetes cluster.",
        )
        node_b = MemoryNode(
            node_id="b",
            source_kind="episode",
            text="Vault-9 HSM rotation freezes prod secrets every Friday.",
        )
        pair = MemoryPair(
            node_a=node_a,
            node_b=node_b,
            pair_hash=compute_pair_hash("a", "b"),
            pairing_strategy="random_serendipity",
        )
        base_item = {
            "verdict": "prospective_trigger",
            "urgency": "high",
            "evidence_quote_a": "Deploying microservice to production",
            "evidence_quote_b": "Vault-9 HSM rotation freezes prod secrets",
            "shared_mechanism": "Microservice deploy depends on Vault-9 secrets",
            "condition_cue": "deploying microservice to production",
            "insight_summary": "Remember Vault-9 HSM rotation freezes prod secrets every Friday.",
        }
        validator = AntiApopheniaValidator()
        ok_low, reason_low = validator.validate({**base_item, "confidence": 0.74}, pair)
        assert ok_low is False
        assert reason_low is not None
        assert reason_low.startswith("low_confidence:")

        ok_high, reason_high = validator.validate({**base_item, "confidence": 0.82}, pair)
        assert ok_high is True
        assert reason_high is None

    def test_circular_condition_cue_rejected(self) -> None:
        node_a = MemoryNode(
            node_id="a",
            source_kind="episode",
            text="Deploying microservice to production Kubernetes cluster.",
        )
        node_b = MemoryNode(
            node_id="b",
            source_kind="episode",
            text="Vault-9 HSM rotation freezes prod secrets every Friday.",
        )
        pair = MemoryPair(
            node_a=node_a,
            node_b=node_b,
            pair_hash=compute_pair_hash("a", "b"),
            pairing_strategy="goldilocks_cosine",
            cosine_sim=0.30,
        )
        validator = AntiApopheniaValidator()
        ok, reason = validator.validate(
            {
                "verdict": "prospective_trigger",
                "confidence": 0.90,
                "urgency": "medium",
                "evidence_quote_a": "Deploying microservice to production",
                "evidence_quote_b": "Vault-9 HSM rotation freezes",
                "shared_mechanism": "deploying microservice Vault-9",
                "condition_cue": "Vault-9 HSM rotation freezes prod secrets every Friday",
                "insight_summary": "Vault-9 HSM rotation freezes prod secrets every Friday.",
            },
            pair,
        )
        assert ok is False
        assert reason is not None
        assert reason.startswith("circular_condition_cue:")

    @pytest.mark.asyncio
    async def test_contradiction_candidate_quarantined_and_never_overwrites_semantic_facts(
        self,
    ) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            fact_store = SQLiteFactStore(store)
            ep_a = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Service billing-api connects to Postgres primary on port 5432.",
                    embedding=[1.0, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.95,
                    timestamp=datetime.now(UTC) - timedelta(minutes=5),
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            ep_b = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Security audit requires billing-api to disable port 5432 direct access.",
                    embedding=[0.3, 0.9539, 0.0],
                    confidence=0.9,
                    importance=0.65,
                    timestamp=datetime.now(UTC) - timedelta(hours=24),
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            existing_fact = await fact_store.upsert_fact(
                "t1",
                "user:infrastructure:billing_port",
                "5432",
                confidence=0.95,
                evidence_ids=[str(ep_a.id)],
            )

            tracker = SalienceActivityTracker()
            await tracker.bump_write_seq("t1", store=store)
            probe = MagicMock()
            probe.probe = AsyncMock(
                return_value=ResourceSnapshot(eligible=True, has_local_gpu=False)
            )
            llm_client = MagicMock()
            llm_client.complete_json = AsyncMock(
                return_value={
                    "analyses": [
                        {
                            "pair_index": 0,
                            "verdict": "contradiction_candidate",
                            "confidence": 0.91,
                            "urgency": "high",
                            "evidence_quote_a": "connects to Postgres primary on port 5432",
                            "evidence_quote_b": "disable port 5432 direct access",
                            "shared_mechanism": "Direct Postgres port 5432 access conflicts with audit policy",
                            "condition_cue": "",
                            "insight_summary": "billing-api still uses port 5432 despite audit disabling direct access.",
                        }
                    ]
                }
            )

            worker = DMNWorker(
                store,
                activity_tracker=tracker,
                resource_probe=probe,
                llm_client=llm_client,
                fact_store=fact_store,
                settings=_dmn_test_settings(),
            )
            resp = await worker.run_cycle("t1", namespace="ns", force=False)
            assert resp.status == "completed"
            assert resp.contradictions_flagged == 1

            # Quarantined HYPOTHESIS was persisted
            all_recs = await store.scan(
                "t1", filters={"status": MemoryStatus.ACTIVE.value}, limit=50
            )
            hypotheses = [
                r
                for r in all_recs
                if r.type == MemoryType.HYPOTHESIS
                and (r.metadata or {}).get("dmn_contradiction_candidate") is True
            ]
            assert len(hypotheses) == 1
            assert hypotheses[0].metadata["epistemic_state"] == "pending"
            assert set(hypotheses[0].metadata["evidence_ids"]) >= {str(ep_a.id), str(ep_b.id)}

            # Existing SemanticFact must remain current and untouched
            reloaded = await fact_store.get_fact("t1", "user:infrastructure:billing_port")
            assert reloaded is not None
            assert reloaded.id == existing_fact.id
            assert reloaded.is_current is True
            assert reloaded.value == "5432"
        finally:
            await store.close()


@pytest.mark.asyncio
async def test_eval_freeze_skips_background_polling_without_blocking_run_cycle() -> None:
    """mark_eval_frozen skips the tenant in poll_once while allowing explicit run_cycle,
    and unmark_eval_frozen restores background polling.
    """
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    try:
        tracker = SalienceActivityTracker()
        tracker.register_tenant("t_frozen")
        tracker._last_activity_at["t_frozen"] = datetime.now(UTC) - timedelta(seconds=600)
        await store.upsert(
            MemoryRecordCreate(
                tenant_id="t_frozen",
                namespace="default",
                type=MemoryType.EPISODIC_EVENT,
                text="Eval frozen background polling check.",
                confidence=0.9,
                importance=0.8,
                timestamp=datetime.now(UTC) - timedelta(hours=1),
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )

        probe = MagicMock()
        probe.probe = AsyncMock(
            return_value=ResourceSnapshot(eligible=True, has_local_gpu=False)
        )
        worker = DMNWorker(
            store,
            activity_tracker=tracker,
            resource_probe=probe,
            settings=_dmn_test_settings(drive_min_quiet_seconds=30.0, idle_quiet_seconds=300.0),
        )
        await worker.adapter.bump_write_seq("t_frozen")

        # Mark frozen -> poll_once must skip t_frozen
        worker.mark_eval_frozen("t_frozen")
        assert worker.is_eval_frozen("t_frozen") is True
        frozen_results = await worker.poll_once()
        assert all(r.tenant_id != "t_frozen" for r in frozen_results)

        # Explicit run_cycle still executes for frozen tenant
        explicit_resp = await worker.run_cycle("t_frozen", force=True)
        assert explicit_resp.tenant_id == "t_frozen"
        assert explicit_resp.status == "completed"

        # Unmark frozen -> poll_once processes t_frozen again
        worker.unmark_eval_frozen("t_frozen")
        assert worker.is_eval_frozen("t_frozen") is False
        resumed_results = await worker.poll_once()
        assert any(r.tenant_id == "t_frozen" for r in resumed_results)
    finally:
        await store.close()
