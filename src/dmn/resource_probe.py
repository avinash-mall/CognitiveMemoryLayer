"""Zero-dependency system telemetry and opportunistic GPU/RAM/queue probing for DMN."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import Field

from cml_contracts.models import ResourceProbeSnapshot

from ..core.config import DMNSettings
from ..utils.logging_config import get_logger

logger = get_logger(__name__)

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s+\d+)?$"
)
_RUNNING_METRICS = frozenset(
    {"vllm:num_requests_running", "sglang:num_running_reqs", "basalt_requests_running"}
)
_WAITING_METRICS = frozenset(
    {"vllm:num_requests_waiting", "sglang:num_queue_reqs", "basalt_requests_waiting"}
)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


def resolve_dmn_settings(settings: Any | None = None) -> tuple[Any, bool]:
    """Resolve ``(dmn_settings, enabled)`` from explicit config or global app settings."""
    if settings is not None:
        nested = getattr(settings, "dmn", None)
        cfg = nested if nested is not None else settings
        features = getattr(settings, "features", None)
        if features is not None and hasattr(features, "dmn_idle_enabled"):
            enabled = bool(features.dmn_idle_enabled)
        else:
            enabled = bool(getattr(cfg, "enabled", True))
        return cfg, enabled

    try:
        from ..core.config import get_settings

        app_settings = get_settings()
        cfg = getattr(app_settings, "dmn", None) or DMNSettings()
        enabled = bool(getattr(getattr(app_settings, "features", None), "dmn_idle_enabled", True))
        return cfg, enabled
    except Exception:
        return DMNSettings(), True


class ResourceSnapshot(ResourceProbeSnapshot):
    """Point-in-time host RAM, CPU, GPU SM, and inference queue eligibility snapshot."""

    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cached: bool = False

    @property
    def inference_running(self) -> int | None:
        return self.inference_requests_running

    @property
    def inference_waiting(self) -> int | None:
        return self.inference_requests_waiting


class ResourceProbe:
    """Probes host RAM, CPU load, local GPU SM utilization, and local inference queues."""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        cache_ttl_seconds: float | None = None,
        min_mem_available_mb: float | None = None,
        max_cpu_load_ratio: float | None = None,
        max_gpu_utilization_pct: float | None = None,
        gpu_sample_delay_seconds: float | None = None,
        check_inference_metrics: bool | None = None,
        llm_base_url: str | None = None,
        proc_meminfo_path: str = "/proc/meminfo",
        proc_loadavg_path: str = "/proc/loadavg",
    ) -> None:
        cfg, _enabled = resolve_dmn_settings(settings)
        self.cache_ttl_seconds = float(
            cache_ttl_seconds
            if cache_ttl_seconds is not None
            else getattr(cfg, "resource_cache_ttl_seconds", 5.0)
        )
        self.min_mem_available_mb = float(
            min_mem_available_mb
            if min_mem_available_mb is not None
            else getattr(cfg, "min_mem_available_mb", 4096)
        )
        cfg_cpu = getattr(cfg, "max_cpu_load_ratio", None)
        self.max_cpu_load_ratio = max_cpu_load_ratio if max_cpu_load_ratio is not None else cfg_cpu
        self.max_gpu_utilization_pct = float(
            max_gpu_utilization_pct
            if max_gpu_utilization_pct is not None
            else getattr(cfg, "max_gpu_utilization_pct", 15.0)
        )
        self.gpu_sample_delay_seconds = float(
            gpu_sample_delay_seconds
            if gpu_sample_delay_seconds is not None
            else getattr(cfg, "gpu_sample_delay_seconds", 0.35)
        )
        self.check_inference_metrics = bool(
            check_inference_metrics
            if check_inference_metrics is not None
            else getattr(cfg, "check_inference_metrics", True)
        )
        self.llm_base_url = (
            llm_base_url if llm_base_url is not None else getattr(cfg, "llm_base_url", None)
        )
        if self.llm_base_url is None:
            try:
                from ..core.config import get_settings

                self.llm_base_url = getattr(get_settings().llm_internal, "base_url", None)
            except Exception:
                self.llm_base_url = None

        self._proc_meminfo_path = Path(proc_meminfo_path)
        self._proc_loadavg_path = Path(proc_loadavg_path)
        self._cached_snapshot: ResourceSnapshot | None = None
        self._cached_monotonic: float = 0.0
        self._gpu_unavailable: bool = False
        self._nvml_initialized: bool = False

    def invalidate_cache(self) -> None:
        """Clear the TTL snapshot cache."""
        self._cached_snapshot = None
        self._cached_monotonic = 0.0

    def _read_mem_available_mb(self) -> float | None:
        if self._proc_meminfo_path.exists():
            try:
                for line in self._proc_meminfo_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / 1024.0
            except Exception:
                pass
        try:
            psutil = importlib.import_module("psutil")
            return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
        except Exception:
            return None

    def _read_cpu_load_ratio(self) -> float | None:
        cpus = max(1, os.cpu_count() or 1)
        if self._proc_loadavg_path.exists():
            try:
                first = self._proc_loadavg_path.read_text(encoding="utf-8").split()[0]
                return float(first) / cpus
            except Exception:
                pass
        try:
            return float(os.getloadavg()[0]) / cpus
        except Exception:
            return None

    def _sample_pynvml(self) -> float | None:
        try:
            pynvml = importlib.import_module("pynvml")
        except ImportError:
            return None
        try:
            if not self._nvml_initialized:
                pynvml.nvmlInit()
                self._nvml_initialized = True
            count = int(pynvml.nvmlDeviceGetCount())
            if count <= 0:
                return None
            utils = [
                float(
                    pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(i)).gpu
                )
                for i in range(count)
            ]
            return max(utils) if utils else None
        except Exception:
            return None

    async def _sample_nvidia_smi(self) -> float | None:
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _stderr = await asyncio.wait_for(proc.communicate(), timeout=1.5)
        except FileNotFoundError:
            self._gpu_unavailable = True
            return None
        except TimeoutError:
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.communicate()
            self._gpu_unavailable = True
            return None
        except Exception:
            self._gpu_unavailable = True
            return None

        if proc.returncode != 0:
            self._gpu_unavailable = True
            return None

        vals: list[float] = []
        for raw_line in stdout.decode("utf-8", errors="ignore").splitlines():
            cleaned = raw_line.strip().rstrip("%").strip()
            if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NOT SUPPORTED"}:
                continue
            try:
                vals.append(float(cleaned))
            except ValueError:
                continue
        if not vals:
            self._gpu_unavailable = True
            return None
        return max(vals)

    async def _sample_gpu_utilization(self) -> float | None:
        if self._gpu_unavailable:
            return None
        nvml_val = self._sample_pynvml()
        if nvml_val is not None:
            return nvml_val
        return await self._sample_nvidia_smi()

    @staticmethod
    def _build_local_metrics_url(llm_base_url: str | None) -> str | None:
        if not llm_base_url:
            return None
        parsed = urlparse(llm_base_url.strip())
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOCAL_HOSTS:
            return None
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        return f"{parsed.scheme}://{parsed.netloc}{path}/metrics"

    @staticmethod
    def _parse_prometheus_queue_metrics(body: str) -> tuple[int, int]:
        running = 0.0
        waiting = 0.0
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            match = _PROM_LINE_RE.match(stripped)
            if not match:
                continue
            metric_name, val_str = match.group(1), match.group(2)
            if metric_name in _RUNNING_METRICS:
                running += float(val_str)
            elif metric_name in _WAITING_METRICS:
                waiting += float(val_str)
        return round(running), round(waiting)

    @staticmethod
    def _parse_inference_queue_metrics(body: str) -> tuple[int, int]:
        if body.lstrip().startswith("{"):
            data = json.loads(body)
            live = data.get("live") if isinstance(data, dict) else None
            engine = data.get("engine") if isinstance(data, dict) else None
            slots = live.get("slots") if isinstance(live, dict) else None
            running = (
                slots.get("active")
                if isinstance(slots, dict) and "active" in slots
                else (
                    engine.get("running") if isinstance(engine, dict) and "running" in engine else 0
                )
            )
            waiting = (
                live.get("queued")
                if isinstance(live, dict) and "queued" in live and live.get("queued") is not None
                else (
                    slots.get("queue_depth")
                    if isinstance(slots, dict) and "queue_depth" in slots
                    else 0
                )
            )
            return max(0, int(running or 0)), max(0, int(waiting or 0))
        return ResourceProbe._parse_prometheus_queue_metrics(body)

    async def _probe_inference_queue(self) -> tuple[int | None, int | None]:
        if not self.check_inference_metrics:
            return None, None
        metrics_url = self._build_local_metrics_url(self.llm_base_url)
        if not metrics_url:
            return None, None
        try:
            async with httpx.AsyncClient(timeout=0.3, headers={"Accept": "text/plain"}) as client:
                resp = await client.get(metrics_url)
            if resp.status_code != 200:
                return None, None
            return self._parse_inference_queue_metrics(resp.text)
        except Exception:
            return None, None

    async def probe(
        self,
        *,
        single_sample: bool = False,
        force_refresh: bool = False,
    ) -> ResourceSnapshot:
        """Probe system eligibility with a configurable TTL snapshot cache."""
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self.cache_ttl_seconds > 0
            and self._cached_snapshot is not None
            and (now_mono - self._cached_monotonic) < self.cache_ttl_seconds
        ):
            return self._cached_snapshot.model_copy(update={"cached": True})

        mem_available_mb = self._read_mem_available_mb()
        cpu_load_ratio = self._read_cpu_load_ratio()

        eligible = True
        block_reason: str | None = None

        if mem_available_mb is not None and mem_available_mb < self.min_mem_available_mb:
            eligible = False
            block_reason = (
                f"low_mem_available:{mem_available_mb:.0f}MB<{self.min_mem_available_mb:g}MB"
            )
        elif (
            self.max_cpu_load_ratio is not None
            and cpu_load_ratio is not None
            and cpu_load_ratio > float(self.max_cpu_load_ratio)
        ):
            eligible = False
            block_reason = f"cpu_busy:{cpu_load_ratio:.2f}>{float(self.max_cpu_load_ratio):.2f}"

        has_local_gpu = False
        gpu_util: float | None = None
        if eligible and not self._gpu_unavailable:
            sample1 = await self._sample_gpu_utilization()
            if sample1 is not None:
                has_local_gpu = True
                gpu_util = sample1
                if (
                    sample1 <= self.max_gpu_utilization_pct
                    and not single_sample
                    and self.gpu_sample_delay_seconds > 0
                ):
                    await asyncio.sleep(self.gpu_sample_delay_seconds)
                    sample2 = await self._sample_gpu_utilization()
                    if sample2 is not None:
                        gpu_util = max(sample1, sample2)
                if gpu_util > self.max_gpu_utilization_pct:
                    eligible = False
                    block_reason = f"gpu_busy:{gpu_util:.1f}%>{self.max_gpu_utilization_pct:.1f}%"

        inf_running: int | None = None
        inf_waiting: int | None = None
        if eligible:
            inf_running, inf_waiting = await self._probe_inference_queue()
            if (inf_running or 0) > 0 or (inf_waiting or 0) > 0:
                eligible = False
                block_reason = (
                    f"inference_queue_busy:running={inf_running or 0},waiting={inf_waiting or 0}"
                )

        snapshot = ResourceSnapshot(
            eligible=eligible,
            block_reason=block_reason,
            mem_available_mb=mem_available_mb,
            cpu_load_ratio=cpu_load_ratio,
            has_local_gpu=has_local_gpu,
            gpu_utilization_pct=gpu_util,
            inference_requests_running=inf_running,
            inference_requests_waiting=inf_waiting,
            checked_at=datetime.now(UTC),
            cached=False,
        )
        self._cached_snapshot = snapshot
        self._cached_monotonic = time.monotonic()
        return snapshot


__all__ = [
    "DMNSettings",
    "ResourceProbe",
    "ResourceSnapshot",
    "resolve_dmn_settings",
]
