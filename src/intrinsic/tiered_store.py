"""Phase I-7: Tiered Latent Hierarchy (Hot VRAM / Warm RAM / Cold Disk Store).

Manages three-tier caching for:
- Calibrated CrossSpaceProjector instances (with optional .npz cold disk persistence)
- Per-layer steering vectors
- Pre-computed DynamicCache / KV-cache objects with VRAM budget & CUDA free-memory demotion
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .activation_hooks import CrossSpaceProjector, HiddenToEmbeddingProjector
from .format_version_fence import (
    FormatReadOutcome,
    FormatVersionFence,
    VersionedStateEnvelope,
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _safe_filename(model_id: str) -> str:
    slug = _SAFE_NAME_RE.sub("_", model_id).strip("_") or "model"
    digest = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:64]}_{digest}.npz"


def _cuda_low_free_memory(min_free_ratio: float = 0.15) -> bool:
    """Return True if CUDA is available and free VRAM ratio dropped below threshold."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        free_b, total_b = torch.cuda.mem_get_info()
        if total_b <= 0:
            return False
        return (free_b / total_b) < min_free_ratio
    except Exception:
        return False


def _move_kv_cache_to_cpu(cache_obj: Any) -> Any:
    """Move a DynamicCache or tensor structure to CPU RAM to release VRAM."""
    if cache_obj is None:
        return None
    layers = getattr(cache_obj, "layers", None)
    if layers is not None:
        for layer in layers:
            for attr in ("keys", "values", "_sliding_window_tensor"):
                tensor = getattr(layer, attr, None)
                if tensor is not None and hasattr(tensor, "device") and tensor.device.type != "cpu":
                    setattr(layer, attr, tensor.detach().cpu())
            if hasattr(layer, "device"):
                with contextlib.suppress(Exception):
                    import torch

                    layer.device = torch.device("cpu")
    return cache_obj


@dataclass
class _KVCacheRecord:
    key: tuple[str, str]
    cache_obj: Any
    byte_size: int


class TieredIntrinsicStore:
    """Thread-safe 3-tier (hot VRAM / warm CPU RAM / cold disk) latent memory store."""

    def __init__(
        self,
        *,
        max_vram_bytes: int = 512 * 1024 * 1024,
        max_ram_bytes: int = 2 * 1024 * 1024 * 1024,
        cache_dir: str | Path | None = None,
        pipeline_version: str = "v3.4",
        format_fence: FormatVersionFence | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.max_vram_bytes = max(0, int(max_vram_bytes))
        self.max_ram_bytes = max(0, int(max_ram_bytes))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.pipeline_version = (pipeline_version or "v3.4").strip() or "v3.4"
        self.format_fence = format_fence or FormatVersionFence(
            current_format_version=1,
            rollback_floor_version=1,
            writer_compat_epoch=1,
        )

        self._projectors: dict[str, CrossSpaceProjector] = {}
        self._reverse_projectors: dict[str, HiddenToEmbeddingProjector] = {}
        self._steering_vectors: OrderedDict[tuple[str, str], dict[int, list[float]]] = OrderedDict()
        self._steering_versions: dict[tuple[str, str], str] = {}
        self._max_steering_entries = 1024

        self._hot_kv: OrderedDict[tuple[str, str], _KVCacheRecord] = OrderedDict()
        self._warm_kv: OrderedDict[tuple[str, str], _KVCacheRecord] = OrderedDict()
        self._kv_versions: dict[tuple[str, str], str] = {}
        self._hot_bytes = 0
        self._warm_bytes = 0
        self._demotions = 0
        self._evictions = 0

    def _projector_path(self, model_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        base_real = os.path.realpath(os.path.join(os.fspath(self.cache_dir), "projectors"))
        base_prefix = base_real if base_real.endswith(os.sep) else base_real + os.sep
        candidate_real = os.path.realpath(os.path.join(base_real, _safe_filename(model_id)))
        if candidate_real.startswith(base_prefix):
            return Path(candidate_real)
        return None

    def register_projector(
        self,
        model_id: str,
        projector: CrossSpaceProjector,
        *,
        persist: bool = True,
    ) -> None:
        """Register a calibrated CrossSpaceProjector in memory and optionally cold disk."""
        with self._lock:
            self._projectors[model_id] = projector
            if persist:
                path = self._projector_path(model_id)
                if path is not None:
                    projector.save(path)

    def get_projector(self, model_id: str) -> CrossSpaceProjector | None:
        """Return a registered projector, lazy-loading from cold disk if available."""
        with self._lock:
            proj = self._projectors.get(model_id)
            if proj is not None:
                return proj
            path = self._projector_path(model_id)
            if path is not None and path.is_file():
                with contextlib.suppress(Exception):
                    loaded = CrossSpaceProjector.load(path)
                    self._projectors[model_id] = loaded
                    return loaded
            return None

    def _reverse_projector_path(self, model_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        base_real = os.path.realpath(os.path.join(os.fspath(self.cache_dir), "reverse_projectors"))
        base_prefix = base_real if base_real.endswith(os.sep) else base_real + os.sep
        candidate_real = os.path.realpath(os.path.join(base_real, _safe_filename(model_id)))
        if candidate_real.startswith(base_prefix):
            return Path(candidate_real)
        return None

    def register_reverse_projector(
        self,
        model_id: str,
        projector: HiddenToEmbeddingProjector,
        *,
        persist: bool = True,
    ) -> None:
        """Register a calibrated HiddenToEmbeddingProjector in memory and optionally cold disk."""
        with self._lock:
            self._reverse_projectors[model_id] = projector
            if persist:
                path = self._reverse_projector_path(model_id)
                if path is not None:
                    projector.save(path)

    def get_reverse_projector(self, model_id: str) -> HiddenToEmbeddingProjector | None:
        """Return a registered reverse projector, lazy-loading from cold disk if available."""
        with self._lock:
            proj = self._reverse_projectors.get(model_id)
            if proj is not None:
                return proj
            path = self._reverse_projector_path(model_id)
            if path is not None and path.is_file():
                with contextlib.suppress(Exception):
                    loaded = HiddenToEmbeddingProjector.load(path)
                    self._reverse_projectors[model_id] = loaded
                    return loaded
            return None

    def put_steering_vector(
        self,
        model_id: str,
        key: str,
        vector_by_layer: dict[int, list[float]],
        *,
        pipeline_version: str | None = None,
        format_version: int | None = None,
        min_readable_version: int | None = None,
        writer_compat_epoch: int | None = None,
        compat_fallback_vectors: dict[int, list[float]] | None = None,
    ) -> VersionedStateEnvelope:
        """Store per-layer steering vectors stamped with pipeline_version and FormatVersionFence."""
        cache_key = (model_id, key)
        artifact_key = f"steering:{model_id}:{key}"
        copied = {int(k): list(v) for k, v in vector_by_layer.items()}
        serialized_layers = {str(k): list(v) for k, v in copied.items()}
        fb_payload = (
            {
                "pipeline_version": (pipeline_version or self.pipeline_version).strip()
                or self.pipeline_version,
                "vectors": {str(int(k)): list(v) for k, v in compat_fallback_vectors.items()},
            }
            if compat_fallback_vectors is not None
            else None
        )
        eff_ver = (pipeline_version or self.pipeline_version).strip() or self.pipeline_version
        with self._lock:
            verdict = self.format_fence.validate_and_wrap_write(
                artifact_key,
                {"pipeline_version": eff_ver, "vectors": serialized_layers},
                format_version=format_version,
                min_readable_version=min_readable_version,
                writer_compat_epoch=writer_compat_epoch,
                compat_fallback_payload=fb_payload,
                strict=True,
            )
            assert verdict.envelope is not None
            if cache_key in self._steering_vectors:
                self._steering_vectors.pop(cache_key)
            self._steering_vectors[cache_key] = copied
            self._steering_versions[cache_key] = eff_ver
            while len(self._steering_vectors) > self._max_steering_entries:
                evicted_key, _ = self._steering_vectors.popitem(last=False)
                self._steering_versions.pop(evicted_key, None)
            return verdict.envelope

    def get_steering_vector(
        self,
        model_id: str,
        key: str,
        *,
        expected_pipeline_version: str | None = None,
        reader_format_version: int | None = None,
    ) -> dict[int, list[float]] | None:
        """Retrieve cached per-layer steering vectors, enforcing pipeline & format compatibility."""
        cache_key = (model_id, key)
        artifact_key = f"steering:{model_id}:{key}"
        req_ver = (
            expected_pipeline_version or self.pipeline_version
        ).strip() or self.pipeline_version
        with self._lock:
            vec = self._steering_vectors.get(cache_key)
            if vec is None:
                return None
            stamped_ver = self._steering_versions.get(cache_key, self.pipeline_version)
            if stamped_ver != req_ver:
                self._steering_vectors.pop(cache_key, None)
                self._steering_versions.pop(cache_key, None)
                self._evictions += 1
                return None
            if (
                reader_format_version is not None
                and self.format_fence.get_envelope(artifact_key) is not None
            ):
                outcome = self.format_fence.read_envelope(
                    artifact_key, reader_version=reader_format_version
                )
                if not outcome.readable or outcome.resolved_payload is None:
                    return None
                raw_vecs = outcome.resolved_payload.get("vectors")
                if isinstance(raw_vecs, dict):
                    self._steering_vectors.move_to_end(cache_key)
                    return {int(k): list(v) for k, v in raw_vecs.items()}
            self._steering_vectors.move_to_end(cache_key)
            return {k: list(v) for k, v in vec.items()}

    def export_steering_envelope(self, model_id: str, key: str) -> VersionedStateEnvelope | None:
        """Return the format-fenced ``VersionedStateEnvelope`` for a cached steering artifact."""
        with self._lock:
            return self.format_fence.get_envelope(f"steering:{model_id}:{key}")

    def import_steering_envelope(
        self,
        envelope_or_dict: VersionedStateEnvelope | dict[str, Any],
        *,
        reader_format_version: int | None = None,
    ) -> FormatReadOutcome:
        """Validate and load a serialized steering state envelope under ``FormatVersionFence``."""
        with self._lock:
            return self.format_fence.read_envelope(
                envelope_or_dict, reader_version=reader_format_version
            )

    def upgrade_pipeline_version(self, new_pipeline_version: str) -> int:
        """Advance store pipeline_version and expire all stale-version calibration artifacts."""
        next_ver = (new_pipeline_version or "").strip()
        if not next_ver:
            raise ValueError("new_pipeline_version must be non-empty")
        expired = 0
        with self._lock:
            if next_ver == self.pipeline_version:
                return 0
            self.pipeline_version = next_ver
            stale_steering = [k for k, ver in self._steering_versions.items() if ver != next_ver]
            for k in stale_steering:
                if self._steering_vectors.pop(k, None) is not None:
                    expired += 1
                self._steering_versions.pop(k, None)

            stale_kv = [k for k, ver in self._kv_versions.items() if ver != next_ver]
            for k in stale_kv:
                hot_rec = self._hot_kv.pop(k, None)
                if hot_rec is not None:
                    self._hot_bytes = max(0, self._hot_bytes - hot_rec.byte_size)
                    expired += 1
                warm_rec = self._warm_kv.pop(k, None)
                if warm_rec is not None:
                    self._warm_bytes = max(0, self._warm_bytes - warm_rec.byte_size)
                    expired += 1
                self._kv_versions.pop(k, None)
            self._evictions += expired
        return expired

    def _demote_oldest_hot_kv(self) -> bool:
        if not self._hot_kv:
            return False
        key, rec = self._hot_kv.popitem(last=False)
        self._hot_bytes = max(0, self._hot_bytes - rec.byte_size)
        rec.cache_obj = _move_kv_cache_to_cpu(rec.cache_obj)
        self._warm_kv[key] = rec
        self._warm_bytes += rec.byte_size
        self._demotions += 1

        while self._warm_kv and self._warm_bytes > self.max_ram_bytes:
            _, evicted = self._warm_kv.popitem(last=False)
            self._warm_bytes = max(0, self._warm_bytes - evicted.byte_size)
            self._evictions += 1
        return True

    def put_kv_cache(
        self,
        model_id: str,
        prefix_hash: str,
        cache_obj: Any,
        byte_size: int,
    ) -> None:
        """Insert a KV-cache object into hot tier, demoting oldest entries under pressure."""
        cache_key = (model_id, prefix_hash)
        size = max(0, int(byte_size))
        with self._lock:
            if cache_key in self._hot_kv:
                old = self._hot_kv.pop(cache_key)
                self._hot_bytes = max(0, self._hot_bytes - old.byte_size)
            if cache_key in self._warm_kv:
                old_warm = self._warm_kv.pop(cache_key)
                self._warm_bytes = max(0, self._warm_bytes - old_warm.byte_size)

            while self._hot_kv and (
                self._hot_bytes + size > self.max_vram_bytes or _cuda_low_free_memory()
            ):
                if not self._demote_oldest_hot_kv():
                    break

            rec = _KVCacheRecord(key=cache_key, cache_obj=cache_obj, byte_size=size)
            self._kv_versions[cache_key] = self.pipeline_version
            if size <= self.max_vram_bytes and not _cuda_low_free_memory():
                self._hot_kv[cache_key] = rec
                self._hot_bytes += size
            else:
                rec.cache_obj = _move_kv_cache_to_cpu(rec.cache_obj)
                self._warm_kv[cache_key] = rec
                self._warm_bytes += size
                self._demotions += 1
                while self._warm_kv and self._warm_bytes > self.max_ram_bytes:
                    _, evicted = self._warm_kv.popitem(last=False)
                    self._warm_bytes = max(0, self._warm_bytes - evicted.byte_size)
                    self._evictions += 1

    def get_kv_cache(self, model_id: str, prefix_hash: str) -> Any | None:
        """Retrieve a cached KV-cache object from hot or warm tier."""
        cache_key = (model_id, prefix_hash)
        with self._lock:
            rec = self._hot_kv.get(cache_key)
            if rec is not None:
                self._hot_kv.move_to_end(cache_key)
                return rec.cache_obj
            rec = self._warm_kv.get(cache_key)
            if rec is not None:
                self._warm_kv.move_to_end(cache_key)
                return rec.cache_obj
            return None

    def stats(self) -> dict[str, Any]:
        """Return tier counts, byte usage, eviction telemetry, and registered models."""
        with self._lock:
            return {
                "pipeline_version": self.pipeline_version,
                "hot_kv_count": len(self._hot_kv),
                "warm_kv_count": len(self._warm_kv),
                "hot_bytes": self._hot_bytes,
                "warm_bytes": self._warm_bytes,
                "demotions": self._demotions,
                "evictions": self._evictions,
                "steering_vector_count": len(self._steering_vectors),
                "registered_projector_models": sorted(self._projectors.keys()),
                "registered_reverse_projector_models": sorted(self._reverse_projectors.keys()),
                "format_fence": self.format_fence.stats(),
            }


_DEFAULT_TIERED_STORE: TieredIntrinsicStore | None = None


def get_tiered_intrinsic_store() -> TieredIntrinsicStore:
    """Return singleton TieredIntrinsicStore instance."""
    global _DEFAULT_TIERED_STORE
    if _DEFAULT_TIERED_STORE is None:
        cache_dir = Path(
            os.environ.get(
                "INTRINSIC__CACHE_DIR",
                str(Path(__file__).resolve().parents[2] / ".cache" / "cml_intrinsic"),
            )
        )
        _DEFAULT_TIERED_STORE = TieredIntrinsicStore(cache_dir=cache_dir)
    return _DEFAULT_TIERED_STORE
