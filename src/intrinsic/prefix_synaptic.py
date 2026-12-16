"""Phases I-4 & I-7: Synaptic Interface (KV-Cache, Delta-RoPE & Provider Prefix Formats).

Provides complementary mechanisms for synaptic KV-cache injection:
1. Universal HTTP / vLLM Automatic Prefix Caching (APC) + Provider Formats:
   - Canonical byte-identical `<synaptic_memory_kv_prefix>` blocks for vLLM/SGLang/OpenAI.
   - Anthropic Messages `cache_control: {"type": "ephemeral"}` system blocks.
   - Gemini `system_instruction` canonical prefix framing.
2. Local PyTorch / transformers==5.12.1 `DynamicCache` White-Box Injection:
   - `clone_dynamic_cache`: safe non-mutating cloning across `DynamicLayer` &
     `DynamicSlidingWindowLayer` with optional batch expansion for beam search.
   - `encode_prefix_cache` + `prepare_inputs_with_kv_cache`: explicit `attention_mask`
     and `position_ids` offset by `l_mem = past_cache.get_seq_length()`.
   - `compose_chunk_caches_with_rope`: `float32` `inv_freq` unit-circle delta-RoPE
     key rotation for modular chunk composition (returns `None` on non-RoPE /
     truncated sliding-window models so callers cleanly fall back to single-pass).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class SynapticKVEntry:
    """Cached KV representation or canonical prefix segment for a memory engram."""

    engram_id: str
    content_hash: str
    canonical_text: str
    kv_tensor_handle: Any | None = None
    tier: str = "hot"  # "hot" | "warm"
    access_count: int = 1


class SynapticKVManager:
    """Manages deterministic KV-prefix synthesis and tiered synaptic KV cache."""

    def __init__(self, max_hot_entries: int = 256, max_warm_entries: int = 1024) -> None:
        self.max_hot_entries = max_hot_entries
        self.max_warm_entries = max_warm_entries
        self._hot_cache: OrderedDict[str, SynapticKVEntry] = OrderedDict()
        self._warm_cache: OrderedDict[str, SynapticKVEntry] = OrderedDict()

    def build_canonical_prefix(
        self,
        packet: Any,
        *,
        max_engrams: int = 12,
    ) -> tuple[str, str, list[str]]:
        """Build a deterministic KV-cache-friendly memory prefix block.

        Returns (canonical_prefix_str, prefix_sha256, engram_ids).
        """
        durable_items: list[tuple[str, str, str]] = []
        observation_items: list[tuple[str, str, str]] = []

        all_mems = (
            list(getattr(packet, "constraints", [])[:4])
            + list(getattr(packet, "facts", [])[:5])
            + list(getattr(packet, "preferences", [])[:4])
            + list(getattr(packet, "procedures", [])[:3])
            + list(getattr(packet, "recent_episodes", [])[:4])
        )
        seen_ids: set[str] = set()
        for mem in all_mems:
            rec = getattr(mem, "record", None)
            if rec is None:
                continue
            eid = str(getattr(rec, "id", "") or getattr(rec, "key", "") or "")
            if not eid or eid in seen_ids:
                continue
            seen_ids.add(eid)
            sort_key = str(getattr(rec, "key", "") or eid)
            mtype = str(
                getattr(getattr(rec, "type", None), "value", getattr(rec, "type", "mem"))
            )
            text = " ".join(str(getattr(rec, "text", "") or "").split())
            if not text:
                continue
            if len(text) > 240:
                text = text[:237].rstrip() + "..."
            line = f"[ENGRAM:{mtype}:{sort_key}] {text}"
            if mtype.lower() == "observation":
                observation_items.append((sort_key, eid, line))
            else:
                durable_items.append((sort_key, eid, line))

        stable_items = durable_items if durable_items else observation_items
        if not stable_items:
            return "", "", []

        stable_items.sort(key=lambda x: x[0])
        selected = stable_items[:max_engrams]

        engram_ids: list[str] = []
        lines = ["<synaptic_memory_kv_prefix>"]
        for _sort_key, eid, line in selected:
            engram_ids.append(eid)
            lines.append(line)
            self._touch_cache(eid, line)
        lines.append("</synaptic_memory_kv_prefix>")

        prefix_str = "\n".join(lines)
        prefix_hash = hashlib.sha256(prefix_str.encode("utf-8")).hexdigest()[:16]
        return prefix_str, prefix_hash, engram_ids

    def build_anthropic_blocks(
        self,
        canonical_prefix: str,
        base_system: str = "",
    ) -> list[dict[str, Any]]:
        """Format canonical prefix as an Anthropic ephemeral-cached system block."""
        blocks: list[dict[str, Any]] = []
        if canonical_prefix and canonical_prefix.strip():
            blocks.append(
                {
                    "type": "text",
                    "text": canonical_prefix.strip(),
                    "cache_control": {"type": "ephemeral"},
                }
            )
        if base_system and base_system.strip():
            blocks.append({"type": "text", "text": base_system.strip()})
        return blocks

    def build_gemini_prefix(
        self,
        canonical_prefix: str,
        base_system: str = "",
    ) -> str:
        """Format canonical prefix for Gemini system_instruction / context caching."""
        parts = [p.strip() for p in (canonical_prefix, base_system) if p and p.strip()]
        return "\n\n".join(parts)

    def _touch_cache(self, engram_id: str, canonical_text: str) -> SynapticKVEntry:
        chash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()[:16]
        if engram_id in self._hot_cache:
            entry = self._hot_cache.pop(engram_id)
            entry.access_count += 1
            self._hot_cache[engram_id] = entry
            return entry

        if engram_id in self._warm_cache:
            entry = self._warm_cache.pop(engram_id)
            entry.tier = "hot"
            entry.access_count += 1
        else:
            entry = SynapticKVEntry(
                engram_id=engram_id,
                content_hash=chash,
                canonical_text=canonical_text,
                tier="hot",
            )

        self._hot_cache[engram_id] = entry
        if len(self._hot_cache) > self.max_hot_entries:
            evicted_id, evicted = self._hot_cache.popitem(last=False)
            evicted.tier = "warm"
            self._warm_cache[evicted_id] = evicted
            if len(self._warm_cache) > self.max_warm_entries:
                self._warm_cache.popitem(last=False)
        return entry

    def store_kv_tensors(self, engram_id: str, canonical_text: str, kv_tensors: Any) -> None:
        """Attach precomputed PyTorch past_key_values to a hot cache entry."""
        entry = self._touch_cache(engram_id, canonical_text)
        entry.kv_tensor_handle = kv_tensors

    def get_entry(self, engram_id: str) -> SynapticKVEntry | None:
        if engram_id in self._hot_cache:
            return self._hot_cache[engram_id]
        return self._warm_cache.get(engram_id)

    def stats(self) -> dict[str, int]:
        return {
            "hot_entries": len(self._hot_cache),
            "warm_entries": len(self._warm_cache),
        }


def _rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _locate_rotary_inv_freq(model: Any) -> Any | None:
    """Locate RoPE `inv_freq` tensor on a HuggingFace model, or None if non-RoPE."""
    base_prefix = str(getattr(model, "base_model_prefix", "") or "")
    base = (
        (getattr(model, base_prefix, None) if base_prefix else None)
        or getattr(model, "model", None)
        or getattr(model, "transformer", None)
        or getattr(model, "gpt_neox", None)
        or model
    )
    if getattr(base, "wpe", None) is not None:
        return None
    rotary = getattr(base, "rotary_emb", None)
    if rotary is not None and getattr(rotary, "inv_freq", None) is not None:
        return rotary.inv_freq
    layers = getattr(base, "layers", None)
    if layers and len(layers) > 0:
        attn = getattr(layers[0], "self_attn", None) or getattr(layers[0], "attention", None)
        rot = getattr(attn, "rotary_emb", None)
        if rot is not None and getattr(rot, "inv_freq", None) is not None:
            return rot.inv_freq
    return None


class SynapticKVInjector:
    """White-box transformers==5.12.1 DynamicCache cloning, preparation & delta-RoPE composition."""

    @staticmethod
    def clone_dynamic_cache(
        cache: Any,
        *,
        config: Any = None,
        device: Any = None,
        expand_batch: int = 1,
    ) -> Any:
        """Clone a transformers DynamicCache without mutating source tensors."""
        from transformers import DynamicCache
        from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

        src_layers = getattr(cache, "layers", None)
        if src_layers is None:
            raise TypeError("Expected a transformers DynamicCache with `.layers`.")

        cloned = DynamicCache(config=config) if config is not None else DynamicCache()
        if config is None:
            for src in src_layers:
                if getattr(src, "is_sliding", False):
                    sw_raw = getattr(src, "sliding_window", None)
                    sw_val = int(sw_raw) if isinstance(sw_raw, int) else 4096
                    cloned.layers.append(DynamicSlidingWindowLayer(sliding_window=sw_val))
                else:
                    cloned.layers.append(DynamicLayer())

        for src, dst_raw in zip(src_layers, cloned.layers, strict=True):
            dst: Any = dst_raw
            if getattr(src, "is_initialized", False) and getattr(src, "keys", None) is not None:
                k = src.keys.detach().clone()
                v = src.values.detach().clone()
                if device is not None:
                    k = k.to(device)
                    v = v.to(device)
                dst.keys = k
                dst.values = v
                dst.dtype = k.dtype
                dst.device = k.device
                dst.is_initialized = True
                if hasattr(dst, "cumulative_length"):
                    dst.cumulative_length = int(getattr(src, "cumulative_length", int(k.shape[-2])))
                if (
                    hasattr(dst, "_sliding_window_tensor")
                    and getattr(src, "_sliding_window_tensor", None) is not None
                ):
                    dst._sliding_window_tensor = (
                        src._sliding_window_tensor.detach().clone().to(k.device)
                    )

        if expand_batch > 1:
            cloned.batch_repeat_interleave(int(expand_batch))
        return cloned

    @staticmethod
    def encode_prefix_cache(
        model: Any,
        tokenizer: Any,
        prefix_text: str,
    ) -> tuple[Any, int]:
        """Pre-compute KV cache tensors for `prefix_text` and return (DynamicCache, seq_len)."""
        import torch

        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        if hasattr(tokenizer, "encode"):
            try:
                ids = tokenizer.encode(prefix_text, add_special_tokens=True)
            except TypeError:
                ids = tokenizer.encode(prefix_text)
            id_list = [int(x) for x in ids]
        else:
            out = tokenizer(prefix_text, return_tensors=None)
            raw = out["input_ids"]
            id_list = [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]

        if not id_list:
            id_list = [1]

        input_ids = torch.tensor([id_list], dtype=torch.long, device=device)
        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=True)
        finally:
            if was_training:
                model.train()

        cloned = SynapticKVInjector.clone_dynamic_cache(
            out.past_key_values,
            config=getattr(model, "config", None),
        )
        return cloned, int(input_ids.shape[1])

    @staticmethod
    def prepare_inputs_with_kv_cache(
        model: Any,
        prompt_input_ids: Any,
        past_cache: Any,
        *,
        prompt_attention_mask: Any | None = None,
        num_beams: int = 1,
        num_return_sequences: int = 1,
    ) -> dict[str, Any]:
        """Prepare model.generate() kwargs with cloned DynamicCache and explicit position_ids."""
        import torch

        l_mem = int(past_cache.get_seq_length())
        bsz, l_prompt = int(prompt_input_ids.shape[0]), int(prompt_input_ids.shape[1])
        dev = prompt_input_ids.device

        expand_batch = (
            max(1, int(num_beams)) if num_beams > 1 else max(1, int(num_return_sequences))
        )
        cloned_cache = SynapticKVInjector.clone_dynamic_cache(
            past_cache,
            config=getattr(model, "config", None),
            device=dev,
            expand_batch=expand_batch,
        )

        if prompt_attention_mask is None:
            prompt_mask = torch.ones((bsz, l_prompt), dtype=torch.long, device=dev)
        else:
            prompt_mask = prompt_attention_mask.to(device=dev, dtype=torch.long)

        mem_mask = torch.ones((bsz, l_mem), dtype=prompt_mask.dtype, device=dev)
        full_attention_mask = torch.cat([mem_mask, prompt_mask], dim=1)

        rel_pos = (prompt_mask.cumsum(dim=-1) - 1).masked_fill(prompt_mask == 0, 0)
        position_ids = l_mem + rel_pos

        return {
            "input_ids": prompt_input_ids,
            "attention_mask": full_attention_mask,
            "position_ids": position_ids,
            "past_key_values": cloned_cache,
            "use_cache": True,
        }

    @staticmethod
    def compose_chunk_caches_with_rope(
        model: Any,
        chunk_caches: list[Any],
    ) -> Any | None:
        """Concatenate independent chunk DynamicCaches by applying exact delta-RoPE rotation."""
        if not chunk_caches:
            return None
        if len(chunk_caches) == 1:
            return SynapticKVInjector.clone_dynamic_cache(
                chunk_caches[0],
                config=getattr(model, "config", None),
            )

        inv_freq_raw = _locate_rotary_inv_freq(model)
        if inv_freq_raw is None:
            return None

        import torch
        from transformers import DynamicCache

        # Abort cleanly if any chunk contains truncated sliding-window states
        for cache in chunk_caches:
            for layer in getattr(cache, "layers", []):
                keys = getattr(layer, "keys", None)
                if keys is None:
                    return None
                cum_len = getattr(layer, "cumulative_length", None)
                if cum_len is not None and int(cum_len) > int(keys.shape[-2]):
                    return None

        num_layers = len(chunk_caches[0].layers)
        if any(len(c.layers) != num_layers for c in chunk_caches):
            return None

        inv_freq = inv_freq_raw.detach().float()
        rotary_dim = int(2 * inv_freq.numel())
        composed = DynamicCache(config=getattr(model, "config", None))
        if not composed.layers:
            from transformers.cache_utils import DynamicLayer

            composed.layers = [DynamicLayer() for _ in range(num_layers)]

        for layer_idx in range(num_layers):
            key_parts: list[torch.Tensor] = []
            val_parts: list[torch.Tensor] = []
            offset = 0

            for chunk_idx, cache in enumerate(chunk_caches):
                src_layer = cache.layers[layer_idx]
                k = src_layer.keys.detach()
                v = src_layer.values.detach()
                chunk_len = int(k.shape[-2])

                if chunk_idx > 0 and offset > 0 and rotary_dim <= int(k.shape[-1]):
                    inv_f = inv_freq.to(device=k.device, dtype=torch.float32)
                    freqs = float(offset) * inv_f
                    emb = torch.cat((freqs, freqs), dim=-1)
                    cos = emb.cos().view(1, 1, 1, rotary_dim)
                    sin = emb.sin().view(1, 1, 1, rotary_dim)

                    k_rot = k[..., :rotary_dim].float()
                    k_rotated = (k_rot * cos) + (_rotate_half(k_rot) * sin)
                    if rotary_dim < int(k.shape[-1]):
                        k = torch.cat((k_rotated.to(k.dtype), k[..., rotary_dim:]), dim=-1)
                    else:
                        k = k_rotated.to(k.dtype)

                key_parts.append(k)
                val_parts.append(v)
                offset += chunk_len

            k_cat = torch.cat(key_parts, dim=-2)
            v_cat = torch.cat(val_parts, dim=-2)
            dst_layer: Any = composed.layers[layer_idx]
            dst_layer.keys = k_cat
            dst_layer.values = v_cat
            dst_layer.dtype = k_cat.dtype
            dst_layer.device = k_cat.device
            dst_layer.is_initialized = True
            if hasattr(dst_layer, "cumulative_length"):
                dst_layer.cumulative_length = int(k_cat.shape[-2])
                if hasattr(dst_layer, "sliding_window") and dst_layer.sliding_window:
                    if int(k_cat.shape[-2]) >= int(dst_layer.sliding_window):
                        return None

        return composed
