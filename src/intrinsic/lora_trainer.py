"""Phase I-8: Multi-Tenant White-Box LoRA Injection, Micro-Sleep SFT & PEFT I/O.

Supports:
- Both `torch.nn.Linear` (Qwen, Llama, Mistral, Gemma, Phi, GPT-NeoX) and
  `transformers.pytorch_utils.Conv1D` (GPT-2) base layers.
- Strict request/coroutine isolation via `_ACTIVE_LORA_ADAPTER` ContextVar so
  multiple tenants can run concurrently on the same shared base weights.
- Micro-sleep SFT distillation (`distill_memories`) and standard PEFT
  (`adapter_config.json` + `adapter_model.safetensors`) save/load round-trips.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as fn

_ACTIVE_LORA_ADAPTER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "cml_active_lora_adapter", default=None
)

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "v_proj",
    "qkv_proj",
    "c_attn",
    "query_key_value",
)

_SKIP_PATH_FRAGMENTS = ("lm_head", "embed_tokens", "wte", "wpe", "embed_in")


def _safe_param_key(adapter_id: str) -> str:
    return adapter_id.replace(".", "__dot__").replace("/", "__slash__")


class MultiTenantLoRALinear(nn.Module):
    """Drop-in LoRA wrapper around nn.Linear or transformers Conv1D with ContextVar routing."""

    def __init__(self, base_layer: nn.Module) -> None:
        super().__init__()
        self.base_layer = base_layer
        base_any: Any = base_layer
        self.is_conv1d = type(base_layer).__name__ == "Conv1D"
        if self.is_conv1d:
            self.in_features = int(base_any.nx)
            self.out_features = int(base_any.nf)
        else:
            self.in_features = int(base_any.in_features)
            self.out_features = int(base_any.out_features)

        for param in self.base_layer.parameters():
            param.requires_grad_(False)

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scales: dict[str, float] = {}
        self.ranks: dict[str, int] = {}
        self.alphas: dict[str, float] = {}
        self._key_map: dict[str, str] = {}

    def _base_device(self) -> torch.device:
        for param in self.base_layer.parameters():
            return param.device
        return torch.device("cpu")

    def add_adapter(self, adapter_id: str, rank: int = 8, alpha: float = 16.0) -> None:
        """Attach or re-initialize a LoRA adapter on this layer."""
        key = _safe_param_key(adapter_id)
        dev = self._base_device()
        r = max(1, int(rank))
        a_param = nn.Parameter(torch.empty((r, self.in_features), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(a_param, a=math.sqrt(5))
        b_param = nn.Parameter(torch.zeros((self.out_features, r), dtype=torch.float32, device=dev))
        self.lora_A[key] = a_param
        self.lora_B[key] = b_param
        self.scales[adapter_id] = float(alpha) / float(r)
        self.ranks[adapter_id] = r
        self.alphas[adapter_id] = float(alpha)
        self._key_map[adapter_id] = key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        aid = _ACTIVE_LORA_ADAPTER.get()
        if not aid or aid not in self._key_map:
            return base_out
        key = self._key_map[aid]
        a_mat = self.lora_A[key]
        b_mat = self.lora_B[key]
        delta = fn.linear(fn.linear(x.to(a_mat.dtype), a_mat), b_mat) * self.scales[aid]
        return base_out + delta.to(base_out.dtype)


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


class IntrinsicLoRAManager:
    """Manages multi-tenant LoRA injection, ContextVar activation, SFT distillation, and PEFT I/O."""

    def __init__(self) -> None:
        self._train_lock = threading.Lock()

    @staticmethod
    def ensure_lora_modules(
        model: nn.Module,
        target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES,
    ) -> list[str]:
        """Wrap matching Linear/Conv1D modules in MultiTenantLoRALinear in-place."""
        wrapped_paths: list[str] = []
        candidates: list[tuple[str, nn.Module]] = []

        for name, mod in list(model.named_modules()):
            if not name:
                continue
            if ".base_layer" in name or name.endswith(".base_layer"):
                continue
            if any(frag in name for frag in _SKIP_PATH_FRAGMENTS):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in target_modules:
                continue
            if isinstance(mod, MultiTenantLoRALinear):
                wrapped_paths.append(name)
                continue
            if isinstance(mod, nn.Linear) or type(mod).__name__ == "Conv1D":
                candidates.append((name, mod))

        for name, mod in candidates:
            wrapper = MultiTenantLoRALinear(mod)
            _set_submodule(model, name, wrapper)
            wrapped_paths.append(name)

        return wrapped_paths

    @staticmethod
    def add_adapter(
        model: nn.Module,
        adapter_id: str,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES,
    ) -> list[str]:
        """Ensure LoRA wrappers exist and attach `adapter_id` weights to each wrapper."""
        paths = IntrinsicLoRAManager.ensure_lora_modules(model, target_modules=target_modules)
        for name, mod in model.named_modules():
            if isinstance(mod, MultiTenantLoRALinear) and name in paths:
                if adapter_id not in mod._key_map:
                    mod.add_adapter(adapter_id, rank=rank, alpha=alpha)
        return paths

    @staticmethod
    @contextlib.contextmanager
    def activate_adapter(adapter_id: str | None) -> Iterator[None]:
        """Context manager activating `adapter_id` strictly for the current coroutine/thread."""
        token = _ACTIVE_LORA_ADAPTER.set(adapter_id)
        try:
            yield
        finally:
            _ACTIVE_LORA_ADAPTER.reset(token)

    @staticmethod
    def _encode_item(
        tokenizer: Any,
        item: str | dict[str, str],
        max_length: int,
    ) -> tuple[list[int], list[int]]:
        def _enc(text: str) -> list[int]:
            if hasattr(tokenizer, "encode"):
                try:
                    ids = tokenizer.encode(text, add_special_tokens=True)
                except TypeError:
                    ids = tokenizer.encode(text)
                return [int(x) for x in ids]
            out = tokenizer(text, return_tensors=None)
            raw = out["input_ids"]
            return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]

        if isinstance(item, dict):
            prompt = str(item.get("prompt", "") or "").strip()
            completion = str(item.get("completion", "") or "").strip()
            if prompt and completion:
                p_ids = _enc(prompt + " ")
                c_ids = _enc(completion)
                ids = (p_ids + c_ids)[:max_length]
                labels = ([-100] * min(len(p_ids), len(ids))) + ids[len(p_ids) :]
                if all(lbl == -100 for lbl in labels):
                    labels = list(ids)
                return ids, labels
            text = f"{prompt} {completion}".strip()
        else:
            text = str(item).strip()

        ids = _enc(text)[:max_length]
        if len(ids) < 2:
            ids = [*ids, 1, 2][:2]
        return ids, list(ids)

    def distill_memories(
        self,
        model: nn.Module,
        tokenizer: Any,
        items: Sequence[str | dict[str, str]],
        *,
        adapter_id: str,
        rank: int = 8,
        alpha: float = 16.0,
        steps: int = 12,
        lr: float = 1e-3,
        max_length: int = 256,
        target_modules: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Run micro-sleep causal-LM SFT on `items` into `adapter_id` keeping base weights frozen."""
        if not items:
            return {
                "adapter_id": adapter_id,
                "steps": 0,
                "initial_loss": 0.0,
                "final_loss": 0.0,
                "num_items": 0,
            }

        resolved_targets = target_modules or DEFAULT_LORA_TARGET_MODULES
        sequences = [self._encode_item(tokenizer, it, max_length) for it in items]

        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        with self._train_lock:
            self.add_adapter(
                model,
                adapter_id,
                rank=rank,
                alpha=alpha,
                target_modules=resolved_targets,
            )
            key = _safe_param_key(adapter_id)

            for p in model.parameters():
                p.requires_grad_(False)

            trainable_params: list[nn.Parameter] = []
            for mod in model.modules():
                if isinstance(mod, MultiTenantLoRALinear) and key in mod.lora_A:
                    mod.lora_A[key].requires_grad_(True)
                    mod.lora_B[key].requires_grad_(True)
                    trainable_params.extend([mod.lora_A[key], mod.lora_B[key]])

            if not trainable_params:
                raise RuntimeError(
                    f"No LoRA parameters found for target_modules={resolved_targets}."
                )

            optimizer = torch.optim.AdamW(trainable_params, lr=lr)
            was_training = bool(model.training)
            model.train()

            losses: list[float] = []
            try:
                with self.activate_adapter(adapter_id):
                    for _step in range(max(1, steps)):
                        optimizer.zero_grad(set_to_none=True)
                        step_loss_sum = 0.0
                        inv_n = 1.0 / float(len(sequences))
                        for seq_ids, seq_labels in sequences:
                            input_t = torch.tensor([seq_ids], dtype=torch.long, device=device)
                            label_t = torch.tensor([seq_labels], dtype=torch.long, device=device)
                            out = model(input_ids=input_t, labels=label_t, use_cache=False)
                            item_loss = out.loss * inv_n
                            step_loss_sum += float(item_loss.detach().item())
                            item_loss.backward()
                            del out, item_loss, input_t, label_t
                        losses.append(step_loss_sum)
                        optimizer.step()
            finally:
                for p in model.parameters():
                    p.requires_grad_(False)
                if not was_training:
                    model.eval()
                else:
                    model.eval()

        return {
            "adapter_id": adapter_id,
            "steps": len(losses),
            "initial_loss": round(losses[0], 6),
            "final_loss": round(losses[-1], 6),
            "num_items": len(sequences),
        }

    @staticmethod
    def save_peft_adapter(
        model: nn.Module,
        adapter_id: str,
        output_dir: str | Path,
    ) -> Path:
        """Export `adapter_id` weights in standard PEFT directory format."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        key = _safe_param_key(adapter_id)

        state_dict: dict[str, torch.Tensor] = {}
        target_leaves: set[str] = set()
        rank_val = 8
        alpha_val = 16.0
        fan_in_fan_out = False

        for name, mod in model.named_modules():
            if isinstance(mod, MultiTenantLoRALinear) and key in mod.lora_A:
                leaf = name.rsplit(".", 1)[-1]
                target_leaves.add(leaf)
                rank_val = mod.ranks.get(adapter_id, rank_val)
                alpha_val = mod.alphas.get(adapter_id, alpha_val)
                if mod.is_conv1d:
                    fan_in_fan_out = True
                prefix = f"base_model.model.{name}"
                state_dict[f"{prefix}.lora_A.weight"] = mod.lora_A[key].detach().cpu().contiguous()
                state_dict[f"{prefix}.lora_B.weight"] = mod.lora_B[key].detach().cpu().contiguous()

        if not state_dict:
            raise KeyError(f"Adapter {adapter_id!r} not found on model.")

        config_data = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": rank_val,
            "lora_alpha": alpha_val,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": fan_in_fan_out,
            "target_modules": sorted(target_leaves),
        }
        (out_dir / "adapter_config.json").write_text(
            json.dumps(config_data, indent=2), encoding="utf-8"
        )

        try:
            from safetensors.torch import save_file

            save_file(state_dict, str(out_dir / "adapter_model.safetensors"))
        except Exception:  # pragma: no cover
            torch.save(state_dict, out_dir / "adapter_model.bin")

        return out_dir

    @staticmethod
    def load_peft_adapter(
        model: nn.Module,
        adapter_id: str,
        adapter_dir: str | Path,
    ) -> list[str]:
        """Load a PEFT adapter directory into `model` under `adapter_id`."""
        in_dir = Path(adapter_dir)
        cfg_path = in_dir / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        rank_val = int(cfg.get("r", 8))
        alpha_val = float(cfg.get("lora_alpha", 16.0))
        target_modules = tuple(cfg.get("target_modules") or DEFAULT_LORA_TARGET_MODULES)

        paths = IntrinsicLoRAManager.add_adapter(
            model,
            adapter_id,
            rank=rank_val,
            alpha=alpha_val,
            target_modules=target_modules,
        )

        safetensors_path = in_dir / "adapter_model.safetensors"
        bin_path = in_dir / "adapter_model.bin"
        if safetensors_path.is_file():
            from safetensors.torch import load_file

            weights = load_file(str(safetensors_path))
        elif bin_path.is_file():
            weights = torch.load(bin_path, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"No adapter weights found in {in_dir}")

        key = _safe_param_key(adapter_id)
        mod_map = {
            name: mod
            for name, mod in model.named_modules()
            if isinstance(mod, MultiTenantLoRALinear)
        }
        for full_k, tensor in weights.items():
            clean = full_k.removeprefix("base_model.model.")
            if clean.endswith(".lora_A.weight"):
                mod_name = clean.removesuffix(".lora_A.weight")
                if mod_name in mod_map:
                    mod = mod_map[mod_name]
                    with torch.no_grad():
                        mod.lora_A[key].copy_(
                            tensor.to(mod.lora_A[key].device, mod.lora_A[key].dtype)
                        )
            elif clean.endswith(".lora_B.weight"):
                mod_name = clean.removesuffix(".lora_B.weight")
                if mod_name in mod_map:
                    mod = mod_map[mod_name]
                    with torch.no_grad():
                        mod.lora_B[key].copy_(
                            tensor.to(mod.lora_B[key].device, mod.lora_B[key].dtype)
                        )

        return paths
