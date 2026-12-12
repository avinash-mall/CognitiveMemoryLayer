"""Phases I-1, I-3 & I-6: Model Access Layer & Residual-Stream Activation Steering.

Solves ActiveCML Risk #1 (Request concurrency and hook-state isolation):
PyTorch forward hooks are global to a model instance, so storing per-request
steering state on `self` or the module would contaminate concurrent requests.
Here, hooks are registered at most once per `(model, layer_idx)` and read
active per-request steering state from a `contextvars.ContextVar`, guaranteeing
strict per-coroutine isolation and zero hook-stacking (`N x`) amplification.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, overload
from weakref import WeakKeyDictionary

import numpy as np

_DEFAULT_ANCHOR_TEXTS: tuple[str, ...] = (
    "The user lives in Seattle and works as a structural engineer.",
    "Always respond concisely in bullet points without markdown tables.",
    "The user is strictly vegetarian and allergic to peanuts.",
    "Meeting scheduled for 2026-05-14 at 09:30 UTC in Zurich.",
    "Prefer Python 3.12 with asyncio and strict type annotations.",
    "The user moved from Boston to Denver in October 2024.",
    "Never use external network calls inside unit test suites.",
    "Favorite composer is Claude Debussy, especially Clair de Lune.",
    "Budget ceiling for cloud infrastructure is 450 USD per month.",
    "The primary database uses PostgreSQL 16 with pgvector HNSW.",
    "Do not recommend caffeinated beverages after 14:00 local time.",
    "The user speaks fluent Japanese and intermediate German.",
    "Project codename is Helios and target launch is Q3 2026.",
    "Use metric units such as kilometers and Celsius in all answers.",
    "The user adopted a rescue greyhound named Pepper last spring.",
    "Avoid verbose apologies and go straight to technical root causes.",
    "Primary IDE is Neovim with ruff and mypy enabled on save.",
    "The user commutes by bicycle along the Burke-Gilman Trail.",
    "Reject solutions requiring root privileges on production hosts.",
    "Flight departs from San Francisco International Airport Terminal 3.",
    "The user prefers dark mode interfaces with high-contrast text.",
    "Quarterly audit requires SHA-256 checksums for all artifacts.",
    "Sister lives in Melbourne and works in pediatric cardiology.",
    "Never store plaintext API keys inside repository configuration files.",
    "The user runs half-marathons on coastal trails every November.",
    "Deployments must pass integration tests before tagging a release.",
    "Favorite tea is roasted hojicha brewed at 85 degrees Celsius.",
    "The legacy monolith was retired in favor of event-driven workers.",
    "Always cite exact file paths and line numbers when reporting bugs.",
    "The user collects vintage mechanical keyboards with tactile switches.",
    "Contract renewal deadline falls on the fifteenth of December.",
    "Prefer deterministic seeds for reproducible benchmark evaluations.",
)


def _resolve_base_model(model: Any) -> Any:
    """Return the inner transformer backbone (avoiding lm_head logits allocation)."""
    base_prefix = str(getattr(model, "base_model_prefix", "") or "")
    if base_prefix:
        inner = getattr(model, base_prefix, None)
        if inner is not None:
            return inner
    for attr in ("model", "transformer", "gpt_neox"):
        inner = getattr(model, attr, None)
        if inner is not None:
            return inner
    return model


def _tokenize_single(tokenizer: Any, text: str) -> list[int]:
    """Extract token IDs from a HuggingFace tokenizer, TokenizerAdapter, or mock."""
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=True)
        except TypeError:
            ids = tokenizer.encode(text)
        return [int(x) for x in ids]
    out = tokenizer(text, return_tensors=None)
    raw = out["input_ids"]
    if raw and isinstance(raw[0], list):
        return [int(x) for x in raw[0]]
    return [int(x) for x in raw]


def _model_device(model: Any) -> Any:
    import torch

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _resolve_pad_token_id(model: Any, tokenizer: Any) -> int | None:
    for obj in (tokenizer, getattr(model, "config", None)):
        if obj is None:
            continue
        for attr in ("pad_token_id", "eos_token_id"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val >= 0:
                return val
    return None


def _resolve_calibration_embeddings(
    texts: list[str],
    embed_fn: Callable[[list[str]], list[list[float]]] | None,
    precomputed_embeddings: list[list[float]] | np.ndarray | None,
) -> np.ndarray | list[list[float]]:
    if precomputed_embeddings is None:
        if embed_fn is None:
            raise ValueError("Either embed_fn or precomputed_embeddings must be provided.")
        return embed_fn(texts)

    if isinstance(precomputed_embeddings, np.ndarray):
        if precomputed_embeddings.ndim == 2 and precomputed_embeddings.shape[0] == len(texts):
            return precomputed_embeddings
        pre_list: list[Any] = [row.tolist() for row in precomputed_embeddings]
    else:
        pre_list = list(precomputed_embeddings)

    result: list[Any] = [pre_list[i] if i < len(pre_list) else None for i in range(len(texts))]
    missing_indices = [i for i, item in enumerate(result) if item is None or len(item) == 0]
    if not missing_indices:
        return result
    if embed_fn is None:
        raise ValueError("embed_fn is required when precomputed_embeddings has missing entries.")
    computed = embed_fn([texts[i] for i in missing_indices])
    for idx, vec in zip(missing_indices, computed, strict=True):
        result[idx] = vec
    return result


def _collect_calibration_hidden_states(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    layer_indices: list[int] | None = None,
    collect_last: bool = True,
    collect_pooled: bool = False,
    batch_size: int = 8,
    max_seq_tokens: int = 96,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Run length-sorted batched single-pass inference for last-token and/or pooled hidden states."""
    import torch

    base = _resolve_base_model(model)
    device = _model_device(model)
    decoder_layers = ActivationSteeringEngine._resolve_model_layers(model)
    n_layers = len(decoder_layers) or int(
        getattr(getattr(model, "config", None), "num_hidden_layers", 0)
        or getattr(getattr(model, "config", None), "n_layer", 0)
        or 0
    )
    target_layers = list(layer_indices) if layer_indices is not None else list(range(n_layers))

    special_ids: set[int] = set()
    if collect_pooled:
        if hasattr(tokenizer, "all_special_ids"):
            special_ids.update(int(x) for x in tokenizer.all_special_ids if x is not None)
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int):
                special_ids.add(val)

    max_tok = max(1, int(max_seq_tokens))
    tokenized: list[list[int]] = [(_tokenize_single(tokenizer, t) or [1])[:max_tok] for t in texts]
    n_samples = len(tokenized)
    sorted_order = sorted(range(n_samples), key=lambda i: len(tokenized[i]))
    pad_id = _resolve_pad_token_id(model, tokenizer)
    eff_batch = max(1, int(batch_size)) if (pad_id is not None and n_samples > 1) else 1

    last_collect: dict[int, list[np.ndarray | None]] = {
        idx: [None] * n_samples for idx in target_layers
    }
    pooled_collect: dict[int, list[np.ndarray | None]] = {
        idx: [None] * n_samples for idx in target_layers
    }
    has_decode = hasattr(tokenizer, "decode")
    token_flags_cache: dict[int, tuple[bool, bool]] = {}

    def _token_flags(tid: int) -> tuple[bool, bool]:
        cached = token_flags_cache.get(tid)
        if cached is not None:
            return cached
        piece = ""
        if has_decode:
            with contextlib.suppress(Exception):
                piece = str(tokenizer.decode([tid]))
        if piece:
            flags = (any(c.isalnum() for c in piece), any(p in piece for p in ".?!;\n"))
        else:
            flags = (not has_decode, False)
        token_flags_cache[tid] = flags
        return flags

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, n_samples, eff_batch):
                batch_indices = sorted_order[start : start + eff_batch]
                batch_ids = [tokenized[orig_i] for orig_i in batch_indices]
                bsz = len(batch_ids)
                max_len = max(len(seq) for seq in batch_ids)

                if bsz == 1:
                    input_ids = torch.tensor([batch_ids[0]], dtype=torch.long, device=device)
                    fwd_kwargs: dict[str, Any] = {
                        "input_ids": input_ids,
                        "output_hidden_states": True,
                        "use_cache": False,
                    }
                else:
                    assert pad_id is not None
                    padded = [seq + [pad_id] * (max_len - len(seq)) for seq in batch_ids]
                    masks = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in batch_ids]
                    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
                    attn_mask = torch.tensor(masks, dtype=torch.long, device=device)
                    fwd_kwargs = {
                        "input_ids": input_ids,
                        "attention_mask": attn_mask,
                        "output_hidden_states": True,
                        "use_cache": False,
                    }

                outputs = base(**fwd_kwargs)
                hs = getattr(outputs, "hidden_states", None)
                if hs is None:
                    full_out = model(**fwd_kwargs)
                    hs = getattr(full_out, "hidden_states", None)
                if not hs:
                    raise RuntimeError("Model did not return hidden_states for calibration.")

                layer_arrays: dict[int, np.ndarray] = {}
                for idx in target_layers:
                    hs_idx = idx + 1
                    if 0 <= hs_idx < len(hs):
                        layer_arrays[idx] = hs[hs_idx].detach().float().cpu().numpy()

                for b_idx, (orig_i, seq) in enumerate(zip(batch_indices, batch_ids, strict=True)):
                    seq_len = len(seq)
                    if collect_last:
                        last_pos = seq_len - 1
                        for idx, arr in layer_arrays.items():
                            last_collect[idx][orig_i] = arr[b_idx, last_pos].copy()

                    if collect_pooled:
                        pooler = HiddenStatePooler()
                        for pos, tid in enumerate(seq):
                            if tid in special_ids:
                                continue
                            is_content, is_boundary = _token_flags(tid)
                            step_hs = {idx: arr[b_idx, pos] for idx, arr in layer_arrays.items()}
                            if step_hs:
                                pooler.update(
                                    step_hs,
                                    is_content_token=is_content,
                                    is_clause_boundary=is_boundary,
                                )
                        pooled_map = pooler.pooled()
                        if not pooled_map:
                            last_pos = seq_len - 1
                            pooled_map = {
                                idx: arr[b_idx, last_pos].copy()
                                for idx, arr in layer_arrays.items()
                            }
                        for idx, vec in pooled_map.items():
                            pooled_collect[idx][orig_i] = vec
    finally:
        if was_training:
            model.train()

    last_out = (
        {
            idx: np.stack([v for v in vecs if v is not None], axis=0)
            for idx, vecs in last_collect.items()
            if any(v is not None for v in vecs)
        }
        if collect_last
        else {}
    )
    pooled_out = (
        {
            idx: np.stack([v for v in vecs if v is not None], axis=0)
            for idx, vecs in pooled_collect.items()
            if any(v is not None for v in vecs)
        }
        if collect_pooled
        else {}
    )
    return last_out, pooled_out


class CrossSpaceProjector:
    """Ridge + truncated-SVD projector mapping memory embeddings into model hidden space."""

    def __init__(
        self,
        model_id: str,
        embed_dim: int,
        hidden_dim: int,
        mu_e: np.ndarray,
        layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> None:
        self.model_id = model_id
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.mu_e = np.asarray(mu_e, dtype=np.float32)
        self.layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {
            int(k): (
                np.asarray(v[0], dtype=np.float32),
                np.asarray(v[1], dtype=np.float32),
                np.asarray(v[2], dtype=np.float32),
                float(v[3]),
            )
            for k, v in layers.items()
        }

    @classmethod
    def fit_pairs(
        cls,
        model_id: str,
        embeddings: np.ndarray | list[list[float]],
        hidden_by_layer: Mapping[int, np.ndarray | list[list[float]]],
        *,
        rank: int = 64,
        reg: float = 1.0,
    ) -> CrossSpaceProjector:
        """Fit per-layer low-rank ridge projectors from aligned (embedding, hidden) pairs."""
        e_mat = np.asarray(embeddings, dtype=np.float32)
        if e_mat.ndim != 2 or e_mat.shape[0] == 0:
            raise ValueError("embeddings must be a non-empty 2D array [N, embed_dim].")

        n_samples, d_e = e_mat.shape
        mu_e = e_mat.mean(axis=0)
        e_c = e_mat - mu_e

        fitted_layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        d_h_out = 0

        for layer_idx, h_raw in hidden_by_layer.items():
            h_mat = np.asarray(h_raw, dtype=np.float32)
            if h_mat.ndim != 2 or h_mat.shape[0] != n_samples:
                raise ValueError(
                    f"hidden_by_layer[{layer_idx}] shape {h_mat.shape} incompatible with N={n_samples}."
                )
            d_h = h_mat.shape[1]
            d_h_out = d_h
            mu_h = h_mat.mean(axis=0)
            h_c = h_mat - mu_h
            rms = float(np.sqrt(np.mean(np.sum(h_mat**2, axis=-1))))
            target_rms = rms if rms > 1e-8 else 1.0

            if n_samples <= d_e:
                gram = e_c @ e_c.T + float(reg) * np.eye(n_samples, dtype=np.float32)
                alpha = np.linalg.solve(gram, h_c)
                weight = e_c.T @ alpha
            else:
                cov = e_c.T @ e_c + float(reg) * np.eye(d_e, dtype=np.float32)
                weight = np.linalg.solve(cov, e_c.T @ h_c)

            u, s, vt = np.linalg.svd(weight, full_matrices=False)
            max_r = max(1, min(rank, max(1, n_samples - 1), d_e, d_h, len(s)))
            sqrt_s = np.sqrt(np.maximum(s[:max_r], 0.0))
            proj_a = (u[:, :max_r] * sqrt_s[None, :]).astype(np.float32)
            proj_b = (sqrt_s[:, None] * vt[:max_r, :]).astype(np.float32)
            fitted_layers[int(layer_idx)] = (mu_h.astype(np.float32), proj_a, proj_b, target_rms)

        return cls(
            model_id=model_id,
            embed_dim=d_e,
            hidden_dim=d_h_out,
            mu_e=mu_e.astype(np.float32),
            layers=fitted_layers,
        )

    @classmethod
    def fit_from_model(
        cls,
        model: Any,
        tokenizer: Any,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        *,
        model_id: str,
        anchor_texts: list[str] | None = None,
        precomputed_embeddings: list[list[float]] | np.ndarray | None = None,
        layer_indices: list[int] | None = None,
        rank: int = 32,
        reg: float = 1.0,
        batch_size: int = 8,
    ) -> CrossSpaceProjector:
        """Calibrate a CrossSpaceProjector directly from a live HuggingFace model."""
        texts = list(anchor_texts) if anchor_texts else list(_DEFAULT_ANCHOR_TEXTS)
        if not texts:
            raise ValueError("anchor_texts must not be empty.")

        hidden_by_layer, _ = _collect_calibration_hidden_states(
            model,
            tokenizer,
            texts,
            layer_indices=layer_indices,
            collect_last=True,
            collect_pooled=False,
            batch_size=batch_size,
        )
        embeddings = _resolve_calibration_embeddings(texts, embed_fn, precomputed_embeddings)
        return cls.fit_pairs(
            model_id=model_id,
            embeddings=embeddings,
            hidden_by_layer=hidden_by_layer,
            rank=rank,
            reg=reg,
        )

    def project(
        self,
        centroid_embed: list[float] | np.ndarray,
        layer_idx: int,
    ) -> tuple[np.ndarray, float]:
        """Project a memory embedding centroid into unit-normalized hidden-space direction."""
        if not self.layers:
            raise KeyError(f"CrossSpaceProjector for {self.model_id} has no fitted layers.")

        resolved_idx = int(layer_idx)
        if resolved_idx not in self.layers:
            resolved_idx = min(self.layers.keys(), key=lambda k: abs(k - resolved_idx))

        _mu_h, proj_a, proj_b, target_rms = self.layers[resolved_idx]
        e = np.asarray(centroid_embed, dtype=np.float32)
        if e.shape[0] != self.embed_dim:
            raise ValueError(f"Expected embedding dim {self.embed_dim}, got {e.shape[0]}.")
        e_c = e - self.mu_e
        v = (e_c @ proj_a) @ proj_b
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            v = v / norm
        return v.astype(np.float32), target_rms

    def save(self, path: str | Path) -> Path:
        """Persist projector weights cleanly using compressed NumPy archive (.npz)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        layer_keys = np.array(sorted(self.layers.keys()), dtype=np.int64)
        payload: dict[str, Any] = {
            "model_id": np.array(self.model_id),
            "embed_dim": np.array(self.embed_dim, dtype=np.int64),
            "hidden_dim": np.array(self.hidden_dim, dtype=np.int64),
            "mu_e": self.mu_e,
            "layer_keys": layer_keys,
        }
        for k in layer_keys:
            mu_h, proj_a, proj_b, rms = self.layers[int(k)]
            payload[f"layer_{int(k)}_mu_h"] = mu_h
            payload[f"layer_{int(k)}_proj_a"] = proj_a
            payload[f"layer_{int(k)}_proj_b"] = proj_b
            payload[f"layer_{int(k)}_rms"] = np.array(rms, dtype=np.float32)
        np.savez_compressed(out_path, **payload)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> CrossSpaceProjector:
        """Load a persisted CrossSpaceProjector from an .npz archive."""
        with np.load(Path(path), allow_pickle=False) as data:
            model_id = str(data["model_id"].item())
            embed_dim = int(data["embed_dim"].item())
            hidden_dim = int(data["hidden_dim"].item())
            mu_e = np.asarray(data["mu_e"], dtype=np.float32)
            layer_keys = [int(k) for k in data["layer_keys"].tolist()]
            layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
            for k in layer_keys:
                layers[k] = (
                    np.asarray(data[f"layer_{k}_mu_h"], dtype=np.float32),
                    np.asarray(data[f"layer_{k}_proj_a"], dtype=np.float32),
                    np.asarray(data[f"layer_{k}_proj_b"], dtype=np.float32),
                    float(data[f"layer_{k}_rms"].item()),
                )
        return cls(
            model_id=model_id,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            mu_e=mu_e,
            layers=layers,
        )


class HiddenStatePooler:
    """Stateful per-stream pooler combining recency-weighted clause window and slow EMA."""

    def __init__(
        self,
        window_size: int = 12,
        recency_decay: float = 0.85,
        ema_alpha: float = 0.08,
        clause_weight: float = 0.75,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.recency_decay = float(recency_decay)
        self.ema_alpha = float(ema_alpha)
        self.clause_weight = float(clause_weight)
        self._windows: dict[int, deque[np.ndarray]] = {}
        self._ema: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        """Clear accumulated window and EMA state."""
        self._windows.clear()
        self._ema.clear()

    def update(
        self,
        hidden_by_layer: Mapping[int, np.ndarray],
        *,
        is_content_token: bool = True,
        is_clause_boundary: bool = False,
    ) -> None:
        """Ingest one token's hidden states per layer with punctuation masking and clause reset."""
        for raw_idx, raw_vec in hidden_by_layer.items():
            l_idx = int(raw_idx)
            vec = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
            if vec.size == 0:
                continue

            win = self._windows.get(l_idx)
            if win is None or len(win) == 0:
                vec_copy = vec.copy()
                self._ema[l_idx] = vec_copy
                self._windows[l_idx] = deque([vec_copy], maxlen=self.window_size)
                continue

            if not is_content_token:
                if is_clause_boundary:
                    while len(win) > 2:
                        win.popleft()
                continue

            self._ema[l_idx] = (
                (1.0 - self.ema_alpha) * self._ema[l_idx] + self.ema_alpha * vec
            ).astype(np.float32)
            win.append(vec.copy())
            if is_clause_boundary:
                while len(win) > 2:
                    win.popleft()

    def pooled(self) -> dict[int, np.ndarray]:
        """Return pooled float32 vector per layer (`clause_weight * weighted_clause + (1 - clause_weight) * ema`)."""
        out: dict[int, np.ndarray] = {}
        ema_w = 1.0 - self.clause_weight
        for l_idx, win in self._windows.items():
            if not win:
                continue
            n = len(win)
            weights = np.array(
                [self.recency_decay ** (n - 1 - i) for i in range(n)],
                dtype=np.float32,
            )
            w_sum = float(weights.sum())
            weights = weights / w_sum if w_sum > 0.0 else np.full((n,), 1.0 / n, dtype=np.float32)
            clause_mean = weights @ np.stack(list(win), axis=0)
            combined = self.clause_weight * clause_mean + ema_w * self._ema[l_idx]
            out[l_idx] = np.asarray(combined, dtype=np.float32)
        return out


class HiddenToEmbeddingProjector:
    """Reverse low-rank ridge projector mapping pooled decoder hidden states into unit embedding space."""

    def __init__(
        self,
        model_id: str,
        hidden_dim: int,
        embed_dim: int,
        mu_e: np.ndarray,
        layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        self.model_id = model_id
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.mu_e = np.asarray(mu_e, dtype=np.float32)
        self.layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
            int(k): (
                np.asarray(v[0], dtype=np.float32),
                np.asarray(v[1], dtype=np.float32),
                np.asarray(v[2], dtype=np.float32),
                np.asarray(v[3], dtype=np.float32),
            )
            for k, v in layers.items()
        }

    @classmethod
    def fit_pairs(
        cls,
        model_id: str,
        hidden_by_layer: Mapping[int, np.ndarray | list[list[float]]],
        embeddings: np.ndarray | list[list[float]],
        *,
        rank: int = 128,
        reg: float = 1.0,
        remove_top_pcs: int = 2,
    ) -> HiddenToEmbeddingProjector:
        """Fit per-layer reverse projectors with All-but-the-Top PC removal and low-rank SVD."""
        e_mat = np.asarray(embeddings, dtype=np.float32)
        if e_mat.ndim != 2 or e_mat.shape[0] == 0:
            raise ValueError("embeddings must be a non-empty 2D array [N, embed_dim].")
        if not hidden_by_layer:
            raise ValueError("hidden_by_layer must not be empty.")

        n_samples, d_e = e_mat.shape
        mu_e = e_mat.mean(axis=0)
        e_c = e_mat - mu_e

        fitted_layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        d_h_out = 0

        for layer_idx, h_raw in hidden_by_layer.items():
            h_mat = np.asarray(h_raw, dtype=np.float32)
            if h_mat.ndim != 2 or h_mat.shape[0] != n_samples:
                raise ValueError(
                    f"hidden_by_layer[{layer_idx}] shape {h_mat.shape} incompatible with N={n_samples}."
                )
            d_h = h_mat.shape[1]
            d_h_out = d_h
            mu_h = h_mat.mean(axis=0)
            h_c = h_mat - mu_h

            k = min(int(remove_top_pcs), d_h - 1, n_samples - 2)
            h_clean: np.ndarray
            if remove_top_pcs > 0 and n_samples >= remove_top_pcs + 3 and k > 0:
                _, _, vt_pc = np.linalg.svd(h_c, full_matrices=False)
                top_pcs = vt_pc[:k, :].astype(np.float32)
                h_clean = h_c - (h_c @ top_pcs.T) @ top_pcs
            else:
                top_pcs = np.zeros((0, d_h), dtype=np.float32)
                h_clean = h_c

            if n_samples <= d_h:
                gram = h_clean @ h_clean.T + float(reg) * np.eye(n_samples, dtype=np.float32)
                alpha = np.linalg.solve(gram, e_c)
                weight = h_clean.T @ alpha
            else:
                cov = h_clean.T @ h_clean + float(reg) * np.eye(d_h, dtype=np.float32)
                weight = np.linalg.solve(cov, h_clean.T @ e_c)

            u, s, vt = np.linalg.svd(weight, full_matrices=False)
            max_r = max(1, min(rank, max(1, n_samples - 1), d_h, d_e, len(s)))
            sqrt_s = np.sqrt(np.maximum(s[:max_r], 0.0))
            proj_a = (u[:, :max_r] * sqrt_s[None, :]).astype(np.float32)
            proj_b = (sqrt_s[:, None] * vt[:max_r, :]).astype(np.float32)
            fitted_layers[int(layer_idx)] = (
                mu_h.astype(np.float32),
                top_pcs,
                proj_a,
                proj_b,
            )

        return cls(
            model_id=model_id,
            hidden_dim=d_h_out,
            embed_dim=d_e,
            mu_e=mu_e.astype(np.float32),
            layers=fitted_layers,
        )

    @classmethod
    def fit_from_model(
        cls,
        model: Any,
        tokenizer: Any,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        *,
        model_id: str,
        sample_texts: list[str] | None = None,
        precomputed_embeddings: list[list[float]] | np.ndarray | None = None,
        layer_indices: list[int] | None = None,
        rank: int = 128,
        reg: float = 1.0,
        remove_top_pcs: int = 2,
        batch_size: int = 8,
    ) -> HiddenToEmbeddingProjector:
        """Calibrate a HiddenToEmbeddingProjector from pooled passage hidden states."""
        texts = list(sample_texts) if sample_texts else list(_DEFAULT_ANCHOR_TEXTS)
        if not texts:
            raise ValueError("sample_texts must not be empty.")

        _, hidden_by_layer = _collect_calibration_hidden_states(
            model,
            tokenizer,
            texts,
            layer_indices=layer_indices,
            collect_last=False,
            collect_pooled=True,
            batch_size=batch_size,
        )
        embeddings = _resolve_calibration_embeddings(texts, embed_fn, precomputed_embeddings)
        return cls.fit_pairs(
            model_id=model_id,
            hidden_by_layer=hidden_by_layer,
            embeddings=embeddings,
            rank=rank,
            reg=reg,
            remove_top_pcs=remove_top_pcs,
        )

    def _project_layer(self, vec: np.ndarray | list[float], layer_idx: int) -> np.ndarray:
        resolved_idx = int(layer_idx)
        if resolved_idx not in self.layers:
            resolved_idx = min(self.layers.keys(), key=lambda k: abs(k - resolved_idx))

        mu_h, top_pcs, proj_a, proj_b = self.layers[resolved_idx]
        h = np.asarray(vec, dtype=np.float32).reshape(-1)
        if h.shape[0] != self.hidden_dim:
            raise ValueError(f"Expected hidden dim {self.hidden_dim}, got {h.shape[0]}.")
        h_c = h - mu_h
        h_clean = h_c - (h_c @ top_pcs.T) @ top_pcs if top_pcs.shape[0] > 0 else h_c
        return ((h_clean @ proj_a) @ proj_b + self.mu_e).astype(np.float32)

    def project(
        self,
        hidden_input: Mapping[int, np.ndarray | list[float]] | np.ndarray | list[float],
        layer_idx: int | None = None,
    ) -> np.ndarray:
        """Project pooled hidden state(s) into a unit-normalized float32 memory embedding."""
        if not self.layers:
            raise KeyError(f"HiddenToEmbeddingProjector for {self.model_id} has no fitted layers.")

        if isinstance(hidden_input, Mapping):
            if not hidden_input:
                raise ValueError("hidden_input mapping must not be empty.")
            preds = [self._project_layer(vec, int(k)) for k, vec in hidden_input.items()]
            out = np.mean(np.stack(preds, axis=0), axis=0).astype(np.float32)
        else:
            default_layer = sorted(self.layers.keys())[len(self.layers) // 2]
            target_layer = default_layer if layer_idx is None else int(layer_idx)
            out = self._project_layer(hidden_input, target_layer)

        norm = float(np.linalg.norm(out))
        if norm > 1e-8:
            out = out / norm
        return out.astype(np.float32)

    def save(self, path: str | Path) -> Path:
        """Persist reverse projector weights using compressed NumPy archive (.npz)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        layer_keys = np.array(sorted(self.layers.keys()), dtype=np.int64)
        payload: dict[str, Any] = {
            "model_id": np.array(self.model_id),
            "hidden_dim": np.array(self.hidden_dim, dtype=np.int64),
            "embed_dim": np.array(self.embed_dim, dtype=np.int64),
            "mu_e": self.mu_e,
            "layer_keys": layer_keys,
        }
        for k in layer_keys:
            mu_h, top_pcs, proj_a, proj_b = self.layers[int(k)]
            payload[f"layer_{int(k)}_mu_h"] = mu_h
            payload[f"layer_{int(k)}_top_pcs"] = top_pcs
            payload[f"layer_{int(k)}_proj_a"] = proj_a
            payload[f"layer_{int(k)}_proj_b"] = proj_b
        np.savez_compressed(out_path, **payload)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> HiddenToEmbeddingProjector:
        """Load a persisted HiddenToEmbeddingProjector from an .npz archive."""
        with np.load(Path(path), allow_pickle=False) as data:
            model_id = str(data["model_id"].item())
            hidden_dim = int(data["hidden_dim"].item())
            embed_dim = int(data["embed_dim"].item())
            mu_e = np.asarray(data["mu_e"], dtype=np.float32)
            layer_keys = [int(k) for k in data["layer_keys"].tolist()]
            layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for k in layer_keys:
                layers[k] = (
                    np.asarray(data[f"layer_{k}_mu_h"], dtype=np.float32),
                    np.asarray(data[f"layer_{k}_top_pcs"], dtype=np.float32),
                    np.asarray(data[f"layer_{k}_proj_a"], dtype=np.float32),
                    np.asarray(data[f"layer_{k}_proj_b"], dtype=np.float32),
                )
        return cls(
            model_id=model_id,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            mu_e=mu_e,
            layers=layers,
        )


class ContrastiveSteeringExtractor:
    """Extracts live Contrastive Activation Addition (CAA) vectors from positive/negative prompts."""

    @staticmethod
    def extract(
        model: Any,
        tokenizer: Any,
        query: str,
        memory_summary: str,
        layer_indices: list[int],
    ) -> dict[int, tuple[list[float], float]]:
        """Run base model on memory-conditioned vs bare query and return unit diff vectors + RMS."""
        if not memory_summary.strip() or not layer_indices:
            return {}

        import torch

        base = _resolve_base_model(model)
        device = _model_device(model)
        pos_text = f"Context: {memory_summary}\nQuery: {query}"
        neg_text = f"Query: {query}"

        pos_ids = _tokenize_single(tokenizer, pos_text) or [1]
        neg_ids = _tokenize_single(tokenizer, neg_text) or [1]
        pos_t = torch.tensor([pos_ids], dtype=torch.long, device=device)
        neg_t = torch.tensor([neg_ids], dtype=torch.long, device=device)

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad():
                pos_out = base(input_ids=pos_t, output_hidden_states=True, use_cache=False)
                neg_out = base(input_ids=neg_t, output_hidden_states=True, use_cache=False)
                pos_hs = getattr(pos_out, "hidden_states", None)
                neg_hs = getattr(neg_out, "hidden_states", None)
                if not pos_hs or not neg_hs:
                    pos_full = model(input_ids=pos_t, output_hidden_states=True, use_cache=False)
                    neg_full = model(input_ids=neg_t, output_hidden_states=True, use_cache=False)
                    pos_hs = getattr(pos_full, "hidden_states", None)
                    neg_hs = getattr(neg_full, "hidden_states", None)
        finally:
            if was_training:
                model.train()

        if not pos_hs or not neg_hs:
            return {}

        result: dict[int, tuple[list[float], float]] = {}
        for l_idx in layer_indices:
            hs_idx = l_idx + 1
            if 0 <= hs_idx < min(len(pos_hs), len(neg_hs)):
                h_pos = pos_hs[hs_idx][0, -1].detach().float()
                h_neg = neg_hs[hs_idx][0, -1].detach().float()
                diff = h_pos - h_neg
                norm = float(diff.norm().item())
                if norm > 1e-8:
                    unit_vec = (diff / norm).cpu().tolist()
                else:
                    unit_vec = [0.0] * int(diff.shape[0])
                layer_rms = float(h_pos.norm().item()) or 1.0
                result[int(l_idx)] = (unit_vec, layer_rms)
        return result


@dataclass
class ActiveSteeringState:
    """Coroutine-local activation steering state read by persistent PyTorch forward hooks."""

    scale: float
    target_layers: frozenset[int]
    vectors_by_layer: dict[int, list[float]] = field(default_factory=dict)
    steering_vector: list[float] = field(default_factory=list)
    max_layer: int = 0
    decay_gamma: float = 0.85
    last_token_only_prefill: bool = False
    step_idx: int = 0
    _tensor_cache: dict[tuple[int, str, str], Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.vectors_by_layer and self.steering_vector:
            self.vectors_by_layer = {idx: self.steering_vector for idx in self.target_layers}
        if self.target_layers and self.max_layer == 0:
            self.max_layer = max(self.target_layers)

    def hot_swap(
        self,
        vectors_by_layer: dict[int, list[float]],
        *,
        scale: float | None = None,
    ) -> None:
        """Replace active per-layer steering vectors mid-stream and reset decay step."""
        updated = {int(k): list(v) for k, v in vectors_by_layer.items() if v}
        self.vectors_by_layer = updated
        self.steering_vector = []
        if updated:
            self.target_layers = frozenset(self.target_layers | frozenset(updated.keys()))
            self.max_layer = max(self.target_layers)
        if scale is not None:
            self.scale = float(scale)
        self.step_idx = 0
        self._tensor_cache.clear()


_ACTIVE_STEERING_VAR: contextvars.ContextVar[ActiveSteeringState | None] = contextvars.ContextVar(
    "cml_active_steering_state", default=None
)
_ACTIVE_HIDDEN_CAPTURE_VAR: contextvars.ContextVar[dict[int, np.ndarray] | None] = (
    contextvars.ContextVar("cml_active_hidden_capture", default=None)
)

_HOOK_LOCK = threading.Lock()
_INSTALLED_HOOKS: WeakKeyDictionary[Any, set[int]] = WeakKeyDictionary()


def _get_or_build_steer_tensor(
    active: ActiveSteeringState,
    layer_idx: int,
    d_model: int,
    dtype: Any,
    device: Any,
) -> Any | None:
    import torch

    cache_key = (layer_idx, str(device), str(dtype))
    cached = active._tensor_cache.get(cache_key)
    if cached is not None and cached.shape[-1] == d_model:
        return cached

    raw_vec = active.vectors_by_layer.get(layer_idx) or active.steering_vector
    if not raw_vec:
        return None
    if len(raw_vec) != d_model:
        raw_vec = [raw_vec[i % len(raw_vec)] for i in range(d_model)]

    t = torch.tensor(raw_vec, dtype=dtype, device=device)
    norm = t.norm()
    if float(norm.item()) <= 1e-8:
        return None
    t = t / (norm + 1e-8)
    active._tensor_cache[cache_key] = t
    return t


class ActivationSteeringEngine:
    """Synthesizes steering vectors from retrieved memories and attaches isolated hooks."""

    def __init__(self, default_layers: list[int] | None = None) -> None:
        self.default_layers = default_layers or [12, 16, 20]

    def _compute_packet_centroid(self, packet: Any) -> list[float]:
        weighted_vecs: list[tuple[float, list[float]]] = []
        for mem in getattr(packet, "all_memories", [])[:10]:
            rec = getattr(mem, "record", None)
            emb = getattr(rec, "embedding", None) if rec is not None else None
            if emb and isinstance(emb, list) and len(emb) > 0:
                rel = max(0.1, float(getattr(mem, "relevance_score", 0.5) or 0.5))
                conf = max(0.1, float(getattr(rec, "confidence", 0.5) or 0.5))
                meta = getattr(rec, "metadata", None) or {}
                somatic = meta.get("somatic_marker")
                arousal_boost = (
                    1.0 + 0.3 * float(somatic.get("arousal", 0.0) or 0.0)
                    if isinstance(somatic, dict)
                    else 1.0
                )
                w = rel * conf * arousal_boost
                weighted_vecs.append((w, emb))

        if not weighted_vecs:
            return []

        dim = len(weighted_vecs[0][1])
        accum = [0.0] * dim
        total_w = 0.0
        for w, vec in weighted_vecs:
            if len(vec) != dim:
                continue
            total_w += w
            for i, val in enumerate(vec):
                accum[i] += w * float(val)

        if total_w <= 0:
            return []

        centroid = [v / total_w for v in accum]
        norm = math.sqrt(sum(v * v for v in centroid))
        if norm > 1e-8:
            centroid = [v / norm for v in centroid]
        return centroid

    def synthesize_steering_vectors_by_layer(
        self,
        packet: Any,
        *,
        gate_strength: float = 0.7,
        target_model: str | None = None,
        tiered_store: Any = None,
        caa_vectors: dict[int, tuple[list[float], float]] | None = None,
        layer_indices: list[int] | None = None,
    ) -> tuple[dict[int, list[float]], float, list[int], str]:
        """Synthesize per-layer steering vectors via calibrated projector and/or live CAA."""
        layers = list(layer_indices) if layer_indices is not None else list(self.default_layers)
        if not layers:
            return {}, 0.0, [], "none"

        projector: CrossSpaceProjector | None = None
        if target_model and tiered_store is not None:
            projector = tiered_store.get_projector(target_model)

        centroid = self._compute_packet_centroid(packet) if projector is not None else []
        vectors_by_layer: dict[int, list[float]] = {}
        rms_samples: list[float] = []
        used_proj = False
        used_caa = False

        for l_idx in layers:
            v_proj: np.ndarray | None = None
            proj_rms = 1.0
            if projector is not None and centroid and len(centroid) == projector.embed_dim:
                with contextlib.suppress(Exception):
                    v_proj, proj_rms = projector.project(centroid, l_idx)

            v_caa_arr: np.ndarray | None = None
            caa_rms = 1.0
            if caa_vectors and l_idx in caa_vectors:
                raw_caa, caa_rms = caa_vectors[l_idx]
                if raw_caa:
                    v_caa_arr = np.asarray(raw_caa, dtype=np.float32)

            if v_caa_arr is not None and v_proj is not None and v_caa_arr.shape == v_proj.shape:
                blended = 0.65 * v_caa_arr + 0.35 * v_proj
                b_norm = float(np.linalg.norm(blended))
                if b_norm > 1e-8:
                    blended = blended / b_norm
                vectors_by_layer[l_idx] = blended.tolist()
                rms_samples.append(caa_rms or proj_rms)
                used_proj = True
                used_caa = True
            elif v_caa_arr is not None:
                c_norm = float(np.linalg.norm(v_caa_arr))
                if c_norm > 1e-8:
                    v_caa_arr = v_caa_arr / c_norm
                vectors_by_layer[l_idx] = v_caa_arr.tolist()
                rms_samples.append(caa_rms)
                used_caa = True
            elif v_proj is not None:
                vectors_by_layer[l_idx] = v_proj.tolist()
                rms_samples.append(proj_rms)
                used_proj = True

        if not vectors_by_layer:
            return {}, 0.0, layers, "none"

        if used_caa and used_proj:
            source = "hybrid_caa_projector"
        elif used_caa:
            source = "caa"
        else:
            source = "projector"

        mean_rms = sum(rms_samples) / len(rms_samples) if rms_samples else 1.0
        scale = round(
            min(1.5, max(0.08, 0.45 * gate_strength * min(2.0, max(0.5, mean_rms / 8.0)))),
            4,
        )
        return vectors_by_layer, scale, layers, source

    @overload
    def synthesize_steering_vector(
        self,
        packet: Any,
        *,
        gate_strength: float = 0.7,
        target_dim: int | None = None,
        target_model: None = None,
        tiered_store: Any = None,
        caa_vectors: dict[int, tuple[list[float], float]] | None = None,
        layer_indices: list[int] | None = None,
        return_source: Literal[False] = False,
    ) -> tuple[list[float], float, list[int]]: ...

    @overload
    def synthesize_steering_vector(
        self,
        packet: Any,
        *,
        gate_strength: float = 0.7,
        target_dim: int | None = None,
        target_model: str,
        tiered_store: Any = None,
        caa_vectors: dict[int, tuple[list[float], float]] | None = None,
        layer_indices: list[int] | None = None,
        return_source: bool = False,
    ) -> tuple[list[float], float, list[int], str]: ...

    @overload
    def synthesize_steering_vector(
        self,
        packet: Any,
        *,
        gate_strength: float = 0.7,
        target_dim: int | None = None,
        target_model: str | None = None,
        tiered_store: Any = None,
        caa_vectors: dict[int, tuple[list[float], float]] | None = None,
        layer_indices: list[int] | None = None,
        return_source: Literal[True],
    ) -> tuple[list[float], float, list[int], str]: ...

    def synthesize_steering_vector(
        self,
        packet: Any,
        *,
        gate_strength: float = 0.7,
        target_dim: int | None = None,
        target_model: str | None = None,
        tiered_store: Any = None,
        caa_vectors: dict[int, tuple[list[float], float]] | None = None,
        layer_indices: list[int] | None = None,
        return_source: bool = False,
    ) -> tuple[list[float], float, list[int]] | tuple[list[float], float, list[int], str]:
        """Compute steering vector using calibrated projector/CAA (or legacy centroid fallback)."""
        if target_model is not None:
            by_layer, scale, layers, source = self.synthesize_steering_vectors_by_layer(
                packet,
                gate_strength=gate_strength,
                target_model=target_model,
                tiered_store=tiered_store,
                caa_vectors=caa_vectors,
                layer_indices=layer_indices,
            )
            if not by_layer:
                return [], 0.0, layers, "none"
            first_vec = next(iter(by_layer.values()))
            return first_vec, scale, layers, source

        # Legacy path (target_model is None)
        layers = list(layer_indices) if layer_indices is not None else list(self.default_layers)
        centroid = self._compute_packet_centroid(packet)
        if not centroid:
            if return_source:
                return [], 0.0, layers, "none"
            return [], 0.0, layers

        if target_dim is not None and target_dim > 0 and target_dim != len(centroid):
            projected = [0.0] * target_dim
            src_len = len(centroid)
            for i in range(target_dim):
                sign = 1.0 if ((i // src_len) % 2 == 0) else -1.0
                projected[i] = sign * centroid[i % src_len]
            p_norm = math.sqrt(sum(v * v for v in projected))
            if p_norm > 1e-8:
                projected = [v / p_norm for v in projected]
            centroid = projected

        scale = round(min(1.5, 0.45 * gate_strength), 4)
        if return_source:
            return centroid, scale, layers, "legacy_centroid"
        return centroid, scale, layers

    @staticmethod
    def _resolve_model_layers(model: Any) -> list[Any]:
        """Introspect a HuggingFace / PyTorch transformer model to locate its decoder layers."""
        for path in (
            ("model", "layers"),
            ("transformer", "h"),
            ("gpt_neox", "layers"),
            ("layers",),
        ):
            curr = model
            for attr in path:
                curr = getattr(curr, attr, None)
                if curr is None:
                    break
            if curr is not None and hasattr(curr, "__len__") and hasattr(curr, "__getitem__"):
                return list(curr)
        return []

    @staticmethod
    def _ensure_persistent_hooks(model: Any, target_indices: frozenset[int]) -> None:
        """Install persistent ContextVar-driven hooks at most once per (model, layer_idx)."""
        layers = ActivationSteeringEngine._resolve_model_layers(model)
        if not layers:
            return

        with _HOOK_LOCK:
            installed = _INSTALLED_HOOKS.get(model)
            if installed is None:
                installed = set()
                _INSTALLED_HOOKS[model] = installed

            for idx in sorted(target_indices):
                if idx in installed or not (0 <= idx < len(layers)):
                    continue
                layer_mod = layers[idx]
                if not hasattr(layer_mod, "register_forward_hook"):
                    continue

                def _make_hook(l_idx: int) -> Any:
                    def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                        capture_buf = _ACTIVE_HIDDEN_CAPTURE_VAR.get()
                        active = _ACTIVE_STEERING_VAR.get()
                        if capture_buf is None and (
                            active is None or l_idx not in active.target_layers
                        ):
                            return output
                        try:
                            import torch

                            hidden = output[0] if isinstance(output, tuple) else output
                            if not isinstance(hidden, torch.Tensor) or hidden.ndim < 2:
                                return output

                            if capture_buf is not None:
                                last_pos = hidden[0, -1, :] if hidden.ndim >= 3 else hidden[-1, :]
                                capture_buf[l_idx] = last_pos.detach().float().cpu().numpy()

                            if active is None or l_idx not in active.target_layers:
                                return output

                            d_model = int(hidden.shape[-1])
                            steer_t = _get_or_build_steer_tensor(
                                active, l_idx, d_model, hidden.dtype, hidden.device
                            )
                            if steer_t is None:
                                return output

                            if hidden.ndim == 3 and hidden.shape[1] > 1:
                                if active.last_token_only_prefill:
                                    delta = active.scale * steer_t
                                    last_tok = hidden[:, -1:, :] + delta
                                    steered = torch.cat([hidden[:, :-1, :], last_tok], dim=1)
                                else:
                                    steered = hidden + (active.scale * steer_t)
                            else:
                                if active.step_idx >= 24:
                                    eff_scale = 0.0
                                else:
                                    eff_scale = active.scale * (active.decay_gamma**active.step_idx)
                                steered = hidden + (eff_scale * steer_t)
                                if l_idx == active.max_layer:
                                    active.step_idx += 1

                            if isinstance(output, tuple):
                                return (steered, *output[1:])
                            return steered
                        except Exception:
                            return output

                    return _hook

                layer_mod.register_forward_hook(_make_hook(idx))
                installed.add(idx)

    @contextlib.contextmanager
    def capture_hidden_states(
        self,
        model: Any,
        layer_indices: Sequence[int],
    ) -> Iterator[dict[int, np.ndarray]]:
        """Context manager capturing pre-steering last-token hidden states per layer."""
        buf: dict[int, np.ndarray] = {}
        if model is None:
            yield buf
            return
        target_indices = frozenset(int(i) for i in layer_indices)
        if target_indices:
            self._ensure_persistent_hooks(model, target_indices)
        token = _ACTIVE_HIDDEN_CAPTURE_VAR.set(buf)
        try:
            yield buf
        finally:
            _ACTIVE_HIDDEN_CAPTURE_VAR.reset(token)

    @contextlib.contextmanager
    def steer_model_stateful(
        self,
        model: Any,
        steering_vector: list[float] | dict[int, list[float]],
        *,
        scale: float = 0.3,
        layer_indices: list[int] | None = None,
        decay_gamma: float = 0.85,
        last_token_only_prefill: bool = False,
    ) -> Iterator[ActiveSteeringState | None]:
        """Context manager activating coroutine-local steering and yielding ActiveSteeringState."""
        if model is None:
            yield None
            return

        if isinstance(steering_vector, dict):
            target_indices = frozenset(
                int(k)
                for k in (
                    layer_indices
                    if layer_indices is not None
                    else (steering_vector if steering_vector else self.default_layers)
                )
            )
            vectors_by_layer = {int(k): list(v) for k, v in steering_vector.items() if v}
        else:
            target_indices = frozenset(
                int(i)
                for i in (layer_indices if layer_indices is not None else self.default_layers)
            )
            vectors_by_layer = (
                {idx: list(steering_vector) for idx in target_indices} if steering_vector else {}
            )

        if not target_indices:
            yield None
            return

        self._ensure_persistent_hooks(model, target_indices)
        state = ActiveSteeringState(
            scale=max(0.0, float(scale)),
            target_layers=target_indices,
            vectors_by_layer=vectors_by_layer,
            max_layer=max(target_indices),
            decay_gamma=decay_gamma,
            last_token_only_prefill=last_token_only_prefill,
        )
        token = _ACTIVE_STEERING_VAR.set(state)
        try:
            yield state
        finally:
            _ACTIVE_STEERING_VAR.reset(token)

    @contextlib.contextmanager
    def steer_model(
        self,
        model: Any,
        steering_vector: list[float] | dict[int, list[float]],
        *,
        scale: float = 0.3,
        layer_indices: list[int] | None = None,
        decay_gamma: float = 0.85,
        last_token_only_prefill: bool = False,
    ) -> Iterator[None]:
        """Context manager activating coroutine-local steering over persistent model hooks."""
        if not steering_vector or scale <= 0.0 or model is None:
            yield
            return
        if isinstance(steering_vector, dict) and not any(v for v in steering_vector.values()):
            yield
            return

        with self.steer_model_stateful(
            model,
            steering_vector,
            scale=scale,
            layer_indices=layer_indices,
            decay_gamma=decay_gamma,
            last_token_only_prefill=last_token_only_prefill,
        ):
            yield
