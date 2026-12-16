"""Phase I-2: Logit Interface (Logit-Bias Synthesis & kNN-LM Logit Interpolation).

Operates at the output distribution before sampling:
1. Universal HTTP logit_bias synthesis:
   - Model-aware tokenization (OpenAI o200k/cl100k, local HF tokenizers; cleanly skips
     providers without logit_bias such as Anthropic and Gemini).
   - First-subword-only biasing (prevents subword repetition/stutter) with special-token
     and bare-prefix filtering.
   - Automatic suppression of CA1 unverified presuppositions and superseded beliefs.
2. White-box kNN-LM non-parametric logit interpolation (`KNNMemoryDatastore` +
   `KNNMemoryLogitsProcessor`):
   - Captures only the final hidden state entering `lm_head` via a persistent
     ContextVar-isolated forward pre-hook (never materializing full-seq logits).
"""

from __future__ import annotations

import contextlib
import contextvars
import re
import threading
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakKeyDictionary

from .model_profiles import (
    ModelProfileRegistry,
    TokenizerAdapter,
    TokenizerRegistry,
    get_model_profile_registry,
    get_tokenizer_registry,
)

if TYPE_CHECKING:
    import torch


class _HFLogitsProcessor:
    """Lightweight duck-typed base matching transformers.LogitsProcessor without eager torch import."""

    supports_continuous_batching: bool | None = None


_WORD_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_\-]{2,}\b")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "has",
        "had",
        "was",
        "were",
        "are",
        "been",
        "being",
        "will",
        "would",
        "could",
        "should",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "than",
        "too",
        "very",
        "can",
        "just",
        "don",
        "now",
        "user",
        "said",
        "mentioned",
        "earlier",
        "prefers",
        "preference",
        "constraint",
        "fact",
    }
)

_UI_AND_SCHEMA_NOISE_WORDS = frozenset(
    {
        # ARIA / AXTree roles
        "statictext",
        "rootwebarea",
        "inlinetextbox",
        "labeltext",
        "listitem",
        "rowgroup",
        "combobox",
        "textbox",
        "checkbox",
        "disclosuretriangle",
        "generic",
        "presentation",
        "complementary",
        "contentinfo",
        "navigation",
        "banner",
        "heading",
        # Booleans / abstention words
        "true",
        "false",
        "unknown",
        "yes",
        "no",
        "none",
        "null",
        # Schema / header words
        "page",
        "url",
        "elements",
        "observation",
        "agent",
        "action",
        "actions",
        "outcome",
        "state",
        "states",
        "goal",
        "prev",
        "next",
        "chapter",
        "summary",
        "prospective",
        "insight",
        "proustian",
        "engram",
        "step",
        "steps",
        "workflow",
        "trajectory",
        "sidebar",
        "scope",
        "primary",
        "admin",
        "panel",
        # Generic UI verbs
        "click",
        "press",
        "enter",
        "select",
        "search",
        "filter",
        "submit",
        "cancel",
        "save",
        "edit",
        "delete",
        "reset",
        "create",
        "update",
        "view",
        "run",
        "open",
        "close",
        "add",
        "remove",
        "choose",
        "make",
        "sort",
        "show",
        "hide",
    }
)


_LAST_LM_HEAD_HIDDEN: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "cml_last_lm_head_hidden", default=None
)
_LM_HEAD_HOOK_LOCK = threading.Lock()
_INSTALLED_LM_HEAD_HOOKS: WeakKeyDictionary[Any, bool] = WeakKeyDictionary()


def install_lm_head_hook(model: Any) -> bool:
    """Attach a persistent forward_pre_hook on `model`'s output embeddings (`lm_head`)."""
    if model is None:
        return False
    out_emb = None
    if hasattr(model, "get_output_embeddings"):
        with contextlib.suppress(Exception):
            out_emb = model.get_output_embeddings()
    if out_emb is None:
        out_emb = getattr(model, "lm_head", None)
    if out_emb is None or not hasattr(out_emb, "register_forward_pre_hook"):
        return False

    with _LM_HEAD_HOOK_LOCK:
        if _INSTALLED_LM_HEAD_HOOKS.get(out_emb):
            return True

        def _pre_hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                return
            hidden = inputs[0]
            if hasattr(hidden, "detach") and hasattr(hidden, "ndim"):
                last_h = hidden[:, -1, :].detach() if hidden.ndim == 3 else hidden.detach()
                _LAST_LM_HEAD_HIDDEN.set(last_h)

        out_emb.register_forward_pre_hook(_pre_hook)
        _INSTALLED_LM_HEAD_HOOKS[out_emb] = True
        return True


def _extract_superseded_from_packet(packet: Any) -> list[str]:
    """Inspect packet memories and packet attributes for superseded belief values."""
    found: list[str] = []
    explicit = getattr(packet, "superseded_values", None)
    if isinstance(explicit, (list, tuple)):
        found.extend(str(x) for x in explicit if x)

    for mem in getattr(packet, "all_memories", []) or []:
        rec = getattr(mem, "record", None)
        meta = getattr(rec, "metadata", None) if rec is not None else None
        if not isinstance(meta, dict):
            continue
        for key in ("superseded_value", "previous_belief"):
            val = meta.get(key)
            if val:
                found.append(str(val))
        evo = meta.get("belief_evolution")
        if isinstance(evo, dict):
            prev = evo.get("previous_belief") or evo.get("old_statement")
            if prev:
                found.append(str(prev))
    return found


class LogitBiasSynthesizer:
    """Synthesizes model-aware token logit_bias maps from retrieved memories."""

    def __init__(
        self,
        encoding_name: str = "cl100k_base",
        max_tokens: int = 48,
        *,
        tokenizer_registry: TokenizerRegistry | None = None,
        profile_registry: ModelProfileRegistry | None = None,
    ) -> None:
        self.encoding_name = encoding_name
        self.max_tokens = max_tokens
        self.tokenizer_registry = tokenizer_registry or get_tokenizer_registry()
        self.profile_registry = profile_registry or get_model_profile_registry()

    def _resolve_tokenizer(self, target_model: str | None) -> tuple[Any, TokenizerAdapter | None]:
        profile = self.profile_registry.resolve(target_model)
        if not profile.capabilities.supports_logit_bias:
            return profile, None

        if target_model is None and self.encoding_name != "cl100k_base":
            try:
                import tiktoken

                enc = tiktoken.get_encoding(self.encoding_name)
                return profile, TokenizerAdapter(
                    enc,
                    backend_name=f"tiktoken:{self.encoding_name}",
                    is_tiktoken=True,
                )
            except Exception:
                pass

        return profile, self.tokenizer_registry.get_tokenizer(profile)

    @staticmethod
    def _first_valid_token_id(tokenizer: TokenizerAdapter, term: str) -> int | None:
        """Return first valid non-special, non-bare-prefix token ID for a term."""
        for variant in (f" {term}", term):
            try:
                ids = tokenizer.encode(variant)
            except Exception:
                continue
            if not ids:
                continue
            tid = int(ids[0])
            if tid in tokenizer.special_ids:
                continue
            try:
                tok_str = tokenizer.decode([tid])
            except Exception:
                continue
            stripped = tok_str.strip()
            if not stripped:
                continue
            clean = stripped.lstrip("▁").strip()
            if len(clean) < 3:
                continue
            if clean.isdigit() and len(clean) < 4:
                continue
            return tid
        return None

    @staticmethod
    def _format_bias(raw_bias: float, *, integer_only: bool) -> float | int:
        if not integer_only:
            return raw_bias
        rounded = round(raw_bias)
        if rounded == 0:
            rounded = 1 if raw_bias > 0 else -1
        return max(-5, min(4, rounded))

    def synthesize(
        self,
        packet: Any,
        *,
        gate_strength: float = 0.7,
        unverified_presuppositions: list[str] | None = None,
        superseded_values: list[str] | None = None,
        target_model: str | None = None,
    ) -> tuple[dict[str, float], list[str], list[str]]:
        """Return (logit_bias_map, boosted_terms, suppressed_terms)."""
        if gate_strength <= 0.05:
            return {}, [], []

        profile, tokenizer = self._resolve_tokenizer(target_model)
        if not profile.capabilities.supports_logit_bias or tokenizer is None:
            return {}, [], []

        boost_candidates: dict[str, float] = {}
        suppress_candidates: dict[str, float] = {}

        # 1. Extract high-confidence anchor terms from facts, constraints, preferences, episodes
        all_mems = (
            list(getattr(packet, "constraints", [])[:4])
            + list(getattr(packet, "facts", [])[:5])
            + list(getattr(packet, "preferences", [])[:4])
            + list(getattr(packet, "procedures", [])[:3])
            + list(getattr(packet, "recent_episodes", [])[:4])
        )
        for mem in all_mems:
            rec = getattr(mem, "record", None)
            if rec is None:
                continue
            conf = float(getattr(rec, "confidence", 0.5) or 0.5)
            rel = float(getattr(mem, "relevance_score", 0.5) or 0.5)
            weight = min(1.45, round(gate_strength * (0.65 + 0.85 * conf * max(0.4, rel)), 2))

            for ent in getattr(rec, "entities", []) or []:
                ent_text = getattr(ent, "text", None) or getattr(ent, "normalized", None) or ""
                for w in _WORD_RE.findall(str(ent_text)):
                    w_low = w.lower()
                    if (
                        w_low not in _STOPWORDS
                        and w_low not in _UI_AND_SCHEMA_NOISE_WORDS
                        and len(w) >= 3
                    ):
                        boost_candidates[w] = max(boost_candidates.get(w, 0.0), weight)

            mtype = str(
                getattr(getattr(rec, "type", None), "value", getattr(rec, "type", ""))
            ).lower()
            if mtype == "observation":
                continue

            text = str(getattr(rec, "text", "") or "")
            for w in _WORD_RE.findall(text):
                w_low = w.lower()
                if w_low in _STOPWORDS or w_low in _UI_AND_SCHEMA_NOISE_WORDS:
                    continue
                if w[0].isupper() or w.isdigit():
                    boost_candidates[w] = max(boost_candidates.get(w, 0.0), weight)

        # 2. Negative bias on superseded values & CA1 unverified presuppositions
        auto_superseded = _extract_superseded_from_packet(packet)
        superseded_neg_weight = -round(min(4.5, 2.5 + 2.0 * gate_strength), 2)
        for term in list(superseded_values or []) + auto_superseded:
            for w in _WORD_RE.findall(str(term)):
                if w.lower() not in _STOPWORDS and w not in boost_candidates:
                    suppress_candidates[w] = superseded_neg_weight

        presup_neg_weight = -round(min(1.25, 0.55 + 0.50 * gate_strength), 2)
        for term in list(unverified_presuppositions or []):
            for w in _WORD_RE.findall(str(term)):
                if (
                    w.lower() not in _STOPWORDS
                    and w not in boost_candidates
                    and w not in suppress_candidates
                ):
                    suppress_candidates[w] = presup_neg_weight

        max_keys = min(self.max_tokens, int(profile.capabilities.logit_bias_max_keys))
        if max_keys <= 0:
            return {}, [], []
        integer_only = bool(profile.capabilities.logit_bias_integer_only)

        logit_bias: dict[str, float] = {}
        boosted_terms: list[str] = []
        suppressed_terms: list[str] = []

        pos_budget = max(1, (max_keys * 2) // 3)
        for term, raw_bias in sorted(boost_candidates.items(), key=lambda kv: kv[1], reverse=True):
            if len(logit_bias) >= pos_budget:
                break
            tid = self._first_valid_token_id(tokenizer, term)
            if tid is None:
                continue
            tid_str = str(tid)
            if tid_str not in logit_bias:
                logit_bias[tid_str] = float(self._format_bias(raw_bias, integer_only=integer_only))
                boosted_terms.append(term)

        for term, raw_bias in suppress_candidates.items():
            if len(logit_bias) >= max_keys:
                break
            tid = self._first_valid_token_id(tokenizer, term)
            if tid is None:
                continue
            tid_str = str(tid)
            if tid_str not in logit_bias:
                logit_bias[tid_str] = float(self._format_bias(raw_bias, integer_only=integer_only))
                suppressed_terms.append(term)

        return logit_bias, boosted_terms[:15], suppressed_terms[:10]


class KNNMemoryDatastore:
    """In-memory (key_hidden, next_token_id, weight) datastore for kNN-LM interpolation."""

    def __init__(
        self,
        keys_norm: torch.Tensor,
        target_ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        self.keys_norm = keys_norm
        self.target_ids = target_ids
        self.weights = weights

    def __len__(self) -> int:
        return int(self.target_ids.shape[0])

    @classmethod
    def build(
        cls,
        model: Any,
        tokenizer: Any,
        memory_texts_and_weights: list[tuple[str, float]],
        *,
        max_tokens: int = 2048,
    ) -> KNNMemoryDatastore:
        """Build a normalized key-value datastore using only the inner base transformer."""
        import torch
        import torch.nn.functional as fn

        install_lm_head_hook(model)

        base_prefix = str(getattr(model, "base_model_prefix", "") or "")
        base = (
            (getattr(model, base_prefix, None) if base_prefix else None)
            or getattr(model, "model", None)
            or getattr(model, "transformer", None)
            or getattr(model, "gpt_neox", None)
            or model
        )
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        special_ids: set[int] = set()
        if hasattr(tokenizer, "all_special_ids"):
            special_ids.update(int(x) for x in tokenizer.all_special_ids if x is not None)
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int):
                special_ids.add(val)

        key_chunks: list[torch.Tensor] = []
        id_chunks: list[int] = []
        weight_chunks: list[float] = []
        total_kept = 0

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad():
                for text, mem_weight in memory_texts_and_weights:
                    if not text or total_kept >= max_tokens:
                        continue
                    try:
                        ids = tokenizer.encode(text, add_special_tokens=False)
                    except TypeError:
                        ids = tokenizer.encode(text)
                    ids = [int(x) for x in ids]
                    if len(ids) < 2:
                        continue

                    input_t = torch.tensor([ids], dtype=torch.long, device=device)
                    out = base(input_ids=input_t, use_cache=False)
                    last_h = getattr(out, "last_hidden_state", None)
                    if last_h is None and isinstance(out, tuple):
                        last_h = out[0]
                    if last_h is None:
                        continue

                    # Pair hidden[t] -> target token ids[t + 1]
                    h_pairs = last_h[0, :-1, :].detach().float()
                    targets = ids[1:]
                    for pos, tid in enumerate(targets):
                        if total_kept >= max_tokens:
                            break
                        if tid in special_ids:
                            continue
                        piece = ""
                        with contextlib.suppress(Exception):
                            piece = str(tokenizer.decode([tid])).strip().lstrip("▁").lower()
                        if not piece or piece in _STOPWORDS:
                            continue
                        key_chunks.append(h_pairs[pos])
                        id_chunks.append(tid)
                        weight_chunks.append(max(0.05, float(mem_weight)))
                        total_kept += 1
        finally:
            if was_training:
                model.train()

        if not key_chunks:
            d_model = int(
                getattr(getattr(model, "config", None), "hidden_size", 0)
                or getattr(getattr(model, "config", None), "n_embd", 0)
                or 1
            )
            return cls(
                keys_norm=torch.empty((0, d_model), dtype=torch.float32),
                target_ids=torch.empty((0,), dtype=torch.long),
                weights=torch.empty((0,), dtype=torch.float32),
            )

        keys_t = fn.normalize(torch.stack(key_chunks, dim=0).cpu(), dim=-1)
        targets_t = torch.tensor(id_chunks, dtype=torch.long)
        weights_t = torch.tensor(weight_chunks, dtype=torch.float32)
        return cls(keys_norm=keys_t, target_ids=targets_t, weights=weights_t)


class KNNMemoryLogitsProcessor(_HFLogitsProcessor):
    """Transformers-compatible LogitsProcessor applying static logit_bias and kNN-LM."""

    def __init__(
        self,
        datastore: KNNMemoryDatastore | None = None,
        *,
        base_lambda: float = 0.25,
        temperature: float = 0.1,
        min_similarity: float = 0.50,
        static_logit_bias: dict[str, float] | None = None,
    ) -> None:
        self.datastore = datastore
        self.base_lambda = float(base_lambda)
        self.temperature = max(1e-4, float(temperature))
        self.min_similarity = float(min_similarity)
        self.static_logit_bias = dict(static_logit_bias or {})

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        import torch
        import torch.nn.functional as fn

        scores_out = scores.clone()
        vocab_size = int(scores_out.shape[-1])

        if self.static_logit_bias:
            for tid_str, bias in self.static_logit_bias.items():
                with contextlib.suppress(ValueError):
                    tid = int(tid_str)
                    if 0 <= tid < vocab_size:
                        scores_out[:, tid] = scores_out[:, tid] + float(bias)

        if self.datastore is None or len(self.datastore) == 0 or self.base_lambda <= 0.0:
            return cast("torch.FloatTensor", scores_out)

        h_t = _LAST_LM_HEAD_HIDDEN.get()
        if h_t is None or not isinstance(h_t, torch.Tensor):
            return cast("torch.FloatTensor", scores_out)

        bsz = int(scores_out.shape[0])
        if h_t.shape[0] == 1 and bsz > 1:
            h_t = h_t.expand(bsz, -1)
        elif h_t.shape[0] != bsz:
            return cast("torch.FloatTensor", scores_out)

        device = scores_out.device
        h_norm = fn.normalize(h_t.float().to(device), dim=-1)
        k_norm = self.datastore.keys_norm.to(device=device, dtype=torch.float32)
        if h_norm.shape[-1] != k_norm.shape[-1]:
            return cast("torch.FloatTensor", scores_out)

        sim = h_norm @ k_norm.T  # [B, N]
        k = min(32, int(k_norm.shape[0]))
        top_sim, top_idx = torch.topk(sim, k=k, dim=-1)  # [B, k]
        lam = self.base_lambda * (top_sim[:, :1] >= self.min_similarity).float()
        if float(lam.max().item()) <= 0.0:
            return cast("torch.FloatTensor", scores_out)

        top_weights = self.datastore.weights.to(device=device)[top_idx]
        attn_logits = (top_sim / self.temperature) + torch.log(top_weights.clamp(min=1e-6))
        attn_probs = fn.softmax(attn_logits, dim=-1)

        target_ids = self.datastore.target_ids.to(device=device)[top_idx].clamp(0, vocab_size - 1)
        p_knn = torch.zeros((bsz, vocab_size), device=device, dtype=torch.float32)
        p_knn.scatter_add_(1, target_ids, attn_probs)

        log_p_lm = fn.log_softmax(scores_out.float(), dim=-1)
        log_p_interp = torch.log((1.0 - lam) * torch.exp(log_p_lm) + lam * p_knn + 1e-12)
        return cast("torch.FloatTensor", log_p_interp.to(scores_out.dtype))
