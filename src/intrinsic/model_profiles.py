"""Multi-model profile, capability, and tokenizer registry for ActiveCML."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ModelFamily(StrEnum):
    """Supported LLM architecture / provider families."""

    QWEN = "qwen"
    LLAMA = "llama"
    MISTRAL = "mistral"
    GEMMA = "gemma"
    PHI = "phi"
    GPT_NEOX = "gpt_neox"
    GPT2 = "gpt2"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    GENERIC = "generic"


class BackendKind(StrEnum):
    """Execution / serving backend for the target model."""

    HF_WHITEBOX = "hf_whitebox"
    VLLM_OPENAI = "vllm_openai"
    SGLANG_OPENAI = "sglang_openai"
    LLAMACPP_OPENAI = "llamacpp_openai"
    OLLAMA = "ollama"
    OPENAI_CLOUD = "openai_cloud"
    ANTHROPIC_CLOUD = "anthropic_cloud"
    GEMINI_CLOUD = "gemini_cloud"
    OPENROUTER = "openrouter"


@dataclass
class ModelCapabilities:
    """Intrinsic capability matrix for a target model/backend pair."""

    supports_logit_bias: bool = True
    logit_bias_max_keys: int = 100
    logit_bias_integer_only: bool = False
    supports_knn_lm: bool = False
    supports_activation_steering: bool = False
    supports_kv_cache_injection: bool = False
    supports_rope_shift: bool = False
    supports_apc_prefix: bool = True
    supports_anthropic_cache_control: bool = False
    supports_gemini_context_cache: bool = False
    supports_peft_lora: bool = False
    supports_vllm_lora_model_routing: bool = False


@dataclass
class ModelProfile:
    """Architecture, layer-targeting, and capability profile for a model."""

    model_id: str
    family: ModelFamily
    backend: BackendKind
    tokenizer_id: str | None = None
    hidden_size: int | None = None
    num_layers: int | None = None
    layer_fractions: tuple[float, ...] = (0.50, 0.67)
    target_lora_modules: tuple[str, ...] = ("q_proj", "v_proj")
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)

    def resolve_steering_layers(
        self,
        num_layers_override: int | None = None,
        *,
        memory_focus: str = "factual",
    ) -> list[int]:
        """Map fractional layer depths to deduplicated layer indices in [0, n - 1]."""
        n = self.num_layers if num_layers_override is None else num_layers_override
        if n is None:
            n = 24
        if n <= 0:
            return []

        focus = (memory_focus or "factual").lower().strip()
        fractions = (0.40, 0.58) if focus in ("constraint", "preference") else self.layer_fractions

        indices: list[int] = []
        seen: set[int] = set()
        for frac in fractions:
            idx = max(0, min(n - 1, int(frac * n)))
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        return indices


_QWEN_SHORT_MAP: dict[str, str] = {
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "qwen4-35b-a3b": "Qwen/Qwen4-35B-A3B",
}

# Known deployed architecture geometries (num_layers, hidden_size) for HTTP backends
_KNOWN_ARCHITECTURE_GEOMETRY: dict[str, tuple[int, int]] = {
    "qwen4-35b-a3b": (40, 2048),
    "qwen/qwen4-35b-a3b": (40, 2048),
}

_LORA_TARGETS_BY_FAMILY: dict[ModelFamily, tuple[str, ...]] = {
    ModelFamily.QWEN: ("q_proj", "v_proj"),
    ModelFamily.LLAMA: ("q_proj", "v_proj"),
    ModelFamily.MISTRAL: ("q_proj", "v_proj"),
    ModelFamily.GEMMA: ("q_proj", "v_proj"),
    ModelFamily.PHI: ("qkv_proj", "o_proj", "q_proj", "v_proj"),
    ModelFamily.GPT_NEOX: ("query_key_value",),
    ModelFamily.GPT2: ("c_attn",),
}

_FAMILY_LOCAL_FALLBACK_REPOS: dict[ModelFamily, tuple[str, ...]] = {
    ModelFamily.QWEN: (
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
    ),
    ModelFamily.LLAMA: (
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "HuggingFaceTB/SmolLM2-135M-Instruct",
    ),
    ModelFamily.MISTRAL: (
        "mistralai/Mistral-7B-Instruct-v0.3",
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
    ),
}

_MODEL_TYPE_MAP: dict[str, ModelFamily] = {
    "qwen": ModelFamily.QWEN,
    "qwen2": ModelFamily.QWEN,
    "qwen2_moe": ModelFamily.QWEN,
    "qwen3": ModelFamily.QWEN,
    "qwen3_moe": ModelFamily.QWEN,
    "llama": ModelFamily.LLAMA,
    "mistral": ModelFamily.MISTRAL,
    "mixtral": ModelFamily.MISTRAL,
    "gemma": ModelFamily.GEMMA,
    "gemma2": ModelFamily.GEMMA,
    "gemma3": ModelFamily.GEMMA,
    "phi": ModelFamily.PHI,
    "phi3": ModelFamily.PHI,
    "gpt_neox": ModelFamily.GPT_NEOX,
    "gpt2": ModelFamily.GPT2,
}


def _parse_backend_hint(backend_hint: str | None, default: BackendKind) -> BackendKind:
    if not backend_hint:
        return default
    norm = backend_hint.strip().lower()
    for kind in BackendKind:
        if kind.value == norm:
            return kind
    return default


class ModelProfileRegistry:
    """Registry resolving model IDs and HuggingFace models into ModelProfiles."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._profiles: dict[str, ModelProfile] = {}

    def register_profile(self, profile: ModelProfile) -> None:
        """Register a custom or introspected ModelProfile."""
        with self._lock:
            self._profiles[profile.model_id] = profile
            self._profiles[profile.model_id.lower()] = profile

    def resolve(
        self,
        model_id: str | None,
        *,
        backend_hint: str | None = None,
    ) -> ModelProfile:
        """Resolve a model identifier (and optional backend hint) to a ModelProfile."""
        if not model_id or not model_id.strip():
            backend = _parse_backend_hint(backend_hint, BackendKind.OPENAI_CLOUD)
            return ModelProfile(
                model_id="generic",
                family=ModelFamily.GENERIC,
                backend=backend,
                tokenizer_id="cl100k_base",
                capabilities=ModelCapabilities(),
            )

        clean_id = model_id.strip()
        lower_id = clean_id.lower()

        with self._lock:
            cached = self._profiles.get(clean_id) or self._profiles.get(lower_id)
            if cached is not None:
                if backend_hint:
                    hinted = _parse_backend_hint(backend_hint, cached.backend)
                    if hinted != cached.backend:
                        return ModelProfile(
                            model_id=cached.model_id,
                            family=cached.family,
                            backend=hinted,
                            tokenizer_id=cached.tokenizer_id,
                            hidden_size=cached.hidden_size,
                            num_layers=cached.num_layers,
                            layer_fractions=cached.layer_fractions,
                            target_lora_modules=cached.target_lora_modules,
                            capabilities=cached.capabilities,
                        )
                return cached

        # Strip optional provider prefixes for matching
        bare_lower = lower_id.split("/", 1)[-1] if "/" in lower_id else lower_id

        # 1. Anthropic
        if lower_id.startswith("anthropic/") or bare_lower.startswith("claude-"):
            backend = _parse_backend_hint(backend_hint, BackendKind.ANTHROPIC_CLOUD)
            return ModelProfile(
                model_id=clean_id,
                family=ModelFamily.ANTHROPIC,
                backend=backend,
                tokenizer_id=None,
                capabilities=ModelCapabilities(
                    supports_logit_bias=False,
                    logit_bias_max_keys=0,
                    supports_apc_prefix=False,
                    supports_anthropic_cache_control=True,
                ),
            )

        # 2. Gemini
        if lower_id.startswith("google/gemini") or bare_lower.startswith("gemini-"):
            backend = _parse_backend_hint(backend_hint, BackendKind.GEMINI_CLOUD)
            return ModelProfile(
                model_id=clean_id,
                family=ModelFamily.GEMINI,
                backend=backend,
                tokenizer_id=None,
                capabilities=ModelCapabilities(
                    supports_logit_bias=False,
                    logit_bias_max_keys=0,
                    supports_apc_prefix=False,
                    supports_gemini_context_cache=True,
                ),
            )

        # 3. OpenAI o200k_base & cl100k_base
        if lower_id.startswith("openai/") or bare_lower.startswith(
            ("gpt-4o", "gpt-4.1", "gpt-5", "o1", "o3", "o4", "gpt-4", "gpt-3.5")
        ):
            is_o200k = bare_lower.startswith(("gpt-4o", "gpt-4.1", "gpt-5", "o1", "o3", "o4"))
            tok_id = "o200k_base" if is_o200k else "cl100k_base"
            backend = _parse_backend_hint(backend_hint, BackendKind.OPENAI_CLOUD)
            return ModelProfile(
                model_id=clean_id,
                family=ModelFamily.OPENAI,
                backend=backend,
                tokenizer_id=tok_id,
                capabilities=ModelCapabilities(
                    supports_logit_bias=True,
                    logit_bias_max_keys=300,
                    logit_bias_integer_only=True,
                    supports_apc_prefix=True,
                ),
            )

        # 4. Open-weight families
        family = ModelFamily.GENERIC
        canonical_tok_id: str | None = clean_id
        if bare_lower in _QWEN_SHORT_MAP:
            family = ModelFamily.QWEN
            canonical_tok_id = _QWEN_SHORT_MAP[bare_lower]
        elif lower_id.startswith("qwen/") or "qwen" in bare_lower:
            family = ModelFamily.QWEN
        elif lower_id.startswith("meta-llama/") or "llama" in bare_lower:
            family = ModelFamily.LLAMA
        elif (
            lower_id.startswith("mistralai/") or "mistral" in bare_lower or "mixtral" in bare_lower
        ):
            family = ModelFamily.MISTRAL
        elif lower_id.startswith("google/gemma") or "gemma" in bare_lower:
            family = ModelFamily.GEMMA
        elif lower_id.startswith("microsoft/phi") or bare_lower.startswith("phi-"):
            family = ModelFamily.PHI
        elif "pythia" in bare_lower or "gpt-neox" in bare_lower or "gpt_neox" in bare_lower:
            family = ModelFamily.GPT_NEOX
        elif bare_lower.startswith("gpt2") or "gpt-2" in bare_lower:
            family = ModelFamily.GPT2

        if family != ModelFamily.GENERIC:
            default_backend = BackendKind.VLLM_OPENAI
            backend = _parse_backend_hint(backend_hint, default_backend)
            is_http_vllm = backend in (
                BackendKind.VLLM_OPENAI,
                BackendKind.SGLANG_OPENAI,
                BackendKind.OPENROUTER,
            )
            is_hf = backend == BackendKind.HF_WHITEBOX
            geom = _KNOWN_ARCHITECTURE_GEOMETRY.get(lower_id) or _KNOWN_ARCHITECTURE_GEOMETRY.get(
                bare_lower
            )
            geom_layers = geom[0] if geom is not None else None
            geom_hidden = geom[1] if geom is not None else None
            return ModelProfile(
                model_id=clean_id,
                family=family,
                backend=backend,
                tokenizer_id=canonical_tok_id,
                hidden_size=geom_hidden,
                num_layers=geom_layers,
                target_lora_modules=_LORA_TARGETS_BY_FAMILY.get(family, ("q_proj", "v_proj")),
                capabilities=ModelCapabilities(
                    supports_logit_bias=True,
                    logit_bias_max_keys=100,
                    logit_bias_integer_only=False,
                    supports_knn_lm=is_hf,
                    supports_activation_steering=is_hf,
                    supports_kv_cache_injection=is_hf,
                    supports_rope_shift=is_hf and family != ModelFamily.GPT2,
                    supports_apc_prefix=True,
                    supports_peft_lora=is_hf,
                    supports_vllm_lora_model_routing=is_http_vllm,
                ),
            )

        # Fallback generic model
        backend = _parse_backend_hint(backend_hint, BackendKind.VLLM_OPENAI)
        return ModelProfile(
            model_id=clean_id,
            family=ModelFamily.GENERIC,
            backend=backend,
            tokenizer_id=clean_id,
            capabilities=ModelCapabilities(),
        )

    def introspect_hf_model(
        self,
        model: Any,
        model_id: str | None = None,
    ) -> ModelProfile:
        """Inspect a live HuggingFace PreTrainedModel and register its white-box profile."""
        cfg = getattr(model, "config", None)
        model_type = str(getattr(cfg, "model_type", "") or "").lower().strip()
        family = _MODEL_TYPE_MAP.get(model_type, ModelFamily.GENERIC)

        hidden_size = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
        num_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)

        base_prefix = str(getattr(model, "base_model_prefix", "") or "")
        base = (
            (getattr(model, base_prefix, None) if base_prefix else None)
            or getattr(model, "model", None)
            or getattr(model, "transformer", None)
            or getattr(model, "gpt_neox", None)
            or model
        )
        has_rotary = getattr(base, "rotary_emb", None) is not None
        if not has_rotary:
            layers = getattr(base, "layers", None) or getattr(base, "h", None)
            if layers and len(layers) > 0:
                attn = getattr(layers[0], "self_attn", None) or getattr(
                    layers[0], "attention", None
                )
                has_rotary = getattr(attn, "rotary_emb", None) is not None

        has_wpe = getattr(base, "wpe", None) is not None
        supports_rope = bool(has_rotary and family != ModelFamily.GPT2 and not has_wpe)

        resolved_id = (
            model_id
            or getattr(cfg, "_name_or_path", None)
            or f"hf-{model_type or 'generic'}-{id(model)}"
        )

        profile = ModelProfile(
            model_id=str(resolved_id),
            family=family,
            backend=BackendKind.HF_WHITEBOX,
            tokenizer_id=str(resolved_id),
            hidden_size=int(hidden_size) if hidden_size is not None else None,
            num_layers=int(num_layers) if num_layers is not None else None,
            target_lora_modules=_LORA_TARGETS_BY_FAMILY.get(family, ("q_proj", "v_proj")),
            capabilities=ModelCapabilities(
                supports_logit_bias=True,
                logit_bias_max_keys=100,
                logit_bias_integer_only=False,
                supports_knn_lm=True,
                supports_activation_steering=True,
                supports_kv_cache_injection=True,
                supports_rope_shift=supports_rope,
                supports_apc_prefix=True,
                supports_peft_lora=True,
                supports_vllm_lora_model_routing=False,
            ),
        )
        self.register_profile(profile)
        return profile


class TokenizerAdapter:
    """Unified adapter over tiktoken encodings and HuggingFace tokenizers."""

    def __init__(
        self,
        raw_tokenizer: Any,
        *,
        backend_name: str,
        is_tiktoken: bool = False,
    ) -> None:
        self._raw = raw_tokenizer
        self.backend_name = backend_name
        self._is_tiktoken = is_tiktoken
        self.special_ids: set[int] = set()

        if is_tiktoken:
            eot = getattr(raw_tokenizer, "eot_token", None)
            if isinstance(eot, int):
                self.special_ids.add(eot)
        else:
            all_spec = getattr(raw_tokenizer, "all_special_ids", None)
            if all_spec:
                self.special_ids.update(int(x) for x in all_spec if x is not None)
            for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
                val = getattr(raw_tokenizer, attr, None)
                if isinstance(val, int):
                    self.special_ids.add(val)

    def encode(self, text: str) -> list[int]:
        if self._is_tiktoken:
            return [int(x) for x in self._raw.encode(text)]
        try:
            res = self._raw.encode(text, add_special_tokens=False)
        except TypeError:
            res = self._raw.encode(text)
        ids = getattr(res, "ids", res)
        return [int(x) for x in ids]

    def decode(self, ids: list[int]) -> str:
        if self._is_tiktoken:
            return str(self._raw.decode(ids))
        try:
            return str(self._raw.decode(ids, skip_special_tokens=False))
        except TypeError:
            return str(self._raw.decode(ids))


class TokenizerRegistry:
    """Thread-safe cache of live HF and offline tiktoken/local tokenizers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hf_tokenizers: dict[str, TokenizerAdapter] = {}
        self._tiktoken_cache: dict[str, TokenizerAdapter] = {}
        self._local_hf_cache: dict[str, TokenizerAdapter | None] = {}

    def register_hf_tokenizer(self, model_id: str, tokenizer: Any) -> TokenizerAdapter:
        """Register a live HuggingFace tokenizer for white-box / local profile resolution."""
        adapter = TokenizerAdapter(
            tokenizer,
            backend_name=f"hf:{model_id}",
            is_tiktoken=False,
        )
        with self._lock:
            self._hf_tokenizers[model_id] = adapter
            self._hf_tokenizers[model_id.lower()] = adapter
        return adapter

    def _get_tiktoken(self, encoding_name: str) -> TokenizerAdapter | None:
        with self._lock:
            if encoding_name in self._tiktoken_cache:
                return self._tiktoken_cache[encoding_name]
        try:
            import tiktoken

            enc = tiktoken.get_encoding(encoding_name)
            adapter = TokenizerAdapter(
                enc,
                backend_name=f"tiktoken:{encoding_name}",
                is_tiktoken=True,
            )
            with self._lock:
                self._tiktoken_cache[encoding_name] = adapter
            return adapter
        except Exception:
            return None

    def get_tokenizer(self, profile: ModelProfile) -> TokenizerAdapter | None:
        """Resolve a TokenizerAdapter for a ModelProfile without network calls."""
        with self._lock:
            for key in (profile.model_id, profile.model_id.lower(), profile.tokenizer_id):
                if key and key in self._hf_tokenizers:
                    return self._hf_tokenizers[key]
                if key and key.lower() in self._hf_tokenizers:
                    return self._hf_tokenizers[key.lower()]

        if profile.tokenizer_id in ("o200k_base", "cl100k_base"):
            return self._get_tiktoken(profile.tokenizer_id)

        if profile.family in (ModelFamily.ANTHROPIC, ModelFamily.GEMINI):
            return None

        if profile.family == ModelFamily.GENERIC and profile.model_id in ("generic", ""):
            return self._get_tiktoken("cl100k_base")

        # Open-weight families: check local HuggingFace cache ONLY (never hit network)
        if profile.family in (
            ModelFamily.QWEN,
            ModelFamily.LLAMA,
            ModelFamily.MISTRAL,
            ModelFamily.GEMMA,
            ModelFamily.PHI,
            ModelFamily.GPT2,
            ModelFamily.GPT_NEOX,
        ):
            candidates: list[str] = []
            seen_candidates: set[str] = set()
            for candidate in (
                profile.tokenizer_id,
                profile.model_id,
                *_FAMILY_LOCAL_FALLBACK_REPOS.get(profile.family, ()),
            ):
                if candidate and candidate not in seen_candidates:
                    seen_candidates.add(candidate)
                    candidates.append(candidate)

            # Pass 1: Fast zero-PyTorch check across all candidates via Rust tokenizers
            for repo_id in candidates:
                with self._lock:
                    if repo_id in self._local_hf_cache:
                        cached = self._local_hf_cache[repo_id]
                        if cached is not None:
                            return cached
                        continue
                with contextlib.suppress(Exception):
                    from pathlib import Path as _Path

                    from tokenizers import Tokenizer as _RustTokenizer

                    cache_root = _Path.home() / ".cache" / "huggingface" / "hub"
                    safe_dir = cache_root / f"models--{repo_id.replace('/', '--')}" / "snapshots"
                    if safe_dir.is_dir():
                        tok_files = sorted(safe_dir.glob("*/tokenizer.json"))
                        if tok_files:
                            rtok = _RustTokenizer.from_file(str(tok_files[-1]))
                            adapter = TokenizerAdapter(
                                rtok,
                                backend_name=f"rust_tokenizers:{repo_id}",
                                is_tiktoken=False,
                            )
                            with self._lock:
                                if len(self._local_hf_cache) > 128:
                                    self._local_hf_cache.clear()
                                self._local_hf_cache[repo_id] = adapter
                            return adapter

            # Pass 2: Fallback to transformers AutoTokenizer only if no tokenizer.json matched
            for repo_id in candidates:
                if repo_id in self._local_hf_cache:
                    continue
                hf_adapter: TokenizerAdapter | None = None
                with contextlib.suppress(Exception):
                    from transformers import AutoTokenizer

                    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
                    hf_adapter = TokenizerAdapter(
                        tok,
                        backend_name=f"hf_local:{repo_id}",
                        is_tiktoken=False,
                    )
                with self._lock:
                    if len(self._local_hf_cache) > 128:
                        self._local_hf_cache.clear()
                    self._local_hf_cache[repo_id] = hf_adapter
                if hf_adapter is not None:
                    return hf_adapter
            return None

        return None


_DEFAULT_PROFILE_REGISTRY: ModelProfileRegistry | None = None
_DEFAULT_TOKENIZER_REGISTRY: TokenizerRegistry | None = None


def get_model_profile_registry() -> ModelProfileRegistry:
    """Return singleton ModelProfileRegistry."""
    global _DEFAULT_PROFILE_REGISTRY
    if _DEFAULT_PROFILE_REGISTRY is None:
        _DEFAULT_PROFILE_REGISTRY = ModelProfileRegistry()
    return _DEFAULT_PROFILE_REGISTRY


def get_tokenizer_registry() -> TokenizerRegistry:
    """Return singleton TokenizerRegistry."""
    global _DEFAULT_TOKENIZER_REGISTRY
    if _DEFAULT_TOKENIZER_REGISTRY is None:
        _DEFAULT_TOKENIZER_REGISTRY = TokenizerRegistry()
    return _DEFAULT_TOKENIZER_REGISTRY
