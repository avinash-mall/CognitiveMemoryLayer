"""Configuration management with pydantic-settings."""

import os
import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field
from pydantic_settings import BaseSettings


def ensure_asyncpg_url(url: str) -> str:
    """Normalise a PostgreSQL URL to always use the asyncpg driver.

    Handles ``postgresql://``, ``postgresql+psycopg2://``, ``postgresql+psycopg://``,
    and any other ``postgresql+<driver>://`` variant, converting them all to
    ``postgresql+asyncpg://``.  URLs that already contain ``+asyncpg`` are returned
    unchanged.
    """
    if "+asyncpg" in url:
        return url
    return re.sub(r"^postgresql(\+\w+)?://", "postgresql+asyncpg://", url)


class DatabaseSettings(PydanticBaseModel):
    """Database connection settings (nested; read via Settings env prefix)."""

    postgres_url: str = Field(default="postgresql+asyncpg://memory:memory@localhost/memory")
    neo4j_url: str = Field(default="bolt://localhost:7687")
    neo4j_browser_url: str | None = Field(
        default=None,
        description="Neo4j bolt URL for browser (neovis.js). When set, used by dashboard; else neo4j_url.",
    )
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="")
    redis_url: str = Field(default="redis://localhost:6379")


# Embedding config: EMBEDDING_INTERNAL__* (internal memory tasks).
# Defaults (when unset in .env): provider=local, model=nomic-embed-text-v2-moe, dimensions=768.
class EmbeddingInternalSettings(PydanticBaseModel):
    """Embedding provider for internal memory tasks. Defaults: local, nomic-embed-text-v2-moe, 768d."""

    provider: str | None = Field(
        default="local"
    )  # openai | local | openai_compatible | ollama | vllm | mock
    model: str | None = Field(default="nomic-ai/nomic-embed-text-v2-moe")
    dimensions: int | None = Field(default=768)
    local_model: str | None = Field(default="nomic-ai/nomic-embed-text-v2-moe")
    revision: str | None = Field(default="1066b6599d099fbb93dfcb64f9c37a7c9e503e85")
    api_key: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    local_batch_size: int = Field(
        default=0,
        description="Batch size for local sentence-transformers encode(). "
        "0 = auto (64 on CUDA, 8 on CPU). Increase for large GPUs; lower to avoid OOM.",
    )
    device: Literal["auto", "cpu", "cuda"] = Field(default="auto")
    batch_wait_ms: float = Field(default=2.0)  # Cross-request coalescing window in ms; 0 = disabled


# LLM config: LLM_INTERNAL__* (internal tasks) and LLM_EVAL__* (evaluation QA/judge).
# Supported providers: openai, ollama, anthropic, gemini, vllm, sglang, openai_compatible.
class LLMInternalSettings(PydanticBaseModel):
    """LLM for internal tasks (extraction, consolidation, retrieval). Env: LLM_INTERNAL__*."""

    provider: str = Field(default="openai")
    model: str = Field(default="gpt-4o-mini")
    base_url: str | None = Field(default=None)
    api_key: str | None = Field(default=None)
    extra_body: dict | None = Field(
        default=None,
        description='Extra JSON merged into chat completion requests, e.g. {"chat_template_kwargs": {"enable_thinking": false}} for vLLM reasoning models without a reasoning parser.',
    )


class LLMEvalSettings(PydanticBaseModel):
    """LLM for evaluation (QA, judge). Env: LLM_EVAL__*. If unset, falls back to LLM_INTERNAL__*."""

    provider: str | None = Field(default=None)
    model: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    api_key: str | None = Field(default=None)
    extra_body: dict | None = Field(default=None)


class ChunkerSettings(PydanticBaseModel):
    """Chunker configuration (semchunk; Hugging Face tokenizer)."""

    tokenizer: str = Field(
        default="google/flan-t5-base",
        description="Hugging Face tokenizer model ID",
    )
    chunk_size: int = Field(
        default=500,
        description="Max tokens per chunk (align with embedding model max input)",
    )
    overlap_percent: float = Field(
        default=0.15,
        description="Overlap ratio 0-1 (e.g. 0.15 = 15%)",
    )


class AuthSettings(PydanticBaseModel):
    """
    API authentication (keys from environment).
    Env vars (with env_nested_delimiter='__'): AUTH__API_KEY, AUTH__ADMIN_API_KEY, AUTH__DEFAULT_TENANT_ID, AUTH__RATE_LIMIT_REQUESTS_PER_MINUTE.
    """

    api_key: str | None = Field(default=None)
    admin_api_key: str | None = Field(default=None)
    default_tenant_id: str = Field(default="default")
    rate_limit_requests_per_minute: int = Field(
        default=0,
        description="Rate limit per tenant (0 = disable). Use higher value for bulk eval (e.g. 600).",
    )


class FeatureFlags(PydanticBaseModel):
    """Feature flags for gradual rollout of improvements.

    All flags default to *True* for new deployments.  Set to *False* to
    revert individual features without a full rollback.
    """

    write_time_facts_enabled: bool = Field(
        default=True, description="Phase 1.3: populate semantic store at write time"
    )
    cached_embeddings_enabled: bool = Field(
        default=True, description="Phase 2.3: Redis embedding cache"
    )
    retrieval_timeouts_enabled: bool = Field(
        default=True, description="Phase 3.1: per-step asyncio.wait_for"
    )
    skip_if_found_cross_group: bool = Field(
        default=True, description="Phase 3.2: cross-group skip on fact hit"
    )
    hnsw_ef_search_tuning: bool = Field(
        default=True, description="Phase 6.1: query-time HNSW tuning"
    )
    constraint_extraction_enabled: bool = Field(
        default=True, description="Cognitive: extract and store latent constraints at write time"
    )
    # Master LLM switch (default true): when true, the internal LLM drives unified
    # extraction, classification, and enrichment; set false for heuristic-only offline mode.
    use_llm_enabled: bool = Field(
        default=True,
        description="Master switch: when true (default), the internal LLM drives extraction, "
        "classification, and enrichment; when false, heuristic-only mode.",
    )
    # --- Improvement Report features (LoCoMo-Plus / Kumiho-inspired) ---
    prospective_indexing_enabled: bool = Field(
        default=False,
        description="Generate forward-looking implications at write time (Kumiho-inspired). "
        "Bridges cue-trigger semantic disconnect for cognitive memory queries. "
        "Off by default: it multiplies the store by roughly the implication count with "
        "LLM-invented records that compete in retrieval against real user statements, "
        "and it had never actually executed before, so 'on' is not the status quo.",
    )
    prospective_index_count: int = Field(
        default=4,
        description="Number of prospective implications to generate per memory.",
    )
    consolidation_scheduler_enabled: bool = Field(
        default=False,
        description="Run the background consolidation sweep, which enqueues any tenant "
        "holding at least the episode quota in un-consolidated records. Without it "
        "consolidation is manual-only: ConsolidationWorker.start_background_worker had no "
        "caller anywhere in the repo and the trigger registry it polled was never "
        "populated, so the documented 6-hour interval and 500-episode quota had never "
        "fired on any deployment — 307 of 549,580 stored records (0.06%) carry a "
        "consolidated marker. Off by default because it is unmeasured: it spends LLM "
        "tokens on the write path, which is already 95.8% LLM-bound, and every other "
        "behaviour change here was defaulted on only by a measured arm. It also assumes a "
        "single API worker — lifespan runs per uvicorn process and the queue is in-memory, "
        "so N workers means N sweeps consolidating the same tenants.",
    )
    consolidation_recurrence_min: int = Field(
        default=1,
        description="Minimum episodes in a cluster before it is worth an LLM gist call — "
        "the recurrence gate. RecMem defers LLM consolidation until an interaction shows "
        "semantic recurrence (~4-5 neighbours at cosine 0.6-0.7) and reports an 87% cut "
        "in memory-construction tokens for it, which matters here because the write path "
        "is 95.8% LLM-bound. Default 1 gates nothing, preserving shipped behaviour: at 2 "
        "a tenant whose episodes never cluster gets no gists at all, and that trade is "
        "unmeasured. Raise it on the fresh-ingest arm. Skipped clusters cost nothing "
        "retrievable — raw episodes stay in episodic memory, and removing that layer is "
        "the single most damaging ablation in the research pass (81.10 -> 51.88).",
    )
    consolidation_detail_recovery_enabled: bool = Field(
        default=False,
        description="Run a second consolidation pass that uses the extracted gist as a "
        "reference to find durable facts the gist omitted. Gist abstraction and detail "
        "recovery are complementary — a summary generalises, which is exactly what drops "
        "the named entities and quantities a later question asks about — and the reported "
        "+5.72 on LoCoMo comes from conditioning recovery *on* the summary rather than "
        "running a second independent extraction. Off by default: it is unmeasured here "
        "and costs roughly one extra LLM call per cluster. Separate from "
        "consolidation_scheduler_enabled so the fresh-ingest arm can attribute the two.",
    )
    graph_results_in_packet: bool = Field(
        default=True,
        description="Let the knowledge-graph prong compete for slots in the memory packet. "
        "On by measurement, after two arms that were off for two different reasons. While "
        "the prong emitted entity neighbourhood profiles, excluding it was worth "
        "0.480 -> 0.513. Resolving entities to episodic text but ranking that text by the "
        "traversal score was worse still (0.4292 vs a 0.4860 baseline): the score is a "
        "constant 0.55-0.85 band, above the median vector cosine, so graph candidates "
        "displaced better-matching episodes regardless of the question. Ranking them by "
        "cosine against the query instead — graph decides candidacy, similarity decides "
        "rank — scores **0.4979, +0.012 over baseline** in isolation (2,387 samples, "
        "frozen corpus, contiguity held off): Cognitive +0.020, single-hop +0.016, "
        "multi-hop +0.016, and adversarial +0.011 rather than the usual refusal trade.",
    )
    graph_pagerank_enabled: bool = Field(
        default=False,
        description="Use Neo4j GDS Personalized PageRank to pick graph candidates instead "
        "of the built-in 2-hop path-count traversal. Off on measured evidence: with GDS "
        "2.13.4 live on the full 2,387-sample frozen corpus, PPR scored 0.5031 against the "
        "traversal's 0.5046 — a 0.0015 gap, under 4 samples, noise — while read latency "
        "went from ~174ms to ~700ms, and the first call in each worker took 2554ms and "
        "blew the 2s step budget. Four to five times the cost for nothing measurable. "
        "Requires the GDS plugin (baked into docker/neo4j.Dockerfile); with the plugin "
        "absent this setting is moot because the projection fails and the traversal runs "
        "anyway. Turn on to re-measure if entity extraction or graph density changes.",
    )
    temporal_contiguity_enabled: bool = Field(
        default=True,
        description="Expand each top vector hit into the turns encoded around it in the same "
        "session. Human recall shows a temporal contiguity effect — retrieving one item "
        "preferentially cues items encoded at nearby positions — and reinstating the encoding "
        "context recovers items otherwise scored as forgotten. Conversation logs make "
        "'adjacent in encoding' exact, so this is an ordered timestamp lookup rather than a new "
        "structure. Aimed at temporal and multi-hop questions, where the answering turn is "
        "often next to the turn that matches the query rather than the match itself.",
    )
    temporal_contiguity_neighbours: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Turns to pull either side of a vector hit when temporal contiguity is on.",
    )
    hyde_retrieval_enabled: bool = Field(
        default=True,
        description="Use Hypothetical Document Embedding (HyDE) for cognitive memory queries.",
    )
    temporal_resolution_enabled: bool = Field(
        default=True,
        description="Resolve relative time references to absolute dates at extraction time.",
    )
    pii_redaction_enabled: bool = Field(
        default=True,
        description="Master switch for PII redaction (regex + model). "
        "Set to false for benchmark evaluation where entity names are critical for scoring.",
    )
    # --- Neuro-Cognitive & ActiveCML Subsystems ---
    somatic_markers_enabled: bool = Field(
        default=True,
        description="Amygdala Somatic Markers: tag memories with affective valence/arousal "
        "and modulate flashbulb retention and state-congruent retrieval.",
    )
    working_memory_context_binding_enabled: bool = Field(
        default=True,
        description="Baddeley Episodic Buffer: bind cross-turn coreference/topic anchors "
        "in Working Memory and expose zero-latency working memory overlay on reads.",
    )
    thalamic_triage_enabled: bool = Field(
        default=False,
        description="Thalamic/Amygdala Dual-Process Triage: when true, fast-paths low-surprise "
        "routine turns through System-1 encoding (<50ms) and reserves synchronous System-2 LLM "
        "extraction for high-surprise/prediction-error turns.",
    )
    thalamic_surprise_threshold: float = Field(
        default=0.45,
        description="Minimum surprise/prediction-error index [0, 1] required to trigger "
        "synchronous System-2 LLM extraction when thalamic_triage_enabled is true.",
    )
    ecphory_reactivation_enabled: bool = Field(
        default=True,
        description="Bjork Dual-Strength Ecphory: allow dormant (SILENT) episodic memories "
        "to be reactivated when a high-specificity retrieval cue (cosine >= 0.75) arrives.",
    )
    reality_monitoring_enabled: bool = Field(
        default=True,
        description="CA1 Comparator & Orbitofrontal Reality Monitoring: detect unverified "
        "query presuppositions and false premises to prevent adversarial hallucination.",
    )
    dmn_theory_of_mind_enabled: bool = Field(
        default=True,
        description="Default Mode Network (mPFC/TPJ) Theory-of-Mind: synthesize psychological "
        "and motivational mentalizing context for cognitive and common-sense queries.",
    )
    multi_hop_recollection_enabled: bool = Field(
        default=True,
        description="Feeling-of-Knowing gated 2nd-hop cortical recollection: expand newly "
        "discovered bridge entities when 1st-pass retrieval leaves multi-hop gaps.",
    )
    intrinsic_memory_enabled: bool = Field(
        default=True,
        description="ActiveCML Intrinsic Memory Controller: synthesize logit_bias, residual-stream "
        "activation steering vectors, canonical KV-prefix blocks, and dynamic LoRA routing.",
    )
    subconscious_recall_enabled: bool = Field(
        default=True,
        description="Continuous Subconscious Associative Recall: decouple decoding from background "
        "token-window/hidden-state resonance, spreading activation gating, and mid-stream KV prefill.",
    )
    dmn_idle_enabled: bool = Field(
        default=True,
        description="Default Mode Network (Idle Mind-Wandering & REM Consolidation): opportunistically "
        "run 3-stage REM distillation, bipartite cross-temporal graph synthesis, prospective 'Aha!' "
        "trigger arming, and evidence-pinned forgetting when the system and tenant are idle.",
    )
    dmn_homeostatic_drives_enabled: bool = Field(
        default=True,
        description="Enable continuous [0.0..1.0] homeostatic drives (epistemic uncertainty, "
        "sleep pressure, goal urgency, social inhibition) for allostatic DMN scheduling.",
    )
    laya_system1_enabled: bool = Field(
        default=False,
        description="Enable Convai Laya non-autoregressive System 1 decision model (~20ms GPU) "
        "for calibrated query routing and CA1 reality-monitoring verification.",
    )
    laya_model_id: str = Field(
        default="convaiinnovations/laya",
        description="HuggingFace model ID for the Laya System 1 decision model.",
    )
    adaptive_episode_budget_enabled: bool = Field(
        default=True,
        description="Adapt episode retrieval budget by query intent (wider for temporal/multi-hop/"
        "common-sense, tighter for focused single-hop/adversarial/cognitive queries).",
    )
    # --- CML v3.0 Whole-Brain Subsystems ---
    sparse_bm25_enabled: bool = Field(
        default=True,
        description="Dentate Gyrus Sparse Pattern Separation: hybrid Postgres tsvector GIN / "
        "SQLite FTS5 lexical search fused with dense pgvector retrieval.",
    )
    hypergraph_ppr_enabled: bool = Field(
        default=True,
        description="Bipartite Cortical Hypergraph + Sub-5ms CA3 Personalized PageRank "
        "spreading activation over N-ary episode engrams.",
    )
    conway_hierarchy_enabled: bool = Field(
        default=True,
        description="Conway 3-Tier Self-Memory System: Proustian cue pointers, session/chapter "
        "gists, and persistent evolving DMN conceptual-self profiles.",
    )
    cross_encoder_enabled: bool = Field(
        default=True,
        description="Prefrontal/Perirhinal Cross-Encoder fine-grained reranking over candidate pool.",
    )
    acc_iterative_loop_enabled: bool = Field(
        default=True,
        description="Anterior Cingulate Cortex (ACC) Feeling-of-Knowing iterative retrieval loop "
        "(up to 2 targeted prefrontal sub-query hops when chain uncertainty is high).",
    )
    neuromodulation_enabled: bool = Field(
        default=True,
        description="Locus Coeruleus (NE) & Acetylcholine (ACh) neuromodulatory gain control "
        "for encoding/retrieval mode switching and adaptive exploration breadth.",
    )
    preplay_simulation_enabled: bool = Field(
        default=True,
        description="Hippocampal Forward Preplay / Counterfactual Simulation (simulate() API "
        "and pre-response cognitive/adversarial constraint verification).",
    )
    procedural_rpe_enabled: bool = Field(
        default=True,
        description="Basal Ganglia & Cerebellar Procedural Skill Playbooks + Dopaminergic "
        "Reward Prediction Error (feedback() API) synaptic weight & labile updates.",
    )
    perirhinal_multimodal_enabled: bool = Field(
        default=True,
        description="Perirhinal Multimodal Sensory Engrams: extract visual/document descriptors "
        "and bind perceptual features into hippocampal hyperedges.",
    )
    windowed_consolidation_enabled: bool = Field(
        default=True,
        description="Windowed Micro-Sleep Episodic Consolidation: extract N-ary hyperedges, "
        "coref-resolved facts, Proustian cues, chapter gists, and DMN profiles across turn windows.",
    )
    windowed_consolidation_turn_size: int = Field(
        default=24,
        ge=4,
        le=80,
        description="Number of conversational turns processed per Windowed Micro-Sleep call.",
    )
    batch_write_system1_fastpath: bool = Field(
        default=True,
        description="Hybrid CLS: keep bulk write_batch System-1 fast (~190 turns/s) and defer "
        "multi-turn LLM extraction to WindowedMicroSleepConsolidator, while live single-turn "
        "/memory/write uses LLM_INTERNAL directly.",
    )
    llm_multi_angle_expansion_enabled: bool = Field(
        default=True,
        description="Stage-1 LLM_INTERNAL multi-angle query reformulation, entity extraction, "
        "and implicit-cue expansion across dense, BM25, and hypergraph pathways.",
    )
    llm_judged_delivery_enabled: bool = Field(
        default=True,
        description="Stage-2 batched LLM_INTERNAL candidate evaluation and reality-monitoring "
        "verdict over the retrieved candidate pool (Kumiho-inspired judged delivery).",
    )


class RerankerSettings(PydanticBaseModel):
    """Reranker weights (tune to reduce recency bias)."""

    recency_weight: float = Field(default=0.1, description="Weight for recency in reranking")
    relevance_weight: float = Field(default=0.5, description="Weight for relevance score")
    confidence_weight: float = Field(default=0.2, description="Weight for confidence")


class RetrievalSettings(PydanticBaseModel):
    """Retrieval tuning knobs."""

    episode_relevance_threshold: float = Field(
        default=0.4,
        description="Min relevance for episodes in context (avoid diluting constraints). "
        "Lowered from 0.5 on measured evidence: episode relevance on a real corpus runs "
        "p10 0.462 / median 0.555, so 0.5 discarded ~25% of retrieved episodes and it, "
        "rather than max_episodes_default, was what limited the section. At 0.4 the cap "
        "binds instead. Frozen-corpus A/B: overall 0.513 -> 0.536, Cognitive +0.075, "
        "multi-hop +0.060, temporal +0.041. Going lower is pointless — 0.3 admits "
        "everything, so it is not a filter at all.",
    )
    max_episodes_when_constraints: int = Field(
        default=18,
        description="Max episodes to show when constraints exist (reduces dilution while preserving recall)",
    )
    max_episodes_default: int = Field(default=22, description="Max episodes when no constraints")
    max_constraint_tokens: int = Field(
        default=400,
        description="Token budget reserved for Active Constraints (ensures constraints are not truncated)",
    )
    default_step_timeout_ms: int = Field(default=800, description="Per-step timeout (ms)")
    total_timeout_ms: int = Field(default=5000, description="Total retrieval budget (ms)")
    graph_timeout_ms: int = Field(default=2000, description="Graph step timeout (ms)")
    fact_timeout_ms: int = Field(default=1000, description="Fact lookup timeout (ms)")
    hnsw_ef_search: int = Field(default=64, description="pgvector HNSW ef_search override")
    cross_encoder_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Cross-Encoder model ID for fine-grained candidate discrimination.",
    )
    cross_encoder_weight: float = Field(
        default=0.42,
        ge=0.0,
        le=1.0,
        description="Blend weight of Cross-Encoder probability in final reranker score.",
    )
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)


class PerformanceSettings(PydanticBaseModel):
    """Write-path thread pool and batching tuning knobs. Env: PERFORMANCE__*.

    All values default to 0 (auto-detect), which selects safe defaults based
    on the host's CPU count.  Override in .env for specific hardware.
    """

    gate_executor_workers: int = Field(
        default=0,
        description="Thread-pool size for write-gate novelty checks. "
        "0 = auto (min(cpu_count, 8)). Lower on small machines to reduce GIL contention.",
    )

    def resolved_gate_workers(self) -> int:
        """Configured worker count, or an auto value capped at 8 when unset (0)."""
        if self.gate_executor_workers > 0:
            return self.gate_executor_workers
        return min(os.cpu_count() or 4, 8)


class IntrinsicSettings(BaseSettings):
    """ActiveCML Multi-Model Intrinsic Memory settings. Env: INTRINSIC__*."""

    default_target_model: str | None = Field(
        default=None,
        description="Optional default target model ID for ActiveCML spec synthesis when caller omits target_model.",
    )
    cache_dir: str = Field(
        default=".cache/cml_intrinsic",
        description="Directory for cold-tier cross-space projectors and distilled LoRA adapters.",
    )
    max_vram_mb: int = Field(
        default=1024,
        ge=64,
        le=65536,
        description="Maximum GPU VRAM budget (MB) for hot-tier KV/steering caches.",
    )
    max_ram_mb: int = Field(
        default=2048,
        ge=128,
        le=65536,
        description="Maximum CPU RAM budget (MB) for warm-tier intrinsic caches.",
    )
    enable_knn_lm: bool = Field(
        default=True,
        description="Enable kNN-LM non-parametric logit interpolation for white-box HF models.",
    )
    knn_lambda: float = Field(
        default=0.22,
        ge=0.0,
        le=1.0,
        description="Base kNN-LM interpolation weight.",
    )
    steering_scale_factor: float = Field(
        default=0.45,
        ge=0.0,
        le=2.0,
        description="Base residual-stream steering scale multiplier.",
    )
    steering_decay_gamma: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Exponential per-step decode decay for activation steering.",
    )
    vllm_lora_routing: bool = Field(
        default=False,
        description="When true, route vLLM HTTP requests to adapter_id via model field.",
    )
    local_hf_model_id: str | None = Field(
        default=None,
        description="Optional HuggingFace CausalLM ID/path for opt-in server-side white-box /memory/generate.",
    )
    allow_in_server_hf_load: bool = Field(
        default=False,
        description="VRAM guardrail: only load in-process HuggingFace CausalLM inside API server when explicitly enabled.",
    )

    model_config = {
        "env_prefix": "INTRINSIC__",
        "extra": "ignore",
    }


class SubconsciousSettings(BaseSettings):
    """Continuous Subconscious Associative Recall settings. Env: SUBCONSCIOUS__*."""

    listener_mode: Literal["token_window", "hidden_state", "hybrid"] = Field(
        default="hybrid",
        description="Signal listener mode for continuous resonance probing.",
    )
    injection_style: Literal["explicit_cue", "latent_steering", "side_channel_only"] = Field(
        default="explicit_cue",
        description="How triggered subconscious memories are injected into generation.",
    )
    probe_stride_tokens: int = Field(
        default=12,
        ge=2,
        le=128,
        description="Token stride between background resonance probes.",
    )
    window_clauses: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Number of trailing clauses retained in the rolling probe window.",
    )
    firing_threshold: float = Field(
        default=0.36,
        ge=0.05,
        le=2.0,
        description="Accumulated spreading activation energy required to fire a recall.",
    )
    noise_floor: float = Field(
        default=0.58,
        ge=0.1,
        le=0.95,
        description="Minimum similarity score below which candidate resonance is suppressed.",
    )
    decay_lambda: float = Field(
        default=0.965,
        ge=0.5,
        le=1.0,
        description="Per-probe exponential decay applied to accumulated activation energy.",
    )
    convergence_bonus: float = Field(
        default=0.14,
        ge=0.0,
        le=1.0,
        description="Bonus activation added when multiple independent pathways converge.",
    )
    refractory_tokens: int = Field(
        default=80,
        ge=8,
        le=1024,
        description="Minimum tokens between consecutive subconscious recall injections.",
    )
    initial_warmup_tokens: int = Field(
        default=16,
        ge=0,
        le=512,
        description="Initial decoded token warmup before subconscious firing is allowed.",
    )
    max_injections_per_turn: int = Field(
        default=3,
        ge=0,
        le=16,
        description="Maximum number of subconscious injections permitted in a single turn.",
    )
    novelty_max_cosine: float = Field(
        default=0.82,
        ge=0.3,
        le=0.99,
        description="Maximum cosine similarity allowed against already-injected cues.",
    )
    novelty_max_jaccard: float = Field(
        default=0.45,
        ge=0.1,
        le=0.99,
        description="Maximum token Jaccard overlap allowed against already-injected cues.",
    )
    strip_recall_tags: bool = Field(
        default=True,
        description="Strip internal subconscious recall tags from the user-facing response text.",
    )
    resonance_cache_ttl_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=3600.0,
        description="TTL (seconds) for cached per-tenant resonance projections.",
    )

    model_config = {
        "env_prefix": "SUBCONSCIOUS__",
        "extra": "ignore",
    }


class DMNSettings(BaseSettings):
    """Default Mode Network (Idle Mind-Wandering, REM Chaining & Proactive Outreach) settings."""

    idle_quiet_seconds: float = Field(
        default=300.0,
        ge=1.0,
        le=86400.0,
        description="Seconds a tenant must have zero foreground activity before idle DMN activates.",
    )
    poll_interval_seconds: float = Field(
        default=15.0,
        ge=1.0,
        le=3600.0,
        description="Background DMN scheduler poll interval in seconds.",
    )
    max_gpu_utilization_pct: float = Field(
        default=15.0,
        ge=1.0,
        le=100.0,
        description="Maximum local GPU SM utilization (%) permitted to start an opportunistic DMN cycle.",
    )
    min_mem_available_mb: int = Field(
        default=4096,
        ge=128,
        le=262144,
        description="Minimum host MemAvailable (MiB) required before starting a DMN cycle.",
    )
    check_inference_metrics: bool = Field(
        default=True,
        description="Probe local vLLM/SGLang /metrics to confirm zero active/waiting inference requests.",
    )
    cooldown_seconds: float = Field(
        default=300.0,
        ge=5.0,
        le=86400.0,
        description="Minimum cooldown (seconds) between consecutive automatic DMN cycles for a tenant.",
    )
    max_pairs_per_cycle: int = Field(
        default=6,
        ge=1,
        le=32,
        description="Maximum bipartite (recent episode x distant graph node) pairs evaluated per DMN cycle.",
    )
    max_llm_calls_per_cycle: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Hard cap on internal LLM synthesis calls per DMN cycle.",
    )
    max_tokens_per_hour: int = Field(
        default=20000,
        ge=500,
        le=1000000,
        description="Maximum estimated LLM tokens a tenant's background DMN loop may spend per hour.",
    )
    min_synthesis_confidence: float = Field(
        default=0.72,
        ge=0.3,
        le=0.99,
        description="Minimum validated LLM confidence required to persist a DMN synthesis insight.",
    )
    outreach_min_confidence: float = Field(
        default=0.80,
        ge=0.5,
        le=0.99,
        description="Minimum confidence required for a high-urgency insight to enter proactive outreach.",
    )
    max_outreach_per_day: int = Field(
        default=5,
        ge=0,
        le=100,
        description="Maximum proactive outreach alerts enqueued per tenant per 24-hour window.",
    )
    outreach_cooldown_hours: float = Field(
        default=48.0,
        ge=1.0,
        le=720.0,
        description="Hours to suppress duplicate or dismissed proactive outreach topics.",
    )
    prospective_default_max_fires: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Default number of times an armed DMN prospective trigger fires before consumption.",
    )
    prospective_ttl_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Days before an unfired DMN prospective trigger automatically expires.",
    )
    run_rem_consolidation: bool = Field(
        default=True,
        description="Run Stage-1 episodic-to-semantic consolidation before Stage-2 DMN mind-wandering.",
    )
    run_rem_forgetting: bool = Field(
        default=True,
        description="Run Stage-3 evidence-pinned forgetting/compression after DMN mind-wandering.",
    )
    forgetting_grace_days: int = Field(
        default=7,
        ge=0,
        le=365,
        description="Minimum age (days) before consolidated episodic records are eligible for REM pruning.",
    )
    outreach_webhook_url: str | None = Field(
        default=None,
        description="Optional HTTPS webhook URL for pushing high-urgency DMN proactive outreach payloads.",
    )
    outreach_webhook_secret: str | None = Field(
        default=None,
        description="HMAC-SHA256 signing secret for X-CML-Signature headers on outbound DMN webhooks.",
    )
    outreach_webhook_allowed_hosts: list[str] = Field(
        default_factory=list,
        description=(
            "Optional allowlist of hostnames permitted for outbound DMN outreach webhooks. "
            "Loopback hosts (127.0.0.1, localhost, ::1) are permitted only when explicitly "
            "listed here and outreach_webhook_allow_http_dev=True."
        ),
    )
    outreach_webhook_allow_http_dev: bool = Field(
        default=False,
        description=(
            "Allow plain http:// DMN outreach webhooks (development/testing only). "
            "When True, loopback hosts (127.0.0.1, localhost, ::1) are also permitted if "
            "explicitly listed in outreach_webhook_allowed_hosts."
        ),
    )
    drives_enabled: bool = Field(
        default=True,
        description="Enable homeostatic drive controller for targeted DMN effector routing.",
    )
    drive_min_quiet_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=86400.0,
        description="Minimum seconds of foreground quiet required before a high-tension homeostatic drive reflex can wake.",
    )
    drive_activation_threshold: float = Field(
        default=0.65,
        ge=0.1,
        le=0.99,
        description="Schmitt-trigger upper activation threshold [0.1..0.99] waking a targeted homeostatic effector.",
    )
    drive_satiation_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=0.90,
        description="Schmitt-trigger lower satiation target [0.0..0.90] after a homeostatic effector completes.",
    )
    drive_reflex_cooldown_seconds: float = Field(
        default=45.0,
        ge=5.0,
        le=86400.0,
        description="Minimum cooldown in seconds between homeostatic reflex wakeups for a tenant.",
    )
    unconsolidated_full_load_episodes: int = Field(
        default=16,
        ge=2,
        le=500,
        description="Unconsolidated episode delta scaling unconsolidated_load toward 1.0.",
    )
    goal_urgency_rise_half_life_seconds: float = Field(
        default=3600.0,
        ge=60.0,
        le=604800.0,
        description="Half-life in seconds for unprepared open goals to drift goal_urgency upward toward 1.0.",
    )
    epistemic_decay_half_life_seconds: float = Field(
        default=86400.0,
        ge=300.0,
        le=2592000.0,
        description="Half-life in seconds for passive decay of residual epistemic_uncertainty.",
    )
    social_inhibition_half_life_seconds: float = Field(
        default=7200.0,
        ge=60.0,
        le=604800.0,
        description="Half-life in seconds for social_inhibition to decay toward 0.0 during quiet periods.",
    )
    social_inhibition_suppress_threshold: float = Field(
        default=0.85,
        ge=0.3,
        le=1.0,
        description="Social inhibition threshold above which outward proactive outreach is completely suppressed.",
    )
    prewarm_inference_kv_cache: bool = Field(
        default=False,
        description="When True, goal_preparation also issues a 1-token localhost /v1/completions prefill to warm inference server APC KV cache.",
    )

    model_config = {
        "env_prefix": "DMN__",
        "extra": "ignore",
    }


class Settings(BaseSettings):
    """Application settings with nested configuration."""

    app_name: str = Field(default="CognitiveMemoryLayer")
    debug: bool = Field(default=False)
    cors_origins: list[str] | None = Field(
        default=None
    )  # None = use default; ["*"] disables credentials

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    embedding_internal: EmbeddingInternalSettings = Field(default_factory=EmbeddingInternalSettings)
    llm_internal: LLMInternalSettings = Field(default_factory=LLMInternalSettings)
    llm_eval: LLMEvalSettings = Field(default_factory=LLMEvalSettings)
    perirhinal_media_root: str | None = Field(
        default=None,
        description="Directory that local ``media[].path`` files must live under for Perirhinal "
        "descriptor extraction. Relative paths are resolved against it. Defaults to the current "
        "working directory; paths outside the root are ignored to prevent local file disclosure.",
    )
    auth: AuthSettings = Field(default_factory=AuthSettings)
    chunker: ChunkerSettings = Field(default_factory=ChunkerSettings)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)
    intrinsic: IntrinsicSettings = Field(default_factory=IntrinsicSettings)
    subconscious: SubconsciousSettings = Field(default_factory=SubconsciousSettings)
    dmn: DMNSettings = Field(default_factory=DMNSettings)

    model_config = {
        "env_file": ".env",
        "env_nested_delimiter": "__",
        "extra": "ignore",  # allow .env to contain CML_* and other vars for tests/examples
    }


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings.

    The result is cached via ``@lru_cache`` for the process lifetime.
    **Testing note (LOW-01):** call ``get_settings.cache_clear()`` after
    overriding environment variables via ``monkeypatch`` to pick up new
    values. An autouse fixture in ``tests/conftest.py`` does this
    automatically after each test.
    """
    return Settings()


def get_embedding_dimensions() -> int:
    """Return the configured embedding dimension (EMBEDDING_INTERNAL__DIMENSIONS), or 768.

    The `or 768` is load-bearing, not defensiveness: the field is typed `int | None`
    (its own default is 768, but it accepts an explicit None), so this function cannot
    promise `int` without it."""
    return get_settings().embedding_internal.dimensions or 768


def validate_embedding_dimensions() -> None:
    """Validate that the configured embedding dimension matches the DB schema.

    Call this at application startup (e.g. in the lifespan handler) to
    catch mismatches between ``EMBEDDING_INTERNAL__DIMENSIONS`` and the ``Vector(N)``
    column defined in ``MemoryRecordModel`` (MED-04).

    Reads the live settings via ``get_settings()``. It used to accept a ``settings``
    argument and never read it, so a caller validating a *different* Settings object
    silently validated the process-wide one instead.

    Raises ``ValueError`` if the dimensions disagree.
    """
    configured = get_embedding_dimensions()
    try:
        from ..storage.models import MemoryRecordModel

        col = MemoryRecordModel.__table__.columns["embedding"]
        db_dim = getattr(col.type, "dim", None)
        if db_dim is not None and configured != db_dim:
            raise ValueError(
                f"Configured embedding dimensions ({configured}) do not match the "
                f"database Vector column dimension ({db_dim}). Update "
                f"EMBEDDING_INTERNAL__DIMENSIONS or create a new migration."
            )
    except ImportError:
        pass  # storage.models not available (e.g. during setup)
