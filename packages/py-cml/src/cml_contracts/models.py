"""Shared API-contract Pydantic models for the CognitiveMemoryLayer API.

Single source of truth imported by both the server (``src``) and the SDK
(``cml``). Class bodies are relocated verbatim from ``src/api/schemas.py``
(the canonical definitions) so the server and SDK can never drift.

Depends only on ``pydantic`` and the shared ``cml_contracts.enums``.
"""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .enums import MemoryType


class MemoryItem(BaseModel):
    """A single memory item."""

    id: UUID
    text: str
    type: str
    confidence: float
    relevance: float
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionContextResponse(BaseModel):
    """Full session context for LLM injection."""

    session_id: str
    messages: list[MemoryItem] = Field(default_factory=list)
    tool_results: list[MemoryItem] = Field(default_factory=list)
    scratch_pad: list[MemoryItem] = Field(default_factory=list)
    context_string: str = ""


class ForgetResponse(BaseModel):
    """Response from forget operation."""

    success: bool
    affected_count: int
    message: str = ""


class DashboardOverview(BaseModel):
    """Comprehensive dashboard overview stats."""

    total_memories: int = 0
    active_memories: int = 0
    silent_memories: int = 0
    compressed_memories: int = 0
    archived_memories: int = 0
    deleted_memories: int = 0
    labile_memories: int = 0
    by_type: dict[str, int] = Field(default_factory=dict)
    by_status: dict[str, int] = Field(default_factory=dict)
    avg_confidence: float = 0.0
    avg_importance: float = 0.0
    avg_access_count: float = 0.0
    avg_decay_rate: float = 0.0
    oldest_memory: datetime | None = None
    newest_memory: datetime | None = None
    estimated_size_mb: float = 0.0
    total_semantic_facts: int = 0
    current_semantic_facts: int = 0
    facts_by_category: dict[str, int] = Field(default_factory=dict)
    avg_fact_confidence: float = 0.0
    avg_evidence_count: float = 0.0


class DashboardMemoryListItem(BaseModel):
    """Memory item for dashboard list view."""

    id: UUID
    tenant_id: str
    agent_id: str | None = None
    type: str
    status: str
    text: str
    key: str | None = None
    namespace: str | None = None
    context_tags: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    importance: float = 0.5
    access_count: int = 0
    decay_rate: float = 0.01
    labile: bool = False
    version: int = 1
    timestamp: datetime | None = None
    written_at: datetime | None = None


class DashboardMemoryListResponse(BaseModel):
    """Paginated memory list response."""

    items: list[DashboardMemoryListItem]
    total: int
    page: int
    per_page: int
    total_pages: int


class DashboardMemoryDetail(BaseModel):
    """Full memory detail for dashboard."""

    id: UUID
    tenant_id: str
    agent_id: str | None = None
    type: str
    status: str
    text: str
    key: str | None = None
    namespace: str | None = None
    context_tags: list[str] = Field(default_factory=list)
    source_session_id: str | None = None
    entities: Any = None
    relations: Any = None
    metadata: Any = None
    confidence: float = 0.5
    importance: float = 0.5
    access_count: int = 0
    last_accessed_at: datetime | None = None
    decay_rate: float = 0.01
    labile: bool = False
    provenance: Any = None
    version: int = 1
    supersedes_id: UUID | None = None
    content_hash: str | None = None
    timestamp: datetime | None = None
    written_at: datetime | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None


class TimelinePoint(BaseModel):
    """Single data point in a timeline."""

    date: str
    count: int


class DashboardTimelineResponse(BaseModel):
    """Timeline data for charts."""

    points: list[TimelinePoint]
    total: int


class ComponentStatus(BaseModel):
    """Health status for a single component."""

    name: str
    status: str  # "ok", "error", "degraded", "unknown"
    latency_ms: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class DashboardComponentsResponse(BaseModel):
    """Component health report."""

    components: list[ComponentStatus]


class TenantInfo(BaseModel):
    """Tenant summary info."""

    tenant_id: str
    memory_count: int = 0
    active_memory_count: int = 0
    fact_count: int = 0
    last_memory_at: datetime | None = None


class DashboardTenantsResponse(BaseModel):
    """List of tenants."""

    tenants: list[TenantInfo]


class SessionInfo(BaseModel):
    """Session info from Redis + DB."""

    session_id: str
    tenant_id: str | None = None
    created_at: datetime | None = None
    expires_at: datetime | None = None
    ttl_seconds: int = -1
    memory_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DashboardSessionsResponse(BaseModel):
    """Sessions list."""

    sessions: list[SessionInfo]
    total_active: int = 0
    total_memories_with_session: int = 0


class RateLimitEntry(BaseModel):
    """A single rate limit bucket."""

    key_type: str  # "apikey" or "ip"
    identifier: str  # masked
    current_count: int = 0
    limit: int = 60
    ttl_seconds: int = -1
    utilization_pct: float = 0.0


class DashboardRateLimitsResponse(BaseModel):
    """Rate limit entries."""

    entries: list[RateLimitEntry]
    configured_rpm: int = 60


class HourlyRequestCount(BaseModel):
    """Hourly request count."""

    hour: str  # ISO format
    count: int


class RequestStatsResponse(BaseModel):
    """Request stats over time."""

    points: list[HourlyRequestCount]
    total_last_24h: int = 0


class GraphNodeInfo(BaseModel):
    """Graph node for rendering."""

    id: str
    entity: str
    entity_type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdgeInfo(BaseModel):
    """Graph edge for rendering."""

    source: str
    target: str
    predicate: str
    confidence: float = 0.0
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphStatsResponse(BaseModel):
    """Graph statistics."""

    total_nodes: int = 0
    total_edges: int = 0
    entity_types: dict[str, int] = Field(default_factory=dict)
    tenants_with_graph: list[str] = Field(default_factory=list)


class GraphExploreResponse(BaseModel):
    """Graph exploration result."""

    nodes: list[GraphNodeInfo] = Field(default_factory=list)
    edges: list[GraphEdgeInfo] = Field(default_factory=list)
    center_entity: str | None = None


class GraphSearchResult(BaseModel):
    """Entity search result."""

    entity: str
    entity_type: str
    tenant_id: str
    scope_id: str


class GraphSearchResponse(BaseModel):
    """Graph search results."""

    results: list[GraphSearchResult] = Field(default_factory=list)


class GraphNeo4jConfigResponse(BaseModel):
    """Neo4j connection config for browser (neovis.js). Admin-only."""

    server_url: str
    server_user: str
    server_password: str


class ConfigItem(BaseModel):
    """A single config setting."""

    key: str
    value: Any = None
    default_value: Any = None
    is_secret: bool = False
    is_editable: bool = False
    source: str = "default"  # "default", "env", "override"
    description: str = ""
    requires_restart: bool = True
    is_required: bool = False
    env_var: str = ""
    options: list[str] | None = None  # If set, UI shows dropdown with these values


class ConfigSection(BaseModel):
    """A group of config settings."""

    name: str
    items: list[ConfigItem] = Field(default_factory=list)


class DashboardConfigResponse(BaseModel):
    """Full config snapshot."""

    sections: list[ConfigSection] = Field(default_factory=list)


class TenantLabileInfo(BaseModel):
    """Labile state info per tenant."""

    tenant_id: str
    redis_scope_count: int = 0
    redis_session_count: int = 0
    redis_memory_count: int = 0


class DashboardLabileResponse(BaseModel):
    """Labile state overview."""

    tenants: list[TenantLabileInfo] = Field(default_factory=list)
    total_redis_scopes: int = 0
    total_redis_sessions: int = 0
    total_redis_memories: int = 0


class RetrievalResultItem(BaseModel):
    """A single retrieval result with score."""

    id: UUID
    text: str
    type: str
    confidence: float
    relevance_score: float
    retrieval_source: str = ""
    timestamp: datetime | None = None
    supersedes_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DashboardRetrievalResponse(BaseModel):
    """Retrieval test results."""

    query: str
    results: list[RetrievalResultItem] = Field(default_factory=list)
    llm_context: str | None = None
    total_count: int = 0
    elapsed_ms: float = 0.0


class DashboardJobItem(BaseModel):
    """A single job history entry."""

    id: UUID
    job_type: str
    tenant_id: str
    user_id: str | None = None
    dry_run: bool = False
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = None


class DashboardJobsResponse(BaseModel):
    """Paginated job list."""

    items: list[DashboardJobItem]
    total: int


class DashboardConsolidateRequest(BaseModel):
    """Request to trigger consolidation."""

    tenant_id: str
    user_id: str | None = None


class DashboardForgetRequest(BaseModel):
    """Request to trigger forgetting."""

    tenant_id: str
    user_id: str | None = None
    dry_run: bool = True
    max_memories: int = 5000


class DashboardReconsolidateRequest(BaseModel):
    """Request to trigger reconsolidation (release all labile state for tenant)."""

    tenant_id: str
    user_id: str | None = None


class ConfigUpdateRequest(BaseModel):
    """Request to update config settings."""

    updates: dict[str, Any] = Field(default_factory=dict)


class BulkActionRequest(BaseModel):
    """Request for bulk memory actions."""

    memory_ids: list[UUID]
    action: Literal["archive", "silence", "delete"]


class WriteMemoryRequest(BaseModel):
    """Request to store a memory. Holistic: tenant-only."""

    content: str = Field(..., min_length=1, max_length=100_000)
    context_tags: list[str] | None = None
    session_id: str | None = None
    memory_type: MemoryType | None = None
    namespace: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    turn_id: str | None = None
    agent_id: str | None = None
    timestamp: datetime | None = None  # Optional event timestamp (defaults to now)
    media: list[dict[str, Any]] | None = None  # Optional Perirhinal multimodal attachments


class CreateSessionRequest(BaseModel):
    """Request to create a new memory session."""

    name: str | None = None
    ttl_hours: int | None = 24
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateSessionResponse(BaseModel):
    """Response from session creation."""

    session_id: str
    created_at: datetime
    expires_at: datetime | None = None


class WriteMemoryResponse(BaseModel):
    """Response from write operation."""

    success: bool
    memory_id: UUID | None = None
    chunks_created: int = 0
    message: str = ""
    # Eval mode (when X-Eval-Mode: true): outcome and reason from write gate
    eval_outcome: Literal["stored", "skipped"] | None = None
    eval_reason: str | None = None


class ReadMemoryResponse(BaseModel):
    """Response from read operation."""

    query: str
    memories: list[MemoryItem]
    facts: list[MemoryItem] = Field(default_factory=list)
    preferences: list[MemoryItem] = Field(default_factory=list)
    episodes: list[MemoryItem] = Field(default_factory=list)
    constraints: list[MemoryItem] = Field(default_factory=list)
    llm_context: str | None = None
    retrieval_meta: dict | None = None
    # Whether retrieval found anything worth answering from, scored from the packet's own
    # relevance distribution. Separate from retrieval_meta, which reports whether the
    # prongs *ran*, not whether they found anything.
    sufficiency: dict | None = None
    # Both were computed on every read and reached no caller: open_questions is rendered
    # by neither markdown nor JSON, and warnings only survive in markdown when budget is
    # left over. A conflict the packet detected is worth more to the caller than to a
    # renderer that may silently drop it.
    open_questions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    total_count: int
    elapsed_ms: float


class ProcessTurnRequest(BaseModel):
    """Request to process a conversation turn with seamless memory (auto-retrieve + optional auto-store)."""

    user_message: str
    assistant_response: str | None = None
    session_id: str | None = None
    max_context_tokens: int = 1500
    timestamp: datetime | None = None  # Optional event timestamp for the turn (defaults to now)
    user_timezone: str | None = (
        None  # IANA timezone for retrieval "today"/"yesterday" (e.g. "America/New_York")
    )
    target_model: str | None = Field(
        default=None,
        description="Optional target LLM model ID for ActiveCML intrinsic memory synthesis.",
    )


class ProcessTurnResponse(BaseModel):
    """Response from process_turn: memory context ready to inject into prompt."""

    memory_context: str
    memories_retrieved: int
    memories_stored: int
    reconsolidation_applied: bool = False
    intrinsic_injection: dict[str, Any] | None = None


class UpdateMemoryRequest(BaseModel):
    """Request to update a memory. Holistic: tenant-only."""

    memory_id: UUID
    text: str | None = None
    confidence: float | None = None
    importance: float | None = None
    metadata: dict[str, Any] | None = None
    feedback: str | None = None  # "correct", "incorrect", "outdated"


class UpdateMemoryResponse(BaseModel):
    """Response from update operation."""

    success: bool
    memory_id: UUID
    version: int
    message: str = ""


class ForgetRequest(BaseModel):
    """Request to forget memories. Holistic: tenant-only."""

    memory_ids: list[UUID] | None = None
    query: str | None = None
    before: datetime | None = None
    action: Literal["delete", "archive", "silence"] = "delete"


class MemoryStats(BaseModel):
    """Memory statistics for tenant. Holistic: tenant-only."""

    total_memories: int
    active_memories: int
    silent_memories: int
    archived_memories: int
    by_type: dict[str, int]
    avg_confidence: float
    avg_importance: float
    oldest_memory: datetime | None = None
    newest_memory: datetime | None = None
    estimated_size_mb: float


class DashboardRetrievalRequest(BaseModel):
    """Request to test memory retrieval."""

    tenant_id: str
    query: str
    max_results: int = Field(default=10, le=50)
    context_filter: list[str] | None = None
    memory_types: list[str] | None = None
    format: Literal["packet", "list", "llm_context"] = "list"


# --- Wave 3b: reconciled formerly-drifted models (canonical = SDK's richer shape) ---


class ReadMemoryRequest(BaseModel):
    """Request to retrieve memories. Holistic: tenant-only.

    Reconciled canonical: the response-format field is ``response_format`` with
    input alias ``format`` (populate_by_name), and ``max_results`` carries
    ``ge=1``. The wire input key stays ``format`` (via the alias).
    """

    model_config = ConfigDict(populate_by_name=True)

    query: str
    max_results: int = Field(default=10, ge=1, le=50)
    context_filter: list[str] | None = None
    memory_types: list[MemoryType] | None = None
    since: datetime | None = None
    until: datetime | None = None
    response_format: Literal["packet", "list", "llm_context"] = Field(
        default="packet", alias="format"
    )
    user_timezone: str | None = (
        None  # IANA timezone (e.g. "America/New_York") for "today"/"yesterday"
    )
    namespace: str | None = None
    fast_mode: bool = False
    include_pending: bool = False
    target_model: str | None = Field(
        default=None,
        description="Optional target LLM model ID (e.g. 'Qwen/Qwen3.5-9B', 'gpt-4o', 'claude-sonnet-4-5') for model-specific ActiveCML intrinsic memory synthesis.",
    )


class FactItem(BaseModel):
    """Serialised semantic fact for dashboard display.

    Reconciled canonical: timestamps are ``datetime`` (the SDK's type). Server
    routes pass ISO-8601 strings, which pydantic coerces; the JSON wire output
    (ISO-8601) is unchanged.
    """

    id: str
    tenant_id: str
    category: str
    key: str
    value: str
    confidence: float
    evidence_count: int
    is_current: bool
    version: int
    created_at: datetime | None = None
    updated_at: datetime | None = None


class FactListResponse(BaseModel):
    """List response for semantic facts."""

    items: list[FactItem] = Field(default_factory=list)
    total: int = 0


# --- CML v3.0 Whole-Brain Contracts ---


class WindowConsolidateRequest(BaseModel):
    """Request to run Windowed Micro-Sleep Consolidation on a tenant/session."""

    session_id: str | None = None
    namespace: str | None = None
    max_episodes: int = Field(default=2000, ge=1, le=20_000)
    use_llm: bool | None = None


class WindowConsolidateResponse(BaseModel):
    """Summary metrics from Windowed Micro-Sleep Consolidation."""

    windows_processed: int = 0
    episodes_consolidated: int = 0
    facts_stored: int = 0
    hyperedges_stored: int = 0
    proustian_pointers_stored: int = 0
    chapters_stored: int = 0
    dmn_profiles_updated: int = 0
    procedural_skills: int = 0


class FeedbackRequest(BaseModel):
    """Dopaminergic Reward Prediction Error (RPE) & Procedural feedback payload."""

    outcome_reward: float = Field(..., ge=-1.0, le=1.0)
    expected_reward: float = Field(default=0.5, ge=-1.0, le=1.0)
    query: str | None = None
    memory_ids: list[str] | None = None
    correction_text: str | None = None
    preferred_steps: list[str] | None = None
    session_id: str | None = None


class FeedbackResponse(BaseModel):
    """Result of processing Dopaminergic RPE feedback."""

    rpe_delta: float
    memories_reinforced: int = 0
    memories_marked_labile: int = 0
    hyperedges_modulated: int = 0
    procedural_skill_key: str | None = None
    correction_memory_id: str | None = None


class SimulateRequest(BaseModel):
    """Hippocampal Forward Preplay / Counterfactual Simulation payload."""

    scenario: str = Field(..., min_length=1, max_length=10_000)
    max_results: int = Field(default=12, ge=1, le=50)
    context_filter: list[str] | None = None


class SimulateResponse(BaseModel):
    """Structured verdict from Hippocampal Forward Preplay."""

    scenario: str
    compatible: bool = True
    risk_score: float = 0.0
    violated_constraints: list[str] = Field(default_factory=list)
    predicted_reaction: str = ""
    recommended_adjustment: str = ""
    alerts: list[str] = Field(default_factory=list)
    supporting_memory_ids: list[str] = Field(default_factory=list)


# --- CML v3.1 High-Throughput Batch Contracts ---


class WriteBatchTurn(BaseModel):
    """A single turn within a batch write request."""

    content: str = Field(..., min_length=1, max_length=100_000)
    session_id: str | None = None
    context_tags: list[str] | None = None
    memory_type: str | None = None
    namespace: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    turn_id: str | None = None
    timestamp: datetime | None = None


class WriteBatchRequest(BaseModel):
    """Request to write multiple turns in a single call."""

    turns: list[WriteBatchTurn] = Field(..., min_length=1, max_length=500)


class WriteBatchResponse(BaseModel):
    """Response from batch write operation."""

    success: bool
    turns_processed: int = 0
    chunks_created: int = 0
    message: str = ""
    eval_outcomes: dict[str, int] | None = None
    eval_details: list[dict[str, Any]] | None = None


# --- CML v3.2 Multi-Model ActiveCML Contracts ---


class IntrinsicGenerateRequest(BaseModel):
    """Request for ActiveCML intrinsic memory-augmented LLM generation."""

    prompt: str = Field(..., min_length=1, max_length=100_000)
    query: str | None = None
    target_model: str | None = None
    provider: Literal["auto", "hf_whitebox", "openai_compatible", "anthropic", "gemini"] = "auto"
    system_prompt: str = "You are a helpful assistant with persistent memory."
    session_id: str | None = None
    namespace: str | None = None
    max_results: int = Field(default=10, ge=1, le=50)
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    fast_mode: bool = False
    store_turn: bool = False


class IntrinsicGenerateResponse(BaseModel):
    """Response from ActiveCML intrinsic memory-augmented generation."""

    text: str
    target_model: str
    provider_used: str
    memories_retrieved: int = 0
    selected_depths: list[str] = Field(default_factory=list)
    applied_mechanisms: list[str] = Field(default_factory=list)
    intrinsic_injection: dict[str, Any] | None = None
    elapsed_ms: float = 0.0


class IntrinsicCalibrateRequest(BaseModel):
    """Request to calibrate a CrossSpaceProjector for a target LLM."""

    model_id: str = Field(..., min_length=1)
    embeddings: list[list[float]] | None = None
    hidden_by_layer: dict[str, list[list[float]]] | None = None
    rank: int = Field(default=32, ge=1, le=256)
    reg: float = Field(default=1.0, gt=0.0)


class IntrinsicCalibrateResponse(BaseModel):
    """Response from CrossSpaceProjector calibration."""

    success: bool
    model_id: str
    embed_dim: int
    hidden_dim: int
    layers_calibrated: list[int] = Field(default_factory=list)
    rank: int
    message: str = ""


class DashboardIntrinsicOverviewResponse(BaseModel):
    """Admin dashboard overview of Multi-Model ActiveCML subsystem state."""

    enabled: bool
    default_target_model: str | None = None
    vram_guardrail_allow_hf_load: bool = False
    registered_hf_models: list[str] = Field(default_factory=list)
    calibrated_projectors: list[str] = Field(default_factory=list)
    domain_lora_adapters: dict[str, str] = Field(default_factory=dict)
    cache_stats: dict[str, Any] = Field(default_factory=dict)
    supported_families: list[str] = Field(default_factory=list)
