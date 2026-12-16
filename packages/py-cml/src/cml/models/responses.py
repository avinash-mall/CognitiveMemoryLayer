"""Response models matching CML API responses."""

from __future__ import annotations

from typing import Any, TypedDict

from pydantic import BaseModel, Field

from cml_contracts.enums import MemoryType
from cml_contracts.models import (
    ComponentStatus,
    ConfigItem,
    ConfigSection,
    CreateSessionResponse,
    DashboardComponentsResponse,
    DashboardConfigResponse,
    DashboardEvaluationArtifact,
    DashboardEvaluationSummary,
    DashboardFactDetail,
    DashboardFactEvidenceItem,
    DashboardFactEvidenceResponse,
    DashboardForgettingPreviewItem,
    DashboardForgettingPreviewResponse,
    DashboardIntrinsicOverviewResponse,
    DashboardJobItem,
    DashboardJobsResponse,
    DashboardLabileResponse,
    DashboardLineageMemory,
    DashboardMemoryDetail,
    DashboardMemoryLineageResponse,
    DashboardMemoryListItem,
    DashboardMemoryListResponse,
    DashboardOpsMetric,
    DashboardOpsResponse,
    DashboardOverview,
    DashboardQualityIssue,
    DashboardQualityResponse,
    DashboardRateLimitsResponse,
    DashboardReconsolidationSessionItem,
    DashboardReconsolidationSessionsResponse,
    DashboardRelatedJob,
    DashboardRetrievalExplainResponse,
    DashboardRetrievalResponse,
    DashboardSessionsResponse,
    DashboardTenantsResponse,
    DashboardTimelineResponse,
    DashboardWriteSimulationChunk,
    DashboardWriteSimulationResponse,
    DMNOutreachAckResponse,
    DMNOutreachItem,
    DMNOutreachListResponse,
    DMNRunResponse,
    DMNStatusResponse,
    DMNSynthesizedInsight,
    FactItem,
    FactListResponse,
    FeedbackResponse,
    ForgetResponse,
    GraphEdgeInfo,
    GraphExploreResponse,
    GraphNeo4jConfigResponse,
    GraphNodeInfo,
    GraphSearchResponse,
    GraphSearchResult,
    GraphStatsResponse,
    HomeostaticDriveState,
    HourlyRequestCount,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateResponse,
    LayerSteeringDelta,
    LogitDeltaItem,
    MemoryItem,
    MemoryStats,
    ProcessTurnResponse,
    RateLimitEntry,
    ReadMemoryResponse,
    RequestStatsResponse,
    ResourceProbeSnapshot,
    RetrievalExplainAnalysis,
    RetrievalExplainExecutionStep,
    RetrievalExplainPlanStep,
    RetrievalExplainRerankItem,
    RetrievalResultItem,
    SessionContextResponse,
    SessionInfo,
    SimulateResponse,
    SteeringVerificationArmResult,
    SteeringVerificationResponse,
    SubconsciousRecallItem,
    TenantInfo,
    TenantLabileInfo,
    TimelinePoint,
    UpdateMemoryResponse,
    WindowConsolidateResponse,
    WriteBatchResponse,
    WriteMemoryResponse,
)

__all__ = [
    "ComponentStatus",
    "ConfigItem",
    "ConfigSection",
    "ConsolidationResult",
    "DMNOutreachAckResponse",
    "DMNOutreachItem",
    "DMNOutreachListResponse",
    "DMNRunResponse",
    "DMNStatusResponse",
    "DMNSynthesizedInsight",
    "DashboardComponentsResponse",
    "DashboardConfigResponse",
    "DashboardEvaluationArtifact",
    "DashboardEvaluationSummary",
    "DashboardFactDetail",
    "DashboardFactEvidenceItem",
    "DashboardFactEvidenceResponse",
    "DashboardFactItem",
    "DashboardFactListResponse",
    "DashboardForgettingPreviewItem",
    "DashboardForgettingPreviewResponse",
    "DashboardIntrinsicOverviewResponse",
    "DashboardJobItem",
    "DashboardJobsResponse",
    "DashboardLabileResponse",
    "DashboardLineageMemory",
    "DashboardMemoryDetail",
    "DashboardMemoryLineageResponse",
    "DashboardMemoryListItem",
    "DashboardMemoryListResponse",
    "DashboardOpsMetric",
    "DashboardOpsResponse",
    "DashboardOverview",
    "DashboardQualityIssue",
    "DashboardQualityResponse",
    "DashboardRateLimitsResponse",
    "DashboardReconsolidationSessionItem",
    "DashboardReconsolidationSessionsResponse",
    "DashboardRelatedJob",
    "DashboardRetrievalExplainResponse",
    "DashboardRetrievalResponse",
    "DashboardSessionsResponse",
    "DashboardTenantsResponse",
    "DashboardTimelineResponse",
    "DashboardWriteSimulationChunk",
    "DashboardWriteSimulationResponse",
    "FeedbackResponse",
    "ForgetResponse",
    "ForgettingResult",
    "GraphEdgeInfo",
    "GraphExploreResponse",
    "GraphNeo4jConfigResponse",
    "GraphNodeInfo",
    "GraphSearchResponse",
    "GraphSearchResult",
    "GraphStatsResponse",
    "HealthResponse",
    "HomeostaticDriveState",
    "HourlyRequestCount",
    "IntrinsicCalibrateResponse",
    "IntrinsicGenerateResponse",
    "LayerSteeringDelta",
    "LogitDeltaItem",
    "MemoryItem",
    "RateLimitEntry",
    "ReadResponse",
    "ReconsolidationResult",
    "RequestStatsResponse",
    "ResourceProbeSnapshot",
    "RetrievalExplainAnalysis",
    "RetrievalExplainExecutionStep",
    "RetrievalExplainPlanStep",
    "RetrievalExplainRerankItem",
    "RetrievalResultItem",
    "SessionContextResponse",
    "SessionInfo",
    "SessionResponse",
    "SimulateResponse",
    "StatsResponse",
    "SteeringVerificationArmResult",
    "SteeringVerificationResponse",
    "SubconsciousRecallItem",
    "TenantInfo",
    "TenantLabileInfo",
    "TimelinePoint",
    "TurnResponse",
    "UpdateResponse",
    "WindowConsolidateResponse",
    "WriteBatchResponse",
    "WriteResponse",
]


class ConsolidationResult(TypedDict, total=False):
    """Typed dict for consolidate() result. Server may return additional fields."""

    episodes_sampled: int
    clusters_formed: int
    facts_extracted: int
    gists_extracted: int
    migrations_completed: int


class ForgettingResult(TypedDict, total=False):
    """Typed dict for run_forgetting() result. Server may return additional fields."""

    total_scored: int
    memories_scanned: int
    actions: dict[str, int]
    operations_applied: int
    dry_run: bool


class ReconsolidationResult(TypedDict, total=False):
    """Typed dict for reconsolidate() result. Server may return additional fields."""

    status: str
    tenant_id: str
    sessions_released: int


# Renamed SDK twins of the canonical server contracts, unified in
# ``cml_contracts.models`` (field-identical / value-compatible). Plain twins are
# kept as importable aliases; twins that carried a custom ``__str__`` are thin
# subclasses so that representation is preserved (fields stay single-source).
TurnResponse = ProcessTurnResponse
UpdateResponse = UpdateMemoryResponse
SessionResponse = CreateSessionResponse


class WriteResponse(WriteMemoryResponse):
    """SDK twin of canonical ``WriteMemoryResponse``; preserves the SDK ``__str__``."""

    def __str__(self) -> str:
        return f"WriteResponse(success={self.success}, chunks={self.chunks_created})"


class StatsResponse(MemoryStats):
    """SDK twin of canonical ``MemoryStats``; preserves the SDK ``__str__``."""

    def __str__(self) -> str:
        return (
            f"Memory Stats: {self.total_memories} total "
            f"({self.active_memories} active, {self.silent_memories} silent, "
            f"{self.archived_memories} archived)"
        )


class ReadResponse(ReadMemoryResponse):
    """Response from read operation.

    Field schema is the canonical ``ReadMemoryResponse`` from ``cml_contracts``;
    this SDK subclass adds the convenience ``context`` and ``intrinsic_injection``
    properties and ``__str__`` that SDK callers rely on.
    """

    @property
    def context(self) -> str:
        """Shortcut to get formatted LLM context string."""
        return self.llm_context or ""

    @property
    def intrinsic_injection(self) -> dict[str, Any] | None:
        """Return ActiveCML intrinsic injection payload from retrieval_meta, if present."""
        if not isinstance(self.retrieval_meta, dict):
            return None
        payload = self.retrieval_meta.get("intrinsic_injection")
        return payload if isinstance(payload, dict) else None

    @property
    def synaptic_kv_prefix(self) -> str | None:
        """Return canonical synaptic KV prefix string from intrinsic_injection, if present."""
        val = (self.intrinsic_injection or {}).get("canonical_kv_prefix")
        return str(val) if isinstance(val, str) and val else None

    @property
    def logit_bias(self) -> dict[str, float]:
        """Return token logit_bias map from intrinsic_injection."""
        raw = (self.intrinsic_injection or {}).get("logit_bias")
        return {str(k): float(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    @property
    def anthropic_system_blocks(self) -> list[dict[str, Any]]:
        """Return Anthropic ephemeral-cached system blocks from intrinsic_injection."""
        raw = (self.intrinsic_injection or {}).get("anthropic_system_blocks")
        return [dict(b) for b in raw if isinstance(b, dict)] if isinstance(raw, list) else []

    @property
    def intrinsic_selected_depths(self) -> list[str]:
        """Return selected ActiveCML intrinsic depths from intrinsic_injection."""
        raw = (self.intrinsic_injection or {}).get("selected_depths")
        return [str(d) for d in raw] if isinstance(raw, list) else []

    @property
    def working_memory(self) -> dict[str, Any] | None:
        """Return working-memory payload from retrieval_meta, if present."""
        if not isinstance(self.retrieval_meta, dict):
            return None
        payload = self.retrieval_meta.get("working_memory")
        return payload if isinstance(payload, dict) else None

    @property
    def reality_monitoring(self) -> dict[str, Any] | None:
        """Return CA1 Reality Monitoring payload from retrieval_meta, if present."""
        if not isinstance(self.retrieval_meta, dict):
            return None
        payload = self.retrieval_meta.get("reality_monitoring")
        return payload if isinstance(payload, dict) else None

    @property
    def procedural_skills(self) -> list[str]:
        """Return Basal Ganglia procedural skill identifiers from retrieval_meta."""
        if not isinstance(self.retrieval_meta, dict):
            return []
        raw = self.retrieval_meta.get("procedural_skills")
        if not isinstance(raw, (list, tuple)):
            return []
        return [str(x) for x in raw]

    @property
    def dmn_self_profiles(self) -> list[str]:
        """Return DMN self-profile cues from retrieval_meta."""
        if not isinstance(self.retrieval_meta, dict):
            return []
        raw = self.retrieval_meta.get("dmn_self_profiles")
        if not isinstance(raw, (list, tuple)):
            return []
        return [str(x) for x in raw]

    @property
    def preplay_alerts(self) -> list[str]:
        """Return Hippocampal Forward Preplay alerts from retrieval_meta."""
        if not isinstance(self.retrieval_meta, dict):
            return []
        raw = self.retrieval_meta.get("preplay_alerts")
        if not isinstance(raw, (list, tuple)):
            return []
        return [str(x) for x in raw]

    @property
    def state_transitions(self) -> list[MemoryItem]:
        """Return state-transition memories present in this response."""
        return [m for m in self.memories if m.type == MemoryType.STATE_TRANSITION]

    @property
    def gotchas(self) -> list[MemoryItem]:
        """Return gotcha/trap memories present in this response."""
        return [m for m in self.memories if m.type == MemoryType.GOTCHA]

    def format_invariant_constraints(
        self,
        *,
        header: str = "## Hard Invariant User Constraints (Must Obey)",
    ) -> str:
        """Format constraints and gotchas into a deterministic prompt block."""
        seen_ids: set[Any] = set()
        items: list[MemoryItem] = []
        for item in (*self.constraints, *self.gotchas):
            if item.id in seen_ids:
                continue
            seen_ids.add(item.id)
            items.append(item)
        if not items:
            return ""

        lines = [header]
        for item in items:
            meta = item.metadata or {}
            raw_axis = meta.get("constraint_type") or meta.get("category")
            if isinstance(raw_axis, str) and raw_axis.strip():
                axis_label = raw_axis.strip().replace("_", " ").title()
            elif item.type == MemoryType.GOTCHA:
                axis_label = "Gotcha"
            else:
                axis_label = "Constraint"
            lines.append(f"- [{axis_label}] {item.text}")
        return "\n".join(lines)

    def __str__(self) -> str:
        lines = [f"Query: {self.query} ({self.total_count} results, {self.elapsed_ms:.0f}ms)"]
        for mem in self.memories[:10]:
            text_snippet = mem.text[:80] + "..." if len(mem.text) > 80 else mem.text
            lines.append(f"  [{mem.type}] {text_snippet} (rel={mem.relevance:.2f})")
        return "\n".join(lines)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str | None = None
    components: dict[str, Any] = Field(default_factory=dict)


# SDK twins of the canonical fact models (unified in cml_contracts.models).
DashboardFactItem = FactItem
DashboardFactListResponse = FactListResponse
