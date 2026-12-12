"""Unit and parity tests for py-cml v3.4.0 modernization, contracts, and workbench SDK parity."""

from __future__ import annotations

import importlib.util
import inspect
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

import cml
import cml_contracts.models as contracts_models
from cml import (
    AsyncCognitiveMemoryLayer,
    AsyncNamespacedClient,
    CognitiveMemoryLayer,
    EmbeddedConfig,
    ForgetResponse,
    IntrinsicCalibrateRequest,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateRequest,
    IntrinsicGenerateResponse,
    MemoryItem,
    NamespacedClient,
    SessionContextResponse,
    SessionResponse,
    StatsResponse,
    SubconsciousRecallItem,
    UpdateResponse,
)
from cml.config import CMLConfig
from cml.embedded_config import EmbeddedDatabaseConfig, EmbeddedEmbeddingConfig
from cml.models import (
    DashboardEvaluationSummary,
    DashboardFactDetail,
    DashboardFactEvidenceResponse,
    DashboardForgettingPreviewResponse,
    DashboardJobItem,
    DashboardJobsResponse,
    DashboardMemoryLineageResponse,
    DashboardOpsResponse,
    DashboardQualityResponse,
    DashboardReconsolidationSessionsResponse,
    DashboardRetrievalExplainResponse,
    DashboardWriteSimulationResponse,
)

WORKBENCH_SCHEMA_NAMES = [
    "RetrievalExplainAnalysis",
    "RetrievalExplainPlanStep",
    "RetrievalExplainExecutionStep",
    "RetrievalExplainRerankItem",
    "DashboardRetrievalExplainResponse",
    "DashboardWriteSimulationRequest",
    "DashboardWriteSimulationChunk",
    "DashboardWriteSimulationResponse",
    "DashboardFactDetail",
    "DashboardFactEvidenceItem",
    "DashboardFactEvidenceResponse",
    "DashboardLineageMemory",
    "DashboardRelatedJob",
    "DashboardMemoryLineageResponse",
    "DashboardReconsolidationSessionItem",
    "DashboardReconsolidationSessionsResponse",
    "DashboardForgettingPreviewRequest",
    "DashboardForgettingPreviewItem",
    "DashboardForgettingPreviewResponse",
    "DashboardQualityIssue",
    "DashboardQualityResponse",
    "DashboardWindowConsolidateRequest",
    "DashboardSimulateRequest",
    "DashboardFeedbackRequest",
    "DashboardOpsMetric",
    "DashboardOpsResponse",
    "DashboardEvaluationArtifact",
    "DashboardEvaluationSummary",
]


def test_version_and_hatch_build_340(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cml.__version__ and hatch_build.get_version() both report 3.4.0."""
    assert cml.__version__ == "3.4.0"

    repo_root = Path(__file__).resolve().parents[4]
    hatch_path = repo_root / "hatch_build.py"
    assert hatch_path.is_file()
    monkeypatch.delenv("VERSION", raising=False)
    spec = importlib.util.spec_from_file_location("_hatch_build_v34_check", hatch_path)
    assert spec is not None and spec.loader is not None
    hatch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hatch_mod)
    assert hatch_mod.get_version(repo_root) == "3.4.0"


def test_workbench_schemas_relocated_and_top_level_exports() -> None:
    """All 28 workbench schemas are identical classes in src.api.schemas and cml_contracts.models."""
    import cml.models as sdk_models

    schemas_path = Path(__file__).resolve().parents[4] / "src" / "api" / "schemas.py"
    assert schemas_path.is_file()
    spec = importlib.util.spec_from_file_location("_server_schemas_v34_check", schemas_path)
    assert spec is not None and spec.loader is not None
    server_schemas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_schemas)

    assert len(WORKBENCH_SCHEMA_NAMES) == 28
    for name in WORKBENCH_SCHEMA_NAMES:
        canonical = getattr(contracts_models, name)
        assert getattr(server_schemas, name) is canonical
        assert getattr(sdk_models, name) is canonical
        assert name in server_schemas.__all__
        assert name in sdk_models.__all__

    # Verify all new top-level cml exports
    expected_top_level = [
        ("ForgetResponse", ForgetResponse),
        ("IntrinsicCalibrateRequest", IntrinsicCalibrateRequest),
        ("IntrinsicCalibrateResponse", IntrinsicCalibrateResponse),
        ("IntrinsicGenerateRequest", IntrinsicGenerateRequest),
        ("IntrinsicGenerateResponse", IntrinsicGenerateResponse),
        ("MemoryItem", MemoryItem),
        ("SessionContextResponse", SessionContextResponse),
        ("SessionResponse", SessionResponse),
        ("StatsResponse", StatsResponse),
        ("SubconsciousRecallItem", SubconsciousRecallItem),
        ("UpdateResponse", UpdateResponse),
    ]
    for sym_name, sym_obj in expected_top_level:
        assert getattr(cml, sym_name) is sym_obj
        assert sym_name in cml.__all__


def test_embedded_config_convenience_kwargs() -> None:
    """EmbeddedConfig accepts db_path and embedding_provider convenience kwargs."""
    cfg_custom = EmbeddedConfig(db_path="/tmp/custom.db", embedding_provider="mock")
    assert cfg_custom.database.database_url == "sqlite+aiosqlite:////tmp/custom.db"
    assert cfg_custom.embedding.provider == "mock"

    cfg_mem = EmbeddedConfig(db_path=":memory:")
    assert cfg_mem.database.database_url == "sqlite+aiosqlite:///:memory:"

    cfg_url = EmbeddedConfig(db_path="sqlite+aiosqlite:///explicit_scheme.db")
    assert cfg_url.database.database_url == "sqlite+aiosqlite:///explicit_scheme.db"

    # Merges with explicit dict/object without overwriting explicit database_url or provider
    cfg_merge_dict = EmbeddedConfig(
        db_path="/tmp/ignored.db",
        database={"database_url": "sqlite+aiosqlite:///kept.db", "neo4j_user": "custom"},
        embedding_provider="mock",
        embedding={"provider": "openai", "dimensions": 1536},
    )
    assert cfg_merge_dict.database.database_url == "sqlite+aiosqlite:///kept.db"
    assert cfg_merge_dict.database.neo4j_user == "custom"
    assert cfg_merge_dict.embedding.provider == "openai"
    assert cfg_merge_dict.embedding.dimensions == 1536

    cfg_merge_partial_dict = EmbeddedConfig(
        db_path="/tmp/merged.db",
        database={"neo4j_user": "neo"},
        embedding_provider="mock",
        embedding={"dimensions": 384},
    )
    assert cfg_merge_partial_dict.database.database_url == "sqlite+aiosqlite:////tmp/merged.db"
    assert cfg_merge_partial_dict.database.neo4j_user == "neo"
    assert cfg_merge_partial_dict.embedding.provider == "mock"
    assert cfg_merge_partial_dict.embedding.dimensions == 384

    # Object instances respect model_fields_set
    db_obj_default = EmbeddedDatabaseConfig(neo4j_user="u1")
    emb_obj_default = EmbeddedEmbeddingConfig(dimensions=512)
    cfg_merge_obj = EmbeddedConfig(
        db_path="/tmp/obj.db",
        database=db_obj_default,
        embedding_provider="mock",
        embedding=emb_obj_default,
    )
    assert cfg_merge_obj.database.database_url == "sqlite+aiosqlite:////tmp/obj.db"
    assert cfg_merge_obj.database.neo4j_user == "u1"
    assert cfg_merge_obj.embedding.provider == "mock"
    assert cfg_merge_obj.embedding.dimensions == 512

    db_obj_explicit = EmbeddedDatabaseConfig(database_url="sqlite+aiosqlite:///explicit_obj.db")
    emb_obj_explicit = EmbeddedEmbeddingConfig(provider="local")
    cfg_preserve_obj = EmbeddedConfig(
        db_path="/tmp/ignored_obj.db",
        database=db_obj_explicit,
        embedding_provider="mock",
        embedding=emb_obj_explicit,
    )
    assert cfg_preserve_obj.database.database_url == "sqlite+aiosqlite:///explicit_obj.db"
    assert cfg_preserve_obj.embedding.provider == "local"


def test_sync_async_full_signature_parity() -> None:
    """CognitiveMemoryLayer and AsyncCognitiveMemoryLayer share 100% method & parameter parity."""
    sync_methods = {
        name
        for name, _ in inspect.getmembers(CognitiveMemoryLayer, callable)
        if not name.startswith("_")
    }
    async_methods = {
        name
        for name, _ in inspect.getmembers(AsyncCognitiveMemoryLayer, callable)
        if not name.startswith("_")
    }
    assert sync_methods == async_methods

    for name in sorted(sync_methods):
        sync_sig = inspect.signature(getattr(CognitiveMemoryLayer, name))
        async_sig = inspect.signature(getattr(AsyncCognitiveMemoryLayer, name))
        sync_params = [(p.name, p.kind, p.default) for p in sync_sig.parameters.values()]
        async_params = [(p.name, p.kind, p.default) for p in async_sig.parameters.values()]
        assert sync_params == async_params, f"Parameter mismatch on {name}"

    ns_sync = {
        name
        for name, _ in inspect.getmembers(NamespacedClient, callable)
        if not name.startswith("_")
    }
    ns_async = {
        name
        for name, _ in inspect.getmembers(AsyncNamespacedClient, callable)
        if not name.startswith("_")
    }
    assert ns_sync == ns_async


def _workbench_mock_cases() -> list[
    tuple[str, str, str, tuple[Any, ...], dict[str, Any], Any, type[Any]]
]:
    """Return (method, http_method, path, args, kwargs, mock_response, expected_type) for all 17 endpoints."""
    mem_id = uuid4()
    job_id = uuid4()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    now_iso = now.isoformat()

    memory_detail_payload = {
        "id": str(mem_id),
        "tenant_id": "test-tenant",
        "type": "episodic_event",
        "status": "active",
        "text": "User works in Zurich",
    }

    return [
        (
            "dashboard_memory_lineage",
            "GET",
            f"/dashboard/memories/{mem_id}/lineage",
            (mem_id,),
            {},
            {"memory": memory_detail_payload, "lifecycle_flags": ["active"]},
            DashboardMemoryLineageResponse,
        ),
        (
            "dashboard_fact_detail",
            "GET",
            "/dashboard/facts/fact-1",
            ("fact-1",),
            {},
            {
                "id": "fact-1",
                "tenant_id": "test-tenant",
                "category": "location",
                "key": "user:city",
                "subject": "user",
                "predicate": "lives_in",
                "value": "Zurich",
                "value_type": "string",
                "confidence": 0.9,
                "evidence_count": 1,
                "is_current": True,
                "version": 1,
            },
            DashboardFactDetail,
        ),
        (
            "dashboard_fact_evidence",
            "GET",
            "/dashboard/facts/fact-1/evidence",
            ("fact-1",),
            {},
            {
                "fact_id": "fact-1",
                "evidence": [
                    {
                        "id": str(mem_id),
                        "text": "User lives in Zurich",
                        "type": "episodic_event",
                        "status": "active",
                        "confidence": 0.9,
                    }
                ],
                "missing_evidence_ids": [],
            },
            DashboardFactEvidenceResponse,
        ),
        (
            "dashboard_export_facts",
            "GET",
            "/dashboard/facts/export",
            (),
            {"tenant_id": "t-export"},
            [{"id": "fact-1", "key": "user:city", "value": "Zurich"}],
            list,
        ),
        (
            "explain_retrieval",
            "POST",
            "/dashboard/retrieval/explain",
            ("where does user live?",),
            {"max_results": 5, "format": "packet"},
            {
                "query": "where does user live?",
                "analysis": {"intent": "fact_lookup", "confidence": 0.95},
                "total_count": 0,
                "elapsed_ms": 4.2,
            },
            DashboardRetrievalExplainResponse,
        ),
        (
            "simulate_write",
            "POST",
            "/dashboard/write/simulate",
            ("User moved to Berlin",),
            {"compare_extractors": True, "namespace": "ns1"},
            {
                "tenant_id": "test-tenant",
                "chunks": [
                    {
                        "chunk_id": "c1",
                        "text": "User moved to Berlin",
                        "chunk_type": "fact",
                        "write_decision": "store",
                        "would_store": True,
                    }
                ],
                "summary": {"stored": 1},
            },
            DashboardWriteSimulationResponse,
        ),
        (
            "preview_forgetting",
            "POST",
            "/dashboard/forgetting/preview",
            (),
            {"user_id": "u1", "max_memories": 100},
            {
                "tenant_id": "test-tenant",
                "user_id": "u1",
                "scanned_count": 10,
                "duplicates_found": 1,
                "operations_planned": 2,
                "items": [],
                "summary": {"keep": 8, "archive": 2},
            },
            DashboardForgettingPreviewResponse,
        ),
        (
            "get_reconsolidation_sessions",
            "GET",
            "/dashboard/reconsolidation/sessions",
            (),
            {"tenant_id": "t-rec"},
            {
                "items": [
                    {
                        "session_id": "s1",
                        "tenant_id": "t-rec",
                        "scope_id": "default",
                        "turn_id": "turn-1",
                    }
                ],
                "total": 1,
            },
            DashboardReconsolidationSessionsResponse,
        ),
        (
            "dashboard_quality_overview",
            "GET",
            "/dashboard/quality/overview",
            (),
            {"tenant_id": "t-qual"},
            {
                "tenant_id": "t-qual",
                "generated_at": now_iso,
                "issues": [{"label": "orphans", "count": 0}],
                "labile_sessions": 0,
            },
            DashboardQualityResponse,
        ),
        (
            "dashboard_ops_metrics",
            "GET",
            "/dashboard/ops/metrics",
            (),
            {},
            {
                "generated_at": now_iso,
                "highlights": {"qps": 12.5},
                "metrics": [{"name": "cml_requests_total", "value": 42}],
            },
            DashboardOpsResponse,
        ),
        (
            "dashboard_evaluation_summary",
            "GET",
            "/dashboard/evaluation/summary",
            (),
            {},
            {
                "generated_at": now_iso,
                "readiness": {"ready": True},
                "artifacts": [
                    {"name": "summary.json", "path": "/tmp/summary.json", "kind": "json"}
                ],
            },
            DashboardEvaluationSummary,
        ),
        (
            "get_job",
            "GET",
            f"/dashboard/jobs/{job_id}",
            (job_id,),
            {},
            {
                "id": str(job_id),
                "job_type": "consolidate",
                "tenant_id": "test-tenant",
                "status": "completed",
            },
            DashboardJobItem,
        ),
        (
            "get_consolidation_runs",
            "GET",
            "/dashboard/consolidation/runs",
            (),
            {"tenant_id": "t-runs", "limit": 20},
            {"items": [], "total": 0},
            DashboardJobsResponse,
        ),
        (
            "get_reconsolidation_runs",
            "GET",
            "/dashboard/reconsolidation/runs",
            (),
            {"tenant_id": "t-runs", "limit": 15},
            {"items": [], "total": 0},
            DashboardJobsResponse,
        ),
        (
            "admin_consolidate_windowed",
            "POST",
            "/dashboard/consolidate_windowed",
            (),
            {"session_id": "sess-1", "max_episodes": 100, "use_llm": False},
            {"status": "completed", "tenant_id": "test-tenant", "windows_processed": 2},
            dict,
        ),
        (
            "admin_simulate",
            "POST",
            "/dashboard/simulate",
            ("deploy on friday",),
            {"max_results": 8, "context_filter": ["ops"]},
            {"tenant_id": "test-tenant", "compatible": False, "risk_score": 0.8},
            dict,
        ),
        (
            "admin_feedback",
            "POST",
            "/dashboard/feedback",
            (0.9,),
            {"expected_reward": 0.5, "query": "deploy", "memory_ids": ["m1"]},
            {"tenant_id": "test-tenant", "rpe_delta": 0.4},
            dict,
        ),
    ]


def test_sync_workbench_endpoints(cml_config: CMLConfig) -> None:
    """All 17 new workbench/admin methods call expected endpoints with use_admin_key=True."""
    cases = _workbench_mock_cases()
    assert len(cases) == 17

    client = CognitiveMemoryLayer(config=cml_config)
    for method_name, http_method, path, args, kwargs, mock_payload, expected_type in cases:
        mock_req = MagicMock(return_value=mock_payload)
        client._transport.request = mock_req  # type: ignore[method-assign]

        result = getattr(client, method_name)(*args, **kwargs)
        assert isinstance(result, expected_type), f"{method_name} returned {type(result)}"
        mock_req.assert_called_once()
        call_args, call_kwargs = mock_req.call_args
        assert call_args == (http_method, path)
        assert call_kwargs["use_admin_key"] is True

    # Spot-check request bodies and query params
    client._transport.request = MagicMock(return_value=cases[4][5])  # type: ignore[method-assign]
    client.explain_retrieval("q", max_results=7, format="llm_context")
    assert client._transport.request.call_args[1]["json"] == {
        "tenant_id": cml_config.tenant_id,
        "query": "q",
        "max_results": 7,
        "format": "llm_context",
    }

    client._transport.request = MagicMock(return_value=cases[12][5])  # type: ignore[method-assign]
    client.get_consolidation_runs(tenant_id="t1", limit=25)
    assert client._transport.request.call_args[1]["params"] == {"tenant_id": "t1", "limit": 25}

    client._transport.request = MagicMock(return_value=cases[16][5])  # type: ignore[method-assign]
    client.admin_feedback(0.8, query="q", memory_ids=["m1"], session_id="s1")
    assert client._transport.request.call_args[1]["json"] == {
        "tenant_id": cml_config.tenant_id,
        "outcome_reward": 0.8,
        "expected_reward": 0.5,
        "query": "q",
        "memory_ids": ["m1"],
        "session_id": "s1",
    }


@pytest.mark.asyncio
async def test_async_workbench_endpoints(cml_config: CMLConfig) -> None:
    """All 17 new async workbench/admin methods call expected endpoints with use_admin_key=True."""
    cases = _workbench_mock_cases()
    assert len(cases) == 17

    client = AsyncCognitiveMemoryLayer(config=cml_config)
    for method_name, http_method, path, args, kwargs, mock_payload, expected_type in cases:
        mock_req = AsyncMock(return_value=mock_payload)
        client._transport.request = mock_req  # type: ignore[method-assign]

        result = await getattr(client, method_name)(*args, **kwargs)
        assert isinstance(result, expected_type), f"async {method_name} returned {type(result)}"
        mock_req.assert_awaited_once()
        call_args, call_kwargs = mock_req.call_args
        assert call_args == (http_method, path)
        assert call_kwargs["use_admin_key"] is True
