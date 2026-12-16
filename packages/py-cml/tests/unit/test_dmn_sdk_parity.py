"""Unit, API, and file-backed SQLite parity tests for Wave 3B DMN endpoints and SDK."""

from __future__ import annotations

import functools
import importlib
import importlib.util
import inspect
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

import cml
import cml.models as sdk_models
import cml.models.requests as sdk_requests
import cml.models.responses as sdk_responses
import cml_contracts
import cml_contracts.models as contracts_models
from cml import (
    AsyncCognitiveMemoryLayer,
    AsyncNamespacedClient,
    CognitiveMemoryLayer,
    DMNEffectorKind,
    DMNOutreachAckRequest,
    DMNOutreachAckResponse,
    DMNOutreachItem,
    DMNOutreachListResponse,
    DMNRunRequest,
    DMNRunResponse,
    DMNStatusResponse,
    DMNSynthesizedInsight,
    EmbeddedCognitiveMemoryLayer,
    EmbeddedConfig,
    HomeostaticDriveState,
    NamespacedClient,
    ResourceProbeSnapshot,
)
from cml.config import CMLConfig
from cml.exceptions import ServerError
from cml.failure_codes import OpFailureCode, classify_failure_code

DMN_MODEL_NAMES = (
    "ResourceProbeSnapshot",
    "HomeostaticDriveState",
    "DMNSynthesizedInsight",
    "DMNRunRequest",
    "DMNRunResponse",
    "DMNStatusResponse",
    "DMNOutreachItem",
    "DMNOutreachListResponse",
    "DMNOutreachAckRequest",
    "DMNOutreachAckResponse",
)

DMN_CLIENT_METHODS = (
    "dmn_status",
    "dmn_drives",
    "dmn_run",
    "dmn_outreach",
    "dmn_ack_outreach",
    "dmn_outreach_stream",
)


def _load_server_schemas_module() -> Any:
    try:
        return importlib.import_module("src.api.schemas")
    except ModuleNotFoundError:
        schemas_path = Path(__file__).resolve().parents[4] / "src" / "api" / "schemas.py"
        assert schemas_path.is_file()
        spec = importlib.util.spec_from_file_location("_server_schemas_dmn_check", schemas_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _sample_drives_payload(tenant_id: str = "test-tenant") -> dict[str, Any]:
    now_iso = datetime(2026, 12, 15, 12, 0, tzinfo=UTC).isoformat()
    return {
        "tenant_id": tenant_id,
        "epistemic_uncertainty": 0.2,
        "unconsolidated_load": 0.45,
        "goal_urgency": 0.72,
        "social_inhibition": 0.1,
        "dominant_drive": "goal_urgency",
        "recommended_effector": "goal_preparation",
        "activation_threshold": 0.65,
        "above_threshold": True,
        "outreach_suppressed": False,
        "effective_outreach_min_confidence": 0.819,
        "unconsolidated_delta": 3,
        "open_goal_count": 2,
        "unaddressed_conflict_count": 1,
        "updated_at": now_iso,
    }


def _sample_status_payload(tenant_id: str = "test-tenant") -> dict[str, Any]:
    now_iso = datetime(2026, 12, 15, 12, 0, tzinfo=UTC).isoformat()
    return {
        "tenant_id": tenant_id,
        "enabled": True,
        "scheduler_running": False,
        "state": "idle",
        "active_foreground_requests": 0,
        "tenant_quiet_seconds": 12.5,
        "quiescent": False,
        "write_seq": 3,
        "last_explored_seq": 1,
        "tokens_used_last_hour": 120,
        "cycles_completed": 1,
        "preemptions_count": 0,
        "armed_triggers_count": 1,
        "pending_outreach_count": 1,
        "last_cycle_at": now_iso,
        "resource_probe": {
            "mem_available_mb": 8192.0,
            "cpu_load_ratio": 0.15,
            "has_local_gpu": False,
            "eligible": True,
        },
    }


def _sample_run_payload(tenant_id: str = "test-tenant") -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "status": "completed",
        "preempted": False,
        "pairs_evaluated": 2,
        "insights_created": 1,
        "prospective_triggers_armed": 1,
        "outreach_queued": 1,
        "tokens_used": 95,
        "elapsed_ms": 14.2,
        "insights": [
            {
                "insight_id": "pair-abc",
                "verdict": "prospective_trigger",
                "confidence": 0.91,
                "urgency": "high",
                "condition_cue": "dental appointment anesthesia",
                "insight_summary": "Alert dental clinic about lidocaine allergy before root canal.",
                "shared_mechanism": "Upcoming procedure requires safe anesthetic planning.",
                "source_ids": ["ep-1", "ep-2"],
                "prospective_memory_id": "pm-1",
                "outreach_id": "out-1",
            }
        ],
    }


def _sample_outreach_item(
    outreach_id: str = "out-1",
    *,
    tenant_id: str = "test-tenant",
    namespace: str | None = None,
    status: str = "pending",
) -> dict[str, Any]:
    now_iso = datetime(2026, 12, 15, 12, 5, tzinfo=UTC).isoformat()
    return {
        "id": outreach_id,
        "tenant_id": tenant_id,
        "namespace": namespace,
        "trigger_memory_id": "pm-1",
        "insight_type": "prospective_trigger",
        "title": "Dental Appointment Anesthesia",
        "message": "Alert dental clinic about lidocaine allergy before root canal.",
        "urgency": "high",
        "confidence": 0.91,
        "status": status,
        "evidence_ids": ["ep-1", "ep-2"],
        "created_at": now_iso,
    }


class _DeterministicDMNLLMClient:
    """Mock LLM client returning grounded high-urgency prospective_trigger synthesis."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.prompts: list[str] = []

    async def complete_json(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1600,
    ) -> dict[str, Any]:
        del temperature, max_tokens
        self.calls += 1
        self.prompts.append(prompt)

        matches = re.findall(
            r"\[(\d+)\][^\n]*\n\s*Memory A \([^)]+\):\s*(.+)\n\s*Memory B \([^)]+\):\s*(.+)",
            prompt,
        )
        analyses: list[dict[str, Any]] = []
        for idx_str, text_a, text_b in matches:
            quote_a = text_a.strip()[:36]
            quote_b = text_b.strip()[:36]
            anchor_tokens = [
                tok
                for tok in re.findall(r"[a-zA-Z]{4,}", f"{text_a} {text_b}")
                if tok.lower() not in {"alice", "next", "that", "with", "from"}
            ]
            anchor_word = anchor_tokens[0] if anchor_tokens else "appointment"
            analyses.append(
                {
                    "pair_index": int(idx_str),
                    "verdict": "prospective_trigger",
                    "confidence": 0.92,
                    "urgency": "high",
                    "evidence_quote_a": quote_a,
                    "evidence_quote_b": quote_b,
                    "shared_mechanism": (
                        f"Upcoming {anchor_word} procedure must avoid incompatible medication."
                    ),
                    "condition_cue": f"upcoming {anchor_word} medical visit",
                    "insight_summary": (
                        f"Confirm safe alternative before {anchor_word} because prior note "
                        "documents sensitivity risk."
                    ),
                }
            )
        return {"analyses": analyses}


def _configure_no_env_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent EmbeddedCognitiveMemoryLayer from calling external LLM APIs in unit tests."""
    monkeypatch.setenv("FEATURES__USE_LLM_ENABLED", "false")
    from src.core.config import get_settings

    if hasattr(get_settings, "cache_clear"):
        get_settings.cache_clear()


def test_dmn_contract_and_top_level_export_parity() -> None:
    """All 10 DMN models and DMNEffectorKind are identical across cml, cml.models, cml_contracts, and src.api.schemas."""
    server_schemas = _load_server_schemas_module()
    assert len(DMN_MODEL_NAMES) == 10

    top_level_bindings = {
        "ResourceProbeSnapshot": ResourceProbeSnapshot,
        "HomeostaticDriveState": HomeostaticDriveState,
        "DMNSynthesizedInsight": DMNSynthesizedInsight,
        "DMNRunRequest": DMNRunRequest,
        "DMNRunResponse": DMNRunResponse,
        "DMNStatusResponse": DMNStatusResponse,
        "DMNOutreachItem": DMNOutreachItem,
        "DMNOutreachListResponse": DMNOutreachListResponse,
        "DMNOutreachAckRequest": DMNOutreachAckRequest,
        "DMNOutreachAckResponse": DMNOutreachAckResponse,
    }

    for name in DMN_MODEL_NAMES:
        canonical = getattr(contracts_models, name)
        assert getattr(cml, name) is canonical
        assert getattr(sdk_models, name) is canonical
        assert getattr(server_schemas, name) is canonical
        assert top_level_bindings[name] is canonical

        assert name in cml.__all__
        assert name in sdk_models.__all__
        assert name in cml_contracts.__all__
        assert name in server_schemas.__all__

    canonical_effector = contracts_models.DMNEffectorKind
    assert DMNEffectorKind is canonical_effector
    for mod in (cml, sdk_models, sdk_requests, cml_contracts, server_schemas):
        assert mod.DMNEffectorKind is canonical_effector
        assert "DMNEffectorKind" in mod.__all__

    for req_name in ("DMNRunRequest", "DMNOutreachAckRequest"):
        assert getattr(sdk_requests, req_name) is getattr(contracts_models, req_name)
        assert req_name in sdk_requests.__all__

    for resp_name in (
        "ResourceProbeSnapshot",
        "HomeostaticDriveState",
        "DMNSynthesizedInsight",
        "DMNRunResponse",
        "DMNStatusResponse",
        "DMNOutreachItem",
        "DMNOutreachListResponse",
        "DMNOutreachAckResponse",
    ):
        assert getattr(sdk_responses, resp_name) is getattr(contracts_models, resp_name)
        assert resp_name in sdk_responses.__all__

    assert cml.__all__ == sorted(cml.__all__)


def test_dmn_method_presence_and_signature_parity() -> None:
    """Sync, Async, Namespaced, AsyncNamespaced, and Embedded clients expose aligned DMN methods."""
    http_classes = (
        CognitiveMemoryLayer,
        AsyncCognitiveMemoryLayer,
        NamespacedClient,
        AsyncNamespacedClient,
    )
    all_classes = (*http_classes, EmbeddedCognitiveMemoryLayer)

    for method_name in DMN_CLIENT_METHODS:
        for cls in all_classes:
            assert hasattr(cls, method_name), f"{cls.__name__} missing {method_name}"
            assert callable(getattr(cls, method_name))

        baseline_sig = inspect.signature(getattr(CognitiveMemoryLayer, method_name))
        baseline_params = [(p.name, p.kind, p.default) for p in baseline_sig.parameters.values()]

        for cls in http_classes[1:]:
            sig = inspect.signature(getattr(cls, method_name))
            params = [(p.name, p.kind, p.default) for p in sig.parameters.values()]
            assert params == baseline_params, (
                f"Parameter mismatch for {cls.__name__}.{method_name}: {params} != {baseline_params}"
            )

        emb_sig = inspect.signature(getattr(EmbeddedCognitiveMemoryLayer, method_name))
        emb_params = [(p.name, p.kind, p.default) for p in emb_sig.parameters.values()]
        assert ("tenant_id", inspect.Parameter.KEYWORD_ONLY, None) in emb_params
        assert [p for p in emb_params if p[0] != "tenant_id"] == baseline_params

    dmn_run_params = inspect.signature(CognitiveMemoryLayer.dmn_run).parameters
    assert "effector" in dmn_run_params
    assert dmn_run_params["effector"].kind == inspect.Parameter.KEYWORD_ONLY
    assert dmn_run_params["effector"].default is None

    assert inspect.isgeneratorfunction(CognitiveMemoryLayer.dmn_outreach_stream)
    assert inspect.isgeneratorfunction(NamespacedClient.dmn_outreach_stream)
    assert inspect.isasyncgenfunction(AsyncCognitiveMemoryLayer.dmn_outreach_stream)
    assert inspect.isasyncgenfunction(AsyncNamespacedClient.dmn_outreach_stream)
    assert inspect.isasyncgenfunction(EmbeddedCognitiveMemoryLayer.dmn_outreach_stream)


def test_sync_dmn_http_transport_and_sse_stream(cml_config: CMLConfig) -> None:
    """CognitiveMemoryLayer sends exact DMN requests and parses SSE outreach streams."""
    recorded: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = []
    item_1 = _sample_outreach_item("out-1", namespace="work")
    item_2 = _sample_outreach_item("out-2", namespace="work")

    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = None
        if request.content:
            body = json.loads(request.content.decode("utf-8"))
        recorded.append(
            (
                request.method,
                str(request.url.raw_path.decode("utf-8")),
                body,
                dict(request.headers),
            )
        )
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/memory/dmn/status":
            return httpx.Response(200, json=_sample_status_payload())
        if request.method == "GET" and path == "/api/v1/memory/dmn/drives":
            return httpx.Response(200, json=_sample_drives_payload())
        if request.method == "POST" and path == "/api/v1/memory/dmn/run":
            return httpx.Response(200, json=_sample_run_payload())
        if request.method == "GET" and path == "/api/v1/memory/dmn/outreach":
            return httpx.Response(
                200,
                json={"tenant_id": "test-tenant", "items": [item_1], "total_count": 1},
            )
        if request.method == "POST" and path.endswith("/ack"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "item": _sample_outreach_item("out/1", status="snoozed"),
                },
            )
        if request.method == "GET" and path == "/api/v1/memory/dmn/outreach/stream":
            if request.url.params.get("namespace") == "err":
                sse_err = 'event: error\ndata: {"detail": "boom"}\n\n'
                return httpx.Response(
                    200,
                    content=sse_err.encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                )
            sse_body = (
                ": keepalive\n"
                "\n"
                f"data: {json.dumps(item_1)}\n"
                "\n"
                ": keepalive\n"
                f"data: {json.dumps(item_2)}\n"
                "\n"
                "event: done\n"
                "data: {}\n\n"
            )
            return httpx.Response(
                200,
                content=sse_body.encode("utf-8"),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {path}"})

    client = CognitiveMemoryLayer(config=cml_config)
    client._transport._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url=cml_config.base_url,
        headers=client._transport._build_headers(),
    )
    try:
        st = client.dmn_status()
        assert isinstance(st, DMNStatusResponse)
        assert st.active_foreground_requests == 0

        run_res = client.dmn_run(
            namespace="work",
            force=True,
            use_llm=True,
            run_rem_chain=False,
            max_pairs=4,
        )
        assert isinstance(run_res, DMNRunResponse)
        assert run_res.status == "completed"
        assert run_res.prospective_triggers_armed == 1

        outreach = client.dmn_outreach(namespace="work", status="pending", limit=15)
        assert isinstance(outreach, DMNOutreachListResponse)
        assert outreach.total_count == 1
        assert outreach.items[0].id == "out-1"

        ack = client.dmn_ack_outreach(
            "out/1",
            action="snooze",
            snooze_seconds=300,
            feedback_note="remind later",
        )
        assert isinstance(ack, DMNOutreachAckResponse)
        assert ack.success is True
        assert ack.item is not None and ack.item.status == "snoozed"

        streamed = list(client.dmn_outreach_stream(namespace="work", include_pending=False))
        assert [x.id for x in streamed] == ["out-1", "out-2"]
        assert all(isinstance(x, DMNOutreachItem) for x in streamed)

        with pytest.raises(ServerError, match="boom"):
            list(client.dmn_outreach_stream(namespace="err"))

        # Verify NamespacedClient automatic namespace injection + explicit override
        ns = client.with_namespace("ns-auto")
        ns.dmn_run(force=True)
        ns.dmn_outreach(status="pending", limit=5)
        list(ns.dmn_outreach_stream())
        ns.dmn_run(namespace="ns-override")
        ns.dmn_outreach(namespace="ns-override")
        list(ns.dmn_outreach_stream(namespace="ns-override"))

        limited = list(
            client.dmn_outreach_stream(namespace="work", include_pending=False, max_events=1)
        )
        assert [x.id for x in limited] == ["out-1"]
        ns_limited = list(ns.dmn_outreach_stream(max_events=1))
        assert [x.id for x in ns_limited] == ["out-1"]

        drives = client.dmn_drives()
        assert isinstance(drives, HomeostaticDriveState)
        assert drives.goal_urgency == pytest.approx(0.72)
        assert drives.recommended_effector == "goal_preparation"

        ns_drives = ns.dmn_drives()
        assert isinstance(ns_drives, HomeostaticDriveState)

        run_eff = client.dmn_run(
            namespace="work",
            force=True,
            effector="goal_preparation",
        )
        assert isinstance(run_eff, DMNRunResponse)
    finally:
        client.close()

    assert recorded[0][0:2] == ("GET", "/api/v1/memory/dmn/status")
    assert recorded[1][0:3] == (
        "POST",
        "/api/v1/memory/dmn/run",
        {
            "namespace": "work",
            "force": True,
            "use_llm": True,
            "run_rem_chain": False,
            "max_pairs": 4,
        },
    )
    assert recorded[1][2] is not None and "effector" not in recorded[1][2]
    assert recorded[2][0:2] == (
        "GET",
        "/api/v1/memory/dmn/outreach?status=pending&limit=15&namespace=work",
    )
    assert recorded[3][0:3] == (
        "POST",
        "/api/v1/memory/dmn/outreach/out%2F1/ack",
        {"action": "snooze", "snooze_seconds": 300, "feedback_note": "remind later"},
    )
    assert recorded[4][0:2] == (
        "GET",
        "/api/v1/memory/dmn/outreach/stream?include_pending=false&namespace=work",
    )
    assert recorded[4][3].get("accept") == "text/event-stream"

    # Namespaced calls (indices 6..11 after err test at index 5)
    assert recorded[6][2] is not None and recorded[6][2]["namespace"] == "ns-auto"
    assert "namespace=ns-auto" in recorded[7][1]
    assert "namespace=ns-auto" in recorded[8][1]
    assert recorded[9][2] is not None and recorded[9][2]["namespace"] == "ns-override"
    assert "namespace=ns-override" in recorded[10][1]
    assert "namespace=ns-override" in recorded[11][1]
    assert "max_events=1" in recorded[12][1]
    assert "namespace=ns-auto" in recorded[13][1] and "max_events=1" in recorded[13][1]
    assert recorded[14][0:2] == ("GET", "/api/v1/memory/dmn/drives")
    assert recorded[15][0:2] == ("GET", "/api/v1/memory/dmn/drives")
    assert recorded[16][0:3] == (
        "POST",
        "/api/v1/memory/dmn/run",
        {
            "namespace": "work",
            "force": True,
            "run_rem_chain": True,
            "effector": "goal_preparation",
        },
    )


@pytest.mark.asyncio
async def test_async_dmn_http_transport_and_sse_stream(cml_config: CMLConfig) -> None:
    """AsyncCognitiveMemoryLayer and AsyncNamespacedClient hit exact DMN routes and SSE streams."""
    recorded: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = []
    item_1 = _sample_outreach_item("async-out-1", namespace="alpha")
    item_2 = _sample_outreach_item("async-out-2", namespace="multi")

    async def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = None
        if request.content:
            body = json.loads(request.content.decode("utf-8"))
        recorded.append(
            (
                request.method,
                str(request.url.raw_path.decode("utf-8")),
                body,
                dict(request.headers),
            )
        )
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/memory/dmn/status":
            return httpx.Response(200, json=_sample_status_payload())
        if request.method == "GET" and path == "/api/v1/memory/dmn/drives":
            return httpx.Response(200, json=_sample_drives_payload())
        if request.method == "POST" and path == "/api/v1/memory/dmn/run":
            return httpx.Response(200, json=_sample_run_payload())
        if request.method == "GET" and path == "/api/v1/memory/dmn/outreach":
            return httpx.Response(
                200,
                json={"tenant_id": "test-tenant", "items": [item_1], "total_count": 1},
            )
        if request.method == "POST" and path.endswith("/ack"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "item": _sample_outreach_item("async-out-1", status="acked"),
                },
            )
        if request.method == "GET" and path == "/api/v1/memory/dmn/outreach/stream":
            if request.url.params.get("namespace") == "multi":
                sse_body = (
                    f": keepalive\n\n"
                    f"data: {json.dumps(item_1)}\n\n"
                    f"data: {json.dumps(item_2)}\n\n"
                    "event: done\ndata: {}\n\n"
                )
            else:
                sse_body = (
                    f": keepalive\n\ndata: {json.dumps(item_1)}\n\nevent: done\ndata: {{}}\n\n"
                )
            return httpx.Response(
                200,
                content=sse_body.encode("utf-8"),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {path}"})

    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=cml_config.base_url,
        headers=client._transport._build_headers(),
    )
    try:
        st = await client.dmn_status()
        assert isinstance(st, DMNStatusResponse)

        run_res = await client.dmn_run(namespace="alpha", force=True, max_pairs=2)
        assert isinstance(run_res, DMNRunResponse)

        outreach = await client.dmn_outreach(namespace="alpha", status="pending", limit=10)
        assert isinstance(outreach, DMNOutreachListResponse)
        assert outreach.items[0].id == "async-out-1"

        ack = await client.dmn_ack_outreach("async-out-1", action="ack", feedback_note="done")
        assert isinstance(ack, DMNOutreachAckResponse)
        assert ack.item is not None and ack.item.status == "acked"

        streamed = [
            item
            async for item in client.dmn_outreach_stream(namespace="alpha", include_pending=True)
        ]
        assert len(streamed) == 1
        assert streamed[0].id == "async-out-1"

        ns = client.with_namespace("ns-async")
        await ns.dmn_status()
        await ns.dmn_run(force=False)
        await ns.dmn_outreach()
        await ns.dmn_ack_outreach("async-out-1", action="dismiss")
        async for _ in ns.dmn_outreach_stream():
            pass
        await ns.dmn_run(namespace="ns-explicit")
        await ns.dmn_outreach(namespace="ns-explicit")
        async for _ in ns.dmn_outreach_stream(namespace="ns-explicit"):
            pass

        limited_async = [
            item
            async for item in client.dmn_outreach_stream(
                namespace="multi", include_pending=True, max_events=1
            )
        ]
        assert [x.id for x in limited_async] == ["async-out-1"]

        ns_multi = client.with_namespace("multi")
        ns_limited_async = [item async for item in ns_multi.dmn_outreach_stream(max_events=1)]
        assert [x.id for x in ns_limited_async] == ["async-out-1"]

        drives = await client.dmn_drives()
        assert isinstance(drives, HomeostaticDriveState)
        assert drives.goal_urgency == pytest.approx(0.72)
        assert drives.recommended_effector == "goal_preparation"

        ns_drives = await ns.dmn_drives()
        assert isinstance(ns_drives, HomeostaticDriveState)

        run_eff = await client.dmn_run(
            namespace="alpha",
            force=True,
            max_pairs=2,
            effector="goal_preparation",
        )
        assert isinstance(run_eff, DMNRunResponse)
    finally:
        await client.close()

    assert recorded[0][0:2] == ("GET", "/api/v1/memory/dmn/status")
    assert recorded[1][0:3] == (
        "POST",
        "/api/v1/memory/dmn/run",
        {
            "namespace": "alpha",
            "force": True,
            "run_rem_chain": True,
            "max_pairs": 2,
        },
    )
    assert recorded[1][2] is not None and "effector" not in recorded[1][2]
    assert recorded[2][0:2] == (
        "GET",
        "/api/v1/memory/dmn/outreach?status=pending&limit=10&namespace=alpha",
    )
    assert recorded[3][0:3] == (
        "POST",
        "/api/v1/memory/dmn/outreach/async-out-1/ack",
        {"action": "ack", "feedback_note": "done"},
    )
    assert recorded[4][0:2] == (
        "GET",
        "/api/v1/memory/dmn/outreach/stream?include_pending=true&namespace=alpha",
    )
    assert recorded[4][3].get("accept") == "text/event-stream"

    # Namespaced injection assertions
    assert recorded[6][2] is not None and recorded[6][2]["namespace"] == "ns-async"
    assert "namespace=ns-async" in recorded[7][1]
    assert "namespace=ns-async" in recorded[9][1]
    assert recorded[10][2] is not None and recorded[10][2]["namespace"] == "ns-explicit"
    assert "namespace=ns-explicit" in recorded[11][1]
    assert "namespace=ns-explicit" in recorded[12][1]
    assert "namespace=multi" in recorded[13][1] and "max_events=1" in recorded[13][1]
    assert "namespace=multi" in recorded[14][1] and "max_events=1" in recorded[14][1]
    assert recorded[15][0:2] == ("GET", "/api/v1/memory/dmn/drives")
    assert recorded[16][0:2] == ("GET", "/api/v1/memory/dmn/drives")
    assert recorded[17][0:3] == (
        "POST",
        "/api/v1/memory/dmn/run",
        {
            "namespace": "alpha",
            "force": True,
            "run_rem_chain": True,
            "max_pairs": 2,
            "effector": "goal_preparation",
        },
    )


@pytest.mark.asyncio
async def test_fastapi_dmn_routes_and_non_foreground_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI DMN routes work end-to-end and status/SSE never increment active_foreground_requests."""
    pytest.importorskip("fastapi")
    from fastapi import FastAPI

    from src.api import routes
    from src.api.auth import AuthContext

    _configure_no_env_llm(monkeypatch)
    tenant_id = "api-dmn-tenant"
    mock_llm = _DeterministicDMNLLMClient()

    cfg = EmbeddedConfig(
        db_path=":memory:",
        embedding_provider="mock",
        tenant_id=tenant_id,
        auto_dmn=False,
    )
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as mem:
        await mem.write("Alice scheduled a dental root canal at Harborview Clinic next week.")
        await mem.write("Alice has a documented severe lidocaine anesthetic allergy.")

        dmn_worker = mem._orchestrator.dmn_worker
        dmn_worker.llm_client = mock_llm
        dmn_worker.mind_wanderer.llm_client = mock_llm

        mini_app = FastAPI()
        mini_app.include_router(routes.router, prefix="/api/v1")
        mini_app.dependency_overrides[routes.get_auth_context] = lambda: AuthContext(
            tenant_id=tenant_id,
            can_read=True,
            can_write=True,
            can_admin=False,
        )
        mini_app.dependency_overrides[routes.get_orchestrator] = lambda: mem._orchestrator

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mini_app),
            base_url="http://testserver",
        ) as api_client:
            # 1. GET /status and GET /drives must report 0 active foreground requests
            status_resp = await api_client.get("/api/v1/memory/dmn/status")
            assert status_resp.status_code == 200
            status_model = DMNStatusResponse.model_validate(status_resp.json())
            assert status_model.active_foreground_requests == 0
            assert status_model.write_seq >= 2
            assert status_model.quiescent is False
            assert status_model.drives is not None
            assert isinstance(status_model.drives, HomeostaticDriveState)
            assert status_model.drives.tenant_id == tenant_id

            drives_resp = await api_client.get("/api/v1/memory/dmn/drives")
            assert drives_resp.status_code == 200
            drives_model = HomeostaticDriveState.model_validate(drives_resp.json())
            assert drives_model.tenant_id == tenant_id
            assert dmn_worker.activity_tracker.in_flight_count(tenant_id) == 0

            # 2. POST /run with force=True (and explicit sleep_consolidation effector)
            run_resp = await api_client.post("/api/v1/memory/dmn/run", json={"force": True})
            assert run_resp.status_code == 200
            run_model = DMNRunResponse.model_validate(run_resp.json())
            assert run_model.status == "completed"
            assert run_model.prospective_triggers_armed >= 1
            assert run_model.outreach_queued >= 1

            sleep_resp = await api_client.post(
                "/api/v1/memory/dmn/run",
                json={"force": True, "effector": "sleep_consolidation"},
            )
            assert sleep_resp.status_code == 200
            sleep_model = DMNRunResponse.model_validate(sleep_resp.json())
            assert sleep_model.selected_effector == "sleep_consolidation"

            # 3. GET /outreach returns queued item
            list_resp = await api_client.get("/api/v1/memory/dmn/outreach")
            assert list_resp.status_code == 200
            list_model = DMNOutreachListResponse.model_validate(list_resp.json())
            assert list_model.total_count >= 1
            outreach_id = list_model.items[0].id

            # 4. GET /outreach/stream yields pending item without incrementing foreground count
            streamed_items: list[DMNOutreachItem] = []
            async with api_client.stream(
                "GET", "/api/v1/memory/dmn/outreach/stream?max_events=1"
            ) as sse_resp:
                assert sse_resp.status_code == 200
                assert sse_resp.headers["content-type"].startswith("text/event-stream")
                async for line in sse_resp.aiter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        item = DMNOutreachItem.model_validate_json(line[5:].strip())
                        streamed_items.append(item)
                        # Verify foreground activity stays 0 even while SSE stream is open
                        assert dmn_worker.activity_tracker.in_flight_count(tenant_id) == 0
                        break

            assert len(streamed_items) == 1
            assert streamed_items[0].id == outreach_id

            status_after = await api_client.get("/api/v1/memory/dmn/status")
            assert status_after.status_code == 200
            assert (
                DMNStatusResponse.model_validate(status_after.json()).active_foreground_requests
                == 0
            )

            # 5. POST /outreach/{id}/ack exercises snooze, ack, and dismiss
            snooze_resp = await api_client.post(
                f"/api/v1/memory/dmn/outreach/{outreach_id}/ack",
                json={"action": "snooze", "snooze_seconds": 300, "feedback_note": "later"},
            )
            assert snooze_resp.status_code == 200
            snooze_model = DMNOutreachAckResponse.model_validate(snooze_resp.json())
            assert snooze_model.success is True
            assert snooze_model.item is not None and snooze_model.item.status == "snoozed"

            ack_resp = await api_client.post(
                f"/api/v1/memory/dmn/outreach/{outreach_id}/ack",
                json={"action": "ack", "feedback_note": "noted"},
            )
            assert ack_resp.status_code == 200
            ack_model = DMNOutreachAckResponse.model_validate(ack_resp.json())
            assert ack_model.success is True
            assert ack_model.item is not None and ack_model.item.status == "acked"

            dismiss_resp = await api_client.post(
                f"/api/v1/memory/dmn/outreach/{outreach_id}/ack",
                json={"action": "dismiss", "feedback_note": "cleared"},
            )
            assert dismiss_resp.status_code == 200
            dismiss_model = DMNOutreachAckResponse.model_validate(dismiss_resp.json())
            assert dismiss_model.success is True
            assert dismiss_model.item is not None and dismiss_model.item.status == "dismissed"


@pytest.mark.asyncio
async def test_embedded_file_backed_sqlite_wal_dmn_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File-backed EmbeddedCognitiveMemoryLayer runs full WAL + DMN cycle, outreach, ack, and quiescence."""
    _configure_no_env_llm(monkeypatch)
    db_file = tmp_path / "dmn_test.db"
    cfg = EmbeddedConfig(
        db_path=str(db_file),
        embedding_provider="mock",
        auto_dmn=True,
        dmn_idle_quiet_seconds=1.0,
    )
    mock_llm = _DeterministicDMNLLMClient()

    async with EmbeddedCognitiveMemoryLayer(config=cfg) as mem:
        assert db_file.exists()

        # Verify SQLite WAL mode on active connection
        assert mem._sqlite_store is not None and mem._sqlite_store._db is not None
        async with mem._sqlite_store._db.execute("PRAGMA journal_mode") as cursor:
            row = await cursor.fetchone()
        assert row is not None and str(row[0]).lower() == "wal"

        await mem.write(
            "Alice booked a dental root canal procedure at Harborview Clinic next Thursday."
        )
        await mem.write(
            "Alice carries a medical alert card noting severe allergy to lidocaine anesthetic."
        )

        # Inject deterministic mock LLM onto mind_wanderer (and worker so force=True uses LLM)
        mem._orchestrator.dmn_worker.mind_wanderer.llm_client = mock_llm
        mem._orchestrator.dmn_worker.llm_client = mock_llm

        res = await mem.dmn_run(force=True)
        assert isinstance(res, DMNRunResponse)
        assert res.status == "completed"
        assert res.prospective_triggers_armed >= 1
        assert res.outreach_queued >= 1
        assert mock_llm.calls >= 1

        outreach = await mem.dmn_outreach()
        assert isinstance(outreach, DMNOutreachListResponse)
        assert outreach.total_count >= 1
        item = outreach.items[0]
        assert item.urgency == "high"
        assert item.status == "pending"

        streamed: list[DMNOutreachItem] = []
        stream = mem.dmn_outreach_stream(max_events=1)
        try:
            async for ev in stream:
                streamed.append(ev)
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()
        assert len(streamed) == 1
        assert streamed[0].id == item.id

        empty_stream = [ev async for ev in mem.dmn_outreach_stream(max_events=0)]
        assert empty_stream == []

        ack_res = await mem.dmn_ack_outreach(item.id, action="ack")
        assert isinstance(ack_res, DMNOutreachAckResponse)
        assert ack_res.success is True
        assert ack_res.item is not None and ack_res.item.status == "acked"

        drives_before_dismiss = await mem.dmn_drives()
        assert isinstance(drives_before_dismiss, HomeostaticDriveState)
        assert drives_before_dismiss.tenant_id == mem._config.tenant_id

        async with mem._sqlite_store._db.execute(
            "SELECT social_inhibition FROM dmn_drives WHERE tenant_id = ?",
            (mem._config.tenant_id,),
        ) as cursor:
            drive_row = await cursor.fetchone()
        assert drive_row is not None
        assert float(drive_row[0]) == pytest.approx(
            drives_before_dismiss.social_inhibition, abs=1e-4
        )

        dismiss_res = await mem.dmn_ack_outreach(item.id, action="dismiss")
        assert isinstance(dismiss_res, DMNOutreachAckResponse)
        assert dismiss_res.success is True
        assert dismiss_res.item is not None and dismiss_res.item.status == "dismissed"

        drives_after_dismiss = await mem.dmn_drives()
        assert isinstance(drives_after_dismiss, HomeostaticDriveState)
        assert drives_after_dismiss.social_inhibition > drives_before_dismiss.social_inhibition

        async with mem._sqlite_store._db.execute(
            "SELECT social_inhibition FROM dmn_drives WHERE tenant_id = ?",
            (mem._config.tenant_id,),
        ) as cursor:
            drive_row_after = await cursor.fetchone()
        assert drive_row_after is not None
        assert float(drive_row_after[0]) == pytest.approx(
            drives_after_dismiss.social_inhibition, abs=1e-4
        )

        status = await mem.dmn_status()
        assert isinstance(status, DMNStatusResponse)
        assert status.scheduler_running is True
        assert status.quiescent is True
        assert status.active_foreground_requests == 0

        calls_before = mock_llm.calls
        res_quiescent = await mem.dmn_run(force=False)
        assert isinstance(res_quiescent, DMNRunResponse)
        assert res_quiescent.status == "quiescent"
        assert mock_llm.calls == calls_before


def test_dmn_and_active_cml_failure_code_operation_classification() -> None:
    """DMN and ActiveCML operations map deterministically to write/read OpFailureCodes."""
    for write_op in ("dmn_run", "dmn_ack_outreach"):
        assert classify_failure_code(422, operation=write_op) == OpFailureCode.WRITE_SCHEMA_REJECTED
        assert classify_failure_code(504, operation=write_op) == OpFailureCode.WRITE_VERIFY_TIMEOUT

    for read_op in (
        "dmn_status",
        "dmn_drives",
        "dmn_outreach",
        "dmn_outreach_stream",
        "generate",
        "generate_stream",
        "verify_steering",
    ):
        assert classify_failure_code(422, operation=read_op) == OpFailureCode.READ_SCHEMA_REJECTED
        assert classify_failure_code(504, operation=read_op) == OpFailureCode.READ_TIMEOUT


def test_read_probe_only_request_and_wire_body_parity() -> None:
    """ReadMemoryRequest and build_read_body/build_read_stream_body preserve probe_only wire parity."""
    import cml._endpoints as ep
    from cml.models.requests import ReadRequest
    from cml_contracts.models import ReadMemoryRequest

    server_schemas = _load_server_schemas_module()
    assert ReadMemoryRequest is ReadRequest
    assert server_schemas.ReadMemoryRequest is ReadMemoryRequest

    assert ReadMemoryRequest(query="q").probe_only is False
    assert ReadMemoryRequest(query="q", probe_only=True).probe_only is True

    default_body = ep.build_read_body("q")
    assert "probe_only" not in default_body
    false_body = ep.build_read_body("q", probe_only=False)
    assert "probe_only" not in false_body
    true_body = ep.build_read_body("q", probe_only=True)
    assert true_body["probe_only"] is True

    default_stream_body = ep.build_read_stream_body("q")
    assert "probe_only" not in default_stream_body
    false_stream_body = ep.build_read_stream_body("q", probe_only=False)
    assert "probe_only" not in false_stream_body
    true_stream_body = ep.build_read_stream_body("q", probe_only=True)
    assert true_stream_body["probe_only"] is True


def test_read_probe_only_five_client_signature_parity() -> None:
    """All sync, async, and embedded read/read_safe/read_stream signatures expose probe_only=False."""
    targets = (
        (CognitiveMemoryLayer, "read"),
        (CognitiveMemoryLayer, "read_safe"),
        (CognitiveMemoryLayer, "read_stream"),
        (AsyncCognitiveMemoryLayer, "read"),
        (AsyncCognitiveMemoryLayer, "read_safe"),
        (AsyncCognitiveMemoryLayer, "read_stream"),
        (EmbeddedCognitiveMemoryLayer, "read"),
    )
    for cls, method_name in targets:
        params = inspect.signature(getattr(cls, method_name)).parameters
        assert "probe_only" in params, f"{cls.__name__}.{method_name} missing probe_only"
        param = params["probe_only"]
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
        assert param.default is False


def test_sync_read_probe_only_http_transport(cml_config: CMLConfig) -> None:
    """CognitiveMemoryLayer and NamespacedClient transmit probe_only=True and omit by default."""
    recorded: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = (
            json.loads(request.content.decode("utf-8")) if request.content else None
        )
        recorded.append((request.method, request.url.path, body))
        if request.url.path == "/api/v1/memory/read":
            return httpx.Response(
                200,
                json={"query": "q", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            )
        if request.url.path == "/api/v1/memory/read/stream":
            return httpx.Response(
                200,
                content=b"event: done\ndata: {}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.url.path}"})

    client = CognitiveMemoryLayer(config=cml_config)
    client._transport._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url=cml_config.base_url,
        headers=client._transport._build_headers(),
    )
    try:
        client.read("q")
        client.read("q", probe_only=True)
        client.read_safe("q", probe_only=True)
        assert list(client.read_stream("q", probe_only=True)) == []

        ns = client.with_namespace("ns-probe")
        assert isinstance(ns, NamespacedClient)
        ns.read("q", probe_only=True)
        assert list(ns.read_stream("q", probe_only=True)) == []
    finally:
        client.close()

    assert recorded[0][0:2] == ("POST", "/api/v1/memory/read")
    assert recorded[0][2] is not None and "probe_only" not in recorded[0][2]

    for idx in (1, 2):
        assert recorded[idx][0:2] == ("POST", "/api/v1/memory/read")
        assert recorded[idx][2] is not None and recorded[idx][2]["probe_only"] is True
    assert recorded[3][0:2] == ("POST", "/api/v1/memory/read/stream")
    assert recorded[3][2] is not None and recorded[3][2]["probe_only"] is True

    assert recorded[4][0:2] == ("POST", "/api/v1/memory/read")
    assert recorded[4][2] is not None
    assert recorded[4][2]["probe_only"] is True
    assert recorded[4][2]["namespace"] == "ns-probe"
    assert recorded[5][0:2] == ("POST", "/api/v1/memory/read/stream")
    assert recorded[5][2] is not None and recorded[5][2]["probe_only"] is True


@pytest.mark.asyncio
async def test_async_read_probe_only_http_transport(cml_config: CMLConfig) -> None:
    """AsyncCognitiveMemoryLayer and AsyncNamespacedClient transmit probe_only=True and omit by default."""
    recorded: list[tuple[str, str, dict[str, Any] | None]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = (
            json.loads(request.content.decode("utf-8")) if request.content else None
        )
        recorded.append((request.method, request.url.path, body))
        if request.url.path == "/api/v1/memory/read":
            return httpx.Response(
                200,
                json={"query": "q", "memories": [], "total_count": 0, "elapsed_ms": 1.0},
            )
        if request.url.path == "/api/v1/memory/read/stream":
            return httpx.Response(
                200,
                content=b"event: done\ndata: {}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404, json={"detail": f"Unhandled {request.url.path}"})

    client = AsyncCognitiveMemoryLayer(config=cml_config)
    client._transport._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=cml_config.base_url,
        headers=client._transport._build_headers(),
    )
    try:
        await client.read("q")
        await client.read("q", probe_only=True)
        await client.read_safe("q", probe_only=True)
        assert [item async for item in client.read_stream("q", probe_only=True)] == []

        ns = client.with_namespace("ns-async-probe")
        assert isinstance(ns, AsyncNamespacedClient)
        await ns.read("q", probe_only=True)
        assert [item async for item in ns.read_stream("q", probe_only=True)] == []
    finally:
        await client.close()

    assert recorded[0][0:2] == ("POST", "/api/v1/memory/read")
    assert recorded[0][2] is not None and "probe_only" not in recorded[0][2]

    for idx in (1, 2):
        assert recorded[idx][0:2] == ("POST", "/api/v1/memory/read")
        assert recorded[idx][2] is not None and recorded[idx][2]["probe_only"] is True
    assert recorded[3][0:2] == ("POST", "/api/v1/memory/read/stream")
    assert recorded[3][2] is not None and recorded[3][2]["probe_only"] is True

    assert recorded[4][0:2] == ("POST", "/api/v1/memory/read")
    assert recorded[4][2] is not None
    assert recorded[4][2]["probe_only"] is True
    assert recorded[4][2]["namespace"] == "ns-async-probe"
    assert recorded[5][0:2] == ("POST", "/api/v1/memory/read/stream")
    assert recorded[5][2] is not None and recorded[5][2]["probe_only"] is True


@pytest.mark.asyncio
async def test_fastapi_read_probe_only_forwards_and_preserves_activity_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/v1/memory/read forwards probe_only=True and does not disturb activity tracking."""
    pytest.importorskip("fastapi")
    from fastapi import FastAPI

    from src.api import routes
    from src.api.auth import AuthContext

    _configure_no_env_llm(monkeypatch)
    tenant_id = "api-probe-tenant"
    cfg = EmbeddedConfig(
        db_path=":memory:",
        embedding_provider="mock",
        tenant_id=tenant_id,
        auto_dmn=False,
    )
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as mem:
        await mem.write("Alice scheduled a dental root canal at Harborview Clinic next week.")

        orig_read = mem._orchestrator.read
        forwarded_kwargs: list[dict[str, Any]] = []

        @functools.wraps(orig_read)
        async def _spy_read(*args: Any, **kwargs: Any) -> Any:
            forwarded_kwargs.append(dict(kwargs))
            return await orig_read(*args, **kwargs)

        mem._orchestrator.read = _spy_read  # type: ignore[method-assign]

        tracker = mem._orchestrator.dmn_worker.activity_tracker
        backdated_at = datetime.now(UTC) - timedelta(seconds=120)
        tracker._last_activity_at[tenant_id] = backdated_at
        quiet_before = tracker.quiet_seconds(tenant_id)

        mini_app = FastAPI()
        mini_app.include_router(routes.router, prefix="/api/v1")
        mini_app.dependency_overrides[routes.get_auth_context] = lambda: AuthContext(
            tenant_id=tenant_id,
            can_read=True,
            can_write=True,
            can_admin=False,
        )
        mini_app.dependency_overrides[routes.get_orchestrator] = lambda: mem._orchestrator

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mini_app),
            base_url="http://testserver",
        ) as api_client:
            probe_resp = await api_client.post(
                "/api/v1/memory/read",
                json={"query": "dental root canal", "fast_mode": True, "probe_only": True},
            )
            assert probe_resp.status_code == 200
            assert forwarded_kwargs[-1].get("probe_only") is True
            assert tracker.in_flight_count(tenant_id) == 0
            assert tracker.last_activity_at(tenant_id) == backdated_at
            assert tracker.quiet_seconds(tenant_id) >= quiet_before

            commit_resp = await api_client.post(
                "/api/v1/memory/read",
                json={"query": "dental root canal", "fast_mode": True},
            )
            assert commit_resp.status_code == 200
            assert forwarded_kwargs[-1].get("probe_only") is False
            assert tracker.in_flight_count(tenant_id) == 0
            last_after = tracker.last_activity_at(tenant_id)
            assert last_after is not None and last_after > backdated_at
            assert tracker.quiet_seconds(tenant_id) < 5.0


@pytest.mark.asyncio
async def test_embedded_sqlite_wal_read_probe_only_non_consuming_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EmbeddedCognitiveMemoryLayer.read(probe_only=True) preserves quiet_seconds, trigger fire budget, and access_count."""
    _configure_no_env_llm(monkeypatch)
    db_file = tmp_path / "probe_only_dmn.db"
    cfg = EmbeddedConfig(
        db_path=str(db_file),
        embedding_provider="mock",
        auto_dmn=False,
    )
    mock_llm = _DeterministicDMNLLMClient()

    async with EmbeddedCognitiveMemoryLayer(config=cfg) as mem:
        assert mem._sqlite_store is not None and mem._sqlite_store._db is not None
        async with mem._sqlite_store._db.execute("PRAGMA journal_mode") as cursor:
            row = await cursor.fetchone()
        assert row is not None and str(row[0]).lower() == "wal"

        w1 = await mem.write(
            "Alice booked a dental root canal procedure at Harborview Clinic next Thursday."
        )
        w2 = await mem.write(
            "Alice carries a medical alert card noting severe allergy to lidocaine anesthetic."
        )

        mem._orchestrator.dmn_worker.mind_wanderer.llm_client = mock_llm
        mem._orchestrator.dmn_worker.llm_client = mock_llm

        dmn_res = await mem.dmn_run(force=True, run_rem_chain=False)
        assert isinstance(dmn_res, DMNRunResponse)
        assert dmn_res.prospective_triggers_armed == 1
        assert len(dmn_res.insights) == 1
        cue_query = dmn_res.insights[0].condition_cue
        trigger_id = dmn_res.insights[0].prospective_memory_id
        assert cue_query
        assert trigger_id is not None

        status_before = await mem.dmn_status()
        assert status_before.armed_triggers_count == 1

        tracker = mem._orchestrator.dmn_worker.activity_tracker
        tenant_id = mem._config.tenant_id
        backdated_at = datetime.now(UTC) - timedelta(seconds=120)
        tracker._last_activity_at[tenant_id] = backdated_at
        quiet_before = tracker.quiet_seconds(tenant_id)

        async with mem._sqlite_store._db.execute(
            "SELECT id, access_count FROM memories WHERE id IN (?, ?)",
            (str(w1.memory_id), str(w2.memory_id)),
        ) as cursor:
            initial_rows = await cursor.fetchall()
        assert len(initial_rows) == 2
        assert all(int(r[1] or 0) == 0 for r in initial_rows)

        # Speculative probe must not disturb quiet_seconds, trigger budget, or access_count
        probe_resp = await mem.read(cue_query, fast_mode=True, probe_only=True)
        assert probe_resp.query == cue_query
        assert tracker.in_flight_count(tenant_id) == 0
        assert tracker.last_activity_at(tenant_id) == backdated_at
        assert tracker.quiet_seconds(tenant_id) >= quiet_before

        status_after_probe = await mem.dmn_status()
        assert status_after_probe.armed_triggers_count == 1

        async with mem._sqlite_store._db.execute(
            "SELECT id, access_count FROM memories WHERE id IN (?, ?)",
            (str(w1.memory_id), str(w2.memory_id)),
        ) as cursor:
            probe_rows = await cursor.fetchall()
        assert len(probe_rows) == 2
        assert all(int(r[1] or 0) == 0 for r in probe_rows)

        # Committed read (probe_only=False) surfaces the trigger and consumes its max_fires=1 budget
        commit_resp = await mem.read(cue_query, fast_mode=True, probe_only=False)
        surfaced_ids = {str(m.id) for m in commit_resp.memories}
        assert str(trigger_id) in surfaced_ids

        status_after_commit = await mem.dmn_status()
        assert status_after_commit.armed_triggers_count == 0
        last_after = tracker.last_activity_at(tenant_id)
        assert last_after is not None and last_after > backdated_at
        assert tracker.quiet_seconds(tenant_id) < 5.0
