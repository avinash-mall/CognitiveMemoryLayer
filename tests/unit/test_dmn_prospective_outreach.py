"""Unit tests for DMN dual-payload prospective triggers, outreach, SSRF, and forgetting pinning."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import socket
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cml.storage.sqlite_neocortical import SQLiteFactStore, SQLiteGraphStore
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import (
    MemoryPacket,
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
    RetrievedMemory,
)
from src.dmn.prospective_queue import (
    DMNProspectiveStore,
    ProactiveOutreachDispatcher,
    dispatch_webhook,
    validate_webhook_url_ssrf,
)
from src.dmn.worker import DMNWorker
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor
from src.forgetting.worker import ForgettingWorker
from src.memory.hippocampal.store import HippocampalStore
from src.memory.neocortical.store import NeocorticalStore
from src.retrieval.memory_retriever import MemoryRetriever
from src.retrieval.packet_builder import MemoryPacketBuilder
from src.subconscious.accumulator import FirstPersonCueFormatter
from src.subconscious.resonance_index import (
    SubconsciousProbeEngine,
    TenantResonanceIndex,
    get_tenant_resonance_registry,
)


def _dmn_settings(**overrides: Any) -> SimpleNamespace:
    defaults: dict[str, Any] = {
        "enabled": True,
        "prospective_default_max_fires": 1,
        "prospective_ttl_days": 30,
        "prospective_dedup_cosine": 0.85,
        "outreach_min_confidence": 0.75,
        "max_outreach_per_day": 5,
        "outreach_cooldown_hours": 48.0,
    }
    defaults.update(overrides)
    return SimpleNamespace(
        dmn=SimpleNamespace(**defaults),
        features=SimpleNamespace(dmn_idle_enabled=True),
    )


def _make_memory_record(
    text: str,
    *,
    tenant_id: str = "t1",
    namespace: str = "ns",
    mem_type: MemoryType = MemoryType.EPISODIC_EVENT,
    key: str | None = None,
    embedding: list[float] | None = None,
    metadata: dict[str, Any] | None = None,
    confidence: float = 0.88,
    importance: float = 0.8,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    age_days: int = 0,
) -> MemoryRecord:
    ts = datetime.now(UTC) - timedelta(days=age_days)
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        namespace=namespace,
        context_tags=[],
        type=mem_type,
        text=text,
        key=key,
        embedding=embedding,
        metadata=dict(metadata or {}),
        timestamp=ts,
        written_at=ts,
        confidence=confidence,
        importance=importance,
        status=status,
        provenance=Provenance(source=MemorySource.AGENT_INFERRED),
    )


class TestDualPayloadProspectiveResonance:
    @pytest.mark.asyncio
    async def test_arm_trigger_embeds_x_indexes_x_and_surfaces_formatted_y(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            ep = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Raw parent episode about Friday infrastructure freeze window.",
                    embedding=[0.0, 1.0, 0.0, 0.0],
                    confidence=0.9,
                    importance=0.8,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            cue_x = "deploying new microservice to production Kubernetes"
            insight_y = "Remember Vault-9 HSM rotation window freezes prod secrets on Fridays"
            cue_vec = [1.0, 0.0, 0.0, 0.0]

            emb_client = SimpleNamespace(
                embed=AsyncMock(return_value=SimpleNamespace(embedding=cue_vec))
            )

            pstore = DMNProspectiveStore(
                store, embedding_client=emb_client, settings=_dmn_settings()
            )
            created = await pstore.arm_trigger(
                "t1",
                condition_cue=cue_x,
                insight_summary=insight_y,
                verdict="prospective_trigger",
                confidence=0.91,
                source_episode_ids=[str(ep.id)],
                urgency="high",
                namespace="ns",
            )
            assert created is not None
            # Dual-payload: embed X (condition_cue), store Y (insight_summary)
            emb_client.embed.assert_awaited_once_with(cue_x)
            assert created.text == insight_y
            assert created.embedding == pytest.approx(cue_vec)
            assert created.metadata["condition_cue"] == cue_x
            assert created.metadata["insight_summary"] == insight_y
            assert created.metadata["dmn_prospective"] is True

            idx = TenantResonanceIndex.from_records("t1", [ep, created], namespace="ns")
            row = idx.id_to_row[str(created.id)]
            # Lexical index must include condition_cue X tokens
            assert {"deploying", "microservice", "kubernetes"}.issubset(idx._entry_tokens[row])

            probe_engine = SubconsciousProbeEngine()
            env = probe_engine.probe_sync(
                tenant_id="t1",
                index=idx,
                probe_id=1,
                start_tok_idx=0,
                end_tok_idx=6,
                clause_text=cue_x,
                query_embedding=cue_vec,
                namespace="ns",
                top_k=5,
            )
            hits = [c for c in env.candidates if c.memory_id == str(created.id)]
            assert len(hits) == 1
            hit = hits[0]
            # Must surface Y, NOT raw parent episode text
            assert hit.text == insight_y
            assert hit.text != ep.text

            formatted = FirstPersonCueFormatter.format_cue(hit, max_chars=180)
            assert formatted == f"[Recalled: Prospective insight: {insight_y}]"
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_semantic_dedup_skips_duplicate_prospective_trigger(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            vectors = iter([[1.0, 0.0, 0.0], [0.98, 0.199, 0.0]])  # cos = 0.98 >= 0.85

            emb_client = SimpleNamespace(
                embed=AsyncMock(side_effect=lambda _txt: SimpleNamespace(embedding=next(vectors)))
            )

            pstore = DMNProspectiveStore(
                store, embedding_client=emb_client, settings=_dmn_settings()
            )
            first = await pstore.arm_trigger(
                "t1",
                condition_cue="deploying new microservice to production Kubernetes",
                insight_summary="Remember Vault-9 HSM rotation window freezes prod secrets on Fridays",
                verdict="prospective_trigger",
                confidence=0.90,
                source_episode_ids=[str(uuid4())],
                namespace="ns",
            )
            assert first is not None

            second = await pstore.arm_trigger(
                "t1",
                condition_cue="rolling out microservice into prod Kubernetes cluster",
                insight_summary="Vault-9 HSM Friday freeze blocks secret updates during deploy",
                verdict="prospective_trigger",
                confidence=0.89,
                source_episode_ids=[str(uuid4())],
                namespace="ns",
            )
            assert second is None
        finally:
            await store.close()

    def test_resonance_index_excludes_orphaned_trigger_when_evidence_archived_or_deleted(
        self,
    ) -> None:
        archived_ep = _make_memory_record(
            "Backing episode now archived",
            status=MemoryStatus.ARCHIVED,
        )
        deleted_ep = _make_memory_record(
            "Second backing episode now deleted",
            status=MemoryStatus.DELETED,
        )
        orphan_trigger = _make_memory_record(
            "Remember Vault-9 HSM rotation window freezes prod secrets on Fridays",
            mem_type=MemoryType.HYPOTHESIS,
            key="prospective_dmn:deadbeef",
            embedding=[1.0, 0.0, 0.0],
            metadata={
                "dmn_prospective": True,
                "is_prospective_index": True,
                "condition_cue": "deploying new microservice to production Kubernetes",
                "insight_summary": "Remember Vault-9 HSM rotation window freezes prod secrets on Fridays",
                "evidence_ids": [str(archived_ep.id), str(deleted_ep.id)],
            },
        )
        idx = TenantResonanceIndex.from_records(
            "t1", [archived_ep, deleted_ep, orphan_trigger], namespace="ns"
        )
        assert str(orphan_trigger.id) not in idx.id_to_row
        assert idx.entries == []


class TestPacketBuilderAndSingleFireLifecycle:
    def test_packet_builder_renders_dmn_prospective_in_prospective_section_not_constraints(
        self,
    ) -> None:
        prospective_rec = _make_memory_record(
            "Remember Vault-9 HSM rotation window freezes prod secrets on Fridays",
            mem_type=MemoryType.HYPOTHESIS,
            key="prospective_dmn:abc123",
            metadata={
                "dmn_prospective": True,
                "is_prospective_index": True,
                "condition_cue": "deploying new microservice to production Kubernetes",
                "insight_summary": "Remember Vault-9 HSM rotation window freezes prod secrets on Fridays",
            },
        )
        real_constraint = _make_memory_record(
            "Never expose customer PII in debug logs.",
            mem_type=MemoryType.CONSTRAINT,
            key="constraint:no_pii",
        )
        packet = MemoryPacket(
            query="deploying new microservice to production Kubernetes",
            constraints=[
                RetrievedMemory(
                    record=real_constraint, relevance_score=0.95, retrieval_source="constraints"
                ),
                RetrievedMemory(
                    record=prospective_rec, relevance_score=0.92, retrieval_source="constraints"
                ),
            ],
            recent_episodes=[
                RetrievedMemory(
                    record=prospective_rec, relevance_score=0.92, retrieval_source="vector"
                )
            ],
            ranked_memories=[
                RetrievedMemory(
                    record=real_constraint, relevance_score=0.95, retrieval_source="constraints"
                ),
                RetrievedMemory(
                    record=prospective_rec, relevance_score=0.92, retrieval_source="vector"
                ),
            ],
        )
        rendered = MemoryPacketBuilder().to_llm_context(packet, max_tokens=2000)
        assert "## Prospective Insights (Inferred)" in rendered
        assert "## Active User Constraints (Must Follow)" in rendered

        constraints_block = rendered.split("## Active User Constraints (Must Follow)")[1].split(
            "\n## "
        )[0]
        prospective_block = rendered.split("## Prospective Insights (Inferred)")[1].split("\n## ")[
            0
        ]

        assert "Never expose customer PII in debug logs." in constraints_block
        assert "Vault-9 HSM rotation window" not in constraints_block
        assert "Vault-9 HSM rotation window" in prospective_block

    @pytest.mark.asyncio
    async def test_speculative_probe_preserves_budget_and_cas_delivery_is_single_fire(
        self,
    ) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        registry = get_tenant_resonance_registry()
        registry.invalidate("t1")
        try:
            cue_x = "deploying new microservice to production Kubernetes"
            insight_y = "Remember Vault-9 HSM rotation window freezes prod secrets on Fridays"
            cue_vec = [1.0, 0.0, 0.0]

            emb_client = SimpleNamespace(
                embed=AsyncMock(return_value=SimpleNamespace(embedding=cue_vec))
            )
            pstore = DMNProspectiveStore(
                store,
                embedding_client=emb_client,
                settings=_dmn_settings(prospective_default_max_fires=1),
            )
            ep = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Vault-9 maintenance happens every Friday afternoon.",
                    confidence=0.9,
                    importance=0.8,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )

            trig1 = await pstore.arm_trigger(
                "t1",
                condition_cue=cue_x,
                insight_summary=insight_y,
                verdict="prospective_trigger",
                confidence=0.9,
                source_episode_ids=[str(ep.id)],
                namespace="ns",
            )
            assert trig1 is not None

            # Speculative probing must NOT consume fire_count
            idx = TenantResonanceIndex.from_records("t1", [ep, trig1], namespace="ns")
            registry.put(idx)
            probe_env = SubconsciousProbeEngine().probe_sync(
                tenant_id="t1",
                index=idx,
                probe_id=1,
                start_tok_idx=0,
                end_tok_idx=5,
                clause_text=cue_x,
                query_embedding=cue_vec,
                namespace="ns",
            )
            assert any(c.memory_id == str(trig1.id) for c in probe_env.candidates)
            states = await store.dmn_list_active_trigger_states("t1")
            assert states[str(trig1.id)]["state"] == "armed"
            assert states[str(trig1.id)]["fire_count"] == 0

            # Concurrent SQL CAS consumption on max_fires=1: only ONE succeeds
            res_a, res_b = await asyncio.gather(
                store.dmn_try_consume_trigger(str(trig1.id)),
                store.dmn_try_consume_trigger(str(trig1.id)),
            )
            winners = [r for r in (res_a, res_b) if r is not None]
            losers = [r for r in (res_a, res_b) if r is None]
            assert len(winners) == 1
            assert len(losers) == 1
            assert winners[0]["state"] == "consumed"
            assert winners[0]["fire_count"] == 1

            stored1 = await store.get_by_id(trig1.id)
            assert stored1 is not None
            assert stored1.status == MemoryStatus.ARCHIVED

            # DMNProspectiveStore.try_consume_on_delivery invalidates TenantResonanceRegistry
            trig2 = await pstore.arm_trigger(
                "t1",
                condition_cue="migrating postgres cluster during weekend cutover",
                insight_summary="Snapshot read replicas before weekend Postgres cutover",
                verdict="prospective_trigger",
                confidence=0.9,
                source_episode_ids=[str(ep.id)],
                namespace="ns",
            )
            assert trig2 is not None
            registry.put(TenantResonanceIndex.from_records("t1", [ep, trig2], namespace="ns"))
            assert registry.get("t1", "ns") is not None

            assert await pstore.try_consume_on_delivery("t1", trig2.id) is True
            assert await pstore.try_consume_on_delivery("t1", trig2.id) is False
            assert registry.get("t1", "ns") is None
            stored2 = await store.get_by_id(trig2.id)
            assert stored2 is not None
            assert stored2.status == MemoryStatus.ARCHIVED

            # MemoryRetriever._consume_dmn_prospective_triggers also consumes on committed read
            trig3 = await pstore.arm_trigger(
                "t1",
                condition_cue="restarting redis cache nodes in production",
                insight_summary="Flush ephemeral queue locks before restarting production Redis",
                verdict="prospective_trigger",
                confidence=0.9,
                source_episode_ids=[str(ep.id)],
                namespace="ns",
            )
            assert trig3 is not None
            hipp = HippocampalStore(vector_store=store, embedding_client=emb_client)
            neo = NeocorticalStore(
                graph_store=SQLiteGraphStore(store), fact_store=SQLiteFactStore(store)
            )
            retriever = MemoryRetriever(hippocampal=hipp, neocortical=neo)
            registry.put(TenantResonanceIndex.from_records("t1", [ep, trig3], namespace="ns"))
            await retriever._consume_dmn_prospective_triggers(
                "t1",
                [RetrievedMemory(record=trig3, relevance_score=0.95, retrieval_source="vector")],
            )
            assert await store.dmn_try_consume_trigger(str(trig3.id)) is None
            assert registry.get("t1", "ns") is None
        finally:
            registry.invalidate("t1")
            await store.close()


class TestOutreachDispatcherSSEAndSSRF:
    @pytest.mark.asyncio
    async def test_outreach_enqueue_dedup_and_daily_cap(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            dispatcher = ProactiveOutreachDispatcher(
                store,
                settings=_dmn_settings(
                    outreach_min_confidence=0.75,
                    max_outreach_per_day=2,
                    outreach_cooldown_hours=48.0,
                ),
            )

            # Low urgency recurring_pattern is skipped unless forced
            skipped = await dispatcher.enqueue(
                "t1",
                verdict="recurring_pattern",
                urgency="low",
                confidence=0.90,
                insight_summary="Minor pattern",
                source_ids=["ep-0"],
            )
            assert skipped is None

            first = await dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.88,
                insight_summary="Vault-9 HSM freezes secrets on Fridays",
                source_ids=["ep-1", "ep-2"],
                condition_cue="deploying microservice to prod",
                namespace="ns",
            )
            assert first is not None
            assert first.status == "pending"

            # Duplicate dedup_key (same verdict + sorted source_ids) is suppressed
            dup = await dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.91,
                insight_summary="Vault-9 HSM freezes secrets on Fridays",
                source_ids=["ep-2", "ep-1"],
                namespace="ns",
            )
            assert dup is None

            second = await dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.89,
                insight_summary="Second high urgency alert",
                source_ids=["ep-3"],
                namespace="ns",
            )
            assert second is not None

            # Daily cap (max_outreach_per_day=2) blocks 3rd item
            capped = await dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.95,
                insight_summary="Third alert exceeds daily cap",
                source_ids=["ep-4"],
                namespace="ns",
            )
            assert capped is None

            queued = await dispatcher.list_outreach("t1", namespace="ns", status="pending")
            assert len(queued) == 2
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_outreach_snooze_auto_unsnooze_and_dismiss_suppression(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            dispatcher = ProactiveOutreachDispatcher(
                store,
                settings=_dmn_settings(max_outreach_per_day=10, outreach_cooldown_hours=48.0),
            )
            item = await dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.88,
                insight_summary="Check TLS cert expiry before Friday deploy.",
                source_ids=["ep-10"],
                namespace="ns",
            )
            assert item is not None

            snoozed = await dispatcher.ack_outreach(
                "t1", item.id, action="snooze", snooze_seconds=60
            )
            assert snoozed is not None
            assert snoozed.status == "snoozed"
            assert snoozed.snooze_until is not None

            assert await dispatcher.list_outreach("t1", status="pending") == []
            assert len(await dispatcher.list_outreach("t1", status="snoozed")) == 1

            # Advance clock past snooze_until -> auto-unsnoozes back to pending
            future = datetime.now(UTC) + timedelta(seconds=61)
            unsnoozed_rows = await store.dmn_list_outreach("t1", status="pending", now=future)
            assert len(unsnoozed_rows) == 1
            assert unsnoozed_rows[0]["id"] == item.id
            assert unsnoozed_rows[0]["status"] == "pending"

            # Dismiss suppresses re-creation for same dedup_key within cooldown
            dismissed = await dispatcher.ack_outreach("t1", item.id, action="dismiss")
            assert dismissed is not None
            assert dismissed.status == "dismissed"

            recreated = await dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.92,
                insight_summary="Check TLS cert expiry before Friday deploy.",
                source_ids=["ep-10"],
                namespace="ns",
            )
            assert recreated is None
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_subscribe_outreach_sse_receives_newly_enqueued_item_immediately(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            worker = DMNWorker(store, settings=_dmn_settings())
            sub = worker.subscribe_outreach("t1", namespace="ns")

            async def _read_one() -> Any:
                return await anext(sub)

            consumer_task = asyncio.create_task(_read_one())
            await asyncio.sleep(0)

            enqueued = await worker.outreach_dispatcher.enqueue(
                "t1",
                verdict="prospective_trigger",
                urgency="high",
                confidence=0.88,
                insight_summary="Live SSE outreach notification",
                source_ids=["ep-sse-1"],
                namespace="ns",
            )
            assert enqueued is not None

            received = await asyncio.wait_for(consumer_task, timeout=1.0)
            assert received.id == enqueued.id
            assert received.message == "Live SSE outreach notification"
            await sub.aclose()
        finally:
            await store.close()

    def test_validate_webhook_url_ssrf_blocks_disallowed_vectors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Plain http blocked when allow_http_dev=False
        with pytest.raises(ValueError, match="scheme"):
            validate_webhook_url_ssrf("http://hooks.example.com/hook", allow_http_dev=False)

        # 2. Embedded credentials blocked
        with pytest.raises(ValueError, match="credentials"):
            validate_webhook_url_ssrf("https://user:pass@example.com/hook")

        # 3. Unallowed host blocked when allowed_hosts is configured
        with pytest.raises(ValueError, match="allowed_hosts"):
            validate_webhook_url_ssrf(
                "https://evil.example.com/hook",
                allowed_hosts=["hooks.example.com"],
            )

        # 4. Private / loopback / link-local / IMDS / IPv4-mapped IPv6 addresses blocked
        disallowed_ips = [
            (socket.AF_INET, "127.0.0.1"),
            (socket.AF_INET, "10.0.0.5"),
            (socket.AF_INET, "192.168.1.1"),
            (socket.AF_INET, "169.254.169.254"),
            (socket.AF_INET6, "::1"),
            (socket.AF_INET6, "::ffff:169.254.169.254"),
        ]
        for family, ip_str in disallowed_ips:
            sockaddr = (ip_str, 443) if family == socket.AF_INET else (ip_str, 443, 0, 0)
            monkeypatch.setattr(
                socket,
                "getaddrinfo",
                lambda *_a, _fam=family, _sa=sockaddr, **_kw: [
                    (_fam, socket.SOCK_STREAM, 6, "", _sa)
                ],
            )
            with pytest.raises(ValueError, match="disallowed IP"):
                validate_webhook_url_ssrf("https://webhook.example.com/hook")

        # 5. Public IP passes
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *_a, **_kw: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
            ],
        )
        assert (
            validate_webhook_url_ssrf(
                "https://hooks.example.com/hook",
                allowed_hosts=["hooks.example.com"],
            )
            == "https://hooks.example.com/hook"
        )

    def test_validate_webhook_url_ssrf_loopback_exemption_and_dns_rebinding_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _mock_dns(mapping: dict[str, list[tuple[int, str, int]]]) -> None:
            def _fake_getaddrinfo(
                host: str, port: int, *_args: Any, **_kwargs: Any
            ) -> list[tuple[int, int, int, str, tuple[Any, ...]]]:
                entries = mapping[host]
                out: list[tuple[int, int, int, str, tuple[Any, ...]]] = []
                for fam, ip_str, p in entries:
                    sa = (ip_str, p) if fam == socket.AF_INET else (ip_str, p, 0, 0)
                    out.append((fam, socket.SOCK_STREAM, 6, "", sa))
                return out

            monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)

        _mock_dns(
            {
                "127.0.0.1": [(socket.AF_INET, "127.0.0.1", 18789)],
                "localhost": [
                    (socket.AF_INET, "127.0.0.1", 18789),
                    (socket.AF_INET6, "::1", 18789),
                ],
                "::1": [(socket.AF_INET6, "::1", 18789)],
                "evil-rebind.example.com": [(socket.AF_INET, "127.0.0.1", 18789)],
                "169.254.169.254": [(socket.AF_INET, "169.254.169.254", 80)],
                "10.0.0.5": [(socket.AF_INET, "10.0.0.5", 80)],
                "192.168.1.10": [(socket.AF_INET, "192.168.1.10", 80)],
                "0.0.0.0": [(socket.AF_INET, "0.0.0.0", 18789)],
            }
        )

        # Allowed canonical loopback hosts when allow_http_dev=True and explicitly allowlisted
        assert (
            validate_webhook_url_ssrf(
                "http://127.0.0.1:18789/hook",
                allow_http_dev=True,
                allowed_hosts=["127.0.0.1"],
            )
            == "http://127.0.0.1:18789/hook"
        )
        assert (
            validate_webhook_url_ssrf(
                "http://localhost:18789/hook",
                allow_http_dev=True,
                allowed_hosts=["localhost"],
            )
            == "http://localhost:18789/hook"
        )
        assert (
            validate_webhook_url_ssrf(
                "http://[::1]:18789/hook",
                allow_http_dev=True,
                allowed_hosts=["[::1]"],
            )
            == "http://[::1]:18789/hook"
        )
        assert (
            validate_webhook_url_ssrf(
                "http://[::1]:18789/hook",
                allow_http_dev=True,
                allowed_hosts=["::1"],
            )
            == "http://[::1]:18789/hook"
        )

        # Blocked when allow_http_dev=True without non-empty allowed_hosts
        for missing_allow in (None, []):
            with pytest.raises(ValueError, match="disallowed IP"):
                validate_webhook_url_ssrf(
                    "http://127.0.0.1:18789/hook",
                    allow_http_dev=True,
                    allowed_hosts=missing_allow,
                )

        # Blocked when allow_http_dev=False even for https + allowlisted 127.0.0.1
        with pytest.raises(ValueError, match="disallowed IP"):
            validate_webhook_url_ssrf(
                "https://127.0.0.1:18789/hook",
                allow_http_dev=False,
                allowed_hosts=["127.0.0.1"],
            )

        # DNS-rebinding guard: non-loopback hostname resolving to 127.0.0.1 must be blocked
        with pytest.raises(ValueError, match="disallowed IP"):
            validate_webhook_url_ssrf(
                "http://evil-rebind.example.com:18789/hook",
                allow_http_dev=True,
                allowed_hosts=["evil-rebind.example.com"],
            )

        # Link-local, RFC1918 private, and unspecified 0.0.0.0 blocked even when allowlisted
        for url, host in (
            ("http://169.254.169.254/latest/meta-data/", "169.254.169.254"),
            ("http://10.0.0.5/hook", "10.0.0.5"),
            ("http://192.168.1.10/hook", "192.168.1.10"),
            ("http://0.0.0.0:18789/hook", "0.0.0.0"),
        ):
            with pytest.raises(ValueError, match="disallowed IP"):
                validate_webhook_url_ssrf(
                    url,
                    allow_http_dev=True,
                    allowed_hosts=[host],
                )

    @pytest.mark.asyncio
    async def test_dispatch_webhook_attaches_valid_hmac_signature_and_no_redirects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *_a, **_kw: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
            ],
        )
        captured: dict[str, Any] = {}

        class _FakeAsyncClient:
            def __init__(self, **kwargs: Any) -> None:
                captured["client_kwargs"] = kwargs

            async def __aenter__(self) -> _FakeAsyncClient:
                return self

            async def __aexit__(self, *_exc: Any) -> None:
                return None

            async def post(
                self, url: str, *, content: bytes, headers: dict[str, str]
            ) -> SimpleNamespace:
                captured["url"] = url
                captured["content"] = content
                captured["headers"] = headers
                return SimpleNamespace(status_code=200)

        monkeypatch.setattr("src.dmn.prospective_queue.httpx.AsyncClient", _FakeAsyncClient)

        secret = "super-secret-signing-key"
        ok = await dispatch_webhook(
            "https://hooks.example.com/dmn",
            {"id": "out-1", "message": "Remember Vault-9 HSM freeze"},
            secret=secret,
            delivery_id="deliv-123",
        )
        assert ok is True
        assert captured["client_kwargs"]["follow_redirects"] is False
        assert captured["headers"]["X-CML-Delivery-ID"] == "deliv-123"

        sig_header = captured["headers"]["X-CML-Signature"]
        parts = dict(part.split("=", 1) for part in sig_header.split(","))
        expected_v1 = hmac.new(
            secret.encode("utf-8"),
            f"{parts['t']}.".encode() + captured["content"],
            hashlib.sha256,
        ).hexdigest()
        assert parts["v1"] == expected_v1


class TestForgettingCrossStoreEvidencePinning:
    @pytest.mark.asyncio
    async def test_forgetting_executor_skips_pinned_episodes_until_trigger_consumed(self) -> None:
        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            fact_store = SQLiteFactStore(store)
            old_ts = datetime.now(UTC) - timedelta(days=90)

            ep_trig = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Old episode referenced by an armed DMN prospective trigger for Vault-9.",
                    confidence=0.1,
                    importance=0.05,
                    timestamp=old_ts,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            ep_fact = await store.upsert(
                MemoryRecordCreate(
                    tenant_id="t1",
                    namespace="ns",
                    type=MemoryType.EPISODIC_EVENT,
                    text="Old episode referenced by a current semantic fact in neocortical store.",
                    confidence=0.1,
                    importance=0.05,
                    timestamp=old_ts,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )

            emb_client = SimpleNamespace(
                embed=AsyncMock(return_value=SimpleNamespace(embedding=[1.0, 0.0, 0.0]))
            )
            pstore = DMNProspectiveStore(
                store,
                embedding_client=emb_client,
                settings=_dmn_settings(prospective_default_max_fires=1),
            )
            trigger = await pstore.arm_trigger(
                "t1",
                condition_cue="deploying new microservice to production Kubernetes",
                insight_summary="Remember Vault-9 HSM rotation freezes prod secrets on Fridays",
                verdict="prospective_trigger",
                confidence=0.9,
                source_episode_ids=[str(ep_trig.id)],
                namespace="ns",
            )
            assert trigger is not None

            await fact_store.upsert_fact(
                "t1",
                "user:infrastructure:vault_policy",
                "frozen on Fridays",
                confidence=0.95,
                evidence_ids=[str(ep_fact.id)],
            )

            assert await store.count_references_to(ep_trig.id) > 0
            assert await store.count_references_to(ep_fact.id) > 0

            # ForgettingWorker._get_dependency_counts also sees both pins
            worker = ForgettingWorker(store)
            dep_counts = await worker._get_dependency_counts("t1", [ep_trig, ep_fact])
            assert dep_counts[str(ep_trig.id)] > 0
            assert dep_counts[str(ep_fact.id)] > 0

            executor = ForgettingExecutor(store, compression_max_chars=30)
            for ep in (ep_trig, ep_fact):
                for action in (
                    ForgettingAction.COMPRESS,
                    ForgettingAction.SILENCE,
                    ForgettingAction.ARCHIVE,
                    ForgettingAction.DELETE,
                ):
                    res = await executor.execute(
                        [ForgettingOperation(action=action, memory_id=ep.id)]
                    )
                    assert res.operations_applied == 0
                    assert res.errors and "dependency" in res.errors[0].lower()
                    still_active = await store.get_by_id(ep.id)
                    assert still_active is not None
                    assert still_active.status == MemoryStatus.ACTIVE

            # Consume the prospective trigger -> ep_trig reference count drops to 0
            consumed = await store.dmn_try_consume_trigger(str(trigger.id))
            assert consumed is not None
            assert consumed["state"] == "consumed"
            assert await store.count_references_to(ep_trig.id) == 0
            # ep_fact remains pinned by semantic_facts (is_current=1)
            assert await store.count_references_to(ep_fact.id) > 0

            compress_res = await executor.execute(
                [ForgettingOperation(action=ForgettingAction.COMPRESS, memory_id=ep_trig.id)]
            )
            assert compress_res.compressed == 1
            assert compress_res.operations_applied == 1
            compressed_rec = await store.get_by_id(ep_trig.id)
            assert compressed_rec is not None
            assert compressed_rec.status == MemoryStatus.COMPRESSED

            # ep_fact is still blocked from deletion
            fact_del_res = await executor.execute(
                [ForgettingOperation(action=ForgettingAction.DELETE, memory_id=ep_fact.id)]
            )
            assert fact_del_res.deleted == 0
            assert fact_del_res.errors and "dependency" in fact_del_res.errors[0].lower()
        finally:
            await store.close()


class TestInMemoryAdapterAndWorkerGates:
    @pytest.mark.asyncio
    async def test_in_memory_dmn_store_adapter_full_lifecycle(self) -> None:
        from cml_contracts.models import DMNOutreachItem
        from src.dmn.prospective_queue import DMNStoreAdapter

        adapter = DMNStoreAdapter(None)
        st0 = await adapter.get_state("t-mem")
        assert st0["write_seq"] == 0

        seq1 = await adapter.bump_write_seq("t-mem")
        seq1 = await adapter.bump_write_seq("t-mem")
        assert seq1 == 2
        st1 = await adapter.update_state(
            "t-mem",
            last_explored_seq=2,
            last_cycle_at=datetime.now(UTC),
            tokens_delta=150,
            cycles_delta=1,
            preemptions_delta=1,
        )
        assert st1["last_explored_seq"] == 2
        assert st1["tokens_used_hour"] == 150
        assert st1["cycles_completed"] == 1
        assert st1["preemptions_count"] == 1

        await adapter.record_sampled_pairs(
            "t-mem", [("hash-1", "none"), ("hash-2", "recurring_pattern")]
        )
        hashes = await adapter.get_sampled_pair_hashes("t-mem")
        assert hashes == {"hash-1", "hash-2"}

        mid = str(uuid4())
        await adapter.register_prospective_trigger(
            "t-mem",
            mid,
            namespace="ns",
            condition_cue="cue x",
            insight_summary="insight y",
            evidence_ids=["ep-1"],
            max_fires=1,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        assert await adapter.count_armed_triggers("t-mem") == 1
        assert await adapter.try_consume_trigger("t-mem", mid) is True
        assert await adapter.try_consume_trigger("t-mem", mid) is False
        assert await adapter.count_armed_triggers("t-mem") == 0

        out_item = DMNOutreachItem(
            id=str(uuid4()),
            tenant_id="t-mem",
            namespace="ns",
            insight_type="prospective_trigger",
            title="Alert",
            message="Important collision",
            urgency="high",
            confidence=0.9,
            status="pending",
            evidence_ids=["ep-1"],
            created_at=datetime.now(UTC),
        )
        created = await adapter.enqueue_outreach(
            out_item, dedup_key="dk-1", max_per_day=5, cooldown_hours=24.0
        )
        assert created is not None
        assert (
            await adapter.enqueue_outreach(
                out_item, dedup_key="dk-1", max_per_day=5, cooldown_hours=24.0
            )
            is None
        )
        assert await adapter.count_pending_outreach("t-mem") == 1
        listed = await adapter.list_outreach("t-mem", namespace="ns", status="pending")
        assert len(listed) == 1

        snoozed = await adapter.ack_outreach(
            "t-mem", out_item.id, action="snooze", snooze_seconds=60
        )
        assert snoozed is not None and snoozed.status == "snoozed"
        acked = await adapter.ack_outreach("t-mem", out_item.id, action="ack", feedback_note="ok")
        assert acked is not None and acked.status == "acked"
        await adapter.mark_outreach_webhook_delivered("t-mem", out_item.id)

        epoch = await adapter.acquire_lease("lease-k", "worker-1", 30.0)
        assert epoch is not None
        assert await adapter.acquire_lease("lease-k", "worker-2", 30.0) is None
        await adapter.release_lease("lease-k", "worker-1", epoch)
        assert await adapter.acquire_lease("lease-k", "worker-2", 30.0) is not None

    @pytest.mark.asyncio
    async def test_dmn_worker_gates_and_background_lifecycle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.core.config import get_settings

        store = SQLiteMemoryStore(db_path=":memory:")
        await store.initialize()
        try:
            # 1. Disabled gate
            monkeypatch.setenv("FEATURES__DMN_IDLE_ENABLED", "false")
            get_settings.cache_clear()
            worker_dis = DMNWorker(store)
            res_dis = await worker_dis.run_cycle("t-gate", force=False)
            assert res_dis.status == "disabled"
            st_dis = await worker_dis.get_status("t-gate")
            assert st_dis.state == "disabled"
            monkeypatch.setenv("FEATURES__DMN_IDLE_ENABLED", "true")
            get_settings.cache_clear()

            # 2. Cooldown & budget gates
            cfg = _dmn_settings(
                cooldown_seconds=600.0, max_tokens_per_hour=500, poll_interval_seconds=1.0
            )
            worker = DMNWorker(store, settings=cfg)
            await store.dmn_bump_write_seq("t-gate", delta=3)
            await store.dmn_update_state(
                "t-gate",
                last_explored_seq=1,
                last_cycle_at=datetime.now(UTC),
                tokens_delta=100,
            )
            res_cd = await worker.run_cycle("t-gate", force=False)
            assert res_cd.status == "cooldown"

            await store.dmn_update_state(
                "t-gate",
                last_cycle_at=datetime.now(UTC) - timedelta(seconds=1200),
                tokens_delta=600,
            )
            res_bud = await worker.run_cycle("t-gate", force=False)
            assert res_bud.status == "budget_exhausted"

            # 3. Background worker start/stop & poll_once
            await worker.start_background_worker()
            assert (await worker.get_status("t-gate")).scheduler_running is True
            await worker.poll_once()
            await worker.stop_background_worker()
            assert (await worker.get_status("t-gate")).scheduler_running is False
        finally:
            await store.close()
