"""Focused, fast, deterministic unit and embedded tests for CML v3.3 Round-5 safeguards."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

os.environ.setdefault("EMBEDDING_INTERNAL__PROVIDER", "mock")
os.environ.setdefault("FEATURES__USE_LLM_ENABLED", "false")

from cml.embedded import EmbeddedCognitiveMemoryLayer
from cml.embedded_utils import export_memories_async, import_memories_async
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import (
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
    RetrievedMemory,
)
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.working.chunker import SemchunkChunker
from src.retrieval.memory_retriever import _BG_ACCESS_TASKS
from src.retrieval.packet_builder import MemoryPacketBuilder
from src.retrieval.reality_monitor import (
    clear_contradiction_journal,
    get_contradiction_journal_coverage,
    record_contradiction,
)
from src.utils.embeddings import MockEmbeddingClient


@pytest.fixture(autouse=True)
def _fast_deterministic_chunker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid importing/downloading HuggingFace AutoTokenizer in unit tests."""
    monkeypatch.setattr(
        SemchunkChunker,
        "_get_chunker",
        lambda self: lambda text, overlap=0.0: [text] if text.strip() else [],
    )


def _make_record(
    *,
    tenant_id: str = "t-r5",
    text: str,
    memory_type: MemoryType = MemoryType.EPISODIC_EVENT,
    key: str | None = None,
    confidence: float = 0.85,
    importance: float = 0.75,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    metadata: dict[str, Any] | None = None,
    supersedes_id: Any = None,
    context_tags: list[str] | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        type=memory_type,
        text=text,
        key=key,
        context_tags=list(context_tags or []),
        metadata=dict(metadata or {}),
        timestamp=datetime.now(UTC),
        confidence=confidence,
        importance=importance,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        status=status,
        supersedes_id=supersedes_id,
    )


async def _create_orchestrator(
    tmp_path: Path,
) -> tuple[MemoryOrchestrator, SQLiteMemoryStore, MockEmbeddingClient]:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "unit_r5.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    orch = await MemoryOrchestrator.create_lite(store, emb, None)
    return orch, store, emb


async def _drain_bg_access_tasks() -> None:
    if _BG_ACCESS_TASKS:
        await asyncio.gather(*list(_BG_ACCESS_TASKS), return_exceptions=True)


def _packet_texts(packet: Any) -> list[str]:
    texts: list[str] = []
    for attr in (
        "memories",
        "all_memories",
        "constraints",
        "facts",
        "recent_episodes",
        "preferences",
        "procedures",
    ):
        items = getattr(packet, attr, None)
        if not items:
            continue
        for item in items:
            rec = getattr(item, "record", None)
            txt = getattr(rec, "text", None) if rec is not None else getattr(item, "text", None)
            if isinstance(txt, str) and txt:
                texts.append(txt)
    return texts


# =====================================================================
# #140 Export-borne tombstones & 2-pass non-resurrecting import
# =====================================================================


@pytest.mark.asyncio
async def test_export_memories_emits_tombstones_jsonl_and_json_zero_plaintext_hard_delete(
    tmp_path: Path,
) -> None:
    keep_txt = "Primary PostgreSQL database uses pgvector HNSW index."
    soft_txt = "Temporary debug flag X-TRACE-BETA enabled for worker-7."
    hard_txt = "Sensitive legacy API token sk_retired_topsecret_888 revoked."

    jsonl_path = tmp_path / "bundle.jsonl"
    json_path = tmp_path / "bundle.json"

    async with EmbeddedCognitiveMemoryLayer(
        db_path=str(tmp_path / "src.db"),
        embedding_provider="mock",
    ) as src:
        w_keep = await src.write(keep_txt)
        w_soft = await src.write(soft_txt)
        w_hard = await src.write(hard_txt)
        assert w_keep.memory_id is not None
        assert w_soft.memory_id is not None
        assert w_hard.memory_id is not None

        await src._orchestrator.hippocampal.store.delete(w_soft.memory_id, hard=False)
        await src.forget(memory_ids=[w_hard.memory_id], action="delete")

        n_jsonl = await export_memories_async(src, str(jsonl_path), format="jsonl")
        n_json = await export_memories_async(src, str(json_path), format="json")

    assert n_jsonl >= 3
    assert n_json == n_jsonl

    jsonl_items = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    json_items = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(jsonl_items) == len(json_items)

    raw_jsonl = jsonl_path.read_text(encoding="utf-8")
    assert "sk_retired_topsecret_888" not in raw_jsonl

    tombstones = [
        it
        for it in jsonl_items
        if it.get("_record_kind") == "tombstone" or it.get("status") == "deleted"
    ]
    assert len(tombstones) >= 2
    hard_tombstones = [it for it in jsonl_items if it.get("_record_kind") == "tombstone"]
    assert len(hard_tombstones) >= 1
    assert all(not it.get("text") for it in hard_tombstones)


@pytest.mark.asyncio
async def test_import_fresh_target_non_resurrection_jsonl_and_json(tmp_path: Path) -> None:
    keep_txt = "Production cluster deploys in eu-central-1."
    soft_txt = "Ephemeral feature flag FF_CANARY_Z was toggled on."
    hard_txt = "Revoked credential token tok_999_old cleared."

    async with EmbeddedCognitiveMemoryLayer(
        db_path=str(tmp_path / "src.db"),
        embedding_provider="mock",
    ) as src:
        w_keep = await src.write(keep_txt)
        w_soft = await src.write(soft_txt)
        w_hard = await src.write(hard_txt)
        assert w_keep.memory_id and w_soft.memory_id and w_hard.memory_id
        await src._orchestrator.hippocampal.store.delete(w_soft.memory_id, hard=False)
        await src.forget(memory_ids=[w_hard.memory_id], action="delete")
        await export_memories_async(src, str(tmp_path / "export.jsonl"), format="jsonl")
        await export_memories_async(src, str(tmp_path / "export.json"), format="json")

    for idx, bundle in enumerate((tmp_path / "export.jsonl", tmp_path / "export.json")):
        async with EmbeddedCognitiveMemoryLayer(
            db_path=str(tmp_path / f"dst_fresh_{idx}.db"),
            embedding_provider="mock",
        ) as dst:
            await import_memories_async(dst, str(bundle))
            recs = await dst._orchestrator.hippocampal.store.scan(
                tenant_id=dst._config.tenant_id, limit=100, offset=0
            )
            active_texts = {r.text for r in recs if r.status == MemoryStatus.ACTIVE}
            assert keep_txt in active_texts
            assert soft_txt not in active_texts
            assert hard_txt not in active_texts

            res_keep = await dst.read(keep_txt, max_results=5)
            res_soft = await dst.read(soft_txt, max_results=5)
            res_hard = await dst.read(hard_txt, max_results=5)
            assert any(keep_txt in t for t in _packet_texts(res_keep))
            assert not any(soft_txt in t for t in _packet_texts(res_soft))
            assert not any(hard_txt in t for t in _packet_texts(res_hard))


@pytest.mark.asyncio
async def test_import_stale_target_purges_episodic_facts_and_working_memory(
    tmp_path: Path,
) -> None:
    keep_txt = "Billing service settles invoices in EUR."
    soft_txt = "Stale soft-deleted gateway setting port 7001."
    hard_txt = "Stale hard-deleted SSH key ssh-rsa AAAAB3_retired."
    bundle_path = tmp_path / "stale_sync.jsonl"

    async with EmbeddedCognitiveMemoryLayer(
        db_path=str(tmp_path / "src.db"),
        embedding_provider="mock",
    ) as src:
        w_keep = await src.write(keep_txt)
        w_soft = await src.write(soft_txt)
        w_hard = await src.write(hard_txt)
        assert w_keep.memory_id and w_soft.memory_id and w_hard.memory_id
        await src._orchestrator.hippocampal.store.delete(w_soft.memory_id, hard=False)
        await src.forget(memory_ids=[w_hard.memory_id], action="delete")
        await export_memories_async(src, str(bundle_path), format="jsonl")

    async with EmbeddedCognitiveMemoryLayer(
        db_path=str(tmp_path / "dst_stale.db"),
        embedding_provider="mock",
    ) as dst_stale:
        tenant = dst_stale._config.tenant_id
        st_soft = await dst_stale.write(soft_txt, session_id="stale-sess")
        st_hard = await dst_stale.write(hard_txt, session_id="stale-sess")
        assert st_soft.memory_id and st_hard.memory_id

        # Attach a single-source semantic fact backed by the stale hard-deleted episode
        await dst_stale._orchestrator.neocortical.facts.upsert_fact(
            tenant,
            "user:credential:legacy_ssh",
            "ssh-rsa AAAAB3_retired",
            evidence_ids=[str(st_hard.memory_id)],
        )
        wm = dst_stale._orchestrator.working_memory
        assert wm is not None
        assert any(
            soft_txt in c.text or hard_txt in c.text
            for c, _score in wm.search_active_chunks(tenant, "stale", top_k=10)
        )

        await import_memories_async(dst_stale, str(bundle_path))

        recs = await dst_stale._orchestrator.hippocampal.store.scan(
            tenant_id=tenant, limit=100, offset=0
        )
        active_texts = {r.text for r in recs if r.status == MemoryStatus.ACTIVE}
        assert keep_txt in active_texts
        assert soft_txt not in active_texts
        assert hard_txt not in active_texts

        facts = await dst_stale._orchestrator.neocortical.facts.search_facts(
            tenant, "user:credential:legacy_ssh"
        )
        assert facts == []
        assert wm.search_active_chunks(tenant, "stale gateway ssh-rsa", top_k=10) == []


# =====================================================================
# #146 Correction-first supersession retrieval window
# =====================================================================


@pytest.mark.asyncio
async def test_supersession_stamps_superseded_by_id_keeps_parent_active(
    tmp_path: Path,
) -> None:
    _, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-sup-link"
        old_txt = "Billing service port is 8080 on internal-net"
        new_txt = "Billing service port is 9090 on internal-net"
        old_rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=old_txt,
                embedding=(await emb.embed(old_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        new_rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=new_txt,
                embedding=(await emb.embed(new_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                supersedes_id=old_rec.id,
            )
        )
        fetched_old = await store.get_by_id(old_rec.id)
        assert fetched_old is not None
        assert fetched_old.status == MemoryStatus.ACTIVE
        assert (fetched_old.metadata or {}).get("superseded_by_id") == str(new_rec.id)
        assert (fetched_old.metadata or {}).get("superseded_at")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_supersession_vocabulary_shift_swaps_successor_preserves_manifest(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-sup-vocab"
        old_txt = "Legacy webhook credential stored in Vault path secret/hooks-v1"
        new_txt = "Rotated to AWS Secrets Manager key prod/events-hmac"
        old_rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=old_txt,
                embedding=(await emb.embed(old_txt)).embedding,
                confidence=0.92,
                importance=0.85,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=new_txt,
                embedding=(await emb.embed(new_txt)).embedding,
                confidence=0.92,
                importance=0.85,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                supersedes_id=old_rec.id,
            )
        )

        pkt = await orch.read(
            tenant,
            query="Where is the legacy webhook credential stored in Vault?",
            max_results=3,
        )
        joined = "\n".join(_packet_texts(pkt))
        assert "AWS Secrets Manager" in joined
        assert "secret/hooks-v1" not in joined

        manifest = pkt.retrieval_meta["completeness_manifest"]
        assert manifest["population_conserved"] is True
        assert manifest["tombstones_hidden"] >= 1
        assert set(pkt.retrieval_meta["exclusion_summary"].keys()) == {
            "candidates_considered",
            "quarantined",
            "injected",
            "dropped_by_budget_or_rank",
        }
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_supersession_multihop_chain_serves_terminal_only(tmp_path: Path) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-sup-chain"
        m1_txt = "Stage 1 cache endpoint memcached-alpha:11211"
        m2_txt = "Stage 2 replaced by redis-beta:6379"
        m3_txt = "Stage 3 migrated permanently to valkey-gamma:6380"
        m1 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=m1_txt,
                embedding=(await emb.embed(m1_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        m2 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=m2_txt,
                embedding=(await emb.embed(m2_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                supersedes_id=m1.id,
            )
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=m3_txt,
                embedding=(await emb.embed(m3_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                supersedes_id=m2.id,
            )
        )
        pkt = await orch.read(tenant, query="What is memcached-alpha endpoint?", max_results=3)
        joined = "\n".join(_packet_texts(pkt))
        assert "valkey-gamma:6380" in joined
        assert "memcached-alpha:11211" not in joined
        assert "redis-beta:6379" not in joined
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_supersession_quarantined_successor_does_not_suppress_active_parent(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-sup-quar"
        parent_txt = "Primary DNS resolver is 10.0.0.53"
        quar_txt = "Unverified candidate DNS resolver 10.99.99.53"
        parent = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=parent_txt,
                embedding=(await emb.embed(parent_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=quar_txt,
                embedding=(await emb.embed(quar_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                metadata={"epistemic_state": "quarantined"},
                supersedes_id=parent.id,
            )
        )
        fetched_parent = await store.get_by_id(parent.id)
        assert fetched_parent is not None
        assert "superseded_by_id" not in (fetched_parent.metadata or {})

        pkt = await orch.read(tenant, query="Primary DNS resolver 10.0.0.53", max_results=5)
        joined = "\n".join(_packet_texts(pkt))
        assert "10.0.0.53" in joined
        assert "10.99.99.53" not in joined
    finally:
        await store.close()


def test_packet_builder_resolves_in_batch_supersession() -> None:
    old_rec = _make_record(text="Old billing currency USD")
    new_rec = _make_record(text="Updated billing currency EUR", supersedes_id=old_rec.id)
    mems = [
        RetrievedMemory(record=old_rec, relevance_score=0.92, retrieval_source="vector"),
        RetrievedMemory(record=new_rec, relevance_score=0.45, retrieval_source="vector"),
    ]
    pkt = MemoryPacketBuilder().build(mems, query="billing currency")
    texts = [m.record.text for m in pkt.all_memories]
    assert "Updated billing currency EUR" in texts
    assert "Old billing currency USD" not in texts


# =====================================================================
# #128 Choice-set enumeration preservation
# =====================================================================


@pytest.mark.parametrize(
    ("sources", "summary"),
    [
        (["Supported UI themes are Original, Modern, and Mono."], "The UI supports three themes."),
        (
            ["Valid deployment regions: us-east, eu-west, ap-south."],
            "Supports 3 deployment regions.",
        ),
        (
            ["Select export format from json/jsonl/parquet."],
            "Select one of the three export formats.",
        ),
    ],
)
def test_choice_set_collapse_comma_colon_slash_flagged_advisory(
    sources: list[str],
    summary: str,
) -> None:
    res = evaluate_compaction_fidelity(sources, summary)
    lp = res["loss_profile"]
    assert lp["dropped_choice_sets"] >= 1
    assert "COMPRESSED" in lp["drift_polarities"]
    assert res["advisory_only"] is True
    assert any(sp["modality"] == "choice_set" for sp in res["preserved_decision_spans"])


def test_choice_set_retained_or_ordinary_prose_unflagged() -> None:
    retained = evaluate_compaction_fidelity(
        ["Valid deployment regions: us-east, eu-west, ap-south."],
        "Valid deployment regions are us-east, eu-west, and ap-south.",
    )
    assert retained["loss_profile"]["dropped_choice_sets"] == 0
    assert retained["advisory_only"] is False

    prose = evaluate_compaction_fidelity(["We fixed bugs yesterday."], "Bugs were fixed.")
    assert prose["loss_profile"]["dropped_choice_sets"] == 0
    assert prose["advisory_only"] is False


# =====================================================================
# #132 Failed-trace laundering guard
# =====================================================================


@pytest.mark.parametrize(
    ("sources", "summary", "src_meta"),
    [
        (
            [
                "Scan printed 42 matching rows before dying with exit code 137 (SIGKILL, partial stdout)."
            ],
            "Scan found 42 matching rows.",
            None,
        ),
        (
            ["Migration script output 12 tables updated then timed out after 30s."],
            "Migration script updated 12 tables.",
            None,
        ),
        (
            ["Worker emitted 8 records before Traceback: ConnectionResetError."],
            "Worker emitted 8 records.",
            None,
        ),
        (
            ["Query returned 19 items from shard-1."],
            "Query returned 19 items from shard-1.",
            [{"exit_code": 1, "record_class": "trace"}],
        ),
    ],
)
def test_failed_trace_laundering_guard_catches_nonzero_timeout_traceback_and_meta(
    sources: list[str],
    summary: str,
    src_meta: list[dict[str, Any]] | None,
) -> None:
    res = evaluate_compaction_fidelity(sources, summary, source_metadata=src_meta)
    lp = res["loss_profile"]
    assert lp["laundered_trace_to_result"] is True
    assert "LAUNDERED_TRACE" in lp["drift_polarities"]
    assert res["advisory_only"] is True
    assert any(sp["modality"] == "failed_trace" for sp in res["preserved_decision_spans"])


def test_failed_trace_guard_allows_clean_exit_zero() -> None:
    res = evaluate_compaction_fidelity(
        ["Command completed with exit code 0 and wrote 5 files."],
        "Command wrote 5 files.",
        source_metadata=[{"exit_code": 0, "record_class": "trace"}],
    )
    assert res["loss_profile"]["laundered_trace_to_result"] is False
    assert "LAUNDERED_TRACE" not in res["loss_profile"]["drift_polarities"]


# =====================================================================
# #123 Self-witnessing recency isolation & contradiction eviction timestamp
# =====================================================================


@pytest.mark.asyncio
async def test_read_record_access_false_orchestrator_and_embedded_keeps_zero_access_count(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-rec-off"
        txt = "PostgreSQL max_connections parameter is 400 on primary."
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        pkt = await orch.read(tenant, query=txt, max_results=5, record_access=False)
        await _drain_bg_access_tasks()
        assert any(txt in t for t in _packet_texts(pkt))
        after = await store.get_by_id(rec.id)
        assert after is not None
        assert after.access_count == 0
    finally:
        await store.close()

    async with EmbeddedCognitiveMemoryLayer(
        db_path=str(tmp_path / "emb_rec.db"),
        embedding_provider="mock",
    ) as client:
        w = await client.write("Redis eviction policy set to allkeys-lru.")
        assert w.memory_id is not None
        resp = await client.read("Redis eviction policy", max_results=5, record_access=False)
        await _drain_bg_access_tasks()
        assert any("allkeys-lru" in t for t in _packet_texts(resp))
        after_emb = await client._orchestrator.hippocampal.store.get_by_id(w.memory_id)
        assert after_emb is not None
        assert after_emb.access_count == 0


@pytest.mark.asyncio
async def test_quarantine_audit_read_include_pending_does_not_self_witness(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-rec-pend"
        pend_txt = "Pending unverified BGP route reflector change 904."
        pend = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=pend_txt,
                embedding=(await emb.embed(pend_txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                metadata={"epistemic_state": "pending"},
            )
        )
        pkt = await orch.read(tenant, query=pend_txt, max_results=5, include_pending=True)
        await _drain_bg_access_tasks()
        assert any(pend_txt in t for t in _packet_texts(pkt))
        after = await store.get_by_id(pend.id)
        assert after is not None
        assert after.access_count == 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_normal_user_read_increments_access_count_and_batch_sql_increment(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-rec-on"
        txt = "Kafka consumer group timeout is 45 seconds."
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        pkt = await orch.read(tenant, query=txt, max_results=5)
        await _drain_bg_access_tasks()
        assert any(txt in t for t in _packet_texts(pkt))
        after = await store.get_by_id(rec.id)
        assert after is not None
        assert after.access_count >= 1

        ts = datetime.now(UTC) + timedelta(minutes=1)
        await store.increment_access_counts([rec.id], last_accessed_at=ts)
        after2 = await store.get_by_id(rec.id)
        assert after2 is not None
        assert after2.access_count >= 2
        assert after2.last_accessed_at is not None
    finally:
        await store.close()


def test_contradiction_journal_coverage_last_eviction_ts() -> None:
    clear_contradiction_journal()
    try:
        cov_empty = get_contradiction_journal_coverage()
        assert cov_empty["evicted_count"] == 0
        assert cov_empty["last_eviction_ts"] is None

        for i in range(260):
            record_contradiction(
                tenant_id="t-cj",
                query=f"q-{i}",
                conflict_type="test_conflict",
                detail=f"entry-{i}",
            )
        cov_full = get_contradiction_journal_coverage()
        assert cov_full["evicted_count"] == 4
        assert isinstance(cov_full["last_eviction_ts"], str)
        assert datetime.fromisoformat(cov_full["last_eviction_ts"]).tzinfo is not None
    finally:
        clear_contradiction_journal()


# =====================================================================
# #130 Scoped deletion acknowledgments & working-memory eviction
# =====================================================================


@pytest.mark.asyncio
async def test_forget_returns_scoped_deletion_ack_and_evicts_working_memory(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-ack-ok"
        txt = "Deprecated webhook callback /v1/legacy-hook must be removed."
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert orch.working_memory is not None
        await orch.working_memory.record_stored_records(tenant, "sess-ack", [rec])
        assert (
            len(orch.working_memory.search_active_chunks(tenant, "webhook callback", top_k=5)) == 1
        )

        res = await orch.forget(tenant, memory_ids=[rec.id], action="delete")
        assert res["affected_count"] == 1
        ack = res["deletion_ack"]
        assert ack["action"] == "delete"
        assert ack["affected_count"] == 1
        assert str(rec.id) in ack["target_ids"]
        assert ack["scoped_status"] == "fully_propagated"
        assert ack["failed_or_unverifiable_stores"] == []
        for expected_store in (
            "hippocampal_store",
            "neocortical_facts",
            "working_memory",
            "subconscious_cache",
        ):
            assert expected_store in ack["verified_stores"]
        assert ack["propagation_counts"]["working_memory_evicted"] >= 1
        assert orch.working_memory.search_active_chunks(tenant, "webhook callback", top_k=5) == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_forget_records_partial_unverified_when_substore_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-ack-fail"
        txt = "Obsolete staging API token sk_test_old_777"
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.EPISODIC_EVENT,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )

        async def _boom(*_args: Any, **_kwargs: Any) -> int:
            raise RuntimeError("neocortical replica timeout")

        monkeypatch.setattr(orch.neocortical.facts, "propagate_tombstones", _boom)

        res = await orch.forget(tenant, memory_ids=[rec.id], action="delete")
        assert res["affected_count"] == 1
        ack = res["deletion_ack"]
        assert ack["scoped_status"] == "partial_unverified"
        assert "neocortical_facts" in ack["failed_or_unverifiable_stores"]
        assert "hippocampal_store" in ack["verified_stores"]
    finally:
        await store.close()
