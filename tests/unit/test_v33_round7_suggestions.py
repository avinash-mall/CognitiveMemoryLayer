"""Focused, fast, deterministic unit and embedded tests for CML v3.3 Round-7 safeguards."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

os.environ.setdefault("EMBEDDING_INTERNAL__PROVIDER", "mock")
os.environ.setdefault("FEATURES__USE_LLM_ENABLED", "false")
os.environ.setdefault("OPENAI_MODEL", "")
os.environ.setdefault("LLM_INTERNAL__MODEL", "")

from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryRecord, MemoryRecordCreate, Provenance
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.procedural import (
    ProceduralMemoryEngine,
    _decode_pitfalls_from_storage,
    _encode_pitfalls_for_storage,
)
from src.memory.working.chunker import SemchunkChunker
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
    tenant_id: str = "t-r7",
    text: str,
    memory_type: MemoryType = MemoryType.PROCEDURE,
    metadata: dict[str, Any] | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        type=memory_type,
        text=text,
        context_tags=[],
        metadata=dict(metadata or {}),
        timestamp=datetime.now(UTC),
        confidence=0.85,
        importance=0.75,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        status=MemoryStatus.ACTIVE,
    )


async def _create_orchestrator(
    tmp_path: Path,
) -> tuple[MemoryOrchestrator, SQLiteMemoryStore, MockEmbeddingClient]:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "unit_r7.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    orch = await MemoryOrchestrator.create_lite(store, emb, None)
    return orch, store, emb


# =====================================================================
# #156 Origin-linked heuristics & tombstone propagation
# =====================================================================


def test_encode_decode_origin_ids_and_unverified_roundtrip() -> None:
    encoded = _encode_pitfalls_for_storage(
        ["Avoid running without backup"],
        contradiction_pair_key="skill:pair1",
        event_ref="ep-1",
        origin_episode_ids=["ep-1", "ep-2", "ep-1"],
        origin_unverified=True,
    )
    pitfalls, pair_k, ev_ref, orig_ids, unverified = _decode_pitfalls_from_storage(encoded)
    assert pitfalls == ["Avoid running without backup"]
    assert pair_k == "skill:pair1"
    assert ev_ref == "ep-1"
    assert orig_ids == ["ep-1", "ep-2"]
    assert unverified is True


@pytest.mark.asyncio
async def test_procedural_sqlite_hydration_roundtrip_and_to_dict(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "proc_r7.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    try:
        tenant = "t-r7-hyd"
        ep1 = str(uuid4())
        ep2 = str(uuid4())
        engine = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        sk = await engine.upsert_skill(
            tenant,
            "deploying worker queue",
            steps=["Drain inflight jobs before restart"],
            pitfalls=["Avoid SIGKILL before drain completes"],
            origin_episode_ids=[ep1, ep2],
        )
        assert sk.origin_episode_ids == [ep1, ep2]
        assert sk.origin_unverified is False
        d = sk.to_dict()
        assert d["origin_episode_ids"] == [ep1, ep2]
        assert d["origin_unverified"] is False
        assert "OriginStatus: origin-unverified" not in sk.format_playbook_line()

        # Re-hydrate fresh engine from SQLite
        rehyd = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        recalled = await rehyd.retrieve_skills(tenant, "deploying worker queue", top_k=3)
        assert len(recalled) == 1
        assert recalled[0].origin_episode_ids == [ep1, ep2]
        assert recalled[0].origin_unverified is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_procedural_tombstone_full_vs_partial_discount_and_hydration(
    tmp_path: Path,
) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "proc_tomb.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    try:
        tenant = "t-r7-tomb"
        ep1, ep2 = str(uuid4()), str(uuid4())
        engine = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        sk = await engine.upsert_skill(
            tenant,
            "database index rebuild",
            steps=["Build index CONCURRENTLY"],
            origin_episode_ids=[ep1, ep2],
        )
        assert sk.synaptic_weight == pytest.approx(1.0)

        # Partial loss: 1 of 2 origins forgotten -> 0.8x weight, stays verified
        affected_partial = await engine.propagate_tombstones(tenant, [ep1], action="delete")
        assert affected_partial == 1
        assert sk.origin_episode_ids == [ep2]
        assert sk.origin_unverified is False
        assert sk.synaptic_weight == pytest.approx(0.8)

        # Full loss: remaining origin forgotten -> origin_unverified=True + 0.5x discount
        affected_full = await engine.propagate_tombstones(tenant, [ep2], action="delete")
        assert affected_full == 1
        assert sk.origin_episode_ids == []
        assert sk.origin_unverified is True
        assert sk.synaptic_weight == pytest.approx(0.4)
        assert "OriginStatus: origin-unverified" in sk.format_playbook_line()

        # Re-hydrate to verify persisted origin_unverified state
        rehyd = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        recalled = await rehyd.retrieve_skills(tenant, "database index rebuild", top_k=3)
        assert recalled[0].origin_unverified is True
        assert recalled[0].origin_episode_ids == []
        assert recalled[0].synaptic_weight == pytest.approx(0.4)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reinforcement_does_not_clear_unverified_but_rederivation_does(
    tmp_path: Path,
) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "proc_reverify.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    try:
        tenant = "t-r7-reverify"
        ep_old = str(uuid4())
        ep_new = str(uuid4())
        engine = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        sk = await engine.upsert_skill(
            tenant,
            "cache warmup job",
            steps=["Preload hot tenant keys"],
            origin_episode_ids=[ep_old],
        )
        await engine.propagate_tombstones(tenant, [ep_old], action="delete")
        assert sk.origin_unverified is True

        # Plain reuse/reinforcement without explicit origin_episode_ids MUST NOT clear origin_unverified
        sk_reused = await engine.upsert_skill(
            tenant,
            "cache warmup job",
            steps=["Preload hot tenant keys"],
            weight_delta=0.1,
            is_success=True,
        )
        assert sk_reused.origin_unverified is True
        assert sk_reused.origin_episode_ids == []

        # Explicit re-derivation with new origin_episode_ids restores verified provenance
        sk_rederived = await engine.upsert_skill(
            tenant,
            "cache warmup job",
            steps=["Preload hot tenant keys"],
            origin_episode_ids=[ep_new],
        )
        assert sk_rederived.origin_unverified is False
        assert sk_rederived.origin_episode_ids == [ep_new]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_procedural_tombstone_matches_event_ref_fallback(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "proc_evref.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    try:
        tenant = "t-r7-evref"
        ep_id = str(uuid4())
        engine = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        sk = await engine.upsert_skill(
            tenant,
            "tls certificate rotation",
            steps=["Reload ingress after cert renew"],
            event_ref=ep_id,
        )
        assert ep_id in sk.origin_episode_ids
        affected = await engine.propagate_tombstones(tenant, [ep_id], action="delete")
        assert affected == 1
        assert sk.origin_unverified is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_compile_from_records_links_source_episode_ids(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "proc_compile.db"))
    await store.initialize()
    emb = MockEmbeddingClient(dimensions=384)
    try:
        tenant = "t-r7-compile"
        engine = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        r1 = _make_record(
            tenant_id=tenant,
            text="Run migration preflight before schema apply",
            metadata={
                "trigger_pattern": "schema apply",
                "action_sequence": ["Run migration preflight", "Apply SQL DDL"],
            },
        )
        compiled = await engine.compile_from_records(tenant, [r1])
        assert compiled == 1
        skills = await engine.retrieve_skills(tenant, "schema apply", top_k=3)
        assert len(skills) == 1
        assert str(r1.id) in skills[0].origin_episode_ids
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_orchestrator_forget_propagates_to_procedural_skills_and_ack(
    tmp_path: Path,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-r7-orch-ack"
        txt = "Always flush write buffer before snapshot."
        ep = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.PROCEDURE,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert orch.procedural_engine is not None
        sk = await orch.procedural_engine.upsert_skill(
            tenant,
            "snapshot safety",
            steps=["Flush write buffer before snapshot"],
            origin_episode_ids=[str(ep.id)],
        )
        assert sk.origin_unverified is False

        res = await orch.forget(tenant, memory_ids=[ep.id], action="delete")
        assert res["affected_count"] == 1
        ack = res["deletion_ack"]
        assert "procedural_skills" in ack["verified_stores"]
        assert ack["propagation_counts"]["procedural_rules"] == 1
        assert ack["scoped_status"] == "fully_propagated"

        recalled = await orch.procedural_engine.retrieve_skills(tenant, "snapshot safety", top_k=3)
        assert recalled[0].origin_unverified is True
        assert "OriginStatus: origin-unverified" in recalled[0].format_playbook_line()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_orchestrator_forget_marks_procedural_skills_failed_on_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch, store, emb = await _create_orchestrator(tmp_path)
    try:
        tenant = "t-r7-orch-fail"
        txt = "Check queue depth before scaling down."
        ep = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant,
                type=MemoryType.PROCEDURE,
                text=txt,
                embedding=(await emb.embed(txt)).embedding,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert orch.procedural_engine is not None

        async def _boom(*_args: Any, **_kwargs: Any) -> int:
            raise RuntimeError("procedural store unavailable")

        monkeypatch.setattr(orch.procedural_engine, "propagate_tombstones", _boom)

        res = await orch.forget(tenant, memory_ids=[ep.id], action="delete")
        ack = res["deletion_ack"]
        assert "procedural_skills" in ack["failed_or_unverifiable_stores"]
        assert ack["scoped_status"] == "partial_unverified"
    finally:
        await store.close()


# =====================================================================
# #157 Per-source observation retention (anti-synthesized measurement collapse)
# =====================================================================


def test_compaction_detects_synthesized_measurement_collapse() -> None:
    res = evaluate_compaction_fidelity(
        [
            "Sensor A measured latency 214ms under batch load.",
            "Sensor B measured latency 208ms under batch load.",
        ],
        "Latency under batch load averaged 211ms.",
    )
    lp = res["loss_profile"]
    assert lp["synthesized_collapsed_numbers"] == ["211"]
    assert "COLLAPSED_MEASUREMENT" in lp["drift_polarities"]
    assert res["advisory_only"] is True
    assert res["confidence_ceiling"] <= 0.80
    spans = res["preserved_decision_spans"]
    assert any(
        sp["modality"] == "per_source_measurement" and "214" in sp["verbatim_text"] for sp in spans
    )
    assert any(
        sp["modality"] == "per_source_measurement" and "208" in sp["verbatim_text"] for sp in spans
    )


def test_compaction_allows_retained_per_source_measurements_without_collapse() -> None:
    res = evaluate_compaction_fidelity(
        [
            "Sensor A measured latency 214ms under batch load.",
            "Sensor B measured latency 208ms under batch load.",
        ],
        "Sensor A measured 214ms and Sensor B measured 208ms under batch load.",
    )
    lp = res["loss_profile"]
    assert lp["synthesized_collapsed_numbers"] == []
    assert "COLLAPSED_MEASUREMENT" not in lp["drift_polarities"]
    assert res["advisory_only"] is False


def test_compaction_does_not_flag_collapse_when_topics_disjoint_or_identical_nums() -> None:
    disjoint = evaluate_compaction_fidelity(
        [
            "Alpha cluster memory pool 214GB.",
            "Beta billing invoice count 208.",
        ],
        "Unified report lists value 211.",
    )
    assert disjoint["loss_profile"]["synthesized_collapsed_numbers"] == []

    same_nums = evaluate_compaction_fidelity(
        [
            "Worker node p95 latency 200ms steady.",
            "Gateway node p95 latency 200ms steady.",
        ],
        "Observed p95 latency 200ms across nodes.",
    )
    assert same_nums["loss_profile"]["synthesized_collapsed_numbers"] == []
