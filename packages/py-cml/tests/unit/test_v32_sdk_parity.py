"""Unit and parity tests for py-cml v3.2.0 contracts, SQLite parity, and embedded flow."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

import cml
from cml import (
    EmbeddedCognitiveMemoryLayer,
    MemoryType,
    ReadResponse,
    WindowConsolidateResponse,
    WriteBatchTurn,
)
from cml.storage.sqlite_neocortical import SQLiteFactStore
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.core.schemas import MemoryRecordCreate, MemorySource, Provenance


def test_version_and_hatch_build_320(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cml.__version__ and hatch_build.get_version() both report 3.2.0."""
    assert cml.__version__ == "3.2.0"

    repo_root = Path(__file__).resolve().parents[4]
    hatch_path = repo_root / "hatch_build.py"
    assert hatch_path.is_file()
    monkeypatch.delenv("VERSION", raising=False)
    spec = importlib.util.spec_from_file_location("_hatch_build_v32_check", hatch_path)
    assert spec is not None and spec.loader is not None
    hatch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hatch_mod)
    assert hatch_mod.get_version(repo_root) == "3.2.0"


def test_read_response_v32_properties_and_window_consolidate() -> None:
    """Verify new ReadResponse properties and WindowConsolidateResponse.procedural_skills."""
    resp = ReadResponse(
        query="deploy checklist",
        memories=[],
        total_count=0,
        elapsed_ms=1.0,
        retrieval_meta={
            "reality_monitoring": {"verified": True, "source_confidence": 0.92},
            "procedural_skills": ["skill:deploy_service", "skill:smoke_test"],
            "dmn_self_profiles": ["user:prefers_blue_green_deploys"],
            "preplay_alerts": ["Verify database migration before switching traffic"],
        },
    )
    assert resp.reality_monitoring == {"verified": True, "source_confidence": 0.92}
    assert resp.procedural_skills == ["skill:deploy_service", "skill:smoke_test"]
    assert resp.dmn_self_profiles == ["user:prefers_blue_green_deploys"]
    assert resp.preplay_alerts == ["Verify database migration before switching traffic"]

    empty_resp = ReadResponse(
        query="empty",
        memories=[],
        total_count=0,
        elapsed_ms=0.0,
        retrieval_meta=None,
    )
    assert empty_resp.reality_monitoring is None
    assert empty_resp.procedural_skills == []
    assert empty_resp.dmn_self_profiles == []
    assert empty_resp.preplay_alerts == []

    wc_default = WindowConsolidateResponse()
    assert wc_default.procedural_skills == 0
    wc = WindowConsolidateResponse(procedural_skills=5)
    assert wc.procedural_skills == 5


@pytest.mark.asyncio
async def test_sqlite_store_scan_lightweight_pointer_only_and_get_by_ids_batch() -> None:
    """SQLiteMemoryStore.scan and get_by_ids_batch support lightweight and pointer_only."""
    store = SQLiteMemoryStore(":memory:")
    await store.initialize()
    try:
        t0 = datetime(2026, 1, 1, tzinfo=UTC)
        prov = Provenance(source=MemorySource.USER_EXPLICIT)

        rec_proustian = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t1",
                type=MemoryType.EPISODIC_EVENT,
                text="Proustian cue pointer: smell of rain reminds user of Seattle",
                key="proustian:1",
                embedding=[0.1, 0.2, 0.3],
                metadata={"proustian_cue_pointer": True},
                timestamp=t0,
                provenance=prov,
            )
        )
        rec_prospective = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t1",
                type=MemoryType.CONSTRAINT,
                text="Prospective implication: bring umbrella before commute",
                key="prospective:1",
                embedding=[0.4, 0.5, 0.6],
                metadata={"prospective_implication": True},
                timestamp=t0 + timedelta(minutes=1),
                provenance=prov,
            )
        )
        rec_regular = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t1",
                type=MemoryType.EPISODIC_EVENT,
                text="Regular episodic memory without pointer metadata",
                embedding=[0.7, 0.8, 0.9],
                metadata={"normal": True},
                timestamp=t0 + timedelta(minutes=2),
                provenance=prov,
            )
        )
        rec_inactive_ptr = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t1",
                type=MemoryType.EPISODIC_EVENT,
                text="Archived pointer",
                key="proustian:old",
                embedding=[0.2, 0.2, 0.2],
                metadata={"proustian_cue_pointer": True},
                timestamp=t0 + timedelta(minutes=3),
                provenance=prov,
            )
        )
        await store.delete(rec_inactive_ptr.id, hard=False)

        scanned_ptrs = await store.scan(
            "t1",
            filters={"status": "active", "pointer_only": True},
            lightweight=True,
        )
        ptr_ids = {r.id for r in scanned_ptrs}
        assert ptr_ids == {rec_proustian.id, rec_prospective.id}
        assert all(r.embedding is None for r in scanned_ptrs)

        full_ptrs = await store.scan(
            "t1",
            filters={"status": "active", "pointer_only": True},
            lightweight=False,
        )
        assert {r.id for r in full_ptrs} == {rec_proustian.id, rec_prospective.id}
        assert all(r.embedding is not None for r in full_ptrs)

        batch_light = await store.get_by_ids_batch(
            [rec_proustian.id, rec_regular.id, uuid4()],
            lightweight=True,
        )
        assert {r.id for r in batch_light} == {rec_proustian.id, rec_regular.id}
        assert all(r.embedding is None for r in batch_light)

        batch_full = await store.get_by_ids_batch(
            [rec_proustian.id, rec_regular.id],
            lightweight=False,
        )
        assert {r.id for r in batch_full} == {rec_proustian.id, rec_regular.id}
        assert all(r.embedding is not None for r in batch_full)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_sqlite_fact_store_bitemporal_backfill_and_search_parity() -> None:
    """Verify out-of-order valid_from backfill, namespace filter, and include_superseded."""
    mem_store = SQLiteMemoryStore(":memory:")
    await mem_store.initialize()
    fact_store = SQLiteFactStore(mem_store)
    try:
        t_jan = datetime(2025, 1, 1, tzinfo=UTC)
        t_jun = datetime(2025, 6, 1, tzinfo=UTC)
        t_sep = datetime(2025, 9, 1, tzinfo=UTC)

        # Chronological update: June -> September supersedes June
        f_jun = await fact_store.upsert_fact(
            "t1",
            "user:location:city",
            "Seattle",
            confidence=0.85,
            valid_from=t_jun,
            context_tags=["ns:work"],
        )
        assert f_jun.is_current is True
        assert f_jun.version == 1

        f_sep = await fact_store.upsert_fact(
            "t1",
            "user:location:city",
            "Austin",
            confidence=0.90,
            valid_from=t_sep,
            context_tags=["ns:work"],
        )
        assert f_sep.is_current is True
        assert f_sep.version == 2
        assert f_sep.supersedes_id == f_jun.id

        # Out-of-order backfill: January < September keeps September current untouched
        f_jan = await fact_store.upsert_fact(
            "t1",
            "user:location:city",
            "Boston",
            confidence=0.95,
            valid_from=t_jan,
            context_tags=["ns:work"],
        )
        assert f_jan.is_current is False
        assert f_jan.valid_from == t_jan
        assert f_jan.valid_to == t_sep
        assert f_jan.version == 2

        current = await fact_store.get_fact("t1", "user:location:city")
        assert current is not None
        assert current.value == "Austin"
        assert current.is_current is True

        lineage = await fact_store.get_fact_lineage("t1", "user:location:city")
        assert len(lineage) == 3

        # Other namespace fact + untagged fact
        await fact_store.upsert_fact(
            "t1",
            "user:location:vacation_city",
            "Kyoto",
            confidence=0.9,
            valid_from=t_jun,
            context_tags=["ns:personal"],
        )
        await fact_store.upsert_fact(
            "t1",
            "user:profile:home_city",
            "Denver",
            confidence=0.8,
            valid_from=t_jun,
            context_tags=[],
        )

        # Current-only search in ns:work
        curr_work = await fact_store.search_facts(
            "t1", "city", limit=10, namespace="work", include_superseded=False
        )
        curr_vals = [f.value for f in curr_work]
        assert "Austin" in curr_vals
        assert "Denver" in curr_vals
        assert "Kyoto" not in curr_vals
        assert "Seattle" not in curr_vals
        assert "Boston" not in curr_vals

        # Historical search includes superseded with is_current=True ordered first
        hist_work = await fact_store.search_facts(
            "t1", "city", limit=10, namespace="work", include_superseded=True
        )
        hist_vals = [f.value for f in hist_work]
        assert {"Austin", "Seattle", "Boston", "Denver"}.issubset(set(hist_vals))
        assert "Kyoto" not in hist_vals
        city_hits = [f for f in hist_work if f.key == "user:location:city"]
        assert city_hits[0].is_current is True
        assert city_hits[0].value == "Austin"
    finally:
        await mem_store.close()


@pytest.mark.asyncio
async def test_embedded_end_to_end_write_batch_consolidate_and_fast_reads() -> None:
    """End-to-end EmbeddedCognitiveMemoryLayer flow: write_batch -> consolidate_windowed -> read."""
    async with EmbeddedCognitiveMemoryLayer(
        db_path=":memory:",
        embedding_provider="mock",
    ) as memory:
        batch = await memory.write_batch(
            [
                WriteBatchTurn(
                    content="User lives in Portland and works on distributed databases.",
                    session_id="s-v32",
                ),
                WriteBatchTurn(
                    content="User avoids shellfish due to a severe allergy.",
                    memory_type=MemoryType.CONSTRAINT,
                    session_id="s-v32",
                ),
                WriteBatchTurn(
                    content="User switched morning beverage from espresso to matcha.",
                    memory_type=MemoryType.STATE_TRANSITION,
                    session_id="s-v32",
                ),
            ]
        )
        assert batch.turns_processed == 3
        assert batch.chunks_created >= 1

        wc = await memory.consolidate_windowed(session_id="s-v32", use_llm=False)
        assert isinstance(wc, WindowConsolidateResponse)
        assert isinstance(wc.procedural_skills, int)
        assert wc.procedural_skills >= 0

        fast_res = await memory.read(
            "What allergy or beverage preference does the user have?",
            fast_mode=True,
        )
        assert isinstance(fast_res, ReadResponse)
        assert fast_res.total_count >= 1
        assert isinstance(fast_res.procedural_skills, list)
        assert isinstance(fast_res.dmn_self_profiles, list)
        assert isinstance(fast_res.preplay_alerts, list)

        full_res = await memory.read(
            "Where does the user live?",
            fast_mode=False,
        )
        assert isinstance(full_res, ReadResponse)
        assert full_res.total_count >= 1
