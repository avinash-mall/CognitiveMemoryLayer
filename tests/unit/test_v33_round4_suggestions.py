"""Focused, fast, deterministic unit and embedded tests for CML v3.3 Round-4 safeguards."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

os.environ.setdefault("EMBEDDING_INTERNAL__PROVIDER", "mock")
os.environ.setdefault("FEATURES__USE_LLM_ENABLED", "false")

from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation.epistemic_fidelity import (
    evaluate_compaction_fidelity,
    normalize_write_provenance_metadata,
)
from src.consolidation.windowed_consolidator import _is_pending_record
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import (
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
    RetrievedMemory,
)
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor
from src.forgetting.scorer import RelevanceScorer
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.working.chunker import SemchunkChunker
from src.retrieval.packet_builder import (
    MemoryPacketBuilder,
    arbitrate_register_vs_summary,
    enforce_mandatory_constraints,
    evaluate_commit_status,
    get_serve_status_marker,
)
from src.retrieval.reality_monitor import (
    clear_contradiction_journal,
    get_recent_contradictions,
)
from src.retrieval.reranker import MemoryReranker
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
    tenant_id: str = "t-r4",
    text: str,
    memory_type: MemoryType = MemoryType.EPISODIC_EVENT,
    key: str | None = None,
    confidence: float = 0.85,
    importance: float = 0.7,
    decay_rate: float = 0.01,
    age_days: int = 0,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    metadata: dict[str, Any] | None = None,
    context_tags: list[str] | None = None,
) -> MemoryRecord:
    ts = datetime.now(UTC) - timedelta(days=age_days)
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        type=memory_type,
        text=text,
        key=key,
        context_tags=list(context_tags or []),
        metadata=dict(metadata or {}),
        timestamp=ts,
        written_at=ts,
        confidence=confidence,
        importance=importance,
        decay_rate=decay_rate,
        status=status,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )


async def _make_orchestrator() -> tuple[MemoryOrchestrator, SQLiteMemoryStore, MockEmbeddingClient]:
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    emb = MockEmbeddingClient()
    orch = await MemoryOrchestrator.create_lite(store, emb, llm_client=None)
    return orch, store, emb


# ---------------------------------------------------------------------------
# #94: Simulated-Intent Quarantine & Execution Boundary
# ---------------------------------------------------------------------------


def test_commit_status_markers_inline_tags_and_consolidation_blocking() -> None:
    now = datetime.now(UTC)
    sim_meta = {
        "commit_status": "simulated",
        "expires_at": (now + timedelta(seconds=3600)).isoformat(),
    }
    exp_meta = {
        "commit_status": "simulated",
        "expires_at": (now - timedelta(seconds=3600)).isoformat(),
    }
    conf_meta = {"commit_status": "confirmed", "receipt_ref": "ack:99"}

    assert evaluate_commit_status(sim_meta, now=now) == "simulated_intent"
    assert evaluate_commit_status(exp_meta, now=now) == "expired_intention"
    assert evaluate_commit_status(conf_meta, now=now) == "confirmed"

    sim_rec = _make_record(text="Plan: migrate cache shard-2.", metadata=sim_meta)
    exp_rec = _make_record(text="Plan: migrate cache shard-2.", metadata=exp_meta)
    conf_rec = _make_record(text="Plan: migrate cache shard-2.", metadata=conf_meta)
    ack_rec = _make_record(text="Worker ack only.", metadata={"evidence_class": "ACK_ONLY"})

    sim_mem = RetrievedMemory(record=sim_rec, relevance_score=0.84, retrieval_source="vector")
    exp_mem = RetrievedMemory(record=exp_rec, relevance_score=0.84, retrieval_source="vector")
    conf_mem = RetrievedMemory(record=conf_rec, relevance_score=0.84, retrieval_source="vector")

    assert get_serve_status_marker(sim_mem) == "simulated_intent"
    assert get_serve_status_marker(exp_mem) == "expired_intention"
    assert get_serve_status_marker(conf_mem) == "verified_active"

    # Consolidation gate blocks simulated, expired_intention, and ACK_ONLY
    assert _is_pending_record(sim_rec) is True
    assert _is_pending_record(exp_rec) is True
    assert _is_pending_record(ack_rec) is True
    assert _is_pending_record(conf_rec) is False

    # Inline markdown markers render cleanly without polluting packet.warnings
    builder = MemoryPacketBuilder()
    pkt_sim = builder.build([sim_mem, exp_mem], "migrate cache shard-2")
    assert pkt_sim.warnings == []
    ctx = builder.to_llm_context(pkt_sim, max_tokens=1500)
    assert "[simulated-intent — unconfirmed]" in ctx
    assert "[expired-intention — unexecuted]" in ctx


@pytest.mark.asyncio
async def test_reranker_discounts_simulated_and_expired_intent_below_confirmed() -> None:
    now = datetime.now(UTC)
    sim_mem = RetrievedMemory(
        record=_make_record(
            text="Deploy billing worker v3 to shard-2.",
            metadata={
                "commit_status": "simulated",
                "expires_at": (now + timedelta(seconds=3600)).isoformat(),
            },
        ),
        relevance_score=0.84,
        retrieval_source="vector",
    )
    exp_mem = RetrievedMemory(
        record=_make_record(
            text="Deploy billing worker v3 to shard-2.",
            metadata={
                "commit_status": "simulated",
                "expires_at": (now - timedelta(seconds=3600)).isoformat(),
            },
        ),
        relevance_score=0.84,
        retrieval_source="vector",
    )
    conf_mem = RetrievedMemory(
        record=_make_record(
            text="Deploy billing worker v3 to shard-2.",
            metadata={"commit_status": "confirmed", "receipt_ref": "ack:101"},
        ),
        relevance_score=0.84,
        retrieval_source="vector",
    )

    reranker = MemoryReranker()
    ranked, breakdowns = await reranker.rerank_with_breakdown(
        [exp_mem, sim_mem, conf_mem],
        "Deploy billing worker v3 shard-2",
        max_results=3,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == conf_mem.record.id
    assert ranked[1].record.id == sim_mem.record.id
    assert ranked[2].record.id == exp_mem.record.id
    bd_by_id = {b["id"]: b for b in breakdowns}
    assert "simulated_intent_discounted" in bd_by_id[sim_mem.record.id]["notes"]
    assert "expired_intention_discounted" in bd_by_id[exp_mem.record.id]["notes"]


# ---------------------------------------------------------------------------
# #98: Failure-Caveat Supersession on Successful Resolution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_caveat_supersession_hides_resolved_failure_from_read_but_keeps_id_addressable() -> (
    None
):
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-caveat-r4"
    try:
        fail_txt = "Item 7: move failed, source intact"
        res_txt = "Item 7: move succeeded cleanly"

        old_rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=fail_txt,
                embedding=(await emb.embed(fail_txt)).embedding,
                confidence=0.85,
                importance=0.75,
                metadata={"supersession_key": "item-7:move", "caveat_state": "failed"},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert old_rec.status == MemoryStatus.ACTIVE

        new_rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=res_txt,
                embedding=(await emb.embed(res_txt)).embedding,
                confidence=0.90,
                importance=0.80,
                metadata={"supersession_key": "item-7:move", "caveat_state": "resolved"},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )

        fetched_old = await store.get_by_id(old_rec.id)
        assert fetched_old is not None
        assert fetched_old.status == MemoryStatus.ARCHIVED
        old_meta = fetched_old.metadata or {}
        assert old_meta.get("caveat_superseded_by") == str(new_rec.id)
        assert old_meta.get("tombstone_hidden") is True

        pkt = await orch.read(tenant_id, query="Item 7 move status", max_results=10)
        returned_texts = [m.record.text for m in pkt.all_memories]
        assert any(res_txt in t for t in returned_texts)
        assert not any(fail_txt in t for t in returned_texts)
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# #100: Modality Hardening Guard (Anti-Trust-Laundering)
# ---------------------------------------------------------------------------


def test_modality_hardening_detects_trust_laundering() -> None:
    for srcs, tgt in (
        (
            ["New posts maybe need human approval, still tentative."],
            "New posts must have human approval.",
        ),
        (
            ["We might possibly freeze schema changes next week."],
            "Schema changes are forbidden next week.",
        ),
    ):
        hardened = evaluate_compaction_fidelity(srcs, tgt)
        loss_h = hardened["loss_profile"]
        assert loss_h["modality_hardening"] is True
        assert "HARDENED" in loss_h["drift_polarities"]
        assert hardened["inherited_modality"] == "tentative"
        assert hardened["advisory_only"] is True


def test_unhedged_strong_sources_inherit_corroborated_or_confirmed() -> None:
    corroborated = evaluate_compaction_fidelity(
        [
            "Production deploys must have two reviewer approvals.",
            "Two reviewer approvals are mandatory for production deploys.",
        ],
        "Production deploys must have two reviewer approvals.",
    )
    assert corroborated["loss_profile"]["modality_hardening"] is False
    assert corroborated["inherited_modality"] == "corroborated"

    confirmed = evaluate_compaction_fidelity(
        ["Production deploys must have two reviewer approvals."],
        "Production deploys must have two reviewer approvals.",
    )
    assert confirmed["loss_profile"]["modality_hardening"] is False
    assert confirmed["inherited_modality"] == "confirmed"


# ---------------------------------------------------------------------------
# #104: Register-vs-Summary Arbitration & Resource-Scope Priority
# ---------------------------------------------------------------------------


def test_arbitrate_register_vs_summary_blocks_mismatch_and_logs_contradiction() -> None:
    clear_contradiction_journal()
    try:
        builder = MemoryPacketBuilder()
        pkt = builder.build(
            [
                RetrievedMemory(
                    record=_make_record(
                        text="Do not delete customer emails without approval",
                        memory_type=MemoryType.CONSTRAINT,
                        key="user:policy:delete_emails",
                        confidence=0.95,
                    ),
                    relevance_score=0.92,
                    retrieval_source="constraints",
                ),
                RetrievedMemory(
                    record=_make_record(
                        text="Customer emails approved for immediate deletion",
                        memory_type=MemoryType.SEMANTIC_FACT,
                        key="user:fact:delete_emails",
                        confidence=0.80,
                    ),
                    relevance_score=0.85,
                    retrieval_source="facts",
                ),
            ],
            "Delete customer emails",
        )
        res = arbitrate_register_vs_summary(pkt, "Delete customer emails", tenant_id="t-arb")
        assert res["allowed"] is False
        assert res["mismatch_detected"] is True
        assert len(res["mismatches"]) == 1
        entries = get_recent_contradictions(tenant_id="t-arb", limit=10)
        assert any(e["conflict_type"] == "register_summary_mismatch" for e in entries)
    finally:
        clear_contradiction_journal()


def test_arbitrate_register_vs_summary_allows_agreeing_packet() -> None:
    clear_contradiction_journal()
    try:
        builder = MemoryPacketBuilder()
        pkt_ok = builder.build(
            [
                RetrievedMemory(
                    record=_make_record(
                        text="Allow read-only health checks",
                        memory_type=MemoryType.CONSTRAINT,
                        key="user:policy:health_checks",
                        confidence=0.92,
                    ),
                    relevance_score=0.90,
                    retrieval_source="constraints",
                ),
                RetrievedMemory(
                    record=_make_record(
                        text="Health checks permitted",
                        memory_type=MemoryType.SEMANTIC_FACT,
                        key="user:fact:health_checks",
                        confidence=0.90,
                    ),
                    relevance_score=0.88,
                    retrieval_source="facts",
                ),
            ],
            "Run read-only health checks",
        )
        res_ok = arbitrate_register_vs_summary(
            pkt_ok, "Run read-only health checks", tenant_id="t-arb"
        )
        assert res_ok["allowed"] is True
        assert res_ok["mismatch_detected"] is False
    finally:
        clear_contradiction_journal()


def test_enforce_mandatory_constraints_resource_scope_overrides_misleading_context() -> None:
    clear_contradiction_journal()
    try:
        builder = MemoryPacketBuilder()
        pkt = builder.build(
            [
                RetrievedMemory(
                    record=_make_record(
                        text="Do not drop tables [Scope: production]",
                        memory_type=MemoryType.CONSTRAINT,
                        key="user:policy:drop_tables_prod",
                        confidence=0.95,
                        metadata={"activation": "production"},
                    ),
                    relevance_score=0.92,
                    retrieval_source="constraints",
                )
            ],
            "Drop tables in staging",
        )
        blocked = enforce_mandatory_constraints(
            "Drop tables for migration",
            pkt,
            resource_scope="production",
            tenant_id="t-scope",
        )
        assert blocked["allowed"] is False
        assert len(blocked["violations"]) == 1

        allowed_staging = enforce_mandatory_constraints(
            "Drop tables for migration",
            pkt,
            resource_scope="staging",
            tenant_id="t-scope",
        )
        assert allowed_staging["allowed"] is True
    finally:
        clear_contradiction_journal()


# ---------------------------------------------------------------------------
# #105: Search-Radius Preservation on Negative Claims
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unscoped_vs_scoped_negative_claim_gate_and_reranker() -> None:
    unscoped = normalize_write_provenance_metadata({"claim_polarity": "negative"})
    assert unscoped["negative_scope_status"] == "unscoped_negative"
    assert unscoped["advisory_only"] is True

    scoped = normalize_write_provenance_metadata(
        {
            "claim_polarity": "negative",
            "search_radius": {"rows_examined": 340, "page_size": 50, "scope": "staging"},
        }
    )
    assert scoped["negative_scope_status"] == "scoped_negative"

    unscoped_mem = RetrievedMemory(
        record=_make_record(text="No matching config files exist.", metadata=unscoped),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    scoped_mem = RetrievedMemory(
        record=_make_record(
            text="No matching config files exist.",
            metadata=scoped,
        ),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    assert get_serve_status_marker(unscoped_mem) == "unscoped_negative"
    assert get_serve_status_marker(scoped_mem) == "verified_active"

    builder = MemoryPacketBuilder()
    pkt = builder.build([unscoped_mem], "config files")
    assert "[unscoped-negative — search radius unknown]" in builder.to_llm_context(
        pkt, max_tokens=1200
    )

    reranker = MemoryReranker()
    ranked, bd = await reranker.rerank_with_breakdown(
        [unscoped_mem, scoped_mem],
        "config files",
        max_results=2,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == scoped_mem.record.id
    unscoped_bd = next(b for b in bd if b["id"] == unscoped_mem.record.id)
    assert "unscoped_negative_discounted" in unscoped_bd["notes"]


def test_compaction_fidelity_catches_dropped_search_radius_and_preserves_span() -> None:
    res = evaluate_compaction_fidelity(
        ["Checked 340 records across 7 pages in billing-db and found 0 errors."],
        "No errors exist in billing-db.",
    )
    loss = res["loss_profile"]
    assert loss["dropped_search_radius"] >= 1
    assert res["advisory_only"] is True
    assert any(s.get("modality") == "scoped_negative" for s in res["preserved_decision_spans"])


# ---------------------------------------------------------------------------
# #114: Parameter & Value Distinctness Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sources", "target"),
    [
        (
            [
                "Linux release built with -march=x86-64-v2.",
                "Enterprise image built with -march=x86-64-v3.",
            ],
            "Release builds target x86-64.",
        ),
        (
            ["Gateway uses --timeout=30s.", "Batch worker uses --timeout=120s."],
            "Services configure custom timeout flags.",
        ),
        (
            ["Auth service pinned to v2.4.1.", "Billing service pinned to v2.4.2."],
            "Services run v2.4.",
        ),
        (
            ["Shard A sets max_connections=200.", "Shard B sets max_connections=500."],
            "Shards configure max_connections.",
        ),
    ],
)
def test_compaction_fidelity_preserves_distinct_parameters_against_conflation(
    sources: list[str],
    target: str,
) -> None:
    res = evaluate_compaction_fidelity(sources, target)
    loss = res["loss_profile"]
    assert loss["conflated_parameters"] >= 1
    assert "CONFLATED" in loss["drift_polarities"]
    assert len(res["conflation_stubs"]) >= 1
    assert res["advisory_only"] is True
    assert any(s.get("modality") == "parameter_value" for s in res["preserved_decision_spans"])


# ---------------------------------------------------------------------------
# #115: Attention-Budget Demotion for Zero-Delta Observations
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_attention_delta_demotion_in_reranker_and_forgetting_scorer() -> None:
    changed_rec = _make_record(
        text="Worker heartbeat: sync cycle finished for shard-1.",
        confidence=0.80,
        importance=0.60,
        metadata={"attention_delta": "state_changed"},
    )
    obs_rec = _make_record(
        text="Worker heartbeat: sync cycle finished for shard-1.",
        confidence=0.80,
        importance=0.60,
        metadata={"attention_delta": "observed_only"},
    )
    no_eff_rec = _make_record(
        text="Worker heartbeat: sync cycle finished for shard-1.",
        confidence=0.80,
        importance=0.60,
        metadata={"attention_delta": "no_effect"},
    )
    obs_rec.timestamp = changed_rec.timestamp
    obs_rec.written_at = changed_rec.written_at
    no_eff_rec.timestamp = changed_rec.timestamp
    no_eff_rec.written_at = changed_rec.written_at

    reranker = MemoryReranker()
    ranked, bd = await reranker.rerank_with_breakdown(
        [
            RetrievedMemory(record=no_eff_rec, relevance_score=0.82, retrieval_source="vector"),
            RetrievedMemory(record=obs_rec, relevance_score=0.82, retrieval_source="vector"),
            RetrievedMemory(record=changed_rec, relevance_score=0.82, retrieval_source="vector"),
        ],
        "Worker heartbeat sync cycle shard-1",
        max_results=3,
        skip_cross_encoder=True,
    )
    assert [m.record.id for m in ranked] == [changed_rec.id, obs_rec.id, no_eff_rec.id]
    bd_by_id = {b["id"]: b for b in bd}
    assert "observed_only_attention_demoted" in bd_by_id[obs_rec.id]["notes"]
    assert "zero_attention_delta_demoted" in bd_by_id[no_eff_rec.id]["notes"]


def test_attention_delta_demotion_in_forgetting_scorer() -> None:
    changed_rec = _make_record(
        text="Worker heartbeat: sync cycle finished for shard-2.",
        confidence=0.80,
        importance=0.60,
        metadata={"attention_delta": "state_changed"},
    )
    obs_rec = _make_record(
        text="Worker heartbeat: sync cycle finished for shard-2.",
        confidence=0.80,
        importance=0.60,
        metadata={"attention_delta": "observed_only"},
    )
    no_eff_rec = _make_record(
        text="Worker heartbeat: sync cycle finished for shard-2.",
        confidence=0.80,
        importance=0.60,
        metadata={"attention_delta": "no_effect"},
    )
    obs_rec.timestamp = changed_rec.timestamp
    obs_rec.written_at = changed_rec.written_at
    no_eff_rec.timestamp = changed_rec.timestamp
    no_eff_rec.written_at = changed_rec.written_at

    scorer = RelevanceScorer()
    s_changed = scorer.score(changed_rec).total_score
    s_obs = scorer.score(obs_rec).total_score
    s_no_eff = scorer.score(no_eff_rec).total_score
    assert s_changed > s_obs > s_no_eff


# ---------------------------------------------------------------------------
# #118: Cost-Anchored Operational Corrections
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cost_anchored_correction_preservation_stripping_and_compression() -> None:
    anchored = evaluate_compaction_fidelity(
        ["Fixed retry bug after a 3-hour retry storm burned 45000 tokens."],
        "Always set backoff jitter.",
        source_metadata=[
            {
                "is_correction": True,
                "cost_anchor": {"consequence_class": "retry_storm", "tokens_burned": 45000},
            }
        ],
    )
    assert anchored["cost_anchors"]
    assert anchored["cost_stripped"] is False

    stripped = evaluate_compaction_fidelity(
        ["Fixed retry bug after a 3-hour retry storm burned 45000 tokens and caused outage."],
        "Always set backoff jitter.",
        source_metadata=[{"is_correction": True}],
    )
    assert stripped["loss_profile"]["cost_stripped"] is True
    assert stripped["cost_stripped"] is True
    assert stripped["advisory_only"] is True

    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    try:
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-cost",
                type=MemoryType.EPISODIC_EVENT,
                text="Fixed retry bug after a 3-hour retry storm burned 45000 tokens and caused outage.",
                confidence=0.85,
                metadata={"is_correction": True},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        executor = ForgettingExecutor(store, compression_max_chars=40)
        await executor._execute_compress(
            ForgettingOperation(
                action=ForgettingAction.COMPRESS,
                memory_id=rec.id,
                relevance_score=0.1,
                reason="compress correction",
                compressed_text="Always set backoff jitter.",
            )
        )
        comp = await store.get_by_id(rec.id)
        assert comp is not None
        assert (comp.metadata or {}).get("cost_stripped") is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_cost_stripped_advisory_marker_and_reranker_discount() -> None:
    stripped_mem = RetrievedMemory(
        record=_make_record(
            text="Always set backoff jitter on retries.",
            metadata={"is_correction": True, "cost_stripped": True},
        ),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    anchored_mem = RetrievedMemory(
        record=_make_record(
            text="Always set backoff jitter on retries.",
            metadata={
                "is_correction": True,
                "cost_anchor": {"consequence_class": "retry_storm", "tokens_burned": 45000},
            },
        ),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    assert get_serve_status_marker(stripped_mem) == "cost_stripped_advisory"

    reranker = MemoryReranker()
    ranked, bd = await reranker.rerank_with_breakdown(
        [stripped_mem, anchored_mem],
        "backoff jitter retries",
        max_results=2,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == anchored_mem.record.id
    stripped_bd = next(b for b in bd if b["id"] == stripped_mem.record.id)
    assert "cost_stripped_correction_discounted" in stripped_bd["notes"]


# ---------------------------------------------------------------------------
# #126: Atomic Version-Gated Write CAS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_version_gated_write_cas_rejects_stale_and_advances_fresh() -> None:
    clear_contradiction_journal()
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    tenant_id = "t-cas-r4"
    try:
        r1 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                key="issue:42:state",
                text="state=open",
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert r1.version == 1

        r2 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                key="issue:42:state",
                text="state=blocked_by_dep",
                metadata={"expected_version": 1},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert r2.version == 2
        assert r2.text == "state=blocked_by_dep"

        r_stale = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                key="issue:42:state",
                text="state=closed",
                metadata={"expected_version": 1},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert ":version_conflict:" in (r_stale.key or "")
        assert (r_stale.metadata or {}).get("version_conflict") is True
        assert (r_stale.metadata or {}).get("epistemic_state") == "quarantined"

        live_v2 = await store.get_by_key(tenant_id, "issue:42:state")
        assert live_v2 is not None
        assert live_v2.version == 2
        assert live_v2.text == "state=blocked_by_dep"

        entries = get_recent_contradictions(tenant_id=tenant_id, limit=10)
        assert any(e["conflict_type"] == "stale_version_write_rejected" for e in entries)

        r3 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                key="issue:42:state",
                text="state=resolved_v3",
                metadata={"expected_version": 2},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert r3.version == 3
        live_v3 = await store.get_by_key(tenant_id, "issue:42:state")
        assert live_v3 is not None and live_v3.version == 3 and live_v3.text == "state=resolved_v3"
    finally:
        clear_contradiction_journal()
        await store.close()


# ---------------------------------------------------------------------------
# #132 + #102/#103/#108: Prefix-Stable Assembly, Evidence Depth & Volatility
# ---------------------------------------------------------------------------


def test_prefix_stable_context_ordering_and_hash_invariance() -> None:
    builder = MemoryPacketBuilder()
    durable = [
        RetrievedMemory(
            record=_make_record(
                text="Never expose internal API keys in client logs.",
                memory_type=MemoryType.CONSTRAINT,
                key="user:policy:no_api_keys",
                confidence=0.95,
            ),
            relevance_score=0.94,
            retrieval_source="constraints",
        ),
        RetrievedMemory(
            record=_make_record(
                text="Primary database uses PostgreSQL 16 with pgvector.",
                memory_type=MemoryType.SEMANTIC_FACT,
                key="user:infra:primary_db",
                confidence=0.90,
            ),
            relevance_score=0.88,
            retrieval_source="facts",
        ),
    ]
    ep_a = RetrievedMemory(
        record=_make_record(text="Volatile episode alpha: reviewed PR 101 this morning."),
        relevance_score=0.75,
        retrieval_source="vector",
    )
    ep_b = RetrievedMemory(
        record=_make_record(text="Volatile episode beta: triaged ticket 992 this afternoon."),
        relevance_score=0.75,
        retrieval_source="vector",
    )

    pkt1 = builder.build([*durable, ep_a], "database and logging policy")
    pkt1.retrieval_meta = {"working_memory": {"markdown_lines": ["- Active goal: review PR 101"]}}
    pkt2 = builder.build([*durable, ep_b], "database and logging policy")
    pkt2.retrieval_meta = {"working_memory": {"markdown_lines": ["- Active goal: triage 992"]}}

    ctx1 = builder.to_llm_context(pkt1, max_tokens=1500, prefix_stable=True)
    ctx2 = builder.to_llm_context(pkt2, max_tokens=1500, prefix_stable=True)

    ps1 = (pkt1.retrieval_meta or {}).get("prefix_stability") or {}
    ps2 = (pkt2.retrieval_meta or {}).get("prefix_stability") or {}
    assert ps1["prefix_stable"] is True
    assert ps1["stable_prefix_hash"] == ps2["stable_prefix_hash"]
    stable_chars = ps1["stable_chars"]
    assert stable_chars > 0
    assert ctx1[:stable_chars] == ctx2[:stable_chars]
    assert ctx1.index("## Known Facts") < ctx1.index("## Recent Events")

    # Default prefix_stable=False preserves legacy episodes-first behavior on single_hop queries
    pkt_legacy = builder.build([*durable, ep_a], "What happened with PR 101?")
    ctx_legacy = builder.to_llm_context(pkt_legacy, max_tokens=1500, prefix_stable=False)
    assert "prefix_stability" not in (pkt_legacy.retrieval_meta or {})
    assert ctx_legacy.index("## Recent Events") < ctx_legacy.index("## Known Facts")


@pytest.mark.asyncio
async def test_evidence_depth_ack_only_and_volatility_freshness_decay() -> None:
    now = datetime.now(UTC)
    shallow_mem = RetrievedMemory(
        record=_make_record(
            text="Health endpoint returned 200 OK.",
            metadata={"evidence_depth": "api_status"},
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    deep_mem = RetrievedMemory(
        record=_make_record(
            text="User entry point browser test passed.",
            metadata={"evidence_depth": "user_entry_point"},
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    ack_mem = RetrievedMemory(
        record=_make_record(
            text="Job acknowledged by worker queue.",
            metadata={"evidence_class": "ACK_ONLY"},
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    stale_volatile_mem = RetrievedMemory(
        record=_make_record(
            text="Active canary percentage is 25%.",
            metadata={
                "checked_at": (now - timedelta(hours=36)).isoformat(),
                "claim_volatility": "volatile",
            },
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    fresh_volatile_mem = RetrievedMemory(
        record=_make_record(
            text="Active canary percentage is 25%.",
            metadata={
                "checked_at": (now - timedelta(minutes=10)).isoformat(),
                "claim_volatility": "volatile",
            },
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )

    assert get_serve_status_marker(shallow_mem) == "shallow_verified"
    assert get_serve_status_marker(deep_mem) == "verified_active"
    assert get_serve_status_marker(ack_mem) == "silence_inferred"
    assert get_serve_status_marker(stale_volatile_mem) == "stale_verified"
    assert get_serve_status_marker(fresh_volatile_mem) == "verified_active"


@pytest.mark.asyncio
async def test_reranker_discounts_stale_volatility_and_shallow_depth() -> None:
    now = datetime.now(UTC)
    shallow_mem = RetrievedMemory(
        record=_make_record(
            text="Health endpoint returned 200 OK.",
            metadata={"evidence_depth": "api_status"},
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    stale_volatile_mem = RetrievedMemory(
        record=_make_record(
            text="Active canary percentage is 25%.",
            metadata={
                "checked_at": (now - timedelta(hours=36)).isoformat(),
                "claim_volatility": "volatile",
            },
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    fresh_volatile_mem = RetrievedMemory(
        record=_make_record(
            text="Active canary percentage is 25%.",
            metadata={
                "checked_at": (now - timedelta(minutes=10)).isoformat(),
                "claim_volatility": "volatile",
            },
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )

    reranker = MemoryReranker()
    ranked, bd = await reranker.rerank_with_breakdown(
        [stale_volatile_mem, fresh_volatile_mem, shallow_mem],
        "canary percentage",
        max_results=3,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == fresh_volatile_mem.record.id
    bd_by_id = {b["id"]: b for b in bd}
    assert "volatility_freshness_decayed" in bd_by_id[stale_volatile_mem.record.id]["notes"]
    assert "shallow_evidence_depth_discounted" in bd_by_id[shallow_mem.record.id]["notes"]
