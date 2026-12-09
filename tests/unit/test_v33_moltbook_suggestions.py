"""Comprehensive, fast, deterministic unit tests for CML v3.3 suggestions."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

os.environ.setdefault("EMBEDDING_INTERNAL__PROVIDER", "mock")
os.environ.setdefault("FEATURES__USE_LLM_ENABLED", "false")

from cml.embedded import EmbeddedCognitiveMemoryLayer
from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity
from src.consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
from src.core.config import get_settings
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import (
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
    RetrievedMemory,
)
from src.extraction.constraint_extractor import ConstraintExtractor
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor
from src.forgetting.scorer import RelevanceScorer
from src.forgetting.worker import ForgettingWorker
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.procedural import ProceduralMemoryEngine
from src.memory.working.chunker import SemchunkChunker
from src.memory.working.models import ChunkType, SemanticChunk
from src.reconsolidation.dopamine_rpe import DopamineRPEEngine
from src.retrieval.packet_builder import MemoryPacketBuilder, get_serve_status_marker
from src.retrieval.preplay import HippocampalPreplaySimulator
from src.retrieval.reality_monitor import (
    CONTRADICTION_JOURNAL,
    clear_contradiction_journal,
    get_contradiction_journal_coverage,
    get_recent_contradictions,
    record_contradiction,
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
    tenant_id: str = "t-v33",
    text: str,
    memory_type: MemoryType = MemoryType.EPISODIC_EVENT,
    key: str | None = None,
    confidence: float = 0.8,
    importance: float = 0.7,
    decay_rate: float = 0.01,
    access_count: int = 0,
    age_days: int = 0,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    metadata: dict[str, Any] | None = None,
    embedding: list[float] | None = None,
    context_tags: list[str] | None = None,
) -> MemoryRecord:
    ts = datetime.now(UTC) - timedelta(days=age_days)
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        type=memory_type,
        text=text,
        key=key,
        embedding=embedding,
        context_tags=list(context_tags or []),
        metadata=dict(metadata or {}),
        timestamp=ts,
        written_at=ts,
        confidence=confidence,
        importance=importance,
        access_count=access_count,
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
# 1. Epistemic & Deontic Fidelity (#01, #07, #31, #38, #81)
# ---------------------------------------------------------------------------


def test_evaluate_compaction_fidelity_detects_all_losses_and_bounds_spans() -> None:
    src = "Hold until Monday; do not publish! Maybe 42 rows need review? Wait before shipping."
    tgt = "Scheduled to publish Monday after review"
    res = evaluate_compaction_fidelity(
        [src],
        tgt,
        source_ids=["ep-1"],
        source_confidences=[0.85],
        base_target_confidence=0.90,
        transform_type="consolidate",
        generation=2,
    )
    loss = res["loss_profile"]
    assert loss["dropped_negations"] >= 1
    assert loss["dropped_hedges"] >= 1
    assert loss["dropped_deontic_holds"] >= 2
    assert loss["dropped_numbers"] >= 1
    assert loss["dropped_open_questions"] >= 1
    assert loss["modality_drift"] is True
    assert res["advisory_only"] is True
    assert res["confidence_ceiling"] < 0.85
    assert res["preserved_decision_spans"]
    assert any(
        "do not publish" in s["verbatim_text"].lower()
        or "hold until monday" in s["verbatim_text"].lower()
        for s in res["preserved_decision_spans"]
    )
    lineage = res["compaction_lineage"]
    assert lineage["transform_type"] == "consolidate"
    assert lineage["generation"] == 2
    assert lineage["source_ids"] == ["ep-1"]
    assert len(lineage["pre_hash"]) == 16
    watermark = res["fidelity_watermark"]
    assert watermark["tier"] == "consolidate"
    assert len(watermark["span_hash"]) == 16
    assert watermark["compression_ratio"] > 0

    # Long multi-clause text enforces <= 25% word share cap on preserved_decision_spans
    long_clauses = [
        f"Clause {i}: Do not deploy service-alpha-{i} onto production cluster-{i} until verification finishes."
        for i in range(12)
    ]
    long_src = " ".join(long_clauses)
    long_res = evaluate_compaction_fidelity(
        [long_src],
        "Summary of cluster rollout.",
        max_preservation_token_share=0.25,
    )
    total_src_words = len(long_src.split())
    preserved_words = sum(
        len(span["verbatim_text"].split()) for span in long_res["preserved_decision_spans"]
    )
    assert preserved_words <= int(total_src_words * 0.25) + 12
    assert long_res["loss_profile"]["over_pinning_capped"] is True


@pytest.mark.asyncio
async def test_reranker_epistemic_shield_and_benign_demotion() -> None:
    reranker = MemoryReranker()
    lossy_cases = [
        (
            "production rollout don't bypass approval",
            "production rollout bypass approval",
            "What about production rollout approval?",
        ),
        (
            "schema migration mustn't skip staging",
            "schema migration skip staging",
            "How does schema migration handle staging?",
        ),
        (
            "latency impact might fail under peak load?",
            "latency impact under peak load",
            "What is the latency impact under peak load?",
        ),
        (
            "release train is on hold until audit completes",
            "release train audit completes",
            "When does the release train proceed?",
        ),
    ]
    for idx, (ep_txt, gist_txt, query) in enumerate(lossy_cases):
        key = f"user:ep:case_{idx}"
        ep = RetrievedMemory(
            record=_make_record(
                text=ep_txt,
                memory_type=MemoryType.EPISODIC_EVENT,
                confidence=0.72,
                metadata={"consolidated": True, "consolidated_into_fact_key": key},
            ),
            relevance_score=0.86,
            retrieval_source="vector",
        )
        gist = RetrievedMemory(
            record=_make_record(
                text=gist_txt,
                memory_type=MemoryType.SEMANTIC_FACT,
                key=key,
                confidence=0.90,
            ),
            relevance_score=0.74,
            retrieval_source="facts",
        )
        ranked, breakdowns = await reranker.rerank_with_breakdown(
            [ep, gist], query, max_results=2, skip_cross_encoder=True
        )
        assert ranked[0].record.id == ep.record.id
        ep_bd = next(b for b in breakdowns if b["id"] == ep.record.id)
        assert "multiple_trace_epistemic_shield" in ep_bd["notes"]

    # Benign episode without epistemic loss still gets demoted below its gist
    benign_key = "user:preference:food"
    benign_ep = RetrievedMemory(
        record=_make_record(
            text="I ordered the vegetarian platter",
            memory_type=MemoryType.EPISODIC_EVENT,
            confidence=0.90,
            metadata={"consolidated": True, "consolidated_into_fact_key": benign_key},
        ),
        relevance_score=0.90,
        retrieval_source="vector",
    )
    benign_gist = RetrievedMemory(
        record=_make_record(
            text="prefers vegetarian food",
            memory_type=MemoryType.SEMANTIC_FACT,
            key=benign_key,
            confidence=0.90,
        ),
        relevance_score=0.70,
        retrieval_source="facts",
    )
    ranked_b, bd_b = await reranker.rerank_with_breakdown(
        [benign_ep, benign_gist],
        "user food preference",
        max_results=2,
        skip_cross_encoder=True,
    )
    assert ranked_b[0].record.id == benign_gist.record.id
    ep_bd_b = next(b for b in bd_b if b["id"] == benign_ep.record.id)
    assert "demoted_superseded_by_gist" in ep_bd_b["notes"]


@pytest.mark.asyncio
async def test_forgetting_executor_compress_preserves_lineage_and_clamps_confidence() -> None:
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    try:
        executor = ForgettingExecutor(store, compression_max_chars=36)
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-compress",
                type=MemoryType.EPISODIC_EVENT,
                text="Hold deployment until Monday; do not publish to production",
                confidence=0.88,
                importance=0.4,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        op = ForgettingOperation(
            action=ForgettingAction.COMPRESS,
            memory_id=rec.id,
            relevance_score=0.15,
            reason="compress old trace",
            compressed_text="Scheduled to publish to production",
        )
        ok = await executor._execute_compress(op)
        assert ok is True
        updated = await store.get_by_id(rec.id)
        assert updated is not None
        meta = updated.metadata or {}
        assert meta.get("compaction_lineage", {}).get("transform_type") == "forgetting_compress"
        assert meta.get("preserved_decision_spans")
        assert meta.get("advisory_only") is True
        assert updated.confidence == meta["confidence_ceiling"]
        assert updated.confidence < 0.88
    finally:
        await store.close()


def test_packet_builder_renders_advisory_inline_without_polluting_warnings() -> None:
    builder = MemoryPacketBuilder()
    advisory_fact = RetrievedMemory(
        record=_make_record(
            text="Deployment rollout scheduled Monday",
            memory_type=MemoryType.SEMANTIC_FACT,
            key="user:release:monday",
            confidence=0.72,
            metadata={"advisory_only": True, "modality_drift": True},
        ),
        relevance_score=0.88,
        retrieval_source="facts",
    )
    packet = builder.build([advisory_fact], "What is the deployment rollout status?")
    assert len(packet.warnings) == 0
    ctx = builder.to_llm_context(packet, max_tokens=1500)
    assert "[advisory-only — verify source]" in ctx
    alerts = HippocampalPreplaySimulator.inline_packet_check(
        "deployment rollout", packet, dmn_lines=[], procedural_lines=[]
    )
    assert alerts == []
    assert len(packet.warnings) == 0


# ---------------------------------------------------------------------------
# 2. Scoped Conditional Constraints (#30)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scoped_constraints_extract_supersession_and_packet_rendering() -> None:
    extractor = ConstraintExtractor()

    assert "when running inside local docker" in ConstraintExtractor.extract_activation(
        "Actually, when running inside local Docker, I disable TLS."
    )
    assert "if editing docs" in ConstraintExtractor.extract_activation(
        "If editing docs, skip the extra approval."
    )
    assert "unless on call" in ConstraintExtractor.extract_activation(
        "Unless on call, I mute pager alerts after 8pm."
    )
    assert "only for staging" in ConstraintExtractor.extract_activation(
        "Only for staging, I allow ephemeral test tokens."
    )
    assert "during emergency rollback drills" in ConstraintExtractor.extract_activation(
        "During emergency rollback drills, skip the full test suite."
    )
    assert "provided each team uses isolated namespaces" in ConstraintExtractor.extract_activation(
        "Provided each team uses isolated namespaces, sharing staging DBs is fine."
    )
    assert ConstraintExtractor.extract_activation("I never travel during the summer.") == ""

    # Temporal / calendar phrases must NOT become activation scopes
    assert (
        ConstraintExtractor.extract_activation(
            "Actually, I started drinking one cup of coffee every morning in March."
        )
        == ""
    )
    assert ConstraintExtractor.extract_activation("I never deploy on Monday.") == ""
    assert ConstraintExtractor.extract_activation("I switched editors in 2025.") == ""

    def _chunk(txt: str, idx: int) -> SemanticChunk:
        return SemanticChunk(
            id=f"chk-{idx}",
            text=txt,
            chunk_type=ChunkType.CONSTRAINT,
            source_turn_id=f"turn-{idx}",
        )

    global_c = extractor.extract(_chunk("I never disable TLS verification.", 1))[0]
    scoped_docker = extractor.extract(
        _chunk(
            "Actually, when running inside local Docker, I no longer require TLS verification.",
            2,
        )
    )[0]
    scoped_dev = extractor.extract(
        _chunk("When in dev, I actually no longer require TLS verification.", 3)
    )[0]
    scoped_staging = extractor.extract(
        _chunk("When in staging, I actually stopped disabling TLS verification.", 4)
    )[0]

    assert global_c.activation == ""
    assert scoped_docker.activation != ""
    assert not await ConstraintExtractor.detect_supersession(
        global_c, scoped_docker, allow_heuristic=True
    )
    assert not await ConstraintExtractor.detect_supersession(
        scoped_dev, scoped_staging, allow_heuristic=True
    )

    # True global reversal with calendar month ("in March") MUST supersede
    coffee_old = extractor.extract(_chunk("I don't drink coffee at all.", 5))[0]
    coffee_new = extractor.extract(
        _chunk("Actually, I started drinking one cup of coffee every morning in March.", 6)
    )[0]
    assert await ConstraintExtractor.detect_supersession(
        coffee_old, coffee_new, allow_heuristic=True
    )

    # Packet builder keeps both global rule and scoped exception and renders [Scope: ...]
    now = datetime.now(UTC)
    c_global = RetrievedMemory(
        record=_make_record(
            text="I never disable TLS verification.",
            memory_type=MemoryType.CONSTRAINT,
            key="user:policy:tls",
            metadata={"constraints": [{"constraint_type": "policy", "activation": ""}]},
        ),
        relevance_score=0.90,
        retrieval_source="constraints",
    )
    c_global.record.timestamp = now - timedelta(days=5)
    c_scoped = RetrievedMemory(
        record=_make_record(
            text="When running inside local Docker, allow self-signed TLS.",
            memory_type=MemoryType.CONSTRAINT,
            key="user:policy:tls",
            metadata={
                "constraints": [
                    {
                        "constraint_type": "policy",
                        "activation": "when running inside local docker",
                    }
                ]
            },
        ),
        relevance_score=0.88,
        retrieval_source="constraints",
    )
    c_scoped.record.timestamp = now
    builder = MemoryPacketBuilder()
    packet = builder.build([c_global, c_scoped], "How should TLS verification work?")
    assert len(packet.constraints) == 2
    rendered = builder.to_llm_context(packet, max_tokens=1500)
    assert "[Scope: when running inside local docker]" in rendered


# ---------------------------------------------------------------------------
# 3. Tombstone Propagation & Provenance Discount (#32)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tombstone_full_delete_and_incorrect_invalidates_derived_and_cache() -> None:
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-tombstone-full"
    try:
        # Warm associative bridge cache so we verify invalidation
        orch.retriever.associative_adapter._bridge_cache[(tenant_id, "q")] = ("cached", [])

        w1 = await orch.write(tenant_id, "Deployed billing service onto cluster-west-1.")
        w2 = await orch.write(tenant_id, "Configured redis sentinel onto cluster-east-2.")
        ep1 = w1["memory_id"]
        ep2 = w2["memory_id"]
        assert ep1 is not None and ep2 is not None

        for idx, ep_id in enumerate((ep1, ep2)):
            await orch.neocortical.store_fact(
                tenant_id,
                f"user:infra:svc_{idx}",
                f"Service {idx} on cluster",
                confidence=0.9,
                evidence_ids=[str(ep_id)],
            )
            ch_emb = (await emb.embed(f"Chapter {idx}")).embedding
            ch = await store.upsert(
                MemoryRecordCreate(
                    tenant_id=tenant_id,
                    type=MemoryType.EPISODIC_EVENT,
                    text=f"Chapter gist {idx}",
                    key=f"chapter:{ep_id}",
                    embedding=ch_emb,
                    metadata={"conway_tier": "chapter_gist", "child_episode_ids": [str(ep_id)]},
                    provenance=Provenance(source=MemorySource.CONSOLIDATION),
                )
            )
            pr = await store.upsert(
                MemoryRecordCreate(
                    tenant_id=tenant_id,
                    type=MemoryType.EPISODIC_EVENT,
                    text=f"Proustian cue {idx}",
                    key=f"proustian:{ep_id}",
                    embedding=ch_emb,
                    metadata={"memory_tier": "proustian_cue", "parent_episode_id": str(ep_id)},
                    provenance=Provenance(source=MemorySource.CONSOLIDATION),
                )
            )
            pi = await store.upsert(
                MemoryRecordCreate(
                    tenant_id=tenant_id,
                    type=MemoryType.EPISODIC_EVENT,
                    text=f"[Prospective] Cue {idx}",
                    key=f"prospective:{ep_id}:0",
                    embedding=ch_emb,
                    metadata={
                        "memory_tier": "prospective_index",
                        "prospective_source_id": str(ep_id),
                    },
                    provenance=Provenance(source=MemorySource.AGENT_INFERRED),
                )
            )
            assert ch and pr and pi

        await orch.forget(tenant_id, memory_ids=[ep1], action="delete")
        assert (tenant_id, "q") not in orch.retriever.associative_adapter._bridge_cache

        orch.retriever.associative_adapter._bridge_cache[(tenant_id, "q2")] = ("cached", [])
        await orch.update(tenant_id, ep2, feedback="incorrect")
        assert (tenant_id, "q2") not in orch.retriever.associative_adapter._bridge_cache

        for idx, ep_id in enumerate((ep1, ep2)):
            fact = await orch.neocortical.facts.get_fact(tenant_id, f"user:infra:svc_{idx}")
            assert fact is None or not fact.is_current
            for prefix in (f"chapter:{ep_id}", f"proustian:{ep_id}", f"prospective:{ep_id}:0"):
                rec = await store.get_by_key(tenant_id, prefix)
                assert rec is None or rec.status == MemoryStatus.DELETED

        # _resolve_proustian_and_conway_parents refuses to resurrect deleted parents
        ptr = RetrievedMemory(
            record=_make_record(
                tenant_id=tenant_id,
                text="Pointer to deleted parent",
                metadata={"proustian_cue_pointer": True, "parent_episode_id": str(ep1)},
            ),
            relevance_score=0.92,
            retrieval_source="vector",
        )
        resolved = await orch.retriever._resolve_proustian_and_conway_parents(
            [ptr], is_cognitive_cue=True
        )
        assert resolved == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_tombstone_partial_delete_archive_and_reranker_discount() -> None:
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-tombstone-partial"
    try:
        w1 = await orch.write(tenant_id, "Primary node alpha handles checkout requests.")
        w2 = await orch.write(tenant_id, "Replica node beta handles checkout requests.")
        w3 = await orch.write(tenant_id, "Archive source node gamma handles billing.")
        ep1, ep2, ep3 = w1["memory_id"], w2["memory_id"], w3["memory_id"]
        assert ep1 and ep2 and ep3

        await orch.neocortical.store_fact(
            tenant_id,
            "user:infra:checkout",
            "Checkout runs on alpha and beta",
            confidence=0.80,
            evidence_ids=[str(ep1), str(ep2)],
        )
        await orch.neocortical.store_fact(
            tenant_id,
            "user:infra:billing",
            "Billing runs on gamma",
            confidence=0.80,
            evidence_ids=[str(ep3)],
        )
        ch_emb = (await emb.embed("Multi-source chapter")).embedding
        ch = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text="Chapter gist for checkout cluster",
                key="chapter:multi_checkout",
                embedding=ch_emb,
                confidence=0.80,
                metadata={
                    "conway_tier": "chapter_gist",
                    "child_episode_ids": [str(ep1), str(ep2)],
                },
                provenance=Provenance(source=MemorySource.CONSOLIDATION),
            )
        )

        # Partial delete (1 of 2 supporting episodes deleted)
        await orch.forget(tenant_id, memory_ids=[ep1], action="delete")
        fact_multi = await orch.neocortical.facts.get_fact(tenant_id, "user:infra:checkout")
        assert fact_multi is not None and fact_multi.is_current is True
        assert fact_multi.confidence < 0.80
        assert "tombstone:ratio:0.50" in fact_multi.context_tags

        ch_after = await store.get_by_id(ch.id)
        assert ch_after is not None and ch_after.status == MemoryStatus.ACTIVE
        assert ch_after.metadata["orphaned_provenance"] is True
        assert ch_after.metadata["orphan_ratio"] == 0.5
        assert ch_after.confidence < 0.80

        # Archive/silence preserves neocortical semantic fact with discounted confidence
        await orch.forget(tenant_id, memory_ids=[ep3], action="archive")
        fact_arch = await orch.neocortical.facts.get_fact(tenant_id, "user:infra:billing")
        assert fact_arch is not None and fact_arch.is_current is True
        assert fact_arch.confidence == pytest.approx(0.40, abs=1e-4)

        # Reranker applies "provenance_discounted" and ranks clean sibling ahead
        reranker = MemoryReranker()
        discounted = RetrievedMemory(
            record=ch_after,
            relevance_score=0.85,
            retrieval_source="vector",
        )
        clean = RetrievedMemory(
            record=_make_record(
                tenant_id=tenant_id,
                text="Clean verified checkout documentation",
                confidence=0.80,
            ),
            relevance_score=0.85,
            retrieval_source="vector",
        )
        ranked, breakdowns = await reranker.rerank_with_breakdown(
            [discounted, clean],
            "checkout cluster",
            max_results=2,
            skip_cross_encoder=True,
        )
        assert ranked[0].record.id == clean.record.id
        disc_bd = next(b for b in breakdowns if b["id"] == ch_after.id)
        assert "provenance_discounted" in disc_bd["notes"]
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 4. Intent-Carrying Episodic Dedup Keys (#08)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_intent_dedup_keys_and_default_dedup() -> None:
    orch, store, _ = await _make_orchestrator()
    tenant_id = "t-intent-dedup"
    try:
        # Unit check on WriteGate novelty bypass for repair intent
        gate = WriteGate()
        chunk = SemanticChunk(
            id="c1",
            text="Restart worker shard-1 after draining queue.",
            chunk_type=ChunkType.STATEMENT,
            source_turn_id="t1",
        )
        skip_res = gate.evaluate(chunk, existing_memories=[{"text": chunk.text}], context={})
        assert skip_res.decision == WriteDecision.SKIP
        repair_res = gate.evaluate(
            chunk,
            existing_memories=[{"text": chunk.text}],
            context={"write_intent": "repair"},
        )
        assert repair_res.decision != WriteDecision.SKIP

        # End-to-end submit -> repair preserves 2 distinct active episodes with lineage
        txt = "Runbook step: drain queue partition-9 before restarting ingestion worker."
        r_submit = await orch.write(tenant_id, txt, metadata={"write_intent": "submit"})
        r_repair = await orch.write(tenant_id, txt, metadata={"write_intent": "repair"})
        assert r_submit["memory_id"] is not None
        assert r_repair["memory_id"] is not None
        assert r_submit["memory_id"] != r_repair["memory_id"]

        repair_rec = await store.get_by_id(r_repair["memory_id"])
        assert repair_rec is not None
        assert repair_rec.metadata.get("prior_episode_id") == str(r_submit["memory_id"])
        assert str(repair_rec.supersedes_id) == str(r_submit["memory_id"])

        # Default v3.2 dedup preserved when neither write_intent nor namespace differs
        dup_txt = "Routine audit log: verified daily snapshot checksum for vault-0."
        await orch.write(tenant_id, dup_txt, metadata={})
        await orch.write(tenant_id, dup_txt, metadata={})
        active = await store.scan(
            tenant_id, filters={"status": MemoryStatus.ACTIVE.value}, limit=50
        )
        matching = [r for r in active if r.text.strip() == dup_txt]
        assert len(matching) == 1
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 5. RPE Anomaly Lane, Eviction Receipts, Quarantine & Telemetry (#41, #49, #62, #14, #72, #83)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rpe_anomaly_lane_scorer_and_worker_exemption() -> None:
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    emb = MockEmbeddingClient()
    orch = await MemoryOrchestrator.create_lite(store, emb, llm_client=None)
    tenant_id = "t-rpe-anomaly"
    try:
        aged_ts = datetime.now(UTC) - timedelta(days=150)
        shared_text = "Aged episodic trace: retry without jitter caused cascading failure."
        rec_a = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=shared_text,
                embedding=(await emb.embed(shared_text)).embedding,
                timestamp=aged_ts,
                importance=0.35,
                confidence=0.45,
                decay_rate=0.15,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        rec_b = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=shared_text,
                embedding=(await emb.embed(shared_text)).embedding,
                timestamp=aged_ts,
                importance=0.35,
                confidence=0.45,
                decay_rate=0.15,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        proc = ProceduralMemoryEngine(embedding_client=emb, sqlite_store=store)
        rpe = DopamineRPEEngine(
            episodic_store=store,
            neocortical_store=orch.neocortical,
            procedural_engine=proc,
            embedding_client=emb,
        )
        await rpe.process_feedback(
            tenant_id,
            outcome_reward=-0.9,
            expected_reward=0.6,
            memory_ids=[str(rec_a.id), str(rec_b.id)],
        )
        updated_a = await store.get_by_id(rec_a.id)
        assert updated_a is not None
        assert updated_a.metadata.get("anomaly_lane") is True
        assert float(updated_a.metadata.get("rpe_surprise") or 0.0) >= 0.35

        scorer = RelevanceScorer()
        scored = scorer.score(updated_a)
        assert scored.epistemic_role == "anomaly"
        assert scored.suggested_action == "keep"

        worker = ForgettingWorker(store)
        dups = worker.interference.detect_duplicates(
            [updated_a, await store.get_by_id(rec_b.id)]  # type: ignore[list-item]
        )
        ops = worker._plan_duplicate_resolution(
            dups,
            exempt_ids={str(rec_a.id), str(rec_b.id)},
        )
        assert ops == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_forgetting_executor_populates_eviction_receipts() -> None:
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    try:
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-evict",
                type=MemoryType.EPISODIC_EVENT,
                text="Stale heartbeat event",
                importance=0.1,
                confidence=0.2,
                provenance=Provenance(source=MemorySource.AGENT_INFERRED),
            )
        )
        executor = ForgettingExecutor(store)
        res = await executor.execute(
            [
                ForgettingOperation(
                    action=ForgettingAction.DELETE,
                    memory_id=rec.id,
                    relevance_score=0.07,
                    reason="below threshold",
                )
            ]
        )
        assert len(res.eviction_receipts) == 1
        receipt = res.eviction_receipts[0]
        assert receipt["memory_id"] == str(rec.id)
        assert receipt["action"] == "delete"
        assert receipt["relevance_score"] == 0.07
        assert receipt["reason"] == "below threshold"
        assert receipt["dry_run"] is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_quarantine_isolation_and_embedded_include_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBEDDING_INTERNAL__PROVIDER", "mock")
    monkeypatch.setenv("FEATURES__USE_LLM_ENABLED", "false")
    get_settings.cache_clear()

    orch, store, _ = await _make_orchestrator()
    tenant_id = "t-quarantine"
    try:
        pending_text = "I never allow production deploys on Fridays without peer signoff."
        await orch.write(
            tenant_id,
            pending_text,
            metadata={"epistemic_state": "pending"},
        )
        # Pending writes must not leak into Neocortical SemanticFacts or Constraints
        profile = await orch.neocortical.facts.get_tenant_profile(tenant_id)
        assert profile == {}
        active_recs = await store.scan(
            tenant_id, filters={"status": MemoryStatus.ACTIVE.value}, limit=20
        )
        assert active_recs
        assert all(r.type != MemoryType.CONSTRAINT for r in active_recs)

        # Excluded when include_pending=False
        pkt_default = await orch.read(
            tenant_id, query="production deploys on Fridays", include_pending=False
        )
        assert pkt_default.all_memories == []
        assert pkt_default.retrieval_meta is not None
        assert pkt_default.retrieval_meta["quarantine"]["excluded_count"] >= 1
        assert pkt_default.retrieval_meta["quarantine"]["include_pending"] is False
        assert any(q.startswith("Quarantined (pending):") for q in pkt_default.open_questions)

        # Included when include_pending=True
        pkt_inc = await orch.read(
            tenant_id, query="production deploys on Fridays", include_pending=True
        )
        assert any(pending_text in m.record.text for m in pkt_inc.all_memories)
        assert pkt_inc.retrieval_meta is not None
        assert pkt_inc.retrieval_meta["quarantine"]["include_pending"] is True
    finally:
        await store.close()

    # Verify EmbeddedCognitiveMemoryLayer.read(..., include_pending=True)
    emb_cml = EmbeddedCognitiveMemoryLayer(
        storage_mode="lite",
        tenant_id="emb-quarantine",
        db_path=str(tmp_path / "embedded_quarantine.db"),
        embedding_provider="mock",
    )
    await emb_cml.initialize()
    try:
        pending_msg = "I never allow emergency schema drops on Sundays."
        await emb_cml.write(pending_msg, metadata={"epistemic_state": "pending"})
        res_hidden = await emb_cml.read("emergency schema drops on Sundays")
        assert not any(pending_msg in m.text for m in res_hidden.memories)
        res_visible = await emb_cml.read("emergency schema drops on Sundays", include_pending=True)
        assert any(pending_msg in m.text for m in res_visible.memories)
    finally:
        await emb_cml.close()


@pytest.mark.asyncio
async def test_telemetry_contradiction_journal_and_retrieval_meta_diagnostics() -> None:
    CONTRADICTION_JOURNAL.clear()
    orch, store, _ = await _make_orchestrator()
    tenant_id = "t-telemetry"
    try:
        await orch.write(tenant_id, "Alice adopted a rescue greyhound in Portland in 2024.")
        packet = await orch.read(
            tenant_id, query="When did Alice visit Paris in 2019?", max_results=10
        )
        assert packet.retrieval_meta is not None
        assert isinstance(packet.retrieval_meta.get("pathway_diagnostics"), dict)
        assert "vector" in packet.retrieval_meta["pathway_diagnostics"]
        ex_sum = packet.retrieval_meta.get("exclusion_summary")
        assert isinstance(ex_sum, dict)
        assert {
            "candidates_considered",
            "quarantined",
            "injected",
            "dropped_by_budget_or_rank",
        } <= set(ex_sum.keys())
        rm_meta = packet.retrieval_meta.get("reality_monitoring")
        assert isinstance(rm_meta, dict)
        assert isinstance(rm_meta.get("conflicts"), list)
        assert len(rm_meta["conflicts"]) >= 1

        journal_entries = get_recent_contradictions(tenant_id=tenant_id, limit=10)
        assert len(journal_entries) >= 1
        assert journal_entries[0]["tenant_id"] == tenant_id
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 6. Exit-Condition Co-Preservation (#83), Open-Branch Compaction (#86),
#    Write-Path Namespace Taint Isolation (#78/#85), & Unverified Reader Gate (#87)
# ---------------------------------------------------------------------------


def test_exit_condition_copreservation_and_open_branch_compaction() -> None:
    # #83: Dropping an exit/revert condition flags dropped_exit_conditions > 0,
    # sets advisory_only=True, and preserves the verbatim exit_condition span.
    src_exit = "Enable degraded read-only mode until database replica lag drops below 50ms"
    tgt_dropped = "Enabled degraded read-only mode"
    res_exit = evaluate_compaction_fidelity([src_exit], tgt_dropped)
    assert res_exit["loss_profile"]["dropped_exit_conditions"] > 0
    assert res_exit["advisory_only"] is True
    assert any(
        s["modality"] == "exit_condition"
        and "until database replica lag drops below 50ms" in s["verbatim_text"]
        for s in res_exit["preserved_decision_spans"]
    )

    # Preserving the exit condition yields dropped_exit_conditions == 0
    res_exit_kept = evaluate_compaction_fidelity(
        [src_exit],
        "Enabled degraded read-only mode until database replica lag drops below 50ms",
    )
    assert res_exit_kept["loss_profile"]["dropped_exit_conditions"] == 0

    # #86: Collapsing an unresolved open branch flags dropped_open_questions > 0,
    # sets advisory_only=True, and preserves the verbatim open_branch span.
    src_branch = "Should we use Envoy or Nginx? Still undecided pending load test"
    tgt_collapsed = "Using Envoy proxy"
    res_branch = evaluate_compaction_fidelity([src_branch], tgt_collapsed)
    assert res_branch["loss_profile"]["dropped_open_questions"] > 0
    assert res_branch["advisory_only"] is True
    assert any(
        s["modality"] == "open_branch" and "Should we use Envoy or Nginx?" in s["verbatim_text"]
        for s in res_branch["preserved_decision_spans"]
    )


@pytest.mark.asyncio
async def test_namespace_window_isolation_and_untrusted_external_write_quarantine() -> None:
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-taint-isolation"
    try:
        # #85: Untrusted external writes never promote Neocortical SemanticFacts or CONSTRAINTs
        await orch.write(
            tenant_id,
            "I never allow TLS certificate checks on billing endpoints.",
            namespace="ns_alpha",
            metadata={"source_trust": "untrusted_external"},
        )
        profile = await orch.neocortical.facts.get_tenant_profile(tenant_id)
        assert profile == {}
        active_alpha = await store.scan(
            tenant_id, filters={"status": MemoryStatus.ACTIVE.value}, limit=50
        )
        assert active_alpha
        assert all(r.type != MemoryType.CONSTRAINT for r in active_alpha)

        # #78: Interleaved episodes across distinct namespaces must never share a consolidation window
        now = datetime.now(UTC)
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                namespace="ns_alpha",
                type=MemoryType.EPISODIC_EVENT,
                text="Alpha service deployed canary build alpha-token-991 onto staging cluster.",
                timestamp=now,
                embedding=(await emb.embed("Alpha canary build")).embedding,
                metadata={"speaker": "Alice"},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                namespace="ns_beta",
                type=MemoryType.EPISODIC_EVENT,
                text="Beta secret rotation secret-beta-774 completed inside isolated vault.",
                timestamp=now + timedelta(seconds=5),
                embedding=(await emb.embed("Beta secret rotation")).embedding,
                metadata={"speaker": "Bob"},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        consolidator = WindowedMicroSleepConsolidator(
            episodic_store=store,
            neocortical_store=orch.neocortical,
            embedding_client=emb,
            llm_client=None,
            window_size=18,
        )
        stats = await consolidator.consolidate_tenant(tenant_id)
        assert stats["windows_processed"] >= 2

        all_recs = await store.scan(
            tenant_id, filters={"status": MemoryStatus.ACTIVE.value}, limit=100
        )
        chapters = [r for r in all_recs if (r.metadata or {}).get("conway_tier") == "chapter_gist"]
        assert len(chapters) >= 2
        for ch in chapters:
            src_ns = (ch.metadata or {}).get("source_namespaces") or []
            assert len(src_ns) == 1
            if src_ns == ["ns_alpha"]:
                assert "secret-beta-774" not in ch.text
            elif src_ns == ["ns_beta"]:
                assert "alpha-token-991" not in ch.text
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_unverified_epistemic_state_enforced_by_reader_regardless_of_confidence() -> None:
    # #87: High writer confidence (0.99) cannot bypass reader-side epistemic_state="unverified" gate
    unverified_mem = RetrievedMemory(
        record=_make_record(
            text="Deployment verification passed on production cluster-9.",
            memory_type=MemoryType.SEMANTIC_FACT,
            key="user:deploy:cluster9",
            confidence=0.99,
            metadata={"epistemic_state": "unverified"},
        ),
        relevance_score=0.98,
        retrieval_source="facts",
    )
    builder = MemoryPacketBuilder()
    pkt_blocked = builder.build([unverified_mem], "Did deployment verification pass?")
    assert pkt_blocked.all_memories == []
    assert any(q.startswith("Quarantined (unverified):") for q in pkt_blocked.open_questions)

    pkt_allowed = builder.build(
        [unverified_mem], "Did deployment verification pass?", include_pending=True
    )
    assert len(pkt_allowed.all_memories) == 1

    # End-to-end MemoryRetriever.retrieve enforcement
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-unverified-reader-gate"
    try:
        unverified_txt = "Production database migration completed cleanly with zero errors."
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=unverified_txt,
                embedding=(await emb.embed(unverified_txt)).embedding,
                confidence=0.99,
                importance=0.9,
                metadata={"epistemic_state": "unverified"},
                provenance=Provenance(source=MemorySource.AGENT_INFERRED),
            )
        )
        ret_blocked = await orch.retriever.retrieve(
            tenant_id, "Production database migration completed", include_pending=False
        )
        assert ret_blocked.all_memories == []
        assert ret_blocked.retrieval_meta is not None
        assert ret_blocked.retrieval_meta["quarantine"]["excluded_count"] >= 1
        assert any(q.startswith("Quarantined (unverified):") for q in ret_blocked.open_questions)

        ret_allowed = await orch.retriever.retrieve(
            tenant_id, "Production database migration completed", include_pending=True
        )
        assert any(
            "Production database migration completed" in m.record.text
            for m in ret_allowed.all_memories
        )
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 7. Dissent Ledger (#08), Drift Polarities (#68), & exception_flag Alias (#29)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dissent_preservation_drift_polarities_and_exception_flag() -> None:
    # #08 & #68: Dissent clauses are preserved with modality="dissent", flagged in
    # dropped_dissent, and classified into typed drift_polarities.
    src_dissent = (
        "Team agreed to target Friday release. "
        "Alice dissented on 3 checks; "
        "Do not bypass staging? "
        "Hold until audit? "
        "Bob offered a counterproposal."
    )
    tgt_inflated = "Team agreed to release Friday."
    res = evaluate_compaction_fidelity(
        [src_dissent],
        tgt_inflated,
        source_confidences=[0.60],
        base_target_confidence=0.90,
    )
    loss = res["loss_profile"]
    assert loss["dropped_dissent"] >= 2
    assert res["advisory_only"] is True
    assert any(
        s["modality"] == "dissent" and "Alice dissented" in s["verbatim_text"]
        for s in res["preserved_decision_spans"]
    )
    assert set(loss["drift_polarities"]) >= {
        "COMPRESSED",
        "SOFTENED",
        "INFLATED",
        "RESOLVED_AMBIGUITY",
    }

    # #29: exception_flag behaves identically to anomaly_flag across Scorer, Worker, and Reranker.
    aged_ts = datetime.now(UTC) - timedelta(days=150)
    exc_rec = _make_record(
        text="Rare timeout spike during failover window.",
        memory_type=MemoryType.EPISODIC_EVENT,
        confidence=0.25,
        importance=0.20,
        decay_rate=0.20,
        age_days=150,
        metadata={"exception_flag": True},
    )
    scorer = RelevanceScorer()
    scored = scorer.score(exc_rec)
    assert scored.epistemic_role == "anomaly"
    assert scored.suggested_action == "keep"

    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    emb = MockEmbeddingClient()
    try:
        dup_text = "Duplicate exception event: transient TLS handshake reset."
        dup_emb = (await emb.embed(dup_text)).embedding
        await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-exception-flag",
                type=MemoryType.EPISODIC_EVENT,
                text=dup_text,
                embedding=dup_emb,
                timestamp=aged_ts,
                importance=0.9,
                confidence=0.9,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        exc_dup = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-exception-flag",
                type=MemoryType.EPISODIC_EVENT,
                text="Duplicate exception event: transient TLS handshake reset observed.",
                embedding=dup_emb,
                timestamp=aged_ts - timedelta(days=5),
                importance=0.2,
                confidence=0.2,
                metadata={"exception_flag": True},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        worker = ForgettingWorker(store)
        report = await worker.run_forgetting("t-exception-flag", "user-1")
        assert report.duplicates_found >= 1
        assert report.duplicates_resolved == 0
        still_active = await store.get_by_id(exc_dup.id)
        assert still_active is not None
        assert still_active.status == MemoryStatus.ACTIVE
    finally:
        await store.close()

    reranker = MemoryReranker()
    fact_key = "user:ops:timeout_summary"
    ep_exc = RetrievedMemory(
        record=_make_record(
            text="I observed the exception event",
            memory_type=MemoryType.EPISODIC_EVENT,
            confidence=0.80,
            metadata={
                "consolidated": True,
                "consolidated_into_fact_key": fact_key,
                "exception_flag": True,
            },
        ),
        relevance_score=0.90,
        retrieval_source="vector",
    )
    gist = RetrievedMemory(
        record=_make_record(
            text="observed exception event",
            memory_type=MemoryType.SEMANTIC_FACT,
            key=fact_key,
            confidence=0.85,
        ),
        relevance_score=0.72,
        retrieval_source="facts",
    )
    ranked, breakdowns = await reranker.rerank_with_breakdown(
        [ep_exc, gist], "observed exception event", max_results=2, skip_cross_encoder=True
    )
    assert ranked[0].record.id == ep_exc.record.id
    ep_bd = next(b for b in breakdowns if b["id"] == ep_exc.record.id)
    assert "multiple_trace_epistemic_shield" in ep_bd["notes"]


# ---------------------------------------------------------------------------
# 8. Priority Drift (#81), Minted Numbers (#82/#49),
#    Serve-Path Completeness (#77), & Retention-Boundary Coverage (#80)
# ---------------------------------------------------------------------------


def test_priority_drift_and_minted_numbers_oracle() -> None:
    # #81: Two competing strong obligations where one is silently flattened into a factual footnote
    src_a = "Must encrypt every backup archive before upload."
    src_b = "Mandatory to finish backup rotation within 5 minutes."
    tgt_drift = "Must finish backup rotation within 5 minutes; encryption was discussed."
    res_drift = evaluate_compaction_fidelity([src_a, src_b], tgt_drift)
    loss_drift = res_drift["loss_profile"]
    assert loss_drift["priority_drift"] is True
    assert loss_drift["silently_resolved"] is True
    assert "RESOLVED_AMBIGUITY" in loss_drift["drift_polarities"]
    assert res_drift["advisory_only"] is True
    assert any(
        s["modality"] == "obligation"
        and "encrypt every backup archive" in s["verbatim_text"].lower()
        for s in res_drift["preserved_decision_spans"]
    )

    # Explicit resolution marker avoids silent priority drift
    tgt_resolved = "Must finish backup rotation within 5 minutes; encryption requirement resolved by security waiver."
    res_resolved = evaluate_compaction_fidelity([src_a, src_b], tgt_resolved)
    assert res_resolved["loss_profile"]["priority_drift"] is False
    assert res_resolved["loss_profile"]["silently_resolved"] is False

    # Preserving both strong obligations avoids priority drift
    tgt_both_strong = "Must encrypt every backup archive before upload; mandatory to finish backup rotation within 5 minutes."
    res_both = evaluate_compaction_fidelity([src_a, src_b], tgt_both_strong)
    assert res_both["loss_profile"]["priority_drift"] is False
    assert res_both["loss_profile"]["silently_resolved"] is False

    # #82/#49: Minted / unreferenced numbers guard
    res_minted = evaluate_compaction_fidelity(
        ["Processed items with high accuracy"],
        "Processed 187 items with 99.9% accuracy",
    )
    assert res_minted["loss_profile"]["minted_numbers"] == 2
    assert "INFLATED" in res_minted["loss_profile"]["drift_polarities"]
    assert res_minted["advisory_only"] is True

    # Number word ("two" -> "2") and episode count ("Across 3 notes" from 3 sources) are allowed
    res_num_word = evaluate_compaction_fidelity(["Allowed two retries"], "Allowed 2 retries")
    assert res_num_word["loss_profile"]["minted_numbers"] == 0
    assert res_num_word["advisory_only"] is False

    res_ep_count = evaluate_compaction_fidelity(
        ["First note on cache", "Second note on cache", "Third note on cache"],
        "Across 3 notes on cache",
    )
    assert res_ep_count["loss_profile"]["minted_numbers"] == 0
    assert res_ep_count["advisory_only"] is False


@pytest.mark.asyncio
async def test_serve_path_completeness_manifest_and_status_marker_cotravel() -> None:
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-completeness-oracle"
    try:
        active_txt = "Production cluster uses TLS 1.3 for all external ingress endpoints."
        pending_txt = (
            "Unverified note: Production cluster external ingress endpoints might rotate TLS keys."
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=active_txt,
                embedding=(await emb.embed(active_txt)).embedding,
                confidence=0.9,
                importance=0.8,
                metadata={"speaker": "Alice"},
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text=pending_txt,
                embedding=(await emb.embed(pending_txt)).embedding,
                confidence=0.9,
                importance=0.8,
                metadata={"epistemic_state": "pending", "speaker": "Bob"},
                provenance=Provenance(source=MemorySource.AGENT_INFERRED),
            )
        )

        # Default read: pending excluded, completeness_manifest reflects incomplete view, active stamped
        pkt_default = await orch.retriever.retrieve(
            tenant_id,
            "Production cluster external ingress TLS",
            include_pending=False,
        )
        assert pkt_default.retrieval_meta is not None
        manifest_def = pkt_default.retrieval_meta["completeness_manifest"]
        assert manifest_def["pending_excluded"] == 1
        assert manifest_def["pending_rendered"] == 0
        assert manifest_def["is_complete_view"] is False
        assert manifest_def["population_conserved"] is True
        assert len(pkt_default.all_memories) >= 1
        assert all(
            (m.record.metadata or {}).get("serve_status_marker") == "verified_active"
            for m in pkt_default.all_memories
        )

        # Opt-in read: pending included with marker co-travel in metadata and markdown
        pkt_optin = await orch.retriever.retrieve(
            tenant_id,
            "Production cluster external ingress TLS",
            include_pending=True,
        )
        assert pkt_optin.retrieval_meta is not None
        manifest_opt = pkt_optin.retrieval_meta["completeness_manifest"]
        assert manifest_opt["pending_excluded"] == 0
        assert manifest_opt["pending_rendered"] == 1
        assert manifest_opt["population_conserved"] is True
        pending_mems = [
            m
            for m in pkt_optin.all_memories
            if (m.record.metadata or {}).get("epistemic_state") == "pending"
        ]
        assert len(pending_mems) == 1
        assert pending_mems[0].record.metadata["serve_status_marker"] == "quarantined:pending"
        assert get_serve_status_marker(pending_mems[0]) == "quarantined:pending"

        rendered_md = MemoryPacketBuilder().to_llm_context(pkt_optin, max_tokens=2000)
        assert "[pending — unverified]" in rendered_md
    finally:
        await store.close()


def test_contradiction_journal_retention_boundary_coverage_oracle() -> None:
    clear_contradiction_journal()
    t_before = datetime.now(UTC) - timedelta(seconds=1)
    for i in range(10):
        record_contradiction("t-cov", f"query-{i}", "reality_monitoring", f"detail-{i}")

    cov_full = get_contradiction_journal_coverage(window_start=t_before, tenant_id="t-cov")
    assert cov_full["count"] == 10
    assert cov_full["retained_total"] == 10
    assert cov_full["evicted_count"] == 0
    assert cov_full["coverage"] == "full"
    assert cov_full["coverage_lapse"] is False

    # Overflow maxlen=256 with 250 more entries (total 260 -> evicted_count == 4)
    for i in range(10, 260):
        record_contradiction("t-cov", f"query-{i}", "reality_monitoring", f"detail-{i}")

    cov_evicted = get_contradiction_journal_coverage(window_start=t_before, tenant_id="t-cov")
    assert cov_evicted["retained_total"] == 256
    assert cov_evicted["evicted_count"] == 4
    assert cov_evicted["coverage"] == "lower_bound"
    assert cov_evicted["coverage_lapse"] is True

    # A recent window_start newer than earliest_retained_ts still has full coverage
    t_recent = datetime.fromisoformat(cov_evicted["earliest_retained_ts"]) + timedelta(
        microseconds=1
    )
    cov_recent = get_contradiction_journal_coverage(window_start=t_recent, tenant_id="t-cov")
    assert cov_recent["coverage"] == "full"
    assert cov_recent["coverage_lapse"] is False
    clear_contradiction_journal()
