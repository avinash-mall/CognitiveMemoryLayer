"""Focused, fast, deterministic unit and embedded tests for CML v3.3 Round-3 safeguards."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

os.environ.setdefault("EMBEDDING_INTERNAL__PROVIDER", "mock")
os.environ.setdefault("FEATURES__USE_LLM_ENABLED", "false")

from cml.storage.sqlite_store import SQLiteMemoryStore
from src.consolidation.epistemic_fidelity import (
    detect_attempt_identity_collisions,
    evaluate_compaction_fidelity,
    normalize_write_provenance_metadata,
    verify_claim_addressability,
)
from src.consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import (
    MemoryRecord,
    MemoryRecordCreate,
    Provenance,
    RetrievedMemory,
)
from src.forgetting.actions import ForgettingAction, ForgettingOperation
from src.forgetting.executor import ForgettingExecutor, verify_destruction_coverage
from src.forgetting.worker import ForgettingWorker
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.orchestrator import MemoryOrchestrator
from src.memory.working.chunker import SemchunkChunker
from src.memory.working.models import ChunkType, SemanticChunk
from src.retrieval.memory_retriever import (
    _build_completeness_manifest,
    _stamp_in_batch_addressability,
)
from src.retrieval.packet_builder import (
    MemoryPacketBuilder,
    enforce_mandatory_constraints,
    evaluate_verification_pin,
    extract_typed_constraints,
    get_serve_status_marker,
)
from src.retrieval.reality_monitor import (
    attest_audit_window,
    clear_contradiction_journal,
    get_contradiction_journal_coverage,
    get_recent_contradictions,
    record_contradiction,
    verify_window_attestation,
)
from src.retrieval.reranker import MemoryReranker
from src.retrieval.retriever import HybridRetriever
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
    tenant_id: str = "t-r3",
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
# #81: Audit-Window Attestation & Overflow Provisional Downgrade
# ---------------------------------------------------------------------------


def test_audit_window_attestation_durable_and_quiesced() -> None:
    clear_contradiction_journal()
    try:
        t0 = datetime.now(UTC) - timedelta(seconds=1)
        record_contradiction("t-audit", "q0", "reality_monitoring", "early conflict")

        att_fresh = attest_audit_window(window_start=t0, tenant_id="t-audit")
        ver_fresh = verify_window_attestation(att_fresh, tenant_id="t-audit")
        assert att_fresh["status"] == "durable"
        assert ver_fresh["status"] == "durable"

        att_quiesced = attest_audit_window(window_start=t0, tenant_id="t-audit", quiesced=True)
        ver_quiesced = verify_window_attestation(att_quiesced, tenant_id="t-audit")
        assert att_quiesced["status"] == "durable"
        assert ver_quiesced["status"] == "durable"
    finally:
        clear_contradiction_journal()


def test_audit_window_attestation_overflow_and_pre_evicted_provisional() -> None:
    clear_contradiction_journal()
    try:
        t0 = datetime.now(UTC) - timedelta(seconds=1)
        record_contradiction("t-audit", "q0", "reality_monitoring", "early conflict")
        att_fresh = attest_audit_window(window_start=t0, tenant_id="t-audit")
        assert att_fresh["status"] == "durable"

        for i in range(265):
            record_contradiction("t-audit", f"q-{i}", "reality_monitoring", f"overflow {i}")

        ver_lapsed = verify_window_attestation(att_fresh, tenant_id="t-audit")
        assert ver_lapsed["status"] == "provisional"
        assert ver_lapsed["downgrade_reason"] == "window_evicted_beyond_claim_start"

        cov = get_contradiction_journal_coverage(window_start=t0, tenant_id="t-audit")
        assert cov["coverage"] == "lower_bound"
        assert cov["coverage_lapse"] is True

        att_pre_evicted = attest_audit_window(
            window_start=t0 - timedelta(seconds=60), tenant_id="t-audit"
        )
        assert att_pre_evicted["status"] == "provisional"
        assert att_pre_evicted["downgrade_reason"] == "window_start_precedes_earliest_retained"
    finally:
        clear_contradiction_journal()


# ---------------------------------------------------------------------------
# #82: Swap-Time Intent Clauses (Soft-Delete & Hard-Delete vs Revert)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_swap_time_unattributed_replay_quarantines_soft_and_hard_deleted() -> None:
    orch, store, emb = await _make_orchestrator()
    tenant_id = "t-swap-quarantine"
    try:
        soft_txt = "Soft-deleted operational note: rotated endpoint TLSv1.0 ciphers."
        hard_txt = "Hard-deleted deployment constraint: freeze prod releases on Friday."
        id_soft = (await orch.write(tenant_id, soft_txt))["memory_id"]
        id_hard = (await orch.write(tenant_id, hard_txt))["memory_id"]
        assert id_soft is not None and id_hard is not None

        await store.delete(id_soft, hard=False)
        await orch.forget(tenant_id, memory_ids=[id_hard], action="delete")

        for expected_id, txt in ((id_soft, soft_txt), (id_hard, hard_txt)):
            vec = (await emb.embed(txt)).embedding
            replayed = await store.upsert(
                MemoryRecordCreate(
                    tenant_id=tenant_id,
                    type=MemoryType.EPISODIC_EVENT,
                    text=txt,
                    embedding=vec,
                    confidence=0.85,
                    importance=0.75,
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                )
            )
            rmeta = replayed.metadata or {}
            assert rmeta.get("epistemic_state") == "quarantined"
            assert rmeta.get("resurrection_detected") is True
            assert rmeta.get("swap_clause", {}).get("transition") == "resurrection_quarantined"
            assert rmeta.get("swap_clause", {}).get("prior_retired_id") == str(expected_id)

            pkt = await orch.read(tenant_id, query=txt, max_results=10, include_pending=False)
            assert not any(txt in m.record.text for m in pkt.all_memories)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_swap_time_deliberate_revert_and_restore_reactivate_cleanly() -> None:
    orch, store, _ = await _make_orchestrator()
    tenant_id = "t-swap-revert"
    try:
        soft_rev_txt = "Soft-deleted rollback rule: route 10% traffic to canary."
        hard_rev_txt = "Hard-deleted rollback rule: keep blue cluster warm for 30m."
        id_soft_rev = (await orch.write(tenant_id, soft_rev_txt))["memory_id"]
        id_hard_rev = (await orch.write(tenant_id, hard_rev_txt))["memory_id"]
        assert id_soft_rev is not None and id_hard_rev is not None

        await store.delete(id_soft_rev, hard=False)
        await orch.forget(tenant_id, memory_ids=[id_hard_rev], action="delete")

        for expected_id, txt, intent in (
            (id_soft_rev, soft_rev_txt, "revert"),
            (id_hard_rev, hard_rev_txt, "restore"),
        ):
            w_rev = await orch.write(
                tenant_id,
                txt,
                metadata={"write_intent": intent, "reason": "Confirmed rollback"},
            )
            rev_id = w_rev["memory_id"]
            assert rev_id is not None
            rev_rec = await store.get_by_id(rev_id)
            assert rev_rec is not None and rev_rec.status == MemoryStatus.ACTIVE
            rev_meta = rev_rec.metadata or {}
            assert rev_meta.get("epistemic_state") != "quarantined"
            swap = rev_meta.get("swap_clause") or {}
            assert swap.get("transition") == "deliberate_revert"
            assert swap.get("prior_retired_id") == str(expected_id)
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# #84: Verification Pin Expiry, Inline Tag & Reranker Discount
# ---------------------------------------------------------------------------


def test_verification_pin_evaluation_and_serve_status_markers() -> None:
    now = datetime.now(UTC)
    fresh_pin = {
        "pinned_at": (now - timedelta(seconds=60)).isoformat(),
        "ttl_seconds": 3600,
        "contract_id": "schema",
        "version": "v2",
    }
    expired_pin = {
        "pinned_at": (now - timedelta(seconds=7200)).isoformat(),
        "ttl_seconds": 3600,
        "contract_id": "schema",
        "version": "v2",
    }
    assert evaluate_verification_pin({"verification_pin": fresh_pin}, now=now) == {
        "pinned": True,
        "expired": False,
        "pin_ref": "schema@v2",
    }
    assert evaluate_verification_pin({"verification_pin": expired_pin}, now=now) == {
        "pinned": True,
        "expired": True,
        "pin_ref": "schema@v2",
    }

    fresh_mem = RetrievedMemory(
        record=_make_record(text="Contract v2 valid", metadata={"verification_pin": fresh_pin}),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    expired_mem = RetrievedMemory(
        record=_make_record(text="Contract v2 valid", metadata={"verification_pin": expired_pin}),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    assert get_serve_status_marker(fresh_mem) == "verified_pinned:schema@v2"
    assert get_serve_status_marker(expired_mem) == "stale_verified"

    builder = MemoryPacketBuilder()
    pkt = builder.build([expired_mem], "Contract v2")
    assert pkt.warnings == []
    assert "[stale-verified — pin expired]" in builder.to_llm_context(pkt, max_tokens=1200)


@pytest.mark.asyncio
async def test_verification_pin_expiry_discounts_reranker_score() -> None:
    now = datetime.now(UTC)
    fresh_mem = RetrievedMemory(
        record=_make_record(
            text="Billing schema contract v2 validated.",
            metadata={
                "verification_pin": {
                    "pinned_at": (now - timedelta(seconds=60)).isoformat(),
                    "ttl_seconds": 3600,
                    "contract_id": "schema",
                    "version": "v2",
                }
            },
        ),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    expired_mem = RetrievedMemory(
        record=_make_record(
            text="Billing schema contract v2 validated.",
            metadata={
                "verification_pin": {
                    "pinned_at": (now - timedelta(seconds=7200)).isoformat(),
                    "ttl_seconds": 3600,
                    "contract_id": "schema",
                    "version": "v2",
                }
            },
        ),
        relevance_score=0.82,
        retrieval_source="vector",
    )
    reranker = MemoryReranker()
    ranked, breakdowns = await reranker.rerank_with_breakdown(
        [expired_mem, fresh_mem],
        "Billing schema contract v2",
        max_results=2,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == fresh_mem.record.id
    exp_bd = next(b for b in breakdowns if b["id"] == expired_mem.record.id)
    assert "expired_verification_pin_discounted" in exp_bd["notes"]


# ---------------------------------------------------------------------------
# #85: Path-Enforced Constraint Gate & Contradiction Journal Logging
# ---------------------------------------------------------------------------


def test_extract_typed_constraints_marks_mandatory_and_advisory() -> None:
    mandatory_c = RetrievedMemory(
        record=_make_record(
            text="Do not email the client directly",
            memory_type=MemoryType.CONSTRAINT,
            key="user:policy:no_direct_email",
            confidence=0.95,
        ),
        relevance_score=0.92,
        retrieval_source="constraints",
    )
    advisory_c = RetrievedMemory(
        record=_make_record(
            text="Prefer concise summary bullets in client updates",
            memory_type=MemoryType.CONSTRAINT,
            key="user:policy:concise_bullets",
            confidence=0.72,
            metadata={"advisory_only": True, "was_mandatory": True},
        ),
        relevance_score=0.80,
        retrieval_source="constraints",
    )
    packet = MemoryPacketBuilder().build([mandatory_c, advisory_c], "client email draft")
    typed = (packet.retrieval_meta or {}).get("typed_constraints") or extract_typed_constraints(
        packet
    )
    by_key = {item["constraint_id"]: item for item in typed}
    assert by_key["user:policy:no_direct_email"]["enforcement"] == "mandatory"
    assert by_key["user:policy:concise_bullets"]["enforcement"] == "advisory"


def test_enforce_mandatory_constraints_blocks_violation_and_allows_compliant() -> None:
    clear_contradiction_journal()
    try:
        mandatory_c = RetrievedMemory(
            record=_make_record(
                text="Do not email the client directly",
                memory_type=MemoryType.CONSTRAINT,
                key="user:policy:no_direct_email",
                confidence=0.95,
            ),
            relevance_score=0.92,
            retrieval_source="constraints",
        )
        packet = MemoryPacketBuilder().build([mandatory_c], "client email")

        blocked = enforce_mandatory_constraints(
            "Email the client directly with the draft",
            packet,
            tenant_id="t-gate",
        )
        assert blocked["allowed"] is False
        assert len(blocked["violations"]) == 1
        entries = get_recent_contradictions(tenant_id="t-gate", limit=10)
        assert entries and entries[0]["conflict_type"] == "mandatory_constraint_violation"

        assert (
            enforce_mandatory_constraints(
                "Do not email the client directly before review",
                packet,
                tenant_id="t-gate",
            )["allowed"]
            is True
        )
        assert (
            enforce_mandatory_constraints(
                "Update internal engineering architecture notes",
                packet,
                tenant_id="t-gate",
            )["allowed"]
            is True
        )
    finally:
        clear_contradiction_journal()


# ---------------------------------------------------------------------------
# #87: Silence Inference Half-Life Decay vs Artifact Read
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_silence_inference_half_life_decay_and_inline_marker() -> None:
    stale_ts = (datetime.now(UTC) - timedelta(hours=72)).isoformat()
    artifact_mem = RetrievedMemory(
        record=_make_record(
            text="Deployment migration completed for payment-worker",
            age_days=3,
            metadata={"evidence_kind": "artifact_read"},
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    receipt_mem = RetrievedMemory(
        record=_make_record(
            text="Deployment migration completed for ledger-worker",
            age_days=3,
            metadata={"evidence_kind": "external_receipt"},
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )
    silence_mem = RetrievedMemory(
        record=_make_record(
            text="Deployment migration completed for payment-worker",
            age_days=3,
            metadata={
                "evidence_kind": "silence_inference",
                "last_verified_ts": stale_ts,
                "silence_half_life_hours": 24.0,
            },
        ),
        relevance_score=0.80,
        retrieval_source="vector",
    )

    assert get_serve_status_marker(silence_mem) == "silence_inferred"
    assert get_serve_status_marker(artifact_mem) == "verified_active"
    assert get_serve_status_marker(receipt_mem) == "verified_active"

    reranker = MemoryReranker()
    ranked, breakdowns = await reranker.rerank_with_breakdown(
        [silence_mem, artifact_mem],
        "Deployment migration completed payment-worker",
        max_results=2,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == artifact_mem.record.id
    sil_bd = next(b for b in breakdowns if b["id"] == silence_mem.record.id)
    assert "silence_inference_decayed" in sil_bd["notes"]

    builder = MemoryPacketBuilder()
    pkt = builder.build([silence_mem], "Deployment migration status")
    assert "[silence-inferred — unverified]" in builder.to_llm_context(pkt, max_tokens=1200)


# ---------------------------------------------------------------------------
# #88 + #86: Deontic Inversion & Hint Degradation Guards
# ---------------------------------------------------------------------------


def test_compaction_fidelity_detects_modality_inversions() -> None:
    inv = evaluate_compaction_fidelity(
        ["Do not email the client directly before legal approval."],
        "Coordinate with and email the client directly.",
    )
    loss = inv["loss_profile"]
    assert loss["modality_inversions"] >= 1
    assert "INVERTED" in loss["drift_polarities"]
    assert inv["advisory_only"] is True
    assert loss["constraint_survival_rate"] < 1.0
    assert inv["preserved_decision_spans"]


def test_compaction_fidelity_detects_hint_degradations_and_clean_survival() -> None:
    hint = evaluate_compaction_fidelity(
        ["Must rotate TLS certificates every 14 days before 17:00 UTC."],
        "Must rotate TLS certificates periodically soon.",
    )
    hint_loss = hint["loss_profile"]
    assert hint_loss["hint_degradations"] >= 1
    assert "SOFTENED" in hint_loss["drift_polarities"]
    assert hint["advisory_only"] is True
    assert hint_loss["constraint_survival_rate"] < 1.0
    assert hint["preserved_decision_spans"]

    clean = evaluate_compaction_fidelity(
        ["Must rotate TLS certificates every 14 days before 17:00 UTC."],
        "Must rotate TLS certificates every 14 days before 17:00 UTC.",
    )
    assert clean["loss_profile"]["modality_inversions"] == 0
    assert clean["loss_profile"]["hint_degradations"] == 0
    assert clean["loss_profile"]["constraint_survival_rate"] == 1.0


# ---------------------------------------------------------------------------
# #89: Attempt Identity Collision Detection & Windowed Consolidator Logging
# ---------------------------------------------------------------------------


def test_write_gate_and_collision_detector_handle_attempt_identities() -> None:
    gate = WriteGate()
    chunk = SemanticChunk(
        id="chk-att",
        text="Execute settlement job-42 for batch A",
        chunk_type=ChunkType.STATEMENT,
        source_turn_id="turn-att",
    )
    assert (
        gate.evaluate(chunk, existing_memories=[{"text": chunk.text}], context={}).decision
        == WriteDecision.SKIP
    )
    assert (
        gate.evaluate(
            chunk,
            existing_memories=[{"text": chunk.text}],
            context={"logical_id": "job-42", "attempt_id": "2"},
        ).decision
        != WriteDecision.SKIP
    )

    now = datetime.now(UTC)
    cancel_cols = detect_attempt_identity_collisions(
        [
            {
                "logical_id": "job-42",
                "attempt_id": "1",
                "outcome": "succeeded",
                "worker_id": "w1",
                "timestamp": now.isoformat(),
            },
            {
                "logical_id": "job-42",
                "attempt_id": "2",
                "outcome": "cancelled",
                "worker_id": "w1",
                "timestamp": (now + timedelta(seconds=5)).isoformat(),
            },
        ]
    )
    assert any(c["collision_type"] == "cancel_after_success" for c in cancel_cols)

    dup_cols = detect_attempt_identity_collisions(
        [
            {
                "logical_id": "job-99",
                "attempt_id": "1",
                "outcome": "started",
                "worker_id": "w1",
                "timestamp": now.isoformat(),
            },
            {
                "logical_id": "job-99",
                "attempt_id": "1",
                "outcome": "started",
                "worker_id": "w2",
                "timestamp": (now + timedelta(seconds=1)).isoformat(),
            },
        ]
    )
    assert any(c["collision_type"] == "duplicate_attempt_identity" for c in dup_cols)

    clean_cols = detect_attempt_identity_collisions(
        [
            {
                "logical_id": "job-100",
                "attempt_id": "1",
                "outcome": "failed",
                "worker_id": "w1",
                "timestamp": now.isoformat(),
            },
            {
                "logical_id": "job-100",
                "attempt_id": "2",
                "outcome": "succeeded",
                "worker_id": "w1",
                "timestamp": (now + timedelta(seconds=2)).isoformat(),
            },
        ]
    )
    assert clean_cols == []


@pytest.mark.asyncio
async def test_sqlite_attempt_isolation_and_windowed_consolidator_logs_collision() -> None:
    orch, store, _ = await _make_orchestrator()
    tenant_id = "t-attempt-win"
    now = datetime.now(UTC)
    try:
        r1 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text="Execute settlement job-42 for batch A",
                metadata={
                    "logical_id": "job-42",
                    "attempt_id": "1",
                    "outcome": "succeeded",
                    "worker_id": "worker-1",
                },
                timestamp=now,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        r2 = await store.upsert(
            MemoryRecordCreate(
                tenant_id=tenant_id,
                type=MemoryType.EPISODIC_EVENT,
                text="Execute settlement job-42 for batch A",
                metadata={
                    "logical_id": "job-42",
                    "attempt_id": "2",
                    "outcome": "cancelled",
                    "worker_id": "worker-1",
                },
                timestamp=now + timedelta(seconds=5),
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert r1.id != r2.id

        clear_contradiction_journal()
        consolidator = WindowedMicroSleepConsolidator(
            episodic_store=store,
            neocortical_store=orch.neocortical,
            embedding_client=orch.hippocampal.embeddings,
            llm_client=None,
        )
        await consolidator.consolidate_tenant(tenant_id)
        entries = get_recent_contradictions(tenant_id=tenant_id, limit=10)
        assert any(e["conflict_type"] == "CONFLICT:ATTEMPT_IDENTITY" for e in entries)
    finally:
        clear_contradiction_journal()
        await store.close()


# ---------------------------------------------------------------------------
# #93 + #92: Witness Lineage Echo & Rule-of-Three Confidence Upper Bound
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_witness_lineage_echo_downgrade_and_inline_marker() -> None:
    echo_mem = RetrievedMemory(
        record=_make_record(
            text="Release invariant check passed across shards.",
            confidence=0.95,
            metadata={
                "epistemic_state": "verified",
                "actor_lineage": "agent-alpha",
                "verifier_lineage": "agent-alpha",
                "validator_runs": 5,
                "validator_disagreements": 0,
            },
        ),
        relevance_score=0.84,
        retrieval_source="vector",
    )
    indep_mem = RetrievedMemory(
        record=_make_record(
            text="Release invariant check passed across shards.",
            confidence=0.95,
            metadata={
                "epistemic_state": "verified",
                "actor_lineage": "agent-alpha",
                "verifier_lineage": "auditor-beta",
                "validator_runs": 5,
                "validator_disagreements": 1,
            },
        ),
        relevance_score=0.84,
        retrieval_source="vector",
    )

    assert get_serve_status_marker(echo_mem) == "echo_verified"
    assert get_serve_status_marker(indep_mem) == "verified_active"

    reranker = MemoryReranker()
    ranked, breakdowns = await reranker.rerank_with_breakdown(
        [echo_mem, indep_mem],
        "Release invariant check passed",
        max_results=2,
        skip_cross_encoder=True,
    )
    assert ranked[0].record.id == indep_mem.record.id
    echo_bd = next(b for b in breakdowns if b["id"] == echo_mem.record.id)
    assert "same_lineage_echo_discounted" in echo_bd["notes"]

    builder = MemoryPacketBuilder()
    pkt = builder.build([echo_mem], "Release invariant check")
    assert "[echo-verified — same-lineage witness]" in builder.to_llm_context(pkt, max_tokens=1200)


@pytest.mark.asyncio
async def test_rule_of_three_caps_zero_disagreement_witness() -> None:
    zero_dis_indep = RetrievedMemory(
        record=_make_record(
            text="Independent validator passed all runs.",
            confidence=0.98,
            metadata={
                "actor_lineage": "agent-alpha",
                "verifier_lineage": "auditor-beta",
                "validator_runs": 3,
                "validator_disagreements": 0,
            },
        ),
        relevance_score=0.84,
        retrieval_source="vector",
    )
    reranker = MemoryReranker()
    _, bd_rule3 = await reranker.rerank_with_breakdown(
        [zero_dis_indep],
        "Independent validator passed",
        max_results=1,
        skip_cross_encoder=True,
    )
    assert "zero_disagreement_witness_capped" in bd_rule3[0]["notes"]


# ---------------------------------------------------------------------------
# #97: Completeness Manifest & Coverage-Gated Destruction Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_completeness_manifest_and_exclusion_summary_keys() -> None:
    manifest = _build_completeness_manifest(
        total_raw_candidates=5,
        injected_count=3,
        active_count=4,
        quarantined_count=1,
        tombstones_hidden=0,
        effective_include_pending=False,
        rendered_memories=[],
        tenant_id="t-cov",
        query="q",
    )
    assert {"run_id", "probe_ts", "scope_hash", "is_complete_view", "population_conserved"} <= set(
        manifest.keys()
    )
    assert manifest["is_complete_view"] is False
    assert manifest["population_conserved"] is True

    orch, store, _ = await _make_orchestrator()
    try:
        await orch.write("t-cov-read", "Active service topology record for gateway.")
        pkt = await orch.read("t-cov-read", query="gateway topology", max_results=5)
        rmeta = pkt.retrieval_meta or {}
        assert set(rmeta["exclusion_summary"].keys()) == {
            "candidates_considered",
            "quarantined",
            "injected",
            "dropped_by_budget_or_rank",
        }
        assert {"run_id", "probe_ts", "scope_hash"} <= set(rmeta["completeness_manifest"].keys())
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_coverage_gated_destruction_fail_closes_incomplete_and_stale() -> None:
    now = datetime.now(UTC)
    assert verify_destruction_coverage(None) == (True, "")
    assert verify_destruction_coverage(
        {
            "is_complete_view": False,
            "run_id": "r1",
            "probe_ts": now.isoformat(),
            "scope_hash": "abc",
        }
    ) == (False, "incomplete_or_unverified_coverage")
    assert verify_destruction_coverage(
        {
            "is_complete_view": True,
            "run_id": "r1",
            "probe_ts": (now - timedelta(seconds=3600)).isoformat(),
            "scope_hash": "abc",
        }
    ) == (False, "stale_coverage_window")

    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    try:
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-cov-exec",
                type=MemoryType.EPISODIC_EVENT,
                text="Low-importance transient log entry.",
                importance=0.05,
                confidence=0.1,
                decay_rate=0.5,
                timestamp=now - timedelta(days=200),
                provenance=Provenance(source=MemorySource.AGENT_INFERRED),
            )
        )
        executor = ForgettingExecutor(store)
        op = ForgettingOperation(
            action=ForgettingAction.DELETE,
            memory_id=rec.id,
            relevance_score=0.05,
            reason="coverage test",
        )
        res_inc = await executor.execute(
            [op],
            coverage_attestation={
                "is_complete_view": False,
                "run_id": "r1",
                "probe_ts": now.isoformat(),
                "scope_hash": "h1",
            },
        )
        assert res_inc.deleted == 0
        assert res_inc.skipped_uncovered == 1
        assert (await store.get_by_id(rec.id)).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

        worker = ForgettingWorker(store)
        report_stale = await worker.run_forgetting(
            "t-cov-exec",
            "u1",
            coverage_attestation={
                "is_complete_view": True,
                "run_id": "r-stale",
                "probe_ts": (now - timedelta(seconds=3600)).isoformat(),
                "scope_hash": "h1",
            },
        )
        assert report_stale.result.deleted == 0
        assert report_stale.result.skipped_uncovered >= 1
        assert (await store.get_by_id(rec.id)).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

        res_ok = await executor.execute(
            [op],
            coverage_attestation={
                "is_complete_view": True,
                "run_id": "r2",
                "probe_ts": now.isoformat(),
                "scope_hash": "h2",
            },
        )
        assert res_ok.deleted == 1
        assert res_ok.skipped_uncovered == 0
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# #102 + #90 + #99: Per-Claim Addressability & Reconstructed Provenance Gate
# ---------------------------------------------------------------------------


def test_claim_addressability_pointers_stale_witness_and_dangling() -> None:
    src_text = "Deploy gate requires two approvals before production merge."
    fid = evaluate_compaction_fidelity(
        [src_text],
        "Deploy gate requires two approvals before production merge. Switch traffic slowly.",
        source_ids=["ep-102"],
    )
    ptrs = fid["claim_pointers"]
    assert len(ptrs) == 2
    assert {p["provenance_class"] for p in ptrs} <= {"observed", "compressed", "inferred"}
    assert "ep-102" in fid["source_content_hashes"]

    assert verify_claim_addressability(fid, {"ep-102": src_text})["status"] == "valid"
    assert (
        verify_claim_addressability(fid, {"ep-102": "Deploy gate requires zero approvals."})[
            "status"
        ]
        == "stale_witness"
    )
    assert verify_claim_addressability(fid, {})["status"] == "dangling_pointer"


def test_in_batch_addressability_stamps_stale_witness() -> None:
    ep_id = uuid4()
    live_ep = RetrievedMemory(
        record=MemoryRecord(
            id=ep_id,
            tenant_id="t-addr",
            type=MemoryType.EPISODIC_EVENT,
            text="Updated live source text after edit.",
            confidence=0.9,
            importance=0.7,
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        ),
        relevance_score=0.85,
        retrieval_source="vector",
    )
    old_hash = hashlib.sha256(b"Original source text before edit.").hexdigest()[:16]
    derived = RetrievedMemory(
        record=_make_record(
            tenant_id="t-addr",
            text="Derived summary claim.",
            metadata={"source_content_hashes": {str(ep_id): old_hash}},
        ),
        relevance_score=0.85,
        retrieval_source="facts",
    )
    _stamp_in_batch_addressability([live_ep, derived])
    assert derived.record.metadata["addressability_status"] == "stale_witness"
    assert get_serve_status_marker(derived) == "stale_witness"


def test_normalize_write_provenance_demotes_prose_and_preserves_addressable_refs() -> None:
    prose_norm = normalize_write_provenance_metadata(
        {"cited": True, "citation": "Tuesday sync with Bob"}
    )
    assert prose_norm["provenance_kind"] == "reconstructed"
    assert prose_norm["cited"] is False
    assert prose_norm["advisory_only"] is True

    for ref in (
        "https://docs.example.com/runbook",
        "/var/log/deploy.log",
        "sha256:deadbeef",
        "msg:123",
    ):
        ok_norm = normalize_write_provenance_metadata({"cited": True, "source_ref": ref})
        assert ok_norm.get("provenance_kind") != "reconstructed"
        assert ok_norm["cited"] is True


@pytest.mark.asyncio
async def test_reconstructed_provenance_persists_across_compress_and_tag_projection() -> None:
    store = SQLiteMemoryStore(db_path=":memory:")
    await store.initialize()
    try:
        rec = await store.upsert(
            MemoryRecordCreate(
                tenant_id="t-recon",
                type=MemoryType.EPISODIC_EVENT,
                text="Agreed to use blue-green cutover after Tuesday sync.",
                metadata={"cited": True, "citation": "Tuesday sync with Bob"},
                confidence=0.82,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
        )
        assert (rec.metadata or {}).get("provenance_kind") == "reconstructed"

        executor = ForgettingExecutor(store, compression_max_chars=30)
        await executor._execute_compress(
            ForgettingOperation(
                action=ForgettingAction.COMPRESS,
                memory_id=rec.id,
                relevance_score=0.1,
                reason="compress reconstructed",
                compressed_text="Use blue-green cutover.",
            )
        )
        compressed = await store.get_by_id(rec.id)
        assert compressed is not None
        assert (compressed.metadata or {}).get("provenance_kind") == "reconstructed"
        recon_mem = RetrievedMemory(
            record=compressed, relevance_score=0.80, retrieval_source="vector"
        )
        assert get_serve_status_marker(recon_mem) == "reconstructed_provenance"
    finally:
        await store.close()

    projected_meta: dict[str, Any] = {}
    HybridRetriever._project_epistemic_tags(["epistemic:reconstructed"], projected_meta)
    assert projected_meta["provenance_kind"] == "reconstructed"
    assert projected_meta["advisory_only"] is True
