"""Unit tests for v3.1 architectural & benchmark upgrades across Working Memory,
WriteGate cue protection, 4-axis Hard Invariant Constraints, System-1 Associative
Residual Adapter, Formal AGM Belief Revision, and Namespace Isolation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from src.core.enums import MemorySource, MemoryType
from src.core.schemas import MemoryRecord, MemoryRecordCreate, Provenance, RetrievedMemory
from src.extraction.constraint_extractor import ConstraintExtractor, ConstraintObject
from src.forgetting.interference import InterferenceResult
from src.forgetting.scorer import RelevanceScorer, ScorerConfig
from src.forgetting.worker import ForgettingWorker
from src.memory.hippocampal.write_gate import WriteDecision, WriteGate
from src.memory.working.manager import WorkingMemoryManager
from src.memory.working.models import ChunkType, SemanticChunk
from src.reconsolidation.belief_revision import BeliefRevisionEngine, RevisionStrategy
from src.reconsolidation.conflict_detector import ConflictResult, ConflictType
from src.retrieval.associative_adapter import AssociativeResidualAdapter
from src.retrieval.packet_builder import MemoryPacketBuilder
from src.utils.ner import extract_fast_entities_and_relations


class TestReadWriteExecutiveWorkingMemory:
    @pytest.mark.asyncio
    async def test_pre_gate_chunking_does_not_leak_into_working_memory(self) -> None:
        wm = WorkingMemoryManager()
        chunks = await wm.chunk_for_encoding(
            tenant_id="t1",
            scope_id="s1",
            text="api_key=sk-secret99999999",
            role="user",
        )
        assert len(chunks) == 1
        state = await wm.get_state("t1", "s1")
        assert state.chunks == []

    @pytest.mark.asyncio
    async def test_executive_slice_and_query_conditioning(self) -> None:
        wm = WorkingMemoryManager()
        rec1 = MemoryRecord(
            tenant_id="t1",
            context_tags=["task"],
            type=MemoryType.EPISODIC_EVENT,
            text="My goal is to migrate the billing service to PostgreSQL.",
            entities=[],
            metadata={"speaker": "Alice"},
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        rec2 = MemoryRecord(
            tenant_id="t1",
            context_tags=["tool"],
            type=MemoryType.TOOL_RESULT,
            text="Error: connection refused on port 5432 during migration.",
            metadata={"source_role": "tool"},
            provenance=Provenance(source=MemorySource.TOOL_RESULT),
        )
        await wm.record_stored_records("t1", "s1", [rec1], role="user")
        await wm.record_stored_records(
            "t1", "s1", [rec2], role="tool", metadata={"subtask": "Verify pg_hba.conf"}
        )
        # Seed active entity focus
        st = await wm.get_state("t1", "s1")
        st.active_entities.append("PostgreSQL")

        exec_slice = await wm.get_executive_slice("t1", scope_id="s1")
        assert any("migrate the billing service" in g for g in exec_slice["active_goals"])
        assert any("Verify pg_hba.conf" in s for s in exec_slice["active_subtasks"])
        assert any("connection refused" in e for e in exec_slice["recent_errors"])
        assert any("Active Goal" in ln for ln in exec_slice["markdown_lines"])

        cond_q, recent_ctx, _ = await wm.condition_query("t1", "How do I fix it?", scope_id="s1")
        assert "PostgreSQL" in cond_q
        assert recent_ctx is not None
        assert "Active goals:" in recent_ctx

        await wm.clear_tenant("t1")
        cleared = await wm.get_executive_slice("t1", scope_id="s1")
        assert cleared["active_goals"] == []


class TestWriteGateCueAndShiftProtection:
    def test_conversational_secret_word_not_false_positive_skipped(self) -> None:
        gate = WriteGate()
        chunk = SemanticChunk(
            id="c1",
            text="My secret: consistency and daily practice.",
            chunk_type=ChunkType.STATEMENT,
            salience=0.6,
        )
        res = gate.evaluate(chunk)
        assert res.decision == WriteDecision.STORE

        real_secret = SemanticChunk(
            id="c2",
            text="api_secret=sk-live-9876543210abcdef",
            chunk_type=ChunkType.STATEMENT,
            salience=0.9,
        )
        assert gate.evaluate(real_secret).decision == WriteDecision.SKIP

    def test_polarity_state_shift_not_dropped_by_jaccard_overlap(self) -> None:
        gate = WriteGate()
        existing = [{"text": "I eat shellfish every summer at the coast."}]
        shift_chunk = SemanticChunk(
            id="c3",
            text="I no longer eat shellfish every summer at the coast.",
            chunk_type=ChunkType.STATEMENT,
            salience=0.4,
        )
        res = gate.evaluate(shift_chunk, existing_memories=existing)
        assert res.decision == WriteDecision.STORE
        assert res.novelty >= 0.5
        assert res.importance >= 0.55


class TestFourAxisConstraintsAndShielding:
    def test_all_four_axes_and_gotcha_render_under_must_follow_invariant_block(self) -> None:
        builder = MemoryPacketBuilder()
        mems = [
            RetrievedMemory(
                record=MemoryRecord(
                    tenant_id="t",
                    context_tags=[],
                    type=MemoryType.CONSTRAINT,
                    text="Ever since my bike crash, I avoid night cycling.",
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                    metadata={"constraints": [{"constraint_type": "causal", "provenance": ["t1"]}]},
                ),
                relevance_score=0.88,
                retrieval_source="constraints",
            ),
            RetrievedMemory(
                record=MemoryRecord(
                    tenant_id="t",
                    context_tags=[],
                    type=MemoryType.CONSTRAINT,
                    text="Saving up for a house deposit this year.",
                    provenance=Provenance(source=MemorySource.USER_EXPLICIT),
                    metadata={"constraints": [{"constraint_type": "goal", "provenance": ["t2"]}]},
                ),
                relevance_score=0.85,
                retrieval_source="constraints",
            ),
            RetrievedMemory(
                record=MemoryRecord(
                    tenant_id="t",
                    context_tags=[],
                    type=MemoryType.GOTCHA,
                    text="Clicking Submit without saving draft wipes the ServiceNow form.",
                    provenance=Provenance(source=MemorySource.TOOL_RESULT),
                    metadata={"trajectory_id": "traj_42"},
                ),
                relevance_score=0.90,
                retrieval_source="constraints",
            ),
        ]
        packet = builder.build(mems, "Should I buy an expensive carbon night-riding bike?")
        md = builder.to_llm_context(packet, max_tokens=1000, format="markdown")
        assert "## Active User Constraints (Must Follow)" in md
        assert "[Causal] (from t1)" in md
        assert "[Goal] (from t2)" in md
        assert "[Gotcha] (from traj_42)" in md
        assert "Other Constraints to Consider" not in md

    def test_protected_types_never_decay_or_get_duplicate_deleted(self) -> None:
        cfg = ScorerConfig(keep_threshold=0.99, decay_threshold=0.95)
        scorer = RelevanceScorer(config=cfg)
        for mtype in (MemoryType.CONSTRAINT, MemoryType.GOTCHA, MemoryType.PREFERENCE):
            rec = MemoryRecord(
                tenant_id="t",
                context_tags=[],
                type=mtype,
                text="Critical rule",
                confidence=0.2,
                importance=0.2,
                timestamp=datetime.now(UTC) - timedelta(days=400),
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
            assert scorer.score(rec).suggested_action == "keep"

        id_a, id_b = str(uuid4()), str(uuid4())
        worker = ForgettingWorker(store=None)  # type: ignore[arg-type]
        dups = [
            InterferenceResult(
                memory_id=id_a,
                interfering_memory_id=id_b,
                interference_type="duplicate",
                similarity=0.96,
                recommendation="delete",
                keep_id=id_a,
            )
        ]
        ops = worker._plan_duplicate_resolution(
            dups, mem_types_by_id={id_a: "constraint", id_b: "constraint"}
        )
        assert ops == []

    @pytest.mark.asyncio
    async def test_heuristic_supersession_detects_explicit_state_reversal(self) -> None:
        old = ConstraintObject(
            "state", "user", "I am training for the Boston marathon", scope=["running"]
        )
        new = ConstraintObject(
            "state",
            "user",
            "I stopped training for the marathon due to knee injury",
            scope=["running"],
        )
        assert await ConstraintExtractor.detect_supersession(old, new, allow_heuristic=True) is True


class TestAssociativeResidualAdapter:
    def test_low_rank_fit_save_load_improves_trigger_target_alignment(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        triggers = rng.normal(size=(24, 32)).astype(np.float32)
        targets = rng.normal(size=(24, 32)).astype(np.float32)

        adapter = AssociativeResidualAdapter(low_rank_scale=1.0)
        stats = adapter.fit_pairs(triggers, targets, rank=12, reg=1e-3)
        assert stats["mean_cosine_after"] > stats["mean_cosine_before"]

        model_path = tmp_path / "assoc_adapter.json"
        adapter.save(model_path)
        loaded = AssociativeResidualAdapter.load(model_path)
        assert loaded.has_trained_projection
        q_vec, strength = loaded.transform_query_vector(triggers[0].tolist())
        assert q_vec is not None
        assert strength > 0.0

    @pytest.mark.asyncio
    async def test_cortical_bridge_bank_transports_distant_query_to_parent_episode(self) -> None:
        parent_id = uuid4()
        # Query matches the Proustian cue ([1, 0, 0, 0]), while verbatim parent is orthogonal ([0, 1, 0, 0])
        parent_rec = MemoryRecord(
            id=parent_id,
            tenant_id="t1",
            context_tags=[],
            type=MemoryType.EPISODIC_EVENT,
            text="Last winter a wasp stung my throat and I ended up in the ER.",
            embedding=[0.0, 1.0, 0.0, 0.0],
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        cue_rec = MemoryRecord(
            id=uuid4(),
            tenant_id="t1",
            context_tags=[],
            type=MemoryType.CONSTRAINT,
            text="[Proustian Cue] Outdoor picnic dining hazard",
            embedding=[1.0, 0.0, 0.0, 0.0],
            metadata={"proustian_cue_pointer": True, "parent_episode_id": str(parent_id)},
            provenance=Provenance(source=MemorySource.AGENT_INFERRED),
        )

        class _MockStore:
            async def scan(self, tenant_id: str, filters=None, limit: int = 400):
                return [cue_rec, parent_rec]

            async def get_by_ids_batch(self, ids):
                return [parent_rec]

            async def vector_search(
                self, tenant_id: str, embedding, top_k=10, context_filter=None, filters=None
            ):
                sim = float(np.dot(embedding, parent_rec.embedding))
                cp = parent_rec.model_copy(deep=True)
                cp.metadata["_similarity"] = sim
                return [cp] if sim > 0.4 else []

        cand = RetrievedMemory(
            record=parent_rec.model_copy(deep=True),
            relevance_score=0.15,
            retrieval_source="vector",
        )
        adapter = AssociativeResidualAdapter(alpha=0.6, bridge_beta=1.0)
        hits, meta = await adapter.augment_and_rescore(
            store=_MockStore(),
            tenant_id="t1",
            query_embedding=[0.98, 0.05, 0.0, 0.0],
            candidates=[cand],
        )
        assert cand.relevance_score > 0.35
        assert cand.record.metadata.get("_associative_boosted") is True
        assert meta["bridge_pairs"] == 1
        assert len(hits) == 1


class TestFormalBeliefRevisionAndFastNER:
    def test_belief_revision_populates_supersedes_id_and_namespace(self) -> None:
        old_id = uuid4()
        old_mem = MemoryRecord(
            id=old_id,
            tenant_id="t1",
            namespace="ns_alpha",
            context_tags=["personal"],
            type=MemoryType.SEMANTIC_FACT,
            text="I live in Austin.",
            key="user:location:city",
            provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        )
        conflict = ConflictResult(
            conflict_type=ConflictType.TEMPORAL_CHANGE,
            confidence=0.92,
            old_statement="I live in Austin.",
            new_statement="I moved to Seattle.",
            is_superseding=True,
            reasoning="Moved cities",
        )
        plan = BeliefRevisionEngine().plan_revision(
            conflict, old_mem, MemoryType.SEMANTIC_FACT, "t1", evidence_id="turn_9"
        )
        assert plan.strategy == RevisionStrategy.TIME_SLICE
        add_op = next(op for op in plan.operations if op.new_record is not None)
        assert add_op.new_record is not None
        assert add_op.new_record.supersedes_id == old_id
        assert add_op.new_record.namespace == "ns_alpha"

    def test_fast_ner_extracts_entities_relations_and_preserves_metadata_edges(self) -> None:
        ents, rels = extract_fast_entities_and_relations(
            "Caroline: I started working at OpenAI after moving to San Francisco.",
            speaker="Caroline",
            metadata={
                "relations": [
                    {
                        "subject": "State_0",
                        "predicate": "TRANSITIONS_VIA",
                        "object": "State_1",
                        "confidence": 0.95,
                    }
                ]
            },
        )
        ent_names = {e.normalized for e in ents}
        preds = {r.predicate for r in rels}
        assert "Caroline" in ent_names
        assert "OpenAI" in ent_names
        assert "TRANSITIONS_VIA" in preds
        assert "WORKS_AT" in preds

    @pytest.mark.asyncio
    async def test_sqlite_namespace_isolation_and_graph_belief_revision(
        self, tmp_path: Path
    ) -> None:
        from cml.storage.sqlite_neocortical import SQLiteGraphStore
        from cml.storage.sqlite_store import SQLiteMemoryStore

        store = SQLiteMemoryStore(db_path=tmp_path / "ns_test.db")
        await store.initialize()
        await store.upsert(
            MemoryRecordCreate(
                tenant_id="t1",
                namespace="haystack_a",
                context_tags=[],
                type=MemoryType.GOTCHA,
                text="Form freezes if Priority is P1",
                embedding=[1.0, 0.0, 0.0],
                provenance=Provenance(source=MemorySource.TOOL_RESULT),
            )
        )
        await store.upsert(
            MemoryRecordCreate(
                tenant_id="t1",
                namespace="haystack_b",
                context_tags=[],
                type=MemoryType.GOTCHA,
                text="Dashboard requires Admin role",
                embedding=[1.0, 0.0, 0.0],
                provenance=Provenance(source=MemorySource.TOOL_RESULT),
            )
        )
        hits_a = await store.vector_search(
            "t1", [1.0, 0.0, 0.0], top_k=5, filters={"namespace": "haystack_a"}
        )
        assert [h.text for h in hits_a] == ["Form freezes if Priority is P1"]

        gstore = SQLiteGraphStore(store)
        await gstore.merge_edge(
            "t1",
            "t1",
            "Alice",
            "LIVES_IN",
            "Austin",
            properties={"evidence_ids": ["ep_old"], "is_current": True},
        )
        await gstore.record_belief_revision(
            "t1", "t1", old_id="ep_old", new_id="ep_new", relation_type="SUPERSEDES"
        )
        active_edges = await gstore.get_entity_facts("t1", "t1", "Alice")
        assert active_edges == []
        await store.close()
