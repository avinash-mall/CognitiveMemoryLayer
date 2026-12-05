"""Unit tests for Track B Neuro-Consolidation Pillars:
- BA10 Prospective Goals & Values (ProspectiveMemoryEngine + WindowedMicroSleepConsolidator)
- Dentate Gyrus (DG) Episode Separation vs Bi-Temporal Singleton Lineage
- Basal Ganglia Procedural Skill Compilation & Playbook Formatting
- Neocortical SemanticFactStore SQL Namespace Parity & Bi-Temporal Backfill
- Conway Tier-3 Query-Congruent DMN Self-Profile Formatting
- Non-Destructive Bi-Temporal Episodic Supersession in BeliefRevisionEngine
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from src.consolidation.windowed_consolidator import WindowedMicroSleepConsolidator
from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryRecord, MemoryRecordCreate, Provenance
from src.memory.dmn import ConceptualSelfProfile, PersistentDMNStore
from src.memory.neocortical.fact_store import SemanticFactStore
from src.memory.neocortical.store import NeocorticalStore
from src.memory.procedural import ProceduralMemoryEngine, ProceduralSkill
from src.memory.prospective import ProspectiveMemoryEngine
from src.reconsolidation.belief_revision import BeliefRevisionEngine, RevisionStrategy
from src.reconsolidation.conflict_detector import ConflictResult, ConflictType
from src.storage.models import SemanticFactModel
from src.storage.noop_stores import NoOpGraphStore


def _make_episode(
    text: str,
    *,
    tenant_id: str = "t1",
    session_id: str = "s1",
    timestamp: datetime | None = None,
    speaker: str = "Alice",
    turn_idx: int = 0,
    mem_type: MemoryType = MemoryType.EPISODIC_EVENT,
    metadata: dict[str, Any] | None = None,
) -> MemoryRecord:
    meta = {"speaker": speaker, "turn_idx": turn_idx, **(metadata or {})}
    return MemoryRecord(
        id=uuid4(),
        tenant_id=tenant_id,
        context_tags=["conversation"],
        source_session_id=session_id,
        type=mem_type,
        text=text,
        confidence=0.9,
        importance=0.6,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
        timestamp=timestamp or datetime(2024, 5, 1, 10, 0, tzinfo=UTC),
        metadata=meta,
    )


class _InMemoryEpisodicStore:
    def __init__(self, records: list[MemoryRecord] | None = None) -> None:
        self.records: list[MemoryRecord] = list(records or [])
        self.upserted: list[MemoryRecordCreate] = []
        self.patches: list[tuple[Any, dict[str, Any]]] = []

    async def scan(
        self,
        tenant_id: str,
        filters: dict[str, Any] | None = None,
        limit: int = 2000,
    ) -> list[MemoryRecord]:
        return [r for r in self.records if r.tenant_id == tenant_id][:limit]

    async def upsert(self, rec: MemoryRecordCreate) -> MemoryRecord:
        self.upserted.append(rec)
        created = MemoryRecord(
            id=uuid4(),
            tenant_id=rec.tenant_id,
            context_tags=list(rec.context_tags or []),
            source_session_id=rec.source_session_id,
            namespace=rec.namespace,
            type=rec.type,
            text=rec.text,
            key=rec.key,
            confidence=rec.confidence,
            importance=rec.importance,
            provenance=rec.provenance,
            timestamp=rec.timestamp or datetime.now(UTC),
            metadata=dict(rec.metadata or {}),
        )
        self.records.append(created)
        return created

    async def update(
        self,
        record_id: Any,
        patch: dict[str, Any],
        increment_version: bool = False,
    ) -> None:
        self.patches.append((record_id, patch))


class _FakeEmbeddingClient:
    async def embed(self, text: str) -> Any:
        return SimpleNamespace(embedding=[0.1, 0.2, 0.3, 0.4])

    async def embed_batch(self, texts: list[str]) -> list[Any]:
        return [SimpleNamespace(embedding=[0.1, 0.2, 0.3, 0.4]) for _ in texts]


class _FakeLLMClient:
    model = "fake-test-llm"

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    async def complete(self, prompt: str, **kwargs: Any) -> str:
        return json.dumps(self.payload)


class _FakeScalarResult:
    def __init__(self, rows: list[SemanticFactModel]) -> None:
        self._rows = rows

    def scalars(self) -> _FakeScalarResult:
        return self

    def all(self) -> list[SemanticFactModel]:
        return list(self._rows)

    def scalar_one_or_none(self) -> SemanticFactModel | None:
        return self._rows[0] if self._rows else None


class _InMemoryFactSession:
    def __init__(self, rows: list[SemanticFactModel], queries: list[str]) -> None:
        self._rows = rows
        self._queries = queries
        self._pending: list[SemanticFactModel] = []

    async def __aenter__(self) -> _InMemoryFactSession:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    def add(self, model: SemanticFactModel) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        if getattr(model, "created_at", None) is None:
            model.created_at = now
        if getattr(model, "updated_at", None) is None:
            model.updated_at = now
        self._pending.append(model)

    async def flush(self) -> None:
        for m in self._pending:
            if m not in self._rows:
                self._rows.append(m)
        self._pending.clear()

    async def commit(self) -> None:
        await self.flush()

    async def refresh(self, model: SemanticFactModel) -> None:
        return None

    async def execute(self, stmt: Any) -> _FakeScalarResult:
        compiled = stmt.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
        sql = str(compiled)
        self._queries.append(sql)

        rows = list(self._rows)
        # Filter by tenant_id = '...'
        m_tenant = re.search(r"semantic_facts\.tenant_id\s*=\s*'([^']*)'", sql)
        if m_tenant:
            tid = m_tenant.group(1)
            rows = [r for r in rows if r.tenant_id == tid]

        # Filter by key = '...'
        m_key = re.search(r"semantic_facts\.key\s*=\s*'([^']*)'", sql)
        if m_key:
            k = m_key.group(1)
            rows = [r for r in rows if r.key == k]

        # Filter by is_current IS true
        if re.search(r"semantic_facts\.is_current\s+(?:IS\s+true|=\s*true)", sql, re.IGNORECASE):
            rows = [r for r in rows if bool(r.is_current)]

        # Filter by ILIKE / LIKE lower(...) clauses if present
        ilike_terms = re.findall(r"(?:I?LIKE)\s+(?:lower\()?'%+([^%']*)%+'", sql, re.IGNORECASE)
        if ilike_terms:
            terms_low = [t.lower() for t in ilike_terms if t]
            rows = [
                r
                for r in rows
                if any(
                    t in f"{r.key} {r.subject} {r.predicate} {r.value}".lower() for t in terms_low
                )
            ]

        if "ORDER BY semantic_facts.is_current DESC" in sql:
            rows.sort(
                key=lambda r: (
                    bool(r.is_current),
                    r.updated_at or datetime.min,
                ),
                reverse=True,
            )
        elif "ORDER BY semantic_facts.version DESC" in sql:
            rows.sort(key=lambda r: int(r.version or 0), reverse=True)
        elif "ORDER BY semantic_facts.confidence DESC" in sql:
            rows.sort(
                key=lambda r: (
                    float(r.confidence or 0.0),
                    r.updated_at or datetime.min,
                ),
                reverse=True,
            )

        m_lim = re.search(r"LIMIT\s+(\d+)", sql)
        if m_lim:
            rows = rows[: int(m_lim.group(1))]
        return _FakeScalarResult(rows)


class _InMemoryFactStoreHandle:
    def __init__(self) -> None:
        self.rows: list[SemanticFactModel] = []
        self.queries: list[str] = []

    def session_factory(self) -> _InMemoryFactSession:
        return _InMemoryFactSession(self.rows, self.queries)

    async def dispose(self) -> None:
        return None


async def _make_sqlite_fact_store() -> tuple[SemanticFactStore, _InMemoryFactStoreHandle]:
    handle = _InMemoryFactStoreHandle()
    return SemanticFactStore(handle.session_factory), handle


class TestBA10ProspectiveGoalsAndValues:
    def test_induce_triggers_goals_values_and_default_max_count_6(self) -> None:
        text = (
            "I broke my ankle last month and I am allergic to peanuts. "
            "We are on a tight budget right now and adopted a puppy. "
            "I signed up for a Python course and started a course in data science. "
            "Sustainability is important to me and I prefer durable goods."
        )
        triggers = ProspectiveMemoryEngine.induce_triggers(text)
        types = {t.trigger_type for t in triggers}
        assert "goal_commitment" in types
        assert "value_self_guide" in types
        assert "causal_constraint" in types
        assert "event_intention" in types
        assert len(triggers) == 6  # max_count default increased from 4 to 6

    def test_goal_and_value_cue_domains(self) -> None:
        g = ProspectiveMemoryEngine.induce_triggers("I am working toward a marathon finish.")
        assert any(
            t.trigger_type == "goal_commitment"
            and "habits" in t.condition_cue
            and "learning" in t.condition_cue
            for t in g
        )

        v = ProspectiveMemoryEngine.induce_triggers(
            "I don't care about flashy brands; experiences matter more than money."
        )
        assert any(
            t.trigger_type == "value_self_guide"
            and "shopping" in t.condition_cue
            and "priorities" in t.condition_cue
            for t in v
        )

    @pytest.mark.asyncio
    async def test_windowed_consolidator_emits_supplementary_ba10_pointers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CML_WINDOW_CACHE_DISABLED", "1")
        ep0 = _make_episode(
            "I signed up for a pottery class this fall.",
            turn_idx=0,
        )
        ep1 = _make_episode(
            "My goal is to build a daily meditation habit.",
            turn_idx=1,
        )
        ep2 = _make_episode(
            "I prefer durable, repairable appliances over flashy gadgets.",
            turn_idx=2,
        )
        store = _InMemoryEpisodicStore([ep0, ep1, ep2])
        fact_store, engine = await _make_sqlite_fact_store()
        try:
            neocortical = NeocorticalStore(NoOpGraphStore(), fact_store)
            # LLM already covers turn_index=0; turns 1 and 2 are uncovered
            llm = _FakeLLMClient(
                {
                    "facts": [],
                    "hyperedges": [],
                    "proustian_pointers": [
                        {
                            "speaker": "Alice",
                            "turn_index": 0,
                            "constraint_type": "goal",
                            "implicit_lesson_or_boundary": "Joined a pottery class",
                            "future_cue_scenarios": ["weekend creative hobby"],
                        }
                    ],
                    "chapter_gist": {
                        "title": "Goals",
                        "summary": "Discussed goals.",
                        "participants": ["Alice"],
                    },
                    "persona_deltas": [],
                }
            )
            consolidator = WindowedMicroSleepConsolidator(
                episodic_store=store,
                neocortical_store=neocortical,
                embedding_client=_FakeEmbeddingClient(),
                llm_client=llm,
            )
            stats = await consolidator.consolidate_tenant("t1")
            assert stats["proustian_pointers_stored"] == 3

            pointers = [
                r for r in store.upserted if (r.metadata or {}).get("proustian_cue_pointer")
            ]
            assert len(pointers) == 3
            parent_ids = [r.metadata["parent_episode_id"] for r in pointers]
            assert parent_ids.count(str(ep0.id)) == 1  # not duplicated!
            assert str(ep1.id) in parent_ids
            assert str(ep2.id) in parent_ids

            ep1_ptr = next(r for r in pointers if r.metadata["parent_episode_id"] == str(ep1.id))
            ep2_ptr = next(r for r in pointers if r.metadata["parent_episode_id"] == str(ep2.id))
            assert ep1_ptr.metadata["constraints"][0]["constraint_type"] == "goal"
            assert ep2_ptr.metadata["constraints"][0]["constraint_type"] == "value"
        finally:
            await engine.dispose()


class TestDentateGyrusAndBiTemporalLineage:
    @pytest.mark.asyncio
    async def test_dg_session_separation_and_bitemporal_singleton_chain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CML_WINDOW_CACHE_DISABLED", "1")
        t1 = datetime(2023, 2, 10, 12, 0, tzinfo=UTC)
        t2 = datetime(2024, 7, 20, 12, 0, tzinfo=UTC)

        ep_s1 = _make_episode(
            "Alice took a weekend trip and lived in Boston.",
            session_id="sess-1",
            timestamp=t1,
            turn_idx=0,
        )
        ep_s2 = _make_episode(
            "Alice took a weekend trip and moved to Seattle.",
            session_id="sess-2",
            timestamp=t2,
            turn_idx=0,
        )

        store = _InMemoryEpisodicStore([ep_s1, ep_s2])
        fact_store, engine = await _make_sqlite_fact_store()
        try:
            neocortical = NeocorticalStore(NoOpGraphStore(), fact_store)

            # Note: windowing splits sess-1 and sess-2 into 2 windows because source_session_id differs
            class _SeqLLM:
                model = "seq-llm"

                async def complete(self, prompt: str, **kwargs: Any) -> str:
                    if "Boston" in prompt:
                        return json.dumps(
                            {
                                "facts": [
                                    {
                                        "subject": "Alice",
                                        "predicate": "travel_trip",
                                        "value": "weekend getaway",
                                        "category": "attribute",
                                        "turn_indices": [0],
                                    },
                                    {
                                        "subject": "Alice",
                                        "predicate": "current_city",
                                        "value": "Boston",
                                        "category": "identity",
                                        "turn_indices": [0],
                                    },
                                ],
                                "hyperedges": [],
                                "proustian_pointers": [],
                                "chapter_gist": {},
                                "persona_deltas": [],
                            }
                        )
                    return json.dumps(
                        {
                            "facts": [
                                {
                                    "subject": "Alice",
                                    "predicate": "travel_trip",
                                    "value": "weekend getaway",
                                    "category": "attribute",
                                    "turn_indices": [0],
                                },
                                {
                                    "subject": "Alice",
                                    "predicate": "current_city",
                                    "value": "Seattle",
                                    "category": "identity",
                                    "turn_indices": [0],
                                },
                            ],
                            "hyperedges": [],
                            "proustian_pointers": [],
                            "chapter_gist": {},
                            "persona_deltas": [],
                        }
                    )

            consolidator = WindowedMicroSleepConsolidator(
                episodic_store=store,
                neocortical_store=neocortical,
                embedding_client=_FakeEmbeddingClient(),
                llm_client=_SeqLLM(),
            )
            stats = await consolidator.consolidate_tenant("t1")
            assert stats["facts_stored"] == 4

            # DG orthogonalization: both non-singleton travel_trip facts coexist under distinct keys
            trips = await fact_store.search_facts("t1", "weekend getaway", limit=10)
            assert len(trips) == 2
            assert len({f.key for f in trips}) == 2

            # Singleton current_city: chronological bi-temporal supersession chain
            cities = await fact_store.search_facts(
                "t1", "current_city", limit=10, include_superseded=True
            )
            assert len(cities) == 2
            current_city = next(f for f in cities if f.is_current)
            old_city = next(f for f in cities if not f.is_current)
            assert current_city.value == "Seattle"
            assert current_city.version == 2
            assert current_city.supersedes_id == old_city.id
            assert old_city.value == "Boston"
            assert old_city.valid_to is not None

            # Re-running the exact same session produces the identical DG key (idempotent)
            ep_s1_rerun = _make_episode(
                "Alice took a weekend trip and lived in Boston.",
                session_id="sess-1",
                timestamp=t1,
                turn_idx=0,
            )
            store2 = _InMemoryEpisodicStore([ep_s1_rerun])
            consolidator2 = WindowedMicroSleepConsolidator(
                episodic_store=store2,
                neocortical_store=neocortical,
                embedding_client=_FakeEmbeddingClient(),
                llm_client=_SeqLLM(),
            )
            await consolidator2.consolidate_tenant("t1")
            trips_after_rerun = await fact_store.search_facts("t1", "weekend getaway", limit=10)
            assert len(trips_after_rerun) == 2  # reinforced in-place, not duplicated
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_same_window_chronological_singleton_chain_not_clobbered(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CML_WINDOW_CACHE_DISABLED", "1")
        t1 = datetime(2023, 1, 5, 10, 0, tzinfo=UTC)
        t2 = datetime(2024, 9, 12, 10, 0, tzinfo=UTC)
        # Same session -> placed in the SAME window!
        ep0 = _make_episode(
            "Alice works as a junior analyst.", session_id="s-same", timestamp=t1, turn_idx=0
        )
        ep1 = _make_episode(
            "Alice was promoted to staff engineer.", session_id="s-same", timestamp=t2, turn_idx=1
        )
        store = _InMemoryEpisodicStore([ep0, ep1])
        fact_store, engine = await _make_sqlite_fact_store()
        try:
            neocortical = NeocorticalStore(NoOpGraphStore(), fact_store)
            # LLM returns them out-of-order (turn 1 then turn 0) to verify chronological sorting
            llm = _FakeLLMClient(
                {
                    "facts": [
                        {
                            "subject": "Alice",
                            "predicate": "job_title",
                            "value": "Staff Engineer",
                            "category": "occupation",
                            "turn_indices": [1],
                        },
                        {
                            "subject": "Alice",
                            "predicate": "job_title",
                            "value": "Junior Analyst",
                            "category": "occupation",
                            "turn_indices": [0],
                        },
                    ],
                    "hyperedges": [],
                    "proustian_pointers": [],
                    "chapter_gist": {},
                    "persona_deltas": [],
                }
            )
            consolidator = WindowedMicroSleepConsolidator(
                episodic_store=store,
                neocortical_store=neocortical,
                embedding_client=_FakeEmbeddingClient(),
                llm_client=llm,
            )
            stats = await consolidator.consolidate_tenant("t1")
            assert stats["facts_stored"] == 2

            titles = await fact_store.search_facts(
                "t1", "job_title", limit=10, include_superseded=True
            )
            assert len(titles) == 2
            assert titles[0].is_current is True
            assert titles[0].value == "Staff Engineer"
            assert titles[0].version == 2
            assert titles[0].supersedes_id == titles[1].id
            assert titles[1].value == "Junior Analyst"
            assert titles[1].is_current is False
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_out_of_order_historical_backfill_and_namespace_search(self) -> None:
        fact_store, engine = await _make_sqlite_fact_store()
        try:
            # Insert newer current fact first (naive UTC vs aware UTC mixed)
            newer = await fact_store.upsert_fact(
                "t1",
                "alice:identity:current_city",
                "Seattle",
                valid_from=datetime(2024, 6, 15, tzinfo=UTC),
                context_tags=["ns:personal"],
            )
            # Out-of-order historical backfill (older timestamp)
            older = await fact_store.upsert_fact(
                "t1",
                "alice:identity:current_city",
                "Chicago",
                valid_from=datetime(2021, 3, 1),  # naive datetime!
                context_tags=["ns:personal"],
            )
            assert older.is_current is False
            assert older.valid_to == datetime(2024, 6, 15, 0, 0)

            curr = await fact_store.get_fact("t1", "alice:identity:current_city")
            assert curr is not None
            assert curr.id == newer.id
            assert curr.value == "Seattle"
            assert curr.is_current is True

            # Namespace parity in search_facts
            await fact_store.upsert_fact(
                "t1", "alice:attribute:desk", "standing desk", context_tags=["ns:work"]
            )
            await fact_store.upsert_fact(
                "t1", "alice:attribute:legacy_desk", "wooden desk", context_tags=[]
            )
            await fact_store.upsert_fact(
                "t1", "alice:attribute:home_desk", "glass desk", context_tags=["ns:home"]
            )

            work_res = await fact_store.search_facts("t1", "desk", namespace="work")
            keys_work = {f.key for f in work_res}
            assert "alice:attribute:desk" in keys_work
            assert "alice:attribute:legacy_desk" in keys_work  # unscoped legacy kept
            assert "alice:attribute:home_desk" not in keys_work  # cross-namespace excluded

            # include_superseded=True surfaces historical rows with is_current=True first
            all_cities = await fact_store.search_facts(
                "t1", "current_city", namespace="personal", include_superseded=True
            )
            assert len(all_cities) == 2
            assert all_cities[0].is_current is True
            assert all_cities[0].value == "Seattle"
            assert all_cities[1].is_current is False
            assert all_cities[1].value == "Chicago"

            # Verify NeocorticalStore.text_search threads namespace & include_superseded
            neocortical = NeocorticalStore(NoOpGraphStore(), fact_store)
            via_facade = await neocortical.text_search(
                "t1", "current_city", namespace="personal", include_superseded=True
            )
            assert len(via_facade) == 2
            assert via_facade[0]["is_current"] is True
        finally:
            await engine.dispose()


class TestProceduralSkillCompilation:
    def test_format_playbook_line_retains_multistep_transitions(self) -> None:
        steps = [f"step_{i}" for i in range(1, 9)]
        pitfalls = [f"pitfall_{i}" for i in range(1, 5)]
        skill = ProceduralSkill(
            skill_key="skill:test",
            tenant_id="t1",
            trigger_pattern="Create ServiceNow incident",
            steps=steps,
            pitfalls=pitfalls,
        )
        line = skill.format_playbook_line()
        for s in steps:
            assert s in line
        for p in pitfalls:
            assert p in line

        short_line = skill.format_playbook_line(max_steps=2, max_pitfalls=1)
        assert "step_2" in short_line
        assert "step_3" not in short_line
        assert "pitfall_1" in short_line
        assert "pitfall_2" not in short_line

    @pytest.mark.asyncio
    async def test_compile_from_records_and_consolidator_wiring(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CML_WINDOW_CACHE_DISABLED", "1")
        proc_rec_1 = _make_episode(
            "Open incident form",
            session_id="traj-sess",
            mem_type=MemoryType.PROCEDURE,
            metadata={
                "trajectory_id": "sn-001",
                "goal": "Resolve ServiceNow incident",
                "state_index": 0,
                "action_sequence": ["Open portal", "Click Incidents", "Select New"],
            },
        )
        proc_rec_2 = _make_episode(
            "Assign group and submit",
            session_id="traj-sess",
            mem_type=MemoryType.PROCEDURE,
            metadata={
                "trajectory_id": "sn-001",
                "state_index": 1,
                "steps": ["Fill short description", "Set assignment group", "Click Submit"],
                "outcome": "success",
            },
        )
        gotcha_rec = _make_episode(
            "Submit button disabled when Category field is readonly",
            session_id="traj-sess",
            mem_type=MemoryType.GOTCHA,
            metadata={
                "trajectory_id": "sn-001",
                "state_index": 2,
                "memory_kind": "gotcha",
            },
        )
        fail_rec = _make_episode(
            "Deploy staging build",
            session_id="fail-sess",
            mem_type=MemoryType.EPISODIC_EVENT,
            metadata={
                "memory_kind": "workflow",
                "goal": "Deploy staging build",
                "action": "Run deploy script",
                "error": "Timeout waiting for healthcheck",
                "outcome": "failure",
            },
        )
        normal_ep = _make_episode("Alice said hello.", session_id="chat-1", turn_idx=0)

        engine = ProceduralMemoryEngine()
        count = await engine.compile_from_records(
            "t1", [proc_rec_1, proc_rec_2, gotcha_rec, fail_rec, normal_ep]
        )
        assert count == 2

        skills = await engine.retrieve_skills("t1", "Resolve ServiceNow incident")
        assert len(skills) >= 1
        sn_skill = skills[0]
        assert len(sn_skill.steps) == 6
        assert any("readonly" in p.lower() for p in sn_skill.pitfalls)
        assert sn_skill.success_count == 1
        assert sn_skill.failure_count == 0

        fail_skills = await engine.retrieve_skills("t1", "Deploy staging build")
        assert len(fail_skills) == 1
        assert fail_skills[0].failure_count == 1
        assert fail_skills[0].success_count == 0
        assert any("Timeout" in p for p in fail_skills[0].pitfalls)

        # Verify WindowedMicroSleepConsolidator invokes procedural_engine
        store = _InMemoryEpisodicStore([normal_ep, proc_rec_1, proc_rec_2, gotcha_rec])
        fact_store, db_eng = await _make_sqlite_fact_store()
        try:
            proc_engine2 = ProceduralMemoryEngine()
            consolidator = WindowedMicroSleepConsolidator(
                episodic_store=store,
                neocortical_store=NeocorticalStore(NoOpGraphStore(), fact_store),
                embedding_client=_FakeEmbeddingClient(),
                llm_client=None,
                procedural_engine=proc_engine2,
            )
            stats = await consolidator.consolidate_tenant("t1")
            assert stats["procedural_skills"] == 1
        finally:
            await db_eng.dispose()


class TestDMNQueryCongruencyAndBeliefRevision:
    def test_dmn_format_compact_query_congruent_ranking_and_empty_parity(self) -> None:
        prof = ConceptualSelfProfile(
            subject="Alice",
            traits=["curious", "organized", "patient"],
            values=["prefers durable repairs", "values sustainability", "honesty"],
            boundaries_fears=[
                "dislikes crowds",
                "afraid of heights",
                "avoids spicy food",
                "dislikes loud music",
                "anxious in traffic",
            ],
            goals=["run a marathon", "save for a durable espresso machine", "learn Spanish"],
            habits=["morning jogging", "journaling"],
            career_identity=["software engineer"],
        )

        # Empty query preserves exact legacy order and caps
        legacy = prof.format_compact()
        assert "Values:" in legacy
        assert (
            legacy.index("Values:")
            < legacy.index("Boundaries/Sensitivities:")
            < legacy.index("Goals:")
        )
        assert "anxious in traffic" in legacy  # up to 5 boundaries_fears

        # Query congruent with goals & values promotes them ahead of Boundaries/Sensitivities
        # and caps zero-overlap boundaries_fears at 2
        focused = prof.format_compact(query="What durable espresso machine should I buy?")
        assert focused.index("Goals:") < focused.index("Boundaries/Sensitivities:")
        assert focused.index("Values:") < focused.index("Boundaries/Sensitivities:")
        # Congruent items ranked first inside Goals and Values
        goals_part = focused.split("Goals: ")[1].split(" | ")[0]
        assert goals_part.startswith("save for a durable espresso machine")
        values_part = focused.split("Values: ")[1].split(" | ")[0]
        assert values_part.startswith("prefers durable repairs")
        # Zero-overlap boundaries_fears capped at 2
        bf_part = focused.split("Boundaries/Sensitivities: ")[1].split(" | ")[0]
        assert len(bf_part.split("; ")) == 2

    @pytest.mark.asyncio
    async def test_persistent_dmn_store_passes_query(self) -> None:
        dmn = PersistentDMNStore()
        await dmn.apply_deltas(
            "t1",
            [
                {
                    "speaker": "Alice",
                    "goals": ["finish marathon", "learn piano"],
                    "boundaries_fears": ["fear 1", "fear 2", "fear 3", "fear 4"],
                }
            ],
        )
        lines = await dmn.get_formatted_profiles("t1", query="Alice marathon training")
        assert len(lines) == 1
        assert lines[0].index("Goals:") < lines[0].index("Boundaries/Sensitivities:")
        bf_part = lines[0].split("Boundaries/Sensitivities: ")[1]
        assert len(bf_part.split("; ")) == 2

    def test_belief_revision_preserves_episodic_active_status(self) -> None:
        engine = BeliefRevisionEngine()
        ep = _make_episode("Alice lived in Boston.", mem_type=MemoryType.EPISODIC_EVENT)
        conflict = ConflictResult(
            conflict_type=ConflictType.TEMPORAL_CHANGE,
            confidence=0.9,
            old_statement=ep.text,
            new_statement="Alice moved to Seattle.",
            is_superseding=True,
            reasoning="Relocation",
        )
        plan = engine.plan_revision(conflict, ep, MemoryType.EPISODIC_EVENT, "t1", "ev1")
        assert plan.strategy == RevisionStrategy.TIME_SLICE
        patch = plan.operations[0].patch
        assert patch is not None
        assert patch["status"] == MemoryStatus.ACTIVE.value
        assert patch["metadata"]["is_current"] is False
        assert "superseded_at" in patch["metadata"]
        assert "valid_to" in patch
