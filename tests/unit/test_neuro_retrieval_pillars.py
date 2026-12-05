"""Unit tests for Track A Neuro-Retrieval Pillars.

Covers:
1. Temporal resolution & untruncated event_date_display (temporal_resolver, temporal_engine, reranker, memory_retriever)
2. ?-ending cognitive reflection routing vs retrospective Wh-factual routing & multi-hop expansion (laya_system1, reality_monitor)
3. Multiple Trace Theory (MTT) verbatim shield & epistemic framing (reranker, packet_builder)
4. Speaker/subject provenance preservation & vlPFC post-retrieval congruency gate + single-surface dedup (packet_builder)
5. Query-congruent constraint relevance scoring & graph multi-hop fact preservation (retriever, graph_expansion)
6. Recurrent CA3-PFC Session-IOR multi-hop loop & CA1RealityMonitor verification_status (memory_retriever, reality_monitor)
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from src.core.enums import MemorySource, MemoryType
from src.core.laya_system1 import LayaSystem1Engine, QueryRoutingDecision
from src.core.schemas import MemoryRecord, Provenance, RetrievedMemory
from src.extraction.temporal_resolver import extract_event_info, resolve_temporal_references
from src.memory.neocortical.schemas import FactCategory, SemanticFact
from src.retrieval.hyde import _MULTI_ANGLE_COGNITIVE_PROMPT
from src.retrieval.memory_retriever import MemoryRetriever
from src.retrieval.packet_builder import MemoryPacketBuilder
from src.retrieval.planner import RetrievalSource, RetrievalStep
from src.retrieval.reality_monitor import CA1RealityMonitor
from src.retrieval.reranker import MemoryReranker
from src.retrieval.retriever import HybridRetriever
from src.retrieval.temporal_engine import HippocampalTimeCellEngine
from src.utils.embeddings import EmbeddingResult


def _make_memory(
    text: str,
    *,
    mem_type: MemoryType = MemoryType.EPISODIC_EVENT,
    retrieval_source: str = "vector",
    key: str | None = None,
    metadata: dict | None = None,
    relevance: float = 0.85,
    confidence: float = 0.9,
    source: MemorySource = MemorySource.USER_EXPLICIT,
    timestamp: datetime | None = None,
    source_session_id: str | None = None,
) -> RetrievedMemory:
    rec = MemoryRecord(
        id=uuid4(),
        tenant_id="t-pillars",
        context_tags=[],
        source_session_id=source_session_id,
        type=mem_type,
        text=text,
        key=key,
        metadata=dict(metadata or {}),
        provenance=Provenance(source=source),
        timestamp=timestamp or datetime(2023, 7, 17, 10, 0, tzinfo=UTC),
        confidence=confidence,
    )
    return RetrievedMemory(
        record=rec,
        relevance_score=relevance,
        retrieval_source=retrieval_source,
    )


class TestTemporalResolutionAndUntruncation:
    def test_weekend_and_anchored_relative_dates_preserve_specificity(self) -> None:
        anchor = datetime(2023, 7, 17, 14, 0, tzinfo=UTC)  # Monday

        two_wknds = extract_event_info("Melanie: We went camping two weekends ago.", anchor)
        assert two_wknds is not None
        assert two_wknds["granularity"] == "week"
        assert "weekend" in two_wknds["display"].lower()
        assert "2023-07-01" in two_wknds["display"]
        assert "2023-07-17" in two_wknds["display"]

        last_wknd = extract_event_info("I painted a bowl last weekend.", anchor)
        assert last_wknd is not None
        assert "weekend" in last_wknd["display"].lower()
        assert "2023-07-08..09" in last_wknd["display"]

        wknd_before = extract_event_info("We visited the museum the weekend before.", anchor)
        assert wknd_before is not None
        assert "weekend" in wknd_before["display"].lower()
        assert "2023-07-08..09" in wknd_before["display"]

        days_before = resolve_temporal_references(
            "She arrived 3 days before July 17, 2023 for the workshop.", anchor
        )
        assert days_before
        assert days_before[0]["resolved_date"].strftime("%Y-%m-%d") == "2023-07-14"
        assert "3 days before 2023-07-17" in days_before[0]["display"]

        wk_after = resolve_temporal_references(
            "The follow-up happened a week after 2023-07-10.", anchor
        )
        assert wk_after
        assert wk_after[0]["resolved_date"].strftime("%Y-%m-%d") == "2023-07-17"
        assert "week after 2023-07-10" in wk_after[0]["display"]

    def test_temporal_engine_widens_snippets_and_preserves_full_display(self) -> None:
        long_disp = "two weekends before 2023-07-17 (approx 2023-07-01)"
        long_text = (
            "Melanie: We packed our tents, drove out to the pine forest near the lake, "
            "and spent all evening roasting marshmallows while telling family stories "
            "around the campfire under a very clear summer night sky with the kids."
        )
        ep1 = _make_memory(
            long_text,
            metadata={
                "speaker": "Melanie",
                "event_date": "2023-07-01",
                "event_date_display": long_disp,
            },
            timestamp=datetime(2023, 7, 17, tzinfo=UTC),
        )
        ep2 = _make_memory(
            "Melanie: We framed the campsite photo.",
            metadata={"speaker": "Melanie", "event_date": "2023-07-18"},
            timestamp=datetime(2023, 7, 18, tzinfo=UTC),
        )
        block = HippocampalTimeCellEngine.build_timeline_block([ep1, ep2])
        assert long_disp in block
        assert "campfire" in block
        assert len(long_text) > 150

    @pytest.mark.asyncio
    async def test_reranker_and_memory_retriever_do_not_truncate_display_at_16(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        long_disp = "two weekends before 2023-07-17 (approx 2023-07-01)"
        m1 = _make_memory(
            "Melanie: We went camping by the lake.",
            metadata={"speaker": "Melanie", "event_date_display": long_disp},
            relevance=0.88,
        )
        m2 = _make_memory(
            "Caroline: I read a history book.",
            metadata={"speaker": "Caroline", "event_date": "2023-07-05"},
            relevance=0.52,
        )

        captured_ce_docs: list[str] = []

        class _FakeCE:
            device = "cpu"

            def _ensure_loaded(self) -> None:
                return None

            def score_pairs(
                self, query: str, pairs: list[str], temperature: float = 1.0
            ) -> list[float]:
                captured_ce_docs.extend(pairs)
                return [0.9, 0.2][: len(pairs)]

        import src.retrieval.cross_encoder as ce_mod

        monkeypatch.setattr(ce_mod, "get_cross_encoder", lambda: _FakeCE())
        reranker = MemoryReranker()
        await reranker.rerank([m1, m2], "When did Melanie go camping?", skip_cross_encoder=False)
        assert captured_ce_docs
        assert long_disp in captured_ce_docs[0]

        # Also check Stage-2 candidate formatting inside MemoryRetriever
        captured_jd_cands: list[str] = []
        mock_emb = MagicMock()
        mock_emb.embed = AsyncMock(
            return_value=EmbeddingResult(
                embedding=[0.1] * 8, model="mock", dimensions=8, tokens_used=4
            )
        )
        hipp = MagicMock()
        hipp.embeddings = mock_emb
        hipp.store = None
        neo = MagicMock()
        mr = MemoryRetriever(hipp, neo, llm_client=MagicMock())
        mr.retriever = MagicMock()
        mr.retriever.hippocampal = hipp
        mr.retriever.neocortical = neo
        mr.retriever.retrieve = AsyncMock(return_value=[m1, m2])
        mr._sparse_bm25_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
        mr._hypergraph_ppr_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
        mr._hyde_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
        mr._resolve_proustian_and_conway_parents = AsyncMock(side_effect=lambda r, **_kw: r)  # type: ignore[method-assign]
        mr._expand_post_merge_contiguity = AsyncMock(side_effect=lambda _t, r, **_kw: r)  # type: ignore[method-assign]
        mr.associative_adapter = None  # type: ignore[assignment]
        mr.reranker = MagicMock()
        mr.reranker.rerank = AsyncMock(return_value=[m1, m2])

        async def _eval_jd(query: str, cands: list[str], **_kw):
            captured_jd_cands.extend(cands)
            return {"selected_indices": [0], "grounding": "supported", "swap_note": ""}

        mr._hyde_generator = MagicMock()
        mr._hyde_generator.expand_multi_angle_queries = AsyncMock(return_value=[])
        mr._hyde_generator.evaluate_candidates_and_grounding = AsyncMock(side_effect=_eval_jd)

        await mr.retrieve("t-pillars", "When did Melanie go camping?", skip_llm_probing=False)
        assert captured_jd_cands
        assert long_disp in captured_jd_cands[0]


class TestQuestionCognitiveRoutingAndMultihop:
    def test_question_ending_cognitive_cues_route_as_cognitive_while_wh_questions_stay_factual(
        self,
    ) -> None:
        cog_queries = [
            "A: Do you think I'm overreacting about cancelling the trip?",
            "A: Isn't it exhausting trying to keep up with everyone?",
            "Do you think I'm overreacting about my coworker's comment?",
            "Should I sign up for that digital marketing course?",
            "Why do I feel like I used to enjoy hiking so much more?",
        ]
        for q in cog_queries:
            dec = LayaSystem1Engine.classify_query_routing(q)
            assert dec.is_cognitive_cue is True, f"Expected cognitive cue for: {q}"
            assert dec.intent.startswith("cognitive")

        wh_factual = [
            ("When did Melanie go camping?", "temporal"),
            ("What books did Caroline read?", "multi_hop"),
            ("Where has Melanie camped?", "multi_hop"),
            ("Where has Melanie gone with her kids?", "multi_hop"),
            ("What activities does Melanie partake in?", "multi_hop"),
            ("How many times did Jon visit Seattle?", "multi_hop"),
            ("Who gave Caroline the necklace?", "single_hop"),
        ]
        for q, expected_intent in wh_factual:
            dec = LayaSystem1Engine.classify_query_routing(q)
            assert dec.is_cognitive_cue is False, f"Expected factual routing for: {q}"
            assert dec.intent == expected_intent, f"Unexpected intent for {q}: {dec.intent}"


class TestMultipleTraceTheoryAndPacketBuilder:
    @pytest.mark.asyncio
    async def test_mtt_shield_preserves_verbatim_episode_even_when_detail_not_in_query(
        self,
    ) -> None:
        gist = _make_memory(
            "Melanie went camping",
            mem_type=MemoryType.SEMANTIC_FACT,
            retrieval_source="facts",
            key="melanie:event:camping",
            relevance=0.72,
        )
        ep = _make_memory(
            "Melanie: We went camping two weekends ago and told ghost stories around the fire.",
            metadata={
                "consolidated": True,
                "consolidated_into_fact_key": "melanie:event:camping",
            },
            relevance=0.86,
        )
        reranker = MemoryReranker()
        ranked, breakdown = await reranker.rerank_with_breakdown(
            [ep, gist], "When did Melanie go camping?"
        )
        by_text = {b["text"]: b for b in breakdown}
        ep_notes = by_text[ep.record.text]["notes"]
        assert "multiple_trace_detail_preserved" in ep_notes
        assert "demoted_superseded_by_gist" not in ep_notes
        assert ranked[0].record.text == ep.record.text

    def test_clean_fact_preserves_entity_subject_provenance(self) -> None:
        raw_named = (
            "melanie:attribute:hand_painted_bowl_809c: hand-painted bowl is a reminder of family"
        )
        cleaned = MemoryPacketBuilder._clean_fact_or_constraint_text(raw_named)
        assert cleaned == "Melanie: hand-painted bowl is a reminder of family"

        raw_already_named = "melanie:attribute:bowl_809c: Melanie received a hand-painted bowl"
        assert (
            MemoryPacketBuilder._clean_fact_or_constraint_text(raw_already_named)
            == "Melanie received a hand-painted bowl"
        )

        raw_generic = "user:preference:cuisine_809c8c: prefers spicy food"
        assert (
            MemoryPacketBuilder._clean_fact_or_constraint_text(raw_generic) == "prefers spicy food"
        )

    def test_vlpfc_congruency_gate_and_single_surface_deduplication(self) -> None:
        builder = MemoryPacketBuilder()
        off_topic_constraint = _make_memory(
            "Every time the online video game updates, my laptop crashes immediately.",
            mem_type=MemoryType.CONSTRAINT,
            retrieval_source="constraints",
            key="user:causal:game_crash",
            metadata={"constraints": [{"constraint_type": "causal", "provenance": ["t1"]}]},
            relevance=0.75,
        )
        on_topic_constraint = _make_memory(
            "I want to finish a structured digital marketing course before autumn.",
            mem_type=MemoryType.CONSTRAINT,
            retrieval_source="constraints",
            key="user:goal:digital_course",
            metadata={"constraints": [{"constraint_type": "goal", "provenance": ["t2"]}]},
            relevance=0.86,
        )
        promoted_ep = _make_memory(
            "I set a goal to build practical digital marketing skills through a course.",
            metadata={"_llm_selected": True, "speaker": "A"},
            relevance=0.95,
        )
        query = "A: Should I sign up for that digital marketing course this week?"
        packet = builder.build([off_topic_constraint, on_topic_constraint, promoted_ep], query)
        packet.retrieval_meta = {
            "dmn_self_profiles": [
                "Active goal: finish a structured digital marketing course before autumn.",
                "Unrelated gaming computer crash frustration.",
            ],
            "preplay_alerts": [
                "Preplay goal reminder: finish a structured digital marketing course before autumn.",
                "Preplay warning: video game crash on laptop.",
            ],
        }
        md = builder.to_llm_context(packet, max_tokens=2000)
        assert "digital marketing course" in md
        assert "video game updates" not in md
        assert "gaming computer crash" not in md
        assert "video game crash" not in md
        # Single-surface deduplication ensures the same digital course goal is not repeated 3 times
        assert md.count("structured digital marketing course") == 1

    def test_mtt_places_recent_events_before_known_facts_on_factual_queries(self) -> None:
        builder = MemoryPacketBuilder()
        fact = _make_memory(
            "Melanie went camping recently",
            mem_type=MemoryType.SEMANTIC_FACT,
            retrieval_source="facts",
            relevance=0.80,
        )
        ep = _make_memory(
            "Melanie: We went camping two weekends ago.",
            relevance=0.85,
            timestamp=datetime(2023, 7, 17, tzinfo=UTC),
        )
        packet = builder.build([fact, ep], "When did Melanie go camping?")
        md = builder.to_llm_context(packet, max_tokens=2000)
        assert md.index("## Recent Events") < md.index("## Known Facts")
        assert "Consolidated gists" in md

    def test_proustian_cue_pointers_do_not_render_as_constraints_or_cap_episodes(self) -> None:
        builder = MemoryPacketBuilder()
        cue_ptr = _make_memory(
            "[Proustian Cue] Avoid camping near bears",
            mem_type=MemoryType.CONSTRAINT,
            retrieval_source="vector",
            metadata={"proustian_cue_pointer": True},
            relevance=0.85,
        )
        episodes = [
            _make_memory(f"Melanie: Trip event {i}", relevance=0.80 - 0.005 * i) for i in range(20)
        ]
        packet = builder.build([cue_ptr, *episodes], "Where has Melanie camped?")
        md = builder.to_llm_context(packet, max_tokens=4000)
        assert "Active User Constraints" not in md
        assert "[Proustian Cue]" not in md
        # All 20 episodes fit because max_episodes_default (22) is used rather than 18
        assert "Trip event 19" in md


class TestConstraintOverlapAndGraphFacts:
    @pytest.mark.asyncio
    async def test_retrieve_constraints_uses_lexical_overlap_not_hardcoded_075(self) -> None:
        hipp = MagicMock()
        hipp.search = AsyncMock(return_value=[])
        neo = MagicMock()
        neo.facts = MagicMock()
        neo.facts.get_facts_by_categories = AsyncMock(
            return_value=[
                SemanticFact(
                    id=str(uuid4()),
                    tenant_id="t1",
                    category=FactCategory.GOAL,
                    key="alice:goal:course",
                    subject="Alice",
                    predicate="goal",
                    value="Complete the digital marketing course",
                    value_type="str",
                    confidence=0.9,
                    updated_at=datetime.now(UTC),
                ),
                SemanticFact(
                    id=str(uuid4()),
                    tenant_id="t1",
                    category=FactCategory.CAUSAL,
                    key="alice:causal:game",
                    subject="Alice",
                    predicate="causal",
                    value="Laptop crashes during online game updates",
                    value_type="str",
                    confidence=0.9,
                    updated_at=datetime.now(UTC),
                ),
            ]
        )
        retriever = HybridRetriever(hipp, neo)
        step = RetrievalStep(
            source=RetrievalSource.CONSTRAINTS,
            query="Should Alice sign up for the digital marketing course?",
            top_k=5,
            constraint_categories=["goal", "causal"],
        )
        rows = await retriever._retrieve_constraints("t1", step)
        by_val = {r["value"]: r["relevance"] for r in rows}
        assert by_val["Complete the digital marketing course"] >= 0.62
        assert by_val["Laptop crashes during online game updates"] < 0.62

    @pytest.mark.asyncio
    async def test_retrieve_graph_preserves_multihop_facts(self) -> None:
        hipp = MagicMock()
        hipp.store.get_by_ids_batch = AsyncMock(return_value=[])
        neo = MagicMock()
        neo.multi_hop_query = AsyncMock(
            return_value=[
                {
                    "entity": "Caroline",
                    "relevance_score": 0.92,
                    "relations": [],
                    "facts": [
                        {
                            "key": "caroline:origin:country",
                            "subject": "Caroline",
                            "predicate": "origin",
                            "value": "Moved from Sweden 4 years ago",
                            "confidence": 0.95,
                        }
                    ],
                }
            ]
        )
        retriever = HybridRetriever(hipp, neo)
        step = RetrievalStep(source=RetrievalSource.GRAPH, seeds=["Caroline"], top_k=5)
        items = await retriever._retrieve_graph("t1", step)
        assert len(items) == 1
        assert items[0]["type"] == "semantic_fact"
        assert "Sweden" in items[0]["text"]


class TestSessionIORAndRealityMonitorVerificationStatus:
    @pytest.mark.asyncio
    async def test_session_ior_multihop_discovers_unvisited_sessions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pass1_hit = _make_memory(
            "Melanie: We camped at the beach in June.",
            metadata={"speaker": "Melanie", "source_session_id": "sess_1"},
            source_session_id="sess_1",
            relevance=0.88,
        )
        sess2_hit_a = _make_memory(
            "Melanie: We camped in the mountains in July.",
            metadata={"speaker": "Melanie", "source_session_id": "sess_2", "_similarity": 0.72},
            source_session_id="sess_2",
            relevance=0.72,
        ).record
        sess2_hit_b = _make_memory(
            "Melanie: Second camped hit in sess_2 should be capped by <=1 per session.",
            metadata={"speaker": "Melanie", "source_session_id": "sess_2", "_similarity": 0.70},
            source_session_id="sess_2",
            relevance=0.70,
        ).record
        sess3_low_irrelevant = _make_memory(
            "Melanie: Enjoyed quiet tea at home.",
            metadata={"speaker": "Melanie", "source_session_id": "sess_3", "_similarity": 0.30},
            source_session_id="sess_3",
            relevance=0.30,
        ).record
        sess4_proustian = _make_memory(
            "[Proustian Cue] Melanie camped",
            mem_type=MemoryType.CONSTRAINT,
            metadata={
                "speaker": "Melanie",
                "source_session_id": "sess_4",
                "proustian_cue_pointer": True,
                "_similarity": 0.85,
            },
            source_session_id="sess_4",
            relevance=0.85,
        ).record
        sess1_dup = _make_memory(
            "Melanie: Another turn in already-visited sess_1.",
            metadata={"speaker": "Melanie", "source_session_id": "sess_1", "_similarity": 0.82},
            source_session_id="sess_1",
            relevance=0.82,
        ).record

        mock_emb = MagicMock()
        mock_emb.embed = AsyncMock(
            return_value=EmbeddingResult(
                embedding=[0.1] * 8, model="mock", dimensions=8, tokens_used=4
            )
        )
        hipp = MagicMock()
        hipp.embeddings = mock_emb
        hipp.store = None
        hipp.search = AsyncMock(
            return_value=[
                sess1_dup,
                sess2_hit_a,
                sess2_hit_b,
                sess3_low_irrelevant,
                sess4_proustian,
            ]
        )
        neo = MagicMock()
        neo.facts = MagicMock()
        neo.facts.search_facts = AsyncMock(
            return_value=[
                SemanticFact(
                    id=str(uuid4()),
                    tenant_id="t-pillars",
                    category=FactCategory.LOCATION,
                    key="melanie:event:forest_camp",
                    subject="Melanie",
                    predicate="camped_at",
                    value="Camped in the pine forest in August",
                    value_type="str",
                    confidence=0.9,
                    updated_at=datetime.now(UTC),
                )
            ]
        )

        mr = MemoryRetriever(hipp, neo, llm_client=None)
        mr.retriever = MagicMock()
        mr.retriever.hippocampal = hipp
        mr.retriever.neocortical = neo
        mr.retriever.retrieve = AsyncMock(return_value=[pass1_hit])
        mr._sparse_bm25_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
        mr._hypergraph_ppr_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
        mr._hyde_augment = AsyncMock(return_value=[])  # type: ignore[method-assign]
        mr._resolve_proustian_and_conway_parents = AsyncMock(side_effect=lambda r, **_kw: r)  # type: ignore[method-assign]
        mr._expand_post_merge_contiguity = AsyncMock(side_effect=lambda _t, r, **_kw: r)  # type: ignore[method-assign]
        mr.associative_adapter = None  # type: ignore[assignment]
        mr.reranker = MagicMock()
        mr.reranker.rerank = AsyncMock(side_effect=lambda res, *_a, **_kw: list(res))

        monkeypatch.setattr(
            LayaSystem1Engine,
            "classify_query_routing",
            classmethod(
                lambda _cls, _q, **_kw: QueryRoutingDecision(
                    intent="multi_hop",
                    needs_wide_context=True,
                    is_cognitive_cue=False,
                    recommended_max_episodes=22,
                    confidence=0.95,
                    source="test",
                )
            ),
        )

        packet = await mr.retrieve("t-pillars", "Where has Melanie camped?", skip_llm_probing=False)
        all_texts = [m.record.text for m in packet.all_memories]
        assert "Melanie: We camped in the mountains in July." in all_texts
        assert (
            "Melanie: Second camped hit in sess_2 should be capped by <=1 per session."
            not in all_texts
        )
        assert "Melanie: Enjoyed quiet tea at home." not in all_texts
        assert "[Proustian Cue] Melanie camped" not in all_texts
        assert "Melanie: Another turn in already-visited sess_1." not in all_texts
        assert any("pine forest" in t for t in all_texts)
        fact_mems = [m for m in packet.all_memories if "pine forest" in m.record.text]
        assert fact_mems[0].relevance_score == pytest.approx(0.64)
        assert packet.retrieval_meta is not None
        assert "reality_monitoring" in packet.retrieval_meta
        assert packet.retrieval_meta["reality_monitoring"]["verification_status"] == "supported"

    def test_reality_monitor_verification_statuses_and_mismatch_evidence(self) -> None:
        # 1. Supported
        m_sup = _make_memory(
            "Melanie: We went camping at the beach in June.",
            metadata={"speaker": "Melanie"},
        )
        v_sup = CA1RealityMonitor.inspect("Where did Melanie go camping in June?", [m_sup])
        assert v_sup.verification_status == "supported"
        assert v_sup.mismatch_evidence == []

        # 2. Unverified / Incomplete (false-premise location)
        v_unv = CA1RealityMonitor.inspect("When did Melanie go camping in Yosemite?", [m_sup])
        assert v_unv.has_mismatch is True
        assert v_unv.verification_status == "unverified_incomplete"

        # 3. Diagnostic contradiction via speaker swap
        m_mel1 = _make_memory(
            'Melanie said, "I ran a charity race last weekend!"',
            metadata={"speaker": "Melanie"},
        )
        m_mel2 = _make_memory(
            'Melanie said, "That charity race taught me so much."',
            metadata={"speaker": "Melanie"},
        )
        v_swap = CA1RealityMonitor.inspect(
            "What did Caroline realize after her charity race?", [m_mel1, m_mel2]
        )
        assert v_swap.has_mismatch is True
        assert v_swap.verification_status == "diagnostic_contradiction"
        assert v_swap.mismatch_evidence

        # 4. Diagnostic contradiction via explicit negation
        m_neg = _make_memory(
            "Alice: I have never visited Japan in my life.",
            metadata={"speaker": "Alice"},
        )
        v_neg = CA1RealityMonitor.inspect("When did Alice visit Japan?", [m_neg])
        assert v_neg.has_mismatch is True
        assert v_neg.verification_status == "diagnostic_contradiction"
        assert any("Japan" in ev or "alice" in ev.lower() for ev in v_neg.mismatch_evidence)

        # 5. Rebalanced multi-angle cognitive prompt includes all 4 pillars
        assert "Causal mishap" in _MULTI_ANGLE_COGNITIVE_PROMPT
        assert "Active goal" in _MULTI_ANGLE_COGNITIVE_PROMPT
        assert "Core personal value" in _MULTI_ANGLE_COGNITIVE_PROMPT
        assert "habit transition" in _MULTI_ANGLE_COGNITIVE_PROMPT
