"""Unit tests for Wave 1A: Subconscious Resonance & Gating Engine."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from src.core.enums import MemorySource, MemoryStatus, MemoryType
from src.core.schemas import MemoryPacket, MemoryRecord, Provenance, RetrievedMemory
from src.memory.neocortical.schemas import FactCategory, SemanticFact
from src.subconscious import (
    SUBCONSCIOUS_SYSTEM_CONDITIONING,
    BoundaryDetector,
    FirstPersonCueFormatter,
    ProbeEnvelope,
    ResonanceCandidate,
    SingleFlightEmbedCoalescer,
    SubconsciousConfig,
    SubconsciousCueEvent,
    SubconsciousProbeEngine,
    SubconsciousSession,
    TenantResonanceIndex,
    TenantResonanceRegistry,
    strip_recalled_tags,
)


def _make_record(
    *,
    rec_id: str | None = None,
    text: str,
    memory_type: MemoryType = MemoryType.EPISODIC_EVENT,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    key: str | None = None,
    embedding: list[float] | None = None,
    metadata: dict | None = None,
    valid_to: datetime | None = None,
    namespace: str | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=rec_id or uuid4(),
        tenant_id="tenant-test",
        namespace=namespace,
        type=memory_type,
        status=status,
        text=text,
        key=key,
        embedding=embedding,
        metadata=metadata or {},
        valid_to=valid_to,
        confidence=0.85,
        provenance=Provenance(source=MemorySource.USER_EXPLICIT),
    )


def _unit_vec(dim: int, idx: int) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v.tolist()


def test_slow_boil_noise_rejection() -> None:
    """Repeated sub-floor or marginal hits decay and never cross firing_threshold."""
    cfg = SubconsciousConfig(
        firing_threshold=0.36,
        noise_floor=0.58,
        decay_lambda=0.965,
        convergence_bonus=0.14,
        initial_warmup_tokens=8,
    )
    session = SubconsciousSession(cfg, prompt_text="Tell me about databases.")

    # Sub-floor hits across many probes never accumulate any energy
    for i in range(1, 12):
        tok = i * 12
        env = ProbeEnvelope(
            probe_id=i,
            start_tok_idx=tok - 12,
            end_tok_idx=tok,
            clause_text=f"clause {i}",
            candidates=[
                ResonanceCandidate(
                    memory_id="noise-subfloor",
                    text="User once visited a bakery in Lyon.",
                    memory_type="episodic_event",
                    score=0.55,
                    pathways={"dense"},
                ),
                ResonanceCandidate(
                    memory_id="noise-marginal",
                    text="User read an article about distributed clocks.",
                    memory_type="episodic_event",
                    score=0.60,  # excess = 0.02, far too weak to boil over
                    pathways={"dense"},
                ),
            ],
            noise_baseline=0.58,
        )
        session.ingest_probe(env, current_tok_idx=tok)
        delivered = session.try_deliver_at_boundary(
            current_tok_idx=tok,
            full_generated_text=f"We can compare options carefully in step {i}. ",
        )
        assert delivered is None

    assert "noise-subfloor" not in session.energy_by_id
    assert session.energy_by_id.get("noise-marginal", 0.0) < cfg.firing_threshold
    assert session.injections_count == 0


def test_multi_pathway_and_multi_clause_convergence() -> None:
    """Sustained multi-pathway or multi-clause resonance crosses threshold via convergence_bonus."""
    cfg = SubconsciousConfig(
        firing_threshold=0.36,
        noise_floor=0.58,
        decay_lambda=0.965,
        convergence_bonus=0.14,
        initial_warmup_tokens=16,
    )
    session = SubconsciousSession(cfg, prompt_text="How should I store sensitive audit logs?")

    # Probe 1 at token 12: single pathway, score=0.72 -> excess=0.14 (< 0.36)
    session.ingest_probe(
        ProbeEnvelope(
            probe_id=1,
            start_tok_idx=0,
            end_tok_idx=12,
            clause_text="sensitive audit logs",
            candidates=[
                ResonanceCandidate(
                    memory_id="mem-pg",
                    text="I strictly use PostgreSQL for ACID compliance.",
                    memory_type="constraint",
                    score=0.72,
                    pathways={"dense"},
                )
            ],
            noise_baseline=0.58,
        ),
        current_tok_idx=12,
    )
    assert session.energy_by_id["mem-pg"] < cfg.firing_threshold
    # Also blocked by initial_warmup_tokens=16
    assert (
        session.try_deliver_at_boundary(
            current_tok_idx=12,
            full_generated_text="Let us evaluate storage engines. ",
        )
        is None
    )

    # Probe 2 at token 24: second non-overlapping clause + lexical pathway -> convergence bonus!
    session.ingest_probe(
        ProbeEnvelope(
            probe_id=2,
            start_tok_idx=12,
            end_tok_idx=24,
            clause_text="requires strict ACID guarantees",
            candidates=[
                ResonanceCandidate(
                    memory_id="mem-pg",
                    text="I strictly use PostgreSQL for ACID compliance.",
                    memory_type="constraint",
                    score=0.74,
                    pathways={"lexical"},
                )
            ],
            noise_baseline=0.58,
            elapsed_ms=2.5,
        ),
        current_tok_idx=24,
    )
    assert session.energy_by_id["mem-pg"] >= cfg.firing_threshold

    event = session.try_deliver_at_boundary(
        current_tok_idx=24,
        full_generated_text="Let us evaluate storage engines for durability. ",
    )
    assert isinstance(event, SubconsciousCueEvent)
    assert event.memory_id == "mem-pg"
    assert event.formatted_cue == "[Recalled: User strictly uses PostgreSQL for ACID compliance.]"
    assert event.converging_pathways == ["dense", "lexical"]
    assert event.delivered_token_idx == 24
    assert event.trigger_token_idx == 24
    assert event.probe_latency_ms == 2.5
    assert event.to_dict()["memory_id"] == "mem-pg"


def test_refractory_cooldown_and_max_injections() -> None:
    """Refractory token window and max_injections_per_turn throttle deliveries."""
    cfg = SubconsciousConfig(
        firing_threshold=0.30,
        noise_floor=0.50,
        convergence_bonus=0.14,
        refractory_tokens=80,
        initial_warmup_tokens=10,
        max_injections_per_turn=2,
    )
    session = SubconsciousSession(cfg)

    def _push(mid: str, text: str, tok: int) -> None:
        session.ingest_probe(
            ProbeEnvelope(
                probe_id=tok,
                start_tok_idx=tok - 12,
                end_tok_idx=tok,
                clause_text=text,
                candidates=[
                    ResonanceCandidate(
                        memory_id=mid,
                        text=text,
                        memory_type="preference",
                        score=0.88,
                        pathways={"dense", "lexical"},
                    )
                ],
                noise_baseline=0.50,
            ),
            current_tok_idx=tok,
        )

    _push("m1", "User drinks oat cortados in the morning.", 20)
    ev1 = session.try_deliver_at_boundary(
        current_tok_idx=20, full_generated_text="First sentence. "
    )
    assert ev1 is not None and ev1.memory_id == "m1"

    # Within refractory window (50 - 20 = 30 < 80) -> suppressed
    _push("m2", "User runs a marathon every October.", 50)
    assert (
        session.try_deliver_at_boundary(current_tok_idx=50, full_generated_text="Second sentence. ")
        is None
    )

    # Refresh m2 past refractory window (100 - 20 = 80 >= 80) -> fires
    _push("m2", "User runs a marathon every October.", 100)
    ev2 = session.try_deliver_at_boundary(
        current_tok_idx=100, full_generated_text="Third sentence. "
    )
    assert ev2 is not None and ev2.memory_id == "m2"

    # Third injection blocked by max_injections_per_turn=2 even after refractory
    _push("m3", "User commutes by bicycle.", 200)
    assert (
        session.try_deliver_at_boundary(
            current_tok_idx=200, full_generated_text="Fourth sentence. "
        )
        is None
    )
    assert session.injections_count == 2


def test_soft_lateral_inhibition() -> None:
    """Winning cue dampens similar siblings while preserving orthogonal candidates."""
    cfg = SubconsciousConfig(
        firing_threshold=0.30,
        noise_floor=0.50,
        convergence_bonus=0.14,
        initial_warmup_tokens=10,
    )
    session = SubconsciousSession(cfg)

    emb_winner = [1.0, 0.0, 0.0, 0.0]
    emb_sibling = [0.95, 0.312, 0.0, 0.0]  # cosine ~ 0.95
    emb_unrelated = [0.0, 0.0, 1.0, 0.0]  # cosine = 0.0

    session.ingest_probe(
        ProbeEnvelope(
            probe_id=1,
            start_tok_idx=0,
            end_tok_idx=16,
            clause_text="database choice",
            candidates=[
                ResonanceCandidate(
                    memory_id="winner",
                    text="User strictly prefers PostgreSQL over MySQL.",
                    memory_type="preference",
                    score=0.86,
                    pathways={"dense", "lexical"},
                    embedding=emb_winner,
                ),
                ResonanceCandidate(
                    memory_id="sibling",
                    text="User uses PostgreSQL 16 in production.",
                    memory_type="semantic_fact",
                    score=0.76,
                    pathways={"dense", "lexical"},
                    embedding=emb_sibling,
                ),
                ResonanceCandidate(
                    memory_id="unrelated",
                    text="User is allergic to peanuts.",
                    memory_type="constraint",
                    score=0.75,
                    pathways={"dense", "lexical"},
                    embedding=emb_unrelated,
                ),
            ],
            noise_baseline=0.50,
        ),
        current_tok_idx=16,
    )

    sibling_before = session.energy_by_id["sibling"]
    unrelated_before = session.energy_by_id["unrelated"]

    ev = session.try_deliver_at_boundary(
        current_tok_idx=16,
        full_generated_text="Let me check your database setup. ",
    )
    assert ev is not None and ev.memory_id == "winner"

    sibling_after = session.energy_by_id["sibling"]
    unrelated_after = session.energy_by_id["unrelated"]

    # Sibling is heavily dampened (1 - 0.7 * ~0.95 ≈ 0.335x)
    assert sibling_after < sibling_before * 0.45
    assert sibling_after < cfg.firing_threshold
    # Orthogonal candidate is unaffected
    assert unrelated_after == pytest.approx(unrelated_before, rel=1e-5)


def test_prompt_packet_novelty_and_quarantine_exclusion() -> None:
    """Candidates in initial_packet, matching prompt novelty, or quarantined are excluded."""
    parent_uuid = str(uuid4())
    packet_rec = _make_record(
        text="User lives in Zurich and works in robotics.",
        key="user:location:city",
        metadata={"parent_episode_id": parent_uuid},
    )
    packet = MemoryPacket(
        query="robotics",
        facts=[RetrievedMemory(record=packet_rec, relevance_score=0.9, retrieval_source="vector")],
    )

    cfg = SubconsciousConfig(
        firing_threshold=0.25,
        noise_floor=0.50,
        convergence_bonus=0.14,
        initial_warmup_tokens=10,
        novelty_max_jaccard=0.45,
        novelty_max_cosine=0.82,
    )
    prompt_emb = [1.0, 0.0, 0.0, 0.0]
    session = SubconsciousSession(
        cfg,
        prompt_text="Can you plan a robotics workshop in Berlin?",
        prompt_embedding=prompt_emb,
        initial_packet=packet,
    )

    session.ingest_probe(
        ProbeEnvelope(
            probe_id=1,
            start_tok_idx=0,
            end_tok_idx=16,
            clause_text="workshop",
            candidates=[
                # Excluded by initial_packet parent_episode_id
                ResonanceCandidate(
                    memory_id=parent_uuid,
                    text="Verbatim robotics episode.",
                    memory_type="episodic_event",
                    score=0.95,
                    pathways={"dense", "lexical"},
                ),
                # Excluded by quarantine metadata
                ResonanceCandidate(
                    memory_id="quarantined-1",
                    text="Unverified rumor about quantum widgets.",
                    memory_type="episodic_event",
                    score=0.95,
                    pathways={"dense", "lexical"},
                    metadata={"epistemic_state": "quarantined"},
                ),
                # Excluded by cosine similarity against prompt_embedding
                ResonanceCandidate(
                    memory_id="dup-cosine",
                    text="Completely different phrasing here.",
                    memory_type="episodic_event",
                    score=0.90,
                    pathways={"dense", "lexical"},
                    embedding=[0.95, 0.312, 0.0, 0.0],
                ),
                # Excluded by Jaccard similarity against initial_packet text
                ResonanceCandidate(
                    memory_id="dup-jaccard",
                    text="User lives in Zurich and works in robotics every day.",
                    memory_type="episodic_event",
                    score=0.90,
                    pathways={"dense", "lexical"},
                ),
                # Truly novel eligible candidate
                ResonanceCandidate(
                    memory_id="novel-ok",
                    text="User prefers silent morning flights.",
                    memory_type="preference",
                    score=0.82,
                    pathways={"dense", "lexical"},
                    embedding=[0.0, 1.0, 0.0, 0.0],
                ),
            ],
            noise_baseline=0.50,
        ),
        current_tok_idx=16,
    )

    assert parent_uuid not in session.energy_by_id
    assert "quarantined-1" not in session.energy_by_id

    ev = session.try_deliver_at_boundary(
        current_tok_idx=16,
        full_generated_text="I will organize the schedule carefully. ",
    )
    assert ev is not None
    assert ev.memory_id == "novel-ok"


def test_phase_lag_generation_ahead_cancellation() -> None:
    """If generated text already states the candidate fact, cancel it and deliver next eligible."""
    cfg = SubconsciousConfig(
        firing_threshold=0.30,
        noise_floor=0.50,
        convergence_bonus=0.14,
        initial_warmup_tokens=10,
    )
    session = SubconsciousSession(cfg)

    session.ingest_probe(
        ProbeEnvelope(
            probe_id=1,
            start_tok_idx=0,
            end_tok_idx=18,
            clause_text="database migration",
            candidates=[
                ResonanceCandidate(
                    memory_id="already-said",
                    text="User strictly uses PostgreSQL for ACID compliance.",
                    memory_type="constraint",
                    score=0.90,
                    pathways={"dense", "lexical"},
                    embedding=[1.0, 0.0, 0.0],
                ),
                ResonanceCandidate(
                    memory_id="unrelated-sibling",
                    text="User prefers PostgreSQL 16 backups on S3.",
                    memory_type="preference",
                    score=0.80,
                    pathways={"dense", "lexical"},
                    embedding=[0.0, 1.0, 0.0],
                ),
            ],
            noise_baseline=0.50,
        ),
        current_tok_idx=18,
    )

    # Model already wrote PostgreSQL + ACID compliance before boundary arrived
    ev = session.try_deliver_at_boundary(
        current_tok_idx=18,
        full_generated_text=(
            "Since you rely on PostgreSQL for strict ACID compliance, we should keep it. "
        ),
    )
    assert "already-said" in session.fired_ids
    assert ev is not None
    assert ev.memory_id == "unrelated-sibling"


def test_boundary_detector_suppression_and_safe_markers() -> None:
    """Suppress inside code fences, unbalanced JSON, tool calls, and unclosed [Recalled:."""
    assert BoundaryDetector.is_safe_boundary("Normal sentence complete. ") is True
    assert BoundaryDetector.is_safe_boundary("Question complete?\n") is True
    assert BoundaryDetector.is_safe_boundary("Clause finished;\n") is True
    assert BoundaryDetector.is_safe_boundary("Wait, ") is True
    assert BoundaryDetector.is_safe_boundary("Actually,") is True
    assert BoundaryDetector.is_safe_boundary("Mid word token") is False
    assert BoundaryDetector.is_safe_boundary("example.com") is False

    # Real BPE standalone punctuation & quoted/newline boundaries
    assert BoundaryDetector.is_safe_boundary("stored in Vault-9.") is True
    assert BoundaryDetector.is_safe_boundary('authenticates via Sentinel-Auth-v3."') is True
    assert BoundaryDetector.is_safe_boundary("managed by Zurich team.") is True
    assert BoundaryDetector.is_safe_boundary('Quoted line"\n') is True
    assert BoundaryDetector.is_safe_boundary("Consult Dr.") is False
    assert BoundaryDetector.is_safe_boundary("See comparison vs.") is False
    assert BoundaryDetector.is_safe_boundary("version 3.") is False
    assert BoundaryDetector.is_safe_boundary("v2.") is False
    assert BoundaryDetector.is_safe_boundary("For instance, e.g.") is False

    # Prose brackets / intervals must NOT suppress recall
    assert (
        BoundaryDetector.is_safe_boundary("Consider interval [0, 1) in our proof. Next sentence.")
        is True
    )
    assert BoundaryDetector.is_safe_boundary("Check [this markdown link for details.\n") is True

    # Unclosed markdown code fence
    assert BoundaryDetector.is_safe_boundary("```python") is False
    assert BoundaryDetector.is_safe_boundary("```python\nx = 1. ") is False
    # Closed markdown code fence followed by safe prose boundary
    assert BoundaryDetector.is_safe_boundary("```python\nx = [1, 2]\n```\nDone. ") is True

    # Unbalanced JSON
    assert BoundaryDetector.is_safe_boundary('{"key": "val') is False
    assert BoundaryDetector.is_safe_boundary('{"summary": "First sentence. ') is False
    assert BoundaryDetector.is_safe_boundary('[{"name": "test"}, ') is False
    assert BoundaryDetector.is_safe_boundary('Here is output:\n\n{"a": 1, "b": "done.') is False
    assert BoundaryDetector.is_safe_boundary('Here is payload: {"k": "v. ') is False
    assert BoundaryDetector.is_safe_boundary('{"summary": "ok"}\nNext sentence. ') is True

    # Unclosed tool_call or [Recalled:
    assert BoundaryDetector.is_safe_boundary('<tool_call>{"q": "foo. ') is False
    assert BoundaryDetector.is_safe_boundary('<tool_call>{"q": "foo"}</tool_call> Done. ') is True
    assert BoundaryDetector.is_safe_boundary("Intro. [Recalled: incomplete cue. ") is False


def test_first_person_cue_formatter_and_strip_recalled_tags() -> None:
    """Format cues cleanly in third person and strip [Recalled: ...] tags without gluing."""
    assert (
        "integration" in SUBCONSCIOUS_SYSTEM_CONDITIONING.lower()
        or "[recalled:" in SUBCONSCIOUS_SYSTEM_CONDITIONING.lower()
    )

    cand1 = ResonanceCandidate(
        memory_id="c1",
        text="User: I strictly use [Rust] for systems programming.",
        memory_type="preference",
    )
    cue1 = FirstPersonCueFormatter.format_cue(cand1)
    assert cue1 == "[Recalled: User strictly uses Rust for systems programming.]"

    cand2 = ResonanceCandidate(
        memory_id="c2",
        text="My daughter plays cello in Vienna and practices every evening.",
        memory_type="episodic_event",
    )
    cue2 = FirstPersonCueFormatter.format_cue(cand2, max_chars=50)
    assert cue2.startswith("[Recalled: User's daughter")
    assert len(cue2) <= 50
    assert cue2.endswith("...]")

    # Strip inline, newline-delimited, multi-block, and truncated unclosed tags cleanly
    assert strip_recalled_tags("Hello world. [Recalled: User prefers Rust.] Next step.") == (
        "Hello world. Next step."
    )
    assert strip_recalled_tags("Line one.\n[Recalled: User prefers Rust.]\nLine two.") == (
        "Line one.\nLine two."
    )
    assert strip_recalled_tags("Para one.\n\n[Recalled: Foo.]\n\nPara two.") == (
        "Para one.\n\nPara two."
    )
    assert strip_recalled_tags("foo[Recalled: Foo.]bar") == "foo bar"

    truncated = "Thinking step... [Recalled: partial memory cut off at max_tokens"
    stripped_trunc = strip_recalled_tags(truncated)
    assert stripped_trunc == "Thinking step..."
    assert "[recalled:" not in stripped_trunc.lower()

    truncated_nl = "Step 1 done.\n\n[Recalled: User uses YubiHSM2"
    stripped_trunc_nl = strip_recalled_tags(truncated_nl)
    assert stripped_trunc_nl == "Step 1 done."
    assert "[recalled:" not in stripped_trunc_nl.lower()


@pytest.mark.asyncio
async def test_tenant_resonance_index_hydration_and_multipathway_probe() -> None:
    """Hydration filters ineligible rows, resolves cue pointers, and merges 4 probe pathways."""
    dim = 16
    parent_id = str(uuid4())
    pointer_id = str(uuid4())

    v_parent = _unit_vec(dim, 0)
    v_cue = _unit_vec(dim, 1)
    v_other = _unit_vec(dim, 2)

    records = [
        _make_record(
            rec_id=parent_id,
            text="Alice switched to Kestrel-7 protocol for telemetry.",
            embedding=v_parent,
        ),
        _make_record(
            rec_id=pointer_id,
            text="Implicit stress cue",
            key=f"proustian:{pointer_id}",
            embedding=v_cue,
            metadata={"proustian_cue_pointer": True, "parent_episode_id": parent_id},
        ),
        _make_record(
            rec_id=str(uuid4()),
            text="Deleted memory should be ignored.",
            status=MemoryStatus.DELETED,
            embedding=v_other,
        ),
        _make_record(
            rec_id=str(uuid4()),
            text="Quarantined rumor should be ignored.",
            metadata={"epistemic_state": "unverified"},
            embedding=v_other,
        ),
        _make_record(
            rec_id=str(uuid4()),
            text="Expired validity should be ignored.",
            valid_to=datetime.now(UTC) - timedelta(days=1),
            embedding=v_other,
        ),
        _make_record(
            rec_id=str(uuid4()),
            text=("User: hello\nAssistant: hi\n" + "x" * 360),
            metadata={"is_gist": True},
        ),
    ]
    facts = [
        SemanticFact(
            id=str(uuid4()),
            tenant_id="tenant-test",
            category=FactCategory.PREFERENCE,
            key="user:preference:tea",
            subject="user",
            predicate="prefers_tea",
            value="matcha latte",
            value_type="string",
            confidence=0.9,
        )
    ]

    class _FakeStore:
        async def scan(
            self,
            tenant_id: str,
            filters=None,
            order_by=None,
            limit=100,
            offset=0,
            lightweight=False,
        ):
            return records

    class _FakeFactStore:
        async def get_facts_by_categories(
            self, tenant_id: str, categories, current_only=True, limit=500
        ):
            return facts

    class _FakeHypergraph:
        def __init__(self) -> None:
            self.hydrated = False

        async def _ensure_hydrated(self, tenant_id: str) -> None:
            self.hydrated = True

        async def spreading_activation(
            self, tenant_id: str, query: str, seed_entities=None, top_k_episodes=16
        ):
            return [(parent_id, 0.78)], []

    fake_hg = _FakeHypergraph()
    fake_orch = SimpleNamespace(
        hippocampal=SimpleNamespace(store=_FakeStore()),
        neocortical=SimpleNamespace(facts=_FakeFactStore(), hypergraph=fake_hg),
    )

    registry = TenantResonanceRegistry(ttl_seconds=30.0)
    index = await registry.get_or_hydrate(fake_orch, "tenant-test")

    assert fake_hg.hydrated is True
    # Only parent, pointer, and current semantic fact remain
    assert len(index.entries) == 3
    assert index.entries[index.id_to_row[pointer_id]].text == (
        "Alice switched to Kestrel-7 protocol for telemetry."
    )
    assert index.entries[index.id_to_row[pointer_id]].parent_id == parent_id

    # Lexical search finds exact rare identifier Kestrel-7 and semantic fact matcha
    lex_hits = index.search_lexical("Need to check Kestrel-7 telemetry settings")
    assert lex_hits
    assert 0.55 <= lex_hits[0][1] <= 0.88

    fact_hits = index.search_lexical("making a matcha latte")
    assert any(e.memory_type == "semantic_fact" for e, _ in fact_hits)

    # Multi-pathway probe merges cue pointer onto parent_id with hypergraph_ppr & lexical
    class _FakeEmbedClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def embed(self, text: str) -> list[float]:
            self.calls.append(text)
            await asyncio.sleep(0.01)
            return v_cue

    fake_embed = _FakeEmbedClient()
    coalescer = SingleFlightEmbedCoalescer(fake_embed)

    # Verify concurrent coalescing only runs latest clause after first in-flight call
    results = await asyncio.gather(
        coalescer.embed_text("clause 1"),
        coalescer.embed_text("clause 2"),
        coalescer.embed_text("clause 3"),
    )
    assert len(fake_embed.calls) <= 2
    assert results[-1][0] == "clause 3"

    engine = SubconsciousProbeEngine()
    envelope = await engine.probe(
        tenant_id="tenant-test",
        index=index,
        probe_id=1,
        start_tok_idx=0,
        end_tok_idx=12,
        clause_text="Alice asked about Kestrel-7 protocol",
        query_embedding=v_cue,
        hypergraph=fake_hg,
    )
    assert envelope.candidates
    top = envelope.candidates[0]
    assert top.memory_id == parent_id
    assert {"hidden_proj", "hypergraph_ppr", "lexical"}.issubset(top.pathways)
    assert top.score > 0.85

    # Also test dense + associative_bridge via warm bridge bank and SingleFlightEmbedCoalescer
    from src.retrieval.associative_adapter import AssociativeResidualAdapter

    assoc = AssociativeResidualAdapter()
    assoc._bridge_cache[("tenant-test", "")] = (
        9e12,
        np.asarray([v_cue], dtype=np.float32),
        np.asarray([v_parent], dtype=np.float32),
        [parent_id],
    )
    envelope2 = await engine.probe(
        tenant_id="tenant-test",
        index=index,
        probe_id=2,
        start_tok_idx=12,
        end_tok_idx=24,
        clause_text="Alice asked about Kestrel-7 protocol",
        embedding_client=coalescer,
        associative_adapter=assoc,
        hypergraph=fake_hg,
    )
    assert envelope2.candidates
    assert envelope2.candidates[0].memory_id == parent_id
    assert {
        "dense",
        "associative_bridge",
        "hypergraph_ppr",
        "lexical",
    }.issubset(envelope2.candidates[0].pathways)

    # Cache hit & invalidation
    cached = await registry.get_or_hydrate(fake_orch, "tenant-test")
    assert cached is index
    registry.invalidate("tenant-test")
    assert registry.get("tenant-test") is None

    # Empty index edge case
    empty_idx = TenantResonanceIndex.from_records("tenant-empty", [])
    assert empty_idx.embeddings_f16.shape == (0, 768)
    vec_hits, baseline = empty_idx.search_vector(v_cue)
    assert vec_hits == []
    assert baseline == pytest.approx(0.58)


def test_vector_qualification_floor_and_generic_lexical_rejection() -> None:
    """Sub-noise vector tail (0.26) + 2 generic words must NOT earn 2-pathway convergence."""
    dim = 16
    # Query vector aligned on dim 0; distractor has cosine = 0.26 (< 0.38 qualification floor)
    q_vec = np.array(_unit_vec(dim, 0), dtype=np.float32)
    v_weak = np.zeros(dim, dtype=np.float32)
    v_weak[0] = 0.26
    v_weak[1] = float(np.sqrt(1.0 - 0.26**2))

    # Build >= 6 entries so mean_top20 is ~0.32 and vec_qual_floor = 0.38
    generic_id = str(uuid4())
    records = [
        _make_record(
            rec_id=generic_id,
            text="schedule daily intervals and merge weekly reports carefully",
            embedding=v_weak.tolist(),
        )
    ]
    for i in range(5):
        v_bg = np.zeros(dim, dtype=np.float32)
        v_bg[0] = 0.33
        v_bg[(i % 10) + 2] = float(np.sqrt(1.0 - 0.33**2))
        records.append(
            _make_record(
                rec_id=str(uuid4()),
                text=f"background note number {i} on unrelated topic alpha{i}",
                embedding=v_bg.tolist(),
            )
        )

    index = TenantResonanceIndex.from_records("tenant-neg", records)
    engine = SubconsciousProbeEngine()

    # Clause shares 2 generic lowercase words ("intervals", "merge") and weak 0.26 cosine
    env = engine.probe_sync(
        tenant_id="tenant-neg",
        index=index,
        probe_id=1,
        start_tok_idx=0,
        end_tok_idx=12,
        clause_text="implement merge intervals cleanly without bugs",
        query_embedding=q_vec,
    )

    cand_map = {c.memory_id: c for c in env.candidates}
    if generic_id in cand_map:
        cand = cand_map[generic_id]
        assert "hidden_proj" not in cand.pathways
        assert len(cand.pathways) < 2
        assert cand.score < 0.58

    # Feed into SubconsciousSession across multiple clauses: never fires
    session = SubconsciousSession(SubconsciousConfig(initial_warmup_tokens=8))
    for step in range(1, 6):
        tok = step * 12
        e = engine.probe_sync(
            tenant_id="tenant-neg",
            index=index,
            probe_id=step,
            start_tok_idx=tok - 12,
            end_tok_idx=tok,
            clause_text="implement merge intervals cleanly without bugs",
            query_embedding=q_vec,
        )
        session.ingest_probe(e, current_tok_idx=tok)
        assert (
            session.try_deliver_at_boundary(
                current_tok_idx=tok,
                full_generated_text="Here is the sorted list of intervals. ",
            )
            is None
        )


def test_prompt_anchors_discount_echoes_and_boost_emergent_entities() -> None:
    """prompt_anchors suppress prompt-entity echoes while boosting emergent 2nd-hop anchors."""
    from src.memory.neocortical.hypergraph import CorticalHypergraphEngine, HyperedgeEngram
    from src.subconscious.resonance_index import extract_prompt_anchors

    prompt_text = "Dr. Kenji Sato is reviewing Sentinel-Auth-v3 deployment options."
    prompt_anchors = extract_prompt_anchors(prompt_text)
    assert {"kenji", "sato", "sentinel-auth-v3"}.issubset(prompt_anchors)

    ep_echo = str(uuid4())
    ep_emergent = str(uuid4())
    records = [
        _make_record(
            rec_id=ep_echo,
            text="Dr. Kenji Sato attended a routine team meeting on Tuesday.",
        ),
        _make_record(
            rec_id=ep_emergent,
            text="Vault-9 stores hardware keys in a YubiHSM2 module.",
        ),
        _make_record(
            rec_id=str(uuid4()),
            text="Background note about office coffee machines.",
        ),
        _make_record(
            rec_id=str(uuid4()),
            text="Background note about parking permits.",
        ),
        _make_record(
            rec_id=str(uuid4()),
            text="Background note about printer supplies.",
        ),
    ]
    index = TenantResonanceIndex.from_records("tenant-pa", records)

    # 1. Clause only echoes prompt anchors ("Dr. Kenji Sato", "Sentinel-Auth-v3") -> capped < 0.58
    echo_hits = index.search_lexical(
        "Dr. Kenji Sato mentioned Sentinel-Auth-v3 during planning",
        prompt_anchors=prompt_anchors,
    )
    echo_scores = {e.memory_id: sc for e, sc in echo_hits}
    assert echo_scores.get(ep_echo, 0.0) <= 0.52

    # 2. Clause introduces emergent 2nd-hop entity ("Vault-9") -> scores 0.72-0.88
    emergent_hits = index.search_lexical(
        "Dr. Kenji Sato checked Vault-9 hardware requirements",
        prompt_anchors=prompt_anchors,
    )
    emergent_scores = {e.memory_id: sc for e, sc in emergent_hits}
    assert 0.72 <= emergent_scores[ep_emergent] <= 0.88
    assert emergent_scores.get(ep_echo, 0.0) < 0.58

    # 3. Hypergraph PPR prioritizes emergent entity over prompt anchor entity (0.25x weight)
    hg = CorticalHypergraphEngine()
    hg._indices["tenant-pa"].hydrated = True
    hg._indices["tenant-pa"].upsert_engram(
        HyperedgeEngram(
            engram_key="engram:echo",
            tenant_id="tenant-pa",
            event_summary="Kenji Sato routine meeting",
            actors=["Kenji", "Sato"],
            entities=["Kenji", "Sato"],
            episode_ids=[ep_echo],
        )
    )
    hg._indices["tenant-pa"].upsert_engram(
        HyperedgeEngram(
            engram_key="engram:emergent",
            tenant_id="tenant-pa",
            event_summary="Vault-9 YubiHSM2 storage",
            actors=["System"],
            entities=["Vault-9", "YubiHSM2"],
            episode_ids=[ep_emergent],
        )
    )

    engine = SubconsciousProbeEngine()
    env = engine.probe_sync(
        tenant_id="tenant-pa",
        index=index,
        probe_id=1,
        start_tok_idx=0,
        end_tok_idx=12,
        clause_text="Dr. Kenji Sato routed keys to Vault-9",
        hypergraph=hg,
        prompt_anchors=prompt_anchors,
    )
    assert env.candidates
    assert env.candidates[0].memory_id == ep_emergent
    assert {"lexical", "hypergraph_ppr"}.issubset(env.candidates[0].pathways)


def test_hypergraph_cue_only_and_generic_acronym_rejection() -> None:
    """Generic hypergraph cue words and lone tech acronyms ('TLS') do not false-fire."""
    from src.memory.neocortical.hypergraph import CorticalHypergraphEngine, HyperedgeEngram

    ep_vault = str(uuid4())
    ep_sentinel = str(uuid4())
    records = [
        _make_record(
            rec_id=ep_vault,
            text="Vault-9 forbids AWS S3 replication and requires offline YubiHSM2 keys.",
        ),
        _make_record(
            rec_id=ep_sentinel,
            text="Sentinel-Auth-v3 rejects Bearer JWT tokens and requires mutual TLS certificates.",
        ),
        _make_record(rec_id=str(uuid4()), text="Routine background note alpha."),
        _make_record(rec_id=str(uuid4()), text="Routine background note beta."),
    ]
    index = TenantResonanceIndex.from_records("tenant-cue-guard", records)

    hg = CorticalHypergraphEngine()
    hg._indices["tenant-cue-guard"].hydrated = True
    hg._indices["tenant-cue-guard"].upsert_engram(
        HyperedgeEngram(
            engram_key="hg:vault9",
            tenant_id="tenant-cue-guard",
            event_summary="Vault-9 forbids AWS S3 and requires offline keys",
            entities=["Vault-9", "YubiHSM2"],
            episode_ids=[ep_vault],
        )
    )

    engine = SubconsciousProbeEngine()
    # 1. Clause shares generic verbs/nouns ("requires", "keys") with hg:vault9 and lone acronym
    # "TLS" with ep_sentinel, but names ZERO hypergraph entities -> no hypergraph hit, score < 0.58
    env = engine.probe_sync(
        tenant_id="tenant-cue-guard",
        index=index,
        probe_id=1,
        start_tok_idx=0,
        end_tok_idx=16,
        clause_text="The proxy handshake over TLS requires rotating ephemeral session keys.",
        hypergraph=hg,
    )
    for cand in env.candidates:
        assert "hypergraph_ppr" not in cand.pathways
        assert cand.score < 0.58
