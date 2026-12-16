# Cognitive Memory Layer (CML v3.4+) — Architecture & Neuroscience

> **Related Docs:** [README](../README.md) · [Usage & API Guide](./usage.md) · [Evaluations & Benchmarks](./evaluations.md) · [Architecture State](./STATE.md)

CML v3.4+ is a direct computational translation of **eight foundational mechanisms** from cognitive and computational neuroscience — extended with **Continuous Subconscious Associative Recall (`src/subconscious/`)**, **Autonomous Idle Default Mode Network & 3-Stage Artificial REM (`src/dmn/`)**, and **137 graduated safety, provenance, epistemic-integrity, and concurrency mechanisms** (`65` Rounds 1–7 + `66` `v3.4+` Frontier Waves 1–6 + `6` `v3.4` Round 8, verified at **`58 / 58` (`1.0000`)** across `Tracks 1–12` in `evaluation/results/v34_round8_2026-12-15_ab_summary.json`) — implemented identically across the **FastAPI + PostgreSQL (`pgvector` + `tsvector`) + Neo4j + Redis** server and the single-file **`SQLite + FTS5`** embedded Python SDK (`py-cml` `3.4.0`).

---

## Table of Contents

- [Whole-Brain System Overview](#whole-brain-system-overview)
- [Eight Neuroscience Foundations](#eight-neuroscience-foundations)
- [4-Pathway Ecphory & Cognitive Constraint Layer](#4-pathway-ecphory--cognitive-constraint-layer)
- [Memory Types (`MemoryType`)](#memory-types-memorytype)
- [Extraction, Consolidation & Enrichment Modes](#extraction-consolidation--enrichment-modes)
- [ActiveCML Intrinsic Memory](#activecml-intrinsic-memory)
- [Continuous Subconscious Associative Recall](#continuous-subconscious-associative-recall)
- [Default Mode Network: Theory-of-Mind vs. Autonomous Idle REM](#default-mode-network-theory-of-mind-vs-autonomous-idle-rem)
- [v3.4+ Frontier & Round-8 Mechanisms (137 Graduated Capabilities)](#v34-frontier--round-8-mechanisms-137-graduated-capabilities)
- [Module-Mapping Tables](#module-mapping-tables)
- [Academic References](#academic-references)

---

## Whole-Brain System Overview

```mermaid
flowchart TB
    CLIENT["Client / py-cml SDK\n(Sync, Async, or Zero-Server Embedded)"] --> API["FastAPI REST API / Embedded Engine"]
    API --> ORCH["MemoryOrchestrator"]

    ORCH --> WRITE["Write & Perirhinal Multimodal Path"]
    ORCH --> SLEEP["Windowed Micro-Sleep Consolidator"]
    ORCH --> READ["4-Pathway Ecphory & ACC Read Path"]
    ORCH --> SIM["Hippocampal Forward Preplay (/simulate)"]
    ORCH --> FB["Dopaminergic RPE & Procedural (/feedback)"]
    ORCH --> FORGET["Rac1/Cofilin Active Forgetting"]

    WRITE --> GATE["Sensory + Baddeley WM + CREB WriteGate + Time Cells"]
    SLEEP --> CONWAY["Coref Facts + N-ary Hyperedges + Proustian Cues\n+ Conway Chapter Gists + Tier-3 DMN Self-Profiles"]

    READ --> FUSE["Dense + Dentate Gyrus BM25 + <5ms Hypergraph PPR + Proustian Cues"]
    FUSE --> RERANK["Cross-Encoder (CUDA/INT8) + LC-NE/ACh Gain + CA1 Reality Monitor"]
    RERANK --> PACKET["MemoryPacket + Timeline Deltas + ActiveCML Intrinsic"]

    GATE --> STORE[("Server: Postgres (pgvector + tsvector) + Neo4j + Redis\nEmbedded: Single-File SQLite + FTS5 + SQLiteGraph/FactStore")]
    CONWAY --> STORE
    STORE --> FUSE
    FB --> STORE
    SIM --> FUSE
```

### Data Flow: Write → Micro-Sleep → 4-Pathway Read → Preplay & Feedback

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#F8FAFC', 'primaryTextColor': '#0F172A', 'primaryBorderColor': '#475569', 'lineColor': '#64748B', 'fontSize': '13px'}}}%%
flowchart LR
    classDef write fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e40af
    classDef sleep fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#92400e
    classDef store fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    classDef read fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#065f46
    classDef loop fill:#ffe4e6,stroke:#e11d48,stroke-width:2px,color:#9f1239

    subgraph Encode ["1. WRITE & CONSOLIDATE"]
        direction TB
        W1["Text + Media\n(Perirhinal)"]:::write
        W2["Baddeley WM +\nSemchunk + WriteGate"]:::write
        W3["Time Cells +\nSomatic + Prospective"]:::write
        C1["Windowed Micro-Sleep\n(CRC32 Chunks + Cache)"]:::sleep
        W1 --> W2 --> W3 --> C1
    end

    subgraph BrainStore ["2. WHOLE-BRAIN STORES"]
        direction TB
        S1[("Hippocampal Episodes\npgvector + tsvector / FTS5")]:::store
        S2[("Cortical Hypergraph (<5ms PPR)\n+ Neo4j / SQLiteGraphStore")]:::store
        S3[("Conway Tier-2 Gists +\nTier-3 DMN Self + Skills")]:::store
    end

    subgraph Ecphory ["3. 4-PATHWAY READ"]
        direction TB
        R1["Query + Laya System 1\n+ LC-NE / ACh Gain"]:::read
        R2["Dense + BM25 + Hypergraph PPR\n+ Grounded Proustian Cues"]:::read
        R3["Cross-Encoder (CUDA/INT8) +\nACC 2-Hop + CLS Slots"]:::read
        R4["Time Cell Deltas +\nCA1 Monitor + Packet"]:::read
        R1 --> R2 --> R3 --> R4
    end

    subgraph ActionLoop ["4. SIMULATE & ADAPT"]
        direction TB
        A1["Forward Preplay\n(/memory/simulate)"]:::loop
        A2["Dopaminergic RPE\n(/memory/feedback)"]:::loop
    end

    W3 --> S1
    C1 --> S1
    C1 --> S2
    C1 --> S3
    S1 --> R2
    S2 --> R2
    S3 --> R2
    R4 --> A1
    A2 --> S2
    A2 --> S3
```

---

## Eight Neuroscience Foundations

### 1. Atkinson & Shiffrin / Baddeley / Murray & Bussey — Multi-Store, Executive Working Memory & Perirhinal Pipeline

<sup>Refs: Atkinson & Shiffrin (1968) [13]; Baddeley (2000); Miller (1956) [6]; Murray & Bussey (1999) [22]; Han et al. (2007) [5]</sup>

```text
  Text + Media (Perirhinal)         Attention / Binding                CREB Write Gate
  Input + Visual Binding  ────────►  Redis Executive WM       ───────►  Long-Term Stores
  (token + media descriptors)        (goals, subtasks, coref)           (Hippocampus + Cortex)
        │                                      │                                │
        └─── PII Redaction                     └─── L1 + Redis eviction         └─── Pruning
```

- **Perirhinal Multimodal Binding (`PerirhinalSensoryEncoder`):** Optional `media` attachments pass through `src/memory/sensory/perirhinal.py`, binding visual/sensory descriptors into unified 768-d representations on `write()`.
- **Read-Write Redis-Backed Executive Working Memory (`WorkingMemoryManager`):** Replaces legacy write-only sensory/short-term buffers with Redis + L1 `BoundedStateMap` executive working memory (`src/memory/working/manager.py`, `FEATURES__WORKING_MEMORY_CONTEXT_BINDING_ENABLED=true`). Tracks post-gate PII-redacted turns, `active_goals`, `active_subtasks`, `recent_errors`, and Baddeley entity focus — conditioning `read()`/`turn()`/`get_session_context()` queries and injecting `## Active Working Memory`.
- **CREB/Npas4 Write Allocation (`WriteGate`), Intent-Carrying Dedup & Trust Quarantine:** `SemchunkChunker` segments input via Hugging Face tokenizers, `PIIRedactor` strips sensitive spans pre-storage, and `WriteGate.evaluate()` selects salient/novel/risk-relevant engrams while protecting state-shift cues (`no longer`, `switched`, `stopped`) and boosting constraint chunks (`importance += 0.2`). Episodic deduplication salts keys over `(tenant_id, namespace, write_intent, actor, text)` so `repair`/`retry`/`reverify` writes bypass duplicate suppression and chain `prior_episode_id` / `supersedes_id`. Inputs tagged `source_trust="untrusted_external"` or `epistemic_state in {"pending", "unverified", "quarantined"}` are quarantined from neocortical promotion (no semantic facts, constraints, Proustian cues, or DMN self-profiles) and excluded from default reads unless `include_pending=True`.

### 2. Complementary Learning Systems (CLS) + Multiple Trace Theory (MTT) & Micro-Sleep

<sup>Refs: McClelland et al. (1995) [1]; Nadel & Moscovitch (1997); Rasch & Born (2013) [12]</sup>

| System | Brain Region | Speed | What It Stores in CML v3.3 | Persistence |
| :--- | :--- | :--- | :--- | :--- |
| **Hippocampal + Dentate Gyrus** | Medial Temporal Lobe | Fast (one-shot) | Verbatim episodes + dense 768-d vectors + orthogonal `tsvector` / `FTS5` sparse lexical traces | Postgres / SQLite |
| **Cortical + Hypergraph** | Distributed Neocortex | Consolidated | Structured `FactSchema` facts + N-ary `HyperedgeEngram` incidence graph (`<5ms` PPR) | Postgres + Neo4j / SQLite |

- **Dentate Gyrus Sparse Pattern Separation:** `HippocampalStore.encode_batch()` stores verbatim episodes alongside orthogonal sparse lexical traces (`sparse_lexical_search()` via PostgreSQL `tsvector` GIN with conjunction-boosted IDF `ts_rank_cd`, or SQLite `FTS5` `bm25()`).
- **Windowed Micro-Sleep Consolidation (`WindowedMicroSleepConsolidator`):** CRC32 content-defined dialogue windows (~14–30 turns, strictly isolated per `namespace`) are consolidated in a single cached LLM pass (with content-addressable SQLite extraction cache) into coreference-resolved atomic semantic facts (using multi-valued predicate hashing `subj:cat:pred_<hash6>`), N-ary `HyperedgeEngram`s, Grounded Proustian Cue Pointers, Conway Tier-2 Chapter Gists, and Tier-3 DMN Self-Profiles, complemented by `ConsolidationWorker` Sharp-Wave Ripple (SWR) replay.
- **Multiple Trace Theory (MTT) Verbatim & Epistemic Fidelity Shield (`src/consolidation/epistemic_fidelity.py`):** Episodic traces remain anchored and protected from destructive overwriting during neocortical abstraction. During consolidation and forgetting compression, `evaluate_compaction_fidelity()` profiles `dropped_negations`, `dropped_hedges`, `dropped_deontic_holds`, `dropped_numbers`, `dropped_open_questions`, `dropped_choice_sets`, `laundered_trace_to_result`, `averaged_contradiction_pairs` (`"AVERAGED_CONTRADICTION"`), `promoted_scoped_overrides` (`"SCOPE_PROMOTED"`, `modality="scoped_override"`), `synthesized_collapsed_numbers` (`"COLLAPSED_MEASUREMENT"` when disagreeing overlapping-topic sources collapse into a synthesized/averaged figure), and `classify_deontic_modality()` drift; preserves verbatim exit-condition/open-branch/choice-set (`choice_sets_preserved` including parenthesized comma-enumerations), failed-trace, and priority-0 `modality="per_source_measurement"` `preserved_decision_spans` (`<=25%` word budget); exposes `resolve_scoped_binding(...)` for live non-popped scope resolution; and records immutable `compaction_lineage`, `fidelity_watermark`, and `confidence_ceiling`. In `MemoryReranker`, `multiple_trace_epistemic_shield` protects verbatim parent episodes over compacted/drifted gists, while `MemoryPacketBuilder` marks drifted items inline with `[advisory-only — verify source]` (projecting `epistemic:advisory_only` on `SemanticFact.context_tags` without polluting `packet.warnings`).

### 3. Conway 3-Tier Self-Memory System, Persistent DMN & Grounded Proustian Recall

<sup>Refs: Conway & Pleydell-Pearce (2000) [15]; Berntsen (2009) [19]</sup>

Human autobiographical memory is organized into three interacting tiers:

- **Tier 1 — Event-Specific Knowledge:** Verbatim hippocampal dialogue episodes (`HippocampalStore`).
- **Tier 2 — Lifetime Periods / Chapter Gists:** Window-level narrative chapter summaries (`conway_tier="chapter_gist"`).
- **Tier 3 — The Conceptual Self (Default Mode Network):** Persistent per-speaker values, recurring stressors, identity traits, and communication style (`ConceptualSelfProfile` in `PersistentDMNStore` & `DMNTheoryOfMind`, `src/memory/dmn.py`), complemented by the autonomous idle mind-wandering, 3-stage REM, prospective trigger, and proactive outreach engine in `src/dmn/` (see [Default Mode Network: Theory-of-Mind vs. Autonomous Idle REM](#default-mode-network-theory-of-mind-vs-autonomous-idle-rem)).

To bridge **semantic disconnect** (for example, `"Where should we book dinner tonight?"` sharing zero surface keywords with `"I went into anaphylaxis from shrimp last April"`), consolidation indexes **Grounded Proustian Cue Pointers** — future trigger scenarios that resolve directly back to their **verbatim `parent_episode_id`** at read time so exact episodic detail is never lost to paraphrase.

### 4. Cortical Hypergraphs & CA3 Spreading Activation / Session-IOR

<sup>Refs: HippoRAG / Gutierrez et al. (2024) [8]; Tulving (1983) [2]; HawkinsDB [10]; Mem0 [9]; LoCoMo-Plus [14]</sup>

- **Bipartite Cortical Hypergraph (`CorticalHypergraphEngine`):** Binds N-ary event tuples into a sparse bipartite incidence graph (`src/memory/neocortical/hypergraph.py`) supporting `<5ms` Personalized PageRank (PPR) multi-hop spreading activation across entities and engrams, backed by Neo4j in server mode (`CALL (e)` hop caps and composite-indexed case-variant lookups) and `SQLiteGraphStore` in embedded mode.
- **CA3–PFC Session-IOR Multi-Hop Loop (v3.2):** Iterative `CA3` pattern completion paired with Prefrontal Inhibition of Return (`Session-IOR`) prevents re-visiting already-traversed bridge entities across multi-hop retrieval passes, enabling clean 2-hop and multi-hop evidence chaining.
- **Differentiated Cognitive Pools (`MemoryType.STATE_TRANSITION`, `MemoryType.GOTCHA`):** Zero-decay (`decay_rate=0.0`) protection on verified constraints and gotchas (`<=0.001` for `state`) and unified `[Causal]` / `[State]` / `[Goal]` / `[Value]` / `[Policy]` / `[Gotcha]` invariants protect long-horizon rules from erosion.

CML synthesizes eight complementary neuro-AI frameworks into one cohesive engine:

| Framework | Paper / Origin | What CML v3.3 Takes From It |
| :--- | :--- | :--- |
| **CLS + MTT Theory** | McClelland et al. (1995) [1]; Nadel & Moscovitch (1997) | Fast hippocampal episodes + consolidated cortical stores + stratified packet slots + verbatim trace shielding |
| **Conway SMS** | Conway & Pleydell-Pearce (2000) [15] | 3-tier autobiographical hierarchy (Verbatim Episodes → Chapter Gists → DMN Self-Profile) |
| **HippoRAG + Hypergraph** | Gutierrez et al. (2024) [8] | Knowledge graph + N-ary Bipartite Cortical Hypergraph with `<5ms` Personalized PageRank & Session-IOR |
| **Madeleine / Proustian** | Berntsen (2009) [19] | Grounded involuntary cue pointers resolving directly back to verbatim parent episodes |
| **HawkinsDB** | Thousand Brains Theory [10] | 17 cognitive memory types with distinct biological decay profiles (zero-decay constraint/gotcha shielding) |
| **Mem0** | mem0.ai (2024) [9] | Add/Update/Delete/No-change AGM belief revision & `:SUPERSEDES` / `:CONTRADICTS` lineage |
| **LoCoMo-Plus** | Li et al. (2026) [14] | Level-2 implicit cognitive constraint memory (`goal` / `value` / `state` / `causal` / `policy` / `gotcha`) |
| **ActiveCML & Laya** | CML Intrinsic + Convai Laya | Subcortical ~20ms System 1 routing + Associative Residual Adapter + logit bias, steering, KV-prefix & LoRA routing |

### 5. Hippocampal Time Cells & Calendar Granularity

<sup>Refs: Eichenbaum (2014) [16]</sup>

Converting `"last month"` into `-30 days` (`2023-04-25`) fabricates false calendar precision when a speaker meant `April 2023`. CML's `temporal_resolver.py` models **multi-scale Hippocampal Time Cells**, tagging every temporal anchor with an explicit `TemporalGranularity` (`day`, `week`, `month`, `season`, `year`, while skipping `vague` phrases such as `"recently"`). At read time, `HippocampalTimeCellEngine` (`src/retrieval/temporal_engine.py`) renders `[said 2023-05-25, refers to April 2023]` and synthesizes a deterministic `## Computed Event Timeline & Calendar Deltas` block.

### 6. BA10 Prospective Memory + vlPFC Interference Control + CA1 Reality Monitoring & Reconsolidation

<sup>Refs: Nader et al. (2000) [3]; Hasselmo (2006) [20]; Aston-Jones & Cohen (2005) [21]</sup>

- **Rostral PFC (`BA10`) Prospective Goal/Value Indexing (v3.2):** `ProspectiveMemoryEngine` (`src/memory/prospective.py`) indexes causal, goal, and value intention triggers at encode time and triggers read-time parent-episode ecphory when future situations match stored commitments (driving a `+9.00pp` jump on LoCoMo-Plus `goal` cues).
- **`vlPFC` Interference Gating (v3.2):** Ventrolateral Prefrontal Cortex interference control suppresses competing, outdated, or off-namespace distractors during candidate selection.
- **CA1 Comparator, OFC Reality Monitoring & Prefrontal Diagnostic Recall-to-Reject:** `CA1RealityMonitor` (`src/retrieval/reality_monitor.py`) paired with Stage-2 `LLM_INTERNAL` grounding checks query presuppositions and **speaker-attribution bindings** (`supported` | `inferable` | `speaker_swap` | `unsupported_premise`), logging detected contradictions to the thread-safe bounded `CONTRADICTION_JOURNAL` (`deque(maxlen=256)`). In v3.2, **Prefrontal Diagnostic Recall-to-Reject** verifies missing evidence before answering, lifting LongMemEval-V2 premise abstention to `64.84%` (`2.37x` over v3.1).
- **Bi-Temporal Reconsolidation, Typed-Triple Retirement & Formal AGM Belief Revision:** `LabileStateTracker` and `ReconsolidationService` mark retrieved memories labile, detect contradictions via `ConflictDetector`, and apply `BeliefRevisionEngine` operations (`REINFORCE`, `TIME_SLICE`, `MERGE`, `ADD_HYPOTHESIS`). `supersedes_id`, `:SUPERSEDES` / `:CONTRADICTS` graph lineage, and `valid_to` (`exclude_expired=True`) enforce formal belief revision across vector, BM25, fact, graph, and PPR pathways. At write time, `SemanticFactStore` and `SQLiteFactStore` also enforce typed-triple retirement (`scope:*` `relation:scoped_parallel`, `axis:*` `relation:composes`, warranted `valid_to` `retirement:time_expired` / `retirement:time_warranted`, same-scope `retirement:contradiction`, and `get_fact(..., scope=...)`).
- **LC-NE & ACh Neuromodulatory Gain + Amygdala Somatic Markers:** `NeuromodulatoryController` (`src/memory/neuromodulation.py`) computes an `ACh` encoding/retrieval mode gate from novelty and an `NE` exploration gain from retrieval entropy, dynamically scaling Cross-Encoder temperature and triggering **ACC 2-hop iterative recollection** when initial evidence is insufficient. `SomaticMarkerTagger` (`src/memory/somatic.py`) adds valence/arousal tagging and flashbulb decay modulation.

### 7. Basal Ganglia Procedural Skills + VTA Dopaminergic RPE + Hippocampal Forward Preplay

<sup>Refs: Schultz et al. (1997) [17]; Pfeiffer & Foster (2013) [18]</sup>

- **Basal Ganglia Procedural Compilation & VTA Dopaminergic RPE:** Via `POST /api/v1/memory/feedback` (`memory.feedback()`), `DopamineRPEEngine` (`src/reconsolidation/dopamine_rpe.py`) computes a **Reward Prediction Error** `` `δ = r - V` ``:
  - **Positive RPE (`` `δ > 0` ``):** Strengthens synaptic weights on retrieved memories and co-activated cortical hyperedges, and compiles reusable **Procedural Skill** playbooks (`ProceduralMemoryEngine`, `src/memory/procedural.py`). When `ProceduralMemoryEngine.upsert_skill(..., event_ref=...)` encounters incompatible lessons, it files them side-by-side as `:contra:` paired skills (`contradiction_pair_key`) served adjacently by `retrieve_skills()` instead of concatenating/averaging conflicting prescriptions. Each `ProceduralSkill` tracks `origin_episode_ids` and `origin_unverified` (`OriginStatus: origin-unverified` in `format_playbook_line()`); `ProceduralMemoryEngine.propagate_tombstones()` marks skills whose originating episodes are forgotten as `origin_unverified=True` with a `0.5x` weight discount (never cleared by plain reuse without explicit re-derivation `origin_episode_ids`).
  - **Negative RPE (`` `δ < 0` ``):** Depresses misleading hyperedge weights, marks cited memories `labile` for reconsolidation, and records explicit pitfall warnings (`GOTCHA`) in the procedural skill store.
  - **RPE Anomaly Retention Lane:** High-surprise feedback traces (`|rpe_delta| >= 0.35`, tagged `anomaly_lane` / `anomaly_flag`) are shielded from duplicate pruning and erosion in `ForgettingWorker` and `RelevanceScorer`.
- **Hippocampal Forward Preplay & Counterfactual Simulation:** Before acting at a decision point, hippocampal place cells sweep forward along candidate trajectories. Via `POST /api/v1/memory/simulate` (`memory.simulate()`), `HippocampalPreplaySimulator` (`src/retrieval/preplay.py`) evaluates a proposed action or draft response against stored constraints, Conway Tier-3 DMN profiles, and procedural pitfalls, returning `alignment_score`, `constraint_violations`, `predicted_outcomes`, and `safer_alternative`.

### 8. Rac1/Cofilin Active Forgetting

<sup>Refs: Shuai et al. (2010) [4]</sup>

Forgetting is an active Rac1/Cofilin-mediated pruning process rather than passive overflow. `ForgettingWorker` and `ForgettingScorer` (`src/forgetting/`) score traces across six factors — importance, recency, access frequency, confidence, memory type, and dependency count — while `_PROTECTED_TYPES` (`constraint`, `gotcha`) and high-surprise `anomaly_lane` traces (`|rpe_delta| >= 0.35`) are shielded. Memories are triaged into five actions (**Keep**, **Decay**, **Silence**, **Compress**, or **Delete**), and `ForgettingExecutor` emits structured `ForgettingResult.eviction_receipts` (fail-closing destructive ops as `skipped_uncovered` when `verify_destruction_coverage()` detects incomplete or stale `completeness_manifest` coverage). When episodes are forgotten or marked `feedback="incorrect"`, `propagate_tombstones()` cascades across `PostgresMemoryStore`, `SemanticFactStore`, `SQLiteMemoryStore`, `SQLiteFactStore`, `ProceduralMemoryEngine.propagate_tombstones()`, `CorticalHypergraphEngine.prune_episodes()`, `WorkingMemoryManager.evict_records()`, and `AssociativeResidualAdapter` bridge caches — stamping `tombstone:orphaned` / `tombstone:ratio:<ratio>` tags, flipping orphaned procedural skills to `origin_unverified=True` (`0.5x` weight discount), applying `(0.5 ** depth)` recall-time provenance discounting, emitting structured `MemoryOrchestrator.forget()["deletion_ack"]` verification status (`propagation_counts["procedural_rules"]`, `"procedural_skills"` in `verified_stores`), and propagating zero-plaintext tombstones across `export_memories()` / `import_memories()` migration bundles.

---

## 4-Pathway Ecphory & Cognitive Constraint Layer

Standard RAG retrieves chunks with high surface cosine similarity. CML reconstructs context through **4-Pathway Ecphory + Prefrontal Reranking**:

```text
Stored (Session 1):  "I went into anaphylaxis from shrimp last spring."   (episodic cue)
Micro-Sleep Pointer: "restaurant / seafood / dinner recommendation" ────► [verbatim parent_episode_id]
User Query (Later):  "Where should we book dinner tonight?"               (semantically distant trigger)
```

1. **4 Parallel Candidate Pathways:**
   - **(a) Dense Vector:** `pgvector` HNSW (`hnsw.iterative_scan = relaxed_order` + `004_multivariate_tenant_stats`) or SQLite cosine + 3-cue Cognitive HyDE, backed by L1 LRU (`0.025ms`) and binary `float32` Redis embedding cache.
   - **(b) Dentate Gyrus Sparse BM25:** Conjunction-boosted IDF PostgreSQL `tsvector` GIN (`<=200` two-stage bounded candidate cap) or SQLite `FTS5` `bm25()`.
   - **(c) Bipartite Cortical Hypergraph PPR:** `<5ms` multi-hop entity-engram spreading activation with Neo4j `CALL (e)` hop caps / `SQLiteGraphStore`.
   - **(d) Grounded Proustian Cue Pointers:** Resolves synthetic trigger hits directly to their verbatim hippocampal `parent_episode_id`, augmented by `±2` post-merge conversational contiguity.
2. **System-1 Query-Side Associative Residual Adapter:** `AssociativeResidualAdapter` (`src/retrieval/associative_adapter.py`) applies zero-LLM low-rank query residual projection (`Delta_q = (q @ A) @ B`) plus per-`(tenant_id, namespace)` cortical Proustian bridge scoring `s(q, m) = cos(q, m) + alpha * r_assoc(q, m)` over frozen memory embeddings.
3. **Synaptic Co-Activation Resonance & True-Logit Cross-Encoder:** Candidates matched across multiple pathways receive a non-linear coincidence bonus before `CrossEncoderScorer` (`BAAI/bge-reranker-base`, CUDA FP16 or `265ms` INT8 CPU Cross-Encoder, raw logits with date/speaker headers) scores query–evidence entailment.
4. **ACC Iterative 2-Hop Loop, Stage-2 Grounding, Scope-Keyed Constraints, Structural Precedence & CLS Stratified Slots:** When LC-NE/ACh neuromodulation detects low top-3 support, the Anterior Cingulate Cortex loop extracts missing entity/temporal bridges (gated by `Session-IOR`) and fires a targeted second hop. Stage-2 batched `LLM_INTERNAL` candidate evaluation verifies `supported` / `inferable` / `speaker_swap` / `unsupported_premise` grounding. `ConstraintExtractor.extract_activation` extracts conditional scopes (`ConstraintObject.activation`, with calendar/temporal exclusion guardrails), salts `constraint_fact_key()`, and bounds supersession by `(constraint_type, activation)` so scoped local rules never clobber global invariants. `compute_structural_precedence` ranks instruction/constraint sources by container scope tier (`system` > `tenant` > `workspace` > `user` > `session` > `subtask`/`model_summary`) before budget slicing and flags lower-scope override drift in `retrieval_meta["precedence_drift"]` + `packet.warnings`. `MemoryPacketBuilder` allocates stratified slots, emits `retrieval_meta["slot_provenance"]` (`enforce_slot_provenance` / `diff_slot_permissions`), renders unified `## Active User Constraints (Must Follow)` invariants (`[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]`) with `[Scope: ...]` tags, and tags drifted/expired items inline (`[advisory-only — verify source]`, `[unaudited — verification expired]` via `unaudited_stale`).
5. **Quarantine Filtering, Correction-First Supersession, Recency Isolation, Diagnostics & Fast Mode:** Pending/unverified/quarantined records (`epistemic_state in {"pending", "unverified", "quarantined"}`) are filtered by default unless `include_pending=True`, multi-hop `superseded_by_id` corrections resolve with inherited score floors across vocabulary shifts (`_resolve_in_batch_supersession()`, attaching zero-query `record.metadata["correction_provenance"]` on terminal active successors without leaking revoked text), `record_access=False` and `include_pending=True` audit reads suppress self-witnessing `access_count` increments, and `MemoryRetriever` emits zero-IO `pathway_diagnostics`, `quarantine`, `exclusion_summary`, `slot_provenance`, `precedence_drift`, and `completeness_manifest` telemetry in `retrieval_meta`. `fast_mode=True` bypasses heavy LLM expansion/reranking stages when low latency is prioritized, delivering `211ms` median read latency (`15.6x` speedup; `1.72s` on 4-subquery 50,896-row Enterprise fan-outs).

---

## Memory Types (`MemoryType`)

CML supports **17 cognitive memory types** defined in `src/core/enums.py` (`MemoryType`), assigned at write time in `src/memory/hippocampal/write_gate.py` (`_determine_memory_types()`) and retained by type in `src/forgetting/scorer.py` (`ScorerConfig.type_bonuses`):

| Type | Description | Decay Profile |
| :--- | :--- | :--- |
| `episodic_event` | A specific personal event anchored in time/place. | Fast |
| `semantic_fact` | A factual statement about the world or domain knowledge. | Slow |
| `procedure` | Step-by-step instructions or compiled procedural skill playbook. | Stable |
| `constraint` | A hard/soft rule, policy, or must/never condition (zero-decay protected). | Zero-Decay |
| `state_transition` | Explicit state reversal or status shift (`switched`, `stopped`, `no longer`). | Ultra-Slow |
| `gotcha` | Recurring deployment/workflow trap or failure invariant (zero-decay protected). | Zero-Decay |
| `hypothesis` | A tentative explanation or guess. | Confirm |
| `preference` | A stable like/dislike or personal choice. | Medium |
| `task_state` | Current progress/status of a task. | Very Fast |
| `conversation` | General conversational turn with little durable content. | Session |
| `message` | Message-like communication content. | Session |
| `tool_result` | Output or observation from a tool/API/query. | Task |
| `reasoning_step` | Intermediate reasoning or derivation step. | Session |
| `scratch` | Temporary short-term note. | Fast |
| `knowledge` | Domain information suitable for long-term memory. | Stable |
| `observation` | Observed condition or signal. | Session |
| `plan` | Future actions or strategy. | Task |

---

## Extraction, Consolidation & Enrichment Modes

CML supports three complementary operating regimes (configurable via `FEATURES__*` in `.env` or per-request):

1. **Fast Hippocampal Write + Windowed Micro-Sleep Consolidation (Recommended for High-Throughput + SOTA Accuracy):** Ingest turns via `POST /api/v1/memory/write_batch` (`FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true`, `>300 turns/s`) and run `consolidate_windowed` periodically (~16× fewer LLM calls than per-turn extraction via CRC32 content-defined windows + SQLite extraction cache).
2. **Online Per-Turn Unified LLM Extraction (`FEATURES__USE_LLM_ENABLED=true`, default):** `UnifiedWritePathExtractor` extracts entities, relations, constraints, facts, PII spans, and importance on every `write()`. If a cloud provider (`openai`, `gemini`, `claude`) is configured without an API key, CML logs a warning and falls back gracefully to deterministic heuristics.
3. **Zero-LLM Deterministic Mode (`FEATURES__USE_LLM_ENABLED=false`):** Pure regex/Jaccard write-time facts, 4-axis constraint extraction, granularity-aware Time Cells, Dentate Gyrus BM25, dense vectors, Somatic/Prospective tagging, and Cross-Encoder reranking with zero LLM calls.

---

## ActiveCML Intrinsic Memory

Alongside `MemoryPacket` context reconstruction, CML includes the multi-model, 4-depth **ActiveCML** intrinsic memory subsystem (`src/intrinsic/`, enabled via `FEATURES__INTRINSIC_MEMORY_ENABLED=true`, exposed via `ReadResponse.intrinsic_injection` in `py-cml` and `CMLIntrinsicClient` / `AsyncCMLIntrinsicClient`):

- **Model Profiles & Tokenizers (`src/intrinsic/model_profiles.py`):** `ModelProfileRegistry` resolves architecture family (`ModelFamily`: `QWEN`, `LLAMA`, `MISTRAL`, `GEMMA`, `PHI`, `GPT_NEOX`, `GPT2`, `OPENAI`, `ANTHROPIC`, `GEMINI`, `GENERIC`), execution backend (`BackendKind`: `HF_WHITEBOX`, `VLLM_OPENAI`, `SGLANG_OPENAI`, `LLAMACPP_OPENAI`, `OLLAMA`, `OPENAI_CLOUD`, `ANTHROPIC_CLOUD`, `GEMINI_CLOUD`, `OPENROUTER`), known HTTP deployed geometries (including `Qwen/Qwen4-35B-A3B` with `40` layers and `2048` hidden size), fractional layer targets, LoRA target modules, and capability matrices (`ModelCapabilities`). `TokenizerRegistry` resolves model-aligned `tiktoken` (`o200k_base`/`cl100k_base`) and registered HuggingFace tokenizers.
- **I-2 Logit Interface & kNN-LM (`src/intrinsic/logit_interface.py`):** `LogitBiasSynthesizer` generates model-aware first-subword `logit_bias` maps (with integer clamping for OpenAI and automatic skipping on providers without `logit_bias`), suppressing CA1 unverified presuppositions and superseded beliefs. For white-box HF models, `KNNMemoryDatastore` and `KNNMemoryLogitsProcessor` perform non-parametric kNN-LM logit interpolation using a persistent `WeakKeyDictionary` + `contextvars`-isolated `lm_head` pre-hook.
- **I-3 Activation Interface (`src/intrinsic/activation_hooks.py`):** `CrossSpaceProjector` learns centered ridge + truncated-SVD low-rank projections from memory embeddings into per-layer transformer hidden spaces (`fit_from_model` / `fit_pairs`, `.npz` persistence). `ContrastiveSteeringExtractor` extracts live Contrastive Activation Addition (CAA) vectors, `ActivationSteeringEngine` applies `contextvars`-isolated, `WeakKeyDictionary`-deduplicated residual-stream forward hooks with exponential per-step decode decay, and `IntrinsicInjectionSpec` carries per-layer base64 `float32` steering payloads (`steering_vectors_b64`, `steering_layer_scales`) for HTTP/`basalt` backends.
- **I-4 Synaptic KV Interface (`src/intrinsic/prefix_synaptic.py`):** `SynapticKVManager` builds deterministic key-sorted `<synaptic_memory_kv_prefix>` blocks for vLLM/SGLang/OpenAI Automatic Prefix Caching (APC), Anthropic `cache_control: {"type": "ephemeral"}` blocks, and Gemini `system_instruction` framing. For white-box HF models (`transformers`), `SynapticKVInjector` performs `DynamicCache` cloning/pre-encoding (`encode_prefix_cache`, `prepare_inputs_with_kv_cache`) and `float32` `inv_freq` delta-RoPE key rotation (`compose_chunk_caches_with_rope`).
- **I-8 Weight Adaptation (`src/intrinsic/lora_trainer.py`, `src/intrinsic/lora_router.py`):** `MultiTenantLoRALinear` wraps both `nn.Linear` and `Conv1D` (GPT-2) layers with `_ACTIVE_LORA_ADAPTER` `ContextVar` isolation; `IntrinsicLoRAManager` runs micro-sleep SFT distillation (`distill_memories`) and standard PEFT (`adapter_config.json` + `adapter_model.safetensors`) save/load round-trips, routed by `DynamicLoRARouter`.
- **I-7 Tiered Latent Hierarchy & Unified Runtime (`src/intrinsic/tiered_store.py`, `src/intrinsic/runtime.py`, `src/intrinsic/controller.py`):** `TieredIntrinsicStore` manages hot GPU VRAM / warm CPU RAM / cold `.npz` disk caches (honoring `INTRINSIC__CACHE_DIR`) with VRAM pressure demotion. `IntrinsicController` calibrates gate strength $\alpha$ and synthesizes `IntrinsicInjectionSpec`s, while `IntrinsicModelRuntime` orchestrates 4-depth `generate_hf` / `stream_hf_subconscious` / `generate_hf_subconscious`, single-pass `calibrate_both_projectors`, and OpenAI/Anthropic/Gemini request builders.

---

## Continuous Subconscious Associative Recall

While `POST /api/v1/memory/read` performs pre-turn retrieval, **Continuous Subconscious Associative Recall (`src/subconscious/`, `v3.4.0`, gated by `FEATURES__SUBCONSCIOUS_RECALL_ENABLED=true`)** decouples conscious autoregressive decoding from background multi-pathway associative resonance so emerging reasoning chains or 2-hop entity discoveries trigger live recalls mid-generation:

```text
  Conscious LLM Stream (tokens / <think> / hidden states)
         │  every probe_stride_tokens (default 12), rolling window_clauses (2)
         ▼
  SubconsciousProbeEngine (4 asynchronous CPU pathways, <1.2ms)
    ├─ dense / hidden_proj (HiddenStatePooler + HiddenToEmbeddingProjector <0.25ms)
    ├─ associative_bridge  (AssociativeResidualAdapter query transport)
    ├─ hypergraph_ppr      (grounded entity-anchor bipartite PageRank)
    └─ lexical             (<1ms IDF-weighted lexical overlap)
         │
         ▼
  SubconsciousAccumulator & DeliveryGate
    ├─ leaky decay (0.965) + multi-pathway convergence_bonus (0.14)
    ├─ prompt-packet novelty (cosine <= 0.82, jaccard <= 0.45) & echo discounting
    ├─ soft lateral inhibition + refractory cooldown (80 tokens) + max 3 / turn
    ├─ BPE-aware sentence/discourse boundary detector (suppresses code/tool/JSON)
    └─ FirstPersonCueFormatter ([Recalled: ...]) + strip_recalled_tags() sanitizer
```

1. **Zero-Embedder Hidden-State Projection & 4-Pathway Probing (`src/subconscious/resonance_index.py`, `src/intrinsic/activation_hooks.py`):** `TenantResonanceRegistry` caches per-tenant `TenantResonanceIndex` snapshots (`SUBCONSCIOUS__RESONANCE_CACHE_TTL_SECONDS=60.0`) and `SingleFlightEmbedCoalescer` coalesces concurrent clause embeddings. For white-box models (`listener_mode="hidden_state" | "hybrid"`), `HiddenStatePooler` aggregates recency-weighted clause hidden states + slow EMA, and `HiddenToEmbeddingProjector` (`hidden_dim -> 768` All-but-the-Top Ridge/SVD, calibrated in a single pass via `IntrinsicModelRuntime.calibrate_both_projectors` / `POST /api/v1/memory/intrinsic/calibrate`) projects directly into memory embedding space in **`<0.25 ms`** with zero embedder calls alongside `associative_bridge`, grounded entity-anchor `hypergraph_ppr`, and `<1 ms` IDF `lexical` overlap.
2. **Leaky Energy Accumulation & Boundary Delivery Gate (`src/subconscious/accumulator.py`):** `SubconsciousAccumulator` integrates candidate resonance across probes with exponential decay (`decay_lambda=0.965`), multi-pathway synergy (`convergence_bonus=0.14`), prompt-packet novelty filtering, prompt-anchor echo discounting, and soft lateral inhibition. `DeliveryGate` + `BoundaryDetector` enforce `initial_warmup_tokens=16`, `refractory_tokens=80`, `max_injections_per_turn=3`, and BPE-aware sentence/discourse boundaries (suppressing injections inside code fences, tool calls, or JSON), while `FirstPersonCueFormatter` renders declarative `[Recalled: ...]` cues under `SUBCONSCIOUS_SYSTEM_CONDITIONING` and `strip_recalled_tags()` sanitizes visible text and persisted turns (`strip_recall_tags=true`).
3. **3-Tier Execution Architecture (`src/subconscious/stream_orchestrator.py`):** `SubconsciousStreamOrchestrator` executes uniformly across model tiers via `POST /api/v1/memory/generate` (`subconscious=true` default) and SSE `POST /api/v1/memory/generate/stream`:
   - **Tier 1 (White-Box HuggingFace, `src/intrinsic/runtime.py`):** Stepwise `DynamicCache` decoding (`stream_hf_subconscious` / `generate_hf_subconscious`) supporting monotonic incremental `explicit_cue` KV prefill and `<1 ms` zero-token `latent_steering` + `logit_bias` hot-swaps (`ActiveSteeringState.hot_swap`).
   - **Tier 2 (Open-Weights Inference Servers — vLLM / SGLang / llama.cpp / OpenAI-compatible):** Prefix-cached `/v1/completions` pause-inject-resume preserving mid-`<think>` reasoning continuity across `<memory_context origin="model_summary" allows_policy_expansion="false">` delimited `[Recalled: ...]` injections (enforcing single-role slot provenance).
   - **Tier 3 (Cloud Chat APIs — OpenAI / Anthropic / Gemini):** Non-disruptive `side_channel_only` SSE `subconscious_recall` telemetry events.

---

## Default Mode Network: Theory-of-Mind vs. Autonomous Idle REM

CML separates **two complementary Default Mode Network subsystems** corresponding to active social/self modeling versus wakeful-rest mind-wandering:

1. **Read/Write-Time mPFC/TPJ Theory-of-Mind & Conway Tier-3 Conceptual-Self (`src/memory/dmn.py`):**
   - `DMNTheoryOfMind` and `PersistentDMNStore` (gated by `FEATURES__DMN_THEORY_OF_MIND_ENABLED=true`) maintain persistent per-speaker `ConceptualSelfProfile` representations (core values, recurring stressors, identity traits, communication style) distilled during windowed micro-sleep and read-time mentalizing, surfacing `## DMN Self-Profiles & Theory-of-Mind` in `MemoryPacketBuilder`.
2. **Autonomous Idle Default Mode Network & 3-Stage Artificial REM Sleep (`src/dmn/`, `2026-12-15`, gated by `FEATURES__DMN_IDLE_ENABLED=true` & `DMN__*`):**
   - **Opportunistic Resource & Salience Preemption (`src/dmn/resource_probe.py`, `src/dmn/activity_tracker.py`):** `ResourceProbe` enforces zero-dependency host `/proc/meminfo` (`MemAvailable >= 4096 MiB` fail-closed), `/proc/loadavg`, 2-sample `pynvml`/async `nvidia-smi` GPU SM utilization (`<= 15.0%` without gating on vLLM pre-allocated VRAM, circuit-breaking cleanly on CPU/cloud nodes), and a `300 ms` localhost `/metrics` queue check (`vllm:num_requests_running == 0`, `waiting == 0`). `SalienceActivityTracker` + `SaliencePreemptionToken` model the biological Salience Network switch per tenant (`idle_quiet_seconds=300`, `in_flight_count` excluding passive `/dmn/status`, `/dmn/drives`, and `/dmn/outreach/stream` SSE listeners), immediately cancelling in-flight DMN LLM/HTTP work on foreground arrival without advancing `last_explored_seq`.
   - **70/20/10 Bipartite Mind-Wandering & Anti-Apophenia (`src/dmn/mind_wanderer.py`):** `BipartiteMemorySampler` pairs high-salience recent episodes against distant older episodes, Neocortical `SemanticFact`s, and `HyperedgeEngram`s (`70%` Goldilocks cosine `0.12..0.48`, `20%` 2-hop non-hub entity bridge, `10%` uniform-random serendipity + sparse-store cross-session backfill), skipping with `0` LLM calls when `write_seq <= last_explored_seq` and deduplicating via `dmn_sampled_pairs`. `DMNMindWanderer` runs null-first batched JSON synthesis (`max_pairs_per_cycle=6`, `max_llm_calls_per_cycle=4`, `max_tokens_per_hour=20000`), and `AntiApopheniaValidator` enforces verbatim quote-containment, circular-cue rejection, and quarantined `contradiction_candidate` filing (never mutating authoritative facts).
   - **Dual-Payload Prospective Triggers & Proactive Outreach (`src/dmn/prospective_queue.py`):** `DMNProspectiveStore` stores `prospective_dmn:*` triggers that embed `condition_cue` (`X`) and index `PROSPECTIVE_CUE` entities while surfacing `insight_summary` (`Y`) across `TenantResonanceIndex` (`[Recalled: Prospective insight: ...]`), `MemoryRetriever` (reserved prospective slot pool), and `MemoryPacketBuilder` (`## Prospective Insights (Inferred)`), consumed atomically via SQL compare-and-swap (`armed -> surfaced -> consumed`). `ProactiveOutreachDispatcher` manages deduplicated high-urgency alerts (`ack`, `dismiss` with `48h` cooldown, `snooze`), live SSE fan-out, and SSRF-hardened + `X-CML-Signature` HMAC-SHA256 webhook delivery.
   - **3-Stage Artificial REM Chaining & Evidence Pinning (`src/dmn/worker.py`, `src/forgetting/executor.py`, `src/forgetting/worker.py`):** `DMNWorker` chains **Stage 1** (`WindowedMicroSleepConsolidator` + `ConsolidationWorker` SWR links) → **Stage 2** (`DMNMindWanderer`) → **Stage 3** (`ForgettingWorker` + `ForgettingExecutor`, pinning episodes referenced by active `semantic_facts`, `hyperedge_engrams`, `dmn_prospective_triggers`, or pending `dmn_outreach_queue` across `COMPRESS`, `SILENCE`, `ARCHIVE`, and `DELETE`).
   - **Homeostatic Drives — Allostatic Internal Motivation Control Plane (`src/dmn/homeostasis.py`, `2026-12-16`, gated by `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED=true` & `DMN__DRIVES_ENABLED=true`):** `HomeostaticDriveController` integrates with `DMNWorker`, `DMNStoreAdapter`, `ProactiveOutreachDispatcher`, and `MemoryOrchestrator` to maintain four continuous `[0.0, 1.0]` scalar drives (`HomeostaticDriveState`) per `(tenant_id, namespace)`:
     1. **`epistemic_uncertainty`**: Increases on negative Dopaminergic RPE (`feedback()` with `rpe_delta <= -0.05` / `labile=True` memories), CA1 `RealityMonitor` `CONTRADICTION_JOURNAL` entries, and pending `dmn_contradiction:*` records; decays lazily (`24h` half-life, `DMN__EPISTEMIC_DECAY_HALF_LIFE_SECONDS=86400.0`); relieved by the targeted **`epistemic_verification`** effector (cross-checking conflicts, arming clarifying-question prospective triggers, conditional outreach, and `addressed_conflict_ids` habituation).
     2. **`unconsolidated_load` *(Sleep Pressure)***: Scales deterministically with `(write_seq - last_consolidated_seq) / unconsolidated_full_load_episodes` (`DMN__UNCONSOLIDATED_FULL_LOAD_EPISODES=16`) + `ConsolidationDebtLedger` backlog; relieved by the **`sleep_consolidation`** effector (Stage-1 REM consolidation + Stage-3 evidence-pinned forgetting while preserving `dmn_state.last_explored_seq` so Stage-2 Bipartite Mind-Wandering is never starved).
     3. **`goal_urgency`**: Driven by open goals/obligations (`WorkingMemoryManager.active_goals`, Neocortical `FactCategory.GOAL`, `[Goal]` / `unfinished_task` records, `ObligationClosureLedger`), drifting upward analytically over wall-clock time (`1h` rise half-life, `DMN__GOAL_URGENCY_RISE_HALF_LIFE_SECONDS=3600.0`) strictly for *unprepared* goals (`prepared_goal_watermarks[goal_hash] < write_seq`, keyed by `compute_goal_hash`, vacation-safe across multi-week idle periods); relieved by the **`goal_preparation`** effector (side-effect-free `record_access=False` goal retrieval, `[ENGRAM:...]` `<synaptic_memory_kv_prefix>` pre-warming in `SynapticKVManager` + `TenantResonanceRegistry`, and prospective next-step reminder trigger).
     4. **`social_inhibition` *(Continuous Inhibitory Gate)***: Foreground write-focus bumps are capped at `<= 0.35` so normal chatting never mimics annoyance; rises uncapped on proactive outreach (`+0.25`), `snooze` (`+0.40`), and `dismiss` (`+0.65`); drops `-0.30` on `ack` / positive RPE and decays passively (`2h` half-life, `DMN__SOCIAL_INHIBITION_HALF_LIFE_SECONDS=7200.0`, `0` idle DB write churn). Never blocks internal effectors; continuously scales `effective_outreach_min_confidence` and daily cap, and hard-suppresses outward alerts when `>= 0.85` (`DMN__SOCIAL_INHIBITION_SUPPRESS_THRESHOLD=0.85`).
   - **Two-Tier `DMNWorker.poll_once()` Scheduling:** **Tier A (Homeostatic Reflex)** fires after `>= 30s` quiet (`DMN__DRIVE_MIN_QUIET_SECONDS=30.0`) when an excitatory drive reaches `>= 0.65` (`DMN__DRIVE_ACTIVATION_THRESHOLD=0.65`, hysteresis satiation `0.25`, cooldown `45.0s`) and `ResourceProbe.eligible` is true, dispatching targeted `sleep_consolidation`, `epistemic_verification`, or `goal_preparation`; **Tier B (Deep Idle Mind-Wandering)** fires after `>= 300s` quiet (`DMN__IDLE_QUIET_SECONDS=300.0`) to execute `full_rem_cycle` (Stage 1 + Stage 2 Bipartite Synthesis + Stage 3).
   - **Persistence (`migrations/versions/005_dmn_mind_wandering_outreach.py`, `migrations/versions/006_dmn_homeostatic_drives.py` & Embedded SQLite WAL Parity):** Adds 6 tables across PostgreSQL and SQLite (`dmn_state`, `dmn_sampled_pairs`, `dmn_prospective_triggers`, `dmn_outreach_queue`, `dmn_worker_leases`, and `dmn_drives` via `DMNDrivesModel` in migration `006`, `down_revision = "005"`).

---

## v3.4+ Frontier & Round-8 Mechanisms (137 Graduated Capabilities)

Last verified: **2026-12-15** (`65` Rounds 1–7 + `66` `v3.4+` Frontier Waves 1–6 + `6` `v3.4` Round 8 = **`137` graduated mechanisms**, `0` deferred backlog items, **`58 / 58` (`1.0000`)** across `Tracks 1–12` in [`evaluation/results/v34_round8_2026-12-15_ab_summary.json`](../evaluation/results/v34_round8_2026-12-15_ab_summary.json)).

1. **Retrieval & Observability (`src/retrieval/`):**
   - `recall_floors.py` (`PerRouteRecallEvaluator`, `CanaryProbeMonitor`) enforces per-route recall floors with canary probes so silent loss is never averaged away.
   - `span_verification.py` (`EvidenceSpanStore`, `EvidenceSpanBinding`) binds `"verified"` memories to resolvable evidence spans.
   - `recall_receipt_drift.py` (`RecallReceiptDriftLedger`) detects passive identity/ranking drift across consecutive recalls of the same query family.
   - `pipeline_verdict_expiry.py` (`PipelineVersionedVerdictStore`) expires verdicts across pipeline versions and triggers re-baselining probes.
   - `index_drift_attestation.py` (`IndexDriftAuditor`) verifies pointer-to-store digests beyond fetch-time minting.
   - `shadow_budget_diff.py` (`ShadowRetrievalBudgetDiffer`) runs scheduled context-ablation budget diffs.
   - `topology_serializer.py` (`TopologyPreservingSerializer`, `evaluate_topology_2x2_ablation`) cluster-compresses graph-shaped recall before context linearization.
   - `disclosure_budget.py` (`DisclosureBudgetAuditor`) accounts for store-vs-window disclosure divergence and attribute-specific probe audits.
2. **Micro-Sleep Consolidation & Epistemic Integrity (`src/consolidation/`):**
   - **Freshness, Causality & Verification:** `freshness_qualifiers.py` (`FreshnessConsolidationDecayer`), `causal_anchors.py` (`CausalAnchorStore`), `verification_scheduler.py` (`BudgetedVerificationScheduler`), `provenance_trust_floor.py` (`mint_fetch_provenance`, `validate_downgrade_only_propagation`, `RecheckDemotionTracker`), `caring_subject_fidelity.py` (`evaluate_caring_subject_fidelity`), and `obligation_closure.py` (`ObligationClosureLedger`).
   - **Fences, Leases & Atomic Commits:** `generation_fence.py` (`ConsolidationGenerationFence`), `worker_lease.py` (`ConsolidationWorkerLeaseRegistry`), `intent_write_fence.py` (`IntentScopedWriteFence`), `atomic_pair_commit.py` (`AtomicPairCommitGate`), `liveness_expiry.py` (`StreamLivenessMonitor`), and `condition_attestation_chains.py` (`ConditionAttestationChain`).
   - **Provenance, Scopes & Quorum:** `link_provenance.py` (`LinkProvenanceChain`), `scoped_aggregates.py` (`verify_compaction_aggregate_preservation`, `evaluate_aggregate_scope_match`), `independence_quorum.py` (`compute_independent_quorum`), `correction_substrate.py` (`CorrectionEventSubstrate`), `recurrence_adjudicator.py` (`ContradictionRecurrenceAdjudicator`), `condition_read_guards.py` (`ConditionCarryingGuard`, `PromotionPortabilityTester`), `intent_fidelity_anchor.py` (`IntentFidelityAuditor`, `IntentFidelityAnchor`, `batch_rewritten_question_rate` — linear `O(N)` metric/entity/scope substitution and hesitation-erasure guard preserving `original_query_verbatim`), `asymmetric_audit_baseline.py` (`AsymmetricAuditBaseline`, `BaselineClaimRecord`, `RewriteConstraintAuditVerdict` — immutable ingestion claim ledger preventing score-improving rewrites from dropping constraints without `operator_authorized=True`), and `compaction_provenance.py` (`CompactionProvenanceLedger`, `CompactionPassReceipt`, `DropTombstone`, `filter_eligible_sources`, `COMPACTION_RECEIPT_EXEMPT_TAG`, `CompactionProvenanceError` — HMAC-SHA256 signed pass receipts, drop tombstones, receipt exemption across passes, and fail-closed conservation).
   - **Health Audits, Seek Tables & Survival Drills:** `debt_ledger.py` (`ConsolidationDebtLedger`), `compaction_guard_drills.py` (`CompactionSurvivalDrillRunner`), `hold_survival_drill.py` (`HoldSurvivalDrillHarness`), `compaction_release_drill.py` (`CompactionAwareReleaseDrill`), `continuity_sander_audit.py` (`AppendOnlyRawEpisodeLog`, `ContinuityFabricationAuditor`), `ledger_recall_divergence.py` (`LedgerRecallDivergenceAuditor`), `reconciliation_quarantine.py` (`ReconciliationQuarantineManager`), `context_bank_rot_audit.py` (`ContextBankRotAuditor`), `omission_ledger.py` (`OmissionLedger`), `compacted_log_seek_table.py` (`CompactedLogSeekTable`), `tail_retention_telemetry.py` (`TailWeightedRetentionTelemetry`), and `strike_test_provenance.py` (`StrikeTestAuditor`).
3. **Active Forgetting & Concurrency (`src/forgetting/`):**
   - `regrowth_ledger.py` (`WriteRegrowthLedger`) diffs every write to detect deletion regrowth; `invalidation_fence.py` (`InvalidationFence`, `InvalidationFenceRefusalError`) refuses stale `write_generation` / `plan_generation` writes at the commit sink (wired into `MemoryOrchestrator`, `SemanticFactStore`, `SQLiteFactStore`, and `SQLiteGraphStore`); `delete_generation_barrier.py` (`DeleteGenerationBarrier`) revalidates in-flight retrievals against delete commit generations; `late_replay_guard.py` (`TombstoneLateReplayGuard`) bounds dedup windows to live tombstones; `rollback_boundaries.py` (`ExternalTombstoneJournal`, `DataLifecycleRollbackCoordinator`, `StoreNotReconciledError`) persists deletion tombstones outside snapshot restore domains, fails closed until replayed before read opening, and quarantines bad-window/custody-transferred suspect writes; `structured_falsifiers.py` (`StructuredFalsifier`, `evaluate_metadata_falsifier`) attaches TTL'd falsifier queries; `prune_falsification.py` (`PrunePolicyFalsificationLedger`) tracks tombstone near-hits; `rule_version_ledger.py` (`RuleVersionLedger`) pins rule versions on graded rows; and `reuse_horizon.py` (`ReuseHorizonEstimator`) triggers eviction by measured reuse horizon.
4. **Hippocampal Encoding, Privacy & Cortical Hypergraph (`src/memory/hippocampal/`, `src/memory/neocortical/`):**
   - `revision_pointers.py` (`SourceRevisionRegistry`), `clock_provenance.py` (`ClockAnchor`, `compute_scoped_interval`, `audit_clock_anchors`), `identity_drift.py` (`IdentityDriftTracker`), `witness_tokens.py` (`AgentWitnessSigner`, `WitnessTokenVerifier`), `privacy_gate.py` (`PreAppendPrivacyGate`, `scan_sensitive_spans_linear`, `AppendBatchPrivacyAudit`), `decoder_diversity.py` (`DualDecoderIntegrityChecker`), `agreement_provenance.py` (`AgreementConfirmationGate`, `ProvenanceBoundAgreement`), `appraisal_priors.py` (`AppraisalImportanceEstimator`), `positive_attribution.py` (`PositiveAttributionLedger`, `ATTRIBUTION_*` positive statuses never inferred from `None`, `DeployWindowSpec`, `StampWindowDisagreement`, append-only overturns, and `ATTRIBUTION_SUSPECT_PROPAGATED` lineage inheritance), and `cohort_aggregates.py` (`CohortAggregateEngine`).
5. **ActiveCML Intrinsic & `py-cml` SDK (`src/intrinsic/`, `packages/py-cml/`):**
   - `execution_manifest.py` (`ExecutionManifest`, `ManifestForkedVerdictCache`), `guard_telemetry.py` (`GuardCheckTelemetry`), `premise_ledger.py` (`PremiseLedger`), `selector_receipts.py` (`SelectorReceiptLedger`), `receipt_trust_boundaries.py` (`ReceiptTrustBoundaryLedger`), `format_version_fence.py` (`FormatVersionFence`, `IncompatibleFormatWriteError`), `coverage_proof_events.py` (`CoverageDeclaredProofLedger`), `dependency_slice_ledger.py` (`DependencySliceLedger`), `external_anchor_provenance.py` (`ExternalAnchorRegistry`), `cml.failure_codes` (`OpFailureCode`, `classify_failure_code`, `FailureCodeRollup`, `CMLError.to_diagnostic_dict()`), `cml.eval.model_swap_continuity` (`ModelSwapContinuityBenchmark`, `SharedMemorySubstrate`), and `cml.eval.paired_control_calibration` (`PairedControlCalibrationHarness`, `compute_ece`, `compute_mean_brier`, `gate_mitigation`).

---

## Module-Mapping Tables

### `src/memory/` — Sensory, Working, Hippocampal, Neocortical & Whole-Brain Subsystems

| Biological Mechanism | Code Component | Module Path |
| :--- | :--- | :--- |
| Whole-brain coordinator | `MemoryOrchestrator`, write pipeline helpers | `src/memory/orchestrator.py`, `src/memory/_write_pipeline.py` |
| Perirhinal multimodal cortex | `PerirhinalSensoryEncoder` (`media=` visual/sensory descriptor binding) | `src/memory/sensory/perirhinal.py` |
| Read-Write Executive Working Memory | `WorkingMemoryManager`, `BoundedStateMap`, working memory models | `src/memory/working/manager.py`, `src/memory/working/models.py` |
| Semantic chunking | `SemchunkChunker` (Hugging Face tokenizer) | `src/memory/working/chunker.py` |
| CREB/Npas4 write allocation | `WriteGate.evaluate()`, `WriteGateConfig` (`+0.2` constraint boost) | `src/memory/hippocampal/write_gate.py` |
| PII redaction | `PIIRedactor` (typed span redaction pre-storage) | `src/memory/hippocampal/redactor.py` |
| Hippocampal one-shot episodic store | `HippocampalStore.encode_batch()` | `src/memory/hippocampal/store.py` |
| Neocortical schema & cognitive axes | `FactSchema`, `FactCategory` (`GOAL`, `STATE`, `VALUE`, `CAUSAL`, `POLICY`) | `src/memory/neocortical/schemas.py` |
| Bipartite Cortical Hypergraph | `CorticalHypergraphEngine` (N-ary `HyperedgeEngram`, `<5ms` PPR) | `src/memory/neocortical/hypergraph.py` |
| Amygdala somatic markers | `SomaticMarkerTagger` (valence/arousal, flashbulb decay modulation) | `src/memory/somatic.py` |
| Rostral PFC (`BA10`) prospective memory | `ProspectiveMemoryEngine` (causal/goal/value intention triggers) | `src/memory/prospective.py` |
| Default Mode Network (Conway Tier-3 Self) | `DMNTheoryOfMind`, `PersistentDMNStore` (`ConceptualSelfProfile`) | `src/memory/dmn.py` |
| LC-NE & ACh neuromodulatory gain | `NeuromodulatoryController` (novelty mode gate + surprise gain) | `src/memory/neuromodulation.py` |
| Basal Ganglia procedural memory | `ProceduralMemoryEngine` (`ProceduralSkill` compilation, `:contra:` contradiction-pair filing via `upsert_skill(..., event_ref=...)`, `retrieve_skills()` adjacent serving, `origin_episode_ids`/`origin_unverified` + `propagate_tombstones()` `0.5x` demotion, pitfalls) | `src/memory/procedural.py` |
| Neocortical semantic fact store | `SemanticFactStore` (`scope:*` `relation:scoped_parallel`, `axis:*` `relation:composes`, `retirement:time_expired`/`time_warranted`/`contradiction`, `get_fact(..., scope=...)`, `InvalidationFence`) | `src/memory/neocortical/fact_store.py` |
| Hippocampal privacy, diversity & provenance | `PreAppendPrivacyGate` (`scan_sensitive_spans_linear`), `DualDecoderIntegrityChecker`, `AgentWitnessSigner`/`WitnessTokenVerifier`, `SourceRevisionRegistry`, `ClockAnchor`/`audit_clock_anchors`, `IdentityDriftTracker`, `AgreementConfirmationGate`, `AppraisalImportanceEstimator`, `PositiveAttributionLedger` | `src/memory/hippocampal/{privacy_gate,decoder_diversity,witness_tokens,revision_pointers,clock_provenance,identity_drift,agreement_provenance,appraisal_priors,positive_attribution}.py` |
| Cortical cohort aggregates | `CohortAggregateEngine` (`CohortObservation`, `CohortAggregate`) | `src/memory/neocortical/cohort_aggregates.py` |

### `src/retrieval/` — 4-Pathway Ecphory, Reranking, Grounding & Preplay

| Biological Mechanism | Code Component | Module Path |
| :--- | :--- | :--- |
| Query classification & planning | `QueryClassifier`, `RetrievalPlanner` | `src/retrieval/classifier.py`, `src/retrieval/planner.py` |
| 4-Pathway hybrid ecphory & `fast_mode` | `MemoryRetriever` (Dense + BM25 + PPR + Proustian Cues + reserved `prospective_dmn` slot pool, `superseded_by_id` retrieval windowing, `record_access` isolation, `pathway_diagnostics`, `exclusion_summary`, `completeness_manifest`, `_stamp_in_batch_addressability`, `include_pending`) | `src/retrieval/memory_retriever.py` |
| System-1 associative adapter | `AssociativeResidualAdapter` (low-rank residual + Proustian bridges + tombstone cache invalidation) | `src/retrieval/associative_adapter.py` |
| Cognitive HyDE & Stage-2 grounding | `HyDEGenerator`, `evaluate_candidates_and_grounding()` | `src/retrieval/hyde.py` |
| Prefrontal Cross-Encoder | `CrossEncoderScorer` (CUDA FP16 / `265ms` INT8 CPU reranking) | `src/retrieval/cross_encoder.py` |
| CLS slot allocation & ACC loop | `MemoryReranker` (co-activation resonance, CLS slots, `multiple_trace_epistemic_shield`, `simulated_intent`/`expired_intention`, pin/volatility/silence/depth decay, `unscoped_negative`, `attention_delta`, `cost_stripped`, echo/rule-of-three caps, ACC 2-hop) | `src/retrieval/reranker.py` |
| CA1 comparator & OFC reality monitor | `CA1RealityMonitor`, `CONTRADICTION_JOURNAL` (`deque(maxlen=256)`), `get_contradiction_journal_coverage()` (`last_eviction_ts`), `attest_audit_window()`, `verify_window_attestation()` | `src/retrieval/reality_monitor.py` |
| Hippocampal Time Cells (read side) | `HippocampalTimeCellEngine` (calendar deltas & timeline block) | `src/retrieval/temporal_engine.py` |
| Hippocampal forward preplay | `HippocampalPreplaySimulator` (`POST /memory/simulate`) | `src/retrieval/preplay.py` |
| Packet assembly & explainability | `MemoryPacketBuilder` (`[Scope: ...]`, `## Prospective Insights (Inferred)`, `compute_structural_precedence`, `precedence_drift`, `slot_provenance`, `correction_provenance`, `unaudited_stale`, `_resolve_in_batch_supersession()`, `prefix_stable=True` / `stable_prefix_hash`, `get_serve_status_marker()`, `evaluate_commit_status()`, `evaluate_verification_pin()`, `extract_typed_constraints()`, `enforce_mandatory_constraints(..., resource_scope=...)`, `arbitrate_register_vs_summary()`), `explain`, `augmenters`, `graph_expansion` | `src/retrieval/packet_builder.py`, `src/retrieval/augmenters.py`, `src/retrieval/explain.py`, `src/retrieval/graph_expansion.py` |
| v3.4+ retrieval observability & topology | `PerRouteRecallEvaluator`/`CanaryProbeMonitor`, `EvidenceSpanStore`, `RecallReceiptDriftLedger`, `PipelineVersionedVerdictStore`, `IndexDriftAuditor`, `ShadowRetrievalBudgetDiffer`, `TopologyPreservingSerializer`, `DisclosureBudgetAuditor` | `src/retrieval/{recall_floors,span_verification,recall_receipt_drift,pipeline_verdict_expiry,index_drift_attestation,shadow_budget_diff,topology_serializer,disclosure_budget}.py` |

### `src/consolidation/` — Windowed Micro-Sleep, Epistemic Fidelity & SWR Replay

| Biological Mechanism | Code Component | Module Path |
| :--- | :--- | :--- |
| Epistemic & deontic compaction shield | `evaluate_compaction_fidelity()` (`modality_inversions`, `modality_hardening`, `hint_degradations`, `dropped_choice_sets`, `choice_sets_preserved`, `laundered_trace_to_result`, `averaged_contradiction_pairs`, `promoted_scoped_overrides`, `synthesized_collapsed_numbers`/`per_source_measurement`, `dropped_search_radius`, `conflated_parameters`/`conflation_stubs`, `cost_anchors`/`cost_stripped`, `claim_pointers`), `resolve_scoped_binding()`, `verify_claim_addressability()`, `normalize_write_provenance_metadata()`, `detect_attempt_identity_collisions()`, `classify_deontic_modality()` | `src/consolidation/epistemic_fidelity.py` |
| Windowed Micro-Sleep Consolidation | `WindowedMicroSleepConsolidator` (namespace-isolated CRC32 windows, `_is_pending_record` commit/ACK guard, SQLite cache, `CONFLICT:ATTEMPT_IDENTITY`, coref facts, hyperedges, Proustian cues, Conway Tier-2/3) | `src/consolidation/windowed_consolidator.py` |
| Salience-weighted SWR replay | `EpisodeSampler`, `ConsolidationWorker` (`swr_links_induced`) | `src/consolidation/sampler.py`, `src/consolidation/worker.py` |
| Semantic clustering & migration | `SemanticClusterer`, `GistExtractor`, `ConsolidationMigrator` | `src/consolidation/` |
| v3.4+ consolidation integrity, fences & audits | `FreshnessConsolidationDecayer`, `CausalAnchorStore`, `BudgetedVerificationScheduler`, `ConsolidationGenerationFence`, `LinkProvenanceChain`, `verify_compaction_aggregate_preservation`, `ConsolidationDebtLedger`, `CompactionSurvivalDrillRunner`, `HoldSurvivalDrillHarness`, `compute_independent_quorum`, `CompactionAwareReleaseDrill`, `ConsolidationWorkerLeaseRegistry`, `IntentScopedWriteFence`, `mint_fetch_provenance`/`RecheckDemotionTracker`, `AtomicPairCommitGate`, `CorrectionEventSubstrate`, `ContinuityFabricationAuditor`, `evaluate_caring_subject_fidelity`, `ObligationClosureLedger`, `StreamLivenessMonitor`, `ContradictionRecurrenceAdjudicator`, `LedgerRecallDivergenceAuditor`, `ReconciliationQuarantineManager`, `ContextBankRotAuditor`, `OmissionLedger`, `CompactedLogSeekTable`, `TailWeightedRetentionTelemetry`, `ConditionCarryingGuard`, `StrikeTestAuditor`, `ConditionAttestationChain`, `IntentFidelityAuditor`, `AsymmetricAuditBaseline`, `CompactionProvenanceLedger` | `src/consolidation/{freshness_qualifiers,causal_anchors,verification_scheduler,generation_fence,link_provenance,scoped_aggregates,debt_ledger,compaction_guard_drills,hold_survival_drill,independence_quorum,compaction_release_drill,worker_lease,intent_write_fence,provenance_trust_floor,atomic_pair_commit,correction_substrate,continuity_sander_audit,caring_subject_fidelity,obligation_closure,liveness_expiry,recurrence_adjudicator,ledger_recall_divergence,reconciliation_quarantine,context_bank_rot_audit,omission_ledger,compacted_log_seek_table,tail_retention_telemetry,condition_read_guards,strike_test_provenance,condition_attestation_chains,intent_fidelity_anchor,asymmetric_audit_baseline,compaction_provenance}.py` |

### `src/reconsolidation/` — Labile State, AGM Revision & Dopaminergic RPE

| Biological Mechanism | Code Component | Module Path |
| :--- | :--- | :--- |
| Labile state & conflict detection | `LabileStateTracker`, `ConflictDetector` | `src/reconsolidation/` |
| Bi-temporal AGM belief revision | `BeliefRevisionEngine` (`REINFORCE`, `TIME_SLICE`, `MERGE`, `ADD_HYPOTHESIS`), `ReconsolidationService` | `src/reconsolidation/` |
| VTA Dopaminergic RPE | `DopamineRPEEngine` (`POST /memory/feedback`, `` `δ = r - V` ``, `|rpe_delta| >= 0.35` `anomaly_lane` protection) | `src/reconsolidation/dopamine_rpe.py` |

### `src/forgetting/` — Rac1/Cofilin Synaptic Pruning & Tombstone Propagation

| Biological Mechanism | Code Component | Module Path |
| :--- | :--- | :--- |
| 6-factor relevance scoring | `ForgettingScorer`, `ScorerConfig.type_bonuses`, `_PROTECTED_TYPES`, `attention_delta` demotion, `anomaly_lane` exemption | `src/forgetting/scorer.py` |
| Proactive/retroactive interference | `InterferenceDetector` | `src/forgetting/interference.py` |
| Five pruning actions, receipts & executor | `Keep` / `Decay` / `Silence` / `Compress` / `Delete`, `ForgettingResult.eviction_receipts`, `skipped_uncovered`, `verify_destruction_coverage()`, cross-store evidence pinning (`semantic_facts`, `hyperedge_engrams`, `dmn_prospective_triggers`, `dmn_outreach_queue`), `ForgettingExecutor`, `ForgettingWorker` | `src/forgetting/actions.py`, `src/forgetting/executor.py`, `src/forgetting/worker.py` |
| v3.4+ concurrency fences, falsifiers, regrowth & rollback | `WriteRegrowthLedger`, `InvalidationFence`/`InvalidationFenceRefusalError`, `TombstoneLateReplayGuard`, `StructuredFalsifier`/`evaluate_metadata_falsifier`, `PrunePolicyFalsificationLedger`, `RuleVersionLedger`, `ReuseHorizonEstimator`, `DeleteGenerationBarrier`, `ExternalTombstoneJournal`/`DataLifecycleRollbackCoordinator` | `src/forgetting/{regrowth_ledger,invalidation_fence,late_replay_guard,structured_falsifiers,prune_falsification,rule_version_ledger,reuse_horizon,delete_generation_barrier,rollback_boundaries}.py` |

### `src/dmn/`, `src/storage/`, `src/extraction/`, `src/core/` & `src/intrinsic/`

| Subsystem | Code Component | Module Path |
| :--- | :--- | :--- |
| Idle Default Mode Network (`src/dmn/`) | `ResourceProbe` (`/proc/meminfo`, `/proc/loadavg`, `pynvml`/`nvidia-smi`, `/metrics`), `SalienceActivityTracker` & `SaliencePreemptionToken`, `HomeostaticDriveController` / `HomeostaticDriveState` / `compute_goal_hash` (4 scalar drives + Tier-A targeted effectors `sleep_consolidation` / `epistemic_verification` / `goal_preparation`), `BipartiteMemorySampler` (`70/20/10`), `DMNMindWanderer`, `AntiApopheniaValidator`, `DMNProspectiveStore` / `DMNStoreAdapter` (`prospective_dmn:*` atomic CAS), `ProactiveOutreachDispatcher` (SSE + SSRF-hardened HMAC-SHA256 webhooks), `DMNWorker` (two-tier `poll_once()` + 3-stage REM chaining) | `src/dmn/{homeostasis,resource_probe,activity_tracker,mind_wanderer,prospective_queue,worker}.py` |
| PostgreSQL (`pgvector` + `tsvector` GIN) | `PostgresMemoryStore` (`sparse_lexical_search`, `propagate_tombstones`, `normalize_write_provenance_metadata`, `expected_version` CAS, `supersession_key` caveat retirement, `superseded_by_id` linking, HNSW `iterative_scan`, `004_multivariate_tenant_stats`, `005_dmn_mind_wandering_outreach`, `006_dmn_homeostatic_drives` / `DMNDrivesModel`) | `src/storage/postgres.py`, `migrations/versions/{005_dmn_mind_wandering_outreach,006_dmn_homeostatic_drives}.py` |
| Neo4j cortical graph | `Neo4jGraphStore` (`personalized_pagerank`, `get_entity_facts_batch`) | `src/storage/neo4j.py` |
| Embedded SQLite parity & SDK (`py-cml`) | `SQLiteMemoryStore` (`FTS5` `bm25()`, composite `(tenant_id, content_hash, status)` / `(tenant_id, key, status)` indexes, `expected_version` CAS, `supersession_key` caveat retirement, `superseded_by_id` linking, `swap_clause` anti-resurrection, `(logical_id, attempt_id)` isolation, `increment_access_counts()`, `propagate_tombstones`, WAL parity for all 6 DMN tables including `dmn_drives`), `SQLiteFactStore` (`scope:*`, `axis:*`, `retirement:*`, `get_fact(..., scope=...)`, `invalidation_fence`), `SQLiteGraphStore` (`invalidation_fence`), `enforce_slot_provenance`/`diff_slot_permissions`, `export_memories_async`/`import_memories_async` 2-pass tombstones, `OpFailureCode`/`classify_failure_code`/`FailureCodeRollup`, `ModelSwapContinuityBenchmark`, `PairedControlCalibrationHarness` | `packages/py-cml/src/cml/storage/sqlite_store.py`, `packages/py-cml/src/cml/storage/sqlite_neocortical.py`, `packages/py-cml/src/cml/integrations/slot_provenance.py`, `packages/py-cml/src/cml/embedded_utils.py`, `packages/py-cml/src/cml/failure_codes.py`, `packages/py-cml/src/cml/eval/model_swap_continuity.py`, `packages/py-cml/src/cml/eval/paired_control_calibration.py` |
| Extraction, scopes & Time Cell anchoring | `UnifiedWritePathExtractor`, `ConstraintExtractor` (`extract_activation`, `constraint_fact_key`, predicate-bounded supersession), `temporal_resolver.py` (`TemporalGranularity`) | `src/extraction/unified_write_extractor.py`, `src/extraction/constraint_extractor.py`, `src/extraction/temporal_resolver.py` |
| Subcortical System 1 & Core Types | `LayaSystem1Engine`, `MemoryType`, `Settings`, `SubconsciousSettings`, `DMNSettings` | `src/core/laya_system1.py`, `src/core/enums.py`, `src/core/config.py` |
| ActiveCML Intrinsic Memory | `IntrinsicController`, `IntrinsicModelRuntime` (`calibrate_both_projectors`, `stream_hf_subconscious`, `generate_hf_subconscious`), `ModelProfileRegistry`, `TokenizerRegistry`, `CrossSpaceProjector`, `HiddenStatePooler`, `HiddenToEmbeddingProjector`, `ActiveSteeringState`, `KNNMemoryLogitsProcessor`, `SynapticKVInjector`, `MultiTenantLoRALinear`, `TieredIntrinsicStore`, `ExecutionManifest`/`ManifestForkedVerdictCache`, `GuardCheckTelemetry`, `PremiseLedger`, `SelectorReceiptLedger`, `ReceiptTrustBoundaryLedger`, `FormatVersionFence`, `CoverageDeclaredProofLedger`, `DependencySliceLedger`, `ExternalAnchorRegistry` | `src/intrinsic/controller.py`, `src/intrinsic/runtime.py`, `src/intrinsic/model_profiles.py`, `src/intrinsic/logit_interface.py`, `src/intrinsic/activation_hooks.py`, `src/intrinsic/prefix_synaptic.py`, `src/intrinsic/lora_trainer.py`, `src/intrinsic/lora_router.py`, `src/intrinsic/tiered_store.py`, `src/intrinsic/{execution_manifest,guard_telemetry,premise_ledger,selector_receipts,receipt_trust_boundaries,format_version_fence,coverage_proof_events,dependency_slice_ledger,external_anchor_provenance}.py` |
| Continuous Subconscious Recall | `SubconsciousStreamOrchestrator`, `SubconsciousProbeEngine`, `TenantResonanceIndex`, `TenantResonanceRegistry`, `SingleFlightEmbedCoalescer`, `SubconsciousAccumulator`, `DeliveryGate`, `BoundaryDetector`, `FirstPersonCueFormatter`, `SubconsciousSession`, `strip_recalled_tags`, `SubconsciousConfig`, `SUBCONSCIOUS_SYSTEM_CONDITIONING` | `src/subconscious/stream_orchestrator.py`, `src/subconscious/resonance_index.py`, `src/subconscious/accumulator.py`, `src/subconscious/schemas.py` |

---

## Academic References

### Neuroscience Foundations

1. McClelland, J.L., McNaughton, B.L., & O'Reilly, R.C. (1995). ["Why there are complementary learning systems in the hippocampus and neocortex."](https://doi.org/10.1037/0033-295X.102.3.419) *Psychological Review*, 102(3), 419–457.
2. Tulving, E. (1983). *Elements of Episodic Memory*. Oxford University Press.
3. Nader, K., Schafe, G.E., & Le Doux, J.E. (2000). ["Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval."](https://doi.org/10.1038/35021052) *Nature*, 406(6797), 722–726.
4. Shuai, Y., et al. (2010). ["Forgetting is regulated through Rac activity in Drosophila."](https://doi.org/10.1016/j.cell.2009.12.044) *Cell*, 140(4), 579–589.
5. Han, J.H., et al. (2007). ["Neuronal competition and selection during memory formation."](https://doi.org/10.1126/science.1139438) *Science*, 316(5823), 457–460.
6. Miller, G.A. (1956). ["The magical number seven, plus or minus two."](https://doi.org/10.1037/h0043158) *Psychological Review*, 63(2), 81–97.
7. Bartlett, F.C. (1932). *Remembering: A Study in Experimental and Social Psychology*. Cambridge University Press.
12. Rasch, B., & Born, J. (2013). ["About sleep's role in memory."](https://doi.org/10.1152/physrev.00032.2012) *Physiological Reviews*, 93(2), 681–766.
13. Atkinson, R.C., & Shiffrin, R.M. (1968). "Human memory: A proposed system and its control processes." *Psychology of Learning and Motivation*, 2, 89–195.
15. Conway, M.A., & Pleydell-Pearce, C.W. (2000). ["The construction of autobiographical memories in the self-memory system."](https://doi.org/10.1037/0033-295X.107.2.261) *Psychological Review*, 107(2), 261–288.
16. Eichenbaum, H. (2014). ["Time cells in the hippocampus: a new dimension for mapping memories."](https://doi.org/10.1038/nrn3827) *Nature Reviews Neuroscience*, 15(11), 732–744.
17. Schultz, W., Dayan, P., & Montague, P.R. (1997). ["A neural substrate of prediction and reward."](https://doi.org/10.1126/science.275.5306.1593) *Science*, 275(5306), 1593–1599.
18. Pfeiffer, B.E., & Foster, D.J. (2013). ["Hippocampal place-cell sequences depict future paths to remembered goals."](https://doi.org/10.1038/nature12112) *Nature*, 497(7447), 74–79.
19. Berntsen, D. (2009). *Involuntary Autobiographical Memories: An Introduction to the Unbidden Past*. Cambridge University Press.
20. Hasselmo, M.E. (2006). ["The role of acetylcholine in learning and memory."](https://doi.org/10.1016/j.conb.2006.09.002) *Current Opinion in Neurobiology*, 16(6), 710–715.
21. Aston-Jones, G., & Cohen, J.D. (2005). ["An integrative theory of locus coeruleus-norepinephrine function: adaptive gain and optimal performance."](https://doi.org/10.1146/annurev.neuro.28.061604.135709) *Annual Review of Neuroscience*, 28, 403–450.
22. Murray, E.A., & Bussey, T.J. (1999). ["Perceptual-mnemonic functions of the perirhinal cortex."](https://doi.org/10.1016/S1364-6613(99)01303-0) *Trends in Cognitive Sciences*, 3(4), 142–151.

### AI Memory Frameworks

8. HippoRAG (2024). ["Neurobiologically Inspired Long-Term Memory for Large Language Models."](https://arxiv.org/abs/2405.14831) *arXiv:2405.14831*.
9. Mem0 (2024). ["Mem0: The Memory Layer for AI Applications."](https://github.com/mem0ai/mem0) GitHub.
10. HawkinsDB (2024). ["HawkinsDB: A Thousand Brains Theory inspired Database."](https://github.com/harishsg993010/HawkinsDB) GitHub.
11. Wu, T., et al. (2024). ["From Human Memory to AI Memory: A Survey."](https://arxiv.org/abs/2404.15965) *arXiv:2404.15965*.
14. Li, Y., et al. (2026). ["Locomo-Plus: Beyond-Factual Cognitive Memory Evaluation Framework for LLM Agents."](https://arxiv.org/abs/2602.10715) *arXiv:2602.10715*.
23. Wu, D., et al. (2026). ["LongMemEval-V2: Evaluating Long-Term Agent Memory Toward Experienced Colleagues."](https://arxiv.org/pdf/2605.12493.pdf) *arXiv:2605.12493*.
