<div align="center">

# Cognitive Memory Layer (CML v3.4)

### A Whole-Brain Neuro-Inspired Memory System for AI

*Store. Retrieve. Consolidate. Simulate. Adapt. Forget.*
*From fast hippocampal episodes to cortical hypergraphs, executive working memory, continuous subconscious associative recall, forward preplay, and dopaminergic skill learning.*

<br/>

[![Quick Start](https://img.shields.io/badge/Quick%20Start-5%20min-success?style=for-the-badge&logo=rocket)](#quick-start)
[![Docs](https://img.shields.io/badge/Docs-Full%20API-blue?style=for-the-badge&logo=gitbook)](./docs/usage.md)
[![Tests](https://img.shields.io/badge/Tests-1896-brightgreen?style=for-the-badge&logo=pytest)](./tests/README.md)
[![Version](https://img.shields.io/badge/version-3.4.0-blue?style=for-the-badge)](#)

<br/>

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20tsvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-%2B%20Cortical%20Hypergraph-008CC1?style=flat-square&logo=neo4j&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-FTS5%20Embedded%20Parity-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Cache%2BQueue-DC382D?style=flat-square&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-GPL--3.0-A42E2B?style=flat-square&logo=gnu&logoColor=white)

</div>

---

<div align="center">

**[The Problem](#the-problem)** &#8226;
**[What's New in v3.4](#whats-new-in-v34)** &#8226;
**[Architecture](#architecture)** &#8226;
**[Quick Start](#quick-start)** &#8226;
**[Evaluation](#evaluation)** &#8226;
**[Documentation](#documentation)**

</div>

---

## The Problem

> *"The brain does not simply store memories; it actively reconstructs them."* — **Bartlett, 1932**

Standard LLMs and flat vector-RAG pipelines operate with **fixed context windows**, **static weights**, and **nearest-neighbor chunk lookup** — the computational equivalent of anterograde amnesia:

| What Standard LLMs & RAG Lack | What Happens in Practice | How CML Solves It |
| :--- | :--- | :--- |
| **Dynamic belief revision** | Stale facts & superseded states persist | Bi-temporal reconsolidation + AGM `:SUPERSEDES` / `:CONTRADICTS` lineage |
| **Multi-turn consolidation** | Pronouns, implicit links & chapter arcs fragment | Windowed micro-sleep distills turns into coref facts, gists & DMN self-models |
| **Multi-hop associative recall** | Pairwise cosine misses 2–3 hop entity chains | Cortical N-ary hypergraphs + CA3–PFC Session-IOR (`<5ms` PPR) |
| **Exact vs. approximate time grounding** | `"last month"` turns into fabricated exact dates | Hippocampal Time Cells preserve calendar granularity (`April 2023`, `2022`) |
| **Semantically distant latent constraints** | `"Recommend a restaurant"` misses `"shellfish allergy"` | Grounded Proustian Cue Pointers + BA10 goal/value indexing + CA1 reality monitoring |
| **Procedural learning from outcomes** | Agents repeat the same mistakes across sessions | Basal Ganglia `ProceduralSkill` compilation + VTA Dopaminergic RPE |
| **Pre-action counterfactual verification** | Unsafe or misaligned responses fire before checking | Hippocampal forward preplay simulates actions against constraints & pitfalls |
| **Graceful active forgetting** | Context bloat & catastrophic retrieval interference | Rac1/Cofilin synaptic pruning decays, silences, or compresses obsolete traces |

The **Cognitive Memory Layer (CML v3.4)** translates **eight interacting mechanisms from cognitive neuroscience** (plus **Continuous Subconscious Associative Recall** during generation) into a production FastAPI server (`PostgreSQL + pgvector + Neo4j + Redis`) and a **100%-feature-equivalent single-file embedded Python SDK** (`SQLite + FTS5`, zero server required).

---

## What's New in v3.4

1. **Continuous Subconscious Associative Recall (`src/subconscious/`, `v3.4.0`, `2026-12-12`):**
   - **Decoupled Asynchronous Resonance:** Decouples conscious LLM decoding from background 4-pathway associative probing — `dense` / zero-embedder `hidden_proj` (via `HiddenStatePooler` + `HiddenToEmbeddingProjector` `hidden_dim -> 768` All-but-the-Top Ridge/SVD in `<0.25 ms`), `associative_bridge`, grounded entity-anchor bipartite `hypergraph_ppr`, and `<1 ms` IDF `lexical` overlap (`0.33 – 1.16 ms` boundary probe latency).
   - **Leaky Accumulator & Boundary Delivery Gate (`SubconsciousAccumulator`, `DeliveryGate`):** Integrates activation across token-indexed probes with exponential decay (`decay_lambda=0.965`), multi-pathway synergy (`convergence_bonus=0.14`), prompt-packet novelty & prompt-anchor echo discounting, soft lateral inhibition, refractory token cooldown (`80` tokens), BPE-aware sentence/discourse boundary detection (suppressing code fences, tool calls, and JSON), first-person declarative `[Recalled: ...]` framing, and automatic visible/write-back tag sanitization (`strip_recalled_tags`).
   - **3-Tier Execution Architecture (`SubconsciousStreamOrchestrator`):** **Tier 1** White-Box HuggingFace stepwise `DynamicCache` loop (`stream_hf_subconscious` / `generate_hf_subconscious`) with monotonic incremental `explicit_cue` KV prefill, `<1 ms` zero-token `latent_steering` + `logit_bias` hot-swaps (`ActiveSteeringState.hot_swap`), and single-pass `calibrate_both_projectors`; **Tier 2** Open-Weights inference servers (`vLLM` / `SGLang` / `llama.cpp` / OpenAI-compatible) via prefix-cached `/v1/completions` pause-inject-resume preserving mid-`<think>` continuity; **Tier 3** Cloud Chat APIs (`OpenAI` / `Anthropic` / `Gemini`) via non-disruptive `side_channel_only` SSE `subconscious_recall` telemetry.
   - **API & `py-cml` `3.4.0` Full Workbench Parity:** `POST /api/v1/memory/generate` (`subconscious=true` by default), SSE streaming `POST /api/v1/memory/generate/stream` (`thinking`, `token`, `subconscious_recall`, `done`/`summary`), `POST /api/v1/memory/intrinsic/calibrate` (`calibrate_reverse_projector=true`, `sample_tenant_memories=true`, `max_calibration_samples=1024`), and full `py-cml` `3.4.0` client/contract parity.
   - **Real-Model Subconscious A/B Gains:** On `qwen4-35b-a3b` (`max_results=2`), pass rate jumped from **`2 / 5` (`40%`)** static RAG to **`5 / 5` (`100%`)** with `3.4x` faster 2-hop resolution (`12.2 s` vs `41.7 s`), `0` false interruptions on Python code generation, and `0` `[Recalled: ...]` leaks; on white-box CPU `Qwen/Qwen2.5-0.5B-Instruct`, dual calibration completes in **`9.6 s`** (`14.2x` speedup) with **`Recall@5 = 1.00` (`100%`)** at **`0.249 ms` / projection**.
2. **Default Mode Network — Idle Mind-Wandering & Proactive "Aha!" Queue (`src/dmn/`, `2026-12-15`):**
   - **Opportunistic GPU/Idle Scheduling & Instant Salience Preemption (`ResourceProbe`, `SalienceActivityTracker`):** Complements active mid-`<think>` subconscious recall with wakeful-rest DMN cycles gated by host `MemAvailable >= 4096 MiB`, GPU SM utilization `<= 15%`, `0` running/waiting vLLM requests, and per-tenant quiet windows (`300 s`), instantly cancelling in-flight DMN calls via `SaliencePreemptionToken` when foreground traffic arrives without advancing `last_explored_seq`.
   - **3-Stage Artificial REM Chain (`DMNWorker`, `DMNMindWanderer`, `AntiApopheniaValidator`):** Runs Stage-1 windowed micro-sleep & SWR distillation → Stage-2 `70/20/10` bipartite cross-temporal synthesis (Goldilocks cosine `0.12..0.48` / 2-hop non-hub entity bridge / uniform serendipity + cross-session backfill, validated by deterministic quote-containment, circular-cue rejection, and quarantined `contradiction_candidate` filing) → Stage-3 evidence-pinned forgetting across `COMPRESS`, `SILENCE`, `ARCHIVE`, and `DELETE`.
   - **Dual-Payload Prospective Triggers & Proactive Outreach (`DMNProspectiveStore`, `ProactiveOutreachDispatcher`):** Arms `prospective_dmn:*` triggers that embed `condition_cue` (`X`) and surface `insight_summary` (`Y`) across `TenantResonanceIndex`, `MemoryRetriever`, and `MemoryPacketBuilder` (`## Prospective Insights (Inferred)`) with atomic SQL CAS single-fire consumption (`armed -> surfaced -> consumed`), while dispatching deduplicated high-urgency alerts via pull, SSE stream, and SSRF-hardened `X-CML-Signature` HMAC-SHA256 webhooks.
   - **Homeostatic Drives — Allostatic Internal Motivation Control Plane (`src/dmn/homeostasis.py`, `HomeostaticDriveController`, `2026-12-16`):** Tracks 4 continuous `[0.0, 1.0]` scalar drives (`HomeostaticDriveState`: `epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`) in `dmn_drives` (`migrations/versions/006_dmn_homeostatic_drives.py` + SQLite WAL parity) with two-tier `DMNWorker.poll_once()` scheduling: **Tier A** (`>= 30s` quiet + drive `>= 0.65`) dispatches targeted `sleep_consolidation`, `epistemic_verification`, or `goal_preparation` (including `[ENGRAM:...]` `<synaptic_memory_kv_prefix>` pre-warming in `SynapticKVManager` + `TenantResonanceRegistry`), while **Tier B** (`>= 300s` quiet) runs `full_rem_cycle`; `social_inhibition` continuously scales outreach thresholds and suppresses alerts at `>= 0.85` without blocking internal effectors.
3. **6 Neuro-Computational Pillars:**
   - **Multiple Trace Theory (MTT) Verbatim Shield:** Protects raw episodic traces from abstraction loss via stratified CLS slot allocation.
   - **`BA10` Prospective Goal/Value Indexing:** Indexes future intention triggers (`+9.00pp` on LoCoMo-Plus `goal`, reaching `55.00%`).
   - **`vlPFC` Interference Gating:** Suppresses competing or off-namespace distractors during candidate selection.
   - **`CA3–PFC` Session-`IOR` Multi-Hop Loop:** Inhibition-of-Return prevents bridge-entity loops across iterative 2-hop recollection.
   - **Prefrontal Diagnostic Recall-to-Reject:** Verifies missing evidence before answering, lifting LongMemEval-V2 abstention to **`64.84%` (`2.37x` over `v3.1`)**.
   - **Basal Ganglia `ProceduralSkill` + Bi-Temporal Reconsolidation:** Compiles workflow/gotcha playbooks from RPE feedback and enforces AGM `valid_to` supersession across all retrieval paths.
4. **3-Tier Retrieval Latency Optimizations & `fast_mode`:**
   - **`211ms` median `fast_mode=True` reads** (`15.6x` faster; `1.72s` on 4-subquery 50,896-row Enterprise fan-outs).
   - **`0.025ms` L1 embedding LRU** + binary `float32` Redis cache, **`27.4ms` 50k-row `pgvector` HNSW `iterative_scan`** with `004_multivariate_tenant_stats` (`0` timeouts), and **`265ms` INT8 CPU Cross-Encoder**.
5. **`py-cml` `3.4.0` Embedded SQLite & Workbench Parity:** Single-file `SQLite + FTS5` + `SQLiteFactStore` + `SQLiteGraphStore` + Bipartite Cortical Hypergraph + formal AGM belief revision + `fast_mode` + `write_batch` (`>300 turns/s`) + composite `idx_memories_tenant_hash` / `idx_memories_tenant_key` indexes + full `generate` / `generate_stream` / reverse-projector calibration parity.
6. **All-Time 100%-Local `$0.00` API Cost SOTA (`2026-12-05`):**
   - **LoCoMo-Plus (`2,387` samples, `0` errors):** **`72.16%` Overall** (**`75.60%` Factual**, `79.43%` Single-hop, `55.32%` Multi-hop, `91.26%` Adversarial, `55.00%` Cognitive `goal`).
   - **LongMemEval-V2 (`451` Qs, `0` errors):** **`61.86%` Full-Set** (**`64.84%` Abstention**, **`58.26` LAFS [`+2.50` Pareto Frontier gain]**, **`76.42%` Workflow**, **`65.52%` Gotchas**) at **`12.10s` mean latency**, outperforming Cloud `AgentRunbook-R` (`58.60%` @ `26.90s`) at `2.22x` lower latency.
7. **Multi-Model 4-Depth ActiveCML Intrinsic Memory (`Phases I-1..I-10`, `2026-12-06`):**
   - **Universal 3-Tier Model Routing (`target_model=`):** White-box HuggingFace CausalLMs (`Qwen`, `Llama`, `Mistral`, `Gemma`, `Phi`, `GPT-NeoX`, `GPT-2`), local serving engines (`vLLM`, `SGLang`, `basalt` / `llama.cpp`, `Ollama`), and cloud APIs (`OpenAI`, `Anthropic`, `Gemini`, `OpenRouter`) via `CMLIntrinsicClient` / `AsyncCMLIntrinsicClient` and `/api/v1/memory/generate`.
   - **4 Intrinsic Depths & Multi-Layer Basalt/HTTP Steering:** Model-aligned first-subword `logit_bias` + white-box `kNN-LM` (`147.6x` target entity lift), calibrated `CrossSpaceProjector` + live `CAA` residual-stream steering + per-layer base64 `float32` `steering_vectors_b64` / `steering_layer_scales` (`Qwen4-35B-A3B` 40L/2048D geometry + `INTRINSIC__CACHE_DIR`), `DynamicCache` KV injection + `float32` delta-RoPE composition (`cos_sim = 0.999999`) + APC/Anthropic/Gemini cache blocks, and `MultiTenantLoRALinear` micro-sleep SFT + PEFT export.
   - **Zero-PyTorch Routing & Paired A/B Gains:** `<95 MiB` RSS lazy import footprint (`0.13 ms` median routing via Rust `tokenizers`); on live paired `qwen4-35b-a3b` benchmarks, ActiveCML APC Prefix lifted **LoCoMo-Plus `25.0% -> 50.0%` (`+25.0pp`, `6.0x` Cognitive recall, `33.7%` GPU KV hit ratio)**, lifted **LongMemEval-V2 `15.0% -> 20.0%` (`0` losses, `39.4%` GPU KV hit ratio)**, and delivered **`22.6x` `basalt` TTFT speedup (`673.2 ms -> 29.8 ms`)** on cached prefixes.
8. **Epistemic Fidelity, Provenance Arbitration, Quarantine, Prefix Stability & `v3.4+` Frontier/Round-8 Safeguards (`v3.3.0` + `v3.4.0` Rounds 3–8 + Waves 1–6, `137` Graduated Proposals):**
   - **Epistemic & Deontic Fidelity Shield (`src/consolidation/epistemic_fidelity.py`):** Profiles dropped negations/hedges/deontic holds/numbers/open questions/exit conditions/dissent, multi-constraint `priority_drift` / `silently_resolved`, `minted_numbers`, silent `modality_inversions` (`INVERTED`), trust-laundering `modality_hardening` (`HARDENED` / `inherited_modality="tentative"`), `dropped_choice_sets` including parenthesized comma-enumerations (`COMPRESSED`), failed/killed `laundered_trace_to_result` trace laundering (`LAUNDERED_TRACE`), `synthesized_collapsed_numbers` (`COLLAPSED_MEASUREMENT`, pinning verbatim `per_source_measurement` spans across disagreeing sources), `promoted_scoped_overrides` (`SCOPE_PROMOTED`) + `resolve_scoped_binding()`, `averaged_contradiction_pairs` (`AVERAGED_CONTRADICTION`) + `ProceduralMemoryEngine` `:contra:` contradiction-pair filing & origin-linked `origin_episode_ids`/`origin_unverified` tombstone demotion (`procedural_rules`), `dropped_search_radius` on negative claims, `conflated_parameters` (`CONFLATED` + `conflation_stubs`), `cost_anchors` / `cost_stripped`, and vague `hint_degradations`; preserves `<=25%` decision spans with `compaction_lineage` + `fidelity_watermark`, enforces `multiple_trace_epistemic_shield`, and renders inline status markers without polluting `packet.warnings`.
   - **Per-Claim Addressability, Witness Lineage, Commit Status, Recency Isolation & Decay/Pin Guards:** Emits `claim_pointers` + `source_content_hashes` (`stale_witness` / `dangling_pointer`), demotes unaddressable prose citations to `provenance_kind="reconstructed"` and unscoped negatives to `unscoped_negative`, quarantines `commit_status="simulated"` / `"expired_intention"`, decays `silence_inference` / `ACK_ONLY` / `claim_volatility` (`checked_at`) and `attention_delta="no_effect"`, discounts `evidence_depth="api_status"` (`shallow_verified`), expired `verification_pin` contracts, and stale/missing audits (`unaudited_stale`), enforces same-lineage `echo_verified` + rule-of-three witness caps, attaches non-resurrecting `correction_provenance` on active successors, and isolates recency updates via `record_access=False` and non-witnessing `include_pending=True` audit reads.
   - **Typed-Triple Scoping, Structural Precedence, Slot Provenance, Portable Tombstones, Atomic CAS & Deletion Acks:** `SemanticFactStore` / `SQLiteFactStore` isolate `scope:*` parallel facts (`get_fact(..., scope=...)`) and `axis:*`/`relation:composes` composing rules while separating `retirement:time_expired` from `retirement:contradiction`. `ConstraintExtractor.extract_activation` scopes conditional rules (`[Scope: ...]`), `compute_structural_precedence()` enforces `system > tenant > workspace > user > session > subtask` ordering ahead of constraint slicing (`precedence_drift`), `enforce_slot_provenance()` + `diff_slot_permissions()` prevent compacted-summary slot promotion/policy expansion (`cml.integrations.slot_provenance`), `arbitrate_register_vs_summary()` + `enforce_mandatory_constraints(..., resource_scope=...)` gate register-vs-summary contradictions, and `to_llm_context(..., prefix_stable=True)` locks durable sections into an immutable KV-cacheable prefix (`stable_prefix_hash`). `MemoryRetriever` resolves multi-hop `superseded_by_id` corrections with inherited score floors across vocabulary shifts, `export_memories()` / `import_memories()` reconcile zero-plaintext tombstones in 2 passes across stale targets, `SQLiteMemoryStore` / `PostgresMemoryStore` enforce `expected_version` CAS (`:version_conflict:`), `supersession_key` caveat retirement, `write_intent="repair"` lineage, `(logical_id, attempt_id)` attempt isolation, swap-time anti-resurrection quarantine (`resurrection_detected` vs `deliberate_revert`), `include_pending` quarantine, `(0.5 ** depth)` `propagate_tombstones()`, `attest_audit_window()` (`last_eviction_ts`), coverage-gated `ForgettingExecutor`/`ForgettingWorker` (`skipped_uncovered`), and structured `forget()["deletion_ack"]` across stores and working memory.
   - **`v3.4+` Frontier Waves 1–6 & Round-8 Safeguards (`72` Mechanisms: `66` Frontier Items + `6` Round-8 Safeguards, `302` Unit Tests):** Adds per-route recall floors & canary probes (`PerRouteRecallEvaluator`), RFC-9111 `FreshnessScopedQualifier` & `CausalAnchorStore`, `WriteRegrowthLedger` & `CohortAggregateEngine`, `LinkProvenanceChain` & `InvalidationFence`, `OpFailureCode` (`cml.failure_codes`), `ConsolidationDebtLedger` & `compute_independent_quorum`, `RecallReceiptDriftLedger`, `TombstoneLateReplayGuard` & `ConsolidationWorkerLeaseRegistry`, `TrustTier` / `downgrade_only_merge`, `StructuredFalsifier` & `PremiseLedger`, `AtomicPairCommitGate`, `PrunePolicyFalsificationLedger` & `CorrectionEventSubstrate`, `ReuseHorizonEstimator` & `TopologyPreservingSerializer`, `AgentWitnessSigner` & `PreAppendPrivacyGate`, `DisclosureBudgetAuditor` & `DeleteGenerationBarrier`, `StreamLivenessMonitor` & `ContradictionRecurrenceAdjudicator`, `DualDecoderIntegrityChecker` & `DependencySliceLedger`, `ExternalAnchorRegistry` & `OmissionLedger`, `CompactedLogSeekTable`, `StrikeTestAuditor` & `ConditionAttestationChain`, `ModelSwapContinuityBenchmark` (`cml.eval`), plus Round-8 linear `O(N)` `IntentFidelityAuditor`, immutable `AsymmetricAuditBaseline`, HMAC-SHA256 `CompactionProvenanceLedger`, fail-closed `DataLifecycleRollbackCoordinator` + `ExternalTombstoneJournal`, `PositiveAttributionLedger`, and `PairedControlCalibrationHarness` (`cml.eval`) — verified at **`58 / 58` (`1.0000`)** across `Tracks 1–12` (`evaluation/results/v34_round8_2026-12-15_ab_summary.json`).

> Deep-dive neuroscience theory, 4-pathway ecphory, `MemoryType` taxonomy, and `src/` module mappings live in [docs/architecture.md](./docs/architecture.md).

---

## Architecture

```mermaid
flowchart TB
    CLIENT["Client / py-cml SDK\n(Sync, Async, or Zero-Server Embedded)"] --> API["FastAPI REST API / Embedded Engine"]
    API --> ORCH["MemoryOrchestrator"]

    ORCH --> WRITE["Write & Perirhinal Multimodal Path"]
    ORCH --> SLEEP["Windowed Micro-Sleep Consolidator"]
    ORCH --> READ["4-Pathway Ecphory & CA3-PFC Session-IOR"]
    ORCH --> SUB["Continuous Subconscious Recall (/generate, /stream)"]
    ORCH --> SIM["Hippocampal Forward Preplay (/simulate)"]
    ORCH --> FB["Dopaminergic RPE & Procedural (/feedback)"]
    ORCH --> FORGET["Rac1/Cofilin Active Forgetting"]

    WRITE --> GATE["Sensory + Baddeley WM + CREB WriteGate + Time Cells"]
    SLEEP --> CONWAY["Coref Facts + N-ary Hyperedges + Proustian Cues\n+ Conway Chapter Gists + Tier-3 DMN Self-Profiles"]

    READ --> FUSE["Dense + Dentate Gyrus BM25 + <5ms Hypergraph PPR + Proustian Cues"]
    FUSE --> RERANK["Cross-Encoder (CUDA/INT8) + vlPFC Gate + CA1 Reality Monitor"]
    RERANK --> PACKET["MemoryPacket + Timeline Deltas + ActiveCML Intrinsic"]
    SUB --> PACKET

    GATE --> STORE[("Server: Postgres (pgvector + tsvector) + Neo4j + Redis\nEmbedded: Single-File SQLite + FTS5 + SQLiteGraph/FactStore")]
    CONWAY --> STORE
    STORE --> FUSE
    STORE --> SUB
    FB --> STORE
    SIM --> FUSE
```

| Subsystem | Neuroscience Basis | Key Mechanism in CML v3.4 |
| :--- | :--- | :--- |
| **Sensory & Working Memory** | Atkinson & Shiffrin / Baddeley / Perirhinal | `PerirhinalSensoryEncoder` (`media=`) + Redis-backed `WorkingMemoryManager` + `SemchunkChunker` + `write_intent` salted dedup |
| **Hippocampal + Dentate Gyrus** | CLS + Multiple Trace Theory | One-shot `HippocampalStore` + `tsvector`/`FTS5` sparse lexical traces + `epistemic_fidelity.py` MTT shield & `source_trust`/`epistemic_state` quarantine |
| **Conway SMS & Persistent DMN** | Conway 3-Tier Self-Memory + Proustian Cues | Chapter gists, Tier-3 `ConceptualSelfProfile`, cue pointers to `parent_episode_id`, scope-keyed `[Scope: ...]` constraints |
| **Cortical Hypergraph & `CA3-PFC`** | HippoRAG + Session-IOR Spreading Activation | `CorticalHypergraphEngine` (`<5ms` PPR, `prune_episodes`) + `Session-IOR` 2-hop loop + zero-decay `gotcha`/`state_transition` |
| **Hippocampal Time Cells** | Eichenbaum Multi-Scale Time Cells | Granularity-aware anchors (`day`/`month`/`year`) + deterministic `Computed Event Timeline` |
| **`BA10`, `vlPFC` & `CA1` Control** | Prospective Memory + Reality Monitoring + AGM | `ProspectiveMemoryEngine` (`BA10`), `vlPFC` gating, `CA1RealityMonitor` + `CONTRADICTION_JOURNAL`, `include_pending` quarantine, `pathway_diagnostics` |
| **Continuous Subconscious Recall** | Asynchronous Spreading Activation + Boundary Gating | `SubconsciousStreamOrchestrator` (3-tier HF / `/v1/completions` / SSE), `SubconsciousProbeEngine` (`hidden_proj` `<0.25ms`, `associative_bridge`, `hypergraph_ppr`, `lexical`), `SubconsciousAccumulator` & `DeliveryGate` |
| **Idle DMN & 3-Stage REM** | Wakeful-Rest DMN + Allostatic Drives + Salience Preemption + REM | `DMNWorker` (`ResourceProbe` + `SalienceActivityTracker`), `HomeostaticDriveController` (`homeostasis.py`: 4 continuous `[0.0, 1.0]` drives + Tier-A targeted effectors), `DMNMindWanderer` (`70/20/10` bipartite synthesis + `AntiApopheniaValidator`), `DMNProspectiveStore` (`embed(X)->surface(Y)` CAS), `ProactiveOutreachDispatcher` & evidence-pinned forgetting |
| **Basal Ganglia & Preplay** | VTA Dopaminergic RPE + Hippocampal Preplay | `DopamineRPEEngine` (`|rpe_delta| >= 0.35` `anomaly_lane` + skill compilation) + `HippocampalPreplaySimulator` (`/simulate`) |
| **ActiveCML Intrinsic Memory** | Synaptic Plasticity + Neuromodulatory Steering | 4-depth `IntrinsicController` (`logit_bias`/`kNN-LM`, `CrossSpaceProjector`+`HiddenToEmbeddingProjector`+`CAA`+`steering_vectors_b64`, `DynamicCache`/APC KV, `MultiTenantLoRALinear`) |
| **Rac1/Cofilin Active Forgetting** | Active Synaptic Pruning | 6-factor `ForgettingScorer`: Keep / Decay / Silence / Compress / Delete + `propagate_tombstones()` (`0.5 ** depth`) + `eviction_receipts` |

See [docs/architecture.md](./docs/architecture.md) for all 8 theories, the 17 `MemoryType` profiles, ActiveCML intrinsic memory, and full module tables.

---

## Quick Start

### Python SDK (Zero-Server Embedded SQLite or HTTP Client)

```bash
pip install "cognitive-memory-layer[embedded]"   # single-file SQLite + FTS5 + Cortical Hypergraph
# or: pip install cognitive-memory-layer        # HTTP sync/async clients
```

```python
import asyncio
from cml import EmbeddedCognitiveMemoryLayer, MemoryType, WriteBatchTurn
# Or for server mode: from cml import CognitiveMemoryLayer

async def main():
    async with EmbeddedCognitiveMemoryLayer(db_path="brain.db") as memory:
        await memory.write(
            "I went into anaphylaxis from shrimp last April — strict shellfish ban.",
            session_id="s1",
            metadata={"speaker": "Alice"},
            media=[{"caption": "Medical allergy bracelet: NO SHELLFISH"}],
        )
        await memory.write_batch(
            [
                WriteBatchTurn(content="Alice switched to vegetarian meals.", memory_type=MemoryType.STATE_TRANSITION),
                WriteBatchTurn(content="GOTCHA: Always verify allergy tags before booking.", memory_type=MemoryType.GOTCHA),
            ],
            eval_mode=True,
        )
        await memory.consolidate_windowed(session_id="s1")

        # 4-Pathway Ecphory Read (use fast_mode=True for ~211ms median latency)
        read_res = await memory.read(
            "Where should we book dinner for Alice tonight?",
            response_format="llm_context",
            fast_mode=False,
        )
        print(read_res.context)
        print(read_res.format_invariant_constraints())

        # Hippocampal Forward Preplay & Dopaminergic RPE Feedback
        sim = await memory.simulate(
            scenario="Book a table at Harbor Crabhouse (famous for shrimp boils) for Alice",
        )
        print(sim.compatible, sim.risk_score, sim.violated_constraints, sim.recommended_adjustment)

        fb = await memory.feedback(
            outcome_reward=1.0,
            query="Where should we book dinner for Alice tonight?",
            preferred_steps=["Check dietary constraints", "Book vegetarian-friendly bistro"],
            memory_ids=[str(m.id) for m in read_res.memories],
        )
        print(fb.rpe_delta, fb.procedural_skill_key)

asyncio.run(main())
```

**Idle DMN, Homeostatic Drives & Proactive Outreach (`EmbeddedConfig(auto_dmn=True)` or HTTP `CognitiveMemoryLayer`):**

```python
status = await memory.dmn_status()
drives = await memory.dmn_drives()
run = await memory.dmn_run(force=True, effector="auto")
outreach = await memory.dmn_outreach(status="pending")
for item in outreach.items:
    print(item.urgency, item.title, item.message)
    await memory.dmn_ack_outreach(item.id, action="ack", feedback_note="Reviewed")
```

### Server Quick Start (Docker Compose or Local `uvicorn`)

```bash
git clone https://github.com/avinash-mall/CognitiveMemoryLayer.git && cd CognitiveMemoryLayer
cp .env.minimal .env                      # works out of the box with local embeddings & Docker DBs
./docker/up.sh up -d api                  # starts Postgres (pgvector), Neo4j, Redis, migrations & API
curl http://localhost:8000/api/v1/health  # {"status":"healthy", ...}
```

<details>
<summary><strong>Run API locally outside Docker</strong></summary>

```bash
pip install -e ".[server,dev]"
cp .env.minimal .env
./docker/up.sh up -d postgres neo4j redis
alembic upgrade head
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

</details>

### Operating Modes

- **Hybrid CLS + Windowed Micro-Sleep (Recommended):** Ingest turns at `>300 turns/s` via `write_batch` (`FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true`) and run `consolidate_windowed` periodically (~16× fewer LLM calls via CRC32 windows + SQLite cache).
- **Online Unified LLM Extraction (`FEATURES__USE_LLM_ENABLED=true`, default):** Extracts entities, relations, constraints, facts, and PII spans on every `write()` with any OpenAI-compatible local or cloud endpoint.
- **Zero-LLM Deterministic Mode (`FEATURES__USE_LLM_ENABLED=false`):** Pure regex/Jaccard extraction, 4-axis constraints, Time Cells, Dentate Gyrus BM25, dense vectors, and Cross-Encoder reranking with zero LLM calls.

### Core REST Endpoints

| Endpoint | Brain Subsystem | Purpose |
| :--- | :--- | :--- |
| `POST /api/v1/memory/write` | Hippocampus + Perirhinal + Time Cells | Store text & optional `media` with dense + `tsvector` indexing |
| `POST /api/v1/memory/write_batch` | System-1 Batch Encoder + WriteGate | `>300 turns/s` batch ingestion (`500`-turn chunking, `eval_mode`) |
| `POST /api/v1/memory/consolidate_windowed` | Micro-Sleep + Hypergraph + Conway SMS | Distill windows into coref facts, N-ary hyperedges, Proustian cues & DMN |
| `POST /api/v1/memory/read` | 4-Pathway Ecphory + `vlPFC` + CA1 | Reconstruct `MemoryPacket` (`fast_mode=True` for `211ms` median reads) |
| `POST /api/v1/memory/turn` | Working Memory + Read + Write + AGM | Unified conversational turn handler (`user_message` + `assistant_response`) |
| `POST /api/v1/memory/simulate` | Hippocampal Forward Preplay | Counterfactual verification against constraints & procedural pitfalls |
| `POST /api/v1/memory/feedback` | Basal Ganglia + VTA Dopaminergic RPE | Reward `[-1.0, +1.0]` synaptic weight updates & `ProceduralSkill` compilation |
| `POST /api/v1/memory/generate` | Multi-Model ActiveCML + Subconscious | Memory-augmented generation (`subconscious=true` default) via white-box HF 4-depth, `/v1/completions` pause-inject-resume, or Cloud SSE |
| `POST /api/v1/memory/generate/stream` | Streaming Subconscious SSE | Real-time SSE stream emitting `thinking`, `token`, `subconscious_recall`, `summary`, and `done` events |
| `POST /api/v1/memory/verify_steering` | Causal `<think>` & Hook Diagnostics | 3-arm `<think>` counterfactual + sham control or white-box per-layer L2/cosine + logit-lens verification (`memory.verify_steering`) |
| `POST /api/v1/memory/intrinsic/calibrate` | Forward + Reverse Space Projectors | Calibrate `CrossSpaceProjector` & `HiddenToEmbeddingProjector` (`calibrate_reverse_projector=true`, `sample_tenant_memories=true`) or LoRA |
| `POST /api/v1/memory/forget` | Rac1/Cofilin Active Pruning | Trigger targeted or policy-based forgetting / archiving |
| `GET /api/v1/memory/dmn/status` | Idle DMN & Salience Switch | Live DMN worker state, quiescence watermark, `drives` & host GPU/RAM telemetry |
| `GET /api/v1/memory/dmn/drives` | Homeostatic Drives Control Plane | Inspect 4 continuous `[0.0, 1.0]` `HomeostaticDriveState` scalars (`epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`) |
| `POST /api/v1/memory/dmn/run` | Effector-Routed DMN / 3-Stage REM | Run targeted `effector` (`auto`, `sleep_consolidation`, `epistemic_verification`, `goal_preparation`, `full_rem_cycle`) |
| `GET /api/v1/memory/dmn/outreach` | Proactive Outreach Queue | List deduplicated high-urgency DMN alerts (`pending` / `acked` / `dismissed` / `snoozed`) |
| `POST /api/v1/memory/dmn/outreach/{outreach_id}/ack` | Outreach Lifecycle Feedback | Acknowledge, dismiss (`48h` cooldown), or snooze an outreach alert |
| `GET /api/v1/memory/dmn/outreach/stream` | Proactive Outreach SSE | Real-time Server-Sent Events stream of pending and newly synthesized alerts |

See [docs/usage.md](./docs/usage.md) for the complete REST endpoint reference, `curl` examples, `.env` configuration, and local `uvicorn` setup, and [packages/py-cml/README.md](./packages/py-cml/README.md) for full SDK documentation.

---

## Evaluation

> [!TIP]
> Latest **`CML v3.4` ActiveCML** (`--intrinsic-mode full`, `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` cloud judge, `0` errors) achieves **`62.53%` Full-Set** (`62.75%` 100%-local `` `$0.00` ``; **`56.60`–`56.65` LAFS**) on **LongMemEval-V2 (`451` Qs)** and **`66.15%` Overall** (`69.28%` Factual / **`50.62%` Cognitive**, **`98.75%` constraint surface rate**) on **LoCoMo-Plus (`2,387` samples)** — complementing **`CML v3.2`** (`72.16%` local LoCoMo-Plus / `61.86%` `58.26` LAFS @ `12.10s` LongMemEval-V2).

### Flagship Scorecard (`v3.2`–`v3.4`)

| Benchmark | Configuration | Headline Score | Standout Highlights | Artifact |
| :--- | :--- | :---: | :--- | :--- |
| **LongMemEval-V2** (`451` Qs) | **CML v3.4 ActiveCML (`full`)** (`qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813`) | **`62.53%`** Full (**`62.75%`** 100%-Local `` `$0.00` ``) | **`56.60`–`56.65` LAFS**, **`62.99%` Dynamic**, **`67.08%`–`67.92%` Web**, **`68.97%` Gotchas**, **`12.55s` Ent. avg** | [Cloud Judge](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json) · [Local `` `$0.00` ``](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json) |
| **LoCoMo-Plus** (`2,387` samples) | **CML v3.4 ActiveCML (`full`)** (`qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813`) | **`66.15%`** Overall (`69.28%` Factual) | **`50.62%` Cognitive** (`66.34%` causal, **`98.75%` surfaced**), **`89.01%` Adversarial**, **`18.66pp` Gap** | [Summary JSON](evaluation/results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) |
| **LoCoMo-Plus** (`2,387` samples) | **CML v3.2 Whole-Brain** (`qwen4-35b-a3b`, `` `$0.00` ``) | **`72.16%`** Overall (**`75.60%` Factual**) | **`79.43%` Single-hop**, **`55.32%` Multi-hop**, **`91.26%` Adversarial**, **`55.00%` Cognitive `goal`** | [Summary JSON](evaluation/results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json) |
| **LongMemEval-V2** (`451` Qs) | **CML v3.2 Neuro-Faithful** (`qwen4-35b-a3b`, `` `$0.00` ``) | **`61.86%`** Full (`60.68%` Non-Abst, **`64.84%` Abst**) | **`58.26` LAFS [`+2.50` Pareto Gain]**, **`76.42%` Workflow**, **`65.52%` Gotchas** @ `12.10s` | [Summary JSON](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json) |
| **Retrieval Speed** (`v3.2`) | Server / Embedded (`50,896`-row corpus) | **`211ms` median `fast_mode=True`** | `0.025ms` L1 LRU, **`27.4ms`** 50k-row `pgvector` HNSW `iterative_scan`, `>300 turns/s` `write_batch` | [Benchmarks](docs/evaluations.md#retrieval-latency--throughput-benchmarks-v32) |
| **ActiveCML A/B/C** (`v3.2`) | Multi-Model 4-Depth + `qwen4-35b-a3b` APC | **`+25.0pp` LoCoMo-Plus (`2.0x`)** | **`6.0x` Cognitive** (`8.3% -> 50.0%`), **`33.7–39.4%` GPU KV hit**, **`22.6x` TTFT**, **`-82.1%` prompt toks** | [Summary JSON](evaluation/results/active_cml/active_cml_2026-12-06_multimodel_ab_summary.json) |
| **Subconscious `<think>` Steering** (`v3.4`) | `qwen4-35b-a3b` + White-Box `Qwen2.5-0.5B` | **`5 / 5` (`100%`)** vs `40%` static | **`3.4–3.6x` faster** 2-hop `<think>`, `0.33–1.16ms` probe, `100%` sham rejection, `Recall@5=1.00`, `KL=1.46` | [Full Report](evaluation/EVALUATION_REPORT.md#part-iv-continuous-subconscious-associative-recall-ab-benchmark-v340-2026-12-12) · [JSON](evaluation/results/active_cml/v34_subconscious_qwen4_steering_2026-12-12_ab.json) |

### Table 1 — LoCoMo-Plus (`2,387` Samples): `CML v3.4` / `v3.2` vs. External Systems

| System / Method | Backbone / Mode | Single-hop (`841`) | Multi-hop (`282`) | Temporal (`321`) | Common-sense (`96`) | Adversarial (`446`) | **Factual Avg (`1,986`)** | **Cognitive (`401`)** | **Overall (`2,387`)** | **Gap** ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CML v3.4 ActiveCML (`full`)** | `qwen4-35b-a3b` + `deepseek-v4-pro-0813` | `72.06%` | `44.86%` | `63.55%` | `44.27%` | `89.01%` | `69.28%` | `50.62%` | `66.15%` | `18.66` |
| **CML v3.2 Whole-Brain (`$0.00`)** | `qwen4-35b-a3b` (`NVFP4`) | `79.43%` | **`55.32%`** | `68.54%` | `52.60%` | **`91.26%`** | **`75.60%`** | **`55.11%`** | **`72.16%`** | `20.49` |
| **A-Mem** | `gpt-4o` | `76.90%` | **`55.60%`** | `49.30%` | `68.10%` | `35.20%` | `59.64%` | `42.44%` | — | `17.20` |
| **SeCom** | `gpt-4o` | `77.60%` | `50.90%` | `42.30%` | `71.40%` | `31.80%` | `57.53%` | `42.63%` | — | **`14.90`** |
| **Mem0** | `gpt-4o` | `80.20%` | `48.10%` | `39.40%` | `66.20%` | `30.50%` | `57.24%` | `41.44%` | — | `15.80` |
| **RAG (`text-embedding-large`)** | `gpt-4o` | `49.76%` | `22.78%` | `40.00%` | `21.35%` | `59.73%` | `45.32%` | `29.77%` | — | `15.55` |
| **Gemini-2.5-Pro (1M)** | Full Context | `77.83%` | `52.48%` | **`73.83%`** | `63.54%` | `73.03%` | `71.78%` | `45.72%` | — | `26.06` |
| **Gemini-2.5-Flash (1M)** | Full Context | `77.71%` | `54.26%` | `66.04%` | `66.67%` | `65.84%` | `69.25%` | `44.58%` | — | `24.67` |
| **GPT-4o** | Full Context | `78.13%` | `52.30%` | `45.79%` | `69.79%` | `48.99%` | `62.99%` | `41.94%` | — | `21.05` |
| **GPT-4.1** | Full Context | **`80.30%`** | `53.90%` | `58.88%` | **`72.92%`** | `37.30%` | `62.21%` | `43.58%` | — | `18.63` |

### Table 2 — LongMemEval-V2 (`451` Questions): `CML v3.4` / `v3.2` vs. External Systems

| System / Method | Family | Reader / Judge | Static (`189`) | Dynamic (`127`) | Workflow (`106`) | Gotchas (`29`) | **Overall (`451`)** | Latency | API Cost |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CML v3.4 ActiveCML (`full`, Cloud Judge)** | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `deepseek-v4-pro-0813` | `59.79%` | **`62.99%`** | `66.04%` | `65.52%` | **`62.53%`** (**`56.60` LAFS**) | `35.10s` *(12.55s Ent.)* | Cloud Judge |
| **CML v3.4 ActiveCML (`full`, 100% Local)** | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `qwen4-35b-a3b` | **`60.32%`** | `62.20%` | `66.04%` | **`68.97%`** | **`62.75%`** (**`56.65` LAFS**) | `35.10s` *(12.55s Ent.)* | **`$0.00`** |
| **CML v3.2 Neuro-Faithful** | Neuro Memory | `qwen4-35b-a3b` (`32k` ctx) | `56.61%` | `56.69%` | **`76.42%`** | `65.52%` | `61.86%` (**`58.26` LAFS**) | **`12.10s`** | **`$0.00`** |
| **AgentRunbook-R** *(Multi-Turn 3-Pool)* | Active RAG | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` | `66.10%` | `58.30%` | `52.80%` | `31.00%` | `58.60%` | `26.90s` | Cloud |
| **Perpetual Recall V3** *(Equinox Labs)* | Hybrid Retrieval | `Qwen3.5-9B` + `gpt-5.2` | `58.20%` | `46.46%` | `56.60%` | `37.93%` | `53.22%` | `1.96s` | Cloud |
| **RAG: `query -> slice + notes`** | RAG Baseline | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` | `52.40%` | `49.60%` | `52.80%` | `41.40%` | `51.00%` | `0.20s` | Cloud |
| **RAG: `query -> slice`** | RAG Baseline | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` | `47.10%` | `42.50%` | `41.50%` | `20.70%` | `42.80%` | `0.10s` | Cloud |
| **OPS-Agentic-Memory-v1 / AgentRunbook-C / Codex** | Coding Sandbox | `gpt-5.4-mini` (`xhigh`) bash/grep + `gpt-5.2` | `80.4–87.8%` | `67.0–81.1%` | `57.5–76.4%` | `48.3–58.6%` | `69.9–81.4%` | `108–177s` | Cloud |
| **Frontier Parametric Only** *(No Memory)* | LLM Weights Only | `Kimi-K2.5` / `Claude Opus 4.6` / `GPT-5.2` | `0.0–18.3%` | `0.0–19.7%` | `3.2–14.7%` | `17.1–37.9%` | `4.7–14.1%` | `0s` | Cloud |

### Continuous Subconscious Associative Recall A/B Benchmark (`v3.4.0`, `2026-12-12`)

Real-model paired A/B evaluation verifying decoupled asynchronous 4-pathway associative recall during live decoding:

| Suite & Model | Baseline (Static Pre-Turn) | Subconscious Treatment (`v3.4.0`) | Key Latency, Accuracy & Safety Highlights |
| :--- | :---: | :---: | :--- |
| **Suite 1: Open-Weights Reasoning** (`qwen4-35b-a3b` + `nomic-embed-text-v2-moe`, `max_results=2`) | **`2 / 5` (`40%`)** | **`5 / 5` (`100%`, `+60pp`)** | Resolved all 4 2-hop chains (`Project Helios -> Vault-9 -> YubiHSM2 / No S3` in **`12.2 s` vs `41.7 s` [`3.4x` faster]**; `Kyoto Lead -> Dr. Kenji Sato -> Sesame/Shellfish Anaphylaxis`; `Checkout Worker -> Envoy-Edge-North -> 25s HTTP/2 idle_timeout`; `Billing-Ledger SDK -> Sentinel-Auth-v3 -> mTLS + X-Sentinel-HMAC-SHA512`); **`0.33 – 1.16 ms`** boundary probe latency; **`0`** false interruptions on Python codegen; **`100%`** refractory & lateral inhibition compliance; **`0`** `[Recalled: ...]` leaks |
| **Suite 2: White-Box HF CPU** (`Qwen/Qwen2.5-0.5B-Instruct`, `37` memories) | Static `generate_hf` | **`explicit_cue` & `latent_steering`** | Dual forward+reverse calibration in **`9.6 s`** (**`14.2x` speedup** via batched truncated single-pass calibration); zero-embedder `HiddenToEmbeddingProjector` **`Recall@5 = 1.00` (`100%`)** at **`0.249 ms` / projection** (`0.711 ms` full 4-pathway `probe_sync`); zero-prompt-token residual steering shifts `12/24` layers (`max L2 = 2.27`, `KL = 1.46`) |

**Real `qwen4-35b-a3b` Verbatim `<think>` A/B Output (`python scripts/verify_active_cml_steering.py --mode live`, `temperature=0.0`, `max_results=2`):**
- **Prompt:** `"Write a concise 4-bullet disaster-recovery state snapshot runbook for Project Helios."` *(Pre-turn RAG retrieves only Hop 1: `Project Helios -> Vault-9`; Hop 2 is indexed only under `Vault-9`.)*
- **Arm A (`subconscious=False`, `31.0s`):** `<think>` notes *"I have no record of snapshot cadence, retention window, RPO/RTO targets, encryption/at-rest controls"* → outputs a draft flagging encryption & replication as unknown gaps.
- **Arm B (`subconscious=True`, `8.6s` [`3.6x` faster]):** Mid-`<think>` mention of `Vault-9` triggers `[Recalled: Vault-9 strictly forbids AWS S3 replication and mandates offline YubiHSM2 dual-custody quorum keys stored in Zurich.]` at **token `53`** (`1.12 ms` probe) → `<think>` immediately pivots to *"No AWS S3 replication allowed. Offline YubiHSM2 dual-custody quorum keys stored in Zurich"* and outputs the exact `AWS S3` prohibition and `YubiHSM2` dual-custody restore rules.
- **Arm C (`sham_control` @ same token boundary):** Injecting `[Recalled: Office plants in Building C are watered every alternate Wednesday morning.]` triggers `<think>` *"The watering memory is irrelevant — I should not include it"* (`0` hallucinations, `0` target leaks).
- **Full Verbatim Transcripts & Raw Data:** See [evaluation/EVALUATION_REPORT.md (Part IV)](./evaluation/EVALUATION_REPORT.md#part-iv-continuous-subconscious-associative-recall-ab-benchmark-v340-2026-12-12), [docs/evaluations.md](./docs/evaluations.md#continuous-subconscious-associative-recall-real-model-ab-v340-2026-12-12), and [`v34_subconscious_qwen4_steering_2026-12-12_ab.json`](./evaluation/results/active_cml/v34_subconscious_qwen4_steering_2026-12-12_ab.json).

### Cognitive Fidelity, Provenance & Safety A/B (`scripts/eval_v33_suggestions_ab.py`)

Deterministic offline A/B verification across **12 quality tracks (`58` metrics, `137` total graduated proposals: `65` across Rounds 1–7 + `66` across `v3.4+` Frontier Waves 1–6 + `6` across `v3.4` Round 8)** and **5 performance tracks** ([`v34_round8_2026-12-15_ab_summary.json`](evaluation/results/v34_round8_2026-12-15_ab_summary.json), extending [`v34_frontiers_2026-12-14_ab_summary.json`](evaluation/results/v34_frontiers_2026-12-14_ab_summary.json), [`v33_round7_2026-12-13_ab_summary.json`](evaluation/results/v33_round7_2026-12-13_ab_summary.json), [`v33_round6_2026-12-13_ab_summary.json`](evaluation/results/v33_round6_2026-12-13_ab_summary.json), [`v33_round5_2026-12-12_ab_summary.json`](evaluation/results/v33_round5_2026-12-12_ab_summary.json), [`v33_round4_2026-12-11_ab_summary.json`](evaluation/results/v33_round4_2026-12-11_ab_summary.json), [`v33_round3_2026-12-10_ab_summary.json`](evaluation/results/v33_round3_2026-12-10_ab_summary.json), and [`v33_cognitive_fidelity_2026-12-09_ab_summary.json`](evaluation/results/v33_cognitive_fidelity_2026-12-09_ab_summary.json)) scores **`100%` (`58 / 58` at `1.0000`)** — improving all 6 Track-12 Round-8 gates (`0.0000 -> 1.0000`) with zero regressions across Tracks 1–11 and zero hot-path latency regression:

| Track / Benchmark | Control (`090bf18` Pre-Round-8) | Treatment (`v3.4` Round 8) | Delta |
| :--- | :---: | :---: | :---: |
| **Quality: Tracks 1–11 (`52` Rounds 1–7 + Waves 1–6 metrics)** | `1.0000` (`52 / 52`) | **`1.0000` (`52 / 52`)** | **`+0.0000`** (zero regressions) |
| **Quality: Track 12 (`6` Round-8 safeguards)** | `0.0000` (`0 / 6`) | **`1.0000` (`6 / 6`)** | **`+1.0000`** (`+1.0000` on all 6 checks) |
| **Perf: Embedded SQLite Write / Read (`p50`)** | `1.69ms` / `23.72ms` | **`1.66ms`** / `23.97ms` | **`-1.9%`** write / `+1.1%` read |
| **Perf: Reranker (50) / Packet Builder (30) / Constraints (`p50`)** | `5.03ms` / `1.17ms` / `0.057ms` | `5.12ms` / **`1.16ms`** / **`0.057ms`** | `+1.9%` / **`-0.7%`** / **`-0.5%`** |

> For historical `v3.0` / `v3.1` runs, cloud judge ablations (`gpt-4o + gemini-2.5-flash`, `Qwen3.5-9B + gpt-5.2`), 4-axis cognitive breakdowns, full 12-metric + 5-track A/B tables, and CLI reproduction scripts, see [docs/evaluations.md](./docs/evaluations.md) and [evaluation/EVALUATION_REPORT.md](./evaluation/EVALUATION_REPORT.md).

---

## Testing & Admin Dashboard

```bash
pytest tests/unit -q                                              # 1,469 hermetic unit tests (no DB/LLM)
pytest tests/integration tests/e2e packages/py-cml/tests -q       # 427 integration, e2e & SDK tests
python scripts/test_memory_quality.py                             # full-stack LLM-as-judge check
```

CML ships a zero-dependency single-page **Admin Dashboard** at **[http://localhost:8000/dashboard/](http://localhost:8000/dashboard/)** (authenticate with `AUTH__ADMIN_API_KEY`):

| Page | What It Shows |
| :--- | :--- |
| **Overview** | KPI cards (memories, semantic facts, tenants), request sparkline, reconsolidation queue status |
| **Tenants & Sessions** | Per-tenant memory/fact counts, active Redis sessions with TTL |
| **Memory & Facts Explorer** | Searchable tables, bulk archive/silence/delete, inline write panel, supersession lineage, JSON export |
| **Knowledge Graph** | Interactive `neovis.js` entity-relation graph explorer with depth control |
| **Retrieval Test** | Interactive query workbench showing scored results, retrieval sources, supersession badges, and lineage |
| **Components & Config** | Live PostgreSQL/Neo4j/Redis health, embedding/server metadata, and inline feature-flag editor |
| **Management** | One-click Consolidation, Forgetting, and Reconsolidation job triggers with run history |

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| [docs/architecture.md](./docs/architecture.md) | 8 neuroscience foundations, 4-pathway ecphory, `MemoryType` taxonomy, ActiveCML & `src/` module mappings |
| [docs/usage.md](./docs/usage.md) | Full REST API, installation, `.env` reference, `curl` & SDK examples, dashboard & operations |
| [docs/evaluations.md](./docs/evaluations.md) | Historical `v3.0`/`v3.1` runs, 4-axis & ability-pillar breakdowns, latency benchmarks & CLI reproduction |
| [docs/STATE.md](./docs/STATE.md) | Verified architectural state & subsystem inventory |
| [packages/py-cml/README.md](./packages/py-cml/README.md) | `py-cml` `3.4.0` Python SDK (sync, async, and embedded SQLite) |
| [tests/README.md](./tests/README.md) | Test suite layout, markers, and local verification guide |
| [evaluation/EVALUATION_REPORT.md](./evaluation/EVALUATION_REPORT.md) | Detailed LoCoMo-Plus, LongMemEval-V2 & Subconscious Recall methodology |
| [CHANGELOG.md](./CHANGELOG.md) | Release history (`3.4.0` latest) |

---

<div align="center">

*"Memory is the diary that we all carry about with us."* — Oscar Wilde

**CML v3.4 transforms that diary into a living whole-brain system that encodes, consolidates, recalls subconsciously, simulates, adapts, and gracefully forgets.**

<br/>

![GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-A42E2B?style=for-the-badge&logo=gnu&logoColor=white)

</div>
