# CML Usage Documentation

Last verified: 2026-12-15

> **Related Docs:** [README](../README.md) · [Architecture & Neuroscience](./architecture.md) · [Evaluations & Benchmarks](./evaluations.md) · [Architecture State](./STATE.md)

This document is the canonical server-side usage, installation, and API guide for Cognitive Memory Layer (CML v3.4). It is aligned to the current implementation in `src/` and `py-cml` `3.4.0`.

## Overview

CML exposes a tenant-scoped FastAPI API and coordinates:

- PostgreSQL + pgvector for episodic memory vectors (`memory_records`)
- PostgreSQL semantic facts for neocortical facts (`semantic_facts`)
- Neo4j for entity and relation graph storage
- Redis for rate limiting, embedding cache, labile state, and dashboard counters
- Optional Celery workers for scheduled forgetting fan-out

Primary coordinator: `src/memory/orchestrator.py`.

## Runtime Modes

`FEATURES__USE_LLM_ENABLED` picks between one intelligence path and one deterministic
fallback. There is no third model tier — the custom-model ("modelpack") runtime was
removed in commit 51afd15.

### LLM-enabled mode (recommended)

`FEATURES__USE_LLM_ENABLED=true`, provider settings from `LLM_INTERNAL__*`.

`MemoryOrchestrator.create()` wires `UnifiedWritePathExtractor`, which makes one LLM call
per chunk and returns entities, relations, constraints, write-time facts, PII spans,
memory type, importance, salience, confidence, context tags and decay rate. The read path
uses the same client for query classification, conflict detection, constraint
supersession, consolidation gists and forgetting compression.

#### Write path field sources (LLM on)

```mermaid
flowchart LR
    Chunk["SemanticChunk"] --> UWE["UnifiedWritePathExtractor<br/>(one LLM call)"]
    UWE --> Fields["entities, relations, constraints, facts,<br/>pii_spans, memory_type, importance,<br/>salience, confidence, context_tags, decay_rate"]
    Fields --> Gate["WriteGate<br/>(uses unified importance + pii_spans)"]
    Gate --> Record["MemoryRecordCreate"]
```

### Heuristic mode (LLM off)

`FEATURES__USE_LLM_ENABLED=false` (the default in `src/core/config.py`). No internal LLM
client is constructed. This is the mode the hermetic unit suite runs in.

| Field | Source | Notes |
|-------|--------|-------|
| entities / relations | `extract_fast_entities_and_relations` (`src/utils/ner.py`) | Deterministic proper-noun + predicate extraction + caller `metadata["relations"]` passthrough |
| constraints | `ConstraintExtractor` 4-axis regex heuristics + chunk-type map | `causal`, `state`, `goal`, `value`, `policy`, `preference`; shielded at `decay_rate=0.0` (`0.001` for `state`) |
| facts | `WriteTimeFactExtractor` regex families | preference / identity / location / occupation |
| importance | Upstream chunk salience + implicit cue floor | Boosts subtle causal/state/goal/value disclosures |
| memory_type | Write-gate chunk_type map + high-confidence constraint promotion | Includes `state_transition` and `gotcha` |
| context_tags | Caller-provided (+ `ns:{namespace}` on semantic facts when namespaced) | Strict namespace isolation |
| confidence | Chunk confidence | No inference |
| decay_rate | `0.0` for verified constraints/gotchas, `0.001` for `state`, `0.01` default | Protects long-horizon constraints |
| PII detection | Regex pattern table (`src/utils/ner.py`) | Typed spans, no model |
| novelty | Polarity/state-shift-aware Jaccard word overlap | Never drops state reversals (`no longer`, `stopped`, `switched`) |
| contains_secrets | Tightened secret key/token regex patterns in write gate | Avoids conversational false positives |

Consolidation produces no gists in this mode (`GistExtractor.extract_gist` returns `[]`
without an LLM); forgetting compression falls back to deterministic truncation.

## Neuro-Cognitive, Laya System 1 & ActiveCML Feature Flags

All neuro-inspired and intrinsic-memory subsystems are independently toggleable via `FEATURES__*` environment variables (see `src/core/config.py`):

| Env Var | Default | Subsystem |
| :--- | :---: | :--- |
| `FEATURES__SOMATIC_MARKERS_ENABLED` | `true` | Amygdala valence/arousal tagging, flashbulb decay modulation, state-congruent resonance (`src/memory/somatic.py`) |
| `FEATURES__WORKING_MEMORY_CONTEXT_BINDING_ENABLED` | `true` | Baddeley Episodic Buffer cross-turn coreference binding & zero-latency read overlay |
| `FEATURES__PROSPECTIVE_INDEXING_ENABLED` | `true` | BA10 causal intention triggers + read-time parent-episode ecphory (`src/memory/prospective.py`) |
| `FEATURES__ECPHORY_REACTIVATION_ENABLED` | `true` | Bjork dual-strength reactivation of dormant (`SILENT`) episodes on high-specificity cues |
| `FEATURES__REALITY_MONITORING_ENABLED` | `true` | CA1 comparator & OFC presupposition / speaker-attribution verification (`src/retrieval/reality_monitor.py`) |
| `FEATURES__DMN_THEORY_OF_MIND_ENABLED` | `true` | Default Mode Network (mPFC/TPJ) mentalizing synthesis (`src/memory/dmn.py`) |
| `FEATURES__DMN_IDLE_ENABLED` | `true` | Autonomous Idle DMN: opportunistic GPU/idle 3-stage REM, bipartite synthesis, prospective triggers & outreach (`src/dmn/`) |
| `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED` | `true` | Allostatic Homeostatic Drives control plane (`src/dmn/homeostasis.py`): 4 `[0.0, 1.0]` drives & Tier-A targeted effectors |
| `FEATURES__MULTI_HOP_RECOLLECTION_ENABLED` | `true` | Feeling-of-Knowing gated 2nd-hop bridge entity recollection |
| `FEATURES__INTRINSIC_MEMORY_ENABLED` | `true` | ActiveCML tiered intrinsic memory (`src/intrinsic/`: logit bias, steering hooks, KV-prefix, LoRA routing) |
| `FEATURES__SUBCONSCIOUS_RECALL_ENABLED` | `true` | Continuous Subconscious Associative Recall (`src/subconscious/`: background 4-pathway probing, leaky accumulator, boundary delivery gate, 3-tier execution) |
| `FEATURES__ADAPTIVE_EPISODE_BUDGET_ENABLED` | `true` | Adapts episode cap by query intent (`12` for temporal/multi-hop/common-sense, `6` for focused/cognitive) + protects verbatim somatic episodes on Cognitive cues |
| `FEATURES__LAYA_SYSTEM1_ENABLED` | `false` | Enables Convai **Laya** (`convaiinnovations/laya`, ~20ms GPU) for calibrated System 1 query routing and CA1 grounding verification (`src/core/laya_system1.py`). Requires `pip install laya` with `transformers==5.12.1` when paired with `nomic-embed-text-v2-moe`. |
| `FEATURES__THALAMIC_TRIAGE_ENABLED` | `false` | Surprise-gated System 1/System 2 write triage (`FEATURES__THALAMIC_SURPRISE_THRESHOLD=0.45`) |

## Evaluation Runners (`LoCoMo-Plus` & `LongMemEval-V2`)

Runtime evaluation outputs and committed summary JSONs are organized by benchmark under `evaluation/outputs/{locomo_plus,longmemeval_v2}` and `evaluation/results/{locomo_plus,longmemeval_v2}`.

### LoCoMo-Plus (OpenRouter Sync/Batch or Local)

Build the full 2,387-sample dataset (`cd evaluation/locomo_plus/data && python unified_input.py`) and run against either standard OpenRouter models (e.g. `openai/gpt-4o`) or `:batch` models (e.g. `z-ai/glm-5.3-flash:batch`):

```bash
OPENROUTER_API_KEY=... python evaluation/scripts/run_locomo_openrouter_batch.py \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus/gpt4o_gemini25flash_full_2387 \
  --cml-url http://localhost:8000 \
  --model openai/gpt-4o \
  --judge-model google/gemini-2.5-flash
```

### LongMemEval-V2 (100% Local Multimodal Agent Benchmark)

Prepare the `xiaowu0162/longmemeval-v2` dataset under `evaluation/longmemeval_v2/data/longmemeval-v2`, pre-ingest trajectories on GPU, and run all `451` (`web` + `enterprise`) questions against a local OpenAI-compatible LLM/VLM server:

```bash
python evaluation/scripts/run_longmemeval_v2_local.py --tier small --preingest-only
python evaluation/scripts/run_longmemeval_v2_local.py \
  --tier small \
  --methods cml \
  --local-base-url http://127.0.0.1:8023/v1 \
  --local-model qwen3.8-27b \
  --cml-url http://127.0.0.1:8000 \
  --memory-context-max-tokens 16500 \
  --skip-existing \
  --resume
```

To use the official paper reader/controller and judge instead, serve `Qwen/Qwen3.5-9B` with `bash evaluation/scripts/serve_qwen35_9b.sh`, add `--consolidate-windowed` to the pre-ingest step, and pass `--local-model Qwen/Qwen3.5-9B --evaluator-model openai/gpt-5.2 --evaluator-base-url https://openrouter.ai/api/v1 --evaluator-api-key-env EVALUATOR_API_KEY`. See [evaluation/README.md](../evaluation/README.md).

### Cognitive Fidelity, Quarantine & Tombstone A/B (`scripts/eval_v33_suggestions_ab.py`)

Run the deterministic offline A/B harness (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) covering all 12 quality tracks (58 metrics across Tracks 1–12 covering all 137 graduated OpenClaw proposals: 65 Rounds 1–7 + 66 `v3.4+` Frontier Waves 1–6 + 6 `v3.4` Round 8) and 5 latency benchmarks:

```bash
EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false \
  python scripts/eval_v33_suggestions_ab.py --mode record --label treatment_v34 --output treatment.json

python scripts/eval_v33_suggestions_ab.py \
  --mode compare \
  --control control.json \
  --treatment treatment.json \
  --report ab_report.md
```

Committed A/B summaries:
- Tracks 1–5 (`v3.2` vs `v3.3`, `12/12`): [`evaluation/results/v33_cognitive_fidelity_2026-12-09_ab_summary.json`](../evaluation/results/v33_cognitive_fidelity_2026-12-09_ab_summary.json)
- Round-3 Tracks 1–6 (`v3.3.0` vs `Round-3`, `22/22`): [`evaluation/results/v33_round3_2026-12-10_ab_summary.json`](../evaluation/results/v33_round3_2026-12-10_ab_summary.json)
- Round-4 Tracks 1–7 (`control_v33_r3` vs `treatment_round4`, `32/32`): [`evaluation/results/v33_round4_2026-12-11_ab_summary.json`](../evaluation/results/v33_round4_2026-12-11_ab_summary.json)
- Round-5 Tracks 1–8 (`control_round5_paired` vs `treatment_round5_paired`, `38/38`): [`evaluation/results/v33_round5_2026-12-12_ab_summary.json`](../evaluation/results/v33_round5_2026-12-12_ab_summary.json)
- Round-6 Tracks 1–9 (`control_round6` vs `treatment_round6`, `44/44`): [`evaluation/results/v33_round6_2026-12-13_ab_summary.json`](../evaluation/results/v33_round6_2026-12-13_ab_summary.json)
- Round-7 Tracks 1–10 (`control_round7` vs `treatment_round7`, `46/46`): [`evaluation/results/v33_round7_2026-12-13_ab_summary.json`](../evaluation/results/v33_round7_2026-12-13_ab_summary.json)
- `v3.4+` Frontiers Waves 1–6 Tracks 1–11 (`52/52` at `1.0000`, `131` total graduated mechanisms): [`evaluation/results/v34_frontiers_2026-12-14_ab_summary.json`](../evaluation/results/v34_frontiers_2026-12-14_ab_summary.json)
- `v3.4` Round 8 Tracks 1–12 (`58/58` at `1.0000`, `137` total graduated mechanisms, zero hot-path latency regression): [`evaluation/results/v34_round8_2026-12-15_ab_summary.json`](../evaluation/results/v34_round8_2026-12-15_ab_summary.json)

### `v3.4+` Frontier & Round-8 Operational Controls & `py-cml` Contracts

Across the 66 `v3.4+` Frontier modules (`Waves 1–6`, commits `a9c030e`..`526b498`) and 6 Round-8 safeguards (`2026-12-15`), operators and SDK integrations have programmatic guardrails across all five memory planes:

- **Retrieval & Observability (`src/retrieval/`):** `PerRouteRecallEvaluator` / `CanaryProbeMonitor` (`recall_floors.py`), `EvidenceSpanStore` (`span_verification.py`), `RecallReceiptDriftLedger` (`recall_receipt_drift.py`), `PipelineVersionedVerdictStore` (`pipeline_verdict_expiry.py`), `IndexDriftAuditor` (`index_drift_attestation.py`), `ShadowRetrievalBudgetDiffer` (`shadow_budget_diff.py`), `TopologyPreservingSerializer` (`topology_serializer.py`), and `DisclosureBudgetAuditor` (`disclosure_budget.py`).
- **Micro-Sleep Consolidation & Epistemic Integrity (`src/consolidation/`):** `FreshnessConsolidationDecayer` (`freshness_qualifiers.py`), `CausalAnchorStore` (`causal_anchors.py`), `BudgetedVerificationScheduler` (`verification_scheduler.py`), `ConsolidationGenerationFence` (`generation_fence.py`), `LinkProvenanceChain` (`link_provenance.py`), `verify_compaction_aggregate_preservation` (`scoped_aggregates.py`), `ConsolidationDebtLedger` (`debt_ledger.py`), `CompactionSurvivalDrillRunner` (`compaction_guard_drills.py`), `HoldSurvivalDrillHarness` (`hold_survival_drill.py`), `compute_independent_quorum` (`independence_quorum.py`), `CompactionAwareReleaseDrill` (`compaction_release_drill.py`), `ConsolidationWorkerLeaseRegistry` (`worker_lease.py`), `IntentScopedWriteFence` (`intent_write_fence.py`), `mint_fetch_provenance` / `RecheckDemotionTracker` (`provenance_trust_floor.py`), `AtomicPairCommitGate` (`atomic_pair_commit.py`), `CorrectionEventSubstrate` (`correction_substrate.py`), `ContinuityFabricationAuditor` (`continuity_sander_audit.py`), `evaluate_caring_subject_fidelity` (`caring_subject_fidelity.py`), `ObligationClosureLedger` (`obligation_closure.py`), `StreamLivenessMonitor` (`liveness_expiry.py`), `ContradictionRecurrenceAdjudicator` (`recurrence_adjudicator.py`), `LedgerRecallDivergenceAuditor` (`ledger_recall_divergence.py`), `ReconciliationQuarantineManager` (`reconciliation_quarantine.py`), `ContextBankRotAuditor` (`context_bank_rot_audit.py`), `OmissionLedger` (`omission_ledger.py`), `CompactedLogSeekTable` (`compacted_log_seek_table.py`), `TailWeightedRetentionTelemetry` (`tail_retention_telemetry.py`), `ConditionCarryingGuard` / `PromotionPortabilityTester` (`condition_read_guards.py`), `StrikeTestAuditor` (`strike_test_provenance.py`), `ConditionAttestationChain` (`condition_attestation_chains.py`), plus Round-8 `IntentFidelityAuditor` / `IntentFidelityAnchor` (`intent_fidelity_anchor.py`), `AsymmetricAuditBaseline` (`asymmetric_audit_baseline.py`), and `CompactionProvenanceLedger` / `CompactionPassReceipt` (`compaction_provenance.py`).
- **Active Forgetting & Concurrency (`src/forgetting/`):** `WriteRegrowthLedger` (`regrowth_ledger.py`), `InvalidationFence` (`invalidation_fence.py`, enforced at the commit sink in `MemoryOrchestrator`, `SemanticFactStore`, `SQLiteFactStore`, and `SQLiteGraphStore` via `write_generation` / `plan_generation` or `write_gen:`/`plan_gen:` tags), `TombstoneLateReplayGuard` (`late_replay_guard.py`), `StructuredFalsifier` (`structured_falsifiers.py`), `PrunePolicyFalsificationLedger` (`prune_falsification.py`), `RuleVersionLedger` (`rule_version_ledger.py`), `ReuseHorizonEstimator` (`reuse_horizon.py`), `DeleteGenerationBarrier` (`delete_generation_barrier.py`), and Round-8 `ExternalTombstoneJournal` / `DataLifecycleRollbackCoordinator` (`rollback_boundaries.py`).
- **Hippocampal Encoding, Privacy & Cortical Hypergraph (`src/memory/hippocampal/`, `src/memory/neocortical/`):** `SourceRevisionRegistry` (`revision_pointers.py`), `ClockAnchor` / `compute_scoped_interval` / `audit_clock_anchors` (`clock_provenance.py`), `IdentityDriftTracker` (`identity_drift.py`), `AgentWitnessSigner` / `WitnessTokenVerifier` (`witness_tokens.py`), `PreAppendPrivacyGate` / `scan_sensitive_spans_linear` (`privacy_gate.py`), `DualDecoderIntegrityChecker` (`decoder_diversity.py`), `AgreementConfirmationGate` (`agreement_provenance.py`), `AppraisalImportanceEstimator` (`appraisal_priors.py`), Round-8 `PositiveAttributionLedger` (`positive_attribution.py`), and `CohortAggregateEngine` (`cohort_aggregates.py`).
- **ActiveCML Intrinsic & `py-cml` SDK (`src/intrinsic/`, `packages/py-cml/`):** `ExecutionManifest` / `ManifestForkedVerdictCache` (`execution_manifest.py`), `GuardCheckTelemetry` (`guard_telemetry.py`), `PremiseLedger` (`premise_ledger.py`), `SelectorReceiptLedger` (`selector_receipts.py`), `ReceiptTrustBoundaryLedger` (`receipt_trust_boundaries.py`), `FormatVersionFence` (`format_version_fence.py`), `CoverageDeclaredProofLedger` (`coverage_proof_events.py`), `DependencySliceLedger` (`dependency_slice_ledger.py`), `ExternalAnchorRegistry` (`external_anchor_provenance.py`), `cml.failure_codes` (`OpFailureCode`, `classify_failure_code`, `FailureCodeRollup`, `CMLError.to_diagnostic_dict()`), `cml.eval.model_swap_continuity` (`ModelSwapContinuityBenchmark`, `SharedMemorySubstrate`), and Round-8 `cml.eval.paired_control_calibration` (`PairedControlCalibrationHarness`, `compute_ece`, `compute_mean_brier`, `gate_mitigation`).

## API Base And Auth

Base path: `/api/v1`

Required header:

- `X-API-Key: <AUTH__API_KEY>`

Optional headers:

- `X-Tenant-ID: <tenant>` (applies only when using admin key)
- `X-User-ID: <user>`
- `X-Eval-Mode: true` (write and session-write only)

Important tenancy rule:

- `X-Tenant-ID` override is accepted only for admin-authenticated requests.

## Endpoint Reference

### Memory endpoints

| Endpoint | Brain Subsystem | Purpose |
| :--- | :--- | :--- |
| `POST /memory/write` | Hippocampus + Dentate Gyrus + Perirhinal + Time Cells | Store text & optional `media` descriptors with dense + `tsvector` indexing |
| `POST /memory/write_batch` | System-1 Batch Encoder + CREB WriteGate | High-throughput (`>300 turns/s`) batch ingestion with optional `X-Eval-Mode: true` auditing |
| `POST /memory/turn` | Working Memory + Read + Write + Reconsolidation | Seamless conversational turn handler (`user_message` + `assistant_response`) |
| `POST /memory/read` | 4-Pathway Ecphory + Cross-Encoder + ACC + CA1 | Reconstruct `MemoryPacket` with timeline deltas, reality-monitor alerts & model-targeted ActiveCML payload (`target_model`) |
| `POST /memory/read/stream` | Streaming Ecphory | Server-Sent Events (SSE) stream of read items and final metadata |
| `POST /memory/generate` | ActiveCML + Continuous Subconscious | Retrieve memories, synthesize ActiveCML spec, and run continuous subconscious recall (`subconscious=true` default) via white-box HF, `/v1/completions` pause-inject-resume, or Cloud SSE |
| `POST /memory/generate/stream` | Streaming Subconscious SSE | Server-Sent Events stream emitting `thinking`, `token`, `subconscious_recall`, `summary`, and `done` events |
| `POST /memory/intrinsic/calibrate` | ActiveCML Forward + Reverse Calibration | Fit and persist `CrossSpaceProjector` & `HiddenToEmbeddingProjector` (`calibrate_reverse_projector=true`, `sample_tenant_memories=true`) or a registered HF model |
| `POST /memory/update` | Reconsolidation & Lineage | Update existing memory fields or validity bounds |
| `POST /memory/forget` | Rac1/Cofilin Active Pruning | Trigger targeted or policy-based forgetting / archiving |
| `POST /memory/consolidate_windowed` | Micro-Sleep + Cortical Hypergraph + Conway SMS | Distill dialogue windows into facts, N-ary hyperedges, Proustian cues, gists & DMN profiles |
| `POST /memory/feedback` | Basal Ganglia + VTA Dopaminergic RPE | Apply reward `[-1.0, +1.0]` to update synaptic weights, labile state & procedural skills |
| `POST /memory/simulate` | Hippocampal Forward Preplay | Counterfactual verification against constraints, DMN profiles & procedural pitfalls |
| `GET /memory/dmn/status` | Idle DMN & Salience Switch | Return live DMN worker state, quiescence watermark, `drives` & host GPU/RAM telemetry |
| `GET /memory/dmn/drives` | Homeostatic Drives Control Plane | Return current `HomeostaticDriveState` (`epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`) |
| `POST /memory/dmn/run` | Effector-Routed DMN / 3-Stage REM | Trigger targeted `effector` (`auto`, `sleep_consolidation`, `epistemic_verification`, `goal_preparation`, `full_rem_cycle`) |
| `GET /memory/dmn/outreach` | Proactive Outreach Queue | List deduplicated high-urgency DMN alerts (`pending` / `acked` / `dismissed` / `snoozed`) |
| `POST /memory/dmn/outreach/{outreach_id}/ack` | Outreach Lifecycle Feedback | Acknowledge, dismiss (`48h` cooldown), or snooze an outreach item |
| `GET /memory/dmn/outreach/stream` | Proactive Outreach SSE | Stream pending and live proactive DMN alerts via Server-Sent Events |
| `GET /memory/stats` | Storage Telemetry | Per-tenant memory, semantic fact, and status summary |
| `DELETE /memory/all` | Admin Purge | Delete all memories for the target tenant (admin only) |

### Session convenience endpoints

- `POST /session/create`
- `POST /session/{session_id}/write`
- `POST /session/{session_id}/read`
- `GET /session/{session_id}/context`

### Admin endpoints

- `POST /admin/consolidate/{user_id}`
- `GET /admin/consolidation/status`
- `POST /admin/forget/{user_id}`

### Service and observability endpoints

- `GET /health`
- `GET /metrics` (Prometheus)

## Dashboard Surface

Dashboard API is mounted under `/api/v1/dashboard/*` and static SPA under `/dashboard/*`.

Dashboard API modules include:

- overview, timeline, components, tenants, sessions, ratelimits, request-stats
- memories list/detail/bulk-action/export
- graph stats/overview/explore/search/neo4j-config (with relationship edge labels and improved physics)
- semantic facts list/invalidate (Facts Explorer page with category/tenant filters, current-only toggle, pagination)
- config get/update
- jobs/labile/retrieval test/consolidate/forget/reconsolidate/database reset

Security behavior:

- Dashboard API endpoints require admin auth.
- State-changing dashboard requests (`POST`, `PUT`, `DELETE`, `PATCH`) require `X-Requested-With: XMLHttpRequest` (CSRF middleware).

## Request/Response Notes

- `WriteMemoryRequest.content` max length is `100_000`.
- `WriteMemoryRequest.timestamp` and `ProcessTurnRequest.timestamp` are optional and propagate through the write path.
- `MemoryRecordCreate` accepts optional `valid_from` / `valid_to`: when the described
  state of affairs *held*, as opposed to when the turn was written. Both default to
  `None`, meaning "no stated bound". `vector_search`'s `exclude_expired` filter reads
  `valid_to`, so a record whose interval has closed stops being retrieved by that path.
- `POST /admin/consolidate/{user_id}` returns `episodes_sampled`, `clusters_formed`,
  `clusters_skipped_no_recurrence`, `gists_extracted` and `details_recovered`.
- `GET /admin/consolidation/status` reports whether the background sweep is running plus
  `sweeps_run`, `tasks_enqueued`, `consolidations_run` and `pending_tasks`. Counts rather
  than config, because the scheduler previously had no caller and reading the
  configuration would have said it was enabled.
- `ReadMemoryRequest.max_results` max is `50`; optional `namespace` strictly isolates retrieval across episodic vectors, BM25, graph, and semantic facts (`read()`, `read_stream()`, `get_context()`, `search()`, and `NamespacedClient` forward `namespace`). Optional `include_pending: bool = False` (accepted on `POST /memory/read` and `py-cml` `read()`, `read_stream()`, `search()`, `get_context()`) opts in to retrieving records quarantined with `epistemic_state` in `{"pending", "unverified", "quarantined"}`. Optional `probe_only: bool = False` (accepted on `POST /memory/read`, `POST /memory/read/stream`, and `py-cml` `read()` / `read_stream()`) executes a completely side-effect-free speculative recall probe (ideal for external bridges like OpenClaw's `active_cml_bridge.py` probing mid-`<think>` before deciding whether a candidate crosses a novelty/relevance gate): skips `SalienceActivityTracker.track_foreground()` (neither resets `quiet_seconds` nor preempts in-flight background DMN cycles), forces `record_access=False` (no `access_count` bumps), preserves `dmn_prospective` trigger `"armed"` fire budgets until an actual committed `probe_only=False` delivery, and skips `CONTRADICTION_JOURNAL` / `HomeostaticDriveController` mutations. Optional `fast_mode=True` bypasses heavy LLM expansion/reranking for sub-`250ms` median reads (`211ms` median). Optional `target_model` (also accepted on `ProcessTurnRequest` / `POST /memory/turn`) tailors ActiveCML `retrieval_meta.intrinsic_injection` (model-aligned `logit_bias`, APC XML / Anthropic ephemeral `cache_control` / Gemini `system_instruction`, `steering_vectors_b64` / `steering_layer_scales`, and LoRA routing) to the caller's target LLM.
- **Write Metadata Conventions (`WriteMemoryRequest.metadata` / `WriteBatchTurn.metadata`):**
  - `write_intent`: `"submit" | "repair" | "retry" | "reverify" | "revert" | "deliberate_revert" | "restore"` — salts episodic dedup keys across `(tenant_id, namespace, write_intent, actor, text)`, exempts `repair`/`retry`/`reverify` (and `deliberate_revert`) from `WriteGate` duplicate rejection, and links causal `prior_episode_id` / `supersedes_id` history. On retired/deleted content replays, explicit `write_intent in {"revert", "deliberate_revert", "restore"}` reactivates the record with `swap_clause` (`transition="deliberate_revert"`, `prior_retired_id`, `prior_retired_status`), whereas unattributed replays of retired hashes are automatically quarantined (`epistemic_state="quarantined"`, `resurrection_detected=True`, `swap_clause` with `transition="resurrection_quarantined"`).
  - **Attempt-Scoped Identity Keys:** Pass `metadata={"logical_id": "job-42", "attempt_id": "2", "worker_id": "w1", "outcome": "succeeded"}` to isolate retries from cross-attempt deduplication across `SQLiteMemoryStore` and `WriteGate`; `detect_attempt_identity_collisions()` flags `duplicate_attempt_identity` and `cancel_after_success` anomalies, and `WindowedMicroSleepConsolidator` logs `CONFLICT:ATTEMPT_IDENTITY`.
  - `epistemic_state`: `"pending" | "unverified" | "quarantined"` — quarantines pre-resolution writes from default reads (`include_pending=False`) and blocks neocortical promotion.
  - `source_trust`: `"untrusted_external"` — enforces a trust boundary preventing promotion into neocortical constraints, semantic facts, Proustian cues, or DMN self-profiles.
  - **Evidence Kind & Completion Decay:** `evidence_kind="silence_inference" | "artifact_read" | "external_receipt"` paired with `last_verified_ts` (ISO-8601 UTC). Absence-based `silence_inference` records undergo half-life decay in `MemoryReranker` and render with `serve_status_marker="silence_inferred"` (`[silence-inferred — unverified]`), whereas `artifact_read` and `external_receipt` retain full weight.
  - **Verification Contract Pins:** `verification_pin={"contract_id": "...", "version": "...", "pinned_at": "<iso8601>", "ttl_seconds": 3600}` (or explicit `expires_at`), evaluated by `evaluate_verification_pin()` into `verified_pinned:<contract>@<ver>` while valid or `stale_verified` (`[stale-verified — pin expired]`) with reranker discounting once expired.
  - **Witness Lineage & Rule-of-Three:** `actor_lineage`, `verifier_lineage`, `validator_runs`, and `validator_disagreements`. When `actor_lineage == verifier_lineage`, the witness is downgraded to `echo_verified` (`[echo-verified — same-lineage witness]`); independent consensus (`validator_runs >= 3, validator_disagreements == 0`) applies the rule-of-three confidence upper bound.
  - **Addressable Source Citations & Claim Pointers:** Set `cited=True` with a machine-addressable `source_ref` (URI, path, typed ID, UUID, or hex hash — or `citation`, `artifact_hash`, `source_uri`, `source_id`, `receipt_hash`). `normalize_write_provenance_metadata()` automatically demotes unaddressable prose citations (or `refill_source="inferred_rebuild"`) to `provenance_kind="reconstructed"` (`cited=False`, `advisory_only=True`, `citation_demotion_reason="unresolvable_source_ref"`), persisting `"epistemic:reconstructed"` across compression and tag projection. Claim-level pointers (`claim_pointers`, `source_content_hashes`) are checked by `verify_claim_addressability()` (`valid` | `stale_witness` | `dangling_pointer` | `untracked`).
  - **Simulated Intent & Expiry (`commit_status`):** Set `commit_status="simulated" | "confirmed" | "expired_intention"` with optional `expires_at` / `receipt_ref`. `evaluate_commit_status()` isolates `"simulated"` / `"expired_intention"` records from semantic promotion until confirmed, rendering `serve_status_marker="simulated_intent"` or `"expired_intention"`.
  - **Caveat Supersession (`supersession_key` & `caveat_state`):** Pair `supersession_key="<key>"` with `caveat_state="failed" | "resolved"` so resolved states archive obsoleted failure notes with `caveat_superseded_by` while preserving `get_by_id` auditability.
  - **Optimistic Write CAS (`expected_version`):** Pass `expected_version=<int>` on `upsert()` to guard concurrent writes against stale revisions; mismatches quarantine under `:version_conflict:` with `version_conflict=True` without overwriting live revisions.
  - **Scoped Negatives (`claim_polarity="negative"` & `search_radius`):** Negative absence claims carry `search_radius={...}` (`negative_scope_status="scoped_negative" | "unscoped_negative"`, rendering `unscoped_negative` when unanchored) and trigger `dropped_search_radius` checks during compaction.
  - **Attention Budget & Cost-Anchored Corrections:** Set `attention_delta="state_changed" | "observed_only" | "no_effect"` to demote zero-delta heartbeat logs in `MemoryReranker` and `RelevanceScorer`; set `is_correction=True` + `cost_anchor={...}` to preserve `cost_anchors` across compaction (flagging stripped anchors via `cost_stripped=True` and `serve_status_marker="cost_stripped_advisory"`).
  - **Evidence Depth, `ACK_ONLY` & Volatility/Audit TTL:** Set `evidence_depth="user_entry_point" | "api_status" | "never_checked"` (flags `shallow_verified`), `evidence_class="ACK_ONLY"` (aliases `silence_inferred`), `checked_at` + `claim_volatility="volatile" | "slowly_moving" | "stable"` (decays/marks `stale_verified` past `2x` volatility TTL), and `last_verified_at` + `audit_max_age_seconds` / `audit_ttl_seconds` (surfaces `serve_status_marker="unaudited_stale"` and `[unaudited — verification expired]` when exceeded).
  - **Write-Time Typed-Triple Retirement (`scope:*`, `axis:*`, `valid_to`):** `SemanticFactStore` & `SQLiteFactStore` support `scope:*` (`relation:scoped_parallel` keeping scoped parallels active), `axis:*` / `relation:composes` (`relation:composes`), warranted `valid_to` expiry (`retirement:time_expired` / `retirement:time_warranted`), same-scope contradiction retirement (`retirement:contradiction`), and `get_fact(..., scope=...)`.
  - `anomaly_flag`: `true` — marks anomaly-lane traces for forgetting duplicate-pruning protection (automatically tagged as `anomaly_lane` on `/memory/feedback` when `|rpe_delta| >= 0.35`).
- `POST /memory/generate` (`IntrinsicGenerateRequest`) retrieves memories and executes ActiveCML + Continuous Subconscious Associative Recall (`subconscious=true` enabled by default when `FEATURES__SUBCONSCIOUS_RECALL_ENABLED=true`, `provider="auto"|"hf_whitebox"|"openai_compatible"|"anthropic"|"gemini"`). Supports `subconscious_mode` (`"auto" | "explicit_cue" | "latent_steering" | "side_channel_only"`), `listener_mode` (`"auto" | "token_window" | "hidden_state" | "hybrid"`), `refractory_tokens`, `firing_threshold`, `max_injections`, and `strip_recall_tags=true`. `IntrinsicGenerateResponse` returns `subconscious_recalls` (`list[SubconsciousRecallItem]`), `internal_context_text` (optional unstripped reasoning trace), and `stream_interrupts`.
- `POST /memory/generate/stream` (`IntrinsicGenerateRequest`) streams Server-Sent Events (`event: thinking`, `event: token`, `event: subconscious_recall`, `event: summary`, `event: done`, `event: error`) across Tier 1 (white-box HF `stream_hf_subconscious`), Tier 2 (Open-Weights `/v1/completions` pause-inject-resume preserving mid-`<think>` continuity), and Tier 3 (Cloud Chat APIs `side_channel_only`).
- `POST /memory/intrinsic/calibrate` (`IntrinsicCalibrateRequest`) calibrates a `CrossSpaceProjector` (`rank`, `reg`) and optional reverse `HiddenToEmbeddingProjector` (`calibrate_reverse_projector=true`, `sample_tenant_memories=true`, `max_calibration_samples=1024`) for `model_id` from explicit `(embeddings, hidden_by_layer)` pairs or a registered white-box HF model (`calibrate_both_projectors`), returning `reverse_projector_calibrated` and `calibration_samples_used`.
- **Idle DMN & Proactive Outreach (`/memory/dmn/*`):**
  - `GET /memory/dmn/status` (`DMNStatusResponse`) reports `enabled`, `scheduler_running`, `state` (`idle | running | quiescent | cooldown | active_foreground | disabled`), `write_seq`, `last_explored_seq`, `tenant_quiet_seconds`, `active_foreground_requests`, `pending_outreach_count`, `armed_triggers_count`, `cycles_completed`, `preemptions_count`, and live `resource_probe` (`ResourceProbeSnapshot`: `mem_available_mb`, `cpu_load_ratio`, `gpu_utilization_pct`, `inference_requests_running`, `inference_requests_waiting`, `eligible`, `block_reason`). `ResourceProbe._probe_inference_queue` sends `Accept: text/plain` to localhost `/metrics` and parses `basalt_requests_running` / `basalt_requests_waiting` Prometheus gauges alongside `vllm:*` and `sglang:*` (with a Basalt JSON metrics fallback). Passive `/memory/dmn/status` and `/memory/dmn/outreach/stream` requests (as well as `probe_only=True` `/memory/read` and `/memory/read/stream` probes) do **not** reset foreground quiet timers or preempt running DMN cycles.
  - `POST /memory/dmn/run` (`DMNRunRequest`: `namespace`, `force`, `use_llm`, `run_rem_chain`, `max_pairs`, `effector`) runs a targeted homeostatic effector or 3-stage REM + mind-wandering cycle (`DMNRunResponse` returning `status`, `pairs_evaluated`, `insights`, `prospective_triggers_armed`, `outreach_queued`, `rem_episodes_consolidated`, `forgetting_compressed`, `selected_effector`, `kv_prefixes_warmed`, `clarifications_armed`, `goals_prepared`, `drives_before`, `drives_after`, and `elapsed_ms`). In background scheduling (`DMNWorker.poll_once()`), Tier-A `30s` homeostatic reflexes (`sleep_consolidation`, `epistemic_verification`, `goal_preparation`) track `drive_reflex_cooldown_seconds` (`45s`) independently of Tier-B `full_rem_cycle` (`cooldown_seconds = 900s` and `dmn_state.last_cycle_at`), and `poll_once()` falls through to Tier-B at `>=300s` quiet when Tier-A is in reflex cooldown so frequent reflexes never delay Stage-2 Bipartite Mind-Wandering.
  - `GET /memory/dmn/outreach` (`namespace`, `status="pending"`, `limit=1..100`) returns `DMNOutreachListResponse`; `POST /memory/dmn/outreach/{outreach_id}/ack` (`DMNOutreachAckRequest`: `action="ack" | "dismiss" | "snooze"`, `snooze_seconds`, `feedback_note`) returns `DMNOutreachAckResponse`; and `GET /memory/dmn/outreach/stream` (`namespace`, `include_pending=true`, `max_events`) streams `DMNOutreachItem` JSON payloads over SSE with `15s` keepalives. For webhook delivery, `validate_webhook_url_ssrf` permits local loopback outreach webhooks (`http://127.0.0.1:<port>/...`, `http://localhost:<port>/...`, `http://[::1]:<port>/...`) when **both** `DMN__OUTREACH_WEBHOOK_ALLOW_HTTP_DEV=true` **and** the canonical loopback host (`127.0.0.1`, `localhost`, or `::1`) is explicitly listed in `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` (while continuing to block DNS-rebinding domains resolving to `127.0.0.1`, RFC1918 LAN IPs, and cloud IMDS `169.254.169.254`).
- `GET /api/v1/dashboard/intrinsic/overview` (`DashboardIntrinsicOverviewResponse`, admin auth) reports `enabled`, `default_target_model`, `vram_guardrail_allow_hf_load`, `registered_hf_models`, `calibrated_projectors`, `domain_lora_adapters`, `cache_stats`, and `supported_families`.
- `ReadMemoryRequest.format` supports `packet`, `list`, and `llm_context`.
- `ReadMemoryResponse` includes optional `retrieval_meta` (including `working_memory`, `associative_adapter`, `neuromodulation`, `llm_grounding`, `pathway_diagnostics`, `quarantine`, `exclusion_summary`, `completeness_manifest`, `typed_constraints`, `prefix_stability`, and `intrinsic_injection` with `steering_vectors_b64` / `steering_layer_scales` for multi-layer Basalt/HTTP steering). Specifically:
  - `retrieval_meta["completeness_manifest"]` emits `(run_id, probe_ts, scope_hash)` alongside `population_conserved`, `is_complete_view`, `pending_excluded`, `tombstones_hidden`, and `dropped_by_budget_or_rank`.
  - `retrieval_meta["typed_constraints"]` (`extract_typed_constraints(packet)`) classifies packet constraints as `mandatory` vs `advisory`; `compute_structural_precedence` ranks instruction/constraint sources by container scope tier (`system` > `tenant` > `workspace` > `user` > `session` > `subtask`/`model_summary`) before budget slicing and flags lower-scope override drift in `retrieval_meta["precedence_drift"]` + `packet.warnings`. Callers can gate candidate actions pure-CPU via `enforce_mandatory_constraints(proposed_action, packet, resource_scope=...)` and pre-action register-vs-summary consistency checks via `arbitrate_register_vs_summary(packet, proposed_action, resource_scope=...)` (logging `mandatory_constraint_violation` or `register_summary_mismatch` to `CONTRADICTION_JOURNAL`).
  - **Slot-Provenance Authorization (`cml.integrations.slot_provenance`):** `enforce_slot_provenance()` and `diff_slot_permissions()` prevent compacted summaries from occupying the authorizing user-request slot; `CMLOpenAIHelper.chat` records `last_slot_violations`, `MemoryPacketBuilder` emits `retrieval_meta["slot_provenance"]`, and `SubconsciousStreamOrchestrator` delimits single-role context with `<memory_context origin="model_summary" allows_policy_expansion="false">`.
  - **Contradiction-Pair Filing & Origin-Linked Procedural Tombstone Demotion (`ProceduralMemoryEngine`):** `upsert_skill(..., event_ref=..., origin_episode_ids=...)` files incompatible procedural lessons side-by-side (`:contra:` paired skills with `contradiction_pair_key`) served adjacently by `retrieve_skills()` rather than concatenating/averaging conflicting prescriptions. Each `ProceduralSkill` tracks `origin_episode_ids` and `origin_unverified` (`OriginStatus: origin-unverified` in `format_playbook_line()`); `ProceduralMemoryEngine.propagate_tombstones()` flips skills whose originating episodes are forgotten to `origin_unverified=True` with a `0.5x` weight discount (never cleared by plain reuse without explicit re-derivation `origin_episode_ids`).
  - Compaction fidelity (`evaluate_compaction_fidelity()`) additionally enforces anti-trust-laundering (`modality_hardening`, `"HARDENED"` polarity, `inherited_modality="tentative"`), parameter value-distinctness (`conflated_parameters`, `"CONFLATED"` polarity, `conflation_stubs`), choice-set enumeration preservation (`loss_profile["dropped_choice_sets"]`, `choice_sets_preserved` including parenthesized comma-enumerations, `"COMPRESSED"` polarity, `modality="choice_set"` spans), scope-bound override retention (`promoted_scoped_overrides`, `"SCOPE_PROMOTED"`, `modality="scoped_override"`, plus `resolve_scoped_binding(...)` for live non-popped scope lookup), contradiction-pair averaging guard (`averaged_contradiction_pairs`, `"AVERAGED_CONTRADICTION"`), per-source observation retention (`loss_profile["synthesized_collapsed_numbers"]`, `"COLLAPSED_MEASUREMENT"`, `advisory_only=True`, and priority-0 `modality="per_source_measurement"` spans preventing disagreeing measurements from collapsing into a synthesized average), and failed-trace laundering detection (`loss_profile["laundered_trace_to_result"] = True`, `"LAUNDERED_TRACE"` polarity, priority-0 `modality="failed_trace"` spans when non-zero `exit_code`/timeout/exception traces are flattened).
  - Correction-first supersession retrieval (`_resolve_supersession_window()`): active writes with `supersedes_id` stamp forward `superseded_by_id` on the parent while retaining parent `status="active"` for audit history; reads follow backward `supersedes_id` and forward `superseded_by_id` chains up to depth `4`, attach zero-query `record.metadata["correction_provenance"]` on terminal active successors without leaking revoked text into active prompt lines, transfer `0.98x` relevance floors to successors, and hide superseded ancestors via `tombstones_hidden` (`population_conserved=True`).
  - Self-witnessing recency isolation (`record_access: bool | None = None` on `MemoryOrchestrator.read()`, `EmbeddedCognitiveMemoryLayer.read()`, and `MemoryRetriever.retrieve()`): explicit probes (`record_access=False`), `forget(query=...)` fallback probes, and quarantine audit reads (`include_pending=True` default) do not mutate `access_count` or `last_accessed_at`, whereas normal reads atomically increment `access_count` across Postgres and SQLite (`SQLiteMemoryStore.increment_access_counts`).
  - Scoped deletion acknowledgments & working-memory/procedural eviction: `MemoryOrchestrator.forget()` evicts forgotten chunks via `WorkingMemoryManager.evict_records()`, demotes orphaned heuristics via `ProceduralMemoryEngine.propagate_tombstones()`, and returns `"deletion_ack"` (`verified_stores` including `"procedural_skills"`, `failed_or_unverifiable_stores`, `propagation_counts` including `"procedural_rules"`, `scoped_status`: `"noop"` | `"fully_propagated"` | `"partial_unverified"`).
  - Export-borne tombstones & 2-pass non-resurrecting import (`cml.embedded_utils`): `export_memories()` / `export_memories_async()` emits zero-plaintext `_record_kind="tombstone"` records from `store._retired_hashes` alongside soft-deleted/archived rows, and `import_memories()` / `import_memories_async()` reconciles tombstones across episodic, semantic-fact, and working-memory layers in Pass 1 before importing active records in Pass 2.
  - Prefix-stable LLM context assembly (`MemoryPacketBuilder.to_llm_context(packet, ..., prefix_stable=True)`) orders durable memory sections ahead of volatile per-turn slices for KV-cache reuse and populates `retrieval_meta["prefix_stability"]` (`prefix_stable`, `stable_prefix_hash`, `stable_chars`, `volatile_chars`).
  - Audit-window attestation (`attest_audit_window()` / `verify_window_attestation()` in `src/retrieval/reality_monitor.py`) tracks `CONTRADICTION_JOURNAL` ring-buffer evictions (`durable` vs `provisional` + `downgrade_reason`), and `get_contradiction_journal_coverage()` exposes `last_eviction_ts`.
  - Coverage-gated forgetting (`ForgettingExecutor.execute(..., coverage_attestation=...)` / `ForgettingWorker.run_forgetting(..., coverage_attestation=...)`) calls `verify_destruction_coverage()` against the serve-path `completeness_manifest` `(run_id, probe_ts, scope_hash)` and fail-closes destructive actions (`ForgettingResult.skipped_uncovered`) if coverage is incomplete or stale.
  - In `py-cml` `3.3.0`, `ReadResponse` exposes `result.working_memory`, `result.state_transitions` (`MemoryType.STATE_TRANSITION`), `result.gotchas` (`MemoryType.GOTCHA`), and `result.format_invariant_constraints(header=...)` (rendering `[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]`, and `[Scope: ...]`), while `MemoryItem.metadata["serve_status_marker"]` carries per-slot epistemic status.
- `WriteBatchTurn` (`POST /memory/write_batch` / `memory.write_batch()`) accepts optional `namespace`, `memory_type` (including `state_transition` and `gotcha`), and `context_tags`; when `X-Eval-Mode: true` (`eval_mode=True`) is sent on `POST /memory/write_batch`, `WriteBatchResponse` includes `eval_outcomes` and per-turn `eval_details`. Client `write_batch()` automatically chunks requests at `500` turns and aggregates counts/details.
- `WindowConsolidateRequest` (`POST /memory/consolidate_windowed` / `memory.consolidate_windowed()`) accepts optional `namespace`, `session_id`, `max_episodes`, and `use_llm`.
- Streaming read (`/memory/read/stream`) emits item events and a final `done` event with summary metadata.
- `POST /session/create` stores session metadata in Redis when available; if Redis is unavailable it still returns a session id, but no Redis-backed session record is created.

## Write Pipeline (Current Execution Order)

For `POST /memory/write` and write steps in `/memory/turn`:

1. Working-memory pre-gate chunking & read-only coreference preview (`working_memory.chunk_for_encoding` — unredacted/rejected text never enters working memory)
2. Optional unified extraction (LLM path)
3. Constraint supersession/deactivation by key (`_phase_deactivate_constraints`, using fast deterministic reversal checks when `eval_mode=True` or LLM is off)
4. Batched encode/store in hippocampal store
   - write gate decision (`store`, `skip`, `redact_and_store`) with cue/state-shift protection
   - PII redaction
   - batch embed
   - LLM or fast deterministic entity/relation + 4-axis constraint extraction + `decay_rate=0.0` shielding
   - bounded upsert
5. Post-gate executive working-memory update (`working_memory.record_stored_records`, persisted to Redis + L1 cache with active goals, sub-tasks, and recent tool/env errors)
6. Best-effort graph sync to Neo4j + write-time facts & constraints to semantic store

Key behavior:

- Memory type may come from API override (`state_transition`, `gotcha`, `procedure`, `constraint`, etc.), LLM extraction, high-confidence constraint promotion, or gate mapping.
- Reconsolidation and supersession propagate formal AGM belief revision (`supersedes_id`, `valid_to`, `:SUPERSEDES` / `:CONTRADICTS` graph edges, and `invalidate_fact`).
- Request metadata is merged with system metadata (request metadata wins on key conflicts).

## Read Pipeline (Current Execution Order)

1. Executive Working Memory query conditioning (`working_memory.condition_query` resolves deictics against active entities and supplies `recent_context` + active goals/subtasks/errors)
2. Query classification (`QueryClassifier`) + System 1 routing (`LayaSystem1Engine`)
3. Retrieval plan generation (`RetrievalPlanner`) with guaranteed dense vector + 4-axis `CONSTRAINTS` coverage across all intents
4. Stage-1 Multi-Angle Expansion, 4-Pathway Ecphory & System-1 Associative Residual Adapter (`MemoryRetriever` + `AssociativeResidualAdapter`)
   - concurrent Dense `pgvector` (`exclude_expired=True`) + conjunction-boosted IDF `tsvector` BM25 + `<5ms` Cortical Hypergraph PPR + typed case-insensitive Neo4j multi-hop spreading activation + Grounded Proustian Cue Pointers
   - `AssociativeResidualAdapter` (`src/retrieval/associative_adapter.py`): zero-LLM query-side low-rank residual projection + cortical Proustian bridge transport `s(q, m) = cos(q, m) + alpha * r_assoc(q, m)` over frozen memory embeddings
   - multi-angle query expansion (`FEATURES__LLM_MULTI_ANGLE_EXPANSION_ENABLED`, default `true`, with `skip_expansion=True` on sub-queries), non-hub entity-bridge boosting, and `±2` post-merge conversational contiguity
5. Wide Reranking (`MemoryReranker`) + Stage-2 Judged Delivery (`HyDEGenerator.evaluate_candidates_and_grounding`)
6. Packet build (`MemoryPacketBuilder`)
   - Unified `## Active User Constraints (Must Follow)` hard invariant block across all 4 cognitive axes (`[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]`) + `## Active Working Memory` slice
   - CLS stratified slot allocation, CA1 speaker-attribution & presupposition warnings, deterministic Hippocampal Time Cell deltas, DMN self-profiles, and contested/superseded conflict surfacing

Temporal behavior:

- `today` and `yesterday` planning uses `ReadMemoryRequest.user_timezone` when provided.

## Configuration Reference

Source of truth: `src/core/config.py`.

### Config groups

- `DATABASE__*`
- `AUTH__*`
- `EMBEDDING_INTERNAL__*`
- `LLM_INTERNAL__*`
- `LLM_EVAL__*`
- `CHUNKER__*`
- `FEATURES__*`
- `RETRIEVAL__*`
- `INTRINSIC__*`
- `SUBCONSCIOUS__*`
- `DMN__*`

### ActiveCML Multi-Model Intrinsic Settings (`INTRINSIC__*`)

Source of truth: `IntrinsicSettings` in `src/core/config.py`:

| Env Var | Default | Purpose |
| :--- | :---: | :--- |
| `INTRINSIC__DEFAULT_TARGET_MODEL` | `null` | Default target model ID for ActiveCML spec synthesis when `target_model` is omitted (e.g. `Qwen/Qwen4-35B-A3B` / `qwen4-35b-a3b`) |
| `INTRINSIC__CACHE_DIR` | `.cache/cml_intrinsic` | Cold-tier directory honored by `TieredIntrinsicStore` for calibrated `CrossSpaceProjector` `.npz` files and distilled LoRA adapters |
| `INTRINSIC__MAX_VRAM_MB` | `1024` | Hot-tier GPU VRAM budget (MB) before demoting cached KV tensors to CPU RAM |
| `INTRINSIC__MAX_RAM_MB` | `2048` | Warm-tier CPU RAM budget (MB) for evicted KV/steering caches |
| `INTRINSIC__ENABLE_KNN_LM` | `true` | Enable non-parametric kNN-LM logit interpolation on white-box HF models |
| `INTRINSIC__KNN_LAMBDA` | `0.22` | Base kNN-LM interpolation weight |
| `INTRINSIC__STEERING_SCALE_FACTOR` | `0.45` | Base residual-stream activation steering multiplier |
| `INTRINSIC__STEERING_DECAY_GAMMA` | `0.85` | Exponential per-step decode decay for activation steering |
| `INTRINSIC__VLLM_LORA_ROUTING` | `false` | Route vLLM OpenAI-compatible requests to `lora_adapter_id` via the `model` field |
| `INTRINSIC__LOCAL_HF_MODEL_ID` | `null` | Optional HF CausalLM ID/path for opt-in server-side `/memory/generate` |
| `INTRINSIC__ALLOW_IN_SERVER_HF_LOAD` | `false` | VRAM guardrail allowing in-process HF model loading inside the API server |

### Continuous Subconscious Associative Recall Settings (`SUBCONSCIOUS__*`)

Source of truth: `SubconsciousSettings` in `src/core/config.py`:

| Env Var | Default | Purpose |
| :--- | :---: | :--- |
| `SUBCONSCIOUS__LISTENER_MODE` | `hybrid` | Signal listener mode: `token_window \| hidden_state \| hybrid` |
| `SUBCONSCIOUS__INJECTION_STYLE` | `explicit_cue` | Cue delivery style: `explicit_cue \| latent_steering \| side_channel_only` |
| `SUBCONSCIOUS__PROBE_STRIDE_TOKENS` | `12` | Token stride between background resonance probes (`2`–`128`) |
| `SUBCONSCIOUS__WINDOW_CLAUSES` | `2` | Trailing clauses retained in the rolling probe window (`1`–`8`) |
| `SUBCONSCIOUS__FIRING_THRESHOLD` | `0.36` | Accumulated spreading activation energy required to fire a recall (`0.05`–`2.0`) |
| `SUBCONSCIOUS__NOISE_FLOOR` | `0.58` | Minimum similarity score below which candidate resonance is suppressed (`0.1`–`0.95`) |
| `SUBCONSCIOUS__DECAY_LAMBDA` | `0.965` | Per-probe exponential decay applied to accumulated activation energy (`0.5`–`1.0`) |
| `SUBCONSCIOUS__CONVERGENCE_BONUS` | `0.14` | Bonus activation added when multiple independent pathways converge (`0.0`–`1.0`) |
| `SUBCONSCIOUS__REFRACTORY_TOKENS` | `80` | Minimum tokens between consecutive subconscious recall injections (`8`–`1024`) |
| `SUBCONSCIOUS__INITIAL_WARMUP_TOKENS` | `16` | Initial decoded token warmup before subconscious firing is allowed (`0`–`512`) |
| `SUBCONSCIOUS__MAX_INJECTIONS_PER_TURN` | `3` | Maximum subconscious injections permitted in a single turn (`0`–`16`) |
| `SUBCONSCIOUS__NOVELTY_MAX_COSINE` | `0.82` | Maximum cosine similarity allowed against already-injected cues (`0.3`–`0.99`) |
| `SUBCONSCIOUS__NOVELTY_MAX_JACCARD` | `0.45` | Maximum token Jaccard overlap allowed against already-injected cues (`0.1`–`0.99`) |
| `SUBCONSCIOUS__STRIP_RECALL_TAGS` | `true` | Strip internal `[Recalled: ...]` tags from user-facing response text |
| `SUBCONSCIOUS__RESONANCE_CACHE_TTL_SECONDS` | `60.0` | TTL (seconds) for cached per-tenant resonance projections (`1.0`–`3600.0`) |

### Autonomous Idle DMN, Homeostatic Drives & Outreach Settings (`DMN__*`)

Source of truth: `DMNSettings` in `src/core/config.py` (master gates: `FEATURES__DMN_IDLE_ENABLED=true`, `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED=true`):

| Env Var | Default | Purpose |
| :--- | :---: | :--- |
| `DMN__DRIVES_ENABLED` | `true` | Enable Tier-A allostatic homeostatic drive evaluation inside `DMNWorker.poll_once()` |
| `DMN__DRIVE_MIN_QUIET_SECONDS` | `30.0` | Short foreground inactivity window (seconds) before Tier-A homeostatic reflex fires |
| `DMN__DRIVE_ACTIVATION_THRESHOLD` | `0.65` | Excitatory drive level (`[0.0, 1.0]`) required to activate a targeted Tier-A effector |
| `DMN__DRIVE_SATIATION_THRESHOLD` | `0.25` | Hysteresis satiation target (`[0.0, 1.0]`) relieving active drives |
| `DMN__DRIVE_REFLEX_COOLDOWN_SECONDS` | `45.0` | Independent minimum cooldown (seconds) between Tier-A reflex cycles (`sleep_consolidation`, `epistemic_verification`, `goal_preparation`); `poll_once()` falls through to Tier-B at `>=300s` quiet when in reflex cooldown |
| `DMN__UNCONSOLIDATED_FULL_LOAD_EPISODES` | `16` | Unconsolidated episode backlog count corresponding to `unconsolidated_load = 1.0` |
| `DMN__GOAL_URGENCY_RISE_HALF_LIFE_SECONDS` | `3600.0` | Analytical rise half-life (seconds) for unprepared `goal_urgency` drift |
| `DMN__EPISTEMIC_DECAY_HALF_LIFE_SECONDS` | `86400.0` | Lazy exponential decay half-life (seconds) for `epistemic_uncertainty` |
| `DMN__SOCIAL_INHIBITION_HALF_LIFE_SECONDS` | `7200.0` | Passive decay half-life (seconds) for `social_inhibition` (`0` idle DB writes) |
| `DMN__SOCIAL_INHIBITION_SUPPRESS_THRESHOLD` | `0.85` | `social_inhibition` threshold at which outward proactive outreach alerts hard-suppress |
| `DMN__PREWARM_INFERENCE_KV_CACHE` | `false` | Pre-warm inference KV prefix cache during `goal_preparation` effector |
| `DMN__IDLE_QUIET_SECONDS` | `300.0` | Foreground inactivity duration (seconds) required per tenant before Tier-B deep idle DMN activates |
| `DMN__POLL_INTERVAL_SECONDS` | `15.0` | Background DMN scheduler poll interval (seconds) |
| `DMN__MAX_GPU_UTILIZATION_PCT` | `15.0` | Maximum 2-sample local GPU SM utilization (%) permitted to start a cycle |
| `DMN__MIN_MEM_AVAILABLE_MB` | `4096` | Minimum host `/proc/meminfo` `MemAvailable` (MiB) fail-closed guard |
| `DMN__CHECK_INFERENCE_METRICS` | `true` | Probe localhost `/metrics` (`300 ms`, `Accept: text/plain`) for `basalt_requests_{running,waiting}` (plus Basalt JSON fallback) alongside `vllm:*` and `sglang:*` |
| `DMN__COOLDOWN_SECONDS` | `300.0` | Minimum cooldown (seconds; e.g. `900s` in OpenClaw profiles) between Tier-B `full_rem_cycle` runs (`dmn_state.last_cycle_at`), tracked independently of Tier-A `DMN__DRIVE_REFLEX_COOLDOWN_SECONDS` |
| `DMN__MAX_PAIRS_PER_CYCLE` | `6` | Maximum `70/20/10` bipartite pairs evaluated per DMN cycle |
| `DMN__MAX_LLM_CALLS_PER_CYCLE` | `4` | Hard cap on internal LLM synthesis calls per DMN cycle |
| `DMN__MAX_TOKENS_PER_HOUR` | `20000` | Hourly background LLM token budget per tenant |
| `DMN__MIN_SYNTHESIS_CONFIDENCE` | `0.72` | Minimum validated confidence to persist a DMN synthesis insight |
| `DMN__OUTREACH_MIN_CONFIDENCE` | `0.80` | Minimum confidence for high-urgency insights to enter `dmn_outreach_queue` |
| `DMN__MAX_OUTREACH_PER_DAY` | `5` | Maximum proactive outreach alerts enqueued per tenant per 24-hour window |
| `DMN__OUTREACH_COOLDOWN_HOURS` | `48.0` | Suppression window (hours) for duplicate or dismissed outreach topics |
| `DMN__PROSPECTIVE_DEFAULT_MAX_FIRES` | `1` | Default fires before an armed `prospective_dmn:*` trigger is atomically consumed |
| `DMN__PROSPECTIVE_TTL_DAYS` | `30` | Days before an unfired DMN prospective trigger expires |
| `DMN__RUN_REM_CONSOLIDATION` | `true` | Chain Stage-1 micro-sleep & SWR consolidation before Stage-2 mind-wandering |
| `DMN__RUN_REM_FORGETTING` | `true` | Chain Stage-3 evidence-pinned forgetting/compression after Stage-2 synthesis |
| `DMN__FORGETTING_GRACE_DAYS` | `7` | Minimum age (days) before consolidated episodes are eligible for REM pruning |
| `DMN__OUTREACH_WEBHOOK_URL` | `null` | Optional HTTPS webhook URL for pushing high-urgency outreach alerts |
| `DMN__OUTREACH_WEBHOOK_SECRET` | `null` | HMAC-SHA256 secret signing the `X-CML-Signature` webhook header |
| `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` | `[]` | Hostname allowlist for SSRF-hardened outbound webhook delivery (`validate_webhook_url_ssrf`); must explicitly include `127.0.0.1`, `localhost`, or `::1` for loopback dev webhooks |
| `DMN__OUTREACH_WEBHOOK_ALLOW_HTTP_DEV` | `false` | Allow plain `http://` webhooks (development/testing only); loopback `http://127.0.0.1` / `localhost` / `[::1]` requires **both** this flag `true` **and** the canonical host in `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` |

### ActiveCML CLI Tools & Eval Modes

- **Calibrate Cross-Space Projector (and optional LoRA):**
  ```bash
  # Offline synthetic verification
  EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false python scripts/calibrate_active_cml.py --synthetic-demo

  # Live HuggingFace model calibration
  python scripts/calibrate_active_cml.py --model Qwen/Qwen2.5-0.5B-Instruct --output-dir .cache/cml_intrinsic --rank 32 --distill-lora
  ```
- **Run Extrinsic-RAG vs. ActiveCML A/B Benchmark:**
  ```bash
  EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false python scripts/benchmark_active_cml.py
  ```
- **Enable ActiveCML in Eval Runners:** Pass `--intrinsic-mode {off,prefix,logit,full}` (default `off`) to `cml-eval run-locomo`, `evaluation/scripts/run_locomo_openrouter_batch.py`, or `evaluation/scripts/run_longmemeval_v2_local.py`.

### Important feature flags

- `FEATURES__USE_LLM_ENABLED` (default `true` — master switch for `LLM_INTERNAL__*` across write, consolidation, and read; accepts any OpenAI-compatible external or local endpoint)
- `FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH` (default `true` — Hybrid CLS: fast-paths `/memory/write_batch` through System-1 GPU encoding at `>300 turns/s` so `WindowedMicroSleepConsolidator` handles multi-turn LLM extraction)
- `FEATURES__HYDE_RETRIEVAL_ENABLED` (default `true`)
- `FEATURES__LLM_MULTI_ANGLE_EXPANSION_ENABLED` (default `true` — Stage-1 multi-angle query expansion)
- `FEATURES__LLM_JUDGED_DELIVERY_ENABLED` (default `true` — Stage-2 batched candidate evaluation, 2nd-hop bridge fetch, and CA1 grounding verdict)
- `FEATURES__CONSTRAINT_EXTRACTION_ENABLED` (default `true`)
- `FEATURES__WRITE_TIME_FACTS_ENABLED` (default `true`)
- `FEATURES__CACHED_EMBEDDINGS_ENABLED` (default `true`)
- `FEATURES__RETRIEVAL_TIMEOUTS_ENABLED` (default `true`)
- `FEATURES__SKIP_IF_FOUND_CROSS_GROUP` (default `true`)
- `FEATURES__HNSW_EF_SEARCH_TUNING` (default `true`)
- All fine-grained `FEATURES__USE_LLM_*` flags

Consolidation (all three default to a no-op; consolidation is otherwise manual-only via
the admin route):

- `FEATURES__CONSOLIDATION_SCHEDULER_ENABLED` (default `false`) — run the background
  sweep that enqueues any tenant holding at least the episode quota in un-consolidated
  records. Assumes a single API worker: `lifespan` runs per uvicorn process and the queue
  is in-memory, so N workers means N sweeps over the same tenants.
- `FEATURES__CONSOLIDATION_RECURRENCE_MIN` (default `1`) — minimum episodes in a cluster
  before it is worth an LLM gist call. `1` gates nothing; at `2` a tenant whose episodes
  never cluster produces no gists at all.
- `FEATURES__CONSOLIDATION_DETAIL_RECOVERY_ENABLED` (default `false`) — second
  consolidation pass that uses the extracted gist as a reference to find facts it
  omitted. Costs roughly one extra LLM call per cluster.

### Dashboard config editability

Dashboard config writes through `src/core/env_file.py` and persists to `.env`, but:

- DB URLs and key/password fields are write-protected.

## Semantic Lineage

When facts are superseded during reconsolidation or consolidation, CML tracks the lineage chain via `supersedes_id`. The following APIs expose this lineage:

- `SemanticFactStore.get_fact_lineage(tenant_id, key=..., fact_id=...)` — returns the full supersession chain (oldest to newest) for a given fact key or starting fact ID.
- `SemanticFactStore.get_superseded_chain(tenant_id, fact_id)` — returns all facts that were superseded by a given fact (forward chain).

Lineage metadata is captured during consolidation and reconsolidation operations. The `supersedes_id` field is surfaced in:

- `ReadMemoryResponse` memory items (when a memory supersedes a previous version)
- Dashboard retrieval test results (`RetrievalResultItem.supersedes_id`)
- Dashboard memory detail page (visual lineage chain in the Provenance section)
- py-cml SDK `RetrievalResultItem.supersedes_id`

## Shadow Mode Logging

`src/utils/shadow_logger.py` provides `ShadowModeLogger` for running heuristic and model paths in parallel:

- `compare()` runs both paths concurrently and returns the heuristic result
- Logs latency deltas and decision disagreements
- Configurable `sample_rate` for production use (e.g. 0.1 = 10% of requests)

Used by the conflict evaluation framework and during model rollout validation.

## Installation & Environment Setup

### Prerequisites

| Requirement | Minimum version | Notes |
| :--- | :--- | :--- |
| Python | 3.11+ | 3.12 / 3.13 recommended |
| Docker + Compose | 24+ | For Server mode (Postgres, Neo4j, Redis); not needed for `[embedded]` mode |
| `uv` or `pip` | any | `uv` strongly recommended for speed |
| Disk space | ~6 GB free | Repo + venv + on-demand HF embeddings/reranker/tokenizer (~2.5–3.5 GB) |
| RAM | 8 GB+ | 16 GB recommended (local embeddings + cross-encoder) |

### Clone & Python Environment

```bash
git clone https://github.com/avinash-mall/CognitiveMemoryLayer.git
cd CognitiveMemoryLayer

# With uv (recommended)
pip install uv
uv venv .venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e ".[server,dev]"

# Or with standard pip
# python -m venv .venv && source .venv/bin/activate && pip install -e ".[server,dev]"
```

For SDK-only or zero-server single-file SQLite usage:

```bash
pip install cognitive-memory-layer              # HTTP sync + async clients
pip install "cognitive-memory-layer[embedded]"  # Full Whole-Brain engine over SQLite + FTS5
```

### Model Weights & Offline Mode

Runtime model artifacts are downloaded automatically on demand and cached across restarts (`hf-cache` and `tiktoken-cache` volumes in Docker):

| Artifact | Source | Configured by |
| :--- | :--- | :--- |
| Embedding model (`nomic-ai/nomic-embed-text-v2-moe`, 768-d, revision-pinned) | HuggingFace | `EMBEDDING_INTERNAL__LOCAL_MODEL` |
| Cross-Encoder reranker (`BAAI/bge-reranker-base`, CUDA FP16 / INT8 CPU fallback) | HuggingFace | `FEATURES__CROSS_ENCODER_ENABLED`, `RETRIEVAL__CROSS_ENCODER_MODEL` |
| Chunker tokenizer (`google/flan-t5-base`) | HuggingFace | `CHUNKER__TOKENIZER` |
| System 1 decision model (`convaiinnovations/laya`, optional) | HuggingFace | `FEATURES__LAYA_SYSTEM1_ENABLED`, `FEATURES__LAYA_MODEL_ID` |
| tiktoken BPE ranks (`cl100k_base`) | openaipublic.blob.core.windows.net | — |

> **Note:** `nomic-embed-text-v2-moe` is loaded with `trust_remote_code=True` (pinned to a verified revision). Set `EMBEDDING_INTERNAL__PROVIDER` to `mock`, `openai`, `ollama`, or `vllm` if you prefer not to execute model-repo code. For **air-gapped / offline runs**, warm the Docker volumes once and set `HF_HUB_OFFLINE=1` in `.env`.

### `.env` Configuration

```bash
cp .env.minimal .env   # Works out of the box with local GPU/CPU embeddings & Docker DBs
# Or copy full reference template:
cp .env.example .env
```

Key settings in `.env`:

```dotenv
# ── Required (Server Mode) ────────────────────────────────────
DATABASE__POSTGRES_URL=postgresql+asyncpg://cml:cml@localhost:5432/cml
AUTH__API_KEY=your-api-key-here          # used by clients (X-API-Key header)
AUTH__ADMIN_API_KEY=your-admin-key-here  # dashboard + admin routes

# ── Internal LLM (enabled by default; accepts any OpenAI-compatible external or local API) ──
LLM_INTERNAL__PROVIDER=openai_compatible
LLM_INTERNAL__BASE_URL=https://api.openai.com/v1     # or https://openrouter.ai/api/v1, http://127.0.0.1:8000/v1 (vLLM/Ollama)
LLM_INTERNAL__MODEL=gpt-4o-mini                      # or google/gemini-2.5-flash, qwen4-35b-a3b, etc.
LLM_INTERNAL__API_KEY=your-llm-api-key               # optional ("dummy" auto-used) for local endpoints

# ── Whole-Brain & Hybrid CLS Feature Flags (all enabled by default) ───
FEATURES__USE_LLM_ENABLED=true
FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true
FEATURES__HYDE_RETRIEVAL_ENABLED=true
FEATURES__LLM_MULTI_ANGLE_EXPANSION_ENABLED=true
FEATURES__LLM_JUDGED_DELIVERY_ENABLED=true
FEATURES__SPARSE_BM25_ENABLED=true
FEATURES__HYPERGRAPH_PPR_ENABLED=true
FEATURES__CONWAY_HIERARCHY_ENABLED=true
FEATURES__CROSS_ENCODER_ENABLED=true
FEATURES__ACC_ITERATIVE_LOOP_ENABLED=true
FEATURES__NEUROMODULATION_ENABLED=true
FEATURES__PREPLAY_SIMULATION_ENABLED=true
FEATURES__PROCEDURAL_RPE_ENABLED=true
FEATURES__PERIRHINAL_MULTIMODAL_ENABLED=true
FEATURES__WINDOWED_CONSOLIDATION_ENABLED=true
FEATURES__DMN_IDLE_ENABLED=true
FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED=true
```

## Operations

### Start local dependencies

`./docker/up.sh` wraps `docker compose` and automatically applies the GPU override when `nvidia-smi` is available:

```bash
./docker/up.sh up -d postgres neo4j redis
# Or directly without the wrapper:
# docker compose -f docker/docker-compose.yml up -d postgres neo4j redis
```

### Apply migrations

```bash
alembic upgrade head
```

### Run API locally

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### Run API in Docker

```bash
./docker/up.sh up -d api
./docker/up.sh ps
# Or directly:
# docker compose -f docker/docker-compose.yml up -d api
```

The Docker API startup command runs:

1. `python scripts/validate_llm_endpoints.py`
2. `alembic upgrade head` (including `004_multivariate_tenant_stats`, `005_dmn_mind_wandering_outreach`, and `006_dmn_homeostatic_drives`)
3. `uvicorn src.api.app:app ...`

Startup LLM validation controls:

- `LLM_STARTUP_VALIDATION_ENABLED` (default true)
- `LLM_STARTUP_VALIDATE_IN_CI` (default false)
- `LLM_STARTUP_VALIDATION_TIMEOUT_SEC` (default 3)

Once running, open the Admin Dashboard at [http://localhost:8000/dashboard/](http://localhost:8000/dashboard/) (authenticate with `AUTH__ADMIN_API_KEY`, default `test-key` in `.env.minimal`).

### Run tests

```bash
pytest tests/unit -v --tb=short
pytest tests/integration -v --tb=short
pytest tests/e2e -v
```

Operational note from current test setup:

- `tests/unit/test_api_ingestion.py` and `tests/unit/test_workflow.py` require a running API despite location under `unit/`.

## Examples

### Python SDK (Server or Zero-Server Embedded)

```python
import asyncio
from cml import EmbeddedCognitiveMemoryLayer, MemoryType, WriteBatchTurn

async def main():
    # Single-file SQLite + FTS5 + SQLiteFactStore + SQLiteGraphStore + Cortical Hypergraph
    # Or connect to a server: CognitiveMemoryLayer(base_url="http://localhost:8000", api_key="test-key")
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

        read_res = await memory.read(
            "Where should we book dinner for Alice tonight?",
            response_format="llm_context",
            fast_mode=False,
        )
        print(read_res.context)
        print(read_res.working_memory, read_res.state_transitions, read_res.gotchas)
        print(read_res.format_invariant_constraints())

        sim = await memory.simulate(
            scenario="Book a table at Harbor Crabhouse (famous for shrimp boils) for Alice",
        )
        print(
            sim.compatible,
            sim.risk_score,
            sim.violated_constraints,
            sim.recommended_adjustment,
        )

        fb = await memory.feedback(
            outcome_reward=1.0,
            query="Where should we book dinner for Alice tonight?",
            preferred_steps=[
                "Check dietary constraints",
                "Book vegetarian-friendly Mediterranean bistro",
            ],
            memory_ids=[str(m.id) for m in read_res.memories],
        )
        print(fb.rpe_delta, fb.procedural_skill_key)

asyncio.run(main())
```

### Python SDK: Idle DMN, Homeostatic Drives & Proactive Outreach (HTTP or Embedded)

```python
from cml import CognitiveMemoryLayer, EmbeddedConfig, EmbeddedCognitiveMemoryLayer

# Embedded zero-server mode with automatic idle DMN background loop:
# cfg = EmbeddedConfig(db_path="brain.db", auto_dmn=True, dmn_idle_quiet_seconds=300.0)
# async with EmbeddedCognitiveMemoryLayer(config=cfg) as client: ...

with CognitiveMemoryLayer(base_url="http://localhost:8000", api_key="test-key") as client:
    status = client.dmn_status()
    drives = client.dmn_drives()
    print(
        drives.epistemic_uncertainty,
        drives.unconsolidated_load,
        drives.goal_urgency,
        drives.social_inhibition,
    )
    # Target a specific effector ("auto" | "sleep_consolidation" | "epistemic_verification" | "goal_preparation" | "full_rem_cycle")
    run = client.dmn_run(force=True, effector="auto")
    print(run.selected_effector, run.kv_prefixes_warmed, run.clarifications_armed, run.goals_prepared)

    outreach = client.dmn_outreach(status="pending", limit=10)
    for item in outreach.items:
        client.dmn_ack_outreach(item.id, action="ack", feedback_note="Actioned")

    # Or stream pending + live proactive outreach via SSE:
    for event in client.dmn_outreach_stream(include_pending=True):
        print(event.id, event.urgency, event.title)
        break
```

### Health Check

```bash
curl http://localhost:8000/api/v1/health
```

### Write

```bash
curl -X POST "http://localhost:8000/api/v1/memory/write" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{
    "content": "I am allergic to shellfish and prefer vegetarian meals.",
    "context_tags": ["profile", "diet"],
    "session_id": "s-001"
  }'
```

### Write Batch

```bash
curl -X POST "http://localhost:8000/api/v1/memory/write_batch" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -H "X-Eval-Mode: true" \
  -d '{
    "turns": [
      {"content": "User switched to vegetarian meals.", "memory_type": "state_transition", "namespace": "demo-ns"},
      {"content": "GOTCHA: Never retry checkout POST without an idempotency key.", "memory_type": "gotcha", "namespace": "demo-ns"}
    ]
  }'
```

### Consolidate Windowed

```bash
curl -X POST "http://localhost:8000/api/v1/memory/consolidate_windowed" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{"session_id": "s-001"}'
```

### Read

```bash
curl -X POST "http://localhost:8000/api/v1/memory/read" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{
    "query": "suggest dinner options",
    "max_results": 10,
    "format": "packet",
    "user_timezone": "America/New_York",
    "fast_mode": true,
    "probe_only": false
  }'
```

### Simulate (Forward Preplay)

```bash
curl -X POST "http://localhost:8000/api/v1/memory/simulate" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{"scenario": "Order the shrimp platter for the table"}'
```

### Feedback (Dopaminergic RPE & Procedural Skills)

```bash
curl -X POST "http://localhost:8000/api/v1/memory/feedback" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{
    "outcome_reward": 1.0,
    "query": "suggest dinner options",
    "preferred_steps": ["Check allergy constraints", "Book vegetarian bistro"]
  }'
```

### Generate & Stream with Continuous Subconscious Recall

```bash
# Synchronous generation (subconscious=true by default)
curl -X POST "http://localhost:8000/api/v1/memory/generate" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{
    "prompt": "Prepare the Project Helios deployment checklist.",
    "target_model": "qwen4-35b-a3b",
    "max_results": 2,
    "subconscious": true,
    "subconscious_mode": "auto",
    "listener_mode": "hybrid",
    "refractory_tokens": 80,
    "firing_threshold": 0.36,
    "max_injections": 3,
    "strip_recall_tags": true
  }'

# Streaming SSE generation (emits thinking, token, subconscious_recall, summary, done)
curl -N -X POST "http://localhost:8000/api/v1/memory/generate/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{
    "prompt": "Prepare the Project Helios deployment checklist.",
    "target_model": "qwen4-35b-a3b",
    "max_results": 2,
    "subconscious": true
  }'

# Calibrate forward CrossSpaceProjector + reverse HiddenToEmbeddingProjector
curl -X POST "http://localhost:8000/api/v1/memory/intrinsic/calibrate" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{
    "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
    "rank": 32,
    "calibrate_reverse_projector": true,
    "sample_tenant_memories": true,
    "max_calibration_samples": 1024
  }'
```

### Idle DMN, Homeostatic Drives & Proactive Outreach

```bash
# 1. Inspect DMN worker state, quiescence watermark, drives & GPU/RAM telemetry
curl -H "X-API-Key: ${AUTH__API_KEY}" \
  "http://localhost:8000/api/v1/memory/dmn/status"

# 2. Inspect HomeostaticDriveState (epistemic_uncertainty, unconsolidated_load, goal_urgency, social_inhibition)
curl -H "X-API-Key: ${AUTH__API_KEY}" \
  "http://localhost:8000/api/v1/memory/dmn/drives"

# 3. Trigger an effector-routed DMN cycle ("auto" | "sleep_consolidation" | "epistemic_verification" | "goal_preparation" | "full_rem_cycle")
curl -X POST "http://localhost:8000/api/v1/memory/dmn/run" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{"force": true, "effector": "auto"}'

# 4. List pending proactive outreach items
curl -H "X-API-Key: ${AUTH__API_KEY}" \
  "http://localhost:8000/api/v1/memory/dmn/outreach?status=pending&limit=20"

# 5. Acknowledge / dismiss / snooze an outreach alert
curl -X POST "http://localhost:8000/api/v1/memory/dmn/outreach/<outreach_id>/ack" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${AUTH__API_KEY}" \
  -d '{"action": "ack", "feedback_note": "Reviewed"}'

# 6. Stream pending and live outreach alerts via SSE
curl -N -H "X-API-Key: ${AUTH__API_KEY}" \
  "http://localhost:8000/api/v1/memory/dmn/outreach/stream?include_pending=true"
```

## Current Caveats

- `POST /memory/forget` accepts `delete|archive|silence`, but non-`delete` actions currently execute the same soft-delete path in storage.

## Related Docs

- Root overview: [README.md](../README.md)
- Architecture & neuroscience: [docs/architecture.md](./architecture.md)
- Historical evaluations & reproduction: [docs/evaluations.md](./evaluations.md)
- Architecture state: [docs/STATE.md](./STATE.md)
- SDK docs: [packages/py-cml/README.md](../packages/py-cml/README.md)
- SDK eval module: [packages/py-cml/docs/evaluation.md](../packages/py-cml/docs/evaluation.md) (`cml-eval` CLI and Python API)
- Changelog: [CHANGELOG.md](../CHANGELOG.md)
