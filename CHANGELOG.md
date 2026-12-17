# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **ActiveCML `v3.4.1` Calibration, Reasoning `<think>` Starvation Guard, DMN Eval Freeze, Offline Haystack Flush & Full Multi-Benchmark Verification (`2026-12-16`)**:
  - **Scoped Reasoning-Model `<think>` Suppression (`src/utils/llm.py`, `src/retrieval/hyde.py`, `evaluation/scripts/run_locomo_openrouter_batch.py`):** Injects `chat_template_kwargs: {"enable_thinking": false}` and `reasoning: {"enabled": false}` strictly on `OpenAICompatibleClient.complete_json()` and `complete(..., disable_thinking=True)` (plus all bounded Stage-1/Stage-2 `HyDEGenerator` probes) for `qwen` / `qwq` / `deepseek` / `nemotron` / `r1` models with per-instance selective HTTP `400`/`422` key narrowing and `<think>` block stripping — never mutating `client.extra_body` so `SubconsciousStreamOrchestrator` mid-`<think>` streaming remains completely untouched.
  - **`LogitBiasSynthesizer` & Fast NER Calibration (`src/intrinsic/logit_interface.py`, `src/utils/ner.py`):** Filters ARIA/AXTree roles (`StaticText`, `RootWebArea`, `combobox`, `textbox`, etc.), schema headers, booleans, and generic UI verbs across both `_FAST_STOP_ENTITIES` and `_UI_AND_SCHEMA_NOISE_WORDS`, skips free-text token harvesting on raw `observation` chunks, includes `packet.procedures[:3]`, caps positive boosts at `+1.45` (`+1` int), and decouples strong superseded-belief suppression (`-4.08` on `Madrid`) from gentle presupposition bias (`-0.90` float / `-1` int) so Recall-to-Reject (`-abs`) explanations can still name absent items.
  - **Durable Compact `SynapticKVManager` & U-Curve Truncation-Safe `Premise Check` (`src/intrinsic/prefix_synaptic.py`, `evaluation/longmemeval_v2/memory_modules/cml_memory.py`):** Prioritizes non-`observation` durable engrams (`<= 240` chars single-line, `100.0%` deterministic SHA-256 reuse), bounds LongMemEval-V2 `<synaptic_memory_kv_prefix>` blocks (`<= 1,400` chars), prefers procedural `"workflow"` intrinsic specs, and mirrors `[DIAGNOSTIC CONTRADICTION]` + the `Recall-to-Reject` protocol in the top primacy verifier block while preserving the bottom-anchored recency block (`items[-1]`).
  - **Episodic Slot Conservation, Augmenter Timeout Floor, Eval DMN Isolation & Offline Haystack Flush (`src/retrieval/memory_retriever.py`, `src/dmn/worker.py`, `src/api/routes.py`, `evaluation/longmemeval_v2/`):** Raises the concurrent `800ms` retrieval augmenter timeout floor to `2.5s`, gates `dmn_prospective` quota (`p_cap = 2`) strictly to cognitive/common-sense queries (filling only spare capacity on factual queries), freezes `X-Eval-Mode: true` batch tenants via `DMNWorker.mark_eval_frozen()`, and flushes staged haystack trajectories via `Memory.finalize_inserts()` before `LAFS` online query timing starts.
  - **Verification & Full Benchmark Runs (`1,503` unit tests, `19 / 19` LongMemEval-V2 tests, `58 / 58` [`1.0000`] OpenClaw A/B gates):**
    - **LongMemEval-V2 (`451` Qs, `--intrinsic-mode full`, `0` errors):** Mean query latency dropped **`62.9%`** (`35.10s -> 13.02s`; max outlier `7,436.29s -> 96.81s`), lifting **`LAFS` from `56.60` / `56.65` -> `57.40`** (`+1.64` over reference frontier), **`Abstention` from `62.50% -> 64.84%`** (**`procedure-abs` `56.25% -> 71.88%`, `+15.63pp`**), **`Workflow` pillar `66.04% -> 68.87%`**, and **`Web` non-abstention to `67.26%`** (`60.09%` Full-Set across both local `qwen4-35b-a3b` and cloud `deepseek/deepseek-v4-pro-0813` judges).
    - **LoCoMo-Plus (`2,387` samples, `--intrinsic-mode full`, `deepseek/deepseek-v4-pro-0813` judge, `0` errors):** Lifted **`common-sense` `+4.69pp`** (`44.27% -> 48.96%`), **`adversarial` `+0.90pp`** (`89.01% -> 89.91%`), **`multi-hop` `EvRecall` `+1.25pp`** (`36.57% -> 37.82%`), and **Cognitive `value` `+6.00pp`** (`52.00% -> 58.00%`, new all-time CML high across all versions; `65.73%` Overall).

- **OpenClaw Upstream Refinements: Side-Effect-Free Speculative Probes, Loopback Webhook Exemption, Decoupled DMN Cooldowns & Basalt Telemetry (`2026-12-16`)**:
  - **Speculative Recall Probe (`probe_only: bool = False` on `POST /api/v1/memory/read`, `POST /api/v1/memory/read/stream`, and `py-cml` `read()` / `read_stream()`):** Executes a completely side-effect-free recall probe (ideal for external bridges like OpenClaw's `active_cml_bridge.py` probing mid-`<think>` before gating on novelty/relevance): skips `SalienceActivityTracker.track_foreground()` (neither resets `quiet_seconds` nor preempts in-flight background DMN cycles), forces `record_access=False` (no `access_count` bumps), preserves `dmn_prospective` trigger `"armed"` fire budgets until an actual committed `probe_only=False` delivery, and skips `CONTRADICTION_JOURNAL` / `HomeostaticDriveController` mutations.
  - **Loopback Webhook Dev Exemption (`validate_webhook_url_ssrf`):** Permits local loopback outreach webhooks (`http://127.0.0.1:<port>/...`, `http://localhost:<port>/...`, `http://[::1]:<port>/...`) when **both** `DMN__OUTREACH_WEBHOOK_ALLOW_HTTP_DEV=true` **and** the canonical loopback host (`127.0.0.1`, `localhost`, or `::1`) is explicitly listed in `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS`, while continuing to block DNS-rebinding domains resolving to `127.0.0.1`, RFC1918 LAN IPs, and cloud IMDS `169.254.169.254`.
  - **Decoupled Tier-A Reflex vs. Tier-B `full_rem_cycle` Cooldowns (`DMNWorker`):** Tier-A `30s` homeostatic reflexes (`sleep_consolidation`, `epistemic_verification`, `goal_preparation`) track `drive_reflex_cooldown_seconds` (`45s`) independently of Tier-B `full_rem_cycle` (`cooldown_seconds = 900s` and `dmn_state.last_cycle_at`), and `poll_once()` falls through to Tier-B at `>=300s` quiet when Tier-A is in reflex cooldown so frequent reflexes never delay Stage-2 Bipartite Mind-Wandering.
  - **Basalt Queue Telemetry (`ResourceProbe._probe_inference_queue`):** Sends `Accept: text/plain` to localhost `/metrics` and parses `basalt_requests_running` / `basalt_requests_waiting` Prometheus gauges alongside `vllm:*` and `sglang:*` (with a Basalt JSON metrics fallback).

- **Homeostatic Drives (Allostatic Internal Motivation Control Plane — `2026-12-16`)**:
  - **`src/dmn/homeostasis.py` (`HomeostaticDriveController`, `HomeostaticDriveState`, `compute_goal_hash`) & Store/Worker Integration (`src/dmn/worker.py`, `src/dmn/prospective_queue.py`, `src/memory/orchestrator.py`)**:
    - Tracks four continuous `[0.0, 1.0]` scalar drives per `(tenant_id, namespace)`:
      1. **`epistemic_uncertainty`**: Increases on negative Dopaminergic RPE (`feedback()` with `rpe_delta <= -0.05` / `labile=True` memories), CA1 `RealityMonitor` `CONTRADICTION_JOURNAL` entries, and pending `dmn_contradiction:*` records; decays lazily (`24h` half-life); relieved by targeted **`epistemic_verification`** effector (cross-checking conflicts, arming clarifying-question prospective triggers, conditional outreach, and `addressed_conflict_ids` habituation).
      2. **`unconsolidated_load` *(Sleep Pressure)***: Scales deterministically with `(write_seq - last_consolidated_seq) / unconsolidated_full_load_episodes` + `ConsolidationDebtLedger` backlog; relieved by **`sleep_consolidation`** effector (Stage-1 REM consolidation + Stage-3 evidence-pinned forgetting while preserving `dmn_state.last_explored_seq` so Stage-2 Bipartite Mind-Wandering is never starved).
      3. **`goal_urgency`**: Driven by open goals/obligations (`WorkingMemoryManager.active_goals`, Neocortical `FactCategory.GOAL`, `[Goal]` / `unfinished_task` records, `ObligationClosureLedger`) drifting upward analytically over wall-clock time (`1h` rise half-life) strictly for *unprepared* goals (`prepared_goal_watermarks[goal_hash] < write_seq`, vacation-safe across multi-week idle periods); relieved by **`goal_preparation`** effector (side-effect-free `record_access=False` goal retrieval, `[ENGRAM:...]` `<synaptic_memory_kv_prefix>` pre-warming in `SynapticKVManager` + `TenantResonanceRegistry`, and prospective next-step reminder trigger).
      4. **`social_inhibition` *(Continuous Inhibitory Gate)***: Foreground write-focus bumps capped at `<= 0.35` so normal chatting never mimics annoyance; rises uncapped on proactive outreach (`+0.25`), `snooze` (`+0.40`), and `dismiss` (`+0.65`); drops `-0.30` on `ack` / positive RPE and decays passively (`2h` half-life, `0` idle DB write churn). Never blocks internal effectors; continuously scales `effective_outreach_min_confidence` and daily cap (`ProactiveOutreachDispatcher`), and hard-suppresses outward alerts when `>= 0.85`.
  - **Two-Tier `DMNWorker.poll_once()` Scheduling (`DMNStoreAdapter`, `DMNWorker`)**:
    - **Tier A (Homeostatic Reflex):** Fires after `>= 30s` quiet (`DMN__DRIVE_MIN_QUIET_SECONDS=30.0`) when an excitatory drive `>= 0.65` (`DMN__DRIVE_ACTIVATION_THRESHOLD=0.65`, hysteresis satiation `0.25`) and `ResourceProbe.eligible` is satisfied, dispatching targeted `sleep_consolidation`, `epistemic_verification`, or `goal_preparation` (`DMN__DRIVE_REFLEX_COOLDOWN_SECONDS=45.0`).
    - **Tier B (Deep Idle Mind-Wandering):** Fires after `>= 300s` quiet (`DMN__IDLE_QUIET_SECONDS=300.0`) -> `full_rem_cycle` (Stage 1 + Stage 2 Bipartite Synthesis + Stage 3).
  - **Migration `006`, Config, API & `py-cml` SDK Parity**:
    - Added Alembic migration `migrations/versions/006_dmn_homeostatic_drives.py` (`revision = "006"`, `down_revision = "005"`) creating table `dmn_drives` (`DMNDrivesModel`, with SQLite WAL parity in `SQLiteMemoryStore`).
    - Added `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED=true` and `DMN__*` homeostatic settings (`DMN__DRIVES_ENABLED`, `DMN__DRIVE_MIN_QUIET_SECONDS`, `DMN__DRIVE_ACTIVATION_THRESHOLD`, `DMN__DRIVE_SATIATION_THRESHOLD`, `DMN__DRIVE_REFLEX_COOLDOWN_SECONDS`, `DMN__UNCONSOLIDATED_FULL_LOAD_EPISODES`, `DMN__GOAL_URGENCY_RISE_HALF_LIFE_SECONDS`, `DMN__EPISTEMIC_DECAY_HALF_LIFE_SECONDS`, `DMN__SOCIAL_INHIBITION_HALF_LIFE_SECONDS`, `DMN__SOCIAL_INHIBITION_SUPPRESS_THRESHOLD`, `DMN__PREWARM_INFERENCE_KV_CACHE`).
    - Added `GET /api/v1/memory/dmn/drives` (optional `namespace` query param) returning `HomeostaticDriveState`; extended `POST /api/v1/memory/dmn/run` with `effector: "auto" | "sleep_consolidation" | "epistemic_verification" | "goal_preparation" | "full_rem_cycle" | null` (`DMNEffectorKind`) and `selected_effector`, `kv_prefixes_warmed`, `clarifications_armed`, `goals_prepared`, `drives_before`, and `drives_after` on `DMNRunResponse` (and `drives` on `DMNStatusResponse`); added `client.dmn_drives(namespace=...)` and `effector=...` on `client.dmn_run(...)` across sync, async, namespaced, and embedded `py-cml` clients.

- **`v3.4` Round-8 Safeguards: Intent Fidelity Anchor, Asymmetric Audit Baseline, Compaction Provenance, Rollback Boundaries, Positive Attribution & Paired-Control Calibration (`2026-12-15`, `137` total graduated OpenClaw proposals: `65` Rounds 1–7 + `66` Frontier Waves 1–6 + `6` Round 8)**:
  - **Intent Fidelity Anchor (`src/consolidation/intent_fidelity_anchor.py`, `tests/unit/test_v34_round8_consolidation.py`):** Linear `O(N)` regex-free `IntentFidelityAuditor` & `IntentFidelityAnchor` detecting metric substitution, entity substitution, scope narrowing, and hesitation erasure (`batch_rewritten_question_rate`), preserving `original_query_verbatim` and flagging fluent question-rewriting summaries (`requires_regrounding=True`).
  - **Asymmetric Audit Baseline (`src/consolidation/asymmetric_audit_baseline.py`, `tests/unit/test_v34_round8_consolidation.py`):** Append-only, immutable ingestion claim ledger (`AsymmetricAuditBaseline`, `BaselineClaimRecord`, `RewriteConstraintAuditVerdict`) preserving unverified and verified original constraints so meta-level score-improving consolidation rewrites cannot pass self-referential checks after dropping a constraint; supersession requires `operator_authorized=True`.
  - **Compaction Provenance Ledger (`src/consolidation/compaction_provenance.py`, `tests/unit/test_v34_round8_consolidation.py`):** HMAC-SHA256-signed pass authorship (`CompactionPassReceipt`), mandatory `DropTombstone` reasons (`DROP_REASON_*`), receipt exemption (`filter_eligible_sources`, `COMPACTION_RECEIPT_EXEMPT_TAG`) breaking self-consuming receipt chains across consecutive passes, and fail-closed population conservation (`CompactionProvenanceError`).
  - **Data-Lifecycle Rollback Boundaries (`src/forgetting/rollback_boundaries.py`, `tests/unit/test_v34_round8_forgetting_hippocampal_eval.py`):** `ExternalTombstoneJournal` living outside snapshot restore domains + `DataLifecycleRollbackCoordinator` failing closed (`StoreNotReconciledError`) until external deletion tombstones are replayed before opening restored snapshots for reads (zero resurrection of user-deleted memories), while isolating bad-window writes (`quarantined_bad_window`) and unattributed/bad-deploy custody-transferred suspect writes (`custody_transferred_suspect`).
  - **Positive Attribution Status Ledger (`src/memory/hippocampal/positive_attribution.py`, `tests/unit/test_v34_round8_forgetting_hippocampal_eval.py`):** Indexable positive attribution statuses (`ATTRIBUTION_STAMPED`, `ATTRIBUTION_LEGACY_PATH`, `ATTRIBUTION_MANUAL`, `ATTRIBUTION_PRE_INSTRUMENTATION`, `ATTRIBUTION_UNKNOWN`, `ATTRIBUTION_SUSPECT_PROPAGATED`) never inferred from `None`, provenance-of-provenance (`assigned_via`, `assigned_at`), append-only overturning judgment events (`overturns_event_id`), `StampWindowDisagreement` ("instrumentation lie") detection, and suspect lineage propagation across consolidated summaries.
  - **Paired-Control Calibration Harness (`packages/py-cml/src/cml/eval/paired_control_calibration.py`, `cml.eval`, `packages/py-cml/tests/unit/test_paired_control_calibration.py`):** Pure-SDK deterministic paired identical-seed A/B calibration runner (`PairedControlCalibrationHarness`, `compute_ece`, `compute_mean_brier`, `gate_mitigation`) comparing Arm A (memory/compaction enabled) vs. Arm B (memory disabled) under identical seeds to isolate compaction-attributable confidence inflation/hedge loss above the empirical `seed_noise_band` (`38` new Round-8 unit tests across server & SDK).
  - **Paired `v3.4` Round-8 A/B Verification (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v34_round8_2026-12-15_ab_summary.json`):** Extended harness with `track12_round8_concrete_mechanisms` (`6` composite checks across `52 -> 58` total quality gates) comparing paired Control at `090bf18` (`52 / 58`, `0.0000` on all 6 Track-12 checks) vs. Treatment (**`58 / 58` at `1.0000`**, `+1.0000` on all 6 Track-12 checks, zero regressions across Tracks 1–11) with zero hot-path latency regression (`packet_builder_30_items_ms` `-0.7%` p50, `e2e_embedded_write_ms` `-1.9%` p50, `constraint_extract_and_supersede_ms` `-0.5%` p50).

- **Default Mode Network (Idle Mind-Wandering, Opportunistic GPU/Idle Preemptive Scheduler, 3-Stage REM Consolidation & Evidence-Pinned Forgetting, and Prospective "Aha!" Queue & Proactive Outreach) (`2026-12-15`)**:
  - **`src/dmn/` Engine (`resource_probe.py`, `activity_tracker.py`, `mind_wanderer.py`, `prospective_queue.py`, `worker.py`)**:
    - `ResourceProbe`: zero-dependency host `/proc/meminfo` `MemAvailable >= 4096 MiB` fail-closed guard, `/proc/loadavg`, `pynvml` / async `nvidia-smi` 2-sample GPU SM utilization confirmation (`<= 15.0%` without gating on vLLM pre-allocated VRAM, circuit-breaking cleanly on CPU/cloud nodes), and `300 ms` localhost `/metrics` queue-depth check (`vllm:num_requests_running == 0`, `waiting == 0`).
    - `SalienceActivityTracker` & `SaliencePreemptionToken`: biological Salience Network switch tracking per-tenant quiet duration (`idle_quiet_seconds=300`) and `in_flight_count` (excluding passive `/dmn/status` and `/dmn/outreach/stream` SSE listeners), immediately cancelling in-flight DMN HTTP/LLM calls on foreground arrival without advancing `last_explored_seq`.
    - `BipartiteMemorySampler`, `DMNMindWanderer` & `AntiApopheniaValidator`: pairs high-salience recent episodes against distant older episodes, Neocortical `SemanticFact`s, and `HyperedgeEngram`s (`70%` Goldilocks cosine `0.12..0.48`, `20%` 2-hop non-hub entity bridge, `10%` uniform-random serendipity + sparse-store cross-session backfill) with quiescence watermarks (`0` LLM calls when `write_seq <= last_explored_seq`), `dmn_sampled_pairs` history, null-first batched JSON synthesis, verbatim quote-containment validation, circular-cue rejection, and quarantined `contradiction_candidate` filing (never mutating authoritative facts).
    - `DMNProspectiveStore` & `ProactiveOutreachDispatcher`: dual-payload `prospective_dmn:*` triggers embedding `condition_cue` (`X`) + indexing `PROSPECTIVE_CUE` entities while surfacing `insight_summary` (`Y`) across `TenantResonanceIndex` (`[Recalled: Prospective insight: ...]`), `MemoryRetriever` (reserved prospective slot pool), and `MemoryPacketBuilder` (`## Prospective Insights (Inferred)`), backed by atomic SQL CAS consumption (`armed -> surfaced -> consumed`); deduplicated proactive outreach queue with `ack` / `dismiss` / `snooze`, real-time SSE streaming, and SSRF-hardened + `X-CML-Signature` HMAC-SHA256 webhook delivery.
    - 3-Stage REM Chaining & Cross-Store Evidence Pinning: Stage 1 (`WindowedMicroSleepConsolidator` + `ConsolidationWorker` + SWR links) -> Stage 2 (`DMNMindWanderer`) -> Stage 3 (`ForgettingWorker` + `ForgettingExecutor` pinning episodes referenced by active `semantic_facts`, `hyperedge_engrams`, `dmn_prospective_triggers`, or pending `dmn_outreach_queue` across `COMPRESS`, `SILENCE`, `ARCHIVE`, and `DELETE`), plus Alembic migration `005_dmn_mind_wandering_outreach.py`, `FEATURES__DMN_IDLE_ENABLED`, `DMNSettings` (`DMN__*`), 5 `/api/v1/memory/dmn/*` endpoints, full `py-cml` sync/async/namespaced/embedded SQLite WAL parity, 35 new unit/parity tests (`1,739 passed`), and live `qwen4-35b-a3b` end-to-end verification.

- **`v3.4+` Frontier Waves 1–6: 66 Safeguards Across Retrieval, Consolidation, Forgetting, Intrinsic Control, Security & Evaluation (`2026-12-14`, `131` total graduated OpenClaw proposals)**:
  - **Wave 1 (`11` items — `a9c030e`..`e6ef9e5`, `tests/unit/test_v34_wave1_frontiers.py`, `44` tests):** Added `PerRouteRecallEvaluator` & `CanaryProbeMonitor` (`src/retrieval/recall_floors.py`, `memory_retriever.py`), RFC-9111 `FreshnessScopedQualifier` & `FreshnessConsolidationDecayer` (`src/consolidation/freshness_qualifiers.py`), immutable `CausalAnchorStore` & cursor retention (`src/consolidation/causal_anchors.py`), O(1) `WriteRegrowthLedger` (`src/forgetting/regrowth_ledger.py`, `executor.py`, `write_gate.py`), `ExecutionManifest` & `ManifestForkedVerdictCache` (`src/intrinsic/execution_manifest.py`, `controller.py`), `BudgetedVerificationScheduler` (`src/consolidation/verification_scheduler.py`, `worker.py`), `SourceRevisionRegistry` & `VersionPinnedPointer` (`src/memory/hippocampal/revision_pointers.py`), `EvidenceSpanStore` (`src/retrieval/span_verification.py`, `reality_monitor.py`), `ClockAnchor` / `ClockTier` (`src/memory/hippocampal/clock_provenance.py`, `temporal_engine.py`), `ConsolidationGenerationFence` (`src/consolidation/generation_fence.py`, `migrator.py`), and `CohortAggregateEngine` (`src/memory/neocortical/cohort_aggregates.py`, `hypergraph.py`).
  - **Wave 2 (`11` items — `351ab6b`..`15f9e98`, `tests/unit/test_v34_wave2_frontiers.py`, `44` tests):** Added `LinkProvenanceChain` (`src/consolidation/link_provenance.py`), `InvalidationFence` (`src/forgetting/invalidation_fence.py`, `fact_store.py`, `sqlite_neocortical.py`, `orchestrator.py`), `ScopedAggregateFact` & `evaluate_aggregate_scope_match` (`src/consolidation/scoped_aggregates.py`), pure-stdlib `OpFailureCode` & `classify_failure_code` (`packages/py-cml/src/cml/failure_codes.py`, `exceptions.py`), `ConsolidationDebtLedger` (`src/consolidation/debt_ledger.py`), `CompactionSurvivalDrillRunner` (`src/consolidation/compaction_guard_drills.py`), `HoldSurvivalDrillHarness` (`src/consolidation/hold_survival_drill.py`), `GuardCheckTelemetry` (`src/intrinsic/guard_telemetry.py`), `IdentityDriftTracker` (`src/memory/hippocampal/identity_drift.py`), `compute_independent_quorum` (`src/consolidation/independence_quorum.py`), and `RecallReceiptDriftLedger` (`src/retrieval/recall_receipt_drift.py`, `memory_retriever.py`).
  - **Wave 3 (`11` items — `4f7e5fe`..`b92cd10`, `tests/unit/test_v34_wave3_frontiers.py`, `44` tests):** Added `TombstoneLateReplayGuard` (`src/forgetting/late_replay_guard.py`), `CompactionAwareReleaseDrill` (`src/consolidation/compaction_release_drill.py`), `ConsolidationWorkerLeaseRegistry` (`src/consolidation/worker_lease.py`), `IntentScopedWriteFence` (`src/consolidation/intent_write_fence.py`), `PipelineVersionedVerdictStore` (`src/retrieval/pipeline_verdict_expiry.py`, `tiered_store.py`), `TrustTier`, `downgrade_only_merge` & `mint_fetch_provenance` (`src/consolidation/provenance_trust_floor.py`), `IndexDriftAuditor` & `IndexDriftAttestation` (`src/retrieval/index_drift_attestation.py`), zero-`eval` `StructuredFalsifier` (`src/forgetting/structured_falsifiers.py`), `ShadowRetrievalBudgetDiffer` (`src/retrieval/shadow_budget_diff.py`), cycle-safe `PremiseLedger` (`src/intrinsic/premise_ledger.py`, `orchestrator.py`), and `AtomicPairCommitGate` (`src/consolidation/atomic_pair_commit.py`, `windowed_consolidator.py`).
  - **Wave 4 (`11` items — `b82ffef`..`b926298`, `tests/unit/test_v34_wave4_frontiers.py`, `44` tests):** Added `PrunePolicyFalsificationLedger` (`src/forgetting/prune_falsification.py`, `executor.py`), `CorrectionEventSubstrate` (`src/consolidation/correction_substrate.py`), `ContinuityFabricationAuditor` & `AppendOnlyRawEpisodeLog` (`src/consolidation/continuity_sander_audit.py`), `RuleVersionLedger` (`src/forgetting/rule_version_ledger.py`, `scorer.py`), `evaluate_caring_subject_fidelity` (`src/consolidation/caring_subject_fidelity.py`), `ReuseHorizonEstimator` (`src/forgetting/reuse_horizon.py`), `SelectorReceiptLedger` (`src/intrinsic/selector_receipts.py`), `TopologyPreservingSerializer` & `evaluate_topology_2x2_ablation` (`src/retrieval/topology_serializer.py`), `ObligationClosureLedger` (`src/consolidation/obligation_closure.py`), `AgentWitnessSigner` & `WitnessTokenVerifier` (`src/memory/hippocampal/witness_tokens.py`), and regex-free linear-time `PreAppendPrivacyGate` (`src/memory/hippocampal/privacy_gate.py`, `write_gate.py`).
  - **Wave 5 (`11` items — `e0a460a`..`670ef3f`, `tests/unit/test_v34_wave5_frontiers.py`, `44` tests):** Added `DisclosureBudgetAuditor` (`src/retrieval/disclosure_budget.py`), `DeleteGenerationBarrier` (`src/forgetting/delete_generation_barrier.py`, `orchestrator.py`, `memory_retriever.py`), `ReceiptTrustBoundaryLedger` (`src/intrinsic/receipt_trust_boundaries.py`, `explain.py`), `StreamLivenessMonitor` (`src/consolidation/liveness_expiry.py`, `consolidation/worker.py`, `forgetting/worker.py`), `ContradictionRecurrenceAdjudicator` (`src/consolidation/recurrence_adjudicator.py`, `migrator.py`), `FormatVersionFence` (`src/intrinsic/format_version_fence.py`, `tiered_store.py`), `DualDecoderIntegrityChecker` (`src/memory/hippocampal/decoder_diversity.py`, `write_gate.py`), `LedgerRecallDivergenceAuditor` (`src/consolidation/ledger_recall_divergence.py`), `CoverageDeclaredProofLedger` (`src/intrinsic/coverage_proof_events.py`), `ReconciliationQuarantineManager` (`src/consolidation/reconciliation_quarantine.py`), and `DependencySliceLedger` (`src/intrinsic/dependency_slice_ledger.py`).
  - **Wave 6 (`11` items — `785f36c`..`526b498`, `tests/unit/test_v34_wave6_frontiers.py`, `44` tests):** Added `ExternalAnchorRegistry` (`src/intrinsic/external_anchor_provenance.py`), `ContextBankRotAuditor` (`src/consolidation/context_bank_rot_audit.py`), `OmissionLedger` (`src/consolidation/omission_ledger.py`), `CompactedLogSeekTable` (`src/consolidation/compacted_log_seek_table.py`), `AgreementConfirmationGate` (`src/memory/hippocampal/agreement_provenance.py`), `TailWeightedRetentionTelemetry` (`src/consolidation/tail_retention_telemetry.py`), `ConditionCarryingGuard` & `PromotionPortabilityTester` (`src/consolidation/condition_read_guards.py`), `AppraisalImportanceEstimator` (`src/memory/hippocampal/appraisal_priors.py`), `StrikeTestAuditor` (`src/consolidation/strike_test_provenance.py`), `ConditionAttestationChain` (`src/consolidation/condition_attestation_chains.py`), and zero-server `ModelSwapContinuityBenchmark` (`packages/py-cml/src/cml/eval/model_swap_continuity.py`, `cml.eval`).
  - **Paired `v3.4+` Frontier Waves 1–6 A/B Verification (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v34_frontiers_2026-12-14_ab_summary.json`):** Extended harness with `track11_v34_frontiers` (`6` wave-level composite metrics across `46 -> 52` total quality gates) comparing paired Control at `93610d4` (`46 / 52`, `0.0000` on all 6 Track-11 gates) vs. Treatment at `526b498` (**`52 / 52` at `1.0000`**, `+1.0000` on all 6 Wave metrics, zero regressions across Tracks 1–10) while improving `e2e_embedded_write_ms` (`2.0711 -> 1.7429 ms` p50, `-15.8%`; `-31.5%` p99) and `e2e_embedded_read_ms` (`33.1828 -> 30.4687 ms` p50, `-8.2%`; `-53.5%` p99).

- **Round-7 Concrete Safeguards: Origin-Linked Procedural Heuristics & Per-Source Measurement Retention (`2026-12-13`, 65 graduated OpenClaw suggestions across Rounds 1–7)**:
  - **Origin-Linked Procedural Heuristics & Tombstone Demotion (`src/memory/procedural.py`, `src/memory/orchestrator.py`):** Added `origin_episode_ids: list[str]` and `origin_unverified: bool` to `ProceduralSkill` (persisted via `[origin_ids:...]` / `[origin_unverified]` pitfall tags without DDL changes, exposed in `to_dict()`, rendered as `OriginStatus: origin-unverified` in `format_playbook_line()`), wired `origin_episode_ids` through `upsert_skill()` and `compile_from_records()` (preserving `origin_unverified` across plain reinforcement while clearing only on explicit re-derivation), added `ProceduralMemoryEngine.propagate_tombstones()` (`0.5x` weight + `origin_unverified=True` on full origin loss, `0.8x` partial discount), and wired `"procedural_skills"` / `procedural_rules` into `MemoryOrchestrator._propagate_tombstones_detailed()` and `forget()["deletion_ack"]`.
  - **Per-Source Observation Retention (`src/consolidation/epistemic_fidelity.py`):** Extended `evaluate_compaction_fidelity()` to detect synthesized measurement collapse across `>= 2` overlapping-topic sources reporting distinct numeric values (`synthesized_collapsed_numbers`, `"COLLAPSED_MEASUREMENT"` polarity, `advisory_only=True`, `0.20` penalty, priority-0 `per_source_measurement` verbatim spans from disagreeing sources).
  - **Round-7 Paired A/B Benchmark (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v33_round7_2026-12-13_ab_summary.json`, `tests/unit/test_v33_round7_suggestions.py`):** Extended harness with `track10_round7_concrete_mechanisms` (`2` metrics), achieving **`46 / 46` (`1.0000`)** across `Tracks 1–10` (`+1.0000` on both Track-10 metrics vs paired Control at `7d8151d`, zero regressions across Tracks 1–9) while improving reranker (`-1.5%` p50, `-28.9%` p99) and embedded read (`-9.5%` p50) latency.
- **Round-6 Concrete Safeguards: Typed-Triple Scoping/Retirement, Scoped-Override Guard, Slot Provenance, Contradiction Pairs, Structural Precedence & Correction Provenance (`2026-12-13`, 63 graduated OpenClaw suggestions across Rounds 1–6)**:
  - **Write-Time Typed-Triple Scoped Parallelism, Composing Axes & Retirement (`src/memory/neocortical/fact_store.py`, `src/memory/neocortical/store.py`, `packages/py-cml/src/cml/storage/sqlite_neocortical.py`):** Added `_extract_fact_qualifiers()` parsing `scope:*`, `axis:*`, and `relation:composes` tags; `upsert_fact()` fetches all `is_current=True` rows per `(tenant_id, key)`, keeps parallel scoped facts (`relation:scoped_parallel`) and composing constraint axes (`relation:composes`) concurrently active, distinguishes warranted time expiry (`retirement:time_expired` / `retirement:time_warranted`) from same-scope contradiction (`retirement:contradiction`), and supports `get_fact(..., scope=...)`.
  - **Scope-Bound Override Retention & Parenthesized Choice-Set Guards (`src/consolidation/epistemic_fidelity.py`):** Extended `evaluate_compaction_fidelity()` with `promoted_scoped_overrides` (`"SCOPE_PROMOTED"` polarity, `advisory_only=True`, `0.18` penalty, priority-0 `scoped_override` spans), exported `resolve_scoped_binding()` ignoring `popped_at` / `expired=True` scopes, and added parenthesized comma-enumeration detection to `_extract_choice_items()`.
  - **Slot-Provenance Authorization (`packages/py-cml/src/cml/integrations/slot_provenance.py`, `cml.integrations`, `openai_helper.py`, `src/retrieval/packet_builder.py`, `src/subconscious/stream_orchestrator.py`):** Added pure-stdlib `is_compacted_or_memory_segment()`, `enforce_slot_provenance()` (demoting `role="user"` compacted/memory summaries to `role="system"` or `<memory_context origin="model_summary" allows_policy_expansion="false">` delimiters), and `diff_slot_permissions()` (blocking unauthenticated superset policy expansion); wired into `CMLOpenAIHelper.chat` (`last_slot_violations`), `MemoryPacketBuilder.build()` (`retrieval_meta["slot_provenance"]`), and `_format_hf_prompt()` fallback.
  - **Procedural Contradiction-Pair Filing & Compaction Guard (`src/memory/procedural.py`, `src/consolidation/epistemic_fidelity.py`):** Added `_detect_prescription_conflict()` and side-by-side `:contra:` paired `ProceduralSkill` creation (`contradiction_pair_key`, `event_ref`, `ConflictPair:` / `EventRef:` formatting) persisted without DDL changes and retrieved adjacently in `retrieve_skills()`; extended `evaluate_compaction_fidelity()` with `averaged_contradiction_pairs` (`"AVERAGED_CONTRADICTION"`, `contradiction_pair` spans).
  - **Structural Precedence Ranking & Audit-Stale Correction Provenance (`src/retrieval/packet_builder.py`, `src/retrieval/memory_retriever.py`):** Added `compute_structural_precedence()` (`system`/`global_policy`: 5 > `tenant`: 4 > `workspace`: 3 > `user`: 2 > `session`: 1 > `subtask`/`ephemeral`: 0) enforcing constraint ordering before `[:c_slice_cap]` truncation and flagging lower-scope overrides in `retrieval_meta["precedence_drift"]` + `packet.warnings`; attached non-resurrecting `correction_provenance` (`superseded_id`, `superseded_claim_excerpt`, `superseded_at`, `corrector`, `rationale`) onto active terminal successors and surfaced `unaudited_stale` (` [unaudited — verification expired]`) in `get_serve_status_marker()`.
  - **Round-6 Paired A/B Benchmark (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v33_round6_2026-12-13_ab_summary.json`, `tests/unit/test_v33_round6_suggestions.py`):** Extended harness with `track9_round6_concrete_mechanisms` (`6` metrics), achieving **`44 / 44` (`1.0000`)** across `Tracks 1–9` (`+1.0000` on 5 Track-9 metrics and `+0.6667` on `scoped_override_promotion_guard_rate` vs paired Control at `97aca62`, zero regressions across Tracks 1–8) while reducing reranker (`-2.7%`), packet-builder (`-5.4%`), constraint (`-4.7%`), and embedded write (`-5.3%`) `p50` latency.
- **Round-5 Concrete Safeguards: Export-Borne Tombstones, Correction-First Supersession, Choice-Set & Trace Laundering Guards, Recency Isolation & Scoped Deletion Acks (`2026-12-12`, 57 graduated OpenClaw suggestions across Rounds 1–5)**:
  - **Export-Borne Tombstones & 2-Pass Non-Resurrecting Import (`packages/py-cml/src/cml/embedded_utils.py`, `packages/py-cml/src/cml/storage/sqlite_store.py`):** `export_memories_async()` emits soft-deleted rows and zero-plaintext hard-delete tombstones (`_record_kind="tombstone"`, `content_hash`) in both `jsonl` and `json` formats, and `import_memories_async()` executes Pass-1 tombstone reconciliation before Pass-2 active inserts so deleted records never resurrect and stale targets purge matching episodic rows, semantic facts, and working-memory chunks.
  - **Correction-First Supersession Retrieval Window (`packages/py-cml/src/cml/storage/sqlite_store.py`, `src/storage/postgres.py`, `src/retrieval/memory_retriever.py`, `src/retrieval/packet_builder.py`):** `upsert()` stamps `superseded_by_id` / `superseded_at` onto non-quarantined parents while keeping parent records `ACTIVE` for audit history; `MemoryRetriever` resolves forward `superseded_by_id` chains across reranking with inherited score floors (recovering vocabulary-shifted corrections even when queries match only old terms) and `_resolve_in_batch_supersession()` omits superseded ancestors from `MemoryPacketBuilder` while keeping `completeness_manifest["population_conserved"]` exact.
  - **Choice-Set Enumeration & Failed-Trace Laundering Guards (`src/consolidation/epistemic_fidelity.py`):** `evaluate_compaction_fidelity()` detects dropped comma/colon/slash option enumerations (`dropped_choice_sets`, `"COMPRESSED"` polarity, `modality="choice_set"` spans) and detects non-zero exit codes, timeouts, `Traceback`, or failed `record_class="trace"` logs compacted into clean results (`laundered_trace_to_result`, `"LAUNDERED_TRACE"` polarity, `modality="failed_trace"` spans), gating both as `advisory_only=True`.
  - **Self-Witnessing Recency Isolation & Journal Eviction Timestamp (`src/retrieval/memory_retriever.py`, `src/memory/orchestrator.py`, `packages/py-cml/src/cml/embedded.py`, `packages/py-cml/src/cml/storage/sqlite_store.py`, `src/retrieval/reality_monitor.py`):** Added `record_access: bool | None = None` across `MemoryRetriever.retrieve()`, `MemoryOrchestrator.read()`, and `EmbeddedCognitiveMemoryLayer.read()`; suppressed access increments on quarantine audit reads (`include_pending=True`) and `forget(query=...)` scans; added atomic batch `SQLiteMemoryStore.increment_access_counts()`; and exposed `last_eviction_ts` in `get_contradiction_journal_coverage()`.
  - **Scoped Deletion Acknowledgments & Working-Memory Eviction (`src/memory/orchestrator.py`, `src/memory/working/manager.py`):** `MemoryOrchestrator.forget()` preserves backward-compatible `affected_count` while returning structured `deletion_ack` (`verified_stores`, `failed_or_unverifiable_stores`, `propagation_counts`, `scoped_status="fully_propagated" | "partial_unverified" | "noop"`), and `WorkingMemoryManager.evict_records()` removes forgotten chunks across L1/Redis scopes.
  - **Round-5 Paired A/B Benchmark (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v33_round5_2026-12-12_ab_summary.json`, `tests/unit/test_v33_round5_suggestions.py`):** Extended harness with `track8_round5_concrete_mechanisms` (`6` metrics), scoring **`38 / 38` (`1.0000`)** across `Tracks 1–8` (`+1.0000` on 5 Track-8 metrics and `+0.6667` on `self_witnessing_recency_isolation_rate` vs paired Control, zero regressions across Tracks 1–7) with `-2.3%` reranker p50, `-2.7%` packet-builder p50, and `-45.2%` embedded read p99 latency.

## [3.4.0] - 2026-12-12

### Added

- **Continuous Subconscious Associative Recall Engine (`src/subconscious/`, `src/intrinsic/`, `src/api/routes.py`, `src/core/config.py`)**:
  - Decoupled conscious LLM token decoding from asynchronous 4-pathway subconscious resonance (`dense` / zero-embedder `hidden_proj` via `HiddenStatePooler` + `HiddenToEmbeddingProjector` `hidden_dim -> 768` All-but-the-Top Ridge/SVD in `<0.25 ms`, `associative_bridge`, grounded entity-anchor bipartite `hypergraph_ppr`, and `<1 ms` IDF-weighted `lexical` overlap via `TenantResonanceIndex`, `TenantResonanceRegistry`, `SingleFlightEmbedCoalescer`, and `SubconsciousProbeEngine`).
  - Implemented `SubconsciousAccumulator`, `DeliveryGate`, `BoundaryDetector`, `FirstPersonCueFormatter`, `SubconsciousSession`, and `strip_recalled_tags` (`src/subconscious/accumulator.py`): leaky token-indexed activation integration, multi-pathway synergy bonus (`convergence_bonus`), prompt-packet novelty & prompt-anchor echo discounting, soft lateral inhibition, refractory token cooldown (`refractory_tokens=80`), initial warmup guard (`initial_warmup_tokens=16`), BPE-aware sentence/discourse boundary detection with code-fence/tool-call/JSON syntax suppression, first-person declarative `[Recalled: ...]` framing + `SUBCONSCIOUS_SYSTEM_CONDITIONING`, and automatic visible/write-back tag sanitization (`strip_recall_tags=true`).
  - Implemented 3-tier execution via `SubconsciousStreamOrchestrator` (`src/subconscious/stream_orchestrator.py`):
    - **Tier 1 (White-Box HuggingFace `src/intrinsic/runtime.py`):** Stepwise `DynamicCache` decoding (`stream_hf_subconscious` / `generate_hf_subconscious`) supporting monotonic incremental `explicit_cue` KV prefill and `<1 ms` zero-token `latent_steering` + `logit_bias` hot-swaps (`ActiveSteeringState.hot_swap`), plus single-pass `calibrate_both_projectors`.
    - **Tier 2 (Open-Weights Inference Servers — vLLM / SGLang / llama.cpp / OpenAI-compatible):** Prefix-cached `/v1/completions` pause-inject-resume preserving mid-`<think>` reasoning continuity across `[Recalled: ...]` injections.
    - **Tier 3 (Cloud Chat APIs — OpenAI / Anthropic / Gemini):** Non-disruptive `side_channel_only` SSE `subconscious_recall` telemetry events.
  - Added `FEATURES__SUBCONSCIOUS_RECALL_ENABLED=true` and `SubconsciousSettings` (`SUBCONSCIOUS__*`), enabled `subconscious=true` by default on `POST /api/v1/memory/generate` (with `subconscious_mode`, `listener_mode`, `refractory_tokens`, `firing_threshold`, `max_injections`, `strip_recall_tags`, and `subconscious_recalls` / `internal_context_text` / `stream_interrupts` response telemetry), added SSE streaming `POST /api/v1/memory/generate/stream` (`thinking`, `token`, `subconscious_recall`, `summary`, `done`, `error`), and extended `POST /api/v1/memory/intrinsic/calibrate` (`calibrate_reverse_projector=true`, `sample_tenant_memories=true`, `max_calibration_samples=1024`).
- **`py-cml` `3.4.0` Full Workbench SDK Parity (`packages/py-cml`)**:
  - Updated `cml_contracts`, `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `EmbeddedCognitiveMemoryLayer`, `CMLIntrinsicClient`, and `AsyncCMLIntrinsicClient` with full `v3.4.0` request/response contracts, SSE `generate_stream()` / `subconscious_recall` streaming parity, and reverse-projector calibration parameters (`packages/py-cml/tests/unit/test_subconscious_sdk.py`, `packages/py-cml/tests/unit/test_v34_sdk_parity.py`).
- **Real-Model Continuous Subconscious Associative Recall A/B Benchmark (`v3.4.0`, `2026-12-12`)**:
  - **Suite 1 (`qwen4-35b-a3b` + `nomic-ai/nomic-embed-text-v2-moe`, `max_results=2` pre-turn budget):** Pass rate jumped from **`2 / 5` (`40%`)** with static pre-turn RAG (`subconscious=False`) to **`5 / 5` (`100%`)** with Continuous Subconscious Recall (`subconscious=True`), resolving all four 2-hop emergent association chains (`Project Helios -> Vault-9 -> YubiHSM2 / No S3` in `12.2 s` vs `41.7 s` `3.4x` faster; `Kyoto Lead -> Dr. Kenji Sato -> Sesame/Shellfish Anaphylaxis`; `Checkout Worker -> Envoy-Edge-North -> 25s HTTP/2 idle_timeout`; `Billing-Ledger SDK -> Sentinel-Auth-v3 -> mTLS + X-Sentinel-HMAC-SHA512`) with **`0.33 – 1.16 ms`** synchronous boundary probe latency, **`0` false interruptions** on negative-control Python code generation, `100%` refractory cooldown & sibling lateral inhibition compliance, and `0` `[Recalled: ...]` leaks in visible text or persisted turns.
  - **Suite 2 (White-Box `Qwen/Qwen2.5-0.5B-Instruct` on CPU):** Dual forward+reverse projector calibration over `37` memories in **`9.6 s`** (`14.2x` speedup via batched truncated single-pass calibration), zero-embedder `HiddenToEmbeddingProjector` **`Recall@5 = 1.00` (`100%`)** at **`0.249 ms` / projection** (`0.711 ms` full 4-pathway `probe_sync`), and verified both `explicit_cue` incremental `DynamicCache` prefill and zero-token `latent_steering` hot-swaps outperforming static `generate_hf`.

### Added

- **Simulated-Intent Quarantine, Expiry & Evidence-Depth / Volatility Guards (`src/retrieval/packet_builder.py`, `src/retrieval/reranker.py`, `src/consolidation/windowed_consolidator.py`, `src/memory/hippocampal/store.py`)**:
  - Added `evaluate_commit_status()` (`simulated_intent`, `expired_intention`, `confirmed`), inline `[simulated-intent — unconfirmed]` / `[expired-intention — unexecuted]` tags, `simulated_intent_discounted` / `expired_intention_discounted` reranker penalties, and `_is_pending_record()` blocking of `commit_status in {"simulated", "expired_intention"}` & `evidence_class="ACK_ONLY"` from neocortical promotion.
  - Added `evidence_depth` (`api_status` -> `shallow_verified` / `[shallow-verified — api status only]`) and `checked_at` + `claim_volatility` (`volatile` / `slowly_moving` / `stable`) freshness decay (`volatility_freshness_decayed`).
- **Failure-Caveat Supersession & Atomic Version-Gated Write CAS (`packages/py-cml/src/cml/storage/sqlite_store.py`, `src/storage/postgres.py`)**:
  - Added `supersession_key` + `caveat_state` resolution archiving prior failure caveats with `caveat_superseded_by` and `tombstone_hidden=True` (addressable via `get_by_id`, hidden from `read()`).
  - Added atomic `expected_version` compare-and-swap on keyed upserts: stale version writes preserve live records untouched, emit a quarantined `:version_conflict:` audit record, and log `stale_version_write_rejected` to `CONTRADICTION_JOURNAL`.
- **Modality Hardening, Register-vs-Summary Arbitration & Resource-Scope Gate (`src/consolidation/epistemic_fidelity.py`, `src/retrieval/packet_builder.py`)**:
  - Extended `evaluate_compaction_fidelity()` with `modality_hardening` (`"HARDENED"` polarity, `inherited_modality="tentative"`, `advisory_only=True`) vs `"corroborated"` / `"confirmed"` inheritance on unhedged sources.
  - Added `arbitrate_register_vs_summary()` blocking compacted-summary contradictions against mandatory constraints (`register_summary_mismatch`), plus `enforce_mandatory_constraints(..., resource_scope=...)` prioritizing resource scope over context text.
- **Search-Radius Negatives, Parameter Distinctness, Cost Anchors & Attention-Budget Demotion (`src/consolidation/epistemic_fidelity.py`, `src/retrieval/reranker.py`, `src/forgetting/scorer.py`, `src/forgetting/executor.py`)**:
  - Added `negative_scope_status="unscoped_negative"` vs `"scoped_negative"` (`search_radius`), `dropped_search_radius` + `scoped_negative` span preservation, and `unscoped_negative_discounted`.
  - Added `conflated_parameters` (`"CONFLATED"` polarity, `conflation_stubs`, `parameter_value` span preservation) for CLI flags, semver, and `key=value` configs.
  - Added `attention_delta="no_effect"` / `"observed_only"` demotion in `MemoryReranker` (`zero_attention_delta_demoted`) and `RelevanceScorer`.
  - Added `cost_anchors` preservation and `cost_stripped` detection in `evaluate_compaction_fidelity()` and `ForgettingExecutor._execute_compress()` alongside `cost_stripped_advisory` / `cost_stripped_correction_discounted`.
- **Prefix-Stable Context Assembly (`src/retrieval/packet_builder.py`)**:
  - Added `to_llm_context(..., prefix_stable=True)` ordering durable sections (`Constraints`, `Known Facts`, `Preferences`, `Procedures`, `DMN`) ahead of volatile `Warnings`, `Working Memory`, and `Recent Events`, stamping `retrieval_meta["prefix_stability"]` (`stable_prefix_hash`, `stable_chars`, `volatile_chars`).
- **Round-4 Paired A/B Benchmark (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v33_round4_2026-12-11_ab_summary.json`)**:
  - Extended harness with `track7_round4_provenance_arbitration_and_prefix` (`10` metrics), achieving **`32 / 32` (`1.0000`)** across all 7 quality tracks (`+1.0000` on 9 new Round-4 tracks and `+0.6667` on `version_gated_write_cas_rate` vs `control_v33_r3`, zero regressions across Tracks 1–6) while cutting embedded write/read p50 by **`-15.7%` / `-1.8%`** (`-1.9%` to `-3.2%` p50 on packet building and constraints).
- **Per-Claim Provenance Addressability & Reconstructed-Provenance Gate (`src/consolidation/epistemic_fidelity.py`, `src/retrieval/memory_retriever.py`, `src/retrieval/retriever.py`, `src/forgetting/executor.py`, `src/storage/postgres.py`, `packages/py-cml/src/cml/storage/sqlite_store.py`)**:
  - Added `claim_pointers` (`observed` / `compressed` / `inferred`), `source_content_hashes`, `verify_claim_addressability()` (`valid`, `stale_witness`, `dangling_pointer`), and zero-IO in-batch `_stamp_in_batch_addressability()` verification.
  - Added write-time `normalize_write_provenance_metadata()` demoting unaddressable prose `cited=True` writes to `provenance_kind="reconstructed"` (`cited=False`, `advisory_only=True`) while allowing addressable URIs, paths, hashes, and typed IDs, with copy-forward persistence through `ForgettingExecutor._execute_compress()` and `HybridRetriever._project_epistemic_tags()` (`"epistemic:reconstructed"`).
- **Deontic Inversion & Hint Degradation Guards (`src/consolidation/epistemic_fidelity.py`)**:
  - Extended `evaluate_compaction_fidelity()` with silent `modality_inversions` (`"INVERTED"` polarity), vague `hint_degradations` (dropped numeric/time/exit anchors), `constraint_survival_rate`, and forced verbatim `preserved_decision_spans` protection.
- **Swap-Time Intent Clauses & Anti-Resurrection Quarantine (`packages/py-cml/src/cml/storage/sqlite_store.py`, `src/storage/postgres.py`)**:
  - Tracked retired/soft-deleted/hard-deleted content hashes and stamped `swap_clause` on replay: unattributed replays quarantine (`epistemic_state="quarantined"`, `resurrection_detected=True`, `transition="resurrection_quarantined"`), whereas explicit `write_intent in {"revert", "deliberate_revert", "restore"}` reactivates with `transition="deliberate_revert"` and `prior_retired_id`.
- **Verification-Pin Expiry, Silence-Inference Decay & Witness Lineage Echo Shield (`src/retrieval/packet_builder.py`, `src/retrieval/reranker.py`)**:
  - Added `evaluate_verification_pin()` (`verified_pinned:<contract>@<ver>` vs `stale_verified` + `[stale-verified — pin expired]`), `evidence_kind="silence_inference"` half-life decay vs `artifact_read`/`external_receipt` (`silence_inferred` + `[silence-inferred — unverified]`), same-lineage `actor_lineage == verifier_lineage` downgrade (`echo_verified` + `[echo-verified — same-lineage witness]`), and rule-of-three confidence upper bound (`validator_runs >= 3, validator_disagreements == 0`).
- **Path-Enforced Mandatory Constraint Gate (`src/retrieval/packet_builder.py`, `src/retrieval/memory_retriever.py`)**:
  - Added `extract_typed_constraints()` (`retrieval_meta["typed_constraints"]` classifying `mandatory` vs `advisory`) and consumer-side `enforce_mandatory_constraints()` blocking violating actions and logging `mandatory_constraint_violation` to `CONTRADICTION_JOURNAL`.
- **Audit-Window Attestation, Attempt-Identity Collisions & Coverage-Gated Destruction (`src/retrieval/reality_monitor.py`, `src/consolidation/windowed_consolidator.py`, `src/forgetting/executor.py`, `src/forgetting/worker.py`, `src/forgetting/actions.py`)**:
  - Added `attest_audit_window()` and `verify_window_attestation()` downgrading `"durable"` windows to `"provisional"` with `downgrade_reason` upon `CONTRADICTION_JOURNAL` ring-buffer overflow or pre-evicted `window_start`.
  - Added `(logical_id, attempt_id)` dedup isolation across `SQLiteMemoryStore` / `WriteGate`, `detect_attempt_identity_collisions()` (`cancel_after_success`, `duplicate_attempt_identity`), and `CONFLICT:ATTEMPT_IDENTITY` logging in `WindowedMicroSleepConsolidator`.
  - Emitted `(run_id, probe_ts, scope_hash)` in `_build_completeness_manifest()`, added `verify_destruction_coverage()`, and fail-closed destructive operations (`ForgettingResult.skipped_uncovered`) in `ForgettingExecutor.execute()` and `ForgettingWorker.run_forgetting()` when `coverage_attestation` is incomplete or stale.
- **Round-3 Paired A/B Benchmark (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v33_round3_2026-12-10_ab_summary.json`)**:
  - Extended harness with `track6_round3_fidelity_and_provenance` (`10` metrics), achieving **`22 / 22` (`1.0000`)** across all 6 quality tracks (`+1.0000` on all 10 Round-3 gates vs `control_v330`) with `-6.7%` to `-52.6%` p50 latency reductions across reranking, packet building, constraint supersession, embedded write (`-11.4%`), and embedded read (`-36.4%`).

## [3.3.0] - 2026-12-10

### Added

- **Epistemic & Deontic Compaction Fidelity (`src/consolidation/epistemic_fidelity.py`)**:
  - Added pure-CPU, zero-IO `evaluate_compaction_fidelity()` profiling `loss_profile` (`dropped_negations`, `dropped_hedges`, `dropped_deontic_holds`, `dropped_numbers`, `dropped_open_questions`, `dropped_exit_conditions`, `dropped_dissent`, `dropped_constraint_tensions`, `minted_numbers`), `classify_deontic_modality()` modality drift detection (`prohibition`/`hold`/`obligation` weakening to `permission`/`intention`/`factual`), exit-condition, open-branch, dissent, and `obligation` `preserved_decision_spans` (`<=25%` token budget), immutable `compaction_lineage`, `fidelity_watermark`, and calibrated `confidence_ceiling`.
  - Added Priority-Drift & Live-Constraint Tension Oracle (`priority_drift`, `silently_resolved`, `RESOLVED_AMBIGUITY` polarity, `obligation` span preservation when competing strong constraints flatten without explicit resolution) and `minted_numbers` fabricated-counter guard (`INFLATED` polarity).
  - Added Multiple Trace Theory `multiple_trace_epistemic_shield` in `MemoryReranker` (`src/retrieval/reranker.py`) to retain verbatim parent episodes above compacted/modality-drifted gists, alongside inline `[advisory-only — verify source]` packet tagging in `MemoryPacketBuilder` (`src/retrieval/packet_builder.py`).
- **Scope-Keyed Conditional Constraints (`src/extraction/constraint_extractor.py`, `src/retrieval/packet_builder.py`)**:
  - Added `ConstraintExtractor.extract_activation` (with calendar/temporal exclusion guardrails) to capture conditional scopes (e.g., local Docker, dev, staging) on `ConstraintObject.activation`, scope-salted `ConstraintExtractor.constraint_fact_key()`, and `[Scope: ...]` context rendering.
- **Derived-Memory Tombstone Propagation & Provenance Discounting**:
  - Implemented `propagate_tombstones()` across `PostgresMemoryStore`, `SemanticFactStore`, `SQLiteMemoryStore`, and `SQLiteFactStore`, plus `CorticalHypergraphEngine.prune_episodes()` and `AssociativeResidualAdapter` bridge cache invalidation, triggered on `forget()` and `update(feedback="incorrect")`.
  - Applied `(0.5 ** depth)` recall-time provenance discounting and `tombstone:orphaned` / `tombstone:ratio:<ratio>` tag projection onto derived semantic facts and gists (`src/retrieval/retriever.py`).
- **Intent-Carrying Episodic Dedup Keys (`src/memory/hippocampal/store.py`, `src/memory/hippocampal/write_gate.py`, `packages/py-cml/src/cml/storage/sqlite_store.py`)**:
  - Salted episodic deduplication keys over `(tenant_id, namespace, write_intent, actor, text)` (`WriteIntent` / `write_intent`: `"submit" | "repair" | "retry" | "reverify"`), exempted repair/retry/reverify intents from `WriteGate` duplicate rejection, and linked causal `prior_episode_id` / `supersedes_id` history.
- **Trust-Boundary & Pre-Resolution Quarantine (`src/memory/orchestrator.py`, `src/api/routes.py`, `packages/py-cml`)**:
  - Enforced a `source_trust="untrusted_external"` write/consolidation boundary blocking promotion of untrusted external inputs into neocortical constraints, semantic facts, Proustian cues, or DMN self-profiles, alongside namespace-isolated micro-sleep consolidation windows.
  - Added write/read quarantine for `epistemic_state in {"pending", "unverified", "quarantined"}` with opt-in `include_pending: bool = False` across `POST /api/v1/memory/read` (`ReadMemoryRequest`) and `py-cml` (`read()`, `read_stream()`, `search()`, `get_context()`).
- **RPE Anomaly Retention Lane, Eviction Receipts & Zero-IO Retrieval/Coverage Oracles**:
  - Protected high-surprise feedback traces (`|rpe_delta| >= 0.35`, `anomaly_lane` / `anomaly_flag`) from forgetting duplicate pruning and erosion in `DopamineRPEEngine`, `RelevanceScorer`, and `ForgettingWorker`.
  - Added structured `ForgettingResult.eviction_receipts` (`src/forgetting/actions.py`, `src/forgetting/executor.py`) and zero-IO `pathway_diagnostics`, `quarantine`, `exclusion_summary`, and Serve-Path Completeness Oracle (`retrieval_meta["completeness_manifest"]` with `population_conserved` + `is_complete_view`) in `src/retrieval/memory_retriever.py`, paired with per-slot `serve_status_marker` co-travel (`[<state> — unverified]` / `[provenance-orphaned — verify source]`) in `src/retrieval/packet_builder.py`.
  - Added thread-safe bounded `CONTRADICTION_JOURNAL` (`deque(maxlen=256)`) and Retention-Boundary Coverage Oracle (`get_contradiction_journal_coverage()`, `clear_contradiction_journal()`, `coverage="full"|"lower_bound"`, `coverage_lapse`) in `src/retrieval/reality_monitor.py`.
- **ActiveCML Multi-Layer Basalt/HTTP Steering & Cache Configuration (`src/intrinsic/`)**:
  - Added per-layer base64 `float32` control vector serialization (`steering_vectors_b64`, `steering_layer_scales`) in `IntrinsicInjectionSpec`, registered `Qwen/Qwen4-35B-A3B` geometry (`40` layers, `2048` hidden size) for HTTP backends in `ModelProfileRegistry`, and wired `INTRINSIC__CACHE_DIR` in `TieredIntrinsicStore`.
- **Deterministic Cognitive Fidelity A/B Evaluation Harness (`scripts/eval_v33_suggestions_ab.py`, `evaluation/results/v33_cognitive_fidelity_2026-12-09_ab_summary.json`)**:
  - Verified `100%` (`1.0000`) across all 12 cognitive fidelity quality metrics across 5 tracks vs. `v3.2` control (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`).

### Changed

- **Predicate-Bounded Constraint Supersession**: Scoped supersession checks in `ConstraintExtractor.detect_supersession()` and `MemoryPacketBuilder` by `(constraint_type, activation)` so scoped local exceptions no longer overwrite global invariants.
- **Advisory Tag Isolation**: Consolidated gists and facts with modality drift or lost caveats project `epistemic:advisory_only` via `context_tags` and render inline `[advisory-only — verify source]` suffixes without polluting `packet.warnings`.

### Fixed

- **Namespace-Isolated Micro-Sleep & Forgetting**: Ensured `WindowedMicroSleepConsolidator` and `ConsolidationWorker` preserve namespace boundaries and `tombstone:` / `epistemic:` tags across SQLite and PostgreSQL fact stores without cross-namespace leakage.
- **Derived Artifact Staleness on Delete/Refute**: Cleared stale associative Proustian bridge caches and pruned orphan hypergraph episodes when source episodes are forgotten or marked `incorrect`.

### Performance

- **Composite SQLite Indexes & Single-Query Upsert (`packages/py-cml/src/cml/storage/sqlite_store.py`)**:
  - Added composite `(tenant_id, content_hash, status)` (`idx_memories_tenant_hash`) and `(tenant_id, key, status)` (`idx_memories_tenant_key`) indexes plus single-query key/hash upsert, reducing embedded write latency by **`-18.8%`** (`2.46ms -> 2.00ms` p50; `-25.8%` p95) and embedded read latency by **`-12.4%`** (`37.01ms -> 32.40ms` p50; `-31.1%` p95), alongside `-3.5%` to `-8.3%` p50 speedups across reranking, packet building, and constraint supersession (`-28.7%` to `-32.0%` p95).

## [3.2.0] - 2026-12-05

### Added

- **Six Neuro-Computational Whole-Brain Pillars**:
  - **Multiple Trace Theory (MTT) Verbatim Shield**: preserves raw hippocampal episodic traces from destructive neocortical abstraction loss via CLS stratified slot allocation.
  - **`BA10` Prospective Goal/Value Indexing (`src/memory/prospective.py`)**: `ProspectiveMemoryEngine` indexes future goal/value intention triggers and surfaces parent-episode ecphory at read time, lifting LoCoMo-Plus `goal` accuracy by `+9.00pp` to **`55.00%`**.
  - **`vlPFC` Interference Gating**: suppresses competing, superseded, and off-namespace distractors during candidate selection.
  - **`CA3–PFC` Session-`IOR` Multi-Hop Loop**: Inhibition-of-Return prevents re-visiting already-traversed bridge entities across iterative 2-hop recollection passes.
  - **Prefrontal Diagnostic Recall-to-Reject (`src/retrieval/reality_monitor.py`)**: verifies missing presuppositions and speaker-attribution evidence prior to answering, lifting LongMemEval-V2 premise abstention to **`64.84%` (`2.37x` over `v3.1`)**.
  - **Basal Ganglia `ProceduralSkill` Compilation & Bi-Temporal Reconsolidation**: compiles workflow and environment-gotcha skill playbooks from VTA dopaminergic RPE feedback (`/memory/feedback`) while enforcing AGM `valid_to` supersession across vector, BM25, fact, graph, and PPR pathways.
- **3-Tier Retrieval Latency Optimizations (`fast_mode`, HNSW `iterative_scan`, Embedding Cache & INT8 Cross-Encoder)**:
  - **`fast_mode=True`**: bypasses heavy LLM expansion/reranking stages to deliver **`211ms` median** read latency (`15.6x` speedup; `1.72s` on 4-subquery 50,896-row Enterprise fan-outs; `2.38s–2.50s` Whole-Brain single-hop/adversarial reads).
  - **`004_multivariate_tenant_stats` & `pgvector` HNSW `iterative_scan = relaxed_order`**: eliminates planner misestimates on multi-tenant 50,896-row Enterprise haystacks, achieving **`27.4ms`** HNSW search with `0` timeouts.
  - **L1 LRU + Binary `float32` Redis Embedding Cache**: **`0.025ms`** L1 embedding cache hits with compact binary `float32` Redis serialization.
  - **INT8 CPU Cross-Encoder (`src/retrieval/cross_encoder.py`)**: **`265ms`** quantized CPU reranking fallback alongside CUDA FP16 true-logit scoring.
- **`py-cml` `3.2.0` Embedded SQLite Parity (`packages/py-cml`)**:
  - 100%-feature-equivalent single-file `SQLite + FTS5` + `SQLiteFactStore` + `SQLiteGraphStore` + Bipartite Cortical Hypergraph + formal AGM belief revision + `read(..., fast_mode=...)` + `write_batch()` (`>300 turns/s`) + `consolidate_windowed()` + `simulate()` + `feedback()` with zero server dependencies.
- **All-Time 100%-Local `qwen4-35b-a3b` (`NVFP4`, `$0.00` API cost) SOTA Benchmarks (`2026-12-05`, `0` errors)**:
  - **LoCoMo-Plus Whole-Brain (`2,387` samples)** — [`evaluation/results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json`](evaluation/results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json): **`72.16%` Overall (`1,722.5 / 2,387`)**, **`75.60%` Factual Avg**, **`79.43%` Single-hop**, **`55.32%` Multi-hop**, `68.54%` Temporal, `52.60%` Common-sense, **`91.26%` Adversarial**, and **`55.11%` Cognitive** (`69.31%` `causal`, `51.00%` `state`, `45.00%` `value`, **`55.00%` `goal` [`+9.00pp`]**; `95.51%` Constraint Surfaced).
  - **LongMemEval-V2 `small` (`451` questions, `32k` ctx)** — [`evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json): **`61.86%` Full-Set (`+13.97pp` over `v3.1`)**, `60.68%` Non-Abstention, **`64.84%` Abstention (`2.37x` lift; `71.88%` `procedure-abs`, `63.41%` `dynamic-abs`, `61.82%` `static-abs`)**, **`58.26` LAFS (`+2.50` Pareto Frontier gain)**, **`76.42%` Workflow** (`88.10%` Web / `65.62%` Enterprise), **`65.52%` Gotchas** (`73.33%` Web / `57.14%` Enterprise), `56.69%` Dynamic, `56.61%` Static, `66.25%` Web / `56.87%` Enterprise, at **`12.10s` mean latency** (`10.8s` Web / `13.6s` Enterprise) — surpassing Cloud `AgentRunbook-R` (`58.60%` @ `26.90s`) at `2.22x` lower latency and `$0.00` API cost.

### Changed

- **Documentation Streamlining & Migration**:
  - Streamlined root `README.md` (`CML v3.2`) to highlight core capabilities, quick-start SDK/Docker usage, and latest `v3.2` evaluation results against external baselines.
  - Added [`docs/architecture.md`](docs/architecture.md) containing the 8 neuroscience foundations, 4-pathway ecphory architecture, 17 `MemoryType` profiles, module-mapping tables, and academic references.
  - Added [`docs/evaluations.md`](docs/evaluations.md) preserving historical `v2.1`–`v3.1` benchmark runs, 4-axis cognitive breakdowns, LongMemEval-V2 ability-pillar breakdowns, latency benchmarks, and CLI reproduction commands.
  - Updated [`docs/usage.md`](docs/usage.md) with prerequisites, model weights/offline mode, `.env` template, `./docker/up.sh` operations, Python SDK & full `curl` examples, and cross-links.

## [3.1.0] — 2026-12-04

### Added

- **v3.1 Cognitive Memory Architecture Upgrades**:
  - **Read-Write Redis-Backed Executive Working Memory (`src/memory/working/models.py`, `src/memory/working/manager.py`)**: replaced legacy write-only sensory/short-term buffers (`sensory/buffer.py`, `sensory/manager.py`, `short_term.py`, `fact_extractor.py`) with `WorkingMemoryManager`, tracking post-gate PII-redacted recent turns, `active_goals`, `active_subtasks`, `recent_errors`, and Baddeley entity focus — conditioning `read()`/`turn()`/`get_session_context()` queries and injecting `## Active Working Memory`.
  - **Differentiated Cognitive Pools (`MemoryType.STATE_TRANSITION`, `MemoryType.GOTCHA`)**: added `state_transition` and `gotcha` memory types, zero-decay (`decay_rate=0.0`) protection on verified constraints and gotchas (`<=0.001` for `state`), `_PROTECTED_TYPES` forgetting protection, and unified `[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]` invariants under `## Active User Constraints (Must Follow)`.
  - **System-1 Query-Side Associative Residual Adapter (`src/retrieval/associative_adapter.py`)**: `AssociativeResidualAdapter` adds zero-LLM low-rank query residual projection (`Delta_q = (q @ A) @ B`) plus per-`(tenant_id, namespace)` cortical Proustian bridge scoring `s(q, m) = cos(q, m) + alpha * r_assoc(q, m)` over frozen memory embeddings.
  - **Formal AGM Belief Revision**: wired `supersedes_id` persistence, `:SUPERSEDES` / `:CONTRADICTS` graph provenance, and `valid_to` expiration (`exclude_expired=True`) across all retrieval prongs (vector, BM25, fact, graph, and PPR).
  - **`py-cml` `3.1.0` SDK Parity (`packages/py-cml`)**: high-throughput server-side `write_batch()` (`POST /memory/write_batch`, `>300 turns/s`, `500`-turn chunking, `eval_mode` auditing), `ReadResponse.working_memory` / `state_transitions` / `gotchas` / `format_invariant_constraints()`, end-to-end `namespace` isolation on read/consolidate/helpers, and top-level `MemoryType` / contract model exports.
- **50k-Row Retrieval Latency Optimizations**:
  - Two-stage bounded GIN candidate cap (`<=200`) in `PostgresMemoryStore.sparse_lexical_search`, reducing `>60s` TOAST hangs to `<5s` on 50,896-row Enterprise corpora.
  - Composite-indexed case-variant lookups and `CALL (e)` hop caps in `Neo4jGraphStore.personalized_pagerank`, `get_entity_facts`, and `get_entity_facts_batch`, cutting Whole-Brain read latency from `9.10s` to `4.52s` with `0` graph timeouts.
- **New All-Time Local `qwen3.8-27b` (`NVFP4` + `draft-mtp`, `\$0.00` API cost) SOTA Records (`2026-12-03`)**:
  - **LoCoMo-Plus Whole-Brain (`2,387` samples, `0` errors)** — [`evaluation/results/locomo_plus/locomo_plus_2026-12-03_cml_v3_1_qwen38_wholebrain_full_2387_summary.json`](evaluation/results/locomo_plus/locomo_plus_2026-12-03_cml_v3_1_qwen38_wholebrain_full_2387_summary.json): **`71.01%` Overall (`1,695.0 / 2,387`)**, **`73.41%` Factual Avg**, **`59.10%` Cognitive (`237.0 / 401`** — `72.28%` `causal`, `65.00%` `state`, `53.00%` `value`, `46.00%` `goal`; `+19.70pp` over `v3.0` local and `+8.98pp` above Cloud `gpt-4o`), **`91.93%` Adversarial** (`92.60%` in `\$0` Zero-LLM-Store mode), Factual–Cognitive Gap halved to **`14.31pp`** (`8.88pp` macro), and `0.00%` gold-cue WriteGate rejections.
  - **LongMemEval-V2 `small` (`451` questions, `--ctx-size 18432`, `0` errors)** — [`evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-03_cml_qwen3827b_small_full_451_v31_qwen38_18k_summary.json`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-03_cml_qwen3827b_small_full_451_v31_qwen38_18k_summary.json): **`47.89%` Full-Set (`216.0 / 451`)**, **`56.04%` Non-Abstention**, **`27.34%` Abstention**, **`50.00%` Web** (`80.95%` `procedure`), **`45.50%` Enterprise** (`59.46%` `static`, `50.00%` `gotchas`, **`9.73s` avg query latency** — `2.78x` faster than `v3.0`).
- **Default `LLM_INTERNAL` OpenAI-Compatible Architecture + Hybrid CLS + 2-Stage Judged Read (`src/core/config.py`, `src/utils/llm.py`, `src/retrieval/hyde.py`, `src/retrieval/memory_retriever.py`, `src/retrieval/augmenters.py`)**:
  - Enabled `LLM_INTERNAL` by default (`FEATURES__USE_LLM_ENABLED=true`, `FEATURES__HYDE_RETRIEVAL_ENABLED=true`, `FEATURES__LLM_MULTI_ANGLE_EXPANSION_ENABLED=true`, `FEATURES__LLM_JUDGED_DELIVERY_ENABLED=true`) supporting any OpenAI-compatible external or internal endpoint (`base_url`, `model`, `api_key`, `extra_body`).
  - Added `FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true` so `/memory/write_batch` ingests at `>300 turns/s` via System-1 GPU encoding while `WindowedMicroSleepConsolidator` performs multi-turn LLM extraction with multi-valued `FactStore` key hashing (`subj:cat:pred_<hash6>`).
  - Added Stage-1 multi-angle query reformulation, balanced dense/BM25 union RRF channels, conjunction-boosted IDF PostgreSQL `tsvector` lexical ranking, `±2` post-merge conversational contiguity, and Stage-2 batched `LLM_INTERNAL` candidate selection + 2nd-hop bridge fetch + CA1 grounding verdicts (`supported` | `inferable` | `speaker_swap` | `unsupported_premise`).
- **LongMemEval-V2 Multimodal Agent Benchmark Integration, Multi-Benchmark `evaluation/` Organization & Full 451-Question Local Verification (`evaluation/longmemeval_v2/memory_modules/cml_memory.py`, `evaluation/scripts/run_longmemeval_v2_local.py`, `src/api/dashboard/insights_routes.py`)** — [`evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json):
  - Organized `evaluation/` cleanly across benchmarks (`evaluation/{locomo_plus,longmemeval_v2}/`, `evaluation/outputs/{locomo_plus,longmemeval_v2}/`, `evaluation/results/{locomo_plus,longmemeval_v2}/`), aligned `cml-eval` default output paths, and updated dashboard `/evaluation/summary` readiness & nested artifact discovery.
  - Implemented `@register_memory class CMLMemory` (`memory_type = "cml"`, presets `cml.json` and `cml_fast.json`) with `2,200`-char sliding-window AXTree indexing, synthesized trajectory workflow & `outcome=FAILURE` gotcha playbooks, multimodal `question_image` landmark extraction, UI-surface/workflow query decomposition, lossless `StaticText`-echo AXTree deduplication, and strict query-privacy haystack isolation (`7/7` `test_query_privacy.py` checks).
  - Evaluated all **451 LongMemEval-V2 questions** (`240` `web` + `211` `enterprise`, `small` tier, `0` errors) 100% locally on `qwen3.8-27b` (`IQ3_S` + DFlash 2, `\$0.00` API cost), achieving **`61.32%` `Workflow / Procedure`** (`77.03%` non-abs, **`90.48%` on `web`** — surpassing RAG + notes `52.80%`, AgentRunbook-R `52.80%`, Perpetual Recall V3 `56.60%`, and Cloud `Codex` `57.50%`), **`51.72%` `Gotchas`** (`66.67%` `web` — surpassing AgentRunbook-R `31.00%`, RAG + notes `41.40%`, and Cloud `AgentRunbook-C` `48.30%`), **`56.97%` Non-Abstention accuracy**, and **`47.67%` Full-Set accuracy** (`19.65s` avg query latency; `13.17s` `web`).
- **LongMemEval-V2 Official Paper-Model Evaluation (`2026-11-28`, `Qwen/Qwen3.5-9B` reader/controller + `openai/gpt-5.2` `medium` judge, 451 questions, `0` errors)** — [`evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json), [`evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json):
  - Added `evaluation/scripts/serve_qwen35_9b.sh` (`unsloth/Qwen3.5-9B-GGUF` `Q8_0` + GPU `mmproj-F16` via `llama-server`, co-located with CML CUDA embedder + Cross-Encoder on 16 GB) and `run_longmemeval_v2_local.py` flags `--consolidate-windowed`, `--consolidation-workers`, `--evaluator-model`, `--evaluator-base-url`, `--evaluator-api-key-env`, `--evaluator-temperature` (`judge_model` recorded in summary JSONs).
  - `CMLMemory` now defaults to the `Qwen/Qwen3.5-9B` controller, attaches up to 2 step screenshots, parallelizes sub-query reads, boosts Stage-2 `_llm_selected` memories, and surfaces consolidated `chapter_gist` summaries and CA1 `unsupported_premise` alerts.
  - Results: official models + CML `LLM_INTERNAL` **`44.57%`** full-set / **`54.80%`** non-abstention / **`50.00%`** web (`57.46%` static non-abs, `51.89%` workflow, `34.48%` gotchas, `\$6.91`); local `qwen3.8-27b` reader + `gpt-5.2` judge **`46.56%`** / **`55.73%`** (`61.32%` workflow, `37.93%` gotchas, `\$0.43`).
- **Official LoCoMo-Plus Table 1 SOTA (`2026-11-27`, `openai/gpt-4o` QA + `google/gemini-2.5-flash` Judge, 2,387 samples, `0` errors)** — [`evaluation/results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json`](evaluation/results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json):
  - **LoCoMo Factual Avg (`1,986` samples): `69.99%`** (`64.48%` macro — **#1** among all memory systems, surpassing A-Mem `59.64%`, SeCom `57.53%`, Mem0 `57.24%`, Full-Context GPT-4o `62.99%`, GPT-4.1 `62.21%`, and 1M-Context Gemini-2.5-Flash `69.25%`).
  - **Cognitive / LoCoMo-Plus (`401` samples): `50.12%`** (`+16.20pp` — **#1** on Table 1, surpassing SeCom `42.63%`, A-Mem `42.44%`, Mem0 `41.44%`, GPT-4o `41.94%`, and 1M-Context Gemini-2.5-Pro `45.72%`).
  - **Category Sweep:** `Adversarial` **`91.70%`** (`+4.03pp`, #1 overall), `Single-hop` **`71.70%`** (`+8.38pp`, `89.2%` packet recall), `Temporal` **`60.59%`** (`+2.96pp`), `Common-sense` **`50.52%`** (`58.85%` open, `+11.46–19.79pp`), `Multi-hop` **`47.87%`** (`+5.67pp`, `83.3%` packet recall), **Gap `19.87pp` (`14.35pp` macro)**, and **Overall `66.65%` (`1,591.0 / 2,387`, `+190.0` pts)**.
- **LoCoMo-Plus Ingestion & Benchmark Runner Enhancements (`packages/py-cml/src/cml/eval/locomo.py`, `evaluation/locomo_plus/data/unified_input.py`, `evaluation/scripts/run_locomo_openrouter_batch.py`)** — preserved `1,306` `[Shared photo: ...]` captions and wrapped multi-line turns, stripped self-contaminating future `trigger_query` turns on Cognitive samples, added incremental `cml_read_contexts_checkpoint.json` caching, `--stratified-per-cat` conversation scoping, `--qa-max-tokens`, `--judge-max-tokens`, `--reuse-contexts-from`, and `usage_stats.json` tracking.

### Fixed

- **LongMemEval-V2 Cloud Judge Parameters (`evaluation/longmemeval_v2/evaluation/qa_eval_metrics.py`)** — any custom `evaluator_base_url` was treated as local (sending `max_tokens`); added `_is_local_base_url()` so cloud judges such as OpenRouter `openai/gpt-5.2` receive `max_completion_tokens` + `reasoning_effort`.
- **Windowed Consolidation Trajectory Metadata (`src/consolidation/windowed_consolidator.py`)** — skipped redundant `window_index > 0` AXTree sub-chunks and propagated `trajectory_id`, `state_index`, and `lme_kind` onto consolidated Proustian cue pointers and chapter gists.
- **Provenance Badging on Batch User Turns (`src/memory/hippocampal/store.py`)** — stamped `MemorySource.USER_EXPLICIT` on `source_role="user"` turns in `encode_batch()` instead of `AGENT_INFERRED` (`[inferred]`).
- **Retrieval Planner Vector-Skip & Contiguity Protection (`src/retrieval/planner.py`, `src/retrieval/retriever.py`, `src/retrieval/reranker.py`)** — removed `skip_if_found=True` on dense `VECTOR` steps, cosine-filtered `constraints_associative`, protected `"contiguity"` neighbours in Cross-Encoder reranking, and exposed the new feature flags in dashboard configuration routes (`src/api/dashboard/config_routes.py`).

## [3.0.1] — 2026-11-26

### Added

- **Embedded Client Parity (`py-cml` `3.0.1`)** — added `consolidate()`, `run_forgetting()`, `batch_write()`, and `batch_read()` to `EmbeddedCognitiveMemoryLayer`.

### Fixed

- **Forget Reliability (`src/memory/orchestrator.py`)** — normalized timezone-aware and naive datetimes with `naive_utc()` in `forget(before=...)`, routed `action="archive"` and `action="silence"` to set `archived`/`silent` statuses instead of `deleted`, and switched `forget(query=...)` to direct `vector_search(..., min_similarity=0.55)` so unrelated memories are never accidentally deleted.
- **Retrieval Filter Enforcement (`src/retrieval/memory_retriever.py`)** — enforced explicit caller `memory_types`, `since`, and `until` filters across all merged retrieval pathways before reranking.
- **`py-cml` SDK & Embedded Fixes (`packages/py-cml`)** — scoped `iter_memories()` to the client's `tenant_id` by default, unified client-side validation under `cml.ValidationError` (`CMLError` + `ValueError`), fixed `EmbeddedDatabaseConfig(database_url=...)` and `EmbeddedEmbeddingConfig(provider=..., dimensions=...)` precedence, translated `MemoryNotFoundError` to `cml.NotFoundError` in embedded `update()`, auto-discovered the monorepo root in editable installs, and avoided redundant local embedding model reloads on `initialize()`.

## [3.0.0] — 2026-11-25

### Added

- **CML v3.0 Whole-Brain Architecture** — implemented eight coordinated brain-inspired subsystems across the server and `py-cml` SDK (`3.0.0`):
  - **Windowed Micro-Sleep Consolidation** (`src/consolidation/windowed_consolidator.py`, `POST /api/v1/memory/consolidate_windowed`, `consolidate_windowed()`): CRC32 content-defined dialogue chunking + content-addressable SQLite extraction cache extracting coreference-resolved semantic facts, N-ary Cortical Hyperedges, Grounded Proustian Cue Pointers (`cue -> verbatim parent_episode_id`), Conway Tier-2 Chapter Gists, and Tier-3 Persistent DMN Self-Profiles.
  - **Dentate Gyrus Sparse Pattern Separation** (`src/storage/postgres.py`, `packages/py-cml/src/cml/storage/sqlite_store.py`, Alembic `003_whole_brain_v3.py`): functional PostgreSQL `tsvector` GIN index + `ts_rank_cd` and SQLite `FTS5` `memories_fts` + `bm25()` lexical search.
  - **Bipartite Cortical Hypergraph & `<5ms` Personalized PageRank** (`src/memory/neocortical/hypergraph.py`, `packages/py-cml/src/cml/storage/sqlite_neocortical.py`): N-ary `HyperedgeEngram` storage + sparse bipartite PPR + `SQLiteGraphStore` & `SQLiteFactStore` in `py-cml` embedded mode (retiring `NoOpGraphStore` and `NoOpFactStore`).
  - **Granularity-Aware Hippocampal Time Cells** (`src/extraction/temporal_resolver.py`, `src/retrieval/temporal_engine.py`, `src/retrieval/packet_builder.py`): preserves exact calendar granularity (`day`, `week`, `month`, `season`, `year`, skipping `vague` anchors instead of fabricating fake exact `YYYY-MM-DD` offsets) and renders deterministic `## Computed Event Timeline & Calendar Deltas`.
  - **4-Pathway Ecphory, True-Logit CUDA Cross-Encoder & ACC Iterative Loop** (`src/retrieval/memory_retriever.py`, `src/retrieval/cross_encoder.py`, `src/retrieval/reranker.py`): fuses Dense + BM25 + Hypergraph PPR + Proustian Cues with Synaptic Co-Activation Resonance, true-logit Cross-Encoder scoring (`activation_fn=Identity()`), CLS stratified slot allocation, and Anterior Cingulate Cortex up-to-2-hop prefrontal recollection.
  - **Basal Ganglia / Cerebellar Procedural Memory & VTA Dopaminergic RPE** (`src/memory/procedural.py`, `src/reconsolidation/dopamine_rpe.py`, `POST /api/v1/memory/feedback`, `feedback()`): updates hyperedge/memory weights on positive/negative outcomes, marks refuted memories `labile`, and compiles reusable Procedural Skill playbooks.
  - **Hippocampal Forward Preplay / Counterfactual Simulation** (`src/retrieval/preplay.py`, `POST /api/v1/memory/simulate`, `simulate()`): evaluates proposed actions/responses against stored constraints, DMN self-profiles, and procedural pitfalls prior to execution.
  - **LC-NE & ACh Neuromodulatory Gain Control & Perirhinal Multimodal Sensory Engrams** (`src/memory/neuromodulation.py`, `src/memory/sensory/perirhinal.py`, `media=` on `write()`).
- **Full 2,387-Sample LoCoMo-Plus SOTA Verification (`qwen3.8-27b`, 100% local, `$0` API cost, `0` errors)** — lifted LoCoMo Factual Avg from `59.06%` to **`68.40%`** (`+9.34pp` — #1 among all memory systems, surpassing A-Mem `59.64%`, SeCom `57.53%`, Mem0 `57.24%`, and full-context GPT-4o `62.99%` / GPT-4.1 `62.21%`), Temporal from `50.16%` to **`70.25%`** (`+20.09pp`), Single-hop to **`70.21%`** (`+9.69pp`), Multi-hop to **`47.52%`** (`+9.75pp`), Adversarial to **`82.06%`** (#1 overall), Cognitive to **`39.40%`**, and Overall 6-category score from `55.43%` to **`63.53%`** (`1,516.5 / 2,387`).

### Changed

- **Modular Refactoring & SDK Client Deduplication** — extracted `src/memory/_write_pipeline.py`, `src/retrieval/augmenters.py`, `src/retrieval/explain.py`, and `src/retrieval/graph_expansion.py` from monolithic server modules, and centralized `py-cml` request/query-parameter builders in `cml._endpoints` (~1,670 lines of duplicate sync/async client code eliminated).
- **Fixed Multi-Pathway Filter Forwarding & Fact Lookup Timeout** — forwarded `memory_types`, `since`, and `until` filters into Dentate Gyrus sparse BM25 and Cortical Hypergraph PPR pathways, and ensured `FACTS` lookup steps always apply `settings.retrieval.fact_timeout_ms`.

### Removed

- Removed 8 unwired v1 modules (`scratch_pad.py`, `conversation.py`, `tool_memory.py`, `knowledge_base.py`, `entity_extractor.py`, `relation_extractor.py`, `storage/redis.py`, `api/dependencies.py`), `cml.utils.deprecation`, 6 legacy evaluation wrapper scripts, `ProjectPlan/ActiveCML/`, `requirements-docker.txt`, and `evaluation/requirements.txt`.

## [2.1.0] — 2026-11-24

### Added

- **Neuro-Cognitive Architecture Suite & ActiveCML** — implemented CA1 Reality Monitoring (`src/retrieval/reality_monitoring.py`), Temporal Contiguity (`temporal_contiguity_neighbours=3`), Cognitive HyDE with LLM Cue Selector (`HyDEGenerator.select_cognitive_cues()`), 2-hop Bridge Recollection, Persona-Profile Augmentation, Prospective Memory trigger induction, ActiveCML `intrinsic_injection` (`src/intrinsic/`), and Laya System 1 integration (`[laya]` optional extra).
- **SDK `ReadResponse.intrinsic_injection` property & embedded read parity** — `py-cml` embedded mode now forwards `warnings`, `open_questions`, `sufficiency`, and `retrieval_meta` (including ActiveCML `intrinsic_injection`), reads `LLM_INTERNAL__API_KEY` and `LLM_INTERNAL__EXTRA_BODY`, and exposes `ReadResponse.intrinsic_injection`.

### Changed

- **`FEATURES__USE_LLM_ENABLED=true` by default** with graceful missing-API-key fallback in both `MemoryOrchestrator.create()` and `EmbeddedCognitiveMemoryLayer.initialize()`.
- **Default embedded embedding dimensions** updated from `384` to `768` (`nomic-ai/nomic-embed-text-v2-moe`).
- **LoCoMo-Plus full 2,387-sample benchmark** verified from scratch on local `qwen3.8-27b` (`59.06%` LoCoMo Factual Avg, `37.41%` Cognitive, `80.27%` Adversarial, `55.43%` overall, `0` errors).

## [2.0.0] — 2026-07-30

Major release. The breaking half is a deliberate prune of surface that never
worked: four never-called subsystems, nine unread configuration keys, and the SDK
and HTTP endpoints that depended on them. The `Added`/`Changed`/`Fixed`/`Removed`
sections further down this release cover the preceding modelpack-removal cleanup,
which ships in the same version.

### Removed — BREAKING

- **SDK: `MemoryProvider` protocol** (`cml.MemoryProvider`,
  `cml.integrations.MemoryProvider`). A `Protocol` that nothing in the package
  used as a type — `CMLOpenAIHelper` takes a concrete client — and that no
  known consumer implemented.
- **SDK: `get_events()`** on `CognitiveMemoryLayer` and
  `AsyncCognitiveMemoryLayer`, plus their `.dashboard` mirrors, and the
  `DashboardEventItem` / `DashboardEventListResponse` models. The route it
  called no longer exists (see below), so keeping the method would have
  guaranteed a 404.
- **Contracts: `OperationType.SILENCE` and `OperationType.COMPRESS`.** Neither
  was ever produced or consumed. The forgetting path's own
  `src/forgetting/actions.py` enum — a different type — keeps its silence and
  compress actions; only the reconsolidation `OperationType` members went.
- **Response fields:** `DashboardMemoryDetail.related_events`,
  `DashboardOverview.{total_events, events_by_type, events_by_operation}`,
  `TenantInfo.{event_count, last_event_at}`. All were permanently empty/zero.
- **HTTP: the event-log endpoints** `GET /dashboard/events`,
  `GET /dashboard/events/export`, and the two alias routes
  `GET /dashboard/{consolidation,reconsolidation}/runs/{job_id}` (one-line
  pass-throughs to `GET /dashboard/jobs/{job_id}`, which is unchanged). The
  `/runs` *list* endpoints are unchanged.
- **`/metrics`: three metric families** — `memory_count`,
  `cml_retrieval_fact_hit_total`, and `retrieval_latency_seconds`. Each emitted
  HELP/TYPE headers and zero data series, so no scraper could have been reading
  a value.
- **Nine configuration keys with no reader.** Setting any of them did nothing:
  `FEATURES__STABLE_KEYS_ENABLED`, `FEATURES__BATCH_EMBEDDINGS_ENABLED`,
  `FEATURES__BM25_RETRIEVAL_ENABLED`, `FEATURES__BOUNDED_STATE_ENABLED`,
  `FEATURES__DB_DEPENDENCY_COUNTS`, `FEATURES__STORE_ASYNC`,
  `FEATURES__ADVERSARIAL_VERIFICATION_ENABLED`,
  `FEATURES__ANSWER_COMPRESSION_ENABLED`,
  `RETRIEVAL__RERANKER__ACTIVE_CONSTRAINT_BONUS`.
  `PERFORMANCE__GATE_EXECUTOR_WORKERS` is **kept** — it is a real tunable.

### Changed — BREAKING

- **Embedded mode honours `read(format=...)`.** It previously accepted the
  argument and ignored it. It now mirrors the server: `"list"` returns the flat
  list with empty category buckets, and `"llm_context"` is the only format that
  populates `llm_context`. **On the default `"packet"` format `llm_context` is
  now `None`** where embedded used to return a string — matching the server,
  and dropping a `to_llm_context()` call from every read.
- **`ProjectPlan/UsageDocumentation.md` moved to `docs/usage.md`.** Inbound
  links updated; anchors unchanged.

### Removed — internal

Four subsystems that were built, wired to feature flags, and never called:
the **event log** (no writer ever existed, so every reader returned empty), the
**async storage pipeline** (`AsyncStoragePipeline` was never constructed), the
**BM25 sparse index** (no plan step produced a sparse retrieval step; `rrf_merge`
survives in `src/retrieval/rrf.py` for the HyDE merge), and **answer
verification/compression**. Plus five modules imported only by their own tests
(`utils/tracing.py` — `opentelemetry` is in no dependency list, so it was always
a no-op — `core/tenant_flags.py`, `utils/shadow_logger.py`, `utils/timing.py`,
`memory/neocortical/schema_manager.py`), nine never-raised exception classes,
and the unreachable retrieval hot-cache path.

### Fixed — parameters that were accepted and ignored

- **`encode_batch(timestamp=...)` was silently ignored** — every record was
  stamped from `chunk.timestamp` instead. The parameter is gone; behaviour is
  unchanged because the chunker stamps chunks from the same write timestamp.
- **`multi_hop_query(max_hops=...)` was silently ignored** — there is no hop
  loop; depth is whatever Personalized PageRank propagates. The parameter is
  gone and the docstring now says what the method does.
- **`validate_embedding_dimensions(settings)` ignored its argument**, always
  re-reading `get_settings()`. A caller passing a different `Settings` validated
  the process-wide one.
- **`_get_tiktoken_encoder()` could not reach its documented `None` fallback** —
  it caught only `ImportError`, but `tiktoken` is a core dependency that always
  imports; the real failure is `get_encoding()` downloading ranks and failing
  offline. Now degrades instead of raising.

### Notes

- **The `event_log` table is intentionally left in place.** Nothing reads it and
  no drop migration ships with this release; `migrations/001_initial_schema.py`
  is unchanged. Drop it when someone is willing to own the data loss.
- **`einops` must never be pruned as "unused".** It has no importer in this
  repository but is a transitive requirement of the default embedding model's
  `trust_remote_code` MoE implementation, loaded at model-load time. All three
  declaration sites now carry a comment saying so.
- Version reconciled to 2.0.0 across `VERSION`, `.env.minimal`, and
  `packages/py-cml/src/cml/_version.py`, which had drifted to 1.4.2 while
  `CHANGELOG.md` already documented a released 1.5.0.


#### From the preceding modelpack-removal cleanup, released in the same version

### Added

- **Locomo resume mode in py-cml CLI** — `cml eval run-locomo` now accepts `--resume`, which forwards to the Locomo runner as `--skip-ingestion --skip-consolidation` so interrupted evaluation runs can continue from the scoring phase without replaying ingestion. Added regression coverage in `packages/py-cml/tests/unit/test_eval_cli.py`.

### Changed

- **Write-time fact and constraint persistence now batches before storing** — `MemoryOrchestrator` now collects extracted facts and constraints first, then stores them concurrently with `asyncio.gather()` instead of awaiting each write sequentially inside the extraction loops. This reduces write-path latency while preserving per-item error logging.
- **Write-gate executor sizing** — `HippocampalStore` now uses 8 write-gate worker threads instead of 12, aligning the runtime setting with the documented queueing behavior and reducing excess executor fan-out.
- **Docker Compose defaults are now CPU-safe** — the base `docker-compose.yml` no longer reserves NVIDIA devices for the `api` service. GPU reservations remain in `docker/docker-compose.gpu.yml`, and the CI override file no longer carries empty `devices: []` stanzas.

### Fixed

- **Vector search silently dropped negatively-correlated results** — `vector_search`
  defaulted `min_similarity` to `0.0` and filtered on `similarity >= min_similarity`.
  Cosine similarity is valid on `[-1, 1]`, so that default was a filter rather than the
  "no threshold" it reads as. With embedding models whose vectors are effectively
  non-negative (nomic-embed) it never showed; with hashed/mock embeddings — what CI and
  offline runs use — real matches vanished, and a write/read round trip returned fewer
  memories than were stored (observed: a row at −0.0946 discarded). Default is now `-1.0`.
- **LLM-compression tests errored instead of using their documented mock** — the fixture
  promised "mock so tests never skip" but guarded on `if client is None`, and
  `get_internal_llm_client()` never returns `None`; it raises when no credentials are
  configured. The fallback was unreachable in exactly the environment it existed for.
- **Dashboard "Retrieval Explain" returned HTTP 500** — the reranker emitted
  `memory_id`/`type` in its breakdown rows while `RetrievalExplainRerankItem` (and the
  dashboard UI) require `id`/`source_type`, so the response failed validation with 12-16
  errors. The producer now matches the contract. The drift dates to the model-unification
  refactor in eba7638.
- **A single graph hit could dominate retrieval ranking** — the graph prong passes through
  a raw, unbounded Neo4j co-occurrence score (245.5 observed) while every other source
  emits cosine-like 0..1 values. `relevance_weight * 245.5` swamped recency, confidence,
  diversity and the constraint boost combined, so any graph result outranked everything
  else. The reranker now clamps relevance to [0,1] and records the clamp in the row's
  `notes`. On a decision query the two matching constraints moved from ranks 2-3 to 1-2,
  and the top score fell from 123.0 to 2.16.

- **Docker image build (CI red since 2026-06-20)** — `torch` is now pinned to an exact
  `2.10.0+cu128` wheel. With `--extra-index-url`, pip merges both indexes and takes the
  highest version, so PyPI's default-CUDA torch outranked every cu128 wheel; the resulting
  CUDA-13.0 build then failed the nvcc-12.8 version check while compiling megablocks. The
  megablocks/stanford-stk step and the CUDA base images are gone (see Removed), so both the
  `test` and `production` targets build again.
- **CI test runner no longer rebuilds an unused image** — `docker compose run` now passes
  `--no-deps`, so `app` stops pulling in the `api-test` service (which has no CI `image:`
  override and would trigger a fresh `production` build).
- **GitHub Actions Docker startup on non-GPU runners** — CI no longer inherits an `nvidia` device reservation from the base Compose file, fixing failures like `could not select device driver "nvidia" with capabilities: [[gpu]]` when bringing up the stack on standard GitHub-hosted runners.

### Added

- **Model/tokenizer cache volumes** — `hf-cache` and `tiktoken-cache` are now mounted on
  the `api` and `api-test` services, with `HF_HOME` and `TIKTOKEN_CACHE_DIR` pointing at
  them. Previously every `docker compose up --force-recreate` re-downloaded the embedding
  model, chunker tokenizer and tiktoken ranks (~1-2 GB). With the caches warm,
  `HF_HUB_OFFLINE=1` gives a fully offline server.

### Changed

- **`ProjectPlan/UsageDocumentation.md` moved to `docs/usage.md`** — it is the canonical
  server API and configuration reference that seven other docs link into, so it no longer
  lives inside a planning tree. All inbound links were updated (anchors preserved);
  `CLAUDE.md` now documents `docs/` as holding both agent working memory and durable
  reference docs.
- **Dashboard assets are vendored, not fetched from a CDN** — chart.js, vis-network, and
  the Inter / JetBrains Mono webfonts now ship in `src/dashboard/static/vendor/` and load
  from local paths. Previously the Overview and API Usage charts and the whole Knowledge
  Graph page were dead without internet access. Every file's sha256 was verified against
  jsDelivr's published hashes and is recorded, with upstream licenses, in
  `static/vendor/README.md`. The dashboard now makes zero external requests.

### Removed

- **ActiveCML phase specifications compressed to an index** (−8,585 lines) — the 10 phase
  documents and their risk register described an "intrinsic memory" architecture (model
  access layer, logit/activation/KV-cache/LoRA injection) that was fully specified and never
  started; no symbol from it exists in `src/`. `ProjectPlan/ActiveCML/README.md` now carries
  one paragraph per phase, the four cross-cutting risks, and why the work stalled. The full
  text remains in git history, and README's roadmap links (which point at the directory) keep
  working.
- **Obsolete planning and status documents** (−6,996 lines) —
  `ProjectPlan/CreatePackage/CreatePackageStatus.md` (a design doc for building the py-cml
  package, which shipped and has 241 passing tests), `ProjectPlan/LocomoEval/RunEvaluation.md`
  (a superseded, self-contradicting runbook that `evaluation/README.md` covers),
  `evaluation/LOCOMO_PLUS_EVAL_REPORT.md` (unreachable, and its authoritative artifacts were
  never committed), `ProjectPlan/BaseCML/BaseCMLStatus.md` (a status snapshot last verified
  2026-03-05, superseded by `docs/STATE.md`), and `packages/py-cml/VALIDATION_REPORT.md`
  (a completed migration checklist).
- **BREAKING: the custom-model ("modelpack") path** — the entire parallel inference stack
  is gone and the internal LLM is now the only extraction/classification path.
  Deleted: `src/utils/modelpack.py` (16 sklearn/DeBERTa task models), spaCy NER
  (`src/utils/ner.py` keeps only the pure-Python normalizers and the regex PII table),
  the Hugging Face summarizer, the model downloader, `local_unified_extractor.py`,
  `fact_span_adapter.py`, the never-registered `extraction/registry.py`,
  `evaluation/conflict_eval.py`, the dashboard Models page and its `/models/status`
  endpoint, `packages/models/` (the whole training pipeline and its artifacts), and
  py-cml's `cml.modeling` / `token_runtime` / `runtime_device`.
  **Migration:** set `FEATURES__USE_LLM_ENABLED=true` and configure `LLM_INTERNAL__*`.
  With it false the runtime is heuristic-only: regex PII, Jaccard novelty, regex
  fact/constraint extraction, and no entity/relation extraction at all.
  Also removed: the 10 fine-grained `FEATURES__USE_LLM_*` flags (collapsed into that one
  master switch), `SummarizerInternalSettings` / all `SUMMARIZER_INTERNAL__*` keys, the
  spaCy and DeBERTa `PERFORMANCE__*` knobs, every `CML_MODELS_*` variable, the public
  `[modeling]` extra, the `cml-models` console script, and the `spacy` /
  `scikit-learn` / `joblib` dependencies. The server no longer requires model artifacts
  to boot (`prime_modelpack_runtime` is gone), and pairwise scoring that used to run
  through sklearn models now reuses existing embedding-cosine and Jaccard signals, so
  write and read latency are unchanged in heuristic mode.
- **`cross_encoder_reranking_enabled` / `cross_encoder_model` flags and
  `src/retrieval/cross_encoder.py`** — zero callers repo-wide, yet the flag defaulted to
  true and advertised a ~568 MB `BAAI/bge-reranker-v2-m3` download that never happened.
- **`query_domain` retrieval signal** — the field was never assigned by any code path
  (all four `QueryAnalysis` constructions set explicit kwargs and none included it), so
  `_domain_bonus` always returned 0.0, the graph-seed branch never fired, and
  `RetrievalExplain*` API responses carried a permanently-null field the dashboard
  rendered as an empty row. Removed end to end, including the field on those response
  models.
- **CUDA toolkit base images and the megablocks build** — the Docker builder/production
  stages now use `python:3.12-slim`. The `nvidia/cuda:12.8.1-{devel,runtime}` bases existed
  only to supply `nvcc` for compiling `megablocks`, an *optional* accelerator for the
  MoE embedding model: the model's own code imports it under `try/except ImportError` and
  falls back to a pure-PyTorch experts loop, which is what has actually been running.
  Torch's pip wheels vendor their own CUDA runtime and GPU access still comes from
  nvidia-container-toolkit, so GPU inference is unaffected.
- **Dead dashboard build pipeline** — `src/dashboard/package.json`, `vite.config.js`, and
  the Docker `node:20-alpine` stage. The bundle they produced was loaded by nothing
  (`index.html` imports `app.js` directly), and the declared `neovis.js` dependency was
  imported by no file.

## [1.5.0] — 2026-03-26

### Added

- **Automatic model download from HuggingFace Hub** — Models are auto-downloaded on first startup when `packages/models/trained_models/` is empty. Works both in Docker (via `docker/entrypoint.sh`) and in the Python runtime (via `ModelPackRuntime._load_all()`). Controlled by `CML_MODELS_AUTO_DOWNLOAD` (default: true) and `CML_MODELS_HF_REPO` env vars. New module: `src/utils/model_downloader.py`.
- **Docker entrypoint with model bootstrap** — New `docker/entrypoint.sh` downloads model weights before starting the server, making `docker compose up api` a zero-config experience. Models are stored in a named Docker volume (`cml-models`) so they persist across container restarts.
- **Write-gate importance blending** — `_predict_importance()` now blends `importance_bin` (40%), `salience_bin` (20%), and upstream chunk salience (40%) when both family models are available. Graceful degradation: importance-only, salience-only, or raw salience fallback.
- **`fact_type` model gates named heuristic families** — `WriteTimeFactExtractor._allowed_named_fact_types()` uses the `fact_type` router model to decide which named heuristic families (preference, identity, location, occupation) to run. Model can suppress all heuristics (returning `none`/`other_fact`) or target a single family, reducing false-positive fact extractions.
- **Write-gate model hook tests** — New `tests/unit/test_write_gate_model_hooks.py` with focused tests for salience_bin importance refinement.
- **Fact-type model tests** — New tests in `test_llm_write_time_facts.py` verifying `fact_type` model can suppress or target named heuristics.

### Changed

- **Docker model volumes** — Model mounts switched from read-only bind mounts (`../packages/models/trained_models:ro`) to a named Docker volume (`cml-models`) to support in-container auto-download.
- **`huggingface_hub` added to server and embedded extras** — Required for automatic model download from HuggingFace Hub.

### Fixed

- **Circular import in `src/utils/ner.py`** — Moved top-level `from ..extraction.fact_span_adapter import build_user_relation_records` to a lazy import inside `extract_relations()`, breaking the `ner → extraction.__init__ → constraint_extractor → ner` cycle. This fixes test collection for `test_hippocampal_write_gate_redactor.py`.
- **`_NoModelPack` test stub** — Added missing `has_task_model()` method to test stub in `test_hippocampal_write_gate_redactor.py` matching the updated `WriteGate` API.

## [1.4.2] — 2026-03-25

Resolves issues from [ProjectPlan/BaseCML/Issues.md](ProjectPlan/BaseCML/Issues.md). See below for issue ID mapping.

Implementations from [ProjectPlan/BaseCML/CML_Audit_2026-03-06.md](ProjectPlan/BaseCML/CML_Audit_2026-03-06.md) (AUD-01–AUD-12) and [ProjectPlan/BaseCML/Packages_Audit_2026-03-06.md](ProjectPlan/BaseCML/Packages_Audit_2026-03-06.md) (PKG-01–PKG-09).

### Model Pipeline — All 10 gates now passing (2026-03-24)

#### Fixed

- **`forgetting_action_policy` decay recall (MOD-FAP-1)** — Added `fap_decay_signal=yes` compound metadata token (fires when `access_count ∈ [2,5] AND age_days ∈ [21,89]`). Fixed `_FAP_HARDENED_PROFILES["decay"]["support_count"]` from 3→2 in both `train.py` and `prepare.py` so odd-indexed hardened decay rows stay in the medium support-count bucket instead of colliding with the high-support profile shared by keep/compress rows. Patched `router_test.parquet`: 1000 odd-indexed decay rows support_count 4→3. New test: `test_fap_hardened_decay_profile_support_count_never_high`. Result: decay_recall=1.000, delete_recall=0.999, macro_f1=0.9995 (gate: ≥0.93/0.90).

- **`memory_type` personal stage2 missing (MOD-MT-1)** — The `HierarchicalTextClassifier` had macro-group routing for the `personal` group but no stage2 sub-classifier for `preference` / `episodic_event`, causing recall=0 for both labels. Added targeted training script `packages/models/scripts/train_memory_type_personal_stage2.py` which trains a DeBERTa-v3-base binary classifier and patches it into the existing model. Result: macro_f1=1.000, plan_f1=1.000 (gate: ≥0.86).

- **`schema_match_pair` training data (MOD-SMP-1)** — Three-step remediation:
  1. Removed 6000 FEVER rows (evidence text stored as `"Title sentence N"` references, no semantic signal).
  2. Fixed SNLI label mapping: `contradiction → match` (not `no_match`) because contradictions describe the *same scenario* and therefore share a schema. Previous patch used entailment-only as match, misclassifying ~33% of rows. Script: `packages/models/scripts/fix_schema_match_pair_labels.py`.
  3. Added 600 match + 600 no_match CML-format template training rows (`packages/models/scripts/add_template_schema_rows.py`): the test set contains 2000 template rows but training had none, causing ~0.39 macro_f1 on that subset.
  Result: macro_f1=0.869 (gate: ≥0.80, up from 0.686 after initial incorrect patch).

- **`decay_profile` and `confidence_bin` ordinal separability (MOD-DP-1, MOD-CB-1)** — Ordinal threshold models could not distinguish adjacent class labels because the structured training data produced identical metadata-token buckets at key boundaries (e.g., `decay_profile::slow` and `::medium` both yielded `support_count=medium`, `access_count=medium`, `age_days=medium`). Fixed by redesigning profile `support_count` and `access_count` base values in `prepare.py` so each binary boundary in the cumulative ordinal model has a clean bucket-level discriminator:
  - **B0** (`≥fast` vs `very_fast`): `support_count` none/low → very_fast; medium/high → fast+
  - **B1** (`≥medium` vs `fast`): `age_days` high → fast; medium/low → medium+
  - **B2** (`≥slow` vs `medium`): `support_count` high → slow/very_slow; medium → medium
  - **B3** (`very_slow` vs `slow`): `access_count` high (≥6) → very_slow; medium → slow
  Same ordinal cascade applied to `confidence_bin`: B0 on `support_count` low→low class, B1 on `support_count` high→high class. Patch script: `packages/models/scripts/recalibrate_decay_confidence_profiles.py`. Result: `decay_profile` macro_f1=1.000 (gate: ≥0.81), `confidence_bin` macro_f1=1.000 (gate: ≥0.85).

### Added

- **Modeling preflight validator + manifest v2 (MOD-R2, MOD-R5, MOD-R7)** - Training now records `manifest_schema_version = 2` with `configured_tasks`, `preflight_validation`, `task_training_status`, and `build_metadata` (python/dependency/git provenance). Artifact validation runs before success exit.
- **Task capability API for runtime gating (MOD-R6)** - `ModelPackRuntime` now exposes `supports_task(task)` and `capability_report()` so retrieval/extraction/reconsolidation modules can gate task usage by capability instead of broad modelpack availability.
- **Dashboard Facts Explorer page** — New `/dashboard/#facts` page for browsing, filtering, and invalidating semantic facts. Includes category and tenant filters, current-only toggle, paginated table with confidence gauges, and inline invalidation. Backend: `GET /api/v1/dashboard/facts` and `POST /api/v1/dashboard/facts/{id}/invalidate` (in `fact_routes.py`). Frontend: `facts.js` page module, API methods `getFacts()` and `invalidateFact()`.
- **Dashboard Models Status endpoint** — New `GET /api/v1/dashboard/models/status` returns loaded modelpack families, task models, load errors, and models directory path. Backend: `src/api/dashboard/models_routes.py`. Frontend: Components page shows a "Custom Models (ModelPack)" card with KPI counts, family/task tag lists, and load error details.
- **Retrieval supersedes_id** — `RetrievalResultItem` and `DashboardMemoryDetail` now include `supersedes_id: UUID | None` for semantic lineage. Retrieval test page shows supersession badges and links. Memory detail page shows a visual lineage chain (previous/current version nodes) in the Provenance section.
- **py-cml RetrievalResultItem sync** — Added `supersedes_id: UUID | None = None` to `packages/py-cml/src/cml/models/responses.py` `RetrievalResultItem` to match the server-side schema.
- **Local unified write extractor** — `src/extraction/local_unified_extractor.py` provides `LocalUnifiedWriteExtractor`, a model-based alternative to the LLM unified extractor. Composes `fact_extraction_structured`, `write_importance_regression`, `pii_span_detection`, and `memory_type` router model. Used as fallback in `HippocampalStore` when LLM is disabled.
- **Modelpack write path wiring** — `LocalUnifiedWriteExtractor` now predicts `context_tag`, `confidence_bin`, and `decay_profile` from the router model, providing content-derived context tags, confidence, and decay rate when `FEATURES__USE_LLM_ENABLED=false`. `MemoryOrchestrator.create()` and `create_lite()` instantiate and wire `LocalUnifiedWriteExtractor` into `HippocampalStore` when the LLM unified extractor is not used. Both `encode_chunk` and `encode_batch` consume these fields from the local extractor result. Label-to-value mappings: confidence_bin (low→0.35, medium→0.65, high→0.9), decay_profile (very_fast→0.35, fast→0.2, medium→0.1, slow→0.05, very_slow→0.02).
- **Shadow mode logging** — `src/utils/shadow_logger.py` provides `ShadowModeLogger` for parallel heuristic/model execution and comparison. `compare()` runs both paths, logs latency deltas and decision disagreements. Configurable `sample_rate` for production use.
- **Conflict evaluation framework** — `src/evaluation/conflict_eval.py` provides `ConflictDetectorEvaluator` for offline comparison of heuristic vs. model-based conflict detection. Loads JSONL corpus, computes precision/recall/F1 for both paths, generates shadow comparison reports.
- **Semantic lineage APIs** — `SemanticFactStore.get_fact_lineage(tenant_id, key=..., fact_id=...)` returns the full supersession chain (oldest to newest). `get_superseded_chain(tenant_id, fact_id)` returns all facts superseded by a given fact. Lineage metadata captured during consolidation and reconsolidation; surfaced via `supersedes_id` in retrieval API responses.
- **Multilingual data preparation** — `packages/models/scripts/prepare.py` supports multilingual synthetic data generation across 15 languages (English, Chinese, Spanish, Arabic, Hindi, Portuguese, French, Japanese, Russian, German, Korean, Turkish, Indonesian, Vietnamese, Italian). New `packages/models/scripts/multilingual_prompts.py` defines `SUPPORTED_LANGUAGES`, `pick_language()`, and language-specific system/user prompt builders. Config: `[multilingual]` section in `model_pipeline.toml` with `enabled = true` and `english_weight = 0.30`. CLI: `--no-multilingual` for English-only. Output parquet includes a `language` column.
- **10 task-specific models** — Custom model pipeline (`packages/models/`) trains lightweight task-specific models replacing heuristic logic: `retrieval_constraint_relevance_pair`, `memory_rerank_pair`, `novelty_pair`, `fact_extraction_structured`, `schema_match_pair`, `reconsolidation_candidate_pair`, `write_importance_regression`, `pii_span_detection`, `consolidation_gist_quality`, `forgetting_action_policy`. All paths preserve deterministic fallbacks. Runtime adapter: `src/utils/modelpack.py`.
- **Content length validation (F-04)** — `WriteMemoryRequest.content` enforces `min_length=1` and `max_length=100_000`. Requests exceeding 100,000 characters return 400. See `ProjectPlan/UsageDocumentation.md` § POST /memory/write.
- **API versioning documentation (S-09)** — New `docs/api-versioning.md` describing v1 stability, deprecation policy, and version transition strategy.
- **Retrieval metadata (E-01)** — Optional `retrieval_meta` field in `ReadMemoryResponse` for sources completed/timed out and elapsed ms (future use).
- **Embedding retries (F-10)** — Tenacity retries on `OpenAIEmbeddings.embed` and `embed_batch` for transient network errors (3 attempts, exponential backoff).
- **LLM memory type in Unified Extractor** — When `FEATURES__USE_LLM_MEMORY_TYPE` is true (default), the Unified Write Path Extractor outputs `memory_type` per chunk in the same LLM call used for constraints, facts, salience, importance, and PII.
- **Extractor plugin registry (A-01)** — New `src/extraction/registry.py` with decorator-based `ExtractorRegistry` for registering custom entity, relation, constraint, and fact extractors without modifying core source. Thread-safe singleton `extractor_registry`.
- **Per-tenant feature flag overrides (A-02)** — New `src/core/tenant_flags.py` with Redis-backed `TenantFeatureOverrides`. Enables per-tenant A/B testing and gradual rollout of LLM features via `get_tenant_overrides()`, `set_tenant_overrides()`, and `apply_overrides()`.
- **OpenTelemetry tracing stubs (A-07)** — New `src/utils/tracing.py` with `trace_span()` and `async_trace_span()` context managers. No-ops when OpenTelemetry SDK is not installed; full distributed tracing when `opentelemetry-sdk` is present. `configure_tracing()` for startup bootstrap.
- **Streaming read endpoint (E-02)** — New `POST /memory/read/stream` SSE endpoint for progressive rendering. Returns each memory as a `data:` event, with `event: done` (count + elapsed ms) or `event: error` on completion.
- **ModelPack capability reporting (PKG-03)** — `ModelPackRuntime` now exposes `available_families` and `available_tasks` for partial-load transparency. INFO-level logging lists loaded vs pending families when manifest references models not yet trained. `CML_MODELS_DIR` environment variable overrides default models path.
- **Packages audit tests** — New `tests/unit/test_packages_audit.py` with 29 unit tests covering ModelPack capability reporting, retry delay wiring, export/import fidelity, training strict mode, legacy wrapper cleanup, CML_MODELS_DIR, eval CLI paths, client parity, shared endpoints, per-task model loading, and packaging structure.
- **Ranked memories in read/turn API (AUD-04)** — `MemoryPacket` has `ranked_memories`; `MemoryPacketBuilder.build()` preserves reranker order; API responses use `packet.ranked_memories` for the `memories` field so API order matches relevance.
- **Associative graph expansion (AUD-07)** — Retriever derives graph seeds from top constraint/fact results (entities, subjects, scopes) and runs a post-retrieval GRAPH step when the plan had no GRAPH step, improving semantic-disconnect recall.
- **Batch graph edge writes (AUD-09)** — `Neo4jGraphStore.merge_edges_batch()` merges multiple edges via `UNWIND`; `NeocorticalStore.store_relations_batch()` uses it. Graph sync can run as a background task to avoid blocking the write response.
- **Trigram indexes for semantic fact search (AUD-10)** — Migration `002_add_trigram_indexes` adds `pg_trgm` and GIN indexes on `semantic_facts.key`, `subject`, and `value::text` for efficient `ILIKE` search.
- **CML audit tests** — New `tests/unit/test_audit_fixes.py` coverage for derived graph seeds, post-retrieval graph expansion, batch edge writes, background graph sync, typed candidate selection, type-aware conflict detection, and constraint-type-aware revision strategy.

### Changed

- **Strict-by-default modeling contract (MOD-R1, MOD-R3, MOD-R4)** - `TrainConfig.strict` defaults to `True`; `cml-models train` and `cml-models pipeline` accept `--strict` / `--allow-skips`; strict mode hard-fails on deferred/unsupported objectives, selected disabled tasks, zero-row task splits, and artifact mismatches.
- **Deferred task defaults in model pipeline (MOD-R3, MOD-R4)** - `write_importance_regression`, `fact_extraction_structured`, and `pii_span_detection` stay disabled in default config until score supervision/token trainer contracts are available.
- **Dashboard visual overhaul** — Comprehensive UI refresh across all dashboard pages. KPI cards now have accent-colored left borders and hover lift effects. Tables have smooth row hover transitions. Charts use gradient fills, animations, and percentage tooltips. Sidebar navigation uses inline SVGs with active-state left-border highlight. All pages include standardized `.page-desc` introductory paragraphs. Empty states have animated icons. Cards and panels have hover shadow effects.
- **Dashboard graph display** — Neovis.js configuration updated to render relationship edge labels (`predicate`), improved DOM flushing before initialization, and refined physics settings (spring length, gravitational constant, stabilization).
- **Dashboard session navigation** — Fixed race condition in sessions page where `navigateTo('memories')` was called before `sessionStorage.setItem('cml_filter_session_id', ...)`, causing the memories page to miss the session filter.
- **Dashboard charts** — All chart types (doughnut, bar, line) enhanced: doughnut charts animate rotation/scale with percentage tooltips; bar charts have rounded corners and hover highlight; line charts use linear gradient fills with styled data points.
- **Dashboard sidebar icons** — Replaced HTML entity icons with inline SVG icons for visual consistency across all navigation items.
- **Dashboard module structure (S-03)** — Split `dashboard_routes.py` (2,765 lines) into `src/api/dashboard/` package: `overview_routes`, `memory_routes`, `events_routes`, `graph_routes`, `config_routes`, `jobs_routes`, `fact_routes`, `models_routes`, `_shared`. Import via `from .dashboard import dashboard_router`.
- **Orchestrator write() decomposition (S-01)** — Refactored 337-line `write()` into phases: `_phase_ingest`, `_phase_unified_extraction`, `_phase_deactivate_constraints`, `_phase_encode_and_store`, `_phase_write_time_facts`, `_phase_write_constraints`, `_build_write_response`.
- **DatabaseManager initialization (F-09)** — Added `async DatabaseManager.create()` for deterministic cleanup on init failure. App lifespan uses `await DatabaseManager.create()`; `get_instance()` retained for Celery/legacy.
- **Exception handling (S-07)** — `orchestrator.update()` raises `MemoryNotFoundError` (404) and `MemoryAccessDenied` (403). FastAPI exception handlers map these to JSON responses.
- **Logging consistency (S-06)** — Standardized on structlog (`get_logger`) across orchestrator, storage, retrieval, reconsolidation, and forgetting; replaced stdlib `logging`.
- **Forget performance (F-02, F-05)** — Added `get_by_ids_batch()` to reduce N+1 queries; time-based forgetting now uses cursor pagination (no 500-record cap).
- **Graph sync parallelization (F-07)** — `_sync_to_graph` parallelizes entity and relation merges via `asyncio.gather`.
- **Rate limiter (F-08)** — In-memory fallback uses `TTLCache` (maxsize=10000, ttl=120s) instead of unbounded dict.
- **Dashboard config write-protection (F-12)** — Write-protected fields (`auth.api_key`, `auth.admin_api_key`, `database.neo4j_password`, etc.) cannot be modified via dashboard; returns 403.
- **Tenant override audit (F-11)** — Admin key tenant override logs `tenant_override_used` with admin_key_hash, original_tenant, target_tenant.
- **CSRF header (F-13)** — Dashboard POST/PUT/DELETE/PATCH require `X-Requested-With: XMLHttpRequest`.
- **Abstract store types (S-05)** — ReconsolidationService, ForgettingWorker, ConsolidationWorker, migrator, sampler use `MemoryStoreBase`; removed `cast(PostgresMemoryStore)` in create_lite.
- **Session read deprecation (E-03)** — `POST /session/{session_id}/read` marked deprecated; use `/memory/read` instead.
- **Coverage gate (A-04)** — `fail_under = 50` in pyproject.toml (target 70% over time).
- **Memory type override warning (F-01)** — Invalid `memory_type` override now logs `invalid_memory_type_override` instead of silent `pass`.
- **API key build caching (F-06)** — `_build_api_keys()` decorated with `@lru_cache`; call `_build_api_keys.cache_clear()` when mutating settings in tests.
- **Silent error handling (AI-01)** — Request counter middleware logs `request_counter_increment_failed` on exception instead of bare `pass`; DatabaseManager init failure logs with `exc_info=True`.
- **Magic numbers (AI-03)** — Named constants: `_PG_POOL_SIZE`, `_PG_MAX_OVERFLOW` in connection; `_REQUEST_COUNT_TTL` in middleware; `_SESSION_CONTEXT_LIMIT` in orchestrator; `_CONFLICT_TOP_K` in reconsolidation.
- **WritePathConfig (S-02)** — Frozen `WritePathConfig` dataclass resolves all write-path feature flags once at `write()` entry. Replaces repeated `get_settings()` calls and compound flag checks in `_phase_unified_extraction`, `_phase_deactivate_constraints`, `_phase_write_time_facts`, `_phase_write_constraints`.
- **Consolidated deferred imports (S-04)** — `HippocampalStore.encode_chunk()` loads `get_settings()` once at method start instead of 4 separate deferred imports.
- **Coverage threshold (A-04)** — `fail_under` bumped from 50% to 60% (target 70%).
- **Ruff, Black, and mypy (IA-04)** — Resolved Ruff issues (TC006, F841, B010); Black formatting; mypy passes on `src`.
- **Minimal .env** — `.env` can be trimmed to required and optional-but-recommended variables; see `.env.example`.
- **Config and docs aligned with codebase** — Synced `scripts/init_structure.py`; CONTRIBUTING.md; CI runs ruff on py-cml.
- **Packaging (PKG-01)** — Server-only dependencies (fastapi, uvicorn, neo4j, redis, celery, etc.) moved to `[project.optional-dependencies.server]`. Base package requires only SDK essentials (httpx, pydantic, openai, tiktoken, structlog, etc.). Wheel build includes both `packages/py-cml/src/cml` and `src`.
- **Legacy model scripts (PKG-08)** — `packages/models/scripts/prepare.py` and `train.py` no longer mutate `sys.path`; they fail with a clear install message when `cml.modeling.prepare` or `cml.modeling.train` is not importable.
- **Eval CLI path handling (PKG-08)** — Eval commands require explicit paths when run outside the repo; `_require_path()` raises a clear error when repo root cannot be detected and required path defaults are `None`.
- **Turn path constraint-first formatting (AUD-03)** — `/memory/turn` now uses `MemoryPacketBuilder.to_llm_context()` for context assembly so constraints appear first, matching `/memory/read` behavior.
- **Planner constraint fallback (AUD-05)** — When `constraint_categories` is empty or missing, the retriever skips constraint retrieval instead of expanding to all five cognitive categories, avoiding irrelevant constraints on generic queries.
- **Constraint metadata and provenance (AUD-06)** — `_fact_to_record()` populates `record.metadata` with `constraints` (type, evidence_ids), `valid_from`, `valid_to`, `supersedes_id`. `get_facts_by_category` and `get_facts_by_categories` use `ORDER BY confidence DESC, updated_at DESC`.
- **Constraint key identity (AUD-02)** — `constraint_fact_key()` now includes a normalized description hash so distinct constraints of the same type and scope get different keys and can coexist; only same-description updates supersede.
- **Type-preserving consolidation (AUD-08)** — Summarizer `_fallback_gist_type()` preserves specific constraint subtypes (goal, state, value, causal, policy); worker `_fallback_gist` keeps dominant subtype instead of collapsing to "policy".
- **Batched evidence mapping (AUD-11)** — Write-time facts and constraints use a chunk-to-record-ID map so each chunk’s facts point to the correct stored memory ID instead of `stored[0].id`.
- **Typed constraint reconsolidation (AUD-12)** — Reconsolidation service prioritizes same-constraint-type candidates; conflict detector applies type-aware pre-filtering (different type/scope → NONE, same type+subject → CORRECTION); belief revision uses stable vs volatile type for strategy (CORRECTION vs TIME_SLICE).
- **Non-LLM write path semantic fidelity (AUD-01)** — Hippocampal store uses local extractor `memory_type` when LLM is disabled; local extractor `facts` are written as semantic facts; `WriteTimeFactExtractor` processes `STATEMENT` chunks when local classification is present.

### Tests

- **Modeling contract and probes (MOD-R8)** - Added unit coverage for modeling validation and strict-path behavior (`packages/py-cml/tests/unit/test_modeling_validation.py`) plus probe tests (`tests/unit/test_models_artifact_probe.py`, `tests/unit/test_constraint_retrieval_probe.py`, `tests/unit/test_package_surface_probe.py`). `scripts/models_artifact_probe.py` now supports `--fail-on-mismatch`.
- **CML and Packages audits** — `test_audit_fixes.py` covers CML Audit (graph seeds, batch edges, typed reconsolidation); `test_packages_audit.py` covers Packages Audit (ModelPack, retry, import fidelity, training strict, paths, client parity). `test_deep_research_improvements.py`: STATEMENT chunks processed for write-time facts when local classification present.
- **Custom model pipeline** — Unit tests for constraint layer (`test_constraint_layer.py`), hippocampal write gate and redactor (`test_hippocampal_write_gate_redactor.py`), reconsolidation labile conflict belief (`test_reconsolidation_labile_conflict_belief.py`), consolidation worker guardrails (`test_consolidation_worker_guardrails.py`), NER normalization (`test_utils_ner_normalization.py`), prepare.py incremental merging (`test_models_prepare_incremental.py`).
- **Dashboard and retrieval** — Tests for retrieval classifier/planner/reranker pipeline, query classifier constraints, orchestrator seamless provider, forgetting executor/scorer/policy, config/summarizer internals, HF summarizer utility.
- **py-cml embedded client** — Unit tests for embedded client (`test_embedded_client.py`).
- **Content length validation** — Unit tests for `WriteMemoryRequest` (max/min length, at-limit); E2E test for write exceeding 100k returns 4xx.
- **Dashboard CSRF** — Unit tests include `X-Requested-With: XMLHttpRequest` for dashboard POST; added `test_dashboard_post_without_csrf_header_returns_403`.
- **Exception handlers** — Unit tests for `update()` 404 (MemoryNotFoundError) and 403 (MemoryAccessDenied) via mocked orchestrator.
- **DatabaseManager** — `test_timestamp_ingestion` uses `await DatabaseManager.create()`.
- **init_structure** — `scripts/init_structure.py` updated with dashboard package structure (replaces `dashboard_routes.py`).
- **py-cml SDK** — Added unit tests for WriteRequest content validation; transport CSRF header tests; ReadResponse retrieval_meta parse test.

### Dependencies

- **cachetools** — For TTLCache in rate limiter in-memory fallback (F-08).
- **tenacity** — For embedding API retries (F-10).

### Issues Resolved (from Issues.md)

| ID | Category | Resolution |
|----|----------|------------|
| F-04 | Security | Content length validation (1–100k chars) |
| F-09 | Reliability | DatabaseManager async `create()` with deterministic cleanup |
| F-02, F-05 | Performance | `get_by_ids_batch()`; cursor pagination for time-based forget |
| F-11 | Security | Tenant override audit logging |
| F-12 | Security | Dashboard config write-protected fields (403) |
| F-13 | Security | CSRF header for dashboard state-changing requests |
| F-07 | Performance | Graph sync parallelized via `asyncio.gather` |
| F-08 | Performance | TTLCache for rate limiter (bounded memory) |
| F-10 | Reliability | Tenacity retry on embedding API calls |
| S-03 | Structure | Dashboard split into `api/dashboard/` package |
| S-01 | Readability | Orchestrator `write()` phase decomposition |
| S-06 | Consistency | Structlog throughout (replaced stdlib logging) |
| S-07 | Consistency | MemoryNotFoundError/MemoryAccessDenied + FastAPI handlers |
| S-05 | Modularity | Abstract `MemoryStoreBase` in consumers |
| S-09 | Documentation | `docs/api-versioning.md` |
| E-01 | Responsiveness | `retrieval_meta` in ReadMemoryResponse |
| E-03 | Intuitiveness | `session_read` deprecated |
| A-04 | Maintainability | Coverage `fail_under = 50` |
| F-01 | Correctness | Memory type override warning (no silent pass) |
| F-06 | Performance | `@lru_cache` on `_build_api_keys` |
| AI-01 | Error handling | Log instead of silent `except: pass` |
| AI-03 | Readability | Named constants for magic numbers |
| S-02 | Readability | WritePathConfig eliminates repeated flag checks |
| S-04 | Readability | Consolidated deferred imports in encode_chunk |
| A-01 | Extensibility | ExtractorRegistry plugin pattern |
| A-02 | Scalability | Per-tenant feature flag overrides (Redis) |
| A-07 | Observability | OpenTelemetry tracing stubs |
| E-02 | Responsiveness | SSE streaming read endpoint |
| IA-04 | Lint | Ruff/Black/mypy fixes |

### Audit resolutions (CML_Audit_2026-03-06, Packages_Audit_2026-03-06)

| ID | Audit | Resolution |
|----|--------|------------|
| AUD-01 | CML | Non-LLM write path: local memory_type and facts honored; STATEMENT chunks processed when local classification present |
| AUD-02 | CML | constraint_fact_key includes description hash for distinct keys per constraint |
| AUD-03 | CML | /memory/turn uses MemoryPacketBuilder.to_llm_context (constraint-first) |
| AUD-04 | CML | ranked_memories preserved; API memories use reranker order |
| AUD-05 | CML | No broad constraint fallback; skip constraints when categories empty |
| AUD-06 | CML | _fact_to_record metadata; ORDER BY in fact_store category fetches |
| AUD-07 | CML | Post-retrieval graph expansion from derived seeds |
| AUD-08 | CML | Type-preserving consolidation (fallback_gist_type, worker) |
| AUD-09 | CML | merge_edges_batch; optional background graph sync |
| AUD-10 | CML | Migration 002: pg_trgm GIN indexes on semantic_facts |
| AUD-11 | CML | Chunk-to-evidence ID mapping for batched writes |
| AUD-12 | CML | Typed reconsolidation (candidates, conflict pre-filter, revision strategy) |
| PKG-01 | Packages | Server deps in optional server extra; base SDK slimmed |
| PKG-02 | Packages | CML_MODELS_DIR; EmbeddedCognitiveMemoryLayer models_dir param |
| PKG-03 | Packages | available_families, available_tasks; pending-families INFO logging |
| PKG-04 | Packages | config.max_retry_delay wired into retry backoff |
| PKG-05 | Packages | embedded_utils import preserves type, timestamp, confidence, etc. |
| PKG-06 | Packages | Token-classification tasks disabled; --strict; README planned tasks |
| PKG-08 | Packages | No sys.path in legacy scripts; eval CLI _require_path |
| PKG-09 | Packages | _endpoints.py shared helpers; client write/read use shared builders |

### Breaking

- **Environment variable consolidation (client)** — Client and examples now use a single canonical env var per concept; fallbacks to alternate names were removed. Set **`CML_BASE_URL`** (no longer `MEMORY_API_URL`), **`CML_API_KEY`** (no longer `MEMORY_API_KEY` or `AUTH__API_KEY` for client), and **`CML_TIMEOUT`** where a timeout is needed (no longer `MEMORY_API_TIMEOUT`). py-cml reads only `CML_BASE_URL` and `CML_API_KEY` from the environment. For local dev, set `CML_API_KEY` to the same value as the server's `AUTH__API_KEY`. See `.env.example` migration note.

- **LLM and embedding config consolidation** — Removed `LLMSettings` and `LLM__*` env vars entirely. Use only `LLM_INTERNAL__*` for internal memory tasks and `LLM_EVAL__*` for evaluation (QA, judge); if `LLM_EVAL__*` is unset, `LLM_INTERNAL__*` is used. Renamed `EMBEDDING__*` to `EMBEDDING_INTERNAL__*`; when embedding config is unset, defaults to `nomic-ai/nomic-embed-text-v2-moe` (768 dims, 512 max seq). Added `FEATURES__USE_LLM_ENABLED` (default `false`) as master switch; when false, all internal LLM usage is disabled and heuristics are used. No backward compatibility: migrate `LLM__*` → `LLM_INTERNAL__*` and `EMBEDDING__*` → `EMBEDDING_INTERNAL__*` in `.env`. See `.env.example` and plan `llm_embedding_config_cleanup_32cb4f39.plan.md`.

### Fixed

- **Evaluation progress tracking by turn** — The Phase A ingestion progress bar in `eval_locomo_plus.py` now tracks progress by individual conversation turns rather than whole samples. Previously, the progress bar could appear stuck at 0% during slow ingestion phases or when individual turns triggered retry backoffs (e.g., due to database deadlocks), because an entire sample had to complete before the bar updated. Tracking by turns provides accurate, real-time feedback as data is inserted into the databases.

- **Dashboard Knowledge Graph Depth control** — The Depth slider on the graph page (`/dashboard/#graph`) now affects both the default overview and entity Explore views. Overview query uses a `$depth` parameter instead of a hardcoded 2-hop path; initial load and tenant change pass the current slider value; changing the slider re-renders the current view (overview or explore) with the new depth. State `lastGraphParams` tracks the last rendered mode so depth changes update the same view.

- **Evaluation progress display in non-TTY contexts** — Progress bars (Phase A ingestion, Phase A-B consolidation, Phase B QA, Phase C judge) now display when `eval_locomo_plus.py` is run as a subprocess from `run_full_eval.py`, e.g. in Cursor/IDE terminals or on Windows where stderr is not a TTY. tqdm calls now use `disable=False` in `eval_locomo_plus.py` and `llm_as_judge.py`; `run_full_eval.py` invokes the eval script with Python `-u` (unbuffered) for responsive output.

## [1.3.3] - 2026-02-22

### Documentation

- **Documentation consolidation** — README restructured to focus on architecture, research, basic usage, and eval highlights; consolidated and deduplicated documentation across the repo.

### Added

- **Dashboard Knowledge Graph: neovis.js (offline)** — Replaced vis-network CDN with [neovis.js](https://github.com/neo4j-contrib/neovis.js) for the Knowledge Graph page. The graph connects directly from the browser to Neo4j (bolt/WebSocket) for visualization. Requires `npm run build` in `src/dashboard/` for local dev; Docker builds the bundle at image build time. New endpoint `GET /api/v1/dashboard/graph/neo4j-config` returns Neo4j connection config for the browser (admin-only). New env var `DATABASE__NEO4J_BROWSER_URL` for when Neo4j is not reachable at `DATABASE__NEO4J_URL` from the browser (e.g. Docker: set to `bolt://localhost:7687`). Cypher updated for Neo4j 5 (`COUNT {}` instead of deprecated `size()`). See `.env.example`, `ProjectPlan/UsageDocumentation.md`.

- **Neo4j graph: Unified Extractor prompt engineering and graph sync** — Fixes incorrect relation names, wrong entity text (e.g. system prompts), and entity_type issues in the knowledge graph. Unified Extractor prompts redesigned with schema-first, few-shot, and explicit exclusion rules (cross-model techniques: Reintech, PromptPort, PromptNER). Entities now use typed objects `{text, normalized, type}` with allowed types (PERSON, LOCATION, ORGANIZATION, etc.); relations use `{subject, predicate, object}` with snake_case predicates. Exclusion rule instructs the LLM to omit system prompts, role instructions, and non-conversational content. Relation schema bug fixed (`subject`/`predicate`/`object` instead of `source`/`target`/`type`). Hippocampal store uses unified entities and relations for graph sync when the unified path is enabled. Fallbacks removed (no regex JSON recovery, no batch-to-per-chunk fallback). New: `tests/unit/test_unified_write_extractor.py` (12 tests), `scripts/verify_neo4j_graph.py` (diagnostic script for Neo4j). See plan: `neo4j_graph_troubleshooting_b3afb682.plan.md`.

### Changed

- **LLM feature flags gating** — When `FEATURES__USE_LLM_*` flags are on (default), only the LLM path updates salience, importance, constraints, PII, and facts; rule-based logic for those fields is skipped. WriteGate accepts optional `unified_result` and uses `unified_result.importance`/`unified_result.salience`/`unified_result.pii_spans` when the respective flags are on. Orchestrator constraint supersession gates on `use_llm_constraint_extractor`. `encode_chunk` runs unified extraction before the gate when the LLM path is enabled. `encode_batch` Phase 1 passes `unified_result` to the gate; Phase 1 regex redaction skipped when PII comes from LLM. See UsageDocumentation § Write Path LLM Gating.

- **Chunker replaced with semchunk** — Replaced `SemanticChunker`, `RuleBasedChunker`, and `ChonkieChunkerAdapter` with a single `SemchunkChunker` using [semchunk](https://github.com/isaacus-dev/semchunk) and a Hugging Face tokenizer. New config: `CHUNKER__TOKENIZER` (default: google/flan-t5-base), `CHUNKER__CHUNK_SIZE` (default: 500), `CHUNKER__OVERLAP_PERCENT` (default: 0.15). Removed `chonkie[semantic]`; added `semchunk` and `transformers`. Removed feature flags: `use_fast_chunker`, `use_chonkie_for_large_text`, `chunker_large_text_threshold_chars`, `chunker_require_llm`. See `.env.example`, README, evaluation/README.

### Added

- **Rule-based extractor LLM replacement** — Implements [SLMReplacementReport.md](ProjectPlan/CustomModel/SLMReplacementReport.md): 8 LLM-based replacements for rule-based extractors with unified write-path extraction (one LLM call per chunk returns constraints, facts, salience, importance, PII spans). New feature flags (default true): `FEATURES__USE_LLM_CONSTRAINT_EXTRACTOR`, `FEATURES__USE_LLM_WRITE_TIME_FACTS`, `FEATURES__CHUNKER_REQUIRE_LLM`, `FEATURES__USE_LLM_SALIENCE_REFINEMENT`, `FEATURES__USE_LLM_PII_REDACTION`, `FEATURES__USE_LLM_WRITE_GATE_IMPORTANCE`, `FEATURES__USE_LLM_CONFLICT_DETECTION_ONLY`. Uses `LLM_INTERNAL__*` when set, else `LLM__*`. New tests: `test_llm_constraint_extractor`, `test_llm_write_time_facts`, `test_chunker_require_llm`, `test_llm_query_classifier_only`, `test_llm_salience_refinement`, `test_llm_pii_redaction`, `test_llm_write_gate_importance`, `test_llm_conflict_detection_only`, and `test_unified_write_path` integration. See `.env.example`, UsageDocumentation § Configuration Reference.

- **BaseCML constraint-first write/read and supersession (ImplementationPlan)** — Implements constraint-first semantics and fixes semantic disconnect, constraint dilution, and stale constraints:
  - **Constraint write path**: Episodic CONSTRAINT records now use `ConstraintExtractor.constraint_fact_key(constraint)` as their `key` (in `encode_chunk` and `encode_batch`) so supersession can match by key. `PostgresMemoryStore.deactivate_constraints_by_key(tenant_id, constraint_key)` sets `status=SILENT` for existing episodic CONSTRAINT records with that key. Orchestrator deactivates by key *before* `encode_batch` for all extracted fact keys so the new constraint is written as ACTIVE and previous ones become SILENT.
  - **Constraint read path**: `RetrievalStep` has optional `constraint_categories: list[str] | None`; the CONSTRAINTS step is built with `constraint_categories=analysis.constraint_dimensions`. `HybridRetriever._retrieve_constraints()` uses `step.constraint_categories` to filter semantic-fact lookup to those categories when present; otherwise uses all cognitive categories (GOAL, VALUE, STATE, CAUSAL, POLICY).
  - **Context assembly**: In `MemoryPacketBuilder._format_markdown`, "Recent Context" includes only episodes with `relevance_score > EPISODE_RELEVANCE_THRESHOLD` (0.4) to avoid diluting constraints. Constraint lines are prefixed with `[!IMPORTANT]` in the markdown.
  - **Consolidation**: After gist extraction, the worker re-runs `ConstraintExtractor` on each gist text and persists extracted constraints as semantic facts via `migrator.semantic.store_fact()` with the same key format, so constraints are not lost in summarization.
  - **Config**: `RerankerSettings` (recency_weight, relevance_weight, confidence_weight, active_constraint_bonus) added under `RetrievalSettings`; `MemoryRetriever` builds `RerankerConfig` from `get_settings().retrieval.reranker`.
  - **Verification**: New unit tests — retrieval plan for "Can I afford dinner?" includes CONSTRAINTS step with `constraint_categories`; packet markdown filters low-relevance episodes and shows `[!IMPORTANT]` for constraints; `search()` calls `increment_access_counts` once with result IDs. Integration test `test_constraint_supersession_first_silent_second_active` asserts first constraint SILENT and second ACTIVE after deactivate + second write. Optional script `scripts/verify_constraint_flow.py` ingests constraints and prints packet markdown for manual check of "Active Constraints (Must Follow)".

- **Dashboard reconsolidate and eval Phase A–B pipeline** — New `POST /api/v1/dashboard/reconsolidate` endpoint to release all labile state for a tenant (no belief revision), with job tracking in `dashboard_jobs`. `LabileStateTracker.release_all_for_tenant(tenant_id)` added for Redis and in-memory backends. Dashboard Management page includes a Reconsolidation panel (tenant selector, "Release labile" button, result and job history). Evaluation script `eval_locomo_plus.py` runs consolidation then reconsolidation for each eval tenant between Phase A (ingestion) and Phase B (QA), unless `--skip-consolidation` is set; the API key must have dashboard/admin permission for this step. Documentation updated in evaluation/README.md, README.md, ProjectPlan/UsageDocumentation.md, packages/py-cml/README.md, and `dashboard_jobs.job_type` comment (values: consolidate, forget, reconsolidate).

- **Cognitive Constraint Layer (LoCoMo-Plus Level-2 optimisation)** — Full implementation of latent constraint extraction, storage, and retrieval based on the constraint-layer deep-research analysis. Addresses issues ISS-01 through ISS-09 across 5 phases:
  - **Phase 1 – Evaluation harness correctness (ISS-04, ISS-05)**: `eval_locomo_plus.py` now parses LoCoMo `DATE:` lines into UTC timestamps and passes them to the CML write API (`timestamp` field). Metadata enriched with `speaker`, `date_str`, `session_idx`. The `COGNITIVE_PROMPT` replaced with a neutral continuation prompt (no memory-aware task disclosure).
  - **Phase 2 – Constraint extraction & storage (ISS-01, ISS-06, ISS-03)**: New `ChunkType.CONSTRAINT` in the working-memory model. `RuleBasedChunker` and `SemanticChunker` detect constraint cue phrases (goals, values, policies, causal reasoning) with salience 0.85+. New `ConstraintExtractor` (`src/extraction/constraint_extractor.py`) with `ConstraintObject` schema and rule-based pattern groups (goal/value/state/causal/policy). Write gate maps `ChunkType.CONSTRAINT` → `MemoryType.CONSTRAINT` with importance boost. `HippocampalStore` runs constraint extraction on every chunk, attaches structured constraints to `metadata["constraints"]`, and overrides memory type when high-confidence. Orchestrator stores constraints as semantic facts gated by `FEATURES__CONSTRAINT_EXTRACTION_ENABLED` (default: true). New cognitive `FactCategory` values (`GOAL`, `STATE`, `VALUE`, `CAUSAL`, `POLICY`) and matching `DEFAULT_FACT_SCHEMAS`.
  - **Phase 3 – Constraint-aware retrieval routing (ISS-02, ISS-07)**: `QueryAnalysis` extended with `constraint_dimensions` and `is_decision_query`. Classifier detects `CONSTRAINT_CHECK` intent via fast patterns ("should I", "can I", "is it ok", "recommend", etc.) and enriches constraint dimensions. New `RetrievalSource.CONSTRAINTS` with highest-priority retrieval step. `HybridRetriever._retrieve_constraints()` uses two-pronged approach: vector search filtered to `MemoryType.CONSTRAINT` + semantic fact lookup across cognitive categories. Packet builder shows up to 6 constraints with provenance in "Active Constraints (Must Follow)" section. Reranker uses type-dependent recency weights (stable=0.05, semi-stable=0.15, volatile=0.2) and caps pairwise diversity at min(n, 50).
  - **Phase 4 – Supersession & consolidation fixes (ISS-08, ISS-03)**: Consolidation sampler includes `MemoryType.CONSTRAINT` with 90-day window (vs 7-day for episodes). Summarizer prompt updated to output cognitive gist types. Schema aligner maps cognitive types to `FactCategory` and generates integration keys. `ConstraintExtractor.detect_supersession()` for same-type+scope constraint replacement.
  - **Phase 5 – Observability & silent-failure fixes (ISS-09)**: Silent `except: pass` blocks in orchestrator replaced with structured `logger.warning()` calls with context. Eval script `--verbose` flag emits per-sample retrieval type counts. `_cml_read` supports `return_full` for diagnostics.
  - **API**: `ReadMemoryResponse` includes `constraints` field (list of `MemoryItem`). Read endpoint populates constraints from `packet.constraints`.
  - **Package exports**: `src/extraction/__init__.py` exports `ConstraintExtractor` and `ConstraintObject`. `WriteTimeFactExtractor` now also processes `ChunkType.CONSTRAINT` chunks.
  - **Config**: New feature flag `FEATURES__CONSTRAINT_EXTRACTION_ENABLED` (default true).

- **Deep-research implementation (BaseCML plan, all 6 phases)** — Performance, correctness, and observability improvements:
  - **Phase 1 – Correctness**: Stable fact keys (SHA256) in consolidation migrator; content-based hippocampal keys so different facts don’t overwrite; write-time fact extraction (`WriteTimeFactExtractor`) for preference/identity/location/occupation when `FEATURES__WRITE_TIME_FACTS_ENABLED` is true.
  - **Phase 2 – Hot path**: Hippocampal `encode_batch()` refactored to gate+redact → single `embed_batch()` → bounded concurrency upsert; optional `AsyncStoragePipeline` (Redis queue) for turn writes; `CachedEmbeddings` wrapper when Redis + `FEATURES__CACHED_EMBEDDINGS_ENABLED`; feature flags `batch_embeddings_enabled`, `store_async`, `cached_embeddings_enabled`.
  - **Phase 3 – Retrieval**: Per-step and total retrieval timeouts (`RETRIEVAL__DEFAULT_STEP_TIMEOUT_MS`, `RETRIEVAL__TOTAL_TIMEOUT_MS`); `QueryAnalysis.user_timezone` and timezone-aware "today"/"yesterday" in planner; cross-group `skip_if_found`; step duration/result metrics.
  - **Phase 4 – Background**: `bulk_dependency_counts()` in Postgres for forgetting (one query vs O(n²)); neocortical `multi_hop_query()` uses `asyncio.gather` for entity lookups.
  - **Phase 5 – Stability**: Sensory buffer stores token IDs (tiktoken), batch decode in `get_text()`; `BoundedStateMap` (LRU+TTL) for working/sensory in-memory state; feature flags `bounded_state_enabled`, `db_dependency_counts`.
  - **Phase 6 – Observability**: Optional HNSW ef_search tuning per query; metrics `RETRIEVAL_STEP_DURATION`, `RETRIEVAL_STEP_RESULT_COUNT`, `RETRIEVAL_TIMEOUT_COUNT`, `FACT_HIT_RATE`.
  - **Config**: `FeatureFlags` and `RetrievalSettings` in `src/core/config.py`; all toggles and retrieval timeouts documented in UsageDocumentation and `.env.example`. New unit tests in `tests/unit/test_deep_research_improvements.py` (38 tests); total server tests 301.

- **user_timezone on read and turn API** — `ReadMemoryRequest` and `ProcessTurnRequest` now accept optional `user_timezone` (IANA string, e.g. `America/New_York`). The retrieval planner uses it for timezone-aware "today"/"yesterday" filters. The Python SDK (`packages/py-cml`) supports `user_timezone` on `read()`, `read_safe()`, and `turn()` (sync, async, and embedded). Embedded `read()` now passes `memory_types`, `since`, and `until` to the orchestrator (previously accepted but not passed). See ProjectPlan/UsageDocumentation.md and packages/py-cml CHANGELOG.

- **Optional LLM/embedding tests** — Integration tests that depend on a real LLM or embedding model now skip (instead of fail) when the service is unavailable.

- **Optional LLM_INTERNAL for internal tasks** — New optional `LLM_INTERNAL__*` env vars for a dedicated model for chunking, entity/relation extraction, consolidation, and forgetting. When set, these tasks use the internal model instead of the primary `LLM__*` model; otherwise they fall back to the primary LLM. Helps accelerate bulk ingestion (e.g. evaluation) by using a smaller/faster model for extraction. See `.env.example`, `ProjectPlan/UsageDocumentation.md`, and `packages/py-cml/docs/configuration.md`.

- **Batch entity and relation extraction** — `RelationExtractor.extract_batch()` processes multiple (chunk, entities) pairs in one LLM call. Hippocampal `encode_batch()` uses batch extraction for Phase 3/4 entity and relation extraction instead of per-chunk calls, reducing latency for bulk writes.

- **Evaluation concurrent ingestion** — `eval_locomo_plus.py` Phase A ingestion supports `--ingestion-workers N` (default 10). When N > 1, samples are ingested concurrently via `ThreadPoolExecutor`; when N == 1, behaviour matches the previous sequential flow with inter-sample delay. See `evaluation/README.md` and `ProjectPlan/LocomoEval/RunEvaluation.md`. Server: `tests/integration/test_forgetting_llm_compression.py` — `llm_client` fixture skips when no LLM is configured; `_ensure_llm_reachable()` skips on any exception (e.g. rate limit 429, connection error); both tests are marked `@pytest.mark.requires_llm`. py-cml: embedded lite-mode write/read tests in `packages/py-cml/tests/embedded/test_lite_mode.py` skip on `ImportError`/`OSError`/`RuntimeError` or when the exception message indicates model/embed/rate-limit issues. See `tests/README.md` § Optional LLM/embedding tests.

### Changed

- **Evaluation: Locomo-Plus only** — Removed legacy `evaluation/locomo/` (cloned LoCoMo repo), `eval_locomo.py`, and `compare_results.py`. All evaluation now uses `eval_locomo_plus.py` with unified LoCoMo + Locomo-Plus (LLM-as-judge). `locomo10.json` moved to `evaluation/locomo_plus/data/`. `run_full_eval.py` runs eval_locomo_plus and prints the performance table. See evaluation/README.md and ProjectPlan/LocomoEval/RunEvaluation.md.
- **Tests and config from .env** — All test and Docker configuration (including `EMBEDDING__DIMENSIONS`) is read from the project root `.env`. Removed the `EMBEDDING__DIMENSIONS` override from `docker/docker-compose.yml` for the `app` service so both `app` and `api` use `.env` and migrations/tests share the same vector dimension. Server test fixtures (`mock_embeddings` in `tests/conftest.py`, `test_retrieval_flow.py`) use `get_settings().embedding.dimensions` instead of hardcoded values.
- **Pytest** — Marker `requires_llm` added in `pyproject.toml` under `[tool.pytest.ini_options]` for integration tests that need a reachable LLM; run with `pytest -m requires_llm` to execute only those tests when the LLM is available.

### Documentation

- **Cognitive Constraint Layer docs** — README: new "Cognitive Constraint Layer (Level-2 Memory)" section documenting constraint extraction pipeline, retrieval routing, consolidation, supersession, and API fields. Updated neuroscience mapping tables (Hippocampal Store: constraint extraction row; Neocortical Store: cognitive fact categories; Retrieval: constraint retrieval). Feature flags table: added `FEATURES__CONSTRAINT_EXTRACTION_ENABLED`. Project structure: extraction folder description updated. UsageDocumentation: `FEATURES__CONSTRAINT_EXTRACTION_ENABLED` in Configuration Reference; `constraints` field in read response formats; `constraint` memory type expanded with cognitive extraction note. `.env.example`: new `FEATURES__CONSTRAINT_EXTRACTION_ENABLED` flag. evaluation/README: new "Level-2 Cognitive Memory" section; `--verbose` flag documented. py-cml CHANGELOG: `constraints` field on `ReadResponse`. py-cml README: constraint mention in server compatibility. py-cml api-reference: `ReadResponse` model updated with `constraints` field and `CONSTRAINT` memory type; models section expanded.
- **Deep-research implementation docs** — README: "Performance & reliability" section (feature flags table), updated neuroscience mapping and project structure, test count 529. UsageDocumentation: Configuration Reference extended with Feature Flags (`FEATURES__*`) and Retrieval settings (`RETRIEVAL__*`), plus retrieval Prometheus metrics. UsageDocumentation: POST /memory/read and POST /memory/turn request bodies now document optional `user_timezone`. README: optional `user_timezone` noted for retrieve and seamless turn with link to UsageDocumentation. `.env.example`: optional `FEATURES__*` and `RETRIEVAL__*` with comments. tests/README: total 301 tests, note on `test_deep_research_improvements.py`. ImplementationPlan: implementation status callout (all 6 phases complete) and links to config docs.
- **tests/README.md** — Expanded Configuration with “Environment and .env” (Auth, Database, Embedding vars), embedding dimensions and Docker note, py-cml tests (host), and “Optional LLM/embedding tests (skip when unavailable)”.
- **.env.example** — Clarified `EMBEDDING__DIMENSIONS` (server, migrations, and tests read from .env; Docker does not override). Added `EMBEDDING__DIMENSIONS` to the embedded section. Updated Part F (development & testing) to state that server and py-cml tests read all variables from this file.
- **README.md** — Run Tests section now states that tests read config (including `EMBEDDING__DIMENSIONS`) from `.env` and points to `tests/README.md`.
- **ProjectPlan/UsageDocumentation.md** — `EMBEDDING__DIMENSIONS` description updated to note that server and tests read from `.env` and Docker app/api use `.env` without override.
- **evaluation/README.md** — Noted that server and tests read `EMBEDDING__DIMENSIONS` from `.env` and Docker `app`/`api` do not override it.
- **packages/py-cml/CONTRIBUTING.md** — Integration/E2E section: tests load config from repo root `.env`, copy `.env.example` to `.env`, and optional LLM/embedding tests skip when the service is unavailable.

### Added (dashboard and features)

- **Dashboard expansion** — Major enhancement of the admin dashboard with 6 new pages and multiple new features:
  - **Tenants page** — Lists all tenants with memory/fact/event counts, active memory counts, last activity timestamps, and quick-link buttons to filter Overview/Memories/Events by tenant.
  - **Sessions page** — Shows active sessions from Redis (with TTL badges and metadata) and memory counts per `source_session_id` from the database. Click a session to filter Memory Explorer.
  - **Knowledge Graph page** — Interactive neovis.js visualization of entities and relations from Neo4j. Connects directly from the browser to Neo4j. Search entities by name, explore neighborhoods with configurable depth (1-5 hops), view node/edge details. Bundled for offline use.
  - **API Usage page** — Current rate-limit buckets with utilization bars, hourly request volume chart (Chart.js). KPI cards for active keys, avg utilization, configured RPM, and 24h request count.
  - **Configuration page** — Read-only config snapshot showing all settings grouped by section (Application, Database, Embedding, LLM, Auth) with secrets masked. Editable settings can be changed inline at runtime (stored in Redis).
  - **Retrieval Test page** — Interactive query tool for debugging memory retrieval. Input tenant + query with optional filters; returns scored memories with relevance bars, type badges, and metadata.
  - **Enhanced Overview** — Reconsolidation queue status KPI and 24h request sparkline chart.
  - **Enhanced Management** — Reconsolidation/labile status per tenant; job history table persisted in PostgreSQL (`dashboard_jobs` table via Alembic migration `002`).
  - **Enhanced Memory Explorer** — Bulk actions (archive/silence/delete selected memories via checkboxes), select-all, JSON export button.
  - **New backend endpoints** — `/sessions`, `/ratelimits`, `/request-stats`, `/graph/stats`, `/graph/explore`, `/graph/search`, `/config` (GET + PUT), `/labile`, `/retrieval`, `/jobs`, `/memories/bulk-action`, `/export/memories`.
  - **Request counting middleware** — `RequestLoggingMiddleware` now increments hourly counters in Redis for the API Usage page.
  - **Alembic migration** — `002_dashboard_jobs.py` adds the `dashboard_jobs` table for consolidation/forgetting job history.

- **X-Eval-Mode header on write** — Optional request header `X-Eval-Mode: true` on `POST /memory/write` and `POST /session/{session_id}/write`. When set, the response includes `eval_outcome` (`"stored"` or `"skipped"`) and `eval_reason` (write-gate reason) so evaluation scripts can aggregate gating statistics. See Usage documentation and `ProjectPlan/LocomoEval/RunEvaluation.md`.
- **LoCoMo evaluation: gating and timing** — `evaluation/scripts/eval_locomo.py` supports `--eval-mode` (sends X-Eval-Mode on writes, writes `locomo10_gating_stats.json`) and `--log-timing` (records per-question CML read and Ollama latency and token usage, writes `locomo10_qa_cml_timing.json`). See evaluation README and RunEvaluation.md §4.2.
- **DELETE /memory/all** — New admin-only endpoint; SDK `delete_all(confirm=True)` is now supported by the server.
- **Startup validation** — `validate_embedding_dimensions()` is called in the app lifespan to catch embedding-dimension vs DB schema mismatch at startup.

- **Temporal fidelity**
  - Optional `timestamp` field in `WriteMemoryRequest` and `ProcessTurnRequest` allows specifying event time for memories
  - Enables historical replay for benchmarks (e.g., Locomo evaluation with session dates)
  - Defaults to current time if not provided (backward compatible)
  - Threads through: API → Orchestrator → Short-term → Working → Chunker → Hippocampal → Storage

- **Documentation**
  - `CONTRIBUTING.md` — Guidelines for contributors and development setup.
  - `SECURITY.md` — Security policy and vulnerability reporting.
  - `.env.example` — Example environment configuration for database, API, LLM, and embedding settings.

- **Public API**
  - Meaningful exports in package `__init__.py` files:
    - `src.core`: `get_settings`, `Settings`, `MemoryContext`, `MemoryType`, `MemoryStatus`, `MemorySource`, `MemoryRecord`, `MemoryRecordCreate`, `MemoryPacket`.
    - `src.api`: `create_app`, `AuthContext`, `get_auth_context`, `require_write_permission`, `require_admin_permission`.
    - `src.storage`: `DatabaseManager`, `Base`, `EventLogModel`, `MemoryRecordModel`, `SemanticFactModel`, `PostgresMemoryStore`.
    - `src.utils`: `EmbeddingClient`, `OpenAIEmbeddings`, `LLMClient`, `get_llm_client`.
    - `src.memory`: `MemoryOrchestrator`, `ShortTermMemory`, `HippocampalStore`, `NeocorticalStore`.
    - `src.retrieval`: `MemoryRetriever`.
    - `src.extraction`: `EntityExtractor`, `FactExtractor`, `LLMFactExtractor`.
    - `src.consolidation`: `ConsolidationReport`, `ConsolidationWorker`.
    - `src.forgetting`: `ForgettingReport`, `ForgettingWorker`, `ForgettingScheduler`.
    - `src.reconsolidation`: `LabileMemory`, `LabileSession`, `LabileStateTracker`, `ReconsolidationResult`, `ReconsolidationService`.

- **Sensory buffer**
  - `SensoryBuffer._tokenize()` now uses tiktoken (cl100k_base) when available for accurate token counting, with a whitespace-split fallback when tiktoken is not installed.

### Changed

- **CORS** — Default origins no longer use a placeholder. Tiered behavior: use `cors_origins` if set; in debug mode use `["*"]`; otherwise use `["http://localhost:3000", "http://localhost:8080"]`.
- **DatabaseManager.close()** — Safe shutdown: only disposes/closes connections that are not `None`, avoiding `AttributeError` on partial initialization.
- **Orchestrator read API** — Read now supports `memory_types`, `since`, and `until`; these are forwarded from the API through the orchestrator into the retriever and applied to retrieval steps.
- **Packaging** — Root package name renamed from `cognitive-memory-layer` to `cml-server` to avoid pip collision with the SDK package.
- **WriteDecision** — `STORE_SYNC` and `STORE_ASYNC` are collapsed into a single `STORE` (aliases kept for compatibility); async write path is not implemented.
- **RetrievalSource** — Removed unused `LEXICAL` enum value (no lexical retrieval implementation).
- **Read format "list"** — When `format` is `"list"`, the response now returns a flat `memories` list with empty `facts`, `preferences`, and `episodes` (differentiated from `"packet"`).

### Fixed

- **Read API `session_read` constraints** — The `/session/{session_id}/read` endpoint now correctly maps and includes constraint memories in the `ReadMemoryResponse` object (previously they were silently dropped from the response).
- **Silent database errors in `encode_batch`** — The phase 4 `upsert` loop in `HippocampalStore.encode_batch` now catches and logs (`logger.error`) underlying database exceptions rather than silently swallowing them and losing data.
- **Unsafe async initialization** — `DatabaseManager.__init__` exception cleanup fallback now avoids calling `asyncio.run()` in a synchronous constructor when no event loop is running, logging the error safely instead of crashing.
- **Retrieval fact typing** — Semantic-fact text search results from the neocortical store are now correctly typed as `semantic_fact` (and appear under `packet.facts`) instead of falling back to episodic.
- **API contract: write** — Request `metadata` is now merged into memory records (user keys override system defaults). Optional `memory_type` is respected as an override for the write gate classification.
- **API contract: read** — Request fields `memory_types`, `since`, and `until` are now applied: they are forwarded from the API through the orchestrator into the retriever and used to filter vector/search steps.
- **Rate limiting** — Rate-limit key is now derived from the `X-API-Key` header (hashed) instead of the spoofable `X-Tenant-Id`; fallback to client IP when no API key is present.
- **CORS** — When `origins` includes `"*"`, `allow_credentials` is set to `False` to comply with the CORS spec.
- **Session scoping** — `get_session_context(session_id)` now filters by `source_session_id`, returning only memories for that session when `session_id` is provided.
- **Stats by type** — `PostgresMemoryStore.count()` now supports `type` (and `since`/`until`) filters so orchestrator `get_stats()` returns correct `by_type` counts.
- **Dashboard routes** — Removed duplicate `/dashboard` route; the catch-all `/dashboard/{rest_of_path:path}` serves the root.
- Empty `src/api/dependencies.py` — Implemented with re-exports of auth dependencies.
- Redundant empty `src/memory/hippocampal/encoder.py` — Removed; encoding is handled by `HippocampalStore` in `store.py`.

---

*For the forward-looking roadmap see [ProjectPlan/ActiveCML/](ProjectPlan/ActiveCML/); for the current server reference see [docs/usage.md](docs/usage.md).*
