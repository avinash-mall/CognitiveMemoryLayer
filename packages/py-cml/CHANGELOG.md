# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **OpenClaw Upstream Refinements (`cml`, `cml_contracts.models`, `cml.client`, `cml.async_client`, `cml.embedded` — `2026-12-16`):**
  - **Side-Effect-Free Speculative Probes (`probe_only: bool = False`):** Added `probe_only: bool = False` to `ReadMemoryRequest` (`ReadRequest`), `read()`, `read_stream()`, and `read_safe()` across sync, async, namespaced, and embedded clients (backed by `POST /api/v1/memory/read` and `POST /api/v1/memory/read/stream`), skipping `SalienceActivityTracker.track_foreground()` (no `quiet_seconds` reset or DMN preemption), forcing `record_access=False`, preserving `dmn_prospective` trigger `"armed"` fire budgets until a committed `probe_only=False` delivery, and skipping `CONTRADICTION_JOURNAL` / `HomeostaticDriveController` mutations.
  - **DMN Cooldown Decoupling, Loopback Dev Webhooks & Basalt Queue Telemetry (Companion Engine Refinements):** Documented and aligned with `DMNWorker.poll_once()` decoupled Tier-A (`drive_reflex_cooldown_seconds = 45s`) vs. Tier-B `full_rem_cycle` (`cooldown_seconds = 900s`, `dmn_state.last_cycle_at`, Tier-B fallthrough at `>=300s` quiet during reflex cooldown), `validate_webhook_url_ssrf` loopback exemption (requires both `DMN__OUTREACH_WEBHOOK_ALLOW_HTTP_DEV=true` and canonical `127.0.0.1` / `localhost` / `::1` in `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` while blocking DNS-rebinding, RFC1918, and IMDS `169.254.169.254`), and `ResourceProbe._probe_inference_queue` (`Accept: text/plain`, `basalt_requests_running` / `basalt_requests_waiting` gauges + Basalt JSON fallback).

- **Homeostatic Drives (Allostatic Internal Motivation Control Plane) (`cml`, `cml.client`, `cml.async_client`, `cml.embedded`, `cml.storage.sqlite_store`, `cml.failure_codes`, `cml_contracts.models`):**
  - **SDK & Embedded Client Parity:** Added `dmn_drives(*, namespace=None) -> HomeostaticDriveState` (sync on `CognitiveMemoryLayer` / `NamespacedClient`; `async def` on `AsyncCognitiveMemoryLayer` / `AsyncNamespacedClient` / `EmbeddedCognitiveMemoryLayer`) and extended `dmn_run(..., effector: DMNEffectorKind | None = None) -> DMNRunResponse` across all HTTP and embedded clients.
  - **Top-Level Homeostatic Drive Models (`cml`, `cml.models`):** Exported `HomeostaticDriveState` (`tenant_id`, `epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`, `dominant_drive`, `recommended_effector`, `activation_threshold`, `above_threshold`, `outreach_suppressed`, `effective_outreach_min_confidence`, `unconsolidated_delta`, `open_goal_count`, `unaddressed_conflict_count`, `updated_at`) and `DMNEffectorKind` (`Literal["auto", "sleep_consolidation", "epistemic_verification", "goal_preparation", "full_rem_cycle"]`), extended `DMNRunResponse` (`selected_effector`, `kv_prefixes_warmed`, `clarifications_armed`, `goals_prepared`, `drives_before`, `drives_after`), and extended `DMNStatusResponse` (`drives: HomeostaticDriveState | None`).
  - **Embedded SQLite WAL Support & Two-Tier `auto_dmn` Scheduling (`cml.storage.sqlite_store`):** `SQLiteMemoryStore` automatically initializes the `dmn_drives` table in SQLite WAL mode with zero external database dependencies, supporting analytical lazy drive drift (`0` idle write churn), two-tier `auto_dmn` background scheduling (`drive_min_quiet_seconds = 30.0` for homeostatic reflexes vs `dmn_idle_quiet_seconds = 300.0` for full bipartite mind-wandering), `SynapticKVManager` prefix pre-warming on `goal_preparation`, and continuous `social_inhibition` outreach gating.
  - **`OpFailureCode` Operation Classification (`cml.failure_codes`):** Added `"dmn_drives"` to the read-operation classification set in `classify_failure_code()`.
- **`v3.4` Round-8 Safeguards & Paired-Control Calibration Harness (`2026-12-15`, `137` total graduated OpenClaw proposals across `65` Rounds 1–7 + `66` Frontier Waves 1–6 + `6` Round 8; `58 / 58` (`1.0000`) across `Tracks 1–12`)**:
  - **Paired-Control Calibration Harness (`cml.eval.paired_control_calibration`, `cml.eval`, `packages/py-cml/tests/unit/test_paired_control_calibration.py`):** Added pure-SDK deterministic paired identical-seed A/B runner (`PairedControlCalibrationHarness`, `CalibrationEpisodeSpec`, `CalibrationArmOutcome`, `PairedEpisodeCalibrationDelta`, `PairedCalibrationReport`, `CalibrationMitigationGateVerdict`, `compute_ece`, `compute_mean_brier`, `gate_mitigation`) comparing Arm A (memory/compaction enabled) vs. Arm B (memory disabled) under identical seeds to isolate compaction-attributable confidence inflation/hedge loss above the empirical `seed_noise_band` and reject absolute-only generator shifts.
  - **Server & Engine Round-8 Safeguards (`src/`):** Shipped `IntentFidelityAuditor` / `IntentFidelityAnchor` / `batch_rewritten_question_rate` (`src/consolidation/intent_fidelity_anchor.py`), `AsymmetricAuditBaseline` / `BaselineClaimRecord` / `RewriteConstraintAuditVerdict` (`src/consolidation/asymmetric_audit_baseline.py`), `CompactionProvenanceLedger` / `CompactionPassReceipt` / `DropTombstone` / `filter_eligible_sources` (`src/consolidation/compaction_provenance.py`), `ExternalTombstoneJournal` / `DataLifecycleRollbackCoordinator` / `StoreNotReconciledError` (`src/forgetting/rollback_boundaries.py`), and `PositiveAttributionLedger` / `ATTRIBUTION_*` / `StampWindowDisagreement` (`src/memory/hippocampal/positive_attribution.py`), verified at **`58 / 58` (`1.0000`)** across `Tracks 1–12` (`evaluation/results/v34_round8_2026-12-15_ab_summary.json`) with zero hot-path latency regression (`38` new Round-8 unit tests).
- **Default Mode Network (Idle Mind-Wandering, REM Consolidation & Proactive Outreach) (`cml`, `cml.client`, `cml.async_client`, `cml.embedded`, `cml.embedded_config`, `cml_contracts.models`, `src/dmn/`):**
  - **DMN SDK & Embedded Parity:** Added `dmn_status()`, `dmn_run()`, `dmn_outreach()`, `dmn_ack_outreach()`, and `dmn_outreach_stream(..., max_events=None)` (SSE / async stream with `max_events` parity matching `GET /api/v1/memory/dmn/outreach/stream`) across `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `NamespacedClient`, `AsyncNamespacedClient`, and `EmbeddedCognitiveMemoryLayer`.
  - **Top-Level DMN Contract Models:** Exported all 9 DMN models directly from `cml`, `cml.models`, and `cml_contracts.models`: `ResourceProbeSnapshot`, `DMNSynthesizedInsight`, `DMNRunRequest`, `DMNRunResponse`, `DMNStatusResponse`, `DMNOutreachItem`, `DMNOutreachListResponse`, `DMNOutreachAckRequest`, and `DMNOutreachAckResponse`.
  - **Embedded DMN Configuration (`cml.embedded_config`):** Added `EmbeddedConfig(auto_dmn=..., dmn_idle_quiet_seconds=...)` (defaults `auto_dmn=False`, `dmn_idle_quiet_seconds=300.0`) to run the opportunistic idle DMN scheduler automatically in embedded mode.
  - **SQLite WAL Mode, Pre-`LIMIT` SQL Filtering & Cross-Store Dependency Pinning (`cml.storage.sqlite_store`, `src/dmn/`):** Enabled `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000` on `SQLiteMemoryStore` connections, pushed `unconsolidated` and `pointer_only` predicates into SQL before `LIMIT` in `SQLiteMemoryStore.scan()`, and pinned DMN prospective trigger / outreach / worker lease dependencies across SQLite, PostgreSQL, and Neo4j stores.
  - **`OpFailureCode` Operation Mappings (`cml.failure_codes`):** Added write operations (`"dmn_run"`, `"dmn_ack_outreach"`) and read operations (`"dmn_status"`, `"dmn_outreach"`, `"dmn_outreach_stream"`, `"generate"`, `"generate_stream"`, `"verify_steering"`) to `classify_failure_code()` dispatch sets.
- **Causal Steering Verification (`verify_steering()`) SDK Parity (`cml`, `cml.client`, `cml.async_client`, `cml.embedded`, `cml_contracts.models`):**
  - Added `verify_steering()` (`POST /api/v1/memory/verify_steering`) across `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `NamespacedClient`, `AsyncNamespacedClient`, and `EmbeddedCognitiveMemoryLayer`, and exported `SteeringVerificationRequest`, `SteeringVerificationResponse`, `SteeringVerificationArmResult`, `LayerSteeringDelta`, and `LogitDeltaItem` directly from `cml`.
- **v3.4+ Frontiers (Waves 1–6): 66 New Mechanisms (`2026-12-14`, `131` total graduated OpenClaw proposals across `65` Rounds 1–7 + `66` Frontier items with `0` remaining deferred items; `52 / 52` (`1.0000`) across `Tracks 1–11`)**:
  - **Machine-Parsable Operation Failure Codes (`cml.failure_codes`, `cml.exceptions`, `cml`):** Added closed versioned failure taxonomy `OpFailureCode` (`CML-WRITE-001`..`007`, `CML-READ-001`..`004`, `CML-AUTH-001`..`002`, `CML-RATE-001`, `CML-NET-001`..`002`, `CML-SRV-001`, `CML-GEN-999`), deterministic `classify_failure_code()`, `FailureCodeRollup`, `FAILURE_TAXONOMY_VERSION = "1.0"`, and `CMLError.failure_code` / `failure_cluster` / `is_retryable` / `retry_advisory` / `to_diagnostic_dict()`.
  - **Model-Swap Continuity Benchmark (`cml.eval.model_swap_continuity`, `cml.eval`):** Added `ModelSwapContinuityBenchmark`, `ModelSwapContinuityReport`, `SharedMemorySubstrate`, `SharedMemoryEntry`, `TrajectoryStep`, `ModelStepOutput`, and `SwapStepComparison` to quantify constraint adherence survival and retrieval-interpretation drift when model weights swap mid-task (`Model A` -> `Model B`) over a single shared memory store.
  - **Embedded `SQLiteFactStore` & `SQLiteGraphStore` Invalidation-Fence Parity (`cml.storage.sqlite_neocortical`):** Wired `InvalidationFence` (`write_generation` / `plan_generation` and `write_gen:` / `plan_gen:` context tags) into `SQLiteFactStore.upsert_fact()` and `bump_invalidation()` into `SQLiteFactStore.invalidate_fact()`, raising `InvalidationFenceRefusalError` (classified as `OpFailureCode.WRITE_COMMIT_FENCE_REFUSED`) on stale generation writes.
  - **Server & Engine v3.4+ Frontier Subsystems (`src/`):** Shipped all 66 Frontier capabilities across Retrieval & Observability (`recall_floors.py`, `span_verification.py`, `recall_receipt_drift.py`, `pipeline_verdict_expiry.py`, `index_drift_attestation.py`, `shadow_budget_diff.py`, `topology_serializer.py`, `disclosure_budget.py`), Micro-Sleep Consolidation & Epistemic Integrity (`freshness_qualifiers.py`, `causal_anchors.py`, `verification_scheduler.py`, `generation_fence.py`, `link_provenance.py`, `scoped_aggregates.py`, `debt_ledger.py`, `compaction_guard_drills.py`, `hold_survival_drill.py`, `independence_quorum.py`, `compaction_release_drill.py`, `worker_lease.py`, `intent_write_fence.py`, `provenance_trust_floor.py`, `atomic_pair_commit.py`, `correction_substrate.py`, `continuity_sander_audit.py`, `caring_subject_fidelity.py`, `obligation_closure.py`, `liveness_expiry.py`, `recurrence_adjudicator.py`, `ledger_recall_divergence.py`, `reconciliation_quarantine.py`, `context_bank_rot_audit.py`, `omission_ledger.py`, `compacted_log_seek_table.py`, `tail_retention_telemetry.py`, `condition_read_guards.py`, `strike_test_provenance.py`, `condition_attestation_chains.py`), Active Forgetting & Concurrency (`regrowth_ledger.py`, `invalidation_fence.py`, `late_replay_guard.py`, `structured_falsifiers.py`, `prune_falsification.py`, `rule_version_ledger.py`, `reuse_horizon.py`, `delete_generation_barrier.py`), Hippocampal Privacy/Provenance & Cortical Hypergraph (`revision_pointers.py`, `clock_provenance.py`, `identity_drift.py`, `witness_tokens.py`, `privacy_gate.py`, `decoder_diversity.py`, `agreement_provenance.py`, `appraisal_priors.py`, `cohort_aggregates.py`), and ActiveCML Intrinsic (`execution_manifest.py`, `guard_telemetry.py`, `premise_ledger.py`, `selector_receipts.py`, `receipt_trust_boundaries.py`, `format_version_fence.py`, `coverage_proof_events.py`, `dependency_slice_ledger.py`, `external_anchor_provenance.py`), verified at **`52 / 52` (`1.0000`)** across `Tracks 1–11` (`evaluation/results/v34_frontiers_2026-12-14_ab_summary.json`).
- **Round-7 Concrete Mechanisms: Origin-Linked Procedural Tombstone Demotion & Per-Source Observation Retention (`2026-12-13`, `65` graduated OpenClaw suggestions across Rounds 1–7; `46 / 46` across `Tracks 1–10`)**:
  - **Origin-Linked Heuristics & Procedural Tombstone Demotion (`ProceduralSkill`, `ProceduralMemoryEngine.propagate_tombstones`, `MemoryOrchestrator.forget`):** `ProceduralSkill` tracks `origin_episode_ids` and `origin_unverified` (`OriginStatus: origin-unverified` in `format_playbook_line()`); `ProceduralMemoryEngine.propagate_tombstones()` (wired into `MemoryOrchestrator.forget` `deletion_ack["propagation_counts"]["procedural_rules"]` and `"procedural_skills"` in `verified_stores`) flips skills whose originating episodes are forgotten to `origin_unverified=True` with a `0.5x` weight discount (never cleared by plain reuse without explicit re-derivation `origin_episode_ids`).
  - **Per-Source Observation Retention / Anti-Synthesized Measurement Collapse (`src/consolidation/epistemic_fidelity.py`):** `evaluate_compaction_fidelity()` detects synthesized/averaged numbers across disagreeing overlapping-topic sources (`214` vs `208` -> `211`), emitting `loss_profile["synthesized_collapsed_numbers"]`, `"COLLAPSED_MEASUREMENT"` polarity, `advisory_only=True`, and priority-0 `modality="per_source_measurement"` spans, achieving **`46 / 46` (`1.0000`)** across `Tracks 1–10` (`evaluation/results/v33_round7_2026-12-13_ab_summary.json`).
- **Round-6 Concrete Mechanisms: Typed-Triple Retirement, Scope-Bound Override Retention, Slot-Provenance Authorization, Contradiction-Pair Filing, Structural Precedence & Correction Provenance (`2026-12-13`, `63` graduated OpenClaw suggestions across Rounds 1–6; `44 / 44` across `Tracks 1–9`)**:
  - **Write-Time Typed-Triple Retirement (`SemanticFactStore`, `SQLiteFactStore`):** Added `scope:*` (`relation:scoped_parallel`), `axis:*` / `relation:composes` (`relation:composes`), warranted `valid_to` time-expiry (`retirement:time_expired` / `retirement:time_warranted`), same-scope contradiction retirement (`retirement:contradiction`), and `get_fact(..., scope=...)`.
  - **Scope-Bound Override Retention & Parenthesized Enumerations (`src/consolidation/epistemic_fidelity.py`):** Blocked branch/subtask-local overrides from silently promoting to global scope in `evaluate_compaction_fidelity` (`promoted_scoped_overrides`, `"SCOPE_PROMOTED"`, `modality="scoped_override"`), added `resolve_scoped_binding(...)` for live non-popped scope resolution, and preserved parenthesized comma-enumerations (`choice_sets_preserved`).
  - **Slot-Provenance Authorization (`cml.integrations.slot_provenance`, `CMLOpenAIHelper`, `MemoryPacketBuilder`, `SubconsciousStreamOrchestrator`):** Added pure-stdlib `enforce_slot_provenance()` and `diff_slot_permissions()`, wired `last_slot_violations` into `CMLOpenAIHelper.chat()`, populated `retrieval_meta["slot_provenance"]`, and delimited single-role memory context with `<memory_context origin="model_summary" allows_policy_expansion="false">`.
  - **Contradiction-Pair Filing & Structural Precedence (`ProceduralMemoryEngine`, `MemoryPacketBuilder`):** Added `upsert_skill(..., event_ref=...)` side-by-side `:contra:` paired skills (`contradiction_pair_key`, adjacent `retrieve_skills()` serving) + `averaged_contradiction_pairs` (`"AVERAGED_CONTRADICTION"`) guard, plus `compute_structural_precedence()` scope ranking (`system` > `tenant` > `workspace` > `user` > `session` > `subtask`/`model_summary`) and `retrieval_meta["precedence_drift"]` + `packet.warnings` alerts.
  - **Correction Provenance & Audit-Age Surfacing (`MemoryRetriever`, `MemoryPacketBuilder`):** Attached zero-query `record.metadata["correction_provenance"]` on terminal active successors (without leaking revoked text) and surfaced `serve_status_marker="unaudited_stale"` (`[unaudited — verification expired]`) when `last_verified_at` exceeds `audit_max_age_seconds` / `audit_ttl_seconds`, achieving **`44 / 44` (`1.0000`)** across `Tracks 1–9` (`evaluation/results/v33_round6_2026-12-13_ab_summary.json`).
- **Round-5 Concrete Mechanisms: Portable Tombstones, Supersession Window, Recency Isolation & Scoped Deletion Acks (`2026-12-12`, 57 graduated OpenClaw suggestions across Rounds 1–5)**:
  - **2-Pass Export/Import Tombstone Reconciliation (`cml.embedded_utils`, `cml.storage.sqlite_store`):** `export_memories_async()` emits soft-deleted items and zero-plaintext hard-delete tombstones (`_record_kind="tombstone"`, `content_hash`) across `jsonl`/`json` bundles, and `import_memories_async()` applies Pass-1 tombstones against stale targets (episodic store, semantic facts, and `WorkingMemoryManager`) before Pass-2 active imports so deleted memories never resurrect.
  - **Correction-First Supersession Retrieval Window (`cml.storage.sqlite_store`, `src/retrieval/memory_retriever.py`, `src/retrieval/packet_builder.py`):** `SQLiteMemoryStore.upsert()` links `superseded_by_id` / `superseded_at` on active parents (non-quarantined children only), while `MemoryRetriever` follows multi-hop `superseded_by_id` chains with inherited score floors and `_resolve_in_batch_supersession()` serves terminal replacements without breaking `completeness_manifest` conservation.
  - **Self-Witnessing Recency Isolation & Atomic Access Counts (`cml.embedded`, `cml.storage.sqlite_store`, `src/retrieval/memory_retriever.py`, `src/memory/orchestrator.py`):** Added `record_access: bool | None = None` to `EmbeddedCognitiveMemoryLayer.read()` / `MemoryOrchestrator.read()`, prevented self-witnessing on `include_pending=True` audit reads, and added atomic batch `SQLiteMemoryStore.increment_access_counts()`.
  - **Choice-Set, Failed-Trace & Scoped Deletion Ack Parity (`src/`):** Added `dropped_choice_sets` and `laundered_trace_to_result` (`LAUNDERED_TRACE`) compaction guards, `get_contradiction_journal_coverage()["last_eviction_ts"]`, `WorkingMemoryManager.evict_records()`, and structured `forget()["deletion_ack"]` (`verified_stores`, `failed_or_unverifiable_stores`, `scoped_status`), achieving **`38 / 38` (`1.0000`)** across `Tracks 1–8` (`evaluation/results/v33_round5_2026-12-12_ab_summary.json`).

## [3.4.0] - 2026-12-12

### Added

- **Continuous Subconscious Associative Recall (`cml.client`, `cml.async_client`, `cml.embedded`, `cml.integrations`, `cml_contracts.models`)**:
  - Updated `generate()` (`POST /api/v1/memory/generate`) with `subconscious: bool = True` active by default, plus `subconscious_mode` (`"auto" | "explicit_cue" | "latent_steering" | "side_channel_only"`), `listener_mode` (`"auto" | "token_window" | "hidden_state" | "hybrid"`), `refractory_tokens`, `firing_threshold`, `max_injections`, and `strip_recall_tags`. `IntrinsicGenerateResponse` now returns `subconscious_recalls: list[SubconsciousRecallItem]`, `internal_context_text`, and `stream_interrupts`.
  - Added `generate_stream()` (`POST /api/v1/memory/generate/stream`) across `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `EmbeddedCognitiveMemoryLayer`, `NamespacedClient`, and `AsyncNamespacedClient`, streaming `thinking`, `token`, `subconscious_recall`, and `summary`/`done` SSE events.
  - Updated `calibrate_intrinsic()` (`POST /api/v1/memory/intrinsic/calibrate`) with `calibrate_reverse_projector: bool = True`, `sample_tenant_memories: bool = True`, and `max_calibration_samples: int = 1024` for dual forward (`CrossSpaceProjector`) + reverse (`HiddenToEmbeddingProjector`) projector calibration (`reverse_projector_calibrated`, `calibration_samples_used`), reusing `TenantResonanceIndex` precomputed embeddings in embedded mode.
  - Added `SubconsciousRecallItem` contract model and `CMLIntrinsicClient` / `AsyncCMLIntrinsicClient` subconscious helpers: `chat_subconscious()`, `stream_subconscious()`, and `chat_hf_subconscious()`.
- **Full Dashboard & Workbench SDK Parity (`cml.client`, `cml.async_client`, `cml_contracts.models`)**:
  - Relocated 28 shared dashboard/workbench contract models into `cml_contracts.models` (and re-exported from `cml.models`) as the single source of truth across server and SDK.
  - Added 17 new admin/workbench methods on `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `NamespacedClient`, and `AsyncNamespacedClient`: `dashboard_memory_lineage`, `dashboard_fact_detail`, `dashboard_fact_evidence`, `dashboard_export_facts`, `explain_retrieval`, `simulate_write`, `preview_forgetting`, `get_reconsolidation_sessions`, `dashboard_quality_overview`, `dashboard_ops_metrics`, `dashboard_evaluation_summary`, `get_job`, `get_consolidation_runs`, `get_reconsolidation_runs`, `admin_consolidate_windowed`, `admin_simulate`, and `admin_feedback`.
- **Top-Level `cml` Exports & `EmbeddedConfig` Ergonomics (`cml`, `cml.embedded_config`)**:
  - Exported `IntrinsicGenerateRequest`, `IntrinsicGenerateResponse`, `IntrinsicCalibrateRequest`, `IntrinsicCalibrateResponse`, `SubconsciousRecallItem`, `ForgetResponse`, `UpdateResponse`, `StatsResponse`, `MemoryItem`, `SessionResponse`, and `SessionContextResponse` directly from `cml`.
  - Added convenience `EmbeddedConfig(db_path=..., embedding_provider=...)` construction support.
- **Round-4 Caveat Supersession, Atomic CAS & Provenance/Arbitration Parity (`cml.storage.sqlite_store`, `src/`)**:
  - Added `supersession_key` + `caveat_state` failure-caveat archiving (`caveat_superseded_by`, `tombstone_hidden=True`) and atomic `expected_version` CAS (`:version_conflict:` quarantine + `stale_version_write_rejected` journal entry) in `SQLiteMemoryStore.upsert()`.
  - Integrated `evaluate_commit_status()` (`simulated_intent` / `expired_intention` quarantine & consolidation blocking), `modality_hardening` (`HARDENED`), `arbitrate_register_vs_summary()` (`register_summary_mismatch` & `resource_scope`), `unscoped_negative` / `dropped_search_radius`, `conflated_parameters` (`CONFLATED` + `conflation_stubs`), `attention_delta` demotion, `cost_anchors` / `cost_stripped`, `evidence_depth` / `claim_volatility` decay, and `to_llm_context(..., prefix_stable=True)`.
  - Verified **`32 / 32` (`1.0000`)** across all 7 quality tracks (`evaluation/results/v33_round4_2026-12-11_ab_summary.json`) with `-15.7%` p50 embedded write and `-1.8%` p50 embedded read latency improvements vs `control_v33_r3`.
- **Swap-Time Anti-Resurrection & Attempt-Identity Dedup Isolation (`cml.storage.sqlite_store`)**:
  - Added retired-hash tracking and `swap_clause` generation in `SQLiteMemoryStore.upsert()` so unattributed replays of soft-deleted or hard-deleted records are quarantined (`epistemic_state="quarantined"`, `resurrection_detected=True`, `transition="resurrection_quarantined"`), while explicit `write_intent in {"revert", "deliberate_revert", "restore"}` restores active visibility with `transition="deliberate_revert"` and `prior_retired_id`.
  - Isolated `(logical_id, attempt_id)` attempt records in episodic dedup hashing and `WriteGate`, paired with `detect_attempt_identity_collisions()` and `CONFLICT:ATTEMPT_IDENTITY` journaling.
- **Per-Claim Provenance Addressability, Witness Echo, Pin Expiry & Coverage-Gated Forgetting (`src/`)**:
  - Integrated write-time `normalize_write_provenance_metadata()` into `SQLiteMemoryStore.upsert()` (demoting unaddressable prose `cited=True` payloads to `provenance_kind="reconstructed"`), `claim_pointers` / `verify_claim_addressability()` stale-witness detection, deontic `modality_inversions` / `hint_degradations` guards, `evaluate_verification_pin()` expiry discounting, `silence_inference` half-life decay, same-lineage `echo_verified` + rule-of-three witness caps, `enforce_mandatory_constraints()`, `attest_audit_window()` / `verify_window_attestation()`, and `verify_destruction_coverage()` (`skipped_uncovered`) in `ForgettingExecutor` / `ForgettingWorker`.
  - Verified **`22 / 22` (`1.0000`)** across all 6 quality tracks (`evaluation/results/v33_round3_2026-12-10_ab_summary.json`) with `-11.4%` p50 embedded write and `-36.4%` p50 embedded read latency improvements vs `control_v330`.

## [3.3.0] - 2026-12-10

### Added

- **Pre-Resolution Epistemic Quarantine & `include_pending` Opt-In** (`cml_contracts.models`, `cml.client`, `cml.async_client`, `cml.embedded`): added `include_pending: bool = False` to `ReadMemoryRequest` (`ReadRequest`), `CognitiveMemoryLayer.read()`, `AsyncCognitiveMemoryLayer.read()` (`read_safe()`, `read_stream()`, `SessionScope.read()` / `AsyncSessionScope.read()`), and `EmbeddedCognitiveMemoryLayer.read()`. Records written with `epistemic_state in {"pending", "unverified", "quarantined"}` are quarantined from default retrieval and `WindowedMicroSleepConsolidator` promotion until verified or queried with `include_pending=True`, while `source_trust="untrusted_external"` blocks untrusted external payloads from polluting Neocortical facts, constraints, Proustian cues, or DMN profiles.
- **Serve-Path Completeness Oracle & Status Marker Co-Travel** (`src/retrieval/memory_retriever.py`, `src/retrieval/packet_builder.py`): populated `retrieval_meta["completeness_manifest"]` (`candidates_considered`, `count_rendered`, `pending_excluded`, `pending_rendered`, `tombstones_hidden`, `dropped_by_budget_or_rank`, `include_pending`, `is_complete_view`, `population_conserved`) and stamped per-slot `metadata["serve_status_marker"]` (`verified_active`, `quarantined:<state>`, `provenance_orphaned`, `provenance_discounted`, `advisory_silently_resolved`, `advisory_only`) alongside inline markdown suffixes (`[<state> — unverified]`, `[provenance-orphaned — verify source]`, `[advisory-only — verify source]`).
- **Epistemic & Deontic Compaction Fidelity** (`src/consolidation/epistemic_fidelity.py`, `src/retrieval/reranker.py`): pure-CPU (`<0.03ms`) `evaluate_compaction_fidelity()` protecting negations, hedges, deontic holds, obligations, exit conditions, open branches, dissent, multi-constraint `priority_drift` / `silently_resolved` tension, and `minted_numbers` fabricated counters (`INFLATED` / `RESOLVED_AMBIGUITY` `drift_polarities`), generating `<=25%` `preserved_decision_spans`, `confidence_ceiling`, `compaction_lineage`, and `multiple_trace_epistemic_shield` reranker protection.
- **Scope-Keyed Conditional Constraints & Intent-Carrying Episodic Dedup** (`src/extraction/constraint_extractor.py`, `cml.storage.sqlite_store`, `src/storage/postgres.py`): conditional `[Scope: ...]` extraction and predicate-bounded supersession prevent local exceptions from clobbering global invariants; `metadata={"write_intent": "submit" | "repair" | "retry" | "reverify"}` salts dedup keys over `(tenant_id, namespace, write_intent, actor, text)` and links `prior_episode_id` / `supersedes_id` audit lineage.
- **Derived-Memory Tombstone Propagation, RPE Anomaly Lane & Coverage Oracle** (`cml.storage.sqlite_store`, `src/storage/postgres.py`, `src/retrieval/reality_monitor.py`): `forget()` and `update(..., feedback="incorrect")` cascade `propagate_tombstones()` with `(0.5 ** depth)` recall-time provenance discounting across derived gists, facts, Proustian cues, hypergraph, and associative bridges; Dopaminergic RPE `|rpe_delta| >= 0.35` routes to `anomaly_lane` with forgetting protection and `eviction_receipts`; and `CONTRADICTION_JOURNAL` adds `get_contradiction_journal_coverage()` (`coverage="full"|"lower_bound"`, `coverage_lapse`).
- **Multi-Model 4-Depth ActiveCML Intrinsic Steering** (`cml.intrinsic`, `src/intrinsic/`): added `CMLIntrinsicClient` / `AsyncCMLIntrinsicClient` (`logit_bias`, per-layer `steering_vectors_b64` / `steering_layer_scales`, `Qwen4-35B-A3B` geometry, DynamicCache/APC KV prefixes, LoRA) and `INTRINSIC__CACHE_DIR` configuration.
- **Embedded SQLite Quality & Safety Parity** (`cml.storage.sqlite_store`, `cml.storage.sqlite_neocortical`): brought `SQLiteMemoryStore` and `SQLiteFactStore` to full parity with the server across `write_intent` dedup, `propagate_tombstones`, epistemic/deontic compaction fidelity, scoped constraints, RPE `anomaly_lane`, `completeness_manifest`, and `epistemic_state` pre-resolution quarantine.

### Changed

- **Unified Client & Embedded `read()` Request Surface**: forwarded `include_pending` through HTTP request builders, SSE streaming reads, session-scoped read paths, and `EmbeddedCognitiveMemoryLayer.read()` (with graceful fallback when paired with older orchestrator signatures).

### Performance

- **Embedded SQLite Composite Indexes & Single-Query Upsert** (`cml.storage.sqlite_store`): added composite indexes `idx_memories_tenant_hash` on `(tenant_id, content_hash, status)` and `idx_memories_tenant_key` on `(tenant_id, key, status)`, and consolidated key/hash lookup + upsert into a single query (`-27.2%` p50 embedded write latency, `-24.1%` p50 embedded read latency vs `3.2.0` in `scripts/eval_v33_suggestions_ab.py`).

## [3.2.0] - 2026-12-05

### Added

- **`WindowConsolidateResponse.procedural_skills` Contract Parity** (`cml_contracts.models`, `src/api/routes.py`, `cml.embedded`): added `procedural_skills: int = 0` to `WindowConsolidateResponse` so Basal Ganglia compiled skill counts flow end-to-end in both HTTP (`POST /memory/consolidate_windowed`) and Embedded (`EmbeddedCognitiveMemoryLayer.consolidate_windowed()`) modes.
- **New `ReadResponse` Metacognitive & Whole-Brain Properties** (`cml.models.responses`): added typed `@property` helpers `reality_monitoring`, `procedural_skills`, `dmn_self_profiles`, and `preplay_alerts` reading safely from `retrieval_meta` alongside `working_memory`, `state_transitions`, and `gotchas`.
- **SQLite Embedded Store Parity (`SQLiteMemoryStore` & `SQLiteFactStore`)**:
  - Added `lightweight: bool = False` to `SQLiteMemoryStore.scan()` and `SQLiteMemoryStore.get_by_ids_batch()` so `MemoryRetriever`, `AssociativeResidualAdapter`, and `WindowedMicroSleepConsolidator` run without `TypeError` in `EmbeddedCognitiveMemoryLayer`.
  - Added `filters.get("pointer_only")` support in `SQLiteMemoryStore.scan()` matching `PostgresMemoryStore.scan()` (`proustian_cue_pointer` / `prospective_implication`).
  - Added `namespace` filtering and `include_superseded: bool = False` support to `SQLiteFactStore.search_facts()`, returning historical superseded facts ordered with `is_current` first.
  - Added out-of-order `valid_from` bi-temporal backfill lineage in `SQLiteFactStore.upsert_fact()`, keeping the newer `is_current = 1` fact untouched while recording older historical intervals (`is_current = 0`, `valid_to = existing.valid_from`).
- **Neuro-Faithful Retrieval, Low-Latency `fast_mode=True` & Benchmark Milestones**: documented `v3.2.0` `fast_mode=True` low-latency reads (`211ms` median), Multiple Trace Theory verbatim-first context, `BA10` prospective goal/value triggers, `vlPFC` interference gating, `CA3-PFC` Session-`IOR` multi-hop recall, and `v3.2` benchmark milestones (`72.16%` LoCoMo-Plus / `61.86%` LongMemEval-V2 [`58.26` LAFS]).

## [3.1.0] — 2026-12-04

### Added

- **High-Throughput Server-Side `write_batch()` (`POST /memory/write_batch`)** across `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `EmbeddedCognitiveMemoryLayer`, `NamespacedClient`, `AsyncNamespacedClient`, and `SessionScope`/`AsyncSessionScope` (`WriteBatchTurn`, `WriteBatchRequest`, `WriteBatchResponse` unified in `cml_contracts.models`): `>300 turns/s` System-1 batch encoding, automatic `500`-turn HTTP chunking + response aggregation, and `eval_mode=True` WriteGate outcome auditing (`eval_outcomes`, `eval_details`). Existing sequential `batch_write()` remains unchanged for backward compatibility.
- **Differentiated v3.1 `MemoryType` Enums & Top-Level `cml` Exports**: added `MemoryType.STATE_TRANSITION` (`"state_transition"`) and `MemoryType.GOTCHA` (`"gotcha"`), and exported `MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`, `ReadResponse`, `WriteResponse`, `WriteBatchTurn`, `WriteBatchResponse`, `TurnResponse`, `WindowConsolidateResponse`, `FeedbackResponse`, and `SimulateResponse` directly from `cml`.
- **`ReadResponse` v3.1 Cognitive & Executive Helpers**:
  - `result.working_memory`: returns the Redis-backed executive working-memory slice (`active_goals`, `active_subtasks`, `recent_errors`, `recent_turns`, `entity_focus`) from `retrieval_meta` when present.
  - `result.state_transitions` and `result.gotchas`: typed accessors filtering `STATE_TRANSITION` and `GOTCHA` memories.
  - `result.format_invariant_constraints(header=...)`: renders `result.constraints` and `result.gotchas` as a structured hard-invariant system-prompt block (`[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]`).
- **End-to-End `namespace` Isolation on Read/Consolidate/Helpers**: added `namespace` support to `read()`, `read_stream()`, `get_context()`, `search()`, `consolidate_windowed()`, `WriteBatchTurn`, and `SQLiteMemoryStore` / `EmbeddedCognitiveMemoryLayer`, with automatic namespace injection in `NamespacedClient` and `AsyncNamespacedClient`.
- **v3.1 Embedded SQLite AGM Belief Revision & Validity Intervals**: wired `supersedes_id`, `valid_from`, `valid_to`, `:SUPERSEDES` / `:CONTRADICTS` graph lineage, `exclude_expired=True` filtering, and System-1 deterministic entity/relation extraction in `SQLiteMemoryStore` and `SQLiteGraphStore` / `SQLiteFactStore`.
- **LoCoMo-Plus 4-Axis Cognitive Diagnostics & Local Qwen Thinking Control (`cml.eval`)**: preserved 4-axis (`causal`, `state`, `goal`, `value`) Cognitive labels, integrated `/memory/consolidate_windowed` (1,800s timeout for large uncached conversations), added `WriteGate` gold-cue audit + `EvRecall@Packet` & `ConstraintSurfaced` diagnostics in `cml-eval report`/`compare`, and disabled Qwen thinking tokens during `phase_c_judge` for fast local judging.
- **LoCoMo-Plus Ingestion, Speaker Mapping & Structured CoT Evaluation (`cml.eval.locomo`)**:
  - Preserved `[Shared photo: <blip_caption>]` descriptions and wrapped multi-line turns in `_parse_input_prompt_into_turns()`.
  - Stripped self-contaminating future `trigger_query` turns (`_strip_cognitive_trigger_turns()`), restored dynamic `session_k` boundaries from `turn_timestamps`, and mapped raw `A:`/`B:` speakers to conversation participants in `format_cognitive_trigger_and_prompt()`.
  - Upgraded `QA_PROMPT`, `COGNITIVE_PROMPT`, and `_extract_answer()` for concise structured Chain-of-Thought + `Final Answer:` extraction, speaker-swap refusal alignment, and canonical relative-date resolution.
- **Default OpenAI-Compatible `LLM_INTERNAL` Resolution (`cml.embedded`)**: automatically resolves `LLM_INTERNAL__API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `"dummy"` for custom `base_url` endpoints, and skips per-turn System-2 extraction during `batch_write()` when `FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true`.

## [3.0.1] — 2026-11-26

### Added

- **Embedded Client Parity** (`EmbeddedCognitiveMemoryLayer`): added `consolidate()`, `run_forgetting()`, `batch_write()`, and `batch_read()` to match `AsyncCognitiveMemoryLayer`.

### Fixed

- **Tenant-Scoped `iter_memories()`** (`CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`): scoped pagination to `self._config.tenant_id` by default, with an optional `tenant_id` override (pass `tenant_id=""` for all tenants).
- **Client-Side Validation Error Hierarchy** (`cml.exceptions`, `cml._endpoints`): made `ValidationError` inherit from both `CMLError` and `ValueError`, and wrapped client-side Pydantic and helper validation errors in `cml.ValidationError`.
- **Embedded Mode Reliability & Performance** (`cml._embedded_engine`, `cml.embedded`, `cml.embedded_config`):
  - Auto-discovered the monorepo root in editable installs so embedded mode and examples run without setting `PYTHONPATH`.
  - Enabled `ConfigDict(populate_by_name=True)` on `EmbeddedDatabaseConfig` so explicit `database_url=...` is no longer silently ignored in favor of the legacy `postgres_url` alias.
  - Fixed `EmbeddedEmbeddingConfig.from_env` so explicit `provider` and `dimensions` are not overwritten by environment variables.
  - Translated engine `MemoryNotFoundError` / `MemoryAccessDenied` to `cml.NotFoundError` in `EmbeddedCognitiveMemoryLayer.update()`.
  - Reused the cached local embedding client across identical `EmbeddedCognitiveMemoryLayer` configs instead of reloading the model on every `initialize()`.
- **Eval CLI Default Method Label** (`cml.eval.cli`, `cml.eval.compare`): changed `cml-eval compare`'s default `--method` from `"CML+gpt-oss:20b"` to `"CML"`.

## [3.0.0] — 2026-11-25

### Added

- **Full SQLite Neocortical & Hypergraph Parity in Embedded Mode** (`cml.storage.sqlite_neocortical`) — added `SQLiteGraphStore`, `SQLiteFactStore`, SQLite `FTS5` Dentate Gyrus sparse BM25 search (`SQLiteMemoryStore.sparse_lexical_search`), and SQLite persistence for N-ary Cortical Hyperedges, Conway Tier-3 DMN Self-Profiles, and Procedural Skills, retiring `NoOpGraphStore` and `NoOpFactStore`.
- **Whole-Brain Client & Embedded Methods** (`CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `EmbeddedCognitiveMemoryLayer`, and namespaced proxies):
  - `consolidate_windowed()` (`WindowConsolidateRequest` / `WindowConsolidateResponse`): runs Windowed Micro-Sleep Consolidation.
  - `feedback()` (`FeedbackRequest` / `FeedbackResponse`): submits Dopaminergic Reward Prediction Error (RPE) feedback to update synaptic weights, mark conflicting memories `labile`, and compile Cerebellar Procedural Skill playbooks.
  - `simulate()` (`SimulateRequest` / `SimulateResponse`): executes Hippocampal Forward Preplay / Counterfactual Simulation against DMN profiles, constraints, and procedural pitfalls.
  - `write(..., media=[...])`: Perirhinal multimodal sensory engram attachments (`url` / `path` / `base64` / `caption`).

### Changed

- **Sync/Async SDK Client Deduplication** (`cml._endpoints`, `cml.client`, `cml.async_client`) — centralized request payload builders, query-parameter formatters, and argument validators across all 61 client methods, eliminating ~1,670 lines of duplicate code while preserving 100% public API and type parity.
- **Standalone `[embedded]` Import Isolation** — decoupled embedded initialization from server-only dependencies (`redis`, `neo4j`, `pgvector`, `celery`).

### Removed

- Removed unused `cml.utils.deprecation` module and legacy `main_legacy_*` evaluation CLI shims in `cml.eval.cli` (use the `cml-eval` CLI directly).

## [2.1.0] — 2026-11-24

### Added

- **`ReadResponse.intrinsic_injection` convenience property** — returns the ActiveCML `intrinsic_injection` payload (`logit_bias`, `steering_vectors`, `prefix_block`, `lora_adapter`) from `retrieval_meta` when present, on both HTTP and embedded responses.
- **Embedded `ReadResponse` parity** — `_packet_to_read_response()` now forwards `warnings` (including CA1 Reality Monitoring alerts), `open_questions`, `sufficiency`, and `retrieval_meta` from the engine's `MemoryPacket`, matching `src/api/routes.py`.
- **`EmbeddedLLMConfig.extra_body` & `LLM_INTERNAL__API_KEY` env loading** — `EmbeddedLLMConfig.from_env()` now reads `LLM_INTERNAL__API_KEY` and JSON-encoded `LLM_INTERNAL__EXTRA_BODY` (e.g. `{"chat_template_kwargs": {"enable_thinking": false}}`), forwarding `extra_body` to `OpenAICompatibleClient`.
- **Optional `[laya]` packaging extra** (`laya>=0.5`) in `pyproject.toml` for Laya System 1 integration.

### Changed

- **Graceful cloud API-key fallback in embedded mode** — now that `FEATURES__USE_LLM_ENABLED=true` is enabled by default, `EmbeddedCognitiveMemoryLayer.initialize()` checks whether a cloud provider (`openai`, `gemini`, `claude`, `anthropic`) has an API key before constructing `OpenAICompatibleClient`, logging a warning and falling back to `llm_client=None` instead of passing `"dummy"`, matching `MemoryOrchestrator.create()`.
- **Default embedded embedding dimensions** — updated `EmbeddedEmbeddingConfig.dimensions` default from `384` to `768` to match `nomic-ai/nomic-embed-text-v2-moe`.
- **SDK README refreshed** — replaced stale `1.5.0` badge and removed-modelpack highlights with `2.1.0` capabilities.

### Removed

- Cleaned up stale `__pycache__`-only `packages/py-cml/src/cml/modeling/` directory left over from 2.0.0.

## [2.0.0] — 2026-07-30

### Removed — BREAKING

- `MemoryProvider` protocol (`cml.MemoryProvider`, `cml.integrations.MemoryProvider`).
- `get_events()` on both clients and their `.dashboard` mirrors, plus
  `DashboardEventItem` and `DashboardEventListResponse`. The server route is gone.
- `OperationType.SILENCE` and `OperationType.COMPRESS` from `cml_contracts.enums`.
- `DashboardMemoryDetail.related_events`, `DashboardOverview.total_events` /
  `events_by_type` / `events_by_operation`, `TenantInfo.event_count` /
  `last_event_at` — all permanently empty.
- `cml/models/memory.py`, a module whose entire content was pointers to other
  modules plus a "may be added in a future release" note.

### Changed — BREAKING

- **`EmbeddedCognitiveMemoryLayer.read(format=...)` is now honoured.** Previously
  ignored: every read filled all category buckets and built `llm_context`. Now
  matches the server — `"list"` empties the buckets, and only `"llm_context"`
  populates `llm_context`, so the default `"packet"` format returns
  `llm_context=None`.

### Changed

- `_embedded_engine.py`'s six `import_*` pass-through wrappers were inlined at
  their call sites; `ensure_engine_available()` remains.
- Four orphaned request-body builders removed from `_endpoints.py`
  (`build_turn_body`, `build_update_body`, `build_forget_body`,
  `build_create_session_body`). `build_write_body` and `build_read_body` are live
  and unchanged.

See the root `CHANGELOG.md` for the server-side half of this release, including
the removed HTTP endpoints and configuration keys.


### Removed

- **`cml.modeling` and the `[modeling]` extra** — the custom-model training pipeline
  (`cml.modeling`, `cml.token_runtime`, `cml.runtime_device`, the `cml-models` console
  script, and the `pandas`/`scikit-learn`/`joblib`/`datasets` dependencies it pulled in)
  is gone. The server-side runtime it produced models for was removed in the same change;
  extraction and classification now run through the internal LLM. `cml.eval` and the
  `[eval]` extra are unaffected.
- **`EmbeddedCognitiveMemoryLayer(models_dir=...)`** — the parameter set `CML_MODELS_DIR`
  for the deleted model runtime and no longer had any effect.

## [1.4.2] - 2026-03-21

### Fixed

- **`LogisticRegression` compatibility with scikit-learn 1.6+** — removed the deprecated `multi_class="auto"` argument from the task-conditional calibrator so modeling training keeps working on newer scikit-learn releases.

### Changed

- **Minimal environment template** — refreshed `.env.minimal` to include the current version marker, explicit admin credentials, local OpenAI-compatible eval settings, and local embedding/summarizer defaults for single-machine setups.

## [1.4.1] - 2026-03-21

### Fixed

- **Embedded embedding-provider overrides** — the published SDK now applies embedded-mode embedding settings before engine initialization, so `mock`, `openai`, and other configured providers actually take effect instead of silently falling back to repo-level defaults.
- **Embedded config provider parity** — `EmbeddedEmbeddingConfig` now accepts the `mock` provider, matching the server/test embedding stack and unblocking package integration and migration coverage.
- **`LogisticRegression` compatibility with scikit-learn 1.6+** — removed the `multi_class="auto"` argument from the task-conditional calibrator in `train.py`; the parameter was removed in scikit-learn 1.6 and "auto" was already the implicit default.

### Changed

- **Packaging dependencies** — `scikit-learn` is no longer hard-pinned in the published extras/runtime metadata; compatibility is validated against model artifact metadata at runtime instead.

## [1.4.0] - 2026-03-21

### Added

- **vLLM backend for LoCoMo evaluation** — `LocomoEvalConfig` gains two new optional fields: `qa_backend` (default `"openai_compatible"`) and `judge_backend` (default `"call_llm"`). Setting either to `"vllm"` routes Phase B QA and Phase C judge calls through a local vLLM in-process instance with batched GPU inference. Phase B collects all CML contexts first, then issues a single `generate_batch()` call for maximum GPU utilisation.
- **`cml-eval` vLLM flags** — `cml-eval run-locomo` and `cml-eval run-full` now accept `--qa-backend {openai_compatible,vllm}` and `--judge-backend {call_llm,call_vllm}`.
- **`call_vllm` implemented** — previously raised `NotImplementedError`; now delegates to the shared vLLM singleton backend.

## [1.3.8] - 2026-03-19

### Fixed

- **Locomo eval data bootstrap** — `cml-eval run-locomo` and `run-full` now recover missing eval inputs automatically by downloading `locomo10.json` from the upstream LoCoMo repo and rebuilding `unified_input_samples_v2.json` from the checked-out repository assets.
- **Dashboard consolidation compatibility** — LoCoMo evaluation dashboard POSTs now include `X-Requested-With: XMLHttpRequest`, fixing consolidation and reconsolidation calls on CML servers with CSRF protection enabled.
- **Tag-driven release versioning** — `hatch_build.py` and the README badge updater now honor the `VERSION` environment variable before the local `.env` or committed `VERSION` file, so GitHub tag releases publish the tagged `py-cml` version instead of a stale local override.

### Tests

- Added unit coverage for eval-data auto-rebuild paths and dashboard CSRF header behavior.

### Documentation

- Updated the `py-cml` release guide to match the monorepo version sources used by the Hatch metadata hook.

### Added

- **Modeling strict/allow-skips parity** - `cml-models train` and `cml-models pipeline` now expose `--strict` and `--allow-skips`; strict is the default (`TrainConfig.strict=True`).
- **Modeling manifest v2 visibility** - `cml.modeling.train` now surfaces manifest v2 outputs (`configured_tasks`, `preflight_validation`, `task_training_status`, `build_metadata`) and fails strict runs on artifact mismatches.
- **`cml.eval` module** — New optional evaluation module (`pip install "cognitive-memory-layer[eval]"`). Wraps LoCoMo-Plus evaluation workflows into importable Python APIs (`run_locomo_plus`, `run_full_eval`, `validate_outputs`, `generate_locomo_report`, `compare_locomo_scores`) and a `cml-eval` CLI with subcommands (`run-full`, `run-locomo`, `validate`, `report`, `compare`). Typed dataclass configs (`LocomoEvalConfig`, `FullEvalConfig`). Legacy evaluation scripts remain as thin wrappers.
- **`cml.modeling` module** — New optional modeling module (`pip install "cognitive-memory-layer[modeling]"`). Wraps model data preparation and training into importable Python APIs (`prepare_data`, `train_models`, `run_pipeline`) and a `cml-models` CLI with subcommands (`prepare`, `train`, `pipeline`). Typed dataclass configs (`PrepareConfig`, `TrainConfig`). Legacy scripts remain as thin wrappers.
- **Shared endpoint helpers (PKG-09)** — New `cml._endpoints` module with `build_write_body`, `build_read_body`, `build_turn_body`, `build_update_body`, `build_forget_body`, `build_create_session_body`, and `eval_mode_headers`. Sync and async clients use these for write/read to reduce duplication.
- **Embedded `models_dir` (PKG-02)** — `EmbeddedCognitiveMemoryLayer` accepts optional `models_dir`; when set, configures `CML_MODELS_DIR` before initialization so the engine loads modelpack artifacts from that path.
- **Training `--strict` mode (PKG-06)** — `cml.modeling.train` supports `--strict`. When set, unsupported or disabled tasks cause a hard failure instead of a skip. `TaskSpec` has optional `enabled` field; token-classification tasks now train from dedicated task parquet splits and fail strict mode when those splits are missing.

### Changed

- **Modeling defaults hardened** - `TrainConfig.strict` now defaults to `True`; use `--allow-skips` for legacy permissive behavior.
- **Modeling contract checks** - Preflight validates configured task coverage and data contracts before task training, and strict mode exits non-zero on contract failures.
- **Lazy imports for eval/modeling CLIs** — `cml-eval` and `cml-models` entry points now use lazy imports for heavy dependencies. Running either CLI without the corresponding optional extras installed produces a clear error message with install instructions instead of a raw `ImportError` traceback.
- **`cml.eval.__init__` lazy loading** — Public API functions in `cml.eval` are now lazy-loaded wrappers to avoid importing heavy dependencies (requests, tqdm, openai) at package load time.
- **`cml.modeling.__init__` lazy loading** — Public API functions in `cml.modeling` are now lazy-loaded wrappers to avoid importing heavy dependencies (pandas, scikit-learn) at package load time.
- **`locomo.py` standalone fallback** — `run_locomo_plus` now works outside the CML repository by providing a built-in `_load_unified_samples_builtin` fallback for sample loading. `phase_c_judge` raises a clear `ImportError` with instructions when the repo-local `task_eval` module is unavailable.
- **`locomo.py` retry error handling** — `_dashboard_post` and `_cml_read` now handle the case where the retry loop exhausts without binding `resp`, avoiding potential `UnboundLocalError`.
- **`locomo.py` main() error handling** — `main()` now catches `FileNotFoundError`, `ImportError`, and general exceptions, printing clear error messages to stderr and returning non-zero exit codes.
- **Token model training** — `_train_token_classification` now fine-tunes dedicated Hugging Face token-classification models for `fact_extraction_structured` and `pii_span_detection`, writes per-task HF checkpoints, and exports span metrics in the manifest.
- **`modeling/cli.py` pipeline command** — The `pipeline` subcommand now correctly uses `cml.modeling.pipeline.run_pipeline` with typed `PrepareConfig`/`TrainConfig` instead of bypassing it with raw argv delegation.



- **Client API Synchronization** — `py-cml` (sync and async clients) is now fully synchronized with the CML server API. Added missing dashboard and admin endpoints (e.g., `dashboard_overview`, `dashboard_memories`, `dashboard_timeline`, `dashboard_neo4j_config`, `reset_database`). Updated all new and existing methods to use properly typed Pydantic models from `cml.models` instead of generic dictionaries, providing better typing and autocomplete support. Added missing Pydantic models to `requests.py` and `responses.py`. Update documentation in `api-reference.md`.
- **ReadResponse.retrieval_meta** — Optional `retrieval_meta: dict | None` field for server parity. When the CML server returns retrieval metadata (sources completed/timed out, elapsed ms), it is exposed here.
- **Additional dashboard/admin helpers** — Added `dashboard_facts()`, `dashboard_invalidate_fact()`, `dashboard_export_memories()`, `graph_overview()`, `admin_consolidate()`, and `admin_forget()` to sync/async clients and namespaced wrappers for API parity.
- **Dashboard fact models** — Added `DashboardFactItem` and `DashboardFactListResponse` and exported them from `cml.models`.

### Changed

- **CSRF header for dashboard requests** — HTTP transport now automatically adds `X-Requested-With: XMLHttpRequest` for dashboard POST, PUT, DELETE, and PATCH requests. Required for compatibility with CML servers that enforce CSRF protection on dashboard state-changing endpoints. Methods affected: `consolidate()`, `run_forgetting()`, `reconsolidate()`, `dashboard_bulk_action()`, `dashboard_config_update()`, `test_retrieval()`, `reset_database()`.
- **WriteRequest content validation** — `content` now enforces `min_length=1` and `max_length=100_000` (aligns with server). Validates before sending; raises Pydantic `ValidationError` for invalid content.
- **SessionScope read behavior** — `SessionScope.read()` and `AsyncSessionScope.read()` now call the session-scoped route (`POST /api/v1/session/{session_id}/read`) instead of tenant-wide `POST /api/v1/memory/read`, aligning SDK behavior with documented session isolation.
- **SessionScope write behavior** — `SessionScope.write()` and `AsyncSessionScope.write()` now call `POST /api/v1/session/{session_id}/write` for session-scoped writes.
- **Wrapper argument parity** — `NamespacedClient` and `AsyncNamespacedClient` now forward `user_timezone` on read/get_context/search and `timestamp`/`user_timezone` on turn.
- **Embedded packet mapping parity** — Embedded `ReadResponse.memories` now includes constraints/procedures from packets and sets `ReadResponse.constraints` consistently.
- **Retry max delay (PKG-04)** — `_sleep_with_backoff` and `_async_sleep_with_backoff` accept a `max_delay` parameter. Sync and async retry logic use `config.max_retry_delay` to cap backoff (no longer hardcoded 60s).
- **Import fidelity (PKG-05)** — `import_memories_async` (and sync `import_memories`) now preserve `type`, `timestamp`, `confidence`, `context_tags`, `namespace`, `source_session_id` from exported JSON; confidence stored in `metadata["_imported_confidence"]` when not forwarded directly.
- **Eval CLI paths (PKG-08)** — Default repo-root and path defaults return `None` when markers are missing. Commands that need paths call `_require_path()` and exit with a clear error when run outside the repo without explicit `--repo-root` / `--out-dir` / etc.
- **Model pipeline (PKG-06)** — `fact_extraction_structured` and `pii_span_detection` are enabled in `model_pipeline.toml`, prepared into dedicated token-task parquet splits, and trained into runtime-loadable task artifacts.

### Documentation

- **Modeling docs refresh** - Updated `docs/modeling.md` and `README.md` modeling examples for strict-by-default training, `--allow-skips`, objective type values (`pair_ranking`, `single_regression`), and manifest v2 preflight status fields.
- **Server LLM memory type** — The CML server's unified extractor now outputs `memory_type` per chunk when `FEATURES__USE_LLM_MEMORY_TYPE` is true (default). The optional `memory_type` parameter on `write()` overrides this; when omitted, the LLM classifies the type in the same extraction call. No SDK API changes.
- **Server streaming read** — The CML server now exposes `POST /api/v1/memory/read/stream` (SSE). The `py-cml` SDK now provides a `read_stream()` method on the sync and async clients to consume this endpoint, yielding `MemoryItem` objects incrementally for progressive rendering. The existing `read()` method continues to use the JSON endpoint.
- **Server plugin registry** — The CML server now has an `ExtractorRegistry` (`src/extraction/registry.py`) enabling third-party custom extractors. No SDK API changes.
- **Server per-tenant feature flags** — The CML server supports per-tenant feature flag overrides via Redis (`src/core/tenant_flags.py`). Enables A/B testing of LLM features per tenant. No SDK API changes.
- **VALIDATION_REPORT.md** — New report documenting py-cml compatibility with recent server changes (CSRF, retrieval_meta, content validation).
- **SDK docs refreshed** — Updated `README.md`, `docs/api-reference.md`, and `docs/getting-started.md` to document session-scoped write routing, new dashboard/admin helpers, and updated wrapper parameter behavior.

### Tests

- **Modeling unit coverage** - Added/updated tests for strict CLI wiring and validation paths (`test_modeling_cli.py`, `test_modeling_train_api.py`, `test_modeling_validation.py`).
- **CSRF header** — Unit tests for `_add_dashboard_csrf_if_needed` (adds header for dashboard POST/PUT, skips for GET and non-dashboard); transport test verifies dashboard POST sends X-Requested-With.
- **WriteRequest content validation** — `test_write_request_content_empty_raises`, `test_write_request_content_max_length_raises`, `test_write_request_content_at_limit_accepted`.
- **ReadResponse retrieval_meta** — `test_read_response_parses_retrieval_meta`.
- **SDK parity coverage** — Added unit tests for session-scoped write route usage, dashboard facts/graph overview/admin helpers, namespaced timestamp/timezone forwarding, and embedded constraint/procedure packet mapping.

## [1.3.3] - 2026-02-22

### Documentation

- **Server Neo4j graph improvements** — The CML server's `UnifiedWritePathExtractor` now produces typed entities and relations for the Neo4j knowledge graph with improved prompts (schema-first, few-shot, exclusion rules). When the unified path is enabled, graph sync uses these entities/relations, improving relation names and entity types. Run `scripts/verify_neo4j_graph.py` on the server project to diagnose graph state.
- **Documentation consolidation** — README restructured to focus on architecture, research, basic usage, and eval highlights; consolidated and deduplicated documentation across the repo.

## [1.3.2] - 2026-02-21

### Documentation

- **Server LLM gating** — The CML server now uses LLM gating for write-path flags: when `FEATURES__USE_LLM_*` flags are on (default), only the LLM path updates salience, importance, constraints, PII, and facts; rule-based logic for those fields is skipped. No SDK API changes. See [configuration](docs/configuration.md).

## [1.3.1] - 2026-02-21

### Changed

- Release 1.3.1.

## [1.2.1] - 2026-02-15

### Added

- **reconsolidate()** — Sync and async clients (and `NamespacedClient` / `AsyncNamespacedClient`) now expose `reconsolidate(tenant_id=..., user_id=...)`. Calls `POST /dashboard/reconsolidate` to release all labile state for a tenant (no belief revision). Requires admin API key. `ReconsolidationResult` typed dict added in `cml.models.responses` for the response shape; exported from `cml.models`.
- **Constraints in ReadResponse** — `ReadResponse` now includes a `constraints` field (`list[MemoryItem]`, default empty). When the CML server returns cognitive constraints (goals, values, policies, states, causal rules) from the retrieval pipeline, they appear here alongside `facts`, `preferences`, and `episodes`. Requires a CML server with constraint extraction enabled (`FEATURES__CONSTRAINT_EXTRACTION_ENABLED=true`).
- **user_timezone for read and turn** — Optional `user_timezone` parameter on `read()`, `read_safe()`, and `turn()` (sync, async, and embedded clients). When provided (e.g. `"America/New_York"`), the server uses it for timezone-aware "today"/"yesterday" filters in retrieval. Requires a CML server that accepts `user_timezone` on the read and turn APIs.
- **Optional embedding/LLM in tests** — Embedded lite-mode tests `test_write_and_read` and `test_persistent_storage` now skip (instead of fail) when the embedding model is unavailable. Skip is triggered on `ImportError`, `OSError`, or `RuntimeError`, or when any other exception message contains "model", "embed", or "rate" (e.g. sentence-transformers load failure, API or rate-limit errors). See repo `tests/README.md` § Optional LLM/embedding tests.

### Fixed

- **Embedded read() filter passthrough** — `EmbeddedCognitiveMemoryLayer.read()` now passes `memory_types`, `since`, and `until` to the orchestrator (previously accepted but ignored).

### Changed

- **Embedded config from .env** — `EmbeddedEmbeddingConfig` now reads `EMBEDDING__DIMENSIONS` from the environment when set; default remains 384. Enables alignment with server embedding dimension when using the same `.env`. See [configuration](docs/configuration.md).

### Documentation

- **Server LLM_INTERNAL** — The CML server supports optional `LLM_INTERNAL__*` for internal tasks. When configured, the server uses a separate model for chunking, entity/relation extraction, and consolidation. Helps accelerate bulk ingestion (e.g. evaluation). See [configuration](docs/configuration.md).
- **configuration.md** — Embedded configuration table documents that `dimensions` can be set via `EMBEDDING__DIMENSIONS` in `.env` (default 384). Added "Server-side feature flags and retrieval" subsection with link to main project Configuration Reference for `FEATURES__*` and `RETRIEVAL__*`. Added "LLM Internal (server-side)" subsection for `LLM_INTERNAL__*`.
- **api-reference.md** — Documented `user_timezone` on `read()` and `turn()` (optional IANA timezone for "today"/"yesterday" retrieval).
- **examples.md** — Mentioned `read(..., user_timezone=...)` and `turn(..., user_timezone=...)` for timezone-aware queries.
- **README.md** — Added one line about optional `user_timezone` on read/turn in the Memory API features table.
- **api-reference.md** — Documented `reconsolidate()` in admin methods; updated `get_jobs()` description to include reconsolidation job history.
- **get_jobs() docstrings** — Sync and async clients now document `job_type` as `"consolidate"`, `"forget"`, or `"reconsolidate"`.

## [1.1.0] - 2026-02-12

### Added

- **Dashboard admin methods** — 13 new admin methods on both sync and async clients:
  - `get_sessions()` — list active sessions from Redis with TTL and memory counts
  - `get_rate_limits()` — current rate-limit usage per API key
  - `get_request_stats()` — hourly request volume over the last N hours
  - `get_graph_stats()` — knowledge graph node/edge statistics from Neo4j
  - `explore_graph()` — explore entity neighborhood in the knowledge graph
  - `search_graph()` — search entities by name pattern
  - `get_config()` — read-only configuration snapshot (secrets masked)
  - `update_config()` — set runtime configuration overrides via Redis
  - `get_labile_status()` — reconsolidation / labile memory status per tenant
  - `test_retrieval()` — interactive retrieval test via dashboard API
  - `get_jobs()` — consolidation and forgetting job history
  - `bulk_memory_action()` — archive, silence, or delete memories in bulk
- All new methods are also available on `NamespacedClient` / `AsyncNamespacedClient`

## [1.0.11] - 2025-02-11

### Added

- **Eval mode for write** — `write()` and `remember()` now accept an optional `eval_mode: bool = False`. When `True`, the client sends the `X-Eval-Mode: true` header; the server (and embedded orchestrator) return `eval_outcome` (`"stored"` or `"skipped"`) and `eval_reason` in the response. Use this in benchmark or evaluation scripts to aggregate write-gate gating statistics. Available on sync, async, and embedded clients. `WriteResponse` includes optional `eval_outcome` and `eval_reason` fields.

## [1.0.10] - 2025-02-12

### Changed

- **delete_all** — The server now implements `DELETE /api/v1/memory/all`; `delete_all(confirm=True)` no longer returns 404 when using the admin API key.

## [1.0.9] - 2025-02-12

### Added

- **Optional timestamp parameter**
  - `write(timestamp=...)` and `turn(timestamp=...)` methods now accept optional `datetime` for event time
  - Enables temporal fidelity for historical data replay (e.g., benchmark evaluation)
  - Available in sync, async, and embedded clients
  - Defaults to server-side "now" if not provided

### Changed

- **Configuration and examples:** No hardcoded API URLs or model names. Set `CML_BASE_URL`, `CML_API_KEY`, and (for OpenAI helper and chat examples) `OPENAI_MODEL` or `LLM__MODEL` in `.env`. Embedded config reads `LLM__MODEL`, `EMBEDDING__MODEL`, `LLM__BASE_URL`, `EMBEDDING__BASE_URL` from env. See [Configuration](docs/configuration.md) and [.env.example](../../.env.example).

### Added (Previous Phases)

#### Phase 1: Project setup
- Initial project structure and build configuration (Hatchling, src layout)
- Package `cml` with sync and async client classes (`CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`)
- Development tooling: ruff, mypy, pytest, pre-commit, editorconfig
- CI workflows: py-cml-test (Python 3.11–3.13), py-cml-lint, py-cml-publish (on `py-cml-v*` tags)
- README, CONTRIBUTING, and CHANGELOG

#### Phase 2: Core client SDK
- **Configuration:** Pydantic `CMLConfig` with validation; loading from direct params, env vars (`CML_*`), and `.env` (python-dotenv)
- **Exceptions:** Full hierarchy — `CMLError` (with `status_code`, `response_body`), `AuthenticationError`, `AuthorizationError`, `NotFoundError`, `ValidationError`, `RateLimitError` (with `retry_after`), `ServerError`, `ConnectionError`, `TimeoutError`
- **Transport:** Sync `HTTPTransport` and async `AsyncHTTPTransport` (httpx), path prefix `/api/v1`, standard headers (API key, tenant ID, User-Agent), status-code mapping to exceptions
- **Retry:** Exponential backoff with jitter for 5xx, 429, connection, and timeout; `RateLimitError` respects `Retry-After` header; retry integrated in transport `request()`
- **Models:** Enums `MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`; request models (`WriteRequest`, `ReadRequest`, `TurnRequest`, `UpdateRequest`, `ForgetRequest`); response models (`HealthResponse`, `WriteResponse`, `ReadResponse`, `TurnResponse`, etc., `MemoryItem`)
- **Clients:** Context manager support (`with` / `async with`), `close()`, `health()` returning `HealthResponse`
- Unit tests for config, exceptions, retry, transport (mocked), and client health (29 tests)

#### Phase 3: Memory operations
- **Memory API:** `write`, `read`, `turn`, `update`, `forget`, `stats` on both sync and async clients
- **Sessions:** `create_session`, `get_session_context`; request/response models `CreateSessionRequest`, `SessionContextResponse`
- **Convenience:** `get_context` (read with format=llm_context), `remember` (alias for write), `search` (alias for read)
- **Admin:** `delete_all(confirm=True)` (requires confirm; server route may be added later)
- **Validation:** `forget()` requires at least one of `memory_ids`, `query`, or `before`; docstrings with Args, Returns, Raises
- Unit tests for memory operations (mocked transport): write/read responses, forget/delete_all validation, get_context, remember/search delegation

#### Phase 4: Embedded mode
- **EmbeddedCognitiveMemoryLayer:** In-process CML engine with same API as HTTP client (write, read, turn, update, forget, stats, get_context, remember, search, create_session, get_session_context, delete_all)
- **EmbeddedConfig:** Storage mode (lite/standard/full), database, embedding, and LLM config; lite mode uses SQLite + local embeddings
- **SQLite memory store:** `cml.storage.sqlite_store.SQLiteMemoryStore` implementing engine MemoryStoreBase; in-memory cosine similarity for vector search (~10k records)
- **Lite mode:** Zero-config `EmbeddedCognitiveMemoryLayer()` uses in-memory SQLite and sentence-transformers; optional `db_path` for persistence
- **Background workers:** Optional asyncio tasks for consolidation and forgetting when `auto_consolidate` / `auto_forget` are True
- **Export/import:** `cml.embedded_utils.export_memories_async`, `import_memories_async` (and sync wrappers) for migration between embedded and server
- **Parent engine:** HippocampalStore accepts MemoryStoreBase; MemoryOrchestrator.create_lite(episodic_store, embedding_client, llm_client); NoOpGraphStore and NoOpFactStore for lite
- Unit tests for embedded config and mocked orchestrator

#### Phase 5: Advanced features
- **Admin operations:** `consolidate(tenant_id=..., user_id=...)` and `run_forgetting(tenant_id=..., user_id=..., dry_run=..., max_memories=...)` (dashboard routes; require admin API key)
- **Batch operations:** `batch_write(items, session_id=..., namespace=...)` (sequential) and `batch_read(queries, max_results=..., format=...)` (concurrent on async, sequential on sync)
- **Tenant management:** `set_tenant(tenant_id)`, `tenant_id` property, `list_tenants()` (admin only)
- **Event log:** `get_events(limit=..., page=..., event_type=..., since=...)` (admin only)
- **Component health:** `component_health()` (admin only)
- **Namespace isolation:** `with_namespace(namespace)` returning `NamespacedClient` / `AsyncNamespacedClient` that inject namespace into write/update/batch_write
- **Memory iteration:** `iter_memories(memory_types=..., status=..., batch_size=...)` yielding `MemoryItem` with pagination (admin only)
- **OpenAI integration:** `cml.integrations.CMLOpenAIHelper(memory_client, openai_client, model=...)` with `chat(user_message, session_id=..., system_prompt=..., extra_messages=...)`; optional `MemoryProvider` protocol
- Unit tests for Phase 5 (mocked transport)

#### Phase 6: Developer experience
- **Structured errors:** CMLError and subclasses include optional `suggestion`, `request_id`; `_raise_for_status` passes actionable suggestions per status code
- **Logging:** `cml.utils.logging` with `configure_logging(level, handler)`, `_redact()`; DEBUG log for request/response timing in transport; DEBUG/WARNING in retry
- **Graceful degradation:** `read_safe(query, **kwargs)` on sync and async clients returns empty ReadResponse on ConnectionError/TimeoutError
- **TypedDict:** `ConsolidationResult`, `ForgettingResult` in models for admin return types
- **Response __str__:** ReadResponse, WriteResponse, StatsResponse have human-readable `__str__`
- **Serialization:** `CMLJSONEncoder`, `serialize_for_api()` in `cml.utils.serialization`
- **Session context manager:** `memory.session(name=..., ttl_hours=...)` (sync and async) yielding SessionScope / AsyncSessionScope with write, read, turn, remember
- **HTTP/2 and limits:** httpx Client/AsyncClient created with `http2=True` and `Limits(max_connections=100, ...)`
- **Deprecation:** `cml.utils.deprecation.deprecated(alternative, removal_version)` decorator
- **Thread safety:** Sync client uses `threading.RLock` in `set_tenant()`
- **Async loop check:** Async client stores creation event loop and raises RuntimeError if used in a different loop
- Unit tests for Phase 6 (exceptions, logging, read_safe, __str__, serialization, session, deprecation, thread safety, event loop)

#### Phase 8: Documentation and publishing
- **README:** PyPI and Python version badges, one-line tagline, Documentation links to getting-started, api-reference, configuration, examples
- **Docs:** getting-started.md, api-reference.md, configuration.md, examples.md in packages/py-cml/docs/
- **Examples:** quickstart.py, chat_with_memory.py, async_example.py, embedded_mode.py, agent_integration.py in examples/
- **GitHub:** Issue templates (bug_report, feature_request), pull_request_template with Summary, Changes, Testing, Documentation checklists
- **SECURITY.md:** Supported versions, report via GitHub Security Advisories
- **CONTRIBUTING:** Releasing py-cml section (version bump, tag py-cml-v*, PyPI publish); fork/venv in dev setup; PR checklist alignment
- Publish workflow (py-cml-publish.yml on py-cml-v* tag) already in place; no code changes

## [1.0.8] - 2025-02-11

### Changed

- Version bump for PyPI release.
