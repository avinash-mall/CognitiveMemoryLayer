# Running Tests

This document describes how to run the test suite for the Cognitive Memory Layer project.

## Prerequisites

- **Python 3.11+**
- Project dependencies installed (e.g. `pip install -e ".[dev,server]"` from repo root for server tests, or `pip install -e ".[dev,server,embedded,eval]"` for the full monorepo suite)

## Quick start

From the project root:

```bash
# Run all server tests (unit + integration + e2e)
pytest tests/unit tests/integration tests/e2e -v

# Short tracebacks
pytest tests/unit tests/integration tests/e2e -v --tb=short

# Run full server + SDK suite
pytest tests/unit tests/integration tests/e2e packages/py-cml/tests -v
```

## Test layout

| Directory           | Purpose |
|---------------------|--------|
| `tests/unit/`       | Unit tests (mocked dependencies; no DB required for most). See below for file names by domain. |
| `tests/integration/`| Integration tests (real app, Postgres; optional Neo4j/Redis). |
| `tests/e2e/`        | End-to-end API flow tests. |

Run `python scripts/update_readme_badges.py` from the repo root to refresh version and test-count badges in the READMEs after adding/removing tests.

### Unit test files (by domain)

| File | Domain |
|------|--------|
| `test_core_enums_schemas_config.py` | Core enums, schemas, config |
| `test_sensory_buffer_working_memory.py` | Sensory buffer, working memory, chunker |
| `test_hippocampal_write_gate_redactor.py` | Write gate, PII redactor |
| `test_embeddings_mock_client.py` | Mock embedding client |
| `test_neocortical_schemas.py` | Neocortical fact schemas, SchemaManager |
| `test_retrieval_classifier_planner_reranker.py` | Retrieval classifier, planner, reranker, packet builder |
| `test_reconsolidation_labile_conflict_belief.py` | Labile tracker, conflict detector, belief revision |
| `test_consolidation_triggers_clusterer_sampler.py` | Consolidation scheduler, clusterer, sampler |
| `test_forgetting_scorer_policy_interference.py` | Forgetting scorer, policy, interference |
| `test_celery_forgetting_task.py` | Celery forgetting task and beat schedule |
| `test_api_auth_schemas.py` | API auth config and request/response schemas |
| `test_api_routes.py` | Health and memory API routes |
| `test_api_request_logging_rate_limit.py` | Request logging and rate-limit middleware |
| `test_dashboard_routes.py` | Dashboard API routes (mocked DB) |
| `test_extraction_entity_relation_fact.py` | LLM fact extraction (`LLMFactExtractor`) |
| `test_unified_write_extractor.py` | Unified extractor: typed entities, relations, exclusion rules, graph sync |
| `test_orchestrator_seamless_provider.py` | Memory orchestrator and seamless provider |
| `test_chunker_semchunk.py` | Semchunk semantic chunker |
| `test_whole_brain_v3.py` | Whole-Brain v3.0 subsystems (Windowed consolidation, Hypergraph PPR, Time Cells, Cross-Encoder, DMN, Preplay, RPE) |
| `test_constraint_layer.py` | Constraint layer (extraction, retrieval, consolidation) |
| `test_v33_moltbook_suggestions.py` | `v3.3` epistemic/deontic compaction fidelity, scoped constraints, tombstone propagation, intent dedup, RPE anomaly lane, eviction receipts, quarantine, serve completeness & coverage (`19` tests) |
| `test_v33_round3_suggestions.py` | `v3.3` Round-3 audit-window attestation, swap-time anti-resurrection vs. deliberate revert, verification-pin expiry, path-enforced constraint gate, silence-inference decay, deontic inversion/hint audit, attempt-identity collisions, witness lineage echo/rule-of-three, coverage-gated destruction & claim addressability (`21` tests) |
| `test_v33_round4_suggestions.py` | `v3.4` (`Round-4`) `commit_status` simulated/expired intention quarantine, `supersession_key` caveat supersession, `expected_version` optimistic write CAS, `claim_polarity="negative"` + `search_radius` scoping, `attention_delta` heartbeat demotion, `is_correction` + `cost_anchor` preservation, `evidence_depth`/`ACK_ONLY`/`claim_volatility` decay, compaction anti-trust-laundering & value-distinctness guards, `arbitrate_register_vs_summary()`, and `prefix_stable=True` KV-stable packet assembly |
| `test_v33_round5_suggestions.py` | `v3.3` Round-5 (`57` graduated OpenClaw suggestions) export-borne tombstones & 2-pass non-resurrecting import (`cml.embedded_utils`), correction-first `_resolve_supersession_window` (`superseded_by_id`), `dropped_choice_sets` & `laundered_trace_to_result` compaction guards, `record_access` self-witnessing recency isolation + `last_eviction_ts`, and `WorkingMemoryManager.evict_records` + `deletion_ack` scoped acknowledgments (`23` tests) |
| `test_v33_round6_suggestions.py` | `v3.3` Round-6 (`63` graduated OpenClaw suggestions) typed-triple `scope:*` parallel / `axis:*` composing / `retirement:*` facts (`SemanticFactStore`, `SQLiteFactStore`), `promoted_scoped_overrides` & `resolve_scoped_binding` + parenthesized choice-sets, `enforce_slot_provenance` / `diff_slot_permissions` / `CMLOpenAIHelper` slot isolation, `:contra:` procedural contradiction-pair filing & `averaged_contradiction_pairs`, `compute_structural_precedence` (`precedence_drift`), and `correction_provenance` + `unaudited_stale` (`23` tests) |
| `test_v33_round7_suggestions.py` | `v3.3` Round-7 (`65` graduated OpenClaw suggestions) `ProceduralSkill` `origin_episode_ids` & `origin_unverified` tombstone demotion (`MemoryOrchestrator.forget` `procedural_rules` + `procedural_skills` ack, SQLite hydration, reinforcement non-clearing vs. re-derivation clearing) and `evaluate_compaction_fidelity()` `synthesized_collapsed_numbers` (`COLLAPSED_MEASUREMENT` / `per_source_measurement` spans) (`11` tests) |
| `test_v34_wave1_frontiers.py` | `v3.4+` Frontier Wave 1 (items `1..11`: per-route recall floors & canary probes, RFC-9111 freshness qualifiers, causal anchors, write-regrowth ledger, execution manifests, budgeted verification scheduler, version-pinned evidence pointers, evidence-span verification, clock provenance, generation-fenced consolidation, cohort aggregates; `44` tests) |
| `test_v34_wave2_frontiers.py` | `v3.4+` Frontier Wave 2 (items `12..22`: link-level provenance, commit-point invalidation fence, scope-bound aggregates, `OpFailureCode`, consolidation debt ledger, compaction & hold survival drills, guard telemetry, identity-drift telemetry, independence-gated quorum, recall receipt drift ledger; `44` tests) |
| `test_v34_wave3_frontiers.py` | `v3.4+` Frontier Wave 3 (items `23..33`: tombstone-guarded late replay, compaction-aware guard drill, lease-enforced worker write sink, intent-scoped write fencing, pipeline-version verdict expiry, downgrade-only trust floor, index drift attestation, executable falsifiers, shadow retrieval diff, premise ledger, atomic pair commit; `44` tests) |
| `test_v34_wave4_frontiers.py` | `v3.4+` Frontier Wave 4 (items `34..44`: prune-policy falsification ledger, correction-event substrate, continuity fabrication defense, rule-version ledger, caring-subject fidelity, reuse-horizon eviction triggers, selector receipts, topology-preserving serialization, obligation closure ledger, write-time witness tokens, pre-append privacy gate; `44` tests) |
| `test_v34_wave5_frontiers.py` | `v3.4+` Frontier Wave 5 (items `45..55`: disclosure-budget accounting, delete-ack generation barrier, receipt trust-boundary tags, stream liveness expiry, contradiction recurrence adjudication, format-version fencing, decoder-diversity integrity, ledger-recall divergence, coverage-declared proof events, reconciliation quarantine, dependency slice ledger; `44` tests) |
| `test_v34_wave6_frontiers.py` | `v3.4+` Frontier Wave 6 (items `56..66`: external anchor provenance, context bank rot audit, omission ledger, compacted run-log seek table, provenance-bound agreement memories, tail-weighted retention telemetry, condition-carrying read guards, appraisal-derived importance priors, strike-test provenance, condition re-attestation chains, zero-server `ModelSwapContinuityBenchmark`; `44` tests) |
| `test_v34_round8_consolidation.py` | `v3.4` Round-8 consolidation safeguards (`137` total graduated proposals: linear `O(N)` `IntentFidelityAuditor` / `IntentFidelityAnchor`, append-only `AsymmetricAuditBaseline` rewrite rejection, HMAC-SHA256 `CompactionProvenanceLedger` + `DropTombstone` + `filter_eligible_sources` receipt exemption; `18` tests) |
| `test_v34_round8_forgetting_hippocampal_eval.py` | `v3.4` Round-8 forgetting & hippocampal safeguards (`ExternalTombstoneJournal` + fail-closed `DataLifecycleRollbackCoordinator` / `StoreNotReconciledError` + custody-transfer quarantine, and `PositiveAttributionLedger` `ATTRIBUTION_*` positive statuses, `StampWindowDisagreement`, append-only overturns & suspect lineage propagation; `11` tests, paired with `9` SDK `PairedControlCalibrationHarness` tests in `packages/py-cml/tests/unit/test_paired_control_calibration.py`) |
| `test_subconscious_accumulator.py` | `v3.4` Continuous Subconscious `SubconsciousAccumulator`, `BoundaryDetector`, `DeliveryGate`, `FirstPersonCueFormatter`, `SubconsciousSession`, and `strip_recalled_tags` |
| `test_subconscious_config_contracts.py` | `v3.4` `SubconsciousSettings`, `FEATURES__SUBCONSCIOUS_RECALL_ENABLED`, and API/contract schema validation |
| `test_subconscious_hf_runtime.py` | `v3.4` White-box HF `HiddenStatePooler`, `HiddenToEmbeddingProjector`, `calibrate_both_projectors`, `stream_hf_subconscious`, `generate_hf_subconscious`, and `ActiveSteeringState.hot_swap` |
| `test_subconscious_streaming.py` | `v3.4` 3-tier `SubconsciousStreamOrchestrator` (`/memory/generate`, `/memory/generate/stream` SSE, Tier-2 `/v1/completions` pause-inject-resume, Tier-3 `side_channel_only`) |
| `test_deep_research_improvements.py` | Stable keys, batch embeddings, retrieval timeouts, write-time facts, BoundedStateMap |
| `test_consolidation_migrator_sampler.py` | Consolidation migrator and episode sampler |
| `test_storage_*.py`, `test_routes_helpers.py`, `test_forgetting_executor.py`, `test_timestamp_feature.py`, `test_core_exceptions.py` | Storage, routes, forgetting executor, utils, core |

### Integration test files (by domain)

| File | Domain |
|------|--------|
| `test_short_term_memory_flow.py` | Short-term memory ingest flow |
| `test_hippocampal_encode_flow.py` | Hippocampal encode and retrieval |
| `test_neocortical_store_flow.py` | Neocortical store operations |
| `test_fact_store_integration.py` | Fact store upsert, get, search |
| `test_retrieval_flow.py` | Full retrieval flow |
| `test_reconsolidation_flow.py` | Reconsolidation and correction flow |
| `test_consolidation_flow.py` | Consolidation flow |
| `test_forgetting_flow.py` | Forgetting decay flow |
| `test_forgetting_llm_compression.py` | LLM-based compression (optional, `@pytest.mark.requires_llm`) |
| `test_api_flow.py` | API health and auth flow |
| `test_api_ingestion.py` | Live API ingestion helper round-trip |
| `test_dashboard_flow.py` | Dashboard API with real DB |
| `test_memory_type_storage_retrieval.py` | Memory types round-trip |
| `test_workflow.py` | Live API write/read workflow |

Key test areas: `v3.4` Round-8 safeguards (`test_v34_round8_consolidation.py`, `test_v34_round8_forgetting_hippocampal_eval.py`, and `packages/py-cml/tests/unit/test_paired_control_calibration.py`, `38` tests covering `6` Round-8 safeguards), `v3.4+` Frontier Waves 1–6 (`test_v34_wave1_frontiers.py`..`test_v34_wave6_frontiers.py`, `264` tests covering `66` frontier safeguards), `v3.4` Continuous Subconscious Associative Recall (`test_subconscious_accumulator.py`, `test_subconscious_config_contracts.py`, `test_subconscious_hf_runtime.py`, `test_subconscious_streaming.py`, plus SDK parity suites `packages/py-cml/tests/unit/test_subconscious_sdk.py` and `packages/py-cml/tests/unit/test_v34_sdk_parity.py`), Whole-Brain v3.0 subsystems, `v3.3`–`v3.4` cognitive fidelity, provenance, Round-3, Round-4, Round-5, Round-6 & Round-7 safeguards (`test_v33_moltbook_suggestions.py`, `test_v33_round3_suggestions.py`, `test_v33_round4_suggestions.py`, `test_v33_round5_suggestions.py`, `test_v33_round6_suggestions.py`, `test_v33_round7_suggestions.py`), constraint layer, deep research improvements (stable keys, batch embeddings, write-time facts), unified write-path extraction (`UnifiedWritePathExtractor` in `test_unified_write_extractor.py`), and `cml.eval` harness coverage.

## Running subsets

```bash
# Unit tests only (fast; no services required for dashboard/API route tests)
pytest tests/unit -v

# Integration tests only (requires Postgres; some files also require a running API)
pytest tests/integration -v

# E2E tests only
pytest tests/e2e -v

# Dashboard tests only (unit + integration)
pytest tests/unit/test_dashboard_routes.py tests/integration/test_dashboard_flow.py -v

# By keyword (e.g. "dashboard")
pytest -v -k dashboard
```

## Integration tests and services

Integration tests use the real FastAPI app and expect a database (and optionally Neo4j/Redis):

1. **Use env DB (recommended for local/CI)**  
   Set `USE_ENV_DB=1` and provide URLs, e.g.:

   ```bash
   export USE_ENV_DB=1
   export DATABASE__POSTGRES_URL=postgresql+asyncpg://user:pass@localhost:5432/memory
   # Optional:
   export DATABASE__NEO4J_URL=bolt://localhost:7687
   export DATABASE__REDIS_URL=redis://localhost:6379
   alembic upgrade head
   pytest tests/integration -v
   ```

2. **Docker Compose**  
   Start Postgres (and other services) with `docker compose -f docker/docker-compose.yml up -d`, then set the same env vars and run migrations before `pytest tests/integration`.

3. **Testcontainers**  
   If `testcontainers` is installed and Docker is available, integration tests can start Postgres/Neo4j containers automatically when `USE_ENV_DB` and `DATABASE__POSTGRES_URL` are not set.

### Live API integration tests

`tests/integration/test_api_ingestion.py` and `tests/integration/test_workflow.py` talk to a running CML API over HTTP. They use `CML_TEST_URL` / `CML_TEST_API_KEY` when set, otherwise `CML_BASE_URL` / `CML_API_KEY`, and create isolated tenant/session ids with fixture-managed cleanup.

## Coverage

```bash
# Coverage report in terminal
pytest tests --cov=src --cov-report=term-missing

# Coverage report as HTML (open htmlcov/index.html)
pytest tests --cov=src --cov-report=html

# XML (for CI/Codecov)
pytest tests --cov=src --cov-report=xml
```

## Dashboard tests

- **Unit** (`tests/unit/test_dashboard_routes.py`): Auth (401 without key, 403 without admin key) and response shape with a **mocked** DB. No Postgres/Redis/Neo4j needed.
- **Integration** (`tests/integration/test_dashboard_flow.py`): Full dashboard API with admin key and **real** app state (DB from app lifespan). Requires Postgres (and env or testcontainers as above).

```bash
# Dashboard unit only (no services)
pytest tests/unit/test_dashboard_routes.py -v

# Dashboard integration (with DB)
USE_ENV_DB=1 DATABASE__POSTGRES_URL=... pytest tests/integration/test_dashboard_flow.py -v
```

## Configuration

- **Pytest config:** `pyproject.toml` under `[tool.pytest.ini_options]` (e.g. `testpaths = ["tests"]`, `asyncio_mode = "auto"`).

### Environment and `.env`

Tests read **all** configuration from the project root **`.env`** (loaded via `conftest.py`). There are no hardcoded fallbacks for URLs, API keys, or embedding dimensions.

| Purpose | Variables (set in `.env`) |
|--------|---------------------------|
| **Auth** | `AUTH__API_KEY` (server), `AUTH__ADMIN_API_KEY` (dashboard). For py-cml/examples set `CML_API_KEY` (use same value as `AUTH__API_KEY` for local dev, e.g. `test-key`) |
| **Database** | `DATABASE__POSTGRES_URL`, `DATABASE__NEO4J_URL`, `DATABASE__REDIS_URL` (for integration tests) |
| **Embedding** | `EMBEDDING_INTERNAL__DIMENSIONS`, `EMBEDDING_INTERNAL__PROVIDER`, `EMBEDDING_INTERNAL__MODEL`, etc. |

- **Embedding dimensions:** The DB vector column is created from `EMBEDDING_INTERNAL__DIMENSIONS` at migration time. Server and tests must use the **same** value (from `.env`). If you see "expected N dimensions, not M", ensure `.env` has the correct `EMBEDDING_INTERNAL__DIMENSIONS` and run `docker compose -f docker/docker-compose.yml down -v` before re-running migrations and tests.
- **Offline fallback:** If `EMBEDDING_INTERNAL__PROVIDER=openai` is set without an API key, CML automatically uses deterministic mock embeddings for local/offline runs.
- **Docker:** The `app` and `api` services use `env_file: ../.env`, so migrations and tests in Docker use the same embedding dimensions/config as `.env`.

### py-cml tests (host)

- **Integration/e2e:** Require the CML API to be running. Set `CML_API_KEY` and `CML_BASE_URL` in repo root `.env` (use same value as server `AUTH__API_KEY`, e.g. `test-key`). Tests use `CML_TEST_URL` / `CML_TEST_API_KEY` when set, else `CML_BASE_URL` / `CML_API_KEY`. To run the API with test keys without editing `.env`, use: `docker compose -f docker/docker-compose.yml -f docker/docker-compose.test-key.yml up -d api` (see `docker/docker-compose.test-key.yml`).
- **Rate-limit note:** `/api/v1/health` and requests using local `test-key` are exempt from throttling to avoid false failures during integration/e2e test bursts.
- **Embedded tests:** Require `pip install -e ".[dev,embedded]"` from the repo root so `aiosqlite` and embedded dependencies are available. Embedded config reads `EMBEDDING_INTERNAL__DIMENSIONS` (and other `EMBEDDING_INTERNAL__*` / `LLM_INTERNAL__*` vars) from `.env` when not set in code.

### Optional LLM/embedding tests (skip when unavailable)

- **Server:** `tests/integration/test_forgetting_llm_compression.py` uses the configured LLM for compression. These tests **skip** (instead of fail) when the LLM is not configured, unreachable, or rate-limited (e.g. 429). Marker: `@pytest.mark.requires_llm`. Run only these when a reachable LLM is available: `pytest -m requires_llm tests/integration/test_forgetting_llm_compression.py -v`.
- **py-cml embedded:** `packages/py-cml/tests/embedded/test_lite_mode.py` write/read tests **skip** when the embedding model is unavailable (e.g. sentence-transformers load failure, API/rate-limit errors).

## Skipped tests

Some tests skip when dependencies or services are unavailable. Summary:

| Location | Cause of skip | Fix to run |
|----------|---------------|------------|
| `tests/unit/test_celery_forgetting_task.py` | Celery not installed | `pip install celery` |
| `packages/py-cml/tests/e2e/test_migration.py` | Embedded embedding unavailable | Working embedded embedding (model/API) |
| `packages/py-cml/tests/e2e/conftest.py`, `packages/py-cml/tests/integration/conftest.py` | CML server not reachable | Start CML API; set `CML_BASE_URL` (and auth) |
| `packages/py-cml/tests/integration/test_*` (write/read) | Server stored no chunks or read returned 0 | CML API running with embedding/write-gate |
| `packages/py-cml/tests/embedded/test_*` | Embedding/LLM unavailable in embedded | Install `.[embedded]` and have embedding model/API available |

See the Skipped tests table above for a summary.

## CI

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs lint and then tests with Postgres, Neo4j, and Redis services, migrations, and coverage. Local runs can mirror that by using the same env vars and `pytest tests -v --tb=short --cov=src`.
