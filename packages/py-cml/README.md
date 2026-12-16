# cognitive-memory-layer

**Python SDK for the Cognitive Memory Layer** — neuro-inspired memory for AI applications. Store, retrieve, and reason over memories with sync/async clients or an in-process embedded engine.

The Cognitive Memory Layer (CML) gives LLMs a neuro-inspired memory system: episodic and semantic storage, consolidation, and active forgetting. It fits into agents, RAG pipelines, and personalized apps as a persistent, queryable memory backend. This SDK provides sync and async HTTP clients for a CML server, plus an optional in-process embedded engine (lite mode: SQLite and local embeddings, no server). You get write/read/turn, sessions, admin and batch operations, and a helper for OpenAI chat.

**Who it's for:** Developers building AI applications that need persistent, queryable memory — chatbots, agents, evaluation pipelines, and personalized assistants.

**What you can do:**

- Power agent loops with retrieved context and store observations in memory.
- Add memory to RAG pipelines so retrieval is informed by prior interactions.
- Personalize by user or session with namespaces and session-scoped context.
- Run benchmarks with eval mode and temporal fidelity (historical timestamps). For bulk evaluation, the server supports `LLM_INTERNAL__*` and `cml-eval` supports `--ingestion-workers`; see [configuration](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/configuration.md).
- Run embedded without a server for development, demos, or single-machine apps.

[![PyPI](https://img.shields.io/pypi/v/cognitive-memory-layer)](https://pypi.org/project/cognitive-memory-layer/)
[![Python](https://img.shields.io/pypi/pyversions/cognitive-memory-layer)](https://pypi.org/project/cognitive-memory-layer/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Tests](https://img.shields.io/badge/Tests-338-brightgreen?logo=pytest)](https://github.com/avinash-mall/CognitiveMemoryLayer/tree/main/packages/py-cml/tests)
[![Version](https://img.shields.io/badge/version-3.4.0-blue)](https://github.com/avinash-mall/CognitiveMemoryLayer)

**What's new (3.4.0 — Continuous Subconscious Associative Recall, Full Dashboard/Workbench Parity, Epistemic Fidelity & 4-Depth ActiveCML):**
- **Continuous Subconscious Associative Recall (`generate`, `generate_stream`, `calibrate_intrinsic`):** `generate()` and `generate_stream()` enable `subconscious=True` by default, decoupling token decoding from background clause-window / hidden-state resonance probing and mid-stream cue/KV injection (`SubconsciousRecallItem`, `res.subconscious_recalls`, `res.stream_interrupts`; opt out with `subconscious=False`). `calibrate_intrinsic(..., calibrate_reverse_projector=True)` calibrates dual forward + reverse `CrossSpaceProjector` mappings, while `CMLIntrinsicClient` / `AsyncCMLIntrinsicClient` add `chat_subconscious()`, `stream_subconscious()`, and `chat_hf_subconscious()`. Real-model A/B evaluation lifted 2-hop multi-hop chains from **`40% -> 100%`** (`qwen4-35b-a3b`) and delivered **`100%` Recall@5** at **`0.249 ms`** zero-embedder hidden-state projection on white-box `Qwen/Qwen2.5-0.5B-Instruct`.
- **Full Dashboard & Workbench SDK Parity:** Added **17 new admin/workbench methods** (`dashboard_memory_lineage`, `dashboard_fact_detail`, `dashboard_fact_evidence`, `dashboard_export_facts`, `explain_retrieval`, `simulate_write`, `preview_forgetting`, `get_reconsolidation_sessions`, `dashboard_quality_overview`, `dashboard_ops_metrics`, `dashboard_evaluation_summary`, `get_job`, `get_consolidation_runs`, `get_reconsolidation_runs`, `admin_consolidate_windowed`, `admin_simulate`, `admin_feedback`) across `CognitiveMemoryLayer` and `AsyncCognitiveMemoryLayer`, backed by **28 shared contract models** relocated to `cml_contracts`.
- **Top-Level `cml` Exports & `EmbeddedConfig` Ergonomics:** Exported `IntrinsicGenerateRequest`, `IntrinsicGenerateResponse`, `IntrinsicCalibrateRequest`, `IntrinsicCalibrateResponse`, `SubconsciousRecallItem`, `ForgetResponse`, `UpdateResponse`, `StatsResponse`, `MemoryItem`, `SessionResponse`, and `SessionContextResponse` directly from `cml`, and added convenience `EmbeddedConfig(db_path=..., embedding_provider=...)` construction.
- **Epistemic & Deontic Compaction Fidelity, Provenance Arbitration, CAS, Supersession, Prefix Stability & `v3.4+` Frontier / Round-8 Safeguards (`137` Graduated OpenClaw Proposals: `65` Rounds 1–7 + `66` Frontier Waves 1–6 + `6` Round 8):** Pure-CPU (`<0.03ms`) protection of negations, hedges, holds, obligations, `modality_inversions` (`INVERTED`), `modality_hardening` (`HARDENED`), `dropped_choice_sets` including parenthesized comma-enumerations (`COMPRESSED`), `laundered_trace_to_result` (`LAUNDERED_TRACE`), `synthesized_collapsed_numbers` (`COLLAPSED_MEASUREMENT` per-source measurement spans), `promoted_scoped_overrides` (`SCOPE_PROMOTED`) + `resolve_scoped_binding()`, `averaged_contradiction_pairs` (`AVERAGED_CONTRADICTION`) + `:contra:` procedural pairs & `origin_episode_ids`/`origin_unverified` tombstone demotion (`procedural_rules`), `dropped_search_radius`, `conflated_parameters` (`CONFLATED`), `cost_anchors`, `claim_pointers` + `source_content_hashes`, `SQLiteFactStore` `scope:*` parallel / `axis:*` composing / `retirement:*` triples, `InvalidationFence` commit-point fencing, `OpFailureCode` / `classify_failure_code` (`cml.failure_codes`), zero-server `ModelSwapContinuityBenchmark` & `PairedControlCalibrationHarness` (`cml.eval`), Round-8 `IntentFidelityAuditor`, `AsymmetricAuditBaseline`, `CompactionProvenanceLedger`, `DataLifecycleRollbackCoordinator` / `ExternalTombstoneJournal`, `PositiveAttributionLedger`, `enforce_slot_provenance` / `diff_slot_permissions` (`cml.integrations.slot_provenance`), `compute_structural_precedence()` (`precedence_drift`), `correction_provenance` + `unaudited_stale`, `expected_version` atomic CAS (`:version_conflict:`), `supersession_key` caveat archiving, correction-first `superseded_by_id` retrieval windowing, `swap_clause` anti-resurrection quarantine (`write_intent="revert"`), `(logical_id, attempt_id)` isolation, 2-pass export/import tombstones (`export_memories` / `import_memories`), `record_access=False` / non-witnessing `include_pending=True` reads, `WorkingMemoryManager.evict_records()` + `deletion_ack`, `completeness_manifest`, `to_llm_context(..., prefix_stable=True)`, and coverage-gated forgetting (**`58 / 58` (`1.0000`)** across all 12 paired A/B tracks in `evaluation/results/v34_round8_2026-12-15_ab_summary.json`).

```python
import asyncio
from cml import AsyncCognitiveMemoryLayer, CognitiveMemoryLayer, EmbeddedCognitiveMemoryLayer, EmbeddedConfig

# 1. Sync generation with Continuous Subconscious Associative Recall (active by default)
with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    res = memory.generate(
        "Which database shard handles my EU billing project?",
        target_model="qwen4-35b-a3b",  # subconscious=True by default; pass subconscious=False to disable
    )
    print(res.text, res.stream_interrupts, len(res.subconscious_recalls))

# 2. Async streaming (thinking / token / subconscious_recall / summary) + dual calibration
async def main():
    async with AsyncCognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
        cal = await memory.calibrate_intrinsic("Qwen/Qwen2.5-0.5B-Instruct", calibrate_reverse_projector=True)
        print(cal.layers_calibrated, cal.reverse_projector_calibrated)

        async for event in memory.generate_stream("Summarize my migration constraints.", target_model="qwen4-35b-a3b"):
            if event.get("event") in ("thinking", "token"):
                print(event.get("text", ""), end="", flush=True)
            elif event.get("event") == "subconscious_recall":
                print(f"\n[recalled: {event.get('formatted_cue')}]")
            elif event.get("event") == "summary":
                print(f"\nDone ({event.get('stream_interrupts', 0)} interrupts)")

    # 3. Embedded in-process mode with EmbeddedConfig convenience kwargs
    cfg = EmbeddedConfig(db_path="./my_memories.db", embedding_provider="local")
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as embedded:
        emb_res = await embedded.generate("What dietary rules apply to Alex?", target_model="qwen4-35b-a3b")
        print(emb_res.text, emb_res.subconscious_recalls)

asyncio.run(main())
```

**Previous (3.3.0 / 3.2.0):** `include_pending` pre-resolution quarantine, scope-keyed constraints, `write_intent` episodic lineage, derived tombstone propagation, `72.16%` LoCoMo-Plus, `61.86%` LongMemEval-V2 (`58.26` LAFS), `fast_mode=True` `211ms` median reads, Multiple Trace Theory, `BA10` goal indexing, `ProceduralSkill` compilation, and `ReadResponse` metacognitive properties. See [CHANGELOG](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/CHANGELOG.md).

---

## Installation

```bash
pip install "cognitive-memory-layer>=3.4.0"
```

**Embedded mode** (run the full CML Whole-Brain engine in-process over a single SQLite file + FTS5, no server required — includes episodic vectors, sparse BM25, semantic facts, entity graph, cortical hypergraph PPR, DMN self-profiles, and procedural skills). Best for development, local agents, edge apps, or single-machine deployments. Embedded mode uses the in-repo CML engine and currently requires installing from a monorepo checkout:

```bash
git clone https://github.com/avinash-mall/CognitiveMemoryLayer.git
cd CognitiveMemoryLayer
pip install -e ".[embedded]"
```

From the monorepo, the server and SDK are built from the **repository root** (single `pyproject.toml`). Install in editable mode with optional extras:

```bash
# From repo root: install SDK only
pip install -e .

# From repo root: install server + SDK
pip install -e ".[server,dev]"

# From repo root: install SDK with embedded mode (in-process engine)
pip install -e ".[embedded]"
```

---

## Quick start

**Sync client** — Connect to a CML server, write a memory, read by query, and run a turn with a session; use `result.context` for LLM injection and `result.memories` (or `result.constraints` when the server returns them) for structured access.

```python
from cml import CognitiveMemoryLayer

with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    memory.write("User prefers vegetarian food.")
    result = memory.read("What does the user eat?")
    print(result.context)  # Formatted for LLM injection
    for m in result.memories:
        print(m.text, m.relevance)
    turn = memory.turn(user_message="What should I eat tonight?", session_id="session-001")
    print(turn.memory_context)
```

**Async client** — Same flow as sync; use `async with` and `await` for all operations.

```python
import asyncio
from cml import AsyncCognitiveMemoryLayer

async def main():
    async with AsyncCognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
        await memory.write("User prefers dark mode.")
        result = await memory.read("user preferences")
        print(result.context)

asyncio.run(main())
```

**Embedded mode** — No server: SQLite plus local embeddings (lite mode). Use `db_path` for persistence.

```python
import asyncio
from cml import EmbeddedCognitiveMemoryLayer

async def main():
    async with EmbeddedCognitiveMemoryLayer() as memory:
        await memory.write("User prefers vegetarian food.")
        result = await memory.read("dietary preferences")
        print(result.context)

asyncio.run(main())
# Persistent: EmbeddedCognitiveMemoryLayer(db_path="./my_memories.db")
```

**Get context for injection** — Use `get_context(query)` when you only need a formatted string for the LLM:

```python
with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    context = memory.get_context("user preferences")
    # Inject context into your system prompt or RAG pipeline
```

**Session-scoped flow** — Use `memory.session(name="...")` to scope writes and reads to a session:

```python
with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    with memory.session(name="session-001") as session:
        session.write("User asked about Italian food.")
        session.read("What did I ask earlier?")
        session.turn(user_message="Any good places nearby?", assistant_response="...")
```

`SessionScope.write()`/`AsyncSessionScope.write()` call `/session/{session_id}/write`, and `SessionScope.read()`/`AsyncSessionScope.read()` call `/session/{session_id}/read`, so session wrappers stay path-scoped on both write and read.

**Whole-Brain v3.4 operations** — Server-side batch ingestion (`write_batch`), Windowed consolidation (including `procedural_skills` compilation), Dopaminergic RPE + Procedural Skill learning, Hippocampal Forward Preplay simulation, low-latency `fast_mode=True` reads, Continuous Subconscious Associative Recall (`generate`, `generate_stream`, `calibrate_intrinsic`), and Perirhinal multimodal attachments work identically on sync, async, and embedded clients:

```python
with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    # Perirhinal multimodal sensory engram on write
    memory.write(
        "Met Alex at the robotics lab whiteboard.",
        media=[{"url": "https://example.com/whiteboard.png", "caption": "Sprint 4 architecture diagram"}],
    )

    # Windowed Micro-Sleep Consolidation (Hyperedges, Proustian Cues, Conway Gists, DMN Profile, Procedural Skills)
    summary = memory.consolidate_windowed(max_episodes=500)
    print(summary.episodes_consolidated, summary.procedural_skills)

    # Hippocampal Forward Preplay / Counterfactual Simulation before acting
    sim = memory.simulate("Book a shellfish tasting menu for Alex's birthday")
    print(sim.compatible, sim.risk_score, sim.violated_constraints)

    # VTA Dopaminergic RPE & Basal Ganglia Procedural Skill learning
    fb = memory.feedback(
        outcome_reward=1.0,
        query="deploy production service",
        preferred_steps=["Run alembic upgrade head", "Verify /api/v1/health", "Switch traffic"],
    )
```

**More usage:** Timezone-aware retrieval with `read(..., user_timezone="America/New_York")` or `turn(..., user_timezone="America/New_York")`. Batch operations: `write_batch([WriteBatchTurn(content="..."), ...])` (`>300 turns/s` server-side System-1 encoding with automatic 500-turn chunking), `batch_write([{"content": "..."}, ...])` (sequential compatibility), and `batch_read(["query1", "query2"])` for multiple reads.

### Default Mode Network (Idle Mind-Wandering, Homeostatic Drives & Proactive Outreach)

During tenant and host idle periods, the Default Mode Network (DMN) tracks internal allostatic state (`dmn_drives()`), runs targeted homeostatic reflexes or opportunistic 3-stage REM consolidation, bipartite cross-temporal mind-wandering, prospective trigger arming, `SynapticKVManager` prefix pre-warming on `goal_preparation`, continuous `social_inhibition` outreach gating, and evidence-pinned forgetting — queueing proactive outreach alerts you can inspect, stream, and acknowledge across sync, async, and embedded clients (in embedded mode, `SQLiteMemoryStore` automatically initializes the `dmn_drives` table in SQLite WAL mode with zero external database dependencies, analytical lazy drive drift with `0` idle write churn, and two-tier `auto_dmn` scheduling: `drive_min_quiet_seconds = 30.0` for homeostatic reflexes vs `dmn_idle_quiet_seconds = 300.0` for full bipartite mind-wandering):

```python
import asyncio
from cml import AsyncCognitiveMemoryLayer, CognitiveMemoryLayer, EmbeddedCognitiveMemoryLayer, EmbeddedConfig

# 1. Sync HTTP client: inspect homeostatic drives, trigger an effector cycle, stream SSE, and acknowledge
with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    drives = memory.dmn_drives()
    status = memory.dmn_status()
    run = memory.dmn_run(force=True, max_pairs=6, effector="auto")
    print(drives.dominant_drive, drives.recommended_effector, run.selected_effector)
    print(status.state, run.insights_created, run.prospective_triggers_armed)

    outreach = memory.dmn_outreach(status="pending", limit=10)
    for item in memory.dmn_outreach_stream(include_pending=True, max_events=1):
        print(item.urgency, item.title, item.message)
        memory.dmn_ack_outreach(item.id, action="ack", feedback_note="surfaced to user")

# 2. Async HTTP client & EmbeddedCognitiveMemoryLayer with automatic idle DMN & homeostatic drives
async def run_dmn():
    async with AsyncCognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
        drives = await memory.dmn_drives()
        res = await memory.dmn_run(force=True, effector="auto")
        print(drives.above_threshold, res.selected_effector, res.kv_prefixes_warmed)
        async for ev in memory.dmn_outreach_stream(max_events=1):
            await memory.dmn_ack_outreach(ev.id, action="snooze", snooze_seconds=3600)

    cfg = EmbeddedConfig(
        db_path="./my_memories.db",
        embedding_provider="local",
        auto_dmn=True,
        dmn_idle_quiet_seconds=60.0,
    )
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as embedded:
        emb_drives = await embedded.dmn_drives()
        emb_status = await embedded.dmn_status()
        emb_run = await embedded.dmn_run(force=True, effector="auto")
        print(emb_drives.dominant_drive, emb_status.scheduler_running, emb_run.selected_effector, emb_run.outreach_queued)

asyncio.run(run_dmn())
```

---

## Configuration

**Client:** Environment variables (use `.env` or set directly): `CML_API_KEY`, `CML_BASE_URL`, `CML_TENANT_ID`, `CML_TIMEOUT`, `CML_MAX_RETRIES`, `CML_ADMIN_API_KEY`, `CML_VERIFY_SSL`. Use `CMLConfig` for validated, reusable config. See [Configuration](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/configuration.md).

**Constructor:**

```python
memory = CognitiveMemoryLayer(
    api_key="sk-...",
    base_url="http://localhost:8000",
    tenant_id="my-tenant",
)
```

Or pass a config object: `from cml import CMLConfig` then `CognitiveMemoryLayer(config=config)`.

**Embedded:** Use `EmbeddedConfig` (or constructor args, including convenience `EmbeddedConfig(db_path="./my_memories.db", embedding_provider="local")`). Options: `storage_mode` (`lite` | `standard` | `full`; only `lite` is implemented), `tenant_id`, `database`, `embedding`, `llm`, `auto_consolidate`, `auto_forget`, `auto_dmn`, `dmn_idle_quiet_seconds`. Embedding and LLM are read from `.env` when not set: `EMBEDDING_INTERNAL__PROVIDER`, `EMBEDDING_INTERNAL__MODEL`, `EMBEDDING_INTERNAL__DIMENSIONS` (default `768`), `EMBEDDING_INTERNAL__BASE_URL`, `LLM_INTERNAL__PROVIDER`, `LLM_INTERNAL__MODEL`, `LLM_INTERNAL__BASE_URL`, `LLM_INTERNAL__API_KEY`, `LLM_INTERNAL__EXTRA_BODY`. Lite mode uses SQLite (WAL mode) + FTS5 + local embeddings; pass `db_path` for a persistent database. Full details in [Configuration](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/configuration.md).

---

## Features

| Mode | Description |
|------|-------------|
| **Client** | Sync and async HTTP clients for a running CML server; context managers |
| **Embedded** | In-process Whole-Brain engine (SQLite + FTS5 + local embeddings + `SQLiteFactStore`/`SQLiteGraphStore`/Hypergraph PPR + bi-temporal backfill + AGM belief revision); no server. Embedded `read()`, `generate()`, `generate_stream()`, and `calibrate_intrinsic()` forward `memory_types`, `namespace`, `since`, `until`, `fast_mode`, `target_model`, `include_pending`, and `subconscious` options with `exclude_expired=True` enforcement, `write_intent` dedup lineage, derived tombstone propagation on `forget()`/`update(feedback="incorrect")`, conditional scope constraints, and epistemic compaction fidelity. |

**Memory API:** `write`, `write_batch`, `read`, `read_stream`, `read_safe`, `turn`, `update`, `forget`, `consolidate_windowed`, `feedback`, `simulate`, `generate`, `generate_stream`, `calibrate_intrinsic`, `verify_steering`, `dmn_status`, `dmn_drives`, `dmn_run`, `dmn_outreach`, `dmn_ack_outreach`, `dmn_outreach_stream`, `stats`, `get_context`, `create_session`, `get_session_context`, `delete_all`, `remember` (alias for write), `search` (alias for read), `health`. Options: `subconscious=True` (default) on `generate()` and `generate_stream()` (with `subconscious_mode`, `listener_mode`, `refractory_tokens`, `firing_threshold`, `max_injections`, `strip_recall_tags`, or `subconscious=False` to disable); `calibrate_reverse_projector=True` on `calibrate_intrinsic()`; `fast_mode=True` on `read()`, `get_context()`, `search()`, `batch_read()`, and `SessionScope.read()` for low-latency retrieval (`211ms` median); `include_pending=True` on `read()`, `read_safe()`, `read_stream()`, and `SessionScope.read()` to include quarantined `epistemic_state="pending"` records; `user_timezone` on `read()`, `get_context()`, `search()`, and `turn()` for timezone-aware "today"/"yesterday"; `namespace` on `write()`, `write_batch()`, `read()`, `read_stream()`, `get_context()`, `search()`, `consolidate_windowed()`, `generate()`, `generate_stream()`, `verify_steering()`, `dmn_drives()`, `dmn_run()`, `dmn_outreach()`, and `dmn_outreach_stream()`; `effector` (`DMNEffectorKind`: `"auto"`, `"sleep_consolidation"`, `"epistemic_verification"`, `"goal_preparation"`, `"full_rem_cycle"`) on `dmn_run()`; `timestamp` on `write()`, `turn()`, and `remember()` for event time; `eval_mode` on `write()`, `write_batch()`, and `remember()` for benchmark auditing; `media` on `write()` for Perirhinal multimodal attachments. Write supports `context_tags`, `session_id`, `memory_type` (including `MemoryType.STATE_TRANSITION` and `MemoryType.GOTCHA`), `namespace`, `metadata` (including `write_intent`, `epistemic_state`, `source_trust`, and `anomaly_flag`), `agent_id`, `media`. Read supports `memory_types`, `namespace`, `since`, `until`, `fast_mode`, `include_pending`, `response_format` (`packet` | `list` | `llm_context`). `forget()` and `update(feedback="incorrect")` automatically propagate tombstones to derived chapter gists, Proustian cues, prospective indexes, and semantic facts.

**Response shape:** `ReadResponse` has `memories`, `facts`, `preferences`, `episodes`, `constraints`, `warnings`, `open_questions`, `sufficiency`, `retrieval_meta`, `intrinsic_injection` (ActiveCML payload), `reality_monitoring` (CA1 source verification payload), `procedural_skills` (Basal Ganglia skill cues), `dmn_self_profiles` (Conway Tier-3 DMN cues), `preplay_alerts` (Hippocampal Forward Preplay alerts), `working_memory` (executive working-memory slice from `retrieval_meta`), `state_transitions` (`MemoryType.STATE_TRANSITION` memories), `gotchas` (`MemoryType.GOTCHA` memories), `format_invariant_constraints(header=...)` (structured `[Causal]`/`[State]`/`[Goal]`/`[Value]`/`[Policy]`/`[Gotcha]` system-prompt block), and `context` (formatted string for LLM injection). `IntrinsicGenerateResponse` returns `text`, `target_model`, `provider_used`, `memories_retrieved`, `selected_depths`, `applied_mechanisms`, `intrinsic_injection`, `elapsed_ms`, `subconscious_recalls` (`list[SubconsciousRecallItem]`), `internal_context_text`, and `stream_interrupts`. `WindowConsolidateResponse` returns `windows_processed`, `episodes_consolidated`, `facts_stored`, `hyperedges_stored`, `proustian_pointers_stored`, `chapters_stored`, `dmn_profiles_updated`, and `procedural_skills`.

**Server compatibility:** The server supports `delete_all` (admin API key), read filters (`namespace`, `memory_types`, `since`, `until`) and `user_timezone`, response formats, write `metadata`, `memory_type`, and `media`, Whole-Brain endpoints (`write_batch`, `consolidate_windowed`, `feedback`, `simulate`), Default Mode Network endpoints (`/memory/dmn/status`, `/memory/dmn/run`, `/memory/dmn/outreach`, `/memory/dmn/outreach/{id}/ack`, `/memory/dmn/outreach/stream`, plus `dmn_drives()` and `dmn_run(..., effector=...)` homeostatic drive telemetry), ActiveCML + Continuous Subconscious Associative Recall endpoints (`/memory/generate`, `/memory/generate/stream`, `/memory/intrinsic/calibrate`, `/memory/verify_steering`), full dashboard/workbench endpoints, and session-scoped context. LLM-based extraction and consolidation are controlled by `FEATURES__USE_LLM_ENABLED`; see [Usage Documentation](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/docs/usage.md).

**Session and namespace:** `memory.session(name=...)` (`SessionScope`/`AsyncSessionScope`) scopes writes/batch writes/reads/turns to a session via session-scoped routes. `with_namespace(namespace)` returns a `NamespacedClient` (and async `AsyncNamespacedClient`) that automatically injects `namespace` into `write`, `write_batch`, `batch_write`, `update`, `read`, `read_stream`, `get_context`, `search`, `consolidate_windowed`, `generate`, `generate_stream`, `verify_steering`, `dmn_drives`, `dmn_run`, `dmn_outreach`, and `dmn_outreach_stream`, and forwards `user_timezone`/`timestamp` on read/turn helpers.

**Admin & batch:** `write_batch` (high-throughput `POST /memory/write_batch` with automatic 500-turn chunking), `batch_write` (sequential compatibility), `batch_read`, `consolidate`, `run_forgetting`, `reconsolidate`, `admin_consolidate`, `admin_forget`, `admin_consolidate_windowed`, `admin_simulate`, `admin_feedback`, `with_namespace`, `iter_memories`, `list_tenants`, `component_health`. Dashboard & workbench admin (require `CML_ADMIN_API_KEY`): `dashboard_overview`, `dashboard_intrinsic_overview`, `dashboard_memories`, `dashboard_memory_detail`, `dashboard_memory_lineage`, `dashboard_facts`, `dashboard_fact_detail`, `dashboard_fact_evidence`, `dashboard_invalidate_fact`, `dashboard_export_memories`, `dashboard_export_facts`, `dashboard_timeline`, `dashboard_quality_overview`, `dashboard_ops_metrics`, `dashboard_evaluation_summary`, `explain_retrieval`, `simulate_write`, `preview_forgetting`, `get_reconsolidation_sessions`, `get_sessions` (active sessions from Redis), `get_rate_limits` (rate-limit usage per API key), `get_request_stats` (hourly request volume), `get_graph_stats`, `graph_overview`, `explore_graph`, `search_graph`, `dashboard_neo4j_config`, `get_config`/`update_config`, `get_labile_status`, `test_retrieval`, `get_jobs`, `get_job`, `get_consolidation_runs`, `get_reconsolidation_runs`, `bulk_memory_action`, `reset_database`.

**Embedded extras:** `EmbeddedConfig` (with `db_path` and `embedding_provider` convenience kwargs, plus `storage_mode`, `embedding`/`llm`, `auto_consolidate`, `auto_forget`). Export/import: `export_memories`, `import_memories` (and async `export_memories_async`, `import_memories_async`) for migration between embedded and server.

**OpenAI integration:** `CMLOpenAIHelper(memory_client, openai_client)` for memory-augmented chat. Set `OPENAI_MODEL` or `LLM_INTERNAL__MODEL` in `.env`.

```python
from openai import OpenAI
from cml import CognitiveMemoryLayer
from cml.integrations import CMLOpenAIHelper

memory = CognitiveMemoryLayer(api_key="...", base_url="...")
helper = CMLOpenAIHelper(memory, OpenAI())
response = helper.chat("What should I eat tonight?", session_id="s1")
```

**Multi-Model ActiveCML & Subconscious Recall (`CMLIntrinsicClient` / `AsyncCMLIntrinsicClient`):** Inject memories via APC prefixes, model-aligned `logit_bias`, Anthropic ephemeral `cache_control` blocks, Gemini `system_instruction`, Continuous Subconscious Associative Recall (`chat_subconscious`, `stream_subconscious`, `chat_hf_subconscious`), or full 4-depth local HuggingFace execution (`SYNAPTIC_KV`, `ACTIVATION`, `KNN_LM`, `WEIGHT_LORA`):

```python
from openai import OpenAI
from cml import CMLIntrinsicClient, CognitiveMemoryLayer

memory = CognitiveMemoryLayer(api_key="...", base_url="...")
intrinsic = CMLIntrinsicClient(memory)

# Cloud / vLLM providers (APC prefix + model-aligned logit_bias / cache blocks)
reply = intrinsic.chat_openai("What database do we use?", openai_client=OpenAI(), model="gpt-4o", session_id="s1")
# Also available: intrinsic.chat_anthropic(..., model="claude-sonnet-4-5")
#                 intrinsic.chat_gemini(..., model="gemini-2.5-flash")

# Continuous Subconscious Associative Recall (sync/async chat & SSE stream)
sub_reply = intrinsic.chat_subconscious("Which shard handles EU billing?", target_model="qwen4-35b-a3b")
for ev in intrinsic.stream_subconscious("Summarize EU billing constraints.", target_model="qwen4-35b-a3b"):
    if ev.get("event") in ("thinking", "token"):
        print(ev.get("text", ""), end="", flush=True)

# White-box HuggingFace model (4-depth KV + dual CrossSpaceProjector + kNN-LM + LoRA + subconscious)
intrinsic.register_hf_model("Qwen/Qwen2.5-0.5B-Instruct", hf_model, hf_tokenizer)
out = intrinsic.chat_hf("Where did I move?", model_id="Qwen/Qwen2.5-0.5B-Instruct", session_id="s1")
sub_hf = intrinsic.chat_hf_subconscious("Where did I move?", model_id="Qwen/Qwen2.5-0.5B-Instruct", session_id="s1")
```

**Developer:** `read_safe` (returns empty on connection/timeout), `memory.session(name=...)`, `configure_logging("DEBUG")`, typed models (`py.typed` + shared `cml_contracts`), top-level `cml` exports (`MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`, `MemoryItem`, `ReadResponse`, `WriteResponse`, `WriteBatchTurn`, `WriteBatchResponse`, `TurnResponse`, `UpdateResponse`, `ForgetResponse`, `StatsResponse`, `SessionResponse`, `SessionContextResponse`, `WindowConsolidateResponse`, `FeedbackResponse`, `SimulateResponse`, `IntrinsicGenerateRequest`, `IntrinsicGenerateResponse`, `IntrinsicCalibrateRequest`, `IntrinsicCalibrateResponse`, `SubconsciousRecallItem`, `HomeostaticDriveState`, `DMNEffectorKind`). Typed exceptions: `AuthenticationError`, `AuthorizationError`, `ValidationError`, `RateLimitError`, `NotFoundError`, `ServerError`, `CMLConnectionError`, `CMLTimeoutError`. See [API Reference](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/api-reference.md).

**Temporal fidelity:** Optional `timestamp` in `write()`, `write_batch()` (`WriteBatchTurn`), `turn()`, and `remember()` enables historical data replay for benchmarks, migration, and testing. See [Temporal Fidelity](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/temporal-fidelity.md).

**Eval mode:** `eval_mode=True` in `write()`, `write_batch()`, or `remember()` returns `eval_outcome` / `eval_outcomes` and `eval_reason` / `eval_details` (stored/skipped and write-gate reason) for benchmark scripts. See [API Reference — Eval mode](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/api-reference.md#eval-mode-write-gate).

---

## Documentation

- [Getting Started](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/getting-started.md)
- [API Reference](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/api-reference.md)
- [Configuration](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/configuration.md)
- [Examples](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/examples.md)
- [Temporal Fidelity](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/temporal-fidelity.md)
- [Evaluation Module](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/evaluation.md) — `cml-eval` CLI and Python API
- [Security policy](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/SECURITY.md)

[GitHub repository](https://github.com/avinash-mall/CognitiveMemoryLayer) — source, issues, server setup

[CHANGELOG](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/CHANGELOG.md)

---

## Testing

The SDK has **338 tests** (unit, integration, embedded, e2e). From the **repository root**:

```bash
# Run all SDK tests
pytest packages/py-cml/tests -v

# Unit only
pytest packages/py-cml/tests/unit -v

# Integration (requires CML API; set CML_BASE_URL, CML_API_KEY)
pytest packages/py-cml/tests/integration -v

# Embedded (requires embedding/LLM from .env or skip)
pytest packages/py-cml/tests/embedded -v

# E2E (requires CML API)
pytest packages/py-cml/tests/e2e -v
```

Some integration, embedded, and e2e tests skip when the CML server or embedding model is unavailable. See the root [tests/README.md](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/tests/README.md) for skipped-test details.

---

## License

GPL-3.0-or-later. See [LICENSE](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/LICENSE).


---

## Optional Modules (Eval)

Install the optional evaluation module if you need it:

```bash
# Evaluation utilities (`cml.eval`, `cml-eval`)
pip install "cognitive-memory-layer[eval]"
```

Running `cml-eval` without the extra produces a clear error message with install instructions.

**Evaluation CLI** — run LoCoMo-Plus benchmarks, validate outputs, and generate comparison reports:

```bash
cml-eval run-full --repo-root .              # Full pipeline (Docker + ingest + QA + judge)
cml-eval run-locomo --limit-samples 10       # Quick test with 10 samples
cml-eval validate --outputs-dir evaluation/outputs/locomo_plus
cml-eval report --summary evaluation/outputs/locomo_plus/locomo_plus_qa_cml_judge_summary.json
cml-eval compare --summary evaluation/outputs/locomo_plus/locomo_plus_qa_cml_judge_summary.json
```

**Python API** — typed dataclass configs for programmatic use:

```python
from cml.eval import LocomoEvalConfig, run_locomo_plus
```

See [Evaluation Module](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/evaluation.md) for full CLI flags, Python API reference, and dataclass field documentation.
