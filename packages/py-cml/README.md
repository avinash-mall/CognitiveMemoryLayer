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
[![Tests](https://img.shields.io/badge/Tests-280-brightgreen?logo=pytest)](https://github.com/avinash-mall/CognitiveMemoryLayer/tree/main/packages/py-cml/tests)
[![Version](https://img.shields.io/badge/version-3.1.0-blue)](https://github.com/avinash-mall/CognitiveMemoryLayer)

**What's new (3.1.0 — Cognitive Architecture & Whole-Brain Benchmark SOTA):**
- **New All-Time Local `qwen3.8-27b` (`NVFP4` + `draft-mtp`, `\$0.00` API cost) SOTA Records (`2026-12-03`):** **71.01% Overall** (`1,695.0 / 2,387`, **73.41%** Factual Avg, **59.10%** Cognitive — `+19.70pp` over `v3.0` local and `+8.98pp` above Cloud `gpt-4o`, **91.93%** Adversarial, Gap halved to **14.31pp**, `0%` gold-cue WriteGate rejections) on LoCoMo-Plus, and **47.89% Full-Set** (`56.04%` Non-Abstention, `9.73s` avg Enterprise query latency — `2.78x` faster than `v3.0`) on LongMemEval-V2 `small`.
- **High-Throughput Server-Side `write_batch()` (`POST /memory/write_batch`):** `>300 turns/s` System-1 batch encoding across `CognitiveMemoryLayer`, `AsyncCognitiveMemoryLayer`, `EmbeddedCognitiveMemoryLayer`, `NamespacedClient`/`AsyncNamespacedClient`, and `SessionScope`/`AsyncSessionScope`, with automatic `500`-turn HTTP chunking, response aggregation, and `eval_mode=True` WriteGate outcome auditing (`eval_outcomes`, `eval_details`).
- **`ReadResponse` Cognitive & Executive Helpers + Top-Level Exports:** Added `result.working_memory`, `result.state_transitions`, `result.gotchas`, `result.format_invariant_constraints(header=...)`, `MemoryType.STATE_TRANSITION` (`"state_transition"`) and `MemoryType.GOTCHA` (`"gotcha"`), and top-level `cml` exports (`MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`, `ReadResponse`, `WriteResponse`, `WriteBatchTurn`, `WriteBatchResponse`, `TurnResponse`, `WindowConsolidateResponse`, `FeedbackResponse`, `SimulateResponse`).
- **End-to-End `namespace` Isolation & Embedded AGM Belief Revision:** Added `namespace` support to `read()`, `read_stream()`, `get_context()`, `search()`, `consolidate_windowed()`, `WriteBatchTurn`, and `SQLiteMemoryStore` / `EmbeddedCognitiveMemoryLayer`, alongside `supersedes_id`, `valid_from`/`valid_to` expiration (`exclude_expired=True`), `:SUPERSEDES`/`:CONTRADICTS` lineage, and System-1 deterministic entity/relation extraction.

```python
from cml import CognitiveMemoryLayer, MemoryType, WriteBatchTurn

with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    # High-throughput batch ingestion with WriteGate audit
    batch = memory.write_batch(
        [
            WriteBatchTurn(
                content="User switched to vegetarian meals after a shellfish scare.",
                memory_type=MemoryType.STATE_TRANSITION,
            ),
            WriteBatchTurn(
                content="GOTCHA: Never retry payment POST without an idempotency key.",
                memory_type=MemoryType.GOTCHA,
            ),
        ],
        eval_mode=True,
    )
    print(batch.turns_processed, batch.chunks_created, batch.eval_outcomes)

    # Read with executive working-memory slice & invariant prompt formatting
    result = memory.read("Where should we order dinner and handle checkout?")
    print(result.working_memory)                 # active_goals, active_subtasks, recent_errors, entity_focus
    print(result.state_transitions)              # MemoryItem records typed as STATE_TRANSITION
    print(result.gotchas)                        # MemoryItem records typed as GOTCHA
    print(result.format_invariant_constraints()) # [Causal], [State], [Goal], [Value], [Policy], [Gotcha]
```

**Previous (3.0.1):** Full SQLite Neocortical & Hypergraph parity (`SQLiteFactStore`, `SQLiteGraphStore`, `FTS5` BM25), Whole-Brain endpoints (`consolidate_windowed()`, `feedback()`, `simulate()`, `media=` on `write()`), and `#1` LoCoMo-Plus Official Table 1 (`69.99%` Factual / `50.12%` Cognitive). See [CHANGELOG](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/CHANGELOG.md).

---

## Installation

```bash
pip install cognitive-memory-layer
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

**Whole-Brain v3.1 operations** — Server-side batch ingestion (`write_batch`), Windowed consolidation, Dopaminergic RPE + Procedural Skill learning, Hippocampal Forward Preplay simulation, and Perirhinal multimodal attachments work identically on sync, async, and embedded clients:

```python
with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    # Perirhinal multimodal sensory engram on write
    memory.write(
        "Met Alex at the robotics lab whiteboard.",
        media=[{"url": "https://example.com/whiteboard.png", "caption": "Sprint 4 architecture diagram"}],
    )

    # Windowed Micro-Sleep Consolidation (Hyperedges, Proustian Cues, Conway Gists, DMN Profile)
    summary = memory.consolidate_windowed(max_episodes=500)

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

**Embedded:** Use `EmbeddedConfig` (or constructor args). Options: `storage_mode` (`lite` | `standard` | `full`; only `lite` is implemented), `tenant_id`, `database`, `embedding`, `llm`, `auto_consolidate`, `auto_forget`. Embedding and LLM are read from `.env` when not set: `EMBEDDING_INTERNAL__PROVIDER`, `EMBEDDING_INTERNAL__MODEL`, `EMBEDDING_INTERNAL__DIMENSIONS` (default `768`), `EMBEDDING_INTERNAL__BASE_URL`, `LLM_INTERNAL__PROVIDER`, `LLM_INTERNAL__MODEL`, `LLM_INTERNAL__BASE_URL`, `LLM_INTERNAL__API_KEY`, `LLM_INTERNAL__EXTRA_BODY`. Lite mode uses SQLite + FTS5 + local embeddings; pass `db_path` for a persistent database. Full details in [Configuration](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/configuration.md).

---

## Features

| Mode | Description |
|------|-------------|
| **Client** | Sync and async HTTP clients for a running CML server; context managers |
| **Embedded** | In-process Whole-Brain engine (SQLite + FTS5 + local embeddings + `SQLiteFactStore`/`SQLiteGraphStore`/Hypergraph PPR + AGM belief revision); no server. Embedded `read()` forwards `memory_types`, `namespace`, `since`, and `until` across all retrieval pathways with `exclude_expired=True` enforcement. |

**Memory API:** `write`, `write_batch`, `read`, `read_stream`, `read_safe`, `turn`, `update`, `forget`, `consolidate_windowed`, `feedback`, `simulate`, `stats`, `get_context`, `create_session`, `get_session_context`, `delete_all`, `remember` (alias for write), `search` (alias for read), `health`. Options: `user_timezone` on `read()`, `get_context()`, `search()`, and `turn()` for timezone-aware "today"/"yesterday"; `namespace` on `write()`, `write_batch()`, `read()`, `read_stream()`, `get_context()`, `search()`, and `consolidate_windowed()`; `timestamp` on `write()`, `turn()`, and `remember()` for event time; `eval_mode` on `write()`, `write_batch()`, and `remember()` for benchmark auditing; `media` on `write()` for Perirhinal multimodal attachments. Write supports `context_tags`, `session_id`, `memory_type` (including `MemoryType.STATE_TRANSITION` and `MemoryType.GOTCHA`), `namespace`, `metadata`, `agent_id`, `media`. Read supports `memory_types`, `namespace`, `since`, `until`, `response_format` (`packet` | `list` | `llm_context`).

**Response shape:** `ReadResponse` has `memories`, `facts`, `preferences`, `episodes`, `constraints`, `warnings`, `open_questions`, `sufficiency`, `retrieval_meta`, `intrinsic_injection` (ActiveCML payload), `working_memory` (executive working-memory slice from `retrieval_meta`), `state_transitions` (`MemoryType.STATE_TRANSITION` memories), `gotchas` (`MemoryType.GOTCHA` memories), `format_invariant_constraints(header=...)` (structured `[Causal]`/`[State]`/`[Goal]`/`[Value]`/`[Policy]`/`[Gotcha]` system-prompt block), and `context` (formatted string for LLM injection).

**Server compatibility:** The server supports `delete_all` (admin API key), read filters (`namespace`, `memory_types`, `since`, `until`) and `user_timezone`, response formats, write `metadata`, `memory_type`, and `media`, Whole-Brain v3.1 endpoints (`write_batch`, `consolidate_windowed`, `feedback`, `simulate`), and session-scoped context. LLM-based extraction and consolidation are controlled by `FEATURES__USE_LLM_ENABLED`; see [Usage Documentation](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/docs/usage.md).

**Session and namespace:** `memory.session(name=...)` (`SessionScope`/`AsyncSessionScope`) scopes writes/batch writes/reads/turns to a session via session-scoped routes. `with_namespace(namespace)` returns a `NamespacedClient` (and async `AsyncNamespacedClient`) that automatically injects `namespace` into `write`, `write_batch`, `batch_write`, `update`, `read`, `read_stream`, `get_context`, `search`, and `consolidate_windowed`, and forwards `user_timezone`/`timestamp` on read/turn helpers.

**Admin & batch:** `write_batch` (high-throughput `POST /memory/write_batch` with automatic 500-turn chunking), `batch_write` (sequential compatibility), `batch_read`, `consolidate`, `run_forgetting`, `reconsolidate`, `admin_consolidate`, `admin_forget`, `with_namespace`, `iter_memories`, `list_tenants`, `component_health`. Dashboard admin (require `CML_ADMIN_API_KEY`): `dashboard_overview`, `dashboard_memories`, `dashboard_memory_detail`, `dashboard_facts`, `dashboard_invalidate_fact`, `dashboard_export_memories`, `dashboard_timeline`, `get_sessions` (active sessions from Redis), `get_rate_limits` (rate-limit usage per API key), `get_request_stats` (hourly request volume), `get_graph_stats`, `graph_overview`, `explore_graph`, `search_graph`, `dashboard_neo4j_config`, `get_config`/`update_config`, `get_labile_status`, `test_retrieval`, `get_jobs`, `bulk_memory_action`, `reset_database`.

**Embedded extras:** `EmbeddedConfig` for storage_mode, embedding/LLM, `auto_consolidate`, `auto_forget`. Export/import: `export_memories`, `import_memories` (and async `export_memories_async`, `import_memories_async`) for migration between embedded and server.

**OpenAI integration:** `CMLOpenAIHelper(memory_client, openai_client)` for memory-augmented chat. Set `OPENAI_MODEL` or `LLM_INTERNAL__MODEL` in `.env`.

```python
from openai import OpenAI
from cml import CognitiveMemoryLayer
from cml.integrations import CMLOpenAIHelper

memory = CognitiveMemoryLayer(api_key="...", base_url="...")
helper = CMLOpenAIHelper(memory, OpenAI())
response = helper.chat("What should I eat tonight?", session_id="s1")
```

**Developer:** `read_safe` (returns empty on connection/timeout), `memory.session(name=...)`, `configure_logging("DEBUG")`, typed models (`py.typed`), top-level `cml` exports (`MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`, `ReadResponse`, `WriteResponse`, `WriteBatchTurn`, `WriteBatchResponse`, `TurnResponse`, `WindowConsolidateResponse`, `FeedbackResponse`, `SimulateResponse`). Typed exceptions: `AuthenticationError`, `AuthorizationError`, `ValidationError`, `RateLimitError`, `NotFoundError`, `ServerError`, `CMLConnectionError`, `CMLTimeoutError`. See [API Reference](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/docs/api-reference.md).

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

The SDK has **257 tests** (unit, integration, embedded, e2e). From the **repository root**:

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
