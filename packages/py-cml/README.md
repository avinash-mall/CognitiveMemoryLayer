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
[![Tests](https://img.shields.io/badge/Tests-301-brightgreen?logo=pytest)](https://github.com/avinash-mall/CognitiveMemoryLayer/tree/main/packages/py-cml/tests)
[![Version](https://img.shields.io/badge/version-3.3.0-blue)](https://github.com/avinash-mall/CognitiveMemoryLayer)

**What's new (3.3.0 + Unreleased — Epistemic Fidelity, Provenance Arbitration, CAS, Prefix Stability & 4-Depth ActiveCML):**
- **Epistemic & Deontic Compaction Fidelity + Hardening, Conflation & Cost-Anchor Guards:** Pure-CPU (`<0.03ms`) protection of negations, hedges, holds, obligations, exit conditions, open branches, dissent, multi-constraint tension (`priority_drift`, `minted_numbers`), silent `modality_inversions` (`INVERTED`), trust-laundering `modality_hardening` (`HARDENED`), `dropped_search_radius` negatives, `conflated_parameters` (`CONFLATED` + `conflation_stubs`), `cost_anchors` / `cost_stripped`, and vague `hint_degradations`, achieving **`100%` (`32/32`)** across all 7 paired A/B tracks.
- **Per-Claim Provenance Addressability, Witness Echo, Commit Status & Decay/Pin Guards:** Emits `claim_pointers` (`observed`/`compressed`/`inferred`) + `source_content_hashes` (`stale_witness`/`dangling_pointer`), demotes unaddressable prose citations to `provenance_kind="reconstructed"` and unscoped negatives to `unscoped_negative`, quarantines `commit_status="simulated"` / `"expired_intention"`, decays `silence_inference` / `ACK_ONLY` / `claim_volatility` (`checked_at`) and `attention_delta="no_effect"`, discounts `evidence_depth="api_status"` (`shallow_verified`) and expired `verification_pin` contracts, and enforces same-lineage `echo_verified` + rule-of-three witness caps.
- **Pre-Resolution Quarantine (`include_pending`), Atomic CAS, Caveat/Swap Isolation & Trust Boundary:** `epistemic_state in {"pending", "unverified", "quarantined"}` and `commit_status="simulated"` stay quarantined from consolidation until confirmed; `expected_version` CAS rejects stale writes (`:version_conflict:`); `supersession_key` + `caveat_state="resolved"` archives obsoleted failure caveats; unattributed retired replays quarantine (`resurrection_detected=True`) while `write_intent="revert"|"restore"` reactivates (`deliberate_revert`); and `(logical_id, attempt_id)` isolates attempts.
- **Serve-Path Completeness Oracle, Register Arbitration, Prefix-Stable Assembly & Coverage-Gated Forgetting:** `ReadResponse.retrieval_meta["completeness_manifest"]` emits `(run_id, probe_ts, scope_hash)` and `population_conserved`; `arbitrate_register_vs_summary()` + `enforce_mandatory_constraints(..., resource_scope=...)` gate register-vs-summary mismatches; `to_llm_context(..., prefix_stable=True)` locks durable sections (`stable_prefix_hash`); `attest_audit_window()` tracks `CONTRADICTION_JOURNAL`; and `verify_destruction_coverage()` fail-closes `ForgettingExecutor`/`ForgettingWorker` (`skipped_uncovered`).
- **Scope-Keyed Constraints, Intent-Carrying Dedup (`write_intent`), Tombstone Propagation & ActiveCML:** Conditional `[Scope: ...]` rules never clobber global constraints; `write_intent="repair" | "retry" | "reverify"` preserves causal audit history (`prior_episode_id`); `forget()` and `update(..., feedback="incorrect")` cascade `propagate_tombstones()` (`0.5 ** depth` discounting); and `CMLIntrinsicClient` + composite SQLite indexes cut p50 embedded write/read latency by **`-15.7%` / `-1.8%`** vs `control_v33_r3`.

```python
from cml import CognitiveMemoryLayer, MemoryType, WriteBatchTurn

with CognitiveMemoryLayer(api_key="sk-...", base_url="http://localhost:8000") as memory:
    # Intent-carrying batch writes + pre-resolution quarantine
    batch = memory.write_batch(
        [
            WriteBatchTurn(
                content="GOTCHA: Never retry payment POST without an idempotency key.",
                memory_type=MemoryType.GOTCHA,
                metadata={"write_intent": "repair"},
            ),
            WriteBatchTurn(
                content="Candidate canary deploy passed preliminary latency checks.",
                metadata={"epistemic_state": "pending"},
            ),
        ],
        eval_mode=True,
    )
    print(batch.turns_processed, batch.eval_outcomes)

    # Default low-latency read excludes pending items & reports completeness_manifest
    safe = memory.read("payment retry and canary deploy", fast_mode=True)
    print(safe.retrieval_meta["completeness_manifest"])  # pending_excluded=1, population_conserved=True

    # Opt-in read surfaces pending items with serve_status_marker & inline [pending — unverified]
    audit = memory.read("payment retry and canary deploy", fast_mode=True, include_pending=True)
    for item in audit.memories:
        print(item.text, item.metadata.get("serve_status_marker"))
```

**Previous (3.2.0):** `72.16%` LoCoMo-Plus, `61.86%` LongMemEval-V2 (`58.26` LAFS), `fast_mode=True` `211ms` median reads, Multiple Trace Theory verbatim-first context, `BA10` goal indexing, `vlPFC` gating, `CA3-PFC` Session-`IOR`, `ProceduralSkill` compilation, and `ReadResponse` metacognitive properties. See [CHANGELOG](https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/packages/py-cml/CHANGELOG.md).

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

**Whole-Brain v3.3 operations** — Server-side batch ingestion (`write_batch`), Windowed consolidation (including `procedural_skills` compilation), Dopaminergic RPE + Procedural Skill learning, Hippocampal Forward Preplay simulation, low-latency `fast_mode=True` reads, and Perirhinal multimodal attachments work identically on sync, async, and embedded clients:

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
| **Embedded** | In-process Whole-Brain engine (SQLite + FTS5 + local embeddings + `SQLiteFactStore`/`SQLiteGraphStore`/Hypergraph PPR + bi-temporal backfill + AGM belief revision); no server. Embedded `read()` forwards `memory_types`, `namespace`, `since`, `until`, `fast_mode`, `target_model`, and `include_pending` across all retrieval pathways with `exclude_expired=True` enforcement, `write_intent` dedup lineage, derived tombstone propagation on `forget()`/`update(feedback="incorrect")`, conditional scope constraints, and epistemic compaction fidelity. |

**Memory API:** `write`, `write_batch`, `read`, `read_stream`, `read_safe`, `turn`, `update`, `forget`, `consolidate_windowed`, `feedback`, `simulate`, `stats`, `get_context`, `create_session`, `get_session_context`, `delete_all`, `remember` (alias for write), `search` (alias for read), `health`. Options: `fast_mode=True` on `read()`, `get_context()`, `search()`, `batch_read()`, and `SessionScope.read()` for low-latency retrieval (`211ms` median); `include_pending=True` on `read()`, `read_safe()`, `read_stream()`, and `SessionScope.read()` to include quarantined `epistemic_state="pending"` records; `user_timezone` on `read()`, `get_context()`, `search()`, and `turn()` for timezone-aware "today"/"yesterday"; `namespace` on `write()`, `write_batch()`, `read()`, `read_stream()`, `get_context()`, `search()`, and `consolidate_windowed()`; `timestamp` on `write()`, `turn()`, and `remember()` for event time; `eval_mode` on `write()`, `write_batch()`, and `remember()` for benchmark auditing; `media` on `write()` for Perirhinal multimodal attachments. Write supports `context_tags`, `session_id`, `memory_type` (including `MemoryType.STATE_TRANSITION` and `MemoryType.GOTCHA`), `namespace`, `metadata` (including `write_intent`, `epistemic_state`, `source_trust`, and `anomaly_flag`), `agent_id`, `media`. Read supports `memory_types`, `namespace`, `since`, `until`, `fast_mode`, `include_pending`, `response_format` (`packet` | `list` | `llm_context`). `forget()` and `update(feedback="incorrect")` automatically propagate tombstones to derived chapter gists, Proustian cues, prospective indexes, and semantic facts.

**Response shape:** `ReadResponse` has `memories`, `facts`, `preferences`, `episodes`, `constraints`, `warnings`, `open_questions`, `sufficiency`, `retrieval_meta`, `intrinsic_injection` (ActiveCML payload), `reality_monitoring` (CA1 source verification payload), `procedural_skills` (Basal Ganglia skill cues), `dmn_self_profiles` (Conway Tier-3 DMN cues), `preplay_alerts` (Hippocampal Forward Preplay alerts), `working_memory` (executive working-memory slice from `retrieval_meta`), `state_transitions` (`MemoryType.STATE_TRANSITION` memories), `gotchas` (`MemoryType.GOTCHA` memories), `format_invariant_constraints(header=...)` (structured `[Causal]`/`[State]`/`[Goal]`/`[Value]`/`[Policy]`/`[Gotcha]` system-prompt block), and `context` (formatted string for LLM injection). `WindowConsolidateResponse` returns `windows_processed`, `episodes_consolidated`, `facts_stored`, `hyperedges_stored`, `proustian_pointers_stored`, `chapters_stored`, `dmn_profiles_updated`, and `procedural_skills`.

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

**Multi-Model ActiveCML (`CMLIntrinsicClient` / `AsyncCMLIntrinsicClient`):** Inject memories via APC prefixes, model-aligned `logit_bias`, Anthropic ephemeral `cache_control` blocks, Gemini `system_instruction`, or full 4-depth local HuggingFace execution (`SYNAPTIC_KV`, `ACTIVATION`, `KNN_LM`, `WEIGHT_LORA`):

```python
from openai import OpenAI
from cml import CMLIntrinsicClient, CognitiveMemoryLayer

memory = CognitiveMemoryLayer(api_key="...", base_url="...")
intrinsic = CMLIntrinsicClient(memory)

# Cloud / vLLM providers (APC prefix + model-aligned logit_bias / cache blocks)
reply = intrinsic.chat_openai("What database do we use?", openai_client=OpenAI(), model="gpt-4o", session_id="s1")
# Also available: intrinsic.chat_anthropic(..., model="claude-sonnet-4-5")
#                 intrinsic.chat_gemini(..., model="gemini-2.5-flash")

# White-box HuggingFace model (4-depth KV + CAA/Projector steering + kNN-LM + LoRA)
intrinsic.register_hf_model("Qwen/Qwen2.5-0.5B-Instruct", hf_model, hf_tokenizer)
out = intrinsic.chat_hf("Where did I move?", model_id="Qwen/Qwen2.5-0.5B-Instruct", session_id="s1")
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

The SDK has **301 tests** (unit, integration, embedded, e2e). From the **repository root**:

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
