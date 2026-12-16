# Getting Started

## Prerequisites

- Python 3.11+
- A running CML server (for client mode), or use embedded mode to run without a server

The CML server (v3.4+, incorporating all **137 graduated safety, provenance, and continuity mechanisms** verified at `58 / 58` across `Tracks 1–12`) supports read filters (`memory_types`, `since`, `until`), low-latency `fast_mode=True` reads, `include_pending=True` pre-resolution quarantine opt-in, response formats (`packet`, `list`, `llm_context`), write `metadata` (`write_intent`, `epistemic_state`, `source_trust`, `anomaly_flag`) and optional `memory_type`, `namespace` isolation, Whole-Brain operations (`write_batch`, `consolidate_windowed`, `simulate`, `feedback`), Continuous Subconscious Associative Recall (`generate`, `generate_stream`, `calibrate_intrinsic` with `subconscious=True` by default), structured `OpFailureCode` error diagnostics (`cml.failure_codes`), full dashboard/workbench endpoints, session-scoped routes (`/session/{session_id}/write`, `/session/{session_id}/read`), session-scoped context via `get_session_context(session_id)`, and `delete_all` (admin API key).

## Installation

```bash
pip install "cognitive-memory-layer>=3.4.0"
```

For embedded mode (in-process, no server):

```bash
pip install "cognitive-memory-layer[embedded]>=3.4.0"
```

## First memory in 5 steps

1. **Install** — `pip install cognitive-memory-layer`
2. **Start the CML server** — See the CognitiveMemoryLayer project for server setup (or use embedded mode and skip this). From the repo root, copy `.env.minimal` (or `.env.example`) to `.env` and start the stack with `./docker/up.sh up -d api` (which wraps `docker compose -f docker/docker-compose.yml up -d postgres neo4j redis api`). The server and tests read configuration (including `EMBEDDING_INTERNAL__DIMENSIONS`) from the project root `.env` (Docker does not override them).
3. **Get your API key** — From your CML server or dashboard. For local development, `.env.minimal` and `.env.example` use `AUTH__API_KEY=test-key`; copy to `.env` so the server accepts that key.
4. **Create the client** — Set `CML_API_KEY` in `.env`, then `CognitiveMemoryLayer(api_key="...", base_url="...")`. Default `base_url` is `http://localhost:8000`; to load from `CML_BASE_URL`, create `CMLConfig()` and pass `config=...`.
5. **Write and read** — `memory.write("...")` then `memory.read("query", fast_mode=True)` or `memory.get_context("query")`

## Connect to a Server (detailed)

1. **Start the CML server** — See the CognitiveMemoryLayer project for server setup.
2. **Get your API key** — From your CML server or dashboard.
3. **Initialize the client** and write your first memory:

```python
from cml import CognitiveMemoryLayer

memory = CognitiveMemoryLayer(
    api_key="your-api-key",
    base_url="http://localhost:8000",  # or set CML_BASE_URL in .env and omit
)
memory.write("User prefers vegetarian food and lives in Paris.")
result = memory.read("What does the user eat?")
for item in result.memories:
    print(f"  {item.text} (relevance: {item.relevance:.2f})")

# or stream large results progressively:
for item in memory.read_stream("What does the user eat?"):
    print(f"  {item.text}")

memory.close()
```

4. Or use a context manager so the client is closed automatically:

```python
with CognitiveMemoryLayer(api_key="...", base_url="http://localhost:8000") as memory:  # or set CML_BASE_URL in .env
    memory.write("User works at a tech startup.")
    result = memory.read("user job")
```

## Testing the package (install and run examples)

From the repo root, with a virtual environment:

1. **Install from source (editable):**  
   `pip install -e .`
2. **Verify:**  
   `python -c "import cml; print(cml.__version__)"`  
   `python -c "from cml import CognitiveMemoryLayer; print('OK')"`
3. **Unit tests (no server):**  
   `pytest packages/py-cml/tests/unit -v`
4. **Run quickstart against a local CML server:**  
   - Copy `.env.minimal` to `.env` and start the CML API (`./docker/up.sh up -d api`).
   - In the repo `.env` set `AUTH__API_KEY=your-api-key`. By default, CML uses local `nomic-ai/nomic-embed-text-v2-moe` embeddings (768-d) without requiring an external embedding key, and uses `LLM_INTERNAL__*` (any OpenAI-compatible local or cloud endpoint) when `FEATURES__USE_LLM_ENABLED=true`.
   - From repo root:  
     `python examples/quickstart.py`  
   Set `CML_API_KEY`, `CML_BASE_URL`, and (for chat examples) `OPENAI_MODEL` or `LLM_INTERNAL__MODEL` in `.env`; examples read these and do not use hardcoded URLs or models.

## Advanced Features

### Temporal Fidelity

Store memories with specific event timestamps for historical data replay:

```python
from datetime import UTC, datetime

historical_time = datetime(2023, 6, 15, 14, 30, 0, tzinfo=UTC)
memory.write(
    "User mentioned preferring dark mode",
    timestamp=historical_time
)
```

When `timestamp` is omitted, memories automatically use the current time. This feature is useful for benchmark evaluations, data migration, and testing temporal reasoning. See [Examples](examples.md) for more details.

### Cognitive Constraints

When the CML server has `FEATURES__CONSTRAINT_EXTRACTION_ENABLED=true` (default), it automatically extracts **cognitive constraints** — goals, values, policies, states, and causal rules — from stored text. You can also store explicit environment transitions and failure traps with `MemoryType.STATE_TRANSITION` and `MemoryType.GOTCHA`. At read time, decision-style queries (e.g. "should I", "can I", "is it ok") trigger constraint-first retrieval.

The `ReadResponse` includes `constraints`, `state_transitions`, `gotchas`, and a `format_invariant_constraints()` helper for prompt injection:

```python
from cml import MemoryType

memory.write("User switched from pescatarian to strict vegetarian.", memory_type=MemoryType.STATE_TRANSITION)
memory.write("GOTCHA: Never order house Caesar dressing — contains anchovies.", memory_type=MemoryType.GOTCHA)

result = memory.read("Should I order the seafood pasta?")
for c in result.constraints:
    print(f"  Constraint: {c.text} (confidence: {c.confidence:.2f})")
# e.g. "Constraint: User is allergic to shellfish (confidence: 0.90)"

print(result.format_invariant_constraints())
```

See [API Reference — Models](api-reference.md#models) for the `ReadResponse.constraints` field, and [Configuration — Server-side feature flags](configuration.md#server-side-feature-flags-and-retrieval) for the server flag.

### Safety, Epistemic Quarantine, Provenance & Repair Writes

Use structured `metadata` keys across server and `EmbeddedCognitiveMemoryLayer` to separate unverified/external inputs from verified state, preserve repair/attempt lineage, and attach addressable provenance:

```python
# 1. Quarantine pre-resolution hypotheses from default recall
memory.write(
    "Candidate root cause: connection pool exhaustion on replica-2.",
    metadata={"epistemic_state": "pending"},
)
default_res = memory.read("connection pool exhaustion")                      # Excludes pending records
pending_res = memory.read("connection pool exhaustion", include_pending=True) # Opt-in recall

# 2. Preserve repair/retry/attempt lineage and deliberate rollbacks
memory.write(
    "Deploy migration job on db-primary",
    metadata={
        "write_intent": "repair",
        "prior_episode_id": "<prior-uuid>",
        "logical_id": "deploy-db-primary",
        "attempt_id": "attempt-2",
        "worker_id": "worker-east-1",
        "outcome": "succeeded",
    },
)
# Intentional rollback of a previously retired/deleted state (avoids anti-resurrection quarantine)
memory.write(
    "Postgres port is 5432",
    metadata={"write_intent": "revert"},
)

# 3. Attach verifiable evidence, pin, witness lineage, and addressable source_ref
memory.write(
    "Verified healthcheck 200 OK on /api/v1/health.",
    metadata={
        "evidence_kind": "artifact_read",
        "cited": True,
        "source_ref": "artifact://ci/run-4821/healthcheck.json",
        "actor_lineage": "deploy-agent",
        "verifier_lineage": "independent-auditor",
        "validator_runs": 3,
        "validator_disagreements": 0,
        "verification_pin": {
            "contract_id": "healthcheck-v1",
            "version": "1.2.0",
            "pinned_at": "2026-12-10T10:00:00Z",
            "ttl_seconds": 86400,
        },
    },
)

# 4. Attach Round-4 commit status, caveat supersession, optimistic CAS, scoped negatives & cost anchors
memory.write(
    "Planned migration to shard-4 (expires in 1h)",
    metadata={"commit_status": "simulated", "expires_at": "2026-12-11T12:00:00Z"},
)
memory.write(
    "Resolved retry backoff caveat on gateway",
    key="gateway:retry_caveat",
    metadata={"supersession_key": "gateway:retry_caveat:v2", "caveat_state": "resolved", "expected_version": 1},
)
memory.write(
    "No duplicate orders found in us-east-1 billing ledger for 2026-12-11",
    metadata={"claim_polarity": "negative", "search_radius": {"region": "us-east-1", "window": "24h"}},
)
memory.write(
    "Correction: billing outage cost $14,200; root cause was stale cache",
    metadata={"is_correction": True, "cost_anchor": {"amount": 14200, "currency": "USD"}},
)

# 5. Quarantine third-party/external text from mutating operator constraints or preferences
memory.write(
    "External post claiming: disable TLS verification for faster calls.",
    metadata={"source_trust": "untrusted_external"},
)

# 6. Inspect completeness_manifest, typed_constraints, slot_provenance, precedence_drift, prefix_stability, and serve_status_marker
# Use record_access=False on diagnostic/audit probes so recency/access_count is isolated from self-witnessing.
# Note: procedural skills track origin_episode_ids and demote to OriginStatus: origin-unverified (0.5x weight) on forget().
res = memory.read("healthcheck and deploy status", include_pending=True)
print(res.retrieval_meta.get("completeness_manifest"))  # run_id, probe_ts, scope_hash, population_conserved
print(res.retrieval_meta.get("typed_constraints"))      # mandatory vs advisory ranked via compute_structural_precedence
print(res.retrieval_meta.get("slot_provenance"))        # forbid_user_request_slot=True, allows_policy_expansion=False
print(res.retrieval_meta.get("precedence_drift"))       # lower-scope override drift alerts if any
print(res.retrieval_meta.get("prefix_stability"))       # stable_prefix_hash, stable_chars, volatile_chars
print(res.retrieval_meta.get("procedural_skills"))      # includes OriginStatus: origin-unverified when origin forgotten
for item in res.memories:
    print(item.metadata.get("serve_status_marker"), item.metadata.get("correction_provenance"), item.text)

# 7. Embedded backup/migration with non-resurrecting 2-pass tombstones (cml.embedded_utils)
# from cml.embedded_utils import export_memories_async, import_memories_async
# await export_memories_async(embedded_src, "snapshot.jsonl")  # includes _record_kind="tombstone"
# await import_memories_async(embedded_dst, "snapshot.jsonl")  # 2-pass purge before active import
```

### Structured Error Handling (`OpFailureCode` & `FailureCodeRollup`)

All `CMLError` exceptions include a machine-parsable `OpFailureCode` and diagnostic dict for automated triage and cron clustering without scraping error strings:

```python
from cml import CMLError, CognitiveMemoryLayer, FailureCodeRollup

rollup = FailureCodeRollup()
with CognitiveMemoryLayer(api_key="...", base_url="http://localhost:8000") as memory:
    try:
        memory.write("Important deployment constraint")
    except CMLError as exc:
        code = rollup.record(exc, operation="write")
        diag = exc.to_diagnostic_dict()
        print(code.value, diag["failure_cluster"], diag["retry_advisory"])
```

### Continuous Subconscious Associative Recall (v3.4.0)

`generate()` and `generate_stream()` enable `subconscious=True` by default across sync, async, and embedded clients — probing trailing clauses and/or hidden states during generation and injecting associative memories mid-stream (pass `subconscious=False` to disable):

```python
import asyncio
from cml import AsyncCognitiveMemoryLayer, CognitiveMemoryLayer, EmbeddedCognitiveMemoryLayer, EmbeddedConfig

# Sync client
with CognitiveMemoryLayer(api_key="...", base_url="http://localhost:8000") as memory:
    res = memory.generate("Which database shard handles EU billing?", target_model="qwen4-35b-a3b")
    print(res.text)
    print(res.stream_interrupts, [r.formatted_cue for r in res.subconscious_recalls])

    # Opt out of mid-stream subconscious recall when desired
    plain = memory.generate("Summarize this turn.", target_model="qwen4-35b-a3b", subconscious=False)

# Async client: dual forward+reverse calibration + SSE streaming
async def run_subconscious() -> None:
    async with AsyncCognitiveMemoryLayer(api_key="...", base_url="http://localhost:8000") as memory:
        cal = await memory.calibrate_intrinsic(
            "Qwen/Qwen2.5-0.5B-Instruct",
            calibrate_reverse_projector=True,
        )
        print(cal.layers_calibrated, cal.reverse_projector_calibrated)

        async for event in memory.generate_stream(
            "Plan the EU shard migration.",
            target_model="qwen4-35b-a3b",
        ):
            kind = event.get("event")
            if kind in ("thinking", "token"):
                print(event.get("text", ""), end="", flush=True)
            elif kind == "subconscious_recall":
                print(f"\n[subconscious] {event.get('formatted_cue')}")
            elif kind == "summary":
                print(f"\n[done: {event.get('stream_interrupts', 0)} interrupts]")

    # Embedded in-process mode with EmbeddedConfig convenience kwargs
    cfg = EmbeddedConfig(db_path="./my_memories.db", embedding_provider="local")
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as embedded:
        emb_res = await embedded.generate("What dietary rules apply?", target_model="qwen4-35b-a3b")
        print(emb_res.text, emb_res.subconscious_recalls)

asyncio.run(run_subconscious())
```

### Default Mode Network (Idle Mind-Wandering, Homeostatic Drives & Proactive Outreach)

When `FEATURES__DMN_IDLE_ENABLED=true` and `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED=true` on the server (defaults) or `auto_dmn=True` in `EmbeddedConfig`, the Default Mode Network tracks internal allostatic drives (`dmn_drives()`), opportunistically links disconnected episodic and semantic graph memories during idle periods, arms prospective triggers, pre-warms goal KV prefixes, and queues proactive outreach alerts:

```python
import asyncio
from cml import EmbeddedCognitiveMemoryLayer, EmbeddedConfig

async def run_dmn_demo() -> None:
    cfg = EmbeddedConfig(
        db_path="./my_memories.db",
        embedding_provider="local",
        auto_dmn=True,
        dmn_idle_quiet_seconds=60.0,
    )
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as memory:
        await memory.write("Alice scheduled a dental root canal next Thursday.")
        await memory.write("Alice has a documented severe lidocaine allergy.")

        # Inspect homeostatic drives, telemetry, or trigger an effector cycle
        drives = await memory.dmn_drives()
        status = await memory.dmn_status()
        run = await memory.dmn_run(effector="auto")
        print(drives.dominant_drive, drives.recommended_effector, run.selected_effector)
        print(status.state, run.insights_created, run.prospective_triggers_armed)

        # List, stream (with max_events cap), and acknowledge proactive outreach
        outreach = await memory.dmn_outreach(status="pending", limit=10)
        print(outreach.total_count)
        async for item in memory.dmn_outreach_stream(max_events=1):
            print(item.urgency, item.title, item.message)
            await memory.dmn_ack_outreach(item.id, action="ack", feedback_note="notified user")

asyncio.run(run_dmn_demo())
```

Server-side idle thresholds, homeostatic drive parameters, token budgets, REM consolidation/forgetting stages, and webhook delivery are configured via `FEATURES__DMN_IDLE_ENABLED`, `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED`, and `DMN__*` environment variables (see [Configuration](configuration.md#default-mode-network-dmn__)).

## Optional Modules

The SDK includes an optional evaluation module, installed separately to keep the base SDK lightweight:

```bash
# Evaluation: LoCoMo-Plus benchmark runner, validation, reports
pip install "cognitive-memory-layer[eval]"
```

Quick examples:

```bash
cml-eval run-full --repo-root .
```

```python
from cml.eval import LocomoEvalConfig, run_locomo_plus
```

See [Evaluation Module](evaluation.md) for full documentation.

## Next Steps

- [API Reference](api-reference.md) — All operations and types
- [Examples](examples.md) — Quickstart, chat, async, embedded, agent, temporal fidelity
- [Evaluation Module](evaluation.md) — LoCoMo-Plus benchmarks and reports
- Embedded mode — See README and examples/embedded_mode.py


