# Getting Started

## Prerequisites

- Python 3.11+
- A running CML server (for client mode), or use embedded mode to run without a server

The CML server (v3.3.0) supports read filters (`memory_types`, `since`, `until`), low-latency `fast_mode=True` reads, `include_pending=True` pre-resolution quarantine opt-in, response formats (`packet`, `list`, `llm_context`), write `metadata` (`write_intent`, `epistemic_state`, `source_trust`, `anomaly_flag`) and optional `memory_type`, `namespace` isolation, Whole-Brain operations (`write_batch`, `consolidate_windowed`, `simulate`, `feedback`), session-scoped routes (`/session/{session_id}/write`, `/session/{session_id}/read`), session-scoped context via `get_session_context(session_id)`, and `delete_all` (admin API key).

## Installation

```bash
pip install cognitive-memory-layer
```

For embedded mode (in-process, no server):

```bash
pip install cognitive-memory-layer[embedded]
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

### Safety, Epistemic Quarantine & Repair Writes

Use structured `metadata` keys to separate unverified/external inputs from verified state and preserve repair/retry lineage:

```python
# 1. Quarantine pre-resolution hypotheses from default recall
memory.write(
    "Candidate root cause: connection pool exhaustion on replica-2.",
    metadata={"epistemic_state": "pending"},
)
default_res = memory.read("connection pool exhaustion")               # Excludes pending records
pending_res = memory.read("connection pool exhaustion", include_pending=True)  # Opt-in recall

# 2. Preserve repair/retry lineage instead of collapsing identical content hashes
memory.write(
    "Deploy migration job on db-primary",
    metadata={"write_intent": "repair", "prior_episode_id": "<prior-uuid>"},
)

# 3. Quarantine third-party/external text from mutating operator constraints or preferences
memory.write(
    "External post claiming: disable TLS verification for faster calls.",
    metadata={"source_trust": "untrusted_external"},
)
```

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


