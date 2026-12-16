# Configuration

## Environment Variables

Unset options are loaded from the environment (or a `.env` file). Use the `CML_` prefix. **No hardcoded defaults for URLs or model names** — set `CML_BASE_URL` (and for the OpenAI helper, `OPENAI_MODEL` or `LLM_INTERNAL__MODEL`) in `.env`.

| Variable | Description | Default |
|----------|-------------|---------|
| `CML_API_KEY` | API key for authentication | — |
| `CML_BASE_URL` | Base URL of the CML server (required for client) | — (set in .env) |
| `CML_TENANT_ID` | Tenant identifier | `default` |
| `CML_TIMEOUT` | Request timeout in seconds | `30.0` |
| `CML_MAX_RETRIES` | Maximum retry attempts | `3` |
| `CML_RETRY_DELAY` | Base delay between retries (seconds) | `1.0` |
| `CML_MAX_RETRY_DELAY` | Maximum backoff delay (seconds); caps exponential backoff | `60.0` |
| `CML_ADMIN_API_KEY` | Admin API key (for admin operations, e.g. `delete_all`, `list_tenants`) | — |
| `CML_VERIFY_SSL` | Verify SSL certificates (`true`/`false`) | `true` |

For **CMLOpenAIHelper**, set `OPENAI_MODEL` or `LLM_INTERNAL__MODEL` in `.env` (or pass `model=` to the helper); no default model in code.

## Direct Initialization

Pass parameters to the client constructor. These override environment variables.

```python
from cml import CognitiveMemoryLayer

memory = CognitiveMemoryLayer(
    api_key="sk-...",
    base_url="http://localhost:8000",
    tenant_id="my-tenant",
    timeout=30.0,
    max_retries=3,
    retry_delay=1.0,
    verify_ssl=True,
)
```

## Config Object

Use `CMLConfig` for reusable or validated configuration:

```python
from cml import CognitiveMemoryLayer
from cml.config import CMLConfig

config = CMLConfig(
    api_key="sk-...",
    base_url="http://localhost:8000",
    tenant_id="my-tenant",
    timeout=30.0,
    max_retries=3,
    retry_delay=1.0,
    max_retry_delay=60.0,
    admin_api_key=None,
    verify_ssl=True,
)
memory = CognitiveMemoryLayer(config=config)
```

`CMLConfig` validates `base_url` (must be `http://` or `https://`), `timeout` (positive), and `max_retries` / `retry_delay` (non-negative).

## Priority Order

1. **Direct parameters** — Values passed to the constructor or `CMLConfig(...)`
2. **Environment variables** — `CML_API_KEY`, `CML_BASE_URL`, etc.
3. **.env file** — Loaded by python-dotenv when available
4. **Defaults** — `tenant_id`, `timeout`, `max_retries`, `retry_delay`, `verify_ssl` as in the table. `base_url` has no default; set `CML_BASE_URL` in `.env` or pass it.

## Testing (integration and e2e)

Integration and e2e tests use **`CML_TEST_URL`** (default `http://localhost:8000`) and **`CML_TEST_API_KEY`**. If unset, conftests use **`CML_BASE_URL`** and **`CML_API_KEY`** from the repository root `.env`. Set `CML_API_KEY` to the same value as the server's `AUTH__API_KEY` for local development (e.g. `test-key`). To run the CML API with test keys without changing `.env`, use: `docker compose -f docker/docker-compose.yml -f docker/docker-compose.test-key.yml up -d api` (see `docker/docker-compose.test-key.yml` in the repo root).

## Embedded Configuration

For **EmbeddedCognitiveMemoryLayer**, use `EmbeddedConfig` (or pass constructor args). For quick setup, `EmbeddedConfig` also accepts top-level convenience kwargs `db_path` and `embedding_provider` (e.g. `EmbeddedConfig(db_path="./my_memories.db", embedding_provider="local")`).

| Area | Options |
|------|--------|
| **convenience kwargs** | `db_path` (maps to `sqlite+aiosqlite:///<db_path>` in `database.database_url`), `embedding_provider` (sets `embedding.provider`, e.g. `"local"` \| `"mock"` \| `"openai"` \| `"openai_compatible"` \| `"vllm"` \| `"ollama"`) |
| **storage_mode** | `lite` (default), `standard`, `full` — only `lite` is implemented (SQLite + local embeddings) |
| **database** | `EmbeddedDatabaseConfig`: `database_url` (default SQLite), optional Neo4j/Redis |
| **embedding** | `EmbeddedEmbeddingConfig`: `provider`, `model` (set `EMBEDDING_INTERNAL__MODEL` in .env), `dimensions` (set `EMBEDDING_INTERNAL__DIMENSIONS` in .env; default 768), `api_key`, `base_url` |
| **llm** | `EmbeddedLLMConfig`: `provider`, `model` (set `LLM_INTERNAL__MODEL` in .env), `api_key`, `base_url` (any OpenAI-compatible endpoint) |
| **intrinsic** | `INTRINSIC__CACHE_DIR` env var: directory where `TieredIntrinsicStore` persists calibrated `.npz` `CrossSpaceProjector` weights and intrinsic artifacts across restarts (defaults to `.cache/cml_intrinsic` under the repo root) |
| **auto_consolidate** / **auto_forget** | Optional background tasks (default `False`) |
| **auto_dmn** | Run opportunistic idle Default Mode Network (REM consolidation + mind-wandering + outreach + two-tier homeostatic drive reflexes) loop in the background (default `False`) |
| **dmn_idle_quiet_seconds** | Seconds of foreground inactivity before embedded `auto_dmn` triggers a full bipartite mind-wandering cycle (default `300.0`, range `1.0`–`86400.0`; homeostatic reflexes use `drive_min_quiet_seconds = 30.0`) |

**Lite mode** uses SQLite (in-memory or file via `db_path`) and local sentence-transformers embeddings. **Standard** and **full** modes require PostgreSQL, Neo4j, and Redis and are not yet implemented in the SDK.

## Server-side feature flags and retrieval

Server behavior (write-time facts, retrieval timeouts, cached embeddings, batch embeddings, constraint extraction, subconscious recall, etc.) is controlled by **server** environment variables (`FEATURES__*`, `RETRIEVAL__*`, `SUBCONSCIOUS__*`), not by the SDK. The SDK does not set these; they are configured where the CML server runs. For the full list and defaults, see the main project [Usage Documentation — Configuration Reference](../../../docs/usage.md#configuration-reference).

Key server-side flags that affect SDK responses:

| Server Variable | Default | Effect on SDK |
|----------------|---------|---------------|
| `FEATURES__SUBCONSCIOUS_RECALL_ENABLED` | `true` | Enables Continuous Subconscious Associative Recall on `generate()` and `generate_stream()` (`subconscious=True` by default; pass `subconscious=False` to opt out per call). |
| `FEATURES__DMN_IDLE_ENABLED` | `true` | Enables the idle Default Mode Network (3-stage REM consolidation, bipartite mind-wandering, prospective trigger arming, proactive outreach, and evidence-pinned forgetting) in `dmn_status()`, `dmn_run()`, and background DMN scheduling. |
| `FEATURES__DMN_HOMEOSTATIC_DRIVES_ENABLED` | `true` | Enables the Homeostatic Drives allostatic internal motivation control plane (`dmn_drives()`, `DMNStatusResponse.drives`, effector routing on `dmn_run(..., effector=...)`, and continuous `social_inhibition` outreach gating). |
| `FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH` | `true` | Fast-paths `/memory/write_batch` (`write_batch()`) through System-1 GPU encoding at `>300 turns/s`, leaving multi-turn LLM extraction to `consolidate_windowed()`. |
| `FEATURES__WORKING_MEMORY_CONTEXT_BINDING_ENABLED` | `true` | Enables Redis-backed executive working memory (`WorkingMemoryManager`), populating `ReadResponse.working_memory` (`active_goals`, `active_subtasks`, `recent_errors`, `recent_turns`, `entity_focus`). |
| `FEATURES__CONSTRAINT_EXTRACTION_ENABLED` | `true` | When enabled, the server extracts cognitive constraints (goals, values, policies, states, causal rules) at write time. `ReadResponse.constraints` will contain constraint memories when a decision-style query triggers constraint retrieval. |
| `FEATURES__USE_LLM_CONSTRAINT_EXTRACTOR` | `true` | When on, constraints come from unified LLM extraction only; rule-based `ConstraintExtractor` is skipped. |
| `FEATURES__USE_LLM_SALIENCE_REFINEMENT` | `true` | When on, salience/importance come from unified extractor; rule-based boosts skipped. |
| `FEATURES__USE_LLM_WRITE_GATE_IMPORTANCE` | `true` | When on, gate importance comes from unified extractor; rule-based `_compute_importance` skipped. |
| `FEATURES__USE_LLM_PII_REDACTION` | `true` | When on, PII redaction uses unified extractor spans; regex PII detection skipped. |
| `FEATURES__USE_LLM_MEMORY_TYPE` | `true` | When on, memory type is classified by the LLM in the unified extraction call; when omitted in `write()`, the LLM's classification is used. API override still takes precedence. |
| `FEATURES__WRITE_TIME_FACTS_ENABLED` | `true` | Populates `ReadResponse.facts` with write-time facts (LLM or rule-based per `USE_LLM_WRITE_TIME_FACTS`). |
| `FEATURES__RETRIEVAL_TIMEOUTS_ENABLED` | `true` | Per-step and total retrieval timeouts; may affect result count if a step times out. |

### Subconscious Associative Recall (`SUBCONSCIOUS__*`)

Default thresholds and listener settings for `generate()`, `generate_stream()`, and `EmbeddedCognitiveMemoryLayer` subconscious streaming (can be overridden per request via `subconscious_mode`, `listener_mode`, `refractory_tokens`, `firing_threshold`, `max_injections`, and `strip_recall_tags`):

| Variable | Default | Description |
|----------|---------|-------------|
| `SUBCONSCIOUS__LISTENER_MODE` | `hybrid` | Signal listener mode (`token_window` \| `hidden_state` \| `hybrid`) |
| `SUBCONSCIOUS__INJECTION_STYLE` | `explicit_cue` | Injection style (`explicit_cue` \| `latent_steering` \| `side_channel_only`) |
| `SUBCONSCIOUS__PROBE_STRIDE_TOKENS` | `12` | Token stride between background resonance probes |
| `SUBCONSCIOUS__WINDOW_CLAUSES` | `2` | Trailing clauses retained in the rolling probe window |
| `SUBCONSCIOUS__FIRING_THRESHOLD` | `0.36` | Accumulated spreading-activation energy required to fire a recall |
| `SUBCONSCIOUS__NOISE_FLOOR` | `0.58` | Minimum similarity score below which candidate resonance is suppressed |
| `SUBCONSCIOUS__DECAY_LAMBDA` | `0.965` | Per-probe exponential decay applied to accumulated activation energy |
| `SUBCONSCIOUS__CONVERGENCE_BONUS` | `0.14` | Bonus activation added when multiple independent pathways converge |
| `SUBCONSCIOUS__REFRACTORY_TOKENS` | `80` | Minimum tokens between consecutive subconscious recall injections |
| `SUBCONSCIOUS__INITIAL_WARMUP_TOKENS` | `16` | Initial decoded token warmup before subconscious firing is allowed |
| `SUBCONSCIOUS__MAX_INJECTIONS_PER_TURN` | `3` | Maximum subconscious injections permitted in a single turn |
| `SUBCONSCIOUS__NOVELTY_MAX_COSINE` | `0.82` | Maximum cosine similarity allowed against already-injected cues |
| `SUBCONSCIOUS__NOVELTY_MAX_JACCARD` | `0.45` | Maximum token Jaccard overlap allowed against already-injected cues |
| `SUBCONSCIOUS__STRIP_RECALL_TAGS` | `true` | Strip internal `[Recalled: ...]` tags from user-facing response text |
| `SUBCONSCIOUS__RESONANCE_CACHE_TTL_SECONDS` | `60.0` | TTL (seconds) for cached per-tenant resonance projections |

### Default Mode Network (`DMN__*`)

Server-side (and default base settings for embedded `DMNWorker`) thresholds for idle detection, resource gating, synthesis confidence, prospective triggers, and proactive outreach:

| Variable | Default | Description |
|----------|---------|-------------|
| `DMN__IDLE_QUIET_SECONDS` | `300.0` | Seconds a tenant must have zero foreground activity before idle DMN activates (`1.0`–`86400.0`) |
| `DMN__POLL_INTERVAL_SECONDS` | `15.0` | Background DMN scheduler poll interval in seconds (`1.0`–`3600.0`) |
| `DMN__MAX_GPU_UTILIZATION_PCT` | `15.0` | Maximum local GPU SM utilization (%) permitted to start an opportunistic DMN cycle |
| `DMN__MIN_MEM_AVAILABLE_MB` | `4096` | Minimum host `MemAvailable` (MiB) required before starting a DMN cycle |
| `DMN__CHECK_INFERENCE_METRICS` | `true` | Probe local vLLM/SGLang `/metrics` to confirm zero active/waiting inference requests |
| `DMN__COOLDOWN_SECONDS` | `300.0` | Minimum cooldown (seconds) between consecutive automatic DMN cycles for a tenant |
| `DMN__MAX_PAIRS_PER_CYCLE` | `6` | Maximum bipartite (recent episode × distant graph node) pairs evaluated per DMN cycle (`1`–`32`) |
| `DMN__MAX_LLM_CALLS_PER_CYCLE` | `4` | Hard cap on internal LLM synthesis calls per DMN cycle (`1`–`20`) |
| `DMN__MAX_TOKENS_PER_HOUR` | `20000` | Maximum estimated LLM tokens a tenant's background DMN loop may spend per hour |
| `DMN__MIN_SYNTHESIS_CONFIDENCE` | `0.72` | Minimum validated LLM confidence required to persist a DMN synthesis insight |
| `DMN__OUTREACH_MIN_CONFIDENCE` | `0.80` | Minimum confidence required for a high-urgency insight to enter proactive outreach |
| `DMN__MAX_OUTREACH_PER_DAY` | `5` | Maximum proactive outreach alerts enqueued per tenant per 24-hour window |
| `DMN__OUTREACH_COOLDOWN_HOURS` | `48.0` | Hours to suppress duplicate or dismissed proactive outreach topics |
| `DMN__PROSPECTIVE_DEFAULT_MAX_FIRES` | `1` | Default number of times an armed DMN prospective trigger fires before consumption |
| `DMN__PROSPECTIVE_TTL_DAYS` | `30` | Days before an unfired DMN prospective trigger automatically expires |
| `DMN__RUN_REM_CONSOLIDATION` | `true` | Run Stage-1 episodic-to-semantic consolidation before Stage-2 DMN mind-wandering |
| `DMN__RUN_REM_FORGETTING` | `true` | Run Stage-3 evidence-pinned forgetting/compression after DMN mind-wandering |
| `DMN__FORGETTING_GRACE_DAYS` | `7` | Minimum age (days) before consolidated episodic records are eligible for REM pruning |
| `DMN__OUTREACH_WEBHOOK_URL` | `null` | Optional HTTPS webhook URL for pushing high-urgency DMN proactive outreach payloads |
| `DMN__OUTREACH_WEBHOOK_SECRET` | `null` | HMAC-SHA256 signing secret for `X-CML-Signature` headers on outbound DMN webhooks |
| `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` | `[]` | Optional allowlist of hostnames permitted for outbound DMN outreach webhooks |
| `DMN__DRIVES_ENABLED` | `true` | Enable homeostatic drive tracking, lazy analytical drift, and drive-triggered effector routing |
| `DMN__DRIVE_MIN_QUIET_SECONDS` | `30.0` | Minimum foreground quiet seconds before a fast homeostatic reflex cycle may run (two-tier scheduling vs `DMN__IDLE_QUIET_SECONDS = 300.0`) |
| `DMN__DRIVE_ACTIVATION_THRESHOLD` | `0.65` | Drive pressure threshold above which a homeostatic reflex cycle is recommended/triggered |
| `DMN__DRIVE_SATIATION_THRESHOLD` | `0.25` | Target satiation threshold below which an active homeostatic drive is considered resolved |
| `DMN__DRIVE_REFLEX_COOLDOWN_SECONDS` | `45.0` | Minimum cooldown (seconds) between consecutive homeostatic reflex cycles for a tenant |
| `DMN__UNCONSOLIDATED_FULL_LOAD_EPISODES` | `16` | Unconsolidated episode delta corresponding to full (`1.0`) `unconsolidated_load` drive pressure |
| `DMN__GOAL_URGENCY_RISE_HALF_LIFE_SECONDS` | `3600.0` | Half-life (seconds) controlling how quickly `goal_urgency` rises with open goals over time |
| `DMN__EPISTEMIC_DECAY_HALF_LIFE_SECONDS` | `86400.0` | Half-life (seconds) controlling decay of `epistemic_uncertainty` |
| `DMN__SOCIAL_INHIBITION_HALF_LIFE_SECONDS` | `7200.0` | Half-life (seconds) controlling decay of `social_inhibition` after proactive outreach |
| `DMN__SOCIAL_INHIBITION_SUPPRESS_THRESHOLD` | `0.85` | Continuous `social_inhibition` threshold above which proactive outreach is suppressed (`outreach_suppressed=True`) |
| `DMN__PREWARM_INFERENCE_KV_CACHE` | `false` | Pre-warm `SynapticKVManager` / inference KV prefixes during `goal_preparation` effector runs |

## LLM Internal (server-side & embedded, enabled by default)

The CML server and embedded engine enable **`LLM_INTERNAL__*`** by default (`FEATURES__USE_LLM_ENABLED=true`) across unified write extraction, `consolidate_windowed()`, Stage-1 multi-angle query expansion (`FEATURES__LLM_MULTI_ANGLE_EXPANSION_ENABLED=true`), Stage-2 judged candidate delivery (`FEATURES__LLM_JUDGED_DELIVERY_ENABLED=true`), reconsolidation, and `QueryClassifier`. Point `LLM_INTERNAL__*` to **any OpenAI-compatible external or internal endpoint** (OpenAI, OpenRouter, vLLM, SGLang, Ollama, or local `llama-server`), while bulk `/memory/write_batch` automatically fast-paths through System-1 GPU encoding (`FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true`).

| Variable | Description |
|----------|-------------|
| `LLM_INTERNAL__PROVIDER` | Provider (`openai_compatible`, `openai`, `ollama`, `vllm`, `sglang`, `gemini`, `anthropic`) |
| `LLM_INTERNAL__MODEL` | Model name (e.g. `gpt-4o-mini`, `google/gemini-2.5-flash`, `qwen3.8-27b`) |
| `LLM_INTERNAL__BASE_URL` | Base URL for any OpenAI-compatible endpoint (e.g. `https://openrouter.ai/api/v1`, `http://localhost:8000/v1`) |
| `LLM_INTERNAL__API_KEY` | API key (falls back to `OPENAI_API_KEY` / `OPENROUTER_API_KEY`, or `"dummy"` for local servers) |
| `LLM_INTERNAL__EXTRA_BODY` | Optional JSON object merged into chat-completion requests (e.g. `{"reasoning":{"enabled":false}}`) |

If not set, the server uses default `LLM_INTERNAL__*` settings from configuration. Useful for bulk ingestion (e.g. Locomo evaluation) where a smaller model speeds up internal tasks.

### Internal LLM Call Counts (default settings)

With default feature flags, approximate internal LLM calls per operation:

| Operation | Calls |
|-----------|-------|
| **Write** | ~1 (1 per chunk via UnifiedWritePathExtractor) |
| **Read** | 1–2 (QueryClassifier + optional Reranker when constraints present) |
| **Process Turn** | ~5–10 (retrieve + 2 writes + reconsolidation) |

For a full breakdown (why turn exceeds read+write, reconsolidation, etc.), see the main project [Usage Documentation — Internal LLM Call Counts](../../../docs/usage.md#internal-llm-call-counts-default-settings).

## Versioning

The project follows [Semantic Versioning](https://semver.org/) (MAJOR.MINOR.PATCH):

- **MAJOR** — Breaking API changes (removed methods, changed required parameters or return types)
- **MINOR** — New features, backwards compatible (new methods, optional parameters)
- **PATCH** — Bug fixes, performance, documentation

See [CHANGELOG.md](../CHANGELOG.md) for version history.

