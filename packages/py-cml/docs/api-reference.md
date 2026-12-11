# API Reference

## CognitiveMemoryLayer (Sync Client)

### Constructor

```python
CognitiveMemoryLayer(
    api_key: str | None = None,
    base_url: str = "http://localhost:8000",
    tenant_id: str = "default",
    *,
    config: CMLConfig | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    verify_ssl: bool = True,
)
```

Set `CML_API_KEY` in `.env` or pass it directly. Use `with CognitiveMemoryLayer(...) as memory:` or call `memory.close()` when done. To source base URL from env, create `CMLConfig()` (which reads `CML_BASE_URL`) and pass `config=...`.

### Methods

- **write(content, \*, context_tags, session_id, memory_type, namespace, metadata, turn_id, agent_id, timestamp, eval_mode=False, media=None)** → `WriteResponse` — Store new memory. Server enforces content length 1–100,000 characters. Request `metadata` is merged into the stored record; recognized metadata keys (supported identically in server and `EmbeddedCognitiveMemoryLayer` / `SQLiteMemoryStore`) include:
  - `write_intent`: `"submit"` | `"repair"` | `"retry"` | `"reverify"` | `"revert"` | `"deliberate_revert"` | `"restore"`. `"repair"` / `"retry"` / `"reverify"` preserve distinct episodic lineage with `prior_episode_id` and `supersedes_id` instead of collapsing identical content hashes (`"repair"` supersedes the prior episode). `"revert"` / `"deliberate_revert"` / `"restore"` stamp `swap_clause` (`transition="deliberate_revert"`, `prior_retired_id`) to intentionally reactivate retired/deleted content; unattributed replays of retired/deleted content hashes without revert intent automatically quarantine (`epistemic_state="quarantined"`, `resurrection_detected=True`, `transition="resurrection_quarantined"`).
  - `logical_id`, `attempt_id`, `worker_id`, `outcome`: attempt-scoped dedup isolation across `SQLiteMemoryStore` and `WriteGate`, enabling micro-sleep `CONFLICT:ATTEMPT_IDENTITY` collision detection (`detect_attempt_identity_collisions()` flagging `cancel_after_success` and `duplicate_attempt_identity`).
  - `evidence_kind`: `"artifact_read"` | `"external_receipt"` | `"silence_inference"` (with optional `last_verified_ts` ISO timestamp driving half-life recall decay for `silence_inference` claims).
  - `verification_pin`: dict `{"contract_id": str, "version": str, "pinned_at": str, "ttl_seconds": float}` binding a claim to a contract version; evaluates at serve time to `verified_pinned:<id>@<ver>` while valid or `stale_verified` (`[stale-verified — pin expired]`) once expired.
  - `actor_lineage`, `verifier_lineage`, `validator_runs`, `validator_disagreements`: when `actor_lineage == verifier_lineage`, the claim is flagged `echo_verified` (`[echo-verified — same-lineage witness]`); independent verification confidence is capped under the rule-of-three (`validator_runs >= 3, validator_disagreements == 0`).
  - `cited` & `source_ref`: when `cited=True`, `normalize_write_provenance_metadata()` checks `source_ref` (allowing addressable URIs, paths, hashes, or typed IDs) and demotes unaddressable prose citations to `provenance_kind="reconstructed"` (`cited=False`, `advisory_only=True`, `"epistemic:reconstructed"`).
  - `commit_status`, `expires_at`, `receipt_ref`: `"simulated"` | `"confirmed"` | `"expired_intention"` (`evaluate_commit_status()` isolates unconfirmed/expired plans from semantic promotion and stamps `simulated_intent` / `expired_intention`).
  - `supersession_key` & `caveat_state`: `"failed"` | `"resolved"` — resolved records archive obsolete failure notes with `caveat_superseded_by` while preserving `get_by_id` auditability.
  - `expected_version`: optimistic write-boundary CAS on `upsert()` — stale revisions quarantine under `:version_conflict:` (`version_conflict=True`) without overwriting live state.
  - `claim_polarity="negative"` & `search_radius`: scopes absence claims (`negative_scope_status="scoped_negative" | "unscoped_negative"`, `unscoped_negative` marker, compaction `dropped_search_radius` guard).
  - `attention_delta` & `is_correction`/`cost_anchor`: `attention_delta="state_changed" | "observed_only" | "no_effect"` demotes zero-delta heartbeat logs; `is_correction=True` + `cost_anchor` preserves `cost_anchors` (or flags `cost_stripped` / `cost_stripped_advisory`).
  - `evidence_depth`, `evidence_class="ACK_ONLY"`, `checked_at`/`claim_volatility`: `evidence_depth` (`"user_entry_point" | "api_status" | "never_checked"` -> `shallow_verified`), `ACK_ONLY` (`silence_inferred`), and `claim_volatility` (`"volatile" | "slowly_moving" | "stable"` + `checked_at` -> `stale_verified` past `2x` TTL).
  - `epistemic_state`: `"pending"` (or `"unverified"` / `"quarantined"`) — quarantines pre-resolution hypotheses/episodes from default `read()` results and consolidation until promoted or queried with `include_pending=True`.
  - `source_trust`: `"untrusted_external"` — quarantines third-party/external text (`skip_llm_extraction=True`, coerced to `episodic_event`) so it cannot create or override operator constraints, preferences, or `user:*` facts.
  - `anomaly_flag` (or `anomaly_lane`): `True` — protects surprise/anomaly episodes from premature forgetting decay and boosts anomaly-lane retrieval prioritization.
  Optional `memory_type` overrides automatic classification. When omitted and `FEATURES__USE_LLM_ENABLED` is true (server default), the LLM classifies the type in the unified extraction call. Optional `timestamp` (datetime) for event time; defaults to now. Optional `media` accepts a list of Perirhinal multimodal sensory attachments (`url`/`path`/`base64`/`caption`). When **eval_mode=True**, the client sends `X-Eval-Mode: true` and the response includes `eval_outcome` ("stored"|"skipped") and `eval_reason` (write-gate reason). Server-side: ~1 internal LLM call per chunk (default settings).
- **read(query, \*, max_results, context_filter, memory_types, since, until, response_format="packet", user_timezone, namespace, fast_mode=False, target_model=None, include_pending=False)** → `ReadResponse` — Search for memories. Optional timezone string e.g. `"America/New_York"` for "today" filters, optional `namespace` for strict namespace isolation, `fast_mode=True` to skip extra LLM query-probing hops, and `include_pending=True` to include quarantined `epistemic_state="pending"` (or `"unverified"` / `"quarantined"`) memories that are excluded by default.
- **read_stream(query, \*, max_results, context_filter, memory_types, since, until, user_timezone, fast_mode=False, target_model=None, include_pending=False)** → `Iterator[MemoryItem]` (Async: `AsyncIterator[MemoryItem]`) — Stream memories via Server-Sent Events (SSE). Useful for progressive UI rendering. Set `include_pending=True` to include quarantined pending memories.
- **read_safe(..., include_pending=False)** → `ReadResponse` — Wraps `read()` (forwarding `include_pending`, `fast_mode`, `target_model`, etc.) and returns an empty response object instead of raising `ConnectionError` or `TimeoutError`. Use for non-critical injections.
- **turn(user_message, \*, assistant_response, session_id, max_context_tokens=1500, timestamp, user_timezone=None)** → `TurnResponse` — Process a turn; retrieve context and optionally store exchange. Optional `timestamp` (datetime) for event time; defaults to now. Optional `user_timezone` for retrieval "today"/"yesterday" (e.g. `"America/New_York"`). Server-side: ~5–10 internal LLM calls (retrieve + 2 writes + reconsolidation). See [Configuration](configuration.md) for breakdown.
- **update(memory_id, \*, text, confidence, importance, metadata, feedback)** → `UpdateResponse` — Update an existing memory. Passing `feedback="incorrect"` also triggers derived-tombstone propagation (`propagate_tombstones`) across derived chapter gists, Proustian cues, prospective indexes, and semantic facts.
- **forget(\*, memory_ids, query, before, action="delete")** → `ForgetResponse` — Forget memories. At least one of `memory_ids`, `query`, or `before` is required. Automatically propagates tombstones/invalidations (`propagate_tombstones`) to derived records referencing the forgotten source episodes across `chapter_gist`, `proustian_cue`, `prospective_index`, and `semantic_facts` (both server Postgres/fact-store and embedded `SQLiteMemoryStore`/`SQLiteFactStore`).
- **consolidate_windowed(\*, session_id=None, max_episodes=2000, use_llm=None, namespace=None)** → `WindowConsolidateResponse` — Run Windowed Micro-Sleep Consolidation (Hyperedge Engrams, Grounded Proustian Cue Pointers, Conway Tier-2 Chapter Gists, and Tier-3 Persistent DMN Self-Profiles), optionally scoped to `namespace`.
- **feedback(outcome_reward, \*, expected_reward=0.5, query=None, memory_ids=None, correction_text=None, preferred_steps=None, session_id=None)** → `FeedbackResponse` — Submit VTA Dopaminergic Reward Prediction Error (RPE) feedback to adjust synaptic weights, mark conflicting memories `labile`, and compile Basal Ganglia Procedural Skill playbooks.
- **simulate(scenario, \*, max_results=12, context_filter=None)** → `SimulateResponse` — Execute Hippocampal Forward Preplay / Counterfactual Simulation against stored constraints, DMN self-profiles, and procedural pitfalls.
- **stats()** → `StatsResponse` — Memory statistics.
- **health()** → `HealthResponse` — Server health check.
- **get_context(query, \*, max_results=10, context_filter, memory_types, since, until, user_timezone, namespace)** → `str` — Formatted LLM context string.
- **create_session(\*, name, ttl_hours=24, metadata)** → `SessionResponse`
- **get_session_context(session_id)** → `SessionContextResponse` — Session context is scoped to memories with that `session_id` when provided.
- **session(\*, name, ttl_hours=24, metadata)** → context manager yielding `SessionScope`/`AsyncSessionScope` — session wrapper methods inject `session_id`; `SessionScope.write()` uses `/session/{session_id}/write`, `SessionScope.read(..., include_pending=False)` uses `/session/{session_id}/read`, and `SessionScope.write_batch()` propagates `session_id` across batch turns.
- **delete_all(\*, confirm=False)** → `int` — Delete all memories; requires confirm=True. Requires admin API key. Server implements DELETE /api/v1/memory/all.
- **remember(content, \*\*kwargs)** — Alias for write. Also accepts `timestamp` and `eval_mode` parameters.
- **search(query, \*\*kwargs)** — Alias for read (supports `namespace`).

### Admin & Batch Methods

**Existing admin methods:**

- **consolidate(\*, tenant_id, user_id)** → `dict[str, Any]` — Trigger memory consolidation (episodic → semantic). Requires admin API key.
- **run_forgetting(\*, tenant_id, user_id, dry_run=True, max_memories=5000)** → `dict[str, Any]` — Trigger active forgetting cycle.
- **reconsolidate(\*, tenant_id, user_id)** → `dict[str, Any]` — Release all labile state for a tenant (no belief revision). Requires admin API key.
- **admin_consolidate(user_id)** → `dict[str, Any]` — Direct admin route helper for `POST /admin/consolidate/{user_id}`.
- **admin_forget(user_id, \*, dry_run=True)** → `dict[str, Any]` — Direct admin route helper for `POST /admin/forget/{user_id}`.
- **write_batch(turns, \*, session_id=None, namespace=None, eval_mode=False)** → `WriteBatchResponse` — High-throughput server-side batch ingestion (`POST /memory/write_batch`) with `>300 turns/s` System-1 encoding, automatic `500`-turn HTTP chunking + response aggregation, and `WriteBatchTurn` inputs (`content`, `memory_type`, `namespace`, `context_tags`, `session_id`, `metadata`, `turn_id`, `timestamp`). When **eval_mode=True**, sends `X-Eval-Mode: true` and populates `eval_outcomes` and per-turn `eval_details` (`WriteGate` audit). Available across sync, async, embedded, `NamespacedClient`, and `SessionScope` clients.
- **batch_write(items, \*, session_id, namespace)** → `list[WriteResponse]` — Write multiple memories sequentially (retained for backward compatibility).
- **batch_read(queries, \*, max_results, response_format)** → `list[ReadResponse]` — Execute multiple read queries.
- **list_tenants()** → `DashboardTenantsResponse` — List all tenants with memory/fact/event counts and last activity.
- **component_health()** → `DashboardComponentsResponse` — Detailed health status of all CML components.
- **with_namespace(namespace)** → `NamespacedClient` — Create a namespace-scoped view (`NamespacedClient` / `AsyncNamespacedClient` automatically inject `namespace` into `write`, `write_batch`, `batch_write`, `update`, `read`, `read_stream`, `get_context`, `search`, and `consolidate_windowed`, and forward `user_timezone`/`timestamp` on read/turn helpers).
- **iter_memories(\*, memory_types, status, batch_size)** → `Iterator[MemoryItem]` — Paginated iteration over memories.

**New dashboard admin methods:**

- **dashboard_overview(\*, tenant_id)** → `DashboardOverview` — Get comprehensive dashboard overview stats.
- **dashboard_memories(\*, tenant_id, page=1, per_page=25, type, status, search, sort_by="written_at", order="desc")** → `DashboardMemoryListResponse` — Paginated memories list.
- **dashboard_memory_detail(memory_id)** → `DashboardMemoryDetail` — Full detail for a single memory record.
- **dashboard_facts(\*, tenant_id, category, current_only=True, limit=50, offset=0)** → `DashboardFactListResponse` — List semantic facts for dashboard.
- **dashboard_invalidate_fact(fact_id)** → `dict[str, Any]` — Invalidate a semantic fact.
- **dashboard_export_memories(\*, tenant_id)** → `list[dict[str, Any]]` — Export memories as JSON rows.
- **dashboard_timeline(\*, tenant_id, days=30, metric="memories")** → `DashboardTimelineResponse` — Timeline data for charts.
- **dashboard_neo4j_config()** → `GraphNeo4jConfigResponse` — Neo4j connection configuration for frontend graph visualizer.
- **get_sessions(\*, tenant_id)** → `DashboardSessionsResponse` — List active sessions from Redis with TTL and counts.
- **get_rate_limits()** → `DashboardRateLimitsResponse` — Current rate-limit bucket usage per API key.
- **get_request_stats(\*, hours=24)** → `RequestStatsResponse` — Hourly request volume over the last N hours.
- **get_graph_stats()** → `GraphStatsResponse` — Knowledge graph statistics from Neo4j.
- **graph_overview(\*, tenant_id, scope_id=None)** → `GraphExploreResponse` — Tenant overview subgraph for quick visualization.
- **explore_graph(\*, tenant_id, entity, scope_id="default", depth=2)** → `GraphExploreResponse` — Explore knowledge graph neighborhood.
- **search_graph(query, \*, tenant_id, limit=25)** → `GraphSearchResponse` — Search entities by name pattern.
- **get_config()** → `DashboardConfigResponse` — Application configuration snapshot.
- **update_config(updates)** → `dict` — Set runtime configuration overrides stored in Redis.
- **get_labile_status(\*, tenant_id)** → `DashboardLabileResponse` — Reconsolidation / labile memory status.
- **test_retrieval(query, \*, tenant_id, max_results=10, context_filter, memory_types, response_format="list")** → `DashboardRetrievalResponse` — Test retrieval via dashboard API.
- **get_jobs(\*, tenant_id, job_type, limit=50)** → `DashboardJobsResponse` — List recent job history.
- **reset_database(\*, confirm=False)** → `dict` — Reset database.
- **bulk_memory_action(memory_ids, action)** → `dict` — Apply bulk actions to memories.

All admin methods require `CML_ADMIN_API_KEY` to be configured. They are available on both `CognitiveMemoryLayer` / `AsyncCognitiveMemoryLayer` and their `NamespacedClient` / `AsyncNamespacedClient` wrappers.

### Temporal Fidelity

The optional `timestamp` parameter in `write()`, `turn()`, and `remember()` enables **temporal fidelity** for historical data replay:

```python
from datetime import datetime, timezone

# Store a memory with a specific event timestamp
historical_time = datetime(2023, 6, 15, 14, 30, 0, tzinfo=timezone.utc)
memory.write(
    "User mentioned preferring dark mode",
    timestamp=historical_time
)

# Process a turn with a specific timestamp (e.g., for benchmark evaluation)
memory.turn(
    user_message="Hello",
    assistant_response="Hi there!",
    timestamp=historical_time
)
```

When `timestamp` is not provided, it defaults to the current time. This feature is particularly useful for:
- Benchmark evaluations (e.g., Locomo) that replay historical conversations
- Importing historical data with correct event times
- Testing temporal reasoning capabilities

### Eval mode (write gate)

For benchmark or evaluation scripts, use **eval_mode=True** on `write()`, `remember()`, or `write_batch()` so the server returns whether each write was stored or skipped and why:

```python
resp = memory.write("User said okay.", eval_mode=True)
print(resp.eval_outcome)  # "stored" or "skipped"
print(resp.eval_reason)   # e.g. "1 chunk(s) stored" or "Below novelty threshold: ..."

batch_resp = memory.write_batch(
    [{"content": "User said okay."}],
    eval_mode=True,
)
print(batch_resp.eval_outcomes)  # per-turn outcome summary
print(batch_resp.eval_details)   # per-turn WriteGate audit reasons
```

Use this to aggregate gating statistics (e.g. stored vs skipped counts and skip reasons) when running evaluations. Works with sync, async, and embedded clients.

## AsyncCognitiveMemoryLayer

Same methods as sync client, all async. Use `async with AsyncCognitiveMemoryLayer(...) as memory:` then `await memory.write(...)` etc.

## EmbeddedCognitiveMemoryLayer

Same API as async client (including `write_batch`, `consolidate_windowed`, `feedback`, `simulate`, `read(..., response_format=..., target_model=..., include_pending=False)`, `namespace` isolation on reads/consolidate, and `media=` on `write`). Use `async with EmbeddedCognitiveMemoryLayer()` or pass `db_path` for persistence. Backed by SQLite (with composite `idx_memories_tenant_hash` and `idx_memories_tenant_key` indexes) + `FTS5` BM25 + `SQLiteFactStore` + `SQLiteGraphStore` + Bipartite Cortical Hypergraph PPR, with AGM belief revision (`supersedes_id`, `valid_from`/`valid_to`, `:SUPERSEDES`/`:CONTRADICTS` graph lineage, `exclude_expired=True` filtering, `write_intent` dedup lineage, `swap_clause` anti-resurrection quarantine, `(logical_id, attempt_id)` attempt-scoped dedup isolation, `normalize_write_provenance_metadata()` citation addressability gate, derived tombstone propagation on `forget()` / `update(feedback="incorrect")`, conditional scope constraints, epistemic compaction fidelity, and System-1 deterministic entity/relation extraction).

## CMLIntrinsicClient & AsyncCMLIntrinsicClient

High-level Multi-Model ActiveCML integration helpers (`from cml import CMLIntrinsicClient, AsyncCMLIntrinsicClient`):
- **`chat_openai(user_message, *, openai_client, model, session_id=..., auto_turn=...)`** — Injects APC `<synaptic_memory_kv_prefix>`, model-aligned `logit_bias` (automatically retrying without `logit_bias` if a local serving engine rejects it), and vLLM LoRA adapter routing.
- **`chat_anthropic(user_message, *, anthropic_client, model, ...)`** — Injects Anthropic ephemeral `cache_control` system blocks.
- **`chat_gemini(user_message, *, gemini_client, model, ...)`** — Injects Gemini `system_instruction` memory blocks.
- **`register_hf_model(model_id, model, tokenizer)` / `calibrate_hf_model(...)` / `distill_hf_lora(...)` / `chat_hf(...)`** — Full 4-depth white-box HuggingFace execution (`DynamicCache` KV + `CrossSpaceProjector`/`CAA` steering + `kNN-LM` + `MultiTenantLoRALinear`).
- **`memory.generate(...)` & `memory.calibrate_intrinsic(...)`** — Direct wrappers for `POST /api/v1/memory/generate` and `POST /api/v1/memory/intrinsic/calibrate`.

## Models & Top-Level Exports

All primary contract enums and response/batch models are exported directly from `cml`: `MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`, `ReadResponse`, `WriteResponse`, `WriteBatchTurn`, `WriteBatchResponse`, `TurnResponse`, `WindowConsolidateResponse`, `FeedbackResponse`, and `SimulateResponse`.

- **MemoryType** — `EPISODIC_EVENT`, `SEMANTIC_FACT`, `PREFERENCE`, `CONSTRAINT`, `STATE_TRANSITION`, `GOTCHA`, `PROCEDURE`, `CONVERSATION`, `MESSAGE`, etc.
- **MemoryStatus** — `ACTIVE`, `SILENT`, `COMPRESSED`, `ARCHIVED`, `DELETED`
- **MemorySource** — `USER_EXPLICIT`, `AGENT_INFERRED`, etc.
- **OperationType** — `ADD`, `UPDATE`, `DELETE`, `NOOP`, `REINFORCE`, `DECAY`
- **MemoryItem** — `id`, `text`, `type`, `confidence`, `relevance`, `timestamp`, `metadata`
- **ReadMemoryRequest (`ReadRequest`)** — `query`, `max_results`, `context_filter`, `memory_types`, `since`, `until`, `response_format` (wire alias `format`), `user_timezone`, `namespace`, `fast_mode=False`, `include_pending=False`, `target_model=None`.
- **WriteResponse** — `success`, `memory_id`, `chunks_created`, `message`; when `eval_mode` was used, optional `eval_outcome` (`"stored"`|`"skipped"`) and `eval_reason`.
- **WriteBatchTurn / WriteBatchResponse** — batch turn input (`content`, `memory_type`, `namespace`, `context_tags`, `session_id`, `metadata`, `turn_id`, `timestamp`) and aggregated response (`success`, `turns_processed`, `chunks_created`, `message`, `eval_outcomes`, `eval_details`).
- **ReadResponse** — `context`, `memories`, `facts`, `preferences`, `episodes`, `constraints`, `warnings`, `open_questions`, `sufficiency`, `retrieval_meta`, `intrinsic_injection` (ActiveCML convenience property), plus helpers and Round-3 retrieval/provenance metadata:
  - `working_memory` — returns the Redis-backed executive working-memory slice (`active_goals`, `active_subtasks`, `recent_errors`, `recent_turns`, `entity_focus`) from `retrieval_meta` when present.
  - `state_transitions` — typed list of `MemoryItem` records with `type == MemoryType.STATE_TRANSITION`.
  - `gotchas` — typed list of `MemoryItem` records with `type == MemoryType.GOTCHA`.
  - `format_invariant_constraints(header=...)` — renders `constraints` and `gotchas` as a structured hard-invariant system-prompt block (`[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]`).
  - `retrieval_meta["completeness_manifest"]` — serve-path completeness & population-conservation oracle containing `candidates_considered`, `count_rendered`, `pending_excluded`, `pending_rendered`, `tombstones_hidden`, `dropped_by_budget_or_rank`, `include_pending`, `is_complete_view`, `population_conserved`, `run_id`, `probe_ts`, and `scope_hash`.
  - `retrieval_meta["typed_constraints"]` — structured typed constraint list (`constraint_id`, `source_id`, `scope`, `modality`, `enforcement` (`"mandatory"` | `"advisory"`), `serve_status_marker`, `text`) consumed by `enforce_mandatory_constraints(..., resource_scope=...)` and `arbitrate_register_vs_summary(packet, proposed_action, resource_scope=...)`.
  - `retrieval_meta["prefix_stability"]` — emitted when `MemoryPacketBuilder.to_llm_context(..., prefix_stable=True)` orders durable blocks before volatile blocks for KV-cache reuse (`prefix_stable`, `stable_prefix_hash`, `stable_chars`, `volatile_chars`).
  - `item.metadata["serve_status_marker"]` (on each `MemoryItem` in `memories`/`constraints`/etc.) — one of `verified_active`, `verified_pinned:<id>@<ver>`, `stale_verified`, `echo_verified`, `silence_inferred`, `shallow_verified`, `simulated_intent`, `expired_intention`, `unscoped_negative`, `cost_stripped_advisory`, `reconstructed_provenance`, `stale_witness`, `dangling_pointer`, `advisory_silently_resolved`, `advisory_only`, `provenance_discounted`, `provenance_orphaned`, or `quarantined:<state>`.
- **WindowConsolidateResponse, FeedbackResponse, SimulateResponse** — typed Whole-Brain responses.
- **DashboardFactItem / DashboardFactListResponse** — typed semantic fact responses used by `dashboard_facts()`.
- **TurnResponse, UpdateResponse, ForgetResponse, StatsResponse, HealthResponse, SessionResponse, SessionContextResponse** — See docstrings in `cml.models`.

## Exceptions

All inherit from **CMLError**. **AuthenticationError** (401), **AuthorizationError** (403), **NotFoundError** (404), **ValidationError** (422), **RateLimitError** (429, has retry_after), **ServerError** (5xx), **CMLConnectionError**, **CMLTimeoutError** (also exported as **ConnectionError** and **TimeoutError** for backward compatibility; prefer the CML-prefixed names to avoid shadowing Python builtins). Use str(e) for full message with suggestion.

## Configuration

**CMLConfig** — api_key, base_url, tenant_id, timeout, max_retries, retry_delay, admin_api_key, verify_ssl. See [Configuration](configuration.md) for env vars.

### Internal LLM Usage

With default server settings: write uses ~1 internal LLM call per chunk; read uses 1–2 calls (query classification + optional constraint reranking); turn uses ~5–10 calls (retrieve + 2 writes + reconsolidation). Full breakdown in [Configuration — Internal LLM Call Counts](configuration.md#internal-llm-call-counts-default-settings).
