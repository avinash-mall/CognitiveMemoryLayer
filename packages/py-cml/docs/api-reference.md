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
  - `evidence_depth`, `evidence_class="ACK_ONLY"`, `checked_at`/`claim_volatility`, `last_verified_at`/`audit_max_age_seconds`/`audit_ttl_seconds`: `evidence_depth` (`"user_entry_point" | "api_status" | "never_checked"` -> `shallow_verified`), `ACK_ONLY` (`silence_inferred`), `claim_volatility` (`"volatile" | "slowly_moving" | "stable"` + `checked_at` -> `stale_verified` past `2x` TTL), and `last_verified_at` exceeding `audit_max_age_seconds`/`audit_ttl_seconds` (`unaudited_stale` / `[unaudited — verification expired]`).
  - `scope:*` & `axis:*` semantic-fact tags: `SemanticFactStore` and `SQLiteFactStore` support `scope:*` (`relation:scoped_parallel`), `axis:*` / `relation:composes` (`relation:composes`), warranted `valid_to` expiry (`retirement:time_expired` / `retirement:time_warranted`), same-scope `retirement:contradiction`, and `get_fact(..., scope=...)`.
  - `epistemic_state`: `"pending"` (or `"unverified"` / `"quarantined"`) — quarantines pre-resolution hypotheses/episodes from default `read()` results and consolidation until promoted or queried with `include_pending=True`.
  - `source_trust`: `"untrusted_external"` — quarantines third-party/external text (`skip_llm_extraction=True`, coerced to `episodic_event`) so it cannot create or override operator constraints, preferences, or `user:*` facts.
  - `anomaly_flag` (or `anomaly_lane`): `True` — protects surprise/anomaly episodes from premature forgetting decay and boosts anomaly-lane retrieval prioritization.
  Optional `memory_type` overrides automatic classification. When omitted and `FEATURES__USE_LLM_ENABLED` is true (server default), the LLM classifies the type in the unified extraction call. Optional `timestamp` (datetime) for event time; defaults to now. Optional `media` accepts a list of Perirhinal multimodal sensory attachments (`url`/`path`/`base64`/`caption`). When **eval_mode=True**, the client sends `X-Eval-Mode: true` and the response includes `eval_outcome` ("stored"|"skipped") and `eval_reason` (write-gate reason). Server-side: ~1 internal LLM call per chunk (default settings).
- **read(query, \*, max_results, context_filter, memory_types, since, until, response_format="packet", user_timezone, namespace, fast_mode=False, target_model=None, include_pending=False, probe_only=False)** → `ReadResponse` — Search for memories. Optional timezone string e.g. `"America/New_York"` for "today" filters, optional `namespace` for strict namespace isolation, `fast_mode=True` to skip extra LLM query-probing hops, `include_pending=True` to include quarantined `epistemic_state="pending"` (or `"unverified"` / `"quarantined"`) memories that are excluded by default, and `probe_only=True` (`POST /api/v1/memory/read`) to run a completely side-effect-free speculative recall probe (ideal for external bridges like OpenClaw's `active_cml_bridge.py` probing mid-`<think>` before deciding whether a candidate crosses a novelty/relevance gate): skips `SalienceActivityTracker.track_foreground()` (neither resets `quiet_seconds` nor preempts in-flight background DMN cycles), forces `record_access=False` (no `access_count` bumps), preserves `dmn_prospective` trigger `"armed"` fire budgets until an actual committed `probe_only=False` delivery, and skips `CONTRADICTION_JOURNAL` / `HomeostaticDriveController` mutations. In `EmbeddedCognitiveMemoryLayer`, `read(..., record_access: bool | None = None, probe_only: bool = False)` also controls self-witnessing recency updates (`record_access=False`, `probe_only=True`, and `include_pending=True` default probes never mutate `access_count` or `last_accessed_at`). Also resolves `supersedes_id` / `superseded_by_id` correction chains (`_resolve_supersession_window` up to depth `4`) and hides superseded ancestors via `tombstones_hidden`.
- **read_stream(query, \*, max_results, context_filter, memory_types, since, until, user_timezone, fast_mode=False, target_model=None, include_pending=False, probe_only=False)** → `Iterator[MemoryItem]` (Async: `AsyncIterator[MemoryItem]`) — Stream memories via Server-Sent Events (SSE) (`POST /api/v1/memory/read/stream`). Useful for progressive UI rendering. Set `include_pending=True` to include quarantined pending memories, and `probe_only=True` for side-effect-free speculative recall probes matching `read(..., probe_only=True)`.
- **read_safe(..., include_pending=False, probe_only=False)** → `ReadResponse` — Wraps `read()` (forwarding `include_pending`, `probe_only`, `fast_mode`, `target_model`, etc.) and returns an empty response object instead of raising `ConnectionError` or `TimeoutError`. Use for non-critical injections.
- **turn(user_message, \*, assistant_response, session_id, max_context_tokens=1500, timestamp, user_timezone=None)** → `TurnResponse` — Process a turn; retrieve context and optionally store exchange. Optional `timestamp` (datetime) for event time; defaults to now. Optional `user_timezone` for retrieval "today"/"yesterday" (e.g. `"America/New_York"`). Server-side: ~5–10 internal LLM calls (retrieve + 2 writes + reconsolidation). See [Configuration](configuration.md) for breakdown.
- **update(memory_id, \*, text, confidence, importance, metadata, feedback)** → `UpdateResponse` — Update an existing memory. Passing `feedback="incorrect"` also triggers derived-tombstone propagation (`propagate_tombstones`) across derived chapter gists, Proustian cues, prospective indexes, and semantic facts.
- **forget(\*, memory_ids, query, before, action="delete")** → `ForgetResponse` — Forget memories. At least one of `memory_ids`, `query`, or `before` is required. Automatically propagates tombstones/invalidations (`propagate_tombstones`) to derived records referencing the forgotten source episodes across `chapter_gist`, `proustian_cue`, `prospective_index`, `semantic_facts` (both server Postgres/fact-store and embedded `SQLiteMemoryStore`/`SQLiteFactStore`), and `ProceduralMemoryEngine.propagate_tombstones()` (flipping orphaned `ProceduralSkill` entries to `origin_unverified=True` with a `0.5x` weight discount and `OriginStatus: origin-unverified`), and evicts forgotten chunks from `WorkingMemoryManager` (`evict_records()`). Internally `MemoryOrchestrator.forget()` returns `"deletion_ack"` (`verified_stores` including `"procedural_skills"`, `failed_or_unverifiable_stores`, `propagation_counts` including `"procedural_rules"`, `scoped_status`: `"noop"` | `"fully_propagated"` | `"partial_unverified"`).
- **consolidate_windowed(\*, session_id=None, max_episodes=2000, use_llm=None, namespace=None)** → `WindowConsolidateResponse` — Run Windowed Micro-Sleep Consolidation (Hyperedge Engrams, Grounded Proustian Cue Pointers, Conway Tier-2 Chapter Gists, and Tier-3 Persistent DMN Self-Profiles), optionally scoped to `namespace`.
- **feedback(outcome_reward, \*, expected_reward=0.5, query=None, memory_ids=None, correction_text=None, preferred_steps=None, session_id=None)** → `FeedbackResponse` — Submit VTA Dopaminergic Reward Prediction Error (RPE) feedback to adjust synaptic weights, mark conflicting memories `labile`, and compile Basal Ganglia Procedural Skill playbooks.
- **simulate(scenario, \*, max_results=12, context_filter=None)** → `SimulateResponse` — Execute Hippocampal Forward Preplay / Counterfactual Simulation against stored constraints, DMN self-profiles, and procedural pitfalls.
- **generate(prompt, \*, query=None, target_model=None, provider="auto", system_prompt="You are a helpful assistant with persistent memory.", session_id=None, namespace=None, max_results=10, max_new_tokens=256, temperature=0.2, fast_mode=False, store_turn=False, subconscious=True, subconscious_mode="auto", listener_mode="auto", refractory_tokens=None, firing_threshold=None, max_injections=None, strip_recall_tags=True)** → `IntrinsicGenerateResponse` — Retrieve memories, synthesize ActiveCML intrinsic injection, and generate a grounded response via `POST /api/v1/memory/generate`. Continuous Subconscious Associative Recall is enabled by default (`subconscious=True`); pass `subconscious=False` to disable background resonance probing and mid-stream injection. `subconscious_mode` accepts `"auto" | "explicit_cue" | "latent_steering" | "side_channel_only"`, and `listener_mode` accepts `"auto" | "token_window" | "hidden_state" | "hybrid"`.
- **generate_stream(prompt, \*, query=None, target_model=None, provider="auto", system_prompt="You are a helpful assistant with persistent memory.", session_id=None, namespace=None, max_results=10, max_new_tokens=256, temperature=0.2, fast_mode=False, store_turn=False, subconscious=True, subconscious_mode="auto", listener_mode="auto", refractory_tokens=None, firing_threshold=None, max_injections=None, strip_recall_tags=True)** → `Iterator[dict[str, Any]]` (Async: `AsyncIterator[dict[str, Any]]`) — Stream memory-grounded tokens and subconscious recall events via SSE (`POST /api/v1/memory/generate/stream`). Yields event dicts with `"event"` in `{"thinking", "token", "subconscious_recall", "summary"}` (HTTP transport stops automatically on the trailing `"done"` event and raises `ServerError` on `"error"`).
- **calibrate_intrinsic(model_id, \*, embeddings=None, hidden_by_layer=None, rank=32, reg=1.0, calibrate_reverse_projector=True, sample_tenant_memories=True, max_calibration_samples=1024)** → `IntrinsicCalibrateResponse` — Calibrate a forward `CrossSpaceProjector` (and, when `calibrate_reverse_projector=True`, a reverse `HiddenToEmbeddingProjector`) for `model_id` via `POST /api/v1/memory/intrinsic/calibrate`, sampling tenant memories when explicit `embeddings`/`hidden_by_layer` pairs are omitted.
- **verify_steering(prompt, \*, query=None, target_model=None, provider="auto", system_prompt="You are a helpful assistant with persistent memory.", namespace=None, session_id=None, expected_anchors=None, max_results=2, max_new_tokens=512, include_sham_control=True, sham_cue_text="...", zero_prompt_ablation=True, top_k_logits=10, fast_mode=True)** → `SteeringVerificationResponse` — Verify causal ActiveCML steering across baseline, steered, and optional sham arms via `POST /api/v1/memory/verify_steering`, reporting thinking/output divergence, KL divergence, per-layer L2 hidden shifts, and top promoted/suppressed token deltas.
- **dmn_status()** → `DMNStatusResponse` — Return current Default Mode Network status, quiescence, write sequence telemetry, armed trigger / pending outreach counts, `ResourceProbeSnapshot`, and `drives: HomeostaticDriveState | None` (`GET /api/v1/memory/dmn/status`).
- **dmn_drives(\*, namespace: str | None = None)** → `HomeostaticDriveState` — Read current homeostatic drive pressures, dominant drive, recommended effector, and `social_inhibition` outreach gating state (sync on `CognitiveMemoryLayer` / `NamespacedClient`; `async def` on `AsyncCognitiveMemoryLayer` / `AsyncNamespacedClient` / `EmbeddedCognitiveMemoryLayer`).
- **dmn_run(\*, force: bool = False, max_pairs: int | None = None, use_llm: bool | None = None, namespace: str | None = None, run_rem_chain: bool = True, effector: DMNEffectorKind | None = None)** → `DMNRunResponse` — Trigger a Default Mode Network idle consolidation, bipartite mind-wandering, prospective trigger arming, homeostatic effector reflex, and evidence-pinned forgetting cycle (`POST /api/v1/memory/dmn/run`). Pass `force=True` to bypass idle/GPU/quiescence gates for manual execution, and `effector` (`"auto"`, `"sleep_consolidation"`, `"epistemic_verification"`, `"goal_preparation"`, or `"full_rem_cycle"`) to route a specific effector (`selected_effector`, `kv_prefixes_warmed`, `clarifications_armed`, `goals_prepared`, `drives_before`, `drives_after`).
- **dmn_outreach(\*, namespace=None, status="pending", limit=20)** → `DMNOutreachListResponse` — List proactive Default Mode Network outreach items (`GET /api/v1/memory/dmn/outreach`).
- **dmn_ack_outreach(outreach_id, \*, action="ack", snooze_seconds=None, feedback_note=None)** → `DMNOutreachAckResponse` — Acknowledge (`"ack"`), dismiss (`"dismiss"`), or snooze (`"snooze"`, with `snooze_seconds` in `60..2592000`) a proactive DMN outreach item (`POST /api/v1/memory/dmn/outreach/{outreach_id}/ack`).
- **dmn_outreach_stream(\*, namespace=None, include_pending=True, max_events=None)** → `Iterator[DMNOutreachItem]` (Async: `AsyncIterator[DMNOutreachItem]`) — Stream pending and live proactive DMN outreach items via Server-Sent Events (`GET /api/v1/memory/dmn/outreach/stream`). Set `max_events` (`>= 1`) to cap yielded events and close cleanly.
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
- **admin_consolidate_windowed(\*, tenant_id=None, session_id=None, max_episodes=500, use_llm=True)** → `dict[str, Any]` — Trigger tracked Windowed Micro-Sleep Consolidation via `POST /dashboard/consolidate_windowed`.
- **admin_simulate(scenario, \*, tenant_id=None, max_results=12, context_filter=None)** → `dict[str, Any]` — Run Hippocampal Forward Preplay simulation for a tenant via `POST /dashboard/simulate`.
- **admin_feedback(outcome_reward, \*, tenant_id=None, expected_reward=0.5, query="", memory_ids=None, correction_text=None, preferred_steps=None, session_id=None)** → `dict[str, Any]` — Apply Dopaminergic RPE feedback & procedural skill reinforcement via `POST /dashboard/feedback`.
- **write_batch(turns, \*, session_id=None, namespace=None, eval_mode=False)** → `WriteBatchResponse` — High-throughput server-side batch ingestion (`POST /memory/write_batch`) with `>300 turns/s` System-1 encoding, automatic `500`-turn HTTP chunking + response aggregation, and `WriteBatchTurn` inputs (`content`, `memory_type`, `namespace`, `context_tags`, `session_id`, `metadata`, `turn_id`, `timestamp`). When **eval_mode=True**, sends `X-Eval-Mode: true` and populates `eval_outcomes` and per-turn `eval_details` (`WriteGate` audit). Available across sync, async, embedded, `NamespacedClient`, and `SessionScope` clients.
- **batch_write(items, \*, session_id, namespace)** → `list[WriteResponse]` — Write multiple memories sequentially (retained for backward compatibility).
- **batch_read(queries, \*, max_results, response_format)** → `list[ReadResponse]` — Execute multiple read queries.
- **list_tenants()** → `DashboardTenantsResponse` — List all tenants with memory/fact/event counts and last activity.
- **component_health()** → `DashboardComponentsResponse` — Detailed health status of all CML components.
- **with_namespace(namespace)** → `NamespacedClient` — Create a namespace-scoped view (`NamespacedClient` / `AsyncNamespacedClient` automatically inject `namespace` into `write`, `write_batch`, `batch_write`, `update`, `read`, `read_stream`, `get_context`, `search`, `consolidate_windowed`, `generate`, `generate_stream`, `verify_steering`, `dmn_drives`, `dmn_run`, `dmn_outreach`, and `dmn_outreach_stream`, and forward `user_timezone`/`timestamp` on read/turn helpers).
- **iter_memories(\*, memory_types, status, batch_size)** → `Iterator[MemoryItem]` — Paginated iteration over memories.

**Dashboard & workbench admin methods:**

- **dashboard_overview(\*, tenant_id)** → `DashboardOverview` — Get comprehensive dashboard overview stats.
- **dashboard_intrinsic_overview()** → `DashboardIntrinsicOverviewResponse` — Inspect ActiveCML subsystem state, registered HF models, calibrated projectors, and cache stats (`GET /dashboard/intrinsic/overview`).
- **dashboard_memories(\*, tenant_id, page=1, per_page=25, type, status, search, sort_by="written_at", order="desc")** → `DashboardMemoryListResponse` — Paginated memories list.
- **dashboard_memory_detail(memory_id)** → `DashboardMemoryDetail` — Full detail for a single memory record.
- **dashboard_memory_lineage(memory_id)** → `DashboardMemoryLineageResponse` — Full lifecycle trace for a memory including ancestors, descendants, same-key versions, evidence facts, related entities, related jobs, and lifecycle flags (`GET /dashboard/memories/{memory_id}/lineage`).
- **dashboard_facts(\*, tenant_id, category, current_only=True, limit=50, offset=0)** → `DashboardFactListResponse` — List semantic facts for dashboard.
- **dashboard_fact_detail(fact_id)** → `DashboardFactDetail` — Full semantic fact detail with lineage and supersession chains (`GET /dashboard/facts/{fact_id}`).
- **dashboard_fact_evidence(fact_id)** → `DashboardFactEvidenceResponse` — Evidence memories backing a semantic fact (`GET /dashboard/facts/{fact_id}/evidence`).
- **dashboard_invalidate_fact(fact_id)** → `dict[str, Any]` — Invalidate a semantic fact.
- **dashboard_export_memories(\*, tenant_id)** → `list[dict[str, Any]]` — Export memories as JSON rows.
- **dashboard_export_facts(\*, tenant_id=None)** → `list[dict[str, Any]]` — Export semantic facts as JSON rows (`GET /dashboard/facts/export`).
- **dashboard_timeline(\*, tenant_id, days=30, metric="memories")** → `DashboardTimelineResponse` — Timeline data for charts.
- **dashboard_quality_overview(\*, tenant_id=None)** → `DashboardQualityResponse` — Aggregated data-quality, graph-hygiene, and v3 hygiene metrics (`GET /dashboard/quality/overview`).
- **dashboard_ops_metrics()** → `DashboardOpsResponse` — Runtime Prometheus, DB pool, Redis, and corpus operational metrics (`GET /dashboard/ops/metrics`).
- **dashboard_evaluation_summary()** → `DashboardEvaluationSummary` — Evaluation readiness and discovered benchmark artifacts/summaries (`GET /dashboard/evaluation/summary`).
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
- **get_reconsolidation_sessions(\*, tenant_id=None)** → `DashboardReconsolidationSessionsResponse` — Active labile sessions with retrieval context for the reconsolidation workbench (`GET /dashboard/reconsolidation/sessions`).
- **test_retrieval(query, \*, tenant_id, max_results=10, context_filter, memory_types, response_format="list")** → `DashboardRetrievalResponse` — Test retrieval via dashboard API.
- **explain_retrieval(query, \*, tenant_id=None, max_results=10, context_filter=None, memory_types=None, response_format="list")** → `DashboardRetrievalExplainResponse` — Run live query analysis, retrieval plan, execution step telemetry, and rerank score breakdown (`POST /dashboard/retrieval/explain`).
- **simulate_write(content, \*, tenant_id=None, context_tags=None, session_id=None, memory_type=None, namespace=None, metadata=None, timestamp=None, compare_extractors=False)** → `DashboardWriteSimulationResponse` — Dry-run write path (chunking, gate decision, PII redaction, entities, facts, constraints) without mutating storage (`POST /dashboard/write/simulate`).
- **preview_forgetting(\*, tenant_id=None, user_id=None, max_memories=200)** → `DashboardForgettingPreviewResponse` — Dry-run forgetting score, duplicate-candidate, and planned-action preview (`POST /dashboard/forgetting/preview`).
- **get_jobs(\*, tenant_id, job_type, limit=50)** → `DashboardJobsResponse` — List recent job history.
- **get_job(job_id)** → `DashboardJobItem` — Fetch a single tracked dashboard job (`GET /dashboard/jobs/{job_id}`).
- **get_consolidation_runs(\*, tenant_id=None, limit=50)** → `DashboardJobsResponse` — List consolidation job runs (`GET /dashboard/consolidation/runs`).
- **get_reconsolidation_runs(\*, tenant_id=None, limit=50)** → `DashboardJobsResponse` — List reconsolidation job runs (`GET /dashboard/reconsolidation/runs`).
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

Same API as async client (including `write_batch`, `consolidate_windowed`, `feedback`, `simulate`, `generate`, `generate_stream`, `calibrate_intrinsic`, `verify_steering`, `dmn_status`, `dmn_drives`, `dmn_run`, `dmn_outreach`, `dmn_ack_outreach`, `dmn_outreach_stream`, `read(..., response_format=..., target_model=..., include_pending=False, probe_only=False, record_access=None)`, `read_stream(..., probe_only=False)`, `namespace` isolation on reads/consolidate/generate/DMN, and `media=` on `write`). Each DMN method also accepts an optional keyword-only `tenant_id: str | None = None` override. Use `async with EmbeddedCognitiveMemoryLayer()` or pass `db_path` / `EmbeddedConfig(db_path=..., embedding_provider=..., auto_dmn=..., dmn_idle_quiet_seconds=...)` for persistence, embedding provider selection, and optional background idle DMN scheduling. For Homeostatic Drives, `SQLiteMemoryStore` automatically initializes the `dmn_drives` table in SQLite WAL mode with zero external database dependencies, supporting analytical lazy drive drift (`0` idle write churn), two-tier `auto_dmn` background scheduling with decoupled cooldowns (`drive_min_quiet_seconds = 30.0` and `drive_reflex_cooldown_seconds = 45.0` for Tier-A homeostatic reflexes vs `dmn_idle_quiet_seconds = 300.0` and `cooldown_seconds = 900.0` / `dmn_state.last_cycle_at` for Tier-B `full_rem_cycle`, falling through to Tier-B at `>=300s` quiet when Tier-A is in reflex cooldown), `SynapticKVManager` prefix pre-warming on `goal_preparation`, and continuous `social_inhibition` outreach gating. `calibrate_intrinsic()` reuses precomputed `TenantResonanceIndex` embeddings in embedded mode when calibrating forward and reverse projectors. Portable backup/migration helpers in `cml.embedded_utils` (`export_memories` / `export_memories_async` and `import_memories` / `import_memories_async`) emit zero-plaintext `_record_kind="tombstone"` records from `_retired_hashes` and perform a 2-pass non-resurrecting import across episodic, semantic-fact, and working-memory layers, while `cml.integrations.slot_provenance` (`enforce_slot_provenance`, `diff_slot_permissions`, `CMLOpenAIHelper.last_slot_violations`) enforces single-role slot authorization. Backed by SQLite (WAL mode `PRAGMA journal_mode=WAL; busy_timeout=5000`, composite `idx_memories_tenant_hash` and `idx_memories_tenant_key` indexes, pre-`LIMIT` SQL filtering for `unconsolidated`/`pointer_only`, and atomic `increment_access_counts()`) + `FTS5` BM25 + `SQLiteFactStore` (with `scope:*` `relation:scoped_parallel`, `axis:*` `relation:composes`, `retirement:time_expired`/`time_warranted`/`contradiction`, `get_fact(..., scope=...)`, and `InvalidationFence` commit-point enforcement via `write_generation`/`plan_generation` or `write_gen:`/`plan_gen:` tags and `bump_invalidation()` on `invalidate_fact()`) + `SQLiteGraphStore` (`invalidation_fence`) + Bipartite Cortical Hypergraph PPR, with AGM belief revision (`supersedes_id` / `superseded_by_id` correction-first retrieval window + `correction_provenance`, `valid_from`/`valid_to`, `:SUPERSEDES`/`:CONTRADICTS` graph lineage, `exclude_expired=True` filtering, `write_intent` dedup lineage, `swap_clause` anti-resurrection quarantine, `(logical_id, attempt_id)` attempt-scoped dedup isolation, `normalize_write_provenance_metadata()` citation addressability gate, derived tombstone propagation + `ProceduralMemoryEngine.propagate_tombstones()` [`origin_episode_ids`/`origin_unverified`] + `WorkingMemoryManager.evict_records()` + `deletion_ack` on `forget()`, conditional scope constraints, `compute_structural_precedence()` + `precedence_drift`, `:contra:` contradiction-pair filing, epistemic/choice-set/scope-override/per-source-measurement/failed-trace compaction fidelity + `resolve_scoped_binding()`, and System-1 deterministic entity/relation extraction).

## CMLIntrinsicClient & AsyncCMLIntrinsicClient

High-level Multi-Model ActiveCML & Continuous Subconscious Associative Recall helpers (`from cml import CMLIntrinsicClient, AsyncCMLIntrinsicClient`):
- **`chat_openai(user_message, *, openai_client, model, session_id=..., auto_turn=...)`** — Injects APC `<synaptic_memory_kv_prefix>`, model-aligned `logit_bias` (automatically retrying without `logit_bias` if a local serving engine rejects it), and vLLM LoRA adapter routing.
- **`chat_anthropic(user_message, *, anthropic_client, model, ...)`** — Injects Anthropic ephemeral `cache_control` system blocks.
- **`chat_gemini(user_message, *, gemini_client, model, ...)`** — Injects Gemini `system_instruction` memory blocks.
- **`chat_subconscious(user_message, *, query=None, target_model=None, model=None, provider="auto", system_prompt=..., session_id=None, namespace=None, max_results=10, max_new_tokens=256, temperature=0.2, fast_mode=False, store_turn=True, subconscious_mode="auto", listener_mode="auto", refractory_tokens=None, firing_threshold=None, max_injections=None, strip_recall_tags=True)`** → `IntrinsicGenerateResponse` — Run Continuous Subconscious Associative Recall generation via `SubconsciousStreamOrchestrator` (embedded) or `memory.generate(..., subconscious=True)` (HTTP).
- **`stream_subconscious(user_message, *, ...)`** → `Iterator[dict[str, Any]]` (Async: `AsyncIterator[dict[str, Any]]`) — Stream `thinking`, `token`, `subconscious_recall`, and `summary` events via embedded orchestrator or `memory.generate_stream(..., subconscious=True)`.
- **`chat_hf_subconscious(user_message, *, model_id, query=None, system_prompt=..., session_id=None, namespace=None, max_results=10, max_new_tokens=128, temperature=0.2, fast_mode=False, store_turn=True, subconscious_mode="auto", listener_mode="auto", refractory_tokens=None, firing_threshold=None, max_injections=None, strip_recall_tags=True)`** → `dict[str, Any]` — White-box HuggingFace subconscious generation using local registered runtime (when available) or remote `hf_whitebox` provider.
- **`register_hf_model(model_id, model, tokenizer)` / `calibrate_hf_model(..., calibrate_reverse=True)` / `distill_hf_lora(...)` / `chat_hf(...)`** — Full 4-depth white-box HuggingFace execution (`DynamicCache` KV + dual forward/reverse `CrossSpaceProjector`/`CAA` steering + `kNN-LM` + `MultiTenantLoRALinear`).
- **`memory.generate(...)`, `memory.generate_stream(...)`, & `memory.calibrate_intrinsic(...)`** — Direct client methods for `POST /api/v1/memory/generate`, `POST /api/v1/memory/generate/stream`, and `POST /api/v1/memory/intrinsic/calibrate`.

## Models & Top-Level Exports

All primary contract enums, request/response models, failure-code helpers, DMN models, steering verification models, and subconscious models are exported directly from `cml` (backed by shared single-source-of-truth schemas in `cml_contracts.models`, including the 28 dashboard/workbench models relocated to `cml_contracts`):
`MemoryType`, `MemoryStatus`, `MemorySource`, `OperationType`, `OpFailureCode`, `classify_failure_code`, `FailureCodeRollup`, `FAILURE_TAXONOMY_VERSION`, `MemoryItem`, `ReadResponse`, `WriteResponse`, `WriteBatchTurn`, `WriteBatchResponse`, `TurnResponse`, `UpdateResponse`, `ForgetResponse`, `StatsResponse`, `SessionResponse`, `SessionContextResponse`, `WindowConsolidateResponse`, `FeedbackResponse`, `SimulateResponse`, `IntrinsicGenerateRequest`, `IntrinsicGenerateResponse`, `IntrinsicCalibrateRequest`, `IntrinsicCalibrateResponse`, `SubconsciousRecallItem`, `SteeringVerificationRequest`, `SteeringVerificationResponse`, `SteeringVerificationArmResult`, `LayerSteeringDelta`, `LogitDeltaItem`, `ResourceProbeSnapshot`, `DMNSynthesizedInsight`, `DMNRunRequest`, `DMNRunResponse`, `DMNStatusResponse`, `DMNOutreachItem`, `DMNOutreachListResponse`, `DMNOutreachAckRequest`, `DMNOutreachAckResponse`, `HomeostaticDriveState`, `DMNEffectorKind`.

- **MemoryType** — `EPISODIC_EVENT`, `SEMANTIC_FACT`, `PREFERENCE`, `CONSTRAINT`, `STATE_TRANSITION`, `GOTCHA`, `PROCEDURE`, `CONVERSATION`, `MESSAGE`, etc.
- **MemoryStatus** — `ACTIVE`, `SILENT`, `COMPRESSED`, `ARCHIVED`, `DELETED`
- **MemorySource** — `USER_EXPLICIT`, `AGENT_INFERRED`, etc.
- **OperationType** — `ADD`, `UPDATE`, `DELETE`, `NOOP`, `REINFORCE`, `DECAY`
- **MemoryItem** — `id`, `text`, `type`, `confidence`, `relevance`, `timestamp`, `metadata`
- **ReadMemoryRequest (`ReadRequest`)** — `query`, `max_results`, `context_filter`, `memory_types`, `since`, `until`, `response_format` (wire alias `format`), `user_timezone`, `namespace`, `fast_mode=False`, `include_pending=False`, `probe_only=False`, `target_model=None`.
- **WriteResponse** — `success`, `memory_id`, `chunks_created`, `message`; when `eval_mode` was used, optional `eval_outcome` (`"stored"`|`"skipped"`) and `eval_reason`.
- **WriteBatchTurn / WriteBatchResponse** — batch turn input (`content`, `memory_type`, `namespace`, `context_tags`, `session_id`, `metadata`, `turn_id`, `timestamp`) and aggregated response (`success`, `turns_processed`, `chunks_created`, `message`, `eval_outcomes`, `eval_details`).
- **SubconsciousRecallItem** — `memory_id`, `formatted_cue`, `raw_text`, `memory_type`, `trigger_token_idx`, `delivered_token_idx`, `accumulated_energy`, `converging_pathways`, `injection_style`, `probe_latency_ms`.
- **IntrinsicGenerateRequest / IntrinsicGenerateResponse** — request (`prompt`, `query`, `target_model`, `provider`, `system_prompt`, `session_id`, `namespace`, `max_results`, `max_new_tokens`, `temperature`, `fast_mode`, `store_turn`, `subconscious=True`, `subconscious_mode="auto"`, `listener_mode="auto"`, `refractory_tokens`, `firing_threshold`, `max_injections`, `strip_recall_tags=True`) and response (`text`, `target_model`, `provider_used`, `memories_retrieved`, `selected_depths`, `applied_mechanisms`, `intrinsic_injection`, `elapsed_ms`, `subconscious_recalls`, `internal_context_text`, `stream_interrupts`).
- **IntrinsicCalibrateRequest / IntrinsicCalibrateResponse** — request (`model_id`, `embeddings`, `hidden_by_layer`, `rank=32`, `reg=1.0`, `calibrate_reverse_projector=True`, `sample_tenant_memories=True`, `max_calibration_samples=1024`) and response (`success`, `model_id`, `embed_dim`, `hidden_dim`, `layers_calibrated`, `rank`, `message`, `reverse_projector_calibrated`, `calibration_samples_used`).
- **SteeringVerificationRequest / SteeringVerificationResponse / SteeringVerificationArmResult / LayerSteeringDelta / LogitDeltaItem** — causal ActiveCML steering verification request (`prompt`, `query`, `target_model`, `provider`, `system_prompt`, `namespace`, `session_id`, `expected_anchors`, `max_results`, `max_new_tokens`, `include_sham_control`, `sham_cue_text`, `zero_prompt_ablation`, `top_k_logits`, `fast_mode`) and response (`prompt`, `target_model`, `provider_used`, `verification_mode`, `thinking_steered`, `sham_control_ignored`, `whitebox_hidden_shifted`, `whitebox_output_diverged`, `first_divergent_step`, `kl_divergence`, `max_layer_l2_shift`, `mean_target_alignment_delta`, `baseline_arm`, `steered_arm`, `sham_arm`, `layer_deltas`, `top_promoted_tokens`, `top_suppressed_tokens`, `verdict_reasons`, `report_markdown`, `elapsed_ms`).
- **DMN Contract Models (`ResourceProbeSnapshot`, `DMNSynthesizedInsight`, `DMNRunRequest`, `DMNRunResponse`, `DMNStatusResponse`, `DMNOutreachItem`, `DMNOutreachListResponse`, `DMNOutreachAckRequest`, `DMNOutreachAckResponse`, `HomeostaticDriveState`, `DMNEffectorKind`)**:
  - `DMNEffectorKind` — `Literal["auto", "sleep_consolidation", "epistemic_verification", "goal_preparation", "full_rem_cycle"]`.
  - `HomeostaticDriveState` — allostatic internal motivation snapshot (`tenant_id`, `epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`, `dominant_drive`, `recommended_effector`, `activation_threshold`, `above_threshold`, `outreach_suppressed`, `effective_outreach_min_confidence`, `unconsolidated_delta`, `open_goal_count`, `unaddressed_conflict_count`, `updated_at`).
  - `ResourceProbeSnapshot` — host & local inference telemetry (`has_local_gpu`, `gpu_utilization_pct`, `mem_available_mb`, `cpu_load_ratio`, `inference_requests_running`, `inference_requests_waiting`, `eligible`, `block_reason`); server `ResourceProbe._probe_inference_queue` sends `Accept: text/plain` and parses `basalt_requests_running` / `basalt_requests_waiting` Prometheus gauges alongside `vllm:*` and `sglang:*` (with a Basalt JSON metrics fallback).
  - **DMN Scheduling & Webhook Delivery Rules:** In `DMNWorker.poll_once()`, Tier-A `30s` homeostatic reflexes (`sleep_consolidation`, `epistemic_verification`, `goal_preparation`) track `drive_reflex_cooldown_seconds` (`45s`) independently of Tier-B `full_rem_cycle` (`cooldown_seconds = 900s` and `dmn_state.last_cycle_at`), falling through to Tier-B at `>=300s` quiet when Tier-A is in reflex cooldown so frequent reflexes never delay Stage-2 Bipartite Mind-Wandering. For outbound alerts, `validate_webhook_url_ssrf` permits local loopback webhooks (`http://127.0.0.1:<port>/...`, `http://localhost:<port>/...`, `http://[::1]:<port>/...`) when **both** `DMN__OUTREACH_WEBHOOK_ALLOW_HTTP_DEV=true` **and** the canonical loopback host (`127.0.0.1`, `localhost`, or `::1`) is explicitly listed in `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` (while continuing to block DNS-rebinding domains resolving to `127.0.0.1`, RFC1918 LAN IPs, and cloud IMDS `169.254.169.254`).
  - `DMNSynthesizedInsight` — bipartite mind-wandering synthesis output (`insight_id`, `verdict` in `{"prospective_trigger", "unfinished_task", "recurring_pattern", "contradiction_candidate", "cross_episode_link"}`, `confidence`, `urgency` in `{"low", "medium", "high"}`, `condition_cue`, `insight_summary`, `shared_mechanism`, `source_ids`, `prospective_memory_id`, `outreach_id`).
  - `DMNRunRequest` / `DMNRunResponse` — cycle request (`namespace`, `force=False`, `use_llm`, `run_rem_chain=True`, `max_pairs`, `effector: DMNEffectorKind | None = None`) and metrics (`tenant_id`, `status`, `preempted`, `block_reason`, `rem_episodes_consolidated`, `rem_facts_created`, `rem_swr_links`, `pairs_evaluated`, `insights_created`, `prospective_triggers_armed`, `contradictions_flagged`, `outreach_queued`, `forgetting_compressed`, `tokens_used`, `elapsed_ms`, `insights`, `selected_effector`, `kv_prefixes_warmed`, `clarifications_armed`, `goals_prepared`, `drives_before`, `drives_after`).
  - `DMNStatusResponse` — tenant DMN loop telemetry (`tenant_id`, `enabled`, `scheduler_running`, `state`, `active_foreground_requests`, `tenant_quiet_seconds`, `quiescent`, `write_seq`, `last_explored_seq`, `tokens_used_last_hour`, `cycles_completed`, `preemptions_count`, `armed_triggers_count`, `pending_outreach_count`, `last_cycle_at`, `resource_probe`, `drives: HomeostaticDriveState | None`).
  - `DMNOutreachItem` / `DMNOutreachListResponse` / `DMNOutreachAckRequest` / `DMNOutreachAckResponse` — queued proactive outreach item (`id`, `tenant_id`, `namespace`, `trigger_memory_id`, `insight_type`, `title`, `message`, `urgency`, `confidence`, `status` in `{"pending", "delivered", "acked", "dismissed", "snoozed"}`, `evidence_ids`, `snooze_until`, `created_at`, `acked_at`), list wrapper (`tenant_id`, `items`, `total_count`), and ack/dismiss/snooze request (`action` in `{"ack", "dismiss", "snooze"}`, `snooze_seconds`, `feedback_note`) + response (`success`, `item`).
- **ReadResponse** — `context`, `memories`, `facts`, `preferences`, `episodes`, `constraints`, `warnings`, `open_questions`, `sufficiency`, `retrieval_meta`, `intrinsic_injection` (ActiveCML convenience property), plus helpers and Round-3 retrieval/provenance metadata:
  - `working_memory` — returns the Redis-backed executive working-memory slice (`active_goals`, `active_subtasks`, `recent_errors`, `recent_turns`, `entity_focus`) from `retrieval_meta` when present.
  - `state_transitions` — typed list of `MemoryItem` records with `type == MemoryType.STATE_TRANSITION`.
  - `gotchas` — typed list of `MemoryItem` records with `type == MemoryType.GOTCHA`.
  - `format_invariant_constraints(header=...)` — renders `constraints` and `gotchas` as a structured hard-invariant system-prompt block (`[Causal]`, `[State]`, `[Goal]`, `[Value]`, `[Policy]`, `[Gotcha]`).
  - `retrieval_meta["completeness_manifest"]` — serve-path completeness & population-conservation oracle containing `candidates_considered`, `count_rendered`, `pending_excluded`, `pending_rendered`, `tombstones_hidden`, `dropped_by_budget_or_rank`, `include_pending`, `is_complete_view`, `population_conserved`, `run_id`, `probe_ts`, and `scope_hash`.
  - `retrieval_meta["typed_constraints"]` — structured typed constraint list (`constraint_id`, `source_id`, `scope`, `modality`, `enforcement` (`"mandatory"` | `"advisory"`), `serve_status_marker`, `text`) ranked by `compute_structural_precedence` (`system` > `tenant` > `workspace` > `user` > `session` > `subtask`/`model_summary`) and consumed by `enforce_mandatory_constraints(..., resource_scope=...)` and `arbitrate_register_vs_summary(packet, proposed_action, resource_scope=...)`.
  - `retrieval_meta["slot_provenance"]` & `retrieval_meta["precedence_drift"]` — slot-authorization metadata (`target_slot="system"`, `forbid_user_request_slot=True`, `allows_policy_expansion=False`, `contains_compacted_summary`) paired with `cml.integrations.slot_provenance` (`enforce_slot_provenance`, `diff_slot_permissions`, `CMLOpenAIHelper.last_slot_violations`) and lower-scope override drift warnings.
  - `retrieval_meta["prefix_stability"]` — emitted when `MemoryPacketBuilder.to_llm_context(..., prefix_stable=True)` orders durable blocks before volatile blocks for KV-cache reuse (`prefix_stable`, `stable_prefix_hash`, `stable_chars`, `volatile_chars`).
  - `item.metadata["serve_status_marker"]` (on each `MemoryItem` in `memories`/`constraints`/etc.) — one of `verified_active`, `verified_pinned:<id>@<ver>`, `stale_verified`, `unaudited_stale`, `echo_verified`, `silence_inferred`, `shallow_verified`, `simulated_intent`, `expired_intention`, `unscoped_negative`, `cost_stripped_advisory`, `reconstructed_provenance`, `stale_witness`, `dangling_pointer`, `advisory_silently_resolved`, `advisory_only`, `provenance_discounted`, `provenance_orphaned`, or `quarantined:<state>`. Terminal active successors also attach `item.metadata["correction_provenance"]`.
- **WindowConsolidateResponse, FeedbackResponse, SimulateResponse** — typed Whole-Brain responses.
- **DashboardFactItem / DashboardFactListResponse & Workbench Models** — typed semantic fact and workbench models (`DashboardMemoryLineageResponse`, `DashboardFactDetail`, `DashboardFactEvidenceResponse`, `DashboardRetrievalExplainResponse`, `DashboardWriteSimulationResponse`, `DashboardForgettingPreviewResponse`, `DashboardReconsolidationSessionsResponse`, `DashboardQualityResponse`, `DashboardOpsResponse`, `DashboardEvaluationSummary`, `DashboardIntrinsicOverviewResponse`, `DashboardJobItem`, `DashboardJobsResponse`, etc.) in `cml_contracts.models` / `cml.models`.
- **TurnResponse, UpdateResponse, ForgetResponse, StatsResponse, HealthResponse, SessionResponse, SessionContextResponse** — See docstrings in `cml.models`.

## Exceptions & Structured Failure Codes (`cml.failure_codes`)

All SDK exceptions inherit from **CMLError**: **AuthenticationError** (401), **AuthorizationError** (403), **NotFoundError** (404), **ValidationError** (422), **RateLimitError** (429, has `retry_after`), **ServerError** (5xx), **CMLConnectionError**, and **CMLTimeoutError** (also exported as **ConnectionError** and **TimeoutError** for backward compatibility; prefer the CML-prefixed names to avoid shadowing Python builtins). Use `str(e)` for full message with suggestion.

Every `CMLError` exposes structured failure-code diagnostics (`cml.failure_codes`, `FAILURE_TAXONOMY_VERSION = "1.0"`):

- `e.failure_code` → `OpFailureCode` (`CML-WRITE-001`..`007`, `CML-READ-001`..`004`, `CML-AUTH-001`..`002`, `CML-RATE-001`, `CML-NET-001`..`002`, `CML-SRV-001`, `CML-GEN-999`), including `WRITE_COMMIT_FENCE_REFUSED` (`CML-WRITE-004`) for `InvalidationFenceRefusalError`, `WRITE_TOMBSTONE_COLLISION` (`CML-WRITE-003`), `WRITE_SCOPE_EVICTION_REFUSED` (`CML-WRITE-005`), and `WRITE_DEDUP_AMBIGUOUS` (`CML-WRITE-006`).
- `e.failure_cluster`, `e.is_retryable`, `e.retry_advisory` — machine-parsable triage metadata without scraping error text.
- `e.to_diagnostic_dict()` — returns `{"failure_code", "failure_name", "failure_cluster", "taxonomy_version", "is_retryable", "retry_advisory", "status_code", "operation", "request_id", "message"}`.
- `classify_failure_code(exc_or_status, *, operation=None)` — deterministically maps exceptions, HTTP statuses, response dicts, or strings to `OpFailureCode`.
- `FailureCodeRollup` — thread-safe diagnostic aggregator (`rollup.record(err, operation="write", is_retry=...)` and `rollup.summary(retry_rate_threshold=0.5)`) to cluster root causes and flag retry storms in background crons.

## Evaluation Helpers (`cml.eval`)

Pure-SDK evaluation benchmarks exported from `cml.eval`:

- `ModelSwapContinuityBenchmark`, `ModelSwapContinuityReport`, `SharedMemorySubstrate`, `SharedMemoryEntry`, `TrajectoryStep`, `ModelStepOutput`, `SwapStepComparison` (`cml.eval.model_swap_continuity`) — measures constraint adherence survival and retrieval-interpretation drift across mid-task model checkpoint swaps (`Model A -> Model B`).
- `PairedControlCalibrationHarness`, `CalibrationEpisodeSpec`, `CalibrationArmOutcome`, `PairedEpisodeCalibrationDelta`, `PairedCalibrationReport`, `CalibrationMitigationGateVerdict`, `compute_ece`, `compute_mean_brier` (`cml.eval.paired_control_calibration`) — deterministic identical-seed paired A/B calibration runner comparing `arm_a` (memory/compaction enabled) vs. `arm_b` (memory disabled) to isolate compaction-attributable ECE/Brier drift above the empirical `seed_noise_band` and accept mitigations via `gate_mitigation()` only when `|marginal_ece_delta|` shrinks beyond noise.

## Configuration

**CMLConfig** — api_key, base_url, tenant_id, timeout, max_retries, retry_delay, admin_api_key, verify_ssl. See [Configuration](configuration.md) for env vars.

### Internal LLM Usage

With default server settings: write uses ~1 internal LLM call per chunk; read uses 1–2 calls (query classification + optional constraint reranking); turn uses ~5–10 calls (retrieve + 2 writes + reconsolidation). Full breakdown in [Configuration — Internal LLM Call Counts](configuration.md#internal-llm-call-counts-default-settings).
