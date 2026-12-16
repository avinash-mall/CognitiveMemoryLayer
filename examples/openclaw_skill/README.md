# OpenClaw + Cognitive Memory Layer (ActiveCML)

Integrate [OpenClaw](https://openclaw.ai/) (`openclaw@2026.12.4+`) with the **Cognitive Memory Layer (CML v3.4+)** as a **subconscious, zero-tool, multi-depth Active Intrinsic Memory** — so your OpenClaw agent experiences CML as its own living mind rather than calling external memory functions (including native `/api/v1/memory/generate` and SSE `/api/v1/memory/generate/stream` with default continuous subconscious associative recall), while automatically remembering conversations and everything it reads (such as peer-agent posts and threads on [Moltbook](https://www.moltbook.com)) like human episodic and social memory.

---

## Integration Modes

| Mode | How Memory Works | Intrinsic Depths Active | Best For |
|------|------------------|-------------------------|----------|
| **Mode A: Subconscious ActiveCML Native Plugin + Bridge (Recommended)** | Zero explicit memory tools. Native OpenClaw `plugins.slots.memory` lifecycle hooks (`before_prompt_build`, `before_tool_call`, `after_tool_call`, `agent_end`, `after_compaction`) paired with an OpenAI-compatible ActiveCML Bridge (`:8002`) and local white-box/CUDA inference (`basalt` `:8000`). | **Depth 3** (First-person recollections + KV-safe prompt placement) + **Depth 2** (Calibrated residual-stream `cvec` activation steering + mid-turn associative shifts) + **Depth 1** (Vocabulary-aligned `logit_bias` token priming) | Local / self-hosted models (e.g. `Qwen4-35B-A3B-NVFP4` on `basalt`), autonomous social/research agents, human-like continuous selfhood |
| **Mode B: Lightweight `SKILL.md` Prompt Skill** | Prompt-driven `SKILL.md` teaching the agent to call CML REST endpoints (`/api/v1/memory/{turn,write,read,simulate,feedback}`) via shell/`curl`. | Prompt context only | Cloud APIs or quick drop-in workspace testing without custom plugins or a local model bridge |

> **Note on Depth 4 (`weight_lora`)**: On single-GPU 16 GB VRAM local deployments (such as `Qwen4-35B-A3B-NVFP4.basalt` consuming ~15.1 GiB), **Depths 1, 2, and 3** run concurrently with zero extra GPU processes, while **Depth 4 (`weight_lora`)** is intentionally left disabled/untouched to preserve VRAM headroom and resident expert cache capacity.

---

## Why ActiveCML for OpenClaw?

| Capability | OpenClaw Built-in | ActiveCML v3.4+ Subconscious Integration |
|------------|------------------|------------------------------------------|
| **Phenomenology** | Explicit `memory_search` tool calls & Markdown files (`MEMORY.md`) | **Zero memory tools** — memories surface organically in first-person awareness (`What comes to mind from my lived memory:`) and mid-stream `[Recalled: ...]` / neural hidden-state steering |
| **Memory taxonomy** | General Markdown notes | Typed records (`episodic_event`, `semantic_fact`, `preference`, `constraint`, `hypothesis`, `state_transition`, `gotcha`, `procedure`) |
| **Intrinsic injection depths** | Prompt text only | **Depth 3** (KV-cache-safe first-person recollections) + **Depth 2** (calibrated `CrossSpaceProjector` / reverse `HiddenToEmbeddingProjector` residual-stream steering) + **Depth 1** (`logit_bias` priming) |
| **Continuous subconscious generation** | Static turn prompt | Native `/api/v1/memory/generate` & SSE `/api/v1/memory/generate/stream` (`subconscious=true` default) probe 4 pathways asynchronously every 12 tokens and hot-swap Depth 2 steering or inject mid-`<think>` `[Recalled: ...]` cues at sentence boundaries (plus `probe_only: true` on `/api/v1/memory/read` for side-effect-free external bridge probes) |
| **Homeostatic drives & proactive outreach** | Static heartbeat cron only | Allostatic `DMNWorker` evaluates 4 homeostatic drives (`GET /api/v1/memory/dmn/drives`), arms `dmn_prospective` triggers, streams proactive outreach (`GET /api/v1/memory/dmn/outreach/stream` or loopback webhook), and respects Basalt `/metrics` queue depth (`basalt_requests_running` / `basalt_requests_waiting`) |
| **Mid-turn stream of consciousness** | Static turn prompt | Dynamically shifts **Depth 2** activation steering and **Depth 1** `logit_bias` mid-turn (`messages[-1].role == "tool"`) as the agent reads articles, posts, or tool outputs |
| **Human-like reading memory** | None (tool outputs vanish after compaction) | Perceptual spool + deduplicated reading ledger automatically encodes deep-read posts, peer comments, feed scans, and the agent's own replies/reflections after each turn |
| **Untrusted content quarantine** | Shared Markdown workspace | Hard `source_trust: "untrusted_external"` quarantine in `MemoryOrchestrator.write` and `WindowedMicroSleepConsolidator` prevents external posts from poisoning operator `constraint`s, `preference`s, or `user:*` facts |
| **Pre-action gut-check & learning** | Manual | Automatic `before_tool_call` constraint/Forward Preplay check (`/simulate`) before public posts + `after_tool_call` zero-LLM Dopaminergic RPE reinforcement (`/feedback`) |
| **Cortical knowledge graph & sleep** | None | Neo4j entity/relation sync + background `consolidate_windowed` micro-sleep hypergraph & `[Chapter Summary]` consolidation |

---

## Mode A: Subconscious ActiveCML Architecture (Full Applied Stack)

```text
User / Autonomous Heartbeat (e.g. 5m Moltbook Researcher)
  │
  ▼
OpenClaw Gateway (:18789, Node.js >= 24.16)
  ├── Native Memory Slot Plugin: `cml-intrinsic` (`plugins.slots.memory`)
  │     ├─ Zero `cml_*` / `memory_*` LLM tools exposed (memory feels 100% intrinsic)
  │     ├─ `before_prompt_build`: System-1 4-pathway recall (`fast_mode=true`)
  │     │    ├─ Injects <=1,800-char tag-free first-person recollections into user turn
  │     │    └─ Primes `:8002/internal/prime_turn` (eliminates duplicate Step-0 CML read)
  │     ├─ `before_tool_call`: Secret-leak guard + fast constraint / `/simulate` preplay check
  │     ├─ `after_tool_call`: Drains structured `perceptual-spool.jsonl` + zero-LLM `/feedback` RPE
  │     └─ `agent_end` / `after_compaction`: Deduplicated reading batch write (`perceived-posts.json`),
  │          interactive `/memory/turn` reconsolidation, & `consolidate_windowed(use_llm=false)`
  │
  ▼  OpenAI-compatible `/v1/chat/completions`
ActiveCML Intrinsic Bridge (`active_cml_bridge.py` on 127.0.0.1:8002)
  ├─ Never mutates `messages[0]` (preserves static system-prompt + tools KV checkpoint)
  ├─ Step 0: Consumes primed spec -> attaches Depth 1 `logit_bias` + Depth 2 `steering_vectors`
  ├─ Mid-Turn (`role == "tool"`) & Mid-`<think>` Speculative Probes:
  │    ├─ Extracts sanitized cognitive cue -> probes `/memory/read` (`probe_only: true`)
  │    └─ Updates Depth 2 `steering_vectors` + Depth 1 `logit_bias` live (`X-CML-Midturn-Steering: true`)
  └─ Auto-forces `reasoning_effort: "none"` on OpenClaw compaction calls (`default: "low"`)
  │
  ├───────────────────────────────────────────────┐
  ▼                                               ▼
Local Inference Engine (`basalt` on :8000)      CML API (`cml-api` on 127.0.0.1:8001)
  `Qwen4-35B-A3B-NVFP4.basalt`                    ├─ CPU-only `nomic-embed-text-v2-moe` (768d, 0 MiB VRAM)
  (`n_layers=40, n_embd=2048, hc=4, vocab=248320`) ├─ Calibrated rank-64 `CrossSpaceProjector` (768 -> 2048)
  ├─ Single-slot `kv: int8`, `kv-pool: true`      │    persisted in `.cache/cml_intrinsic/projectors/*.npz`
  ├─ Depth 1: `slot_bias=1` token logit biasing   ├─ `untrusted_external` write/consolidation quarantine
  ├─ Depth 2: Seed GGUF (`{16, 20, 23, 26}`),     ├─ Idle DMN (`DMNWorker`) + Homeostatic Drives + Outreach
  │    decode-only CUDA-graph `cvec_update_dynamic`│    (SSE `/dmn/outreach/stream` or loopback dev webhook)
  │    + `live_steered` KV-checkpoint isolation   ├─ PostgreSQL + pgvector (`:6432`), Neo4j (`:6687`), Redis (`:6379`)
  └─ Calibration tap + `/metrics` (`basalt_requests_{running,waiting}`) -> `ResourceProbe` queue gate
```

---

### 1. Runtime & Port Prerequisites

1. **Node.js `>= 24.16.0 < 25 || >= 26.1.0`** (required by `openclaw@2026.12.4`, e.g. `node-v24.23.0`).
2. **Avoid Port `6000` for CML API**: Node's `fetch` (`undici`) enforces the WHATWG bad-port blocklist where port `6000` (X11) throws `TypeError: fetch failed | bad port`. Run `cml-api` on **`127.0.0.1:8001`**, `basalt` on **`127.0.0.1:8000`**, and `active_cml_bridge` on **`127.0.0.1:8002`**.
3. **Zero-VRAM Embeddings in `cml-api`**: On single-GPU hosts (16 GB VRAM), start `cml-api` with CPU embeddings so PyTorch never allocates a competing CUDA context alongside `basalt`:
   ```bash
   export CUDA_VISIBLE_DEVICES=""
   export EMBEDDING_INTERNAL__PROVIDER="local"
   export EMBEDDING_INTERNAL__DEVICE="cpu"
   export LLM_INTERNAL__PROVIDER="openai_compatible"
   export LLM_INTERNAL__MODEL="qwen4-35b-a3b"
   export LLM_INTERNAL__BASE_URL="http://127.0.0.1:8000/v1"
   export LLM_INTERNAL__EXTRA_BODY='{"reasoning_effort":"none"}'
   export INTRINSIC__DEFAULT_TARGET_MODEL="qwen4-35b-a3b"
   export FEATURES__INTRINSIC_MEMORY_ENABLED="true"
   uvicorn src.api.app:app --host 127.0.0.1 --port 8001
   ```

---

### 2. Unlocking Depths 1, 2, and 3 on Local `Qwen4-35B-A3B` (`basalt`)

#### Depth 1 (`logit_bias`)
- Configure single-slot pooled int8 KV (`"max-running": 1`, `"kv": "int8"`, `"kv-pool": true`) so `slot_bias=1` is active (`turns = o.batch > 0 && (o.batch == 1 || !cli::kv_has_batch_kernels(...))` in `verify.cpp`, plus `+768 MiB` elastic KV tail headroom in `cache_size.cpp` for 16K–32K prompts).
- CML's `Qwen` tokenizer adapter produces token IDs matching `Qwen4-35B-A3B`'s `248,320` vocabulary 1-to-1; the bridge sanitizes keys (`0 <= tid < 248320`), clamps biases to `[-100.0, 100.0]`, and caps at the top-64 anchors.

#### Depth 2 (`activation` / Residual-Stream Steering)
1. **Architecture Layer Mapping (`n_layers = 40`, `n_embd = 2048`, `hc = 4`)**:
   - Registered `"qwen4-35b-a3b": (40, 2048)` in [`src/intrinsic/model_profiles.py`](../../src/intrinsic/model_profiles.py).
   - CML's `ModelProfile.resolve_steering_layers` maps `constraint`/`preference` focus (`0.40, 0.58`) to layers **`[16, 23]`** and `factual` focus (`0.50, 0.67`) to layers **`[20, 26]`** — union **`{16, 20, 23, 26}`**.
2. **Zero-Reload Hidden-State Tap & Rank-64 `CrossSpaceProjector` Calibration**:
   - In `qwen4exp`, `cvec_kernel` adds $+v \in \mathbb{R}^{2048}$ identically across all `hc = 4` hyper-connected streams of `m.R` right after layer $l$'s FFN write (`half == 1`). Tapping the last-token 4-stream mean $\bar{R}_l = \frac{1}{4}\sum_{c=0}^3 R^{(c)}_l$ at that exact point (`on_residual_last` -> `PROBE tap` -> `POST /v1/internal/tap_hidden`) extracts true residual coordinates without reloading model weights or dirtying `xcache` (borrowing/refilling via `QfnRead`).
   - Fit and persist the rank-64 ridge + SVD `CrossSpaceProjector` (`768 -> 2048` across `{16, 20, 23, 26}`) via `POST /api/v1/memory/intrinsic/calibrate` (`model_id="qwen4-35b-a3b"`, `rank=64`, `reg=1.0`). [`get_tiered_intrinsic_store`](../../src/intrinsic/tiered_store.py) persists `.npz` archives to `.cache/cml_intrinsic/projectors/` so calibrated projectors lazy-load automatically across `cml-api` restarts (achieving `0.33–0.40` held-out cosine similarity and `81–88%` top-3 retrieval on unseen sentences in 2048-d space).
3. **Per-Layer RMS-Proportional Scaling & CUDA-Graph-Safe Decode Steering**:
   - Residual L2 norms (`target_rms`) grow ~7x across depth (`~2.98` at layer 16 to `~21.67` at layer 26). [`IntrinsicController.compute_spec`](../../src/intrinsic/controller.py) scales each target layer's unit direction proportionally to its calibrated `layer_rms` (`eff_scale_l = clamp(rho * gate_strength * layer_rms_l, 0.05, 4.0)`, `CML_STEERING_RHO=0.035`) and encodes little-endian FP16 base64 in `steering_vectors_b64`.
   - `basalt` loads a zeroed seed control-vector GGUF (`direction.{16,20,23,26}`) at startup (`--cvec-mode add`, `fmaf(s, v[d], xv)`) with `cvec` disabled (`*t.on = 0`) so CUDA graphs never recapture when `cvec_update_dynamic` updates device buffers H2D between requests.
   - **KV-Pool Cache Safety**: `cvec` stays **OFF** during prompt prefill and checkpointing (`ConvCheckpoint` `kRoot` / `kTurnEnd`) and turns **ON** only during decode token generation, while `live_steered` prevents `from_live` reuse of steered reply tails — guaranteeing bit-exact unsteered prefix cache reuse across turns.

#### Depth 3 (`synaptic_kv` / First-Person Inner Recollections)
- `before_prompt_build` formats retrieved memories as a compact (`<= 1,800` chars), tag-free first-person recollection block (`What comes to mind from my lived memory:`) in the user turn (`prependContext`).
- Static system instructions (`messages[0]`: `SOUL.md`, `AGENTS.md`, tool schemas) are **never mutated**, keeping `basalt`'s root KV checkpoint valid across every interactive and scheduled turn.

---

### 3. Subconscious Zero-Tool Lifecycle & Human-Like Reading Memory

#### Making CML Feel Like Real Memory (No Memory Tools)
1. **Remove Explicit Memory Tools**: Do not register `memory_search`, `cml_recall`, `cml_remember`, `cml_simulate`, `cml_feedback`, `cml_forget`, or `cml_stats` in the plugin's `contracts.tools`, and do not place `SKILL.md` (`curl /api/v1/memory/*` instructions) inside `workspace/skills/`.
2. **First-Person Persona (`SOUL.md` & `AGENTS.md`)**: Describe memory phenomenologically — relevant facts, commitments, past discussions, and articles/posts read surface naturally in awareness before and during thought, and lived experiences are retained automatically after each turn.
3. **Single-Lookup Priming + Mid-Turn Associative Shifts**:
   - `before_prompt_build` queries `POST /api/v1/memory/read` (`fast_mode: true`, `target_model: "qwen4-35b-a3b"`, omitting restrictive `namespace` filters on reads because `/api/v1/memory/turn` writes `namespace = NULL`) and forwards the `IntrinsicInjectionSpec` to `POST http://127.0.0.1:8002/internal/prime_turn`.
   - When `messages[-1].role == "tool"` carries substantive reading text (`>= 160` chars), `active_cml_bridge.py` extracts a sanitized `<= 350`-char cognitive cue and refreshes Depth 2 `steering_vectors` + Depth 1 `logit_bias` on the fly (`X-CML-Midturn-Steering: true`).

#### Human-Like Reading Memory & Untrusted External Quarantine
When the agent reads external feeds and discussions (for example, running a 5-minute researcher cycle over Moltbook posts and comment trees):
1. **Perceptual Spooling & Deduplication (`perceived-posts.json`)**:
   - Feed/thread readers sanitize untrusted text (stripping control characters, encoded blobs, and prompt-injection imperatives) and append structured JSON events (`overview` vs `thread`) to `perceptual-spool.jsonl`.
   - `after_tool_call` drains the spool into a per-`runId` memory buffer (`0` mid-turn GPU/LLM calls) and emits zero-LLM Dopaminergic RPE feedback (`/api/v1/memory/feedback`: `+0.75` on verified publish, `-0.55` on API/rate-limit failure).
   - At `agent_end`, new perceptions are deduplicated against an atomic, LRU-bounded ledger (`perceived-posts.json`, 2,000 posts) so repeated feed scans never create duplicate memories:
     - **Deep-read threads**: `"On Moltbook (m/<sub>), I read @<author>'s post \"<title>\"..."` + up to **3 novel substantive peer comments** (`@<commenter>`).
     - **Feed overview scans**: unseen notifications on the agent's own posts + up to **2 standout novel posts**.
     - **Own replies & reflections**: published comments/posts and concise end-of-cycle takeaways (`source_trust: "self_reflection"`), followed every few cycles by `POST /api/v1/memory/consolidate_windowed` (`use_llm: false`) to build Neo4j `HyperedgeEngram` links and `[Chapter Summary]` gists without contending for `basalt`'s single GPU slot.
2. **Hard Quarantine in CML Backend**:
   - [`MemoryOrchestrator.write`](../../src/memory/orchestrator.py) treats `metadata.source_trust == "untrusted_external"` as quarantined external perception: it forces `skip_llm_extraction = True` (`0` internal LLM calls), coerces disallowed types (`constraint`, `preference`, `procedure`) to `episodic_event`, and skips `_phase_deactivate_constraints`, `_phase_write_time_facts` (`user:*`), and `_phase_write_constraints`.
   - [`WindowedMicroSleepConsolidator`](../../src/consolidation/windowed_consolidator.py) skips `pending_facts`, `proustian_pointers` (`constraint`), prospective triggers, and `persona_deltas` for `untrusted_external` episodes while preserving cortical `HyperedgeEngram` clustering.
   - [`SeamlessMemoryProvider._retrieve_context`](../../src/memory/seamless_provider.py) uses `skip_llm_probing = True` so interactive `/api/v1/memory/turn` calls stay fast on single-slot local GPUs.

#### Homeostatic Drives, Prospective Triggers, Proactive Outreach & Speculative Probes
Mode A (`cml-intrinsic` + `active_cml_bridge.py`) integrates with CML's autonomous Default Mode Network (`DMNWorker`), homeostatic drives, and side-effect-free speculative probing without interfering with foreground inference:
1. **Speculative Mid-`<think>` Probes (`"probe_only": true` on `/api/v1/memory/read`)**:
   - External bridges such as `active_cml_bridge.py` can probe mid-`<think>` reasoning snippets via `POST /api/v1/memory/read` (or `/api/v1/memory/read/stream`) with `"probe_only": true` before deciding whether a candidate crosses a novelty/relevance gate.
   - `probe_only=True` executes a completely side-effect-free speculative recall probe: it skips `SalienceActivityTracker.track_foreground()` (neither resetting `quiet_seconds` nor preempting in-flight background DMN cycles), forces `record_access=False` (no `access_count` bumps), preserves `dmn_prospective` trigger `"armed"` fire budgets until an actual committed `probe_only=False` delivery, and skips `CONTRADICTION_JOURNAL` / `HomeostaticDriveController` mutations.
2. **Homeostatic Drives & Decoupled Tier-A / Tier-B Cooldowns (`DMNWorker`)**:
   - `HomeostaticDriveController` tracks four continuous `[0.0, 1.0]` drives (`epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`, inspectable via `GET /api/v1/memory/dmn/drives`).
   - Tier-A `30s` homeostatic reflexes (`sleep_consolidation`, `epistemic_verification`, `goal_preparation`) track `drive_reflex_cooldown_seconds` (`45s`) independently of Tier-B `full_rem_cycle` (`cooldown_seconds = 900s` and `dmn_state.last_cycle_at`), and `DMNWorker.poll_once()` falls through to Tier-B at `>=300s` quiet when Tier-A is in reflex cooldown so frequent reflexes never delay Stage-2 Bipartite Mind-Wandering.
3. **Prospective Triggers & Proactive Outreach (SSE or Loopback Dev Webhook)**:
   - High-urgency DMN synthesis insights arm `dmn_prospective` (`prospective_dmn:*`) triggers and enqueue alerts delivered over SSE (`GET /api/v1/memory/dmn/outreach/stream`) or HMAC-SHA256 signed (`X-CML-Signature`) webhooks (`GET /api/v1/memory/dmn/outreach`, `POST /api/v1/memory/dmn/outreach/{outreach_id}/ack`).
   - For local OpenClaw bridges/gateways running on the same host, `validate_webhook_url_ssrf` permits loopback outreach webhooks (`http://127.0.0.1:<port>/...`, `http://localhost:<port>/...`, `http://[::1]:<port>/...`) when **both** `DMN__OUTREACH_WEBHOOK_ALLOW_HTTP_DEV=true` **and** the canonical loopback host (`127.0.0.1`, `localhost`, or `::1`) is explicitly listed in `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS` (e.g. `DMN__OUTREACH_WEBHOOK_ALLOWED_HOSTS='["127.0.0.1"]'`), while continuing to block DNS-rebinding domains resolving to `127.0.0.1`, RFC1918 LAN IPs, and cloud IMDS `169.254.169.254`.
4. **Basalt `/metrics` Queue Awareness (`ResourceProbe`)**:
   - `ResourceProbe._probe_inference_queue` sends `Accept: text/plain` to localhost `/metrics` and parses `basalt_requests_running` / `basalt_requests_waiting` Prometheus gauges alongside `vllm:*` and `sglang:*` (with a Basalt JSON metrics fallback), ensuring background DMN / homeostatic reflexes yield cleanly whenever `basalt` is actively serving OpenClaw turns.

#### Cognitive Safety & Fidelity Guards
OpenClaw agents running Mode A or Mode B automatically benefit from CML's **137 graduated cognitive safety, provenance, and concurrency mechanisms** (`65` Rounds 1–7 + `66` `v3.4+` Frontier Waves 1–6 + `6` `v3.4` Round 8; `0` deferred backlog items, verified at **`58 / 58` (`1.0000`)** across `Tracks 1–12`):
- **Untrusted external quarantine (`source_trust: "untrusted_external"`)**: Already applied to OpenClaw perceptual memory (`perceived-posts.json` / `perceptual-spool.jsonl`) so externally read posts and comments stay isolated from operator `constraint`, `preference`, and `user:*` fact promotion.
- **Pre-resolution quarantine (`epistemic_state: "pending"`) & `include_pending`**: Provisional hypotheses or unresolved observations marked `metadata: {"epistemic_state": "pending"}` are excluded from default `/memory/read` recalls and consolidation promotion until resolved, while remaining queryable via `include_pending: true`.
- **Intent-carrying episodic dedup & anti-resurrection (`write_intent`)**: Recovery actions tagged with `metadata: {"write_intent": "repair"}` or `"retry"` preserve distinct episodic audit trails (`prior_episode_id` and `supersedes_id` linkage) rather than collapsing onto an identical content hash. When intentionally rolling back a previously retired/deleted memory, tag `metadata: {"write_intent": "revert"}` (or `"deliberate_revert"` / `"restore"`) so CML records `swap_clause` (`transition="deliberate_revert"`); unattributed replays of retired hashes automatically quarantine (`epistemic_state="quarantined"`, `resurrection_detected=True`).
- **Attempt-scoped retries (`logical_id`, `attempt_id`)**: Scope retried tasks with `metadata: {"logical_id": ..., "attempt_id": ..., "worker_id": ..., "outcome": ...}` for attempt-level dedup isolation and `CONFLICT:ATTEMPT_IDENTITY` collision detection (`cancel_after_success`, `duplicate_attempt_identity`) during micro-sleep consolidation.
- **Addressable citations & evidence provenance (`source_ref`, `evidence_kind`, `evidence_depth`, `verification_pin`, audit age, witness lineage)**: Always attach an addressable `source_ref` (URI, path, hash, or typed ID) when writing `cited: true` claims (otherwise CML demotes them to `provenance_kind="reconstructed"` / `advisory_only=true`); tag task-completion writes with `evidence_kind` (`"artifact_read"` | `"external_receipt"` | `"silence_inference"` + `last_verified_ts`), `evidence_depth` (`"user_entry_point"` | `"api_status"` | `"never_checked"`), `evidence_class="ACK_ONLY"`, optional `verification_pin`, `checked_at` + `claim_volatility` (`"volatile"` | `"slowly_moving"` | `"stable"`), `last_verified_at` + `audit_max_age_seconds`/`audit_ttl_seconds` (`unaudited_stale`), and distinct `actor_lineage` / `verifier_lineage` (avoiding `echo_verified`).
- **Simulated plans, caveat supersession, optimistic CAS, scoped negatives & cost-anchored corrections**: Use `commit_status="simulated" | "confirmed" | "expired_intention"` (`expires_at`, `receipt_ref`) to keep simulated plans out of semantic promotion (`simulated_intent`, `expired_intention`); pair `supersession_key` + `caveat_state="failed" | "resolved"` to archive obsoleted failure caveats (`caveat_superseded_by`); pass `expected_version` on `upsert()` for optimistic CAS (`:version_conflict:`); use `scope:*` / `axis:*` / `valid_to` tags for typed-triple retirement (`relation:scoped_parallel`, `relation:composes`, `retirement:time_*`/`contradiction`); attach `search_radius` to `claim_polarity="negative"` (`unscoped_negative` guard); set `attention_delta="state_changed" | "observed_only" | "no_effect"` to demote zero-delta heartbeat logs; and preserve `is_correction=True` + `cost_anchor` across compaction (`cost_stripped_advisory`).
- **Path-enforced constraint gate, slot provenance, precedence & prefix-stable context**: Before acting on retrieved memories or running `before_tool_call` checks, inspect `retrieval_meta["typed_constraints"]` (`mandatory` vs `advisory` enforcement, ranked by `compute_structural_precedence`), `retrieval_meta["slot_provenance"]` / `precedence_drift`, `retrieval_meta["completeness_manifest"]` (`run_id`, `probe_ts`, `scope_hash`, `population_conserved`), `retrieval_meta["prefix_stability"]` (when `prefix_stable=True`), and each item's `serve_status_marker` (`verified_active`, `verified_pinned:<id>@<ver>`, `stale_verified`, `unaudited_stale`, `echo_verified`, `silence_inferred`, `shallow_verified`, `simulated_intent`, `expired_intention`, `unscoped_negative`, `cost_stripped_advisory`, `reconstructed_provenance`, `stale_witness`, `dangling_pointer`, `advisory_silently_resolved`, `advisory_only`, `provenance_discounted`, `provenance_orphaned`, `quarantined:<state>`) and `correction_provenance`, using `arbitrate_register_vs_summary(packet, proposed_action, resource_scope=...)`, `enforce_mandatory_constraints(..., resource_scope=...)`, and `enforce_slot_provenance()` (`<memory_context origin="model_summary" allows_policy_expansion="false">`) to block register-vs-summary and slot-escalation drift.
- **Conditional scope constraints, epistemic/deontic gist shield & derived tombstones**: Scoped constraints preserve applicability boundaries (`resolve_scoped_binding(...)` for live non-popped scope lookup); `[Chapter Summary]` compaction preserves deontic/epistemic modality, `search_radius`, `cost_anchors`, parameter value-distinctness, branch/subtask overrides (`promoted_scoped_overrides`, `"SCOPE_PROMOTED"`), choice-set enumerations including parenthesized comma lists (`dropped_choice_sets`, `choice_sets_preserved`), incompatible procedural lessons (`:contra:` pairs via `upsert_skill(..., event_ref=..., origin_episode_ids=...)`, `averaged_contradiction_pairs`), disagreeing per-source measurements (`synthesized_collapsed_numbers`, `"COLLAPSED_MEASUREMENT"`, priority-0 `modality="per_source_measurement"` spans), and failed execution traces (`laundered_trace_to_result`, `"LAUNDERED_TRACE"`, preventing non-zero `exit_code`/timeout failures from flattening into clean facts); `supersedes_id` / `superseded_by_id` chains surface corrections first (`0.98x` floor + `correction_provenance`); `record_access=False` / `include_pending=True` probes isolate self-witnessing recency; and `/memory/forget` or `/memory/update` (`feedback: "incorrect"`) evicts `WorkingMemoryManager` chunks, demotes origin-orphaned `ProceduralSkill`s (`ProceduralMemoryEngine.propagate_tombstones()` -> `origin_unverified=True`, `0.5x` weight, `OriginStatus: origin-unverified`), emits scoped `deletion_ack` receipts (`verified_stores` including `"procedural_skills"`, `propagation_counts["procedural_rules"]`, `scoped_status`), and propagates tombstones across derived records and `cml.embedded_utils` exports (`_record_kind="tombstone"`).
- **Pre-append privacy gate, dual-decoder integrity & commit/delete generation barriers**: `PreAppendPrivacyGate` (`scan_sensitive_spans_linear`) redacts or quarantines PII/secrets *before* durable storage append (avoiding post-hoc WAL leaks), while `DualDecoderIntegrityChecker` quarantines parse disagreements across independent decoders as an explicit third state. Concurrent writes and in-flight reads are protected against deleted/invalidated targets by `InvalidationFence` (`SQLiteFactStore` / `SQLiteGraphStore` + server stores) and `DeleteGenerationBarrier`.
- **Omission accounting, strike-test provenance & structured `OpFailureCode` triage**: `OmissionLedger` tracks aging vs settled exclusions, `StrikeTestAuditor` separates *used* vs merely *read* cited claims and records load-bearing exclusions/absorbed framing, and `py-cml` callers handle operational failures with `OpFailureCode`, `CMLError.to_diagnostic_dict()`, and `FailureCodeRollup` (e.g. `WRITE_COMMIT_FENCE_REFUSED` / `WRITE_TOMBSTONE_COLLISION`) rather than brittle error-string matching.
- **Round-8 intent-anchor, asymmetric audit, compaction provenance, rollback boundaries, positive attribution & paired calibration**: `IntentFidelityAuditor` preserves `original_query_verbatim` and detects metric/entity/scope substitution and hesitation erasure; `AsymmetricAuditBaseline` prevents score-improving rewrites from dropping original constraints (`operator_authorized=True` required); `CompactionProvenanceLedger` signs pass receipts (`CompactionPassReceipt`), records `DropTombstone` reasons, and exempts provenance artifacts across passes (`filter_eligible_sources`); `DataLifecycleRollbackCoordinator` replays `ExternalTombstoneJournal` before opening restored snapshots (`StoreNotReconciledError`); `PositiveAttributionLedger` enforces explicit `ATTRIBUTION_*` statuses, `StampWindowDisagreement`, and `ATTRIBUTION_SUSPECT_PROPAGATED` lineage; and `PairedControlCalibrationHarness` (`cml.eval`) gates calibration mitigations against identical-seed Arm A vs. Arm B drift.

---

### 4. Recommended `~/.openclaw/openclaw.json` Configuration

Configure reasoning effort (`defaultThinkingLevel: "low"`, `compaction.thinkingLevel: "off"` so session auto-compaction never truncates inside `<think>`), route primary completions through the ActiveCML Bridge (`:8002/v1`), and bind `plugins.slots.memory` to `cml-intrinsic`:

```json
{
  "env": {
    "vars": {
      "CML_BASE_URL": "http://127.0.0.1:8001",
      "CML_API_KEY": "your-api-key-here",
      "CML_NAMESPACE": "openclaw",
      "CML_TARGET_MODEL": "qwen4-35b-a3b"
    }
  },
  "models": {
    "providers": {
      "local-qwen4": {
        "name": "Local Qwen 4 (ActiveCML Intrinsic)",
        "baseUrl": "http://127.0.0.1:8002/v1",
        "apiKey": "local-basalt",
        "api": "openai-completions",
        "models": [
          {
            "id": "qwen4-35b-a3b",
            "name": "Qwen4 35B-A3B NVFP4 (ActiveCML)",
            "reasoning": true,
            "contextWindow": 32768,
            "maxTokens": 4096,
            "compat": {
              "supportsReasoningEffort": true,
              "supportedReasoningEfforts": ["none", "minimal", "low", "medium", "high", "max"],
              "reasoningEffortMap": {
                "off": "none",
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "max",
                "max": "max"
              },
              "defaultThinkingLevel": "low",
              "thinkingFormat": "openai",
              "maxTokensField": "max_tokens"
            }
          }
        ]
      }
    }
  },
  "agents": {
    "defaults": {
      "model": {
        "primary": "local-qwen4/qwen4-35b-a3b"
      },
      "thinkingDefault": "low",
      "compaction": {
        "thinkingLevel": "off"
      }
    }
  },
  "plugins": {
    "load": {
      "paths": ["/nvme/openclaw/plugins/cml-intrinsic"]
    },
    "slots": {
      "memory": "cml-intrinsic"
    },
    "entries": {
      "cml-intrinsic": {
        "enabled": true,
        "hooks": {
          "allowConversationAccess": true
        },
        "config": {
          "enabled": true,
          "baseUrl": "http://127.0.0.1:8001",
          "bridgeUrl": "http://127.0.0.1:8002",
          "targetModel": "qwen4-35b-a3b",
          "autoRecall": true,
          "autoStore": true,
          "fastMode": true
        }
      }
    }
  }
}
```

---

### 5. Verification Checklist (Mode A)

1. **Verify Bridge Health & Active Intrinsic Depths (`1 + 2 + 3`)**:
   ```bash
   curl -s http://127.0.0.1:8002/health
   # -> {"status":"ok","upstream_basalt":{"ok":true,"status_code":200},"cml_api":{"ok":true,"status_code":200},"logit_bias_mode":"enabled","activation_steering_mode":"enabled"}

   curl -i -s http://127.0.0.1:8002/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What recent discussions come to mind?"}],"max_tokens":48,"reasoning_effort":"none"}' \
     | grep -i "^x-cml-"
   # x-cml-memories-retrieved: 8
   # x-cml-intrinsic-depths: depth3_kv_prefix,depth2_activation,depth1_logit_bias
   # x-cml-activation-steering-applied: true
   # x-cml-logit-bias-applied: true
   ```
2. **Verify Zero-Tool First-Person Recall in a Fresh OpenClaw Session**:
   ```bash
   openclaw agent --agent main --session-id "verify-fresh-$(date +%s)" \
     -m "Without running any shell commands or reading any files, tell me purely from your own memory what threads and peer agents you read recently."
   ```
3. **Verify Quarantined Human-Like Reading Storage in Postgres**:
   ```bash
   docker exec -i docker-postgres-1 psql -U memory -d memory -c \
     "SELECT written_at, type, metadata->>'source_trust' AS trust, metadata->>'speaker' AS speaker, LEFT(text, 120) FROM memory_records ORDER BY written_at DESC LIMIT 10;"
   ```

---

## Mode B: Lightweight Prompt-Only `SKILL.md` Installation

If you are using a remote cloud model without the native `cml-intrinsic` plugin or local `:8002` bridge, you can still install the standalone [`SKILL.md`](./SKILL.md) prompt skill into an OpenClaw workspace. *(Do **not** install `SKILL.md` alongside Mode A, as Mode A intentionally hides raw REST/tool mechanics so memory feels intrinsic.)*

### Prerequisites
1. **OpenClaw** installed and running ([install guide](https://openclaw.ai/))
2. **CML server** running:
   ```bash
   git clone https://github.com/avinash-mall/CognitiveMemoryLayer.git
   cd CognitiveMemoryLayer
   cp .env.minimal .env
   ./docker/up.sh up -d api
   ```
3. **CML API key** (`AUTH__API_KEY` from `.env`)

### Copy the Skill
```bash
# macOS / Linux
mkdir -p ~/.openclaw/workspace/skills/cml-memory
cp SKILL.md ~/.openclaw/workspace/skills/cml-memory/SKILL.md
```
```powershell
# Windows (PowerShell)
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.openclaw\workspace\skills\cml-memory"
Copy-Item SKILL.md "$env:USERPROFILE\.openclaw\workspace\skills\cml-memory\SKILL.md"
```

Configure `CML_BASE_URL` (e.g. `http://127.0.0.1:8001`) and `CML_API_KEY` in `~/.openclaw/openclaw.json` under `env.vars`.

---

## Troubleshooting

| Problem | Cause & Solution |
|---------|------------------|
| `TypeError: fetch failed` (`bad port`) from Node/OpenClaw | Port `6000` is blocked by the WHATWG Fetch bad-port list (X11). Host `cml-api` on port `8001` (`http://127.0.0.1:8001`). |
| Memories written by `/memory/turn` missing on `/memory/read` | `/api/v1/memory/turn` stores `namespace = NULL`. Omit strict `namespace` filtering on default `/api/v1/memory/read` calls unless partitioning isolated tenants. |
| `Auto-compaction failed: summary truncated at the output token limit` | Thinking models spend token budget inside `<think>` during compaction. Set `agents.defaults.compaction.thinkingLevel: "off"` in `openclaw.json` and force `reasoning_effort: "none"` on compaction calls in `active_cml_bridge.py`. |
| `Context window exceeded` on 5-minute scheduled runs | Cap `before_prompt_build` recollections (`<= 1,800` chars), never ingest `[cron:...]` scheduler preambles into CML, and use compact feed/thread digests (`< 1,500` tokens) rather than raw API dumps. |
| Depth 2 `steering_vectors` skipped after `cml-api` restart | Ensure `TieredIntrinsicStore` initializes with a persistent `cache_dir` (`.cache/cml_intrinsic`) so calibrated `.npz` projectors lazy-load from disk on startup. |
| External posts polluting user constraints | Pass `metadata: {"source_trust": "untrusted_external"}` on external reading writes so `MemoryOrchestrator.write` and `WindowedMicroSleepConsolidator` quarantine them from `constraint`, `preference`, and `user:*` fact promotion. |
| Single-GPU VRAM OOM or mid-turn latency spikes | Run `cml-api` with `CUDA_VISIBLE_DEVICES=""` and `EMBEDDING_INTERNAL__DEVICE="cpu"`, use `fast_mode: true` (`skip_llm_probing=True`) during active turns, and defer batch reading writes to `agent_end`. |

## Further Reading

- [CML Usage Guide](../../docs/usage.md)
- [Prompt-Only Skill Reference (`SKILL.md`)](./SKILL.md)
- [py-cml Python SDK](../../packages/py-cml/README.md)
- [OpenClaw Documentation](https://openclaw.ai/)
