# Cognitive Memory Layer Examples

Runnable examples for CML v3.4+ live in:

- `examples/`
- `packages/py-cml/examples/`
- `examples/openclaw_skill/` (OpenClaw ActiveCML subconscious native memory-slot integration guide + `SKILL.md` prompt-only fallback)

Use the runner to see the current catalog:

```bash
python scripts/run_examples.py --list
```

## Prerequisites

- Copy `.env.minimal` to `.env` (or configure `.env`) and start the API and backing services for API-based examples:
  ```bash
  cp .env.minimal .env
  ./docker/up.sh up -d api
  ```
- Set these in the repo root `.env`:
  - `CML_API_KEY` (matches server `AUTH__API_KEY`)
  - `CML_BASE_URL` (e.g. `http://localhost:8000`)
- Set `CML_ADMIN_API_KEY` for read-only admin examples.
- Set LLM env vars when running LLM-backed examples:
  - OpenAI-compatible examples: `OPENAI_API_KEY` + `OPENAI_MODEL`, or `LLM_INTERNAL__MODEL` + `LLM_INTERNAL__BASE_URL`
  - Anthropic example: `ANTHROPIC_API_KEY` + `ANTHROPIC_MODEL`
- Install dependencies:
  - `pip install -e .`
  - or `pip install -r examples/requirements.txt`
  - embedded example: `pip install -e ".[embedded]"`
- Quick offline/hermetic embedded run (uses mock embeddings and deterministic heuristics without loading local model weights or calling an external LLM):
  ```bash
  EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false python examples/embedded_mode.py
  ```

## Example Catalog

| Example | Kind | Description |
|---------|------|-------------|
| `quickstart.py` | Python | Minimal sync write, `fast_mode=True` read, stream, and context example |
| `basic_usage.py` | Python | Typed writes (`STATE_TRANSITION`, `GOTCHA`), `format_invariant_constraints()`, update, stats, and forget |
| `async_example.py` | Python | Async `write_batch`, gather writes, batch reads, `fast_mode=True`, and SSE streaming |
| `embedded_mode.py` | Python | Zero-server SQLite embedded parity (`write_batch`, `consolidate_windowed`, `simulate`, `feedback`) |
| `agent_integration.py` | Python | Agent loop with `read_safe()`, `simulate()` forward preplay, `feedback()` RPE, and `consolidate_windowed()` |
| `bulk_ingestion.py` | Python | High-throughput `write_batch` with `WriteBatchTurn` and semaphore-limited concurrent ingestion |
| `session_scope.py` | Python | `SessionScope` write/read/turn with `user_timezone` and session context |
| `admin_dashboard.py` | Python | Read-only dashboard/admin helper example (overview, facts, retrieval test, jobs) |
| `chat_with_memory.py` | Python | OpenAI chat loop backed by `memory.turn()` and reconsolidation |
| `openai_tool_calling.py` | Python | OpenAI function-calling with CML memory tools |
| `anthropic_tool_calling.py` | Python | Anthropic tool-use with CML memory tools |
| `langchain_integration.py` | Python | LangChain conversation chain backed by CML |
| `api_direct_minimal.py` | Python | Minimal direct HTTP example with `httpx` |
| `standalone_demo.py` | Python | Broader direct HTTP walkthrough including v3.2 Whole-Brain routes |
| `streamlit_app.py` | Streamlit | Streamlit UI for chat, write/read, sessions, Whole-Brain (`simulate`/`feedback`/`consolidate_windowed`), and Admin tabs |
| `api_curl_examples.sh` | Shell | Direct `curl` examples covering `write_batch`, `consolidate_windowed`, `read` (`fast_mode`), `simulate`, and `feedback` |
| `active_cml_multimodel.py` | Python | Multi-model ActiveCML intrinsic memory & `/api/v1/memory/generate` + `/api/v1/memory/generate/stream` (default continuous subconscious recall) across white-box HF (`Qwen2`/`GPT-2`) and OpenAI/Anthropic/Gemini profiles |
| `packages/py-cml/examples/temporal_fidelity.py` | Python | Historical timestamps (`write_batch` + `WriteBatchTurn`), `since`/`until` filtering, and temporal replay |

Plus:
- [`examples/openclaw_skill/`](openclaw_skill/README.md) — OpenClaw + ActiveCML v3.2+ guide covering zero-tool subconscious integration (Depths 1–3, mid-turn steering, quarantined human-like reading memory) and the prompt-only `SKILL.md` fallback.

## Runner Usage

```bash
python scripts/run_examples.py --list
python scripts/run_examples.py --all
python scripts/run_examples.py --example quickstart
python scripts/run_examples.py --all --include-llm
python scripts/run_examples.py --kind shell --all
python scripts/run_examples.py --kind streamlit --all
```

Runner behavior:

- Discovers examples automatically from `examples/` and `packages/py-cml/examples/`
- Runs Python, shell, and Streamlit examples when the local environment supports them
- Skips missing env or dependency cases with explicit reasons
- Sets `CML_EXAMPLE_NON_INTERACTIVE=1` so interactive examples can run unattended
- Supports optional scripted inputs through `CML_EXAMPLE_INPUTS`

## Manual Runs

```bash
python examples/quickstart.py
python examples/session_scope.py
python examples/admin_dashboard.py
python examples/embedded_mode.py
EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false python examples/active_cml_multimodel.py
python packages/py-cml/examples/temporal_fidelity.py
bash examples/api_curl_examples.sh
streamlit run examples/streamlit_app.py
```

## Agent & OpenClaw Provenance / Safety Best Practices

When building autonomous or OpenClaw agents on CML v3.4+ (incorporating all **137 graduated mechanisms** verified at **`58 / 58` (`1.0000`)** across `Tracks 1–12`, server or `EmbeddedCognitiveMemoryLayer`, including `/api/v1/memory/generate` and `/api/v1/memory/generate/stream` with default continuous subconscious recall):

- **Intentional rollbacks (`write_intent="revert"`)**: Always set `metadata={"write_intent": "revert"}` (or `"deliberate_revert"` / `"restore"`) when intentionally re-writing retired/deleted facts; unattributed replays of retired content hashes automatically quarantine (`epistemic_state="quarantined"`, `resurrection_detected=True`).
- **Addressable cited claims (`cited=True` + `source_ref`)**: Pass a verifiable `source_ref` (URI, file path, hash, or typed ID) whenever `cited=True`; unaddressable prose citations are demoted to `provenance_kind="reconstructed"` (`advisory_only=True`).
- **Task-completion evidence & witness lineage (`evidence_kind`, `evidence_depth`, volatility & audit age)**: Tag completion writes with `evidence_kind` (`"artifact_read"` | `"external_receipt"` | `"silence_inference"`), `evidence_depth` (`"user_entry_point"` | `"api_status"` | `"never_checked"` -> `shallow_verified`), `evidence_class="ACK_ONLY"`, optional `verification_pin`, `checked_at` + `claim_volatility` (`"volatile"` | `"slowly_moving"` | `"stable"`), `last_verified_at` + `audit_max_age_seconds` / `audit_ttl_seconds` (`unaudited_stale`), and distinct `actor_lineage` / `verifier_lineage` (avoiding same-lineage `echo_verified`).
- **Simulated intent, caveat supersession & optimistic CAS**: Isolate unconfirmed plans with `commit_status="simulated"` / `"expired_intention"` (`expires_at`, `receipt_ref`) until confirmed; pair `supersession_key` + `caveat_state="failed" | "resolved"` to archive obsolete failure notes with `caveat_superseded_by`; pass `expected_version` on concurrent `upsert()` calls so stale revisions quarantine under `:version_conflict:` (`version_conflict=True`); and use `scope:*` / `axis:*` / `valid_to` tags on semantic facts (`relation:scoped_parallel`, `relation:composes`, `retirement:time_expired`/`time_warranted`/`contradiction`).
- **Scoped negatives, attention delta & cost-anchored corrections**: Attach `search_radius` to `claim_polarity="negative"` writes (`scoped_negative` vs `unscoped_negative`); set `attention_delta="state_changed" | "observed_only" | "no_effect"` to demote zero-delta heartbeat logs; and attach `is_correction=True` + `cost_anchor` on incident corrections so cost anchors survive compaction (`cost_stripped_advisory` when stripped).
- **Attempt-scoped retries (`logical_id`, `attempt_id`)**: Scope retried actions with `logical_id`, `attempt_id`, `worker_id`, and `outcome` so retries do not collapse onto a single dedup key and `CONFLICT:ATTEMPT_IDENTITY` collisions are caught during consolidation.
- **Read-time gate checks, slot provenance, precedence & correction windows**: Inspect `result.retrieval_meta["typed_constraints"]` (`mandatory` vs `advisory`, ranked by `compute_structural_precedence`), `result.retrieval_meta["slot_provenance"]` / `precedence_drift`, `result.retrieval_meta["completeness_manifest"]` (`run_id`, `probe_ts`, `scope_hash`), `result.retrieval_meta["prefix_stability"]` (when `prefix_stable=True`), and each item's `metadata.get("serve_status_marker")` / `correction_provenance` — and run `arbitrate_register_vs_summary(packet, proposed_action, resource_scope=...)` / `enforce_mandatory_constraints(..., resource_scope=...)` and `enforce_slot_provenance` (`CMLOpenAIHelper.last_slot_violations`) before executing consequential actions. Diagnostic/audit reads (`record_access=False` or `include_pending=True`) avoid self-witnessing `access_count` inflation, while `supersedes_id` corrections surface ahead of stale ancestors (`superseded_by_id`), incompatible procedural lessons file side-by-side (`:contra:` pairs), and disagreeing measurements preserve per-source figures (`synthesized_collapsed_numbers`, `per_source_measurement`).
- **Tombstone-safe exports & scoped deletion acks**: Use `cml.embedded_utils.export_memories` / `import_memories` for zero-plaintext `_record_kind="tombstone"` 2-pass non-resurrecting migrations, and inspect `deletion_ack` (`scoped_status`, `verified_stores` including `"procedural_skills"`, `propagation_counts["procedural_rules"]` demoting orphaned `ProceduralSkill`s to `origin_unverified=True` / `0.5x` weight) + `WorkingMemoryManager` eviction after `forget()`.
- **Pre-append privacy, dual-decoder quarantine & generation fences**: Run `PreAppendPrivacyGate` (`scan_sensitive_spans_linear` redacting/quarantining secrets and PII *before* durable WAL/store append) and `DualDecoderIntegrityChecker` (quarantining parse disagreements as a third state instead of silently picking one decoder); guard concurrent writes and in-flight reads against deletions/invalidations via `InvalidationFence` (including `SQLiteFactStore` / `SQLiteGraphStore` parity) and `DeleteGenerationBarrier`.
- **Omission accounting, strike-test provenance & structured `OpFailureCode` diagnostics**: Track excluded/aged-out records via `OmissionLedger`, distinguish actually *used* vs merely *read* claims and log load-bearing exclusions with `StrikeTestAuditor`, and handle SDK failures cleanly with `OpFailureCode`, `CMLError.to_diagnostic_dict()`, and `FailureCodeRollup` instead of regex-scraping error text.
- **Round-8 intent-anchor, asymmetric audit, signed compaction provenance, rollback boundaries, positive attribution & paired calibration**: Preserve `original_query_verbatim` and flag fluent question-rewriting summaries via `IntentFidelityAuditor`, audit consolidation rewrites against immutable ingestion constraints via `AsymmetricAuditBaseline`, sign/exempt compaction passes with `CompactionProvenanceLedger` (`filter_eligible_sources`, `DropTombstone`), replay `ExternalTombstoneJournal` before read opening via `DataLifecycleRollbackCoordinator`, track non-null `ATTRIBUTION_*` statuses and `StampWindowDisagreement` via `PositiveAttributionLedger`, and isolate compaction-attributable ECE drift via `PairedControlCalibrationHarness`.

## Troubleshooting

- Connection errors: verify the API is running and `CML_BASE_URL` points to it.
- Unauthorized errors: verify `CML_API_KEY` matches server `AUTH__API_KEY`.
- Admin example failures: verify `CML_ADMIN_API_KEY` is configured.
- Empty reads: write a few memories first or broaden the query.
- Embedded example failures: install `.[embedded]` and ensure the embedding backend is available.
