# Examples

Runnable scripts live in the repository [examples/](../../../examples/) and [packages/py-cml/examples/](../examples/). The runner discovers both locations automatically:

```bash
python scripts/run_examples.py --list
```

Set example env in the repo root `.env`:

- `CML_API_KEY`
- `CML_BASE_URL`
- `CML_ADMIN_API_KEY` for admin examples
- `OPENAI_API_KEY` + `OPENAI_MODEL`, or `LLM_INTERNAL__MODEL` + `LLM_INTERNAL__BASE_URL`, for OpenAI-compatible examples
- `ANTHROPIC_API_KEY` + `ANTHROPIC_MODEL` for the Anthropic example

Interactive examples support unattended runs through `CML_EXAMPLE_NON_INTERACTIVE=1` and optional scripted input via `CML_EXAMPLE_INPUTS`.

## Core SDK Examples

| File | What it demonstrates |
|------|----------------------|
| [examples/quickstart.py](../../../examples/quickstart.py) | Minimal sync write, `fast_mode=True` read, stream, and context example |
| [examples/basic_usage.py](../../../examples/basic_usage.py) | Typed writes (`MemoryType.STATE_TRANSITION`, `MemoryType.GOTCHA`), `format_invariant_constraints()`, update, stats, and forget |
| [examples/async_example.py](../../../examples/async_example.py) | `AsyncCognitiveMemoryLayer`, `write_batch` with `WriteBatchTurn`, `batch_read`, `fast_mode=True`, and SSE streaming |
| [examples/embedded_mode.py](../../../examples/embedded_mode.py) | Zero-server SQLite embedded parity (`write_batch`, `consolidate_windowed`, `simulate`, `feedback`) |
| [examples/agent_integration.py](../../../examples/agent_integration.py) | Agent loop with `read_safe()`, Whole-Brain `simulate()` / `feedback()` / `consolidate_windowed()` |
| [examples/bulk_ingestion.py](../../../examples/bulk_ingestion.py) | High-throughput `write_batch` with `WriteBatchTurn` and semaphore-limited concurrent ingestion |
| [examples/session_scope.py](../../../examples/session_scope.py) | `SessionScope` write/read/turn plus `get_session_context()` |
| [packages/py-cml/examples/temporal_fidelity.py](../examples/temporal_fidelity.py) | Historical timestamps (`write_batch` + `WriteBatchTurn`), `since`/`until` filtering, and temporal replay |

## Admin, Direct API, and UI Examples

| File | What it demonstrates |
|------|----------------------|
| [examples/admin_dashboard.py](../../../examples/admin_dashboard.py) | Read-only dashboard/admin helpers such as overview, facts, retrieval test, and jobs |
| [examples/api_direct_minimal.py](../../../examples/api_direct_minimal.py) | Minimal `httpx` usage without the SDK |
| [examples/standalone_demo.py](../../../examples/standalone_demo.py) | Broader direct HTTP walkthrough including v3.2 Whole-Brain routes |
| [examples/api_curl_examples.sh](../../../examples/api_curl_examples.sh) | Shell `curl` equivalents for core and Whole-Brain routes |
| [examples/streamlit_app.py](../../../examples/streamlit_app.py) | Streamlit UI for chat, retrieval, sessions, Whole-Brain (`simulate`/`feedback`/`consolidate_windowed`), and Admin tabs |

## LLM Integration Examples

| File | What it demonstrates |
|------|----------------------|
| [examples/chat_with_memory.py](../../../examples/chat_with_memory.py) | OpenAI chat loop backed by `memory.turn()` |
| [examples/openai_tool_calling.py](../../../examples/openai_tool_calling.py) | OpenAI function-calling with memory tools |
| [examples/anthropic_tool_calling.py](../../../examples/anthropic_tool_calling.py) | Anthropic tool-use with memory tools |
| [examples/langchain_integration.py](../../../examples/langchain_integration.py) | LangChain conversation chain backed by CML |

## Continuous Subconscious Associative Recall Examples (v3.4.0)

`generate()` and `generate_stream()` enable `subconscious=True` by default across sync, async, and embedded clients (pass `subconscious=False` to opt out):

```python
import asyncio
from cml import (
    AsyncCognitiveMemoryLayer,
    CognitiveMemoryLayer,
    EmbeddedCognitiveMemoryLayer,
    EmbeddedConfig,
)

# Sync generation (subconscious=True active by default)
with CognitiveMemoryLayer(api_key="...", base_url="http://localhost:8000") as memory:
    res = memory.generate("Which EU shard hosts billing?", target_model="qwen4-35b-a3b")
    print(res.text, res.subconscious_recalls, res.stream_interrupts)

    # Opt out when you only want pre-turn retrieval/intrinsic injection
    res_plain = memory.generate("Summarize this turn.", target_model="qwen4-35b-a3b", subconscious=False)

# Async SSE streaming + dual forward/reverse calibration + EmbeddedConfig convenience kwargs
async def main() -> None:
    async with AsyncCognitiveMemoryLayer(api_key="...", base_url="http://localhost:8000") as memory:
        cal = await memory.calibrate_intrinsic(
            "Qwen/Qwen2.5-0.5B-Instruct",
            calibrate_reverse_projector=True,
        )
        print(cal.layers_calibrated, cal.reverse_projector_calibrated)

        async for event in memory.generate_stream(
            "Plan the billing shard migration.",
            target_model="qwen4-35b-a3b",
        ):
            kind = event.get("event")
            if kind in ("thinking", "token"):
                print(event.get("text", ""), end="", flush=True)
            elif kind == "subconscious_recall":
                print(f"\n[subconscious] {event.get('formatted_cue')}")
            elif kind == "summary":
                print(f"\nDone ({event.get('stream_interrupts', 0)} interrupts)")

    cfg = EmbeddedConfig(db_path="./my_memories.db", embedding_provider="local")
    async with EmbeddedCognitiveMemoryLayer(config=cfg) as embedded:
        emb_res = await embedded.generate("What dietary rules apply?", target_model="qwen4-35b-a3b")
        print(emb_res.text, emb_res.subconscious_recalls)

asyncio.run(main())
```

## Runner Usage

```bash
python scripts/run_examples.py --list
python scripts/run_examples.py --all
python scripts/run_examples.py --example quickstart
python scripts/run_examples.py --all --include-llm
python scripts/run_examples.py --kind shell --all
python scripts/run_examples.py --kind streamlit --all
```

## Notes

- `read(..., fast_mode=True)` runs low-latency System-1 retrieval across both server and embedded clients; in `EmbeddedCognitiveMemoryLayer`, `read(..., record_access=False)` (or default `include_pending=True` audit probes) isolates self-witnessing recency/access counts, and `_resolve_supersession_window()` automatically promotes `supersedes_id` / `superseded_by_id` corrections ahead of stale ancestors.
- `read(..., include_pending=True)` opts into returning quarantined `epistemic_state="pending"` (or `"unverified"` / `"quarantined"`) records; inspect `result.retrieval_meta["completeness_manifest"]` (`run_id`, `probe_ts`, `scope_hash`, `population_conserved`), `result.retrieval_meta["typed_constraints"]` (`mandatory` vs `advisory`, ranked by `compute_structural_precedence` and compatible with `enforce_mandatory_constraints(..., resource_scope=...)` and `arbitrate_register_vs_summary(...)`), `result.retrieval_meta["slot_provenance"]` / `precedence_drift`, `result.retrieval_meta["prefix_stability"]` (`stable_prefix_hash`, `stable_chars`, `volatile_chars` when `prefix_stable=True`), and `item.metadata["serve_status_marker"]` (including `unaudited_stale` and `correction_provenance` on terminal active successors).
- `write(..., metadata=...)` supports `write_intent` (`"repair" | "retry" | "reverify" | "revert" | "deliberate_revert" | "restore"`), `(logical_id, attempt_id, worker_id, outcome)`, `evidence_kind`, `evidence_depth` (`"user_entry_point" | "api_status" | "never_checked"`), `evidence_class="ACK_ONLY"`, `checked_at`/`claim_volatility`, `last_verified_at`/`audit_max_age_seconds`/`audit_ttl_seconds`, `verification_pin`, `actor_lineage`/`verifier_lineage`/`validator_runs`/`validator_disagreements`, `cited=True` + addressable `source_ref`, `commit_status` (`"simulated" | "confirmed" | "expired_intention"`), `supersession_key` + `caveat_state`, `expected_version` optimistic CAS, `claim_polarity="negative"` + `search_radius`, `attention_delta`, `is_correction` + `cost_anchor`, and `source_trust="untrusted_external"` identically across server and `EmbeddedCognitiveMemoryLayer`.
- `cml.integrations.slot_provenance` (`enforce_slot_provenance`, `diff_slot_permissions`, `CMLOpenAIHelper.last_slot_violations`) prevents compacted summaries from occupying the authorizing user-request slot; `ProceduralMemoryEngine.upsert_skill(..., event_ref=..., origin_episode_ids=...)` files conflicting prescriptions side-by-side (`:contra:` pairs) and `ProceduralMemoryEngine.propagate_tombstones()` demotes orphaned rules (`origin_unverified=True`, `0.5x` weight discount, `OriginStatus: origin-unverified`); and `cml.embedded_utils` (`export_memories` / `export_memories_async` and `import_memories` / `import_memories_async`) emits portable zero-plaintext `_record_kind="tombstone"` records and runs a 2-pass non-resurrecting import; `MemoryOrchestrator.forget()` evicts forgotten records from `WorkingMemoryManager` (`evict_records()`) and emits scoped `"deletion_ack"` summaries (`propagation_counts["procedural_rules"]`, `"procedural_skills"` in `verified_stores`).
- `read(..., user_timezone="America/New_York")` and `turn(..., user_timezone="America/New_York")` are demonstrated in the session-scoped example.
- `timestamp=` on `write()`, `turn()`, and `WriteBatchTurn` plus `since=`/`until=` read filters are demonstrated in `temporal_fidelity.py`.
- Whole-Brain methods (`consolidate_windowed()`, `simulate()`, `feedback()`) and subconscious generation (`generate()`, `generate_stream()`, `calibrate_intrinsic()`) work identically in server mode and `EmbeddedCognitiveMemoryLayer` (with `EmbeddedConfig(db_path=..., embedding_provider=...)`).
- **Structured Error Diagnostics (`cml.failure_codes`) & `SQLiteFactStore` Fence Parity:** Catch `CMLError` and inspect `e.failure_code` (`OpFailureCode`), `e.failure_cluster`, `e.is_retryable`, `e.retry_advisory`, or `e.to_diagnostic_dict()`, and aggregate repeated failures across diagnostic crons with `FailureCodeRollup` (`classify_failure_code`). In embedded mode, `SQLiteFactStore` and `SQLiteGraphStore` accept `invalidation_fence` (`InvalidationFence`) to enforce `write_generation` / `plan_generation` (or `write_gen:`/`plan_gen:` tags) at the commit sink and advance invalidation generations on `invalidate_fact()`.
- **`ModelSwapContinuityBenchmark` & `PairedControlCalibrationHarness` (`cml.eval`):** Benchmark mid-task checkpoint swap continuity (`Model A` -> `Model B` over a shared `SharedMemorySubstrate`), measuring `constraint_adherence_survival`, `retrieval_interpretation_drift`, and `continuity_score`, and run identical-seed paired A/B calibration (`PairedControlCalibrationHarness.run_paired()` / `gate_mitigation()`, `compute_ece()`, `compute_mean_brier()`) across all `137` graduated CML `v3.4` capabilities (`58 / 58` across `Tracks 1–12`).
- Admin helpers (including the 17 dashboard/workbench methods such as `explain_retrieval()`, `simulate_write()`, `preview_forgetting()`, `dashboard_memory_lineage()`, `dashboard_quality_overview()`, `dashboard_ops_metrics()`) require `CML_ADMIN_API_KEY`.
