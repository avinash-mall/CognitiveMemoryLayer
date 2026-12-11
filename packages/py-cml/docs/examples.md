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

- `read(..., fast_mode=True)` runs low-latency System-1 retrieval across both server and embedded clients.
- `read(..., include_pending=True)` opts into returning quarantined `epistemic_state="pending"` (or `"unverified"` / `"quarantined"`) records; inspect `result.retrieval_meta["completeness_manifest"]` (`run_id`, `probe_ts`, `scope_hash`, `population_conserved`), `result.retrieval_meta["typed_constraints"]` (`mandatory` vs `advisory`, compatible with `enforce_mandatory_constraints(..., resource_scope=...)` and `arbitrate_register_vs_summary(...)`), `result.retrieval_meta["prefix_stability"]` (`stable_prefix_hash`, `stable_chars`, `volatile_chars` when `prefix_stable=True`), and `item.metadata["serve_status_marker"]`.
- `write(..., metadata=...)` supports `write_intent` (`"repair" | "retry" | "reverify" | "revert" | "deliberate_revert" | "restore"`), `(logical_id, attempt_id, worker_id, outcome)`, `evidence_kind`, `evidence_depth` (`"user_entry_point" | "api_status" | "never_checked"`), `evidence_class="ACK_ONLY"`, `checked_at`/`claim_volatility`, `verification_pin`, `actor_lineage`/`verifier_lineage`/`validator_runs`/`validator_disagreements`, `cited=True` + addressable `source_ref`, `commit_status` (`"simulated" | "confirmed" | "expired_intention"`), `supersession_key` + `caveat_state`, `expected_version` optimistic CAS, `claim_polarity="negative"` + `search_radius`, `attention_delta`, `is_correction` + `cost_anchor`, and `source_trust="untrusted_external"` identically across server and `EmbeddedCognitiveMemoryLayer`.
- `read(..., user_timezone="America/New_York")` and `turn(..., user_timezone="America/New_York")` are demonstrated in the session-scoped example.
- `timestamp=` on `write()`, `turn()`, and `WriteBatchTurn` plus `since=`/`until=` read filters are demonstrated in `temporal_fidelity.py`.
- Whole-Brain methods (`consolidate_windowed()`, `simulate()`, `feedback()`) work identically in server mode and `EmbeddedCognitiveMemoryLayer`.
- Admin helpers require `CML_ADMIN_API_KEY`.
