# Cognitive Memory Layer Examples

Runnable examples for CML v3.2 live in:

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
| `active_cml_multimodel.py` | Python | Multi-model ActiveCML intrinsic memory across white-box HF (`Qwen2`/`GPT-2`) and OpenAI/Anthropic/Gemini profiles |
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

## Troubleshooting

- Connection errors: verify the API is running and `CML_BASE_URL` points to it.
- Unauthorized errors: verify `CML_API_KEY` matches server `AUTH__API_KEY`.
- Admin example failures: verify `CML_ADMIN_API_KEY` is configured.
- Empty reads: write a few memories first or broaden the query.
- Embedded example failures: install `.[embedded]` and ensure the embedding backend is available.
