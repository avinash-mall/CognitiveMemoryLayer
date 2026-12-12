# Evaluation Module (`cml.eval`)

`cml.eval` packages LoCoMo/Locomo-Plus evaluation workflows into reusable Python APIs and a CLI.

## Install

```bash
pip install "cognitive-memory-layer[eval]"
```

The eval extras install `requests`, `tqdm`, `python-dotenv`, and `openai`. If you run `cml-eval` without the extras, you will see a clear message telling you which dependency is missing.

## CLI

All subcommands are available via the `cml-eval` entry point.

### `run-full` — Full pipeline (Docker + ingest + QA + judge + report)

```bash
cml-eval run-full --repo-root .
```

| Flag | Default | Description |
|------|---------|-------------|
| `--repo-root` | auto-detected | Path to the CML repository root |
| `--skip-docker` | off | Skip Docker tear-down/rebuild (API must already be running) |
| `--limit-samples N` | all | Run only the first N samples |
| `--ingestion-workers N` | 5 | Concurrent workers for Phase A ingestion |
| `--resume` | off | Resume from last failure (implies `--skip-docker`) |
| `--score-only` | off | Run only Phase C (judge) + performance table on existing predictions |

State is saved to `evaluation/outputs/locomo_plus/run_full_eval_state.json` for resume support.

### `run-locomo` — Locomo-Plus CML-backed evaluation

```bash
cml-eval run-locomo \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus
```

| Flag | Default | Description |
|------|---------|-------------|
| `--unified-file` | auto-detected | Path to `unified_input_samples_v2.json` |
| `--out-dir` | `evaluation/outputs/locomo_plus` | Output directory |
| `--cml-url` | `CML_BASE_URL` env or `http://localhost:8000` | CML server URL |
| `--cml-api-key` | `CML_API_KEY` env or `test-key` | API key for CML |
| `--max-results` | 25 | Max memory results per read query |
| `--limit-samples N` | all | Run only the first N samples |
| `--skip-ingestion` | off | Skip Phase A (assume data already ingested) |
| `--skip-consolidation` | off | Skip consolidation between Phase A and B |
| `--score-only` | off | Run only Phase C (judge) on existing predictions |
| `--judge-model` | `LLM_EVAL__MODEL` or `gpt-4o-mini` | LLM model for judge scoring |
| `--verbose` | off | Emit per-sample retrieval diagnostics |
| `--ingestion-workers N` | 10 | Concurrent workers for Phase A |

> **v3.1 Diagnostics & Consolidation:** `cml.eval` preserves 4-axis Cognitive labels (`causal`, `state`, `goal`, `value`), integrates `POST /memory/consolidate_windowed` (with a 1,800s timeout for large uncached conversations), audits `WriteGate` gold-cue outcomes (`eval_outcomes` / `eval_details`), and disables Qwen thinking tokens during `phase_c_judge` for fast local judging.
>
> **Performance tip:** Server-side rate limiting is disabled by default (`AUTH__RATE_LIMIT_REQUESTS_PER_MINUTE=0`). Keep it disabled for local eval runs, and also consider `EMBEDDING_INTERNAL__LOCAL_BATCH_SIZE=64` plus `UVICORN_WORKERS=4` for higher throughput. See [evaluation/README.md](../../../evaluation/README.md) for details.

### `validate` — Validate evaluation output artifacts

```bash
cml-eval validate --outputs-dir evaluation/outputs/locomo_plus
```

Checks predictions, judged results, and summary JSON for structural correctness, cross-file consistency (lengths, scores, question matching), and valid judge labels/scores.

### `report` — Generate performance table

```bash
cml-eval report \
  --summary evaluation/outputs/locomo_plus/locomo_plus_qa_cml_judge_summary.json \
  --method "CML+gpt-4o-mini"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--summary` | auto-detected | Path to judge summary JSON |
| `--method` | `CML` | Method name shown in the table |
| `--no-title` | off | Omit the table title/description |

Reports per-category accuracy, 4-axis Cognitive breakdown (`causal`, `state`, `goal`, `value`), `WriteGate` gold-cue audit stats, and packet-level `EvRecall@Packet` & `ConstraintSurfaced` diagnostics when present in the summary artifact.

### `compare` — Compare scores with paper baselines

```bash
cml-eval compare \
  --summary evaluation/outputs/locomo_plus/locomo_plus_qa_cml_judge_summary.json \
  --method "CML+gpt-4o-mini"
```

Prints a comparison table against the LoCoMo-Plus paper baselines (Table 1, arXiv:2602.10715) including Qwen, GPT-4o, Gemini, RAG, Mem0, SeCom, and A-Mem, including 4-axis Cognitive & `EvRecall@Packet` / `ConstraintSurfaced` diagnostics when available.

## Python API

All public functions and types are importable from `cml.eval`:

```python
from pathlib import Path
from cml.eval import (
    LocomoEvalConfig,
    FullEvalConfig,
    run_locomo_plus,
    run_full_eval,
    validate_outputs,
    generate_locomo_report,
    compare_locomo_scores,
)
```

### `run_locomo_plus(config: LocomoEvalConfig) -> list[dict]`

Run the full Locomo-Plus evaluation pipeline (ingest, QA, judge) and return prediction records.

```python
records = run_locomo_plus(
    LocomoEvalConfig(
        unified_file=Path("evaluation/locomo_plus/data/unified_input_samples_v2.json"),
        out_dir=Path("evaluation/outputs/locomo_plus"),
        cml_url="http://localhost:8000",
        cml_api_key="test-key",
        limit_samples=10,         # quick test with 10 samples
        ingestion_workers=5,
    )
)
```

### `run_full_eval(config: FullEvalConfig) -> int`

Run the full pipeline including optional Docker management, health checks, ingestion, QA, judging, validation, and report generation. Returns 0 on success, non-zero on failure.

```python
rc = run_full_eval(FullEvalConfig(repo_root=Path("."), skip_docker=True))
```

### `validate_outputs(outputs_dir: Path) -> list[str]`

Validate evaluation output artifacts. Returns a list of error strings (empty on success).

```python
errors = validate_outputs(Path("evaluation/outputs/locomo_plus"))
if errors:
    for e in errors:
        print(f"  - {e}")
```

### `generate_locomo_report(summary_path: Path, method: str, no_title: bool = False) -> str`

Generate a formatted performance table string from a judge summary file.

### `compare_locomo_scores(summary_path: Path, method: str) -> str`

Generate a comparison table against paper baselines.

## Standalone pip install notes

When installed via `pip install "cognitive-memory-layer[eval]"` outside the repository:

- **Sample loading** works anywhere — the unified JSON file loader is built into the package.
- **LLM-as-judge** (Phase C) requires the `evaluation/locomo_plus/` directory from the CML repository, as it uses prompt templates and judge logic from `task_eval/`. Point `--repo-root` to a CML checkout, or run from within the repo.
- The `validate`, `report`, and `compare` commands work fully standalone with any output JSON files.

## Subconscious Associative Recall Real-Model A/B Verification (v3.4.0)

Real-model paired A/B evaluation of Continuous Subconscious Associative Recall (`subconscious=True` vs `subconscious=False` on `generate()` / `generate_stream()` and dual forward+reverse `CrossSpaceProjector` calibration via `calibrate_intrinsic(..., calibrate_reverse_projector=True)`):

- **Multi-Hop Reasoning (`qwen4-35b-a3b`):** Lifted accuracy on 2-hop associative chains from **`40% -> 100%`** (`+60pp`) via mid-stream clause-window probing, leaky spreading-activation gating, and spontaneous `[Recalled: ...]` injection during chain-of-thought reasoning.
- **White-Box Zero-Embedder Hidden-State Projection (`Qwen/Qwen2.5-0.5B-Instruct`):** Achieved **`100%` Recall@5** at **`0.249 ms`** per-probe projection latency by mapping live decoder residual hidden states directly into memory embedding space via the calibrated reverse projector (`HiddenToEmbeddingProjector`) without calling an external embedder mid-stream.

## Embedded Deterministic Quality & Latency A/B Verification

Alongside full LoCoMo-Plus server benchmarks, the repository includes [`scripts/eval_v33_suggestions_ab.py`](../../../scripts/eval_v33_suggestions_ab.py) for offline, deterministic quality and latency A/B verification over the embedded SQLite engine (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`).

In Round-3 and Round-4 paired evaluation ([`evaluation/results/v33_round3_2026-12-10_ab_summary.json`](../../../evaluation/results/v33_round3_2026-12-10_ab_summary.json), [`evaluation/results/v33_round4_2026-12-11_ab_summary.json`](../../../evaluation/results/v33_round4_2026-12-11_ab_summary.json)), `treatment_round4` achieved **`32 / 32` (`1.0000`)** across all 7 quality tracks (Tracks 1–6 holding `1.0000 -> 1.0000` plus `+1.0000` / `+0.6667` across all 10 `track7_round4_provenance_arbitration_and_prefix` gates vs. `control_v33_r3`):

- **Tracks 1–5 (`12 / 12` at `1.0000`)**: epistemic fidelity, scoped constraints, tombstone propagation, `write_intent` dedup, RPE `anomaly_lane`, eviction receipts, and `include_pending` quarantine.
- **Track 6 Round-3 (`10 / 10` at `1.0000`)**: `audit_window_attestation_rate`, `revert_vs_resurrection_discrimination_rate`, `verification_pin_expiry_rate`, `path_enforced_constraint_gate_rate`, `silence_inference_decay_rate`, `deontic_inversion_and_hint_detection_rate`, `attempt_collision_detection_rate`, `witness_lineage_echo_discrimination_rate`, `coverage_gated_destruction_safety_rate`, and `claim_addressability_and_reconstructed_gate_rate`.
- **Track 7 Round-4 (`10 / 10` at `1.0000`)**: `simulated_intent_quarantine_rate`, `caveat_supersession_rate`, `modality_hardening_guard_rate`, `mismatch_arbitration_gate_rate`, `search_radius_preservation_rate`, `value_distinctness_preservation_rate`, `attention_budget_demotion_rate`, `cost_anchored_correction_rate`, `version_gated_write_cas_rate` (`0.3333 -> 1.0000`), and `prefix_stable_assembly_rate`.
- **Round-4 Paired Latency (`control_v33_r3 -> treatment_round4`)**: `e2e_embedded_write_ms` **`-15.7%` p50** (`2.0354ms -> 1.7150ms`, `-13.6%` mean), `e2e_embedded_read_ms` **`-1.8%` p50** (`36.6301ms -> 35.9806ms`, **`-10.7%` p99**), `constraint_extract_and_supersede_ms` **`-3.2%` p50** (`0.0683ms -> 0.0661ms`, `-5.5%` mean), `packet_builder_30_items_ms` **`-2.3%` p50** (`1.2408ms -> 1.2119ms`, `-1.9%` mean), and `reranker_50_candidates_ms` `5.8821ms -> 5.8949ms` p50 (`-2.2%` p99).

```bash
# Record metrics from the current worktree
python scripts/eval_v33_suggestions_ab.py --mode record --label treatment --output treatment.json

# Compare two recorded snapshots and emit an A/B summary report
python scripts/eval_v33_suggestions_ab.py --mode compare --control control.json --treatment treatment.json --report ab_report.md
```
