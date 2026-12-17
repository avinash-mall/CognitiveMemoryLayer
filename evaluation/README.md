# Evaluation with CML

This directory organizes multi-benchmark evaluations for **Cognitive Memory Layer (CML)** across two complementary long-horizon agent memory benchmarks:

1. **[LoCoMo-Plus](https://github.com/xjtuleeyf/Locomo-Plus) (`2,387` samples — Conversational Factual & Implicit Cognitive Memory):**
   - **Latest `CML v3.4` / `v3.4.1` ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` + OpenRouter `deepseek/deepseek-v4-pro-0813` Judge, `0` errors):** **66.15%** (`v3.4`) / **65.73%** (`v3.4.1`) Overall (**69.28%** / **68.98%** Factual, **50.62%** / **49.63%** Cognitive across `401` items; `v3.4.1` lifts **`common-sense` `44.27% -> 48.96%` [`+4.69pp`]**, **`adversarial` `89.01% -> 89.91%` [`+0.90pp`]**, and **Cognitive `value` `52.00% -> 58.00%` [`+6.00pp`]**, with `98.50–98.75%` constraint surface rate and `0` gold WriteGate skips).
   - **Historical `CML v3.1` / `v3.2` highlights:** `v3.2` Whole-Brain (`qwen4-35b-a3b`, `\$0.00`) reached **72.16%** Overall (**75.60%** Factual / **55.11%** Cognitive); `v3.1` Table 1 (`gpt-4o` + `gemini-2.5-flash`) reached **66.65%** Overall (**69.99%** Factual / **50.12%** Cognitive); `v3.1` Local (`qwen3.8-27b`) reached **71.01%** Overall (**91.93%** Adversarial / **59.10%** Cognitive).
   - Unifies the five LoCoMo factual categories (`single-hop`, `multi-hop`, `temporal`, `common-sense`, `adversarial`) with a sixth **Cognitive** cue–trigger category:
     - **`single-hop` (841):** Direct recall of a single fact, event, or `[Shared photo: ...]` detail (**72.06%** `v3.4` / **70.81%** `v3.4.1` ActiveCML / **79.43%** `v3.2` / **71.70%** `gpt-4o`).
     - **`multi-hop` (282):** Synthesizing scattered clues or multi-session lists/counts (**44.86%** `v3.4` / **43.62%** `v3.4.1` [`37.82%` EvRecall] / **55.32%** `v3.2` / **47.87%** `gpt-4o`).
     - **`temporal` (321):** Resolving relative dates (`"yesterday"`, `"last week"`), ordering, and durations (**63.55%** `v3.4` / **63.40%** `v3.4.1` / **68.54%** `v3.2` / **60.59%** `gpt-4o`).
     - **`common-sense` (96):** Combining stored persona values, goals, and habits with world knowledge (**48.96%** `v3.4.1` [`+4.69pp`] / **44.27%** `v3.4` / **52.60%** `v3.2` / **50.52%** `gpt-4o`).
     - **`adversarial` (446):** Rejecting false presuppositions and speaker-swap traps (**89.91%** `v3.4.1` / **89.01%** `v3.4` / **91.93%** `v3.1` / **91.70%** `gpt-4o`).
     - **`Cognitive` / LoCoMo-Plus (401):** Implicit cue–trigger memory awareness across zero lexical overlap (**50.62%** `v3.4` / **49.63%** `v3.4.1` [`58.00%` `value`] under `deepseek-v4-pro-0813` / **59.10%** `v3.1` local / **50.12%** `gpt-4o`).
     - **`Gap` (`LoCoMo Avg − Cognitive`):** Drop-off from factual to cognitive recall (**18.66** `v3.4` / **19.35** `v3.4.1` weighted [`12.13` / `13.71` macro]; **19.87** `v3.1` `gpt-4o`; lower is better).
2. **[LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2) (`451` questions — Multimodal Web & Enterprise Agent Experience Memory):**
   - **Latest `CML v3.4` / `v3.4.1` ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b`, `0` errors):**
     - **`CML v3.4.1` Calibrated ActiveCML (`2026-12-16`, `finalize_inserts` + U-curve `Recall-to-Reject` + calibrated `logit_bias`):** **`57.40` LAFS** (`+1.64` gain over reference, **`13.02s` mean latency** [`-62.9%` vs `35.10s`]), **64.84%** Abstention (**`71.88%` `procedure-abs` [`+15.63pp`]**, `61.82%` `static-abs`), **68.87%** Workflow pillar (`+2.83pp`), **67.26%** Web non-abstention (**60.09%** full-set `271.0/451` across both `$0.00` local `qwen4-35b-a3b` and cloud `deepseek/deepseek-v4-pro-0813` judges).
     - **`CML v3.4` ActiveCML (`2026-12-15`):** **62.53%** cloud-judged (`282.0/451`, `56.60` LAFS [`+0.84`], `62.99%` Dynamic, `66.04%` Workflow) and **62.75%** 100%-local (`283.0/451`, `56.65` LAFS [`+0.88`], `60.32%` Static, `68.97%` Gotchas [`86.67%` Web], `\$0.00` API cost).
   - Evaluates whether a memory system turns long histories of multimodal GUI/web-agent trajectories (`100`–`500` trajectories per haystack across `web` and `enterprise` ServiceNow/WorkArena domains) into actionable colleague-level experience across **5 abilities**:
     - **`procedure` (`74`):** Recurring UI workflows and multi-step execution sequences (**70.27%** `v3.4` ActiveCML [`85.71%` Web] / **78.38%** `v3.2` / **77.03%** `qwen3.8-27b`).
     - **`static` (`134`):** Persistent UI landmarks, layouts, module affordances, and configuration facts (**59.70%** non-abs / **60.32%** pillar `v3.4` ActiveCML; **52.99%** `v3.0`).
     - **`gotchas` (`29`):** Environment-specific pitfalls, broken affordances, and recurring failure modes (**68.97%** local / **65.52%** `deepseek-v4-pro` `v3.4` ActiveCML; **86.67%** Web).
     - **`dynamic` (`86`):** Tracking how state and agent actions mutate records over time (**62.99%** pillar / **59.30%** non-abs `v3.4` ActiveCML; **65.71%** Enterprise non-abs).
     - **`*-abs` Premise Awareness (`128`):** Detecting false premises (`static-abs`, `dynamic-abs`, `procedure-abs`) in customized deployments (**62.50%** `v3.4` ActiveCML [`70.73%` `dynamic-abs`] / **64.84%** `v3.2`).
   - **Official paper models** (`Qwen/Qwen3.5-9B` reader/controller + `openai/gpt-5.2` `medium` judge + CML `LLM_INTERNAL`): **44.57%** full-set, **54.80%** non-abstention, **50.00%** Web full-set, **57.46%** static non-abs (`60.00%` Web), **51.89%** workflow pillar, **34.48%** gotchas (\$6.91 total cost).
   - **Local `qwen3.8-27b` reader + official `openai/gpt-5.2` judge:** **46.56%** full-set, **55.73%** non-abstention, **61.32%** workflow pillar (`90.48%` Web non-abs), **37.93%** gotchas (\$0.43 judge cost).

See [EVALUATION_REPORT.md](EVALUATION_REPORT.md) for the complete head-to-head breakdown across both benchmarks.

## Organized Directory Layout

| Path | Description |
|------|-------------|
| `locomo_plus/` | LoCoMo-Plus data pipeline (`locomo10.json`, `locomo_plus.json`, `unified_input_samples_v2.json`), `task_eval`, and baseline scripts. See [locomo_plus/README.md](locomo_plus/README.md). |
| `longmemeval_v2/` | Official LongMemEval-V2 harness, dataset preparation/validation (`data/`), leaderboard LAFS tools (`leaderboard/`), and native CML backend (`memory_modules/cml_memory.py`). See [longmemeval_v2/README.md](longmemeval_v2/README.md). |
| `cml-eval` CLI (`packages/py-cml/src/cml/eval/`) | Canonical CML-backed LoCoMo-Plus CLI (`run-full`, `run-locomo`, `validate`, `report`, `compare`). Install via `pip install -e ".[eval]"`. |
| `scripts/run_locomo_openrouter_batch.py` | End-to-end LoCoMo-Plus driver supporting OpenRouter sync/batch or local OpenAI-compatible servers with checkpointing and cost tracking. |
| `scripts/run_longmemeval_v2_local.py` | End-to-end LongMemEval-V2 driver for local LLM/VLM servers (`--preingest-only`, `--consolidate-windowed`, `--evaluator-model`/`--evaluator-base-url` for cloud judges, `--resume`, `--skip-existing`, domain metric merging, and LAFS calculation). |
| `scripts/serve_qwen35_9b.sh` | Serves the official LongMemEval-V2 reader/controller `Qwen/Qwen3.5-9B` (`Q8_0` + GPU `mmproj-F16`) via `llama-server` on port `8023`. |
| `../scripts/verify_active_cml_steering.py` | Causal `<think>` 3-arm counterfactual + sham control (`qwen4-35b-a3b`) and white-box HF 24-layer L2/alignment + logit-lens diagnostic CLI (`memory.verify_steering`). |
| `results/active_cml/` | Committed ActiveCML & Subconscious `<think>` Steering A/B JSON artifacts (`v34_subconscious_qwen4_steering_2026-12-12_ab.json`). |
| `results/locomo_plus/` | Committed LoCoMo-Plus summary JSON artifacts. |
| `results/longmemeval_v2/` | Committed LongMemEval-V2 summary & LAFS JSON artifacts. |
| `outputs/locomo_plus/` | Runtime LoCoMo-Plus predictions, judged records, checkpoints, and `run_full_eval_state.json` (git-ignored). |
| `outputs/longmemeval_v2/` | Runtime LongMemEval-V2 per-domain outputs (`per_question.jsonl`, `reader_outputs.jsonl`, `aggregated_metrics.json`, combined metrics; git-ignored). |

---

<details open>
<summary><strong>Benchmark 1: LongMemEval-V2 (451 Questions &mdash; Multimodal Web &amp; Enterprise Agent Memory)</strong></summary>

### 1. Download & Validate Dataset (`xiaowu0162/longmemeval-v2`)

```bash
cd evaluation/longmemeval_v2
python data/download_data.py --data-root data/longmemeval-v2
python data/prepare_data.py --data-root data/longmemeval-v2 --mode symlink
python data/validate_data.py --data-root data/longmemeval-v2 --tier small
python data/validate_data.py --data-root data/longmemeval-v2 --tier medium
cd ../..
```

### 2. Two-Phase Local Single-GPU Execution (16 GB VRAM Optimal Split)

When running a 27B multimodal reader/judge locally (e.g., `qwen3.8-27b` with DFlash 2 speculative decoding on a 16 GB GPU), separate GPU bulk embedding ingestion from GPU reader inference so neither contends for VRAM:

```bash
# Phase A: Pre-ingest full-page sliding-window AXTree chunks + workflow/gotcha playbooks on GPU
# (Run while local LLM server is stopped so CML's nomic-embed-text-v2-moe uses CUDA at ~50+ chunks/s)
python evaluation/scripts/run_longmemeval_v2_local.py \
  --tier small \
  --cml-url http://127.0.0.1:8000 \
  --preingest-only

# Phase B: Start CML in zero-VRAM hybrid retrieval mode (CPU query embed + Postgres pgvector/BM25 + PPR)
# alongside the exclusive-GPU local Qwen3.8-27B server (port 8023), then run all 451 questions:
python evaluation/scripts/run_longmemeval_v2_local.py \
  --tier small \
  --methods cml \
  --local-base-url http://127.0.0.1:8023/v1 \
  --local-model qwen3.8-27b \
  --cml-url http://127.0.0.1:8000 \
  --memory-context-max-tokens 16500 \
  --prompt-build-max-workers 1 \
  --reader-max-concurrent-requests 2 \
  --skip-existing \
  --resume
```

### 3. Official Paper Models (`Qwen/Qwen3.5-9B` + `openai/gpt-5.2` Judge)

To match the reader, controller, and judge used by the paper baselines and leaderboard entries, serve `Qwen/Qwen3.5-9B` locally (`unsloth/Qwen3.5-9B-GGUF` `Q8_0` + GPU `mmproj-F16`, ~10.7 GB VRAM, co-located with CML's CUDA embedder + Cross-Encoder) and score LLM-judged items with `openai/gpt-5.2` (`medium` reasoning) via OpenRouter:

```bash
bash evaluation/scripts/serve_qwen35_9b.sh &          # llama-server on :8023
export EVALUATOR_API_KEY=...                           # OpenRouter key
python evaluation/scripts/run_longmemeval_v2_local.py --tier small --preingest-only --consolidate-windowed
python evaluation/scripts/run_longmemeval_v2_local.py \
  --tier small \
  --methods cml \
  --local-base-url http://127.0.0.1:8023/v1 \
  --local-model Qwen/Qwen3.5-9B \
  --evaluator-model openai/gpt-5.2 \
  --evaluator-base-url https://openrouter.ai/api/v1 \
  --evaluator-api-key-env EVALUATOR_API_KEY \
  --cml-url http://127.0.0.1:8000 \
  --memory-context-max-tokens 16500 \
  --skip-existing \
  --resume
```

`--consolidate-windowed` runs CML `LLM_INTERNAL` Windowed Micro-Sleep Consolidation per trajectory (`POST /api/v1/memory/consolidate_windowed`), producing trajectory-scoped Proustian cue pointers and chapter gists.

You can also invoke the shell wrapper directly inside `evaluation/longmemeval_v2/`:

```bash
cd evaluation/longmemeval_v2
DATA_ROOT="$PWD/data/longmemeval-v2" \
OUTPUT_ROOT="../outputs/longmemeval_v2" \
TIER=small \
METHOD=cml \
READER_BASE_URL=http://127.0.0.1:8023/v1 \
READER_MODEL=qwen3.8-27b \
EVALUATOR_BASE_URL=http://127.0.0.1:8023/v1 \
EVALUATOR_MODEL=qwen3.8-27b \
bash evaluation/scripts/run_cml.sh --resume
```

- **`cml` (`evaluation/memory_configs/cml.json`):** Full hybrid retrieval (`pgvector` + `tsvector` BM25 + Hypergraph PPR) with multimodal `question_image` landmark extraction, `qwen3.8-27b` UI-surface/workflow query decomposition, lossless `StaticText`-echo AXTree deduplication, and explicit `FAILURE`-outcome gotcha callouts.
- **`cml_fast` (`evaluation/memory_configs/cml_fast.json`):** Low-latency operating point (`enable_query_expansion=false`, `<3s` query latency) for multi-point Pareto LAFS curves (`--methods cml cml_fast`).
- **Query Privacy:** Verified by `(cd evaluation/longmemeval_v2 && python -m unittest discover -s tests -v)` (`19/19` unit tests passing, including query-privacy isolation, offline haystack `finalize_inserts`, bounded `<synaptic_memory_kv_prefix>`, U-curve truncation-safe `Recall-to-Reject`, and ActiveCML `logit_bias` forwarding).

### 4. ActiveCML (`v3.4` `--intrinsic-mode full`) with Local `qwen4-35b-a3b` + OpenRouter `deepseek/deepseek-v4-pro-0813` Judge

Pass `--intrinsic-mode full` to forward both `<synaptic_memory_kv_prefix>` (`activation` / `synaptic_kv`) and model-aligned `logit_bias` into the LongMemEval-V2 reader (`run_longmemeval_v2_local.py` automatically sets `CML_INTRINSIC_MODE=full` and `CML_INTRINSIC_TARGET_MODEL=<local-model>`):

```bash
export EVALUATOR_API_KEY=...  # OpenRouter key for deepseek/deepseek-v4-pro-0813
python evaluation/scripts/run_longmemeval_v2_local.py \
  --tier small \
  --methods cml \
  --local-base-url http://127.0.0.1:8023/v1 \
  --local-model qwen4-35b-a3b \
  --intrinsic-mode full \
  --evaluator-model deepseek/deepseek-v4-pro-0813 \
  --evaluator-base-url https://openrouter.ai/api/v1 \
  --evaluator-api-key-env EVALUATOR_API_KEY \
  --cml-url http://127.0.0.1:8000 \
  --memory-context-max-tokens 24576 \
  --reader-max-concurrent-requests 2 \
  --skip-existing \
  --resume
```

*(Omit `--evaluator-base-url` / `--evaluator-model` or point them to `http://127.0.0.1:8023/v1` + `qwen4-35b-a3b` for the 100%-local `\$0.00` run.)*

</details>

<details open>
<summary><strong>Benchmark 2: LoCoMo-Plus (2,387 Samples &mdash; Conversational Factual &amp; Implicit Cognitive Memory)</strong></summary>

### Prerequisites

1. **CML API** running (e.g. via Docker; see main project README).
2. **Embedding** (for CML): project root `.env` — `EMBEDDING_INTERNAL__MODEL`, `EMBEDDING_INTERNAL__DIMENSIONS`.
3. **QA model**: Phase B uses the **LLM** from project root `.env` (`LLM_EVAL__PROVIDER`, `LLM_EVAL__MODEL`, `LLM_EVAL__BASE_URL`, `LLM_EVAL__API_KEY`).
4. **Python deps**: `requests`, `tqdm`, `openai`; for LLM-as-judge: set `OPENAI_API_KEY`, or provide an OpenAI-compatible endpoint via `OPENAI_BASE_URL` / `LLM_EVAL__BASE_URL`.

### Performance tuning for bulk eval

Rate limiting is disabled by default (`AUTH__RATE_LIMIT_REQUESTS_PER_MINUTE=0`), but the default server worker count and embedding batch size are conservative for bulk evaluation. For runs with many `--ingestion-workers`, add to `.env`:

```bash
AUTH__RATE_LIMIT_REQUESTS_PER_MINUTE=0
EMBEDDING_INTERNAL__LOCAL_BATCH_SIZE=64
UVICORN_WORKERS=4
```

When running outside Docker:

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --workers 4
```

### Run full LoCoMo-Plus evaluation (`cml-eval`)

Install evaluation extras (`pip install -e ".[eval]"`) and run from the **project root**:

```bash
cml-eval run-full --repo-root .
```

This runs: (1) Docker down -v, (2) Docker up (postgres, neo4j, redis, api), (3) API health wait, (4) `run-locomo` (ingest, consolidation + reconsolidation, QA, judge), (5) performance table. If validation fails, state is saved to `evaluation/outputs/locomo_plus/run_full_eval_state.json` for `--resume`.

### Run LoCoMo-Plus manually

```bash
cml-eval run-locomo \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus
```

### Generate report & comparison tables

```bash
cml-eval report --summary evaluation/results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json --method "CML v3.1 (GPT-4o)"
cml-eval compare --summary evaluation/results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json --method "CML v3.1 (GPT-4o)"
```

### Run ActiveCML (`v3.4` `--intrinsic-mode full`) with Local `qwen4-35b-a3b` + OpenRouter `deepseek/deepseek-v4-pro-0813` Judge

Run Phase B QA locally with `--intrinsic-mode full` (`target_model=qwen4-35b-a3b`) and then judge the saved predictions via OpenRouter `deepseek/deepseek-v4-pro-0813`:

```bash
# Phase B: Local ActiveCML QA (writes evaluation/outputs/locomo_plus/.../predictions.json)
python evaluation/scripts/run_locomo_openrouter_batch.py \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus/cml_v3_4_active_qwen4_35b_a3b_full_2387 \
  --cml-url http://127.0.0.1:8000 \
  --base-url http://127.0.0.1:8023/v1 \
  --model qwen4-35b-a3b \
  --intrinsic-mode full \
  --sync-workers 4

# Phase C: Cloud Judge on saved predictions (resumes from predictions.json)
export OPENROUTER_API_KEY=...
python evaluation/scripts/run_locomo_openrouter_batch.py \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus/cml_v3_4_active_qwen4_35b_a3b_full_2387 \
  --cml-url http://127.0.0.1:8000 \
  --skip-ingestion \
  --base-url https://openrouter.ai/api/v1 \
  --model qwen4-35b-a3b \
  --judge-model deepseek/deepseek-v4-pro-0813 \
  --sync-workers 10 \
  --judge-max-tokens 384
```

### Run Official Table 1 Cloud Benchmark via OpenRouter (`gpt-4o` + `gemini-2.5-flash`)

```bash
python evaluation/scripts/run_locomo_openrouter_batch.py \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus/cml_v3_gpt4o_gemini25flash_full_2387 \
  --cml-url http://localhost:8000 \
  --skip-ingestion \
  --base-url https://openrouter.ai/api/v1 \
  --model openai/gpt-4o \
  --judge-model google/gemini-2.5-flash \
  --sync-workers 10 \
  --qa-max-tokens 200 \
  --judge-max-tokens 160
```

### Build unified input (optional)

```bash
cd evaluation/locomo_plus/data && python unified_input.py
```

### Run without CML (OpenAI-style API)

```bash
export PYTHONPATH=evaluation/locomo_plus
python evaluation/locomo_plus/scripts/run_evaluate.py --backend call_llm --model gpt-4o-mini
python evaluation/locomo_plus/scripts/run_judge.py --model gpt-4o-mini
```

Outputs are written to `evaluation/outputs/locomo_plus/locomo_plus_predictions.json` and `evaluation/outputs/locomo_plus/locomo_plus_judged.json`.

</details>

---

## Committed Summary Artifacts

- **LongMemEval-V2 (`451` questions, `small` tier):**
  - `CML v3.4.1` Calibrated ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` OpenRouter judge, `60.09%` full / **`57.40` LAFS @ `13.02s`** / `64.84%` Abstention / `71.88%` `procedure-abs`): [`results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_dsv4pro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_dsv4pro_summary.json)
  - `CML v3.4.1` Calibrated ActiveCML 100%-local (`--intrinsic-mode full`, `qwen4-35b-a3b` reader + judge, `60.09%` full / **`57.40` LAFS @ `13.02s`** / `67.26%` Web non-abs, `\$0.00`): [`results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_summary.json)
  - `CML v3.4` ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` OpenRouter judge, `62.53%` full / `56.60` LAFS): [`results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json)
  - `CML v3.4` ActiveCML 100%-local (`--intrinsic-mode full`, `qwen4-35b-a3b` reader + judge, `62.75%` full / `56.65` LAFS, `\$0.00`): [`results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json)
  - `CML v3.2` Neuro-Faithful 100%-local (`qwen4-35b-a3b`, `61.86%` full / `58.26` LAFS @ `12.10s`, `\$0.00`): [`results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json)
  - Official paper models (`Qwen/Qwen3.5-9B` + `openai/gpt-5.2` judge + CML `LLM_INTERNAL`, \$6.91): [`results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json)
  - Local `qwen3.8-27b` reader + official `openai/gpt-5.2` judge (\$0.43): [`results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json)
  - 100% local `qwen3.8-27b` reader + judge (\$0.00): [`results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json)
- **LoCoMo-Plus (`2,387` samples):**
  - `CML v3.4.1` Calibrated ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` OpenRouter judge, `65.73%` overall / `48.96%` `common-sense` / `89.91%` `adversarial` / `58.00%` Cognitive `value`): [`results/locomo_plus/locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json)
  - `CML v3.4` ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` OpenRouter judge, `66.15%` overall / `50.62%` Cognitive): [`results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json)
  - `CML v3.2` Whole-Brain 100%-local (`qwen4-35b-a3b`, `72.16%` overall / `55.11%` Cognitive, `\$0.00`): [`results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json)
  - Official Table 1 protocol (`openai/gpt-4o` QA + `google/gemini-2.5-flash` Judge): [`results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json)
  - 100%-local zero-API-cost run (`qwen3.8-27b` QA + Judge): [`results/locomo_plus/locomo_plus_2026-11-25_cml_v3_qwen38_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-11-25_cml_v3_qwen38_full_2387_summary.json)
  - Prior \$0-local-store baseline (`FEATURES__USE_LLM_ENABLED=false` at read time + `gpt-4o` QA): [`results/locomo_plus/locomo_plus_2026-11-26_cml_v3_gpt4o_gemini25flash_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-11-26_cml_v3_gpt4o_gemini25flash_full_2387_summary.json)
- **Continuous Subconscious Associative Recall Real-Model A/B (`v3.4.0`, `2026-12-12`):**
  - **Suite 1 (`qwen4-35b-a3b` + `nomic-ai/nomic-embed-text-v2-moe`, `max_results=2`):** **`2/5` (`40%`) -> `5/5` (`100%`)** across all four 2-hop chains (`Project Helios -> Vault-9 -> YubiHSM2 / No S3` in `12.2 s` vs `41.7 s` `3.4x` faster; `Kyoto Lead -> Dr. Kenji Sato -> Sesame/Shellfish Anaphylaxis`; `Checkout Worker -> Envoy-Edge-North -> 25s HTTP/2 idle_timeout`; `Billing-Ledger SDK -> Sentinel-Auth-v3 -> mTLS + X-Sentinel-HMAC-SHA512`), `0.33–1.16 ms` boundary probe latency, `0` false codegen interruptions, `100%` cooldown & lateral inhibition compliance, `0` `[Recalled: ...]` leaks.
  - **Suite 2 (White-Box `Qwen/Qwen2.5-0.5B-Instruct` CPU, `37` memories):** Dual calibration in **`9.6 s`** (`14.2x` speedup), zero-embedder `HiddenToEmbeddingProjector` **`Recall@5 = 1.00` (`100%`)** at **`0.249 ms`/projection** (`0.711 ms` 4-pathway `probe_sync`), and both `explicit_cue` `DynamicCache` prefill & `latent_steering` hot-swaps outperforming static `generate_hf`.
- **Cognitive Fidelity, Quarantine, Provenance & Attestation A/B (`scripts/eval_v33_suggestions_ab.py`, `v3.3.0`–`v3.4.0`):**
  - Tracks 1–5 (`v3.2` vs `v3.3`, `12/12` quality metrics at `1.0000`): [`results/v33_cognitive_fidelity_2026-12-09_ab_summary.json`](results/v33_cognitive_fidelity_2026-12-09_ab_summary.json)
  - Round-3 Tracks 1–6 (`v3.3.0` vs `Round-3` [`v3.4.0`], `22/22` quality metrics at `1.0000`, `-6.7%` to `-52.6%` p50 latency across 5 hot-path tracks): [`results/v33_round3_2026-12-10_ab_summary.json`](results/v33_round3_2026-12-10_ab_summary.json)
  - Round-4 Tracks 1–7 (`control_v33_r3` vs `treatment_round4` [`v3.4.0`], `32/32` quality metrics at `1.0000`, `-15.7%` p50 embedded write / `-1.8%` p50 embedded read / `-3.2%` constraint supersession / `-2.3%` packet builder): [`results/v33_round4_2026-12-11_ab_summary.json`](results/v33_round4_2026-12-11_ab_summary.json)
  - Round-5 Tracks 1–8 (`control_round5_paired` vs `treatment_round5_paired`, **`38/38` quality metrics at `1.0000`** across `57` graduated OpenClaw suggestions, zero latency regression across all 5 hot-path tracks): [`results/v33_round5_2026-12-12_ab_summary.json`](results/v33_round5_2026-12-12_ab_summary.json)
  - Round-6 Tracks 1–9 (`control_round6_paired` vs `treatment_round6_paired`, **`44/44` quality metrics at `1.0000`** across `63` graduated OpenClaw suggestions, `-2.7%` reranker / `-5.4%` packet-builder / `-4.7%` constraint / `-5.3%` embedded write `p50` latency): [`results/v33_round6_2026-12-13_ab_summary.json`](results/v33_round6_2026-12-13_ab_summary.json)
  - Round-7 Tracks 1–10 (`control_round7_paired` vs `treatment_round7_paired`, **`46/46` quality metrics at `1.0000`** across `65` graduated OpenClaw suggestions, `-1.5%` reranker / `-0.3%` embedded write / `-9.5%` embedded read `p50` latency): [`results/v33_round7_2026-12-13_ab_summary.json`](results/v33_round7_2026-12-13_ab_summary.json)
  - `v3.4+` Frontier Waves 1–6 (`control_v34_paired` at `93610d4` vs `treatment_v34_paired` at `526b498`, **`52/52` quality metrics at `1.0000`** across `131` total graduated OpenClaw proposals [`65` Rounds 1–7 + `66` Frontier Waves 1–6], `-15.8%` embedded write / `-8.2%` embedded read `p50` latency, `-53.5%` embedded read `p99`): [`results/v34_frontiers_2026-12-14_ab_summary.json`](results/v34_frontiers_2026-12-14_ab_summary.json)
  - `v3.4` Round-8 Safeguards (`control_v34_head` at `090bf18` vs `treatment_v34_round8`, **`58/58` quality metrics at `1.0000`** across `137` total graduated OpenClaw proposals [`65` Rounds 1–7 + `66` Frontier Waves 1–6 + `6` Round 8], zero hot-path latency regression: `-0.7%` packet builder / `-1.9%` embedded write / `-0.5%` constraint `p50`): [`results/v34_round8_2026-12-15_ab_summary.json`](results/v34_round8_2026-12-15_ab_summary.json)

---

## References

- **LongMemEval-V2 paper:** [arXiv:2605.12493](https://arxiv.org/pdf/2605.12493.pdf) — *LongMemEval-V2: Evaluating Long-Term Agent Memory Toward Experienced Colleagues* (Wu et al., 2026)
- **LongMemEval-V2 repo & dataset:** [github.com/xiaowu0162/LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2) • [huggingface.co/datasets/xiaowu0162/longmemeval-v2](https://huggingface.co/datasets/xiaowu0162/longmemeval-v2)
- **Locomo-Plus paper:** [arXiv:2602.10715](https://arxiv.org/abs/2602.10715)
- **Locomo-Plus repo:** [github.com/xjtuleeyf/Locomo-Plus](https://github.com/xjtuleeyf/Locomo-Plus)
- **LoCoMo paper / repo:** [snap-research.github.io/locomo](https://snap-research.github.io/locomo/) • [github.com/snap-research/locomo](https://github.com/snap-research/locomo)
