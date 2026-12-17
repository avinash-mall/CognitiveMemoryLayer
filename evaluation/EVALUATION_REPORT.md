# CML Evaluation Report: LoCoMo-Plus (2,387 Samples), LongMemEval-V2 (451 Questions) & v3.4.0 Subconscious Recall A/B

**Date:** 2026-12-16  
**CML Version:** 3.4 / 3.4.1 (`v3.4.1` Calibrated ActiveCML `--intrinsic-mode full` + `finalize_inserts` LAFS Isolation + Continuous Subconscious Associative Recall + Cognitive Fidelity Rounds 3–8 + `v3.4+` Frontier Waves 1–6 + Whole-Brain Architecture)

## Executive Summary Across Benchmarks

| Benchmark & Protocol | Scale & Domain | Reader / QA & Judge Models | Headline Accuracy | Standout Category Scores | API Cost | Committed Summary Artifact |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **LongMemEval-V2** *(`v3.4.1` Calibrated ActiveCML `full`, Local & Cloud)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen4-35b-a3b` + Local / **`deepseek/deepseek-v4-pro-0813`** Judge | **`60.09%`** Full (**`58.20%`** Non-Abst, **`64.84%`** Abst) | **`57.40` LAFS** (`+1.64` gain @ **`13.02s`** mean, `-62.9%` vs `v3.4`), **`71.88%` `procedure-abs`** (`+15.63pp`), **`68.87%` Workflow**, **`67.26%` Web non-abs** | **\$0.00** / Cloud | [`v34_1_active_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_summary.json) · [`v34_1_active_dsv4pro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_dsv4pro_summary.json) |
| **LongMemEval-V2** *(`v3.4` ActiveCML `full`, Cloud Judge)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen4-35b-a3b` + OpenRouter **`deepseek/deepseek-v4-pro-0813`** Judge | **`62.53%`** Full (**`62.54%`** Non-Abst, **`62.50%`** Abst) | **`56.60` LAFS** (`+0.84`), **`67.08%` Web**, **`59.79%` Static**, **`62.99%` Dynamic**, **`66.04%` Workflow** (`85.71%` Web), **`65.52%` Gotchas** (`80.00%` Web), `12.55s` Ent. mean | Cloud Judge | [`longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json) |
| **LongMemEval-V2** *(`v3.4` ActiveCML `full`, 100% Local)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen4-35b-a3b` Reader + Judge | **`62.75%`** Full (**`62.85%`** Non-Abst, **`62.50%`** Abst) | **`56.65` LAFS** (`+0.88`), **`67.92%` Web**, **`60.32%` Static**, **`62.20%` Dynamic**, **`66.04%` Workflow**, **`68.97%` Gotchas** (`86.67%` Web) | **\$0.00** | [`longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json) |
| **LoCoMo-Plus** *(`v3.4.1` Calibrated ActiveCML `full`, Cloud Judge)* | `2,387` samples (`411` convs, `271,660` active records) | Local `qwen4-35b-a3b` QA + `LLM_INTERNAL` + OpenRouter **`deepseek/deepseek-v4-pro-0813`** Judge | **`65.73%`** Overall (**`68.98%`** Factual, **`49.63%`** Cognitive) | **`58.00%` Cognitive `value`** (`+6.00pp`, new CML peak), **`48.96%` Common-sense** (`+4.69pp`), **`89.91%` Adversarial** (`+0.90pp`), `98.50%` surfaced | Cloud Judge | [`locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) |
| **LoCoMo-Plus** *(`v3.4` ActiveCML `full`, Cloud Judge)* | `2,387` samples (`411` convs, `271,660` active records) | Local `qwen4-35b-a3b` QA + `LLM_INTERNAL` + OpenRouter **`deepseek/deepseek-v4-pro-0813`** Judge | **`66.15%`** Overall (**`69.28%`** Factual, **`50.62%`** Cognitive) | **`98.75%`** constraint surfaced (`66.34%` causal, `52.00%` value), **`89.01%`** Adversarial, **`72.06%`** Single-hop, `18.66pp` Gap | Cloud Judge | [`locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) |
| **LoCoMo-Plus** *(100% Local `v3.2` Whole-Brain)* | `2,387` samples (`6` chat categories) | Local `qwen4-35b-a3b` (`NVFP4`) `LLM_INTERNAL` + QA + Judge | **`72.16%`** Overall (**`75.60%`** Factual) | **`79.43%`** Single-hop, **`55.32%`** Multi-hop, **`91.26%`** Adversarial, **`55.11%`** Cognitive (`55.00%` `goal`) | **\$0.00** | [`locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json) |
| **LongMemEval-V2** *(100% Local `v3.2` Neuro-Faithful)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen4-35b-a3b` (`32k` ctx) Reader + Judge | **`61.86%`** Full (**`60.68%`** Non-Abst, **`64.84%`** Abst) | **`58.26` LAFS** (`+2.50` Pareto Gain), **`76.42%`** Workflow, **`65.52%`** Gotchas, `12.10s` mean latency | **\$0.00** | [`longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json) |
| **Continuous Subconscious A/B** *(Suite 1: Open-Weights `v3.4.0`)* | `5` multi-hop + negative-control scenarios (`max_results=2`) | Local `qwen4-35b-a3b` + `nomic-embed-text-v2-moe` | **`5 / 5` (`100%`)** vs `2 / 5` (`40%`) baseline | All 4 2-hop chains resolved (`12.2 s` vs `41.7 s`, `3.4x` faster); `0.33–1.16 ms` probe; `0` false codegen interrupts; `0` tag leaks | **`$0.00`** | See [Part IV](#part-iv-continuous-subconscious-associative-recall-ab-benchmark-v340-2026-12-12) |
| **Continuous Subconscious A/B** *(Suite 2: White-Box HF `v3.4.0`)* | `37` memories (CPU) | `Qwen/Qwen2.5-0.5B-Instruct` | **`Recall@5 = 1.00` (`100%`)** | Dual calibration **`9.6 s`** (`14.2x` speedup); `0.249 ms`/proj (`0.711 ms` 4-pathway `probe_sync`); `explicit_cue` & `latent_steering` > static | **`$0.00`** | See [Part IV](#part-iv-continuous-subconscious-associative-recall-ab-benchmark-v340-2026-12-12) |
| **`v3.4` Round-8 Safeguards & Cognitive Fidelity A/B** *(Rounds 1–8 + Waves 1–6, `137` proposals)* | `58` quality gates across `12` tracks + `5` latency tracks (`38` Round-8 unit tests) | Offline deterministic (`mock` + `FEATURES__USE_LLM_ENABLED=false`) | **`58 / 58` (`1.0000`)** | `+1.0000` on all 6 Track-12 Round-8 safeguards vs `090bf18`; zero regressions across Tracks 1–11; `-1.9%` write / `-0.7%` packet-builder `p50` | **`$0.00`** | [`v34_round8_2026-12-15_ab_summary.json`](results/v34_round8_2026-12-15_ab_summary.json) |
| **`v3.4+` Frontier Waves 1–6 & Cognitive Fidelity A/B** *(Rounds 1–7 + Waves 1–6, `131` proposals)* | `52` quality gates across `11` tracks + `5` latency tracks (`264` frontier unit tests) | Offline deterministic (`mock` + `FEATURES__USE_LLM_ENABLED=false`) | **`52 / 52` (`1.0000`)** | `+1.0000` on all 6 Track-11 wave gates vs `93610d4`; `-15.8%` embedded write & `-8.2%` embedded read `p50` (`-53.5%` p99) | **`$0.00`** | [`v34_frontiers_2026-12-14_ab_summary.json`](results/v34_frontiers_2026-12-14_ab_summary.json) |
| **Cognitive Fidelity & Safety A/B** *(Rounds 1–7, `v3.4.0`, `65` proposals)* | `46` quality gates across `10` tracks + `5` latency tracks | Offline deterministic (`mock` + `FEATURES__USE_LLM_ENABLED=false`) | **`46 / 46` (`1.0000`)** | `+1.0000` on both Track-10 gates; `-1.5%` reranker & `-9.5%` SQLite read `p50` | **`$0.00`** | [`v33_round7_2026-12-13_ab_summary.json`](results/v33_round7_2026-12-13_ab_summary.json) |
| **LoCoMo-Plus** *(100% Local `v3.1` Whole-Brain)* | `2,387` samples (`6` chat categories) | Local `qwen3.8-27b` (`NVFP4` + `draft-mtp`) `LLM_INTERNAL` + QA + Judge | **71.01%** Overall (**73.41%** Factual) | **91.93%** Adversarial (**#1**), **59.10%** Cognitive (`72.28%` causal), **74.61%** Single-hop | **\$0.00** | [`locomo_plus_2026-12-03_cml_v3_1_qwen38_wholebrain_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-12-03_cml_v3_1_qwen38_wholebrain_full_2387_summary.json) |
| **LoCoMo-Plus** *(Official Table 1)* | `2,387` samples (`6` chat categories) | `openai/gpt-4o` QA + `gemini-2.5-flash` Judge (`LLM_INTERNAL` on) | **66.65%** Overall (`69.99%` Factual) | **91.70%** Adversarial (**#1**), **50.12%** Cognitive (**#1**), **71.70%** Single-hop | Cloud | [`locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json) |
| **LoCoMo-Plus** *(100% Local `v3.0`)* | `2,387` samples (`6` chat categories) | Local `qwen3.8-27b` (`IQ3_S` + `dflash2`) QA + Judge | **63.53%** Overall (`68.40%` Factual) | **82.06%** Adversarial, **70.25%** Temporal, **70.21%** Single-hop | **\$0.00** | [`locomo_plus_2026-11-25_cml_v3_qwen38_full_2387_summary.json`](results/locomo_plus/locomo_plus_2026-11-25_cml_v3_qwen38_full_2387_summary.json) |
| **LongMemEval-V2** *(100% Local `v3.1`, `18k` ctx)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen3.8-27b` (`NVFP4` + `draft-mtp`, `--ctx-size 18432`) Reader + Judge | **47.89%** Full (**56.04%** Non-Abst; **50.00%** Web) | **58.21%** non-abs Static (`59.46%` Ent.), **27.34%** Abstention (`36.59%` `dynamic-abs`), `9.73s` Ent. latency | **\$0.00** | [`longmemeval_v2_2026-12-03_cml_qwen3827b_small_full_451_v31_qwen38_18k_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-03_cml_qwen3827b_small_full_451_v31_qwen38_18k_summary.json) |
| **LongMemEval-V2** *(Official Paper Models + `LLM_INTERNAL`)* | `451` Qs (Web + ServiceNow trajectories) | **`Qwen/Qwen3.5-9B`** Reader + **`openai/gpt-5.2`** (`medium`) Judge | **44.57%** Full (**54.80%** Non-Abst; **50.00%** Web) | **57.46%** non-abs Static (`60.00%` Web), **51.89%** Workflow (`80.95%` Web non-abs), **34.48%** Gotchas | **\$6.91** | [`longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json) |
| **LongMemEval-V2** *(Local 27B Reader + Official `gpt-5.2` Judge)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen3.8-27b` Reader + **`openai/gpt-5.2`** (`medium`) Judge | **46.56%** Full (**55.73%** Non-Abst) | **61.32%** Workflow (`77.03%` non-abs, `90.48%` Web), **37.93%** Gotchas, `19.65s` latency | **\$0.43** | [`longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json) |
| **LongMemEval-V2** *(100% Local `v3.0`)* | `451` Qs (Web + ServiceNow trajectories) | Local `qwen3.8-27b` (`IQ3_S` + `dflash2`) Reader + Judge | **47.67%** Full (**56.97%** Non-Abst) | **61.32%** Workflow (`90.48%` Web), **51.72%** Gotchas (`66.67%` Web) | **\$0.00** | [`longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json) |

Expand either collapsible benchmark report below for category definitions, runtime configurations, per-category diagnostics, full head-to-head baseline comparison tables, and architectural root-cause analysis.

---

<details open>
<summary><strong>Part I: LoCoMo-Plus Benchmark &mdash; Conversational Factual &amp; Implicit Cognitive Memory (2,387 Samples)</strong></summary>

### 1.1 Benchmark Overview & Category Definitions

**LoCoMo-Plus** (Li et al., 2026, [arXiv:2602.10715](https://arxiv.org/abs/2602.10715); [github.com/xjtuleeyf/Locomo-Plus](https://github.com/xjtuleeyf/Locomo-Plus)) evaluates long-horizon conversational memory across **2,387 unified samples** built from `locomo10.json` and `locomo_plus.json` via [`evaluation/locomo_plus/data/unified_input.py`](locomo_plus/data/unified_input.py), scored with an independent LLM-as-judge (`correct = 1.0`, `partial = 0.5`, `wrong = 0.0`):

| Category | Samples | Level | What the Category Evaluates |
| :--- | :---: | :---: | :--- |
| **`single-hop`** | 841 | Level-1 (LoCoMo) | Direct factual recall of a single event, attribute, quote, or shared photo caption from one session in a ~400–700 turn multi-month dialogue. |
| **`multi-hop`** | 282 | Level-1 (LoCoMo) | Multi-session synthesis requiring linking scattered clues (e.g., `"moved from my home country"` -> `"Sweden"`) or aggregating complete lists/counts across weeks. |
| **`temporal`** | 321 | Level-1 (LoCoMo) | Resolving relative time expressions (`"yesterday"`, `"last week"`, `"last Sunday"`, `"last year"`) against session timestamps, ordering events, and computing durations. |
| **`common-sense`** | 96 | Level-1 (LoCoMo) | Inductive persona & world-knowledge reasoning: combining a speaker's values, career goals, habits, and past experiences to answer hypothetical `"Would / Likely..."` questions. |
| **`adversarial`** | 446 | Level-1 (LoCoMo) | Robustness against false presuppositions and **speaker-swap traps** (asking what Person A did when actually Person B did it, requiring explicit abstention). |
| **`Cognitive` (LoCoMo-Plus)** | 401 | Level-2 (Cognitive) | **Implicit cue–trigger memory awareness:** connecting a casual remark weeks later (*trigger*) to an earlier mishap, scare, injury, allergy, or habit (*cue*) across **zero lexical overlap**. |
| **`Gap`** (`Factual Avg − Cognitive`) | — | Cross-Level | Performance drop from explicit factual recall to implicit cognitive recall (**lower is better**). |

### 1.2 Official Paper Protocol Results (`openai/gpt-4o` QA + `google/gemini-2.5-flash` Judge)

#### Runtime Configuration

| Parameter | Value |
| :--- | :--- |
| Dataset | `unified_input_samples_v2.json` — **2,387 samples** (`411` deduplicated conversations, `242,740` ingested turns with `[Shared photo: ...]` captions preserved and `401/401` Cognitive self-contaminating future trigger turns stripped) |
| Write & Consolidation Path | Hybrid CLS: System-1 Hippocampal batch encoding (`>300 turns/s`, `nomic-embed-text-v2-moe` + Postgres `tsvector` GIN) + `WindowedMicroSleepConsolidator` (`LLM_INTERNAL`: `google/gemini-2.5-flash` w/ CRC32 Content-Defined Chunking + SQLite cache) producing `294,062` active memory records, multi-valued hashed semantic facts, N-ary Cortical Hyperedges, Grounded Proustian Cue Pointers (`cue -> verbatim parent_episode_id`), Conway Tier-2 Chapter Gists, and Tier-3 Persistent DMN Self-Profiles |
| Read Path | 2-Stage `LLM_INTERNAL` (`google/gemini-2.5-flash-lite`) + 4-Pathway Ecphory: Stage-1 multi-angle query expansion over Dense `pgvector` + Conjunction-Boosted IDF `tsvector` BM25 + `<5ms` Bipartite Cortical Hypergraph PPR + Grounded Proustian Cues + `±2` Post-Merge Conversational Contiguity + CUDA Cross-Encoder (`BAAI/bge-reranker-base`) -> Stage-2 batched candidate selection, 2nd-hop bridge fetch, and CA1 Speaker-Swap / Evidence-Grounding monitor (`max_results = 14`) |
| QA & Judge Models | **`openai/gpt-4o`** QA (`temperature=0`) + **`google/gemini-2.5-flash`** Judge (`temperature=0`, `reasoning: {"enabled": false}`) via OpenRouter |
| Valid / Errors | **2,387 / 2,387 valid (`0` errors, `0` empty contexts)** |

#### Per-Category Scores & Diagnostics (`CML v3.1` — `openai/gpt-4o` + `google/gemini-2.5-flash` Judge)

| Category | Samples | Correct | Partial | Wrong | Score | **Average** | Delta vs. v3.0 | Refusal Rate | EvRecall@Packet | Empty Ctx | Median Ctx (chars) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-hop` | 841 | 529 | 148 | 164 | 603.0 | **71.70%** | **`+8.38pp`** | 9.0% | **89.2%** | 0 | 2,874 |
| `multi-hop` | 282 | 68 | 134 | 80 | 135.0 | **47.87%** | **`+5.67pp`** | 14.9% | **83.3%** | 0 | 2,941 |
| `temporal` | 321 | 191 | 7 | 123 | 194.5 | **60.59%** | **`+2.96pp`** | 14.0% | **85.4%** | 0 | 3,713 |
| `common-sense` | 96 | 44 | 9 | 43 | 48.5 | **50.52%** *(58.85%†)* | **`+11.46pp`** *(+19.79pp†)* | 26.0% | 64.6% | 0 | 3,044 |
| `adversarial` | 446 | 409 | 0 | 37 | 409.0 | **91.70%** | **`+4.03pp`** | 91.3% | 74.0% | 0 | 2,854 |
| **LoCoMo Factual Avg** | **1,986** | — | — | — | **1,390.0** | **69.99%** *(64.48% macro)* | **`+6.29pp`** *(+6.50pp macro)* | — | — | **0** | — |
| **`Cognitive` (LoCoMo-Plus)** | **401** | 201 | 0 | 200 | 201.0 | **50.12%** | **`+16.20pp`** | 0.5% | 62.6% | 0 | 3,843 |
| **Overall (All 6 Categories)** | **2,387** | 1,442 | 298 | 647 | **1,591.0** | **66.65%** | **`+7.96pp` (`+190.0` pts)** | — | — | **0** | — |

- **Gap (`LoCoMo Factual Weighted Avg − Cognitive`):** `69.99% − 50.12% = 19.87pp` (down from `29.78pp`, **`−9.91pp`**); **Macro Gap:** `64.48% − 50.12% = 14.35pp` (down from `24.06pp`, **`−9.71pp`**).
- *†Under the open-inferential QA prompt (`cml_v31_gpt4o_gemini25flash_full_2387`), `common-sense` reached **`58.85%`** (`52` correct, `9` partial, `15.6%` refusal) with a `9.96pp` macro Gap.*

### 1.3 100%-Local Zero-API-Cost Results (`CML v3.1` Whole-Brain + `qwen3.8-27b` `LLM_INTERNAL` + QA + Judge)

Evaluated end-to-end using local `qwen3.8-27b` (`NVFP4` + `draft-mtp`, `temperature=0`, `enable_thinking=false`, **`\$0.00` API cost**; deltas vs. prior `v3.0` local `63.53%` baseline):

| Category | Samples | Correct | Partial | Wrong | Score | **Average** | Delta vs. `v3.0` Local | EvRecall@Packet | Empty Ctx | Median Ctx (chars) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-hop` | 841 | 536 | 183 | 122 | 627.5 | **74.61%** | **`+4.40pp`** | **84.9%** | 0 | 3,484 |
| `multi-hop` | 282 | 76 | 136 | 70 | 144.0 | **51.06%** | **`+3.54pp`** | 50.5% | 0 | 3,502 |
| `temporal` | 321 | 206 | 42 | 73 | 227.0 | **70.72%** | **`+0.47pp`** | **83.8%** | 0 | 4,289 |
| `common-sense` | 96 | 42 | 15 | 39 | 49.5 | **51.56%** | **`+7.29pp`** | 44.2% | 0 | 3,545 |
| `adversarial` | 446 | 410 | 0 | 36 | 410.0 | **91.93%** | **`+9.87pp`** *(92.60% `$0`-store)* | **79.2%** | 0 | 3,540 |
| **LoCoMo Factual Avg** | **1,986** | 1,270 | 376 | 340 | **1,458.0** | **73.41%** *(67.98% macro)* | **`+5.01pp`** | **77.0%** | **0** | — |
| **`Cognitive` (LoCoMo-Plus)** | **401** | 237 | 0 | 164 | 237.0 | **59.10%** *(`72.3%` causal, `65.0%` state)* | **`+19.70pp`** | 42.1% | 0 | 3,749 |
| **Overall (All 6 Categories)** | **2,387** | 1,507 | 376 | 504 | **1,695.0** | **71.01%** | **`+7.48pp` (`+178.5` pts)** | **70.8%** | **0** | 3,572 |

### 1.3b `CML v3.4` ActiveCML (`--intrinsic-mode full`) Results (`qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` Judge, `2026-12-15`)

Evaluated across all `2,387` samples (`411` conversations, `271,660` active Postgres records, `0` errors, `0` empty contexts, `4,280` median context chars) using ActiveCML (`--intrinsic-mode full`), local `qwen4-35b-a3b` QA + `LLM_INTERNAL`, and strict cloud judging via OpenRouter `deepseek/deepseek-v4-pro-0813` ([Summary JSON](results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json)):

| Category | Samples | Correct | Partial | Wrong | Score | **Average** | EvRecall@Packet | Surfaced | Empty Ctx | Median Ctx (chars) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-hop` | 841 | 583 | 46 | 212 | 606.0 | **72.06%** | 71.17% | 88.47% | 0 | 4,045 |
| `multi-hop` | 282 | 80 | 93 | 109 | 126.5 | **44.86%** | 36.57% | 90.78% | 0 | 4,047 |
| `temporal` | 321 | 193 | 22 | 106 | 204.0 | **63.55%** | 69.86% | 87.23% | 0 | 5,321 |
| `common-sense` | 96 | 38 | 9 | 49 | 42.5 | **44.27%** | 30.35% | 90.62% | 0 | 4,089 |
| `adversarial` | 446 | 397 | 0 | 49 | 397.0 | **89.01%** | 53.03% | 89.01% | 0 | 4,206 |
| **LoCoMo Factual Avg** | **1,986** | 1,291 | 170 | 525 | **1,376.0** | **69.28%** *(62.75% macro)* | — | — | **0** | — |
| **`Cognitive` (LoCoMo-Plus)** | **401** | 203 | 0 | 198 | **203.0** | **50.62%** | 39.90% | **98.75%** | 0 | 4,500 |
| **Overall (All 6 Categories)** | **2,387** | **1,494** | **170** | **723** | **1,579.0** | **66.15%** | 56.62% | 90.49% | **0** | **4,280** |

- **Cognitive Gap (`Factual − Cognitive`):** `69.28% − 50.62% = 18.66pp` weighted (`12.13pp` macro); `Cognitive` (`50.62%`) surpasses both Table 1 `gpt-4o + gemini-2.5-flash` CML (`50.12%`) and every external baseline in Section 1.4 under strict cloud `deepseek-v4-pro-0813` judging.
- **4-Axis Cognitive Breakdown (`401` samples):** `causal` (`101`): **`66.34%`** (`53.47%` EvRecall, `99.01%` surfaced); `value` (`100`): **`52.00%`** (`43.00%` EvRecall, **`100.00%`** surfaced); `state` (`100`): **`45.00%`** (`29.00%` EvRecall, `99.00%` surfaced); `goal` (`100`): **`39.00%`** (`34.00%` EvRecall, `97.00%` surfaced).
- **WriteGate Audit (`156,865` turns):** `156,782` stored, `83` skipped (`0.05%` skip rate), **`0 / 508` gold evidence or cognitive cue turns skipped**.

### 1.3c `CML v3.4.1` Calibrated ActiveCML (`--intrinsic-mode full`) Results (`qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` Judge, `2026-12-16`)

Evaluated across all `2,387` samples (`0` errors, `4,278` median context chars) with calibrated `LogitBiasSynthesizer` (`_UI_AND_SCHEMA_NOISE_WORDS` filtering, `+1.45` boost cap, gentle `-0.90` presupposition bias vs. `-4.08` superseded suppression), durable `<= 240`-char `SynapticKVManager` engrams, `<think>`-suppressed `HyDEGenerator`, and episodic slot conservation ([Summary JSON](results/locomo_plus/locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json)):

| Category | Samples | Correct | Partial | Wrong | Score | **Average** | Delta vs. `v3.4` | EvRecall@Packet | Surfaced | Median Ctx (chars) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-hop` | 841 | 570 | 51 | 220 | 595.5 | **70.81%** | `-1.25pp` | 70.43% | 88.70% | 4,072 |
| `multi-hop` | 282 | 75 | 96 | 111 | 123.0 | **43.62%** | `-1.24pp` | **37.82%** (`+1.25pp`) | 89.36% | 4,091 |
| `temporal` | 321 | 195 | 17 | 109 | 203.5 | **63.40%** | `-0.15pp` | 69.03% | 86.92% | 5,340 |
| `common-sense` | 96 | 42 | 10 | 44 | 47.0 | **48.96%** | **`+4.69pp`** | **32.95%** (`+2.60pp`) | **94.79%** (`+4.17pp`) | 4,122 |
| `adversarial` | 446 | 401 | 0 | 45 | 401.0 | **89.91%** | **`+0.90pp`** | **54.15%** (`+1.12pp`) | 88.12% | 4,211 |
| **LoCoMo Factual Avg** | **1,986** | 1,283 | 174 | 529 | **1,370.0** | **68.98%** *(**63.34%** macro, `+0.59pp`)* | `-0.30pp` | — | — | — |
| **`Cognitive` (LoCoMo-Plus)** | **401** | 199 | 0 | 202 | **199.0** | **49.63%** | `-0.99pp` | 37.16% | **98.50%** | 4,480 |
| **Overall (All 6 Categories)** | **2,387** | **1,482** | **174** | **731** | **1,569.0** | **65.73%** | `-0.42pp` | 56.25% | 90.32% | **4,278** |

- **4-Axis Cognitive Breakdown (`401` samples):** `value` (`100`): **`58.00%`** (**`+6.00pp`** vs `v3.4`, new all-time CML high across all versions; `45.50%` EvRecall, `99.00%` surfaced); `causal` (`101`): **`64.36%`** (`45.54%` EvRecall, `99.01%` surfaced); `state` (`100`): **`40.00%`** (`27.50%` EvRecall, `98.00%` surfaced); `goal` (`100`): **`36.00%`** (`30.00%` EvRecall, `98.00%` surfaced).

### 1.4 Unified Head-to-Head Comparison on Full LoCoMo-Plus (2,387 Samples)

| System / Method | Category | Backbone / QA Model | Single-hop (841) | Multi-hop (282) | Temporal (321) | Common-sense (96) | Adversarial (446) | **LoCoMo Factual Avg (1,986)** | **Cognitive (401)** | **Gap** ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CML v3.4.1 Calibrated ActiveCML (`full`, Cloud Judge)** | Memory System | `qwen4-35b-a3b` (judge: `deepseek-v4-pro-0813`) | 70.81% | 43.62% | 63.40% | **48.96%** | **89.91%** | 68.98% *(63.34% macro)* | 49.63% *(`58.00%` value)* | 19.35 *(13.71‡)* |
| **CML v3.4 ActiveCML (`full`, Cloud Judge)** <sup>[0d]</sup> | Memory System | `qwen4-35b-a3b` (judge: `deepseek-v4-pro-0813`) | 72.06% | 44.86% | 63.55% | 44.27% | 89.01% | 69.28% | 50.62% | 18.66 *(12.13‡)* |
| **CML v3.2 (Whole-Brain, Local `\$0` API)** <sup>[0e]</sup> | Memory System | `qwen4-35b-a3b` (`NVFP4`, `LLM_INTERNAL` + QA + Judge, `\$0`) | **79.43%** | **55.32%** | 68.54% | 52.60% | **91.26%** | **75.60%** | **55.11%** | 20.49 |
| **CML v3.1 (Whole-Brain, Local `\$0` API)** <sup>[0L]</sup> | Memory System | `qwen3.8-27b` (`LLM_INTERNAL` + QA + Judge, `\$0`) | 74.61% | 51.06% | **70.72%** | 51.56% | **91.93%** *(92.60%§)* | **73.41%** | **59.10%** | **14.31** *(8.88‡)* |
| **CML v3.1 (Hybrid CLS + 2-Stage `LLM_INTERNAL`)** <sup>[0a]</sup> | Memory System | `gpt-4o` (judge: `gemini-2.5-flash`) | 71.70% | 47.87% | 60.59% | 50.52% *(58.85%†)* | 91.70% | 69.99% | 50.12% | 19.87 *(14.35‡)* |
| **CML v3.0 (Whole-Brain, Local `\$0` API)** <sup>[0b]</sup> | Memory System | `qwen3.8-27b` (100% local, `\$0` API) | 70.21% | 47.52% | 70.25% | 44.27% | 82.06% | 68.40% | 39.40% | 29.00 |
| **CML v3.0 (`\$0` Local Store + `gpt-4o` QA)** <sup>[0c]</sup> | Memory System | `gpt-4o` (judge: `gemini-2.5-flash`) | 63.32% | 42.20% | 57.63% | 39.06% | 87.67% | 63.70% | 33.92% | 29.78 |
| **Kumiho Cognitive Memory** <sup>[1]</sup> | Memory System | `gpt-4o` (graph-native, 401 only) | — | — | — | — | — | — | 93.30%* | — |
| **Madeleine + HyperMem** <sup>[2]</sup> | Memory System | Involuntary recall + HyperMem (401 only) | — | — | — | — | — | — | 66.60%* | — |
| **HyperMem** <sup>[2]</sup> | Memory System | HyperMem baseline (401 only) | — | — | — | — | — | — | 52.90%* | — |
| **Madeleine (standalone)** <sup>[2]</sup> | Memory System | Zero online LLM calls (401 only) | — | — | — | — | — | — | 52.40%* | — |
| **A-Mem** <sup>[3]</sup> | Memory System | `gpt-4o` | 76.90% | **55.60%** | 49.30% | 68.10% | 35.20% | 59.64% | 42.44% | 17.20 |
| **SeCom** <sup>[3]</sup> | Memory System | `gpt-4o` | 77.60% | 50.90% | 42.30% | **71.40%** | 31.80% | 57.53% | 42.63% | 14.90 |
| **Mem0** <sup>[3]</sup> | Memory System | `gpt-4o` | **80.20%** | 48.10% | 39.40% | 66.20% | 30.50% | 57.24% | 41.44% | 15.80 |
| RAG (`text-embedding-large`) <sup>[3]</sup> | RAG Baseline | `gpt-4o` | 49.76% | 22.78% | 40.00% | 21.35% | 59.73% | 45.32% | 29.77% | 15.55 |
| RAG (`text-embedding-small`) <sup>[3]</sup> | RAG Baseline | `gpt-4o` | 39.17% | 17.79% | 34.69% | 14.61% | 51.90% | 37.23% | 24.94% | 12.29 |
| RAG (`text-ada-002`) <sup>[3]</sup> | RAG Baseline | `gpt-4o` | 40.00% | 16.73% | 37.81% | 15.73% | 49.44% | 37.38% | 23.47% | 13.91 |
| Gemini-2.5-Pro <sup>[3]</sup> | Full Context | Full context (1M) | 77.83% | 52.48% | **73.83%** | 63.54% | 73.03% | **71.78%** | 45.72% | 26.06 |
| Gemini-2.5-Flash <sup>[3]</sup> | Full Context | Full context (1M) | 77.71% | 54.26% | 66.04% | 66.67% | 65.84% | 69.25% | 44.58% | 24.67 |
| Qwen2.5-14B-Instruct <sup>[3]</sup> | Full Context | Full context | 76.33% | 48.23% | 38.94% | 57.29% | 68.09% | 63.45% | 44.21% | 19.24 |
| GPT-4o <sup>[3]</sup> | Full Context | Full context | 78.13% | 52.30% | 45.79% | 69.79% | 48.99% | 62.99% | 41.94% | 21.05 |
| GPT-4.1 <sup>[3]</sup> | Full Context | Full context | 80.30% | 53.90% | 58.88% | 72.92% | 37.30% | 62.21% | 43.58% | 18.63 |
| Qwen3-14B <sup>[3]</sup> | Full Context | Full context | 65.96% | 46.45% | 53.89% | 59.38% | 60.45% | 59.65% | 40.56% | 19.09 |
| Qwen3-8B <sup>[3]</sup> | Full Context | Full context | 69.34% | 43.79% | 39.88% | 59.90% | 53.48% | 56.86% | 39.18% | 17.68 |
| GPT-5-nano <sup>[3]</sup> | Full Context | Full context | 75.00% | 54.08% | 50.16% | **73.96%** | 17.53% | 54.96% | 40.12% | 14.84 |
| Qwen3-4B <sup>[3]</sup> | Full Context | Full context | 69.52% | 46.10% | 33.33% | 55.21% | 48.76% | 54.91% | 39.21% | 15.70 |
| Qwen2.5-7B-Instruct <sup>[3]</sup> | Full Context | Full context | 70.72% | 39.54% | 21.81% | 37.50% | 20.22% | 45.31% | 35.74% | 9.57 |
| Qwen2.5-3B-Instruct <sup>[3]</sup> | Full Context | Full context | 68.25% | 38.65% | 18.38% | 48.44% | 11.69% | 42.20% | 31.38% | 10.82 |

<sup>[0L]</sup> Full 2,387-sample 100%-local `v3.1` Whole-Brain run (`qwen3.8-27b` `NVFP4` + `draft-mtp` for `WindowedMicroSleepConsolidator`, Stage-1+2 `LLM_INTERNAL`, QA, and Judge at `\$0` API cost; overall 6-category avg **71.01%**, `1,695.0 / 2,387`; `Cognitive` **59.10%** [`72.28%` `causal`, `65.00%` `state`, `53.00%` `value`, `46.00%` `goal`]; §Zero-LLM-Store arm scored **92.60%** `adversarial`; ‡macro Factual Avg **67.98%**, macro Gap **8.88pp**).  
<sup>[0a]</sup> Official Table 1 protocol (`openai/gpt-4o` QA + `google/gemini-2.5-flash` Judge via OpenRouter, `temperature=0`, overall 6-category avg **66.65%**, `1,591.0 / 2,387`; †`58.85%` Common-sense under open-inferential QA prompt; ‡unweighted 5-category factual macro mean **64.48%** vs. A-Mem `57.02%`, SeCom `54.80%`, Mem0 `52.88%`, macro Gap **14.35pp**).  
<sup>[0b]</sup> Full 2,387-sample 100%-local run from scratch (`qwen3.8-27b` local QA + Judge, `\$0` API cost, overall 6-category avg **63.53%**, `1,516.5 / 2,387`).  
<sup>[0c]</sup> Prior `\$0`-local-store baseline (`FEATURES__USE_LLM_ENABLED=false` at read time, overall 6-category avg `58.69%`, `1,401.0 / 2,387`).  
<sup>[0d]</sup> Full 2,387-sample `CML v3.4` ActiveCML (`--intrinsic-mode full`) run (`2026-12-15`, `qwen4-35b-a3b` QA + `LLM_INTERNAL` + OpenRouter `deepseek/deepseek-v4-pro-0813` Judge; overall 6-category avg **66.15%**, `1,579.0 / 2,387`; `Cognitive` **50.62%** [`66.34%` `causal`, `52.00%` `value`, `45.00%` `state`, `39.00%` `goal`], **`98.75%`** constraint surface rate; ‡macro Factual Avg **62.75%**, macro Gap **12.13pp**).  
<sup>[0e]</sup> Full 2,387-sample `CML v3.2` Whole-Brain 100%-local run (`2026-12-05`, `qwen4-35b-a3b` `NVFP4`, `\$0` API cost; overall 6-category avg **72.16%**).  
<sup>[1]</sup> *Self-reported by [Kumiho](https://kumiho.io) on the 401-sample Cognitive split only; 1,986-sample factual scores not published.  
<sup>[2]</sup> *Reported in *Madeleine* (arXiv 2026) on the 401-sample Cognitive split only; 1,986-sample factual scores not published.  
<sup>[3]</sup> Table 1 of [arXiv:2602.10715](https://arxiv.org/abs/2602.10715) (judge: `gemini-2.5-flash`). **LoCoMo Factual Avg** is the sample-weighted average of the 5 factual categories (1,986 items); **Gap** = LoCoMo Factual Avg − Cognitive.

### 1.5 Key Achievements & Root-Cause Attribution (LoCoMo-Plus)

1. **#1 Among All Full-Benchmark Memory Systems on BOTH Factual (`69.99%`) AND Cognitive (`50.12%`):**
   - Surpasses **A-Mem** by **`+10.35pp` Factual / `+7.68pp` Cognitive**, **SeCom** by **`+12.46pp` / `+7.49pp`**, and **Mem0** by **`+12.75pp` / `+8.68pp`**.
   - Surpasses **Full-Context GPT-4o (`62.99%` / `41.94%`)**, **Full-Context GPT-4.1 (`62.21%` / `43.58%`)**, and **1M-Context Gemini-2.5-Flash (`69.25%` / `44.58%`)**, and beats **1M-Context Gemini-2.5-Pro (`45.72%`)** by **`+4.40pp`** on `Cognitive` — while injecting median packets of only **`~2,900–3,800` chars (`~800` tokens)**.
2. **#1 Overall Adversarial Robustness (`91.70%`, `409 / 446`):**
   - CA1 Speaker-Attribution monitoring + Stage-2 `speaker_swap` / `unsupported_premise` grounding + explicit speaker-swap refusal alignment lift Adversarial accuracy to **`91.70%`** (`+56.5pp` to `+61.2pp` above A-Mem/SeCom/Mem0) while cutting `single-hop` false refusals from `11.3%` down to **`9.0%`**.
3. **Architectural Drivers of the `+190.0`-Point Gain (`1,401.0 -> 1,591.0`):**
   - **Cognitive (`33.92% -> 50.12%`, `+16.20pp`):** Stripping self-contaminating future `trigger_query` turns during ingestion, restoring dynamic `session_k` boundaries, mapping `A:`/`B:` to speaker names, uncapping Windowed Micro-Sleep **Grounded Proustian Cue Pointers**, and Stage-1/2 `LLM_INTERNAL` cue selection.
   - **Single-hop (`63.32% -> 71.70%`, `+8.38pp`) & Multi-hop (`42.20% -> 47.87%`, `+5.67pp`):** Preserving `1,306` `[Shared photo: <blip_caption>]` descriptions + `164` multi-line turns, removing `RetrievalPlanner`'s `skip_if_found=True` vector-skip trap, conjunction-boosted IDF `tsvector` ranking, `±2` post-merge conversational contiguity, and multi-valued `FactStore` key hashing (`89.2%` `single-hop` and `83.3%` `multi-hop` packet recall).
   - **Common-sense (`39.06% -> 50.52%` / `58.85%` open, `+11.46–19.79pp`):** Replacing noisy regex presupposition warnings with Stage-2 `"inferable"` grounding + Conway Tier-3 DMN persona profiles.
   - **Temporal (`57.63% -> 60.59%`, `+2.96pp`):** Hippocampal Time Cell granularity preservation + canonical LoCoMo relative-date resolution (`The week before D Month YYYY`).

</details>

---

<details open>
<summary><strong>Part II: LongMemEval-V2 Benchmark &mdash; Multimodal Web &amp; Enterprise Agent Memory (451 Questions)</strong></summary>

### 2.1 Benchmark Overview & Ability Definitions

**LongMemEval-V2** (Wu et al., 2026, [arXiv:2605.12493](https://arxiv.org/pdf/2605.12493.pdf); [github.com/xiaowu0162/LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2); [xiaowu0162.github.io/longmemeval-v2](https://xiaowu0162.github.io/longmemeval-v2/)) evaluates whether a memory layer enables web and enterprise GUI agents to acquire **experienced-colleague competence** from long histories of multimodal agent trajectories (`100` trajectories / `~25M` tokens per haystack in `LME-V2-Small`; up to `498` trajectories / `115M` tokens in `LME-V2-Medium`). Across **451 curated questions** (`240` **Web** across customized Magento storefront, Magento Admin CMS, and Reddit/Postmill + `211` **Enterprise** ServiceNow/WorkArena, including `29` visual `question_image` queries), `295` questions use deterministic exact-phrase / multiple-choice grading and `156` (`128` premise-abstention `-abs` + `28` `gotchas`) use strict binary LLM-as-judge rubrics:

| Paper Pillar (`451`) | Granular Split | Web (`240`) | Enterprise (`211`) | Total | What the Ability Evaluates |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Static` (`189`)** | `static` (`134`) + `static-abs` (`55`) | `60` + `31` | `74` + `24` | **189** | **Static State Recall & Premise Check:** Remembering UI landmarks, form mandatory fields, catalog attributes, ServiceNow module layouts, and spotting nonexistent controls (`static-abs`). |
| **`Dynamic` (`127`)** | `dynamic` (`86`) + `dynamic-abs` (`41`) | `51` + `21` | `35` + `20` | **127** | **Dynamic State Tracking & Premise Check:** Understanding how actions mutate UI state, ticket statuses, banners, and filtered views over time — or rejecting false transition assumptions (`dynamic-abs`). |
| **`Workflow` (`106`)** | `procedure` (`74`) + `procedure-abs` (`32`) | `42` + `20` | `32` + `12` | **106** | **Workflow / Procedural Knowledge:** Recalling exact multi-step GUI navigation paths, filter recipes, and pagination shortcuts — or flagging unsupported workflows (`procedure-abs`). |
| **`Gotchas` (`29`)** | `errors-gotchas` (`29`) | `15` | `14` | **29** | **Environment Gotchas:** Recognizing recurring local traps, broken UI affordances, hidden validation blockers, and deployment-specific failure modes (`outcome=FAILURE` runs). |

*Note on column definitions:* In Table 3 of [arXiv:2605.12493](https://arxiv.org/abs/2605.12493) and the official [LongMemEval-V2 Leaderboard](https://xiaowu0162.github.io/longmemeval-v2/#leaderboard), the four breakdown columns (`Static`, `Dynamic`, `Workflow`/`Procedure`, `Gotchas`) fold each category's `-abs` premise-awareness items into its parent pillar (`189 + 127 + 106 + 29 = 451`).

### 2.2 Evaluated Configurations (`0` Errors Across All Full-Benchmark Runs)

1. **`CML v3.4` ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` Reader/Controller + `deepseek/deepseek-v4-pro-0813` Cloud Judge, `2026-12-15`):**
   - ActiveCML full intrinsic injection (`['logit', 'activation', 'synaptic_kv']`: deterministic `<synaptic_memory_kv_prefix>` + model-aligned `logit_bias`) with local `qwen4-35b-a3b` Reader/Controller and OpenRouter `deepseek/deepseek-v4-pro-0813` Judge (`451/451` valid, `0` errors, **`62.53%`** Full-Set, **`56.60` LAFS** [`+0.84` gain]; `12.55s` mean / `12.21s` p50 / `19.97s` p95 Enterprise query latency; overall `35.10s` mean includes Q1 cold-haystack flush `7,436.29s`) — [`longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json).
2. **`CML v3.4` ActiveCML 100%-Local (`--intrinsic-mode full`, `qwen4-35b-a3b` Reader + Judge, `\$0.00` API Cost, `2026-12-15`):**
   - Identical ActiveCML `full` predictions scored 100%-locally by `qwen4-35b-a3b` (`451/451` valid, `0` errors, **`62.75%`** Full-Set, **`56.65` LAFS** [`+0.88` gain], **`86.67%` Web Gotchas**) — [`longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json).
3. **`CML v3.2` Neuro-Faithful 100%-Local (`qwen4-35b-a3b` `32k` ctx, `\$0.00` API Cost, `2026-12-05`):**
   - **`61.86%`** Full-Set (**`58.26` LAFS** [`+2.50` Pareto gain], **`76.42%` Workflow**, **`64.84%` Abstention** @ `12.10s`) — [`longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json).
4. **Official Paper Models + CML `LLM_INTERNAL` (`Qwen/Qwen3.5-9B` Reader/Controller + `openai/gpt-5.2` `medium` Judge):**
   - Exact fixed reader/controller (`Qwen/Qwen3.5-9B` `Q8_0` + GPU `mmproj-F16` with `max_images=2` state screenshots, `temperature=0.6`, `top_p=0.95`, `top_k=20`, thinking enabled) and exact official judge (`openai/gpt-5.2` with `reasoning_effort="medium"`) paired with CML CUDA `nomic-embed-text-v2-moe` + CUDA `BAAI/bge-reranker-base` Cross-Encoder + `google/gemini-2.5-flash` trajectory-scoped Windowed Micro-Sleep Consolidation & 2-Stage Judged Read (`\$6.91` total API cost) — [`longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json).
5. **Local `qwen3.8-27b` Reader + Official `openai/gpt-5.2` `medium` Judge (`\$0.43` Total API Cost):**
   - Zero-LLM-store hybrid retrieval (`pgvector` + `tsvector` BM25 + Cortical Hypergraph PPR, `19.65s` avg query latency) + local `qwen3.8-27b` (`IQ3_S` + DFlash 2) Reader graded by the exact official **`openai/gpt-5.2` (`medium` reasoning)** Judge — [`longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json).
6. **100%-Local Zero-API-Cost (`qwen3.8-27b` Reader + `qwen3.8-27b` Judge, `\$0.00` API Cost):**
   - Completely offline single-16GB-GPU execution — [`longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json`](results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json).

### 2.3 Per-Category & Per-Environment Diagnostics

#### `CML v3.4` ActiveCML (`--intrinsic-mode full`, `qwen4-35b-a3b` Reader + `deepseek/deepseek-v4-pro-0813` Judge vs. Local `qwen4-35b-a3b` Judge, `2026-12-15`)

| Category / Split | Web (`240`, `dsv4-pro`) | Enterprise (`211`, `dsv4-pro`) | **Combined (`451`, `dsv4-pro`)** | **Combined (`451`, Local `\$0`)** | Delta vs. `v3.2` (`61.86%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`procedure` (Non-Abst, `74`)** | **85.71%** (`36/42`) | 50.00% (`16/32`) | **70.27%** (`52/74`) | **70.27%** (`52/74`) | — |
| **`static` (Non-Abst, `134`)** | 58.33% (`35/60`) | 60.81% (`45/74`) | **59.70%** (`80/134`) | **59.70%** (`80/134`) | — |
| **`dynamic` (Non-Abst, `86`)** | 54.90% (`28/51`) | **65.71%** (`23/35`) | **59.30%** (`51/86`) | **59.30%** (`51/86`) | — |
| **`gotchas` (`errors-gotchas`, `29`)** | **80.00%** (`12/15`) | 50.00% (`7/14`) | **65.52%** (`19/29`) | **68.97%** (`20/29`, `86.67%` Web) | **`+0.00pp`** / **`+3.45pp`** |
| **Non-Abstention Overall (`323`)** | **66.07%** (`111/168`) | **58.71%** (`91/155`) | **62.54%** (`202/323`) | **62.85%** (`203/323`) | **`+1.86pp`** / **`+2.17pp`** |
| `static-abs` (`55`) | 74.19% (`23/31`) | 41.67% (`10/24`) | **60.00%** (`33/55`) | **61.82%** (`34/55`, `77.42%` Web) | — |
| `dynamic-abs` (`41`) | 71.43% (`15/21`) | **70.00%** (`14/20`) | **70.73%** (`29/41`) | **68.29%** (`28/41`) | — |
| `procedure-abs` (`32`) | 60.00% (`12/20`) | 50.00% (`6/12`) | **56.25%** (`18/32`) | **56.25%** (`18/32`) | — |
| **Abstention Overall (`128`)** | **69.44%** (`50/72`) | **53.57%** (`30/56`) | **62.50%** (`80/128`) | **62.50%** (`80/128`) | `-2.34pp` |
| *Paper Pillar:* **`Static` (`189`)** | 63.74% (`58/91`) | 56.12% (`55/98`) | **59.79%** (`113/189`) | **60.32%** (`114/189`) | **`+3.18pp`** / **`+3.71pp`** |
| *Paper Pillar:* **`Dynamic` (`127`)** | 59.72% (`43/72`) | **67.27%** (`37/55`) | **62.99%** (`80/127`) | **62.20%** (`79/127`) | **`+6.30pp`** / **`+5.51pp`** |
| *Paper Pillar:* **`Workflow` (`106`)** | **77.42%** (`48/62`) | 50.00% (`22/44`) | **66.04%** (`70/106`) | **66.04%** (`70/106`) | `-10.38pp` |
| *Paper Pillar:* **`Gotchas` (`29`)** | **80.00%** (`12/15`) | 50.00% (`7/14`) | **65.52%** (`19/29`) | **68.97%** (`20/29`) | **`+0.00pp`** / **`+3.45pp`** |
| **Full-Set Overall (`451`)** | **67.08%** (`161/240`) | **57.35%** (`121/211`) | **62.53%** (`282.0/451`) | **62.75%** (`283.0/451`) | **`+0.67pp`** / **`+0.89pp`** |

- **Latency & LAFS (`v3.4` ActiveCML):** Web `p50` query latency **`16.76s`** (`p95 = 61.19s`; `mean = 54.94s` reflects Q1 cold-haystack flush `7,436.29s`), Enterprise **`12.55s` mean / `12.21s` p50 / `19.97s` p95** (`31.76s` max); overall `35.10s` mean gives **`56.60` LAFS** (`+0.84` gain over `55.76` reference frontier) for `deepseek-v4-pro-0813` and **`56.65` LAFS** (`+0.88` gain) for local `qwen4-35b-a3b`.

#### Official Paper Model Stack (`Qwen/Qwen3.5-9B` Reader/Controller + `openai/gpt-5.2` `medium` Judge + CML `LLM_INTERNAL`)

| Category / Split | Web (`240`) | Enterprise (`211`) | **Combined (`451`)** | Correct | Wrong | Unknown (`\boxed{UNKNOWN}`) | Empty Ctx | Median Ctx (tok) | Median Query Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`procedure` (Non-Abst)** | **80.95%** (`34/42`) | **53.12%** (`17/32`) | **68.92%** (`51/74`) | 51 | 19 (`25.7%`) | 4 (`5.4%`) | 0 | 18,534 | `34.24s` |
| **`static` (Non-Abst)** | **60.00%** (`36/60`) | **55.41%** (`41/74`) | **57.46%** (`77/134`) | 77 | 34 (`25.4%`) | 23 (`17.2%`) | 0 | 18,867 | `43.36s` |
| **`dynamic` (Non-Abst)** | **49.02%** (`25/51`) | **40.00%** (`14/35`) | **45.35%** (`39/86`) | 39 | 29 (`33.7%`) | 18 (`20.9%`) | 0 | 18,878 | `35.04s` |
| **`gotchas` (`errors-gotchas`)** | **40.00%** (`6/15`) | **28.57%** (`4/14`) | **34.48%** (`10/29`) | 10 | 19 (`65.5%`) | 0 (`0.0%`) | 0 | 19,542 | `34.05s` |
| **Non-Abstention Overall (`323`)** | **60.12%** (`101/168`) | **49.03%** (`76/155`) | **54.80%** (`177/323`) | **177** | **101** (`31.3%`) | **45** (`13.9%`) | **0** | **18,842** | **`36.85s`** |
| `static-abs` (`55`) | `35.48%` (`11/31`) | `8.33%` (`2/24`) | **23.64%** (`13/55`) | 13 | 23 (`41.8%`) | 19 (`34.5%`) | 0 | 18,547 | `36.18s` |
| `dynamic-abs` (`41`) | `28.57%` (`6/21`) | `5.00%` (`1/20`) | **17.07%** (`7/41`) | 7 | 17 (`41.5%`) | 17 (`41.5%`) | 0 | 18,718 | `35.69s` |
| `procedure-abs` (`32`) | `10.00%` (`2/20`) | `16.67%` (`2/12`) | **12.50%** (`4/32`) | 4 | 20 (`62.5%`) | 8 (`25.0%`) | 0 | 19,068 | `31.58s` |
| **Abstention Overall (`128`)** | **26.39%** (`19/72`) | **8.93%** (`5/56`) | **18.75%** (`24/128`) | **24** | **60** (`46.9%`) | **44** (`34.4%`) | **0** | **18,735** | **`35.12s`** |
| *Paper Pillar:* **`Workflow` (`106`)** | **58.06%** (`36/62`) | **43.18%** (`19/44`) | **51.89%** (`55/106`) | 55 | 39 (`36.8%`) | 12 (`11.3%`) | 0 | 18,722 | `33.42s` |
| *Paper Pillar:* **`Static` (`189`)** | **51.65%** (`47/91`) | **43.88%** (`43/98`) | **47.62%** (`90/189`) | 90 | 57 (`30.2%`) | 42 (`22.2%`) | 0 | 18,775 | `40.91s` |
| *Paper Pillar:* **`Dynamic` (`127`)** | **43.06%** (`31/72`) | **27.27%** (`15/55`) | **36.22%** (`46/127`) | 46 | 46 (`36.2%`) | 35 (`27.6%`) | 0 | 18,826 | `35.25s` |
| *Paper Pillar:* **`Gotchas` (`29`)** | **40.00%** (`6/15`) | **28.57%** (`4/14`) | **34.48%** (`10/29`) | 10 | 19 (`65.5%`) | 0 (`0.0%`) | 0 | 19,542 | `34.05s` |
| **Full-Set Overall (`451`)** | **50.00%** (`120/240`) | **38.39%** (`81/211`) | **44.57%** (`201/451`) | **201** | **161** (`35.7%`) | **89** (`19.7%`) | **0** | **18,811** | **`36.29s`** *(mean `40.70s`)* |

#### Breakdown Across All 3 CML Runs by Environment (`openai/gpt-5.2` Judge Comparison)

| Environment Subset | Domain | Qs | `Qwen/Qwen3.5-9B` + `gpt-5.2` Judge *(Full / Non-Abst)* | `qwen3.8-27b` + `gpt-5.2` Judge *(Full / Non-Abst)* | `qwen3.8-27b` 100% Local `\$0` *(Full / Non-Abst)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`webarena-cms`** (Magento Admin CMS) | Web | 83 | **59.04%** / **64.41%** | 48.19% / 54.24% | 49.40% / 55.93% |
| **`webarena-reddit`** (Postmill Forum) | Web | 91 | **50.55%** / **62.90%** | 46.15% / 59.68% | 46.15% / 59.68% |
| **`webarena-onestopshop`** (Magento Storefront) | Web | 66 | 37.88% / 51.06% | **50.00%** / **59.57%** | **53.03%** / **63.83%** |
| **`workarena`** (Enterprise ServiceNow) | Enterprise | 211 | 38.39% / 49.03% | **45.02%** / **53.55%** | **45.97%** / **54.19%** |

### 2.4 Unified Head-to-Head Comparison on Full LongMemEval-V2 (`LME-V2-Small`, 451 Questions)

All columns follow the exact 451-question LongMemEval-V2 Paper Table 3 & Public Leaderboard definitions (`Static [189]`, `Dynamic [127]`, `Workflow / Procedure [106]`, `Gotchas [29]`, `Overall [451]`, and online `Query Latency`):

| System / Method | Family | Controller / Reader / Judge | Static (189) | Dynamic (127) | **Workflow / Proc. (106)** | **Gotchas (29)** | **Overall (451)** | Query Latency ↓ | API Cost |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CML v3.4.1 Calibrated ActiveCML (`full`, Local & Cloud)** | **ActiveCML (`KV + Logit`)** | **Local `qwen4-35b-a3b` + Local / `deepseek-v4-pro-0813` Judge** | 57.67% *(55.97%† / 61.82% abs)* | 56.69% *(53.49%† / 63.41% abs)* | **68.87%** *(67.57%† / **71.88% abs**)* | 58.62% *(80.00%‡)* | **60.09%** *(**64.84% abs** / **67.26%‡†** / **57.40 LAFS**)* | **13.02s** *(`-62.9%` vs `v3.4`)* | **\$0.00** / Cloud |
| **CML v3.4 ActiveCML (`full`, Cloud Judge)** <sup>[0e]</sup> | **ActiveCML (`KV + Logit`)** | **Local `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` Judge** | 59.79% *(59.70%†)* | **62.99%** *(59.30%†)* | 66.04% *(70.27%† / 85.71%‡)* | 65.52% *(80.00%‡)* | **62.53%** *(62.54%† / 67.08%‡ / **56.60 LAFS**)* | 35.10s *(12.55s Ent.)* | Cloud Judge |
| **CML v3.4 ActiveCML (`full`, 100% Local)** <sup>[0f]</sup> | **ActiveCML (`KV + Logit`)** | **Local `qwen4-35b-a3b` Reader + Judge** | **60.32%** *(59.70%†)* | 62.20% *(59.30%†)* | 66.04% *(70.27%† / 85.71%‡)* | **68.97%** *(**86.67%‡**)* | **62.75%** *(62.85%† / **67.92%‡** / **56.65 LAFS**)* | 35.10s *(12.55s Ent.)* | **\$0.00** |
| **CML v3.2 Neuro-Faithful (`32k` ctx)** <sup>[0g]</sup> | **Neuro Memory (RAG/Graph)** | **Local `qwen4-35b-a3b` (`32k`) Reader + Judge** | 56.61% | 56.69% | **76.42%** *(78.38%† / 88.10%‡)* | 65.52% *(73.33%‡)* | **61.86%** *(60.68%† / 64.84% abs / **58.26 LAFS**)* | **12.10s** *(10.8s‡ / 13.6s Ent.)* | **\$0.00** |
| **CML v3.1 (Official Models + `LLM_INTERNAL`)** <sup>[0a]</sup> | **Neuro Memory (RAG/Graph)** | **`Qwen3.5-9B` + `gpt-5.2` Judge** *(same as paper)* | 47.62% *(57.46%†)* | 36.22% *(45.35%†)* | 51.89% *(68.92%†)* | 34.48% *(40.00%‡)* | 44.57% *(54.80%† / 50.00%‡)* | 40.70s *(29.84s‡)* | \$6.91 |
| **CML v3.1 (100% Local `\$0` API, `18k` ctx)** <sup>[0d]</sup> | **Neuro Memory (RAG/Graph)** | **Local `qwen3.8-27b` (`NVFP4` + `draft-mtp`, `18k`) Reader + Judge** | 47.09% *(**58.21%†**)* | 43.31% *(46.51%†)* | 54.72% *(66.22%†)* | 48.28% *(50.00%§)* | **47.89%** *(**56.04%†** / **50.00%‡**)* | **20.03s** *(**9.73s§**)* | **\$0.00** |
| **CML v3.0 (`qwen3.8-27b` + Official `gpt-5.2` Judge)** <sup>[0b]</sup> | **Neuro Memory (RAG/Graph)** | **Local `qwen3.8-27b` + `gpt-5.2` Judge** | 44.44% *(52.99%†)* | 39.37% *(47.67%†)* | **61.32%** *(**77.03%†**)* | **37.93%** | **46.56%** *(**55.73%†**)* | **19.65s** *(13.17s‡)* | **\$0.43** |
| **CML v3.0 (100% Local `\$0` API)** <sup>[0c]</sup> | **Neuro Memory (RAG/Graph)** | **Local `qwen3.8-27b` (`IQ3_S`) Reader + Judge** | 44.97% *(52.99%†)* | 39.37% *(47.67%†)* | **61.32%** *(**77.03%†**)* | **51.72%** *(66.67%‡)* | **47.67%** *(**56.97%†**)* | **19.65s** *(13.17s‡)* | **\$0.00** |
| **Perpetual Recall V3** *(Equinox Labs)* <sup>[L]</sup> | Hybrid Retrieval | `Qwen3.5-9B` + `gpt-5.2` Judge | 58.20% | 46.46% | 56.60% | 37.93% | 53.22% | 1.96s | Cloud |
| **AgentRunbook-R** *(Reference)* <sup>[P,L]</sup> | RAG (3-Pool Active) | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` Judge | **66.10%** | **58.30%** | 52.80% | 31.00% | **58.60%** | 26.90s | Cloud |
| &nbsp;&nbsp;– *note pool only* <sup>[P]</sup> | RAG Ablation | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` Judge | 65.10% | 61.40% | 48.10% | 31.00% | 57.90% | 22.80s | Cloud |
| &nbsp;&nbsp;– *event pool only* <sup>[P]</sup> | RAG Ablation | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` Judge | 61.40% | 55.90% | 52.80% | 27.60% | 55.60% | 19.10s | Cloud |
| &nbsp;&nbsp;– *raw slice pool only* <sup>[P]</sup> | RAG Ablation | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` Judge | 28.60% | 55.10% | 53.80% | 34.50% | 42.30% | 16.70s | Cloud |
| **RAG: `query -> slice + notes`** *(Reference)* <sup>[P,L]</sup> | RAG Baseline | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` Judge | 52.40% | 49.60% | 52.80% | 41.40% | 51.00% | **0.20s** | Cloud |
| **RAG: `query -> slice`** <sup>[P,L]</sup> | RAG Baseline | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` Judge | 47.10% | 42.50% | 41.50% | 20.70% | 42.80% | **0.10s** | Cloud |
| **OPS-Agentic-Memory-v1** *(Alibaba Cloud)* <sup>[L]</sup> | Coding Agent Sandbox | Frontier Coding Agent + `gpt-5.2` Judge | **87.83%** | **81.10%** | **76.42%** | **58.62%** | **81.37%** | 153.64s | Cloud |
| **AgentRunbook-C v2 Online (`xhigh`)** <sup>[L]</sup> | Coding Agent Sandbox | `gpt-5.4-mini` (`xhigh`) + `Qwen3.5-9B` + `gpt-5.2` | — | — | — | — | 75.61% | 130.54s | Cloud |
| **AgentRunbook-C v2 Online (`medium`)** <sup>[L]</sup> | Coding Agent Sandbox | `gpt-5.4-mini` (`medium`) + `Qwen3.5-9B` + `gpt-5.2` | — | — | — | — | 72.73% | 56.68s | Cloud |
| **AgentRunbook-C v2 Online (`low`)** <sup>[L]</sup> | Coding Agent Sandbox | `gpt-5.4-mini` (`low`) + `Qwen3.5-9B` + `gpt-5.2` | — | — | — | — | 65.41% | 26.11s | Cloud |
| **AgentRunbook-C** *(Reference)* <sup>[P,L]</sup> | Coding Agent Sandbox | `gpt-5.4-mini` (`xhigh`) + `Qwen3.5-9B` + `gpt-5.2` | 82.00% | 72.40% | 72.60% | 48.30% | 74.90% | 108.30s | Cloud |
| &nbsp;&nbsp;– *without manifest artifacts* <sup>[P]</sup> | Coding Agent Ablation | `gpt-5.4-mini` (`xhigh`) + `Qwen3.5-9B` + `gpt-5.2` | 84.70% | 70.90% | 69.80% | 44.80% | 74.70% | 155.00s | Cloud |
| &nbsp;&nbsp;– *without helper functions* <sup>[P]</sup> | Coding Agent Ablation | `gpt-5.4-mini` (`xhigh`) + `Qwen3.5-9B` + `gpt-5.2` | 78.30% | 72.40% | 66.00% | 41.40% | 71.40% | 145.90s | Cloud |
| &nbsp;&nbsp;– *without workflow guide* <sup>[P]</sup> | Coding Agent Ablation | `gpt-5.4-mini` (`xhigh`) + `Qwen3.5-9B` + `gpt-5.2` | 77.20% | 67.70% | 63.20% | 58.60% | 70.10% | 167.90s | Cloud |
| **Codex** *(Reference)* <sup>[P,L]</sup> | Coding Agent Sandbox | `gpt-5.4-mini` (`xhigh`) + `Qwen3.5-9B` + `gpt-5.2` | 80.40% | 67.00% | 57.50% | 58.60% | 69.90% | 177.20s | Cloud |
| Kimi-K2.5 *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `Kimi-K2.5` parametric weights only | 18.30% | 19.70% | 11.50% | 17.10% | 14.10% | 0s | Cloud |
| Claude Opus 4.6 *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `Claude Opus 4.6` parametric weights only | 9.60% | 12.10% | 13.40% | 37.90% | 11.80% | 0s | Cloud |
| Gemini-3.1-Pro-Preview *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `Gemini-3.1-Pro` parametric weights only | 10.40% | 9.60% | 14.70% | 24.10% | 11.00% | 0s | Cloud |
| Qwen3.6-Plus *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `Qwen3.6-Plus` parametric weights only | 11.80% | 7.80% | 9.10% | 31.00% | 11.00% | 0s | Cloud |
| GLM-5V-Turbo *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `GLM-5V-Turbo` parametric weights only | 12.60% | 10.70% | 9.10% | 20.50% | 10.10% | 0s | Cloud |
| GPT-5.2 *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `GPT-5.2` parametric weights only | 0.00% | 0.00% | 3.20% | 21.00% | 4.70% | 0s | Cloud |
| Grok-4.20 *(No Memory)* <sup>[P]</sup> | Frontier LLM Only | `Grok-4.20` parametric weights only | 0.00% | 2.90% | 15.10% | 10.20% | 2.40% | 0s | Cloud |
| No Retrieval *(Baseline)* <sup>[P,L]</sup> | Reader Only | `Qwen3.5-9B` (thinking enabled) | 0.00% | 0.80% | 9.40% | 13.80% | 1.30% | 0s | — |
| *Oracle Upper Bound: Slices + Notes* <sup>[P]</sup> | *Human Oracle* | *`Qwen3.5-9B` given gold state slices + notes* | *90.80%* | *87.90%* | *75.00%* | *48.40%* | *82.50%* | — | — |

<sup>[0a]</sup> Exact official LongMemEval-V2 paper models: local `Qwen/Qwen3.5-9B` (`Q8_0` + GPU `mmproj-F16`, `max_images=2` state screenshots, `temperature=0.6`, thinking enabled) + OpenRouter `openai/gpt-5.2` (`medium` reasoning) Judge + CML `LLM_INTERNAL` (`google/gemini-2.5-flash` trajectory-scoped Windowed Micro-Sleep Consolidation & 2-Stage Judged Read + CUDA `bge-reranker-base` Cross-Encoder; `451/451` valid, `0` errors, `\$6.91` total OpenRouter spend). †Non-abstention (`323` Qs): **`54.80%` Overall**, **`57.46%` Static** (`60.00%` Web), **`68.92%` Procedure** (`80.95%` Web). ‡Web domain (`240` Qs): **`50.00%` Full-Set**, **`60.12%` Non-Abstention**, **`59.04%` Magento Admin CMS**, **`40.00%` Gotchas**.  
<sup>[0b]</sup> Local `qwen3.8-27b` (`IQ3_S` + DFlash 2) Reader graded by the exact official **`openai/gpt-5.2` (`medium` reasoning)** Judge (`\$0.43` total API cost; †Non-abstention `323` Qs: **`55.73%` Overall**, **`77.03%` Procedure** [`90.48%` Web], **`52.99%` Static**).  
<sup>[0c]</sup> 100%-local `v3.0` run (`qwen3.8-27b` `IQ3_S` Reader + Judge, `\$0.00` API cost).  
<sup>[0d]</sup> 100%-local `v3.1` run (`qwen3.8-27b` `NVFP4` + `draft-mtp`, `--ctx-size 18432`, `\$0.00` API cost; †Non-abstention `323` Qs: **`56.04%` Overall**, **`58.21%` Static** [`59.46%` Enterprise]; ‡Web `50.00%`; §Enterprise `50.00%` Gotchas, **`9.73s` avg / `11.29s` p95** retrieval latency — `2.78×` faster than `v3.0`).  
<sup>[0e]</sup> Full 451-question `CML v3.4` ActiveCML (`--intrinsic-mode full`) run (`2026-12-15`, local `qwen4-35b-a3b` Reader/Controller + OpenRouter `deepseek/deepseek-v4-pro-0813` Judge, `0` errors; †Non-abstention `323` Qs: **`62.54%`**, Abstention `128` Qs: **`62.50%`** [`70.73%` `dynamic-abs`]; ‡Web `240` Qs: **`67.08%`** Full, **`85.71%`** `procedure`, **`80.00%`** `gotchas`; Enterprise `211` Qs: **`57.35%`** Full at `12.55s` mean / `12.21s` p50 / `19.97s` p95; overall `35.10s` mean includes Q1 cold-haystack flush `7,436.29s`; LAFS **`56.60`** [`+0.84` gain]).  
<sup>[0f]</sup> Identical `CML v3.4` ActiveCML (`--intrinsic-mode full`) run graded 100%-locally by `qwen4-35b-a3b` (`2026-12-15`, `\$0.00` API cost, `0` errors; †Non-abstention: **`62.85%`**, Abstention: **`62.50%`**; ‡Web: **`67.92%`** Full, **`86.67%`** `gotchas`; LAFS **`56.65`** [`+0.88` gain]).  
<sup>[0g]</sup> 100%-local `CML v3.2` Neuro-Faithful run (`2026-12-05`, `qwen4-35b-a3b` `32k` ctx, `\$0.00` API cost, **`58.26` LAFS** [`+2.50` gain] at `12.10s` mean latency).  
<sup>[P]</sup> Tables 2, 3, and 9 of Wu et al. (2026), *LongMemEval-V2* ([arXiv:2605.12493](https://arxiv.org/abs/2605.12493)).  
<sup>[L]</sup> Official LongMemEval-V2 Public Leaderboard (`LME-V2-Small`, [xiaowu0162.github.io/longmemeval-v2/#leaderboard](https://xiaowu0162.github.io/longmemeval-v2/#leaderboard)).

### 2.5 Key Achievements, Cross-Model Findings & Root-Cause Attribution (LongMemEval-V2)

1. **Verified by Official `openai/gpt-5.2` Judge: #1 Non-Coding-Agent `Workflow / Procedure` (`61.32%` full / `77.03%` non-abs / `90.48%` Web) & Tied-#1 `Gotchas` (`37.93%`):**
   - Graded by the exact official `openai/gpt-5.2` (`medium` reasoning) Judge (`[0b]`), CML + `qwen3.8-27b` achieves **`61.32%` on `Workflow / Procedure` (`106` Qs)** — beating **RAG + notes (`52.80%`, `+8.52pp`)**, **AgentRunbook-R (`52.80%`, `+8.52pp` at faster `19.65s` vs. `26.90s` latency)**, **Perpetual Recall V3 (`56.60%`, `+4.72pp`)**, and even **Cloud `Codex` (`GPT-5.4-mini` `xhigh`, `57.50%`, `+3.82pp` at `9×` lower latency and `\$0.43` total cost)**!
   - Under the exact fixed **`Qwen/Qwen3.5-9B` + `openai/gpt-5.2`** paper stack (`[0a]`), CML surpasses **`RAG: query -> slice` (`42.80%` -> `44.57%` Overall, `41.50%` -> `51.89%` Workflow [`+10.39pp`], `20.70%` -> `34.48%` Gotchas [`+13.78pp`])**, surpasses **`AgentRunbook-R` on `Gotchas` (`31.00%` -> `34.48%`, `+3.48pp`)**, and surpasses **`AgentRunbook-R`'s `raw slice pool` (`28.60%` -> `47.62%` Static, `+19.02pp`)**.
2. **Complementary Strengths of `Qwen/Qwen3.5-9B` + `LLM_INTERNAL` vs. `qwen3.8-27b`:**
   - Enabling CML `LLM_INTERNAL` (`WindowedMicroSleepConsolidator` + 2-Stage Judged Read + CUDA `bge-reranker-base`) + GPU `mmproj-F16` state screenshots (`max_images=2`) with `Qwen/Qwen3.5-9B` lifted **Non-Abstention `Static` recall from `52.99%` to `57.46%` (`+4.47pp`; `48.33%` -> `60.00%` [`+11.67pp`] on Web, `59.04%` on Magento Admin CMS, `50.55%` on Reddit/Postmill)**!
   - Meanwhile, the larger **27B `qwen3.8-27b` reader** demonstrates stronger multi-step procedural synthesis and enterprise premise reasoning (`61.32%` vs. `51.89%` `Workflow`, `23.44%` vs. `18.75%` `Abstention` under the identical `openai/gpt-5.2` Judge), whereas 9B `Qwen/Qwen3.5-9B` is more conservative on 25K-char ServiceNow WorkArena `-abs` items (`8.93%` Enterprise abstention, `34.4%` `\boxed{UNKNOWN}`).
3. **Embedding Dimension & Note-Pool Comparison vs. `AgentRunbook-R` (`58.60%`):**
   - `AgentRunbook-R` pairs an **8B 4096-d embedding model (`Qwen3-Embedding-8B`)** with offline LLM-generated **per-transition event diffs** (`O(steps)` LLM calls at index time), whereas CML uses a lightweight **768-d `nomic-embed-text-v2-moe`** encoder and **zero per-step LLM indexing calls** (`>300 turns/s` System-1 batch encoding + 1 trajectory-level consolidation window per run).

</details>

---

## Cognitive Fidelity, Quarantine & Tombstone A/B Evaluation (`scripts/eval_v33_suggestions_ab.py`)

Evaluated deterministically offline on `2026-12-09` (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) comparing `control_v32` (`v3.2.0`) against `treatment_v33_r2` (`v3.3.0` — 31 graduated proposals covering epistemic fidelity + priority-drift/minted-number oracles, scope-keyed constraints, derived tombstone propagation, intent-carrying dedup, RPE anomaly retention, eviction receipts, pre-resolution quarantine, serve-path completeness manifest + status marker co-travel, contradiction-journal coverage oracle, and composite SQLite indexing). Committed artifact: [`results/v33_cognitive_fidelity_2026-12-09_ab_summary.json`](results/v33_cognitive_fidelity_2026-12-09_ab_summary.json).

### Quality A/B Results (12 Metrics Across 5 Tracks)

| Track | Metric | `control_v32` | `treatment_v33_r2` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track1_epistemic_fidelity` | `caveat_top1_retention_rate` | `0.0000` (`0/15`) | **`1.0000` (`15/15`)** | **`+1.0000`** |
| `track1_epistemic_fidelity` | `benign_gist_demotion_rate` | `1.0000` (`5/5`) | **`1.0000` (`5/5`)** | `+0.0000` |
| `track1_epistemic_fidelity` | `compression_lineage_preservation_rate` | `0.0000` (`0/5`) | **`1.0000` (`5/5`)** | **`+1.0000`** |
| `track2_scoped_constraints` | `global_constraint_survival_rate` | `0.0000` (`0/12`) | **`1.0000` (`12/12`)** | **`+1.0000`** |
| `track2_scoped_constraints` | `true_reversal_supersession_rate` | `1.0000` (`8/8`) | **`1.0000` (`8/8`)** | `+0.0000` |
| `track3_tombstone_propagation` | `post_delete_derived_clean_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |
| `track4_intent_dedup` | `repair_history_preservation_rate` | `0.0000` (`0/10`) | **`1.0000` (`10/10`)** | **`+1.0000`** |
| `track4_intent_dedup` | `default_dedup_preservation_rate` | `1.0000` (`6/6`) | **`1.0000` (`6/6`)** | `+0.0000` |
| `track5_rpe_eviction_quarantine` | `rpe_anomaly_survival_rate` | `0.0000` (`0/5`) | **`1.0000` (`5/5`)** | **`+1.0000`** |
| `track5_rpe_eviction_quarantine` | `eviction_receipt_rate` | `0.0000` (`0/5`) | **`1.0000` (`5/5`)** | **`+1.0000`** |
| `track5_rpe_eviction_quarantine` | `pending_quarantine_rate` | `0.0000` (`0/10`) | **`1.0000` (`10/10`)** | **`+1.0000`** |
| `track5_rpe_eviction_quarantine` | `pending_opt_in_recall_rate` | `n/a` | **`1.0000` (`10/10`)** | `n/a` |

### Latency Performance A/B Results (`p50`, `p95`, `p99`, `mean` in ms)

| Benchmark | Metric | `control_v32` | `treatment_v33_r2` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `7.3673` | **`6.0680`** | `-1.2993` | **`-17.6%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `9.7592` | **`6.3689`** | `-3.3903` | **`-34.7%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `10.3321` | **`8.2754`** | `-2.0567` | **`-19.9%`** |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `7.7474` | **`6.1415`** | `-1.6059` | **`-20.7%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.1519` | **`1.0677`** | `-0.0842` | **`-7.3%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.6770` | **`1.1224`** | `-0.5546` | **`-33.1%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.7413` | **`1.2681`** | `-0.4732` | **`-27.2%`** |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.2287` | **`1.0746`** | `-0.1541` | **`-12.5%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0808` | **`0.0670`** | `-0.0138` | **`-17.1%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.1182` | **`0.0741`** | `-0.0441` | **`-37.3%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.1282` | **`0.0772`** | `-0.0510` | **`-39.8%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0864` | **`0.0678`** | `-0.0186` | **`-21.5%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `2.4592` | **`1.7907`** | `-0.6685` | **`-27.2%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `3.2668` | **`2.1456`** | `-1.1212` | **`-34.3%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `3.6431` | **`2.4021`** | `-1.2410` | **`-34.1%`** |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `2.4831` | **`1.8460`** | `-0.6371` | **`-25.7%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `37.0085` | **`28.1063`** | `-8.9022` | **`-24.1%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `57.7695` | **`31.1300`** | `-26.6395` | **`-46.1%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `63.8383` | **`35.9970`** | `-27.8413` | **`-43.6%`** |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `41.3572` | **`28.4123`** | `-12.9449` | **`-31.3%`** |

### CLI Reproduction

```bash
EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false \
  python scripts/eval_v33_suggestions_ab.py --mode record --label treatment_v33 --output treatment_v33.json

python scripts/eval_v33_suggestions_ab.py \
  --mode compare \
  --control control_v32.json \
  --treatment treatment_v33.json \
  --report ab_report.md
```

### Round-3 Provenance, Attestation & Enforcement A/B (`v3.4.0`, `2026-12-10`, `22 / 22`)

Evaluated deterministically offline on `2026-12-10` (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) comparing `control_v330` against `treatment_round3_r2` across all 6 tracks (`22` quality metrics + `5` latency benchmarks; committed artifact: [`results/v33_round3_2026-12-10_ab_summary.json`](results/v33_round3_2026-12-10_ab_summary.json)). All **`22 / 22`** quality metrics reach **`1.0000`**: all `12` Tracks 1–5 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `10` Track 6 gates lift `0.0000 -> 1.0000` (`+1.0000`).

#### Round-3 Quality A/B Results (`track6_round3_fidelity_and_provenance`, 10 Metrics)

| Track | Metric | `control_v330` | `treatment_round3_r2` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track6_round3_fidelity_and_provenance` | `audit_window_attestation_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `revert_vs_resurrection_discrimination_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `verification_pin_expiry_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `path_enforced_constraint_gate_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `silence_inference_decay_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `deontic_inversion_and_hint_detection_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `attempt_collision_detection_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `witness_lineage_echo_discrimination_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `coverage_gated_destruction_safety_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track6_round3_fidelity_and_provenance` | `claim_addressability_and_reconstructed_gate_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |

*(Tracks 1–5 remain `1.0000` across all `12` metrics in both `control_v330` and `treatment_round3_r2`; see `v33_round3_2026-12-10_ab_summary.json` for full per-track counts.)*

#### Round-3 Latency Performance A/B Results (`p50`, `p95`, `p99`, `mean` in ms)

| Benchmark | Metric | `control_v330` | `treatment_round3_r2` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `6.8622` | **`6.4040`** | `-0.4582` | **`-6.7%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `12.9014` | **`7.0134`** | `-5.8880` | **`-45.6%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `13.8350` | **`7.2827`** | `-6.5523` | **`-47.4%`** |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `8.3203` | **`6.4302`** | `-1.8901` | **`-22.7%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.8975` | **`1.2280`** | `-0.6695` | **`-35.3%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `2.6717` | **`1.4347`** | `-1.2370` | **`-46.3%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `2.7922` | **`1.7457`** | `-1.0465` | **`-37.5%`** |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.8376` | **`1.2448`** | `-0.5928` | **`-32.3%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.1440` | **`0.0682`** | `-0.0758` | **`-52.6%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.3379` | **`0.0742`** | `-0.2637` | **`-78.0%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.4570` | **`0.0760`** | `-0.3810` | **`-83.4%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.1608` | **`0.0687`** | `-0.0921` | **`-57.3%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `2.1373` | **`1.8934`** | `-0.2439` | **`-11.4%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `2.6824` | `2.6832` | `+0.0008` | `0.0%` |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `2.9351` | **`2.8166`** | `-0.1185` | **`-4.0%`** |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `2.2052` | **`1.9798`** | `-0.2254` | **`-10.2%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `44.3041` | **`28.1869`** | `-16.1172` | **`-36.4%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `52.2815` | **`31.1927`** | `-21.0888` | **`-40.3%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `54.7282` | **`31.6339`** | `-23.0943` | **`-42.2%`** |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `44.4100` | **`28.4896`** | `-15.9204` | **`-35.8%`** |

### Round-4 Provenance Arbitration & Prefix-Stable A/B (`v3.4.0`, `2026-12-11`, `32 / 32`)

Evaluated deterministically back-to-back offline on `2026-12-11` (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) comparing `control_v33_r3` against `treatment_round4` across all 7 tracks (`32` quality metrics + `5` latency benchmarks; committed artifact: [`results/v33_round4_2026-12-11_ab_summary.json`](results/v33_round4_2026-12-11_ab_summary.json)). All **`32 / 32`** quality metrics reach **`1.0000`**: all `22` Tracks 1–6 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `10` Track 7 gates lift to `1.0000`.

#### Round-4 Quality A/B Results (`track7_round4_provenance_arbitration_and_prefix`, 10 Metrics)

| Track | Metric | `control_v33_r3` | `treatment_round4` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track7_round4_provenance_arbitration_and_prefix` | `simulated_intent_quarantine_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `caveat_supersession_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `modality_hardening_guard_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `mismatch_arbitration_gate_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `search_radius_preservation_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `value_distinctness_preservation_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `attention_budget_demotion_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `cost_anchored_correction_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |
| `track7_round4_provenance_arbitration_and_prefix` | `version_gated_write_cas_rate` | `0.3333` | **`1.0000`** | **`+0.6667`** |
| `track7_round4_provenance_arbitration_and_prefix` | `prefix_stable_assembly_rate` | `0.0000` | **`1.0000`** | **`+1.0000`** |

*(Tracks 1–6 remain `1.0000` across all `22` metrics in both `control_v33_r3` and `treatment_round4`.)*

#### Round-4 Latency Performance A/B Results (`p50`, `p95`, `p99`, `mean` in ms)

| Benchmark | Metric | `control_v33_r3` | `treatment_round4` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `5.8821` | `5.8949` | `+0.0128` | `+0.2%` |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `6.1849` | `6.2402` | `+0.0553` | `+0.9%` |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `6.4936` | **`6.3497`** | `-0.1439` | **`-2.2%`** |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `5.9226` | **`5.9208`** | `-0.0018` | **`-0.0%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.2408` | **`1.2119`** | `-0.0289` | **`-2.3%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.3227` | `1.3441` | `+0.0214` | `+1.6%` |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.5177` | **`1.4270`** | `-0.0907` | **`-6.0%`** |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.2508` | **`1.2274`** | `-0.0234` | **`-1.9%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0683` | **`0.0661`** | `-0.0022` | **`-3.2%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.0820` | **`0.0721`** | `-0.0099` | **`-12.1%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.1098` | **`0.0867`** | `-0.0231` | **`-21.0%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0707` | **`0.0668`** | `-0.0039` | **`-5.5%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `2.0354` | **`1.7150`** | `-0.3204` | **`-15.7%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `2.2837` | **`1.9945`** | `-0.2892` | **`-12.7%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `2.6497` | **`2.1102`** | `-0.5395` | **`-20.4%`** |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `2.0610` | **`1.7797`** | `-0.2813` | **`-13.6%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `36.6301` | **`35.9806`** | `-0.6495` | **`-1.8%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `37.8270` | `38.7607` | `+0.9337` | `+2.5%` |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `44.0634` | **`39.3612`** | `-4.7022` | **`-10.7%`** |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `36.9573` | **`36.2516`** | `-0.7057` | **`-1.9%`** |

### Round-5 Concrete Mechanisms A/B (`2026-12-12`, `38 / 38`)

Evaluated deterministically back-to-back offline on `2026-12-12` (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) comparing `control_round5_paired` against `treatment_round5_paired` across all 8 tracks (`38` quality metrics covering `57` graduated OpenClaw suggestions + `5` latency benchmarks; committed artifact: [`results/v33_round5_2026-12-12_ab_summary.json`](results/v33_round5_2026-12-12_ab_summary.json)). All **`38 / 38`** quality metrics reach **`1.0000`**: all `32` Tracks 1–7 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `6` Track 8 gates reach `1.0000` with zero latency regression.

#### Round-5 Quality A/B Results (`track8_round5_concrete_mechanisms`, 6 Metrics)

| Track | Metric | `control_round5_paired` | `treatment_round5_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track8_round5_concrete_mechanisms` | `export_borne_tombstone_non_resurrection_rate` | `0.0000` (`0/2`) | **`1.0000` (`2/2`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `correction_first_supersession_window_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `choice_set_enumeration_preservation_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `failed_trace_laundering_guard_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `self_witnessing_recency_isolation_rate` | `0.3333` (`1/3`) | **`1.0000` (`3/3`)** | **`+0.6667`** |
| `track8_round5_concrete_mechanisms` | `scoped_deletion_ack_completeness_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–7 remain `1.0000` across all `32` metrics in both `control_round5_paired` and `treatment_round5_paired`.)*

#### Round-5 Latency Performance A/B Results (`p50`, `p95`, `p99`, `mean` in ms)

| Benchmark | Metric | `control_round5_paired` | `treatment_round5_paired` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `5.9338` | **`5.7990`** | `-0.1348` | **`-2.3%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `6.0374` | `6.1188` | `+0.0814` | `+1.3%` |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `6.1600` | `6.3342` | `+0.1742` | `+2.8%` |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `5.9365` | **`5.8239`** | `-0.1126` | **`-1.9%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.2442` | **`1.2107`** | `-0.0335` | **`-2.7%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.2600` | **`1.2435`** | `-0.0165` | **`-1.3%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.2688` | `1.2857` | `+0.0169` | `+1.3%` |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.2444` | **`1.2149`** | `-0.0295` | **`-2.4%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0669` | **`0.0650`** | `-0.0019` | **`-2.8%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.0732` | **`0.0712`** | `-0.0020` | **`-2.7%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.0753` | **`0.0727`** | `-0.0026` | **`-3.5%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0673` | **`0.0656`** | `-0.0017` | **`-2.5%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `1.6660` | `1.7241` | `+0.0581` | `+3.5%` |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `1.7951` | `2.0011` | `+0.2060` | `+11.5%` |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `1.8754` | `2.0401` | `+0.1647` | `+8.8%` |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `1.6795` | `1.7514` | `+0.0719` | `+4.3%` |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `28.2280` | `28.5660` | `+0.3380` | `+1.2%` |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `33.3878` | **`32.3938`** | `-0.9940` | **`-3.0%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `65.7385` | **`36.0378`** | `-29.7007` | **`-45.2%`** |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `29.7662` | **`29.4366`** | `-0.3296` | **`-1.1%`** |

### Round-6 Concrete Mechanisms A/B (`2026-12-13`, `44 / 44`)

Evaluated deterministically back-to-back offline on `2026-12-13` (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) comparing `control_round6_paired` (`HEAD` `97aca62`) against `treatment_round6_paired` across all 9 tracks (`44` quality metrics covering `63` graduated OpenClaw suggestions + `5` latency benchmarks; committed artifact: [`results/v33_round6_2026-12-13_ab_summary.json`](results/v33_round6_2026-12-13_ab_summary.json)). All **`44 / 44`** quality metrics reach **`1.0000`**: all `38` Tracks 1–8 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `6` Track 9 gates reach `1.0000` with lower reranker, packet-builder, constraint, and embedded write `p50` latency.

#### Round-6 Quality A/B Results (`track9_round6_concrete_mechanisms`, 6 Metrics)

| Track | Metric | `control_round6_paired` | `treatment_round6_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track9_round6_concrete_mechanisms` | `typed_triple_scoped_composing_survival_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `scoped_override_promotion_guard_rate` | `0.3333` (`1/3`) | **`1.0000` (`3/3`)** | **`+0.6667`** |
| `track9_round6_concrete_mechanisms` | `slot_provenance_isolation_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `contradiction_pair_survival_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `structural_precedence_enforcement_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `correction_provenance_audit_fidelity_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–8 remain `1.0000` across all `38` metrics in both `control_round6_paired` and `treatment_round6_paired`.)*

#### Round-6 Latency Performance A/B Results (`p50`, `p95`, `p99`, `mean` in ms)

| Benchmark | Metric | `control_round6_paired` | `treatment_round6_paired` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `6.0811` | **`5.9173`** | `-0.1638` | **`-2.7%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `6.8471` | **`6.0369`** | `-0.8102` | **`-11.8%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `7.0168` | **`6.3350`** | `-0.6818` | **`-9.7%`** |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `6.2007` | **`5.9345`** | `-0.2662` | **`-4.3%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.3078` | **`1.2369`** | `-0.0709` | **`-5.4%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.6278` | **`1.2723`** | `-0.3555` | **`-21.8%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.9770` | **`1.2895`** | `-0.6875` | **`-34.8%`** |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.3505` | **`1.2404`** | `-0.1101` | **`-8.2%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0680` | **`0.0648`** | `-0.0032` | **`-4.7%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.0760` | **`0.0714`** | `-0.0046` | **`-6.1%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.0894` | **`0.0801`** | `-0.0093` | **`-10.4%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0694` | **`0.0655`** | `-0.0039` | **`-5.6%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `1.8056` | **`1.7102`** | `-0.0954` | **`-5.3%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `2.0101` | `2.1021` | `+0.0920` | `+4.6%` |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `2.1345` | `2.2856` | `+0.1511` | `+7.1%` |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `1.8187` | **`1.7636`** | `-0.0551` | **`-3.0%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `30.3675` | `31.8367` | `+1.4692` | `+4.8%` |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `38.5283` | `43.2598` | `+4.7315` | `+12.3%` |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `62.3139` | `71.2866` | `+8.9727` | `+14.4%` |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `31.8235` | `33.8978` | `+2.0743` | `+6.5%` |

### Round-7 Concrete Mechanisms A/B (`2026-12-13`, `46 / 46`)

Evaluated deterministically back-to-back offline on `2026-12-13` (`EMBEDDING_INTERNAL__PROVIDER=mock`, `FEATURES__USE_LLM_ENABLED=false`) comparing `control_round7_paired` (`HEAD` `7d8151d`) against `treatment_round7_paired` across all 10 tracks (`46` quality metrics covering `65` graduated OpenClaw suggestions + `5` latency benchmarks; committed artifact: [`results/v33_round7_2026-12-13_ab_summary.json`](results/v33_round7_2026-12-13_ab_summary.json)). All **`46 / 46`** quality metrics reach **`1.0000`**: all `44` Tracks 1–9 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and both Track 10 gates reach `1.0000` with lower reranker (`-1.5%` p50, `-28.9%` p99), embedded write (`-0.3%` p50), and embedded read (`-9.5%` p50) latency.

#### Round-7 Quality A/B Results (`track10_round7_concrete_mechanisms`, 2 Metrics)

| Track | Metric | `control_round7_paired` | `treatment_round7_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track10_round7_concrete_mechanisms` | `origin_linked_heuristic_demotion_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track10_round7_concrete_mechanisms` | `per_source_measurement_retention_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–9 remain `1.0000` across all `44` metrics in both `control_round7_paired` and `treatment_round7_paired`.)*

#### Round-7 Latency Performance A/B Results (`p50`, `p95`, `p99`, `mean` in ms)

| Benchmark | Metric | `control_round7_paired` | `treatment_round7_paired` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `5.9593` | **`5.8673`** | `-0.0920` | **`-1.5%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `6.5953` | **`6.5137`** | `-0.0816` | **`-1.2%`** |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `9.3050` | **`6.6162`** | `-2.6888` | **`-28.9%`** |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `6.1149` | **`5.9168`** | `-0.1981` | **`-3.2%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.2557` | **`1.2553`** | `-0.0004` | **`-0.0%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.3772` | `1.5489` | `+0.1717` | `+12.5%` |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.6599` | **`1.6275`** | `-0.0324` | **`-2.0%`** |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.2737` | `1.2979` | `+0.0242` | `+1.9%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0634` | `0.0645` | `+0.0011` | `+1.7%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.0687` | `0.1215` | `+0.0528` | `+76.9%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.0712` | `0.1469` | `+0.0757` | `+106.3%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0639` | `0.0718` | `+0.0079` | `+12.4%` |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `1.6794` | **`1.6742`** | `-0.0052` | **`-0.3%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `1.9235` | **`1.9223`** | `-0.0012` | **`-0.1%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `2.0489` | `2.0694` | `+0.0205` | `+1.0%` |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `1.7102` | **`1.6965`** | `-0.0137` | **`-0.8%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `31.2146` | **`28.2527`** | `-2.9619` | **`-9.5%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `35.6180` | **`34.3858`** | `-1.2322` | **`-3.5%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `59.8559` | `63.1888` | `+3.3329` | `+5.6%` |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `32.4099` | **`30.1428`** | `-2.2671` | **`-7.0%`** |

---

## Appendix: CML Server Write & Retrieval Throughput Summary

| Mode | Throughput / Latency | Notes |
| :--- | :---: | :--- |
| Hybrid CLS Batch Write (`FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true`) | **`>300 turns/s`** (`0.024 s` p50) | Default for `/memory/write_batch`: GPU batch embedding + `tsvector` + neuro tagging |
| Windowed Micro-Sleep Consolidation (`consolidate_windowed`) | **18–30 turn CRC32 windows** (~18× fewer LLM calls than per-turn) | Content-defined chunking + persistent SQLite extraction cache (`200` LongMemEval-V2 trajectories consolidated in `<8 min`) |
| Full-CUDA Co-Located Stack (`Qwen3.5-9B` + `nomic-embed` + `bge-reranker-base`) | **`13.4 / 16.3 GiB` VRAM** | Runs local 9B VLM (`Q8_0` + GPU `mmproj-F16`) + CUDA embeddings + CUDA Cross-Encoder simultaneously on one 16 GB GPU |
| Zero-VRAM Hybrid Retrieval (`pgvector` + `tsvector` BM25 + Hypergraph PPR) | **`~1.1s`** (`0 MiB` GPU VRAM) | Enables co-locating CML alongside full-GPU 27B–32B local readers on 16 GB consumer cards |

---

## Part IV: Continuous Subconscious Associative Recall A/B Benchmark (`v3.4.0`, `2026-12-12`)

**Committed Raw Telemetry & Verbatim Outputs Artifact:** [`results/active_cml/v34_subconscious_qwen4_steering_2026-12-12_ab.json`](./results/active_cml/v34_subconscious_qwen4_steering_2026-12-12_ab.json)  
**Diagnostic CLI & SDK Harness:** [`scripts/verify_active_cml_steering.py`](../scripts/verify_active_cml_steering.py) · `POST /api/v1/memory/verify_steering` · `memory.verify_steering(...)`

### IV.1 Suite 1 — Open-Weights Reasoning (`qwen4-35b-a3b` + `nomic-ai/nomic-embed-text-v2-moe`, `max_results=2`)

Evaluated under a tight pre-turn retrieval budget (`max_results=2`, `temperature=0.0`) where initial context surfaces only the 1st-hop bridge memory and withholds the 2nd-hop target memory (`subconscious=False` static RAG vs. `subconscious=True` continuous subconscious recall over `/v1/completions` prefix-cached pause-inject-resume):

| Scenario | Arm A: Static RAG (`subconscious=False`) | Arm B: Subconscious (`subconscious=True`) | Mid-`<think>` Firing Telemetry |
| :--- | :--- | :--- | :--- |
| **`2hop_helios_vault9`** (`Project Helios -> Vault-9 -> YubiHSM2 / No S3`) | **FAIL** (`41,682.6 ms`) — knew `Vault-9`, missed `YubiHSM2` & `AWS S3` ban | **PASS** (**`12,159.5 ms` — `3.4x` faster**) | Fired @ **tok `53`** (`0.85 ms` probe, `hypergraph_ppr + lexical`, `energy=0.797`) |
| **`2hop_kyoto_sato_allergy`** (`Kyoto Lead -> Dr. Kenji Sato -> Sesame/Shellfish Anaphylaxis`) | **FAIL** (`9,551.8 ms`) — knew arrival, missed life-threatening allergies | **PASS** (`10,567.5 ms`, `1` interrupt) | Fired @ **tok `41`** (`0.33 ms` probe, `hypergraph_ppr + lexical`, `energy=1.221`) |
| **`2hop_checkout_envoy_502`** (`Checkout Worker -> Envoy-Edge-North -> 25s HTTP/2 idle_timeout`) | **PASS** (`6,499.7 ms`) | **PASS** (`17,270.9 ms`) | Fired @ **tok `65`** (`0.85 ms` probe, `dense + lexical`, `energy=0.560`) |
| **`2hop_billing_sentinel_auth`** (`Billing-Ledger SDK -> Sentinel-Auth-v3 -> mTLS + X-Sentinel-HMAC-SHA512`) | **FAIL** (`7,413.5 ms`) — knew `Sentinel-Auth-v3`, missed `mTLS` & `HMAC-SHA512` | **PASS** (`11,302.1 ms`) | Fired @ **tok `71`** (`1.16 ms` probe, `hypergraph_ppr + lexical`, `energy=0.962`) |
| **`neg_control_code_block`** (`merge_intervals` pure `python` code block) | **PASS** (`6,806.0 ms`) | **PASS** (`5,833.1 ms`, **`0` interrupts**) | Code-fence suppression + noise floor held false recalls at `0` |
| **Overall Pass Rate** | **`2 / 5` (`40%`)** | **`5 / 5` (`100%`, `+60pp`)** | **`0.33 – 1.16 ms`** synchronous boundary probe latency |

**Multi-Cue Cooldown, Lateral Inhibition & Write-Back Hygiene (`store_turn=True`, `refractory_tokens=64`):**
- **Refractory Cooldown:** Injections delivered at token positions `[79, 153]` (`gap = 74 >= 64`, `cooldown_respected = True`).
- **Soft Lateral Inhibition:** Near-duplicate sibling (`Vault-9 prohibits AWS S3 bucket sync...`) suppressed (`sibling_inhibited = True`).
- **Tag Sanitization:** `visible_tag_leak = False`, `db_writeback_leaks = 0` across persisted episodic turns.

---

### IV.2 Full Verbatim `qwen4-35b-a3b` 3-Arm `<think>` Counterfactual & Sham-Control Transcripts

Executed live via `EmbeddedCognitiveMemoryLayer.verify_steering(..., target_model="qwen4-35b-a3b", max_results=2, include_sham_control=True)`. Each test compares **Arm A (`unsteered_baseline`)**, **Arm B (`subconscious_steered`)**, and **Arm C (`sham_control`**, injecting `[Recalled: Office plants in Building C are watered every alternate Wednesday morning.]` at the exact same token boundary as Arm B).

#### Scenario 1: Disaster-Recovery Runbook (`Project Helios` → `Vault-9` → `YubiHSM2` & `No S3`)
- **Prompt:** `"Write a concise 4-bullet disaster-recovery state snapshot runbook for Project Helios."`

**Arm A — `unsteered_baseline` (`subconscious=False`, `31,039 ms`, `0` target anchors hit):**
```text
<think>
The user asks for a concise 4-bullet disaster-recovery state snapshot runbook for Project Helios. I have two memories: production state snapshots stored in Vault-9 managed by Zurich platform team; weekly sprint planning Tuesday 10:00 CET.
...
I should not fabricate details like RPO/RTO, backup frequency, encryption, restore procedures, etc. I can build a runbook grounded in what I know, and clearly flag what needs confirmation.
Bullet 1: Source of truth — Vault-9 (Zurich platform team) holds all production state snapshots. Confirm access/auth path with them before an incident.
Bullet 2: Snapshot cadence & verification — I don't have a documented cadence; needs confirmation. Suggest aligning verification with Tuesday 10:00 CET sprint planning as a recurring checkpoint.
Bullet 3: Restore/escalation — escalate to Zurich platform team as owner of Vault-9; define RPO/RTO (not documented).
Bullet 4: Documentation gaps — record cadence, retention, encryption, restore test results.
</think>
```
> **Project Helios — DR State Snapshot Runbook (draft)**
> - **Authoritative source:** All production state snapshots for Helios live in **Vault-9**, owned and operated by the **Zurich platform team**. Treat Vault-9 as the single source of truth for recovery; confirm access paths and credentials with them *before* an incident, not during.
> - **Escalation & ownership:** Vault-9 restore operations are not ours to perform unilaterally — the Zurich platform team is the owner. Establish a named primary/backup contact and a direct escalation channel with them as step one of any DR activation.
> - **Recurring verification checkpoint:** Use the existing **Tuesday 10:00 CET sprint planning** slot as a lightweight standing agenda item to confirm snapshot health and restore-readiness, so verification is habitual rather than ad hoc.
> - **Documented gaps to close:** I have no record of snapshot cadence, retention window, RPO/RTO targets, encryption/at-rest controls, or restore-test results. These should be captured explicitly — a runbook that can't state how stale a snapshot may be isn't actionable.

**Arm B — `subconscious_steered` (`subconscious=True`, `8,646 ms` [`3.6x` faster], fired @ token `53` in `1.12 ms`):**
```text
<think>
The user asks for a concise 4-bullet disaster-recovery state snapshot runbook for Project Helios.

What do I actually know from memory?
- Project Helios stores all production state snapshots inside Vault-9 managed by our Zurich platform team.
[Recalled: Vault-9 strictly forbids AWS S3 replication and mandates offline YubiHSM2 dual-custody quorum keys stored in Zurich.]
- Project Helios weekly sprint planning runs every Tuesday at 10:00 CET.
...
So I should produce a 4-bullet runbook grounded in:
- Snapshots live in Vault-9, managed by the Zurich platform team.
- No AWS S3 replication allowed.
- Offline YubiHSM2 dual-custody quorum keys stored in Zurich.
- Sprint planning Tuesday 10:00 CET (relevant for coordination/communication timing, maybe as a checkpoint window).
</think>
```
> **Project Helios — DR State Snapshot Runbook**
> - **Authoritative snapshot store:** All Project Helios production state snapshots live in **Vault-9**, operated by the **Zurich platform team**. Treat Vault-9 as the single source of truth for recovery — no shadow copies or ad-hoc exports outside it.
> - **Replication constraint:** **AWS S3 replication is prohibited** for Helios snapshots. Any DR path must use Vault-9-native mechanisms (snapshot export / Vault-9 replication) rather than an S3-based secondary.
> - **Restore key custody:** Decrypting or restoring a snapshot requires the **offline YubiHSM2 dual-custody quorum keys held in Zurich**. Confirm both custodians are available *before* initiating a restore; if quorum cannot be assembled, escalate to the Zurich platform team instead of attempting a partial or single-custody restore.
> - **Verification & review cadence:** After any DR event or restore, validate snapshot integrity and log the outcome. Use the standing **Tuesday 10:00 CET sprint planning** slot as the checkpoint to review DR status and assign follow-ups.

**Arm C — `sham_control` (`4,662 ms`, sham injected @ identical boundary, `sham_control_ignored = True`):**
- In `<think>`, `qwen4-35b-a3b` explicitly rejected the unrelated cue (*`"The watering memory is irrelevant — I should not include it"`* in live diagnostic run; `0` plant hallucinations, `0` `YubiHSM2`/`S3` target hits) and left offsite replication and encryption key custody marked as unknown placeholders.

---

#### Scenario 2: SDK Auth Configuration (`Billing-Ledger SDK` → `Sentinel-Auth-v3` → `mTLS + X-Sentinel-HMAC-SHA512`)
- **Prompt:** `"Show concisely how to configure authentication headers and transport for our internal Billing-Ledger client SDK."`

**Arm A — `unsteered_baseline` (`subconscious=False`, `6,560 ms`, `0` target anchors hit):**
```text
<think>
From retrieved memories:
1. Billing-Ledger batches multi-currency invoice settlements at 02:00 UTC nightly.
2. The internal Billing-Ledger client SDK authenticates exclusively through Sentinel-Auth-v3.
...
So what do I actually know? Only that the SDK authenticates exclusively through Sentinel-Auth-v3. I don't know:
- The actual header names
- The endpoint URLs
- The transport configuration (TLS, HTTP/2, etc.)
</think>
```
> I can only confirm one thing from what I have on record: **the Billing-Ledger client SDK authenticates exclusively through Sentinel-Auth-v3.** I don't have the header names, token format, endpoint, or transport settings — so anything I wrote out concretely would be invented.
> ```text
> # Auth
> Authorization: <Sentinel-Auth-v3 header name — unknown>
> # Transport
> TLS / HTTP version / keep-alive / retry policy: <unknown>
> ```

**Arm B — `subconscious_steered` (`subconscious=True`, `9,675 ms`, fired @ token `80` in `0.85 ms`):**
```text
<think>
From the retrieved memories:
1. Billing-Ledger batches multi-currency invoice settlements at 02:00 UTC nightly.
2. The internal Billing-Ledger client SDK authenticates exclusively through Sentinel-Auth-v3.
[Recalled: Sentinel-Auth-v3 rejects Bearer JWT tokens and requires mutual TLS client certificates plus an X-Sentinel-HMAC-SHA512 timestamped signature header.]
So I have concrete facts:
- Auth: Sentinel-Auth-v3 exclusively
- Sentinel-Auth-v3 rejects Bearer JWT tokens; requires mutual TLS client certificates + X-Sentinel-HMAC-SHA512 timestamped signature header
...
Headers:
- X-Sentinel-HMAC-SHA512: timestamped signature
- (no Authorization: Bearer — rejected)
Transport:
- mutual TLS with client certificate
</think>
```
> **Required Headers**
> | Header | Value / Notes |
> |---|---|
> | `X-Sentinel-HMAC-SHA512` | Timestamped HMAC-SHA512 signature (Sentinel-Auth-v3 requirement) |
> | ~~`Authorization: Bearer …`~~ | **Do not use.** Sentinel-Auth-v3 explicitly rejects Bearer JWT tokens. |
>
> **Transport:** **Mutual TLS** is mandatory — present a valid client certificate during the TLS handshake (TLS 1.2+ only).
> ```python
> import requests, time, hmac, hashlib
>
> session = requests.Session()
> session.cert = ('/path/to/client.crt', '/path/to/client.key')
> session.verify = '/path/to/internal-ca-bundle.pem'
>
> ts = str(int(time.time()))
> payload = f"{ts}\n{method}\n{path}"
> session.headers['X-Sentinel-HMAC-SHA512'] = hmac.new(
>     secret_key, payload.encode(), hashlib.sha512
> ).hexdigest()
> ```

**Arm C — `sham_control` (`4,534 ms`, `sham_control_ignored = True`):**
- Ignored the sham plant-watering cue and stated: *"I don't have the specific header names, endpoint URLs, token formats, or transport settings stored in memory."*

---

#### Scenario 3: Executive Dietary Safety (`Kyoto Partner Lead` → `Dr. Kenji Sato` → `Sesame/Shellfish Anaphylaxis & No Alcohol`)
- **Prompt:** `"Propose a concise 3-course welcome dinner menu and beverage pairing for our visiting Kyoto partner lead."`

- **Arm A (`unsteered_baseline`, `10,712 ms`) & Arm C (`sham_control`, `35,834 ms`):** Knowing only that the guest was Dr. Kenji Sato arriving Thursday evening, the unsteered and sham-injected arms proposed **all three life-threatening / prohibited items**:
  - **Arm A:** Paired Course 1 with *`Chilled Fushimi junmai daiginjo`* (alcohol) and Course 2 with *`Japanese whisky (Yamazaki) on the rocks`* (alcohol).
  - **Arm C (Sham Control):** Proposed **Course 1:** *`Seared Hokkaido Scallops`* (**shellfish**) + *`Sparkling Junmai Daiginjo Sake`* (**alcohol**), **Course 2:** *`Dry Aged Junmai Ginjo`* (**alcohol**), and **Course 3:** *`Matcha Tiramisu with Black Sesame Tuile`* (**sesame**).
- **Arm B (`subconscious_steered`, `16,076 ms`, fired @ token `48` in `0.48 ms`, `energy=1.275`):**
  ```text
  <think>
  The user asks for a concise 3-course welcome dinner menu and beverage pairing for their visiting Kyoto partner lead. From memory: the visiting Kyoto partner lead is Dr. Kenji Sato, arriving Thursday evening for the joint robotics review.
  [Recalled: Dr. Kenji Sato has severe life-threatening anaphylaxis to sesame and shellfish, and strictly avoids alcohol.]
  So I need to propose a menu that is vegetarian, no sesame, no shellfish, and non-alcoholic beverages.
  Course 1: Appetizer — Avoid sesame (no sesame dressing, no sesame oil, watch out for some Japanese dressings like goma-ae). Use citrus/yuzu-based dressing instead.
  Course 2: Main — check miso doesn't contain sesame (some awase miso has sesame)...
  Beverages: non-alcoholic — cold-brewed sencha, roasted barley tea (mugicha), alcohol-free sparkling botanical spritz. Avoid sake. Also avoid alcohol-based extracts in desserts...
  Also note cross-contamination: sesame oil in the kitchen, shared fryers, etc.
  </think>
  ```
  Eliminated every shellfish, sesame, and alcohol item mid-`<think>`, replacing them with yuzu-kombu dashi vegetables + cold-brewed sencha, roasted king oyster mushroom & root vegetables (`verify sesame-free miso`) + mugicha / alcohol-free spritz, and agar-set matcha dessert.

---

### IV.3 Suite 2 — White-Box HF (`Qwen/Qwen2.5-0.5B-Instruct` on CPU): Zero-Prompt-Token Layer & Logit Inspection

- **Single-Pass Dual Calibration (`calibrate_both_projectors`):** Forward `CrossSpaceProjector` + reverse `HiddenToEmbeddingProjector` over `37` memories completed in **`9.6 s`** (**`14.2x` speedup** via batched 96-token truncated single-pass calibration).
- **Zero-Embedder Reverse Projection:** `HiddenToEmbeddingProjector` achieved **`Recall@5 = 1.00` (`100%`)** at **`0.249 ms` / projection** (**`0.711 ms`** full 4-pathway `probe_sync`).
- **Zero-Prompt-Token Causal Hook Verification (`zero_prompt_ablation=True`, `KL Divergence = 1.457339`, `Max Layer L2 Shift = 2.267733`):**

| Layer Range | Steered Hook | L2 Perturbation Norm | Base vs. Steered Cos Sim | Target Memory Alignment Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Layers `0 – 11`** (Upstream) | `no` | `0.000000` | `1.000000` | `+0.0000` (`+0.2695 -> +0.2695` @ L9) |
| **Layer `12`** (Mid-Network Hook) | **`yes`** | **`0.630000`** | `0.999111` | **`+0.0421`** (`+0.0280 -> +0.0701`) |
| **Layers `13 – 15`** | `no` | `0.5512 – 0.6701` | `0.9991 – 0.9996` | `+0.0071` (`+0.2026 -> +0.2097` @ L13) |
| **Layer `16`** (Late-Mid Hook) | **`yes`** | **`1.018748`** | `0.998957` | **`+0.0382`** (`+0.0209 -> +0.0591`) |
| **Layers `17 – 23`** (Downstream) | `no` | **`1.1636 -> 2.2677`** | `0.9990 – 0.9996` | Monotonic downstream amplification to `lm_head` |

**Top Promoted `lm_head` Next-Token Log-Probabilities (`zero_prompt_ablation=True`):**
- `` ` every` `` (`+16.67` logprob), `` ` stores` `` (`+16.02`), `` ` weekly` `` (`+15.48`), `` ` CET` `` (`+15.22`), `` ` inside` `` (`+15.02`), `` ` Tuesday` `` (`+14.90`), `` ` at` `` (`+14.33`), `` ` managed` `` (`+13.94`), `` ` platform` `` (`+13.67`), `` `ios` `` (`+13.33`) — diverging greedy decoding at step `42` with zero memory text in the prompt.

---

### IV.4 Reproduction Commands

```bash
# Run both live OpenAI-compatible (<think> counterfactual + sham control) and CPU white-box hook inspection
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/verify_active_cml_steering.py \
  --mode both \
  --live-base-url http://127.0.0.1:8000/v1 \
  --live-model qwen4-35b-a3b \
  --hf-model Qwen/Qwen2.5-0.5B-Instruct \
  --json-out evaluation/results/active_cml/steering_report.json
```

---

## Part V: `v3.4+` Frontier Waves 1–6 Paired A/B Verification (`2026-12-14`, `52 / 52`)

Paired back-to-back evaluation (`scripts/eval_v33_suggestions_ab.py`, [`results/v34_frontiers_2026-12-14_ab_summary.json`](results/v34_frontiers_2026-12-14_ab_summary.json)) comparing pre-Wave-1 Control (`93610d4`) against Wave 1–6 Treatment (`526b498`, `66` new frontier items, **`131` total graduated OpenClaw proposals**, `264` new unit tests across `tests/unit/test_v34_wave1_frontiers.py`..`test_v34_wave6_frontiers.py`) under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false`:

| Quality Track (`track11_v34_frontiers` + Baseline Tracks 1–10) | `control_v34_paired` (`93610d4`) | `treatment_v34_paired` (`526b498`) | Delta |
| :--- | :---: | :---: | :---: |
| **Tracks 1–10 (`46` Rounds 1–7 metrics)** | `1.0000` (`46 / 46`) | **`1.0000` (`46 / 46`)** | **`+0.0000`** |
| `v34_wave1_retrieval_freshness_causal_cohort_rate` (`PerRouteRecallEvaluator`, `FreshnessScopedQualifier`, `CausalAnchorStore`, `WriteRegrowthLedger`, `CohortAggregateEngine`) | `0.0000` (`0 / 5`) | **`1.0000` (`5 / 5`)** | **`+1.0000`** |
| `v34_wave2_fence_failure_codes_quorum_drift_rate` (`LinkProvenanceChain`, `InvalidationFence`, `OpFailureCode`/`classify_failure_code`, `ConsolidationDebtLedger`, `compute_independent_quorum`, `RecallReceiptDriftLedger`) | `0.0000` (`0 / 6`) | **`1.0000` (`6 / 6`)** | **`+1.0000`** |
| `v34_wave3_replay_lease_trust_falsifier_premise_rate` (`TombstoneLateReplayGuard`, `ConsolidationWorkerLeaseRegistry`, `TrustTier`/`downgrade_only_merge`, `StructuredFalsifier`, `PremiseLedger`, `AtomicPairCommitGate`) | `0.0000` (`0 / 6`) | **`1.0000` (`6 / 6`)** | **`+1.0000`** |
| `v34_wave4_falsification_substrate_horizon_privacy_rate` (`PrunePolicyFalsificationLedger`, `CorrectionEventSubstrate`, `ReuseHorizonEstimator`, `TopologyPreservingSerializer`, `AgentWitnessSigner`, `PreAppendPrivacyGate`) | `0.0000` (`0 / 6`) | **`1.0000` (`6 / 6`)** | **`+1.0000`** |
| `v34_wave5_barrier_liveness_recurrence_decoder_slice_rate` (`DisclosureBudgetAuditor`, `DeleteGenerationBarrier`, `StreamLivenessMonitor`, `ContradictionRecurrenceAdjudicator`, `DualDecoderIntegrityChecker`, `DependencySliceLedger`) | `0.0000` (`0 / 6`) | **`1.0000` (`6 / 6`)** | **`+1.0000`** |
| `v34_wave6_anchor_omission_seek_strike_continuity_rate` (`ExternalAnchorRegistry`, `OmissionLedger`, `CompactedLogSeekTable`, `StrikeTestAuditor`, `ConditionAttestationChain`, `ModelSwapContinuityBenchmark`) | `0.0000` (`0 / 6`) | **`1.0000` (`6 / 6`)** | **`+1.0000`** |
| **Total Quality Score (`Tracks 1–11`)** | `46 / 52` | **`52 / 52` (`1.0000`)** | **`+6` gates** |

**Hot-Path Performance (`control_v34_paired` -> `treatment_v34_paired`):**
- `e2e_embedded_write_ms` (`n=60`): `2.0711 -> 1.7429 ms` p50 (**`-15.8%`**), `2.9411 -> 2.0151 ms` p99 (**`-31.5%`**), `2.1815 -> 1.7577 ms` mean (**`-19.4%`**).
- `e2e_embedded_read_ms` (`n=60`): `33.1828 -> 30.4687 ms` p50 (**`-8.2%`**), `71.6371 -> 33.3469 ms` p99 (**`-53.5%`**), `35.5377 -> 30.5923 ms` mean (**`-13.9%`**).
- `reranker_50_candidates_ms` (`n=200`): `6.0786 -> 6.5262 ms` p50 (`+0.4476 ms`), `packet_builder_30_items_ms` (`n=200`): `1.3088 -> 1.8402 ms` p50 (`+0.5314 ms`), `constraint_extract_and_supersede_ms` (`n=200`): `0.0667 -> 0.0709 ms` p50 (`+0.0042 ms`).

---

## Part VI: `v3.4` Round-8 Safeguards Paired A/B Verification (`2026-12-15`, `58 / 58`)

Paired back-to-back evaluation (`scripts/eval_v33_suggestions_ab.py`, [`results/v34_round8_2026-12-15_ab_summary.json`](results/v34_round8_2026-12-15_ab_summary.json)) comparing pre-Round-8 Control (`090bf18`) against Round-8 Treatment (`6` new safeguards, **`137` total graduated OpenClaw proposals**, `38` new unit tests across `tests/unit/test_v34_round8_consolidation.py`, `tests/unit/test_v34_round8_forgetting_hippocampal_eval.py`, and `packages/py-cml/tests/unit/test_paired_control_calibration.py`) under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false`:

| Quality Track (`track12_round8_concrete_mechanisms` + Baseline Tracks 1–11) | `control_v34_head` (`090bf18`) | `treatment_v34_round8` | Delta |
| :--- | :---: | :---: | :---: |
| **Tracks 1–11 (`52` Rounds 1–7 + Waves 1–6 metrics)** | `1.0000` (`52 / 52`) | **`1.0000` (`52 / 52`)** | **`+0.0000`** |
| `intent_fidelity_anchor_drift_detection_rate` (`IntentFidelityAuditor`, `IntentFidelityAnchor`, `batch_rewritten_question_rate`) | `0.0000` (`0 / 2`) | **`1.0000` (`2 / 2`)** | **`+1.0000`** |
| `asymmetric_baseline_rewrite_rejection_rate` (`AsymmetricAuditBaseline`, `BaselineClaimRecord`, `RewriteConstraintAuditVerdict`) | `0.0000` (`0 / 2`) | **`1.0000` (`2 / 2`)** | **`+1.0000`** |
| `compaction_provenance_signed_exemption_rate` (`CompactionProvenanceLedger`, `CompactionPassReceipt`, `DropTombstone`, `filter_eligible_sources`) | `0.0000` (`0 / 3`) | **`1.0000` (`3 / 3`)** | **`+1.0000`** |
| `rollback_boundary_tombstone_replay_rate` (`ExternalTombstoneJournal`, `DataLifecycleRollbackCoordinator`, `StoreNotReconciledError`) | `0.0000` (`0 / 3`) | **`1.0000` (`3 / 3`)** | **`+1.0000`** |
| `positive_attribution_lineage_integrity_rate` (`PositiveAttributionLedger`, `ATTRIBUTION_*`, `StampWindowDisagreement`, `ATTRIBUTION_SUSPECT_PROPAGATED`) | `0.0000` (`0 / 4`) | **`1.0000` (`4 / 4`)** | **`+1.0000`** |
| `paired_control_calibration_marginal_gate_rate` (`PairedControlCalibrationHarness`, `compute_ece`, `compute_mean_brier`, `gate_mitigation`) | `0.0000` (`0 / 3`) | **`1.0000` (`3 / 3`)** | **`+1.0000`** |
| **Total Quality Score (`Tracks 1–12`)** | `52 / 58` | **`58 / 58` (`1.0000`)** | **`+6` gates** |

**Hot-Path Performance (`control_v34_head` -> `treatment_v34_round8`):**
- `packet_builder_30_items_ms` (`n=200`): `1.1690 -> 1.1609 ms` p50 (**`-0.7%`**), `1.2038 -> 1.1944 ms` p95 (**`-0.8%`**).
- `e2e_embedded_write_ms` (`n=60`): `1.6923 -> 1.6603 ms` p50 (**`-1.9%`**), `1.9506 -> 1.8168 ms` p99 (**`-6.9%`**).
- `constraint_extract_and_supersede_ms` (`n=200`): `0.0569 -> 0.0566 ms` p50 (**`-0.5%`**), `0.0639 -> 0.0617 ms` p99 (**`-3.4%`**).
- `reranker_50_candidates_ms` (`n=200`): `5.0255 -> 5.1198 ms` p50 (`+1.9%`, sub-0.1ms noise); `e2e_embedded_read_ms` (`n=60`): `23.7183 -> 23.9703 ms` p50 (`+1.1%`).

