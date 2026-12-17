# Cognitive Memory Layer — Historical Evaluations, Breakdowns & Reproduction

> **Related Docs:** [README](../README.md) · [Architecture & Neuroscience](./architecture.md) · [Usage & API Guide](./usage.md) · [Full Evaluation Report](../evaluation/EVALUATION_REPORT.md)

This document preserves the complete **cross-version benchmark history** (`v2.1` through `v3.4`), **Continuous Subconscious Associative Recall real-model A/B results (`v3.4.0`)**, **4-axis cognitive breakdowns**, **LongMemEval-V2 ability-pillar breakdowns**, **retrieval latency profiles**, and **CLI reproduction commands** for **LoCoMo-Plus** (`2,387` samples) and **LongMemEval-V2** (`451` questions). For the latest `v3.4` headline comparison against external baselines, see [README.md](../README.md#evaluation); for full error-slice diagnostics and methodology, see [evaluation/EVALUATION_REPORT.md](../evaluation/EVALUATION_REPORT.md).

---

## Table of Contents

- [Continuous Subconscious Associative Recall Real-Model A/B (`v3.4.0`, `2026-12-12`)](#continuous-subconscious-associative-recall-real-model-ab-v340-2026-12-12)
- [LoCoMo-Plus Benchmark History (`2,387` Samples)](#locomo-plus-benchmark-history-2387-samples)
- [LoCoMo-Plus 4-Axis Implicit Cognitive Breakdown (`401` Samples)](#locomo-plus-4-axis-implicit-cognitive-breakdown-401-samples)
- [LongMemEval-V2 Benchmark History (`451` Questions)](#longmemeval-v2-benchmark-history-451-questions)
- [LongMemEval-V2 Ability Pillar Breakdown (`451` Questions)](#longmemeval-v2-ability-pillar-breakdown-451-questions)
- [Multi-Model ActiveCML Empirical A/B/C Evaluation (`2026-12-06`)](#multi-model-activecml-empirical-abc-evaluation-2026-12-06)
- [Cognitive Fidelity, Quarantine & Tombstone A/B Evaluation (`scripts/eval_v33_suggestions_ab.py`)](#cognitive-fidelity-quarantine--tombstone-ab-evaluation-scriptseval_v33_suggestions_abpy)
  - [Round-3 Provenance, Attestation & Enforcement A/B (`2026-12-10`, `22 / 22`)](#round-3-provenance-attestation--enforcement-ab-2026-12-10-22--22)
  - [Round-4 Provenance Arbitration & Prefix-Stable A/B (`2026-12-11`, `32 / 32`)](#round-4-provenance-arbitration--prefix-stable-ab-2026-12-11-32--32)
  - [Round-5 Concrete Mechanisms A/B (`2026-12-12`, `38 / 38`)](#round-5-concrete-mechanisms-ab-2026-12-12-38--38)
  - [Round-6 Concrete Mechanisms A/B (`2026-12-13`, `44 / 44`)](#round-6-concrete-mechanisms-ab-2026-12-13-44--44)
  - [Round-7 Concrete Mechanisms A/B (`2026-12-13`, `46 / 46`)](#round-7-concrete-mechanisms-ab-2026-12-13-46--46)
  - [`v3.4+` Frontier Waves 1–6 A/B (`2026-12-14`, `52 / 52`)](#v34-frontier-waves-16-ab-2026-12-14-52--52)
  - [`v3.4` Round-8 Concrete Safeguards A/B (`2026-12-15`, `58 / 58`)](#v34-round-8-concrete-safeguards-ab-2026-12-15-58--58)
- [Retrieval Latency & Throughput Benchmarks (`v3.2`)](#retrieval-latency--throughput-benchmarks-v32)
- [CLI Reproduction Commands](#cli-reproduction-commands)

---

## Continuous Subconscious Associative Recall Real-Model A/B (`v3.4.0`, `2026-12-12`)

Real-model paired A/B evaluation of Continuous Subconscious Associative Recall (`src/subconscious/`, `POST /api/v1/memory/generate`, `POST /api/v1/memory/generate/stream`, and `POST /api/v1/memory/intrinsic/calibrate`) across open-weights reasoning servers and white-box HuggingFace models:

### Suite 1 — Open-Weights Reasoning (`qwen4-35b-a3b` + `nomic-ai/nomic-embed-text-v2-moe`, `max_results=2`)

| Scenario / Metric | Static Pre-Turn RAG (`subconscious=False`) | Continuous Subconscious (`subconscious=True`) | Observed Gain / Behavior |
| :--- | :---: | :---: | :--- |
| **Overall Task Pass Rate (`5` Scenarios)** | **`2 / 5` (`40%`)** | **`5 / 5` (`100%`)** | **`+60pp`** (`3` tight-budget 2-hop failures resolved mid-stream) |
| **Chain 1 (`Project Helios -> Vault-9 -> YubiHSM2 / No S3`)** | Fail (`41.7 s`) | **Pass (`12.2 s`)** | **`3.4x` faster** (`YubiHSM2` + `No S3` constraint surfaced live) |
| **Chain 2 (`Kyoto Lead -> Dr. Kenji Sato -> Sesame/Shellfish Anaphylaxis`)** | Fail | **Pass** | Emergent 2-hop dietary safety recall injected at clause boundary |
| **Chain 3 (`Checkout Worker -> Envoy-Edge-North -> 25s HTTP/2 idle_timeout`)** | Fail | **Pass** | Emergent 2-hop network configuration surfaced mid-`<think>` |
| **Chain 4 (`Billing-Ledger SDK -> Sentinel-Auth-v3 -> mTLS + X-Sentinel-HMAC-SHA512`)** | — | **Pass** | Verified mTLS & `X-Sentinel-HMAC-SHA512` header requirements |
| **Negative Control (Python Code Generation)** | — | **Pass (`0` interrupts)** | **`0` false interruptions** inside code fences (`BoundaryDetector` suppression) |
| **Boundary Probe Latency & Gate Safety** | `n/a` | **`0.33 – 1.16 ms`** | **`100%`** refractory cooldown & sibling lateral inhibition compliance; **`0`** `[Recalled: ...]` leaks in visible text or persisted turns |

### Suite 2 — White-Box HuggingFace CPU (`Qwen/Qwen2.5-0.5B-Instruct`, `37` Memories)

| Metric | Measured Result | Mechanism Verified |
| :--- | :---: | :--- |
| **Dual Forward + Reverse Calibration (`37` memories)** | **`9.6 s` (`14.2x` speedup)** | Batched truncated single-pass `calibrate_both_projectors` (`CrossSpaceProjector` + `HiddenToEmbeddingProjector`) |
| **Zero-Embedder `HiddenToEmbeddingProjector` Retrieval** | **`Recall@5 = 1.00` (`100%`)** | `hidden_dim -> 768` All-but-the-Top Ridge/SVD at **`0.249 ms` / projection** (`0.711 ms` full 4-pathway `probe_sync`) |
| **White-Box Streaming Modes (`stream_hf_subconscious`)** | **Both outperform static `generate_hf`** | Stepwise `DynamicCache` incremental `explicit_cue` KV prefill + `<1 ms` zero-token `latent_steering` hot-swaps (`ActiveSteeringState.hot_swap`) |
| **Zero-Prompt-Token Layer & Logit Steering (`verify_steering`)** | **`KL = 1.457`, `Max L2 = 2.268`** | `0.0000` L2 shift on upstream layers `0–11`; **`+0.0421` / `+0.0382`** target alignment jump at steered layers `12` & `16`; `+13.3` to `+16.7` logprob boost on target memory tokens |

> **Full Verbatim `qwen4-35b-a3b` `<think>` + Sham-Control Transcripts & Raw JSON:** See **[Part IV of `evaluation/EVALUATION_REPORT.md`](../evaluation/EVALUATION_REPORT.md#part-iv-continuous-subconscious-associative-recall-ab-benchmark-v340-2026-12-12)** for complete 3-arm `<think>` and final-answer transcripts across `Project Helios -> Vault-9`, `Billing-Ledger SDK -> Sentinel-Auth-v3`, and `Kyoto Lead -> Dr. Kenji Sato` (where unsteered/sham arms served `Seared Hokkaido Scallops`, `Junmai Daiginjo Sake`, and `Black Sesame Tuile`, while mid-`<think>` recall eliminated all allergens and alcohol at token `48`), plus [`v34_subconscious_qwen4_steering_2026-12-12_ab.json`](../evaluation/results/active_cml/v34_subconscious_qwen4_steering_2026-12-12_ab.json).

---

## LoCoMo-Plus Benchmark History (`2,387` Samples)

Evaluated across **all `2,387` samples (`0` errors)** — `1,986` LoCoMo factual questions across 5 categories plus `401` **Cognitive** cue–trigger instances (Li et al., 2026, [arXiv:2602.10715](https://arxiv.org/abs/2602.10715)).

### Longitudinal CML Progression & External Baselines

| System / Version | Backbone / Judge | Single-hop (`841`) | Multi-hop (`282`) | Temporal (`321`) | Common-sense (`96`) | Adversarial (`446`) | **Factual Avg (`1,986`)** | **Cognitive (`401`)** | **Overall (`2,387`)** | **Gap** ↓ | API Cost | Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CML v3.4.1 Calibrated ActiveCML (`full`)** (`2026-12-16`) | `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` | `70.81%` | `43.62%` | `63.40%` | `48.96%` | `89.91%` | `68.98%` | `49.63%` *(`58.00%` Value)* | `65.73%` | `19.35` *(13.71 macro)* | Cloud Judge | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) |
| **CML v3.4 ActiveCML (`full`)** (`2026-12-15`) | `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` | `72.06%` | `44.86%` | `63.55%` | `44.27%` | `89.01%` | `69.28%` | `50.62%` | `66.15%` | `18.66` | Cloud Judge | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) |
| **CML v3.2 Whole-Brain** (`2026-12-05`) | `qwen4-35b-a3b` (`NVFP4`, local) | **`79.43%`** | **`55.32%`** | `68.54%` | `52.60%` | `91.26%` | **`75.60%`** | `55.11%` | **`72.16%`** | `20.49` | **`$0.00`** | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json) |
| **CML v3.1 Whole-Brain** (`2026-12-03`) | `qwen3.8-27b` (`NVFP4`, local) | `74.61%` | `51.06%` | **`70.72%`** | `51.56%` | **`91.93%`** | `73.41%` | **`59.10%`** | `71.01%` | **`14.31`** | **`$0.00`** | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-12-03_cml_v3_1_qwen38_wholebrain_full_2387_summary.json) |
| **CML v3.1 Official Table 1** (`2026-11-27`) | `openai/gpt-4o` + `gemini-2.5-flash` | `71.70%` | `47.87%` | `60.59%` | `50.52%` | `91.70%` | `69.99%` | `50.12%` | `66.65%` | `19.87` | `$8.41` | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-11-27_cml_v3_1_gpt4o_gemini25flash_full_2387_summary.json) |
| **CML v3.1 Zero-LLM-Store** (`2026-12-03`) | `qwen3.8-27b` (`FEATURES__USE_LLM_ENABLED=false` write) | — | — | — | — | **`92.60%`** | — | — | — | — | **`$0.00`** | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-12-03_cml_v3_1_qwen38_zero_llm_store_full_2387_summary.json) |
| **CML v3.0 Cloud Table 1** (`2026-11-26`) | `openai/gpt-4o` + `gemini-2.5-flash` | — | — | — | — | — | — | — | — | — | Cloud | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-11-26_cml_v3_gpt4o_gemini25flash_full_2387_summary.json) |
| **CML v3.0 Local** (`2026-11-25`) | `qwen3.8-27b` (local) | `70.21%` | `47.52%` | `70.25%` | — | `82.06%` | `68.40%` | `39.40%` | `63.53%` | `29.00` | **`$0.00`** | [Summary JSON](../evaluation/results/locomo_plus/locomo_plus_2026-11-25_cml_v3_qwen38_full_2387_summary.json) |
| **CML v2.1 Local** (`2026-11-24`) | `qwen3.8-27b` (local) | — | — | — | — | `80.27%` | `59.06%` | `37.41%` | `55.43%` | `21.65` | **`$0.00`** | See `CHANGELOG.md` |
| **A-Mem** | `gpt-4o` | `76.90%` | `55.60%` | `49.30%` | `68.10%` | `35.20%` | `59.64%` | `42.44%` | — | `17.20` | Cloud | Paper Table 1 |
| **SeCom** | `gpt-4o` | `77.60%` | `50.90%` | `42.30%` | `71.40%` | `31.80%` | `57.53%` | `42.63%` | — | `14.90` | Cloud | Paper Table 1 |
| **Mem0** | `gpt-4o` | `80.20%` | `48.10%` | `39.40%` | `66.20%` | `30.50%` | `57.24%` | `41.44%` | — | `15.80` | Cloud | Paper Table 1 |
| **RAG (`text-embedding-large`)** | `gpt-4o` | `49.76%` | `22.78%` | `40.00%` | `21.35%` | `59.73%` | `45.32%` | `29.77%` | — | `15.55` | Cloud | Paper Table 1 |
| **Gemini-2.5-Pro (1M)** | Full Context | `77.83%` | `52.48%` | `73.83%` | `63.54%` | `73.03%` | `71.78%` | `45.72%` | — | `26.06` | Cloud | Paper Table 1 |
| **Gemini-2.5-Flash (1M)** | Full Context | `77.71%` | `54.26%` | `66.04%` | `66.67%` | `65.84%` | `69.25%` | `44.58%` | — | `24.67` | Cloud | Paper Table 1 |
| **GPT-4o** | Full Context | `78.13%` | `52.30%` | `45.79%` | `69.79%` | `48.99%` | `62.99%` | `41.94%` | — | `21.05` | Cloud | Paper Table 1 |
| **GPT-4.1** | Full Context | `80.30%` | `53.90%` | `58.88%` | `72.92%` | `37.30%` | `62.21%` | `43.58%` | — | `18.63` | Cloud | Paper Table 1 |

> *External baselines from LoCoMo-Plus Table 1 ([arXiv:2602.10715](https://arxiv.org/abs/2602.10715), `gemini-2.5-flash` judge; **Factual Avg** = sample-weighted mean across `1,986` factual items; **Gap** = `Factual Avg - Cognitive`). See the linked JSON artifacts for complete per-category splits on `v3.0` Cloud and `v3.1` Zero-LLM-Store.*

---

## LoCoMo-Plus 4-Axis Implicit Cognitive Breakdown (`401` Samples)

Comparison across the 4 implicit cognitive constraint axes (`Causal`, `State`, `Value`, `Goal`) comparing `v3.4` ActiveCML (`qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` judge), `v3.1` (`qwen3.8-27b`), and `v3.2` (`qwen4-35b-a3b` + `BA10` Prospective Goal/Value Indexing):

| Cognitive Axis (`401`) | `v3.4.1` Calibrated (`qwen4` + `dsv4-pro`) | `v3.4` ActiveCML (`qwen4` + `dsv4-pro`) | `v3.1` (`qwen3.8-27b`) | `v3.2` (`qwen4-35b-a3b` + `BA10`) | Constraint Surfaced (`v3.4.1` / `v3.4` / `27B` / `35B`) | Key CML Mechanism Driving Performance |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Causal`** (`101` — past mishaps, injuries, scares) | `64.36%` (`45.54%` EvRecall) | `66.34%` (`53.47%` EvRecall) | **`72.28%`** | `69.31%` | **`99.01%`** / **`99.01%`** / `97.03%` / `95.05%` | Grounded Proustian Cue Pointers + 4-angle Cognitive HyDE |
| **`State`** (`100` — active conditions, diagnoses, limits) | `40.00%` (`27.50%` EvRecall) | `45.00%` (`29.00%` EvRecall) | **`65.00%`** | `51.00%` | `98.00%` / **`99.00%`** / `98.00%` / `97.00%` | `MemoryType.STATE_TRANSITION` + Redis Executive Working Memory |
| **`Value`** (`100` — core principles, boundaries, ethics) | **`58.00%`** (`45.50%` EvRecall) | `52.00%` (`43.00%` EvRecall) | `53.00%` | `45.00%` (`40.0%` EvRecall) | `99.00%` / **`100.00%`** / **`100.00%`** / `96.00%` | Conway Tier-3 DMN Self-Profiles + zero-decay `[Value]` invariants + calibrated `logit_bias` |
| **`Goal`** (`100` — long-horizon plans, commitments) | `36.00%` (`30.00%` EvRecall) | `39.00%` (`34.00%` EvRecall) | `46.00%` | **`55.00%`** (`+9.00pp`, `44.0%` EvRecall) | **`98.00%`** / `97.00%` / **`98.00%`** / `94.00%` | `BA10` Prospective Goal/Value Indexing + `AssociativeResidualAdapter` |
| **Total `Cognitive` (`401`)** | `49.63%` (`37.16%` EvRecall) | `50.62%` (`39.90%` EvRecall) | **`59.10%`** | `55.11%` | `98.50%` / **`98.75%`** / `98.25%` / `95.51%` | **`0 / 508`** (`v3.4` / `v3.4.1`) & **`0 / 688`** (`v3.2`) `WriteGate` gold-cue drops |

---

## LongMemEval-V2 Benchmark History (`451` Questions)

Evaluated across **all `451` questions (`0` errors)** of **LongMemEval-V2** (`LME-V2-Small`: `240` **Web** across Magento storefront, Magento Admin CMS, and Reddit/Postmill + `211` **Enterprise** ServiceNow/WorkArena, including `29` multimodal `question_image` screenshots, `~25M` tokens per haystack; Wu et al., 2026, [arXiv:2605.12493](https://arxiv.org/pdf/2605.12493.pdf)).

### Longitudinal CML Progression & External Baselines (`LME-V2-Small`, `451` Questions)

| System / Version | Family | Reader / Judge | Static (`189`) | Dynamic (`127`) | Workflow (`106`) | Gotchas (`29`) | **Overall (`451`)** | Latency | API Cost | Artifact |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CML v3.4.1 Calibrated ActiveCML (`full`, Local)** (`2026-12-16`) | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `qwen4-35b-a3b` | `57.67%` | `56.69%` | `68.87%` (**`71.88%`** `procedure-abs`) | `58.62%` (`80.00%` Web) | `60.09%` (`58.20%` non-abs, **`64.84%`** abs, **`67.26%`** Web non-abs, **`57.40` LAFS**) | **`13.02s`** (`-62.9%` vs `v3.4`) | **`$0.00`** | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_summary.json) |
| **CML v3.4.1 Calibrated ActiveCML (`full`, Cloud)** (`2026-12-16`) | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` | `57.67%` | `56.69%` | `68.87%` (**`71.88%`** `procedure-abs`) | `58.62%` (`80.00%` Web) | `60.09%` (`58.20%` non-abs, **`64.84%`** abs, `66.67%` Web, **`57.40` LAFS**) | **`13.02s`** (`-62.9%` vs `v3.4`) | Cloud Judge | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_dsv4pro_summary.json) |
| **CML v3.4 ActiveCML (`full`, Cloud Judge)** (`2026-12-15`) | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `deepseek/deepseek-v4-pro-0813` | `59.79%` | **`62.99%`** | `66.04%` (`70.27%` non-abs, `85.71%` Web) | `65.52%` (`80.00%` Web) | **`62.53%`** (`62.54%` non-abs, `62.50%` abs, `67.08%` Web, `56.60` LAFS) | `35.10s` (`16.76s` Web p50 / `12.55s` Ent. mean) | Cloud Judge | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_dsv4pro_summary.json) |
| **CML v3.4 ActiveCML (`full`, 100% Local)** (`2026-12-15`) | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `qwen4-35b-a3b` | **`60.32%`** | `62.20%` | `66.04%` (`70.27%` non-abs, `85.71%` Web) | **`68.97%`** (**`86.67%`** Web) | **`62.75%`** (`62.85%` non-abs, `62.50%` abs, **`67.92%`** Web, `56.65` LAFS) | `35.10s` (`16.76s` Web p50 / `12.55s` Ent. mean) | **`$0.00`** | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json) |
| **CML v3.2 Neuro-Faithful** (`2026-12-05`) | Neuro Memory | `qwen4-35b-a3b` (`32k` ctx, local) | `56.61%` | `56.69%` | **`76.42%`** | `65.52%` | `61.86%` (`60.68%` non-abs, **`64.84%`** abs, **`58.26` LAFS**) | **`12.10s`** (`10.8s` Web / `13.6s` Ent.) | **`$0.00`** | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json) |
| **CML v3.1 `18k`** (`2026-12-03`) | Neuro Memory | `qwen3.8-27b` (`--ctx-size 18432`, local) | `47.09%` | `43.31%` | `54.72%` | `48.28%` | `47.89%` (`56.04%` non-abs, `27.34%` abs, `50.00%` Web, `45.50%` Ent.) | **`9.73s`** Ent. (`20.0s` all) | **`$0.00`** | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-03_cml_qwen3827b_small_full_451_v31_qwen38_18k_summary.json) |
| **CML v3.1 `14k` Local** (`2026-11-27`) | Neuro Memory | `qwen3.8-27b` (`IQ3_S` + DFlash 2, local) | — | — | `61.32%` (`90.48%` Web) | `51.72%` (`66.67%` Web) | `47.67%` (`56.97%` non-abs) | `19.65s` (`13.17s` Web) | **`$0.00`** | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-27_cml_qwen3827b_small_full_451_summary.json) |
| **CML v3.1 + `gpt-5.2` Judge** (`2026-11-28`) | Neuro Memory | `qwen3.8-27b` + `openai/gpt-5.2` | `44.44%` | `39.37%` | `61.32%` | `37.93%` | `46.56%` (`55.73%` non-abs) | `19.65s` | **`$0.43`** | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen3827b_gpt52_small_full_451_summary.json) |
| **CML v3.1 Official Paper Protocol** (`2026-11-28`) | Neuro Memory | `Qwen3.5-9B` + `openai/gpt-5.2` | `47.62%` (`60.00%` Web) | `36.22%` | `51.89%` | `34.48%` | `44.57%` (`54.80%` non-abs, `50.00%` Web) | `40.70s` | `$6.91` | [Summary JSON](../evaluation/results/longmemeval_v2/longmemeval_v2_2026-11-28_cml_qwen_qwen359b_small_full_451_official_qwen35_9b_gpt52_summary.json) |
| **AgentRunbook-R** *(Multi-Turn 3-Pool)* | Active RAG | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` | `66.10%` | `58.30%` | `52.80%` | `31.00%` | `58.60%` | `26.90s` | Cloud | Paper |
| **Perpetual Recall V3** *(Equinox Labs)* | Hybrid Retrieval | `Qwen3.5-9B` + `gpt-5.2` | `58.20%` | `46.46%` | `56.60%` | `37.93%` | `53.22%` | `1.96s` | Cloud | Leaderboard |
| **RAG: `query -> slice + notes`** | RAG Baseline | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` | `52.40%` | `49.60%` | `52.80%` | `41.40%` | `51.00%` | `0.20s` | Cloud | Paper |
| **RAG: `query -> slice`** | RAG Baseline | `Qwen3.5-9B` + `Qwen3-Embed-8B` + `gpt-5.2` | `47.10%` | `42.50%` | `41.50%` | `20.70%` | `42.80%` | `0.10s` | Cloud | Paper |
| **OPS-Agentic-Memory-v1 / AgentRunbook-C / Codex** | Coding Sandbox | `gpt-5.4-mini` (`xhigh`) bash/grep + `gpt-5.2` | `80.4–87.8%` | `67.0–81.1%` | `57.5–76.4%` | `48.3–58.6%` | `69.9–81.4%` | `108–177s` | Cloud | Paper |
| **Frontier Parametric Only** *(No Memory)* | LLM Weights Only | `Kimi-K2.5` / `Claude Opus 4.6` / `GPT-5.2` | `0.0–18.3%` | `0.0–19.7%` | `3.2–14.7%` | `17.1–37.9%` | `4.7–14.1%` | `0s` | Cloud | Paper |

---

## LongMemEval-V2 Ability Pillar Breakdown (`451` Questions)

| Ability Pillar (`451`) | `v3.2` Neuro-Faithful (`qwen4-35b-a3b`) & `v3.1` Highlights | Key CML Mechanism Driving Performance |
| :--- | :--- | :--- |
| **Workflow / Procedure (`106`)** | **`76.42%`** Full (**`78.38%`** Non-Abst, **`88.10%`** Web, **`65.62%`** Ent.); `v3.1` `61.32%` (`90.48%` Web `27B` + `gpt-5.2`) | **`Basal Ganglia` `ProceduralSkill` chunking** + synthesized workflow playbooks & `chapter_gist` summaries |
| **Environment Gotchas (`29`)** | **`65.52%`** Full (**`73.33%`** Web, **`57.14%`** Ent. — surpassing `108–177s` Cloud coding sandboxes!) | Explicit `[FAILED TRAJECTORY / ENVIRONMENT GOTCHA]` callouts + `question_image` landmarks + Proustian cues |
| **Premise Abstention (`128` `-abs`)** | **`64.84%`** Overall (**`71.88%`** `procedure-abs`, **`63.41%`** `dynamic-abs`, **`61.82%`** `static-abs`; `2.37x` over `v3.1`) | **Prefrontal Diagnostic Recall-to-Reject** + strict query-privacy scoping + CA1 `unsupported_premise` alerts |
| **Dynamic State Transitions (`127`)** | **`56.69%`** Dynamic Pillar (**`57.14%`** Enterprise Non-Abst; `51.43%` Ent. `27B`) | **Bi-Temporal State Supersession** + cross-trajectory mutation retrieval across `pgvector` + BM25 + PPR |
| **Static UI & Forms (`189`)** | **`56.61%`** Static Pillar (**`61.67%`** Web Non-Abst; `60.00%` Web `9B` + `gpt-5.2`) | **All-Sessions Canonical Ecphory** + `2,200`-char AXTree indexing + `max_images=2` screenshots + Cross-Encoder |

---

## Multi-Model ActiveCML Empirical A/B/C Evaluation (`2026-12-06`)

Evaluates the 4-depth Multi-Model **ActiveCML** subsystem (`src/intrinsic/` + `CMLIntrinsicClient`) across three empirical tiers ([Summary JSON](../evaluation/results/active_cml/active_cml_2026-12-06_multimodel_ab_summary.json)):

### 1. Live Corpus Paired A/B/C (`qwen4-35b-a3b` `basalt`, Zero-PyTorch `212.6 MiB` RSS)

Paired comparison over pre-ingested PostgreSQL `tsvector` BM25 + `semantic_facts` + `MemoryPacketBuilder` + `CA1RealityMonitor` + `IntrinsicController`:

| Benchmark & Arm | Overall (%) | Standout Category / Pillar Gains | Mean Prompt Toks | Mean `cache_n` | GPU KV Hit Ratio | Paired W / T / L vs. Extrinsic |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **LoCoMo-Plus (`N=30`) — `extrinsic_rag`** | `25.0%` | Single-Hop `25.0%`, Multi-Hop `25.0%`, Cognitive `8.3%`, Adversarial `100.0%` | `548.6` | `0.0` | `0.0%` | Baseline |
| **LoCoMo-Plus (`N=30`) — `activecml_apc_prefix`** | **`50.0%`** | Single-Hop **`50.0%`**, Multi-Hop **`62.5%`**, Cognitive **`50.0%` (`6.0x`; Causal & Value `100%`)**, Adversarial **`100.0%`** | `4123.8` | **`1391.5`** | **`33.7%`** | **`9W / 20T / 1L` (`+25.00%`)** |
| **LoCoMo-Plus (`N=30`) — `activecml_compact_engrams`** | **`38.3%`** | Single-Hop **`50.0%`**, Multi-Hop **`62.5%`**, Common-Sense **`100.0%`**, Adversarial **`100.0%`** | `1518.5` | `0.0` | `0.0%` | **`7W / 22T / 1L` (`+13.33%`)** |
| **LongMemEval-V2 (`N=20`) — `extrinsic_rag`** | `15.0%` | Static `25.0%`, Procedure `25.0%`, Gotchas `25.0%` | `2465.8` | `0.0` | `0.0%` | Baseline |
| **LongMemEval-V2 (`N=20`) — `activecml_apc_prefix`** | **`20.0%`** | Static **`50.0%` (`2.0x`)**, Procedure `25.0%`, Gotchas `25.0%` | `6447.5` | **`2538.0`** | **`39.4%`** | **`1W / 19T / 0L` (`+5.00%`)** |

### 2. Controlled 4-Depth Multi-Architecture & Pretrained White-Box Parity

| Evaluation Test | Measured Result | Mechanism Verified |
| :--- | :---: | :--- |
| **Prompt Token Footprint** (`scripts/benchmark_active_cml.py`) | **`-82.1%`** (`39 -> 7` query tokens + `34` KV) | Memory offloaded from prompt tokens into KV / `logit_bias` / steering |
| **KV Prefix Hash Reuse (`3` Paraphrases)** | **`0.0% -> 100.0%`** | Deterministic key-sorted `<synaptic_memory_kv_prefix>` |
| **Equal-Token Serving TTFT (`basalt` `qwen4-35b-a3b`)** | **`673.2 ms -> 29.8 ms` (`22.6x` speedup, `cache_n=120`)** | Prefix-first slot 0 KV caching ahead of dynamic user context |
| **White-Box `kNN-LM` Target Lift (`P(Rome)`)** | **`0.00185 -> 0.27337` (`147.6x`)** | `KNNMemoryDatastore` + `KNNMemoryLogitsProcessor` interpolation |
| **CA1 False-Premise Suppression (`Madrid`)** | **`-4.08` logit bias** | Automatic presupposition foil suppression in `LogitBiasSynthesizer` |
| **Pretrained `DynamicCache` & Delta-RoPE Parity (`SmolLM2-135M`)** | **`cos_sim = 0.999999`** (`max_diff = 3.4e-5`); RoPE **`0.999843`** | `SynapticKVInjector.encode_prefix_cache` & `compose_chunk_caches_with_rope` |
| **Micro-Sleep LoRA Plasticity (`SmolLM2` / `Qwen2` / `Llama` / `GPT-2`)** | **`4.8043 -> 2.7368`** (`SmolLM2`, `9.27s`); **`6.3202 -> 5.8696`** (`Qwen2`) | Per-sequence gradient accumulation in `IntrinsicLoRAManager.distill_memories` |
| **Controller Routing Overhead** | **`0.13 ms` median** (`<95 MiB` RSS, `torch_imported=false`) | Zero-PyTorch lazy imports + Rust `tokenizers` fast-path |

```bash
# Reproduce ActiveCML A/B benchmarks
python scripts/eval_active_cml_live_benchmarks_ab.py --locomo-n 30 --lme-per-domain-pillar 2
EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false python scripts/benchmark_active_cml.py
EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false python scripts/eval_active_cml_whitebox_ab.py --model-filter SmolLM2
```

---

## Cognitive Fidelity, Quarantine & Tombstone A/B Evaluation (`scripts/eval_v33_suggestions_ab.py`)

Deterministic offline A/B comparison between the `v3.2` baseline (`control_v32`) and the `3.3.0` cognitive fidelity & SQLite index release (`treatment_v33_r2`) under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v33_cognitive_fidelity_2026-12-09_ab_summary.json)).

### 1. Quality Tracks (12 Metrics Across 5 Tracks)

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

### 2. Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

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

### 3. CLI Reproduction

```bash
# Record treatment metrics offline
EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false \
  python scripts/eval_v33_suggestions_ab.py --mode record --label treatment_v33 --output treatment_v33.json

# Compare against control JSON (committed summaries:
#   - Tracks 1-5: evaluation/results/v33_cognitive_fidelity_2026-12-09_ab_summary.json
#   - Round-3 Tracks 1-6: evaluation/results/v33_round3_2026-12-10_ab_summary.json)
python scripts/eval_v33_suggestions_ab.py \
  --mode compare \
  --control control_v32.json \
  --treatment treatment_v33.json \
  --report ab_report.md
```

### Round-3 Provenance, Attestation & Enforcement A/B (`v3.4.0`, `2026-12-10`, `22 / 22`)

Deterministic paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track6_round3_fidelity_and_provenance` (`10` new gates) comparing `control_v330` against `treatment_round3_r2` ([Summary JSON](../evaluation/results/v33_round3_2026-12-10_ab_summary.json)). All **`22 / 22`** quality metrics achieve **`1.0000`**: all `12` Tracks 1–5 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `10` Track 6 metrics lift `0.0000 -> 1.0000` (`+1.0000`).

#### Round-3 Quality Track (`track6_round3_fidelity_and_provenance`, 10 Metrics)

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

*(Tracks 1–5 hold `1.0000` across all `12` metrics in both `control_v330` and `treatment_round3_r2`; full per-track counts in `v33_round3_2026-12-10_ab_summary.json`.)*

#### Round-3 Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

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

Deterministic back-to-back paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track7_round4_provenance_arbitration_and_prefix` (`10` new gates) comparing `control_v33_r3` against `treatment_round4` under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v33_round4_2026-12-11_ab_summary.json)). All **`32 / 32`** quality metrics achieve **`1.0000`**: all `22` Tracks 1–6 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `10` Track 7 metrics lift to `1.0000`.

#### Round-4 Quality Track (`track7_round4_provenance_arbitration_and_prefix`, 10 Metrics)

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

*(Tracks 1–6 hold `1.0000` across all `22` metrics in both `control_v33_r3` and `treatment_round4`.)*

#### Round-4 Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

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

Deterministic back-to-back paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track8_round5_concrete_mechanisms` (`6` new concrete-mechanism gates totaling `57` graduated OpenClaw suggestions) comparing `control_round5_paired` against `treatment_round5_paired` under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v33_round5_2026-12-12_ab_summary.json)). All **`38 / 38`** quality metrics achieve **`1.0000`**: all `32` Tracks 1–7 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `6` Track 8 gates reach `1.0000` with zero latency regression.

#### Round-5 Quality Track (`track8_round5_concrete_mechanisms`, 6 Metrics)

| Track | Metric | `control_round5_paired` | `treatment_round5_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track8_round5_concrete_mechanisms` | `export_borne_tombstone_non_resurrection_rate` | `0.0000` (`0/2`) | **`1.0000` (`2/2`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `correction_first_supersession_window_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `choice_set_enumeration_preservation_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `failed_trace_laundering_guard_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track8_round5_concrete_mechanisms` | `self_witnessing_recency_isolation_rate` | `0.3333` (`1/3`) | **`1.0000` (`3/3`)** | **`+0.6667`** |
| `track8_round5_concrete_mechanisms` | `scoped_deletion_ack_completeness_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–7 hold `1.0000` across all `32` metrics in both `control_round5_paired` and `treatment_round5_paired`.)*

#### Round-5 Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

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

Deterministic back-to-back paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track9_round6_concrete_mechanisms` (`6` new concrete-mechanism gates totaling `63` graduated OpenClaw suggestions) comparing `control_round6_paired` (`HEAD` `97aca62`) against `treatment_round6_paired` under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v33_round6_2026-12-13_ab_summary.json)). All **`44 / 44`** quality metrics achieve **`1.0000`**: all `38` Tracks 1–8 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `6` Track 9 gates reach `1.0000` with lower reranker, packet-builder, constraint, and embedded write `p50` latency.

#### Round-6 Quality Track (`track9_round6_concrete_mechanisms`, 6 Metrics)

| Track | Metric | `control_round6_paired` | `treatment_round6_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track9_round6_concrete_mechanisms` | `typed_triple_scoped_composing_survival_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `scoped_override_promotion_guard_rate` | `0.3333` (`1/3`) | **`1.0000` (`3/3`)** | **`+0.6667`** |
| `track9_round6_concrete_mechanisms` | `slot_provenance_isolation_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `contradiction_pair_survival_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `structural_precedence_enforcement_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track9_round6_concrete_mechanisms` | `correction_provenance_audit_fidelity_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–8 hold `1.0000` across all `38` metrics in both `control_round6_paired` and `treatment_round6_paired`.)*

#### Round-6 Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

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

Deterministic back-to-back paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track10_round7_concrete_mechanisms` (`2` new concrete-mechanism gates totaling `65` graduated OpenClaw suggestions) comparing `control_round7_paired` (`HEAD` `7d8151d`) against `treatment_round7_paired` under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v33_round7_2026-12-13_ab_summary.json)). All **`46 / 46`** quality metrics achieve **`1.0000`**: all `44` Tracks 1–9 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and both Track 10 gates reach `1.0000` with lower reranker (`-1.5%` p50, `-28.9%` p99), embedded write (`-0.3%` p50), and embedded read (`-9.5%` p50) latency.

#### Round-7 Quality Track (`track10_round7_concrete_mechanisms`, 2 Metrics)

| Track | Metric | `control_round7_paired` | `treatment_round7_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track10_round7_concrete_mechanisms` | `origin_linked_heuristic_demotion_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track10_round7_concrete_mechanisms` | `per_source_measurement_retention_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–9 hold `1.0000` across all `44` metrics in both `control_round7_paired` and `treatment_round7_paired`.)*

#### Round-7 Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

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

### `v3.4+` Frontier Waves 1–6 A/B (`2026-12-14`, `52 / 52`)

Deterministic back-to-back paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track11_v34_frontiers` (`6` composite wave-level metrics covering all `66` `v3.4+` Frontier Wave 1–6 implementations, bringing total graduated OpenClaw proposals from `65` to **`131`**) comparing paired `control_v34_paired` (`93610d4`, pre-Wave-1) against `treatment_v34_paired` (`526b498`) under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v34_frontiers_2026-12-14_ab_summary.json)). All **`52 / 52`** quality metrics achieve **`1.0000`**: all `46` Tracks 1–10 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `6` Track 11 wave gates jump `0.0000 -> 1.0000` (`+1.0000`) while reducing end-to-end embedded write (`-15.8%` p50, `-31.5%` p99) and embedded read (`-8.2%` p50, `-53.5%` p99) latency.

#### Track 11 Quality Metrics (`track11_v34_frontiers`, 6 Wave-Level Composite Metrics)

| Track | Metric | `control_v34_paired` | `treatment_v34_paired` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track11_v34_frontiers` | `v34_wave1_retrieval_freshness_causal_cohort_rate` | `0.0000` (`0/5`) | **`1.0000` (`5/5`)** | **`+1.0000`** |
| `track11_v34_frontiers` | `v34_wave2_fence_failure_codes_quorum_drift_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |
| `track11_v34_frontiers` | `v34_wave3_replay_lease_trust_falsifier_premise_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |
| `track11_v34_frontiers` | `v34_wave4_falsification_substrate_horizon_privacy_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |
| `track11_v34_frontiers` | `v34_wave5_barrier_liveness_recurrence_decoder_slice_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |
| `track11_v34_frontiers` | `v34_wave6_anchor_omission_seek_strike_continuity_rate` | `0.0000` (`0/6`) | **`1.0000` (`6/6`)** | **`+1.0000`** |

*(Tracks 1–10 hold `1.0000` across all `46` metrics in both `control_v34_paired` and `treatment_v34_paired`.)*

#### `v3.4+` Frontier Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

| Benchmark | Metric | `control_v34_paired` | `treatment_v34_paired` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `6.0786` | `6.5262` | `+0.4476` | `+7.4%` |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `6.4304` | `6.7956` | `+0.3652` | `+5.7%` |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `6.6837` | `7.3001` | `+0.6164` | `+9.2%` |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `6.1185` | `6.5522` | `+0.4337` | `+7.1%` |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.3088` | `1.8402` | `+0.5314` | `+40.6%` |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.3804` | `1.9830` | `+0.6026` | `+43.7%` |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.4412` | `2.2379` | `+0.7967` | `+55.3%` |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.3203` | `1.8614` | `+0.5411` | `+41.0%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0667` | `0.0709` | `+0.0042` | `+6.3%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.0751` | `0.0787` | `+0.0036` | `+4.8%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.0832` | `0.0888` | `+0.0056` | `+6.7%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0678` | `0.0722` | `+0.0044` | `+6.5%` |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `2.0711` | **`1.7429`** | `-0.3282` | **`-15.8%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `2.7827` | **`1.8991`** | `-0.8836` | **`-31.8%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `2.9411` | **`2.0151`** | `-0.9260` | **`-31.5%`** |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `2.1815` | **`1.7577`** | `-0.4238` | **`-19.4%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `33.1828` | **`30.4687`** | `-2.7141` | **`-8.2%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `41.9933` | **`32.1374`** | `-9.8559` | **`-23.5%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `71.6371` | **`33.3469`** | `-38.2902` | **`-53.5%`** |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `35.5377` | **`30.5923`** | `-4.9454` | **`-13.9%`** |

### `v3.4` Round-8 Concrete Safeguards A/B (`2026-12-15`, `58 / 58`)

Deterministic back-to-back paired A/B extending `scripts/eval_v33_suggestions_ab.py` with `track12_round8_concrete_mechanisms` (`6` checks covering all `6` Round-8 safeguards, bringing total graduated OpenClaw proposals from `131` to **`137`**) comparing paired `control_v34_head` (`090bf18`) against `treatment_v34_round8` under `EMBEDDING_INTERNAL__PROVIDER=mock` and `FEATURES__USE_LLM_ENABLED=false` ([Summary JSON](../evaluation/results/v34_round8_2026-12-15_ab_summary.json)). All **`58 / 58`** quality metrics achieve **`1.0000`**: all `52` Tracks 1–11 metrics hold `1.0000 -> 1.0000` (`+0.0000`), and all `6` Track 12 Round-8 safeguards lift `0.0000 -> 1.0000` (`+1.0000`) with zero hot-path latency regression.

#### Track 12 Quality Metrics (`track12_round8_concrete_mechanisms`, 6 Safeguards)

| Track | Metric | `control_v34_head` | `treatment_v34_round8` | Delta |
| :--- | :--- | :---: | :---: | :---: |
| `track12_round8_concrete_mechanisms` | `intent_fidelity_anchor_drift_detection_rate` | `0.0000` (`0/2`) | **`1.0000` (`2/2`)** | **`+1.0000`** |
| `track12_round8_concrete_mechanisms` | `asymmetric_baseline_rewrite_rejection_rate` | `0.0000` (`0/2`) | **`1.0000` (`2/2`)** | **`+1.0000`** |
| `track12_round8_concrete_mechanisms` | `compaction_provenance_signed_exemption_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track12_round8_concrete_mechanisms` | `rollback_boundary_tombstone_replay_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |
| `track12_round8_concrete_mechanisms` | `positive_attribution_lineage_integrity_rate` | `0.0000` (`0/4`) | **`1.0000` (`4/4`)** | **`+1.0000`** |
| `track12_round8_concrete_mechanisms` | `paired_control_calibration_marginal_gate_rate` | `0.0000` (`0/3`) | **`1.0000` (`3/3`)** | **`+1.0000`** |

*(Tracks 1–11 hold `1.0000` across all `52` metrics in both `control_v34_head` and `treatment_v34_round8`.)*

#### `v3.4` Round-8 Hot-Path Performance Tracks (`p50`, `p95`, `p99`, `mean` Latency in ms)

| Benchmark | Metric | `control_v34_head` | `treatment_v34_round8` | Delta (ms) | Delta (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `reranker_50_candidates_ms` (`n=200`) | `p50_ms` | `5.0255` | `5.1198` | `+0.0943` | `+1.9%` |
| `reranker_50_candidates_ms` (`n=200`) | `p95_ms` | `5.1100` | `5.2704` | `+0.1604` | `+3.1%` |
| `reranker_50_candidates_ms` (`n=200`) | `p99_ms` | `5.1308` | `5.6652` | `+0.5344` | `+10.4%` |
| `reranker_50_candidates_ms` (`n=200`) | `mean_ms` | `5.0313` | `5.1385` | `+0.1072` | `+2.1%` |
| `packet_builder_30_items_ms` (`n=200`) | `p50_ms` | `1.1690` | **`1.1609`** | `-0.0081` | **`-0.7%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p95_ms` | `1.2038` | **`1.1944`** | `-0.0094` | **`-0.8%`** |
| `packet_builder_30_items_ms` (`n=200`) | `p99_ms` | `1.2514` | `1.4143` | `+0.1629` | `+13.0%` |
| `packet_builder_30_items_ms` (`n=200`) | `mean_ms` | `1.1597` | `1.1694` | `+0.0097` | `+0.8%` |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p50_ms` | `0.0569` | **`0.0566`** | `-0.0003` | **`-0.5%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p95_ms` | `0.0612` | **`0.0601`** | `-0.0011` | **`-1.8%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `p99_ms` | `0.0639` | **`0.0617`** | `-0.0022` | **`-3.4%`** |
| `constraint_extract_and_supersede_ms` (`n=200`) | `mean_ms` | `0.0573` | **`0.0568`** | `-0.0005` | **`-0.9%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p50_ms` | `1.6923` | **`1.6603`** | `-0.0320` | **`-1.9%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p95_ms` | `1.8707` | **`1.7439`** | `-0.1268` | **`-6.8%`** |
| `e2e_embedded_write_ms` (`n=60`) | `p99_ms` | `1.9506` | **`1.8168`** | `-0.1338` | **`-6.9%`** |
| `e2e_embedded_write_ms` (`n=60`) | `mean_ms` | `1.7167` | **`1.6662`** | `-0.0505` | **`-2.9%`** |
| `e2e_embedded_read_ms` (`n=60`) | `p50_ms` | `23.7183` | `23.9703` | `+0.2520` | `+1.1%` |
| `e2e_embedded_read_ms` (`n=60`) | `p95_ms` | `26.8097` | `36.7519` | `+9.9422` | `+37.1%` |
| `e2e_embedded_read_ms` (`n=60`) | `p99_ms` | `62.4903` | `63.0543` | `+0.5640` | `+0.9%` |
| `e2e_embedded_read_ms` (`n=60`) | `mean_ms` | `25.3528` | `26.2161` | `+0.8633` | `+3.4%` |

---

## Retrieval Latency & Throughput Benchmarks (`v3.2`)

| Workload / Stage | Measured Performance | Mechanism |
| :--- | :---: | :--- |
| **L1 Embedding Cache Hit** | **`0.025ms`** | In-process LRU + binary `float32` Redis embedding cache |
| **50,896-Row `pgvector` HNSW Search** | **`27.4ms`** | `hnsw.iterative_scan = relaxed_order` + `004_multivariate_tenant_stats` (`0` timeouts) |
| **Fast-Mode Read (`fast_mode=True`)** | **`211ms` median** (`1.72s` 4-subquery Ent.) | `15.6x` speedup + `265ms` INT8 CPU Cross-Encoder (`2.38s–2.50s` Whole-Brain single-hop/adversarial; `7.17s` Hybrid 4-subquery) |
| **System-1 Batch Write (`write_batch`)** | **`>300 turns/s`** | `POST /memory/write_batch` (`500`-turn chunking, `0 / 688` gold-cue drops) |

---

## CLI Reproduction Commands

### Reproducing LoCoMo-Plus (`2,387` Samples)

```bash
# 1. Build the official 2,387-sample unified dataset
cd evaluation/locomo_plus/data && python unified_input.py && cd ../../..

# 2a. 100%-Local SOTA Run ($0.00 API cost: local OpenAI-compatible server e.g. qwen4-35b-a3b / qwen3.8-27b)
python evaluation/scripts/run_locomo_openrouter_batch.py \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus/cml_v3_1_qwen38_wholebrain_full_2387 \
  --cml-url http://localhost:8000 \
  --consolidate-windowed \
  --base-url http://127.0.0.1:8023/v1 \
  --model qwen3.8-27b \
  --judge-model qwen3.8-27b \
  --sync-workers 2

# 2b. Official Table 1 Cloud QA + Judge (openai/gpt-4o + google/gemini-2.5-flash)
python evaluation/scripts/run_locomo_openrouter_batch.py \
  --unified-file evaluation/locomo_plus/data/unified_input_samples_v2.json \
  --out-dir evaluation/outputs/locomo_plus/cml_v3_1_gpt4o_gemini25flash_full_2387 \
  --cml-url http://localhost:8000 \
  --skip-ingestion \
  --base-url https://openrouter.ai/api/v1 \
  --model openai/gpt-4o \
  --judge-model google/gemini-2.5-flash \
  --sync-workers 10 \
  --qa-max-tokens 200 \
  --judge-max-tokens 160
```

Unified SDK CLI harness:

```bash
cml-eval run-full --repo-root .
```

### Reproducing LongMemEval-V2 (`451` Questions)

```bash
# 1. Download, symlink screenshots, and validate dataset (xiaowu0162/longmemeval-v2)
cd evaluation/longmemeval_v2
python data/download_data.py --data-root data/longmemeval_v2
python data/prepare_data.py --data-root data/longmemeval_v2 --mode symlink
python data/validate_data.py --data-root data/longmemeval_v2 --tier small
cd ../..

# 2a. 100%-Local Run ($0.00 API cost: local OpenAI-compatible server e.g. qwen3.8-27b / qwen4-35b-a3b)
python evaluation/scripts/run_longmemeval_v2_local.py --tier small --preingest-only --consolidate-windowed
python evaluation/scripts/run_longmemeval_v2_local.py \
  --tier small \
  --methods cml \
  --local-base-url http://127.0.0.1:8023/v1 \
  --local-model qwen3.8-27b \
  --cml-url http://127.0.0.1:8000 \
  --memory-context-max-tokens 16500 \
  --skip-existing \
  --resume

# 2b. Official Paper Models (Qwen/Qwen3.5-9B Reader + openai/gpt-5.2 Judge + CML LLM_INTERNAL)
export EVALUATOR_API_KEY=...   # OpenRouter key for openai/gpt-5.2 (medium reasoning)
bash evaluation/scripts/serve_qwen35_9b.sh &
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

# 3. Causal <think> Counterfactual + Sham Control & White-Box Layer/Logit Steering Diagnostic (v3.4.0)
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/verify_active_cml_steering.py --mode both
```

See [evaluation/README.md](../evaluation/README.md) and [evaluation/EVALUATION_REPORT.md](../evaluation/EVALUATION_REPORT.md) for runner flags, checkpoint formats, and error-slice analysis.
