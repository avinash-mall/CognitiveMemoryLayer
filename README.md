<div align="center">

<img src="./assets/hero-banner.svg" alt="Cognitive Memory Layer v3.4 — Whole-Brain Memory Runtime for AI" width="100%"/>

[![Quick Start](https://img.shields.io/badge/Quick%20Start-5%20min-success?style=for-the-badge&logo=rocket)](#quick-start)
[![Interactive Landing Page](https://img.shields.io/badge/Live-Landing%20Page-8B5CF6?style=for-the-badge&logo=googlechrome&logoColor=white)](https://avinash-mall.github.io/CognitiveMemoryLayer/)
[![Architecture](https://img.shields.io/badge/Architecture-Neuro%20Runtime-0EA5E9?style=for-the-badge&logo=gitbook&logoColor=white)](./docs/architecture.md)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-SOTA%20v3.4-F59E0B?style=for-the-badge&logo=speedtest&logoColor=white)](#benchmarks)
[![Tests](https://img.shields.io/badge/Tests-1%2C896-brightgreen?style=for-the-badge&logo=pytest)](./tests/README.md)
[![Version](https://img.shields.io/badge/v3.4.0-Release-3B82F6?style=for-the-badge)](#)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-Hypergraph-008CC1?style=flat-square&logo=neo4j&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-FTS5%20Parity-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Cache%2BQueue-DC382D?style=flat-square&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-GPL--3.0-A42E2B?style=flat-square&logo=gnu&logoColor=white)

**[Why CML](#why-cml)** · **[Breakthroughs](#breakthroughs)** · **[Architecture](#architecture)** · **[Quick Start](#quick-start)** · **[Benchmarks](#benchmarks)** · **[Dashboard & Docs](#dashboard--docs)**

</div>

---

## Why CML

> *"The brain does not simply store memories; it actively reconstructs them."* — **Bartlett, 1932**

Standard LLMs and flat vector RAG operate with static weights and nearest-neighbor chunk lookup — computational anterograde amnesia. **CML v3.4** turns memory into a living whole-brain loop, available as both a **zero-server single-file Python SDK (`SQLite + FTS5`)** and a **production FastAPI cluster (`Postgres + pgvector + Neo4j + Redis`)** with **100% feature parity**.

| Where Standard RAG Breaks | What CML Does Instead | Impact |
| :--- | :--- | :--- |
| **Dynamic Belief Revision** | Bi-temporal reconsolidation + formal AGM `:SUPERSEDES` / `:CONTRADICTS` lineage | Zero stale facts outranking current truth |
| **Multi-Hop Recall** | `<5ms` Cortical N-ary Hypergraph PPR + `CA3–PFC` Session-IOR 2-hop loop | Resolves 2–3 hop entity chains missed by cosine |
| **Mid-Thought Blindspots** | `<1.2ms` Continuous Subconscious Recall probes during live `<think>` decoding | **`40% -> 100%`** 2-hop accuracy at **`3.4–3.6x`** lower latency |
| **Time Grounding** | Eichenbaum Hippocampal Time Cells preserve `day`/`month`/`year` granularity | Eliminates fabricated dates on `"last month"` queries |
| **Latent Constraints** | `BA10` Prospective Goals + Proustian Cue Pointers + `CA1` reality monitoring | **`98.75%`** constraint surfacing (`"dinner"` recalls `"shellfish"`) |
| **Idle Consolidation** | Wakeful-Rest DMN 3-stage REM + 4 continuous Homeostatic Drives | Cross-temporal `"Aha!"` insights & KV pre-warming at zero idle waste |
| **Counterfactual Safety & Learning** | Hippocampal Forward Preplay (`/simulate`) + VTA Dopaminergic RPE (`/feedback`) | Blocks unsafe actions pre-flight & compiles `ProceduralSkill` playbooks |
| **Context Bloat** | Rac1/Cofilin Active Forgetting + **137 graduated epistemic & tombstone safeguards** | **`58/58` (`1.0000`)** paired safety/provenance A/B pass rate |

---

## Breakthroughs

### 1. Continuous Subconscious Recall Mid-`<think>`

<div align="center">
<img src="./assets/subconscious-demo.svg" alt="Continuous Subconscious Recall vs Static RAG" width="100%"/>
</div>

During live reasoning, a **`<0.25 ms`** hidden-state projector (`HiddenToEmbeddingProjector`) and 4-pathway background probe (`0.33–1.16 ms`) monitor emerging thoughts without stalling decoding. A leaky accumulator (`decay_lambda=0.965`) with lateral inhibition, `80`-token refractory cooldown, and BPE-aware sentence-boundary gate surfaces first-person `[Recalled: ...]` cues across white-box HuggingFace `DynamicCache`, `vLLM`/`SGLang`/`llama.cpp` prefix-cached `/v1/completions`, and Cloud SSE — lifting 2-hop accuracy from **`40% -> 100%`** at **`3.4–3.6x` lower latency** (`8.6s` vs `31.0s` on `Project Helios -> Vault-9`) with **`0` codegen interruptions** and **`0` tag leaks**.

### 2. Wakeful-Rest Default Mode Network (DMN) & Homeostatic Drives

When foreground GPU/RAM traffic goes quiet (`MemAvailable >= 4096 MiB`, GPU SM `<= 15%`, `0` queued inference calls), CML runs wakeful-rest DMN cycles that **instantly preempt** on incoming user traffic. A 3-stage artificial REM chain distills episodes, synthesizes cross-temporal `"Aha!"` prospective insights (`embed(condition) -> surface(insight)` with atomic SQL CAS single-fire triggers), pre-warms `[ENGRAM:...]` synaptic KV prefixes, and self-regulates via 4 continuous `[0.0, 1.0]` drives (`epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`).

### 3. ActiveCML 4-Depth Intrinsic Memory

CML moves memory deeper than prompt text across both local weights and cloud APIs:
1. **Subword `logit_bias` & `kNN-LM`** — Model-aligned token steering (`147.6x` target entity lift).
2. **Residual-Stream `CAA` Activation Steering** — Calibrated `CrossSpaceProjector` + per-layer steering (`0` prompt tokens consumed).
3. **`DynamicCache` Delta-RoPE KV Injection & APC** — **`22.6x` TTFT speedup** (`673.2ms -> 29.8ms`), **`-82.1%` prompt tokens**, and **`+25.0pp` paired LoCoMo-Plus lift** (`25% -> 50%`, `6.0x` Cognitive recall).
4. **Micro-Sleep Per-Tenant LoRA** — `MultiTenantLoRALinear` SFT adaptation with PEFT export.

### 4. Forward Preplay, Dopaminergic Skills & Epistemic Shield

Before acting, `/simulate` runs counterfactual preplay against hard constraints and historical gotchas; afterward, `/feedback` computes reward prediction errors (`|rpe_delta| >= 0.35` anomaly lane) to compile reusable `ProceduralSkill` playbooks. Diagnostic Recall-to-Reject lifts LongMemEval-V2 abstention to **`64.84%` (`2.37x`)**, while **137 graduated epistemic, provenance, quarantine & tombstone safeguards** enforce strict negation/deontic preservation, CAS versioning, and deletion attestations (**`58/58` @ `1.0000`** paired A/B).

---

## Architecture

<div align="center">
<img src="./assets/whole-brain-flow.svg" alt="CML v3.4 Whole-Brain Architecture" width="100%"/>
</div>

| Brain Subsystem | Neuroscience Basis | Role in CML v3.4 |
| :--- | :--- | :--- |
| **Sensory & Working Memory** | Atkinson–Shiffrin / Baddeley / Perirhinal | Multimodal media ingest, Redis/SQLite working buffer, `SemchunkChunker` & CREB write gating |
| **Hippocampal + Dentate Gyrus** | CLS + Multiple Trace Theory | One-shot episodic store, `tsvector`/`FTS5` sparse lexical traces & verbatim MTT fidelity shield |
| **Conway SMS & Persistent DMN** | Conway 3-Tier Self-Memory + Proustian Cues | Chapter gists, Tier-3 `ConceptualSelfProfile` & `[Scope: ...]` cue pointers to parent episodes |
| **Cortical Hypergraph & `CA3–PFC`** | HippoRAG + Session-IOR Spreading Activation | `<5ms` N-ary Hypergraph PPR, Session-IOR 2-hop loop & zero-decay `gotcha`/`state_transition` |
| **Hippocampal Time Cells** | Eichenbaum Multi-Scale Time Cells | Granularity-preserving temporal anchors (`day`/`month`/`year`) & computed event timelines |
| **`BA10`, `vlPFC` & `CA1` Control** | Prospective Memory + Reality Monitoring + AGM | Goal/value indexing, distractor gating, `:SUPERSEDES` belief revision & `include_pending` quarantine |
| **Continuous Subconscious Recall** | Async Spreading Activation + Boundary Gate | 4-pathway background probe (`<1.2ms`), leaky accumulator & 3-tier mid-`<think>` delivery |
| **Wakeful-Rest DMN & Homeostasis** | Default Mode Network + Allostatic Drives | Idle GPU/RAM 3-stage REM, `embed(X)->surface(Y)` insights, 4 drives & HMAC/SSE outreach |
| **Basal Ganglia & ActiveCML** | VTA Dopaminergic RPE + Synaptic Plasticity | `/simulate` preplay, `/feedback` skill compilation & 4-depth intrinsic `logit`/`CAA`/`KV`/`LoRA` |
| **Rac1/Cofilin Active Forgetting** | Active Synaptic Pruning | 6-factor decay/silence/compress/delete scorer, `(0.5 ** depth)` tombstones & `deletion_ack` |

See [`docs/architecture.md`](./docs/architecture.md) for the complete 8 neuroscience foundations, all 17 `MemoryType` profiles, and `src/` module mappings.

---

## Quick Start

### Option A — Zero-Server Python SDK (`SQLite + FTS5`, 100% Parity)

```bash
pip install "cognitive-memory-layer[embedded]"
```

```python
import asyncio
from cml import EmbeddedCognitiveMemoryLayer, MemoryType, WriteBatchTurn

async def main():
    async with EmbeddedCognitiveMemoryLayer(db_path="brain.db") as memory:
        await memory.write(
            "I went into anaphylaxis from shrimp last April — strict shellfish ban.",
            session_id="s1", metadata={"speaker": "Alice"},
            media=[{"caption": "Medical allergy bracelet: NO SHELLFISH"}],
        )
        await memory.write_batch([
            WriteBatchTurn(content="Alice switched to vegetarian meals.", memory_type=MemoryType.STATE_TRANSITION),
            WriteBatchTurn(content="GOTCHA: Always verify allergy tags before booking.", memory_type=MemoryType.GOTCHA),
        ], eval_mode=True)
        await memory.consolidate_windowed(session_id="s1")

        read_res = await memory.read("Where should we book dinner for Alice tonight?", fast_mode=True)  # ~211ms
        print(read_res.context)
        sim = await memory.simulate(scenario="Book Harbor Crabhouse (shrimp boils) for Alice")
        print(f"compatible={sim.compatible} risk={sim.risk_score:.2f} violated={sim.violated_constraints}")
        fb = await memory.feedback(
            outcome_reward=1.0, query="Dinner for Alice",
            preferred_steps=["Verify dietary constraints", "Book vegetarian bistro"],
            memory_ids=[str(m.id) for m in read_res.memories],
        )
        print(f"rpe={fb.rpe_delta:+.2f} skill={fb.procedural_skill_key}")
        drives, outreach = await memory.dmn_drives(), await memory.dmn_outreach(status="pending")
        print(f"dominant_drive={drives.dominant_drive} pending_alerts={outreach.total_count}")

asyncio.run(main())
```

### Option B — Production Server (`Docker Compose`)

```bash
git clone https://github.com/avinash-mall/CognitiveMemoryLayer.git && cd CognitiveMemoryLayer
cp .env.minimal .env                      # ready out of the box with local embeddings & Docker DBs
./docker/up.sh up -d api                  # starts Postgres (pgvector), Neo4j, Redis, migrations & API
curl http://localhost:8000/api/v1/health  # {"status":"healthy", ...}
```

Once running, open **[http://localhost:8000/](http://localhost:8000/)** for the **Interactive Landing Page** and **[http://localhost:8000/dashboard/](http://localhost:8000/dashboard/)** for the **7-View Admin Dashboard**.

<details>
<summary><strong>Operating Modes, Local <code>uvicorn</code> Setup &amp; Complete REST Cheat-Sheet (18 Endpoints)</strong></summary>

```bash
# Run API locally outside Docker:
pip install -e ".[server,dev]" && cp .env.minimal .env
./docker/up.sh up -d postgres neo4j redis && alembic upgrade head
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

- **Hybrid CLS + Windowed Micro-Sleep (Recommended):** `>300 turns/s` ingestion via `/write_batch` (`FEATURES__BATCH_WRITE_SYSTEM1_FASTPATH=true`) + `/consolidate_windowed` (~16x fewer LLM calls).
- **Online Unified LLM (`FEATURES__USE_LLM_ENABLED=true`, default) / Zero-LLM Mode (`false`):** Unified extraction on `/write` vs pure regex/Jaccard, Time Cells, Dentate Gyrus BM25, dense vectors & Cross-Encoder reranking.

| Endpoint | Brain Subsystem | Purpose |
| :--- | :--- | :--- |
| `POST /api/v1/memory/write` | Hippocampus + Perirhinal + Time Cells | Store text & optional `media` with dense + `tsvector` indexing |
| `POST /api/v1/memory/write_batch` | System-1 Batch Encoder + WriteGate | `>300 turns/s` batch ingestion (`500`-turn chunking, `eval_mode`) |
| `POST /api/v1/memory/consolidate_windowed` | Micro-Sleep + Hypergraph + Conway SMS | Distill windows into coref facts, N-ary hyperedges, Proustian cues & DMN |
| `POST /api/v1/memory/read` | 4-Pathway Ecphory + `vlPFC` + `CA1` | Reconstruct `MemoryPacket` (`fast_mode=True` for `211ms` median reads) |
| `POST /api/v1/memory/turn` | Working Memory + Read + Write + AGM | Unified conversational turn handler (`user_message` + `assistant_response`) |
| `POST /api/v1/memory/simulate` | Hippocampal Forward Preplay | Counterfactual verification against constraints & procedural pitfalls |
| `POST /api/v1/memory/feedback` | Basal Ganglia + VTA Dopaminergic RPE | Reward `[-1.0, +1.0]` synaptic updates & `ProceduralSkill` compilation |
| `POST /api/v1/memory/generate` | Multi-Model ActiveCML + Subconscious | Memory-augmented generation (`subconscious=true` default across HF/vLLM/Cloud) |
| `POST /api/v1/memory/generate/stream` | Streaming Subconscious SSE | Real-time SSE stream (`thinking`, `token`, `subconscious_recall`, `summary`, `done`) |
| `POST /api/v1/memory/verify_steering` | Causal `<think>` & Hook Diagnostics | 3-arm `<think>` counterfactual + sham control or per-layer L2/cosine verification |
| `POST /api/v1/memory/intrinsic/calibrate` | Forward + Reverse Space Projectors | Calibrate `CrossSpaceProjector` & `HiddenToEmbeddingProjector` or per-tenant LoRA |
| `POST /api/v1/memory/forget` | Rac1/Cofilin Active Pruning | Trigger targeted or policy-based forgetting / archiving with `deletion_ack` |
| `GET /api/v1/memory/dmn/status` | Idle DMN & Salience Switch | Live DMN worker state, quiescence watermark, `drives` & host GPU/RAM telemetry |
| `GET /api/v1/memory/dmn/drives` | Homeostatic Drives Control Plane | Inspect 4 `[0.0, 1.0]` drives (`epistemic_uncertainty`, `unconsolidated_load`, `goal_urgency`, `social_inhibition`) |
| `POST /api/v1/memory/dmn/run` | Effector-Routed DMN / 3-Stage REM | Run `auto`, `sleep_consolidation`, `epistemic_verification`, `goal_preparation`, or `full_rem_cycle` |
| `GET /api/v1/memory/dmn/outreach` | Proactive Outreach Queue | List deduplicated high-urgency DMN alerts (`pending` / `acked` / `dismissed` / `snoozed`) |
| `POST /api/v1/memory/dmn/outreach/{outreach_id}/ack` | Outreach Lifecycle Feedback | Acknowledge, dismiss (`48h` cooldown), or snooze an outreach alert |
| `GET /api/v1/memory/dmn/outreach/stream` | Proactive Outreach SSE | Real-time Server-Sent Events stream of pending and newly synthesized alerts |

See [`docs/usage.md`](./docs/usage.md) and [`packages/py-cml/README.md`](./packages/py-cml/README.md) for full `curl` and SDK documentation.

</details>

---

## Benchmarks

<div align="center">
<img src="./assets/benchmark-bars.svg" alt="CML v3.4 SOTA Benchmarks" width="100%"/>
</div>

### Headline Scorecard (`v3.2`–`v3.4.1`)

| Benchmark | Configuration | Headline Result | Standout Highlights | Verified Artifact |
| :--- | :--- | :---: | :--- | :--- |
| **LongMemEval-V2** (`451` Qs) | **CML v3.4 / v3.4.1 ActiveCML (`full`)** | **`62.75%`** Local `$0` · **`57.40` LAFS** @ **`13.02s`** | **`71.88%` `procedure-abs`** (`+15.63pp`), **`68.97%` Gotchas**, **`64.84%` Abst.** (`-62.9%` latency) | [v3.4 `$0`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-15_cml_qwen435ba3b_small_full_451_v34_active_summary.json) · [v3.4.1 `$0`](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_summary.json) · [v3.4.1 Cloud](evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-16_cml_qwen435ba3b_small_full_451_v34_1_active_dsv4pro_summary.json) |
| **LoCoMo-Plus** (`2,387` samples) | **CML v3.2 Whole-Brain** (`$0.00` local) | **`72.16%`** Overall (**`75.60%`** Factual) | **`79.43%` 1-Hop**, **`55.32%` Multi-Hop**, **`91.26%` Adversarial**, **`55.00%` Goal** | [Summary JSON](evaluation/results/locomo_plus/locomo_plus_2026-12-05_cml_v3_2_qwen4_35b_a3b_wholebrain_full_2387_summary.json) |
| **LoCoMo-Plus** (`2,387` samples) | **CML v3.4 / v3.4.1 ActiveCML (`full`)** | **`66.15%`** / **`65.73%`** Overall (`dsv4-pro`) | **`89.91%` Adversarial**, **`58.00%` Cognitive `Value`** (`+6.00pp`), **`48.96%` Common-Sense** (`+4.69pp`) | [v3.4 JSON](evaluation/results/locomo_plus/locomo_plus_2026-12-15_cml_v3_4_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) · [v3.4.1 JSON](evaluation/results/locomo_plus/locomo_plus_2026-12-16_cml_v3_4_1_active_qwen4_35b_a3b_dsv4pro_full_2387_summary.json) |
| **Subconscious `<think>` Steering** | `qwen4-35b-a3b` + `Qwen2.5-0.5B` | **`100%` (`5/5`)** vs `40%` static | **`3.6x` speedup** (`8.6s` vs `31.0s`), `0.33–1.16ms` probe, `100%` sham rejection | [JSON](evaluation/results/active_cml/v34_subconscious_qwen4_steering_2026-12-12_ab.json) · [Transcripts](evaluation/EVALUATION_REPORT.md#part-iv-continuous-subconscious-associative-recall-ab-benchmark-v340-2026-12-12) |
| **Retrieval Latency & Throughput** | `50,896`-row corpus (`fast_mode=True`) | **`211ms` median** · **`>300 turns/s`** | `0.025ms` L1 LRU, **`27.4ms`** 50k `pgvector` HNSW `iterative_scan`, `0` timeouts | [Benchmarks](docs/evaluations.md#retrieval-latency--throughput-benchmarks-v32) |
| **Epistemic & Safety A/B** | `12` Tracks (`137` graduated safeguards) | **`58 / 58` (`1.0000`)** | `0` regressions Tracks 1–12, **`+1.0000`** on all 6 Track-12 Round-8 gates | [Summary JSON](evaluation/results/v34_round8_2026-12-15_ab_summary.json) |

<details>
<summary><strong>Full LoCoMo-Plus (<code>2,387</code> Samples) Leaderboard vs. External Baselines</strong></summary>

| System / Method | Backbone / Mode | Single-hop (`841`) | Multi-hop (`282`) | Temporal (`321`) | Common-sense (`96`) | Adversarial (`446`) | **Factual (`1,986`)** | **Cognitive (`401`)** | **Overall (`2,387`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CML v3.2 Whole-Brain (`$0.00`)** | `qwen4-35b-a3b` (`NVFP4`) | `79.43%` | `55.32%` | `68.54%` | `52.60%` | **`91.26%`** | **`75.60%`** | **`55.11%`** | **`72.16%`** |
| **CML v3.4 ActiveCML (`full`)** | `qwen4-35b-a3b` + `deepseek-v4-pro` | `72.06%` | `44.86%` | `63.55%` | `44.27%` | `89.01%` | `69.28%` | `50.62%` | `66.15%` |
| **CML v3.4.1 Calibrated ActiveCML (`full`)** | `qwen4-35b-a3b` + `deepseek-v4-pro` | `70.81%` | `43.62%` | `63.40%` | `48.96%` | `89.91%` | `68.98%` | `49.63%` *(`58.0%` Value)* | `65.73%` |
| **Gemini-2.5-Pro (1M)** | Full Context | `77.83%` | `52.48%` | **`73.83%`** | `63.54%` | `73.03%` | `71.78%` | `45.72%` | — |
| **GPT-4.1** | Full Context | **`80.30%`** | `53.90%` | `58.88%` | **`72.92%`** | `37.30%` | `62.21%` | `43.58%` | — |
| **GPT-4o** | Full Context | `78.13%` | `52.30%` | `45.79%` | `69.79%` | `48.99%` | `62.99%` | `41.94%` | — |
| **A-Mem** | `gpt-4o` | `76.90%` | **`55.60%`** | `49.30%` | `68.10%` | `35.20%` | `59.64%` | `42.44%` | — |
| **SeCom** | `gpt-4o` | `77.60%` | `50.90%` | `42.30%` | `71.40%` | `31.80%` | `57.53%` | `42.63%` | — |
| **Mem0** | `gpt-4o` | `80.20%` | `48.10%` | `39.40%` | `66.20%` | `30.50%` | `57.24%` | `41.44%` | — |

</details>

<details>
<summary><strong>Full LongMemEval-V2 (<code>451</code> Questions) Leaderboard vs. External Baselines</strong></summary>

| System / Method | Family | Reader / Judge | Static (`189`) | Dynamic (`127`) | Workflow (`106`) | Gotchas (`29`) | **Overall (`451`)** | Latency | Cost |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CML v3.4 ActiveCML (`full`, Local)** | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` | **`60.32%`** | `62.20%` | `66.04%` | **`68.97%`** | **`62.75%`** (`56.65` LAFS) | `35.10s` *(12.55s Ent.)* | **`$0.00`** |
| **CML v3.4 ActiveCML (`full`, Cloud)** | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` + `deepseek-v4-pro` | `59.79%` | **`62.99%`** | `66.04%` | `65.52%` | **`62.53%`** (`56.60` LAFS) | `35.10s` *(12.55s Ent.)* | Cloud Judge |
| **CML v3.2 Neuro-Faithful** | Neuro Memory | `qwen4-35b-a3b` (`32k`) | `56.61%` | `56.69%` | **`76.42%`** | `65.52%` | `61.86%` (**`58.26` LAFS**) | **`12.10s`** | **`$0.00`** |
| **CML v3.4.1 Calibrated ActiveCML (`full`)** | ActiveCML (`KV + Logit`) | `qwen4-35b-a3b` (`$0` & `deepseek-v4-pro`) | `57.67%` | `56.69%` | `68.87%` *(`71.88%` abs)* | `58.62%` | `60.09%` (**`57.40` LAFS**) | **`13.02s`** | **`$0.00`** / Cloud |
| **AgentRunbook-R** | Active RAG | `Qwen3.5-9B` + `gpt-5.2` | `66.10%` | `58.30%` | `52.80%` | `31.00%` | `58.60%` | `26.90s` | Cloud |
| **Perpetual Recall V3** | Hybrid Retrieval | `Qwen3.5-9B` + `gpt-5.2` | `58.20%` | `46.46%` | `56.60%` | `37.93%` | `53.22%` | `1.96s` | Cloud |
| **RAG: `query -> slice + notes`** | RAG Baseline | `Qwen3.5-9B` + `gpt-5.2` | `52.40%` | `49.60%` | `52.80%` | `41.40%` | `51.00%` | `0.20s` | Cloud |

</details>

See [`docs/evaluations.md`](./docs/evaluations.md), [`evaluation/EVALUATION_REPORT.md`](./evaluation/EVALUATION_REPORT.md), and [`active_cml_2026-12-06_multimodel_ab_summary.json`](./evaluation/results/active_cml/active_cml_2026-12-06_multimodel_ab_summary.json) (plus [`v32_neuro_summary.json`](./evaluation/results/longmemeval_v2/longmemeval_v2_2026-12-05_cml_qwen435ba3b_small_full_451_v32_neuro_summary.json)) for full historical runs and CLI reproduction.

---

## Dashboard & Docs

CML ships an **Interactive Web Landing Page** (**[avinash-mall.github.io/CognitiveMemoryLayer](https://avinash-mall.github.io/CognitiveMemoryLayer/)** · source in [`./site/index.html`](./site/index.html), also served live at **`http://localhost:8000/`**) and a zero-dependency **7-View Admin Dashboard** at **`http://localhost:8000/dashboard/`** (*Overview*, *Tenants & Sessions*, *Memory & Facts Explorer*, *Knowledge Graph*, *Retrieval Test*, *Components & Config*, and *Management* with live DMN/Consolidation/Forgetting triggers).

```bash
pytest tests/unit -q                                              # 1,503 hermetic unit tests (no DB/LLM)
pytest tests/integration tests/e2e packages/py-cml/tests -q       # 427 integration, e2e & SDK tests
python scripts/test_memory_quality.py                             # full-stack LLM-as-judge check
```

| Document | Purpose |
| :--- | :--- |
| [`docs/architecture.md`](./docs/architecture.md) | 8 neuroscience foundations, 4-pathway ecphory, 17 `MemoryType` profiles, ActiveCML & `src/` map |
| [`docs/usage.md`](./docs/usage.md) | Full REST API reference, `.env` configuration, `curl` & SDK examples, dashboard & operations |
| [`docs/evaluations.md`](./docs/evaluations.md) | Historical `v3.0`–`v3.4` runs, 4-axis breakdowns, latency benchmarks & CLI reproduction |
| [`docs/STATE.md`](./docs/STATE.md) | Verified architectural state & subsystem inventory |
| [`packages/py-cml/README.md`](./packages/py-cml/README.md) | `py-cml` `3.4.0` Python SDK (sync, async, and embedded SQLite) |
| [`tests/README.md`](./tests/README.md) | Test suite layout (`1,896` tests), markers, and local verification guide |
| [`evaluation/EVALUATION_REPORT.md`](./evaluation/EVALUATION_REPORT.md) | Detailed LoCoMo-Plus, LongMemEval-V2 & Subconscious Recall methodology |
| [`CHANGELOG.md`](./CHANGELOG.md) | Release history (`3.4.0` latest) |

---

<div align="center">

*"Memory is the diary that we all carry about with us."* — **Oscar Wilde**

**CML v3.4 turns that diary into a living whole-brain runtime — encoding, consolidating, recalling subconsciously, simulating, adapting, and gracefully forgetting.**

<br/>

![GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-A42E2B?style=for-the-badge&logo=gnu&logoColor=white)

</div>
