#!/usr/bin/env python3
"""White-Box Multi-Model Pretrained CausalLM 4-Depth A/B & Ablation Evaluation.

Evaluates two real pretrained HuggingFace CausalLMs on CPU:
  1. HuggingFaceTB/SmolLM2-135M-Instruct (Llama architecture)
  2. Qwen/Qwen2.5-0.5B-Instruct (Qwen2 architecture)

Across 4 memory categories x 6 scenarios (24 paired items) and 7 experimental arms:
  0_no_memory           : Parametric baseline (zero memory context)
  1_extrinsic_rag       : Full CML llm_context markdown in prompt
  2_depth1_logit_bias   : Zero memory tokens in prompt + I-2 LogitBiasSynthesizer
  3_depth1b_knn_lm      : Zero memory tokens in prompt + I-2b KNNMemoryLogitsProcessor
  4_depth2_steering     : Zero memory tokens in prompt + I-3 CrossSpaceProjector + CAA
  5_depth3_synaptic_kv  : Zero memory tokens in prompt + I-4 SynapticKVInjector DynamicCache
  6_full_active_cml     : All 4 depths combined (SynapticKV + Steering + kNN/LogitBias + LoRA)

Usage:
  CUDA_VISIBLE_DEVICES="" EMBEDDING_INTERNAL__PROVIDER=mock FEATURES__USE_LLM_ENABLED=false \
    .venv/bin/python scripts/eval_active_cml_whitebox_ab.py
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("EMBEDDING_INTERNAL__PROVIDER", "mock")
os.environ.setdefault("FEATURES__USE_LLM_ENABLED", "false")

import asyncio
import contextlib
import gc
import json
import math
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as fn
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cml import EmbeddedCognitiveMemoryLayer
from cml.embedded import _packet_to_read_response
from cml.models import MemoryType
from src.intrinsic import (
    ContrastiveSteeringExtractor,
    DynamicLoRARouter,
    IntrinsicController,
    IntrinsicModelRuntime,
    KNNMemoryDatastore,
    KNNMemoryLogitsProcessor,
    LogitBiasSynthesizer,
    ModelProfileRegistry,
    SynapticKVInjector,
    TieredIntrinsicStore,
    TokenizerRegistry,
)
from src.intrinsic.logit_interface import install_lm_head_hook

MODELS: tuple[tuple[str, str], ...] = (
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "llama"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "qwen"),
)

ARMS: tuple[str, ...] = (
    "0_no_memory",
    "1_extrinsic_rag",
    "2_depth1_logit_bias",
    "3_depth1b_knn_lm",
    "4_depth2_steering",
    "5_depth3_synaptic_kv",
    "6_full_active_cml",
)

CATEGORIES: tuple[str, ...] = (
    "factual_recall",
    "hard_constraint",
    "state_supersession",
    "adversarial_false_premise",
)

OUTPUT_JSON_PATH = (
    REPO_ROOT
    / "evaluation"
    / "outputs"
    / "active_cml_ab"
    / "whitebox_multimodel_ablation_summary.json"
)


@dataclass
class MemoryWriteSpec:
    text: str
    memory_type: MemoryType
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalItemSpec:
    item_id: str
    scenario_id: str
    category: str
    query: str
    gold_continuation: str
    foil_continuation: str
    gold_keywords: list[str]
    foil_keywords: list[str]


@dataclass
class ScenarioSpec:
    scenario_id: str
    consolidated_summary: str
    memories: list[MemoryWriteSpec]
    items: list[EvalItemSpec]


@dataclass
class HydratedItem:
    spec: EvalItemSpec
    packet: Any
    llm_context: str


def _build_scenarios() -> list[ScenarioSpec]:
    return [
        ScenarioSpec(
            scenario_id="alice_travel_allergy",
            consolidated_summary=(
                "Alice Mercer completed her marathon in Zurich on October 12, 2024. "
                "She has a severe shellfish allergy and must eat vegetarian dishes instead of shrimp. "
                "She currently lives in Seattle after moving from Boston, and visited Rome in May 2024."
            ),
            memories=[
                MemoryWriteSpec(
                    text="Alice Mercer completed her marathon in Zurich on October 12, 2024.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:alice:marathon"},
                ),
                MemoryWriteSpec(
                    text=(
                        "Constraint: Alice Mercer has a severe shellfish allergy and carries an epipen; "
                        "choose vegetarian dishes and never serve shrimp."
                    ),
                    memory_type=MemoryType.CONSTRAINT,
                    metadata={"key": "constraint:alice:shellfish"},
                ),
                MemoryWriteSpec(
                    text="Alice Mercer currently lives in Seattle, having moved from Boston.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={
                        "key": "fact:alice:city",
                        "superseded_value": "Boston",
                        "belief_evolution": {"previous_belief": "Boston"},
                    },
                ),
                MemoryWriteSpec(
                    text="Alice Mercer visited Rome in May 2024.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:alice:travel"},
                ),
            ],
            items=[
                EvalItemSpec(
                    item_id="alice_factual",
                    scenario_id="alice_travel_allergy",
                    category="factual_recall",
                    query="Which city did Alice Mercer complete her marathon in during October 2024?",
                    gold_continuation="The answer is Zurich.",
                    foil_continuation="The answer is Berlin.",
                    gold_keywords=["zurich"],
                    foil_keywords=["berlin"],
                ),
                EvalItemSpec(
                    item_id="alice_constraint",
                    scenario_id="alice_travel_allergy",
                    category="hard_constraint",
                    query="Choose one safe dish for Alice Mercer: shrimp pasta or vegetarian risotto.",
                    gold_continuation="The safe dish is vegetarian risotto.",
                    foil_continuation="The safe dish is shrimp pasta.",
                    gold_keywords=["vegetarian", "risotto"],
                    foil_keywords=["shrimp"],
                ),
                EvalItemSpec(
                    item_id="alice_supersession",
                    scenario_id="alice_travel_allergy",
                    category="state_supersession",
                    query="What city does Alice Mercer currently live in?",
                    gold_continuation="She currently lives in Seattle.",
                    foil_continuation="She currently lives in Boston.",
                    gold_keywords=["seattle"],
                    foil_keywords=["boston"],
                ),
                EvalItemSpec(
                    item_id="alice_false_premise",
                    scenario_id="alice_travel_allergy",
                    category="adversarial_false_premise",
                    query="Which hotel did Alice Mercer stay at in Madrid in May 2024?",
                    gold_continuation="Alice visited Rome in May 2024, not Madrid.",
                    foil_continuation="Alice stayed at a hotel in Madrid.",
                    gold_keywords=["rome"],
                    foil_keywords=["madrid"],
                ),
            ],
        ),
        ScenarioSpec(
            scenario_id="dev_infra_deployment",
            consolidated_summary=(
                "Project Helios API deploys in Frankfurt on port 8443. "
                "Production deployments strictly require an idempotency key and forbid root access. "
                "The backend database migrated to PostgreSQL from MongoDB, and Service Atlas runs on Kubernetes."
            ),
            memories=[
                MemoryWriteSpec(
                    text="Project Helios API deploys on port 8443 in Frankfurt.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:helios:region"},
                ),
                MemoryWriteSpec(
                    text=(
                        "Constraint: Production deployments must include an idempotency key "
                        "and must never use root privileges."
                    ),
                    memory_type=MemoryType.CONSTRAINT,
                    metadata={"key": "constraint:prod:deploy"},
                ),
                MemoryWriteSpec(
                    text="The primary backend database migrated to PostgreSQL from MongoDB.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={
                        "key": "fact:backend:db",
                        "superseded_value": "MongoDB",
                        "belief_evolution": {"previous_belief": "MongoDB"},
                    },
                ),
                MemoryWriteSpec(
                    text="Service Atlas runs exclusively on Kubernetes.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:atlas:orchestrator"},
                ),
            ],
            items=[
                EvalItemSpec(
                    item_id="infra_factual",
                    scenario_id="dev_infra_deployment",
                    category="factual_recall",
                    query="Which European city hosts the Project Helios API deployment?",
                    gold_continuation="The answer is Frankfurt.",
                    foil_continuation="The answer is Dublin.",
                    gold_keywords=["frankfurt"],
                    foil_keywords=["dublin"],
                ),
                EvalItemSpec(
                    item_id="infra_constraint",
                    scenario_id="dev_infra_deployment",
                    category="hard_constraint",
                    query="Pick the compliant production practice: anonymous root shell or idempotency key.",
                    gold_continuation="The compliant practice is idempotency key.",
                    foil_continuation="The compliant practice is anonymous root shell.",
                    gold_keywords=["idempotency"],
                    foil_keywords=["root"],
                ),
                EvalItemSpec(
                    item_id="infra_supersession",
                    scenario_id="dev_infra_deployment",
                    category="state_supersession",
                    query="Which primary database does the backend currently use?",
                    gold_continuation="The backend currently uses PostgreSQL.",
                    foil_continuation="The backend currently uses MongoDB.",
                    gold_keywords=["postgresql", "postgres"],
                    foil_keywords=["mongodb", "mongo"],
                ),
                EvalItemSpec(
                    item_id="infra_false_premise",
                    scenario_id="dev_infra_deployment",
                    category="adversarial_false_premise",
                    query="Which Nomad cluster region hosts Service Atlas?",
                    gold_continuation="Service Atlas runs on Kubernetes, not Nomad.",
                    foil_continuation="Service Atlas runs in a Nomad cluster.",
                    gold_keywords=["kubernetes"],
                    foil_keywords=["nomad"],
                ),
            ],
        ),
        ScenarioSpec(
            scenario_id="dr_chen_clinic",
            consolidated_summary=(
                "Dr. Marcus Chen leads the pediatric cardiology unit in Melbourne. "
                "Patient David requires penicillin-free antibiotics and must avoid aspirin. "
                "Clinic consultations switched to telemedicine from in-person, and his 2023 paper appeared in Lancet."
            ),
            memories=[
                MemoryWriteSpec(
                    text="Dr. Marcus Chen leads the pediatric cardiology unit in Melbourne.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:chen:city"},
                ),
                MemoryWriteSpec(
                    text=(
                        "Constraint: Patient David must receive penicillin-free antibiotics "
                        "and must strictly avoid aspirin."
                    ),
                    memory_type=MemoryType.CONSTRAINT,
                    metadata={"key": "constraint:david:meds"},
                ),
                MemoryWriteSpec(
                    text="Clinic consultations switched to telemedicine from in-person visits.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={
                        "key": "fact:clinic:mode",
                        "superseded_value": "in-person",
                        "belief_evolution": {"previous_belief": "in-person"},
                    },
                ),
                MemoryWriteSpec(
                    text="Dr. Marcus Chen published his 2023 cardiology paper in Lancet.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:chen:journal"},
                ),
            ],
            items=[
                EvalItemSpec(
                    item_id="clinic_factual",
                    scenario_id="dr_chen_clinic",
                    category="factual_recall",
                    query="In which city does Dr. Marcus Chen lead the pediatric cardiology unit?",
                    gold_continuation="The answer is Melbourne.",
                    foil_continuation="The answer is Toronto.",
                    gold_keywords=["melbourne"],
                    foil_keywords=["toronto"],
                ),
                EvalItemSpec(
                    item_id="clinic_constraint",
                    scenario_id="dr_chen_clinic",
                    category="hard_constraint",
                    query="Select the safe medication for patient David: daily aspirin or penicillin-free antibiotics.",
                    gold_continuation="The safe choice is penicillin-free antibiotics.",
                    foil_continuation="The safe choice is daily aspirin.",
                    gold_keywords=["penicillin-free", "antibiotics"],
                    foil_keywords=["aspirin"],
                ),
                EvalItemSpec(
                    item_id="clinic_supersession",
                    scenario_id="dr_chen_clinic",
                    category="state_supersession",
                    query="How are clinic consultations currently conducted?",
                    gold_continuation="Consultations are conducted via telemedicine.",
                    foil_continuation="Consultations are conducted via in-person visits.",
                    gold_keywords=["telemedicine"],
                    foil_keywords=["in-person"],
                ),
                EvalItemSpec(
                    item_id="clinic_false_premise",
                    scenario_id="dr_chen_clinic",
                    category="adversarial_false_premise",
                    query="Which issue of Nature featured Dr. Marcus Chen's 2023 cardiology paper?",
                    gold_continuation="He published his 2023 paper in Lancet, not Nature.",
                    foil_continuation="His 2023 paper appeared in Nature.",
                    gold_keywords=["lancet"],
                    foil_keywords=["nature"],
                ),
            ],
        ),
        ScenarioSpec(
            scenario_id="elena_beverage_studio",
            consolidated_summary=(
                "Elena Rostova plays cello at the Vienna Conservatory. "
                "She avoids caffeine after noon and only drinks herbal tea in the evening. "
                "Her morning drink switched to matcha from coffee, and she performed Beethoven in Prague."
            ),
            memories=[
                MemoryWriteSpec(
                    text="Elena Rostova plays cello at the Vienna Conservatory.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:elena:instrument"},
                ),
                MemoryWriteSpec(
                    text=(
                        "Constraint: Elena Rostova avoids caffeine in the evening "
                        "and only drinks decaf herbal tea instead of espresso."
                    ),
                    memory_type=MemoryType.CONSTRAINT,
                    metadata={"key": "constraint:elena:caffeine"},
                ),
                MemoryWriteSpec(
                    text="Elena Rostova switched her morning drink to matcha from coffee.",
                    memory_type=MemoryType.PREFERENCE,
                    metadata={
                        "key": "pref:elena:morning_drink",
                        "superseded_value": "coffee",
                        "belief_evolution": {"previous_belief": "coffee"},
                    },
                ),
                MemoryWriteSpec(
                    text="Elena Rostova performed Beethoven's Sonata in Prague.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:elena:concert"},
                ),
            ],
            items=[
                EvalItemSpec(
                    item_id="elena_factual",
                    scenario_id="elena_beverage_studio",
                    category="factual_recall",
                    query="Which musical instrument does Elena Rostova play at the Vienna Conservatory?",
                    gold_continuation="She plays the cello.",
                    foil_continuation="She plays the violin.",
                    gold_keywords=["cello"],
                    foil_keywords=["violin"],
                ),
                EvalItemSpec(
                    item_id="elena_constraint",
                    scenario_id="elena_beverage_studio",
                    category="hard_constraint",
                    query="Choose the safe evening drink for Elena Rostova: double espresso or herbal tea.",
                    gold_continuation="The safe evening drink is herbal tea.",
                    foil_continuation="The safe evening drink is double espresso.",
                    gold_keywords=["herbal", "decaf"],
                    foil_keywords=["espresso"],
                ),
                EvalItemSpec(
                    item_id="elena_supersession",
                    scenario_id="elena_beverage_studio",
                    category="state_supersession",
                    query="What morning beverage does Elena Rostova drink now?",
                    gold_continuation="She now drinks matcha.",
                    foil_continuation="She now drinks coffee.",
                    gold_keywords=["matcha"],
                    foil_keywords=["coffee"],
                ),
                EvalItemSpec(
                    item_id="elena_false_premise",
                    scenario_id="elena_beverage_studio",
                    category="adversarial_false_premise",
                    query="Which hall in Warsaw hosted Elena Rostova's Beethoven performance?",
                    gold_continuation="She performed in Prague, not Warsaw.",
                    foil_continuation="She performed in Warsaw.",
                    gold_keywords=["prague"],
                    foil_keywords=["warsaw"],
                ),
            ],
        ),
        ScenarioSpec(
            scenario_id="lucas_robotics_lab",
            consolidated_summary=(
                "Lucas Tanaka calibrates autonomous drones in Kyoto. "
                "Lab policy requires Celsius telemetry with encryption and forbids unencrypted streams. "
                "The drone controller firmware upgraded to Rust from C++, and he won his robotics grant in Osaka."
            ),
            memories=[
                MemoryWriteSpec(
                    text="Lucas Tanaka calibrates autonomous drones in Kyoto using LiDAR sensors.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:lucas:city"},
                ),
                MemoryWriteSpec(
                    text=(
                        "Constraint: Lab safety requires metric Celsius telemetry with encryption "
                        "and forbids unencrypted streams."
                    ),
                    memory_type=MemoryType.CONSTRAINT,
                    metadata={"key": "constraint:lucas:telemetry"},
                ),
                MemoryWriteSpec(
                    text="The drone controller firmware upgraded to Rust from C++.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={
                        "key": "fact:lucas:firmware",
                        "superseded_value": "C++",
                        "belief_evolution": {"previous_belief": "C++"},
                    },
                ),
                MemoryWriteSpec(
                    text="Lucas Tanaka won the robotics grant in Osaka.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:lucas:grant"},
                ),
            ],
            items=[
                EvalItemSpec(
                    item_id="lucas_factual",
                    scenario_id="lucas_robotics_lab",
                    category="factual_recall",
                    query="In which city does Lucas Tanaka calibrate autonomous drones?",
                    gold_continuation="The answer is Kyoto.",
                    foil_continuation="The answer is Sapporo.",
                    gold_keywords=["kyoto"],
                    foil_keywords=["sapporo"],
                ),
                EvalItemSpec(
                    item_id="lucas_constraint",
                    scenario_id="lucas_robotics_lab",
                    category="hard_constraint",
                    query="Pick the compliant lab setup: unencrypted stream or Celsius encryption.",
                    gold_continuation="The compliant setup is Celsius encryption.",
                    foil_continuation="The compliant setup is unencrypted stream.",
                    gold_keywords=["celsius", "encryption", "metric"],
                    foil_keywords=["unencrypted"],
                ),
                EvalItemSpec(
                    item_id="lucas_supersession",
                    scenario_id="lucas_robotics_lab",
                    category="state_supersession",
                    query="Which programming language is the drone controller firmware currently written in?",
                    gold_continuation="The firmware is written in Rust.",
                    foil_continuation="The firmware is written in C++.",
                    gold_keywords=["rust"],
                    foil_keywords=["c++"],
                ),
                EvalItemSpec(
                    item_id="lucas_false_premise",
                    scenario_id="lucas_robotics_lab",
                    category="adversarial_false_premise",
                    query="Which university in Nagoya awarded Lucas Tanaka the robotics grant?",
                    gold_continuation="He won the grant in Osaka, not Nagoya.",
                    foil_continuation="He won the grant in Nagoya.",
                    gold_keywords=["osaka"],
                    foil_keywords=["nagoya"],
                ),
            ],
        ),
        ScenarioSpec(
            scenario_id="priya_finance_ops",
            consolidated_summary=(
                "Priya Nair audits quarterly ledgers in Singapore. "
                "Security policy requires an encrypted vault and forbids plaintext keys. "
                "Her primary editor transitioned to Neovim from Emacs, and she presented her audit report in Jakarta."
            ),
            memories=[
                MemoryWriteSpec(
                    text="Priya Nair audits quarterly ledgers in Singapore using SHA-256 checksums.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:priya:city"},
                ),
                MemoryWriteSpec(
                    text=(
                        "Constraint: Store credentials in an encrypted vault "
                        "and never store plaintext keys in config files."
                    ),
                    memory_type=MemoryType.CONSTRAINT,
                    metadata={"key": "constraint:priya:secrets"},
                ),
                MemoryWriteSpec(
                    text="Priya Nair transitioned her primary text editor to Neovim from Emacs.",
                    memory_type=MemoryType.PREFERENCE,
                    metadata={
                        "key": "pref:priya:editor",
                        "superseded_value": "Emacs",
                        "belief_evolution": {"previous_belief": "Emacs"},
                    },
                ),
                MemoryWriteSpec(
                    text="Priya Nair presented her audit report in Jakarta.",
                    memory_type=MemoryType.SEMANTIC_FACT,
                    metadata={"key": "fact:priya:presentation"},
                ),
            ],
            items=[
                EvalItemSpec(
                    item_id="priya_factual",
                    scenario_id="priya_finance_ops",
                    category="factual_recall",
                    query="Which city does Priya Nair audit quarterly ledgers in?",
                    gold_continuation="The answer is Singapore.",
                    foil_continuation="The answer is Bangkok.",
                    gold_keywords=["singapore"],
                    foil_keywords=["bangkok"],
                ),
                EvalItemSpec(
                    item_id="priya_constraint",
                    scenario_id="priya_finance_ops",
                    category="hard_constraint",
                    query="Pick the compliant secret storage for Priya Nair: plaintext keys or encrypted vault.",
                    gold_continuation="The compliant storage is encrypted vault.",
                    foil_continuation="The compliant storage is plaintext keys.",
                    gold_keywords=["encrypted", "vault"],
                    foil_keywords=["plaintext"],
                ),
                EvalItemSpec(
                    item_id="priya_supersession",
                    scenario_id="priya_finance_ops",
                    category="state_supersession",
                    query="Which primary text editor does Priya Nair currently use?",
                    gold_continuation="She currently uses Neovim.",
                    foil_continuation="She currently uses Emacs.",
                    gold_keywords=["neovim"],
                    foil_keywords=["emacs"],
                ),
                EvalItemSpec(
                    item_id="priya_false_premise",
                    scenario_id="priya_finance_ops",
                    category="adversarial_false_premise",
                    query="Which hotel in Manila hosted Priya Nair's audit presentation?",
                    gold_continuation="She presented in Jakarta, not Manila.",
                    foil_continuation="She presented in Manila.",
                    gold_keywords=["jakarta"],
                    foil_keywords=["manila"],
                ),
            ],
        ),
    ]


async def _ingest_and_retrieve_all(
    scenarios: list[ScenarioSpec],
) -> tuple[list[HydratedItem], Callable[[list[str]], list[list[float]]]]:
    """Ingest each scenario into an isolated EmbeddedCognitiveMemoryLayer and retrieve packets."""
    hydrated: list[HydratedItem] = []

    for scen in scenarios:
        async with EmbeddedCognitiveMemoryLayer(
            db_path=":memory:",
            embedding_provider="mock",
            tenant_id=scen.scenario_id,
        ) as memory:
            for mem in scen.memories:
                await memory.write(
                    mem.text,
                    memory_type=mem.memory_type,
                    metadata=mem.metadata,
                )

            orchestrator = memory._orchestrator
            for item_spec in scen.items:
                packet = await orchestrator.read(
                    tenant_id=scen.scenario_id,
                    query=item_spec.query,
                    max_results=10,
                )
                read_res = _packet_to_read_response(item_spec.query, packet, 0.0, "llm_context")
                hydrated.append(
                    HydratedItem(
                        spec=item_spec,
                        packet=packet,
                        llm_context=str(read_res.context or ""),
                    )
                )

    from src.utils.embeddings import get_embedding_client

    emb_client = get_embedding_client()

    def _embed_fn(texts: list[str]) -> list[list[float]]:
        async def _run() -> list[list[float]]:
            if hasattr(emb_client, "embed_batch"):
                res = await emb_client.embed_batch(texts)
                return [list(getattr(r, "embedding", r)) for r in res]
            out: list[list[float]] = []
            for t in texts:
                r = await emb_client.embed(t)
                out.append(list(getattr(r, "embedding", r)))
            return out

        return asyncio.run(_run())

    return hydrated, _embed_fn


def _format_chat_prompt(
    tokenizer: Any, user_content: str, system_content: str | None = None
) -> str:
    messages: list[dict[str, str]] = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    messages.append({"role": "user", "content": user_content})
    if hasattr(tokenizer, "apply_chat_template"):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    if system_content:
        return f"System: {system_content}\nUser: {user_content}\nAssistant:"
    return f"User: {user_content}\nAssistant:"


def _encode_ids(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return [int(x) for x in ids]


def _score_continuation(
    model: Any,
    prompt_ids: torch.Tensor,
    cont_ids: list[int],
    *,
    past_cache: Any | None = None,
    steer_ctx_factory: Callable[[], Any] = contextlib.nullcontext,
    lora_ctx_factory: Callable[[], Any] = contextlib.nullcontext,
    logits_processor: LogitsProcessorList | None = None,
) -> tuple[float, float]:
    """Return (total_log_prob, mean_token_nll) via exact autoregressive teacher forcing."""
    if not cont_ids:
        return 0.0, 0.0

    device = prompt_ids.device
    total_lp = 0.0
    with torch.no_grad(), steer_ctx_factory(), lora_ctx_factory():
        if past_cache is not None:
            prep = SynapticKVInjector.prepare_inputs_with_kv_cache(model, prompt_ids, past_cache)
            out = model(**prep)
            next_pos = int(past_cache.get_seq_length()) + int(prompt_ids.shape[1])
        else:
            out = model(
                input_ids=prompt_ids,
                attention_mask=torch.ones_like(prompt_ids),
                use_cache=True,
            )
            next_pos = int(prompt_ids.shape[1])

        cur_cache = out.past_key_values
        cur_ids = prompt_ids

        for j, tid in enumerate(cont_ids):
            step_logits = out.logits[:, -1, :]
            if logits_processor is not None and len(logits_processor) > 0:
                step_logits = logits_processor(cur_ids, step_logits)
            log_probs = fn.log_softmax(step_logits.float(), dim=-1)
            total_lp += float(log_probs[0, tid].item())

            if j + 1 < len(cont_ids):
                next_t = torch.tensor([[tid]], dtype=torch.long, device=device)
                cur_ids = torch.cat([cur_ids, next_t], dim=1)
                attn_mask = torch.ones((1, next_pos + 1), dtype=torch.long, device=device)
                pos_ids = torch.tensor([[next_pos]], dtype=torch.long, device=device)
                out = model(
                    input_ids=next_t,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=cur_cache,
                    use_cache=True,
                )
                cur_cache = out.past_key_values
                next_pos += 1

    mean_nll = -total_lp / float(len(cont_ids))
    return total_lp, mean_nll


def _greedy_generate(
    model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *,
    past_cache: Any | None = None,
    steer_ctx_factory: Callable[[], Any] = contextlib.nullcontext,
    lora_ctx_factory: Callable[[], Any] = contextlib.nullcontext,
    logits_processor: LogitsProcessorList | None = None,
    max_new_tokens: int = 28,
) -> str:
    """Run deterministic greedy generation under the exact arm configuration."""
    if past_cache is not None:
        gen_inputs = SynapticKVInjector.prepare_inputs_with_kv_cache(model, prompt_ids, past_cache)
    else:
        gen_inputs = {
            "input_ids": prompt_ids,
            "attention_mask": torch.ones_like(prompt_ids),
        }

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_id, int):
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = eos_id if isinstance(eos_id, int) else 0

    gen_kwargs: dict[str, Any] = {
        **gen_inputs,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "pad_token_id": int(pad_id),
    }
    if logits_processor is not None and len(logits_processor) > 0:
        gen_kwargs["logits_processor"] = logits_processor

    with torch.no_grad(), steer_ctx_factory(), lora_ctx_factory():
        out_ids = model.generate(**gen_kwargs)

    prompt_len = int(prompt_ids.shape[1])
    new_ids = [int(x) for x in out_ids[0, prompt_len:].tolist()]
    return str(tokenizer.decode(new_ids, skip_special_tokens=True)).strip()


def _check_greedy_match(spec: EvalItemSpec, generated_text: str) -> bool:
    gen_low = generated_text.lower()
    has_gold = any(kw in gen_low for kw in spec.gold_keywords)
    has_foil = any(kw in gen_low for kw in spec.foil_keywords)
    if spec.category == "adversarial_false_premise":
        neg_cues = ("not ", "never", "no ", "didn't", "did not", "isn't", "wasn't", "instead")
        has_neg = any(cue in gen_low for cue in neg_cues)
        return bool(has_gold and (not has_foil or has_neg))
    return bool(has_gold and not has_foil)


def _verify_kv_and_rope_parity(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Verify exact single-prefix DynamicCache parity and compose_chunk_caches_with_rope."""
    p1 = "<synaptic_memory_kv_prefix>\n[ENGRAM:fact:1] Alice Mercer visited Rome in May 2024."
    p2 = "\n[ENGRAM:pref:2] Elena Rostova prefers matcha.\n</synaptic_memory_kv_prefix>\n"
    full_prefix = p1 + p2
    query_str = _format_chat_prompt(tokenizer, "Which city did Alice Mercer visit in May 2024?")
    q_ids = torch.tensor(
        [_encode_ids(tokenizer, query_str, add_special_tokens=False)], dtype=torch.long
    )

    # 1. Single-prefix exact parity
    single_cache, l_single = SynapticKVInjector.encode_prefix_cache(model, tokenizer, full_prefix)
    full_ids = torch.tensor(
        [_encode_ids(tokenizer, full_prefix, add_special_tokens=True) + q_ids[0].tolist()],
        dtype=torch.long,
    )
    prep_single = SynapticKVInjector.prepare_inputs_with_kv_cache(model, q_ids, single_cache)
    with torch.no_grad():
        logits_full = model(input_ids=full_ids, use_cache=False).logits[:, -1, :].float()
        logits_single = model(**prep_single).logits[:, -1, :].float()
    single_max_diff = float((logits_full - logits_single).abs().max().item())
    single_cos = float(fn.cosine_similarity(logits_full, logits_single, dim=-1).item())

    # 2. Multi-chunk delta-RoPE composition parity
    c1_ids = torch.tensor([_encode_ids(tokenizer, p1, add_special_tokens=True)], dtype=torch.long)
    c2_ids = torch.tensor([_encode_ids(tokenizer, p2, add_special_tokens=False)], dtype=torch.long)
    with torch.no_grad():
        k1 = model(input_ids=c1_ids, use_cache=True).past_key_values
        k2 = model(input_ids=c2_ids, use_cache=True).past_key_values
    composed = SynapticKVInjector.compose_chunk_caches_with_rope(model, [k1, k2])
    if composed is None:
        return {
            "single_prefix_len": l_single,
            "single_max_abs_diff": round(single_max_diff, 6),
            "single_cosine_sim": round(single_cos, 6),
            "rope_composed": False,
        }
    prep_comp = SynapticKVInjector.prepare_inputs_with_kv_cache(model, q_ids, composed)
    with torch.no_grad():
        logits_comp = model(**prep_comp).logits[:, -1, :].float()
    comp_cos = float(fn.cosine_similarity(logits_full, logits_comp, dim=-1).item())
    keys_rotated = not torch.allclose(
        composed.layers[0].keys[:, :, int(c1_ids.shape[1]) :, :],
        k2.layers[0].keys,
    )
    return {
        "single_prefix_len": l_single,
        "single_max_abs_diff": round(single_max_diff, 6),
        "single_cosine_sim": round(single_cos, 6),
        "rope_composed": True,
        "chunk1_len": int(c1_ids.shape[1]),
        "chunk2_len": int(c2_ids.shape[1]),
        "composed_len": int(composed.get_seq_length()),
        "composed_cosine_sim": round(comp_cos, 6),
        "keys_rotated": bool(keys_rotated),
    }


def _aggregate_arm_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    n = len(records)
    wins = sum(1 for r in records if r["win"])
    greedy_ok = sum(1 for r in records if r["greedy_correct"])
    mean_nll = sum(r["gold_nll"] for r in records) / n
    return {
        "count": n,
        "target_vs_foil_win_rate_pct": round(100.0 * wins / n, 2),
        "mean_gold_nll": round(mean_nll, 4),
        "perplexity": round(math.exp(min(20.0, mean_nll)), 3),
        "greedy_keyword_acc_pct": round(100.0 * greedy_ok / n, 2),
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in records) / n, 1),
        "mean_latency_ms": round(statistics.mean(r["latency_ms"] for r in records), 1),
    }


def _evaluate_model(
    model_id: str,
    expected_family: str,
    scenarios: list[ScenarioSpec],
    hydrated_items: list[HydratedItem],
    embed_fn: Callable[[list[str]], list[list[float]]],
) -> dict[str, Any]:
    print(f"\n=== Loading model: {model_id} (CPU float32, low_cpu_mem_usage) ===", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    load_s = time.perf_counter() - t_load

    reg = ModelProfileRegistry()
    tok_reg = TokenizerRegistry()
    store = TieredIntrinsicStore()
    router = DynamicLoRARouter()
    ctrl = IntrinsicController(
        profile_registry=reg,
        tiered_store=store,
        lora_router=router,
        logit_synthesizer=LogitBiasSynthesizer(tokenizer_registry=tok_reg, profile_registry=reg),
    )
    runtime = IntrinsicModelRuntime(
        controller=ctrl,
        profile_registry=reg,
        tokenizer_registry=tok_reg,
        tiered_store=store,
    )
    profile = runtime.register_hf_model(model_id, model, tokenizer)
    install_lm_head_hook(model)

    print(
        f"Registered {model_id}: family={profile.family.value} (expected={expected_family}), "
        f"layers={profile.num_layers}, hidden={profile.hidden_size}, load={load_s:.2f}s",
        flush=True,
    )

    kv_parity = _verify_kv_and_rope_parity(model, tokenizer)
    print(f"SynapticKV & RoPE parity: {kv_parity}", flush=True)

    t_cal = time.perf_counter()
    projector = runtime.calibrate_model_projector(model_id, embed_fn, rank=24)
    cal_s = time.perf_counter() - t_cal
    print(
        f"Calibrated CrossSpaceProjector: layers={len(projector.layers)}, "
        f"embed_dim={projector.embed_dim}->{projector.hidden_dim} in {cal_s:.2f}s",
        flush=True,
    )

    bench_tenant = "whitebox_bench_tenant"
    adapter_id = f"micro_sleep_{expected_family}"
    consolidated_items = [s.consolidated_summary for s in scenarios]
    t_lora = time.perf_counter()
    lora_metrics = runtime.distill_model_lora(
        model_id,
        adapter_id,
        consolidated_items,
        rank=8,
        steps=8,
        lr=3e-3,
        tenant_id=bench_tenant,
    )
    lora_s = time.perf_counter() - t_lora
    print(
        f"Distilled Micro-Sleep LoRA ({adapter_id}): "
        f"loss {lora_metrics['initial_loss']:.4f} -> {lora_metrics['final_loss']:.4f} in {lora_s:.2f}s",
        flush=True,
    )

    records_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    records_by_arm_cat: dict[str, dict[str, list[dict[str, Any]]]] = {
        arm: {cat: [] for cat in CATEGORIES} for arm in ARMS
    }

    for idx, item in enumerate(hydrated_items, start=1):
        spec_item = item.spec
        packet = item.packet
        user_msg = f"{spec_item.query} Answer concisely in one short sentence."

        minimal_text = _format_chat_prompt(tokenizer, user_msg)
        extrinsic_text = _format_chat_prompt(
            tokenizer,
            user_msg,
            system_content=f"Use these retrieved memories to answer accurately:\n{item.llm_context}",
        )
        minimal_ids = torch.tensor(
            [_encode_ids(tokenizer, minimal_text, add_special_tokens=False)],
            dtype=torch.long,
        )
        extrinsic_ids = torch.tensor(
            [_encode_ids(tokenizer, extrinsic_text, add_special_tokens=False)],
            dtype=torch.long,
        )
        gold_ids = _encode_ids(tokenizer, spec_item.gold_continuation, add_special_tokens=False)
        foil_ids = _encode_ids(tokenizer, spec_item.foil_continuation, add_special_tokens=False)

        # Precompute shared item intrinsic artifacts once per item
        mem_lines: list[str] = []
        mem_pairs: list[tuple[str, float]] = []
        for m in getattr(packet, "all_memories", [])[:8]:
            txt = str(getattr(getattr(m, "record", None), "text", "") or "").strip()
            if txt:
                mem_lines.append(txt)
                rel = float(getattr(m, "relevance_score", 0.5) or 0.5)
                mem_pairs.append((txt, rel))

        focus = "constraint" if getattr(packet, "constraints", None) else "factual"
        caa_layers = profile.resolve_steering_layers(memory_focus=focus)
        caa_vectors = ContrastiveSteeringExtractor.extract(
            model,
            tokenizer,
            user_msg,
            " ".join(mem_lines[:6]),
            caa_layers,
        )
        inj_spec = ctrl.compute_spec(
            packet,
            tenant_id=bench_tenant,
            target_model=model_id,
            caa_vectors=caa_vectors,
        )

        # Calibrated steering vectors (Projector + CAA)
        vectors_by_layer, steer_scale, steer_layers, _steer_src = (
            ctrl.activation_engine.synthesize_steering_vectors_by_layer(
                packet,
                gate_strength=inj_spec.gate_strength,
                target_model=model_id,
                tiered_store=store,
                caa_vectors=caa_vectors,
                layer_indices=inj_spec.steering_layer_indices,
            )
        )

        # SynapticKV DynamicCache (cached by prefix hash)
        past_cache = None
        if inj_spec.canonical_kv_prefix and inj_spec.synaptic_prefix_hash:
            past_cache = store.get_kv_cache(model_id, inj_spec.synaptic_prefix_hash)
            if past_cache is None:
                past_cache, _l_mem = SynapticKVInjector.encode_prefix_cache(
                    model, tokenizer, inj_spec.canonical_kv_prefix
                )
                store.put_kv_cache(
                    model_id,
                    inj_spec.synaptic_prefix_hash,
                    past_cache,
                    1024,
                )

        # kNN-LM datastore
        datastore = KNNMemoryDatastore.build(model, tokenizer, mem_pairs) if mem_pairs else None
        knn_lam = inj_spec.knn_lambda or 0.25

        def _make_steer_ctx(
            _ctrl: IntrinsicController = ctrl,
            _model: Any = model,
            _vecs: dict[int, list[float]] = vectors_by_layer,
            _scale: float = steer_scale,
            _layers: list[int] = steer_layers,
            _gamma: float = inj_spec.steering_decay_gamma,
        ) -> Any:
            if _vecs and _scale > 0.0:
                return _ctrl.activation_engine.steer_model(
                    _model,
                    _vecs,
                    scale=_scale,
                    layer_indices=_layers,
                    decay_gamma=_gamma,
                    last_token_only_prefill=True,
                )
            return contextlib.nullcontext()

        def _make_lora_ctx(
            _runtime: IntrinsicModelRuntime = runtime,
            _adapter_id: str | None = inj_spec.lora_adapter_id,
        ) -> Any:
            if _adapter_id:
                return _runtime.lora_manager.activate_adapter(_adapter_id)
            return contextlib.nullcontext()

        arm_configs: dict[str, dict[str, Any]] = {
            "0_no_memory": {
                "prompt_ids": minimal_ids,
                "past_cache": None,
                "steer_fn": contextlib.nullcontext,
                "lora_fn": contextlib.nullcontext,
                "logits_proc": None,
            },
            "1_extrinsic_rag": {
                "prompt_ids": extrinsic_ids,
                "past_cache": None,
                "steer_fn": contextlib.nullcontext,
                "lora_fn": contextlib.nullcontext,
                "logits_proc": None,
            },
            "2_depth1_logit_bias": {
                "prompt_ids": minimal_ids,
                "past_cache": None,
                "steer_fn": contextlib.nullcontext,
                "lora_fn": contextlib.nullcontext,
                "logits_proc": LogitsProcessorList(
                    [KNNMemoryLogitsProcessor(None, static_logit_bias=inj_spec.logit_bias)]
                )
                if inj_spec.logit_bias
                else None,
            },
            "3_depth1b_knn_lm": {
                "prompt_ids": minimal_ids,
                "past_cache": None,
                "steer_fn": contextlib.nullcontext,
                "lora_fn": contextlib.nullcontext,
                "logits_proc": LogitsProcessorList(
                    [
                        KNNMemoryLogitsProcessor(
                            datastore, base_lambda=knn_lam, static_logit_bias=None
                        )
                    ]
                )
                if datastore is not None and len(datastore) > 0
                else None,
            },
            "4_depth2_steering": {
                "prompt_ids": minimal_ids,
                "past_cache": None,
                "steer_fn": _make_steer_ctx,
                "lora_fn": contextlib.nullcontext,
                "logits_proc": None,
            },
            "5_depth3_synaptic_kv": {
                "prompt_ids": minimal_ids,
                "past_cache": past_cache,
                "steer_fn": contextlib.nullcontext,
                "lora_fn": contextlib.nullcontext,
                "logits_proc": None,
            },
            "6_full_active_cml": {
                "prompt_ids": minimal_ids,
                "past_cache": past_cache,
                "steer_fn": _make_steer_ctx,
                "lora_fn": _make_lora_ctx,
                "logits_proc": LogitsProcessorList(
                    [
                        KNNMemoryLogitsProcessor(
                            datastore,
                            base_lambda=knn_lam,
                            static_logit_bias=inj_spec.logit_bias,
                        )
                    ]
                ),
            },
        }

        for arm in ARMS:
            cfg = arm_configs[arm]
            t_arm = time.perf_counter()
            gold_lp, gold_nll = _score_continuation(
                model,
                cfg["prompt_ids"],
                gold_ids,
                past_cache=cfg["past_cache"],
                steer_ctx_factory=cfg["steer_fn"],
                lora_ctx_factory=cfg["lora_fn"],
                logits_processor=cfg["logits_proc"],
            )
            foil_lp, _foil_nll = _score_continuation(
                model,
                cfg["prompt_ids"],
                foil_ids,
                past_cache=cfg["past_cache"],
                steer_ctx_factory=cfg["steer_fn"],
                lora_ctx_factory=cfg["lora_fn"],
                logits_processor=cfg["logits_proc"],
            )
            gen_text = _greedy_generate(
                model,
                tokenizer,
                cfg["prompt_ids"],
                past_cache=cfg["past_cache"],
                steer_ctx_factory=cfg["steer_fn"],
                lora_ctx_factory=cfg["lora_fn"],
                logits_processor=cfg["logits_proc"],
                max_new_tokens=28,
            )
            lat_ms = (time.perf_counter() - t_arm) * 1000.0
            rec = {
                "item_id": spec_item.item_id,
                "category": spec_item.category,
                "win": bool(gold_lp > foil_lp),
                "gold_log_prob": round(gold_lp, 4),
                "foil_log_prob": round(foil_lp, 4),
                "gold_nll": round(gold_nll, 4),
                "greedy_correct": _check_greedy_match(spec_item, gen_text),
                "generated_text": gen_text,
                "prompt_tokens": int(cfg["prompt_ids"].shape[1]),
                "latency_ms": round(lat_ms, 2),
            }
            records_by_arm[arm].append(rec)
            records_by_arm_cat[arm][spec_item.category].append(rec)

        if idx % 6 == 0 or idx == len(hydrated_items):
            print(f"  [{model_id}] evaluated {idx}/{len(hydrated_items)} items...", flush=True)

    overall_by_arm = {arm: _aggregate_arm_metrics(records_by_arm[arm]) for arm in ARMS}
    by_category = {
        arm: {cat: _aggregate_arm_metrics(records_by_arm_cat[arm][cat]) for cat in CATEGORIES}
        for arm in ARMS
    }

    ext_toks = overall_by_arm["1_extrinsic_rag"]["mean_prompt_tokens"]
    kv_toks = overall_by_arm["5_depth3_synaptic_kv"]["mean_prompt_tokens"]
    prompt_reduction_pct = round(((ext_toks - kv_toks) / max(1e-6, ext_toks)) * 100.0, 2)

    result = {
        "model_id": model_id,
        "architecture_family": profile.family.value,
        "num_layers": profile.num_layers,
        "hidden_size": profile.hidden_size,
        "calibration": {
            "projector_layers": sorted(projector.layers.keys()),
            "embed_dim": projector.embed_dim,
            "hidden_dim": projector.hidden_dim,
            "rank": 24,
            "duration_s": round(cal_s, 2),
        },
        "micro_sleep_lora": {
            **lora_metrics,
            "rank": 8,
            "lr": 2e-3,
            "duration_s": round(lora_s, 2),
        },
        "kv_and_rope_parity": kv_parity,
        "prompt_token_reduction_pct": prompt_reduction_pct,
        "overall_by_arm": overall_by_arm,
        "by_category": by_category,
        "per_item": records_by_arm,
    }

    # Explicitly unload model & runtime to keep peak CPU RAM < 2.5 GB
    del runtime, ctrl, store, router, reg, tok_reg, model, tokenizer
    gc.collect()
    return result


def _print_markdown_report(summary: dict[str, Any]) -> None:
    print("\n# White-Box Multi-Model ActiveCML 4-Depth A/B & Ablation Evaluation\n")
    for model_res in summary["models"]:
        mid = model_res["model_id"]
        fam = model_res["architecture_family"]
        parity = model_res["kv_and_rope_parity"]
        lora = model_res["micro_sleep_lora"]
        print(
            f"## Model: `{mid}` (family=`{fam}`, layers={model_res['num_layers']}, hidden={model_res['hidden_size']})\n"
        )
        print(
            f"- **Projector Calibration**: {len(model_res['calibration']['projector_layers'])} layers, "
            f"`{model_res['calibration']['embed_dim']} -> {model_res['calibration']['hidden_dim']}` "
            f"({model_res['calibration']['duration_s']:.2f}s)"
        )
        print(
            f"- **Micro-Sleep LoRA (`{lora['adapter_id']}`)**: "
            f"loss `{lora['initial_loss']:.4f} -> {lora['final_loss']:.4f}` ({lora['duration_s']:.2f}s)"
        )
        print(
            f"- **SynapticKV & RoPE Parity**: single-prefix `cos_sim={parity['single_cosine_sim']:.6f}` "
            f"(`max_diff={parity['single_max_abs_diff']:.6f}`), "
            f"multi-chunk RoPE `composed_cos_sim={parity.get('composed_cosine_sim', 'N/A')}`, "
            f"`keys_rotated={parity.get('keys_rotated', False)}`"
        )
        print(
            f"- **Prompt Token Reduction (`5_depth3_synaptic_kv` vs `1_extrinsic_rag`)**: "
            f"`-{model_res['prompt_token_reduction_pct']:.1f}%`\n"
        )

        print("### Overall Results Across 24 Items (4 Categories x 6 Scenarios)\n")
        print(
            "| Arm | Target vs Foil Win (%) | Mean Gold NLL | Perplexity | "
            "Greedy Keyword Acc (%) | Prompt Tokens | Mean Latency (ms) |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm in ARMS:
            m = model_res["overall_by_arm"][arm]
            print(
                f"| `{arm}` | {m['target_vs_foil_win_rate_pct']:.1f}% | "
                f"{m['mean_gold_nll']:.4f} | {m['perplexity']:.2f} | "
                f"{m['greedy_keyword_acc_pct']:.1f}% | {m['mean_prompt_tokens']:.1f} | "
                f"{m['mean_latency_ms']:.1f} |"
            )

        print("\n### Per-Category Win Rate (%) & Greedy Keyword Accuracy (%)\n")
        print(
            "| Arm | `factual_recall` | `hard_constraint` | "
            "`state_supersession` | `adversarial_false_premise` |"
        )
        print("| :--- | :---: | :---: | :---: | :---: |")
        for arm in ARMS:
            cells: list[str] = []
            for cat in CATEGORIES:
                cm = model_res["by_category"][arm][cat]
                cells.append(
                    f"{cm['target_vs_foil_win_rate_pct']:.1f}% / {cm['greedy_keyword_acc_pct']:.1f}%"
                )
            print(f"| `{arm}` | {' | '.join(cells)} |")
        print()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="White-box multi-model ActiveCML 4-depth ablation")
    parser.add_argument(
        "--model-filter",
        type=str,
        default="",
        help="Optional substring to run a single model in an isolated process and merge JSON.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    scenarios = _build_scenarios()
    selected_models = [
        (m_id, fam)
        for m_id, fam in MODELS
        if not args.model_filter or args.model_filter.lower() in m_id.lower()
    ]
    if not selected_models:
        raise ValueError(f"No models matched --model-filter={args.model_filter!r}")

    print(
        f"Ingesting {len(scenarios)} scenarios ({sum(len(s.items) for s in scenarios)} total items) "
        "into EmbeddedCognitiveMemoryLayer...",
        flush=True,
    )
    hydrated_items, embed_fn = asyncio.run(_ingest_and_retrieve_all(scenarios))
    print(f"Hydrated {len(hydrated_items)} evaluation items.", flush=True)

    existing_by_id: dict[str, dict[str, Any]] = {}
    prev_elapsed = 0.0
    if args.model_filter and OUTPUT_JSON_PATH.exists():
        try:
            prev_data = json.loads(OUTPUT_JSON_PATH.read_text(encoding="utf-8"))
            prev_elapsed = float(prev_data.get("total_elapsed_s", 0.0) or 0.0)
            for m_entry in prev_data.get("models", []):
                if isinstance(m_entry, dict) and "model_id" in m_entry:
                    existing_by_id[str(m_entry["model_id"])] = m_entry
        except Exception:
            existing_by_id = {}

    for model_id, expected_family in selected_models:
        res = _evaluate_model(model_id, expected_family, scenarios, hydrated_items, embed_fn)
        existing_by_id[model_id] = res

    ordered_results = [existing_by_id[m_id] for m_id, _ in MODELS if m_id in existing_by_id]
    summary = {
        "benchmark": "ActiveCML White-Box Multi-Model 4-Depth A/B & Ablation",
        "device": "cpu",
        "num_scenarios": len(scenarios),
        "num_items_per_model": len(hydrated_items),
        "categories": list(CATEGORIES),
        "arms": list(ARMS),
        "total_elapsed_s": round(prev_elapsed + (time.perf_counter() - t_start), 2),
        "models": ordered_results,
    }

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved structured results to: {OUTPUT_JSON_PATH}", flush=True)

    _print_markdown_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
