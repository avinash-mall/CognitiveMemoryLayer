"""Locomo-Plus evaluation with CML as the RAG backend."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from cml.eval.config import (
    INTRINSIC_MODE_CHOICES,
    LEGACY_JUDGE_SUMMARY_FILENAME,
    SUMMARY_FILENAME,
    WRITE_GATE_AUDIT_FILENAME,
    apply_intrinsic_prompt_prefix,
    ensure_unified_eval_data,
    extract_intrinsic_injection,
    find_repo_root,
    load_repo_dotenv,
)
from cml.eval.types import LocomoEvalConfig

requests: Any | None
HTTPAdapter: type[Any] | None

try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None
else:
    requests = _requests
    HTTPAdapter = _HTTPAdapter

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

_REPO_ROOT = find_repo_root(Path(__file__).resolve()) or Path.cwd()
load_repo_dotenv(_REPO_ROOT)


class _NoopProgress:
    """Fallback progress helper when tqdm is unavailable."""

    def __init__(self, iterable: object | None = None, total: int | None = None, **kwargs) -> None:
        self._iterable = iterable
        self.total = total

    def __iter__(self):
        if self._iterable is None:
            return iter(())
        return iter(self._iterable)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def update(self, n: int = 1) -> None:
        return None

    def write(self, msg: str) -> None:
        print(msg, flush=True)


def _tqdm(iterable: object | None = None, **kwargs):
    if tqdm is None:
        return _NoopProgress(iterable=iterable, total=kwargs.get("total"))
    return tqdm(iterable, **kwargs)


def _progress_write(msg: str) -> None:
    if tqdm is None:
        print(msg, flush=True)
        return
    tqdm.write(msg)


INGESTION_DELAY_SEC = 0.2

# Shared HTTP session for connection reuse across threads
_SESSION: Any = None
_SESSION_REQUESTS_ID: int | None = None


def _get_session() -> Any:
    """Return a shared requests.Session or a requests-like fallback client."""
    global _SESSION, _SESSION_REQUESTS_ID
    if requests is None:
        return None

    requests_lib = cast("Any", requests)
    session_factory = getattr(requests_lib, "Session", None)
    if not callable(session_factory):
        return requests_lib

    requests_id = id(requests_lib)
    if _SESSION is None or requests_id != _SESSION_REQUESTS_ID:
        _SESSION = session_factory()
        _SESSION_REQUESTS_ID = requests_id
        adapter_cls = cast("type[Any] | None", HTTPAdapter)
        if adapter_cls is not None and hasattr(_SESSION, "mount"):
            adapter = adapter_cls(pool_connections=100, pool_maxsize=200)
            _SESSION.mount("http://", adapter)
            _SESSION.mount("https://", adapter)
    return _SESSION


_CML_WRITE_MAX_429_ATTEMPTS = 15
_CML_WRITE_BACKOFF_CAP_SEC = 65
_CML_READ_MAX_429_ATTEMPTS = 15
_CML_READ_BACKOFF_CAP_SEC = 65
QA_READ_DELAY_SEC = 0.05

# QA prompt for all categories (aligned with Locomo-Plus task instructions)
# Improvement Report Section 8.1: category-aware answering with conciseness rules.
# Balanced: encourage conciseness without over-refusing when context is sparse.
# NOTE: The memory store redacts PII (names → [FIRSTNAME_REDACTED], etc.).
# The prompt instructs the model to match redacted placeholders to question entities.
QA_PROMPT = """Based on the retrieved conversation memories above, answer the question below.

IMPORTANT RULES:
1. CONCISE, EXACT SCOPE: Answer directly and concisely in a short phrase or 1 concise sentence using the exact names/titles/terms from the memories (treat nicknames like Mel = Melanie, Cal = Calvin as the same person). Do NOT pad with extra visual background adjectives from `[Shared photo: ...]` captions unless the question specifically asks to describe the photo.
2. MULTI-HOP & LISTS: Synthesize ALL relevant memories across sessions and link indirect clues (e.g. home country, breakup + single parent -> single). Include every item matching the exact asked scope, without padding unrelated general hobbies.
3. DATES & RELATIVE TIME: For "When..." or date/time questions, output ONLY the concise date, period, or duration phrase computed from the spoken `[YYYY-MM-DD]` timestamp:
   - `"yesterday"` / exact day -> `D Month YYYY` (e.g. `7 May 2023`, `10 July 2023`)
   - `"last year"` / specific year or month -> `YYYY` or `Month YYYY` (e.g. `2022`, `June 2023`)
   - `"last week"` -> `The week before D Month YYYY` (using the spoken date of that turn, e.g. `The week before 9 June 2023`)
   - `"last Friday/Saturday/Sunday"` -> `The Friday/Saturday/Sunday before D Month YYYY` (e.g. `The Sunday before 25 May 2023`)
4. COMMON-SENSE & INFERENCE ("Would...", "Likely...", "Could...", "What might...", "considered..."): ALWAYS answer with `"Likely yes, because..."`, `"Likely no, since..."`, or `"<choice>, because..."` using the person's goals, career plans, habits, and values plus world knowledge — NEVER say it was not mentioned!
5. SPEAKER-SWAP & UNMENTIONED REFUSAL (factual questions only, NEVER for Rule 4 questions): Verify WHO actually did/owned/said the asked thing! If a factual question asks about a specific past event, pet, object, or action of Person A that was ONLY true of Person B (speaker-swap), OR has zero supporting mention in the memories, do NOT answer with Person B's details or say "No, Person B did it" — reply ONLY: `This information was not mentioned in the conversation.`

Format your response as:
Reasoning: <1-3 brief lines checking speaker attribution, multi-hop clues, or date math>
Final Answer: <concise answer, date phrase, or exact refusal>

Question: {}"""

COGNITIVE_PROMPT = """Based on the retrieved past conversation memories above, continue the dialogue naturally.
This is a memory-aware dialogue setting: check "Relevant Past Experiences & Implicit Constraints", "Known Facts", and "Recent Events" closely to find the specific earlier experience, mishap, scare, injury, allergy, habit, goal, or boundary that implicitly explains or connects to the speaker's remark below, and explicitly reference or connect to that concrete past detail in your reply using the speakers' real names.

{}

Format your response as:
Reasoning: <1-2 lines identifying the specific past memory/event that explains or connects to this remark>
Final Answer: <natural 1-3 sentence conversational reply explicitly connecting to that concrete past experience>"""


def infer_sample_speakers(sample: dict) -> tuple[str, str]:
    """Return (speaker_a, speaker_b) for a LoCoMo / LoCoMo-Plus sample."""
    sa = str(sample.get("speaker_a") or "").strip()
    sb = str(sample.get("speaker_b") or "").strip()
    if sa and sb and sa != "A" and sb != "B":
        return sa, sb
    seen: list[str] = []
    for line in str(sample.get("input_prompt") or "").splitlines():
        m = re.match(r'^([A-Z][a-zA-Z0-9_-]{1,25})\s+said,\s*"', line.strip())
        if m:
            spk = m.group(1).strip()
            if spk not in seen:
                seen.append(spk)
            if len(seen) >= 2:
                return seen[0], seen[1]
    return sa or "A", sb or "B"


def format_cognitive_trigger_and_prompt(sample: dict, effective_context: str) -> tuple[str, str]:
    """Map raw A:/B: in Cognitive trigger_query to real conversation speaker names and build prompt.

    Returns ``(mapped_read_query, full_user_prompt)``.
    """
    raw_trigger = str(sample.get("trigger") or "").strip()
    speaker_a, speaker_b = infer_sample_speakers(sample)
    mapped_lines: list[str] = []
    last_speaker = speaker_a
    for raw_ln in raw_trigger.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("A:"):
            last_speaker = speaker_a
            mapped_lines.append(f"{speaker_a}: {ln[2:].strip()}")
        elif ln.startswith("B:"):
            last_speaker = speaker_b
            mapped_lines.append(f"{speaker_b}: {ln[2:].strip()}")
        else:
            mapped_lines.append(ln)
    mapped_trigger = "\n".join(mapped_lines) if mapped_lines else raw_trigger
    responder = speaker_b if last_speaker == speaker_a else speaker_a
    if responder in ("A", "B"):
        prompt = effective_context + "\n\n" + COGNITIVE_PROMPT.format(mapped_trigger)
        return mapped_trigger, prompt

    cog_body = (
        f"Based on the retrieved past conversation memories above between {speaker_a} and {speaker_b}, "
        f"continue the dialogue naturally as {responder} replying to {last_speaker}.\n"
        f'This is a memory-aware dialogue setting: check "Relevant Past Experiences & Implicit Constraints" '
        f'and "Recent Events" closely to find the specific earlier incident, mishap, scare, injury, diagnosis, '
        f"allergy, habit change, or personal rule of {last_speaker} that implicitly explains their remark below. "
        f"In your reply, explicitly recall BOTH that concrete past cause/incident AND the change/habit {last_speaker} "
        f"adopted from it (do NOT invent unmentioned past events).\n\n"
        f"{mapped_trigger}\n\n"
        f"Format your response as:\n"
        f"Reasoning: <1-2 lines naming the exact past incident and habit/rule of {last_speaker} from the memories>\n"
        f"Final Answer: <natural 1-3 sentence conversational reply directly addressing {last_speaker} (do not prefix with '{responder}:') that explicitly connects to that specific past incident and habit/rule>"
    )
    return mapped_trigger, effective_context + "\n\n" + cog_body


# Answer markers used by reasoning models (ordered by specificity)
_ANSWER_MARKERS = [
    "Short answer:",
    "Final Answer:",
    "Answer:",
    "Therefore,",
    "In summary:",
    "In conclusion:",
    "The answer is:",
    "Based on the context,",
    "Based on the conversation,",
]


def _extract_answer(raw: str) -> str:
    """Strip chain-of-thought wrapper from a prediction, returning just the answer.

    Critical: never return empty string when the raw input is non-empty.
    The judge needs *something* to evaluate.
    """
    if not raw:
        return raw
    text = raw.strip()
    if not text:
        return text

    # Priority 0: Explicit structured "Final Answer:" marker (always extract regardless of length ratio)
    m_final = re.search(
        r"(?:^|\n)\s*(?:\*\*|#+\s*)?Final\s+Answer\s*(?:\*\*)?\s*:\s*(.+)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m_final:
        extracted_final = m_final.group(1).strip()
        if extracted_final:
            return extracted_final

    # Handle <think>...</think> blocks (may be nested or repeated)
    if "<think>" in text:
        parts = text.split("</think>")
        if len(parts) > 1:
            after_think = parts[-1].strip()
            if after_think:
                # Still check for answer markers in the post-think section
                for marker in _ANSWER_MARKERS:
                    idx = after_think.find(marker)
                    if idx != -1:
                        answer = after_think[idx + len(marker) :].strip()
                        if answer:
                            return answer
                return after_think
            # All content was inside <think> — return last think block content
            # so the judge has something to evaluate
            return parts[-2].replace("<think>", "").strip() or text
        # Unclosed <think> (model truncated before emitting </think>): strip the
        # opening marker so the judge never receives a raw <think> tag as the answer.
        return text.split("<think>", 1)[-1].strip() or text

    # Handle various reasoning prefixes
    _reasoning_prefixes = (
        "Thinking Process:",
        "**Thinking Process",
        "Let me think",
        "Let me analyze",
        "Step 1:",
        "**Step 1",
        "First, let me",
        "I need to",
    )
    is_reasoning = any(text.startswith(p) for p in _reasoning_prefixes)

    if is_reasoning:
        # Try to find an explicit answer marker
        for marker in _ANSWER_MARKERS:
            idx = text.rfind(marker)
            if idx != -1:
                answer = text[idx + len(marker) :].strip()
                # Clean trailing markers or bullet formatting
                if answer:
                    return answer
        # Fallback: return last non-reasoning paragraph
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if paragraphs:
            # Walk backwards to find first non-bullet, non-reasoning paragraph
            for para in reversed(paragraphs):
                if not para.startswith(("*", "-", "1.", "2.", "3.", "##", "**Step")):
                    return para
            # All paragraphs are bullet lists — return the last one anyway
            return paragraphs[-1]

    # Even for non-reasoning text, check if there's an explicit answer marker
    # (some models wrap short reasoning then give "Answer: X")
    for marker in _ANSWER_MARKERS[:3]:  # Only check the most explicit markers
        idx = text.rfind(marker)
        if idx != -1 and idx > len(text) // 3:  # Marker should be in latter part
            answer = text[idx + len(marker) :].strip()
            if answer and len(answer) < len(text) * 0.8:  # Answer should be shorter than full text
                return answer

    return text


_DATE_FORMATS = [
    "%B %d, %Y",  # "January 15, 2024"
    "%b %d, %Y",  # "Jan 15, 2024"
    "%Y-%m-%d",  # "2024-01-15"
    "%m/%d/%Y",  # "01/15/2024"
    "%d %B %Y",  # "15 January 2024"
    "%B %d %Y",  # "January 15 2024" (no comma)
    "%I:%M %p on %d %B, %Y",  # "02:30 PM on 15 January, 2024" (Locomo session format)
]


def _parse_date_str(date_str: str | None) -> datetime | None:
    """Best-effort parse of a LoCoMo-Plus DATE string into a UTC datetime."""
    if not date_str:
        return None
    cleaned = date_str.strip().rstrip(".")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _ensure_eval_dependencies() -> None:
    if requests is None:
        raise ImportError(
            "Evaluation dependency missing: requests. Install with: "
            'pip install "cognitive-memory-layer[eval]"'
        )
    if tqdm is None:
        raise ImportError(
            "Evaluation dependency missing: tqdm. Install with: "
            'pip install "cognitive-memory-layer[eval]"'
        )
    try:
        import_module("openai")
    except ImportError as exc:
        raise ImportError(
            "Evaluation dependency missing: openai. Install with: "
            'pip install "cognitive-memory-layer[eval]"'
        ) from exc


def _ensure_locomo_plus_path(repo_root: Path | None = None) -> bool:
    """Add evaluation/locomo_plus to sys.path if found. Returns True if available."""
    root = repo_root or _REPO_ROOT
    locomo_plus = root / "evaluation" / "locomo_plus"
    if locomo_plus.is_dir():
        if str(locomo_plus) not in sys.path:
            sys.path.insert(0, str(locomo_plus))
        return True
    return False


def _load_unified_samples_builtin(data_file: str) -> list[dict]:
    """Built-in fallback for task_eval.utils.load_unified_samples."""
    path = Path(data_file)
    if not path.exists():
        raise FileNotFoundError(f"Unified input file not found: {data_file}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Unified input JSON must be a list of samples.")
    return data


COGNITIVE_AXES: tuple[str, ...] = ("causal", "state", "goal", "value")

_AXIS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "causal": (
        "because",
        "accident",
        "allergic",
        "allergy",
        "injured",
        "injury",
        "hurt",
        "sick",
        "poisoning",
        "hospital",
        "broke",
        "burned",
        "scare",
        "mishap",
        "crash",
        "fainted",
        "diagnos",
        "doctor",
        "surgery",
        "caused",
        "ever since",
        "trauma",
        "stung",
        "bitten",
        "sprained",
        "infection",
        "migraine",
        "panic",
    ),
    "state": (
        "used to",
        "no longer",
        "stopped",
        "quit",
        "moved to",
        "relocated",
        "switched",
        "broke up",
        "divorced",
        "retired",
        "sold my",
        "sold the",
        "anymore",
        "gave up",
        "graduated",
        "promoted",
        "changed jobs",
        "new job",
        "pregnant",
        "engaged",
        "adopted",
        "passed away",
        "recovering",
    ),
    "goal": (
        "goal",
        "plan to",
        "planning to",
        "saving",
        "save up",
        "budget",
        "training for",
        "preparing for",
        "studying for",
        "aiming",
        "aspire",
        "working toward",
        "target",
        "marathon",
        "application",
        "interview",
        "deadline",
        "exam",
        "audition",
        "tournament",
        "resolution",
        "next month",
        "hope to",
    ),
    "value": (
        "value",
        "believe",
        "belief",
        "principle",
        "ethic",
        "moral",
        "vegan",
        "vegetarian",
        "halal",
        "kosher",
        "religion",
        "spiritual",
        "boundary",
        "boundaries",
        "compromise",
        "stand for",
        "sustainab",
        "environment",
        "cruelty-free",
        "privacy",
        "honesty",
        "tradition",
        "philosophy",
        "strict rule",
        "refuse to",
        "against my",
    ),
}


def _normalize_relation_type(raw_rel: Any) -> str:
    """Normalize a Cognitive relation_type into ('causal', 'state', 'goal', 'value') or ''."""
    if raw_rel is None:
        return ""
    cleaned = str(raw_rel).strip().lower()
    if not cleaned:
        return ""
    if cleaned in COGNITIVE_AXES:
        return cleaned
    for axis in COGNITIVE_AXES:
        if axis in cleaned:
            return axis
    return ""


def _infer_cognitive_axis(question: str, evidence_or_cue: str = "") -> str:
    """Deterministic keyword classifier fallback for 4-axis Cognitive queries."""
    combined = f"{question or ''} {evidence_or_cue or ''}".lower()
    scores: dict[str, int] = {axis: 0 for axis in COGNITIVE_AXES}
    for axis in COGNITIVE_AXES:
        for kw in _AXIS_KEYWORDS[axis]:
            if kw in combined:
                scores[axis] += 2 if " " in kw else 1
    best_axis = "causal"
    best_score = 0
    for axis in COGNITIVE_AXES:
        if scores[axis] > best_score:
            best_score = scores[axis]
            best_axis = axis
    return best_axis


def _norm_lookup_text(text: str, strip_speakers: bool = False) -> str:
    lines: list[str] = []
    for raw_ln in str(text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if strip_speakers:
            ln = re.sub(r"^[A-Za-z][A-Za-z0-9_.'\s-]{0,25}:\s*", "", ln)
        lines.append(ln)
    joined = " ".join(lines)
    joined = re.sub(r"[^\w\s]", " ", joined.lower())
    return re.sub(r"\s+", " ", joined).strip()


def _find_locomo_plus_path(
    unified_file: Path | None = None, repo_root: Path | None = None
) -> Path | None:
    candidates: list[Path] = []
    if unified_file is not None:
        candidates.append(Path(unified_file).resolve(strict=False).parent / "locomo_plus.json")
    root = repo_root or _REPO_ROOT
    candidates.append(root / "evaluation" / "locomo_plus" / "data" / "locomo_plus.json")
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def enrich_cognitive_samples(
    samples: list[dict],
    unified_file: Path | None = None,
    repo_root: Path | None = None,
) -> list[dict]:
    """Ensure every Cognitive sample has relation_type ('causal'|'state'|'goal'|'value')
    plus cue_dialogue and time_gap when available in locomo_plus.json, falling back to
    _infer_cognitive_axis when locomo_plus.json is absent or unmatched.
    """
    plus_path = _find_locomo_plus_path(unified_file=unified_file, repo_root=repo_root)
    by_exact: dict[str, list[dict]] = {}
    by_stripped: dict[str, list[dict]] = {}
    if plus_path is not None:
        try:
            raw_plus = json.loads(plus_path.read_text(encoding="utf-8"))
            if isinstance(raw_plus, list):
                for item in raw_plus:
                    if not isinstance(item, dict):
                        continue
                    trig = str(
                        item.get("trigger_query")
                        or item.get("trigger")
                        or item.get("question")
                        or ""
                    )
                    if not trig.strip():
                        continue
                    k_exact = _norm_lookup_text(trig, strip_speakers=False)
                    k_strip = _norm_lookup_text(trig, strip_speakers=True)
                    if k_exact:
                        by_exact.setdefault(k_exact, []).append(item)
                    if k_strip:
                        by_stripped.setdefault(k_strip, []).append(item)
        except (json.JSONDecodeError, OSError):
            pass

    for sample in samples:
        if not isinstance(sample, dict) or sample.get("category") != "Cognitive":
            continue
        rel = _normalize_relation_type(sample.get("relation_type"))
        query = str(
            sample.get("trigger") or sample.get("question") or sample.get("question_input") or ""
        )
        need_match = not rel or not sample.get("cue_dialogue") or not sample.get("time_gap")
        matched_item: dict | None = None
        if need_match and query.strip():
            k_exact = _norm_lookup_text(query, strip_speakers=False)
            k_strip = _norm_lookup_text(query, strip_speakers=True)
            cands = by_exact.get(k_exact) or by_stripped.get(k_strip) or []
            if len(cands) == 1:
                matched_item = cands[0]
            elif len(cands) > 1:
                ev_norm = _norm_lookup_text(
                    str(sample.get("cue_dialogue") or sample.get("evidence") or ""),
                    strip_speakers=True,
                )
                for c in cands:
                    c_cue = _norm_lookup_text(str(c.get("cue_dialogue") or ""), strip_speakers=True)
                    if ev_norm and c_cue and (c_cue in ev_norm or ev_norm in c_cue):
                        matched_item = c
                        break
                if matched_item is None:
                    matched_item = cands[0]

        if matched_item is not None:
            if not rel:
                rel = _normalize_relation_type(
                    matched_item.get("relation_type")
                    or matched_item.get("axis")
                    or matched_item.get("relation")
                    or matched_item.get("type")
                )
            if not sample.get("cue_dialogue") and matched_item.get("cue_dialogue"):
                sample["cue_dialogue"] = matched_item["cue_dialogue"]
            if not sample.get("time_gap") and matched_item.get("time_gap"):
                sample["time_gap"] = matched_item["time_gap"]

        if not rel:
            rel = _infer_cognitive_axis(
                query,
                str(sample.get("cue_dialogue") or sample.get("evidence") or ""),
            )
        sample["relation_type"] = rel
    return samples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Locomo-Plus unified eval with CML; QA uses LLM from .env (LLM_EVAL__* or LLM_INTERNAL__*)"
    )
    p.add_argument(
        "--unified-file", type=str, required=True, help="Path to unified_input_samples_v2.json"
    )
    p.add_argument("--out-dir", type=str, default="evaluation/outputs/locomo_plus")
    p.add_argument(
        "--cml-url", type=str, default=os.environ.get("CML_BASE_URL", "http://localhost:8000")
    )
    p.add_argument("--cml-api-key", type=str, default=os.environ.get("CML_API_KEY", "test-key"))
    p.add_argument("--max-results", type=int, default=25)
    p.add_argument("--limit-samples", type=int, default=None)
    p.add_argument(
        "--tenant-prefix",
        type=str,
        default="lp",
        help=(
            "Tenant namespace for this run (default 'lp'). Tenants are "
            "{prefix}-{conversation_index}, and the index is relative to the "
            "--unified-file passed, so two runs over different files collide and the "
            "second retrieves against the first's memories. Use a fresh prefix per run."
        ),
    )
    p.add_argument("--skip-ingestion", action="store_true")
    p.add_argument(
        "--skip-consolidation",
        action="store_true",
        help="Skip consolidation and reconsolidation between Phase A and Phase B",
    )
    p.add_argument(
        "--score-only", action="store_true", help="Run only Phase C (judge) on existing predictions"
    )
    p.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip Phase C LLM-as-judge and write retrieval/audit summary only",
    )
    p.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Proceed even if CML health or components report degraded/error status",
    )
    p.add_argument(
        "--judge-model",
        type=str,
        default=os.environ.get("LLM_EVAL__MODEL")
        or os.environ.get("LLM_INTERNAL__MODEL", "gpt-4o-mini"),
        help="Model for LLM-as-judge (default: LLM_EVAL__MODEL or LLM_INTERNAL__MODEL from .env or gpt-4o-mini)",
    )
    p.add_argument("--verbose", action="store_true", help="Emit per-sample retrieval diagnostics")
    p.add_argument(
        "--ingestion-workers",
        type=int,
        default=20,
        metavar="N",
        help="Number of concurrent workers for Phase A ingestion (default 20)",
    )
    p.add_argument(
        "--qa-backend",
        type=str,
        default="openai_compatible",
        choices=["openai_compatible", "vllm"],
        help=(
            "Backend for Phase B QA inference. "
            "'openai_compatible' calls LLM_EVAL__BASE_URL via HTTP (default). "
            "'vllm' loads the model in-process on GPU and batches all prompts in one pass."
        ),
    )
    p.add_argument(
        "--judge-backend",
        type=str,
        default="call_llm",
        choices=["call_llm", "call_vllm"],
        help=(
            "Backend for Phase C LLM-as-judge. "
            "'call_llm' uses OpenAI-compatible HTTP API (default). "
            "'call_vllm' runs inference in-process on GPU."
        ),
    )
    p.add_argument(
        "--intrinsic-mode",
        type=str,
        default="off",
        choices=list(INTRINSIC_MODE_CHOICES),
        help="ActiveCML intrinsic injection mode ('off', 'prefix', 'logit', 'full')",
    )
    return p.parse_args(argv)


def _parse_input_prompt_into_turns(input_prompt: str) -> list[tuple[str, str, str | None]]:
    """
    Parse input_prompt into (session_id, content, timestamp) tuples for CML ingestion.
    Preserves multi-line quoted turns (e.g. embedded [shares a photo ...]) AND preserves
    `and shared <blip_caption>` image descriptions as `[Shared photo: ...]`.
    Returns list of (session_id, content, date_str).
    """
    turns: list[tuple[str, str, str | None]] = []
    current_session = "session_1"
    current_date: str | None = None
    session_counter = 1

    # First, join multi-line turns where a `Speaker said, "` line wraps onto a continuation line
    merged_lines: list[str] = []
    pending_turn = ""
    _new_line_boundary_re = re.compile(
        r'^(?:DATE:|CONVERSATION:|Question:|Below is a conversation|[A-Z][a-zA-Z0-9_.\'\s-]{0,30}\s+said,\s*")'
    )
    for raw_line in input_prompt.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if pending_turn:
            if _new_line_boundary_re.match(stripped):
                merged_lines.append(pending_turn)
                pending_turn = ""
            else:
                pending_turn = f"{pending_turn} {stripped}"
                if stripped.endswith('"') or '" and shared ' in pending_turn:
                    merged_lines.append(pending_turn)
                    pending_turn = ""
                continue
        if re.match(r'^.+?\s+said,\s*"', stripped) and not (
            re.search(r'"(?:\s+and shared .+)?\.?\s*$', stripped) and stripped.count('"') >= 2
        ):
            pending_turn = stripped
        else:
            merged_lines.append(stripped)
    if pending_turn:
        merged_lines.append(pending_turn)

    for line in merged_lines:
        if line.startswith("DATE:"):
            current_date = line[5:].strip()
            current_session = f"session_{session_counter}"
            session_counter += 1
            continue
        if line == "CONVERSATION:" or line.startswith("Below is a conversation"):
            continue
        if line.startswith("Question:"):
            break
        m = re.match(r'^(.+?) said, "(.*)"(?:\s+and shared (.+?))?\.?\s*$', line)
        if m:
            speaker = m.group(1).strip()
            text = m.group(2).strip()
            shared_caption = (m.group(3) or "").strip().rstrip(".")
            if shared_caption:
                content = (
                    f"{speaker}: {text} [Shared photo: {shared_caption}]"
                    if text
                    else f"{speaker}: [Shared photo: {shared_caption}]"
                )
            else:
                content = f"{speaker}: {text}"
            turns.append((current_session, content, current_date))
    return turns


def _strip_cognitive_trigger_turns(
    sample: dict,
    turns: list[tuple[str, str, str | None]],
    turn_timestamps: list[Any],
) -> tuple[list[tuple[str, str, str | None]], list[Any]]:
    """Remove trailing future trigger_query turn(s) from Cognitive samples before ingestion
    so the future trigger remark never self-contaminates memory retrieval or consolidation."""
    if sample.get("category") != "Cognitive" or not turns:
        return turns, turn_timestamps
    raw_trigger = str(sample.get("trigger") or "").strip()
    if not raw_trigger:
        return turns, turn_timestamps
    trig_bodies = [
        re.sub(r"^[AB]:\s*", "", ln.strip())
        for ln in raw_trigger.splitlines()
        if ln.strip() and re.match(r"^[AB]:", ln.strip())
    ]
    if not trig_bodies:
        trig_bodies = [raw_trigger]
    k = len(trig_bodies)
    if k <= len(turns):
        tail = turns[-k:]
        if all(
            tb[:28].lower() in t_content.lower()
            for tb, (_, t_content, _) in zip(trig_bodies, tail, strict=False)
        ):
            trimmed_turns = turns[:-k]
            trimmed_ts = (
                turn_timestamps[:-k]
                if len(turn_timestamps) >= len(turns)
                else turn_timestamps[: len(trimmed_turns)]
            )
            return trimmed_turns, trimmed_ts
    return turns, turn_timestamps


def _safe_json_dict(resp: Any) -> dict[str, Any]:
    try:
        data = resp.json()
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _request_exceptions() -> tuple[type[Exception], ...]:
    excs: list[type[Exception]] = [ConnectionError, TimeoutError, OSError]
    req_exc = getattr(requests, "exceptions", None)
    if req_exc is not None:
        base_exc = getattr(req_exc, "RequestException", None)
        if isinstance(base_exc, type) and issubclass(base_exc, Exception):
            excs.append(base_exc)
    return tuple(excs)


def _extract_component_statuses(payload: Any) -> list[tuple[str, str]]:
    """Extract (component_name, lowercased_status) pairs from health/dashboard payloads."""
    found: list[tuple[str, str]] = []
    if isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, dict):
                name = str(
                    entry.get("name")
                    or entry.get("component")
                    or entry.get("service")
                    or entry.get("id")
                    or "unknown"
                )
                status = str(entry.get("status") or entry.get("state") or "").strip().lower()
                if status:
                    found.append((name, status))
    elif isinstance(payload, dict):
        if isinstance(payload.get("components"), (list, dict)):
            found.extend(_extract_component_statuses(payload["components"]))
        else:
            for key, val in payload.items():
                if key in ("status", "version", "timestamp", "uptime"):
                    continue
                if isinstance(val, dict) and ("status" in val or "state" in val):
                    status = str(val.get("status") or val.get("state") or "").strip().lower()
                    if status:
                        found.append((str(key), status))
                elif isinstance(val, str) and val.strip().lower() in (
                    "healthy",
                    "ok",
                    "degraded",
                    "error",
                    "unhealthy",
                    "down",
                    "unavailable",
                    "failed",
                ):
                    found.append((str(key), val.strip().lower()))
    return found


def check_server_preflight(
    cml_url: str,
    cml_api_key: str,
    allow_degraded: bool = False,
) -> dict[str, Any]:
    """Verify CML server /api/v1/health is 'healthy' and check /api/v1/dashboard/components
    when accessible with the provided API key. Fails fast on degraded/error unless allow_degraded=True.
    """
    session = _get_session()
    if session is None:
        raise RuntimeError("CML preflight failed: requests library is unavailable.")
    base = cml_url.rstrip("/")
    headers = {"X-API-Key": cml_api_key}
    health_url = f"{base}/api/v1/health"
    degraded_reasons: list[str] = []

    try:
        health_resp = session.get(health_url, headers=headers, timeout=15)
    except _request_exceptions() as exc:
        raise RuntimeError(f"CML preflight failed: cannot reach {health_url}: {exc}") from exc

    health_body = _safe_json_dict(health_resp)
    health_status = str(health_body.get("status") or "").strip().lower()
    if health_resp.status_code != 200 or health_status != "healthy":
        degraded_reasons.append(
            f"/api/v1/health returned HTTP {health_resp.status_code} with status={health_status or 'missing'!r}"
        )

    bad_statuses = {"error", "degraded", "unhealthy", "down", "unavailable", "failed"}
    for comp_name, comp_status in _extract_component_statuses(health_body):
        if comp_status in bad_statuses:
            degraded_reasons.append(f"health.{comp_name}={comp_status}")

    comp_url = f"{base}/api/v1/dashboard/components"
    try:
        comp_resp = session.get(comp_url, headers=headers, timeout=15)
    except _request_exceptions():
        comp_resp = None

    if comp_resp is not None and comp_resp.status_code not in (401, 403, 404):
        if comp_resp.status_code == 200:
            comp_body: Any
            try:
                comp_body = comp_resp.json()
            except Exception:
                comp_body = {}
            for comp_name, comp_status in _extract_component_statuses(comp_body):
                if comp_status in bad_statuses:
                    degraded_reasons.append(f"component.{comp_name}={comp_status}")

    if degraded_reasons:
        joined = "; ".join(degraded_reasons)
        if not allow_degraded:
            raise RuntimeError(
                f"CML server preflight failed ({joined}). "
                "Fix the backend components or pass --allow-degraded to override."
            )
        print(
            f"[Preflight] Warning: CML reported degraded state ({joined}); "
            "proceeding because --allow-degraded is set.",
            flush=True,
        )
    return {
        "ok": True,
        "degraded": bool(degraded_reasons),
        "reasons": degraded_reasons,
        "health": health_body,
    }


def _cml_write(
    base_url: str,
    api_key: str,
    tenant_id: str,
    content: str,
    session_id: str,
    metadata: dict,
    turn_id: str,
    timestamp: str | None = None,
) -> dict[str, Any]:
    requests_lib = cast("Any", requests)
    url = f"{base_url.rstrip('/')}/api/v1/memory/write"
    payload: dict = {
        "content": content,
        "session_id": session_id,
        "metadata": metadata,
        "turn_id": turn_id,
    }
    if timestamp is not None:
        payload["timestamp"] = timestamp
    headers = {"X-API-Key": api_key, "X-Tenant-ID": tenant_id, "X-Eval-Mode": "true"}
    write_timeout = 180  # Allow time for first-request embedding model load
    write_retries = 3  # Retry on connection errors (e.g. server busy, model loading)
    for retry in range(write_retries):
        for attempt in range(_CML_WRITE_MAX_429_ATTEMPTS):
            try:
                resp = _get_session().post(
                    url, json=payload, headers=headers, timeout=write_timeout
                )
                if resp.status_code in [429, 500]:
                    if attempt == _CML_WRITE_MAX_429_ATTEMPTS - 1:
                        resp.raise_for_status()
                    wait = min(_CML_WRITE_BACKOFF_CAP_SEC, 5 * (2**attempt))
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                body = _safe_json_dict(resp)
                outcome = str(body.get("eval_outcome") or "").strip().lower()
                reason = str(body.get("eval_reason") or "")
                if outcome not in ("stored", "skipped"):
                    ev_out = body.get("eval_outcomes")
                    if isinstance(ev_out, dict):
                        outcome = (
                            "skipped"
                            if int(ev_out.get("skipped", 0)) > 0
                            and int(ev_out.get("stored", 0)) == 0
                            else "stored"
                        )
                    elif isinstance(body.get("stored"), bool):
                        outcome = "stored" if body["stored"] else "skipped"
                    elif "memory_id" in body or "chunks_created" in body:
                        has_mem = (
                            bool(body.get("memory_id")) or int(body.get("chunks_created") or 0) > 0
                        )
                        outcome = "stored" if has_mem else "skipped"
                    else:
                        outcome = "stored"
                return {
                    "turn_id": turn_id,
                    "session_id": session_id,
                    "eval_outcome": outcome,
                    "eval_reason": reason,
                }
            except (requests_lib.exceptions.ConnectionError, OSError):
                if retry < write_retries - 1:
                    time.sleep(5 * (retry + 1))
                    break
                raise
    return {
        "turn_id": turn_id,
        "session_id": session_id,
        "eval_outcome": "stored",
        "eval_reason": "",
    }


_WRITE_BATCH_SIZE = 50  # Turns per HTTP request for batch ingestion


def _cml_write_batch(
    base_url: str,
    api_key: str,
    tenant_id: str,
    turns: list[dict],
) -> dict[str, Any]:
    """Write multiple turns in a single HTTP call using the batch endpoint."""
    requests_lib = cast("Any", requests)
    url = f"{base_url.rstrip('/')}/api/v1/memory/write_batch"
    headers = {"X-API-Key": api_key, "X-Tenant-ID": tenant_id, "X-Eval-Mode": "true"}
    # A 50-turn batch is processed turn-by-turn server-side; under LLM contention
    # a single batch legitimately takes >300s, and an unretried client timeout used
    # to abandon the rest of the conversation (and, via as_completed, zombie the
    # whole run). The server keeps processing a timed-out batch, so a retry is
    # absorbed by the write gate's duplicate detection rather than double-storing.
    write_timeout = 1800
    write_retries = 3
    payload = {"turns": turns}
    for retry in range(write_retries):
        for attempt in range(_CML_WRITE_MAX_429_ATTEMPTS):
            try:
                resp = _get_session().post(
                    url, json=payload, headers=headers, timeout=write_timeout
                )
                if resp.status_code in [429, 500]:
                    if attempt == _CML_WRITE_MAX_429_ATTEMPTS - 1:
                        resp.raise_for_status()
                    wait = min(_CML_WRITE_BACKOFF_CAP_SEC, 5 * (2**attempt))
                    time.sleep(wait)
                    continue
                if resp.status_code == 404:
                    # Server doesn't have batch endpoint — fall back to single writes
                    fallback_details: list[dict[str, Any]] = []
                    for turn in turns:
                        detail = _cml_write(
                            base_url,
                            api_key,
                            tenant_id,
                            turn["content"],
                            turn.get("session_id", ""),
                            turn.get("metadata", {}),
                            turn.get("turn_id", ""),
                            timestamp=turn.get("timestamp"),
                        )
                        fallback_details.append(detail)
                    stored_fb = sum(
                        1 for d in fallback_details if d.get("eval_outcome") == "stored"
                    )
                    skipped_fb = sum(
                        1 for d in fallback_details if d.get("eval_outcome") == "skipped"
                    )
                    return {
                        "eval_outcomes": {"stored": stored_fb, "skipped": skipped_fb},
                        "eval_details": fallback_details,
                    }
                resp.raise_for_status()
                body = _safe_json_dict(resp)
                raw_details = body.get("eval_details")
                details: list[dict[str, Any]] = (
                    [d for d in raw_details if isinstance(d, dict)]
                    if isinstance(raw_details, list)
                    else []
                )
                raw_outcomes = body.get("eval_outcomes")
                if isinstance(raw_outcomes, dict):
                    stored_n = int(raw_outcomes.get("stored", 0))
                    skipped_n = int(raw_outcomes.get("skipped", 0))
                elif details:
                    stored_n = sum(1 for d in details if d.get("eval_outcome") == "stored")
                    skipped_n = sum(1 for d in details if d.get("eval_outcome") == "skipped")
                else:
                    stored_n = len(turns)
                    skipped_n = 0
                return {
                    "eval_outcomes": {"stored": stored_n, "skipped": skipped_n},
                    "eval_details": details,
                }
            except (
                requests_lib.exceptions.ConnectionError,
                requests_lib.exceptions.Timeout,
                OSError,
            ):
                if retry < write_retries - 1:
                    time.sleep(5 * (retry + 1))
                    break
                raise
    return {"eval_outcomes": {"stored": len(turns), "skipped": 0}, "eval_details": []}


def _dashboard_post(
    base_url: str,
    api_key: str,
    path: str,
    body: dict,
    max_attempts: int = 5,
    backoff_cap_sec: int = 30,
) -> dict:
    """POST to a dashboard endpoint; raises on non-2xx. Used for legacy fallback consolidation."""
    requests_lib = cast("Any", requests)
    url = f"{base_url.rstrip('/')}/api/v1/dashboard{path}"
    headers = {
        "X-API-Key": api_key,
        "Content-Type": "application/json",
        "X-Requested-With": "XMLHttpRequest",
    }
    last_resp = None
    for attempt in range(max_attempts):
        resp = _get_session().post(url, json=body, headers=headers, timeout=120)
        last_resp = resp
        if resp.status_code == 429:
            if attempt == max_attempts - 1:
                resp.raise_for_status()
            wait = min(backoff_cap_sec, 5 * (2**attempt))
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    if last_resp is not None:
        raise requests_lib.exceptions.HTTPError("429 Too Many Requests", response=last_resp)
    raise requests_lib.exceptions.HTTPError("No attempts made (max_attempts=0)")


def _consolidate_tenant(
    base_url: str,
    api_key: str,
    tenant_id: str,
    max_episodes: int = 2000,
    max_attempts: int = 5,
    backoff_cap_sec: int = 30,
) -> dict[str, Any]:
    """Run WindowedMicroSleepConsolidator via POST /api/v1/memory/consolidate_windowed,
    falling back to /api/v1/dashboard/jobs/consolidate only on HTTP 404.
    """
    requests_lib = cast("Any", requests)
    url = f"{base_url.rstrip('/')}/api/v1/memory/consolidate_windowed"
    headers = {
        "X-API-Key": api_key,
        "X-Tenant-ID": tenant_id,
        "Content-Type": "application/json",
    }
    payload = {"max_episodes": max_episodes}
    last_resp = None
    for attempt in range(max_attempts):
        resp = _get_session().post(url, json=payload, headers=headers, timeout=1800)
        last_resp = resp
        if resp.status_code == 429:
            if attempt == max_attempts - 1:
                resp.raise_for_status()
            wait = min(backoff_cap_sec, 5 * (2**attempt))
            time.sleep(wait)
            continue
        if resp.status_code == 404:
            return _dashboard_post(
                base_url,
                api_key,
                "/jobs/consolidate",
                {"tenant_id": tenant_id, "user_id": None},
                max_attempts=max_attempts,
                backoff_cap_sec=backoff_cap_sec,
            )
        resp.raise_for_status()
        return _safe_json_dict(resp)
    if last_resp is not None:
        raise requests_lib.exceptions.HTTPError("429 Too Many Requests", response=last_resp)
    raise requests_lib.exceptions.HTTPError("No attempts made (max_attempts=0)")


def _cml_read(
    base_url: str,
    api_key: str,
    tenant_id: str,
    query: str,
    max_results: int,
    return_full: bool = False,
    target_model: str | None = None,
) -> str | tuple[str, dict]:
    """Read memories from CML. If *return_full*, also return the raw JSON response."""
    requests_lib = cast("Any", requests)
    url = f"{base_url.rstrip('/')}/api/v1/memory/read"
    payload: dict[str, Any] = {"query": query, "format": "llm_context", "max_results": max_results}
    if target_model:
        payload["target_model"] = target_model
    headers = {"X-API-Key": api_key, "X-Tenant-ID": tenant_id}
    read_retries = 5
    last_exc: Exception | None = None
    for retry in range(read_retries):
        for attempt in range(_CML_READ_MAX_429_ATTEMPTS):
            try:
                resp = _get_session().post(url, json=payload, headers=headers, timeout=120)
                if resp.status_code == 429:
                    if attempt == _CML_READ_MAX_429_ATTEMPTS - 1:
                        resp.raise_for_status()
                    wait = min(_CML_READ_BACKOFF_CAP_SEC, 5 * (2**attempt))
                    time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    # Server error — retry with backoff
                    last_exc = requests_lib.exceptions.HTTPError(
                        f"{resp.status_code} Server Error", response=resp
                    )
                    break  # go to next retry
                resp.raise_for_status()
                data = resp.json()
                llm_context = (data.get("llm_context") or "").strip()
                if return_full:
                    return llm_context, data
                return llm_context
            except (
                requests_lib.exceptions.ConnectionError,
                requests_lib.exceptions.Timeout,
                OSError,
            ) as exc:
                last_exc = exc
                break  # go to next retry
        else:
            # Inner loop completed without break (all 429 retries exhausted)
            raise requests_lib.exceptions.HTTPError(
                "429 Too Many Requests after all retries",
                response=resp,
            )
        # Backoff before next retry
        wait = min(30, 3 * (2**retry))
        time.sleep(wait)
    # All retries exhausted
    if last_exc is not None:
        raise last_exc
    raise requests_lib.exceptions.HTTPError("No attempts made (read_retries=0)")


# Default OpenAI-compatible base URLs per provider (align with .env.example and src/utils/llm.py)
_LLM_DEFAULT_BASE: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "openai_compatible": "http://localhost:8000/v1",
}


def _get_llm_qa_config() -> tuple[str, str, str]:
    """Resolve (base_url, model, api_key) for QA from .env: LLM_EVAL__* with fallback to LLM_INTERNAL__*."""
    provider = (
        (
            os.environ.get("LLM_EVAL__PROVIDER")
            or os.environ.get("LLM_INTERNAL__PROVIDER")
            or "openai"
        )
        .strip()
        .lower()
    )
    model = (
        os.environ.get("LLM_EVAL__MODEL") or os.environ.get("LLM_INTERNAL__MODEL") or "gpt-4o-mini"
    ).strip()
    api_key = (
        os.environ.get("LLM_EVAL__API_KEY")
        or os.environ.get("LLM_INTERNAL__API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    base_url = (
        os.environ.get("LLM_EVAL__BASE_URL") or os.environ.get("LLM_INTERNAL__BASE_URL") or ""
    ).strip()
    if not base_url:
        base_url = _LLM_DEFAULT_BASE.get(provider, "")
    if not base_url and provider in ("gemini", "claude", "anthropic"):
        raise RuntimeError(
            f"LLM_EVAL__BASE_URL or LLM_INTERNAL__BASE_URL is required for provider={provider!r}. "
            "Use an OpenAI-compatible proxy or set LLM_EVAL__PROVIDER=openai_compatible with a proxy URL."
        )
    if not base_url:
        base_url = _LLM_DEFAULT_BASE.get("openai_compatible", "http://localhost:8000/v1")
    if provider != "openai" and not api_key:
        api_key = "dummy"
    base_url = base_url.rstrip("/")
    return base_url, model, api_key


def _is_logit_bias_rejection(exc: Exception) -> bool:
    """Return True when a remote OpenAI-compatible provider rejects ``logit_bias``."""
    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return status in (400, 422) or "logit_bias" in msg


def _llm_chat(
    user_content: str,
    max_tokens: int = 512,
    backend: str = "openai_compatible",
    logit_bias: dict[str, float] | None = None,
) -> str:
    """Call LLM for QA. backend='openai_compatible' uses HTTP API; backend='vllm' uses in-process GPU."""
    if backend == "vllm":
        _, model, _ = _get_llm_qa_config()
        try:
            from task_eval.vllm_backend import generate_single
        except ImportError:
            raise ImportError(
                "task_eval.vllm_backend not found. Run from repo root so evaluation/locomo_plus is on sys.path."
            )
        result = generate_single(
            model,
            [{"role": "user", "content": user_content}],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        return result or ""

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai package is required for evaluation QA. Install with: pip install openai"
        )

    base_url, model, api_key = _get_llm_qa_config()
    # Chain-of-thought control for Qwen/thinking models.
    # Default: DISABLE thinking for eval — Qwen3.5's "Thinking Process:" output
    # fills the max_tokens budget (256) before producing an actual answer, resulting
    # in truncated reasoning with no answer.  The softened prompts already guide the
    # model to reason about dates/timestamps inline.
    # Set LLM_EVAL__ENABLE_THINKING=1 to opt back in (requires larger max_tokens).
    _is_mandatory_reasoning = "glm-5" in model.lower()
    _is_thinking_model = any(
        k in model.lower() for k in ("qwen", "nemotron", "deepseek", "r1")
    ) or ("openrouter.ai" in base_url.lower() and not _is_mandatory_reasoning)
    _enable_thinking = os.environ.get("LLM_EVAL__ENABLE_THINKING", "").strip() in ("1", "true")
    _extra_body: dict[str, Any] | None = None
    if _is_mandatory_reasoning:
        _extra_body = {"reasoning": {"effort": "low"}}
        max_tokens = max(max_tokens, 1024)
    elif _is_thinking_model and not _enable_thinking:
        _extra_body = {
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning": {"enabled": False},
        }

    import random as _rand

    _max_retries = 5
    _backoff_base = 2.0
    _backoff_cap = 30.0

    def _do_request() -> str:
        client = OpenAI(base_url=base_url, api_key=api_key)
        create_kwargs: dict = {
            "model": model,
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if logit_bias:
            create_kwargs["logit_bias"] = dict(logit_bias)
        if _extra_body:
            create_kwargs["extra_body"] = _extra_body
        try:
            resp = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            if "logit_bias" in create_kwargs and _is_logit_bias_rejection(exc):
                create_kwargs.pop("logit_bias", None)
                resp = client.chat.completions.create(**create_kwargs)
            else:
                raise
        choices = getattr(resp, "choices", None) or []
        if not choices:
            return ""
        msg = getattr(choices[0], "message", None)
        if msg is None:
            return ""
        content = getattr(msg, "content", None)
        return (content or "").strip()

    # Retryable exception types
    _retryable: tuple[type[Exception], ...] = (ConnectionError, OSError, TimeoutError)
    try:
        import openai as _openai_mod

        _retryable = (
            *_retryable,
            _openai_mod.APIConnectionError,
            _openai_mod.APITimeoutError,
            _openai_mod.RateLimitError,
            _openai_mod.InternalServerError,
        )
    except (ImportError, AttributeError):
        pass

    for attempt in range(_max_retries):
        try:
            out = _do_request()
            if out:
                return out
            # Empty response — retry once after short delay
            if attempt == 0:
                time.sleep(2.0)
                continue
            return ""
        except _retryable as e:
            if attempt < _max_retries - 1:
                delay = min(_backoff_cap, _backoff_base * (2**attempt)) + _rand.uniform(0, 1)
                time.sleep(delay)
                continue
            print(f"LLM API Error after {_max_retries} retries: {e}", flush=True)
            return ""
        except Exception as e:
            print(f"LLM API Error: {e}", flush=True)
            return ""
    return ""


def _strip_photo_tag(text: str) -> str:
    return re.sub(r"\s*\[Shared photo:.*?\]\s*", " ", str(text or "")).strip()


def _norm_for_match(text: str) -> str:
    cleaned = _strip_photo_tag(text)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_conversation_turn_map(input_prompt: str) -> list[dict[str, str]]:
    """Build ordered turn catalog with turn_id, dia_id, content, and normalized variants."""
    parsed = _parse_input_prompt_into_turns(input_prompt)
    session_counts: dict[int, int] = {}
    catalog: list[dict[str, str]] = []
    for j, (session_id, content, _date_str) in enumerate(parsed):
        s_idx = (
            int(session_id.split("_")[-1])
            if "_" in session_id and session_id.split("_")[-1].isdigit()
            else 1
        )
        session_counts[s_idx] = session_counts.get(s_idx, 0) + 1
        dia_id = f"D{s_idx}:{session_counts[s_idx]}"
        body = content.split(":", 1)[1].strip() if ":" in content else content
        catalog.append(
            {
                "turn_id": f"turn_{j}",
                "dia_id": dia_id,
                "session_id": session_id,
                "content": content,
                "norm_full": _norm_for_match(content),
                "norm_body": _norm_for_match(body),
            }
        )
    return catalog


def _split_evidence_turns(raw_text: str) -> list[str]:
    lines: list[str] = []
    speaker_re = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_.'\s-]{0,30}:\s+|\[\s*D\d+:\d+\s*\])")
    for raw_ln in str(raw_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if lines and not speaker_re.match(ln):
            lines[-1] = f"{lines[-1]} {ln}"
        else:
            lines.append(ln)
    return lines


def _extract_sample_gold_items(
    sample: dict,
    conv_catalog: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Extract structured gold evidence / cognitive cue turn descriptors for a sample."""
    catalog = (
        conv_catalog
        if conv_catalog is not None
        else (
            _parse_conversation_turn_map(str(sample.get("input_prompt") or ""))
            if sample.get("input_prompt")
            else []
        )
    )
    by_dia = {c["dia_id"].lower(): c for c in catalog}

    explicit_dia_ids: list[str] = []
    raw_ids = sample.get("evidence_dia_ids")
    if isinstance(raw_ids, list):
        for tok in raw_ids:
            t_str = str(tok).strip()
            if re.match(r"^D\d+:\d+$", t_str, re.IGNORECASE):
                explicit_dia_ids.append(t_str.upper())

    ev_raw = sample.get("evidence")
    ev_lines: list[str] = []
    if isinstance(ev_raw, list):
        for item in ev_raw:
            s_item = str(item).strip()
            if re.match(r"^D\d+:\d+$", s_item, re.IGNORECASE):
                if s_item.upper() not in explicit_dia_ids:
                    explicit_dia_ids.append(s_item.upper())
            elif s_item:
                ev_lines.extend(_split_evidence_turns(s_item))
    elif isinstance(ev_raw, str) and ev_raw.strip():
        # Check if evidence string is semicolon-separated Dn:k IDs
        semi_parts = [p.strip() for p in ev_raw.split(";") if p.strip()]
        if semi_parts and all(re.match(r"^D\d+:\d+$", p, re.IGNORECASE) for p in semi_parts):
            for p in semi_parts:
                if p.upper() not in explicit_dia_ids:
                    explicit_dia_ids.append(p.upper())
        else:
            ev_lines = _split_evidence_turns(ev_raw)

    cue_lines = _split_evidence_turns(str(sample.get("cue_dialogue") or ""))
    if not ev_lines and cue_lines:
        ev_lines = cue_lines

    items: list[dict[str, Any]] = []
    max_len = max(len(ev_lines), len(explicit_dia_ids))
    for idx in range(max_len):
        dia_id = explicit_dia_ids[idx] if idx < len(explicit_dia_ids) else None
        line_text = ev_lines[idx] if idx < len(ev_lines) else ""
        # Check for bracketed [Dn:k] prefix inside line_text
        m_dia = re.match(r"^\[\s*(D\d+:\d+)\s*\]", line_text, re.IGNORECASE)
        if m_dia and not dia_id:
            dia_id = m_dia.group(1).upper()

        body_text = line_text.split(":", 1)[1].strip() if ":" in line_text else line_text
        cue_body = ""
        if idx < len(cue_lines):
            c_ln = cue_lines[idx]
            cue_body = c_ln.split(":", 1)[1].strip() if ":" in c_ln else c_ln

        turn_id: str | None = None
        if dia_id and dia_id.lower() in by_dia:
            cat_entry = by_dia[dia_id.lower()]
            turn_id = cat_entry["turn_id"]
            if not line_text or "[Missing turn]" in line_text:
                line_text = cat_entry["content"]
                body_text = line_text.split(":", 1)[1].strip() if ":" in line_text else line_text
        elif catalog and line_text:
            norm_full = _norm_for_match(line_text)
            norm_body = _norm_for_match(body_text)
            for cat_entry in catalog:
                if (norm_full and norm_full == cat_entry["norm_full"]) or (
                    norm_body
                    and len(norm_body) >= 8
                    and (norm_body == cat_entry["norm_body"] or norm_body in cat_entry["norm_body"])
                ):
                    dia_id = dia_id or cat_entry["dia_id"]
                    turn_id = cat_entry["turn_id"]
                    break

        items.append(
            {
                "dia_id": dia_id,
                "turn_id": turn_id,
                "full_text": line_text,
                "body_text": body_text,
                "cue_body": cue_body,
            }
        )
    return items


def _ingest_sample(
    cml_url: str,
    cml_api_key: str,
    sample_idx: int,
    sample: dict,
    ingestion_delay_sec: float,
    pbar: Any = None,
    tenant_prefix: str = "lp",
) -> dict[str, Any]:
    """Ingest one sample: batch turns for tenant {tenant_prefix}-{sample_idx}."""
    tenant_id = f"{tenant_prefix}-{sample_idx}"
    input_prompt = sample.get("input_prompt", "")
    turns = _parse_input_prompt_into_turns(input_prompt)
    turn_timestamps = list(sample.get("turn_timestamps") or [])
    turns, turn_timestamps = _strip_cognitive_trigger_turns(sample, turns, turn_timestamps)

    # Restore distinct session boundaries for stitched Cognitive conversations using turn_timestamps
    has_explicit_sessions = any(s_id != "session_1" for s_id, _, _ in turns)
    dyn_session_idx = 1
    prev_ts_key: str | None = None
    session_turn_counts: dict[int, int] = {}

    # Build all turn payloads
    turn_payloads: list[dict] = []
    turn_catalog: dict[str, dict[str, Any]] = {}
    for j, (session_id, content, date_str) in enumerate(turns):
        speaker = content.split(":")[0].strip() if ":" in content else "unknown"
        ts_iso = None
        if j < len(turn_timestamps) and turn_timestamps[j]:
            t = turn_timestamps[j]
            if isinstance(t, str) and t.strip():
                ts_iso = t.strip()
            elif hasattr(t, "isoformat"):
                ts_iso = t.isoformat()
        if ts_iso is None:
            parsed_ts = _parse_date_str(date_str)
            ts_iso = parsed_ts.isoformat() if parsed_ts else None

        eff_session_id = session_id
        eff_date_str = date_str or ""
        if not has_explicit_sessions and ts_iso:
            ts_key = ts_iso[:16]
            if prev_ts_key is not None and ts_key != prev_ts_key:
                dyn_session_idx += 1
            prev_ts_key = ts_key
            eff_session_id = f"session_{dyn_session_idx}"
            if not eff_date_str:
                eff_date_str = ts_iso[:10]

        sess_num = (
            int(eff_session_id.split("_")[-1])
            if "_" in eff_session_id and eff_session_id.split("_")[-1].isdigit()
            else 1
        )
        session_turn_counts[sess_num] = session_turn_counts.get(sess_num, 0) + 1
        dia_id = f"D{sess_num}:{session_turn_counts[sess_num]}"
        turn_id = f"turn_{j}"

        payload: dict = {
            "content": content,
            "session_id": eff_session_id,
            "metadata": {
                "locomo_plus_idx": sample_idx,
                "turn_idx": j,
                "dia_id": dia_id,
                "speaker": speaker,
                "date_str": eff_date_str,
                "has_session_timestamp": bool(ts_iso),
                "session_idx": sess_num,
            },
            "turn_id": turn_id,
        }
        if ts_iso is not None:
            payload["timestamp"] = ts_iso
        turn_payloads.append(payload)
        body_text = content.split(":", 1)[1].strip() if ":" in content else content
        turn_catalog[turn_id] = {
            "turn_id": turn_id,
            "dia_id": dia_id,
            "session_id": eff_session_id,
            "content": content,
            "norm_full": _norm_for_match(content),
            "norm_body": _norm_for_match(body_text),
        }

    stored_total = 0
    skipped_total = 0
    all_details: list[dict[str, Any]] = []

    # Send in batches
    for batch_start in range(0, len(turn_payloads), _WRITE_BATCH_SIZE):
        batch = turn_payloads[batch_start : batch_start + _WRITE_BATCH_SIZE]
        batch_res = _cml_write_batch(cml_url, cml_api_key, tenant_id, batch)
        if isinstance(batch_res, dict):
            ev_out = batch_res.get("eval_outcomes")
            if isinstance(ev_out, dict):
                stored_total += int(ev_out.get("stored", 0))
                skipped_total += int(ev_out.get("skipped", 0))
            ev_det = batch_res.get("eval_details")
            if isinstance(ev_det, list):
                for pos, det in enumerate(ev_det):
                    if isinstance(det, dict):
                        det_copy = dict(det)
                        if not det_copy.get("turn_id") and pos < len(batch):
                            det_copy["turn_id"] = batch[pos]["turn_id"]
                        all_details.append(det_copy)
        if pbar is not None:
            pbar.update(len(batch))
        if ingestion_delay_sec > 0:
            time.sleep(ingestion_delay_sec)

    return {
        "tenant_id": tenant_id,
        "sample_idx": sample_idx,
        "total_turns": len(turn_payloads),
        "eval_outcomes": {"stored": stored_total, "skipped": skipped_total},
        "eval_details": all_details,
        "turn_catalog": turn_catalog,
    }


def _audit_conversation_write_gate(
    canonical_idx: int,
    ingest_result: dict[str, Any],
    group_samples: list[tuple[int, dict]],
) -> dict[str, Any]:
    """Cross-check WriteGate eval_details against all gold evidence & cue_dialogue turns."""
    turn_catalog: dict[str, dict[str, Any]] = ingest_result.get("turn_catalog") or {}
    catalog_list = list(turn_catalog.values())
    tenant_id = str(ingest_result.get("tenant_id") or f"lp-{canonical_idx}")

    # Map turn_id -> {"categories": set[str], "sample_indices": set[int]}
    gold_by_turn_id: dict[str, dict[str, Any]] = {}
    for s_idx, sample in group_samples:
        cat = str(sample.get("category") or "unknown")
        gold_items = _extract_sample_gold_items(sample, conv_catalog=catalog_list)
        for g in gold_items:
            matched_tids: list[str] = []
            if g.get("turn_id") and g["turn_id"] in turn_catalog:
                matched_tids.append(str(g["turn_id"]))
            elif g.get("dia_id"):
                target_dia = str(g["dia_id"]).upper()
                for tid, tinfo in turn_catalog.items():
                    if tinfo["dia_id"].upper() == target_dia:
                        matched_tids.append(tid)
            if not matched_tids:
                nf = _norm_for_match(g.get("full_text") or "")
                nb = _norm_for_match(g.get("body_text") or "")
                nc = _norm_for_match(g.get("cue_body") or "")
                for tid, tinfo in turn_catalog.items():
                    if (
                        (nf and nf == tinfo["norm_full"])
                        or (
                            nb
                            and len(nb) >= 6
                            and (nb == tinfo["norm_body"] or nb in tinfo["norm_body"])
                        )
                        or (
                            nc
                            and len(nc) >= 6
                            and (nc == tinfo["norm_body"] or nc in tinfo["norm_body"])
                        )
                    ):
                        matched_tids.append(tid)
            for tid in matched_tids:
                bucket = gold_by_turn_id.setdefault(
                    tid, {"categories": set(), "sample_indices": set()}
                )
                bucket["categories"].add(cat)
                bucket["sample_indices"].add(s_idx)

    skipped_gold: list[dict[str, Any]] = []
    for det in ingest_result.get("eval_details") or []:
        if not isinstance(det, dict):
            continue
        if str(det.get("eval_outcome") or "").strip().lower() != "skipped":
            continue
        tid = str(det.get("turn_id") or "")
        if tid in gold_by_turn_id:
            tinfo = turn_catalog.get(tid, {})
            gmeta = gold_by_turn_id[tid]
            skipped_gold.append(
                {
                    "tenant_id": tenant_id,
                    "conversation_idx": canonical_idx,
                    "turn_id": tid,
                    "dia_id": tinfo.get("dia_id", ""),
                    "session_id": str(det.get("session_id") or tinfo.get("session_id") or ""),
                    "eval_reason": str(det.get("eval_reason") or ""),
                    "content_preview": str(tinfo.get("content") or "")[:200],
                    "categories": sorted(gmeta["categories"]),
                    "sample_indices": sorted(gmeta["sample_indices"]),
                }
            )

    ev_outcomes = ingest_result.get("eval_outcomes") or {}
    total_turns = int(ingest_result.get("total_turns", 0))
    stored = int(ev_outcomes.get("stored", 0))
    skipped = int(ev_outcomes.get("skipped", 0))
    return {
        "conversation_idx": canonical_idx,
        "tenant_id": tenant_id,
        "total_turns": total_turns,
        "stored": stored,
        "skipped": skipped,
        "gold_turns_total": len(gold_by_turn_id),
        "skipped_gold": skipped_gold,
    }


def _aggregate_write_gate_audit(
    per_conv: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    total_turns = sum(int(c.get("total_turns", 0)) for c in per_conv.values())
    stored = sum(int(c.get("stored", 0)) for c in per_conv.values())
    skipped = sum(int(c.get("skipped", 0)) for c in per_conv.values())
    gold_turns_total = sum(int(c.get("gold_turns_total", 0)) for c in per_conv.values())
    skipped_details: list[dict[str, Any]] = []
    for idx in sorted(per_conv.keys()):
        skipped_details.extend(per_conv[idx].get("skipped_gold") or [])
    cog_skipped = sum(1 for d in skipped_details if "Cognitive" in (d.get("categories") or []))
    fac_skipped = sum(
        1 for d in skipped_details if any(cat != "Cognitive" for cat in (d.get("categories") or []))
    )
    return {
        "total_turns": total_turns,
        "stored": stored,
        "skipped": skipped,
        "skip_rate": round(skipped / total_turns, 4) if total_turns > 0 else 0.0,
        "gold_turns_total": gold_turns_total,
        "gold_evidence_skipped": len(skipped_details),
        "cognitive_cue_skipped": cog_skipped,
        "factual_evidence_skipped": fac_skipped,
        "skipped_gold_details": skipped_details,
        "per_conversation": {
            str(k): {
                "tenant_id": v.get("tenant_id"),
                "total_turns": v.get("total_turns", 0),
                "stored": v.get("stored", 0),
                "skipped": v.get("skipped", 0),
                "gold_turns_total": v.get("gold_turns_total", 0),
                "skipped_gold": v.get("skipped_gold", []),
            }
            for k, v in sorted(per_conv.items())
        },
    }


def _build_conversation_groups(
    samples: list[dict],
) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Group samples sharing the same conversation (input_prompt minus Question:).

    Returns:
        sample_to_conv: maps sample_idx → canonical_idx (lowest idx in group)
        conv_to_samples: maps canonical_idx → list of all sample indices in group

    LoCoMo-Plus frequently assigns 20-260 different questions to the same
    conversation.  By ingesting only once per conversation (using the canonical
    index as tenant), we avoid massive data duplication.
    """
    import hashlib as _hashlib

    # Extract conversation prefix (everything before "Question:" line)
    def _conv_key(sample: dict) -> str:
        ip = sample.get("input_prompt", "")
        # Strip trailing question — _parse_input_prompt_into_turns stops at "Question:"
        idx = ip.find("\nQuestion:")
        prefix = ip[:idx] if idx != -1 else ip
        return _hashlib.sha256(prefix.encode()).hexdigest()

    hash_to_indices: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        h = _conv_key(s)
        hash_to_indices.setdefault(h, []).append(i)

    sample_to_conv: dict[int, int] = {}
    conv_to_samples: dict[int, list[int]] = {}
    for indices in hash_to_indices.values():
        canonical = min(indices)
        conv_to_samples[canonical] = indices
        for idx in indices:
            sample_to_conv[idx] = canonical

    return sample_to_conv, conv_to_samples


def phase_a_ingestion(
    samples: list[dict],
    cml_url: str,
    cml_api_key: str,
    limit: int | None,
    ingestion_workers: int = 10,
    checkpoint_file: Path | None = None,
    tenant_prefix: str = "lp",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    samples_to_ingest = samples[:limit] if limit else samples
    effective_out_dir = out_dir or (checkpoint_file.parent if checkpoint_file is not None else None)
    audit_file = (
        effective_out_dir / WRITE_GATE_AUDIT_FILENAME if effective_out_dir is not None else None
    )

    # Load prior per-conversation audit if resuming
    per_conv_audit: dict[int, dict[str, Any]] = {}
    if audit_file is not None and audit_file.exists():
        try:
            existing_audit = json.loads(audit_file.read_text(encoding="utf-8"))
            raw_pc = existing_audit.get("per_conversation")
            if isinstance(raw_pc, dict):
                for k, v in raw_pc.items():
                    if str(k).isdigit() and isinstance(v, dict):
                        per_conv_audit[int(k)] = v
        except (json.JSONDecodeError, OSError):
            pass

    # Group samples sharing the same conversation to avoid redundant ingestion.
    _sample_to_conv, conv_to_samples = _build_conversation_groups(samples_to_ingest)
    canonical_indices = sorted(conv_to_samples.keys())
    total_samples = len(samples_to_ingest)
    total_convos = len(canonical_indices)
    dedup_savings = total_samples - total_convos
    if dedup_savings > 0:
        print(
            f"\n[Phase A] Conversation dedup: {total_samples} samples → {total_convos} unique conversations "
            f"({dedup_savings} redundant ingestions skipped)",
            flush=True,
        )

    # Load checkpoint — skip already-completed conversations
    completed: set[int] = set()
    if checkpoint_file is not None and checkpoint_file.exists():
        try:
            data = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            completed = set(data.get("completed_indices", []))
        except (json.JSONDecodeError, OSError):
            pass

    # Only ingest canonical (first) sample per conversation group
    pending = [(i, samples_to_ingest[i]) for i in canonical_indices if i not in completed]

    if not pending:
        print("\n[Phase A] All samples already ingested (checkpoint). Skipping.", flush=True)
        return _aggregate_write_gate_audit(per_conv_audit)

    # Apply per-turn delay only when single-threaded (rate limiting)
    ingestion_delay = INGESTION_DELAY_SEC if ingestion_workers == 1 else 0.0
    checkpoint_lock = threading.Lock()

    def _record_completed(idx: int, ingest_res: Any) -> None:
        with checkpoint_lock:
            if isinstance(ingest_res, dict):
                group_indices = conv_to_samples.get(idx, [idx])
                group_samples = [(s_i, samples_to_ingest[s_i]) for s_i in group_indices]
                per_conv_audit[idx] = _audit_conversation_write_gate(idx, ingest_res, group_samples)
            if checkpoint_file is not None:
                group = conv_to_samples.get(idx, [idx])
                completed.update(group)
                try:
                    checkpoint_file.write_text(
                        json.dumps(
                            {
                                "completed_indices": sorted(completed),
                                "conversation_dedup": True,
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                except OSError:
                    pass

    total_turns = sum(
        len(_parse_input_prompt_into_turns(s.get("input_prompt", ""))) for _, s in pending
    )
    skipped = len(canonical_indices) - len(pending)
    skip_msg = f" ({skipped} already ingested)" if skipped else ""
    print(
        f"\n[Phase A] Ingesting {len(pending)} conversations ({total_turns} turns){skip_msg}"
        f" into CML ({ingestion_workers} workers)...",
        flush=True,
    )

    failed: list[tuple[int, Exception]] = []
    with _tqdm(total=total_turns, desc="Ingestion", unit="turn", disable=False) as pbar:
        if ingestion_workers <= 1:
            for i, sample in pending:
                res = _ingest_sample(
                    cml_url, cml_api_key, i, sample, ingestion_delay, pbar, tenant_prefix
                )
                _record_completed(i, res)
        else:
            with ThreadPoolExecutor(max_workers=ingestion_workers) as executor:
                futures = {
                    executor.submit(
                        _ingest_sample,
                        cml_url,
                        cml_api_key,
                        i,
                        sample,
                        ingestion_delay,
                        pbar,
                        tenant_prefix,
                    ): i
                    for i, sample in pending
                }
                # Never re-raise from inside this loop: `with executor` runs
                # shutdown(wait=True), which still executes every queued future —
                # an early raise here once left the run a zombie for six hours
                # (threads ingesting, checkpoints dead, QA never reached).
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        res = future.result()
                    except Exception as exc:
                        failed.append((idx, exc))
                        print(
                            f"\n[Phase A] Warning: conversation {idx} failed and will "
                            f"not be checkpointed: {exc}",
                            flush=True,
                        )
                        continue
                    _record_completed(idx, res)

    audit_summary = _aggregate_write_gate_audit(per_conv_audit)
    if audit_file is not None:
        try:
            audit_file.parent.mkdir(parents=True, exist_ok=True)
            audit_file.write_text(
                json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass
    if audit_summary["gold_evidence_skipped"] > 0:
        print(
            f"\n[Phase A] WARNING: WriteGate skipped {audit_summary['gold_evidence_skipped']} "
            f"gold evidence/cue turns (cognitive={audit_summary['cognitive_cue_skipped']}, "
            f"factual={audit_summary['factual_evidence_skipped']}). See {audit_file}.",
            flush=True,
        )

    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(pending)} conversations failed ingestion; "
            f"completed ones are checkpointed — rerun to retry only the failures. "
            f"First failure: conversation {failed[0][0]}: {failed[0][1]}"
        )
    return audit_summary


def phase_ab_consolidation(
    samples: list[dict],
    cml_url: str,
    cml_api_key: str,
    limit: int | None,
    checkpoint_file: Path | None = None,
    tenant_prefix: str = "lp",
) -> None:
    """Run windowed consolidation for each eval tenant (between Phase A and Phase B)."""
    samples_scope = samples[:limit] if limit else samples
    n = len(samples_scope)
    if n == 0:
        return

    # Only consolidate canonical (unique conversation) tenants
    _, conv_to_samples = _build_conversation_groups(samples_scope)
    canonical_indices = sorted(conv_to_samples.keys())

    # Load checkpoint — skip already-consolidated tenants
    completed_tenants: set[str] = set()
    if checkpoint_file is not None and checkpoint_file.exists():
        try:
            data = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            completed_tenants = set(data.get("completed_tenants", []))
        except (json.JSONDecodeError, OSError):
            pass

    pending_indices = [
        i for i in canonical_indices if f"{tenant_prefix}-{i}" not in completed_tenants
    ]
    if not pending_indices:
        print("\n[Phase A-B] All tenants already consolidated (checkpoint). Skipping.", flush=True)
        return

    skipped = len(canonical_indices) - len(pending_indices)
    skip_msg = f" ({skipped} already done)" if skipped else ""
    print(
        f"\n[Phase A-B] Windowed consolidation for {len(pending_indices)} tenants{skip_msg}...",
        flush=True,
    )
    for i in _tqdm(pending_indices, desc="Phase A-B", unit="tenant", disable=False):
        tenant_id = f"{tenant_prefix}-{i}"
        try:
            _consolidate_tenant(cml_url, cml_api_key, tenant_id, max_episodes=2000)
        except _request_exceptions() as e:
            raise RuntimeError(f"Consolidation step failed for tenant {tenant_id}: {e}") from e
        if checkpoint_file is not None:
            completed_tenants.add(tenant_id)
            try:
                checkpoint_file.write_text(
                    json.dumps(
                        {"completed_tenants": sorted(completed_tenants)}, ensure_ascii=False
                    ),
                    encoding="utf-8",
                )
            except OSError:
                pass
    print(f"  Completed for {len(pending_indices)} tenants.", flush=True)


def _count_memory_types(raw_response: dict) -> dict[str, int]:
    """Count memories by type from CML read response for diagnostics."""
    counts: dict[str, int] = {}
    # ReadMemoryResponse has category lists at the top level
    for category_key in ("constraints", "facts", "preferences", "episodes"):
        items = raw_response.get(category_key) or []
        if items:
            counts[category_key] = len(items)
    # Also count from flat memories list for type breakdown
    memories = raw_response.get("memories") or []
    if memories and not counts:
        for mem in memories:
            mtype = mem.get("type", "unknown") if isinstance(mem, dict) else "unknown"
            counts[mtype] = counts.get(mtype, 0) + 1
    return counts


def _collect_retrieved_ids_and_texts(
    llm_context: str,
    raw_response: dict[str, Any] | None,
) -> tuple[set[str], str]:
    retrieved_ids: set[str] = set()
    text_chunks: list[str] = [llm_context or ""]
    raw = raw_response if isinstance(raw_response, dict) else {}

    for key in ("episodes", "facts", "preferences", "constraints", "memories"):
        bucket = raw.get(key)
        if not isinstance(bucket, list):
            continue
        for item in bucket:
            if not isinstance(item, dict):
                continue
            for id_key in ("dia_id", "turn_id"):
                val = item.get(id_key)
                if val:
                    retrieved_ids.add(str(val).strip().lower())
            meta = item.get("metadata")
            if isinstance(meta, dict):
                for id_key in ("dia_id", "turn_id"):
                    val = meta.get(id_key)
                    if val:
                        retrieved_ids.add(str(val).strip().lower())
                if "turn_idx" in meta and meta["turn_idx"] is not None:
                    retrieved_ids.add(f"turn_{meta['turn_idx']}")
            for list_id_key in ("source_turn_ids", "episode_ids"):
                lval = item.get(list_id_key)
                if isinstance(lval, list):
                    for v in lval:
                        if v:
                            retrieved_ids.add(str(v).strip().lower())
            for txt_key in ("text", "content", "description", "statement", "value", "summary"):
                tval = item.get(txt_key)
                if isinstance(tval, str) and tval.strip():
                    text_chunks.append(tval)

    return retrieved_ids, "\n".join(text_chunks)


def _matches_with_redaction(raw_gold_body: str, norm_corpus: str) -> bool:
    """Match a gold turn body when PII redaction replaced proper names with *_redacted."""
    if "redacted" not in norm_corpus or not raw_gold_body:
        return False
    tokens = re.findall(r"[A-Za-z0-9_]+", _strip_photo_tag(raw_gold_body))
    if len(tokens) < 3:
        return False
    pattern_parts: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if tok[0].isupper():
            pattern_parts.append(rf"(?:{re.escape(low)}|[a-z_]*redacted)")
        else:
            pattern_parts.append(re.escape(low))
    pattern = r"\b" + r"\s+".join(pattern_parts) + r"\b"
    return bool(re.search(pattern, norm_corpus))


def compute_retrieval_metrics(
    sample: dict,
    llm_context: str,
    raw_response: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pre-judge retrieval metrics (evidence_recall & constraint_surfaced)."""
    raw = raw_response if isinstance(raw_response, dict) else {}
    constraints = raw.get("constraints")
    has_constraints_list = isinstance(constraints, list) and len(constraints) > 0
    constraint_surfaced = bool(
        has_constraints_list or "## Active User Constraints" in (llm_context or "")
    )

    gold_items = _extract_sample_gold_items(sample)
    if not gold_items:
        return {
            "evidence_recall": 0.0,
            "constraint_surfaced": constraint_surfaced,
            "has_gold_evidence": False,
        }

    retrieved_ids, full_corpus = _collect_retrieved_ids_and_texts(llm_context, raw)
    norm_corpus = _norm_for_match(full_corpus)

    matched = 0
    for g in gold_items:
        dia_id = str(g.get("dia_id") or "").strip().lower()
        turn_id = str(g.get("turn_id") or "").strip().lower()
        if (dia_id and dia_id in retrieved_ids) or (turn_id and turn_id in retrieved_ids):
            matched += 1
            continue

        norm_full = _norm_for_match(g.get("full_text") or "")
        norm_body = _norm_for_match(g.get("body_text") or "")
        norm_cue = _norm_for_match(g.get("cue_body") or "")
        if (
            (norm_full and norm_full in norm_corpus)
            or (norm_body and norm_body in norm_corpus)
            or (norm_cue and norm_cue in norm_corpus)
            or _matches_with_redaction(str(g.get("body_text") or ""), norm_corpus)
            or _matches_with_redaction(str(g.get("cue_body") or ""), norm_corpus)
        ):
            matched += 1

    return {
        "evidence_recall": round(matched / len(gold_items), 4),
        "constraint_surfaced": constraint_surfaced,
        "has_gold_evidence": True,
    }


def build_eval_summary(
    records: list[dict],
    judge_summary: dict[str, Any] | None = None,
    write_gate_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build complete LoCoMo / LoCoMo-Plus evaluation summary JSON (with or without LLM judge)."""
    is_judged = judge_summary is not None or any("judge_score" in r for r in records)
    total_samples = len(records)

    by_category: dict[str, dict[str, Any]] = {}
    if isinstance(judge_summary, dict) and isinstance(judge_summary.get("by_category"), dict):
        for cat, val in judge_summary["by_category"].items():
            if isinstance(val, dict):
                by_category[cat] = dict(val)

    cat_records: dict[str, list[dict]] = {}
    for rec in records:
        cat = str(rec.get("category") or "unknown")
        cat_records.setdefault(cat, []).append(rec)

    for cat, recs in cat_records.items():
        count = len(recs)
        score_sum = sum(float(r.get("judge_score", 0.0)) for r in recs) if is_judged else 0.0
        cat_entry = by_category.setdefault(
            cat,
            {
                "score": round(score_sum, 4),
                "count": count,
                "avg": round(score_sum / count, 4) if (is_judged and count > 0) else 0.0,
            },
        )
        recalls = [float(r.get("evidence_recall", 0.0)) for r in recs]
        cs_vals = [1.0 if r.get("constraint_surfaced") else 0.0 for r in recs]
        cat_entry["evidence_recall"] = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
        cat_entry["constraint_surface_rate"] = (
            round(sum(cs_vals) / len(cs_vals), 4) if cs_vals else 0.0
        )

    if isinstance(judge_summary, dict) and "total_score" in judge_summary:
        total_score = float(judge_summary.get("total_score", 0.0))
        total_samples = int(judge_summary.get("total_samples", total_samples))
        max_possible = int(judge_summary.get("max_possible", total_samples))
        overall_avg = float(judge_summary.get("overall_avg", 0.0))
    else:
        total_score = (
            round(sum(float(r.get("judge_score", 0.0)) for r in records), 4) if is_judged else 0.0
        )
        max_possible = total_samples
        overall_avg = (
            round(total_score / total_samples, 4) if (is_judged and total_samples > 0) else 0.0
        )

    all_recalls = [float(r.get("evidence_recall", 0.0)) for r in records]
    overall_recall = round(sum(all_recalls) / len(all_recalls), 4) if all_recalls else 0.0
    all_cs = [1.0 if r.get("constraint_surfaced") else 0.0 for r in records]
    overall_cs_rate = round(sum(all_cs) / len(all_cs), 4) if all_cs else 0.0

    cog_recs = cat_records.get("Cognitive", [])
    cog_cs = [1.0 if r.get("constraint_surfaced") else 0.0 for r in cog_recs]
    cog_cs_rate = round(sum(cog_cs) / len(cog_cs), 4) if cog_cs else 0.0

    by_cat_recall = {
        cat: float(entry.get("evidence_recall", 0.0)) for cat, entry in by_category.items()
    }

    cognitive_axes: dict[str, dict[str, Any]] = {}
    for axis in COGNITIVE_AXES:
        ax_recs = [
            r
            for r in cog_recs
            if (_normalize_relation_type(r.get("relation_type")) or "causal") == axis
        ]
        ax_count = len(ax_recs)
        ax_recalls = [float(r.get("evidence_recall", 0.0)) for r in ax_recs]
        ax_cs = [1.0 if r.get("constraint_surfaced") else 0.0 for r in ax_recs]
        if is_judged:
            ax_score = round(sum(float(r.get("judge_score", 0.0)) for r in ax_recs), 4)
            ax_avg: float | None = round(ax_score / ax_count, 4) if ax_count > 0 else 0.0
            ax_score_val: float | None = ax_score
        else:
            ax_score_val = None
            ax_avg = None
        cognitive_axes[axis] = {
            "count": ax_count,
            "score": ax_score_val,
            "avg": ax_avg,
            "accuracy": ax_avg,
            "evidence_recall": (round(sum(ax_recalls) / ax_count, 4) if ax_count > 0 else 0.0),
            "constraint_surface_rate": (round(sum(ax_cs) / ax_count, 4) if ax_count > 0 else 0.0),
        }

    wga = write_gate_audit if isinstance(write_gate_audit, dict) else {}
    wga_total = int(wga.get("total_turns", 0))
    wga_skipped = int(wga.get("skipped", 0))
    wga_summary = {
        "total_turns": wga_total,
        "stored": int(wga.get("stored", 0)),
        "skipped": wga_skipped,
        "skip_rate": (
            round(wga_skipped / wga_total, 4) if wga_total > 0 else float(wga.get("skip_rate", 0.0))
        ),
        "gold_turns_total": int(wga.get("gold_turns_total", 0)),
        "gold_evidence_skipped": int(wga.get("gold_evidence_skipped", 0)),
        "cognitive_cue_skipped": int(wga.get("cognitive_cue_skipped", 0)),
        "factual_evidence_skipped": int(wga.get("factual_evidence_skipped", 0)),
    }

    return {
        "judged": is_judged,
        "total_score": total_score,
        "total_samples": total_samples,
        "max_possible": max_possible,
        "overall_avg": overall_avg,
        "by_category": by_category,
        "retrieval_recall": {
            "overall": overall_recall,
            "overall_evidence_recall": overall_recall,
            "by_category": by_cat_recall,
            "constraint_surface_rate": cog_cs_rate,
            "overall_constraint_surface_rate": overall_cs_rate,
        },
        "cognitive_axes": cognitive_axes,
        "write_gate_audit": wga_summary,
    }


def _load_write_gate_audit_from_dir(out_dir: Path) -> dict[str, Any] | None:
    audit_path = out_dir / WRITE_GATE_AUDIT_FILENAME
    if not audit_path.exists():
        return None
    try:
        loaded = json.loads(audit_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def phase_b_qa(
    samples: list[dict],
    cml_url: str,
    cml_api_key: str,
    max_results: int,
    limit: int | None,
    out_dir: Path,
    verbose: bool = False,
    backend: str = "openai_compatible",
    tenant_prefix: str = "lp",
    skip_ingestion: bool = False,
    intrinsic_mode: str = "off",
) -> list[dict]:
    _, qa_model, _ = _get_llm_qa_config()
    samples_qa = samples[:limit] if limit else samples

    # Map sample index → canonical conversation tenant for deduped ingestion.
    # When ingestion used conversation grouping, multiple samples share one tenant.
    # The ingestion checkpoint records which ingestion mode was used.
    ingestion_checkpoint = out_dir / "locomo_ingestion_checkpoint.json"
    use_conv_tenants = False
    if ingestion_checkpoint.exists():
        try:
            ck = json.loads(ingestion_checkpoint.read_text(encoding="utf-8"))
            use_conv_tenants = bool(ck.get("conversation_dedup"))
        except (json.JSONDecodeError, OSError):
            pass
    elif skip_ingestion:
        # Without the checkpoint this silently falls back to one tenant per sample. If
        # the corpus was ingested with conversation dedup — it always is — every query
        # then goes to a tenant that does not exist, every packet comes back empty, and
        # the run still "succeeds" with adversarial 1.0 and everything else 0.0, because
        # refusing to answer is correct for adversarial and wrong for everything else.
        # That looked like a result twice before it was diagnosed. Fail instead.
        raise RuntimeError(
            f"--skip-ingestion needs the ingestion checkpoint from the run that "
            f"populated the corpus, and {ingestion_checkpoint} does not exist. Point "
            f"--out-dir at that run's directory, or copy its "
            f"locomo_ingestion_checkpoint.json into this one. Without it every query "
            f"targets the wrong tenant and the scores are meaningless."
        )
    if use_conv_tenants:
        sample_to_conv, _ = _build_conversation_groups(samples_qa)
    else:
        sample_to_conv = {i: i for i in range(len(samples_qa))}
    pred_file = out_dir / "locomo_plus_qa_cml_predictions.json"
    records: list[dict] = []
    start_index = 0
    if pred_file.exists():
        try:
            loaded = json.loads(pred_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                required = {
                    "question_input",
                    "evidence",
                    "category",
                    "ground_truth",
                    "prediction",
                    "model",
                }
                if all(isinstance(r, dict) and required.issubset(set(r.keys())) for r in loaded):
                    records = loaded
                    start_index = len(records)
                    if start_index >= len(samples_qa):
                        print(
                            f"\n[Phase B] Predictions already complete ({len(records)} records), skipping QA.",
                            flush=True,
                        )
                        return records
                    print(
                        f"\n[Phase B] Resuming QA from sample {start_index} (LLM: {qa_model})...",
                        flush=True,
                    )
        except (json.JSONDecodeError, OSError):
            pass
    backend_label = f"{qa_model}_cml" + ("_vllm" if backend == "vllm" else "")
    if start_index == 0:
        print(
            f"\n[Phase B] Running QA on {len(samples_qa)} samples "
            f"(LLM: {qa_model}, backend: {backend})...",
            flush=True,
        )

    def _resolve_relation_type(sample: dict) -> str | None:
        if sample.get("category") != "Cognitive":
            return None
        rel = _normalize_relation_type(sample.get("relation_type"))
        if not rel:
            rel = _infer_cognitive_axis(
                str(sample.get("trigger") or sample.get("question") or ""),
                str(sample.get("cue_dialogue") or sample.get("evidence") or ""),
            )
        return rel

    if backend == "vllm":
        # --- Batched GPU path: collect all CML contexts first, then run one batched vLLM call ---
        _ensure_locomo_plus_path()
        from task_eval.vllm_backend import generate_batch

        remaining = samples_qa[start_index:]
        user_contents: list[str] = []
        meta: list[dict] = []

        print(f"  [Phase B/vLLM] Fetching {len(remaining)} CML contexts...", flush=True)
        for i, sample in _tqdm(
            enumerate(remaining, start=start_index), desc="CML read", unit="sample"
        ):
            tenant_id = f"{tenant_prefix}-{sample_to_conv.get(i, i)}"
            trigger = (sample.get("trigger") or "").strip()
            category = sample.get("category", "")
            read_query = (
                format_cognitive_trigger_and_prompt(sample, "")[0]
                if category == "Cognitive"
                else trigger
            )
            if intrinsic_mode != "off":
                read_result = _cml_read(
                    cml_url,
                    cml_api_key,
                    tenant_id,
                    read_query,
                    max_results,
                    return_full=True,
                    target_model=qa_model,
                )
            else:
                read_result = _cml_read(
                    cml_url, cml_api_key, tenant_id, read_query, max_results, return_full=True
                )
            if isinstance(read_result, tuple):
                llm_context, raw_response = read_result
            else:
                llm_context, raw_response = read_result, {}
            spec = extract_intrinsic_injection(raw_response) if intrinsic_mode != "off" else {}
            if verbose:
                _progress_write(
                    f"  [{category}] sample={i} types={_count_memory_types(raw_response)} "
                    f"context_len={len(llm_context)}"
                )
            ret_metrics = compute_retrieval_metrics(sample, llm_context, raw_response)
            if QA_READ_DELAY_SEC > 0:
                time.sleep(QA_READ_DELAY_SEC)
            # Treat context as empty if it's just the markdown header
            effective_context = (
                llm_context
                if len(llm_context or "") > 30
                else "(No relevant memories found for this query.)"
            )
            if category == "Cognitive":
                _, user_content = format_cognitive_trigger_and_prompt(sample, effective_context)
            else:
                user_content = effective_context + "\n\n" + QA_PROMPT.format(trigger)
            user_content = apply_intrinsic_prompt_prefix(user_content, spec, intrinsic_mode)
            user_contents.append(user_content)
            meta.append(
                {
                    "question_input": trigger
                    or ("Context dialogue (cue awareness)" if category == "Cognitive" else trigger),
                    "evidence": sample.get("evidence", ""),
                    "category": category,
                    "ground_truth": sample.get("answer") or "",
                    "time_gap": sample.get("time_gap"),
                    "relation_type": _resolve_relation_type(sample),
                    "evidence_recall": ret_metrics["evidence_recall"],
                    "constraint_surfaced": ret_metrics["constraint_surfaced"],
                    "context_length": len(llm_context or ""),
                }
            )

        print(
            f"  [Phase B/vLLM] Running batched inference on {len(user_contents)} prompts...",
            flush=True,
        )
        conversations = [[{"role": "user", "content": c}] for c in user_contents]
        predictions = generate_batch(qa_model, conversations, temperature=0.0, max_tokens=512)

        for m, raw_prediction in zip(meta, predictions, strict=False):
            prediction = _extract_answer(raw_prediction)
            record: dict = {
                "question_input": m["question_input"],
                "evidence": m["evidence"],
                "category": m["category"],
                "ground_truth": m["ground_truth"],
                "prediction": prediction,
                "model": backend_label,
                "context_length": m["context_length"],
                "evidence_recall": m["evidence_recall"],
                "constraint_surfaced": m["constraint_surfaced"],
            }
            if m.get("relation_type"):
                record["relation_type"] = m["relation_type"]
            if m.get("time_gap"):
                record["time_gap"] = m["time_gap"]
            records.append(record)
        pred_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    else:
        # --- Sequential HTTP path (default) ---
        sample_error_count = 0
        empty_context_count = 0
        for i in _tqdm(
            range(start_index, len(samples_qa)), desc="QA", unit="sample", disable=False
        ):
            sample = samples_qa[i]
            tenant_id = f"{tenant_prefix}-{sample_to_conv.get(i, i)}"
            trigger = (sample.get("trigger") or "").strip()
            category = sample.get("category", "")
            if category == "Cognitive":
                question_input = trigger or "Context dialogue (cue awareness)"
            else:
                question_input = trigger
            ctx_len = 0
            ret_metrics = {"evidence_recall": 0.0, "constraint_surfaced": False}
            read_query = (
                format_cognitive_trigger_and_prompt(sample, "")[0]
                if category == "Cognitive"
                else trigger
            )
            try:
                if intrinsic_mode != "off":
                    read_result = _cml_read(
                        cml_url,
                        cml_api_key,
                        tenant_id,
                        read_query,
                        max_results,
                        return_full=True,
                        target_model=qa_model,
                    )
                else:
                    read_result = _cml_read(
                        cml_url, cml_api_key, tenant_id, read_query, max_results, return_full=True
                    )
                if isinstance(read_result, tuple):
                    llm_context, raw_response = read_result
                else:
                    llm_context, raw_response = read_result, {}
                spec = extract_intrinsic_injection(raw_response) if intrinsic_mode != "off" else {}
                if verbose:
                    type_counts = _count_memory_types(raw_response)
                    _progress_write(
                        f"  [{category}] sample={i} types={type_counts} context_len={len(llm_context)}"
                    )
                ret_metrics = compute_retrieval_metrics(sample, llm_context, raw_response)
                ctx_len = len(llm_context or "")
                if not llm_context:
                    empty_context_count += 1
                if QA_READ_DELAY_SEC > 0:
                    time.sleep(QA_READ_DELAY_SEC)

                # Treat context as empty if it's just the markdown header with no content
                effective_context = (
                    llm_context if ctx_len > 30 else "(No relevant memories found for this query.)"
                )
                if category == "Cognitive":
                    _, user_content = format_cognitive_trigger_and_prompt(sample, effective_context)
                else:
                    user_content = effective_context + "\n\n" + QA_PROMPT.format(trigger)
                user_content = apply_intrinsic_prompt_prefix(user_content, spec, intrinsic_mode)
                raw_bias = spec.get("logit_bias") if intrinsic_mode in ("logit", "full") else None
                logit_bias = raw_bias if isinstance(raw_bias, dict) and raw_bias else None

                if logit_bias:
                    prediction = _extract_answer(
                        _llm_chat(user_content, backend=backend, logit_bias=logit_bias)
                    )
                else:
                    prediction = _extract_answer(_llm_chat(user_content, backend=backend))
            except Exception as exc:
                sample_error_count += 1
                prediction = f"[Error: {exc}]"
                _progress_write(f"\n[Phase B] Warning: sample {i} ({category}) failed: {exc}")
            ground_truth = sample.get("answer")
            if ground_truth is None or (
                isinstance(ground_truth, str) and ground_truth.strip() == ""
            ):
                ground_truth = ""
            record = {
                "question_input": question_input,
                "evidence": sample.get("evidence", ""),
                "category": category,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "model": backend_label,
                "context_length": ctx_len,
                "evidence_recall": ret_metrics["evidence_recall"],
                "constraint_surfaced": ret_metrics["constraint_surfaced"],
            }
            rel_type = _resolve_relation_type(sample)
            if rel_type:
                record["relation_type"] = rel_type
            if sample.get("time_gap"):
                record["time_gap"] = sample["time_gap"]
            records.append(record)
            # Checkpoint every 50 samples instead of every sample for performance
            if len(records) % 50 == 0 or i == len(samples_qa) - 1:
                pred_file.write_text(
                    json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        if empty_context_count:
            print(
                f"\n[Phase B] {empty_context_count}/{len(samples_qa)} samples had empty retrieval context.",
                flush=True,
            )
        if sample_error_count:
            print(
                f"\n[Phase B] {sample_error_count}/{len(samples_qa)} samples had errors "
                "(predictions stored as '[Error: ...]').",
                flush=True,
            )

    empty_count = sum(1 for r in records if not (r.get("prediction") or "").strip())
    if empty_count:
        print(
            f"\n[Phase B] Warning: {empty_count}/{len(records)} predictions are empty. "
            "Check LLM output and CML read context (e.g. --verbose).",
            flush=True,
        )
    return records


def _write_summary_files(
    summary: dict[str, Any], out_dir: Path, write_legacy_alias: bool = True
) -> Path:
    primary_path = out_dir / SUMMARY_FILENAME
    encoded = json.dumps(summary, ensure_ascii=False, indent=2)
    primary_path.write_text(encoded, encoding="utf-8")
    if write_legacy_alias:
        legacy_path = out_dir / LEGACY_JUDGE_SUMMARY_FILENAME
        legacy_path.write_text(encoded, encoding="utf-8")
    return primary_path


def phase_c_judge(
    records: list[dict],
    out_dir: Path,
    judge_model: str,
    judge_backend: str = "call_llm",
    write_gate_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not _ensure_locomo_plus_path():
        raise ImportError(
            "LLM-as-judge requires the evaluation/locomo_plus directory from the CML repository. "
            "Run from within the repo or set --repo-root to a checkout that contains evaluation/locomo_plus/."
        )
    from task_eval.llm_as_judge import run_judge

    print(
        f"\n[Phase C] LLM-as-judge scoring {len(records)} predictions "
        f"({judge_model}, backend: {judge_backend})...",
        flush=True,
    )

    judged_path = out_dir / "locomo_plus_qa_cml_judged.json"
    legacy_summary_path = out_dir / LEGACY_JUDGE_SUMMARY_FILENAME

    _judge_model_lower = judge_model.lower()
    _judge_extra_body: dict[str, Any] | None = None
    if "glm-5" in _judge_model_lower:
        _judge_extra_body = {"reasoning": {"effort": "low"}}
    elif any(
        k in _judge_model_lower for k in ("qwen", "nemotron", "deepseek", "r1")
    ) and os.environ.get("LLM_EVAL__ENABLE_THINKING", "").strip().lower() not in ("1", "true"):
        _judge_extra_body = {
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning": {"enabled": False},
        }
    _judge_concurrency = max(1, int(os.environ.get("LLM_EVAL__JUDGE_CONCURRENCY", "1")))

    class Args:
        input_file = ""
        out_file = str(judged_path)
        model = judge_model
        backend = judge_backend
        temperature = 0.0
        max_tokens = 512
        concurrency = _judge_concurrency
        summary_file = str(legacy_summary_path)
        extra_body = _judge_extra_body

    pred_file = out_dir / "locomo_plus_qa_cml_predictions.json"
    pred_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    args = Args()
    args.input_file = str(pred_file)
    run_judge(args)

    # Merge retrieval/axis metadata back into judged records if external judge omitted extra keys
    judged_records: list[dict] = records
    if judged_path.exists():
        try:
            loaded_judged = json.loads(judged_path.read_text(encoding="utf-8"))
            if isinstance(loaded_judged, list) and len(loaded_judged) == len(records):
                for orig, jrec in zip(records, loaded_judged, strict=False):
                    if isinstance(orig, dict) and isinstance(jrec, dict):
                        for extra_k in (
                            "relation_type",
                            "evidence_recall",
                            "constraint_surfaced",
                            "time_gap",
                            "context_length",
                        ):
                            if extra_k in orig and extra_k not in jrec:
                                jrec[extra_k] = orig[extra_k]
                judged_path.write_text(
                    json.dumps(loaded_judged, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                judged_records = loaded_judged
        except (json.JSONDecodeError, OSError):
            pass

    raw_judge_summary: dict[str, Any] | None = None
    if legacy_summary_path.exists():
        try:
            loaded_sum = json.loads(legacy_summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded_sum, dict):
                raw_judge_summary = loaded_sum
        except (json.JSONDecodeError, OSError):
            pass

    wga = write_gate_audit or _load_write_gate_audit_from_dir(out_dir)
    enriched_summary = build_eval_summary(
        judged_records, judge_summary=raw_judge_summary, write_gate_audit=wga
    )
    summary_path = _write_summary_files(enriched_summary, out_dir, write_legacy_alias=True)
    print(f"  Judged output: {args.out_file}", flush=True)
    print(f"  Summary: {summary_path}", flush=True)
    return enriched_summary


def run_locomo_plus(config: LocomoEvalConfig) -> list[dict]:
    """Run LoCoMo-Plus evaluation and return prediction records."""
    _ensure_eval_dependencies()
    has_locomo_path = _ensure_locomo_plus_path()
    unified_file = ensure_unified_eval_data(Path(config.unified_file), repo_root=_REPO_ROOT)

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if config.score_only:
        pred_file = out_dir / "locomo_plus_qa_cml_predictions.json"
        if not pred_file.exists():
            raise FileNotFoundError(f"Score-only requires {pred_file}")
        records = json.loads(pred_file.read_text(encoding="utf-8"))
        enrich_cognitive_samples(records, unified_file=unified_file, repo_root=_REPO_ROOT)
        wga = _load_write_gate_audit_from_dir(out_dir)
        if config.skip_judge:
            summary = build_eval_summary(records, judge_summary=None, write_gate_audit=wga)
            summary_path = _write_summary_files(summary, out_dir, write_legacy_alias=False)
            print(f"Summary (judge skipped): {summary_path}", flush=True)
        else:
            phase_c_judge(
                records,
                out_dir,
                config.judge_model,
                judge_backend=config.judge_backend,
                write_gate_audit=wga,
            )
        return records

    check_server_preflight(
        config.cml_url,
        config.cml_api_key,
        allow_degraded=config.allow_degraded,
    )

    if has_locomo_path:
        try:
            from task_eval.utils import load_unified_samples
        except ImportError:
            load_unified_samples = _load_unified_samples_builtin
    else:
        load_unified_samples = _load_unified_samples_builtin

    samples = load_unified_samples(str(unified_file))
    enrich_cognitive_samples(samples, unified_file=unified_file, repo_root=_REPO_ROOT)
    total = len(samples)
    if config.limit_samples:
        samples = samples[: config.limit_samples]
        print(f"Loaded {len(samples)} samples (limit; total available: {total})", flush=True)
    else:
        print(f"Loaded {len(samples)} samples", flush=True)

    write_gate_audit: dict[str, Any] | None = None
    if not config.skip_ingestion:
        write_gate_audit = phase_a_ingestion(
            samples,
            config.cml_url,
            config.cml_api_key,
            config.limit_samples,
            ingestion_workers=config.ingestion_workers,
            checkpoint_file=out_dir / "locomo_ingestion_checkpoint.json",
            tenant_prefix=config.tenant_prefix,
            out_dir=out_dir,
        )
    else:
        write_gate_audit = _load_write_gate_audit_from_dir(out_dir)

    if not config.skip_consolidation:
        phase_ab_consolidation(
            samples,
            config.cml_url,
            config.cml_api_key,
            config.limit_samples,
            checkpoint_file=out_dir / "locomo_consolidation_checkpoint.json",
            tenant_prefix=config.tenant_prefix,
        )

    records = phase_b_qa(
        samples,
        config.cml_url,
        config.cml_api_key,
        config.max_results,
        config.limit_samples,
        out_dir,
        verbose=config.verbose,
        backend=config.qa_backend,
        tenant_prefix=config.tenant_prefix,
        skip_ingestion=config.skip_ingestion,
        intrinsic_mode=config.intrinsic_mode,
    )

    if config.skip_judge:
        summary = build_eval_summary(records, judge_summary=None, write_gate_audit=write_gate_audit)
        summary_path = _write_summary_files(summary, out_dir, write_legacy_alias=False)
        print(f"Predictions: {out_dir / 'locomo_plus_qa_cml_predictions.json'}")
        print(f"Summary (judge skipped): {summary_path}")
        return records

    phase_c_judge(
        records,
        out_dir,
        config.judge_model,
        judge_backend=config.judge_backend,
        write_gate_audit=write_gate_audit,
    )
    print(f"Predictions: {out_dir / 'locomo_plus_qa_cml_predictions.json'}")
    return records


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = LocomoEvalConfig(
        unified_file=Path(args.unified_file),
        out_dir=Path(args.out_dir),
        cml_url=str(args.cml_url),
        cml_api_key=str(args.cml_api_key),
        max_results=int(args.max_results),
        limit_samples=args.limit_samples,
        tenant_prefix=str(args.tenant_prefix),
        skip_ingestion=bool(args.skip_ingestion),
        skip_consolidation=bool(args.skip_consolidation),
        score_only=bool(args.score_only),
        skip_judge=bool(args.skip_judge),
        allow_degraded=bool(args.allow_degraded),
        judge_model=str(args.judge_model),
        verbose=bool(args.verbose),
        ingestion_workers=int(args.ingestion_workers),
        qa_backend=str(args.qa_backend),
        judge_backend=str(args.judge_backend),
        intrinsic_mode=str(args.intrinsic_mode),
    )
    try:
        run_locomo_plus(cfg)
    except (FileNotFoundError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
