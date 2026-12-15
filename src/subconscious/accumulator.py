"""Subconscious leaky accumulator, boundary detector, cue formatter, and delivery gate."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

from .schemas import ProbeEnvelope, ResonanceCandidate, SubconsciousConfig, SubconsciousCueEvent

RECALLED_TAG_RE = re.compile(r"\n?\[Recalled:[^\]]*\]\n?", re.IGNORECASE)

_DIALOGUE_PREFIX_RE = re.compile(r"^(?:user|assistant|human|ai)\s*:\s*", re.IGNORECASE)
_DISCOURSE_MARKER_RE = re.compile(
    r"(?:^|[\s(>\"'])(?:Wait|Actually|However|Hmm),\s?$",
    re.IGNORECASE,
)
_NEWLINE_BOUNDARY_RE = re.compile(r"[.?!;:\"')]\n+$")
_BPE_SENTENCE_END_RE = re.compile(
    r"(?:^|[\s\"'(])(?!(?i:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|Fig|Inc|Ltd)\.)"
    r"[A-Za-z][A-Za-z0-9_-]{2,}[\"')]*[.?!;][\"')]*$"
)
_JSON_KEY_SYNTAX_RE = re.compile(r'"\s*:')
_CONTENT_WORD_RE = re.compile(r"[a-z0-9]{3,}")

_CONTENT_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "did",
        "does",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "has",
        "have",
        "had",
        "been",
        "being",
        "about",
        "into",
        "onto",
        "over",
        "under",
        "your",
        "their",
        "his",
        "her",
        "our",
        "its",
        "you",
        "they",
        "she",
        "him",
        "them",
        "user",
        "assistant",
        "stated",
        "recalled",
        "strictly",
        "really",
        "actually",
        "just",
        "also",
        "very",
        "more",
        "some",
        "than",
        "then",
        "only",
        "not",
        "but",
        "all",
        "any",
        "uses",
        "use",
    }
)

_LEADING_ADVERBS = frozenset(
    {
        "always",
        "never",
        "usually",
        "often",
        "rarely",
        "strictly",
        "only",
        "mostly",
        "currently",
        "typically",
        "sometimes",
        "really",
        "also",
        "strongly",
        "generally",
        "exclusively",
        "actively",
        "preferentially",
    }
)

_IRREGULAR_3SG: dict[str, str] = {
    "am": "is",
    "have": "has",
    "do": "does",
    "don't": "doesn't",
    "dont": "doesn't",
    "go": "goes",
    "try": "tries",
    "carry": "carries",
    "study": "studies",
    "fly": "flies",
    "can": "can",
    "can't": "can't",
    "cannot": "cannot",
    "will": "will",
    "won't": "won't",
    "would": "would",
    "could": "could",
    "should": "should",
    "must": "must",
    "might": "might",
    "may": "may",
    "had": "had",
    "did": "did",
    "didn't": "didn't",
    "was": "was",
    "were": "were",
    "used": "used",
    "went": "went",
    "got": "got",
    "made": "made",
    "took": "took",
    "bought": "bought",
    "moved": "moved",
    "started": "started",
    "worked": "worked",
    "lived": "lived",
    "kept": "kept",
    "left": "left",
    "built": "built",
    "wrote": "wrote",
    "ate": "ate",
    "drank": "drank",
    "visited": "visited",
    "attended": "attended",
    "switched": "switched",
    "changed": "changed",
    "chose": "chose",
}


def strip_recalled_tags(text: str) -> str:
    """Strip [Recalled: ...] blocks cleanly in O(N) time without regex backtracking."""
    if not text:
        return ""

    lower = text.lower()
    tag = "[recalled:"
    tag_len = len(tag)
    n = len(text)
    pieces: list[str] = []
    cursor = 0
    truncated_at_end = False

    while cursor < n:
        idx = lower.find(tag, cursor)
        if idx == -1:
            pieces.append(text[cursor:])
            break

        close_idx = text.find("]", idx + tag_len)
        if close_idx == -1:
            pieces.append(text[cursor:idx])
            truncated_at_end = True
            break

        start = idx - 1 if (idx > cursor and text[idx - 1] == "\n") else idx
        end = (
            close_idx + 2 if (close_idx + 1 < n and text[close_idx + 1] == "\n") else close_idx + 1
        )

        pieces.append(text[cursor:start])
        has_lead_nl = start < idx
        has_trail_nl = end > close_idx + 1
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < n else ""

        if has_lead_nl and has_trail_nl:
            if start > 0 and end < n:
                pieces.append("\n")
        elif has_lead_nl or has_trail_nl:
            pass
        else:
            if before == " " and after == " ":
                if pieces[-1].endswith(" "):
                    pieces[-1] = pieces[-1][:-1]
            elif before and not before.isspace() and after and not after.isspace():
                pieces.append(" ")

        cursor = end

    cleaned = "".join(pieces)
    if truncated_at_end:
        cleaned = cleaned.rstrip("\n").rstrip(" \t")
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned.strip(" ") if cleaned.startswith(" ") or cleaned.endswith(" ") else cleaned


def _content_words(text: str) -> set[str]:
    return {
        tok
        for tok in _CONTENT_WORD_RE.findall((text or "").lower())
        if tok not in _CONTENT_STOPWORDS
    }


def _jaccard_text(a: str, b: str) -> float:
    sa = _content_words(a)
    sb = _content_words(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _content_word_coverage(fact_text: str, generated_tail: str) -> float:
    """Fraction of fact content words/stems present in generated_tail."""
    fact_words = _content_words(fact_text)
    if not fact_words:
        return 0.0
    tail_lower = (generated_tail or "").lower()
    tail_words = _content_words(tail_lower)
    hits = 0
    for word in fact_words:
        stem = word[:5] if len(word) > 5 else word
        if word in tail_words or stem in tail_lower:
            hits += 1
    return hits / len(fact_words)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _conjugate_3sg(verb: str) -> str:
    low = verb.lower()
    if low in _IRREGULAR_3SG:
        mapped = _IRREGULAR_3SG[low]
        return mapped.capitalize() if verb[:1].isupper() else mapped
    if low.endswith("ed") or not low.isalpha():
        return verb
    if low.endswith(("s", "sh", "ch", "x", "z", "o")):
        return verb + "es"
    if low.endswith("y") and len(low) > 2 and low[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def _normalize_first_person(text: str) -> str:
    s = text.strip()
    if not s:
        return s

    # Leading possessive
    if re.match(r"^My\b", s):
        return re.sub(r"^My\b", "User's", s, count=1)

    # Leading contractions
    contractions = (
        (r"^I['\u2019]m\b", "User is"),
        (r"^I['\u2019]ve\b", "User has"),
        (r"^I['\u2019]ll\b", "User will"),
        (r"^I['\u2019]d\b", "User would"),
    )
    for pattern, repl in contractions:
        if re.match(pattern, s):
            return re.sub(pattern, repl, s, count=1)

    if not re.match(r"^I\s+", s):
        return s

    rest = re.sub(r"^I\s+", "", s, count=1)
    parts = rest.split(None, 2)
    if not parts:
        return s

    first = parts[0]
    first_clean = first.rstrip(",.;:!?")
    if first_clean.lower() in _LEADING_ADVERBS and len(parts) >= 2:
        verb = parts[1]
        verb_punct = ""
        m_punct = re.match(r"^([A-Za-z'\u2019]+)([^A-Za-z'\u2019]*)$", verb)
        if m_punct:
            verb_core, verb_punct = m_punct.group(1), m_punct.group(2)
            conj = _conjugate_3sg(verb_core) + verb_punct
        else:
            conj = verb
        tail = f" {parts[2]}" if len(parts) > 2 else ""
        return f"User {first} {conj}{tail}"

    m_punct = re.match(r"^([A-Za-z'\u2019]+)([^A-Za-z'\u2019]*)$", first)
    if m_punct:
        verb_core, verb_punct = m_punct.group(1), m_punct.group(2)
        conj = _conjugate_3sg(verb_core) + verb_punct
    else:
        conj = first
    tail = f" {' '.join(parts[1:])}" if len(parts) > 1 else ""
    return f"User {conj}{tail}"


class FirstPersonCueFormatter:
    """Format recalled memory text into a concise third-person [Recalled: ...] cue."""

    @staticmethod
    def format_cue(candidate: ResonanceCandidate, max_chars: int = 160) -> str:
        """Convert candidate text into a bracket-safe [Recalled: ...] block within max_chars."""
        meta = candidate.metadata or {}
        is_dmn_prospective = bool(
            meta.get("dmn_prospective") or (candidate.key or "").startswith("prospective_dmn:")
        )
        if is_dmn_prospective:
            raw_insight = str(meta.get("insight_summary") or candidate.text or "").strip()
            raw_insight = _DIALOGUE_PREFIX_RE.sub("", raw_insight)
            raw_insight = re.sub(r"\s+", " ", raw_insight).strip()
            raw_insight = raw_insight.replace("[", "").replace("]", "").strip()
            if not raw_insight:
                raw_insight = "Relevant prospective insight"
            if raw_insight.lower().startswith("prospective insight:"):
                body = raw_insight
            else:
                body = f"Prospective insight: {raw_insight}"
        else:
            raw = (candidate.text or "").strip()
            raw = _DIALOGUE_PREFIX_RE.sub("", raw)
            raw = re.sub(r"\s+", " ", raw).strip()
            raw = raw.replace("[", "").replace("]", "").strip()
            body = _normalize_first_person(raw)
            if not body:
                body = "Relevant memory context"

        budget = max(24, max_chars - len("[Recalled: ]"))
        if len(body) > budget:
            cut = body[: max(1, budget - 3)]
            best_split = -1
            for sep in ("; ", ", ", " "):
                pos = cut.rfind(sep)
                if pos >= int(budget * 0.45):
                    best_split = max(best_split, pos)
            if best_split > 0:
                cut = cut[:best_split]
            body = cut.rstrip(" ,;:-") + "..."

        return f"[Recalled: {body}]"


class BoundaryDetector:
    """Detect BPE-safe natural prose boundaries while suppressing code, JSON, and tool calls."""

    @staticmethod
    def is_safe_boundary(accumulated_text: str, recent_delta: str = "") -> bool:
        """Return True iff accumulated_text ends at a safe delivery boundary."""
        _ = recent_delta
        if not accumulated_text:
            return False

        text = accumulated_text.replace("\r\n", "\n")

        # 1. Suppress inside unclosed [Recalled: ...]
        lower = text.lower()
        last_recall = lower.rfind("[recalled:")
        if last_recall != -1 and text.find("]", last_recall) == -1:
            return False

        # 2. Suppress inside unclosed <tool_call>...</tool_call>
        open_tc = lower.rfind("<tool_call")
        if open_tc != -1:
            close_tc = lower.rfind("</tool_call>", open_tc)
            if close_tc == -1:
                return False

        # 3. Suppress inside unclosed markdown code fence
        if text.count("```") % 2 == 1:
            return False

        # 4. Suppress inside unbalanced structured JSON objects/arrays
        no_recalled = strip_recalled_tags(text)
        scrubbed = " ".join(no_recalled.split("```")[::2])
        if BoundaryDetector._has_unbalanced_json(scrubbed):
            return False

        # 5. Require natural BPE-safe boundary at the end of accumulated_text
        if text.endswith((". ", ".\n", "? ", "?\n", "! ", "!\n", "; ", ";\n", ":\n", "\n\n")):
            return True
        tail = text[-128:]
        if _NEWLINE_BOUNDARY_RE.search(tail):
            return True
        if _BPE_SENTENCE_END_RE.search(tail):
            return True

        return bool(_DISCOURSE_MARKER_RE.search(tail))

    @staticmethod
    def _scan_json_depths(snippet: str) -> tuple[int, int]:
        brace_depth = 0
        bracket_depth = 0
        in_string = False
        escaped = False

        for ch in snippet:
            if brace_depth > 0 or bracket_depth > 0:
                if escaped:
                    escaped = False
                    continue
                if in_string:
                    if ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                    continue
                if ch == '"':
                    in_string = True
                    continue

            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)

        return brace_depth, bracket_depth

    @staticmethod
    def _has_unbalanced_json(text: str) -> bool:
        stripped = text.lstrip()
        if stripped.startswith(("{", "[{", '["')):
            brace_depth, bracket_depth = BoundaryDetector._scan_json_depths(stripped)
            if brace_depth > 0 or bracket_depth > 0:
                return True

        tail_block = text.rsplit("\n\n", 1)[-1].lstrip()
        if tail_block.startswith(("{", "[{")):
            tail_brace, _ = BoundaryDetector._scan_json_depths(tail_block)
            if tail_brace > 0:
                return True

        recent_tail = text[-240:]
        if _JSON_KEY_SYNTAX_RE.search(recent_tail):
            recent_brace, _ = BoundaryDetector._scan_json_depths(recent_tail)
            if recent_brace > 0:
                return True

        return False


class SubconsciousAccumulator:
    """Leaky integrate-and-fire evidence accumulator over streaming probe envelopes."""

    def __init__(
        self,
        config: SubconsciousConfig | None = None,
        *,
        excluded_ids: set[str] | None = None,
    ) -> None:
        self.config = config or SubconsciousConfig()
        self.excluded_ids: set[str] = set(excluded_ids or set())
        self.fired_ids: set[str] = set()
        self.energy_by_id: dict[str, float] = {}
        self.pathways_by_id: dict[str, set[str]] = defaultdict(set)
        self.clause_spans_by_id: dict[str, list[int]] = defaultdict(list)
        self.converged_bonus_granted: set[str] = set()
        self.candidates_by_id: dict[str, ResonanceCandidate] = {}
        self.last_probe_end_tok_by_id: dict[str, int] = {}
        self.last_probe_latency_ms_by_id: dict[str, float] = {}
        self.last_decay_tok: int = 0

    def decay_to(self, current_tok_idx: int) -> None:
        """Apply exponential leaky decay from last_decay_tok to current_tok_idx."""
        dt = max(0, current_tok_idx - self.last_decay_tok)
        if dt > 0 and self.energy_by_id:
            factor = math.pow(self.config.decay_lambda, dt)
            for mid in list(self.energy_by_id.keys()):
                self.energy_by_id[mid] *= factor
        self.last_decay_tok = max(self.last_decay_tok, current_tok_idx)

    def ingest_probe(self, envelope: ProbeEnvelope, current_tok_idx: int) -> None:
        """Decay existing energies and integrate supra-floor evidence from a ProbeEnvelope."""
        self.decay_to(current_tok_idx)
        lag = max(0, current_tok_idx - envelope.end_tok_idx)
        lag_discount = math.pow(self.config.decay_lambda, lag)
        eff_floor = max(self.config.noise_floor, envelope.noise_baseline)

        for cand in envelope.candidates:
            cand_ids = {x for x in (cand.memory_id, cand.parent_id, cand.key) if x}
            if cand_ids & self.excluded_ids or cand_ids & self.fired_ids:
                continue

            meta = cand.metadata or {}
            ep_state = str(meta.get("epistemic_state") or "").strip().lower()
            if (
                ep_state in {"pending", "unverified", "quarantined"}
                or bool(meta.get("tombstone_hidden"))
                or bool(meta.get("caveat_superseded_by"))
                or bool(meta.get("prospective_consumed"))
            ):
                continue

            excess = max(0.0, cand.score - eff_floor) * lag_discount
            if excess <= 0.0:
                continue

            mid = cand.memory_id
            prev_cand = self.candidates_by_id.get(mid)
            if prev_cand is None:
                self.candidates_by_id[mid] = ResonanceCandidate(
                    memory_id=cand.memory_id,
                    text=cand.text,
                    memory_type=cand.memory_type,
                    key=cand.key,
                    parent_id=cand.parent_id,
                    confidence=cand.confidence,
                    score=cand.score,
                    pathways=set(cand.pathways),
                    embedding=cand.embedding,
                    metadata=dict(meta),
                )
            else:
                prev_cand.score = max(prev_cand.score, cand.score)
                prev_cand.pathways |= set(cand.pathways)
                if prev_cand.embedding is None and cand.embedding is not None:
                    prev_cand.embedding = cand.embedding

            self.pathways_by_id[mid].update(cand.pathways)
            spans = self.clause_spans_by_id[mid]
            is_new_clause = all(abs(envelope.end_tok_idx - prev_end) >= 8 for prev_end in spans)
            if is_new_clause:
                spans.append(envelope.end_tok_idx)

            bonus = 0.0
            if len(self.pathways_by_id[mid]) >= 2 or len(spans) >= 2:
                if mid not in self.converged_bonus_granted:
                    self.converged_bonus_granted.add(mid)
                    bonus += self.config.convergence_bonus * lag_discount
                elif is_new_clause:
                    bonus += 0.5 * self.config.convergence_bonus * lag_discount

            self.energy_by_id[mid] = self.energy_by_id.get(mid, 0.0) + excess + bonus
            self.last_probe_end_tok_by_id[mid] = envelope.end_tok_idx
            self.last_probe_latency_ms_by_id[mid] = envelope.elapsed_ms

    def mark_fired(self, cand: ResonanceCandidate) -> None:
        """Mark candidate ID and linked parent/key IDs as fired for the current turn."""
        for ident in (cand.memory_id, cand.parent_id, cand.key):
            if ident:
                self.fired_ids.add(ident)

    def apply_lateral_inhibition(self, winner: ResonanceCandidate) -> None:
        """Apply soft similarity-weighted inhibition to remaining active candidates."""
        for other_id in list(self.energy_by_id.keys()):
            if other_id in self.fired_ids or other_id == winner.memory_id:
                continue
            other = self.candidates_by_id.get(other_id)
            if other is None:
                continue
            if winner.embedding is not None and other.embedding is not None:
                sim = max(0.0, _cosine_similarity(winner.embedding, other.embedding))
            else:
                sim = _jaccard_text(winner.text, other.text)
            if sim > 0.0:
                self.energy_by_id[other_id] *= max(0.0, 1.0 - 0.7 * sim)


class DeliveryGate:
    """Enforces warmup, refractory cooldown, boundary safety, novelty, and phase-lag checks."""

    def __init__(
        self,
        config: SubconsciousConfig | None = None,
        *,
        excluded_texts: list[str] | None = None,
        prompt_embedding: list[float] | np.ndarray | None = None,
    ) -> None:
        self.config = config or SubconsciousConfig()
        self.excluded_texts: list[str] = [t for t in (excluded_texts or []) if t and t.strip()]
        self.prompt_embedding: list[float] | None = (
            prompt_embedding.tolist()
            if isinstance(prompt_embedding, np.ndarray)
            else (list(prompt_embedding) if prompt_embedding is not None else None)
        )
        self.injected_texts: list[str] = []
        self.injected_embeddings: list[list[float]] = []
        self.last_injection_tok: int = -10_000
        self.injections_count: int = 0
        self.events: list[SubconsciousCueEvent] = []

    def _is_novel(self, cand: ResonanceCandidate) -> bool:
        for ref_text in self.excluded_texts + self.injected_texts:
            if _jaccard_text(cand.text, ref_text) >= self.config.novelty_max_jaccard:
                return False

        if cand.embedding is not None:
            ref_embs: list[list[float]] = []
            if self.prompt_embedding is not None:
                ref_embs.append(self.prompt_embedding)
            ref_embs.extend(self.injected_embeddings)
            for ref_emb in ref_embs:
                if _cosine_similarity(cand.embedding, ref_emb) >= self.config.novelty_max_cosine:
                    return False

        return True

    def try_deliver_at_boundary(
        self,
        accumulator: SubconsciousAccumulator,
        *,
        current_tok_idx: int,
        full_generated_text: str,
        recent_delta: str = "",
    ) -> SubconsciousCueEvent | None:
        """Attempt to select and deliver the highest-energy eligible cue at a safe boundary."""
        accumulator.decay_to(current_tok_idx)

        if self.injections_count >= self.config.max_injections_per_turn:
            return None
        if current_tok_idx < self.config.initial_warmup_tokens:
            return None
        if (current_tok_idx - self.last_injection_tok) < self.config.refractory_tokens:
            return None
        if not BoundaryDetector.is_safe_boundary(full_generated_text, recent_delta):
            return None

        ranked = sorted(
            (
                (mid, energy)
                for mid, energy in accumulator.energy_by_id.items()
                if energy >= self.config.firing_threshold and mid not in accumulator.fired_ids
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        if not ranked:
            return None

        clean_gen_tail = strip_recalled_tags(full_generated_text)[-320:]

        for mid, energy in ranked:
            cand = accumulator.candidates_by_id.get(mid)
            if cand is None:
                continue
            cand_ids = {x for x in (cand.memory_id, cand.parent_id, cand.key) if x}
            if cand_ids & (accumulator.excluded_ids | accumulator.fired_ids):
                continue

            if not self._is_novel(cand):
                accumulator.mark_fired(cand)
                continue

            # Generation-ahead phase-lag check: model already stated this fact
            coverage = _content_word_coverage(cand.text, clean_gen_tail)
            jacc = _jaccard_text(cand.text, clean_gen_tail)
            if coverage >= 0.55 or jacc >= 0.55:
                accumulator.mark_fired(cand)
                accumulator.apply_lateral_inhibition(cand)
                continue

            # Winner selected for delivery
            accumulator.mark_fired(cand)
            accumulator.apply_lateral_inhibition(cand)

            formatted_cue = FirstPersonCueFormatter.format_cue(cand)
            self.last_injection_tok = current_tok_idx
            self.injections_count += 1
            self.injected_texts.append(cand.text)
            if cand.embedding is not None:
                self.injected_embeddings.append(cand.embedding)

            event = SubconsciousCueEvent(
                memory_id=cand.memory_id,
                raw_text=cand.text,
                formatted_cue=formatted_cue,
                memory_type=cand.memory_type,
                trigger_token_idx=accumulator.last_probe_end_tok_by_id.get(mid, current_tok_idx),
                delivered_token_idx=current_tok_idx,
                accumulated_energy=round(float(energy), 6),
                converging_pathways=sorted(accumulator.pathways_by_id.get(mid, set())),
                injection_style=self.config.injection_style,
                probe_latency_ms=round(accumulator.last_probe_latency_ms_by_id.get(mid, 0.0), 3),
            )
            self.events.append(event)
            return event

        return None


def _extract_packet_exclusions(initial_packet: Any | None) -> tuple[set[str], list[str]]:
    excluded_ids: set[str] = set()
    excluded_texts: list[str] = []
    if initial_packet is None:
        return excluded_ids, excluded_texts

    memories = getattr(initial_packet, "all_memories", None)
    if memories is None:
        memories = []
        for attr in (
            "ranked_memories",
            "facts",
            "recent_episodes",
            "preferences",
            "procedures",
            "constraints",
        ):
            memories.extend(getattr(initial_packet, attr, None) or [])

    for mem in memories:
        rec = getattr(mem, "record", mem)
        for attr in ("id", "key"):
            val = getattr(rec, attr, None)
            if val:
                excluded_ids.add(str(val))
        meta = getattr(rec, "metadata", None) or {}
        if isinstance(meta, dict):
            for mkey in (
                "parent_episode_id",
                "target_episode_id",
                "parent_id",
                "consolidated_into_fact_key",
                "source_episode_id",
            ):
                val = meta.get(mkey)
                if val:
                    excluded_ids.add(str(val))
            for ev_id in meta.get("evidence_ids") or []:
                if ev_id:
                    excluded_ids.add(str(ev_id))
        txt = getattr(rec, "text", None)
        if txt and str(txt).strip():
            excluded_texts.append(str(txt).strip())

    return excluded_ids, excluded_texts


class SubconsciousSession:
    """Turn-scoped subconscious session unifying leaky evidence accumulation and delivery gating."""

    def __init__(
        self,
        config: SubconsciousConfig | None = None,
        *,
        prompt_text: str = "",
        prompt_embedding: list[float] | np.ndarray | None = None,
        initial_packet: Any | None = None,
    ) -> None:
        self.config = config or SubconsciousConfig()
        excluded_ids, packet_texts = _extract_packet_exclusions(initial_packet)
        excluded_texts = (
            [prompt_text.strip()] if prompt_text and prompt_text.strip() else []
        ) + packet_texts

        self.accumulator = SubconsciousAccumulator(self.config, excluded_ids=excluded_ids)
        self.gate = DeliveryGate(
            self.config,
            excluded_texts=excluded_texts,
            prompt_embedding=prompt_embedding,
        )

    @property
    def excluded_ids(self) -> set[str]:
        return self.accumulator.excluded_ids

    @property
    def excluded_texts(self) -> list[str]:
        return self.gate.excluded_texts

    @property
    def fired_ids(self) -> set[str]:
        return self.accumulator.fired_ids

    @property
    def energy_by_id(self) -> dict[str, float]:
        return self.accumulator.energy_by_id

    @property
    def pathways_by_id(self) -> dict[str, set[str]]:
        return self.accumulator.pathways_by_id

    @property
    def clause_spans_by_id(self) -> dict[str, list[int]]:
        return self.accumulator.clause_spans_by_id

    @property
    def converged_bonus_granted(self) -> set[str]:
        return self.accumulator.converged_bonus_granted

    @property
    def last_decay_tok(self) -> int:
        return self.accumulator.last_decay_tok

    @property
    def last_injection_tok(self) -> int:
        return self.gate.last_injection_tok

    @property
    def injections_count(self) -> int:
        return self.gate.injections_count

    @property
    def events(self) -> list[SubconsciousCueEvent]:
        return self.gate.events

    def ingest_probe(self, envelope: ProbeEnvelope, current_tok_idx: int) -> None:
        """Ingest a background ProbeEnvelope into the leaky accumulator."""
        self.accumulator.ingest_probe(envelope, current_tok_idx)

    def try_deliver_at_boundary(
        self,
        *,
        current_tok_idx: int,
        full_generated_text: str,
        recent_delta: str = "",
    ) -> SubconsciousCueEvent | None:
        """Evaluate delivery gate and boundary safety; return SubconsciousCueEvent if fired."""
        return self.gate.try_deliver_at_boundary(
            self.accumulator,
            current_tok_idx=current_tok_idx,
            full_generated_text=full_generated_text,
            recent_delta=recent_delta,
        )
