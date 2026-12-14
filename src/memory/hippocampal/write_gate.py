"""Write gate: decide whether and how to store incoming information."""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ...core.config import get_settings
from ...core.enums import MemoryType
from ..working.models import ChunkType, SemanticChunk

if TYPE_CHECKING:
    from ...extraction.unified_write_extractor import UnifiedExtractionResult


class WriteDecision(StrEnum):
    STORE = "store"
    SKIP = "skip"
    REDACT_AND_STORE = "redact_and_store"


@dataclass
class WriteGateResult:
    decision: WriteDecision
    memory_types: list[MemoryType]
    importance: float
    novelty: float
    risk_flags: list[str]
    redaction_required: bool
    reason: str
    sanitized_text: str | None = None
    redaction_receipt: Any | None = None
    decoder_outcome: Any | None = None


@dataclass
class WriteGateConfig:
    min_importance: float = 0.3
    min_novelty: float = 0.2
    pii_patterns: list[str] = field(default_factory=list)
    secret_patterns: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.pii_patterns:
            self.pii_patterns = [
                r"\b\d{3}-\d{2}-\d{4}\b",  # SSN
                r"\b\d{16}\b",  # credit card
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # email
                r"(?<!\w)(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}(?!\w)",
                r"(?<!\w)\+\d{1,3}[\s.\-]?(?:\(?\d{1,4}\)?[\s.\-]?){2,5}\d{2,4}(?!\w)",
                (
                    r"\b\d{1,6}[A-Za-z]?\s+[A-Za-z0-9][A-Za-z0-9\s\.\-]{1,50}?\s+"
                    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|"
                    r"way|terrace|ter|place|pl|parkway|pkwy)\b"
                ),
                (
                    r"\b\d{1,4}[A-Za-z]?\s+[A-Za-z][A-Za-z0-9\s\.\-]{1,50}?\s+"
                    r"(?:road|rd|street|st|lane|ln|avenue|ave|close|cl|drive|dr)\b"
                ),
                r"\b[A-Z]{1,2}\d{6,9}\b",  # passport number
                r"\b\d{7,8}[A-Z]\b",  # driver license (UK-style)
            ]
        if not self.secret_patterns:
            self.secret_patterns = [
                r"password\s*[:=]\s*\S+",
                r"api[_-]?key\s*[:=]\s*\S+",
                r"\b(?:api[_-]?secret|client[_-]?secret|secret[_-]?key|jwt[_-]?secret)\s*[:=]\s*\S+",
                r"\bsecret\s*=\s*\S+",
                r"\bsecret\s*:\s*['\"]?[A-Za-z0-9_\-\./+=]{14,}",
                r"\b(?:access[_-]?token|auth[_-]?token|bearer[_-]?token|refresh[_-]?token|api[_-]?token)\s*[:=]\s*\S+",
                r"\btoken\s*=\s*\S+",
                r"\btoken\s*:\s*['\"]?[A-Za-z0-9_\-\./+=]{14,}",
            ]


class WriteGate:
    """Decides whether to store information in long-term memory."""

    def __init__(
        self,
        config: WriteGateConfig | None = None,
        known_facts_cache: set[str] | None = None,
        regrowth_ledger: Any | None = None,
        late_replay_guard: Any | None = None,
        privacy_gate: Any | None = None,
        decoder_checker: Any | None = None,
    ) -> None:
        self.config = config or WriteGateConfig()
        self._known_facts = known_facts_cache or set()
        self.regrowth_ledger = regrowth_ledger
        self.late_replay_guard = late_replay_guard
        self.privacy_gate = privacy_gate
        self.decoder_checker = decoder_checker
        self._secret_patterns = [re.compile(p, re.I) for p in self.config.secret_patterns]
        self._pii_patterns = [re.compile(p, re.I) for p in self.config.pii_patterns]

    def evaluate(
        self,
        chunk: SemanticChunk,
        existing_memories: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
        unified_result: "UnifiedExtractionResult | None" = None,
        precomputed_novelty: float | None = None,
        precomputed_pii: bool | None = None,
    ) -> WriteGateResult:
        risk_flags: list[str] = []
        settings = get_settings().features
        sanitized_text: str | None = None
        redaction_receipt: Any | None = None
        decoder_outcome: Any | None = None
        pre_append_redacted = False

        if self.decoder_checker is not None:
            chunk_meta = getattr(chunk, "metadata", None) or {}
            ctx = context or {}
            t_id = str(ctx.get("tenant_id") or chunk_meta.get("tenant_id") or "default").strip()
            trust_tier = (
                str(
                    ctx.get("trust_tier")
                    or ctx.get("epistemic_trust")
                    or chunk_meta.get("trust_tier")
                    or chunk_meta.get("epistemic_trust")
                    or ""
                )
                .strip()
                .lower()
            )
            raw_payload = (
                ctx.get("raw_payload")
                if ctx.get("raw_payload") is not None
                else chunk_meta.get("raw_payload")
            )
            if raw_payload is not None or trust_tier:
                decoder_outcome = self.decoder_checker.inspect_payload(
                    raw_payload if raw_payload is not None else chunk.text,
                    tenant_id=t_id,
                    trust_tier=trust_tier or "trusted",
                    record_id=str(ctx.get("memory_id") or chunk_meta.get("memory_id") or chunk.id),
                )
                if not decoder_outcome.allow_ingest:
                    risk_flags.append(decoder_outcome.state)
                    for reason_tag in decoder_outcome.discrepancy_reasons:
                        if reason_tag not in risk_flags:
                            risk_flags.append(reason_tag)
                    return WriteGateResult(
                        decision=WriteDecision.SKIP,
                        memory_types=[],
                        importance=chunk.salience,
                        novelty=0.0,
                        risk_flags=risk_flags,
                        redaction_required=False,
                        reason=(
                            f"Quarantined by DualDecoderIntegrityChecker ({decoder_outcome.state})"
                        ),
                        decoder_outcome=decoder_outcome,
                    )

        if self.privacy_gate is not None:
            chunk_meta = getattr(chunk, "metadata", None) or {}
            t_id = str(
                (context or {}).get("tenant_id") or chunk_meta.get("tenant_id") or "default"
            ).strip()
            pg_out = self.privacy_gate.inspect_before_append(chunk.text, tenant_id=t_id)
            sanitized_text = pg_out.sanitized_text
            redaction_receipt = pg_out.receipt
            if not pg_out.allow_append or pg_out.action == "quarantine":
                risk_flags.append("pre_append_quarantined")
                if pg_out.classification == "secret":
                    risk_flags.append("contains_secrets")
                elif pg_out.classification == "pii":
                    risk_flags.append("contains_pii")
                return WriteGateResult(
                    decision=WriteDecision.SKIP,
                    memory_types=[],
                    importance=chunk.salience,
                    novelty=0.0,
                    risk_flags=risk_flags,
                    redaction_required=False,
                    reason="Quarantined by PreAppendPrivacyGate before append",
                    sanitized_text=sanitized_text,
                    redaction_receipt=redaction_receipt,
                )
            if pg_out.action == "redact":
                pre_append_redacted = True
                risk_flags.append("pre_append_redacted")
                if pg_out.classification == "secret":
                    risk_flags.append("contains_secrets")
                elif pg_out.classification == "pii":
                    risk_flags.append("contains_pii")

        effective_text = sanitized_text if sanitized_text is not None else chunk.text

        if self.privacy_gate is None and self._check_secrets(effective_text):
            risk_flags.append("contains_secrets")
            return WriteGateResult(
                decision=WriteDecision.SKIP,
                memory_types=[],
                importance=chunk.salience,
                novelty=0.0,
                risk_flags=risk_flags,
                redaction_required=False,
                reason="Contains potential secrets - skipping",
            )

        write_intent = (
            str(
                (context or {}).get("write_intent")
                or (context or {}).get("intent")
                or (getattr(chunk, "metadata", None) or {}).get("write_intent")
                or (getattr(chunk, "metadata", None) or {}).get("intent")
                or ""
            )
            .strip()
            .lower()
        )
        attempt_id = str(
            (context or {}).get("attempt_id")
            or (getattr(chunk, "metadata", None) or {}).get("attempt_id")
            or ""
        ).strip()

        if self.late_replay_guard is not None:
            chunk_meta = getattr(chunk, "metadata", None) or {}
            ctx = context or {}
            tenant_id = str(ctx.get("tenant_id") or chunk_meta.get("tenant_id") or "").strip()
            namespace = str(ctx.get("namespace") or chunk_meta.get("namespace") or "").strip()
            logical_id = (
                ctx.get("logical_id")
                or ctx.get("memory_id")
                or chunk_meta.get("logical_id")
                or chunk_meta.get("memory_id")
            )
            idempotency_key = (
                ctx.get("idempotency_key")
                or chunk_meta.get("idempotency_key")
                or (attempt_id if attempt_id else None)
            )
            write_timestamp = ctx.get("write_timestamp") or chunk_meta.get("write_timestamp")
            retry_horizon_raw = (
                ctx.get("retry_horizon_seconds")
                if ctx.get("retry_horizon_seconds") is not None
                else chunk_meta.get("retry_horizon_seconds")
            )
            retry_horizon_seconds = (
                float(retry_horizon_raw) if retry_horizon_raw is not None else None
            )
            replay_verdict = self.late_replay_guard.check_write(
                tenant_id,
                chunk.text,
                logical_id=str(logical_id) if logical_id is not None else None,
                idempotency_key=str(idempotency_key) if idempotency_key is not None else None,
                namespace=namespace,
                write_intent=write_intent,
                write_timestamp=write_timestamp,
                retry_horizon_seconds=retry_horizon_seconds,
                now=ctx.get("now"),
            )
            if not replay_verdict.allowed:
                risk_flags.append(replay_verdict.status)
                return WriteGateResult(
                    decision=WriteDecision.SKIP,
                    memory_types=[],
                    importance=chunk.salience,
                    novelty=0.0,
                    risk_flags=risk_flags,
                    redaction_required=False,
                    reason=replay_verdict.reason,
                )

        if self.regrowth_ledger is not None:
            chunk_meta = getattr(chunk, "metadata", None) or {}
            tenant_id = str(
                (context or {}).get("tenant_id") or chunk_meta.get("tenant_id") or ""
            ).strip()
            namespace = str(
                (context or {}).get("namespace") or chunk_meta.get("namespace") or ""
            ).strip()
            write_src = str(
                (context or {}).get("source") or chunk_meta.get("source") or "write_gate"
            ).strip()
            regrowth_verdict = self.regrowth_ledger.check_and_record_write(
                tenant_id,
                chunk.text,
                namespace=namespace,
                write_intent=write_intent,
                source=write_src,
            )
            if regrowth_verdict.action == "quarantine_regrowth":
                risk_flags.append("deletion_regrowth_quarantined")
                return WriteGateResult(
                    decision=WriteDecision.SKIP,
                    memory_types=[],
                    importance=chunk.salience,
                    novelty=0.0,
                    risk_flags=risk_flags,
                    redaction_required=False,
                    reason=regrowth_verdict.reason,
                )

        redaction_required: bool
        if pre_append_redacted:
            redaction_required = True
        # Master PII switch: when disabled, skip all PII detection (eval mode)
        elif not settings.pii_redaction_enabled:
            redaction_required = False
        elif settings.use_llm_enabled and unified_result is not None:
            redaction_required = bool(unified_result.pii_spans)
            if redaction_required:
                risk_flags.append("contains_pii")
        else:
            has_pii = (
                precomputed_pii
                if precomputed_pii is not None
                else self._predict_pii(effective_text)
            )
            if has_pii:
                risk_flags.append("contains_pii")
                redaction_required = True
            else:
                redaction_required = False

        effective_chunk_type: ChunkType | None = None
        if unified_result is not None and settings.use_llm_enabled and unified_result.memory_type:
            effective_chunk_type = _MEMORY_TYPE_TO_CHUNK_TYPE.get(
                unified_result.memory_type, ChunkType.STATEMENT
            )

        importance: float
        if settings.use_llm_enabled and unified_result is not None:
            importance = unified_result.importance
        else:
            importance = self._predict_importance(
                chunk, context, effective_chunk_type=effective_chunk_type
            )
        novelty = (
            precomputed_novelty
            if precomputed_novelty is not None
            else self._compute_novelty(chunk, existing_memories)
        )
        if write_intent in {
            "repair",
            "retry",
            "reverify",
            "revert",
            "deliberate_revert",
            "restore",
        } or bool(attempt_id):
            novelty = max(novelty, 0.85)
            importance = max(importance, self.config.min_importance)
        memory_types = self._determine_memory_types(
            chunk, effective_chunk_type=effective_chunk_type
        )

        # Skip if novelty alone is below minimum threshold (MED-17)
        if novelty < self.config.min_novelty:
            return WriteGateResult(
                decision=WriteDecision.SKIP,
                memory_types=[],
                importance=importance,
                novelty=novelty,
                risk_flags=risk_flags,
                redaction_required=False,
                reason=f"Below novelty threshold: {novelty:.2f} < {self.config.min_novelty:.2f}",
            )

        combined_score = (importance * 0.6) + (novelty * 0.4)

        if combined_score < self.config.min_importance:
            return WriteGateResult(
                decision=WriteDecision.SKIP,
                memory_types=[],
                importance=importance,
                novelty=novelty,
                risk_flags=risk_flags,
                redaction_required=False,
                reason=f"Below importance threshold: {combined_score:.2f}",
            )

        decision = WriteDecision.REDACT_AND_STORE if redaction_required else WriteDecision.STORE

        return WriteGateResult(
            decision=decision,
            memory_types=memory_types,
            importance=importance,
            novelty=novelty,
            risk_flags=risk_flags,
            redaction_required=redaction_required,
            reason=f"Score: {combined_score:.2f}, importance: {importance:.2f}, novelty: {novelty:.2f}",
            sanitized_text=sanitized_text,
            redaction_receipt=redaction_receipt,
            decoder_outcome=decoder_outcome,
        )

    def _check_secrets(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self._secret_patterns)

    def _predict_pii(self, text: str) -> bool:
        if not text.strip():
            return False
        return any(pattern.search(text) for pattern in self._pii_patterns)

    _STATE_SHIFT_MARKERS: tuple[str, ...] = (
        "no longer",
        "anymore",
        "stopped",
        "quit",
        "started",
        "switched",
        "moved to",
        "changed my",
        "used to",
        "actually",
        "instead",
        "ever since",
        "since my",
        "since the",
        "recovering from",
    )

    _SUBTLE_CUE_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(
            r"\b(?:ever since|because of|due to|after my|since my|made me|learned the hard way|"
            r"allergic|intolerant|scared of|afraid of|terrified of|regret|traumatized)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:no longer|stopped\s+\w+ing|quit\s+\w+ing|used to\s+\w+|switched to|"
            r"recovering from|injured my|on a strict|taking a break from)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:saving up for|working toward|preparing for|training for|studying for|"
            r"hoping to|planning to|my goal is|aiming to)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:i value|important to me|believe in|prioriti[sz]e|non-negotiable|"
            r"personal rule|promised myself|vowed to|refuse to)\b",
            re.I,
        ),
    )

    @classmethod
    def _has_implicit_constraint_or_shift(cls, text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        if any(m in lower for m in cls._STATE_SHIFT_MARKERS):
            return True
        return any(p.search(text) for p in cls._SUBTLE_CUE_PATTERNS)

    def _predict_importance(
        self,
        chunk: SemanticChunk,
        context: dict[str, Any] | None = None,
        effective_chunk_type: ChunkType | None = None,
    ) -> float:
        _ = context, effective_chunk_type
        # Upstream chunk salience is the baseline importance signal; subtle causal/state/goal/value
        # disclosures phrased as casual statements get a floor so default thresholds never drop them.
        base = max(0.0, min(1.0, chunk.salience))
        if base >= 0.35 and self._has_implicit_constraint_or_shift(chunk.text):
            return max(base, 0.58)
        return base

    def _compute_novelty(
        self,
        chunk: SemanticChunk,
        existing_memories: list[dict[str, Any]] | None = None,
    ) -> float:
        # Check known facts cache first (MED-16)
        chunk_text_lower = chunk.text.lower().strip()
        if chunk_text_lower in self._known_facts:
            return 0.0

        if not existing_memories:
            return 1.0

        has_cue_or_shift = self._has_implicit_constraint_or_shift(chunk.text)
        polarity_tokens = {
            "not",
            "never",
            "no",
            "stopped",
            "quit",
            "anymore",
            "instead",
            "used",
            "switched",
            "former",
            "now",
        }
        chunk_words = set(chunk_text_lower.split())
        for mem in existing_memories:
            mem_text = (mem.get("text") or "").lower().strip()
            if chunk_text_lower == mem_text:
                return 0.0
            mem_words = set(mem_text.split())
            if chunk_words and mem_words:
                overlap = len(chunk_words & mem_words) / len(chunk_words | mem_words)
                if overlap > 0.8:
                    # Never suppress polarity/state-shift updates ("I eat shellfish" -> "I no longer eat shellfish")
                    if has_cue_or_shift or ((chunk_words ^ mem_words) & polarity_tokens):
                        return 0.6
                    return 0.2
                if overlap > 0.5:
                    if has_cue_or_shift:
                        return 0.7
                    return 0.5
        return 1.0

    def compute_novelty_batch(
        self,
        chunks: "list[SemanticChunk]",
        existing_memories: list[dict[str, Any]] | None = None,
    ) -> list[float]:
        """Compute novelty for all chunks (Jaccard, cheap enough to loop)."""
        return [self._compute_novelty(chunk, existing_memories) for chunk in chunks]

    def _determine_memory_types(
        self, chunk: SemanticChunk, effective_chunk_type: ChunkType | None = None
    ) -> list[MemoryType]:
        mapping = {
            ChunkType.PREFERENCE: [MemoryType.PREFERENCE],
            ChunkType.CONSTRAINT: [MemoryType.CONSTRAINT],
            ChunkType.FACT: [MemoryType.SEMANTIC_FACT, MemoryType.EPISODIC_EVENT],
            ChunkType.EVENT: [MemoryType.EPISODIC_EVENT],
            ChunkType.STATEMENT: [MemoryType.EPISODIC_EVENT],
            ChunkType.INSTRUCTION: [MemoryType.TASK_STATE],
            ChunkType.QUESTION: [MemoryType.EPISODIC_EVENT],
            ChunkType.OPINION: [MemoryType.HYPOTHESIS],
        }
        ct = effective_chunk_type if effective_chunk_type is not None else chunk.chunk_type
        return mapping.get(ct, [MemoryType.EPISODIC_EVENT])

    def compute_surprise_index(
        self,
        chunk: SemanticChunk,
        existing_memories: list[dict[str, Any]] | None = None,
    ) -> float:
        """Compute Thalamic/Amygdala surprise & prediction-error index in [0.0, 1.0].

        High surprise (emotional arousal, causal/prospective triggers, constraint shifts,
        dense proper entities, or high novelty) recruits synchronous System-2 cortical
        LLM extraction; low surprise fast-paths through System-1 (<50ms) and queues for
        background Sharp-Wave Ripple (SWR) sleep replay.
        """
        from ..prospective import ProspectiveMemoryEngine
        from ..somatic import SomaticMarkerAnalyzer

        text = (chunk.text or "").strip()
        if not text:
            return 0.0

        novelty = self._compute_novelty(chunk, existing_memories)
        if novelty <= 0.1:
            return 0.05

        somatic = SomaticMarkerAnalyzer.analyze(text)
        triggers = ProspectiveMemoryEngine.induce_triggers(text, max_count=2)

        # Count proper-noun / numeric anchors
        proper_anchors = len(re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b|\b\d{4}\b", text))
        entity_density = min(1.0, proper_anchors / 4.0)

        # Check for belief-update / contradiction / constraint cues
        lower = text.lower()
        has_shift_cue = any(
            cue in lower
            for cue in (
                "actually",
                "anymore",
                "no longer",
                "instead",
                "changed my",
                "used to",
                "moved to",
                "switched to",
                "must",
                "never",
                "always",
                "allergic",
                "prefer",
                "goal",
            )
        )

        score = (
            0.25 * novelty
            + 0.20 * max(0.0, min(1.0, chunk.salience))
            + 0.25 * somatic.arousal
            + 0.15 * entity_density
            + (0.15 if triggers or has_shift_cue else 0.0)
        )
        return round(max(0.0, min(1.0, score)), 4)


_MEMORY_TYPE_TO_CHUNK_TYPE: dict[str, ChunkType] = {
    "preference": ChunkType.PREFERENCE,
    "constraint": ChunkType.CONSTRAINT,
    "semantic_fact": ChunkType.FACT,
    "episodic_event": ChunkType.EVENT,
    "task_state": ChunkType.INSTRUCTION,
    "hypothesis": ChunkType.OPINION,
    "procedure": ChunkType.INSTRUCTION,
    "conversation": ChunkType.EVENT,
    "message": ChunkType.EVENT,
    "state_transition": ChunkType.EVENT,
    "gotcha": ChunkType.CONSTRAINT,
}
