"""Link-Level Provenance: per-stage authorship with adjacent-link disagreement detection.

Tracks per-stage authorship `(stage_name, stage_version, input_hash, output_hash)`
across consolidation and retrieval stages (`extraction -> clustering -> summarization -> migration`),
detecting adjacent-link hash handoff breaks, deontic modality contradictions, decision
reversals, and cross-session revision disagreements.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .epistemic_fidelity import classify_deontic_modality

CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "extraction",
    "clustering",
    "summarization",
    "migration",
)

_STRONG_MODALITIES: frozenset[str] = frozenset({"prohibition", "hold", "obligation"})
_PERMISSIVE_OR_WEAK_MODALITIES: frozenset[str] = frozenset({"permission", "intention", "factual"})


def compute_stage_payload_hash(payload: str | Sequence[str]) -> str:
    """Compute a deterministic 16-hex-char SHA-256 digest for stage input/output text(s)."""
    if isinstance(payload, str):
        normalized = payload.strip()
    else:
        normalized = "\n".join(str(item) for item in payload if isinstance(item, str) and item)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def dominant_stage_modality(payload: str | Sequence[str]) -> str:
    """Determine the dominant deontic modality across one or more texts."""
    texts = [payload] if isinstance(payload, str) else [s for s in payload if isinstance(s, str)]
    priority = {
        "prohibition": 5,
        "hold": 4,
        "obligation": 3,
        "permission": 2,
        "intention": 1,
        "factual": 0,
    }
    best_mod = "factual"
    best_rank = -1
    for txt in texts:
        if not txt.strip():
            continue
        mod = classify_deontic_modality(txt)
        rank = priority.get(mod, 0)
        if rank > best_rank:
            best_rank = rank
            best_mod = mod
    return best_mod


@dataclass(frozen=True)
class StageLink:
    """Immutable authorship record for a single memory pipeline stage."""

    stage_name: str
    stage_version: str
    input_hash: str
    output_hash: str
    input_modality: str = "factual"
    output_modality: str = "factual"
    author_agent: str = "system"
    session_id: str = ""
    decision: str = "keep"
    reconciled: bool = False
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_texts(
        cls,
        *,
        stage_name: str,
        stage_version: str,
        input_texts: str | Sequence[str],
        output_texts: str | Sequence[str],
        author_agent: str = "system",
        session_id: str = "",
        decision: str = "keep",
        reconciled: bool = False,
        timestamp: datetime | None = None,
    ) -> StageLink:
        """Construct a StageLink by hashing and classifying stage input and output texts."""
        return cls(
            stage_name=str(stage_name).strip().lower(),
            stage_version=str(stage_version).strip() or "v1",
            input_hash=compute_stage_payload_hash(input_texts),
            output_hash=compute_stage_payload_hash(output_texts),
            input_modality=dominant_stage_modality(input_texts),
            output_modality=dominant_stage_modality(output_texts),
            author_agent=str(author_agent).strip() or "system",
            session_id=str(session_id).strip(),
            decision=str(decision).strip().lower() or "keep",
            reconciled=bool(reconciled),
            timestamp=timestamp or datetime.now(UTC),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "stage_version": self.stage_version,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "input_modality": self.input_modality,
            "output_modality": self.output_modality,
            "author_agent": self.author_agent,
            "session_id": self.session_id,
            "decision": self.decision,
            "reconciled": self.reconciled,
            "timestamp": self.timestamp.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageLink:
        raw_ts = data.get("timestamp")
        ts = datetime.now(UTC)
        if isinstance(raw_ts, str) and raw_ts:
            try:
                parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                ts = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                ts = datetime.now(UTC)
        elif isinstance(raw_ts, datetime):
            ts = raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=UTC)
        return cls(
            stage_name=str(data.get("stage_name") or "").strip().lower(),
            stage_version=str(data.get("stage_version") or "v1").strip(),
            input_hash=str(data.get("input_hash") or "").strip(),
            output_hash=str(data.get("output_hash") or "").strip(),
            input_modality=str(data.get("input_modality") or "factual").strip().lower(),
            output_modality=str(data.get("output_modality") or "factual").strip().lower(),
            author_agent=str(data.get("author_agent") or "system").strip(),
            session_id=str(data.get("session_id") or "").strip(),
            decision=str(data.get("decision") or "keep").strip().lower(),
            reconciled=bool(data.get("reconciled", False)),
            timestamp=ts,
        )


@dataclass(frozen=True)
class LinkDisagreement:
    """Detected contradiction or broken handoff between two adjacent pipeline stages."""

    upstream_stage: str
    downstream_stage: str
    upstream_version: str
    downstream_version: str
    disagreement_types: tuple[str, ...]
    upstream_output_hash: str
    downstream_input_hash: str
    upstream_modality: str
    downstream_modality: str
    confidence_discount: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "upstream_stage": self.upstream_stage,
            "downstream_stage": self.downstream_stage,
            "upstream_version": self.upstream_version,
            "downstream_version": self.downstream_version,
            "disagreement_types": list(self.disagreement_types),
            "upstream_output_hash": self.upstream_output_hash,
            "downstream_input_hash": self.downstream_input_hash,
            "upstream_modality": self.upstream_modality,
            "downstream_modality": self.downstream_modality,
            "confidence_discount": round(self.confidence_discount, 4),
        }


class LinkProvenanceChain:
    """Ordered chain of per-stage authorship links with adjacent-link disagreement detection."""

    def __init__(
        self,
        record_id: str = "",
        links: Sequence[StageLink] | None = None,
        *,
        reconsolidation_threshold: int = 2,
    ) -> None:
        self.record_id = str(record_id).strip()
        self._links: list[StageLink] = list(links) if links else []
        self.reconsolidation_threshold = max(1, int(reconsolidation_threshold))

    @property
    def links(self) -> tuple[StageLink, ...]:
        return tuple(self._links)

    def append_link(self, link: StageLink) -> StageLink:
        self._links.append(link)
        return link

    def record_stage(
        self,
        *,
        stage_name: str,
        stage_version: str,
        input_texts: str | Sequence[str],
        output_texts: str | Sequence[str],
        author_agent: str = "system",
        session_id: str = "",
        decision: str = "keep",
        reconciled: bool = False,
    ) -> StageLink:
        link = StageLink.from_texts(
            stage_name=stage_name,
            stage_version=stage_version,
            input_texts=input_texts,
            output_texts=output_texts,
            author_agent=author_agent,
            session_id=session_id,
            decision=decision,
            reconciled=reconciled,
        )
        return self.append_link(link)

    @staticmethod
    def _compare_pair(prev: StageLink, curr: StageLink) -> LinkDisagreement | None:
        if curr.reconciled:
            return None

        reasons: list[str] = []
        discount = 0.0

        # 1. Adjacent stage hash handoff mismatch
        if prev.output_hash and curr.input_hash and prev.output_hash != curr.input_hash:
            reasons.append("broken_hash_handoff")
            discount += 0.15

        # 2. Intra-stage or inter-stage deontic modality softening / inversion
        if (
            prev.output_modality in _STRONG_MODALITIES
            and curr.output_modality in _PERMISSIVE_OR_WEAK_MODALITIES
        ) or (
            curr.input_modality in _STRONG_MODALITIES
            and curr.output_modality in _PERMISSIVE_OR_WEAK_MODALITIES
        ):
            reasons.append("modality_contradiction")
            discount += 0.20
        elif (
            prev.output_modality in {"prohibition", "hold"} and curr.output_modality == "permission"
        ):
            reasons.append("modality_contradiction")
            discount += 0.25

        # 3. Decision rationale reversal across adjacent links
        if (
            prev.decision in {"drop", "demote", "quarantine"}
            and curr.decision in {"surface", "promote"}
        ) or (prev.decision == "preserve_verbatim" and curr.decision in {"drop", "compress"}):
            reasons.append("decision_reversal")
            discount += 0.15

        # 4. Cross-session revision contradicting writer session without reconciliation
        if (
            (curr.stage_name == "revision" or curr.decision == "revise")
            and prev.session_id
            and curr.session_id
            and prev.session_id != curr.session_id
        ):
            reasons.append("unreconciled_cross_session_revision")
            discount += 0.10

        if not reasons:
            return None

        return LinkDisagreement(
            upstream_stage=prev.stage_name,
            downstream_stage=curr.stage_name,
            upstream_version=prev.stage_version,
            downstream_version=curr.stage_version,
            disagreement_types=tuple(reasons),
            upstream_output_hash=prev.output_hash,
            downstream_input_hash=curr.input_hash,
            upstream_modality=prev.output_modality,
            downstream_modality=curr.output_modality,
            confidence_discount=min(0.45, discount),
        )

    def detect_disagreements(self) -> list[LinkDisagreement]:
        """Inspect all adjacent stage pairs (and single-link internal modality flips)."""
        disagreements: list[LinkDisagreement] = []
        if len(self._links) == 1:
            only = self._links[0]
            if (
                not only.reconciled
                and only.input_modality in _STRONG_MODALITIES
                and only.output_modality in _PERMISSIVE_OR_WEAK_MODALITIES
            ):
                disagreements.append(
                    LinkDisagreement(
                        upstream_stage=only.stage_name,
                        downstream_stage=only.stage_name,
                        upstream_version=only.stage_version,
                        downstream_version=only.stage_version,
                        disagreement_types=("modality_contradiction",),
                        upstream_output_hash=only.input_hash,
                        downstream_input_hash=only.output_hash,
                        upstream_modality=only.input_modality,
                        downstream_modality=only.output_modality,
                        confidence_discount=0.20,
                    )
                )
            return disagreements

        for idx in range(len(self._links) - 1):
            mismatch = self._compare_pair(self._links[idx], self._links[idx + 1])
            if mismatch is not None:
                disagreements.append(mismatch)
        return disagreements

    def total_confidence_discount(self) -> float:
        """Compute bounded cumulative recall-time confidence discount in [0.0, 0.50]."""
        disagreements = self.detect_disagreements()
        if not disagreements:
            return 0.0
        return round(min(0.50, sum(d.confidence_discount for d in disagreements)), 4)

    def apply_confidence_discount(self, base_confidence: float) -> float:
        """Apply link-disagreement discount to a recall/compaction confidence value."""
        discount = self.total_confidence_discount()
        if discount <= 0.0:
            return base_confidence
        return round(max(0.05, base_confidence * (1.0 - discount)), 4)

    def needs_micro_sleep_reconsolidation(self) -> bool:
        """Return True when disagreement volume or severity warrants bitemporal reconsolidation."""
        disagreements = self.detect_disagreements()
        if len(disagreements) >= self.reconsolidation_threshold:
            return True
        return any(
            "broken_hash_handoff" in d.disagreement_types
            and "modality_contradiction" in d.disagreement_types
            for d in disagreements
        )

    def to_lineage_metadata(self) -> dict[str, Any]:
        """Serialize compact stage links and disagreements for `compaction_lineage`."""
        disagreements = self.detect_disagreements()
        return {
            "record_id": self.record_id,
            "stage_links": [link.to_dict() for link in self._links],
            "link_disagreements": [d.to_dict() for d in disagreements],
            "disagreement_count": len(disagreements),
            "confidence_discount": self.total_confidence_discount(),
            "needs_reconsolidation": self.needs_micro_sleep_reconsolidation(),
        }

    @classmethod
    def from_lineage_metadata(
        cls,
        metadata: dict[str, Any] | None,
        *,
        reconsolidation_threshold: int = 2,
    ) -> LinkProvenanceChain:
        if not isinstance(metadata, dict):
            return cls(reconsolidation_threshold=reconsolidation_threshold)
        raw_links = metadata.get("stage_links")
        links: list[StageLink] = []
        if isinstance(raw_links, list):
            for item in raw_links:
                if isinstance(item, dict):
                    links.append(StageLink.from_dict(item))
        return cls(
            record_id=str(metadata.get("record_id") or ""),
            links=links,
            reconsolidation_threshold=reconsolidation_threshold,
        )
