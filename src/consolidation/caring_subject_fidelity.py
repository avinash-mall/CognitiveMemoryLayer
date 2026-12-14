"""Multi-anchor caring-subject and stakeholder attribution fidelity (v3.4+ frontier).

A summary can preserve every factual/numeric detail while erasing *who* cared,
objected, owned a commitment, or stood as the protected beneficiary ("compression
can leave a polished stranger in your chair").

This module checks multi-anchor stakeholder attribution across four anchor classes
(`episodic`, `procedural`, `salience`, `habit`):
1. Extracts structured `actor` / `caring_subject` / `beneficiary` / `deontic_stake`
   anchors from `metadata` (and optional linear O(N) prose cues).
2. Audits compacted summaries to verify high-salience stakeholder attributions
   survive rather than flattening into anonymous fact-only statements.
3. Emits `IdentityDriftEvent` records with retained `anchor_stub`s, down-weights
   consolidation authority (`authority_multiplier`), and supports repair-on-retrieval
   fallback (`resolve_summary_or_anchor_stub`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

VALID_ANCHOR_CLASSES: frozenset[str] = frozenset({"episodic", "procedural", "salience", "habit"})

_GENERIC_ACTORS: frozenset[str] = frozenset(
    {
        "",
        "system",
        "assistant",
        "agent",
        "default",
        "unknown",
        "unspecified",
        "unspecified_actor",
        "none",
        "auto",
        "worker",
    }
)

_PROSE_CARING_VERBS: tuple[str, ...] = (
    "cares about",
    "cares deeply about",
    "cared about",
    "committed to",
    "commits to",
    "owns the commitment to",
    "objected to",
    "objects to",
    "insisted on",
    "insists on",
    "vouched for",
    "protects",
    "promised to",
    "refused to compromise on",
)

_PROSE_BENEFICIARY_MARKERS: tuple[str, ...] = (
    "on behalf of ",
    "for the sake of ",
    "to protect ",
    "benefiting ",
    "for beneficiary ",
)

_METADATA_CARING_KEYS: frozenset[str] = frozenset(
    {
        "actor",
        "caring_subject",
        "caring_for",
        "beneficiary",
        "stakeholder",
        "commitment_owner",
        "affected_party",
        "deontic_stake",
        "caring_anchors",
    }
)


def has_structured_caring_metadata(
    source_metadata: Sequence[Mapping[str, Any] | None] | None,
) -> bool:
    """Fast O(1)-per-source guard so hot paths without caring metadata pay zero overhead."""
    if not source_metadata:
        return False
    for meta in source_metadata:
        if isinstance(meta, Mapping) and any(
            k in meta and meta[k] not in (None, "", [], {}) for k in _METADATA_CARING_KEYS
        ):
            return True
    return False


def _clean_entity_name(raw: Any) -> str:
    if raw is None:
        return ""
    s = " ".join(str(raw).strip().split()).strip(".,;:!?'\"()[]{}")
    if s.lower() in _GENERIC_ACTORS:
        return ""
    return s


def _entity_present_in_target(entity: str, target_lower: str) -> bool:
    """Check whether a named caring subject/actor/beneficiary survives in target text."""
    clean = _clean_entity_name(entity)
    if not clean:
        return True
    low = clean.lower()
    if low in target_lower:
        return True
    stripped_handle = low.lstrip("@")
    if len(stripped_handle) >= 3 and stripped_handle in target_lower:
        return True
    # Allow surname/handle match for multi-token titled names like "Dr. Maya Lin" -> "lin" / "maya lin"
    parts = [
        p
        for p in stripped_handle.replace("-", " ").split()
        if p not in {"dr", "dr.", "mr", "mr.", "ms", "ms.", "mrs", "mrs.", "prof", "team"}
        and len(p) >= 4
    ]
    return len(parts) >= 2 and all(p in target_lower for p in parts)


@dataclass(frozen=True)
class CaringSubjectAnchor:
    """Multi-anchor identity & caring-subject attribution record."""

    anchor_id: str
    episode_id: str
    actor: str
    caring_subject: str
    beneficiary: str = ""
    deontic_stake: str = ""
    anchor_class: str = "salience"
    salience_weight: float = 0.85

    def render_anchor_stub(self) -> str:
        subj = self.caring_subject or self.actor
        parts = [f"caring_subject={subj}"]
        if self.actor and self.actor != subj:
            parts.append(f"actor={self.actor}")
        if self.beneficiary:
            parts.append(f"beneficiary={self.beneficiary}")
        if self.deontic_stake:
            parts.append(f"stake={self.deontic_stake}")
        parts.append(f"class={self.anchor_class}")
        return f"[CaringAnchor {' | '.join(parts)}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "episode_id": self.episode_id,
            "actor": self.actor,
            "caring_subject": self.caring_subject,
            "beneficiary": self.beneficiary,
            "deontic_stake": self.deontic_stake,
            "anchor_class": self.anchor_class,
            "salience_weight": self.salience_weight,
            "anchor_stub": self.render_anchor_stub(),
        }


@dataclass(frozen=True)
class IdentityDriftEvent:
    """Audit event emitted when compaction preserves facts but drops the caring subject/stakeholder."""

    event_id: str
    episode_id: str
    anchor_id: str
    anchor_class: str
    dropped_roles: tuple[str, ...]
    dropped_entities: tuple[str, ...]
    anchor_stub: str
    identity_loss: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "episode_id": self.episode_id,
            "anchor_id": self.anchor_id,
            "anchor_class": self.anchor_class,
            "dropped_roles": list(self.dropped_roles),
            "dropped_entities": list(self.dropped_entities),
            "anchor_stub": self.anchor_stub,
            "identity_loss": self.identity_loss,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class CaringSubjectFidelityVerdict:
    """Outcome of multi-anchor caring-subject preservation check across compaction."""

    anchors_evaluated: tuple[CaringSubjectAnchor, ...]
    preserved_anchors: tuple[CaringSubjectAnchor, ...]
    dropped_anchors: tuple[CaringSubjectAnchor, ...]
    identity_drift_detected: bool
    identity_loss: str
    anchor_survival_rate: float
    dropped_subjects: tuple[str, ...]
    retained_anchor_stubs: tuple[str, ...]
    drift_events: tuple[IdentityDriftEvent, ...]
    authority_multiplier: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchors_evaluated": [a.to_dict() for a in self.anchors_evaluated],
            "preserved_count": len(self.preserved_anchors),
            "dropped_count": len(self.dropped_anchors),
            "identity_drift_detected": self.identity_drift_detected,
            "identity_loss": self.identity_loss,
            "anchor_survival_rate": self.anchor_survival_rate,
            "dropped_subjects": list(self.dropped_subjects),
            "retained_anchor_stubs": list(self.retained_anchor_stubs),
            "drift_events": [e.to_dict() for e in self.drift_events],
            "authority_multiplier": self.authority_multiplier,
        }


def _extract_prose_anchor(
    text: str,
    *,
    episode_id: str,
) -> list[CaringSubjectAnchor]:
    """Linear O(N) clause scanner extracting explicit caring/commitment subject attributions."""
    if not text:
        return []
    anchors: list[CaringSubjectAnchor] = []
    # Split clauses linearly on sentence terminators
    normalized_breaks = text.replace("\n", ".").replace(";", ".")
    for idx, raw_clause in enumerate(normalized_breaks.split(".")):
        clause = " ".join(raw_clause.strip().split())
        if not clause:
            continue
        low = clause.lower()
        for verb in _PROSE_CARING_VERBS:
            pos = low.find(f" {verb} ")
            if pos <= 0:
                continue
            subj_raw = clause[:pos].strip()
            # Keep trailing 1..4 words as subject noun phrase
            subj_tokens = subj_raw.split()
            if not subj_tokens or len(subj_tokens) > 5:
                continue
            # Require capitalized proper name or @handle so generic pronouns ("we", "they") don't misfire
            first_tok = subj_tokens[0]
            if not (first_tok.startswith("@") or first_tok[0].isupper()):
                continue
            subj = _clean_entity_name(subj_raw)
            if not subj or subj.lower() in {"we", "i", "they", "it", "this", "that", "user"}:
                continue

            rest = clause[pos + len(verb) + 2 :].strip()
            beneficiary = ""
            rest_low = rest.lower()
            for b_marker in _PROSE_BENEFICIARY_MARKERS:
                b_pos = rest_low.find(b_marker)
                if b_pos != -1:
                    ben_tail = rest[b_pos + len(b_marker) :].strip()
                    ben_words = ben_tail.split()[:4]
                    beneficiary = _clean_entity_name(" ".join(ben_words))
                    break

            anchors.append(
                CaringSubjectAnchor(
                    anchor_id=f"csa-{episode_id}-p{idx}",
                    episode_id=episode_id,
                    actor=subj,
                    caring_subject=subj,
                    beneficiary=beneficiary,
                    deontic_stake=rest[:120],
                    anchor_class="salience",
                    salience_weight=0.85,
                )
            )
            break
    return anchors


def extract_caring_subject_anchors(
    source_texts: Sequence[str],
    *,
    source_ids: Sequence[str] | None = None,
    source_metadata: Sequence[Mapping[str, Any] | None] | None = None,
    extract_from_prose: bool = False,
) -> tuple[CaringSubjectAnchor, ...]:
    """Extract structured `actor` / `caring_subject` / `beneficiary` anchors across sources."""
    extracted: list[CaringSubjectAnchor] = []
    max_len = max(len(source_texts), len(source_metadata or ()))

    for idx in range(max_len):
        txt = (
            source_texts[idx]
            if idx < len(source_texts) and isinstance(source_texts[idx], str)
            else ""
        )
        ep_id = str(source_ids[idx]) if source_ids and idx < len(source_ids) else f"src-{idx}"
        meta = (
            source_metadata[idx]
            if source_metadata
            and idx < len(source_metadata)
            and isinstance(source_metadata[idx], Mapping)
            else None
        )

        added_from_meta = False
        if meta is not None:
            raw_list = meta.get("caring_anchors")
            if isinstance(raw_list, Sequence) and not isinstance(raw_list, str | bytes):
                for a_idx, item in enumerate(raw_list):
                    if not isinstance(item, Mapping):
                        continue
                    actor = _clean_entity_name(item.get("actor"))
                    c_subj = _clean_entity_name(
                        item.get("caring_subject")
                        or item.get("commitment_owner")
                        or item.get("stakeholder")
                        or actor
                    )
                    beneficiary = _clean_entity_name(
                        item.get("beneficiary")
                        or item.get("caring_for")
                        or item.get("affected_party")
                    )
                    if not (actor or c_subj or beneficiary):
                        continue
                    a_cls = str(item.get("anchor_class") or "salience").strip().lower()
                    if a_cls not in VALID_ANCHOR_CLASSES:
                        a_cls = "salience"
                    sal = float(item.get("salience_weight", meta.get("salience_weight", 0.85)))
                    stake = str(item.get("deontic_stake") or txt[:120]).strip()
                    extracted.append(
                        CaringSubjectAnchor(
                            anchor_id=str(item.get("anchor_id") or f"csa-{ep_id}-{a_idx}"),
                            episode_id=ep_id,
                            actor=actor or c_subj,
                            caring_subject=c_subj or actor,
                            beneficiary=beneficiary,
                            deontic_stake=stake,
                            anchor_class=a_cls,
                            salience_weight=sal,
                        )
                    )
                    added_from_meta = True

            if not added_from_meta:
                actor = _clean_entity_name(meta.get("actor"))
                c_subj = _clean_entity_name(
                    meta.get("caring_subject")
                    or meta.get("commitment_owner")
                    or meta.get("stakeholder")
                )
                beneficiary = _clean_entity_name(
                    meta.get("beneficiary") or meta.get("caring_for") or meta.get("affected_party")
                )
                stake = str(meta.get("deontic_stake") or "").strip()
                if actor or c_subj or beneficiary:
                    a_cls = str(meta.get("anchor_class") or "episodic").strip().lower()
                    if a_cls not in VALID_ANCHOR_CLASSES:
                        a_cls = "episodic"
                    sal = float(meta.get("salience_weight", 0.85))
                    extracted.append(
                        CaringSubjectAnchor(
                            anchor_id=f"csa-{ep_id}",
                            episode_id=ep_id,
                            actor=actor or c_subj,
                            caring_subject=c_subj or actor,
                            beneficiary=beneficiary,
                            deontic_stake=stake or txt.strip()[:120],
                            anchor_class=a_cls,
                            salience_weight=sal,
                        )
                    )
                    added_from_meta = True

        if extract_from_prose and not added_from_meta and txt:
            extracted.extend(_extract_prose_anchor(txt, episode_id=ep_id))

    return tuple(extracted)


def evaluate_caring_subject_fidelity(
    source_texts: Sequence[str],
    target_text: str,
    *,
    source_ids: Sequence[str] | None = None,
    source_metadata: Sequence[Mapping[str, Any] | None] | None = None,
    explicit_anchors: Sequence[CaringSubjectAnchor] | None = None,
    extract_from_prose: bool = False,
    min_salience_weight: float = 0.5,
    retained_stub_texts: Sequence[str] = (),
) -> CaringSubjectFidelityVerdict:
    """Verify caring-subject, actor, and beneficiary stakeholder anchors survive compaction."""
    anchors = (
        tuple(explicit_anchors)
        if explicit_anchors is not None
        else extract_caring_subject_anchors(
            source_texts,
            source_ids=source_ids,
            source_metadata=source_metadata,
            extract_from_prose=extract_from_prose,
        )
    )
    high_salience = tuple(a for a in anchors if a.salience_weight >= min_salience_weight)
    if not high_salience:
        return CaringSubjectFidelityVerdict(
            anchors_evaluated=(),
            preserved_anchors=(),
            dropped_anchors=(),
            identity_drift_detected=False,
            identity_loss="none",
            anchor_survival_rate=1.0,
            dropped_subjects=(),
            retained_anchor_stubs=(),
            drift_events=(),
            authority_multiplier=1.0,
        )

    combined_target_lower = " ".join(
        [target_text or "", *(str(s) for s in retained_stub_texts)]
    ).lower()

    preserved: list[CaringSubjectAnchor] = []
    dropped: list[CaringSubjectAnchor] = []
    dropped_subjects: list[str] = []
    stubs: list[str] = []
    events: list[IdentityDriftEvent] = []

    for anc in high_salience:
        missing_roles: list[str] = []
        missing_entities: list[str] = []

        primary_subj = anc.caring_subject or anc.actor
        if primary_subj and not _entity_present_in_target(primary_subj, combined_target_lower):
            missing_roles.append("caring_subject")
            missing_entities.append(primary_subj)

        if (
            anc.actor
            and anc.actor != primary_subj
            and not _entity_present_in_target(anc.actor, combined_target_lower)
        ):
            missing_roles.append("actor")
            missing_entities.append(anc.actor)

        if anc.beneficiary and not _entity_present_in_target(
            anc.beneficiary, combined_target_lower
        ):
            missing_roles.append("beneficiary")
            missing_entities.append(anc.beneficiary)

        if not missing_roles:
            preserved.append(anc)
        else:
            dropped.append(anc)
            for ent in missing_entities:
                if ent not in dropped_subjects:
                    dropped_subjects.append(ent)
            stub = anc.render_anchor_stub()
            stubs.append(stub)
            total_roles_present = sum(
                1
                for val in (
                    primary_subj,
                    anc.actor if anc.actor != primary_subj else "",
                    anc.beneficiary,
                )
                if val
            )
            ev_loss = "complete" if len(missing_roles) >= total_roles_present else "partial"
            events.append(
                IdentityDriftEvent(
                    event_id=f"idd-{uuid4().hex[:12]}",
                    episode_id=anc.episode_id,
                    anchor_id=anc.anchor_id,
                    anchor_class=anc.anchor_class,
                    dropped_roles=tuple(missing_roles),
                    dropped_entities=tuple(missing_entities),
                    anchor_stub=stub,
                    identity_loss=ev_loss,
                )
            )

    survival_rate = round(len(preserved) / len(high_salience), 6)
    if not dropped:
        loss_tier = "none"
        mult = 1.0
    elif preserved or any(e.identity_loss == "partial" for e in events):
        loss_tier = "partial"
        mult = 0.65
    else:
        loss_tier = "complete"
        mult = 0.40

    return CaringSubjectFidelityVerdict(
        anchors_evaluated=high_salience,
        preserved_anchors=tuple(preserved),
        dropped_anchors=tuple(dropped),
        identity_drift_detected=len(dropped) > 0,
        identity_loss=loss_tier,
        anchor_survival_rate=survival_rate,
        dropped_subjects=tuple(dropped_subjects),
        retained_anchor_stubs=tuple(stubs),
        drift_events=tuple(events),
        authority_multiplier=mult,
    )


def resolve_summary_or_anchor_stub(
    summary_text: str,
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Repair-on-retrieval helper: restore retained caring-subject stubs when identity drift exists."""
    meta = metadata or {}
    loss_profile = meta.get("loss_profile")
    lp = loss_profile if isinstance(loss_profile, Mapping) else {}
    drift = bool(meta.get("identity_drift") or lp.get("caring_subject_dropped"))
    stubs_raw = meta.get("caring_anchor_stubs") or lp.get("caring_anchor_stubs") or ()
    stubs = (
        [str(s) for s in stubs_raw]
        if isinstance(stubs_raw, Sequence) and not isinstance(stubs_raw, str)
        else []
    )

    if not drift or not stubs:
        return {
            "served_text": summary_text,
            "repaired_from_anchor_stub": False,
            "identity_loss": str(meta.get("identity_loss") or lp.get("identity_loss") or "none"),
            "needs_rederivation": False,
        }

    loss_label = str(meta.get("identity_loss") or lp.get("identity_loss") or "partial")
    if loss_label == "none":
        loss_label = "partial"
    repaired = f"{' '.join(stubs)} {summary_text}".strip()
    return {
        "served_text": repaired,
        "repaired_from_anchor_stub": True,
        "identity_loss": loss_label,
        "needs_rederivation": True,
    }
