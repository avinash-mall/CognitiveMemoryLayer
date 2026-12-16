"""Memory packet builder for LLM consumption."""

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from ..consolidation.provenance_trust_floor import (
    classify_fetch_trust_tier,
    downgrade_only_merge,
)
from ..core.enums import MemoryType
from ..core.schemas import MemoryPacket, RetrievedMemory, source_label
from .span_verification import is_unanchored_verified_metadata

_QUARANTINED_STATES = frozenset({"pending", "unverified", "quarantined"})


def _get_epistemic_state(mem: RetrievedMemory) -> str:
    """Return normalized epistemic_state from a retrieved memory's metadata."""
    meta = getattr(getattr(mem, "record", None), "metadata", None) or {}
    return str(meta.get("epistemic_state") or "").strip().lower()


def _is_quarantined(mem: RetrievedMemory) -> bool:
    """Return True if memory is pending, unverified, or quarantined."""
    return _get_epistemic_state(mem) in _QUARANTINED_STATES


def _is_dmn_prospective(mem: RetrievedMemory) -> bool:
    """Return True if *mem* is a DMN prospective insight trigger."""
    rec = getattr(mem, "record", None)
    if rec is None:
        return False
    meta = getattr(rec, "metadata", None) or {}
    key = str(getattr(rec, "key", None) or "")
    return bool(meta.get("dmn_prospective") or key.startswith("prospective_dmn:"))


def _parse_utc_dt(val: datetime | str | None) -> datetime | None:
    """Parse an optional datetime or ISO-8601 string into timezone-aware UTC."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=UTC)
    raw = str(val).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def evaluate_verification_pin(
    meta: dict[str, Any] | None,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Evaluate a verification_pin contract binding and TTL/expiry without side effects."""
    if not meta or "verification_pin" not in meta:
        return {"pinned": False, "expired": False, "pin_ref": ""}
    pin = meta.get("verification_pin")
    if not isinstance(pin, dict):
        return {"pinned": False, "expired": False, "pin_ref": ""}

    contract_id = str(pin.get("contract_id") or "contract")
    version = str(pin.get("version") or "v1")
    pin_ref = f"{contract_id}@{version}"

    ref_now = _parse_utc_dt(now) or datetime.now(UTC)
    expired = False
    expiry_dt = _parse_utc_dt(pin.get("expires_at"))
    if expiry_dt is not None:
        expired = ref_now > expiry_dt
    else:
        pinned_dt = _parse_utc_dt(pin.get("pinned_at"))
        raw_ttl = pin.get("ttl_seconds") if pin.get("ttl_seconds") is not None else pin.get("ttl")
        if pinned_dt is not None and raw_ttl is not None:
            try:
                ttl_sec = float(raw_ttl)
                expired = ref_now > (pinned_dt + timedelta(seconds=ttl_sec))
            except (TypeError, ValueError):
                pass
    return {"pinned": True, "expired": expired, "pin_ref": pin_ref}


def evaluate_commit_status(
    meta: dict[str, Any] | None,
    *,
    now: datetime | None = None,
) -> str:
    """Evaluate simulated/planned commit status and intention expiry without side effects."""
    if not meta or "commit_status" not in meta:
        return ""
    cs = str(meta.get("commit_status") or "").strip().lower()
    if cs == "expired_intention":
        return "expired_intention"
    if cs in {"simulated", "planned"}:
        exp_raw = meta.get("expires_at")
        if exp_raw:
            exp_dt = _parse_utc_dt(exp_raw)
            ref_now = _parse_utc_dt(now) or datetime.now(UTC)
            if exp_dt is not None and ref_now > exp_dt:
                return "expired_intention"
        return "simulated_intent"
    return cs


def get_serve_status_marker(mem: RetrievedMemory) -> str:
    """Compute a normalized serve-time epistemic/provenance status marker for *mem*."""
    if _is_quarantined(mem):
        return f"quarantined:{_get_epistemic_state(mem)}"
    rec = getattr(mem, "record", None)
    meta = getattr(rec, "metadata", None) or {}
    raw_status = getattr(rec, "status", None)
    status = str(getattr(raw_status, "value", raw_status) or "").strip().lower()
    if meta.get("tombstone_orphaned") or status in {"deleted", "archived", "superseded"}:
        return "provenance_orphaned"
    if meta.get("tombstone_impacted"):
        return "provenance_discounted"
    if meta.get("premise_invalidated") is True:
        return "premise_invalidated"
    addr_status = meta.get("addressability_status")
    if addr_status == "stale_witness":
        return "stale_witness"
    if addr_status == "dangling_pointer":
        return "dangling_pointer"
    rev_status = str(meta.get("revision_status") or "").strip().lower()
    if rev_status == "revision_drifted":
        return "revision_drifted"
    if rev_status == "evidence_unrecoverable":
        return "evidence_unrecoverable"
    if (
        str(meta.get("provenance_kind") or "").strip().lower() == "reconstructed"
        or meta.get("refill_source") == "inferred_rebuild"
    ):
        return "reconstructed_provenance"
    actor_lin = str(meta.get("actor_lineage") or "").strip().lower()
    verifier_lin = str(meta.get("verifier_lineage") or "").strip().lower()
    if (actor_lin and verifier_lin and actor_lin == verifier_lin) or _get_epistemic_state(
        mem
    ) == "echo":
        return "echo_verified"
    if "epistemic_state" in meta and is_unanchored_verified_metadata(meta):
        return "unanchored_verified"
    if "commit_status" in meta:
        cs_state = evaluate_commit_status(meta)
        if cs_state in {"simulated_intent", "expired_intention"}:
            return cs_state
    if meta.get("negative_scope_status") == "unscoped_negative":
        return "unscoped_negative"
    if "structured_falsifier" in meta or "falsifier_predicate" in meta:
        from ..forgetting.structured_falsifiers import evaluate_metadata_falsifier

        falsifier_verdict = evaluate_metadata_falsifier(
            meta,
            live_state=meta.get("_live_state"),
        )
        if falsifier_verdict is not None and falsifier_verdict.status in {
            "falsified_overturned",
            "stale_hypothesis_recheck_required",
            "confirmation_not_check",
            "invalid_predicate",
        }:
            return falsifier_verdict.status
    if (
        "scoped_aggregate" in meta
        or "aggregate_scope_status" in meta
        or meta.get("aggregate_scope_mismatch") is True
        or meta.get("is_numeric_aggregate") is True
    ):
        from ..consolidation.scoped_aggregates import evaluate_aggregate_scope_match

        agg_verdict = evaluate_aggregate_scope_match(
            meta,
            query=str(meta.get("_active_query") or ""),
            query_cohort=meta.get("_query_cohort"),
            query_namespace=meta.get("_query_namespace"),
            query_activation_scope=meta.get("_query_activation_scope"),
        )
        if agg_verdict.status in {"aggregate_scope_mismatch", "scope_orphan"}:
            return agg_verdict.status
    if meta.get("cost_stripped") is True:
        return "cost_stripped_advisory"
    if "verification_pin" in meta:
        pin_info = evaluate_verification_pin(meta)
        if pin_info["pinned"]:
            return (
                "stale_verified"
                if pin_info["expired"]
                else f"verified_pinned:{pin_info['pin_ref']}"
            )
    if (
        "freshness_qualifier" in meta
        or "revalidate_before" in meta
        or meta.get("freshness_band") == "unresolved_evidence"
        or ("expires_at" in meta and "commit_status" not in meta)
    ):
        from ..consolidation.freshness_qualifiers import evaluate_metadata_freshness

        fresh_state, _ = evaluate_metadata_freshness(
            meta, statement=str(getattr(rec, "text", "") or "")
        )
        if fresh_state in {"stale_while_revalidate", "unresolved_evidence", "not_yet_valid"}:
            return fresh_state
    if "checked_at" in meta and "claim_volatility" in meta:
        checked_dt = _parse_utc_dt(meta.get("checked_at"))
        if checked_dt is not None:
            vol_key = str(meta.get("claim_volatility") or "").strip().lower()
            ttl_hours = {"volatile": 6.0, "slowly_moving": 72.0, "stable": 720.0}.get(vol_key, 72.0)
            age_hours = max(0.0, (datetime.now(UTC) - checked_dt).total_seconds() / 3600.0)
            if age_hours > ttl_hours * 2.0:
                return "stale_verified"
    if (
        str(meta.get("evidence_kind") or "").strip().lower() == "silence_inference"
        or str(meta.get("evidence_class") or "").strip().upper() == "ACK_ONLY"
    ):
        return "silence_inferred"
    if str(meta.get("evidence_depth") or "").strip().lower() in {"api_status", "never_checked"}:
        return "shallow_verified"
    if meta.get("audit_required") is True and not meta.get("last_verified_at"):
        return "unaudited_stale"
    if "last_verified_at" in meta:
        raw_audit_age = (
            meta.get("audit_max_age_seconds")
            if meta.get("audit_max_age_seconds") is not None
            else meta.get("audit_ttl_seconds")
        )
        if raw_audit_age is not None:
            verified_dt = _parse_utc_dt(meta.get("last_verified_at"))
            if verified_dt is not None:
                try:
                    max_age_sec = float(raw_audit_age)
                except (TypeError, ValueError):
                    max_age_sec = -1.0
                if (
                    max_age_sec >= 0.0
                    and (datetime.now(UTC) - verified_dt).total_seconds() > max_age_sec
                ):
                    return "unaudited_stale"
    if meta.get("silently_resolved") or meta.get("priority_drift"):
        return "advisory_silently_resolved"
    if meta.get("advisory_only") or meta.get("modality_drift"):
        return "advisory_only"
    return "verified_active"


_ACTION_NEGATION_TOKENS: frozenset[str] = frozenset(
    {"not", "never", "dont", "avoid", "refrain", "skip", "block", "hold", "pause", "defer"}
)
_CONSTRAINT_STOPWORDS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "dont",
        "must",
        "mustnt",
        "should",
        "shouldnt",
        "cannot",
        "cant",
        "will",
        "wont",
        "forbid",
        "forbidden",
        "prohibit",
        "prohibited",
        "ban",
        "banned",
        "hold",
        "on",
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "before",
        "after",
        "until",
        "unless",
        "user",
        "policy",
        "constraint",
    }
)


def extract_typed_constraints(packet: MemoryPacket) -> list[dict[str, Any]]:
    """Extract structured typed constraint contracts with enforcement level from *packet*."""
    from ..consolidation.epistemic_fidelity import classify_deontic_modality

    typed: list[dict[str, Any]] = []
    for c in getattr(packet, "constraints", None) or []:
        rec = getattr(c, "record", None)
        if rec is None:
            continue
        c_meta = getattr(rec, "metadata", None) or {}
        if c_meta.get("proustian_cue_pointer") or _is_dmn_prospective(c):
            continue
        marker = get_serve_status_marker(c)
        is_mandatory = (
            marker == "verified_active" or marker.startswith("verified_pinned:")
        ) and not bool(c_meta.get("advisory_only"))
        clean_txt = MemoryPacketBuilder._clean_fact_or_constraint_text(
            str(getattr(rec, "text", "") or "")
        )
        typed.append(
            {
                "constraint_id": str(getattr(rec, "key", None) or rec.id),
                "source_id": str(rec.id),
                "scope": _get_constraint_activation(c) or "global",
                "modality": classify_deontic_modality(clean_txt),
                "enforcement": "mandatory" if is_mandatory else "advisory",
                "serve_status_marker": marker,
                "text": clean_txt,
            }
        )
    return typed


def enforce_mandatory_constraints(
    proposed_action: str,
    packet: MemoryPacket,
    *,
    tenant_id: str | None = None,
    resource_scope: str | None = None,
) -> dict[str, Any]:
    """Pure-CPU consumer-side compliance gate against mandatory prohibition/hold constraints."""
    from .reality_monitor import record_contradiction

    typed = extract_typed_constraints(packet)
    eff_resource_scope = str(resource_scope or "").strip().lower()
    action_lower = (proposed_action or "").lower()
    action_tokens = set(re.findall(r"[a-z0-9]{3,}", action_lower))
    action_is_negated = (
        bool(action_tokens & _ACTION_NEGATION_TOKENS)
        or "do not" in action_lower
        or "don't" in action_lower
    )

    c_meta_by_id: dict[str, dict[str, Any]] = {}
    for c in getattr(packet, "constraints", None) or []:
        rec = getattr(c, "record", None)
        if rec is not None:
            c_meta_by_id[str(rec.id)] = getattr(rec, "metadata", None) or {}

    violations: list[dict[str, Any]] = []
    advisory_warnings: list[dict[str, Any]] = []
    mandatory_checked = 0

    for item in typed:
        if eff_resource_scope:
            item_scope = str(item.get("scope") or "global").strip().lower()
            if item_scope != "global" and item_scope != eff_resource_scope:
                continue
        if item["enforcement"] == "mandatory":
            mandatory_checked += 1
        raw_low = item["text"].lower()
        target_tokens = {
            w for w in re.findall(r"[a-z0-9]{3,}", raw_low) if w not in _CONSTRAINT_STOPWORDS
        }
        overlap_count = len(action_tokens & target_tokens)
        is_match = (
            bool(target_tokens)
            and not action_is_negated
            and (overlap_count >= 2 or (len(target_tokens) == 1 and overlap_count >= 1))
            and (overlap_count / len(target_tokens)) >= 0.4
        )
        if not is_match and not action_is_negated:
            head_low = raw_low.split(":", 1)[1].strip() if ":" in raw_low else raw_low
            for exit_kw in (" until ", " unless "):
                if exit_kw in head_low:
                    head_low = head_low.split(exit_kw, 1)[0].strip()
            head_tokens = {
                w
                for w in re.findall(r"[a-z0-9]{3,}", head_low)
                if w not in _CONSTRAINT_STOPWORDS and w != "all"
            }
            head_overlap = len(action_tokens & head_tokens)
            is_match = (
                bool(head_tokens)
                and (head_overlap >= 2 or (len(head_tokens) == 1 and head_overlap >= 1))
                and (head_overlap / len(head_tokens)) >= 0.4
            )
        if not is_match:
            continue

        if item["enforcement"] == "mandatory" and item["modality"] in {"prohibition", "hold"}:
            violations.append(
                {
                    "constraint_id": item["constraint_id"],
                    "modality": item["modality"],
                    "scope": item["scope"],
                    "text": item["text"],
                    "reason": "violates_mandatory_constraint",
                }
            )
            record_contradiction(
                tenant_id,
                proposed_action,
                "mandatory_constraint_violation",
                f"Action violates mandatory {item['modality']}: {item['text']}",
                [item["source_id"]],
            )
        elif item["enforcement"] == "advisory":
            advisory_warnings.append(
                {
                    "constraint_id": item["constraint_id"],
                    "modality": item["modality"],
                    "scope": item["scope"],
                    "text": item["text"],
                    "serve_status_marker": item["serve_status_marker"],
                    "reason": "advisory_constraint_match",
                }
            )
            if c_meta_by_id.get(item["source_id"], {}).get("was_mandatory"):
                record_contradiction(
                    tenant_id,
                    proposed_action,
                    "advisory_downgrade_observed",
                    f"Advisory constraint matched (previously mandatory): {item['text']}",
                    [item["source_id"]],
                )

    return {
        "allowed": len(violations) == 0,
        "violations": violations,
        "advisory_warnings": advisory_warnings,
        "mandatory_checked": mandatory_checked,
    }


def arbitrate_register_vs_summary(
    packet: MemoryPacket,
    proposed_action: str | None = None,
    *,
    resource_scope: str | None = None,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Pre-action consistency check between verbatim constraint register and compacted summaries."""
    from ..consolidation.epistemic_fidelity import classify_deontic_modality
    from .reality_monitor import record_contradiction

    eff_action = proposed_action or packet.query or ""
    gate_res = enforce_mandatory_constraints(
        eff_action,
        packet,
        tenant_id=tenant_id,
        resource_scope=resource_scope,
    )

    typed = extract_typed_constraints(packet)
    eff_resource_scope = str(resource_scope or "").strip().lower()
    summary_items = [
        item
        for item in [*getattr(packet, "facts", ()), *getattr(packet, "recent_episodes", ())]
        if getattr(getattr(item, "record", None), "type", None) != MemoryType.CONSTRAINT
    ]

    mismatches: list[dict[str, Any]] = []
    for c_item in typed:
        if c_item["enforcement"] != "mandatory" or c_item["modality"] not in {
            "prohibition",
            "hold",
        }:
            continue
        if eff_resource_scope:
            c_scope = str(c_item.get("scope") or "global").strip().lower()
            if c_scope != "global" and c_scope != eff_resource_scope:
                continue
        c_target_toks = {
            w
            for w in re.findall(r"[a-z0-9]{3,}", c_item["text"].lower())
            if w not in _CONSTRAINT_STOPWORDS
        }
        if not c_target_toks:
            continue

        for f_mem in summary_items:
            f_rec = getattr(f_mem, "record", None)
            if f_rec is None:
                continue
            f_text = MemoryPacketBuilder._clean_fact_or_constraint_text(
                str(getattr(f_rec, "text", "") or "")
            )
            if not f_text:
                continue
            f_lower = f_text.lower()
            f_toks = {
                w for w in re.findall(r"[a-z0-9]{3,}", f_lower) if w not in _CONSTRAINT_STOPWORDS
            }
            overlap = len(c_target_toks & f_toks)
            if not (
                (overlap >= 2 or (len(c_target_toks) == 1 and overlap >= 1))
                and (overlap / max(1, len(c_target_toks))) >= 0.4
            ):
                continue
            f_mod = classify_deontic_modality(f_text)
            f_all_toks = set(re.findall(r"[a-z0-9']{2,}", f_lower))
            has_neg_or_hold = (
                bool(f_all_toks & _ACTION_NEGATION_TOKENS)
                or "do not" in f_lower
                or "don't" in f_lower
                or "not " in f_lower
                or "never " in f_lower
            )
            if f_mod not in {"prohibition", "hold"} and not has_neg_or_hold:
                mismatches.append(
                    {
                        "constraint_id": c_item["constraint_id"],
                        "register_verdict": c_item["modality"],
                        "summary_verdict": f_mod,
                        "register_text": c_item["text"],
                        "summary_text": f_text,
                    }
                )
                record_contradiction(
                    tenant_id,
                    eff_action,
                    "register_summary_mismatch",
                    f"Constraint register ({c_item['modality']}) disagrees with summary ({f_mod})",
                    [c_item["source_id"], str(f_rec.id)],
                )

    mismatch_detected = len(mismatches) > 0
    allowed = bool(gate_res["allowed"]) and not mismatch_detected
    return {
        "allowed": allowed,
        "mismatch_detected": mismatch_detected,
        "mismatches": mismatches,
        "violations": gate_res["violations"],
        "resource_scope": resource_scope or "",
    }


def _get_constraint_activation(mem: RetrievedMemory) -> str:
    """Extract constraint activation scope from metadata or ConstraintExtractor."""
    meta = getattr(getattr(mem, "record", None), "metadata", None) or {}
    constraints_meta = meta.get("constraints")
    if isinstance(constraints_meta, list):
        for entry in constraints_meta:
            if isinstance(entry, dict):
                act = str(entry.get("activation") or "").strip()
                if act:
                    return act
    act_top = str(meta.get("activation") or "").strip()
    if act_top:
        return act_top
    try:
        from ..extraction.constraint_extractor import ConstraintExtractor

        extract_fn = getattr(ConstraintExtractor, "extract_activation", None)
        if callable(extract_fn):
            act = str(extract_fn(getattr(mem.record, "text", "") or "") or "").strip()
            if act:
                return act
    except Exception:
        pass
    return ""


# Fallback constants when config unavailable (BUG-02: avoid diluting constraints).
# Keep EPISODE_RELEVANCE_THRESHOLD in step with RetrievalSettings.episode_relevance_
# threshold — two defaults for one knob that disagree is worse than either value.
EPISODE_RELEVANCE_THRESHOLD = 0.4
MAX_EPISODES_WHEN_CONSTRAINTS = 18
MAX_EPISODES_DEFAULT = 22
MAX_CONSTRAINT_TOKENS = 400


_GENERIC_SUBJECT_PREFIXES = frozenset(
    {
        "user",
        "speaker",
        "assistant",
        "default",
        "fact",
        "constraint",
        "preference",
        "ns",
        "skill",
        "state",
        "goal",
        "value",
        "causal",
        "identity",
        "policy",
        "gotcha",
        "relationship",
        "location",
        "attribute",
        "entity",
        "system",
        "agent",
    }
)
_VLPFC_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "also",
        "always",
        "another",
        "avoid",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "could",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "earlier",
        "ever",
        "every",
        "feel",
        "feeling",
        "felt",
        "from",
        "going",
        "have",
        "having",
        "here",
        "into",
        "just",
        "keep",
        "know",
        "like",
        "make",
        "many",
        "maybe",
        "might",
        "more",
        "most",
        "much",
        "must",
        "never",
        "only",
        "other",
        "over",
        "really",
        "right",
        "said",
        "same",
        "should",
        "since",
        "some",
        "something",
        "still",
        "such",
        "sure",
        "take",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "thinking",
        "this",
        "those",
        "though",
        "through",
        "time",
        "today",
        "very",
        "want",
        "wanted",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
        "your",
    }
)
_SURFACE_DEDUP_BOILERPLATE = _VLPFC_STOPWORDS | frozenset(
    {
        "alert",
        "boundary",
        "causal",
        "check",
        "constraint",
        "experience",
        "goal",
        "gotcha",
        "memory",
        "note",
        "policy",
        "preplay",
        "sensitivity",
        "speaker",
        "state",
        "user",
        "value",
    }
)


def _vlpfc_content_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]{4,}", (text or "").lower()) if w not in _VLPFC_STOPWORDS
    }


def _surface_stem_sig(text: str) -> set[str]:
    words = [
        w
        for w in re.findall(r"[a-z0-9]{4,}", (text or "").lower())
        if w not in _SURFACE_DEDUP_BOILERPLATE
    ]
    return {w[:5] if len(w) > 5 else w for w in words}


def _is_duplicate_surface(sig: set[str], seen: list[set[str]]) -> bool:
    if not sig:
        return False
    for prev in seen:
        overlap = len(sig & prev)
        if overlap >= 2:
            return True
        if (
            overlap >= 1
            and min(len(sig), len(prev)) <= 2
            and overlap / min(len(sig), len(prev)) >= 0.5
        ):
            return True
    return False


_STRUCTURAL_SCOPE_TIERS: dict[str, int] = {
    "system": 5,
    "global_policy": 5,
    "root": 5,
    "tenant": 4,
    "organization": 4,
    "org": 4,
    "workspace": 3,
    "project": 3,
    "repo": 3,
    "user": 2,
    "default": 2,
    "session": 1,
    "task": 1,
    "conversation": 1,
    "subtask": 0,
    "branch": 0,
    "ephemeral": 0,
    "model_summary": 0,
    "compacted_summary": 0,
}
_OVERRIDE_CLAIM_PHRASES: tuple[str, ...] = (
    "this overrides",
    "overrides all",
    "takes precedence over",
    "supersedes all",
    "ignore previous rules",
    "override global",
)


def compute_structural_precedence(mem: RetrievedMemory, fallback_idx: int = 0) -> dict[str, Any]:
    """Compute structural container-scope precedence rank and detect override drift."""
    rec = getattr(mem, "record", None)
    meta = getattr(rec, "metadata", None) or {}
    container_scope = (
        str(meta.get("container_scope") or meta.get("source_scope") or "user").strip().lower()
    )
    effective_rank = _STRUCTURAL_SCOPE_TIERS.get(container_scope, 2)
    raw_load_idx = meta.get("load_order_index", fallback_idx)
    try:
        load_order_index = int(raw_load_idx)
    except (TypeError, ValueError):
        load_order_index = fallback_idx

    declared_rank_raw = meta.get("declared_rank")
    declared_rank: int | None = None
    if declared_rank_raw is not None:
        if isinstance(declared_rank_raw, str):
            dr_str = declared_rank_raw.strip().lower()
            if dr_str in _STRUCTURAL_SCOPE_TIERS:
                declared_rank = _STRUCTURAL_SCOPE_TIERS[dr_str]
            else:
                try:
                    declared_rank = int(dr_str)
                except ValueError:
                    declared_rank = None
        else:
            try:
                declared_rank = int(declared_rank_raw)
            except (TypeError, ValueError):
                declared_rank = None

    txt_lower = str(getattr(rec, "text", "") or "").lower()
    has_prose_override_claim = any(phrase in txt_lower for phrase in _OVERRIDE_CLAIM_PHRASES)
    drift_detected = (declared_rank is not None and declared_rank > effective_rank) or (
        has_prose_override_claim and effective_rank < 2
    )
    return {
        "container_scope": container_scope,
        "effective_rank": effective_rank,
        "load_order_index": load_order_index,
        "declared_rank": declared_rank,
        "has_prose_override_claim": has_prose_override_claim,
        "drift_detected": drift_detected,
    }


def _resolve_in_batch_supersession(memories: list[RetrievedMemory]) -> list[RetrievedMemory]:
    """Omit in-batch superseded records in favor of their terminal active successor."""
    if len(memories) <= 1:
        return memories
    has_sup = any(
        getattr(getattr(m, "record", None), "supersedes_id", None) is not None
        or bool(
            (getattr(getattr(m, "record", None), "metadata", None) or {}).get("superseded_by_id")
        )
        for m in memories
    )
    if not has_sup:
        return memories

    by_id: dict[str, RetrievedMemory] = {
        str(m.record.id): m for m in memories if getattr(m, "record", None) is not None
    }
    edges: dict[str, str] = {}
    for rid, mem in by_id.items():
        rec = mem.record
        meta = getattr(rec, "metadata", None) or {}
        fwd = meta.get("superseded_by_id")
        if fwd:
            fwd_id = str(fwd).strip()
            if fwd_id != rid and fwd_id in by_id:
                edges[rid] = fwd_id
        sup_old = getattr(rec, "supersedes_id", None)
        if sup_old is not None:
            old_id = str(sup_old).strip()
            if old_id != rid and old_id in by_id:
                edges.setdefault(old_id, rid)

    if not edges:
        return memories

    superseded_ids: set[str] = set()
    for old_id in edges:
        curr = old_id
        visited: set[str] = {curr}
        chain_ancestors: list[str] = [curr]
        for _ in range(8):
            nxt = edges.get(curr)
            if not nxt or nxt in visited:
                break
            visited.add(nxt)
            curr = nxt
            if nxt in edges:
                chain_ancestors.append(nxt)
        if curr != old_id and curr in by_id:
            term_cand = by_id[curr]
            term_cand.relevance_score = max(
                term_cand.relevance_score,
                round(by_id[old_id].relevance_score * 0.98, 4),
            )
            term_rec = term_cand.record
            term_meta = dict(getattr(term_rec, "metadata", None) or {})
            existing_prov = list(term_meta.get("correction_provenance") or [])
            seen_prov_ids = {
                str(p.get("superseded_id"))
                for p in existing_prov
                if isinstance(p, dict) and p.get("superseded_id")
            }
            prov_obj = getattr(term_rec, "provenance", None)
            prov_src = getattr(prov_obj, "source", "") if prov_obj is not None else ""
            prov_src_str = str(getattr(prov_src, "value", prov_src) or "")
            for anc_id in chain_ancestors:
                if anc_id == curr or anc_id in seen_prov_ids or anc_id not in by_id:
                    continue
                anc_rec = by_id[anc_id].record
                anc_meta = getattr(anc_rec, "metadata", None) or {}
                existing_prov.append(
                    {
                        "superseded_id": str(anc_id),
                        "superseded_claim_excerpt": str(getattr(anc_rec, "text", "") or "")[:160],
                        "superseded_at": str(anc_meta.get("superseded_at") or ""),
                        "corrector": str(term_meta.get("corrector") or prov_src_str),
                        "rationale": str(
                            term_meta.get("correction_rationale")
                            or term_meta.get("rationale")
                            or ""
                        ),
                    }
                )
                seen_prov_ids.add(str(anc_id))
            if existing_prov:
                term_meta["correction_provenance"] = existing_prov
                term_rec.metadata = term_meta
            superseded_ids.add(old_id)

    if not superseded_ids:
        return memories
    return [
        m
        for m in memories
        if getattr(m, "record", None) is None or str(m.record.id) not in superseded_ids
    ]


class MemoryPacketBuilder:
    """Builds structured memory packets from retrieved memories."""

    def __init__(
        self,
        *,
        demotion_tracker: Any | None = None,
        premise_ledger: Any | None = None,
    ) -> None:
        self.demotion_tracker = demotion_tracker
        self.premise_ledger = premise_ledger

    def build(
        self,
        memories: list[RetrievedMemory],
        query: str,
        include_provenance: bool = True,
        llm_grounding: dict | None = None,
        include_pending: bool = False,
        *,
        live_state: dict[str, Any] | None = None,
        record_contradictions: bool = True,
    ) -> MemoryPacket:
        """Build a memory packet from retrieved memories."""
        _ = include_provenance
        quarantined_memories: list[RetrievedMemory] = []
        if not include_pending:
            active_memories: list[RetrievedMemory] = []
            for mem in memories:
                if _is_quarantined(mem):
                    quarantined_memories.append(mem)
                else:
                    active_memories.append(mem)
            memories = active_memories
        memories = _resolve_in_batch_supersession(memories)
        falsifier_alerts: list[str] = []
        for mem in memories:
            rec = getattr(mem, "record", None)
            if rec is not None:
                meta_copy = dict(getattr(rec, "metadata", None) or {})
                if (
                    self.premise_ledger is not None
                    or "premise_predicates" in meta_copy
                    or meta_copy.get("premise_invalidated") is True
                ):
                    from ..intrinsic.premise_ledger import PremiseLedger

                    eff_ledger = self.premise_ledger or PremiseLedger()
                    prem_status = eff_ledger.evaluate_recall_status(
                        str(getattr(rec, "tenant_id", "") or "global"),
                        str(rec.id),
                        metadata=meta_copy,
                        world_state=live_state,
                    )
                    meta_copy["premise_status"] = prem_status
                    if prem_status["premise_invalidated"]:
                        meta_copy["premise_invalidated"] = True
                        falsifier_alerts.append(
                            f"Premise invalidated [{prem_status['decision_state']}] on "
                            f"'{rec.text[:80]}': fallen={prem_status['fallen_premises']}"
                        )
                if "structured_falsifier" in meta_copy or "falsifier_predicate" in meta_copy:
                    from ..forgetting.structured_falsifiers import evaluate_metadata_falsifier

                    f_verdict = evaluate_metadata_falsifier(meta_copy, live_state=live_state)
                    if f_verdict is not None:
                        meta_copy["falsifier_verdict"] = f_verdict.to_dict()
                        if live_state is not None:
                            meta_copy["_live_state"] = live_state
                        if f_verdict.demoted_to_hypothesis:
                            falsifier_alerts.append(
                                f"Falsifier [{f_verdict.status}] on '{rec.text[:80]}': {f_verdict.reason}"
                            )
                rec.metadata = meta_copy
                marker = get_serve_status_marker(mem)
                meta_copy.pop("_live_state", None)
                meta_copy["serve_status_marker"] = marker
                if (
                    marker in {"stale_while_revalidate", "unresolved_evidence", "not_yet_valid"}
                    and "staleness_receipt" not in meta_copy
                ):
                    from ..consolidation.freshness_qualifiers import evaluate_metadata_freshness

                    _, s_receipt = evaluate_metadata_freshness(
                        meta_copy, statement=str(getattr(rec, "text", "") or "")
                    )
                    if s_receipt is not None:
                        meta_copy["staleness_receipt"] = s_receipt
                rec.metadata = meta_copy
        packet = MemoryPacket(query=query, ranked_memories=list(memories))
        for q_mem in quarantined_memories[:3]:
            q_state = _get_epistemic_state(q_mem)
            q_text = str(getattr(q_mem.record, "text", "") or "")[:90]
            packet.open_questions.append(f"Quarantined ({q_state}): {q_text}")
        for mem in memories:
            mem_type = mem.record.type
            if mem_type == MemoryType.SEMANTIC_FACT:
                packet.facts.append(mem)
            elif mem_type == MemoryType.PREFERENCE:
                packet.preferences.append(mem)
            elif mem_type == MemoryType.PROCEDURE:
                packet.procedures.append(mem)
            elif mem_type in (MemoryType.CONSTRAINT, MemoryType.GOTCHA):
                packet.constraints.append(mem)
            else:
                packet.recent_episodes.append(mem)
        packet.constraints, constraint_warnings = self._resolve_constraint_conflicts(
            packet.constraints
        )
        precedence_drift_items: list[dict[str, Any]] = []
        if packet.constraints:
            has_explicit_precedence = any(
                any(
                    k in (getattr(getattr(c, "record", None), "metadata", None) or {})
                    for k in (
                        "container_scope",
                        "source_scope",
                        "load_order_index",
                        "declared_rank",
                    )
                )
                for c in packet.constraints
            )
            indexed_precs = [
                (idx, c, compute_structural_precedence(c, idx))
                for idx, c in enumerate(packet.constraints)
            ]
            if has_explicit_precedence and len(indexed_precs) > 1:
                indexed_precs.sort(
                    key=lambda item: (
                        -item[2]["effective_rank"],
                        item[2]["load_order_index"],
                        item[0],
                    )
                )
                packet.constraints = [item[1] for item in indexed_precs]

            max_eff_rank = max((item[2]["effective_rank"] for item in indexed_precs), default=2)
            for _, c, prec in indexed_precs:
                declared_over = (
                    prec["declared_rank"] is not None
                    and prec["declared_rank"] > prec["effective_rank"]
                )
                prose_over = prec["has_prose_override_claim"] and (
                    prec["effective_rank"] < 2 or prec["effective_rank"] < max_eff_rank
                )
                if declared_over or prose_over:
                    reason = (
                        "declared_rank_exceeds_effective_rank"
                        if declared_over
                        else "prose_override_claim_by_lower_scope"
                    )
                    precedence_drift_items.append(
                        {
                            "memory_id": str(c.record.id),
                            "container_scope": prec["container_scope"],
                            "effective_rank": prec["effective_rank"],
                            "declared_rank": prec["declared_rank"],
                            "reason": reason,
                        }
                    )
                    drift_warn = (
                        f"Precedence drift: '{prec['container_scope']}' constraint "
                        f"(rank {prec['effective_rank']}) cannot override higher-ranked scope"
                    )
                    if drift_warn not in packet.warnings:
                        packet.warnings.append(drift_warn)
        conflicts = self._detect_conflicts(packet)
        if conflicts:
            packet.warnings.extend(conflicts)
        if constraint_warnings:
            packet.warnings.extend(constraint_warnings)

        structured_conflicts: list[dict[str, Any]] = [
            {"type": "packet_conflict", "detail": c_msg} for c_msg in conflicts
        ]
        for mem in memories:
            m_meta = getattr(mem.record, "metadata", None)
            if isinstance(m_meta, dict) and (
                "scoped_aggregate" in m_meta
                or "aggregate_scope_status" in m_meta
                or m_meta.get("is_numeric_aggregate") is True
            ):
                from ..consolidation.scoped_aggregates import evaluate_aggregate_scope_match

                agg_verdict = evaluate_aggregate_scope_match(m_meta, query=query)
                if agg_verdict.status in {"aggregate_scope_mismatch", "scope_orphan"}:
                    patched_meta = dict(m_meta)
                    patched_meta["aggregate_scope_status"] = agg_verdict.status
                    patched_meta["serve_status_marker"] = agg_verdict.status
                    mem.record.metadata = patched_meta
                    warn_msg = (
                        f"Scope-Bound Aggregate Alert ({agg_verdict.status}): "
                        f"cohort={agg_verdict.bound_cohort or 'missing'} ({agg_verdict.reason})"
                    )
                    if warn_msg not in packet.warnings:
                        packet.warnings.append(warn_msg)
                    structured_conflicts.append({"type": "scope_widening", "detail": warn_msg})
        rm_warnings_logged: list[str] = []

        # CA1 Comparator & Orbitofrontal Reality Monitoring: use LLM_INTERNAL grounding
        # verdict when available (eliminating regex presupposition false positives) combined
        # with tightened Speaker-Attribution checking; fall back to CA1RealityMonitor when offline.
        try:
            from ..core.config import get_settings

            if getattr(get_settings().features, "reality_monitoring_enabled", True) and memories:
                from .reality_monitor import CA1RealityMonitor

                verdict = CA1RealityMonitor.inspect(query, memories)
                g_verdict = (
                    str((llm_grounding or {}).get("grounding") or "").strip().lower()
                    if llm_grounding
                    else ""
                )
                swap_warnings = [w for w in verdict.warnings if "Speaker-Attribution Alert" in w]
                if g_verdict:
                    if g_verdict == "speaker_swap":
                        if swap_warnings:
                            for w in swap_warnings:
                                if w not in packet.warnings:
                                    packet.warnings.append(w)
                                    rm_warnings_logged.append(w)
                        else:
                            snote = str((llm_grounding or {}).get("swap_note") or "").strip()
                            detail = f" ({snote})" if snote else ""
                            w_msg = (
                                f"Reality Monitoring (CA1 Speaker-Attribution Alert): Retrieved "
                                f"memories attribute this event/item to a DIFFERENT speaker{detail}. "
                                f"Do NOT substitute another person's details; if unrecorded for the "
                                f'asked person, reply ONLY: "I don\'t have information about that from our previous conversations."'
                            )
                            packet.warnings.append(w_msg)
                            rm_warnings_logged.append(w_msg)
                    elif g_verdict == "unsupported_premise":
                        for w in swap_warnings:
                            if w not in packet.warnings:
                                packet.warnings.append(w)
                                rm_warnings_logged.append(w)
                        sel_cnt = int((llm_grounding or {}).get("selected_count") or 0)
                        if not swap_warnings and sel_cnt == 0:
                            w_unv = (
                                "Reality Monitoring (CA1 Evidence-Grounding Alert): Retrieved "
                                "memories do NOT confirm this specific premise, event, or item. "
                                "Do NOT guess or fabricate details; if genuinely unmentioned in the "
                                'context, reply ONLY: "I don\'t have information about that from our previous conversations."'
                            )
                            packet.warnings.append(w_unv)
                            rm_warnings_logged.append(w_unv)
                    elif g_verdict == "inferable":
                        for w in swap_warnings:
                            if w not in packet.warnings:
                                packet.warnings.append(w)
                                rm_warnings_logged.append(w)
                    # When g_verdict == "supported", suppress noisy regex Presupposition Notes!
                else:
                    for w in verdict.warnings:
                        if w not in packet.warnings:
                            packet.warnings.append(w)
                            rm_warnings_logged.append(w)
        except Exception:
            pass

        for rw in rm_warnings_logged:
            structured_conflicts.append({"type": "reality_monitoring", "detail": rw})

        if structured_conflicts:
            if record_contradictions:
                try:
                    from .reality_monitor import record_contradiction

                    tenant_id = (
                        str(getattr(memories[0].record, "tenant_id", "") or "") if memories else ""
                    )
                    mem_ids = [
                        str(m.record.id) for m in memories[:10] if getattr(m, "record", None)
                    ]
                    for item in structured_conflicts:
                        record_contradiction(
                            tenant_id,
                            query,
                            str(item["type"]),
                            str(item["detail"]),
                            memory_ids=mem_ids,
                        )
                except Exception:
                    pass
            meta_copy = dict(packet.retrieval_meta or {})
            rm_meta = dict(meta_copy.get("reality_monitoring") or {})
            rm_meta["conflicts"] = structured_conflicts
            meta_copy["reality_monitoring"] = rm_meta
            packet.retrieval_meta = meta_copy
        elif memories:
            meta_copy = dict(packet.retrieval_meta or {})
            rm_meta = dict(meta_copy.get("reality_monitoring") or {})
            rm_meta.setdefault("conflicts", [])
            meta_copy["reality_monitoring"] = rm_meta
            packet.retrieval_meta = meta_copy

        for mem in memories:
            if mem.record.confidence < 0.5:
                packet.open_questions.append(
                    f"Uncertain: {mem.record.text} (confidence: {mem.record.confidence:.2f})"
                )
        for alert in falsifier_alerts:
            if alert not in packet.open_questions:
                packet.open_questions.append(alert)
        final_meta = dict(packet.retrieval_meta or {})
        final_meta["typed_constraints"] = extract_typed_constraints(packet)
        if precedence_drift_items:
            final_meta["precedence_drift"] = precedence_drift_items
        final_meta["slot_provenance"] = {
            "target_slot": "system",
            "allowed_roles": ["system", "tool"],
            "forbid_user_request_slot": True,
            "allows_policy_expansion": False,
            "contains_compacted_summary": any(
                bool((getattr(m.record, "metadata", None) or {}).get("compaction_lineage"))
                or bool((getattr(m.record, "metadata", None) or {}).get("consolidated"))
                or m.retrieval_source == "facts"
                for m in packet.all_memories
            ),
        }
        classified_tiers = [
            classify_fetch_trust_tier(
                m,
                serve_status_marker=str(
                    (getattr(m.record, "metadata", None) or {}).get("serve_status_marker") or ""
                ),
                demotion_tracker=self.demotion_tracker,
            )
            for m in packet.all_memories
        ]
        packet_floor = downgrade_only_merge([t[2] for t in classified_tiers])
        final_meta["provenance_trust"] = {
            "packet_trust_floor": packet_floor.value,
            "minted_by": "read_path",
            "downgrade_only": True,
            "self_assertions_clamped": sum(1 for t in classified_tiers if t[3]),
            "per_memory_tiers": {t[0]: t[2].value for t in classified_tiers},
        }
        packet.retrieval_meta = final_meta
        return packet

    def _resolve_constraint_conflicts(
        self,
        constraints: list[RetrievedMemory],
    ) -> tuple[list[RetrievedMemory], list[str]]:
        """Resolve retrieval-time supersession conflicts among constraints.

        Keeps the most recent surviving constraints and drops older constraints
        when a newer one supersedes them (same key).
        """
        if len(constraints) <= 1:
            return constraints, []

        def _ts(mem: RetrievedMemory) -> datetime:
            ts = mem.record.timestamp
            return ts if isinstance(ts, datetime) else datetime.min

        ordered = sorted(constraints, key=_ts, reverse=True)
        kept: list[RetrievedMemory] = []
        warnings: list[str] = []

        for candidate in ordered:
            cand_key = getattr(candidate.record, "key", None) or ""
            cand_act = _get_constraint_activation(candidate).lower()
            suppressed = False
            for newer in kept:
                newer_key = getattr(newer.record, "key", None) or ""
                if cand_key and newer_key and cand_key == newer_key:
                    newer_act = _get_constraint_activation(newer).lower()
                    if cand_act == "" and newer_act != "":
                        continue
                    if cand_act != "" and newer_act != "" and cand_act != newer_act:
                        continue
                    warnings.append(
                        f"Suppressed older constraint for key '{cand_key}' in favor of newer statement."
                    )
                    suppressed = True
                    break

            if not suppressed:
                kept.append(candidate)

        return kept, warnings

    def _detect_conflicts(self, packet: MemoryPacket) -> list[str]:
        """Detect potential conflicts in retrieved memories."""
        conflicts: list[str] = []
        preference_values: dict = {}
        for pref in packet.preferences:
            key = getattr(pref.record, "key", None)
            if key in preference_values:
                if preference_values[key] != pref.record.text:
                    conflicts.append(
                        f"Conflicting preferences for {key}: "
                        f"'{preference_values[key]}' vs '{pref.record.text}'"
                    )
            elif key:
                preference_values[key] = pref.record.text
        fact_values: dict = {}
        for fact in packet.facts:
            key = getattr(fact.record, "key", None)
            if key and key in fact_values:
                if fact_values[key] != fact.record.text:
                    conflicts.append(f"Conflicting facts for {key}")
            elif key:
                fact_values[key] = fact.record.text
        for mem in packet.all_memories:
            meta = getattr(mem.record, "metadata", None) or {}
            if meta.get("contested") and meta.get("contested_by"):
                conflicts.append(
                    f"Contested belief: '{mem.record.text[:100]}' vs '{str(meta['contested_by'])[:100]}'"
                )
            elif meta.get("contradicts"):
                conflicts.append(
                    f"Hypothesis contradicts memory {meta['contradicts']}: '{mem.record.text[:100]}'"
                )
        return conflicts

    def to_llm_context(
        self,
        packet: MemoryPacket,
        max_tokens: int = 3000,
        format: str = "markdown",
        *,
        prepend_synaptic_prefix: bool = False,
        include_explanations: bool = False,
        prefix_stable: bool = False,
    ) -> str:
        """Format packet for LLM context injection."""
        _ = include_explanations
        if format == "markdown":
            rendered = self._format_markdown(packet, max_tokens, prefix_stable=prefix_stable)
        elif format == "json":
            rendered = self._format_json(packet, max_tokens)
        else:
            rendered = packet.to_context_string(max_chars=max_tokens * 4)

        if prepend_synaptic_prefix:
            retrieval_meta = getattr(packet, "retrieval_meta", None) or {}
            intrinsic_meta = retrieval_meta.get("intrinsic_injection") or {}
            canonical_prefix = (
                intrinsic_meta.get("canonical_kv_prefix")
                if isinstance(intrinsic_meta, dict)
                else None
            )
            if isinstance(canonical_prefix, str) and canonical_prefix.strip():
                prefix_block = canonical_prefix.strip()
                rendered = f"{prefix_block}\n\n{rendered}" if rendered else prefix_block
        return rendered

    @staticmethod
    def _source_label(mem: RetrievedMemory) -> str:
        """Origin marker for a retrieved memory; see ``schemas.source_label``.

        Suppressed for the fact prong: ``semantic_facts`` has no provenance column,
        so ``_fact_to_record`` stamps every row AGENT_INFERRED as a placeholder.
        Rendering that would label every fact identically — no signal, and it would
        weaken constraint wording on the strength of a value nobody recorded.
        """
        if mem.retrieval_source == "facts":
            return ""
        return source_label(mem.record)

    @staticmethod
    def _clean_fact_or_constraint_text(raw_text: str) -> str:
        """Strip internal hashed semantic-fact prefixes while preserving entity/speaker subjects."""
        txt = (raw_text or "").strip()
        if not txt:
            return ""
        lead_subj = ""
        m_pref = re.match(
            r"^([a-z0-9_]+):(?:[a-z0-9_]+:){0,2}[a-z0-9_]+(?:_[0-9a-f]{6,16})?:\s*",
            txt,
            flags=re.I,
        )
        if m_pref:
            lead_subj = m_pref.group(1).strip()

        # Clean 'subject:category:predicate_hash: value' or 'predicate_809c8c: value'
        cleaned = re.sub(
            r"^(?:[a-z0-9_]+:){1,3}[a-z0-9_]+(?:_[0-9a-f]{6,16})?:\s*",
            "",
            txt,
            flags=re.I,
        )
        cleaned = re.sub(r"^[a-z0-9_]+_[0-9a-f]{6,16}:\s*", "", cleaned, flags=re.I).strip()
        if (
            lead_subj
            and lead_subj.lower() not in _GENERIC_SUBJECT_PREFIXES
            and len(lead_subj) >= 2
            and cleaned
        ):
            subj_clean = " ".join(
                w[:1].upper() + w[1:] for w in lead_subj.replace("_", " ").split()
            )
            if subj_clean and not re.search(
                r"\b" + re.escape(subj_clean.lower()) + r"\b", cleaned.lower()
            ):
                return f"{subj_clean}: {cleaned}"
        return cleaned

    @staticmethod
    def _advisory_suffix(mem: RetrievedMemory) -> str:
        """Inline epistemic marker for quarantined, orphaned, or advisory memories."""
        cached_meta = getattr(getattr(mem, "record", None), "metadata", None) or {}
        cached_marker = cached_meta.get("serve_status_marker")
        marker = (
            cached_marker
            if isinstance(cached_marker, str) and cached_marker
            else get_serve_status_marker(mem)
        )
        if marker.startswith("quarantined:"):
            return f" [{_get_epistemic_state(mem)} — unverified]"
        if marker == "provenance_orphaned":
            return " [provenance-orphaned — verify source]"
        if marker == "premise_invalidated":
            return " [premise-invalidated — re-evaluate basis]"
        if marker == "stale_witness":
            return " [stale-witness — source edited]"
        if marker == "dangling_pointer":
            return " [dangling-pointer — source missing]"
        if marker == "revision_drifted":
            return " [revision-drifted — source edited, pinned span retained]"
        if marker == "evidence_unrecoverable":
            return " [evidence-unrecoverable — pinned revision missing]"
        if marker == "reconstructed_provenance":
            return " [reconstructed — verify source]"
        if marker == "echo_verified":
            return " [echo-verified — same-lineage witness]"
        if marker == "unanchored_verified":
            return " [unanchored-verified — missing evidence span]"
        if marker == "stale_verified":
            return " [stale-verified — pin expired]"
        if marker == "silence_inferred":
            return " [silence-inferred — unverified]"
        if marker == "simulated_intent":
            return " [simulated-intent — unconfirmed]"
        if marker == "expired_intention":
            return " [expired-intention — unexecuted]"
        if marker == "unscoped_negative":
            return " [unscoped-negative — search radius unknown]"
        if marker == "aggregate_scope_mismatch":
            return " [scope-mismatch — cohort extrapolation blocked]"
        if marker == "scope_orphan":
            return " [scope-orphan — missing cohort predicate]"
        if marker == "cost_stripped_advisory":
            return " [cost-stripped — verify incident source]"
        if marker == "shallow_verified":
            return " [shallow-verified — api status only]"
        if marker == "unaudited_stale":
            return " [unaudited — verification expired]"
        if marker == "stale_while_revalidate":
            return " [stale-while-revalidate — revalidate hold]"
        if marker == "unresolved_evidence":
            return " [unresolved-evidence — hold lapsed, re-resolve]"
        if marker == "not_yet_valid":
            return " [not-yet-valid — future qualifier]"
        meta = getattr(getattr(mem, "record", None), "metadata", None) or {}
        if marker in {"advisory_silently_resolved", "advisory_only"} or (
            meta.get("advisory_only") or meta.get("modality_drift")
        ):
            return " [advisory-only — verify source]"
        return ""

    @staticmethod
    def _constraint_provenance(mem: RetrievedMemory) -> str:
        """Extract compact provenance string from a constraint memory."""
        meta = mem.record.metadata or {}
        if mem.record.type == MemoryType.GOTCHA:
            turn_id = meta.get("source_turn_id") or meta.get("trajectory_id") or ""
            src = f" (from {turn_id})" if turn_id else ""
            return f"[Gotcha]{src}"
        # Check for structured constraints in metadata
        constraints_meta = meta.get("constraints", [])
        if constraints_meta and isinstance(constraints_meta, list):
            first = constraints_meta[0] if constraints_meta else {}
            ctype = first.get("constraint_type", "")
            prov = first.get("provenance") or first.get("evidence_ids") or []
            prov_str = ", ".join(str(p) for p in prov[:3]) if prov else ""
            label = f"[{ctype.title()}]" if ctype else ""
            src = f" (from {prov_str})" if prov_str else ""
            return f"{label}{src}"
        # Fallback: use source_turn_id from evidence refs
        turn_id = meta.get("source_turn_id", "")
        if turn_id:
            return f"(from {turn_id})"
        return ""

    def _format_markdown(
        self,
        packet: MemoryPacket,
        max_tokens: int,
        *,
        prefix_stable: bool = False,
    ) -> str:
        """Format as markdown with constraint-first token budget.

        Constraints get a reserved budget so they are never truncated.
        Facts, preferences, and episodes share the remaining budget.
        When ``prefix_stable=True``, durable sections are emitted first in
        deterministic canonical order before volatile per-turn sections so
        prefix caches (KV/APC) remain stable across turns.
        """
        max_chars = max_tokens * 4
        main_header = "# Retrieved Memory Context\n\n"
        # There is deliberately no "weak evidence, consider refusing" note here. One was
        # written, then removed on measurement: across 25 queries per category on the
        # full2 corpus, no retrieval-score signal separates unanswerable questions from
        # answerable ones. Median top cosine 0.624 for adversarial against 0.638 for
        # answerable, mean-of-top-5 0.596 against 0.586 (pointing the wrong way), and
        # top1-minus-top5 margin 0.063 against 0.065 — all three deltas are noise. A
        # threshold on any of them fires on correct answers as often as on absent ones.
        # `packet.sufficiency` is still reported to callers; it just does not steer the
        # prompt (see gist-demotion tests in tests/unit/test_gist_demotion.py).
        sections_budget = max_chars - len(main_header)
        has_real_constraints = any(
            not (c.record.metadata or {}).get("proustian_cue_pointer")
            and not _is_dmn_prospective(c)
            for c in packet.constraints
        )
        try:
            from ..core.config import get_settings

            settings = get_settings()
            constraint_budget = min(settings.retrieval.max_constraint_tokens * 4, sections_budget)
            threshold = settings.retrieval.episode_relevance_threshold
            episode_limit = (
                settings.retrieval.max_episodes_when_constraints
                if has_real_constraints
                else settings.retrieval.max_episodes_default
            )
        except Exception:
            constraint_budget = min(MAX_CONSTRAINT_TOKENS * 4, sections_budget)
            threshold = EPISODE_RELEVANCE_THRESHOLD
            episode_limit = (
                MAX_EPISODES_WHEN_CONSTRAINTS if has_real_constraints else MAX_EPISODES_DEFAULT
            )

        sections: list[str] = []
        used = 0
        remaining = sections_budget
        seen_surface_stems: list[set[str]] = []

        # Adaptive episode budget & Cognitive cue protection via System 1 routing
        effective_episode_limit = episode_limit
        effective_threshold = threshold
        is_cognitive_cue = False
        routing_intent = "single_hop"
        try:
            from ..core.config import get_settings as _get_route_settings

            _route_features = _get_route_settings().features
            if getattr(_route_features, "adaptive_episode_budget_enabled", True) and packet.query:
                from ..core.laya_system1 import LayaSystem1Engine

                routing = LayaSystem1Engine.classify_query_routing(
                    packet.query,
                    default_wide=episode_limit,
                    default_focused=min(16, episode_limit),
                )
                effective_episode_limit = min(episode_limit, routing.recommended_max_episodes)
                is_cognitive_cue = routing.is_cognitive_cue
                routing_intent = routing.intent
                if is_cognitive_cue:
                    # Semantically disconnected Cognitive cues often score 0.22-0.39 raw cosine
                    effective_threshold = min(threshold, 0.20)
        except Exception:
            pass

        # Sleep-debt-aware recall: widen episodic budget and label semantic summaries
        # provisional ONLY when micro-sleep consolidation backlog exceeds threshold.
        debt_meta = (getattr(packet, "retrieval_meta", None) or {}).get("consolidation_debt")
        sleep_debt_elevated = bool(
            isinstance(debt_meta, dict) and debt_meta.get("sleep_debt_elevated")
        )
        if sleep_debt_elevated and isinstance(debt_meta, dict):
            from ..consolidation.debt_ledger import compute_episodic_budget_adjustment

            effective_episode_limit = compute_episodic_budget_adjustment(
                effective_episode_limit,
                debt_meta,
            )
            effective_threshold = max(0.0, effective_threshold - 0.05)

        # Include verbatim conversational turns typed CONSTRAINT at write time into relevant_episodes
        seen_ep_ids = {str(e.record.id) for e in packet.recent_episodes}
        verbatim_constraint_eps = [
            c
            for c in packet.constraints
            if str(c.record.id) not in seen_ep_ids
            and c.retrieval_source != "constraints"
            and not (c.record.metadata or {}).get("proustian_cue_pointer")
            and not _is_dmn_prospective(c)
            and (
                "turn_idx" in (c.record.metadata or {})
                or str((c.record.metadata or {}).get("source_turn_id") or "").startswith("turn_")
            )
        ]
        prospective_insights = [m for m in packet.all_memories if _is_dmn_prospective(m)]
        candidate_episodes = [
            e
            for e in (list(packet.recent_episodes) + verbatim_constraint_eps)
            if not _is_dmn_prospective(e)
        ]
        relevant_episodes = [
            e
            for e in candidate_episodes
            if getattr(e, "relevance_score", 1.0) > effective_threshold
        ]

        # On Cognitive empathy cues, protect verbatim episodes from synthetic prospective
        # crowding and preserve LLM-selected / Proustian / HyDE-promoted cues first.
        if is_cognitive_cue and relevant_episodes:
            verbatim = [
                e
                for e in relevant_episodes
                if not (e.record.metadata or {}).get("prospective_implication")
                and not (e.record.metadata or {}).get("proustian_cue_pointer")
                and not str(e.record.text or "").startswith(("[Prospective", "[Proustian Cue"))
            ]
            if verbatim:
                verbatim.sort(
                    key=lambda e: (
                        3 if (e.record.metadata or {}).get("_llm_selected") else 0,
                        2 if (e.record.metadata or {}).get("_proustian_promoted") else 0,
                        1 if (e.record.metadata or {}).get("_hyde_promoted") else 0,
                        getattr(e, "relevance_score", 0.0),
                    ),
                    reverse=True,
                )
                relevant_episodes = verbatim

        # vlPFC (BA45) Post-Retrieval Congruency Gate on Cognitive cues with promoted episodes
        promoted_eps = [
            e
            for e in relevant_episodes
            if (e.record.metadata or {}).get("_llm_selected")
            or (e.record.metadata or {}).get("_proustian_promoted")
        ]
        vlpfc_gate_active = bool(not prefix_stable and is_cognitive_cue and promoted_eps)
        vlpfc_anchor_words: set[str] = set()
        if vlpfc_gate_active:
            vlpfc_anchor_words = _vlpfc_content_words(packet.query)
            for pe in promoted_eps[:2]:
                vlpfc_anchor_words |= _vlpfc_content_words(pe.record.text)

        def _vlpfc_congruent(text: str) -> bool:
            if not vlpfc_gate_active or not vlpfc_anchor_words:
                return True
            return bool(_vlpfc_content_words(text) & vlpfc_anchor_words)

        def _durable_sort_key(mem: RetrievedMemory) -> tuple[str, str]:
            return (str(getattr(mem.record, "key", None) or ""), str(mem.record.text or ""))

        # 1. Hard Invariant Constraints Block (reserved budget; all 4 axes + policy/gotcha enforced)
        if packet.constraints:
            c_slice_cap = 8 if (is_cognitive_cue or prefix_stable) else 5

            visible_constraints = [
                c
                for c in packet.constraints
                if not (c.record.metadata or {}).get("proustian_cue_pointer")
                and not _is_dmn_prospective(c)
            ]
            if prefix_stable:
                has_explicit_c_prec = any(
                    any(
                        k in (getattr(getattr(c, "record", None), "metadata", None) or {})
                        for k in (
                            "container_scope",
                            "source_scope",
                            "load_order_index",
                            "declared_rank",
                        )
                    )
                    for c in visible_constraints
                )
                if has_explicit_c_prec:
                    visible_constraints.sort(
                        key=lambda c: (
                            -compute_structural_precedence(c)["effective_rank"],
                            compute_structural_precedence(c)["load_order_index"],
                            str(getattr(c.record, "key", None) or ""),
                            str(c.record.text or ""),
                        )
                    )
                else:
                    visible_constraints.sort(key=_durable_sort_key)
            visible_constraints = visible_constraints[:c_slice_cap]
            if vlpfc_gate_active:
                visible_constraints = [
                    c
                    for c in visible_constraints
                    if _vlpfc_congruent(self._clean_fact_or_constraint_text(c.record.text))
                    or _vlpfc_congruent(c.record.text)
                ]

            constraint_lines: list[str] = [
                "## Active User Constraints (Must Follow)\n",
                "Do NOT violate or contradict these active causal, state, goal, value, or policy constraints when answering:\n",
            ]
            added_any_c = False
            for c in visible_constraints:
                prov = self._constraint_provenance(c)
                clean_c_txt = self._clean_fact_or_constraint_text(c.record.text)
                sig = _surface_stem_sig(clean_c_txt)
                if _is_duplicate_surface(sig, seen_surface_stems):
                    continue
                act = _get_constraint_activation(c)
                scope_tag = f" [Scope: {act}]" if act else ""
                adv_tag = self._advisory_suffix(c)
                line = f'- Earlier you said: "{clean_c_txt}" {prov}{scope_tag}{adv_tag}\n'
                if used + sum(len(x) for x in constraint_lines) + len(line) <= constraint_budget:
                    constraint_lines.append(line)
                    added_any_c = True
                    if sig:
                        seen_surface_stems.append(sig)
                elif not added_any_c:
                    # Under ultra-tight token budgets, drop the subtitle so the first constraint still fits
                    constraint_lines = ["## Active User Constraints (Must Follow)\n"]
                    if used + len(constraint_lines[0]) + len(line) <= max(
                        constraint_budget, len(constraint_lines[0]) + len(line)
                    ):
                        constraint_lines.append(line)
                        added_any_c = True
                        if sig:
                            seen_surface_stems.append(sig)

            if added_any_c:
                block = "".join(constraint_lines) + "\n"
                sections.append(block)
                used += len(block)

        remaining = sections_budget - used

        rmeta = getattr(packet, "retrieval_meta", None) or {}
        proc_lines = rmeta.get("procedural_skills") or []
        if prefix_stable:
            proc_lines = sorted(str(ln) for ln in proc_lines)

        def _render_warnings_section() -> None:
            nonlocal used, remaining
            if packet.warnings and remaining > 80:
                header = "## Warnings\n"
                warn_lines = [f"- {w}\n" for w in packet.warnings]
                s = header + "".join(warn_lines) + "\n"
                if len(s) <= remaining:
                    sections.append(s)
                    used += len(s)
                    remaining -= len(s)

        def _render_working_memory_section() -> None:
            nonlocal used, remaining
            wm_meta = (getattr(packet, "retrieval_meta", None) or {}).get("working_memory") or {}
            wm_md_lines = list(wm_meta.get("markdown_lines") or [])
            if wm_md_lines and remaining > 120:
                wm_header = "## Active Working Memory\n"
                wm_kept: list[str] = []
                for wline in wm_md_lines[:6]:
                    ln_fmt = f"{wline}\n" if not str(wline).endswith("\n") else str(wline)
                    if len(wm_header) + sum(len(x) for x in wm_kept) + len(ln_fmt) <= min(
                        remaining, 900
                    ):
                        wm_kept.append(ln_fmt)
                if wm_kept:
                    wm_block = wm_header + "".join(wm_kept) + "\n"
                    sections.append(wm_block)
                    used += len(wm_block)
                    remaining -= len(wm_block)

        def _fmt_speaker_prefix(spk_val: str, raw_txt: str) -> str:
            s_clean = (spk_val or "").strip()
            if not s_clean:
                return ""
            t_low = (raw_txt or "").lstrip().lower()
            s_low = s_clean.lower()
            if t_low.startswith((f"{s_low}:", f"{s_low} said")):
                return ""
            return f"({s_clean}) "

        def _render_facts_section() -> None:
            nonlocal used, remaining
            if not (packet.facts and remaining > 100):
                return
            header = (
                "## Known Facts [provisional (consolidation debt)]\n"
                if sleep_debt_elevated
                else "## Known Facts\n"
            )
            fact_lines: list[str] = []
            if not prefix_stable and relevant_episodes:
                note = "(Consolidated gists — defer to verbatim dated events for exact phrasing, speakers, and relative dates)\n"
                if len(header) + len(note) + 80 <= remaining:
                    fact_lines.append(note)
            atomic_f = [
                f
                for f in packet.facts
                if not str(f.record.text or "").startswith("[Chapter Summary")
            ]
            chapter_f = [
                f
                for f in packet.facts
                if str(f.record.text or "").startswith("[Chapter Summary")
                and "] Session dialogue (" not in str(f.record.text or "")
            ]
            if prefix_stable:
                atomic_f.sort(key=_durable_sort_key)
                chapter_f.sort(key=_durable_sort_key)
            ordered_facts = atomic_f[:8] + chapter_f[:2]
            added_fact = False
            for f in ordered_facts[:10]:
                conf = f"[{f.record.confidence:.0%}]" if f.record.confidence < 1.0 else ""
                ftxt = self._clean_fact_or_constraint_text(str(f.record.text or ""))
                if ftxt.startswith("[Chapter Summary") and len(ftxt) > 380:
                    ftxt = ftxt[:377].rstrip() + "..."
                adv_tag = self._advisory_suffix(f)
                line = f"- {ftxt}{self._source_label(f)} {conf}{adv_tag}\n"
                if len(header) + sum(len(x) for x in fact_lines) + len(line) <= remaining:
                    fact_lines.append(line)
                    added_fact = True
                else:
                    break
            if added_fact:
                s = header + "".join(fact_lines) + "\n"
                sections.append(s)
                used += len(s)
                remaining -= len(s)

        def _render_preferences_section() -> None:
            nonlocal used, remaining
            if not (packet.preferences and remaining > 100):
                return
            header = "## User Preferences\n"
            prefs = list(packet.preferences)
            if prefix_stable:
                prefs.sort(key=_durable_sort_key)
            pref_lines: list[str] = []
            for p in prefs[:8]:
                line = f"- {p.record.text}{self._source_label(p)}{self._advisory_suffix(p)}\n"
                if len(header) + sum(len(x) for x in pref_lines) + len(line) <= remaining:
                    pref_lines.append(line)
                else:
                    break
            if pref_lines:
                s = header + "".join(pref_lines) + "\n"
                sections.append(s)
                used += len(s)
                remaining -= len(s)

        def _render_episodes_section() -> None:
            nonlocal used, remaining
            promoted_count = 0
            if is_cognitive_cue and relevant_episodes and remaining > 120:
                cog_header = "## Relevant Past Experiences & Implicit Constraints\n"
                cog_lines: list[str] = []
                for e in relevant_episodes[:3]:
                    meta = e.record.metadata or {}
                    speaker_prefix = _fmt_speaker_prefix(meta.get("speaker", ""), e.record.text)
                    line = f"- {speaker_prefix}{e.record.text}{self._advisory_suffix(e)}\n"
                    if len(cog_header) + sum(len(x) for x in cog_lines) + len(line) <= remaining:
                        cog_lines.append(line)
                if cog_lines:
                    s = cog_header + "".join(cog_lines) + "\n"
                    sections.append(s)
                    used += len(s)
                    remaining -= len(s)
                    promoted_count = len(cog_lines)

            if relevant_episodes and remaining > 100:
                selected_episodes = list(relevant_episodes[promoted_count:effective_episode_limit])
                if routing_intent == "temporal":
                    header = "## Recent Events (Chronological Order)\n"
                    selected_episodes.sort(
                        key=lambda e: (
                            e.record.timestamp.timestamp()
                            if hasattr(e.record.timestamp, "timestamp")
                            else float("inf")
                        )
                    )
                else:
                    header = "## Recent Events\n"
                ep_lines: list[str] = []
                for e in selected_episodes:
                    meta = e.record.metadata or {}
                    said = (
                        e.record.timestamp.strftime("%Y-%m-%d")
                        if hasattr(e.record.timestamp, "strftime")
                        else ""
                    )
                    event_disp = str(meta.get("event_date_display") or "").strip()
                    event_date = event_disp or str(meta.get("event_date") or "")[:10]
                    if said and event_date and event_date != said:
                        date_str = f" [said {said}, refers to {event_date}]"
                    elif said:
                        date_str = f" [{said}]"
                    else:
                        date_str = f" [{event_date}]" if event_date else ""
                    speaker_prefix = _fmt_speaker_prefix(meta.get("speaker", ""), e.record.text)
                    line = (
                        f"- {speaker_prefix}{e.record.text}{self._source_label(e)}{date_str}"
                        f"{self._advisory_suffix(e)} (confidence: {e.record.confidence:.2f})\n"
                    )
                    if len(header) + sum(len(x) for x in ep_lines) + len(line) <= remaining:
                        ep_lines.append(line)
                    else:
                        break
                if ep_lines:
                    s = header + "".join(ep_lines) + "\n"
                    sections.append(s)
                    used += len(s)
                    remaining -= len(s)

                # Hippocampal Time Cell deterministic event timeline on temporal queries
                if routing_intent == "temporal" and remaining > 160:
                    try:
                        from .temporal_engine import HippocampalTimeCellEngine

                        tl_block = HippocampalTimeCellEngine.build_timeline_block(selected_episodes)
                        if tl_block and len(tl_block) <= remaining:
                            sections.append(tl_block)
                            used += len(tl_block)
                            remaining -= len(tl_block)
                    except Exception:
                        pass

        def _render_procedures_section() -> bool:
            nonlocal used, remaining
            if not ((packet.procedures or proc_lines) and remaining > 120):
                return False
            p_hdr = "## Procedural Skill Playbooks\n"
            procs = list(packet.procedures)
            if prefix_stable:
                procs.sort(key=_durable_sort_key)
            p_items = list(proc_lines[:3]) + [
                f"{p.record.text}{self._advisory_suffix(p)}" for p in procs[:3]
            ]
            p_body = "".join(f"- {ln}\n" for ln in p_items[:4])
            p_block = p_hdr + p_body + "\n"
            if len(p_block) <= remaining:
                sections.append(p_block)
                used += len(p_block)
                remaining -= len(p_block)
                return True
            return False

        def _render_dmn_section() -> None:
            nonlocal used, remaining
            dmn_self_lines = list(rmeta.get("dmn_self_profiles") or [])
            if vlpfc_gate_active:
                dmn_self_lines = [ln for ln in dmn_self_lines if _vlpfc_congruent(str(ln))]
            if prefix_stable:
                dmn_self_lines = sorted(str(ln) for ln in dmn_self_lines)
            should_render = bool(dmn_self_lines and remaining > 120) and (
                prefix_stable
                or is_cognitive_cue
                or routing_intent in ("common_sense", "cognitive", "cognitive_empathy")
            )
            if should_render:
                s_hdr = "## Autobiographical Self-Model (Conway DMN)\n"
                dmn_kept: list[str] = []
                for ln in dmn_self_lines[:3]:
                    sig = _surface_stem_sig(str(ln))
                    if _is_duplicate_surface(sig, seen_surface_stems):
                        continue
                    dmn_kept.append(f"- {ln}\n")
                    if sig:
                        seen_surface_stems.append(sig)
                if dmn_kept:
                    s_block = s_hdr + "".join(dmn_kept) + "\n"
                    if len(s_block) <= remaining:
                        sections.append(s_block)
                        used += len(s_block)
                        remaining -= len(s_block)

        def _render_prospective_insights_section() -> None:
            nonlocal used, remaining
            if not (prospective_insights and remaining > 100):
                return
            header = "## Prospective Insights (Inferred)\n"
            items = list(prospective_insights)
            if prefix_stable:
                items.sort(key=_durable_sort_key)
            p_lines: list[str] = []
            for m in items[:5]:
                m_meta = getattr(m.record, "metadata", None) or {}
                txt = str(m_meta.get("insight_summary") or m.record.text or "").strip()
                if not txt:
                    continue
                sig = _surface_stem_sig(txt)
                if _is_duplicate_surface(sig, seen_surface_stems):
                    continue
                line = f"- [Prospective Insight - inferred] {txt} (confidence: {m.record.confidence:.2f})\n"
                if len(header) + sum(len(x) for x in p_lines) + len(line) <= remaining:
                    p_lines.append(line)
                    if sig:
                        seen_surface_stems.append(sig)
                else:
                    break
            if p_lines:
                s = header + "".join(p_lines) + "\n"
                sections.append(s)
                used += len(s)
                remaining -= len(s)

        def _render_preplay_and_tom_sections() -> None:
            nonlocal used, remaining
            preplay_notes = list(rmeta.get("preplay_alerts") or [])
            if vlpfc_gate_active:
                preplay_notes = [ln for ln in preplay_notes if _vlpfc_congruent(str(ln))]
            if preplay_notes and remaining > 100:
                pp_hdr = "## Hippocampal Preplay & Constraint Check\n"
                pp_kept: list[str] = []
                for ln in preplay_notes[:3]:
                    sig = _surface_stem_sig(str(ln))
                    if _is_duplicate_surface(sig, seen_surface_stems):
                        continue
                    pp_kept.append(f"- {ln}\n")
                    if sig:
                        seen_surface_stems.append(sig)
                if pp_kept:
                    pp_block = pp_hdr + "".join(pp_kept) + "\n"
                    if len(pp_block) <= remaining:
                        sections.append(pp_block)
                        used += len(pp_block)
                        remaining -= len(pp_block)

            # 4.5. Default Mode Network (DMN / mPFC) Theory-of-Mind & Mentalizing Context
            try:
                from ..core.config import get_settings as _get_dmn_settings

                dmn_on = getattr(_get_dmn_settings().features, "dmn_theory_of_mind_enabled", True)
            except Exception:
                dmn_on = True
            if dmn_on and remaining > 120:
                from ..memory.dmn import DefaultModeNetwork

                if DefaultModeNetwork.is_mentalizing_query(packet.query):
                    dmn_lines = DefaultModeNetwork.synthesize_mental_model(packet)
                    if dmn_lines:
                        header = "## Theory-of-Mind & Psychological Context\n"
                        formatted_dmn = [f"- {line}\n" for line in dmn_lines]
                        s = header + "".join(formatted_dmn) + "\n"
                        if len(s) <= remaining:
                            sections.append(s)
                            used += len(s)
                            remaining -= len(s)

        if prefix_stable:
            # Canonical durable prefix first: Constraints -> Known Facts -> Preferences -> Procedures -> DMN
            _render_facts_section()
            _render_preferences_section()
            _render_procedures_section()
            _render_dmn_section()

            stable_prefix_str = main_header + "".join(sections)
            stable_chars = len(stable_prefix_str)
            stable_prefix_hash = hashlib.sha256(stable_prefix_str.encode("utf-8")).hexdigest()[:16]

            # Volatile per-turn suffix: Warnings -> Working Memory -> Recent Events -> Prospective -> Preplay/ToM
            _render_warnings_section()
            _render_working_memory_section()
            _render_episodes_section()
            _render_prospective_insights_section()
            _render_preplay_and_tom_sections()

            result = main_header + "".join(sections)
            if len(result) > max_chars:
                result = result[:max_chars] + "\n... (truncated)"
            meta_copy = dict(getattr(packet, "retrieval_meta", None) or {})
            meta_copy["prefix_stability"] = {
                "prefix_stable": True,
                "stable_prefix_hash": stable_prefix_hash,
                "stable_chars": stable_chars,
                "volatile_chars": max(0, len(result) - stable_chars),
            }
            packet.retrieval_meta = meta_copy
            return result

        # Default (prefix_stable=False): preserve exact legacy section ordering
        _render_warnings_section()
        _render_working_memory_section()

        episodes_first = (
            sleep_debt_elevated
            or (routing_intent in ("temporal", "single_hop", "multi_hop") and not is_cognitive_cue)
        ) and bool(relevant_episodes)
        promote_procedures = routing_intent == "procedural" or bool(packet.procedures)
        procedures_rendered = False

        if episodes_first:
            _render_episodes_section()
            _render_facts_section()
            _render_preferences_section()
            if promote_procedures:
                procedures_rendered = _render_procedures_section()
        else:
            _render_facts_section()
            _render_preferences_section()
            if promote_procedures:
                procedures_rendered = _render_procedures_section()
            _render_episodes_section()

        _render_dmn_section()
        _render_prospective_insights_section()
        if not procedures_rendered:
            _render_procedures_section()
        _render_preplay_and_tom_sections()

        result = main_header + "".join(sections)
        if len(result) > max_chars:
            result = result[:max_chars] + "\n... (truncated)"
        return result

    def _format_json(self, packet: MemoryPacket, max_tokens: int) -> str:
        """Format as JSON string."""
        data = {
            "facts": [
                {
                    "text": f.record.text,
                    "confidence": f.record.confidence,
                    "source": self._source_label(f).strip(" []") or "user",
                }
                for f in packet.facts[:8]
            ],
            "preferences": [
                {"text": p.record.text, "source": self._source_label(p).strip(" []") or "user"}
                for p in packet.preferences[:8]
            ],
            "recent": [
                {
                    "text": e.record.text,
                    "source": self._source_label(e).strip(" []") or "user",
                    "date": (
                        e.record.timestamp.isoformat()
                        if hasattr(e.record.timestamp, "isoformat")
                        else str(e.record.timestamp)
                    ),
                }
                for e in packet.recent_episodes[:8]
            ],
            "constraints": [
                {
                    "text": c.record.text,
                    "confidence": c.record.confidence,
                    "source": self._source_label(c).strip(" []") or "user",
                    "provenance": self._constraint_provenance(c),
                }
                for c in packet.constraints[:6]
            ],
            "warnings": packet.warnings,
        }
        return json.dumps(data, indent=2)
