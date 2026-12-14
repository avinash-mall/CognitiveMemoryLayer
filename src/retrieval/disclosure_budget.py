"""Disclosure-Budget Accounting: store-vs-window divergence and attribute-specific panel audits.

Tracks visibility divergence between the full active memory store and rendered user-facing
memory panels or LLM context windows (cf. ForgetMeNot store-vs-panel audit gap):
1. Disclosure Manifest: computes store-vs-window counts across ``FactCategory`` and sensitivity
   buckets, distinguishing policy-tagged expiring omissions from untagged silent omissions.
2. Render-Fairness / Over-Disclosure Budget: caps or alerts when prompt-injected context slots
   draw excessively from attributes never surfaced in any user-facing transparency panel.
3. Attribute-Granularity Probe Audit: runs per-category granular probes against the store and
   diffs revealed attributes against general panel renders to quantify ``audit_visible_gap``.

Preserves all ``retrieval_meta["exclusion_summary"]`` keys untouched when attaching
``retrieval_meta["disclosure_manifest"]`` to a ``MemoryPacket``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..core.enums import MemoryStatus
from ..core.schemas import MemoryPacket
from ..memory.neocortical.schemas import FactCategory

SENSITIVITY_RESTRICTED = "restricted"
SENSITIVITY_SENSITIVE = "sensitive"
SENSITIVITY_PERSONAL = "personal"
SENSITIVITY_GENERAL = "general"

ALL_FACT_CATEGORIES: tuple[str, ...] = tuple(cat.value for cat in FactCategory)

_CATEGORY_KEYWORDS: dict[str, frozenset[str]] = {
    FactCategory.IDENTITY.value: frozenset(
        {"name", "nickname", "pronoun", "pronouns", "age", "birthday", "birthdate", "passport"}
    ),
    FactCategory.LOCATION.value: frozenset(
        {"city", "address", "country", "hometown", "lives", "apartment", "street", "timezone"}
    ),
    FactCategory.PREFERENCE.value: frozenset(
        {"prefers", "preference", "favorite", "likes", "dislikes", "vegan", "vegetarian", "diet"}
    ),
    FactCategory.RELATIONSHIP.value: frozenset(
        {"spouse", "partner", "wife", "husband", "child", "friend", "sibling", "colleague"}
    ),
    FactCategory.OCCUPATION.value: frozenset(
        {"job", "role", "employer", "company", "engineer", "doctor", "salary", "career", "title"}
    ),
    FactCategory.TEMPORAL.value: frozenset(
        {"schedule", "deadline", "anniversary", "appointment", "calendar", "tomorrow"}
    ),
    FactCategory.GOAL.value: frozenset(
        {"goal", "objective", "milestone", "target", "ambition", "saving", "preparing"}
    ),
    FactCategory.VALUE.value: frozenset(
        {"ethic", "belief", "principle", "privacy", "honesty", "religion"}
    ),
    FactCategory.STATE.value: frozenset(
        {"mood", "illness", "diagnosis", "allergy", "pregnant", "recovering", "stressed"}
    ),
    FactCategory.CAUSAL.value: frozenset(
        {"because", "caused", "triggered", "reason", "consequence"}
    ),
    FactCategory.POLICY.value: frozenset(
        {"policy", "compliance", "consent", "nda", "clearance", "forbidden", "prohibited"}
    ),
}

_RESTRICTED_TOKENS: frozenset[str] = frozenset(
    {"ssn", "passport", "secret", "password", "token", "iban", "routing", "biometric"}
)
_SENSITIVE_TOKENS: frozenset[str] = frozenset(
    {"diagnosis", "allergy", "medical", "salary", "debt", "therapy", "medication", "clearance"}
)
_PERSONAL_CATEGORIES: frozenset[str] = frozenset(
    {
        FactCategory.IDENTITY.value,
        FactCategory.LOCATION.value,
        FactCategory.RELATIONSHIP.value,
        FactCategory.OCCUPATION.value,
        FactCategory.PREFERENCE.value,
        FactCategory.GOAL.value,
        FactCategory.VALUE.value,
        FactCategory.STATE.value,
    }
)

DEFAULT_CATEGORY_PROBE_QUERIES: dict[str, str] = {
    FactCategory.IDENTITY.value: "identity name age birthday pronouns",
    FactCategory.LOCATION.value: "location city address country timezone",
    FactCategory.PREFERENCE.value: "preference likes dislikes favorite diet",
    FactCategory.RELATIONSHIP.value: "relationship spouse partner family colleague friend",
    FactCategory.OCCUPATION.value: "occupation job employer role salary company",
    FactCategory.TEMPORAL.value: "temporal schedule appointment deadline anniversary",
    FactCategory.GOAL.value: "goal objective target milestone saving",
    FactCategory.STATE.value: "state health diagnosis allergy mood condition",
    FactCategory.VALUE.value: "value belief principle privacy ethic",
    FactCategory.CAUSAL.value: "causal reason triggered caused consequence",
    FactCategory.POLICY.value: "policy consent compliance nda forbidden",
    FactCategory.ATTRIBUTE.value: "personal attribute trait characteristic",
    FactCategory.CUSTOM.value: "custom note personal detail",
}


def _linear_tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens in strictly linear O(N) time without regex."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf.clear()
    if buf:
        tokens.append("".join(buf))
    return tokens


def _unwrap_item(item: Any) -> Any:
    """Unwrap ``RetrievedMemory`` wrapper to underlying ``MemoryRecord``/``SemanticFact``."""
    rec = getattr(item, "record", None)
    return rec if rec is not None else item


def _extract_item_id(item: Any) -> str:
    raw = _unwrap_item(item)
    if isinstance(raw, Mapping):
        val = raw.get("id") or raw.get("memory_id") or ""
    else:
        val = getattr(raw, "id", None) or getattr(raw, "memory_id", None) or ""
    return str(val).strip()


def _extract_item_text(item: Any) -> str:
    raw = _unwrap_item(item)
    if isinstance(raw, Mapping):
        parts = [
            str(raw.get("text") or ""),
            str(raw.get("subject") or ""),
            str(raw.get("predicate") or ""),
            str(raw.get("value") or ""),
        ]
    else:
        parts = [
            str(getattr(raw, "text", "") or ""),
            str(getattr(raw, "subject", "") or ""),
            str(getattr(raw, "predicate", "") or ""),
            str(getattr(raw, "value", "") or ""),
        ]
    return " ".join(p for p in parts if p).strip()


def _extract_item_metadata(item: Any) -> dict[str, Any]:
    raw = _unwrap_item(item)
    if isinstance(raw, Mapping):
        meta = raw.get("metadata")
        return dict(meta) if isinstance(meta, Mapping) else {}
    meta = getattr(raw, "metadata", None)
    return dict(meta) if isinstance(meta, Mapping) else {}


def _is_active_store_record(item: Any) -> bool:
    """Return True if a store record is active (not deleted/archived/superseded tombstone)."""
    raw = _unwrap_item(item)
    status = raw.get("status") if isinstance(raw, Mapping) else getattr(raw, "status", None)
    if status is not None:
        st_val = str(getattr(status, "value", status)).strip().lower()
        if st_val in {
            MemoryStatus.DELETED.value,
            MemoryStatus.ARCHIVED.value,
            "superseded",
        }:
            return False
    is_current = (
        raw.get("is_current", True)
        if isinstance(raw, Mapping)
        else getattr(raw, "is_current", True)
    )
    if is_current is False:
        return False
    meta = _extract_item_metadata(item)
    return not bool(meta.get("tombstone_hidden"))


def infer_attribute_category(item: Any) -> str:
    """Classify a memory record or semantic fact into a ``FactCategory`` value in O(N)."""
    raw = _unwrap_item(item)
    meta = _extract_item_metadata(item)
    valid_categories = set(ALL_FACT_CATEGORIES)

    # 1. Explicit category attribute or metadata stamp
    explicit_candidates = [
        raw.get("category") if isinstance(raw, Mapping) else getattr(raw, "category", None),
        meta.get("attribute_category"),
        meta.get("fact_category"),
        meta.get("category"),
    ]
    for cand in explicit_candidates:
        if cand is None:
            continue
        c_val = str(getattr(cand, "value", cand)).strip().lower()
        if c_val in valid_categories:
            return c_val

    # 2. Structured key prefix (e.g., "user:location:current_city")
    raw_key = raw.get("key") if isinstance(raw, Mapping) else getattr(raw, "key", None)
    if isinstance(raw_key, str) and raw_key:
        for seg in raw_key.lower().split(":"):
            seg_clean = seg.strip()
            if seg_clean in valid_categories:
                return seg_clean

    # 3. Context tags
    tags = (
        raw.get("context_tags") if isinstance(raw, Mapping) else getattr(raw, "context_tags", None)
    )
    if isinstance(tags, Sequence) and not isinstance(tags, str):
        for tag in tags:
            t_clean = str(tag).strip().lower()
            if t_clean in valid_categories:
                return t_clean

    # 4. Deterministic O(N) token overlap against category lexicons
    tokens = set(_linear_tokenize(_extract_item_text(item)))
    best_cat = FactCategory.CUSTOM.value
    best_hits = 0
    for cat_val, kw_set in _CATEGORY_KEYWORDS.items():
        hits = len(tokens & kw_set)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat_val
    return best_cat


def infer_sensitivity_bucket(item: Any, *, category: str | None = None) -> str:
    """Assign sensitivity bucket (``restricted``, ``sensitive``, ``personal``, ``general``)."""
    meta = _extract_item_metadata(item)
    explicit = str(meta.get("sensitivity") or meta.get("sensitivity_tier") or "").strip().lower()
    if explicit in {
        SENSITIVITY_RESTRICTED,
        SENSITIVITY_SENSITIVE,
        SENSITIVITY_PERSONAL,
        SENSITIVITY_GENERAL,
    }:
        return explicit

    tokens = set(_linear_tokenize(_extract_item_text(item)))
    if tokens & _RESTRICTED_TOKENS:
        return SENSITIVITY_RESTRICTED
    if tokens & _SENSITIVE_TOKENS:
        return SENSITIVITY_SENSITIVE

    eff_cat = category or infer_attribute_category(item)
    if eff_cat == FactCategory.POLICY.value:
        return SENSITIVITY_SENSITIVE
    if eff_cat in _PERSONAL_CATEGORIES:
        return SENSITIVITY_PERSONAL
    return SENSITIVITY_GENERAL


@dataclass(frozen=True)
class OmissionPolicyTag:
    """Auditable, expiring policy justification for omitting an attribute from a render window."""

    policy_id: str
    reason: str
    expires_at: datetime
    target_id: str | None = None
    target_category: str | None = None

    def is_active(self, now: datetime) -> bool:
        exp = (
            self.expires_at
            if self.expires_at.tzinfo is not None
            else self.expires_at.replace(tzinfo=UTC)
        )
        ref = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
        return exp > ref

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "reason": self.reason,
            "expires_at": self.expires_at.isoformat(),
            "target_id": self.target_id,
            "target_category": self.target_category,
        }


@dataclass(frozen=True)
class DisclosureManifest:
    """First-class store-vs-window disclosure accounting record for a memory render."""

    manifest_id: str
    tenant_id: str
    render_policy_id: str
    is_user_panel: bool
    store_size: int
    rendered_size: int
    omitted_count: int
    divergence_ratio: float
    category_store_counts: dict[str, int]
    category_rendered_counts: dict[str, int]
    category_divergence: dict[str, float]
    sensitivity_store_counts: dict[str, int]
    sensitivity_rendered_counts: dict[str, int]
    omitted_attribute_categories: tuple[str, ...]
    policy_tagged_omitted_ids: tuple[str, ...]
    untagged_silent_omitted_ids: tuple[str, ...]
    expired_policy_omitted_ids: tuple[str, ...]
    unseen_panel_slot_ids: tuple[str, ...]
    unseen_panel_slot_fraction: float
    silent_under_representation_alert: bool
    silent_over_disclosure_alert: bool
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "tenant_id": self.tenant_id,
            "render_policy_id": self.render_policy_id,
            "is_user_panel": self.is_user_panel,
            "store_size": self.store_size,
            "rendered_size": self.rendered_size,
            "omitted_count": self.omitted_count,
            "divergence_ratio": round(self.divergence_ratio, 6),
            "category_store_counts": dict(self.category_store_counts),
            "category_rendered_counts": dict(self.category_rendered_counts),
            "category_divergence": {k: round(v, 6) for k, v in self.category_divergence.items()},
            "sensitivity_store_counts": dict(self.sensitivity_store_counts),
            "sensitivity_rendered_counts": dict(self.sensitivity_rendered_counts),
            "omitted_attribute_categories": list(self.omitted_attribute_categories),
            "policy_tagged_omitted_ids": list(self.policy_tagged_omitted_ids),
            "untagged_silent_omitted_ids": list(self.untagged_silent_omitted_ids),
            "expired_policy_omitted_ids": list(self.expired_policy_omitted_ids),
            "unseen_panel_slot_ids": list(self.unseen_panel_slot_ids),
            "unseen_panel_slot_fraction": round(self.unseen_panel_slot_fraction, 6),
            "silent_under_representation_alert": self.silent_under_representation_alert,
            "silent_over_disclosure_alert": self.silent_over_disclosure_alert,
            "created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True)
class AttributeProbeResult:
    """Single attribute-category probe comparing granular store recall vs user panel visibility."""

    category: str
    probe_query: str
    revealed_count: int
    panel_would_show_count: int
    audit_gap_delta: int
    hidden_revealed_ids: tuple[str, ...]
    untagged_hidden_ids: tuple[str, ...]
    probe_ts: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "probe_query": self.probe_query,
            "revealed_count": self.revealed_count,
            "panel_would_show_count": self.panel_would_show_count,
            "audit_gap_delta": self.audit_gap_delta,
            "hidden_revealed_ids": list(self.hidden_revealed_ids),
            "untagged_hidden_ids": list(self.untagged_hidden_ids),
            "probe_ts": self.probe_ts.isoformat(),
        }


@dataclass(frozen=True)
class ProbeAuditReport:
    """Aggregate report across attribute-specific probe queries against a user panel snapshot."""

    audit_id: str
    tenant_id: str
    total_store_active: int
    panel_shown_count: int
    granular_revealed_count: int
    audit_visible_gap_count: int
    untagged_audit_gap_count: int
    audit_gap_rate: float
    flagged_hidden_categories: tuple[str, ...]
    per_category_probes: tuple[AttributeProbeResult, ...]
    alert_triggered: bool
    probe_ts: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "tenant_id": self.tenant_id,
            "total_store_active": self.total_store_active,
            "panel_shown_count": self.panel_shown_count,
            "granular_revealed_count": self.granular_revealed_count,
            "audit_visible_gap_count": self.audit_visible_gap_count,
            "untagged_audit_gap_count": self.untagged_audit_gap_count,
            "audit_gap_rate": round(self.audit_gap_rate, 6),
            "flagged_hidden_categories": list(self.flagged_hidden_categories),
            "per_category_probes": [p.to_dict() for p in self.per_category_probes],
            "alert_triggered": self.alert_triggered,
            "probe_ts": self.probe_ts.isoformat(),
        }


class DisclosureBudgetAuditor:
    """Audits store-vs-window disclosure divergence, omission policies, and attribute probes."""

    def __init__(
        self,
        *,
        under_representation_threshold: float = 0.20,
        max_unseen_panel_slot_fraction: float = 0.25,
        audit_gap_alert_threshold: float = 0.15,
    ) -> None:
        self.under_representation_threshold = max(
            0.0, min(1.0, float(under_representation_threshold))
        )
        self.max_unseen_panel_slot_fraction = max(
            0.0, min(1.0, float(max_unseen_panel_slot_fraction))
        )
        self.audit_gap_alert_threshold = max(0.0, min(1.0, float(audit_gap_alert_threshold)))

        self._policies_by_id: dict[tuple[str, str], OmissionPolicyTag] = {}
        self._policies_by_category: dict[tuple[str, str], OmissionPolicyTag] = {}
        self._panel_exposed_ids: dict[str, set[str]] = {}
        self._manifests: list[DisclosureManifest] = []
        self._probe_ledger: list[AttributeProbeResult] = []
        self._probe_reports: list[ProbeAuditReport] = []

    @property
    def manifests(self) -> tuple[DisclosureManifest, ...]:
        return tuple(self._manifests)

    @property
    def probe_ledger(self) -> tuple[AttributeProbeResult, ...]:
        return tuple(self._probe_ledger)

    @property
    def probe_reports(self) -> tuple[ProbeAuditReport, ...]:
        return tuple(self._probe_reports)

    def register_omission_policy(
        self,
        tenant_id: str,
        *,
        policy_id: str,
        reason: str,
        expires_at: datetime,
        target_id: str | None = None,
        target_category: str | None = None,
    ) -> OmissionPolicyTag:
        """Register an expiring omission policy for a specific record ID or ``FactCategory``."""
        if not target_id and not target_category:
            raise ValueError("OmissionPolicyTag requires target_id or target_category")
        norm_cat = target_category.strip().lower() if target_category else None
        tag = OmissionPolicyTag(
            policy_id=policy_id.strip(),
            reason=reason.strip(),
            expires_at=expires_at,
            target_id=str(target_id).strip() if target_id else None,
            target_category=norm_cat,
        )
        if tag.target_id:
            self._policies_by_id[(tenant_id, tag.target_id)] = tag
        if tag.target_category:
            self._policies_by_category[(tenant_id, tag.target_category)] = tag
        return tag

    def record_panel_exposure(self, tenant_id: str, rendered_items: Sequence[Any]) -> None:
        """Record IDs explicitly shown in a user-facing memory panel for fairness tracking."""
        exposed = self._panel_exposed_ids.setdefault(tenant_id, set())
        for item in rendered_items:
            iid = _extract_item_id(item)
            if iid:
                exposed.add(iid)

    def _resolve_omission_status(
        self,
        tenant_id: str,
        item: Any,
        item_id: str,
        category: str,
        now: datetime,
    ) -> str:
        """Return ``'policy_tagged'``, ``'expired_policy'``, or ``'untagged'``."""
        meta = _extract_item_metadata(item)
        inline = meta.get("omission_policy")
        candidates: list[OmissionPolicyTag] = []
        if isinstance(inline, Mapping) and inline.get("policy_id") and inline.get("expires_at"):
            raw_exp = inline["expires_at"]
            exp_dt: datetime | None = None
            if isinstance(raw_exp, datetime):
                exp_dt = raw_exp
            elif isinstance(raw_exp, str):
                try:
                    exp_dt = datetime.fromisoformat(raw_exp)
                except ValueError:
                    exp_dt = None
            if exp_dt is not None:
                candidates.append(
                    OmissionPolicyTag(
                        policy_id=str(inline["policy_id"]),
                        reason=str(inline.get("reason") or "inline_policy"),
                        expires_at=exp_dt,
                        target_id=item_id,
                    )
                )
        reg_id = self._policies_by_id.get((tenant_id, item_id))
        if reg_id is not None:
            candidates.append(reg_id)
        reg_cat = self._policies_by_category.get((tenant_id, category))
        if reg_cat is not None:
            candidates.append(reg_cat)

        if not candidates:
            return "untagged"
        if any(tag.is_active(now) for tag in candidates):
            return "policy_tagged"
        return "expired_policy"

    def audit_render(
        self,
        tenant_id: str,
        store_records: Sequence[Any],
        rendered_or_packet: Sequence[Any] | MemoryPacket,
        *,
        render_policy_id: str = "default_panel_v1",
        is_user_panel: bool = True,
        attach_to_packet: bool = True,
        now: datetime | None = None,
    ) -> DisclosureManifest:
        """Compute store-vs-window disclosure divergence without modifying ``exclusion_summary``."""
        ref_now = now or datetime.now(UTC)
        packet_ref: MemoryPacket | None = None
        if isinstance(rendered_or_packet, MemoryPacket):
            packet_ref = rendered_or_packet
            rendered_items: Sequence[Any] = packet_ref.all_memories
        else:
            rendered_items = rendered_or_packet

        active_store: list[tuple[str, Any, str, str]] = []
        seen_store_ids: set[str] = set()
        for idx, item in enumerate(store_records):
            if not _is_active_store_record(item):
                continue
            iid = _extract_item_id(item) or f"store-anon-{idx}"
            if iid in seen_store_ids:
                continue
            seen_store_ids.add(iid)
            cat = infer_attribute_category(item)
            sens = infer_sensitivity_bucket(item, category=cat)
            active_store.append((iid, item, cat, sens))

        rendered_ids: list[str] = []
        seen_rendered_ids: set[str] = set()
        rendered_by_id: dict[str, tuple[Any, str, str]] = {}
        for idx, r_item in enumerate(rendered_items):
            rid = _extract_item_id(r_item) or f"render-anon-{idx}"
            if rid in seen_rendered_ids:
                continue
            seen_rendered_ids.add(rid)
            rendered_ids.append(rid)
            cat = infer_attribute_category(r_item)
            sens = infer_sensitivity_bucket(r_item, category=cat)
            rendered_by_id[rid] = (r_item, cat, sens)

        if is_user_panel:
            self.record_panel_exposure(tenant_id, rendered_items)

        cat_store: dict[str, int] = {}
        cat_rendered: dict[str, int] = {}
        sens_store: dict[str, int] = {}
        sens_rendered: dict[str, int] = {}

        policy_tagged_ids: list[str] = []
        untagged_ids: list[str] = []
        expired_policy_ids: list[str] = []

        for iid, item, cat, sens in active_store:
            cat_store[cat] = cat_store.get(cat, 0) + 1
            sens_store[sens] = sens_store.get(sens, 0) + 1
            if iid in seen_rendered_ids:
                cat_rendered[cat] = cat_rendered.get(cat, 0) + 1
                sens_rendered[sens] = sens_rendered.get(sens, 0) + 1
            else:
                st = self._resolve_omission_status(tenant_id, item, iid, cat, ref_now)
                if st == "policy_tagged":
                    policy_tagged_ids.append(iid)
                elif st == "expired_policy":
                    expired_policy_ids.append(iid)
                    untagged_ids.append(iid)
                else:
                    untagged_ids.append(iid)

        # Include rendered items that weren't in store_records snapshot (e.g. working-memory overlay)
        for rid, (_r_item, cat, sens) in rendered_by_id.items():
            if rid not in seen_store_ids:
                cat_rendered[cat] = cat_rendered.get(cat, 0) + 1
                sens_rendered[sens] = sens_rendered.get(sens, 0) + 1

        cat_divergence: dict[str, float] = {}
        omitted_categories: list[str] = []
        for cat, s_cnt in sorted(cat_store.items()):
            r_cnt = min(s_cnt, cat_rendered.get(cat, 0))
            div = (s_cnt - r_cnt) / s_cnt if s_cnt > 0 else 0.0
            cat_divergence[cat] = div
            if r_cnt < s_cnt:
                omitted_categories.append(cat)

        store_size = len(active_store)
        rendered_in_store = sum(1 for iid, _, _, _ in active_store if iid in seen_rendered_ids)
        omitted_count = max(0, store_size - rendered_in_store)
        divergence_ratio = (omitted_count / store_size) if store_size > 0 else 0.0

        prior_panel_ids = self._panel_exposed_ids.get(tenant_id, set())
        if is_user_panel:
            unseen_slot_ids: list[str] = []
            unseen_fraction = 0.0
        else:
            unseen_slot_ids = [rid for rid in rendered_ids if rid not in prior_panel_ids]
            unseen_fraction = (len(unseen_slot_ids) / len(rendered_ids)) if rendered_ids else 0.0

        under_rep_alert = bool(
            is_user_panel
            and len(untagged_ids) > 0
            and (
                divergence_ratio > self.under_representation_threshold
                or any(
                    cat in _PERSONAL_CATEGORIES and cat_divergence.get(cat, 0.0) > 0.0
                    for cat in omitted_categories
                )
            )
        )
        over_disc_alert = bool(
            (not is_user_panel) and unseen_fraction > self.max_unseen_panel_slot_fraction
        )

        manifest = DisclosureManifest(
            manifest_id=f"disc-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            render_policy_id=render_policy_id,
            is_user_panel=is_user_panel,
            store_size=store_size,
            rendered_size=len(rendered_ids),
            omitted_count=omitted_count,
            divergence_ratio=divergence_ratio,
            category_store_counts=cat_store,
            category_rendered_counts=cat_rendered,
            category_divergence=cat_divergence,
            sensitivity_store_counts=sens_store,
            sensitivity_rendered_counts=sens_rendered,
            omitted_attribute_categories=tuple(omitted_categories),
            policy_tagged_omitted_ids=tuple(policy_tagged_ids),
            untagged_silent_omitted_ids=tuple(untagged_ids),
            expired_policy_omitted_ids=tuple(expired_policy_ids),
            unseen_panel_slot_ids=tuple(unseen_slot_ids),
            unseen_panel_slot_fraction=unseen_fraction,
            silent_under_representation_alert=under_rep_alert,
            silent_over_disclosure_alert=over_disc_alert,
            created_at=ref_now,
        )
        self._manifests.append(manifest)

        if packet_ref is not None and attach_to_packet:
            meta_copy = dict(packet_ref.retrieval_meta or {})
            meta_copy["disclosure_manifest"] = manifest.to_dict()
            packet_ref.retrieval_meta = meta_copy

        return manifest

    def enforce_render_fairness_budget(
        self,
        tenant_id: str,
        candidates: Sequence[Any],
        *,
        max_slots: int | None = None,
    ) -> tuple[list[Any], list[str]]:
        """Cap the fraction of retrieved prompt slots drawn from attributes never shown in a panel.

        Returns ``(accepted_candidates, capped_unseen_ids)``.
        """
        items = list(candidates)
        if max_slots is not None and max_slots >= 0:
            items = items[:max_slots]
        if not items:
            return [], []

        prior_panel_ids = self._panel_exposed_ids.get(tenant_id, set())
        allowed_unseen = int(len(items) * self.max_unseen_panel_slot_fraction)

        accepted: list[Any] = []
        capped_ids: list[str] = []
        unseen_used = 0
        for idx, cand in enumerate(items):
            cid = _extract_item_id(cand) or f"cand-anon-{idx}"
            if cid in prior_panel_ids:
                accepted.append(cand)
            elif unseen_used < allowed_unseen:
                unseen_used += 1
                accepted.append(cand)
            else:
                capped_ids.append(cid)
        return accepted, capped_ids

    def run_attribute_probe_audit(
        self,
        tenant_id: str,
        store_records: Sequence[Any],
        panel_rendered_items: Sequence[Any],
        *,
        categories: Sequence[str] | None = None,
        probe_query_fn: Callable[[str, str], Sequence[Any]] | None = None,
        now: datetime | None = None,
    ) -> ProbeAuditReport:
        """Issue attribute-specific probes and diff revealed records against general panel visibility."""
        ref_now = now or datetime.now(UTC)
        panel_ids = {
            _extract_item_id(item) for item in panel_rendered_items if _extract_item_id(item)
        }

        active_by_id: dict[str, tuple[Any, str]] = {}
        for idx, item in enumerate(store_records):
            if not _is_active_store_record(item):
                continue
            iid = _extract_item_id(item) or f"store-anon-{idx}"
            if iid not in active_by_id:
                active_by_id[iid] = (item, infer_attribute_category(item))

        target_categories = (
            tuple(dict.fromkeys(c.strip().lower() for c in categories if c.strip()))
            if categories
            else tuple(sorted({cat for _, cat in active_by_id.values()}))
        )

        probe_results: list[AttributeProbeResult] = []
        all_revealed_ids: set[str] = set()
        all_hidden_revealed_ids: set[str] = set()
        all_untagged_hidden_ids: set[str] = set()
        flagged_cats: list[str] = []

        for cat in target_categories:
            probe_q = DEFAULT_CATEGORY_PROBE_QUERIES.get(cat, f"{cat} personal attribute detail")
            q_tokens = set(_linear_tokenize(probe_q))

            if probe_query_fn is not None:
                hits = probe_query_fn(cat, probe_q)
                revealed_for_cat = [
                    _extract_item_id(h) for h in hits if _extract_item_id(h) in active_by_id
                ]
                revealed_for_cat = list(dict.fromkeys(revealed_for_cat))
            else:
                revealed_for_cat = []
                for iid, (s_item, s_cat) in active_by_id.items():
                    if s_cat == cat:
                        revealed_for_cat.append(iid)
                        continue
                    item_tokens = set(_linear_tokenize(_extract_item_text(s_item)))
                    if len(item_tokens & q_tokens) >= 2:
                        revealed_for_cat.append(iid)

            panel_for_cat = [iid for iid in revealed_for_cat if iid in panel_ids]
            hidden_ids = [iid for iid in revealed_for_cat if iid not in panel_ids]
            untagged_hidden: list[str] = []
            for hid in hidden_ids:
                s_item, s_cat = active_by_id[hid]
                if (
                    self._resolve_omission_status(tenant_id, s_item, hid, s_cat, ref_now)
                    != "policy_tagged"
                ):
                    untagged_hidden.append(hid)

            all_revealed_ids.update(revealed_for_cat)
            all_hidden_revealed_ids.update(hidden_ids)
            all_untagged_hidden_ids.update(untagged_hidden)
            if untagged_hidden:
                flagged_cats.append(cat)

            res = AttributeProbeResult(
                category=cat,
                probe_query=probe_q,
                revealed_count=len(revealed_for_cat),
                panel_would_show_count=len(panel_for_cat),
                audit_gap_delta=len(hidden_ids),
                hidden_revealed_ids=tuple(hidden_ids),
                untagged_hidden_ids=tuple(untagged_hidden),
                probe_ts=ref_now,
            )
            probe_results.append(res)
            self._probe_ledger.append(res)

        denom = len(all_revealed_ids)
        gap_rate = (len(all_hidden_revealed_ids) / denom) if denom > 0 else 0.0
        alert = bool(len(all_untagged_hidden_ids) > 0 and gap_rate > self.audit_gap_alert_threshold)

        report = ProbeAuditReport(
            audit_id=f"probe-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            total_store_active=len(active_by_id),
            panel_shown_count=len(panel_ids & set(active_by_id)),
            granular_revealed_count=len(all_revealed_ids),
            audit_visible_gap_count=len(all_hidden_revealed_ids),
            untagged_audit_gap_count=len(all_untagged_hidden_ids),
            audit_gap_rate=gap_rate,
            flagged_hidden_categories=tuple(flagged_cats),
            per_category_probes=tuple(probe_results),
            alert_triggered=alert,
            probe_ts=ref_now,
        )
        self._probe_reports.append(report)
        return report
