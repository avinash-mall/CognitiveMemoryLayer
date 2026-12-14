"""Memory write ledger with bounded O(1) deletion-regrowth detection and governance audit.

Tracks SHA-256 digests of forgotten/deleted/archived memories alongside write diffs
and retrieval-time governance attestations:
- Detects and quarantines accidental template/sync re-ingestion of deleted memories
  at `WriteGate` time in O(1) memory without extra database queries.
- Permits deliberate restoration only when explicit `write_intent` (`restore` /
  `deliberate_revert`) is supplied, logging an auditable ledger entry.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_EXPLICIT_RESTORE_INTENTS: frozenset[str] = frozenset(
    {"restore", "deliberate_revert", "explicit_readd"}
)


def compute_content_digest(text: str, *, namespace: str = "") -> str:
    """Compute canonical SHA-256 hex digest over whitespace-normalized text and namespace."""
    normalized_text = " ".join((text or "").strip().lower().split())
    ns = (namespace or "").strip().lower()
    payload = f"{ns}|{normalized_text}" if ns else normalized_text
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class WriteLedgerEntry:
    """Append-only memory mutation or regrowth quarantine event."""

    entry_id: str
    tenant_id: str
    op: str
    content_digest: str
    memory_id: str | None
    source: str
    rationale: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    diff_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "tenant_id": self.tenant_id,
            "op": self.op,
            "content_digest": self.content_digest,
            "memory_id": self.memory_id,
            "source": self.source,
            "rationale": self.rationale,
            "timestamp": self.timestamp.isoformat(),
            "diff_summary": dict(self.diff_summary),
        }


@dataclass(frozen=True)
class GovernanceAttestation:
    """Retrieval-time governance record justifying why a memory still governs a task."""

    attestation_id: str
    tenant_id: str
    memory_id: str
    retrieved_at: datetime
    task_context: str
    governing_reason: str | None = None
    staleness_flag: bool = False

    @property
    def is_justified(self) -> bool:
        return (
            bool(self.governing_reason and self.governing_reason.strip())
            and not self.staleness_flag
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "attestation_id": self.attestation_id,
            "tenant_id": self.tenant_id,
            "memory_id": self.memory_id,
            "retrieved_at": self.retrieved_at.isoformat(),
            "task_context": self.task_context,
            "governing_reason": self.governing_reason,
            "staleness_flag": self.staleness_flag,
            "is_justified": self.is_justified,
        }


@dataclass(frozen=True)
class RegrowthCheckVerdict:
    """O(1) write-time deletion-regrowth evaluation outcome."""

    is_regrowth: bool
    action: str
    content_digest: str
    prior_deleted_memory_id: str | None = None
    deleted_at: str | None = None
    reason: str = ""


class WriteRegrowthLedger:
    """Bounded SHA-256 write/deletion ledger detecting template/sync regrowth in O(1)."""

    def __init__(
        self,
        *,
        max_deleted_digests: int = 8192,
        max_entries: int = 8192,
    ) -> None:
        self._max_deleted = max(32, max_deleted_digests)
        self._deleted_by_digest: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._deleted_by_id: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._entries: deque[WriteLedgerEntry] = deque(maxlen=max(32, max_entries))
        self._attestations: deque[GovernanceAttestation] = deque(maxlen=max(32, max_entries))

    @property
    def entries(self) -> list[WriteLedgerEntry]:
        return list(self._entries)

    def _put_bounded(
        self,
        mapping: OrderedDict[tuple[str, str], dict[str, Any]],
        key: tuple[str, str],
        value: dict[str, Any],
    ) -> None:
        if key in mapping:
            mapping.move_to_end(key)
        mapping[key] = value
        while len(mapping) > self._max_deleted:
            mapping.popitem(last=False)

    def record_deletion(
        self,
        tenant_id: str,
        text: str,
        *,
        memory_id: str | None = None,
        namespace: str = "",
        op: str = "delete",
        rationale: str = "active_forgetting",
        source: str = "forgetting_executor",
        now: datetime | None = None,
    ) -> WriteLedgerEntry:
        """Record a deleted or archived memory's SHA-256 digest in O(1)."""
        ts = now or datetime.now(UTC)
        digest = compute_content_digest(text, namespace=namespace)
        meta = {
            "memory_id": str(memory_id) if memory_id is not None else None,
            "content_digest": digest,
            "deleted_at": ts.isoformat(),
            "op": op,
            "rationale": rationale,
            "namespace": namespace,
        }
        self._put_bounded(self._deleted_by_digest, (tenant_id, digest), meta)
        if memory_id is not None:
            self._put_bounded(self._deleted_by_id, (tenant_id, str(memory_id)), meta)

        entry = WriteLedgerEntry(
            entry_id=f"wle-{uuid4().hex[:12]}",
            tenant_id=tenant_id,
            op=op,
            content_digest=digest,
            memory_id=str(memory_id) if memory_id is not None else None,
            source=source,
            rationale=rationale,
            timestamp=ts,
            diff_summary={"removed_chars": len(text or "")},
        )
        self._entries.append(entry)
        return entry

    def check_and_record_write(
        self,
        tenant_id: str,
        text: str,
        *,
        memory_id: str | None = None,
        namespace: str = "",
        write_intent: str = "",
        source: str = "write_gate",
        previous_text: str | None = None,
        now: datetime | None = None,
    ) -> RegrowthCheckVerdict:
        """Check incoming write against forgotten digests in O(1) and append diff entry."""
        ts = now or datetime.now(UTC)
        digest = compute_content_digest(text, namespace=namespace)
        norm_intent = (write_intent or "").strip().lower()

        tombstone = self._deleted_by_digest.get((tenant_id, digest))
        if tombstone is None and memory_id is not None:
            tombstone = self._deleted_by_id.get((tenant_id, str(memory_id)))

        if tombstone is not None:
            prior_id = tombstone.get("memory_id")
            del_at = tombstone.get("deleted_at")
            if norm_intent in _EXPLICIT_RESTORE_INTENTS:
                self._deleted_by_digest.pop((tenant_id, digest), None)
                if prior_id is not None:
                    self._deleted_by_id.pop((tenant_id, str(prior_id)), None)
                if memory_id is not None:
                    self._deleted_by_id.pop((tenant_id, str(memory_id)), None)
                self._entries.append(
                    WriteLedgerEntry(
                        entry_id=f"wle-{uuid4().hex[:12]}",
                        tenant_id=tenant_id,
                        op="explicit_restore",
                        content_digest=digest,
                        memory_id=str(memory_id) if memory_id is not None else prior_id,
                        source=source,
                        rationale=f"Explicit restore via write_intent={norm_intent}",
                        timestamp=ts,
                        diff_summary={"restored_from_deleted_at": del_at},
                    )
                )
                return RegrowthCheckVerdict(
                    is_regrowth=True,
                    action="allow_explicit_restore",
                    content_digest=digest,
                    prior_deleted_memory_id=prior_id,
                    deleted_at=del_at,
                    reason=f"Explicit restoration permitted ({norm_intent})",
                )

            reason = (
                f"Quarantined deletion regrowth matching forgotten record "
                f"{prior_id or digest[:12]} (deleted_at={del_at})"
            )
            self._entries.append(
                WriteLedgerEntry(
                    entry_id=f"wle-{uuid4().hex[:12]}",
                    tenant_id=tenant_id,
                    op="regrowth_quarantined",
                    content_digest=digest,
                    memory_id=str(memory_id) if memory_id is not None else prior_id,
                    source=source,
                    rationale=reason,
                    timestamp=ts,
                    diff_summary={"blocked_regrowth_of": prior_id},
                )
            )
            return RegrowthCheckVerdict(
                is_regrowth=True,
                action="quarantine_regrowth",
                content_digest=digest,
                prior_deleted_memory_id=prior_id,
                deleted_at=del_at,
                reason=reason,
            )

        diff: dict[str, Any] = {"new_chars": len(text or "")}
        if previous_text is not None:
            diff["previous_digest"] = compute_content_digest(previous_text, namespace=namespace)
            diff["char_delta"] = len(text or "") - len(previous_text)

        self._entries.append(
            WriteLedgerEntry(
                entry_id=f"wle-{uuid4().hex[:12]}",
                tenant_id=tenant_id,
                op="write",
                content_digest=digest,
                memory_id=str(memory_id) if memory_id is not None else None,
                source=source,
                rationale=norm_intent or "standard_write",
                timestamp=ts,
                diff_summary=diff,
            )
        )
        return RegrowthCheckVerdict(
            is_regrowth=False,
            action="allow",
            content_digest=digest,
            reason="clean_write",
        )

    def record_governance_attestation(
        self,
        tenant_id: str,
        memory_id: str,
        *,
        task_context: str,
        governing_reason: str | None = None,
        staleness_flag: bool = False,
        now: datetime | None = None,
    ) -> GovernanceAttestation:
        """Record retrieval-time governance attestation for weekly authority auditing."""
        att = GovernanceAttestation(
            attestation_id=f"gov-{uuid4().hex[:10]}",
            tenant_id=tenant_id,
            memory_id=str(memory_id),
            retrieved_at=now or datetime.now(UTC),
            task_context=task_context,
            governing_reason=governing_reason,
            staleness_flag=staleness_flag,
        )
        self._attestations.append(att)
        return att

    def audit_live_store(
        self,
        tenant_id: str,
        live_records: Sequence[Any],
    ) -> dict[str, Any]:
        """Diff forgotten-digest ledger against live store records and audit governance authority."""
        regrown_records: list[dict[str, Any]] = []
        for item in live_records:
            rec = getattr(item, "record", item)
            rec_id = str(getattr(rec, "id", "") or "")
            text = str(getattr(rec, "text", "") or "")
            ns = str(getattr(rec, "namespace", "") or "")
            digest = compute_content_digest(text, namespace=ns)
            tomb = self._deleted_by_digest.get((tenant_id, digest)) or (
                self._deleted_by_id.get((tenant_id, rec_id)) if rec_id else None
            )
            if tomb is not None:
                regrown_records.append(
                    {
                        "live_memory_id": rec_id,
                        "prior_deleted_memory_id": tomb.get("memory_id"),
                        "content_digest": digest,
                        "deleted_at": tomb.get("deleted_at"),
                    }
                )

        unjustified_governance = [
            a.to_dict()
            for a in self._attestations
            if a.tenant_id == tenant_id and not a.is_justified
        ]
        quarantined_count = sum(
            1 for e in self._entries if e.tenant_id == tenant_id and e.op == "regrowth_quarantined"
        )
        return {
            "tenant_id": tenant_id,
            "live_inspected": len(live_records),
            "regrown_in_store": regrown_records,
            "regrowth_survival_rate": (
                round(len(regrown_records) / len(live_records), 4) if live_records else 0.0
            ),
            "write_gate_quarantined_count": quarantined_count,
            "unjustified_governing_memories": unjustified_governance,
        }


__all__ = [
    "GovernanceAttestation",
    "RegrowthCheckVerdict",
    "WriteLedgerEntry",
    "WriteRegrowthLedger",
    "compute_content_digest",
]
