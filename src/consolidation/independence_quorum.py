"""Independence-Gated Quorum: detect shared-context consensus as one effective vote.

Constructs an ancestry overlap graph across:
1. `compaction_lineage.source_ids` (shared compacted source episodes/artifacts),
2. `witness_lineage_id` (shared actor/witness derivation lineage),
3. `source_session_id` (shared conversational/agent session origin), and
4. Shared stale verdict-instrument configurations `(instrument_id, config_table_version)`.

Connected components in the ancestry graph collapse into 1 effective independent
vote (`effective_independent_votes`), preventing echo-corroboration where N copies
of one compacted summary masquerade as N-way multi-agent consensus.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _clean_str_tuple(values: Any) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return ()
    seen: list[str] = []
    for item in values:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.append(s)
    return tuple(seen)


@dataclass(frozen=True)
class QuorumVoterEvidence:
    """Normalized provenance and instrument metadata for a single quorum voter/witness."""

    voter_id: str
    source_ids: tuple[str, ...] = ()
    witness_lineage_id: str = ""
    source_session_id: str = ""
    instrument_id: str = ""
    config_table_version: int | None = None
    confidence: float = 0.8
    verdict: str = "approve"

    @classmethod
    def from_item(cls, item: Any, *, fallback_idx: int = 0) -> QuorumVoterEvidence:
        """Extract `QuorumVoterEvidence` from a `MemoryRecord`, `RetrievedMemory`, or dict."""
        if isinstance(item, cls):
            return item

        rec = getattr(item, "record", item)
        if isinstance(rec, Mapping):
            raw_meta = rec.get("metadata")
            meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
            voter_id = str(rec.get("voter_id") or rec.get("id") or f"voter-{fallback_idx}").strip()
            lineage_obj = rec.get("compaction_lineage") or meta.get("compaction_lineage")
            lineage_sources = (
                lineage_obj.get("source_ids") if isinstance(lineage_obj, Mapping) else None
            )
            raw_sources = (
                rec.get("source_ids")
                or lineage_sources
                or meta.get("source_ids")
                or rec.get("evidence_ids")
                or meta.get("evidence_ids")
                or ()
            )
            witness_lin = str(
                rec.get("witness_lineage_id")
                or meta.get("witness_lineage_id")
                or meta.get("actor_lineage")
                or ""
            ).strip()
            sess_id = str(
                rec.get("source_session_id") or meta.get("source_session_id") or ""
            ).strip()
            inst_id = str(rec.get("instrument_id") or meta.get("instrument_id") or "").strip()
            raw_cfg_ver = (
                rec.get("config_table_version")
                if rec.get("config_table_version") is not None
                else meta.get("config_table_version")
            )
            cfg_ver = int(raw_cfg_ver) if isinstance(raw_cfg_ver, int) else None
            conf = float(rec.get("confidence", meta.get("confidence", 0.8)))
            verdict = str(rec.get("verdict") or meta.get("verdict") or "approve").strip().lower()
            return cls(
                voter_id=voter_id,
                source_ids=_clean_str_tuple(raw_sources),
                witness_lineage_id=witness_lin,
                source_session_id=sess_id,
                instrument_id=inst_id,
                config_table_version=cfg_ver,
                confidence=conf,
                verdict=verdict,
            )

        raw_meta_attr = getattr(rec, "metadata", None)
        meta_attr: Mapping[str, Any] = raw_meta_attr if isinstance(raw_meta_attr, Mapping) else {}
        lineage_attr = meta_attr.get("compaction_lineage")
        l_sources = lineage_attr.get("source_ids") if isinstance(lineage_attr, Mapping) else None
        raw_sources = (
            l_sources
            or meta_attr.get("source_ids")
            or getattr(rec, "evidence_refs", None)
            or meta_attr.get("evidence_ids")
            or ()
        )
        raw_cfg_ver = meta_attr.get("config_table_version")
        return cls(
            voter_id=str(getattr(rec, "id", None) or f"voter-{fallback_idx}"),
            source_ids=_clean_str_tuple(raw_sources),
            witness_lineage_id=str(
                meta_attr.get("witness_lineage_id") or meta_attr.get("actor_lineage") or ""
            ).strip(),
            source_session_id=str(
                getattr(rec, "source_session_id", None) or meta_attr.get("source_session_id") or ""
            ).strip(),
            instrument_id=str(meta_attr.get("instrument_id") or "").strip(),
            config_table_version=int(raw_cfg_ver) if isinstance(raw_cfg_ver, int) else None,
            confidence=float(getattr(rec, "confidence", 0.8)),
            verdict=str(meta_attr.get("verdict") or "approve").strip().lower(),
        )


@dataclass(frozen=True)
class IndependentQuorumResult:
    """Connected-component quorum evaluation separating independent vs shared-ancestry votes."""

    raw_vote_count: int
    effective_independent_votes: int
    required_quorum: int
    quorum_met: bool
    single_source_consensus: bool
    correlated_consensus_warning: bool
    reground_needed: bool
    max_pairwise_source_overlap: float
    independent_components: tuple[tuple[str, ...], ...]
    stale_instrument_voters: tuple[str, ...]
    adjudicated_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_vote_count": self.raw_vote_count,
            "effective_independent_votes": self.effective_independent_votes,
            "required_quorum": self.required_quorum,
            "quorum_met": self.quorum_met,
            "single_source_consensus": self.single_source_consensus,
            "correlated_consensus_warning": self.correlated_consensus_warning,
            "reground_needed": self.reground_needed,
            "max_pairwise_source_overlap": round(self.max_pairwise_source_overlap, 4),
            "independent_components": [list(comp) for comp in self.independent_components],
            "stale_instrument_voters": list(self.stale_instrument_voters),
            "adjudicated_confidence": round(self.adjudicated_confidence, 4),
        }


def compute_independent_quorum(
    voters: Sequence[Any],
    *,
    required_quorum: int = 2,
    source_overlap_threshold: float = 0.25,
    current_config_version: int | None = None,
    max_config_staleness: int = 2,
) -> IndependentQuorumResult:
    """Compute true independent-component quorum votes across shared ancestry edges."""
    req = max(1, int(required_quorum))
    ov_thresh = max(0.01, min(1.0, float(source_overlap_threshold)))
    normalized = [
        QuorumVoterEvidence.from_item(v, fallback_idx=idx) for idx, v in enumerate(voters)
    ]
    n = len(normalized)
    if n == 0:
        return IndependentQuorumResult(
            raw_vote_count=0,
            effective_independent_votes=0,
            required_quorum=req,
            quorum_met=False,
            single_source_consensus=False,
            correlated_consensus_warning=False,
            reground_needed=False,
            max_pairwise_source_overlap=0.0,
            independent_components=(),
            stale_instrument_voters=(),
            adjudicated_confidence=0.0,
        )

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    source_sets = [set(v.source_ids) for v in normalized]
    stale_voters: list[str] = []
    is_stale = [False] * n
    if current_config_version is not None:
        max_lag = max(0, int(max_config_staleness))
        for idx, v in enumerate(normalized):
            if (
                v.config_table_version is not None
                and (int(current_config_version) - v.config_table_version) > max_lag
            ):
                is_stale[idx] = True
                stale_voters.append(v.voter_id)

    max_overlap = 0.0
    for i in range(n):
        vi = normalized[i]
        si = source_sets[i]
        for j in range(i + 1, n):
            vj = normalized[j]
            sj = source_sets[j]
            linked = False

            # 1. Shared compaction_lineage.source_ids overlap
            if si and sj:
                shared = len(si & sj)
                if shared > 0:
                    containment = shared / float(min(len(si), len(sj)))
                    if containment > max_overlap:
                        max_overlap = containment
                    if containment >= ov_thresh:
                        linked = True

            # 2. Shared witness_lineage_id
            if (
                not linked
                and vi.witness_lineage_id
                and vj.witness_lineage_id
                and vi.witness_lineage_id.lower() == vj.witness_lineage_id.lower()
            ):
                linked = True

            # 3. Shared source_session_id
            if (
                not linked
                and vi.source_session_id
                and vj.source_session_id
                and vi.source_session_id == vj.source_session_id
            ):
                linked = True

            # 4. Agreement via shared stale instrument config
            if (
                not linked
                and vi.instrument_id
                and vj.instrument_id
                and vi.instrument_id.lower() == vj.instrument_id.lower()
                and (is_stale[i] or is_stale[j])
            ):
                linked = True

            if linked:
                _union(i, j)

    comp_map: dict[int, list[int]] = {}
    for idx in range(n):
        comp_map.setdefault(_find(idx), []).append(idx)

    components: list[tuple[str, ...]] = []
    comp_confidences: list[float] = []
    for member_indices in comp_map.values():
        components.append(tuple(normalized[m].voter_id for m in member_indices))
        # Each independent component contributes its strongest witness confidence without copy inflation
        best_c = max(normalized[m].confidence for m in member_indices)
        if any(is_stale[m] for m in member_indices) and all(is_stale[m] for m in member_indices):
            best_c *= 0.75
        comp_confidences.append(best_c)

    eff_votes = len(components)
    quorum_met = eff_votes >= req
    single_source = n >= 2 and eff_votes == 1
    correlated = eff_votes < n
    reground = single_source or (correlated and not quorum_met)
    adjudicated_conf = (
        round(sum(comp_confidences) / len(comp_confidences), 4) if comp_confidences else 0.0
    )

    return IndependentQuorumResult(
        raw_vote_count=n,
        effective_independent_votes=eff_votes,
        required_quorum=req,
        quorum_met=quorum_met,
        single_source_consensus=single_source,
        correlated_consensus_warning=correlated,
        reground_needed=reground,
        max_pairwise_source_overlap=max_overlap,
        independent_components=tuple(components),
        stale_instrument_voters=tuple(stale_voters),
        adjudicated_confidence=adjudicated_conf,
    )
