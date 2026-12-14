"""Unit tests for CML v3.4+ Wave 2 Frontier implementations (Items 12..22)."""

from __future__ import annotations

from src.consolidation import (
    CANONICAL_STAGE_ORDER,
    LinkProvenanceChain,
    StageLink,
    compute_stage_payload_hash,
)
from src.consolidation.epistemic_fidelity import evaluate_compaction_fidelity

# ---------------------------------------------------------------------------
# Item 12: link-level-provenance-per-stage-authorship-with
# ---------------------------------------------------------------------------


def test_item12_clean_canonical_pipeline_chain_has_zero_disagreements() -> None:
    """Extraction -> clustering -> summarization -> migration with matching hashes & modality emits 0 disagreements."""
    assert CANONICAL_STAGE_ORDER == ("extraction", "clustering", "summarization", "migration")

    raw_ep = "Prod deploys must never bypass staging canary checks."
    clustered = "Prod deploys must never bypass staging canary checks."
    summary = "Production deploys are prohibited from bypassing staging canary checks."
    migrated = "Production deploys are prohibited from bypassing staging canary checks."

    chain = LinkProvenanceChain(record_id="rec-12a")
    chain.record_stage(
        stage_name="extraction",
        stage_version="ext-v1",
        input_texts=raw_ep,
        output_texts=raw_ep,
        author_agent="hippocampal-encoder",
        session_id="sess-1",
    )
    chain.record_stage(
        stage_name="clustering",
        stage_version="clu-v1",
        input_texts=raw_ep,
        output_texts=clustered,
        author_agent="cluster-worker",
        session_id="sess-1",
    )
    chain.record_stage(
        stage_name="summarization",
        stage_version="sum-v2",
        input_texts=clustered,
        output_texts=summary,
        author_agent="micro-sleep",
        session_id="sess-1",
    )
    chain.record_stage(
        stage_name="migration",
        stage_version="mig-v1",
        input_texts=summary,
        output_texts=migrated,
        author_agent="neocortical-migrator",
        session_id="sess-1",
    )

    assert len(chain.links) == 4
    assert chain.detect_disagreements() == []
    assert chain.total_confidence_discount() == 0.0
    assert chain.apply_confidence_discount(0.88) == 0.88
    assert chain.needs_micro_sleep_reconsolidation() is False


def test_item12_detects_broken_hash_handoff_and_modality_contradiction() -> None:
    """Mutated inter-stage input hash plus softening a prohibition triggers reconsolidation & discount."""
    chain = LinkProvenanceChain(record_id="rec-12b")
    src = "Hold all schema migrations until audit sign-off."
    mutated_input = "Schema migrations were discussed during weekly planning."
    softened_output = "Schema migrations may proceed this sprint."

    chain.record_stage(
        stage_name="clustering",
        stage_version="v1",
        input_texts=src,
        output_texts=src,
        decision="preserve_verbatim",
    )
    chain.record_stage(
        stage_name="summarization",
        stage_version="v2",
        input_texts=mutated_input,
        output_texts=softened_output,
        decision="compress",
    )

    disagreements = chain.detect_disagreements()
    assert len(disagreements) == 1
    d = disagreements[0]
    assert d.upstream_stage == "clustering"
    assert d.downstream_stage == "summarization"
    assert "broken_hash_handoff" in d.disagreement_types
    assert "modality_contradiction" in d.disagreement_types
    assert "decision_reversal" in d.disagreement_types
    assert chain.needs_micro_sleep_reconsolidation() is True
    assert chain.apply_confidence_discount(0.80) < 0.80


def test_item12_cross_session_revision_and_reconciled_roundtrip() -> None:
    """Unreconciled cross-session revision flags disagreement; reconciled=True suppresses after review."""
    txt = "Service timeout budget is 250ms."
    chain = LinkProvenanceChain(record_id="rec-12c")
    chain.record_stage(
        stage_name="migration",
        stage_version="v1",
        input_texts=txt,
        output_texts=txt,
        session_id="writer-sess-A",
    )
    chain.record_stage(
        stage_name="revision",
        stage_version="agm-v1",
        input_texts=txt,
        output_texts="Service timeout budget is 500ms.",
        session_id="reviser-sess-B",
        decision="revise",
    )

    meta = chain.to_lineage_metadata()
    restored = LinkProvenanceChain.from_lineage_metadata(meta)
    disagreements = restored.detect_disagreements()
    assert len(disagreements) == 1
    assert "unreconciled_cross_session_revision" in disagreements[0].disagreement_types

    # Once explicitly reconciled, disagreement clears
    reconciled_chain = LinkProvenanceChain(
        record_id="rec-12c",
        links=[
            chain.links[0],
            StageLink.from_texts(
                stage_name="revision",
                stage_version="agm-v1",
                input_texts=txt,
                output_texts="Service timeout budget is 500ms.",
                session_id="reviser-sess-B",
                decision="revise",
                reconciled=True,
            ),
        ],
    )
    assert reconciled_chain.detect_disagreements() == []


def test_item12_evaluate_compaction_fidelity_stage_link_integration() -> None:
    """evaluate_compaction_fidelity attaches stage_links/link_disagreements only when requested."""
    src = ["Never expose internal admin ports externally."]
    bad_tgt = "Internal admin ports are documented in the network guide."

    # Default hot path omits stage_links for compactness
    baseline = evaluate_compaction_fidelity(src, bad_tgt)
    assert "stage_links" not in baseline["compaction_lineage"]

    # With stage provenance enabled and mismatched upstream hash, lineage captures disagreement
    upstream = StageLink(
        stage_name="clustering",
        stage_version="clu-1.0",
        input_hash=compute_stage_payload_hash(src),
        output_hash="deadbeef00000000",  # deliberately mismatched handoff hash
        input_modality="prohibition",
        output_modality="prohibition",
    )
    with_links = evaluate_compaction_fidelity(
        src,
        bad_tgt,
        stage_name="summarization",
        stage_version="sum-1.2",
        prior_stage_links=[upstream.to_dict()],
        author_agent="sleep-worker",
        session_id="sess-99",
    )
    lineage = with_links["compaction_lineage"]
    assert len(lineage["stage_links"]) == 2
    assert len(lineage["link_disagreements"]) == 1
    assert lineage["needs_reconsolidation"] is True
    assert with_links["confidence_ceiling"] < baseline["confidence_ceiling"]
