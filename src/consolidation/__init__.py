"""Consolidation: episodic to neocortical migration and summarization."""

__all__ = [
    "BudgetedVerificationScheduler",
    "CausalAnchorRecord",
    "CausalAnchorStore",
    "ConsolidationGenerationFence",
    "ConsolidationReport",
    "ConsolidationRunLease",
    "ConsolidationWorker",
    "CycleLivenessRecord",
    "FreshnessConsolidationDecayer",
    "FreshnessDecayReport",
    "FreshnessScopedQualifier",
    "StaleGenerationReceipt",
    "StalenessReceipt",
    "VerificationCandidate",
    "VerificationReceipt",
    "VerificationSchedulePlan",
    "extract_causal_anchor",
    "extract_resume_tokens",
]


def __getattr__(name: str):
    """Lazy export to avoid import cycles during package initialization."""
    if name in {"ConsolidationReport", "ConsolidationWorker"}:
        from .worker import ConsolidationReport, ConsolidationWorker

        return {
            "ConsolidationReport": ConsolidationReport,
            "ConsolidationWorker": ConsolidationWorker,
        }[name]
    if name in {
        "FreshnessConsolidationDecayer",
        "FreshnessDecayReport",
        "FreshnessScopedQualifier",
        "StalenessReceipt",
    }:
        from .freshness_qualifiers import (
            FreshnessConsolidationDecayer,
            FreshnessDecayReport,
            FreshnessScopedQualifier,
            StalenessReceipt,
        )

        return {
            "FreshnessConsolidationDecayer": FreshnessConsolidationDecayer,
            "FreshnessDecayReport": FreshnessDecayReport,
            "FreshnessScopedQualifier": FreshnessScopedQualifier,
            "StalenessReceipt": StalenessReceipt,
        }[name]
    if name in {
        "CausalAnchorRecord",
        "CausalAnchorStore",
        "extract_causal_anchor",
        "extract_resume_tokens",
    }:
        from .causal_anchors import (
            CausalAnchorRecord,
            CausalAnchorStore,
            extract_causal_anchor,
            extract_resume_tokens,
        )

        return {
            "CausalAnchorRecord": CausalAnchorRecord,
            "CausalAnchorStore": CausalAnchorStore,
            "extract_causal_anchor": extract_causal_anchor,
            "extract_resume_tokens": extract_resume_tokens,
        }[name]
    if name in {
        "BudgetedVerificationScheduler",
        "VerificationCandidate",
        "VerificationReceipt",
        "VerificationSchedulePlan",
    }:
        from .verification_scheduler import (
            BudgetedVerificationScheduler,
            VerificationCandidate,
            VerificationReceipt,
            VerificationSchedulePlan,
        )

        return {
            "BudgetedVerificationScheduler": BudgetedVerificationScheduler,
            "VerificationCandidate": VerificationCandidate,
            "VerificationReceipt": VerificationReceipt,
            "VerificationSchedulePlan": VerificationSchedulePlan,
        }[name]
    if name in {
        "ConsolidationGenerationFence",
        "ConsolidationRunLease",
        "CycleLivenessRecord",
        "StaleGenerationReceipt",
    }:
        from .generation_fence import (
            ConsolidationGenerationFence,
            ConsolidationRunLease,
            CycleLivenessRecord,
            StaleGenerationReceipt,
        )

        return {
            "ConsolidationGenerationFence": ConsolidationGenerationFence,
            "ConsolidationRunLease": ConsolidationRunLease,
            "CycleLivenessRecord": CycleLivenessRecord,
            "StaleGenerationReceipt": StaleGenerationReceipt,
        }[name]
    raise AttributeError(name)
