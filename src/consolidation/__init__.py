"""Consolidation: episodic to neocortical migration and summarization."""

__all__ = [
    "ConsolidationReport",
    "ConsolidationWorker",
    "FreshnessConsolidationDecayer",
    "FreshnessDecayReport",
    "FreshnessScopedQualifier",
    "StalenessReceipt",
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
    raise AttributeError(name)
