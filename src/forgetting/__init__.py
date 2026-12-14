"""Forgetting: decay, interference, and active forgetting."""

from .invalidation_fence import (
    InvalidationFence,
    InvalidationFenceReceipt,
    InvalidationFenceRefusalError,
    extract_generation_tags,
)
from .late_replay_guard import (
    DedupWindowRecord,
    LateReplayBlockEvent,
    LateReplayGuardVerdict,
    TombstoneLateReplayGuard,
    TombstoneWatermark,
)
from .prune_falsification import (
    PromotionCandidateVerdict,
    PrunedTombstoneSketch,
    PruneFalsificationReport,
    PrunePolicyFalsificationLedger,
    TombstoneNearHitEvent,
    build_embedding_sketch,
    build_token_shingle_sketch,
)
from .regrowth_ledger import (
    GovernanceAttestation,
    RegrowthCheckVerdict,
    WriteLedgerEntry,
    WriteRegrowthLedger,
    compute_content_digest,
)
from .reuse_horizon import (
    ArchivePageFaultEvent,
    MemoryReuseHorizonStats,
    ReuseHorizonEstimator,
    ReuseHorizonPinDecision,
    WasteDecompositionReport,
    resolve_memory_class,
)
from .rule_version_ledger import (
    CrossRuleComparisonSummary,
    CrossRuleVersionMismatchError,
    GradedVerdictRow,
    RegradeCohortReport,
    RuleStamp,
    RuleVersionLedger,
    compute_graded_input_digest,
    compute_scorer_config_hash,
)
from .structured_falsifiers import (
    SUPPORTED_FALSIFIER_OPERATORS,
    FalsifierEvaluationVerdict,
    StructuredFalsifier,
    evaluate_metadata_falsifier,
    evaluate_structured_falsifier,
)
from .worker import ForgettingReport, ForgettingWorker

__all__ = [
    "SUPPORTED_FALSIFIER_OPERATORS",
    "ArchivePageFaultEvent",
    "CrossRuleComparisonSummary",
    "CrossRuleVersionMismatchError",
    "DedupWindowRecord",
    "FalsifierEvaluationVerdict",
    "ForgettingReport",
    "ForgettingWorker",
    "GovernanceAttestation",
    "GradedVerdictRow",
    "InvalidationFence",
    "InvalidationFenceReceipt",
    "InvalidationFenceRefusalError",
    "LateReplayBlockEvent",
    "LateReplayGuardVerdict",
    "MemoryReuseHorizonStats",
    "PromotionCandidateVerdict",
    "PruneFalsificationReport",
    "PrunePolicyFalsificationLedger",
    "PrunedTombstoneSketch",
    "RegradeCohortReport",
    "RegrowthCheckVerdict",
    "ReuseHorizonEstimator",
    "ReuseHorizonPinDecision",
    "RuleStamp",
    "RuleVersionLedger",
    "StructuredFalsifier",
    "TombstoneLateReplayGuard",
    "TombstoneNearHitEvent",
    "TombstoneWatermark",
    "WasteDecompositionReport",
    "WriteLedgerEntry",
    "WriteRegrowthLedger",
    "build_embedding_sketch",
    "build_token_shingle_sketch",
    "compute_content_digest",
    "compute_graded_input_digest",
    "compute_scorer_config_hash",
    "evaluate_metadata_falsifier",
    "evaluate_structured_falsifier",
    "extract_generation_tags",
    "resolve_memory_class",
]
