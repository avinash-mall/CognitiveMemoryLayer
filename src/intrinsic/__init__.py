"""ActiveCML Intrinsic Memory Subsystem (Phases I-1..I-10).

Provides model-internal and multi-provider intrinsic memory injection:
- I-1: Model Access Layer, Model Profiles & Forward-Hook Concurrency Isolation
- I-2: Logit Interface (Model-Aware Logit-Bias & kNN-LM Logit Interpolation)
- I-3: Activation Interface (Cross-Space Projector, CAA & Residual-Stream Hooks)
- I-4: Synaptic Interface (DynamicCache KV Injection, Delta-RoPE & Provider Cache Formats)
- I-5: Controller & Gating Unit
- I-7: Tiered Latent Hierarchy (Hot VRAM / Warm RAM / Cold Disk Store)
- I-8: Weight Adaptation Interface (Multi-Tenant LoRA Routing, Micro-Sleep SFT & PEFT I/O)
"""

from typing import TYPE_CHECKING, Any

from .activation_hooks import (
    ActivationSteeringEngine,
    ActiveSteeringState,
    ContrastiveSteeringExtractor,
    CrossSpaceProjector,
    HiddenStatePooler,
    HiddenToEmbeddingProjector,
)
from .controller import IntrinsicController, get_intrinsic_controller
from .coverage_proof_events import (
    STATUS_COVERED,
    STATUS_LOW_CONFIDENCE_BACKFILL,
    STATUS_PREDICATE_UNMATCHED,
    STATUS_STALE_SPAN_HASH,
    STATUS_UNCOVERED_NEWER_UNRELATED,
    STATUS_VACUOUS_SILENT_GREEN,
    CompletionGateReport,
    CoverageDeclaredProofEvent,
    CoverageDeclaredProofLedger,
    MemoryMutationEntry,
    ProofCoverageVerdict,
    compute_proof_span_hash,
)
from .dependency_slice_ledger import (
    SLICE_CERTIFIED,
    SLICE_REGRESSION_BREACHED,
    SLICE_UNCERTIFIED_LOW_SAMPLE,
    DependencySliceKey,
    DependencySliceLedger,
    DeploymentMixVerdict,
    SliceCapabilityStats,
    SliceLedgerReport,
    compute_failure_upper_bound_95,
    compute_wilson_interval_95,
)
from .execution_manifest import (
    ExecutionManifest,
    ForkedVerdictRecord,
    ManifestDivergenceReport,
    ManifestForkedVerdictCache,
    evaluate_manifest_divergence,
)
from .external_anchor_provenance import (
    STRONG_OUT_OF_LOOP,
    WEAK_SELF_SELECTED,
    AnchorRequest,
    DriftBisectionResult,
    EffectObservationVerdict,
    EpisodicCheckpoint,
    ExternalAnchorRecord,
    ExternalAnchorRegistry,
)
from .format_version_fence import (
    READ_COMPAT_FALLBACK,
    READ_DOWNGRADE_CONVERTED,
    READ_NATIVE,
    READ_QUARANTINED_INCOMPATIBLE,
    WRITE_ALLOWED,
    WRITE_ALLOWED_DUAL_WRITE,
    WRITE_BLOCKED_DOWNLEVEL,
    WRITE_BLOCKED_ONE_WAY,
    FormatReadOutcome,
    FormatVersionFence,
    IncompatibleFormatWriteError,
    VersionedStateEnvelope,
    WriteFenceVerdict,
)
from .guard_telemetry import (
    FalsificationEpisode,
    FalsificationProbeSpec,
    GuardCheckTelemetry,
    GuardHealthStatus,
    normalize_guard_verdict,
)
from .logit_interface import (
    KNNMemoryDatastore,
    KNNMemoryLogitsProcessor,
    LogitBiasSynthesizer,
)
from .lora_router import DynamicLoRARouter
from .model_profiles import (
    BackendKind,
    ModelCapabilities,
    ModelFamily,
    ModelProfile,
    ModelProfileRegistry,
    TokenizerAdapter,
    TokenizerRegistry,
    get_model_profile_registry,
    get_tokenizer_registry,
)
from .prefix_synaptic import SynapticKVEntry, SynapticKVInjector, SynapticKVManager
from .premise_ledger import (
    VALID_PREMISE_KINDS,
    AssumedUnverifiedPresumption,
    DecisionPremiseNode,
    PremiseBasisRef,
    PremiseInvalidationResult,
    PremiseLedger,
    PremisePredicateSpec,
    PremiseResistanceEvent,
)
from .receipt_trust_boundaries import (
    CORE_CONFIRM_DIMENSIONS,
    ReceiptTrustBoundary,
    ReceiptTrustBoundaryLedger,
    extract_receipt_trust_boundary,
    summarize_receipt_trust_boundaries,
)
from .schemas import IntrinsicDepth, IntrinsicInjectionSpec
from .selector_receipts import (
    CandidateFeatureReceipt,
    CreditAssignedTrainingRow,
    RetrievalReceipt,
    SelectorReceiptLedger,
    SelectorUpdateReport,
)
from .tiered_store import TieredIntrinsicStore, get_tiered_intrinsic_store

if TYPE_CHECKING:
    from .lora_trainer import IntrinsicLoRAManager, MultiTenantLoRALinear
    from .runtime import IntrinsicModelRuntime, get_intrinsic_runtime


def __getattr__(name: str) -> Any:
    if name in ("IntrinsicLoRAManager", "MultiTenantLoRALinear"):
        from . import lora_trainer

        return getattr(lora_trainer, name)
    if name in ("IntrinsicModelRuntime", "get_intrinsic_runtime"):
        from . import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CORE_CONFIRM_DIMENSIONS",
    "READ_COMPAT_FALLBACK",
    "READ_DOWNGRADE_CONVERTED",
    "READ_NATIVE",
    "READ_QUARANTINED_INCOMPATIBLE",
    "SLICE_CERTIFIED",
    "SLICE_REGRESSION_BREACHED",
    "SLICE_UNCERTIFIED_LOW_SAMPLE",
    "STATUS_COVERED",
    "STATUS_LOW_CONFIDENCE_BACKFILL",
    "STATUS_PREDICATE_UNMATCHED",
    "STATUS_STALE_SPAN_HASH",
    "STATUS_UNCOVERED_NEWER_UNRELATED",
    "STATUS_VACUOUS_SILENT_GREEN",
    "STRONG_OUT_OF_LOOP",
    "VALID_PREMISE_KINDS",
    "WEAK_SELF_SELECTED",
    "WRITE_ALLOWED",
    "WRITE_ALLOWED_DUAL_WRITE",
    "WRITE_BLOCKED_DOWNLEVEL",
    "WRITE_BLOCKED_ONE_WAY",
    "ActivationSteeringEngine",
    "ActiveSteeringState",
    "AnchorRequest",
    "AssumedUnverifiedPresumption",
    "BackendKind",
    "CandidateFeatureReceipt",
    "CompletionGateReport",
    "ContrastiveSteeringExtractor",
    "CoverageDeclaredProofEvent",
    "CoverageDeclaredProofLedger",
    "CreditAssignedTrainingRow",
    "CrossSpaceProjector",
    "DecisionPremiseNode",
    "DependencySliceKey",
    "DependencySliceLedger",
    "DeploymentMixVerdict",
    "DriftBisectionResult",
    "DynamicLoRARouter",
    "EffectObservationVerdict",
    "EpisodicCheckpoint",
    "ExecutionManifest",
    "ExternalAnchorRecord",
    "ExternalAnchorRegistry",
    "FalsificationEpisode",
    "FalsificationProbeSpec",
    "ForkedVerdictRecord",
    "FormatReadOutcome",
    "FormatVersionFence",
    "GuardCheckTelemetry",
    "GuardHealthStatus",
    "HiddenStatePooler",
    "HiddenToEmbeddingProjector",
    "IncompatibleFormatWriteError",
    "IntrinsicController",
    "IntrinsicDepth",
    "IntrinsicInjectionSpec",
    "IntrinsicLoRAManager",
    "IntrinsicModelRuntime",
    "KNNMemoryDatastore",
    "KNNMemoryLogitsProcessor",
    "LogitBiasSynthesizer",
    "ManifestDivergenceReport",
    "ManifestForkedVerdictCache",
    "MemoryMutationEntry",
    "ModelCapabilities",
    "ModelFamily",
    "ModelProfile",
    "ModelProfileRegistry",
    "MultiTenantLoRALinear",
    "PremiseBasisRef",
    "PremiseInvalidationResult",
    "PremiseLedger",
    "PremisePredicateSpec",
    "PremiseResistanceEvent",
    "ProofCoverageVerdict",
    "ReceiptTrustBoundary",
    "ReceiptTrustBoundaryLedger",
    "RetrievalReceipt",
    "SelectorReceiptLedger",
    "SelectorUpdateReport",
    "SliceCapabilityStats",
    "SliceLedgerReport",
    "SynapticKVEntry",
    "SynapticKVInjector",
    "SynapticKVManager",
    "TieredIntrinsicStore",
    "TokenizerAdapter",
    "TokenizerRegistry",
    "VersionedStateEnvelope",
    "WriteFenceVerdict",
    "compute_failure_upper_bound_95",
    "compute_proof_span_hash",
    "compute_wilson_interval_95",
    "evaluate_manifest_divergence",
    "extract_receipt_trust_boundary",
    "get_intrinsic_controller",
    "get_intrinsic_runtime",
    "get_model_profile_registry",
    "get_tiered_intrinsic_store",
    "get_tokenizer_registry",
    "normalize_guard_verdict",
    "summarize_receipt_trust_boundaries",
]
