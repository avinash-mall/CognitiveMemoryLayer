"""Consolidation: episodic to neocortical migration and summarization."""

__all__ = [
    "BRANCH_ESCALATED_ABSORBED_TOMBSTONED",
    "BRANCH_ESCALATED_PERMANENT_FORK",
    "BRANCH_PARTIALLY_RECONCILED",
    "BRANCH_QUARANTINED_ACTIVE",
    "BRANCH_READMITTED_MERGED",
    "CANONICAL_STAGE_ORDER",
    "CLAIM_TYPE_CAVEAT",
    "CLAIM_TYPE_COUNT",
    "CLAIM_TYPE_OFFSET",
    "CLAIM_TYPE_REJECTED_ALTERNATIVE",
    "COMPACTION_RECEIPT_EXEMPT_TAG",
    "COMPACTION_SCHEMA_VERSION",
    "CONDITION_UNKNOWN",
    "CONDITION_VERIFIED_ABSENT",
    "CONDITION_VERIFIED_PRESENT",
    "DECISION_ALLOW_DIRECT_UPDATE",
    "DECISION_PROMOTE_RULE_CHANGE",
    "DECISION_SCOPED_EPISODIC_EXCEPTION",
    "DEFAULT_LOSS_BUCKETS",
    "DERIVED_STATE_RESOLVED",
    "DERIVED_STATE_STILL_BLOCKS",
    "DERIVED_STATE_UNATTESTED_STALE",
    "DRIFT_ENTITY_SUBSTITUTION",
    "DRIFT_HESITATION_ERASURE",
    "DRIFT_METRIC_SUBSTITUTION",
    "DRIFT_OPPOSITE_COUNTING",
    "DRIFT_PAIRWISE_CONTRADICTION",
    "DRIFT_SCOPE_NARROWING",
    "DRIFT_TRANSITIVE_CYCLE",
    "DRIFT_UNIT_CONVENTION",
    "DROP_REASON_DUPLICATE_REDUNDANT",
    "DROP_REASON_EXPIRED_TTL",
    "DROP_REASON_FOLDED_INTO_SUMMARY",
    "DROP_REASON_LOW_SALIENCE_EVICTED",
    "DROP_REASON_POLICY_EXCLUDED",
    "EPISTEMIC_ACTIVE",
    "EPISTEMIC_QUARANTINED",
    "ESCALATION_ABSORB_WITH_TOMBSTONES",
    "ESCALATION_DECLARE_PERMANENT_FORK",
    "FIDELITY_HIGH",
    "FIDELITY_LOW_REVIEW_REQUIRED",
    "FIDELITY_STANDARD",
    "LIFECYCLE_AGING",
    "LIFECYCLE_DEFERRED_NOT_NOW",
    "LIFECYCLE_SETTLED_DECLINED",
    "OP_ABSENT",
    "OP_EQ",
    "OP_GT",
    "OP_GTE",
    "OP_IN",
    "OP_LT",
    "OP_LTE",
    "OP_NE",
    "OP_NOT_IN",
    "OP_PRESENT",
    "POLICY_RECORD_OPTIMIZING",
    "POLICY_SUBSTANCE_PRESERVING",
    "STATE_CONSOLIDATED",
    "STATE_HEALTHY",
    "STATE_IDLE",
    "STATE_STALE_UNKNOWN",
    "TAG_PROXY_HEARTBEAT",
    "TAG_READ_NOT_USED",
    "TAG_USED",
    "VALID_ANCHOR_CLASSES",
    "VALID_ATTESTATION_VERDICTS",
    "VALID_COMPACTION_DROP_REASONS",
    "VALID_GUARD_OPERATORS",
    "VALID_INTENT_DRIFT_KINDS",
    "VALID_OMISSION_CLAIM_TYPES",
    "VALID_OMISSION_LIFECYCLES",
    "VERDICT_RESOLVED",
    "VERDICT_STILL_BLOCKS",
    "AdjudicationOutcome",
    "AggregateScopeVerdict",
    "AppendOnlyRawEpisodeLog",
    "AsymmetricAuditBaseline",
    "AtomicDigestPair",
    "AtomicPairCommitGate",
    "AtomicPairValidationResult",
    "AttestationObservation",
    "BaselineClaimRecord",
    "BudgetedVerificationScheduler",
    "CaringSubjectAnchor",
    "CaringSubjectFidelityVerdict",
    "CausalAnchorRecord",
    "CausalAnchorStore",
    "ChainedLivenessEntry",
    "CitedSourceClaim",
    "ClaimPointerCoverageAudit",
    "CompactedLogSeekTable",
    "CompactionAwareReleaseDrill",
    "CompactionCycleAudit",
    "CompactionDropAuditEntry",
    "CompactionPassReceipt",
    "CompactionProvenanceError",
    "CompactionProvenanceLedger",
    "CompactionReconciliationVerdict",
    "CompactionReleaseDrillReport",
    "CompactionSurvivalDrillRunner",
    "ConditionAttestationChain",
    "ConditionCarryingGuard",
    "ConsolidatedWindowSample",
    "ConsolidationDebtLedger",
    "ConsolidationDebtSnapshot",
    "ConsolidationGenerationFence",
    "ConsolidationReport",
    "ConsolidationRunLease",
    "ConsolidationWorker",
    "ConsolidationWorkerLeaseRegistry",
    "ContextBankEntry",
    "ContextBankRotAuditor",
    "ContextBankRotReport",
    "ContinuityAuditVerdict",
    "ContinuityFabricationAuditor",
    "ContradictionRecurrenceAdjudicator",
    "CorrectionEventSubstrate",
    "CorrectionEventType",
    "CounterfactualTargetScope",
    "CycleLivenessRecord",
    "DelegationHandoffAudit",
    "DisposablePreferenceProfile",
    "DropTombstone",
    "EnvironmentalPredicate",
    "EscalationDecisionRecord",
    "ExclusionRecord",
    "FetchProvenanceToken",
    "FidelityTierCalibration",
    "FoldedConditionState",
    "FramingRecord",
    "FreshnessConsolidationDecayer",
    "FreshnessDecayReport",
    "FreshnessScopedQualifier",
    "GovernancePromotionAttestation",
    "GroundedConditionSpec",
    "GuardDrillFixture",
    "GuardSurvivalAttestation",
    "GuardedScopedCorrection",
    "HoldDrillResult",
    "HoldSurvivalDrillHarness",
    "IdentityDriftEvent",
    "IndependentQuorumResult",
    "IntentCancellationTombstone",
    "IntentFenceReceipt",
    "IntentFidelityAnchor",
    "IntentFidelityAuditor",
    "IntentScopedWriteEnvelope",
    "IntentScopedWriteFence",
    "IntentSubstitutionFinding",
    "LeaseConflictError",
    "LeaseRenewalResult",
    "LeaseWriteReceipt",
    "LedgerRecallDivergenceAuditor",
    "LedgerRecallDivergenceReport",
    "LinkDisagreement",
    "LinkProvenanceChain",
    "LivenessReadVerdict",
    "LivenessRenewalOutcome",
    "ObligationClosureLedger",
    "ObligationClosureReceipt",
    "ObligationRecord",
    "OmissionLedger",
    "OmissionLedgerEntry",
    "OwnerRetirementReport",
    "PairwiseRotFinding",
    "PendingActionDependency",
    "PopulationConservationAudit",
    "PortabilityTestResult",
    "PreferenceCorrectionEvent",
    "PromotionPortabilityTester",
    "ProxyRenewalRejection",
    "QuarantineDeltaEntry",
    "QuarantineDeltaLedger",
    "QuarantinedBankEntry",
    "QuarantinedLeaseWrite",
    "QuarantinedPairBatch",
    "QuorumVoterEvidence",
    "RawDiscontinuitySeam",
    "RawEpisodeChainEntry",
    "ReadGuardEvaluation",
    "ReadmissionProbe",
    "RecheckDemotionTracker",
    "RecheckObligation",
    "ReconciledMergeRecord",
    "ReconciliationPassReport",
    "ReconciliationQuarantineManager",
    "RefillCalibrationTrial",
    "RegenerationConsultationVerdict",
    "RejectionReasonStub",
    "ReleaseHoldSpec",
    "RetentionSample",
    "RewriteConstraintAuditVerdict",
    "RuledOutRecord",
    "ScopedAggregateFact",
    "ScopedEpisodicExceptionRecord",
    "SeekResolutionResult",
    "SeekTableEntry",
    "SourceNoveltyScore",
    "StageLink",
    "StaleGenerationReceipt",
    "StalenessReceipt",
    "StreamLivenessLease",
    "StreamLivenessMonitor",
    "StrikeClaimVerdict",
    "StrikeTestAuditor",
    "StrikeTestReport",
    "SubstanceAnchor",
    "SummarySentenceSupport",
    "SyntheticHoldSpec",
    "TailDistributionStats",
    "TailSLABreachAlert",
    "TailSLAConfig",
    "TailWeightedRetentionTelemetry",
    "TenantTailReport",
    "TransitiveCycleFinding",
    "TrustPropagationVerdict",
    "TrustTier",
    "VerificationCandidate",
    "VerificationReceipt",
    "VerificationSchedulePlan",
    "WindowSubstanceProbeResult",
    "WorkerLease",
    "compute_conflict_signature",
    "compute_context_seal_digest",
    "compute_delta_content_hash",
    "compute_episodic_budget_adjustment",
    "compute_independent_quorum",
    "compute_rolling_sha256_digest",
    "compute_source_ids_checksum",
    "compute_stage_payload_hash",
    "downgrade_only_merge",
    "evaluate_aggregate_scope_match",
    "evaluate_caring_subject_fidelity",
    "extract_caring_subject_anchors",
    "extract_causal_anchor",
    "extract_resume_tokens",
    "extract_window_substance_anchors",
    "has_structured_caring_metadata",
    "is_contradictory_value",
    "is_ledger_consolidated",
    "mint_fetch_provenance",
    "parse_trust_tier",
    "resolve_summary_or_anchor_stub",
    "validate_atomic_digest_pair",
    "validate_downgrade_only_propagation",
    "verify_compaction_aggregate_preservation",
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
    if name in {
        "CANONICAL_STAGE_ORDER",
        "LinkDisagreement",
        "LinkProvenanceChain",
        "StageLink",
        "compute_stage_payload_hash",
    }:
        from .link_provenance import (
            CANONICAL_STAGE_ORDER,
            LinkDisagreement,
            LinkProvenanceChain,
            StageLink,
            compute_stage_payload_hash,
        )

        return {
            "CANONICAL_STAGE_ORDER": CANONICAL_STAGE_ORDER,
            "LinkDisagreement": LinkDisagreement,
            "LinkProvenanceChain": LinkProvenanceChain,
            "StageLink": StageLink,
            "compute_stage_payload_hash": compute_stage_payload_hash,
        }[name]
    if name in {
        "AggregateScopeVerdict",
        "ScopedAggregateFact",
        "evaluate_aggregate_scope_match",
        "verify_compaction_aggregate_preservation",
    }:
        from .scoped_aggregates import (
            AggregateScopeVerdict,
            ScopedAggregateFact,
            evaluate_aggregate_scope_match,
            verify_compaction_aggregate_preservation,
        )

        return {
            "AggregateScopeVerdict": AggregateScopeVerdict,
            "ScopedAggregateFact": ScopedAggregateFact,
            "evaluate_aggregate_scope_match": evaluate_aggregate_scope_match,
            "verify_compaction_aggregate_preservation": verify_compaction_aggregate_preservation,
        }[name]
    if name in {
        "ConsolidationDebtLedger",
        "ConsolidationDebtSnapshot",
        "compute_episodic_budget_adjustment",
    }:
        from .debt_ledger import (
            ConsolidationDebtLedger,
            ConsolidationDebtSnapshot,
            compute_episodic_budget_adjustment,
        )

        return {
            "ConsolidationDebtLedger": ConsolidationDebtLedger,
            "ConsolidationDebtSnapshot": ConsolidationDebtSnapshot,
            "compute_episodic_budget_adjustment": compute_episodic_budget_adjustment,
        }[name]
    if name in {
        "COMPACTION_SCHEMA_VERSION",
        "CompactionCycleAudit",
        "CompactionSurvivalDrillRunner",
        "GuardDrillFixture",
        "GuardSurvivalAttestation",
    }:
        from .compaction_guard_drills import (
            COMPACTION_SCHEMA_VERSION,
            CompactionCycleAudit,
            CompactionSurvivalDrillRunner,
            GuardDrillFixture,
            GuardSurvivalAttestation,
        )

        return {
            "COMPACTION_SCHEMA_VERSION": COMPACTION_SCHEMA_VERSION,
            "CompactionCycleAudit": CompactionCycleAudit,
            "CompactionSurvivalDrillRunner": CompactionSurvivalDrillRunner,
            "GuardDrillFixture": GuardDrillFixture,
            "GuardSurvivalAttestation": GuardSurvivalAttestation,
        }[name]
    if name in {
        "CompactionDropAuditEntry",
        "HoldDrillResult",
        "HoldSurvivalDrillHarness",
        "SyntheticHoldSpec",
    }:
        from .hold_survival_drill import (
            CompactionDropAuditEntry,
            HoldDrillResult,
            HoldSurvivalDrillHarness,
            SyntheticHoldSpec,
        )

        return {
            "CompactionDropAuditEntry": CompactionDropAuditEntry,
            "HoldDrillResult": HoldDrillResult,
            "HoldSurvivalDrillHarness": HoldSurvivalDrillHarness,
            "SyntheticHoldSpec": SyntheticHoldSpec,
        }[name]
    if name in {
        "IndependentQuorumResult",
        "QuorumVoterEvidence",
        "compute_independent_quorum",
    }:
        from .independence_quorum import (
            IndependentQuorumResult,
            QuorumVoterEvidence,
            compute_independent_quorum,
        )

        return {
            "IndependentQuorumResult": IndependentQuorumResult,
            "QuorumVoterEvidence": QuorumVoterEvidence,
            "compute_independent_quorum": compute_independent_quorum,
        }[name]
    if name in {
        "CompactionAwareReleaseDrill",
        "CompactionReleaseDrillReport",
        "DelegationHandoffAudit",
        "ReleaseHoldSpec",
    }:
        from .compaction_release_drill import (
            CompactionAwareReleaseDrill,
            CompactionReleaseDrillReport,
            DelegationHandoffAudit,
            ReleaseHoldSpec,
        )

        return {
            "CompactionAwareReleaseDrill": CompactionAwareReleaseDrill,
            "CompactionReleaseDrillReport": CompactionReleaseDrillReport,
            "DelegationHandoffAudit": DelegationHandoffAudit,
            "ReleaseHoldSpec": ReleaseHoldSpec,
        }[name]
    if name in {
        "ConsolidationWorkerLeaseRegistry",
        "LeaseConflictError",
        "LeaseRenewalResult",
        "LeaseWriteReceipt",
        "QuarantinedLeaseWrite",
        "WorkerLease",
    }:
        from .worker_lease import (
            ConsolidationWorkerLeaseRegistry,
            LeaseConflictError,
            LeaseRenewalResult,
            LeaseWriteReceipt,
            QuarantinedLeaseWrite,
            WorkerLease,
        )

        return {
            "ConsolidationWorkerLeaseRegistry": ConsolidationWorkerLeaseRegistry,
            "LeaseConflictError": LeaseConflictError,
            "LeaseRenewalResult": LeaseRenewalResult,
            "LeaseWriteReceipt": LeaseWriteReceipt,
            "QuarantinedLeaseWrite": QuarantinedLeaseWrite,
            "WorkerLease": WorkerLease,
        }[name]
    if name in {
        "ChainedLivenessEntry",
        "IntentCancellationTombstone",
        "IntentFenceReceipt",
        "IntentScopedWriteEnvelope",
        "IntentScopedWriteFence",
    }:
        from .intent_write_fence import (
            ChainedLivenessEntry,
            IntentCancellationTombstone,
            IntentFenceReceipt,
            IntentScopedWriteEnvelope,
            IntentScopedWriteFence,
        )

        return {
            "ChainedLivenessEntry": ChainedLivenessEntry,
            "IntentCancellationTombstone": IntentCancellationTombstone,
            "IntentFenceReceipt": IntentFenceReceipt,
            "IntentScopedWriteEnvelope": IntentScopedWriteEnvelope,
            "IntentScopedWriteFence": IntentScopedWriteFence,
        }[name]
    if name in {
        "FetchProvenanceToken",
        "RecheckDemotionTracker",
        "TrustPropagationVerdict",
        "TrustTier",
        "downgrade_only_merge",
        "mint_fetch_provenance",
        "parse_trust_tier",
        "validate_downgrade_only_propagation",
    }:
        from .provenance_trust_floor import (
            FetchProvenanceToken,
            RecheckDemotionTracker,
            TrustPropagationVerdict,
            TrustTier,
            downgrade_only_merge,
            mint_fetch_provenance,
            parse_trust_tier,
            validate_downgrade_only_propagation,
        )

        return {
            "FetchProvenanceToken": FetchProvenanceToken,
            "RecheckDemotionTracker": RecheckDemotionTracker,
            "TrustPropagationVerdict": TrustPropagationVerdict,
            "TrustTier": TrustTier,
            "downgrade_only_merge": downgrade_only_merge,
            "mint_fetch_provenance": mint_fetch_provenance,
            "parse_trust_tier": parse_trust_tier,
            "validate_downgrade_only_propagation": validate_downgrade_only_propagation,
        }[name]
    if name in {
        "AtomicDigestPair",
        "AtomicPairCommitGate",
        "AtomicPairValidationResult",
        "QuarantinedPairBatch",
        "compute_context_seal_digest",
        "compute_rolling_sha256_digest",
        "compute_source_ids_checksum",
        "validate_atomic_digest_pair",
    }:
        from .atomic_pair_commit import (
            AtomicDigestPair,
            AtomicPairCommitGate,
            AtomicPairValidationResult,
            QuarantinedPairBatch,
            compute_context_seal_digest,
            compute_rolling_sha256_digest,
            compute_source_ids_checksum,
            validate_atomic_digest_pair,
        )

        return {
            "AtomicDigestPair": AtomicDigestPair,
            "AtomicPairCommitGate": AtomicPairCommitGate,
            "AtomicPairValidationResult": AtomicPairValidationResult,
            "QuarantinedPairBatch": QuarantinedPairBatch,
            "compute_context_seal_digest": compute_context_seal_digest,
            "compute_rolling_sha256_digest": compute_rolling_sha256_digest,
            "compute_source_ids_checksum": compute_source_ids_checksum,
            "validate_atomic_digest_pair": validate_atomic_digest_pair,
        }[name]
    if name in {
        "CorrectionEventSubstrate",
        "CorrectionEventType",
        "DisposablePreferenceProfile",
        "PreferenceCorrectionEvent",
    }:
        from .correction_substrate import (
            CorrectionEventSubstrate,
            CorrectionEventType,
            DisposablePreferenceProfile,
            PreferenceCorrectionEvent,
        )

        return {
            "CorrectionEventSubstrate": CorrectionEventSubstrate,
            "CorrectionEventType": CorrectionEventType,
            "DisposablePreferenceProfile": DisposablePreferenceProfile,
            "PreferenceCorrectionEvent": PreferenceCorrectionEvent,
        }[name]
    if name in {
        "AppendOnlyRawEpisodeLog",
        "ContinuityAuditVerdict",
        "ContinuityFabricationAuditor",
        "RawDiscontinuitySeam",
        "RawEpisodeChainEntry",
    }:
        from .continuity_sander_audit import (
            AppendOnlyRawEpisodeLog,
            ContinuityAuditVerdict,
            ContinuityFabricationAuditor,
            RawDiscontinuitySeam,
            RawEpisodeChainEntry,
        )

        return {
            "AppendOnlyRawEpisodeLog": AppendOnlyRawEpisodeLog,
            "ContinuityAuditVerdict": ContinuityAuditVerdict,
            "ContinuityFabricationAuditor": ContinuityFabricationAuditor,
            "RawDiscontinuitySeam": RawDiscontinuitySeam,
            "RawEpisodeChainEntry": RawEpisodeChainEntry,
        }[name]
    if name in {
        "VALID_ANCHOR_CLASSES",
        "CaringSubjectAnchor",
        "CaringSubjectFidelityVerdict",
        "IdentityDriftEvent",
        "evaluate_caring_subject_fidelity",
        "extract_caring_subject_anchors",
        "has_structured_caring_metadata",
        "resolve_summary_or_anchor_stub",
    }:
        from .caring_subject_fidelity import (
            VALID_ANCHOR_CLASSES,
            CaringSubjectAnchor,
            CaringSubjectFidelityVerdict,
            IdentityDriftEvent,
            evaluate_caring_subject_fidelity,
            extract_caring_subject_anchors,
            has_structured_caring_metadata,
            resolve_summary_or_anchor_stub,
        )

        return {
            "VALID_ANCHOR_CLASSES": VALID_ANCHOR_CLASSES,
            "CaringSubjectAnchor": CaringSubjectAnchor,
            "CaringSubjectFidelityVerdict": CaringSubjectFidelityVerdict,
            "IdentityDriftEvent": IdentityDriftEvent,
            "evaluate_caring_subject_fidelity": evaluate_caring_subject_fidelity,
            "extract_caring_subject_anchors": extract_caring_subject_anchors,
            "has_structured_caring_metadata": has_structured_caring_metadata,
            "resolve_summary_or_anchor_stub": resolve_summary_or_anchor_stub,
        }[name]
    if name in {
        "ObligationClosureLedger",
        "ObligationClosureReceipt",
        "ObligationRecord",
        "OwnerRetirementReport",
        "RecheckObligation",
    }:
        from .obligation_closure import (
            ObligationClosureLedger,
            ObligationClosureReceipt,
            ObligationRecord,
            OwnerRetirementReport,
            RecheckObligation,
        )

        return {
            "ObligationClosureLedger": ObligationClosureLedger,
            "ObligationClosureReceipt": ObligationClosureReceipt,
            "ObligationRecord": ObligationRecord,
            "OwnerRetirementReport": OwnerRetirementReport,
            "RecheckObligation": RecheckObligation,
        }[name]
    if name in {
        "STATE_CONSOLIDATED",
        "STATE_HEALTHY",
        "STATE_IDLE",
        "STATE_STALE_UNKNOWN",
        "TAG_PROXY_HEARTBEAT",
        "LivenessReadVerdict",
        "LivenessRenewalOutcome",
        "ProxyRenewalRejection",
        "StreamLivenessLease",
        "StreamLivenessMonitor",
    }:
        from .liveness_expiry import (
            STATE_CONSOLIDATED,
            STATE_HEALTHY,
            STATE_IDLE,
            STATE_STALE_UNKNOWN,
            TAG_PROXY_HEARTBEAT,
            LivenessReadVerdict,
            LivenessRenewalOutcome,
            ProxyRenewalRejection,
            StreamLivenessLease,
            StreamLivenessMonitor,
        )

        return {
            "STATE_CONSOLIDATED": STATE_CONSOLIDATED,
            "STATE_HEALTHY": STATE_HEALTHY,
            "STATE_IDLE": STATE_IDLE,
            "STATE_STALE_UNKNOWN": STATE_STALE_UNKNOWN,
            "TAG_PROXY_HEARTBEAT": TAG_PROXY_HEARTBEAT,
            "LivenessReadVerdict": LivenessReadVerdict,
            "LivenessRenewalOutcome": LivenessRenewalOutcome,
            "ProxyRenewalRejection": ProxyRenewalRejection,
            "StreamLivenessLease": StreamLivenessLease,
            "StreamLivenessMonitor": StreamLivenessMonitor,
        }[name]
    if name in {
        "DECISION_ALLOW_DIRECT_UPDATE",
        "DECISION_PROMOTE_RULE_CHANGE",
        "DECISION_SCOPED_EPISODIC_EXCEPTION",
        "AdjudicationOutcome",
        "ContradictionRecurrenceAdjudicator",
        "GovernancePromotionAttestation",
        "ScopedEpisodicExceptionRecord",
        "compute_conflict_signature",
        "is_contradictory_value",
    }:
        from .recurrence_adjudicator import (
            DECISION_ALLOW_DIRECT_UPDATE,
            DECISION_PROMOTE_RULE_CHANGE,
            DECISION_SCOPED_EPISODIC_EXCEPTION,
            AdjudicationOutcome,
            ContradictionRecurrenceAdjudicator,
            GovernancePromotionAttestation,
            ScopedEpisodicExceptionRecord,
            compute_conflict_signature,
            is_contradictory_value,
        )

        return {
            "DECISION_ALLOW_DIRECT_UPDATE": DECISION_ALLOW_DIRECT_UPDATE,
            "DECISION_PROMOTE_RULE_CHANGE": DECISION_PROMOTE_RULE_CHANGE,
            "DECISION_SCOPED_EPISODIC_EXCEPTION": DECISION_SCOPED_EPISODIC_EXCEPTION,
            "AdjudicationOutcome": AdjudicationOutcome,
            "ContradictionRecurrenceAdjudicator": ContradictionRecurrenceAdjudicator,
            "GovernancePromotionAttestation": GovernancePromotionAttestation,
            "ScopedEpisodicExceptionRecord": ScopedEpisodicExceptionRecord,
            "compute_conflict_signature": compute_conflict_signature,
            "is_contradictory_value": is_contradictory_value,
        }[name]
    if name in {
        "POLICY_RECORD_OPTIMIZING",
        "POLICY_SUBSTANCE_PRESERVING",
        "ConsolidatedWindowSample",
        "LedgerRecallDivergenceAuditor",
        "LedgerRecallDivergenceReport",
        "SubstanceAnchor",
        "WindowSubstanceProbeResult",
        "extract_window_substance_anchors",
        "is_ledger_consolidated",
    }:
        from .ledger_recall_divergence import (
            POLICY_RECORD_OPTIMIZING,
            POLICY_SUBSTANCE_PRESERVING,
            ConsolidatedWindowSample,
            LedgerRecallDivergenceAuditor,
            LedgerRecallDivergenceReport,
            SubstanceAnchor,
            WindowSubstanceProbeResult,
            extract_window_substance_anchors,
            is_ledger_consolidated,
        )

        return {
            "POLICY_RECORD_OPTIMIZING": POLICY_RECORD_OPTIMIZING,
            "POLICY_SUBSTANCE_PRESERVING": POLICY_SUBSTANCE_PRESERVING,
            "ConsolidatedWindowSample": ConsolidatedWindowSample,
            "LedgerRecallDivergenceAuditor": LedgerRecallDivergenceAuditor,
            "LedgerRecallDivergenceReport": LedgerRecallDivergenceReport,
            "SubstanceAnchor": SubstanceAnchor,
            "WindowSubstanceProbeResult": WindowSubstanceProbeResult,
            "extract_window_substance_anchors": extract_window_substance_anchors,
            "is_ledger_consolidated": is_ledger_consolidated,
        }[name]
    if name in {
        "BRANCH_ESCALATED_ABSORBED_TOMBSTONED",
        "BRANCH_ESCALATED_PERMANENT_FORK",
        "BRANCH_PARTIALLY_RECONCILED",
        "BRANCH_QUARANTINED_ACTIVE",
        "BRANCH_READMITTED_MERGED",
        "ESCALATION_ABSORB_WITH_TOMBSTONES",
        "ESCALATION_DECLARE_PERMANENT_FORK",
        "EscalationDecisionRecord",
        "QuarantineDeltaEntry",
        "QuarantineDeltaLedger",
        "ReadmissionProbe",
        "ReconciledMergeRecord",
        "ReconciliationPassReport",
        "ReconciliationQuarantineManager",
        "SourceNoveltyScore",
        "compute_delta_content_hash",
    }:
        from .reconciliation_quarantine import (
            BRANCH_ESCALATED_ABSORBED_TOMBSTONED,
            BRANCH_ESCALATED_PERMANENT_FORK,
            BRANCH_PARTIALLY_RECONCILED,
            BRANCH_QUARANTINED_ACTIVE,
            BRANCH_READMITTED_MERGED,
            ESCALATION_ABSORB_WITH_TOMBSTONES,
            ESCALATION_DECLARE_PERMANENT_FORK,
            EscalationDecisionRecord,
            QuarantineDeltaEntry,
            QuarantineDeltaLedger,
            ReadmissionProbe,
            ReconciledMergeRecord,
            ReconciliationPassReport,
            ReconciliationQuarantineManager,
            SourceNoveltyScore,
            compute_delta_content_hash,
        )

        return {
            "BRANCH_ESCALATED_ABSORBED_TOMBSTONED": BRANCH_ESCALATED_ABSORBED_TOMBSTONED,
            "BRANCH_ESCALATED_PERMANENT_FORK": BRANCH_ESCALATED_PERMANENT_FORK,
            "BRANCH_PARTIALLY_RECONCILED": BRANCH_PARTIALLY_RECONCILED,
            "BRANCH_QUARANTINED_ACTIVE": BRANCH_QUARANTINED_ACTIVE,
            "BRANCH_READMITTED_MERGED": BRANCH_READMITTED_MERGED,
            "ESCALATION_ABSORB_WITH_TOMBSTONES": ESCALATION_ABSORB_WITH_TOMBSTONES,
            "ESCALATION_DECLARE_PERMANENT_FORK": ESCALATION_DECLARE_PERMANENT_FORK,
            "EscalationDecisionRecord": EscalationDecisionRecord,
            "QuarantineDeltaEntry": QuarantineDeltaEntry,
            "QuarantineDeltaLedger": QuarantineDeltaLedger,
            "ReadmissionProbe": ReadmissionProbe,
            "ReconciledMergeRecord": ReconciledMergeRecord,
            "ReconciliationPassReport": ReconciliationPassReport,
            "ReconciliationQuarantineManager": ReconciliationQuarantineManager,
            "SourceNoveltyScore": SourceNoveltyScore,
            "compute_delta_content_hash": compute_delta_content_hash,
        }[name]
    if name in {
        "DRIFT_OPPOSITE_COUNTING",
        "DRIFT_PAIRWISE_CONTRADICTION",
        "DRIFT_TRANSITIVE_CYCLE",
        "DRIFT_UNIT_CONVENTION",
        "EPISTEMIC_ACTIVE",
        "EPISTEMIC_QUARANTINED",
        "ContextBankEntry",
        "ContextBankRotAuditor",
        "ContextBankRotReport",
        "PairwiseRotFinding",
        "QuarantinedBankEntry",
        "RejectionReasonStub",
        "TransitiveCycleFinding",
    }:
        from .context_bank_rot_audit import (
            DRIFT_OPPOSITE_COUNTING,
            DRIFT_PAIRWISE_CONTRADICTION,
            DRIFT_TRANSITIVE_CYCLE,
            DRIFT_UNIT_CONVENTION,
            EPISTEMIC_ACTIVE,
            EPISTEMIC_QUARANTINED,
            ContextBankEntry,
            ContextBankRotAuditor,
            ContextBankRotReport,
            PairwiseRotFinding,
            QuarantinedBankEntry,
            RejectionReasonStub,
            TransitiveCycleFinding,
        )

        return {
            "DRIFT_OPPOSITE_COUNTING": DRIFT_OPPOSITE_COUNTING,
            "DRIFT_PAIRWISE_CONTRADICTION": DRIFT_PAIRWISE_CONTRADICTION,
            "DRIFT_TRANSITIVE_CYCLE": DRIFT_TRANSITIVE_CYCLE,
            "DRIFT_UNIT_CONVENTION": DRIFT_UNIT_CONVENTION,
            "EPISTEMIC_ACTIVE": EPISTEMIC_ACTIVE,
            "EPISTEMIC_QUARANTINED": EPISTEMIC_QUARANTINED,
            "ContextBankEntry": ContextBankEntry,
            "ContextBankRotAuditor": ContextBankRotAuditor,
            "ContextBankRotReport": ContextBankRotReport,
            "PairwiseRotFinding": PairwiseRotFinding,
            "QuarantinedBankEntry": QuarantinedBankEntry,
            "RejectionReasonStub": RejectionReasonStub,
            "TransitiveCycleFinding": TransitiveCycleFinding,
        }[name]
    if name in {
        "CLAIM_TYPE_CAVEAT",
        "CLAIM_TYPE_COUNT",
        "CLAIM_TYPE_OFFSET",
        "CLAIM_TYPE_REJECTED_ALTERNATIVE",
        "FIDELITY_HIGH",
        "FIDELITY_LOW_REVIEW_REQUIRED",
        "FIDELITY_STANDARD",
        "LIFECYCLE_AGING",
        "LIFECYCLE_DEFERRED_NOT_NOW",
        "LIFECYCLE_SETTLED_DECLINED",
        "VALID_OMISSION_CLAIM_TYPES",
        "VALID_OMISSION_LIFECYCLES",
        "FidelityTierCalibration",
        "OmissionLedger",
        "OmissionLedgerEntry",
        "PopulationConservationAudit",
        "RefillCalibrationTrial",
        "RegenerationConsultationVerdict",
    }:
        from .omission_ledger import (
            CLAIM_TYPE_CAVEAT,
            CLAIM_TYPE_COUNT,
            CLAIM_TYPE_OFFSET,
            CLAIM_TYPE_REJECTED_ALTERNATIVE,
            FIDELITY_HIGH,
            FIDELITY_LOW_REVIEW_REQUIRED,
            FIDELITY_STANDARD,
            LIFECYCLE_AGING,
            LIFECYCLE_DEFERRED_NOT_NOW,
            LIFECYCLE_SETTLED_DECLINED,
            VALID_OMISSION_CLAIM_TYPES,
            VALID_OMISSION_LIFECYCLES,
            FidelityTierCalibration,
            OmissionLedger,
            OmissionLedgerEntry,
            PopulationConservationAudit,
            RefillCalibrationTrial,
            RegenerationConsultationVerdict,
        )

        return {
            "CLAIM_TYPE_CAVEAT": CLAIM_TYPE_CAVEAT,
            "CLAIM_TYPE_COUNT": CLAIM_TYPE_COUNT,
            "CLAIM_TYPE_OFFSET": CLAIM_TYPE_OFFSET,
            "CLAIM_TYPE_REJECTED_ALTERNATIVE": CLAIM_TYPE_REJECTED_ALTERNATIVE,
            "FIDELITY_HIGH": FIDELITY_HIGH,
            "FIDELITY_LOW_REVIEW_REQUIRED": FIDELITY_LOW_REVIEW_REQUIRED,
            "FIDELITY_STANDARD": FIDELITY_STANDARD,
            "LIFECYCLE_AGING": LIFECYCLE_AGING,
            "LIFECYCLE_DEFERRED_NOT_NOW": LIFECYCLE_DEFERRED_NOT_NOW,
            "LIFECYCLE_SETTLED_DECLINED": LIFECYCLE_SETTLED_DECLINED,
            "VALID_OMISSION_CLAIM_TYPES": VALID_OMISSION_CLAIM_TYPES,
            "VALID_OMISSION_LIFECYCLES": VALID_OMISSION_LIFECYCLES,
            "FidelityTierCalibration": FidelityTierCalibration,
            "OmissionLedger": OmissionLedger,
            "OmissionLedgerEntry": OmissionLedgerEntry,
            "PopulationConservationAudit": PopulationConservationAudit,
            "RefillCalibrationTrial": RefillCalibrationTrial,
            "RegenerationConsultationVerdict": RegenerationConsultationVerdict,
        }[name]
    if name in {
        "ClaimPointerCoverageAudit",
        "CompactedLogSeekTable",
        "SeekResolutionResult",
        "SeekTableEntry",
    }:
        from .compacted_log_seek_table import (
            ClaimPointerCoverageAudit,
            CompactedLogSeekTable,
            SeekResolutionResult,
            SeekTableEntry,
        )

        return {
            "ClaimPointerCoverageAudit": ClaimPointerCoverageAudit,
            "CompactedLogSeekTable": CompactedLogSeekTable,
            "SeekResolutionResult": SeekResolutionResult,
            "SeekTableEntry": SeekTableEntry,
        }[name]
    if name in {
        "DEFAULT_LOSS_BUCKETS",
        "RetentionSample",
        "TailDistributionStats",
        "TailSLABreachAlert",
        "TailSLAConfig",
        "TailWeightedRetentionTelemetry",
        "TenantTailReport",
    }:
        from .tail_retention_telemetry import (
            DEFAULT_LOSS_BUCKETS,
            RetentionSample,
            TailDistributionStats,
            TailSLABreachAlert,
            TailSLAConfig,
            TailWeightedRetentionTelemetry,
            TenantTailReport,
        )

        return {
            "DEFAULT_LOSS_BUCKETS": DEFAULT_LOSS_BUCKETS,
            "RetentionSample": RetentionSample,
            "TailDistributionStats": TailDistributionStats,
            "TailSLABreachAlert": TailSLABreachAlert,
            "TailSLAConfig": TailSLAConfig,
            "TailWeightedRetentionTelemetry": TailWeightedRetentionTelemetry,
            "TenantTailReport": TenantTailReport,
        }[name]
    if name in {
        "CONDITION_UNKNOWN",
        "CONDITION_VERIFIED_ABSENT",
        "CONDITION_VERIFIED_PRESENT",
        "OP_ABSENT",
        "OP_EQ",
        "OP_GT",
        "OP_GTE",
        "OP_IN",
        "OP_LT",
        "OP_LTE",
        "OP_NE",
        "OP_NOT_IN",
        "OP_PRESENT",
        "VALID_GUARD_OPERATORS",
        "ConditionCarryingGuard",
        "CounterfactualTargetScope",
        "EnvironmentalPredicate",
        "GuardedScopedCorrection",
        "PortabilityTestResult",
        "PromotionPortabilityTester",
        "ReadGuardEvaluation",
    }:
        from .condition_read_guards import (
            CONDITION_UNKNOWN,
            CONDITION_VERIFIED_ABSENT,
            CONDITION_VERIFIED_PRESENT,
            OP_ABSENT,
            OP_EQ,
            OP_GT,
            OP_GTE,
            OP_IN,
            OP_LT,
            OP_LTE,
            OP_NE,
            OP_NOT_IN,
            OP_PRESENT,
            VALID_GUARD_OPERATORS,
            ConditionCarryingGuard,
            CounterfactualTargetScope,
            EnvironmentalPredicate,
            GuardedScopedCorrection,
            PortabilityTestResult,
            PromotionPortabilityTester,
            ReadGuardEvaluation,
        )

        return {
            "CONDITION_UNKNOWN": CONDITION_UNKNOWN,
            "CONDITION_VERIFIED_ABSENT": CONDITION_VERIFIED_ABSENT,
            "CONDITION_VERIFIED_PRESENT": CONDITION_VERIFIED_PRESENT,
            "OP_ABSENT": OP_ABSENT,
            "OP_EQ": OP_EQ,
            "OP_GT": OP_GT,
            "OP_GTE": OP_GTE,
            "OP_IN": OP_IN,
            "OP_LT": OP_LT,
            "OP_LTE": OP_LTE,
            "OP_NE": OP_NE,
            "OP_NOT_IN": OP_NOT_IN,
            "OP_PRESENT": OP_PRESENT,
            "VALID_GUARD_OPERATORS": VALID_GUARD_OPERATORS,
            "ConditionCarryingGuard": ConditionCarryingGuard,
            "CounterfactualTargetScope": CounterfactualTargetScope,
            "EnvironmentalPredicate": EnvironmentalPredicate,
            "GuardedScopedCorrection": GuardedScopedCorrection,
            "PortabilityTestResult": PortabilityTestResult,
            "PromotionPortabilityTester": PromotionPortabilityTester,
            "ReadGuardEvaluation": ReadGuardEvaluation,
        }[name]
    if name in {
        "TAG_READ_NOT_USED",
        "TAG_USED",
        "CitedSourceClaim",
        "ExclusionRecord",
        "FramingRecord",
        "PendingActionDependency",
        "RuledOutRecord",
        "StrikeClaimVerdict",
        "StrikeTestAuditor",
        "StrikeTestReport",
        "SummarySentenceSupport",
    }:
        from .strike_test_provenance import (
            TAG_READ_NOT_USED,
            TAG_USED,
            CitedSourceClaim,
            ExclusionRecord,
            FramingRecord,
            PendingActionDependency,
            RuledOutRecord,
            StrikeClaimVerdict,
            StrikeTestAuditor,
            StrikeTestReport,
            SummarySentenceSupport,
        )

        return {
            "TAG_READ_NOT_USED": TAG_READ_NOT_USED,
            "TAG_USED": TAG_USED,
            "CitedSourceClaim": CitedSourceClaim,
            "ExclusionRecord": ExclusionRecord,
            "FramingRecord": FramingRecord,
            "PendingActionDependency": PendingActionDependency,
            "RuledOutRecord": RuledOutRecord,
            "StrikeClaimVerdict": StrikeClaimVerdict,
            "StrikeTestAuditor": StrikeTestAuditor,
            "StrikeTestReport": StrikeTestReport,
            "SummarySentenceSupport": SummarySentenceSupport,
        }[name]
    if name in {
        "DERIVED_STATE_RESOLVED",
        "DERIVED_STATE_STILL_BLOCKS",
        "DERIVED_STATE_UNATTESTED_STALE",
        "VALID_ATTESTATION_VERDICTS",
        "VERDICT_RESOLVED",
        "VERDICT_STILL_BLOCKS",
        "AttestationObservation",
        "ConditionAttestationChain",
        "FoldedConditionState",
        "GroundedConditionSpec",
    }:
        from .condition_attestation_chains import (
            DERIVED_STATE_RESOLVED,
            DERIVED_STATE_STILL_BLOCKS,
            DERIVED_STATE_UNATTESTED_STALE,
            VALID_ATTESTATION_VERDICTS,
            VERDICT_RESOLVED,
            VERDICT_STILL_BLOCKS,
            AttestationObservation,
            ConditionAttestationChain,
            FoldedConditionState,
            GroundedConditionSpec,
        )

        return {
            "DERIVED_STATE_RESOLVED": DERIVED_STATE_RESOLVED,
            "DERIVED_STATE_STILL_BLOCKS": DERIVED_STATE_STILL_BLOCKS,
            "DERIVED_STATE_UNATTESTED_STALE": DERIVED_STATE_UNATTESTED_STALE,
            "VALID_ATTESTATION_VERDICTS": VALID_ATTESTATION_VERDICTS,
            "VERDICT_RESOLVED": VERDICT_RESOLVED,
            "VERDICT_STILL_BLOCKS": VERDICT_STILL_BLOCKS,
            "AttestationObservation": AttestationObservation,
            "ConditionAttestationChain": ConditionAttestationChain,
            "FoldedConditionState": FoldedConditionState,
            "GroundedConditionSpec": GroundedConditionSpec,
        }[name]
    if name in {
        "DRIFT_ENTITY_SUBSTITUTION",
        "DRIFT_HESITATION_ERASURE",
        "DRIFT_METRIC_SUBSTITUTION",
        "DRIFT_SCOPE_NARROWING",
        "VALID_INTENT_DRIFT_KINDS",
        "IntentFidelityAnchor",
        "IntentFidelityAuditor",
        "IntentSubstitutionFinding",
    }:
        from .intent_fidelity_anchor import (
            DRIFT_ENTITY_SUBSTITUTION,
            DRIFT_HESITATION_ERASURE,
            DRIFT_METRIC_SUBSTITUTION,
            DRIFT_SCOPE_NARROWING,
            VALID_INTENT_DRIFT_KINDS,
            IntentFidelityAnchor,
            IntentFidelityAuditor,
            IntentSubstitutionFinding,
        )

        return {
            "DRIFT_ENTITY_SUBSTITUTION": DRIFT_ENTITY_SUBSTITUTION,
            "DRIFT_HESITATION_ERASURE": DRIFT_HESITATION_ERASURE,
            "DRIFT_METRIC_SUBSTITUTION": DRIFT_METRIC_SUBSTITUTION,
            "DRIFT_SCOPE_NARROWING": DRIFT_SCOPE_NARROWING,
            "VALID_INTENT_DRIFT_KINDS": VALID_INTENT_DRIFT_KINDS,
            "IntentFidelityAnchor": IntentFidelityAnchor,
            "IntentFidelityAuditor": IntentFidelityAuditor,
            "IntentSubstitutionFinding": IntentSubstitutionFinding,
        }[name]
    if name in {
        "AsymmetricAuditBaseline",
        "BaselineClaimRecord",
        "RewriteConstraintAuditVerdict",
    }:
        from .asymmetric_audit_baseline import (
            AsymmetricAuditBaseline,
            BaselineClaimRecord,
            RewriteConstraintAuditVerdict,
        )

        return {
            "AsymmetricAuditBaseline": AsymmetricAuditBaseline,
            "BaselineClaimRecord": BaselineClaimRecord,
            "RewriteConstraintAuditVerdict": RewriteConstraintAuditVerdict,
        }[name]
    if name in {
        "COMPACTION_RECEIPT_EXEMPT_TAG",
        "DROP_REASON_DUPLICATE_REDUNDANT",
        "DROP_REASON_EXPIRED_TTL",
        "DROP_REASON_FOLDED_INTO_SUMMARY",
        "DROP_REASON_LOW_SALIENCE_EVICTED",
        "DROP_REASON_POLICY_EXCLUDED",
        "VALID_COMPACTION_DROP_REASONS",
        "CompactionPassReceipt",
        "CompactionProvenanceError",
        "CompactionProvenanceLedger",
        "CompactionReconciliationVerdict",
        "DropTombstone",
    }:
        from .compaction_provenance import (
            COMPACTION_RECEIPT_EXEMPT_TAG,
            DROP_REASON_DUPLICATE_REDUNDANT,
            DROP_REASON_EXPIRED_TTL,
            DROP_REASON_FOLDED_INTO_SUMMARY,
            DROP_REASON_LOW_SALIENCE_EVICTED,
            DROP_REASON_POLICY_EXCLUDED,
            VALID_COMPACTION_DROP_REASONS,
            CompactionPassReceipt,
            CompactionProvenanceError,
            CompactionProvenanceLedger,
            CompactionReconciliationVerdict,
            DropTombstone,
        )

        return {
            "COMPACTION_RECEIPT_EXEMPT_TAG": COMPACTION_RECEIPT_EXEMPT_TAG,
            "DROP_REASON_DUPLICATE_REDUNDANT": DROP_REASON_DUPLICATE_REDUNDANT,
            "DROP_REASON_EXPIRED_TTL": DROP_REASON_EXPIRED_TTL,
            "DROP_REASON_FOLDED_INTO_SUMMARY": DROP_REASON_FOLDED_INTO_SUMMARY,
            "DROP_REASON_LOW_SALIENCE_EVICTED": DROP_REASON_LOW_SALIENCE_EVICTED,
            "DROP_REASON_POLICY_EXCLUDED": DROP_REASON_POLICY_EXCLUDED,
            "VALID_COMPACTION_DROP_REASONS": VALID_COMPACTION_DROP_REASONS,
            "CompactionPassReceipt": CompactionPassReceipt,
            "CompactionProvenanceError": CompactionProvenanceError,
            "CompactionProvenanceLedger": CompactionProvenanceLedger,
            "CompactionReconciliationVerdict": CompactionReconciliationVerdict,
            "DropTombstone": DropTombstone,
        }[name]
    raise AttributeError(name)
