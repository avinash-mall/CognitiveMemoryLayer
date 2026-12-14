"""Hippocampal encoding, write gating, redaction, and version-pinned evidence pointers."""

from .clock_provenance import (
    ClockAnchor,
    ClockTier,
    ScopedIntervalResult,
    ScopeViolationRecord,
    audit_clock_anchors,
    classify_absence_semantics,
    compute_scoped_interval,
)
from .revision_pointers import (
    RevisionResolutionResult,
    SourceRevisionRegistry,
    VersionPinnedPointer,
    check_dual_surface_reachability,
    compute_revision_hash,
)

__all__ = [
    "ClockAnchor",
    "ClockTier",
    "RevisionResolutionResult",
    "ScopeViolationRecord",
    "ScopedIntervalResult",
    "SourceRevisionRegistry",
    "VersionPinnedPointer",
    "audit_clock_anchors",
    "check_dual_surface_reachability",
    "classify_absence_semantics",
    "compute_revision_hash",
    "compute_scoped_interval",
]
