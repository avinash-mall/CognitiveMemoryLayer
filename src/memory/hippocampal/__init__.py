"""Hippocampal encoding, write gating, redaction, and version-pinned evidence pointers."""

from .revision_pointers import (
    RevisionResolutionResult,
    SourceRevisionRegistry,
    VersionPinnedPointer,
    check_dual_surface_reachability,
    compute_revision_hash,
)

__all__ = [
    "RevisionResolutionResult",
    "SourceRevisionRegistry",
    "VersionPinnedPointer",
    "check_dual_surface_reachability",
    "compute_revision_hash",
]
