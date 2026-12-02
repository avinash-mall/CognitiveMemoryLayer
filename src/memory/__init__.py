"""Memory components: working, hippocampal, neocortical, orchestrator."""

__all__ = [
    "HippocampalStore",
    "MemoryOrchestrator",
    "NeocorticalStore",
    "WorkingMemoryManager",
]


def __getattr__(name: str):
    """Lazy exports to avoid package-level import cycles."""
    if name == "HippocampalStore":
        from .hippocampal.store import HippocampalStore

        return HippocampalStore
    if name == "NeocorticalStore":
        from .neocortical.store import NeocorticalStore

        return NeocorticalStore
    if name == "MemoryOrchestrator":
        from .orchestrator import MemoryOrchestrator

        return MemoryOrchestrator
    if name == "WorkingMemoryManager":
        from .working.manager import WorkingMemoryManager

        return WorkingMemoryManager
    raise AttributeError(name)
