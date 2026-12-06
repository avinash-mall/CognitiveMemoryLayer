"""Phase I-8: Weight Adaptation Interface (Dynamic LoRA Adapter Routing).

Routes queries to specialized runtime LoRA adapters (synaptic plasticity)
based on query intent, domain context tags, and tenant adapter mappings.
Works with vLLM multi-LoRA serving (`model=adapter_id` / `extra_body.lora_request`)
and local white-box `MultiTenantLoRALinear` adapters.
"""

from __future__ import annotations


class DynamicLoRARouter:
    """Selects runtime LoRA adapters for task- or tenant-specific synaptic plasticity."""

    def __init__(self, domain_adapters: dict[str, str] | None = None) -> None:
        self.domain_adapters: dict[str, str] = (
            dict(domain_adapters)
            if domain_adapters is not None
            else {
                "temporal_query": "cml-lora-temporal-v1",
                "multi_hop": "cml-lora-multihop-v1",
                "constraint_check": "cml-lora-constraint-v1",
                "cognitive": "cml-lora-theory-of-mind-v1",
            }
        )
        self._tenant_adapters: dict[str, str] = {}
        self._registered_adapters: dict[str, str] = {}

    def register_tenant_adapter(self, tenant_id: str, adapter_id: str) -> None:
        """Register a dedicated plastic LoRA adapter for a tenant."""
        self._tenant_adapters[tenant_id] = adapter_id
        self._registered_adapters[adapter_id] = f"tenant:{tenant_id}"

    def register_adapter(self, adapter_id: str, domain: str = "custom") -> None:
        """Register a trained LoRA adapter available on the local runtime or serving backend."""
        self._registered_adapters[adapter_id] = domain

    def list_adapters(self) -> dict[str, str]:
        """Return mapping of registered/configured adapter labels to adapter IDs."""
        out: dict[str, str] = dict(self.domain_adapters)
        for tenant_id, adapter_id in self._tenant_adapters.items():
            out[f"tenant:{tenant_id}"] = adapter_id
        for adapter_id, domain in self._registered_adapters.items():
            if adapter_id not in out.values():
                out[domain] = adapter_id
        return out

    def route(
        self,
        *,
        tenant_id: str | None = None,
        intent: str | None = None,
        is_mentalizing: bool = False,
        registered_only: bool = False,
    ) -> tuple[str | None, str | None]:
        """Return (adapter_id, domain_name) for the given query context."""
        if tenant_id and tenant_id in self._tenant_adapters:
            return self._tenant_adapters[tenant_id], f"tenant:{tenant_id}"

        if is_mentalizing and "cognitive" in self.domain_adapters:
            aid = self.domain_adapters["cognitive"]
            if not registered_only or aid in self._registered_adapters:
                return aid, "cognitive"

        norm_intent = (intent or "").lower().strip()
        if norm_intent in self.domain_adapters:
            aid = self.domain_adapters[norm_intent]
            if not registered_only or aid in self._registered_adapters:
                return aid, norm_intent

        return None, None
