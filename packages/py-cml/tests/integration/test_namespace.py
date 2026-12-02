"""Integration tests: namespace (with_namespace)."""

import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_with_namespace_write_read(live_client):
    """with_namespace('ns1'), write, read and verify strict cross-namespace isolation."""
    ns_a = live_client.with_namespace("integration-ns-alpha")
    ns_b = live_client.with_namespace("integration-ns-beta")
    w_a = await ns_a.write("Alpha namespace exclusive deployment secret token_alpha_99")
    w_b = await ns_b.write("Beta namespace exclusive workflow runbook beta_77")
    assert w_a.chunks_created > 0
    assert w_b.chunks_created > 0

    r_a = await ns_a.read("exclusive")
    assert r_a.total_count >= 1
    assert any("Alpha namespace" in m.text for m in r_a.memories)
    assert all("Beta namespace" not in m.text for m in r_a.memories)
