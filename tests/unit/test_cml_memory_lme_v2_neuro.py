from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from evaluation.longmemeval_v2.memory_modules.cml_memory import (
    CMLMemory,
    _extract_query_ui_targets,
    _parse_axtree_state,
    _render_query_anchored_axtree,
    _verify_environment_premises,
)


def _make_memory(tmp_path: Any, **retrieval_overrides: Any) -> CMLMemory:
    retrieval_params: dict[str, Any] = {
        "enable_query_expansion": False,
        "enable_vision_query": False,
        "max_workflows": 3,
        "max_state_slices": 4,
        "slice_radius": 0,
        "center_axtree_max_chars": 9000,
    }
    retrieval_params.update(retrieval_overrides)
    mem = CMLMemory(
        {
            "workspace_dir": str(tmp_path / "ws"),
            "cml_params": {
                "base_url": "http://127.0.0.1:8000",
                "api_key": "test-key",
                "enable_windowed_consolidation": False,
            },
            "retrieval_params": retrieval_params,
        }
    )
    # Stub CML HTTP writes/consolidate so tests run completely offline
    mem._cml_write_batch = MagicMock()  # type: ignore[method-assign]
    mem._cml_consolidate_windowed = MagicMock()  # type: ignore[method-assign]
    return mem


def _make_state(
    idx: int,
    *,
    title: str,
    url: str,
    lines: list[str],
    action: str | None = None,
    thoughts: str = "",
) -> dict[str, Any]:
    ax = "\n".join([f"[1] RootWebArea '{title}', focused", *lines])
    return {
        "state_index": idx,
        "step": idx,
        "url": url,
        "text": ax,
        "action": action,
        "thoughts": thoughts,
    }


def test_cml_read_preserves_warnings_and_retrieval_meta_and_flows_to_query(tmp_path: Any) -> None:
    mem = _make_memory(tmp_path)
    traj = {
        "id": "traj_meta",
        "goal": "Inspect incident form",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Incident | ServiceNow",
                url="https://dev.service-now.com/incident.do",
                lines=["[10] button 'Update'", "[11] textbox 'Number' value='INC001'"],
            )
        ],
    }
    mem.insert([traj])

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "memories": [
            {
                "text": "Incident Update button observation",
                "relevance": 0.9,
                "type": "observation",
                "metadata": {
                    "trajectory_id": "traj_meta",
                    "lme_kind": "state",
                    "state_index": 0,
                },
            }
        ],
        "constraints": [],
        "warnings": ["Evidence coverage is sparse for requested filter."],
        "retrieval_meta": {
            "ca1_reality_monitor": {
                "status": "uncertain",
                "reason": "Partial temporal mismatch flagged by CA1RealityMonitor.",
            },
            "low_confidence": True,
        },
    }
    mem._http_client.post = MagicMock(return_value=mock_resp)  # type: ignore[method-assign]

    # Backward-compatible 2-tuple return on _cml_read
    mems, cons = mem._cml_read(
        "Update button",
        max_results=5,
        namespace=mem._active_namespace or "",
    )
    assert len(mems) == 1
    assert cons == []
    assert mem._last_read_meta_local.last["warnings"] == [
        "Evidence coverage is sparse for requested filter."
    ]
    assert mem._last_read_meta_local.last["retrieval_meta"]["low_confidence"] is True

    # Signals flow into verifier_lines & post_query_hook during query()
    items = mem.query("What is on the Incident page?")
    full_text = "\n".join(it["value"] for it in items if it["type"] == "text")
    assert "CML Metacognitive & Reality-Monitor Signals" in full_text
    assert "Evidence coverage is sparse for requested filter." in full_text
    assert "Partial temporal mismatch flagged by CA1RealityMonitor." in full_text

    diag = mem.post_query_hook(query="q", query_image=None, memory_context=items)
    assert diag is not None
    assert diag["cml_server_signals"]


def test_canonical_ecphory_rescues_elsewhere_state_without_false_warning(tmp_path: Any) -> None:
    mem = _make_memory(tmp_path, max_state_slices=2)
    traj_retrieved = {
        "id": "traj_home",
        "goal": "Open home dashboard",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Home | ServiceNow",
                url="https://dev.service-now.com/home.do",
                lines=["[10] link 'Self-Service'", "[11] button 'Filter Navigator'"],
            )
        ],
    }
    traj_other = {
        "id": "traj_inc",
        "goal": "Open incident record",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Incident | ServiceNow",
                url="https://dev.service-now.com/incident.do",
                lines=[
                    "[20] heading 'Incident'",
                    "[21] button 'Resolve Incident'",
                    "[22] textbox 'Short description' value='VPN down'",
                ],
            )
        ],
    }
    mem.insert([traj_retrieved, traj_other])

    hs = mem._haystacks[mem._active_namespace or ""]
    report = _verify_environment_premises(
        query="Where is the 'Resolve Incident' button on ServiceNow?",
        retrieved_tids=["traj_home"],
        premises_by_state=hs["premises"],
        all_haystack_tids=hs["trajectory_order"],
    )
    assert report["warnings"] == []
    assert report["diagnostic_contradictions"] == []
    assert report["rescued_states"] == [("traj_inc", 0)]
    assert any("Resolve Incident" in v for v in report["verified"])

    # In full query(), even if CML only returns traj_home, traj_inc state 0 is promoted into selected_slices
    mem._cml_read_with_meta = MagicMock(  # type: ignore[method-assign]
        return_value=(
            [
                {
                    "text": "Home dashboard",
                    "relevance": 0.9,
                    "type": "observation",
                    "metadata": {
                        "trajectory_id": "traj_home",
                        "lme_kind": "state",
                        "state_index": 0,
                    },
                }
            ],
            [],
            [],
            {},
        )
    )
    items = mem.query("Where is the 'Resolve Incident' button on ServiceNow?")
    joined = "\n".join(it["value"] for it in items if it["type"] == "text")
    assert "[PREMISE WARNING]" not in joined
    assert "traj_inc" in joined
    assert "Resolve Incident" in joined
    diag = mem.post_query_hook(query="q", query_image=None, memory_context=items)
    assert diag is not None
    assert ("traj_inc", 0) in diag["rescued_states"]
    assert any(s["trajectory_id"] == "traj_inc" for s in diag["selected_state_slices"])


def test_diagnostic_contradiction_absent_control_and_generic_guard(tmp_path: Any) -> None:
    mem = _make_memory(tmp_path, max_workflows=3, max_state_slices=4, center_axtree_max_chars=9000)
    big_padding = [f"[{100 + i}] button 'Extra Action {i}'" for i in range(180)]
    trajs = [
        {
            "id": "traj_inc",
            "goal": "Check Incident page",
            "outcome": "SUCCESS",
            "states": [
                _make_state(
                    0,
                    title="Incident | ServiceNow",
                    url="https://dev.service-now.com/incident.do",
                    lines=["[10] button 'Update'", "[11] button 'Submit'", *big_padding],
                )
            ],
        },
        {
            "id": "traj_d1",
            "goal": "Distractor 1",
            "outcome": "SUCCESS",
            "states": [
                _make_state(
                    0,
                    title="Catalog | ServiceNow",
                    url="https://dev.service-now.com/catalog.do",
                    lines=["[30] button 'Order Now'"],
                )
            ],
        },
        {
            "id": "traj_d2",
            "goal": "Distractor 2",
            "outcome": "SUCCESS",
            "states": [
                _make_state(
                    0,
                    title="Users | ServiceNow",
                    url="https://dev.service-now.com/users.do",
                    lines=["[40] button 'New User'"],
                )
            ],
        },
    ]
    mem.insert(trajs)

    mem._cml_read_with_meta = MagicMock(  # type: ignore[method-assign]
        return_value=(
            [
                {
                    "text": "Incident page",
                    "relevance": 0.92,
                    "type": "observation",
                    "metadata": {
                        "trajectory_id": "traj_inc",
                        "lme_kind": "state",
                        "state_index": 0,
                    },
                },
                {
                    "text": "Catalog page",
                    "relevance": 0.85,
                    "type": "observation",
                    "metadata": {"trajectory_id": "traj_d1", "lme_kind": "state", "state_index": 0},
                },
                {
                    "text": "Users page",
                    "relevance": 0.80,
                    "type": "observation",
                    "metadata": {"trajectory_id": "traj_d2", "lme_kind": "state", "state_index": 0},
                },
            ],
            [],
            [],
            {},
        )
    )

    # Case A: Absent specific named control on observed page -> keeps ALL slices/workflows + enriches bottom metacognitive block
    items = mem.query(
        "On the ServiceNow Incident page, how do I click the 'Quantum Teleport' button?"
    )
    text_items = [it["value"] for it in items if it["type"] == "text"]
    assert text_items[-1].startswith("## Metacognitive Source-Monitoring & Premise Check")
    assert "Quantum Teleport" in text_items[-1]
    assert "ABSENT across all observed sessions" in text_items[-1]
    assert "Update" in text_items[-1]
    assert "Observed Premise Disconfirmation (Recall-to-Reject)" in text_items[-1]
    assert "True Unobserved Target" in text_items[-1]

    diag = mem.post_query_hook(query="q", query_image=None, memory_context=items)
    assert diag is not None
    # Zero slice/workflow pruning: all 3 retrieved workflows & 3 state slices remain intact!
    assert len(diag["selected_workflow_trajectories"]) == 3
    assert len(diag["selected_state_slices"]) == 3
    assert diag["diagnostic_contradictions"]

    # Generic English nouns ("status", "page", "value") MUST NOT trigger diagnostic_contradictions
    hs = mem._haystacks[mem._active_namespace or ""]
    for generic in (
        "status",
        "page",
        "value",
        "button",
        "form",
        "list",
        "item",
        "user",
        "table",
        "menu",
        "section",
        "option",
    ):
        rep = _verify_environment_premises(
            query=f"On the ServiceNow Incident page, what is the '{generic}'?",
            retrieved_tids=["traj_inc"],
            premises_by_state=hs["premises"],
            all_haystack_tids=hs["trajectory_order"],
        )
        assert rep["diagnostic_contradictions"] == [], f"False trigger on generic '{generic}'"


def test_diagnostic_contradiction_readonly_disabled_all_states_vs_conditional(
    tmp_path: Any,
) -> None:
    mem = _make_memory(tmp_path)
    traj_ro = {
        "id": "traj_ro",
        "goal": "Inspect incident form",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Incident | ServiceNow",
                url="https://dev.service-now.com/incident.do",
                lines=[
                    "[10] textbox 'Number' value='INC001', readonly",
                    "[11] button 'Submit', disabled=True",
                ],
            ),
            _make_state(
                1,
                title="Incident | ServiceNow",
                url="https://dev.service-now.com/incident.do",
                lines=[
                    "[10] textbox 'Number' value='INC001', readonly",
                    "[11] button 'Submit'",  # enabled in state 1!
                ],
            ),
        ],
    }
    mem.insert([traj_ro])
    hs = mem._haystacks[mem._active_namespace or ""]

    # Case B fires when 'Number' is readonly in EVERY observed state
    rep_ro = _verify_environment_premises(
        query="How do I edit the 'Number' field on the Incident form?",
        retrieved_tids=["traj_ro"],
        premises_by_state=hs["premises"],
        all_haystack_tids=hs["trajectory_order"],
    )
    assert len(rep_ro["diagnostic_contradictions"]) == 1
    assert "READONLY" in rep_ro["diagnostic_contradictions"][0]

    # Case B must NOT fire when 'Submit' is disabled in state 0 but enabled in state 1
    rep_cond = _verify_environment_premises(
        query="How do I click the 'Submit' button on the Incident form?",
        retrieved_tids=["traj_ro"],
        premises_by_state=hs["premises"],
        all_haystack_tids=hs["trajectory_order"],
    )
    assert rep_cond["diagnostic_contradictions"] == []


def test_render_query_anchored_axtree_preserves_action_context_and_structural_lines() -> None:
    filler = "\n".join(
        f"[{200 + i}] StaticText 'Noise row {i} with padding content'" for i in range(400)
    )
    raw_ax = "\n".join(
        [
            "[1] RootWebArea 'Change Request | ServiceNow', focused",
            "[2] navigation 'Breadcrumb'",
            "[3] tablist ''",
            "[4] tab 'Schedule', selected=True",
            "[5] heading 'Planning Details'",
            filler,
            "[601] textbox 'Assignment group' value='Cloud Ops', required",
            "[602] checkbox 'Cab required', checked=True",
            "[603] button 'Request Approval', disabled=True",
            "[604] alert 'Mandatory fields must be populated'",
            "[605] status 'Draft state saved'",
            "[606] button 'Save Intermediate'",
        ]
    )
    parsed = _parse_axtree_state(raw_ax)
    rendered = _render_query_anchored_axtree(
        raw_ax,
        query="What is on the Change Request page?",
        max_chars=2400,
        precleaned_lines=parsed["raw_lines"],
        action_context="click('606') -> button 'Save Intermediate'",
    )
    assert "navigation 'Breadcrumb'" in rendered
    assert "tab 'Schedule', selected=True" in rendered
    assert "heading 'Planning Details'" in rendered
    assert "Assignment group" in rendered
    assert "Cab required" in rendered
    assert "Request Approval" in rendered
    assert "alert 'Mandatory fields must be populated'" in rendered
    assert "status 'Draft state saved'" in rendered
    assert "Save Intermediate" in rendered


def test_procedural_workflow_45_lines_and_transition_context(tmp_path: Any) -> None:
    mem = _make_memory(tmp_path)
    # Build a 44-step trajectory (45 states -> 44 actions)
    states = []
    for i in range(45):
        states.append(
            _make_state(
                i,
                title=f"WorkArena Step {i}",
                url=f"https://dev.service-now.com/step_{i}",
                lines=[
                    f"[{10 + i}] button 'StepBtn{i}'",
                    f"[{100 + i}] textbox 'Field{i}' value='v{i}'",
                ],
                action=f"click('{9 + i}')",
            )
        )
    states[0]["action"] = None
    traj = {
        "id": "traj_long_proc",
        "goal": "Configure multi-step WorkArena workflow",
        "outcome": "SUCCESS",
        "states": states,
    }
    mem.insert([traj])
    mem._cml_read_with_meta = MagicMock(  # type: ignore[method-assign]
        return_value=(
            [
                {
                    "text": "WorkArena workflow",
                    "relevance": 0.95,
                    "type": "procedure",
                    "metadata": {
                        "trajectory_id": "traj_long_proc",
                        "lme_kind": "workflow",
                        "state_index": -1,
                    },
                }
            ],
            [],
            [],
            {},
        )
    )

    items = mem.query("How to configure the WorkArena workflow steps?")
    wf_block = next(
        it["value"] for it in items if it["type"] == "text" and "Workflow Memory 1" in it["value"]
    )
    # Ensure per-step transition retains page/context -> action -> outcome and >35 lines are preserved
    assert "[WorkArena Step 0" in wf_block
    assert "40." in wf_block
    assert "44." in wf_block


def test_bitemporal_dynamic_supersession_and_latest_session_headers(tmp_path: Any) -> None:
    mem = _make_memory(tmp_path, max_state_slices=3, slice_radius=0)
    traj_old = {
        "id": "traj_old",
        "goal": "Check cart item price",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Shopping Cart | Store",
                url="https://shop.local/checkout/cart?step=1",
                lines=["[10] StaticText 'Total: $50'", "[11] button 'Update Cart'"],
            )
        ],
    }
    traj_new = {
        "id": "traj_new",
        "goal": "Update cart item price",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Shopping Cart | Store",
                url="https://shop.local/checkout/cart?step=2",
                lines=["[10] StaticText 'Total: $75'", "[11] button 'Update Cart'"],
            )
        ],
    }
    mem.insert([traj_old, traj_new])

    # Server returns traj_old with slightly higher raw relevance (0.90 vs 0.88);
    # chronological supersession tie-breaker (1.08x on traj_new) makes traj_new outrank traj_old!
    mem._cml_read_with_meta = MagicMock(  # type: ignore[method-assign]
        return_value=(
            [
                {
                    "text": "Cart old",
                    "relevance": 0.90,
                    "type": "observation",
                    "metadata": {
                        "trajectory_id": "traj_old",
                        "lme_kind": "state",
                        "state_index": 0,
                    },
                },
                {
                    "text": "Cart new",
                    "relevance": 0.88,
                    "type": "observation",
                    "metadata": {
                        "trajectory_id": "traj_new",
                        "lme_kind": "state",
                        "state_index": 0,
                    },
                },
            ],
            [],
            [],
            {},
        )
    )

    items_dyn = mem.query("What is the current Shopping Cart total?")
    diag_dyn = mem.post_query_hook(query="q", query_image=None, memory_context=items_dyn)
    assert diag_dyn is not None
    assert diag_dyn["is_dynamic_current_query"] is True
    assert diag_dyn["selected_state_slices"][0]["trajectory_id"] == "traj_new"
    assert diag_dyn["selected_workflow_trajectories"][0] == "traj_new"

    joined_dyn = "\n".join(it["value"] for it in items_dyn if it["type"] == "text")
    assert "session_order=2/2" in joined_dyn
    assert "session_order=1/2" in joined_dyn
    assert "trajectory=traj_new, session_order=2/2, center_state=0" in joined_dyn
    assert "[LATEST OBSERVED SESSION FOR PAGE]" in joined_dyn
    # Only traj_new UI State Slice should carry [LATEST OBSERVED SESSION FOR PAGE], not traj_old
    old_line = next(
        ln
        for ln in joined_dyn.splitlines()
        if "### UI State Slice" in ln and "trajectory=traj_old," in ln
    )
    new_line = next(
        ln
        for ln in joined_dyn.splitlines()
        if "### UI State Slice" in ln and "trajectory=traj_new," in ln
    )
    assert "[LATEST OBSERVED SESSION FOR PAGE]" not in old_line
    assert "[LATEST OBSERVED SESSION FOR PAGE]" in new_line

    # Historical query ("initially") must NOT boost traj_new over traj_old
    items_hist = mem.query("What was the Shopping Cart total initially?")
    diag_hist = mem.post_query_hook(query="q", query_image=None, memory_context=items_hist)
    assert diag_hist is not None
    assert diag_hist["is_dynamic_current_query"] is False
    assert diag_hist["selected_state_slices"][0]["trajectory_id"] == "traj_old"


def test_bitemporal_intratrajectory_step_supersession(tmp_path: Any) -> None:
    mem = _make_memory(tmp_path, max_state_slices=1, slice_radius=0)
    traj = {
        "id": "traj_steps",
        "goal": "Update ticket priority",
        "outcome": "SUCCESS",
        "states": [
            _make_state(
                0,
                title="Incident | ServiceNow",
                url="https://dev.service-now.com/incident.do",
                lines=["[10] combobox 'Priority' value='3 - Moderate'"],
            ),
            _make_state(
                1,
                title="Incident | ServiceNow",
                url="https://dev.service-now.com/incident.do",
                lines=["[10] combobox 'Priority' value='1 - Critical'"],
                action="select_option('10', '1 - Critical')",
            ),
        ],
    }
    mem.insert([traj])
    mem._cml_read_with_meta = MagicMock(  # type: ignore[method-assign]
        return_value=(
            [
                {
                    "text": "Priority moderate",
                    "relevance": 0.90,
                    "type": "observation",
                    "metadata": {
                        "trajectory_id": "traj_steps",
                        "lme_kind": "state",
                        "state_index": 0,
                    },
                },
                {
                    "text": "Priority critical",
                    "relevance": 0.89,
                    "type": "observation",
                    "metadata": {
                        "trajectory_id": "traj_steps",
                        "lme_kind": "state",
                        "state_index": 1,
                    },
                },
            ],
            [],
            [],
            {},
        )
    )

    items = mem.query("What is the current Priority of the incident?")
    diag = mem.post_query_hook(query="q", query_image=None, memory_context=items)
    assert diag is not None
    assert diag["selected_state_slices"][0]["state_index"] == 1
    # Universal bottom-anchored metacognitive block is ALWAYS appended even on non-contradiction queries
    text_items = [it["value"] for it in items if it["type"] == "text"]
    assert text_items[-1].startswith("## Metacognitive Source-Monitoring & Premise Check")
    assert "Observed Premise Disconfirmation (Recall-to-Reject)" in text_items[-1]
    assert "True Unobserved Target" in text_items[-1]


def test_extract_query_ui_targets_strips_formatting_and_wildcards() -> None:
    q = (
        "On the Postmill forum, what happens when clicking 'Resolve Incident' with search '#tag' "
        'and " and wrap your final answer in" or "*wildcard*"? '
        'Format as "field, value; field, value". '
        'Answer ONLY from {"Forum creator", "Admin"}. '
        "Wrap your final answer in \\boxed{}."
    )
    targets = _extract_query_ui_targets(q)
    labels = {t["label"] for t in targets}
    assert "Resolve Incident" in labels
    for bad in (
        "Forum creator",
        "Admin",
        "field, value; field, value",
        "and wrap your final answer in",
        "#tag",
        "*wildcard*",
        "boxed",
    ):
        assert bad not in labels

    q_wrapped_nl = (
        "Where is the 'Bulk Delete' button?\n"
        "Provide your final answer in \\boxed{} and ignore 'field\nand entered'."
    )
    labels_nl = {t["label"] for t in _extract_query_ui_targets(q_wrapped_nl)}
    assert "Bulk Delete" in labels_nl
    assert all("entered" not in lbl for lbl in labels_nl)
