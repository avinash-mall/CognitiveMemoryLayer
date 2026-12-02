from __future__ import annotations

import base64
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LME_V2_ROOT = REPO_ROOT / "evaluation" / "longmemeval_v2"
SCRIPTS_ROOT = REPO_ROOT / "evaluation" / "scripts"
for p in (LME_V2_ROOT, SCRIPTS_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from memory_modules.cml_memory import (  # noqa: E402
    CMLMemory,
    _compute_haystack_namespace,
    _render_query_anchored_axtree,
    load_memory,
    save_memory,
)
from run_longmemeval_v2_local import _build_dashboard_compatible_summary  # noqa: E402


def _make_patterned_png(
    path: Path, *, pattern_seed: int, width: int = 32, height: int = 32
) -> Path:
    """Create a deterministic valid RGB PNG on disk without external assets."""
    try:
        from PIL import Image

        img = Image.new("L", (width, height))
        pixels = [
            ((x * (pattern_seed + 3) + y * (pattern_seed * 7 + 5)) % 256)
            for y in range(height)
            for x in range(width)
        ]
        img.putdata(pixels)
        img.save(path, format="PNG")
        return path
    except ImportError:
        raw_rows = bytearray()
        for y in range(height):
            raw_rows.append(0)
            for x in range(width):
                val = (x * (pattern_seed + 3) + y * (pattern_seed * 7 + 5)) % 256
                raw_rows.extend((val, val, val))

        def _chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        idat = zlib.compress(bytes(raw_rows))
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", idat)
            + _chunk(b"IEND", b"")
        )
        path.write_bytes(png_bytes)
        return path


class _MockResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self._payload}")


class MockCMLTransport:
    """Hermetic in-memory fake CML HTTP server supporting write_batch, consolidate_windowed,
    read (with strict namespace & memory_types filtering), and stats."""

    def __init__(self) -> None:
        self.write_batch_calls: list[dict[str, Any]] = []
        self.consolidate_calls: list[dict[str, Any]] = []
        self.read_calls: list[dict[str, Any]] = []
        self.stored_turns: list[dict[str, Any]] = []

    def get(
        self, url: str, headers: dict[str, str] | None = None, timeout: float = 15.0
    ) -> _MockResponse:
        _ = headers, timeout
        if url.endswith("/api/v1/memory/stats"):
            return _MockResponse(200, {"total_memories": len(self.stored_turns)})
        return _MockResponse(404, {"detail": "not found"})

    def post(
        self,
        url: str,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> _MockResponse:
        _ = timeout
        body = dict(json or {})
        hdrs = dict(headers or {})

        if url.endswith("/api/v1/memory/write_batch"):
            self.write_batch_calls.append({"url": url, "json": body, "headers": hdrs})
            turns = list(body.get("turns") or [])
            self.stored_turns.extend(turns)
            return _MockResponse(200, {"written": len(turns)})

        if url.endswith("/api/v1/memory/consolidate_windowed"):
            self.consolidate_calls.append({"url": url, "json": body, "headers": hdrs})
            return _MockResponse(
                200, {"consolidated": True, "episodes_processed": len(self.stored_turns)}
            )

        if url.endswith("/api/v1/memory/read"):
            self.read_calls.append({"url": url, "json": body, "headers": hdrs})
            ns = body.get("namespace")
            m_types = set(body.get("memory_types") or [])
            max_results = int(body.get("max_results") or 10)
            q_tokens = {
                tok for tok in str(body.get("query") or "").lower().split() if len(tok) >= 3
            }

            scored: list[tuple[float, dict[str, Any]]] = []
            constraints: list[dict[str, Any]] = []
            for idx, turn in enumerate(self.stored_turns):
                if ns is not None and turn.get("namespace") != ns:
                    continue
                t_mtype = str(turn.get("memory_type") or "observation")
                if m_types and t_mtype not in m_types:
                    continue
                content = str(turn.get("content") or "")
                low = content.lower()
                hits = sum(1 for tok in q_tokens if tok in low)
                score = 0.35 + (0.65 * hits / max(1, len(q_tokens))) - (0.0001 * idx)
                rec = {
                    "id": turn.get("turn_id", f"m_{idx}"),
                    "text": content,
                    "type": t_mtype,
                    "namespace": turn.get("namespace"),
                    "relevance": round(max(0.05, score), 4),
                    "metadata": dict(turn.get("metadata") or {}),
                }
                scored.append((score, rec))
                if t_mtype in {"gotcha", "constraint"}:
                    constraints.append(rec)

            scored.sort(key=lambda item: item[0], reverse=True)
            return _MockResponse(
                200,
                {
                    "memories": [r for _, r in scored[:max_results]],
                    "constraints": constraints[:6],
                    "retrieval_meta": {"namespace": ns},
                },
            )

        return _MockResponse(404, {"detail": f"Unhandled URL {url}"})


def _attach_mock_transport(mem: CMLMemory, transport: MockCMLTransport) -> CMLMemory:
    mem._get_http_session = lambda: transport  # type: ignore[method-assign]
    return mem


def test_per_haystack_namespace_isolation_and_deduplication(tmp_path: Path) -> None:
    """Verify (1) shared haystack deduplication (LME-V2-Small) skips duplicate ingestion,
    and (2) distinct per-question haystacks (LME-V2-Medium) isolate namespaces cleanly
    without leaking premises or gotchas across questions."""
    transport = MockCMLTransport()
    mem = _attach_mock_transport(
        CMLMemory(
            {
                "workspace_dir": str(tmp_path / "ws"),
                "cml_params": {
                    "base_url": "http://cml.mock",
                    "api_key": "unit-test-key",
                    "tenant_prefix": "lme_unit",
                },
            }
        ),
        transport,
    )

    haystack_a = [
        {
            "id": "traj_inc_1",
            "goal": "Open Incident INC001001 and escalate priority",
            "outcome": "SUCCESS",
            "states": [
                {
                    "state_index": 0,
                    "step": 0,
                    "url": "https://dev1.service-now.com/incident.do",
                    "text": "[1] RootWebArea 'Incident | ServiceNow'\n\t[2] button 'Escalate Incident', clickable\n\t[3] textbox 'Caller' value='Abel Tuter'",
                    "action": None,
                },
                {
                    "state_index": 1,
                    "step": 1,
                    "url": "https://dev1.service-now.com/incident_list.do",
                    "text": "[1] RootWebArea 'Incidents | ServiceNow'\n\t[10] status 'Incident escalated'",
                    "action": "click('2')",
                },
            ],
        }
    ]

    haystack_b = [
        {
            "id": "traj_chg_2",
            "goal": "Attempt Emergency Change approval",
            "outcome": "FAILURE",
            "states": [
                {
                    "state_index": 0,
                    "step": 0,
                    "url": "https://dev1.service-now.com/change_request.do",
                    "text": "[1] RootWebArea 'Change Request | ServiceNow'\n\t[5] button 'Approve CAB', disabled\n\t[6] alert 'CAB freeze window active'",
                    "action": None,
                }
            ],
        }
    ]

    # 1. Insert Haystack A -> writes to CML under deterministic namespace ns_a
    mem.insert(haystack_a)
    ns_a = mem._active_namespace
    assert ns_a is not None and ns_a.startswith("lme_hs_")
    assert len(transport.write_batch_calls) == 1
    assert len(transport.consolidate_calls) == 1
    assert transport.consolidate_calls[0]["json"]["namespace"] == ns_a
    assert transport.consolidate_calls[0]["json"]["use_llm"] is False
    assert all(t["namespace"] == ns_a for t in transport.write_batch_calls[0]["json"]["turns"])

    # 2. Re-insert identical Haystack A (order-invariant / LME-V2-Small shared haystack) -> ZERO new writes!
    mem.insert(list(reversed(haystack_a)))
    assert mem._active_namespace == ns_a
    assert len(transport.write_batch_calls) == 1
    assert len(transport.consolidate_calls) == 1

    # 3. Insert Haystack B (LME-V2-Medium question-specific haystack) -> distinct namespace ns_b
    mem.insert(haystack_b)
    ns_b = mem._active_namespace
    assert ns_b is not None and ns_b.startswith("lme_hs_")
    assert ns_b != ns_a
    assert len(transport.write_batch_calls) == 2
    assert all(t["namespace"] == ns_b for t in transport.write_batch_calls[1]["json"]["turns"])

    # Query while Haystack B is active: must read ONLY ns_b and NOT leak Haystack A's 'Escalate Incident' button
    transport.read_calls.clear()
    ctx_b = mem.query('Is the "Escalate Incident" button available or is "Approve CAB" disabled?')
    assert len(transport.read_calls) >= 2
    assert all(call["json"]["namespace"] == ns_b for call in transport.read_calls)
    gotcha_reads = [
        c for c in transport.read_calls if c["json"].get("memory_types") == ["gotcha", "constraint"]
    ]
    assert len(gotcha_reads) == 1

    joined_b = "\n".join(item["value"] for item in ctx_b if item["type"] == "text")
    assert "CAB freeze window active" in joined_b
    assert '"Escalate Incident"' in joined_b and "ABSENT" in joined_b
    assert "Abel Tuter" not in joined_b

    # Switch back to Haystack A -> zero re-ingestion and clean Haystack A retrieval without CAB freeze leak
    mem.insert(haystack_a)
    assert len(transport.write_batch_calls) == 2
    ctx_a = mem.query('Check the "Escalate Incident" button on the Incident form.')
    joined_a = "\n".join(item["value"] for item in ctx_a if item["type"] == "text")
    assert "CAB freeze window active" not in joined_a
    assert '"Escalate Incident" -> Exact match: button' in joined_a


def test_five_pool_zero_llm_indexing_and_noop_detection(tmp_path: Path) -> None:
    """Verify all 5 pools:
    1. state (observation + visual landmarks + screenshot metadata),
    2. transition (state_transition + TRANSITIONS_VIA Neo4j relation + before/after screenshots),
    3. workflow (procedure for SUCCESS trajectory),
    4. gotcha (FAILURE trap, UI alert banner, disabled/readonly controls, AND no-op action trap),
    5. premise (complete untruncated control & affordance inventory)."""
    scr0 = _make_patterned_png(tmp_path / "step0.png", pattern_seed=1)
    scr1 = _make_patterned_png(tmp_path / "step1.png", pattern_seed=1)
    scr2 = _make_patterned_png(tmp_path / "step2.png", pattern_seed=9)

    transport = MockCMLTransport()
    mem = _attach_mock_transport(
        CMLMemory({"workspace_dir": str(tmp_path / "ws_pools"), "batch_size": 100}),
        transport,
    )

    ax_state_0 = "\n".join(
        [
            "[1] RootWebArea 'Hardware Asset | ServiceNow'",
            "\t[10] heading 'Hardware Asset ALM001'",
            "\t[11] img 'Critical Asset Badge'",
            "\t[12] tab 'General', selected=True",
            "\t[13] tab 'Audit Log', selected=False",
            "\t[14] textbox 'Asset tag' value='ALM001', readonly",
            "\t[15] button 'Retire Asset', disabled",
            "\t[16] button 'Save', clickable",
            "\t[17] combobox 'State' value='In use'",
            "\t\t[18] option 'In use', selected=True",
            "\t\t[19] option 'In stock', selected=False",
        ]
    )
    # State 1: identical URL & AXTree after click('16') -> deterministic NO-OP ACTION TRAP!
    ax_state_1 = ax_state_0
    # State 2: combobox changed + dialog & alert appeared
    ax_state_2 = "\n".join(
        [
            "[1] RootWebArea 'Hardware Asset | ServiceNow'",
            "\t[10] heading 'Hardware Asset ALM001'",
            "\t[12] tab 'General', selected=True",
            "\t[14] textbox 'Asset tag' value='ALM001', readonly",
            "\t[16] button 'Save', clickable",
            "\t[17] combobox 'State' value='In stock'",
            "\t[30] dialog 'Confirm Stockroom Transfer'",
            "\t[31] alert 'Warning: Substate must be verified before transfer'",
        ]
    )

    success_traj = {
        "id": "traj_hw_success",
        "goal": "Move hardware asset ALM001 to In stock",
        "outcome": "SUCCESS",
        "states": [
            {
                "state_index": 0,
                "step": 0,
                "url": "https://sn.local/alm.do?id=1",
                "text": ax_state_0,
                "action": None,
                "screenshot": str(scr0),
            },
            {
                "state_index": 1,
                "step": 1,
                "url": "https://sn.local/alm.do?id=1",
                "text": ax_state_1,
                "action": "click('16')",
                "screenshot": str(scr1),
            },
            {
                "state_index": 2,
                "step": 2,
                "url": "https://sn.local/alm.do?id=1&saved=1",
                "text": ax_state_2,
                "action": "select_option('17', 'In stock')",
                "screenshot": str(scr2),
            },
        ],
    }
    failure_traj = {
        "id": "traj_hw_fail",
        "goal": "Bulk purge retired hardware assets",
        "outcome": "FAILURE",
        "states": [
            {
                "state_index": 0,
                "step": 0,
                "url": "https://sn.local/alm_list.do",
                "text": "[1] RootWebArea 'Hardware Assets | ServiceNow'\n\t[5] alert 'Access denied: Purge role required'",
                "action": None,
            }
        ],
    }

    mem.insert([success_traj, failure_traj])
    turns = transport.stored_turns
    assert len(turns) > 0

    # Pool 1: state observation with visual landmarks + screenshot hash/path
    state_turns = [t for t in turns if t["metadata"].get("lme_kind") == "state"]
    assert state_turns
    s0_turn = next(
        t
        for t in state_turns
        if t["session_id"] == "traj_hw_success" and t["metadata"]["state_index"] == 0
    )
    assert s0_turn["memory_type"] == "observation"
    assert s0_turn["metadata"]["screenshot"] == str(scr0.resolve())
    assert s0_turn["metadata"].get("screenshot_sha1")
    assert any("Critical Asset Badge" in lm for lm in s0_turn["metadata"]["visual_landmarks"])
    assert any("selected_tab: General" in lm for lm in s0_turn["metadata"]["visual_landmarks"])

    # Pool 2: state_transition with TRANSITIONS_VIA Neo4j relation + before/after screenshots
    trans_turns = [t for t in turns if t["metadata"].get("lme_kind") == "transition"]
    assert len(trans_turns) == 2
    t_1_2 = next(
        t
        for t in trans_turns
        if t["metadata"]["pre_state_index"] == 1 and t["metadata"]["post_state_index"] == 2
    )
    assert t_1_2["memory_type"] == "state_transition"
    assert t_1_2["metadata"]["before_screenshot"] == str(scr1.resolve())
    assert t_1_2["metadata"]["after_screenshot"] == str(scr2.resolve())
    rels = t_1_2["metadata"]["relations"]
    assert len(rels) == 1
    assert rels[0]["predicate"] == "TRANSITIONS_VIA"
    assert rels[0]["confidence"] == pytest.approx(0.9)
    assert "Confirm Stockroom Transfer" in t_1_2["content"]
    assert "combobox:State" in t_1_2["content"]

    # Pool 3: workflow procedure ONLY for SUCCESS trajectory (FAILURE goes to gotcha!)
    wf_turns = [t for t in turns if t["metadata"].get("lme_kind") == "workflow"]
    assert len(wf_turns) == 1
    assert wf_turns[0]["session_id"] == "traj_hw_success"
    assert wf_turns[0]["memory_type"] == "procedure"

    # Pool 4: gotcha turns covering all 4 deterministic sources
    gotcha_turns = [t for t in turns if t["memory_type"] == "gotcha"]
    gotcha_sources = {t["metadata"].get("gotcha_source") for t in gotcha_turns}
    assert {
        "failure_trajectory",
        "ui_error_banner",
        "control_restriction",
        "noop_action_trap",
    } <= gotcha_sources

    # Pool 5: untruncated local premise inventory
    ns = mem._active_namespace
    assert ns is not None
    inv0 = mem._haystacks[ns]["premises"][("traj_hw_success", 0)]
    assert any("Save" in b for b in inv0["buttons"])
    assert any("Retire Asset" in d for d in inv0["disabled_controls"])
    assert any("Asset tag" in r for r in inv0["readonly_controls"])
    assert len(inv0["options"]) == 2


def test_query_anchored_axtree_slicing_preserves_deep_middle_lines() -> None:
    """Verify >25,000-char ServiceNow AXTree preserves deep middle lines (±2 context)
    matching query keywords instead of losing them to middle truncation."""
    lines = [
        "[1] RootWebArea 'Change Request | ServiceNow'",
        "\t[2] heading 'Change Request CHG0042'",
    ]
    for i in range(3, 320):
        lines.append(
            f"\t[{i}] textbox 'Generic Filler Field {i:03d}' value='Standard configuration value {i:03d}'"
        )

    # Place target control dead-center around char ~13,500 out of ~27,000 chars
    lines.append("\t[500] section 'CAB Governance Section'")
    lines.append("\t[501] combobox 'Approval Policy' value='Dual Signoff'")
    lines.append("\t[502] textbox 'Cab Delegate' value='Bernard Laboy', readonly")
    lines.append("\t[503] checkbox 'Freeze Override', checked=False")
    lines.append("\t[504] button 'Request Exception', disabled")

    for i in range(600, 920):
        lines.append(f"\t[{i}] link 'Related Knowledge Article KB00{i:04d} Troubleshooting Guide'")

    huge_axtree = "\n".join(lines)
    assert len(huge_axtree) > 25000

    sliced = _render_query_anchored_axtree(
        huge_axtree,
        query='Who is set in the "Cab Delegate" field on this Change Request form, and is it modifiable?',
        target_terms=["Cab Delegate"],
        max_chars=5000,
    )
    assert len(sliced) <= 5000
    assert "RootWebArea 'Change Request | ServiceNow'" in sliced
    # Target line AND ±2 surrounding lines preserved intact!
    assert "combobox 'Approval Policy' value='Dual Signoff'" in sliced
    assert "textbox 'Cab Delegate' value='Bernard Laboy', readonly" in sliced
    assert "checkbox 'Freeze Override', checked=False" in sliced
    assert "button 'Request Exception', disabled" in sliced


def test_premise_and_affordance_verifier_flags_absent_and_restricted_controls(
    tmp_path: Path,
) -> None:
    """Verify top-of-context Premise Verifier distinguishes:
    (a) absent false-premise controls -> [PREMISE WARNING],
    (b) disabled/readonly controls -> [RESTRICTED CONTROL],
    (c) verified active controls -> [VERIFIED]."""
    filler_lines = [
        f"\t[{100 + i}] textbox 'Attribute {i:03d}' value='Value_{i:03d}_padding_for_22k_axtree'"
        for i in range(420)
    ]
    deep_axtree = "\n".join(
        [
            "[1] RootWebArea 'Delete Job | ServiceNow'",
            "\t[2] heading 'Data Management Delete Job'",
            *filler_lines[:210],
            "\t[901] textbox 'Execution Window' value='02:00 UTC', readonly",
            "\t[902] button 'Force Immediate Purge', disabled",
            "\t[903] button 'Preview Records', clickable",
            *filler_lines[210:],
        ]
    )
    assert len(deep_axtree) > 20000

    transport = MockCMLTransport()
    mem = _attach_mock_transport(
        CMLMemory({"workspace_dir": str(tmp_path / "ws_premise")}),
        transport,
    )
    mem.insert(
        [
            {
                "id": "traj_del_job",
                "goal": "Inspect Data Management Delete Job form controls",
                "outcome": "SUCCESS",
                "states": [
                    {
                        "state_index": 0,
                        "step": 0,
                        "url": "https://sn.local/sys_dm_delete.do",
                        "text": deep_axtree,
                        "action": None,
                    }
                ],
            }
        ]
    )

    items = mem.query(
        'On the Delete Job form, can I click "Export to PDF", click "Force Immediate Purge", '
        'edit "Execution Window", or click "Preview Records"?'
    )
    assert items
    first_block = items[0]["value"]
    assert first_block.startswith(
        "## Active Environment Constraints, Gotchas & Premise Verification"
    )
    assert '[PREMISE WARNING] Queried UI target "Export to PDF" is ABSENT' in first_block
    assert '"Force Immediate Purge"' in first_block and "DISABLED" in first_block
    assert '"Execution Window"' in first_block and "READONLY" in first_block
    assert '"Preview Records"' in first_block and "[VERIFIED]" in first_block


def test_multimodal_query_image_matching_and_transition_screenshots(tmp_path: Path) -> None:
    """Verify `query_image` matches target state screenshot (via path and base64 data URL)
    and state-change queries select `(before_screenshot, after_screenshot)` pairs."""
    img_login = _make_patterned_png(tmp_path / "s0_login.png", pattern_seed=2)
    img_catalog = _make_patterned_png(tmp_path / "s1_catalog.png", pattern_seed=17)
    img_checkout = _make_patterned_png(tmp_path / "s2_checkout.png", pattern_seed=43)

    transport = MockCMLTransport()
    mem = _attach_mock_transport(
        CMLMemory({"workspace_dir": str(tmp_path / "ws_mm"), "max_images": 2}),
        transport,
    )
    mem.insert(
        [
            {
                "id": "traj_shop_1",
                "goal": "Apply 4 stars filter and proceed to checkout",
                "outcome": "SUCCESS",
                "states": [
                    {
                        "state_index": 0,
                        "step": 0,
                        "url": "http://localhost:7770/login",
                        "text": "[1] RootWebArea 'Customer Login'\n\t[5] button 'Sign In'",
                        "action": None,
                        "screenshot": str(img_login),
                    },
                    {
                        "state_index": 1,
                        "step": 1,
                        "url": "http://localhost:7770/brushes",
                        "text": "[1] RootWebArea 'Makeup Brushes'\n\t[8] link '4 stars & up'\n\t[9] status 'Showing 24 products'",
                        "action": "click('5')",
                        "screenshot": str(img_catalog),
                    },
                    {
                        "state_index": 2,
                        "step": 2,
                        "url": "http://localhost:7770/brushes?rating=4",
                        "text": "[1] RootWebArea 'Makeup Brushes - 4 stars & up'\n\t[12] status 'Showing 6 filtered products'\n\t[13] img 'Active Filter Chip: 4 stars & up'",
                        "action": "click('8')",
                        "screenshot": str(img_checkout),
                    },
                ],
            }
        ]
    )

    # 1. Query with `query_image` (as data URL of img_catalog) on a transition question ->
    #    must match state 1 and return [img_catalog (before), img_checkout (after)]!
    data_url = "data:image/png;base64," + base64.b64encode(img_catalog.read_bytes()).decode("ascii")
    ctx_with_img = mem.query(
        "After clicking '4 stars & up' from this screen, what changes on the page?",
        query_image=data_url,
    )
    img_items = [it["value"] for it in ctx_with_img if it["type"] == "image"]
    assert img_items == [str(img_catalog.resolve()), str(img_checkout.resolve())]

    diag = mem.post_query_hook(
        query="After clicking '4 stars & up' from this screen, what changes on the page?",
        query_image=data_url,
        memory_context=ctx_with_img,
    )
    assert diag is not None
    assert diag["image_matched_states"][0]["state_index"] == 1
    assert diag["namespace"] == mem._active_namespace

    # 2. Text-only state-change query -> selects transition (before, after) pair [img_catalog, img_checkout]
    ctx_trans = mem.query(
        'What happens on the page after clicking "4 stars & up" on Makeup Brushes?'
    )
    trans_imgs = [it["value"] for it in ctx_trans if it["type"] == "image"]
    assert trans_imgs == [str(img_catalog.resolve()), str(img_checkout.resolve())]


def test_sequential_memory_abc_insert_and_save_load_roundtrip(tmp_path: Path) -> None:
    """Verify standard `Memory` ABC sequential `insert(dict)` + `save_memory` / `load_memory`
    and `run_longmemeval_v2_local.py` latency/LAFS summary calculation."""
    transport = MockCMLTransport()
    ws_dir = tmp_path / "ws_seq"
    save_dir = tmp_path / "saved_mem"

    t1 = {
        "id": "t_seq_1",
        "goal": "Create Incident for VPN outage",
        "outcome": "SUCCESS",
        "states": [
            {
                "state_index": 0,
                "step": 0,
                "url": "https://sn.local/incident.do",
                "text": "[1] RootWebArea 'Incident | ServiceNow'\n\t[4] button 'Submit'",
                "action": None,
            }
        ],
    }
    t2 = {
        "id": "t_seq_2",
        "goal": "Check VPN knowledge base",
        "outcome": "SUCCESS",
        "states": [
            {
                "state_index": 0,
                "step": 0,
                "url": "https://sn.local/kb.do",
                "text": "[1] RootWebArea 'Knowledge | ServiceNow'\n\t[7] link 'VPN Setup Guide'",
                "action": None,
            }
        ],
    }

    mem = _attach_mock_transport(CMLMemory({"workspace_dir": str(ws_dir)}), transport)
    mem.insert(t1)
    mem.insert(t2)
    expected_ns = _compute_haystack_namespace(
        [
            mem._haystacks[mem._active_namespace]["trajectories"]["t_seq_1"],
            mem._haystacks[mem._active_namespace]["trajectories"]["t_seq_2"],
        ]
    )  # type: ignore[index]
    assert mem._active_namespace == expected_ns

    save_memory(mem, save_dir)
    assert len(transport.write_batch_calls) == 1
    assert all(
        t["namespace"] == expected_ns for t in transport.write_batch_calls[0]["json"]["turns"]
    )

    loaded = load_memory(save_dir)
    assert isinstance(loaded, CMLMemory)
    _attach_mock_transport(loaded, transport)
    res = loaded.query('Does the Incident page have a "Submit" button or "Archive All" button?')
    txt = "\n".join(x["value"] for x in res if x["type"] == "text")
    assert '"Submit" -> Exact match: button' in txt
    assert '"Archive All" is ABSENT' in txt

    # Verify run_longmemeval_v2_local summary latency & LAFS reporting
    dom_dir = tmp_path / "dom_web"
    dom_dir.mkdir()
    (dom_dir / "eval_records.jsonl").write_text(
        "\n".join(
            json.dumps({"id": f"q{i}", "memory_query_seconds": 0.05 * (i + 1)}) for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )
    summary = _build_dashboard_compatible_summary(
        method_label="cml",
        tier="small",
        model_name="Qwen/Qwen3.5-9B",
        combined={
            "overall": {
                "count_all_questions": 20,
                "overall_full_set": 0.75,
                "overall_non_abstention_only": 0.74,
                "overall_abstention_only": 0.80,
            },
            "memory_query": {"avg_seconds": 0.525},
        },
        domain_metrics={},
        lafs_info=None,
        domain_dirs={"web": dom_dir},
    )
    assert summary["mean_query_latency_s"] == pytest.approx(0.525, rel=1e-3)
    assert summary["p95_query_latency_s"] == pytest.approx(0.9525, rel=1e-2)
    assert summary["lafs_score"] > 0.0


def test_cross_instance_shared_haystack_ledger_and_pil_dhash_match(tmp_path: Path) -> None:
    """Verify two distinct CMLMemory instances sharing trajectories_root_dir (LME-V2-Small)
    deduplicate ingestion via the persistent namespace ledger, and PIL Image objects with
    minor pixel noise still match via 64-bit grayscale dHash."""
    shared_data_root = tmp_path / "lme_data_root"
    shared_data_root.mkdir()
    scr_target = _make_patterned_png(
        tmp_path / "form_screen.png", pattern_seed=11, width=64, height=64
    )

    haystack = [
        {
            "id": "traj_shared_01",
            "goal": "Configure SLA Breach Notification",
            "outcome": "SUCCESS",
            "states": [
                {
                    "state_index": 0,
                    "step": 0,
                    "url": "https://sn.local/sla_def.do",
                    "text": "[1] RootWebArea 'SLA Definition | ServiceNow'\n\t[4] checkbox 'Retroactive start', checked=True\n\t[5] button 'Update'",
                    "action": None,
                    "screenshot": str(scr_target),
                }
            ],
        }
    ]

    transport = MockCMLTransport()
    mem1 = _attach_mock_transport(
        CMLMemory(
            {
                "workspace_dir": str(tmp_path / "ws_q1"),
                "trajectories_root_dir": str(shared_data_root),
            }
        ),
        transport,
    )
    mem1.insert(haystack)
    assert len(transport.write_batch_calls) == 1

    # Second CMLMemory instance for Question 2 over the same shared haystack (LME-V2-Small)
    mem2 = _attach_mock_transport(
        CMLMemory(
            {
                "workspace_dir": str(tmp_path / "ws_q2"),
                "trajectories_root_dir": str(shared_data_root),
            }
        ),
        transport,
    )
    mem2.insert(haystack)
    assert mem2._active_namespace == mem1._active_namespace
    # Zero duplicate write_batch calls across instances!
    assert len(transport.write_batch_calls) == 1

    # Test perceptual PIL.Image query_image with minor pixel perturbation (different SHA1, matching dHash!)
    pil_image = pytest.importorskip("PIL.Image")
    with pil_image.open(scr_target) as orig_img:
        perturbed = orig_img.copy()
        perturbed.putpixel((0, 0), (int(perturbed.getpixel((0, 0))) + 1) % 256)

    ctx = mem2.query("Is 'Retroactive start' checked on this SLA screen?", query_image=perturbed)
    imgs = [it["value"] for it in ctx if it["type"] == "image"]
    assert imgs == [str(scr_target.resolve())]
