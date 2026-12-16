from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, TypedDict
from urllib.parse import urlparse

import httpx

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover
    _PILImage = None


def _fallback_require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


class _FallbackMemoryConfig(TypedDict):
    memory_type: str
    memory_params: dict[str, object]


class _FallbackMemoryContextItem(TypedDict):
    type: Literal["text", "image"]
    value: str


class _FallbackMemory(ABC):
    memory_type: str = ""

    def __init__(self, memory_params: dict[str, object]) -> None:
        self.memory_params = dict(memory_params)
        self._query_context_local = threading.local()

    @property
    def memory_config(self) -> _FallbackMemoryConfig:
        return {"memory_type": self.memory_type, "memory_params": self.memory_params}

    @abstractmethod
    def insert(self, trajectory: dict[str, object]) -> None:
        raise NotImplementedError

    @abstractmethod
    def query(self, query: str, query_image: str | None = None) -> list[_FallbackMemoryContextItem]:
        raise NotImplementedError

    def configure_runtime(self, **kwargs: object) -> None:
        _ = kwargs

    def finalize_inserts(self) -> None:
        return None

    def post_query_hook(
        self,
        *,
        query: str,
        query_image: str | None,
        memory_context: list[_FallbackMemoryContextItem],
    ) -> dict[str, object] | None:
        _ = query, query_image, memory_context
        return None

    @classmethod
    def reconcile_loaded_memory_config(
        cls,
        saved_config: _FallbackMemoryConfig,
        requested_config: _FallbackMemoryConfig | None,
    ) -> _FallbackMemoryConfig:
        if requested_config is None:
            return deepcopy(saved_config)
        return deepcopy(requested_config)

    def save_memory(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "memory_config.json").write_text(
            json.dumps(self.memory_config, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        self._save_backend(path)

    def _save_backend(self, output_dir: Path) -> None:
        _ = output_dir

    def _load_backend(self, input_dir: Path) -> None:
        _ = input_dir


_FALLBACK_MEMORY_TYPES: dict[str, type[Any]] = {}


def _fallback_register_memory(memory_cls: type[Any]) -> type[Any]:
    _FALLBACK_MEMORY_TYPES[memory_cls.memory_type] = memory_cls
    return memory_cls


def _fallback_save_memory(memory: Any, output_dir: str | Path) -> None:
    memory.save_memory(output_dir)


def _fallback_load_memory(
    input_dir: str | Path,
    requested_config: dict[str, Any] | str | Path | None = None,
) -> Any:
    path = Path(input_dir)
    saved_cfg = json.loads((path / "memory_config.json").read_text(encoding="utf-8"))
    req_cfg: dict[str, Any] | None = None
    if isinstance(requested_config, (str, Path)):
        req_cfg = json.loads(Path(requested_config).read_text(encoding="utf-8"))
    elif isinstance(requested_config, dict):
        req_cfg = dict(requested_config)
    cls = _FALLBACK_MEMORY_TYPES[saved_cfg["memory_type"]]
    eff_cfg = cls.reconcile_loaded_memory_config(saved_cfg, req_cfg)
    inst = cls(eff_cfg["memory_params"])
    inst._load_backend(path)
    return inst


def _fallback_extract_object_lookup(axtree_text: str) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for line in (axtree_text or "").splitlines():
        m = re.match(r"^\s*\[([A-Za-z0-9_:-]+)\]\s+([A-Za-z][A-Za-z0-9_-]*)(?:\s+'([^']*)')?", line)
        if m:
            bid, role, lbl = m.group(1), m.group(2), (m.group(3) or "").strip()
            lookup[bid] = f"{role} '{lbl}'" if lbl else role
    return lookup


def _fallback_annotate_action(action_str: str, lookup: dict[str, str]) -> str:
    m = re.match(r"""^\s*[A-Za-z_]+\(\s*['"]([A-Za-z0-9_:-]+)['"]""", action_str or "")
    if m and m.group(1) in lookup:
        detail = lookup[m.group(1)]
        if detail not in action_str:
            return f"{action_str} -> {detail}"
    return action_str


def _fallback_load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fallback_save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


try:
    from .memory import (
        Memory,
        MemoryConfig,
        MemoryContextItem,
        load_memory,
        register_memory,
        require,
        save_memory,
    )
    from .support import (
        _annotate_action_with_object_details,
        _extract_object_lookup_from_tree,
    )
    from .trajectory_store import (
        load_json,
        logical_trajectory_fingerprint_from_simplified,
        materialize_prepared_trajectory,
        normalize_trajectory_pool_root,
        prepare_trajectory_insert,
        relative_symlink,
        save_json,
    )
except ImportError:  # pragma: no cover - used when optional oai_agents_sdk peer fails in .venv
    Memory = _FallbackMemory  # type: ignore[misc,assignment]
    MemoryConfig = _FallbackMemoryConfig  # type: ignore[misc,assignment]
    MemoryContextItem = _FallbackMemoryContextItem  # type: ignore[misc,assignment]
    register_memory = _fallback_register_memory
    require = _fallback_require
    save_memory = _fallback_save_memory
    load_memory = _fallback_load_memory
    _extract_object_lookup_from_tree = _fallback_extract_object_lookup
    _annotate_action_with_object_details = _fallback_annotate_action
    load_json = _fallback_load_json
    save_json = _fallback_save_json
    logical_trajectory_fingerprint_from_simplified = None  # type: ignore[assignment]
    materialize_prepared_trajectory = None  # type: ignore[assignment]
    normalize_trajectory_pool_root = lambda p: Path(p).resolve()  # type: ignore[assignment]  # noqa: E731
    prepare_trajectory_insert = None  # type: ignore[assignment]
    relative_symlink = None  # type: ignore[assignment]

DEFAULT_CML_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_CML_API_KEY_ENV = "CML_API_KEY"
DEFAULT_CML_TENANT_PREFIX = "lme2v2"
DEFAULT_CML_BATCH_SIZE = 64
DEFAULT_CML_TIMEOUT_SECONDS = 180.0
DEFAULT_CONSOLIDATE_USE_LLM = False
DEFAULT_ENABLE_WINDOWED_CONSOLIDATION = True
DEFAULT_INTRINSIC_MODE = "off"

DEFAULT_CONTROLLER_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_CONTROLLER_BASE_URL = "http://127.0.0.1:8023/v1"
DEFAULT_CONTROLLER_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_CONTROLLER_MAX_TOKENS = 256
DEFAULT_CONTROLLER_TIMEOUT_SECONDS = 120.0

DEFAULT_ENABLE_QUERY_EXPANSION = False
DEFAULT_ENABLE_VISION_QUERY = False
DEFAULT_MAX_SURFACE_QUERIES = 2
DEFAULT_CML_TOP_K = 28
DEFAULT_GOTCHA_TOP_K = 6
DEFAULT_MAX_WORKFLOWS = 3
DEFAULT_MAX_TRANSITIONS = 4
DEFAULT_MAX_STATE_SLICES = 5
DEFAULT_PER_QUERY_SLICE_CAP = 2
DEFAULT_SLICE_RADIUS = 1
DEFAULT_MAX_IMAGES = 2
DEFAULT_CENTER_AXTREE_MAX_CHARS = 11000
DEFAULT_NEIGHBOR_AXTREE_MAX_CHARS = 1200

ROOT_TITLE_RE = re.compile(r"""RootWebArea\s+(?:'([^']*)'|"([^"]*)")""")
WHITESPACE_RE = re.compile(r"\s+")
QUOTED_PHRASE_RE = re.compile(r"""["'`“”]([^"'`“”\n]{2,80})["'`“”]""")
NODE_PREFIX_RE = re.compile(r"^\[[A-Za-z0-9_:-]+\]\s+")

CHROME_BOILERPLATE_SUBSTRINGS = (
    "Skip to main content",
    "Open accessibility preferences",
    "Global skip links",
    "Unpinned All menu",
    "Unpinned Favorites menu",
    "Unpinned History menu",
    "Unpinned Workspaces menu",
    "Unpinned Admin menu",
    "My ServiceNow landing page",
    "ServiceNow Service Management",
    "Jump to main content",
    "Jump to sidebar",
)

EMPTY_WRAPPER_RE = re.compile(
    r"^(?:\[[A-Za-z0-9_:-]+\]\s+)?"
    r"(?:generic|none|presentation|group|Section|paragraph|list|listitem|rowgroup|InlineTextBox)"
    r"(?:\s+(?:''|\"\"))?(?:,\s*(?:live='[^']*'|atomic|relevant='[^']*'|visible|clickable))*$",
    re.IGNORECASE,
)
NOISY_ATTR_RE = re.compile(
    r",\s*(?:live='[^']*'|atomic|relevant='[^']*'|visible|clickable|describedby='[^']*'|controls='[^']*')"
)

GOTCHA_SIGNAL_RE = re.compile(
    r"\b(?:error|fail|failed|invalid|mandatory|cannot|can't|unable|missing|not\s+found|"
    r"no\s+exact\s+match|denied|unauthorized|forbidden|warning|alert|blocked|disabled|"
    r"readonly|read-only|not\s+modifiable|must\s+click|need\s+to\s+click|workaround|"
    r"unexpected|does\s+not\s+appear|did\s+not\s+happen|no\s+change|nothing\s+happened)\b",
    re.IGNORECASE,
)

ERROR_BANNER_TEXT_RE = re.compile(
    r"\b(?:error|invalid|mandatory|failed|failure|denied|unauthorized|forbidden|"
    r"warning|cannot|unable\s+to|not\s+permitted|required\s+field|blocked)\b",
    re.IGNORECASE,
)

MUTATING_ACTION_RE = re.compile(
    r"^\s*(?:click|dblclick|fill|type|press|select_option|select|check|uncheck|clear|drag_and_drop)\b",
    re.IGNORECASE,
)

TRANSITION_QUERY_RE = re.compile(
    r"\b(?:after|before|when\s+(?:clicking|selecting|applying|submitting|opening|toggling|changing|filtering)|"
    r"what\s+happens|what\s+changes|what\s+appears|change(?:s|d)?\s+on\s+the\s+page|"
    r"transition|navigate|next\s+page|result\s+of|side\s+effect|once\s+you\s+click)\b",
    re.IGNORECASE,
)

PROCEDURAL_QUERY_RE = re.compile(
    r"\b(?:how\s+(?:to|do\s+i|can\s+i)|steps|procedure|create|configure|navigate)\b",
    re.IGNORECASE,
)

HISTORICAL_STATE_QUERY_RE = re.compile(
    r"\b(?:initially|first|originally|before|previous)\b",
    re.IGNORECASE,
)

READONLY_EDIT_INTENT_RE = re.compile(
    r"\b(?:how\s+(?:do\s+i|to|can\s+i)|can\s+(?:i|you)|steps\s+to)\b.*"
    r"\b(?:edit|modify|change|update|set|delete|remove|enable|toggle|click)\b",
    re.IGNORECASE,
)

ROLE_TARGET_PHRASE_RE = re.compile(
    r"\b(?:the\s+|a\s+|an\s+)?([A-Z][A-Za-z0-9_/+&-]*(?:\s+[A-Z0-9][A-Za-z0-9_/+&-]*){0,4})\s+"
    r"(button|tab|field|textbox|input|dropdown|combobox|checkbox|option|menu|menuitem|"
    r"filter|link|column|dialog|modal|section|badge|toggle)\b"
)

CAMEL_CASE_RE = re.compile(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)\b")
TITLE_PHRASE_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:\s+[A-Z][A-Za-z0-9&/-]+){1,3})\b")

STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "what",
        "which",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "that",
        "this",
        "these",
        "those",
        "from",
        "into",
        "onto",
        "upon",
        "our",
        "your",
        "their",
        "are",
        "was",
        "were",
        "been",
        "being",
        "have",
        "has",
        "had",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "page",
        "form",
        "forms",
        "view",
        "screen",
        "portal",
        "servicenow",
        "postmill",
        "gitlab",
        "mark",
        "final",
        "answer",
        "boxed",
        "after",
        "before",
        "while",
        "during",
        "between",
        "both",
        "each",
        "all",
        "any",
        "some",
        "there",
        "here",
        "click",
        "clicking",
        "select",
        "selecting",
        "open",
        "opening",
    }
)

GENERIC_UI_PROPER_NOUNS = frozenset(
    {
        "servicenow",
        "postmill",
        "gitlab",
        "create",
        "in",
        "on",
        "the",
        "this",
        "that",
        "which",
        "what",
        "when",
        "where",
        "does",
        "after",
        "before",
        "both",
        "mark",
        "final answer",
    }
)

GENERIC_NON_DIAGNOSTIC_LABELS = frozenset(
    {
        "button",
        "page",
        "value",
        "form",
        "status",
        "list",
        "item",
        "user",
        "table",
        "menu",
        "section",
        "option",
        "field",
        "tab",
        "link",
        "text",
        "title",
        "column",
        "row",
        "cell",
        "dialog",
        "modal",
        "checkbox",
        "dropdown",
        "combobox",
        "textbox",
        "input",
        "filter",
        "badge",
        "toggle",
        "menuitem",
        "screen",
        "view",
        "window",
        "panel",
        "header",
        "footer",
        "sidebar",
        "content",
        "details",
        "info",
        "information",
        "record",
        "records",
        "data",
        "unknown",
        "none",
        "yes",
        "no",
        "boxed",
    }
)

INTERACTIVE_CATEGORY_BY_ROLE: dict[str, str] = {
    "button": "buttons",
    "link": "links",
    "textbox": "textboxes",
    "searchbox": "textboxes",
    "spinbutton": "textboxes",
    "textarea": "textboxes",
    "combobox": "comboboxes",
    "listbox": "comboboxes",
    "tab": "tabs",
    "checkbox": "checkboxes",
    "radio": "checkboxes",
    "switch": "checkboxes",
    "menuitem": "menuitems",
    "menuitemcheckbox": "menuitems",
    "menuitemradio": "menuitems",
    "option": "options",
    "heading": "headings",
}

EXPECTED_ROLE_ALIASES: dict[str, set[str]] = {
    "button": {"button", "menuitem"},
    "tab": {"tab", "link", "button"},
    "field": {
        "textbox",
        "searchbox",
        "spinbutton",
        "combobox",
        "listbox",
        "checkbox",
        "StaticText",
    },
    "textbox": {"textbox", "searchbox", "spinbutton"},
    "input": {"textbox", "searchbox", "spinbutton", "combobox", "checkbox"},
    "dropdown": {"combobox", "listbox", "button"},
    "combobox": {"combobox", "listbox"},
    "checkbox": {"checkbox", "radio", "switch", "menuitemcheckbox"},
    "option": {"option", "menuitem", "listitem", "radio"},
    "menu": {"menu", "menubar", "button", "menuitem", "navigation"},
    "menuitem": {"menuitem", "menuitemcheckbox", "menuitemradio", "option"},
    "filter": {"button", "link", "checkbox", "combobox", "option", "textbox", "searchbox"},
    "link": {"link", "button", "menuitem"},
    "column": {"columnheader", "gridcell", "cell", "button"},
    "dialog": {"dialog", "alertdialog", "heading"},
    "modal": {"dialog", "alertdialog"},
    "section": {"heading", "region", "tab", "group"},
    "badge": {"img", "image", "status", "StaticText"},
    "toggle": {"switch", "checkbox", "button"},
}

_LEDGER_LOCK = threading.Lock()
_VERIFIED_LEDGER_PATHS: set[str] = set()


def _normalize_ws(text: str) -> str:
    return WHITESPACE_RE.sub(" ", (text or "").strip())


def _truncate_middle(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars <= 80:
        return text[:max_chars]
    omitted = len(text) - max_chars
    marker = f"\n...[truncated {omitted} chars]...\n"
    head = (max_chars - len(marker)) // 2
    tail = max_chars - len(marker) - head
    return f"{text[:head].rstrip()}{marker}{text[-tail:].lstrip()}".strip()


def _parse_root_title(axtree_text: str) -> str:
    m = ROOT_TITLE_RE.search(axtree_text or "")
    if m:
        raw = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        if raw.strip():
            return _normalize_ws(raw)
    return ""


def _short_url(url: str) -> str:
    if not url:
        return ""
    cleaned = re.sub(r"^https?://[^/]+", "", url.strip())
    return _truncate_middle(cleaned or url.strip(), 100)


def _build_page_anchor(url: str, root_title: str) -> str:
    short = _short_url(url)
    if root_title and short:
        return f"{root_title} ({short})"
    return root_title or short or (url or "unknown_page")


def _domain_from_url(url: str) -> str:
    host = (urlparse(url or "").hostname or "").lower()
    if host == "service-now.com" or host.endswith(".service-now.com") or "servicenow" in host:
        return "enterprise"
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost"):
        return "web"
    return "general"


def _clean_action_str(raw_act: Any) -> str:
    if isinstance(raw_act, str) and raw_act.strip():
        return raw_act.strip()
    return "<none>"


def _annotated_transition_actions(states: list[dict[str, Any]]) -> list[str]:
    if len(states) <= 1:
        return []
    # LME-V2 stores transition idx->idx+1 action on states[idx+1]["action"] (so states[0]["action"] is empty).
    # Support source-attached actions as well if states[0] has an action and states[-1] has none.
    first_act = _clean_action_str(states[0].get("action"))
    last_act = _clean_action_str(states[-1].get("action"))
    source_attached = first_act != "<none>" and last_act == "<none>"

    actions: list[str] = []
    known_lookup: dict[str, str] = {}
    for idx in range(len(states) - 1):
        pre_text = str(states[idx].get("text") or states[idx].get("axtree") or "")
        pre_lookup = _extract_object_lookup_from_tree(pre_text)
        merged_lookup = {**known_lookup, **pre_lookup}
        raw_act = states[idx].get("action") if source_attached else states[idx + 1].get("action")
        act_str = _clean_action_str(raw_act)
        if act_str != "<none>":
            actions.append(_annotate_action_with_object_details(act_str, merged_lookup))
        else:
            actions.append("<none>")
        known_lookup.update(pre_lookup)
    return actions


_QUOTE_END_SINGLE_RE = re.compile(
    r"'(?=\s*(?:$|,\s*(?:clickable|disabled|readonly|read-only|selected|checked|focused|"
    r"required|mandatory|expanded|hasPopup|modal|multiselectable|level|valuetext|"
    r"orientation|live|atomic|relevant|visible|describedby|controls|aria-|unavailable)|"
    r"\s+(?:value|checked|selected|expanded|level|hasPopup)=))"
)
_QUOTE_END_DOUBLE_RE = re.compile(
    r'"(?=\s*(?:$|,\s*(?:clickable|disabled|readonly|read-only|selected|checked|focused|'
    r"required|mandatory|expanded|hasPopup|modal|multiselectable|level|valuetext|"
    r"orientation|live|atomic|relevant|visible|describedby|controls|aria-|unavailable)|"
    r"\s+(?:value|checked|selected|expanded|level|hasPopup)=))"
)
_VALUE_SINGLE_RE = re.compile(r"\bvalue='([^']*)'")
_VALUE_DOUBLE_RE = re.compile(r'\bvalue="([^"]*)"')


def _parse_ax_line(raw_line: str) -> dict[str, Any] | None:
    stripped = raw_line.strip()
    if not stripped or EMPTY_WRAPPER_RE.match(stripped):
        return None
    if any(bp in stripped for bp in CHROME_BOILERPLATE_SUBSTRINGS):
        return None

    no_id = NODE_PREFIX_RE.sub("", stripped)
    role_m = re.match(r"^([A-Za-z][A-Za-z0-9_-]*)(?:\s+(.*))?$", no_id)
    if not role_m:
        return None

    role = role_m.group(1)
    rest = (role_m.group(2) or "").strip()
    role_lower = role.lower()

    label = ""
    attr_tail = rest
    if rest.startswith("'"):
        end_m = _QUOTE_END_SINGLE_RE.search(rest, 1)
        if end_m:
            label = rest[1 : end_m.start()]
            attr_tail = rest[end_m.end() :]
        else:
            close_idx = rest.find("'", 1)
            if close_idx != -1:
                label = rest[1:close_idx]
                attr_tail = rest[close_idx + 1 :]
    elif rest.startswith('"'):
        end_m = _QUOTE_END_DOUBLE_RE.search(rest, 1)
        if end_m:
            label = rest[1 : end_m.start()]
            attr_tail = rest[end_m.end() :]
        else:
            close_idx = rest.find('"', 1)
            if close_idx != -1:
                label = rest[1:close_idx]
                attr_tail = rest[close_idx + 1 :]

    label = _normalize_ws(label)
    val_m = _VALUE_SINGLE_RE.search(attr_tail) or _VALUE_DOUBLE_RE.search(attr_tail)
    value = _normalize_ws(val_m.group(1)) if val_m else ""

    tail_low = attr_tail.lower()
    is_disabled = bool(
        re.search(r"\bdisabled\b|aria-disabled=['\"]?true['\"]?|\bunavailable\b", tail_low)
    )
    is_readonly = bool(
        re.search(
            r"\breadonly\b|\bread-only\b|aria-readonly=['\"]?true['\"]?|editable=['\"]?false['\"]?",
            tail_low,
        )
    )
    is_selected = bool(
        re.search(r"\bselected(?:=['\"]?true['\"]?)?\b", tail_low)
        and not re.search(r"\bselected=['\"]?false['\"]?", tail_low)
    )
    is_checked = bool(
        re.search(r"\bchecked(?:=['\"]?(?:true|mixed)['\"]?)?\b", tail_low)
        and not re.search(r"\bchecked=['\"]?false['\"]?", tail_low)
    )
    is_required = bool(
        re.search(r"\brequired\b|aria-required=['\"]?true['\"]?|\bmandatory\b", tail_low)
    )

    cleaned = NOISY_ATTR_RE.sub("", no_id)
    if re.match(
        r"^(?:generic|none|presentation|group|Section|paragraph|list|listitem|rowgroup|"
        r"InlineTextBox|strong|emphasis|span|div|LayoutTable|LayoutTableRow|LayoutTableCell)"
        r"(?:\s+(?:''|\"\"))?$",
        cleaned,
        re.IGNORECASE,
    ):
        return None
    if role_lower in ("image", "img") and not label and not value:
        return None

    indent_tabs = len(raw_line) - len(raw_line.lstrip("\t "))
    indent = " " * min(4, indent_tabs)
    return {
        "role": role,
        "role_lower": role_lower,
        "label": label,
        "value": value,
        "disabled": is_disabled,
        "readonly": is_readonly,
        "selected": is_selected,
        "checked": is_checked,
        "required": is_required,
        "cleaned_line": f"{indent}{cleaned}",
    }


def _parse_axtree_state(raw_axtree: str) -> dict[str, Any]:
    """Deterministically parse a full AXTree (including 25K+ char ServiceNow trees)
    with ZERO truncation into Pool-5 control inventories, Pool-1 visual landmarks,
    Pool-2 control-value maps, and Pool-4 disabled/readonly/alert signals."""
    categories: dict[str, list[str]] = {
        "buttons": [],
        "links": [],
        "textboxes": [],
        "comboboxes": [],
        "tabs": [],
        "checkboxes": [],
        "menuitems": [],
        "options": [],
        "headings": [],
    }
    seen_in_cat: dict[str, set[str]] = {k: set() for k in categories}
    disabled_controls: list[str] = []
    seen_disabled: set[str] = set()
    readonly_controls: list[str] = []
    seen_readonly: set[str] = set()
    visual_landmarks: list[str] = []
    seen_landmarks: set[str] = set()
    error_banners: list[str] = []
    seen_errors: set[str] = set()
    dialogs_and_alerts: list[str] = []
    table_rows: list[str] = []
    seen_rows: set[str] = set()
    control_values: dict[str, str] = {}
    controls_by_label: dict[str, list[dict[str, Any]]] = {}
    raw_lines: list[str] = []

    root_title = _parse_root_title(raw_axtree)
    last_control_label: str | None = None

    for raw_line in (raw_axtree or "").splitlines():
        parsed = _parse_ax_line(raw_line)
        if parsed is None:
            continue

        role = parsed["role"]
        role_low = parsed["role_lower"]
        label = parsed["label"]
        value = parsed["value"]
        is_disabled = parsed["disabled"]
        is_readonly = parsed["readonly"]
        is_selected = parsed["selected"]
        is_checked = parsed["checked"]
        cleaned_line = parsed["cleaned_line"]

        if role_low == "statictext":
            if not label or label == last_control_label:
                continue
        else:
            last_control_label = label or None

        raw_lines.append(cleaned_line)

        if not root_title and role_low == "heading" and label:
            root_title = label

        cat = INTERACTIVE_CATEGORY_BY_ROLE.get(role_low)
        if cat is not None and label:
            entry_str = label
            if value:
                entry_str = f"{label} [value={value}]"
            elif is_selected:
                entry_str = f"{label} [selected]"
            elif is_checked:
                entry_str = f"{label} [checked]"
            if is_disabled:
                entry_str += " [DISABLED]"
            if is_readonly:
                entry_str += " [READONLY]"
            if entry_str.lower() not in seen_in_cat[cat]:
                seen_in_cat[cat].add(entry_str.lower())
                categories[cat].append(entry_str)

            state_repr_parts: list[str] = []
            if value:
                state_repr_parts.append(f"val={value}")
            if is_selected:
                state_repr_parts.append("selected")
            if is_checked:
                state_repr_parts.append("checked")
            if is_disabled:
                state_repr_parts.append("disabled")
            if is_readonly:
                state_repr_parts.append("readonly")
            control_values[f"{role_low}:{label}"] = (
                ",".join(state_repr_parts) if state_repr_parts else "present"
            )

        if label and (
            cat is not None
            or role_low
            in {
                "dialog",
                "alert",
                "alertdialog",
                "status",
                "banner",
                "img",
                "image",
                "columnheader",
                "gridcell",
                "cell",
                "row",
                "region",
            }
        ):
            norm_lbl = label.lower()
            rec = {
                "role": role,
                "label": label,
                "value": value,
                "disabled": is_disabled,
                "readonly": is_readonly,
                "selected": is_selected,
                "checked": is_checked,
            }
            existing_list = controls_by_label.setdefault(norm_lbl, [])
            if rec not in existing_list:
                existing_list.append(rec)

        if is_disabled and label and role_low != "statictext":
            desc = f"{role} '{label}'" + (f" (value='{value}')" if value else "")
            if desc.lower() not in seen_disabled:
                seen_disabled.add(desc.lower())
                disabled_controls.append(desc)

        if is_readonly and label and role_low != "statictext":
            desc = f"{role} '{label}'" + (f" (value='{value}')" if value else "")
            if desc.lower() not in seen_readonly:
                seen_readonly.add(desc.lower())
                readonly_controls.append(desc)

        # Visual landmarks: img, alert, banner, dialog, badge, status, selected tab
        landmark: str | None = None
        if role_low in {"alert", "alertdialog"} and (label or value):
            landmark = f"alert: {label or value}"
            dialogs_and_alerts.append(landmark)
        elif role_low == "dialog" and label:
            landmark = f"dialog: {label}"
            dialogs_and_alerts.append(landmark)
        elif role_low == "status" and (label or value):
            landmark = f"status: {label or value}"
        elif role_low == "banner" and label:
            landmark = f"banner: {label}"
        elif role_low in {"img", "image"} and label:
            landmark = f"img: {label}"
        elif role_low == "tab" and is_selected and label:
            landmark = f"selected_tab: {label}"
        elif label and re.search(r"\b(?:badge|pill|chip|critical|priority\s*[1-5])\b", label, re.I):
            landmark = f"badge ({role}): {label}"

        if landmark and landmark.lower() not in seen_landmarks:
            seen_landmarks.add(landmark.lower())
            visual_landmarks.append(landmark)

        # UI error/warning/alert/validation banners
        if role_low in {"alert", "alertdialog"} and (label or value):
            err_txt = f"{role}: {label or value}"
            if err_txt.lower() not in seen_errors:
                seen_errors.add(err_txt.lower())
                error_banners.append(err_txt)
        elif (
            role_low in {"status", "banner", "dialog", "heading", "statictext"}
            and label
            and len(label) <= 240
            and ERROR_BANNER_TEXT_RE.search(label)
        ):
            err_txt = f"{role}: {label}"
            if err_txt.lower() not in seen_errors:
                seen_errors.add(err_txt.lower())
                error_banners.append(err_txt)

        if role_low in {"row", "gridcell", "cell"} and label:
            row_txt = f"{role}: {_truncate_middle(label, 140)}"
            if row_txt.lower() not in seen_rows and len(table_rows) < 60:
                seen_rows.add(row_txt.lower())
                table_rows.append(row_txt)

    return {
        "root_title": root_title,
        **categories,
        "disabled_controls": disabled_controls,
        "readonly_controls": readonly_controls,
        "visual_landmarks": visual_landmarks,
        "error_banners": error_banners,
        "dialogs_and_alerts": dialogs_and_alerts,
        "table_rows": table_rows,
        "control_values": control_values,
        "controls_by_label": controls_by_label,
        "raw_lines": raw_lines,
    }


def _compact_axtree_windows_for_cml(
    raw_lines: list[str],
    window_chars: int = 2200,
    overlap_chars: int = 250,
    max_windows: int = 6,
) -> list[str]:
    if not raw_lines:
        return [""]
    dedup: list[str] = []
    seen: set[str] = set()
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        if low in seen:
            continue
        seen.add(low)
        dedup.append(s)
    full_blob = " | ".join(dedup)
    if len(full_blob) <= window_chars:
        return [full_blob]
    windows: list[str] = []
    step = max(500, window_chars - overlap_chars)
    pos = 0
    while pos < len(full_blob) and len(windows) < max_windows:
        windows.append(full_blob[pos : pos + window_chars])
        if pos + window_chars >= len(full_blob):
            break
        pos += step
    return windows


def _parse_png_dimensions(raw_bytes: bytes) -> tuple[int, int] | None:
    if (
        len(raw_bytes) >= 24
        and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        and raw_bytes[12:16] == b"IHDR"
    ):
        width, height = struct.unpack(">II", raw_bytes[16:24])
        return int(width), int(height)
    return None


def _pil_dhash_and_stats(img: Any) -> tuple[str, float, list[int]]:
    resample = getattr(getattr(_PILImage, "Resampling", _PILImage), "BILINEAR", 2)
    gray = img.convert("L").resize((9, 8), resample)
    pixels = list(gray.tobytes())
    bits = 0
    for row in range(8):
        row_off = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[row_off + col] < pixels[row_off + col + 1] else 0)
    avg_lum = round(sum(pixels) / max(1, len(pixels)), 2)
    w, h = img.size
    return f"{bits:016x}", avg_lum, [int(w), int(h)]


def _compute_image_signature(img_input: Any) -> dict[str, Any] | None:
    """Compute a fast zero-LLM visual signature (SHA1 + dimensions + 64-bit grayscale dHash
    + average luminance) from a file path, PIL Image, raw bytes, or base64/data-URL."""
    if img_input is None:
        return None

    # PIL Image instance passed directly
    if hasattr(img_input, "convert") and hasattr(img_input, "size"):
        try:
            dhash, avg_lum, size = _pil_dhash_and_stats(img_input)
            buf = io.BytesIO()
            img_input.save(buf, format="PNG")
            sha1 = hashlib.sha1(buf.getvalue()).hexdigest()[:16]
            return {
                "sha1": sha1,
                "dhash": dhash,
                "avg_lum": avg_lum,
                "size": size,
                "filename": "",
            }
        except Exception:
            return None

    raw_bytes: bytes | None = None
    filename = ""
    if isinstance(img_input, (bytes, bytearray)):
        raw_bytes = bytes(img_input)
    elif isinstance(img_input, Path):
        filename = img_input.name
        if img_input.is_file():
            try:
                raw_bytes = img_input.read_bytes()
            except OSError:
                raw_bytes = None
    elif isinstance(img_input, str):
        s = img_input.strip()
        if not s:
            return None
        if s.startswith("data:image/") and "," in s:
            try:
                raw_bytes = base64.b64decode(s.split(",", 1)[1])
            except Exception:
                raw_bytes = None
        else:
            p = Path(s)
            try:
                is_existing = p.is_file()
            except OSError:
                is_existing = False
            if is_existing:
                filename = p.name
                try:
                    raw_bytes = p.read_bytes()
                except OSError:
                    raw_bytes = None
            elif (
                len(s) > 64
                and "/" not in s[:32]
                and not s.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            ):
                try:
                    raw_bytes = base64.b64decode(s, validate=True)
                except Exception:
                    filename = Path(s).name
            else:
                filename = p.name

    if raw_bytes is None:
        if filename:
            return {"sha1": "", "dhash": "", "avg_lum": -1.0, "size": [], "filename": filename}
        return None

    sha1 = hashlib.sha1(raw_bytes).hexdigest()[:16]
    if _PILImage is not None:
        try:
            with _PILImage.open(io.BytesIO(raw_bytes)) as pil_img:
                dhash, avg_lum, size = _pil_dhash_and_stats(pil_img)
                return {
                    "sha1": sha1,
                    "dhash": dhash,
                    "avg_lum": avg_lum,
                    "size": size,
                    "filename": filename,
                }
        except Exception:
            pass

    dims = _parse_png_dimensions(raw_bytes)
    return {
        "sha1": sha1,
        "dhash": "",
        "avg_lum": -1.0,
        "size": [dims[0], dims[1]] if dims else [],
        "filename": filename,
    }


def _image_signature_similarity(
    sig_a: dict[str, Any] | None, sig_b: dict[str, Any] | None
) -> float:
    if not sig_a or not sig_b:
        return 0.0
    sha_a = str(sig_a.get("sha1") or "")
    sha_b = str(sig_b.get("sha1") or "")
    if sha_a and sha_b and sha_a == sha_b:
        return 1.0

    dh_a = str(sig_a.get("dhash") or "")
    dh_b = str(sig_b.get("dhash") or "")
    if len(dh_a) == 16 and len(dh_b) == 16:
        try:
            hamming = (int(dh_a, 16) ^ int(dh_b, 16)).bit_count()
            sim = 1.0 - (hamming / 64.0)
            lum_a = float(sig_a.get("avg_lum", -1.0))
            lum_b = float(sig_b.get("avg_lum", -1.0))
            if lum_a >= 0 and lum_b >= 0 and abs(lum_a - lum_b) > 60.0:
                sim *= 0.85
            return round(max(0.0, min(0.99, sim)), 4)
        except ValueError:
            pass

    fn_a = str(sig_a.get("filename") or "")
    fn_b = str(sig_b.get("filename") or "")
    if fn_a and fn_b and fn_a == fn_b and fn_a not in {"0.png", "1.png", "screenshot.png"}:
        return 0.92
    return 0.0


def _extract_state_transition_diff(
    *,
    state_t: dict[str, Any],
    parsed_t: dict[str, Any],
    state_t1: dict[str, Any],
    parsed_t1: dict[str, Any],
    annotated_action: str,
) -> dict[str, Any]:
    """Deterministically diff (State_t) --[Annotated Action_t]--> (State_{t+1})."""
    url_t = str(state_t.get("url") or "").strip()
    url_t1 = str(state_t1.get("url") or "").strip()
    title_t = parsed_t["root_title"] or _short_url(url_t)
    title_t1 = parsed_t1["root_title"] or _short_url(url_t1)
    anchor_t = _build_page_anchor(url_t, parsed_t["root_title"])
    anchor_t1 = _build_page_anchor(url_t1, parsed_t1["root_title"])

    url_changed = url_t != url_t1
    title_changed = title_t != title_t1

    dialogs_t = set(parsed_t["dialogs_and_alerts"])
    dialogs_t1 = set(parsed_t1["dialogs_and_alerts"])
    appeared_dialogs = [d for d in parsed_t1["dialogs_and_alerts"] if d not in dialogs_t]
    disappeared_dialogs = [d for d in parsed_t["dialogs_and_alerts"] if d not in dialogs_t1]

    cv_t: dict[str, str] = parsed_t["control_values"]
    cv_t1: dict[str, str] = parsed_t1["control_values"]
    keys_t = set(cv_t)
    keys_t1 = set(cv_t1)

    appeared_controls = sorted(keys_t1 - keys_t)
    disappeared_controls = sorted(keys_t - keys_t1)
    mutated_values: list[str] = []
    for k in sorted(keys_t & keys_t1):
        if cv_t[k] != cv_t1[k]:
            mutated_values.append(f"{k}: {cv_t[k]} -> {cv_t1[k]}")

    rows_t = set(parsed_t["table_rows"])
    appeared_rows = [r for r in parsed_t1["table_rows"] if r not in rows_t]

    is_mutating_act = bool(
        annotated_action
        and annotated_action != "<none>"
        and MUTATING_ACTION_RE.match(annotated_action)
    )
    has_any_change = bool(
        url_changed
        or title_changed
        or appeared_dialogs
        or disappeared_dialogs
        or appeared_controls
        or disappeared_controls
        or mutated_values
        or appeared_rows
    )
    is_noop_trap = bool(is_mutating_act and not has_any_change)

    diff_parts: list[str] = []
    if url_changed or title_changed:
        diff_parts.append(f"Navigation: {anchor_t} -> {anchor_t1}")
    if appeared_dialogs:
        diff_parts.append(f"Appeared Dialogs/Alerts: {'; '.join(appeared_dialogs[:4])}")
    if mutated_values:
        diff_parts.append(f"Mutated Controls: {'; '.join(mutated_values[:8])}")
    if appeared_controls:
        diff_parts.append(
            f"Appeared Controls ({len(appeared_controls)}): {', '.join(appeared_controls[:10])}"
        )
    if disappeared_controls:
        diff_parts.append(
            f"Disappeared Controls ({len(disappeared_controls)}): {', '.join(disappeared_controls[:6])}"
        )
    if appeared_rows:
        diff_parts.append(f"New Table Rows/Cells: {'; '.join(appeared_rows[:4])}")
    if is_noop_trap:
        diff_parts.append(
            "NO-OP TRAP: Action produced ZERO change in URL, page title, dialogs, controls, values, or table rows"
        )
    elif not diff_parts:
        diff_parts.append("No salient interactive control or URL change")

    return {
        "page_anchor_t": anchor_t,
        "page_anchor_t1": anchor_t1,
        "url_changed": url_changed,
        "title_changed": title_changed,
        "appeared_dialogs": appeared_dialogs,
        "appeared_controls": appeared_controls[:20],
        "disappeared_controls": disappeared_controls[:15],
        "mutated_values": mutated_values[:15],
        "appeared_rows": appeared_rows[:8],
        "is_noop_trap": is_noop_trap,
        "summary": " | ".join(diff_parts),
        "relation": {
            "subject": anchor_t[:160],
            "predicate": "TRANSITIONS_VIA",
            "object": anchor_t1[:160],
            "confidence": 0.9,
        },
    }


def _compute_haystack_namespace(trajectories: list[dict[str, Any]]) -> str:
    if not trajectories:
        return "lme_hs_empty"
    parts: list[str] = []
    for traj in trajectories:
        tid = str(traj.get("id") or traj.get("trajectory_id") or "")
        outcome = str(traj.get("outcome") or "unknown").strip().lower()
        states = list(traj.get("states") or [])
        state_sig = hashlib.sha1(
            "|".join(
                f"{st.get('url', '')}:{len(str(st.get('text') or ''))}:{st.get('action', '')}"
                for st in states
            ).encode("utf-8")
        ).hexdigest()[:8]
        parts.append(f"{tid}:{outcome}:{len(states)}:{state_sig}")
    hs_sig = "|".join(sorted(parts))
    return f"lme_hs_{hashlib.sha1(hs_sig.encode('utf-8')).hexdigest()[:12]}"


def _strip_question_wrappers(query: str) -> str:
    text = query or ""
    text = re.sub(
        r"(?:Mark|Wrap|Put|Provide)?\s*(?:your\s+)?final\s+answers?\s+(?:should\s+be\s+wrapped\s+|in\s+)[^.\n]*\\boxed\{[^}]*\}[^.\n]*\.?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"Mark your final answer[^.\n]*(?:\.|in\s*\\boxed\{\}\.?)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^(?:I am working (?:with|in) (?:a few forms in )?our ServiceNow portal"
        r"|I am using our magento-based custom shopping (?:admin )?website(?:\s+and\s+I\s+am\s+on\s+the\s+home\s+page)?"
        r"|I am browsing our Reddit-style forum website)\.?\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return _normalize_ws(text) or _normalize_ws(query)


_TRAILING_FORMAT_RE = re.compile(
    r"(?:your\s+final\s+answer|mark\s+your|wrap\s+your|answer\s+only\s+from|"
    r"return\s+only|format\s+your|provide\s+your|enclose\s+your|"
    r"format\s+(?:it\s+)?as\s+[\"'`]).*$",
    re.IGNORECASE | re.DOTALL,
)


def _extract_query_ui_targets(query: str) -> list[dict[str, str]]:
    """Deterministically extract quoted UI labels, explicit '<Label> <role>' phrases,
    and CamelCase / TitleCase control names from a user question."""
    raw_stripped = _TRAILING_FORMAT_RE.sub("", query or "")
    cleaned_q = _strip_question_wrappers(raw_stripped if raw_stripped.strip() else (query or ""))
    cleaned_q = _TRAILING_FORMAT_RE.sub("", cleaned_q)
    cleaned_q = re.sub(r"\\boxed\{[^}]*\}", "", cleaned_q).strip()
    targets: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(label: str, source: str, expected_role: str = "") -> None:
        if source == "quoted":
            if (
                "\n" in label
                or ";" in label
                or label != label.strip()
                or label.startswith(("#", "*"))
                or label.endswith(("#", "*"))
            ):
                return
            low_raw = label.lower()
            if "boxed" in low_raw or "final answer" in low_raw:
                return
        norm = _normalize_ws(label).strip(".,:;!?()[]{}")
        low = norm.lower()
        if len(norm) < 2 or len(norm) > 70:
            return
        if low in GENERIC_UI_PROPER_NOUNS or low in STOPWORDS:
            return
        if low in seen:
            return
        seen.add(low)
        targets.append({"label": norm, "source": source, "expected_role": expected_role.lower()})

    # 1. Quoted UI labels
    for m in QUOTED_PHRASE_RE.finditer(cleaned_q):
        _add(m.group(1), "quoted")

    # 2. Explicit "<Name> <button|tab|field|dropdown|...>" phrases
    for m in ROLE_TARGET_PHRASE_RE.finditer(cleaned_q):
        raw_lbl = m.group(1).strip()
        # Strip leading question/determiner words if captured
        raw_lbl = re.sub(
            r"^(?:The|This|That|A|An|On|In|From|To|For|With|Does|Is|Are|Click|Select|Open)\s+",
            "",
            raw_lbl,
        ).strip()
        _add(raw_lbl, "role_phrase", m.group(2))

    # 3. CamelCase identifiers
    for m in CAMEL_CASE_RE.finditer(cleaned_q):
        _add(m.group(1), "camelcase")

    # 4. Multi-word TitleCase UI phrases (e.g. "Bulk Delete", "Export to PDF", "Related Search")
    for m in TITLE_PHRASE_RE.finditer(cleaned_q):
        phrase = m.group(1).strip()
        words = phrase.split()
        if words and words[0].lower() in STOPWORDS:
            phrase = " ".join(words[1:])
        if phrase and " " in phrase:
            _add(phrase, "titlecase")

    return targets


def _search_states_for_target(
    low: str,
    states: list[tuple[str, int, dict[str, Any]]],
    *,
    exp_role: str = "",
) -> tuple[
    list[tuple[str, int, str, dict[str, Any]]],
    list[tuple[str, int, str, dict[str, Any]]],
    list[tuple[str, int, str, str]],
    list[tuple[str, int, str]],
]:
    """Search a list of `(tid, s_idx, inv)` states for control, raw-line, and heading matches."""
    exact_hits: list[tuple[str, int, str, dict[str, Any]]] = []
    partial_hits: list[tuple[str, int, str, dict[str, Any]]] = []
    raw_line_hits: list[tuple[str, int, str, str]] = []
    heading_hits: list[tuple[str, int, str]] = []

    for tid, s_idx, inv in states:
        page_name = str(inv.get("root_title") or _short_url(str(inv.get("url") or "")) or tid)
        if low in page_name.lower():
            heading_hits.append((tid, s_idx, page_name))
        ctrl_map: dict[str, list[dict[str, Any]]] = inv.get("controls_by_label") or {}
        if low in ctrl_map:
            for rec in ctrl_map[low]:
                exact_hits.append((tid, s_idx, page_name, rec))
        else:
            for cand_lbl, recs in ctrl_map.items():
                if low in cand_lbl or (len(cand_lbl) >= 4 and cand_lbl in low):
                    for rec in recs:
                        partial_hits.append((tid, s_idx, page_name, rec))
        if not exact_hits and not partial_hits:
            for ln in inv.get("raw_lines") or []:
                if low in ln.lower():
                    raw_line_hits.append((tid, s_idx, page_name, ln.strip()))
                    break

    if exp_role and exp_role in EXPECTED_ROLE_ALIASES:
        allowed = EXPECTED_ROLE_ALIASES[exp_role]
        exact_filtered = [
            h for h in exact_hits if h[3]["role"].lower() in allowed or h[3]["role"] in allowed
        ]
        if exact_filtered:
            exact_hits = exact_filtered
        partial_filtered = [
            h for h in partial_hits if h[3]["role"].lower() in allowed or h[3]["role"] in allowed
        ]
        if partial_filtered:
            partial_hits = partial_filtered

    return exact_hits, partial_hits, raw_line_hits, heading_hits


def _format_premise_control_msg(
    lbl: str,
    match_kind: str,
    chosen_tid: str,
    chosen_sidx: int,
    chosen_page: str,
    chosen_rec: dict[str, Any],
) -> str:
    flags: list[str] = []
    if chosen_rec.get("disabled"):
        flags.append("DISABLED")
    if chosen_rec.get("readonly"):
        flags.append("READONLY (shown but NOT modifiable)")
    if chosen_rec.get("selected"):
        flags.append("selected")
    if chosen_rec.get("checked"):
        flags.append("checked")
    val_part = f" value='{chosen_rec['value']}'" if chosen_rec.get("value") else ""
    flag_str = f" [{', '.join(flags)}]" if flags else ""
    return (
        f'"{lbl}" -> {match_kind} match: {chosen_rec["role"]} '
        f"'{chosen_rec['label']}'{val_part}{flag_str} on [{chosen_page}] "
        f"(traj={chosen_tid}, state={chosen_sidx})"
    )


def _match_page_context_for_query(
    query: str,
    absent_label: str,
    candidate_states: list[tuple[str, int, dict[str, Any]]],
    verified_pages: set[str],
) -> tuple[str, list[str]]:
    """Return `(best_page_title, tids_on_page)` if a haystack page matches the query's broader
    application/page context (excluding the absent target label itself), else `("", [])`."""
    cleaned_q = _strip_question_wrappers(query).lower()
    absent_tokens = set(re.findall(r"[a-z0-9_/-]{2,}", (absent_label or "").lower()))
    q_tokens = [
        tok
        for tok in dict.fromkeys(re.findall(r"[a-z0-9_/-]{3,}", cleaned_q))
        if tok not in STOPWORDS
        and tok not in GENERIC_NON_DIAGNOSTIC_LABELS
        and tok not in absent_tokens
    ]
    domain_hints: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
        (
            ("servicenow", "incident", "catalog", "workarena"),
            ("service-now", "servicenow", "incident", "catalog"),
        ),
        (
            ("magento", "shopping", "store", "cart", "checkout", "admin"),
            ("magento", "catalog", "cart", "admin", "products"),
        ),
        (
            ("postmill", "forum", "reddit", "submission", "subreddit"),
            ("postmill", "forum", "submission"),
        ),
        (
            ("gitlab", "repository", "merge", "commit", "branch"),
            ("gitlab", "merge", "issue", "repository"),
        ),
    ]

    page_scores: dict[str, int] = {}
    page_tids: dict[str, list[str]] = {}
    for tid, _s_idx, inv in candidate_states:
        rt = str(inv.get("root_title") or "")
        url = str(inv.get("url") or "")
        page_key = rt or _short_url(url) or tid
        rt_low = rt.lower()
        url_low = url.lower()
        raw_blob = " ".join((inv.get("raw_lines") or [])[:120]).lower()

        score = 0
        for tok in q_tokens:
            if tok in rt_low or tok in url_low:
                score += 3
            elif len(tok) >= 4 and tok in raw_blob:
                score += 1
        for q_hints, p_hints in domain_hints:
            if any(qh in cleaned_q for qh in q_hints) and any(
                ph in rt_low or ph in url_low for ph in p_hints
            ):
                score += 2
        if page_key in verified_pages and score > 0:
            score += 2

        if score > 0:
            page_scores[page_key] = max(page_scores.get(page_key, 0), score)
            tids_for_k = page_tids.setdefault(page_key, [])
            if tid not in tids_for_k:
                tids_for_k.append(tid)

    if not page_scores:
        return "", []
    best_page = max(page_scores.items(), key=lambda kv: kv[1])[0]
    return best_page, page_tids.get(best_page, [])


def _collect_actual_page_controls(
    page_name: str,
    states: list[tuple[str, int, dict[str, Any]]],
) -> list[str]:
    """Summarize actual verified controls/options observed on `page_name`."""
    matching = [
        (tid, s_idx, inv)
        for tid, s_idx, inv in states
        if str(inv.get("root_title") or _short_url(str(inv.get("url") or "")) or tid) == page_name
    ]
    if not matching:
        matching = states[:2]
    lines: list[str] = []
    cat_specs = (
        ("buttons", "Buttons"),
        ("tabs", "Tabs"),
        ("textboxes", "Textboxes/Fields"),
        ("comboboxes", "Dropdowns/Comboboxes"),
        ("checkboxes", "Checkboxes/Toggles"),
        ("menuitems", "Menu Items"),
        ("links", "Links"),
        ("headings", "Headings"),
        ("disabled_controls", "Disabled Controls"),
        ("readonly_controls", "Readonly Controls"),
    )
    for key, title in cat_specs:
        vals: list[str] = []
        seen_v: set[str] = set()
        for _, _, inv in matching:
            for item in inv.get(key) or []:
                s_item = str(item).strip()
                if s_item and s_item.lower() not in seen_v:
                    seen_v.add(s_item.lower())
                    vals.append(s_item)
                if len(vals) >= 10:
                    break
            if len(vals) >= 10:
                break
        if vals:
            lines.append(f"{title} on [{page_name}]: {', '.join(vals[:10])}")
    return lines


def _verify_environment_premises(
    *,
    query: str,
    retrieved_tids: list[str],
    premises_by_state: dict[tuple[str, int], dict[str, Any]],
    all_haystack_tids: list[str],
) -> dict[str, Any]:
    """Check query UI targets against untruncated Pool-5 control inventories."""
    targets = _extract_query_ui_targets(query)
    if not targets or not premises_by_state:
        return {
            "targets": targets,
            "verified": [],
            "warnings": [],
            "restricted": [],
            "rescued_states": [],
            "diagnostic_contradictions": [],
            "closest_page": "",
            "closest_tids": [],
            "actual_controls_on_page": [],
        }

    haystack_tid_set = (
        set(all_haystack_tids) if all_haystack_tids else {tid for tid, _ in premises_by_state}
    )
    haystack_states = [
        (tid, s_idx, inv)
        for (tid, s_idx), inv in premises_by_state.items()
        if tid in haystack_tid_set
    ]
    if not haystack_states:
        haystack_states = [(tid, s_idx, inv) for (tid, s_idx), inv in premises_by_state.items()]

    active_tids = set(retrieved_tids) if retrieved_tids else set(haystack_tid_set)
    retrieved_states = [
        (tid, s_idx, inv) for (tid, s_idx), inv in premises_by_state.items() if tid in active_tids
    ]
    if not retrieved_states:
        retrieved_states = list(haystack_states)
    elsewhere_states = [
        (tid, s_idx, inv) for tid, s_idx, inv in haystack_states if tid not in active_tids
    ]

    visited_pages: list[str] = []
    for _, _, inv in retrieved_states:
        rt = str(inv.get("root_title") or "")
        if rt and rt not in visited_pages:
            visited_pages.append(rt)

    verified_notes: list[str] = []
    restricted_notes: list[str] = []
    warning_notes: list[str] = []
    rescued_states: list[tuple[str, int]] = []
    seen_rescued: set[tuple[str, int]] = set()
    diagnostic_contradictions: list[str] = []
    verified_pages_set: set[str] = set()
    closest_page = ""
    closest_tids: list[str] = []
    is_edit_intent = bool(READONLY_EDIT_INTENT_RE.search(query or ""))

    def _add_rescued(tid: str, s_idx: int) -> None:
        key = (tid, int(s_idx))
        if key not in seen_rescued:
            seen_rescued.add(key)
            rescued_states.append(key)

    def _add_closest_tid(tid: str) -> None:
        if tid and tid not in closest_tids:
            closest_tids.append(tid)

    # First pass: resolve matches (retrieved first, then canonical all-sessions ecphory rescue)
    absent_candidates: list[dict[str, str]] = []
    for tgt in targets:
        lbl = tgt["label"]
        low = lbl.lower()
        exp_role = tgt["expected_role"]
        source = tgt["source"]

        exact_hits, partial_hits, raw_line_hits, heading_hits = _search_states_for_target(
            low, retrieved_states, exp_role=exp_role
        )
        best_hits = exact_hits or partial_hits
        page_heading_match = bool(heading_hits)

        rescued_best_hits: list[tuple[str, int, str, dict[str, Any]]] = []
        rescued_exact: list[tuple[str, int, str, dict[str, Any]]] = []
        rescued_raw_hits: list[tuple[str, int, str, str]] = []
        rescued_heading_hits: list[tuple[str, int, str]] = []

        if not best_hits and not raw_line_hits and not page_heading_match and elsewhere_states:
            r_exact, r_partial, r_raw, r_heading = _search_states_for_target(
                low, elsewhere_states, exp_role=exp_role
            )
            rescued_exact = r_exact
            rescued_best_hits = r_exact or r_partial
            rescued_raw_hits = r_raw
            rescued_heading_hits = r_heading

        effective_hits = best_hits or rescued_best_hits
        effective_exact = exact_hits if best_hits else rescued_exact
        effective_raw = raw_line_hits or rescued_raw_hits
        effective_heading = heading_hits or rescued_heading_hits

        if effective_hits:
            restricted_hit = next(
                (h for h in effective_hits if h[3].get("disabled") or h[3].get("readonly")),
                None,
            )
            chosen_tid, chosen_sidx, chosen_page, chosen_rec = restricted_hit or effective_hits[0]
            match_kind = "Exact" if effective_exact else "Partial"
            msg = _format_premise_control_msg(
                lbl, match_kind, chosen_tid, chosen_sidx, chosen_page, chosen_rec
            )
            verified_pages_set.add(chosen_page)
            if not best_hits:
                _add_rescued(chosen_tid, chosen_sidx)

            if chosen_rec.get("disabled") or chosen_rec.get("readonly"):
                restricted_notes.append(msg)
            else:
                verified_notes.append(msg)

            # Bug 2 Case B: Readonly / Disabled Affordance Contradiction across EVERY observed state
            if is_edit_intent:
                g_exact, g_partial, _, _ = _search_states_for_target(
                    low, haystack_states, exp_role=exp_role
                )
                all_matching_hits = g_exact or g_partial
                if all_matching_hits and all(
                    bool(h[3].get("disabled") or h[3].get("readonly")) for h in all_matching_hits
                ):
                    r_flags: list[str] = []
                    if any(h[3].get("readonly") for h in all_matching_hits):
                        r_flags.append("READONLY")
                    if any(h[3].get("disabled") for h in all_matching_hits):
                        r_flags.append("DISABLED")
                    r_label = "/".join(r_flags) or "RESTRICTED"
                    diagnostic_contradictions.append(
                        f"\"{lbl}\" ({chosen_rec['role']} '{chosen_rec['label']}') is {r_label} "
                        f"(shown but not modifiable/activatable) across all observed sessions on [{chosen_page}]."
                    )
                    if not closest_page:
                        closest_page = chosen_page
                    _add_closest_tid(chosen_tid)
                    for h_tid, _h_sidx, h_page, _h_rec in all_matching_hits:
                        if h_page == chosen_page:
                            _add_closest_tid(h_tid)

        elif effective_raw:
            r_tid, r_sidx, r_page, r_ln = effective_raw[0]
            verified_pages_set.add(r_page)
            if not raw_line_hits:
                _add_rescued(r_tid, r_sidx)
            verified_notes.append(
                f'"{lbl}" -> Appears in page text `{_truncate_middle(r_ln, 110)}` '
                f"on [{r_page}] (traj={r_tid}, state={r_sidx})"
            )
        elif effective_heading:
            h_tid, h_sidx, h_page = effective_heading[0]
            verified_pages_set.add(h_page)
            if not page_heading_match:
                _add_rescued(h_tid, h_sidx)
            verified_notes.append(f'"{lbl}" -> Matches observed page/application title [{h_page}].')
        elif source in {"quoted", "role_phrase", "camelcase", "titlecase"}:
            absent_candidates.append(tgt)

    # Second pass: evaluate absent targets (only emitted when globally absent across ALL haystack sessions)
    for tgt in absent_candidates:
        lbl = tgt["label"]
        low = lbl.lower()
        exp_role = tgt["expected_role"]
        source = tgt["source"]

        avail_samples: list[str] = []
        cat_for_role = INTERACTIVE_CATEGORY_BY_ROLE.get(exp_role, "buttons")
        for _, _, inv in retrieved_states[:3]:
            for item in (inv.get(cat_for_role) or [])[:6]:
                if item not in avail_samples:
                    avail_samples.append(item)

        pages_desc = ", ".join(visited_pages[:3]) if visited_pages else "retrieved trajectories"
        role_note = f" ({exp_role})" if exp_role else ""
        avail_note = (
            f" Available {cat_for_role} on page: {', '.join(avail_samples[:8])}."
            if avail_samples
            else ""
        )
        warning_notes.append(
            f'[PREMISE WARNING] Queried UI target "{lbl}"{role_note} is ABSENT from the '
            f"complete untruncated accessibility-tree control inventory of [{pages_desc}] "
            f"(absent across the entire haystack).{avail_note} "
            f"Do NOT hallucinate that this control/option exists."
        )

        # Bug 2 Case A: Global Control/Entity Absence on Observed Target Page
        if (
            source in {"quoted", "role_phrase", "camelcase"}
            and len(low) >= 3
            and low not in GENERIC_NON_DIAGNOSTIC_LABELS
        ):
            matched_page, matched_tids = _match_page_context_for_query(
                query, lbl, retrieved_states or haystack_states, verified_pages_set
            )
            if matched_page:
                diagnostic_contradictions.append(
                    f'Queried UI target "{lbl}"{role_note} is ABSENT across all observed sessions '
                    f"on [{matched_page}] (verified against complete untruncated accessibility trees)."
                )
                if not closest_page:
                    closest_page = matched_page
                for m_tid in matched_tids:
                    _add_closest_tid(m_tid)

    actual_controls_on_page: list[str] = []
    if diagnostic_contradictions:
        target_page = closest_page or (visited_pages[0] if visited_pages else "")
        if target_page:
            closest_page = target_page
            actual_controls_on_page = _collect_actual_page_controls(target_page, haystack_states)

    return {
        "targets": targets,
        "verified": verified_notes,
        "restricted": restricted_notes,
        "warnings": warning_notes,
        "rescued_states": rescued_states,
        "diagnostic_contradictions": diagnostic_contradictions,
        "closest_page": closest_page,
        "closest_tids": closest_tids,
        "actual_controls_on_page": actual_controls_on_page,
    }


_ACTION_CTX_STOP_TOKENS = frozenset(
    {
        "click",
        "dblclick",
        "fill",
        "type",
        "press",
        "select_option",
        "select",
        "check",
        "uncheck",
        "clear",
        "drag_and_drop",
        "hover",
        "scroll",
        "focus",
        "initial",
        "state",
        "trajectory",
        "end",
        "none",
        "button",
        "textbox",
        "combobox",
        "link",
        "menuitem",
        "checkbox",
        "option",
        "tab",
        "radio",
    }
)
_NONEMPTY_VAL_ATTR_RE = re.compile(r"""\bvalue\s*=\s*(?:'[^']+'|"[^"]+")""")
_SELECTED_TRUE_RE = re.compile(r"""\bselected\b(?!\s*=\s*['"]?false)""")
_CHECKED_TRUE_RE = re.compile(r"""\bchecked\b(?!\s*=\s*['"]?false)""")
_DISABLED_TRUE_RE = re.compile(r"""\bdisabled\b(?!\s*=\s*['"]?false)|\bunavailable\b""")
_READONLY_TRUE_RE = re.compile(
    r"""\breadonly\b(?!\s*=\s*['"]?false)|\bread-only\b|\beditable\s*=\s*['"]?false"""
)
_REQUIRED_TRUE_RE = re.compile(r"""\brequired\b(?!\s*=\s*['"]?false)|\bmandatory\b""")


def _render_query_anchored_axtree(
    raw_axtree: str,
    *,
    query: str,
    target_terms: list[str] | None = None,
    max_chars: int = DEFAULT_CENTER_AXTREE_MAX_CHARS,
    precleaned_lines: list[str] | None = None,
    context_radius: int = 2,
    action_context: str = "",
) -> str:
    """Render an AXTree slice up to `max_chars` that ALWAYS preserves lines matching query
    keywords/phrases and `action_context` controls (±2 surrounding lines) from anywhere in a
    25K+ char AXTree alongside structural/breadcrumb/form-state lines."""
    if precleaned_lines is not None:
        lines = list(precleaned_lines)
    else:
        lines = _parse_axtree_state(raw_axtree)["raw_lines"]

    if not lines:
        return ""

    full_joined = "\n".join(lines)
    if max_chars <= 0 or len(full_joined) <= max_chars:
        return full_joined

    phrases: list[str] = []
    for m in QUOTED_PHRASE_RE.finditer(query or ""):
        p = _normalize_ws(m.group(1)).lower()
        if len(p) >= 2 and p not in phrases:
            phrases.append(p)
    for t in target_terms or []:
        tl = _normalize_ws(t).lower()
        if len(tl) >= 2 and tl not in phrases:
            phrases.append(tl)

    keywords = [
        tok
        for tok in dict.fromkeys(re.findall(r"[a-z0-9_/-]{3,}", (query or "").lower()))
        if tok not in STOPWORDS
    ]

    action_phrases: list[str] = []
    action_keywords: list[str] = []
    if action_context:
        cleaned_act = re.sub(r"<(?:initial state|end of trajectory|none)>", " ", action_context)
        for m in QUOTED_PHRASE_RE.finditer(cleaned_act):
            ap = _normalize_ws(m.group(1)).lower()
            # Skip short numeric/bid-only tokens like '42' or 'a12' unless >= 3 non-digit chars
            if len(ap) >= 2 and not ap.isdigit() and ap not in action_phrases:
                action_phrases.append(ap)
        for tok in dict.fromkeys(re.findall(r"[a-z0-9_/-]{3,}", cleaned_act.lower())):
            if tok not in STOPWORDS and tok not in _ACTION_CTX_STOP_TOKENS and not tok.isdigit():
                action_keywords.append(tok)

    total = len(lines)
    anchor_scores: dict[int, int] = {}
    tier1_struct: list[int] = []
    tier2_struct: list[int] = []

    for idx, ln in enumerate(lines):
        low = ln.lower()
        score = 0
        for ph in phrases:
            if ph in low:
                score += 6
        for ap in action_phrases:
            if ap in low:
                score += 7
        for kw in keywords:
            if kw in low:
                score += 2
        for akw in action_keywords:
            if akw in low:
                score += 2
        if score > 0:
            anchor_scores[idx] = score

        stripped_low = ln.lstrip().lower()
        is_selected = bool(_SELECTED_TRUE_RE.search(low))
        is_checked = bool(_CHECKED_TRUE_RE.search(low))
        is_disabled = bool(_DISABLED_TRUE_RE.search(low))
        is_readonly = bool(_READONLY_TRUE_RE.search(low))
        is_required = bool(_REQUIRED_TRUE_RE.search(low))
        has_val = bool(_NONEMPTY_VAL_ATTR_RE.search(ln))

        if (
            stripped_low.startswith(
                (
                    "rootwebarea",
                    "heading ",
                    "dialog ",
                    "alert ",
                    "alertdialog ",
                    "status ",
                    "banner ",
                    "tablist ",
                    "navigation ",
                    "breadcrumb",
                )
            )
            or "breadcrumb" in low
            or (stripped_low.startswith("tab ") and is_selected)
            or is_disabled
            or is_readonly
            or is_required
        ):
            tier1_struct.append(idx)
        elif (
            idx < 16
            or idx >= total - 10
            or stripped_low.startswith("tab ")
            or has_val
            or is_checked
            or is_selected
        ):
            tier2_struct.append(idx)

    structural_indices = tier1_struct + tier2_struct

    must_keep: set[int] = set()
    used_chars = 0
    anchor_budget = int(max_chars * 0.70)

    # Prioritize highest-scoring query & action-context matched lines (±context_radius) across the full tree
    for match_idx, _sc in sorted(anchor_scores.items(), key=lambda kv: (-kv[1], kv[0])):
        lo = max(0, match_idx - context_radius)
        hi = min(total - 1, match_idx + context_radius)
        window_cost = sum(len(lines[i]) + 1 for i in range(lo, hi + 1) if i not in must_keep)
        if used_chars + window_cost <= anchor_budget or not must_keep:
            for i in range(lo, hi + 1):
                if i not in must_keep:
                    must_keep.add(i)
                    used_chars += len(lines[i]) + 1

    # Add structural header/breadcrumb/tab/alert/form-state lines within remaining budget
    struct_budget = int(max_chars * 0.90)
    for s_idx in structural_indices:
        if s_idx in must_keep:
            continue
        cost = len(lines[s_idx]) + 1
        if used_chars + cost <= struct_budget:
            must_keep.add(s_idx)
            used_chars += cost

    # Backfill sequential lines from top of form with any remaining budget
    for idx in range(total):
        if used_chars >= int(max_chars * 0.95):
            break
        if idx in must_keep:
            continue
        cost = len(lines[idx]) + 1
        if used_chars + cost <= int(max_chars * 0.95):
            must_keep.add(idx)
            used_chars += cost

    ordered = sorted(must_keep)
    rendered: list[str] = []
    prev_idx = -1
    for idx in ordered:
        if prev_idx != -1 and idx > prev_idx + 1:
            skipped = idx - prev_idx - 1
            rendered.append(f"  ... [{skipped} unchanged/non-matching lines omitted] ...")
        rendered.append(lines[idx])
        prev_idx = idx
    if ordered and ordered[-1] < total - 1:
        rendered.append(f"  ... [{total - 1 - ordered[-1]} trailing lines omitted] ...")

    out = "\n".join(rendered)
    if len(out) > max_chars:
        return out[:max_chars].rstrip()
    return out


def _load_repo_cml_api_key(api_key_env: str) -> str:
    for env_key in (
        api_key_env,
        "CML_ADMIN_API_KEY",
        "CML_API_KEY",
        "AUTH__ADMIN_API_KEY",
        "AUTH__API_KEY",
    ):
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        dotenv_path = parent / ".env"
        if dotenv_path.is_file():
            try:
                parsed: dict[str, str] = {}
                for ln in dotenv_path.read_text(encoding="utf-8").splitlines():
                    ln_s = ln.strip()
                    if ln_s and not ln_s.startswith("#") and "=" in ln_s:
                        k, v = ln_s.split("=", 1)
                        parsed[k.strip()] = v.strip().strip('"').strip("'")
                for k in (
                    "AUTH__ADMIN_API_KEY",
                    "CML_ADMIN_API_KEY",
                    "AUTH__API_KEY",
                    "CML_API_KEY",
                ):
                    if parsed.get(k):
                        return parsed[k]
            except OSError:
                pass
            break
    return "test-key"


def _build_retrieval_queries(
    query: str, image_cue: str = "", max_surface_queries: int = 2
) -> list[str]:
    cleaned = _strip_question_wrappers(query)
    queries: list[str] = []

    if image_cue:
        queries.append(_normalize_ws(f"{image_cue[:180]} {cleaned[:140]}"))

    vs_match = re.search(
        r"([A-Z][A-Za-z0-9 _/-]{2,45}?)\s+(?:vs\.?|versus)\s+([A-Z][A-Za-z0-9 _/-]{2,45}?)(?:[.:,?]|$)",
        cleaned,
    )
    if vs_match:
        left = _normalize_ws(vs_match.group(1))
        right = _normalize_ws(vs_match.group(2))
        tail = _normalize_ws(cleaned[vs_match.end() :])[:120]
        queries.append(_normalize_ws(f"{left} {tail}"))
        queries.append(_normalize_ws(f"{right} {tail}"))

    quoted = [m.strip() for m in QUOTED_PHRASE_RE.findall(query or "") if len(m.strip()) >= 2]
    if quoted:
        q_terms = " ".join(dict.fromkeys(quoted))
        queries.append(_normalize_ws(f"{q_terms} {cleaned[:320]}"))

    queries.append(cleaned[:900])

    dedup: list[str] = []
    seen: set[str] = set()
    for q in queries:
        if q and q.lower() not in seen:
            seen.add(q.lower())
            dedup.append(q)
    return dedup[: max(1, max_surface_queries)]


def _cap_canonical_kv_prefix(canonical_prefix: str, max_chars: int = 1400) -> str:
    """Bound canonical KV prefix size while keeping complete engram lines and valid XML tags."""
    if len(canonical_prefix) <= max_chars:
        return canonical_prefix

    open_tag = "<synaptic_memory_kv_prefix>"
    close_tag = "</synaptic_memory_kv_prefix>"
    lines = canonical_prefix.splitlines()
    engram_lines = [ln for ln in lines if ln.lstrip().startswith("[ENGRAM:")]
    if not engram_lines:
        if open_tag in canonical_prefix and close_tag in canonical_prefix:
            inner_budget = max(0, max_chars - len(open_tag) - len(close_tag) - 2)
            inner = "\n".join(
                ln for ln in lines if ln.strip() not in {open_tag, close_tag}
            ).strip()
            if inner and inner_budget > 0:
                return f"{open_tag}\n{inner[:inner_budget].rstrip()}\n{close_tag}"
            return f"{open_tag}\n{close_tag}"[:max_chars]
        return canonical_prefix[:max_chars]

    kept: list[str] = [open_tag]
    cur_len = len(open_tag)
    closing_overhead = 1 + len(close_tag)
    for idx, ln in enumerate(engram_lines):
        addition = 1 + len(ln)
        if cur_len + addition + closing_overhead <= max_chars:
            kept.append(ln)
            cur_len += addition
        elif idx == 0:
            avail = max_chars - cur_len - 1 - closing_overhead
            if avail > 3:
                kept.append(ln[: avail - 3].rstrip() + "...")
            elif avail > 0:
                kept.append(ln[:avail])
            else:
                kept.append(ln)
            break
        else:
            break
    kept.append(close_tag)
    return "\n".join(kept)


def _normalize_in_memory_trajectory(trajectory: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    tid = str(
        trajectory.get("id") or trajectory.get("trajectory_id") or trajectory.get("task_id") or ""
    ).strip()
    require(bool(tid), "Trajectory is missing 'id' / 'trajectory_id'")
    goal = _normalize_ws(
        str(
            trajectory.get("goal")
            or trajectory.get("intent")
            or trajectory.get("instruction")
            or ""
        )
    )
    if "outcome" in trajectory and trajectory.get("outcome") is not None:
        outcome = str(trajectory.get("outcome")).strip()
    elif trajectory.get("success") is True:
        outcome = "SUCCESS"
    elif trajectory.get("success") is False:
        outcome = "FAILURE"
    else:
        outcome = "unknown"

    raw_states = list(trajectory.get("states") or trajectory.get("steps") or [])
    norm_states: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_states):
        if not isinstance(st, dict):
            continue
        s_idx = int(st.get("state_index", idx))
        step = int(st.get("step", s_idx))
        url = str(st.get("url") or "")
        text = str(
            st.get("text")
            or st.get("axtree")
            or st.get("axtree_txt")
            or st.get("observation")
            or ""
        )
        act = st.get("action")
        thoughts = st.get("thoughts") or st.get("thought") or st.get("reasoning") or ""
        scr = st.get("screenshot") or st.get("screenshot_path") or st.get("image") or ""
        norm_states.append(
            {
                "state_index": s_idx,
                "step": step,
                "url": url,
                "text": text,
                "action": act if isinstance(act, str) else None,
                "thoughts": str(thoughts) if thoughts else "",
                "screenshot": str(scr) if scr else "",
            }
        )

    start_url = str(
        trajectory.get("start_url") or (norm_states[0]["url"] if norm_states else "") or ""
    )
    simplified = {
        "id": tid,
        "goal": goal,
        "outcome": outcome,
        "start_url": start_url,
        "states": norm_states,
    }
    fp = hashlib.sha256(json.dumps(simplified, sort_keys=True).encode("utf-8")).hexdigest()
    return tid, fp, simplified


@register_memory
class CMLMemory(Memory):
    """CognitiveMemoryLayer (CML) 5-Pool Zero-LLM Multimodal Adapter for LongMemEval-V2.

    Features:
    - Per-haystack deterministic namespace isolation (`lme_hs_<sha1_12>`) across write_batch,
      consolidate_windowed, and read.
    - 5-Pool zero-LLM multimodal indexing:
      1. `state` (`memory_type="observation"`): salient AXTree + visual landmarks + screenshot signature.
      2. `transition` (`memory_type="state_transition"`): deterministic UI state-diff + Neo4j
         `TRANSITIONS_VIA` relation + before/after screenshot paths.
      3. `workflow` (`memory_type="procedure"`): verified runbooks from SUCCESS trajectories +
         fast zero-LLM windowed consolidation.
      4. `gotcha` (`memory_type="gotcha"`): FAILURE traps, UI error/validation banners,
         disabled/readonly controls, and deterministic no-op action traps.
      5. `premise` (local untruncated control & affordance inventory): 100% lossless UI control
         tables and full raw AXTree lines per state.
    - Single-RTT concurrent hybrid + gotcha reads, `query_image` perceptual matching,
      deterministic premise & affordance verification, and query-anchored full-AXTree slicing.
    """

    memory_type = "cml"

    @classmethod
    def _normalize_config(cls, memory_config: MemoryConfig) -> MemoryConfig:
        require(
            memory_config["memory_type"] == cls.memory_type,
            f"Expected memory_type={cls.memory_type}, got {memory_config['memory_type']}",
        )
        raw_params = dict(memory_config.get("memory_params") or {})
        cml_params = dict(raw_params.get("cml_params") or {})
        controller_params = dict(raw_params.get("controller_params") or {})
        retrieval_params = dict(raw_params.get("retrieval_params") or {})

        top_k_val = int(
            retrieval_params.get(
                "top_k",
                retrieval_params.get(
                    "cml_top_k_per_query",
                    raw_params.get("top_k", DEFAULT_CML_TOP_K),
                ),
            )
        )

        return {
            "memory_type": cls.memory_type,
            "memory_params": {
                "workspace_dir": raw_params.get("workspace_dir"),
                "trajectories_root_dir": raw_params.get("trajectories_root_dir"),
                "trajectory_pool_root": raw_params.get("trajectory_pool_root"),
                "cml_params": {
                    "base_url": str(
                        cml_params.get("base_url")
                        or raw_params.get("base_url")
                        or os.getenv("CML_BASE_URL", DEFAULT_CML_BASE_URL)
                    ).strip(),
                    "api_key": cml_params.get("api_key") or raw_params.get("api_key"),
                    "api_key_env": str(
                        cml_params.get("api_key_env", DEFAULT_CML_API_KEY_ENV)
                    ).strip(),
                    "tenant_prefix": str(
                        cml_params.get(
                            "tenant_prefix",
                            raw_params.get("tenant_prefix", DEFAULT_CML_TENANT_PREFIX),
                        )
                    ).strip(),
                    "batch_size": int(
                        cml_params.get(
                            "batch_size", raw_params.get("batch_size", DEFAULT_CML_BATCH_SIZE)
                        )
                    ),
                    "timeout_seconds": float(
                        cml_params.get("timeout_seconds", DEFAULT_CML_TIMEOUT_SECONDS)
                    ),
                    "consolidate_use_llm": bool(
                        cml_params.get(
                            "consolidate_use_llm",
                            raw_params.get("consolidate_use_llm", DEFAULT_CONSOLIDATE_USE_LLM),
                        )
                    ),
                    "enable_windowed_consolidation": bool(
                        cml_params.get(
                            "enable_windowed_consolidation",
                            raw_params.get(
                                "enable_windowed_consolidation",
                                DEFAULT_ENABLE_WINDOWED_CONSOLIDATION,
                            ),
                        )
                    ),
                    "intrinsic_mode": str(
                        cml_params.get(
                            "intrinsic_mode",
                            raw_params.get(
                                "intrinsic_mode",
                                os.getenv("CML_INTRINSIC_MODE", DEFAULT_INTRINSIC_MODE),
                            ),
                        )
                    )
                    .strip()
                    .lower(),
                    "target_model": str(
                        cml_params.get(
                            "target_model",
                            raw_params.get(
                                "target_model",
                                os.getenv("CML_INTRINSIC_TARGET_MODEL", ""),
                            ),
                        )
                    ).strip(),
                },
                "controller_params": {
                    "model": str(
                        controller_params.get("model")
                        or os.getenv("LME_CONTROLLER_MODEL", DEFAULT_CONTROLLER_MODEL)
                    ).strip(),
                    "base_url": str(
                        controller_params.get("base_url")
                        or os.getenv("LME_CONTROLLER_BASE_URL", DEFAULT_CONTROLLER_BASE_URL)
                    ).strip(),
                    "api_key_env": str(
                        controller_params.get("api_key_env", DEFAULT_CONTROLLER_API_KEY_ENV)
                    ).strip(),
                    "api_key_file": controller_params.get("api_key_file"),
                    "max_tokens": int(
                        controller_params.get("max_tokens", DEFAULT_CONTROLLER_MAX_TOKENS)
                    ),
                    "timeout_seconds": float(
                        controller_params.get("timeout_seconds", DEFAULT_CONTROLLER_TIMEOUT_SECONDS)
                    ),
                },
                "retrieval_params": {
                    "enable_query_expansion": bool(
                        retrieval_params.get(
                            "enable_query_expansion", DEFAULT_ENABLE_QUERY_EXPANSION
                        )
                    ),
                    "enable_vision_query": bool(
                        retrieval_params.get("enable_vision_query", DEFAULT_ENABLE_VISION_QUERY)
                    ),
                    "max_surface_queries": int(
                        retrieval_params.get("max_surface_queries", DEFAULT_MAX_SURFACE_QUERIES)
                    ),
                    "top_k": top_k_val,
                    "cml_top_k_per_query": top_k_val,
                    "gotcha_top_k": int(
                        retrieval_params.get(
                            "gotcha_top_k", raw_params.get("gotcha_top_k", DEFAULT_GOTCHA_TOP_K)
                        )
                    ),
                    "max_workflows": int(
                        retrieval_params.get("max_workflows", DEFAULT_MAX_WORKFLOWS)
                    ),
                    "max_transitions": int(
                        retrieval_params.get("max_transitions", DEFAULT_MAX_TRANSITIONS)
                    ),
                    "max_state_slices": int(
                        retrieval_params.get("max_state_slices", DEFAULT_MAX_STATE_SLICES)
                    ),
                    "per_query_slice_cap": int(
                        retrieval_params.get("per_query_slice_cap", DEFAULT_PER_QUERY_SLICE_CAP)
                    ),
                    "slice_radius": int(retrieval_params.get("slice_radius", DEFAULT_SLICE_RADIUS)),
                    "max_images": int(
                        retrieval_params.get(
                            "max_images", raw_params.get("max_images", DEFAULT_MAX_IMAGES)
                        )
                    ),
                    "center_axtree_max_chars": int(
                        retrieval_params.get(
                            "center_axtree_max_chars", DEFAULT_CENTER_AXTREE_MAX_CHARS
                        )
                    ),
                    "neighbor_axtree_max_chars": int(
                        retrieval_params.get(
                            "neighbor_axtree_max_chars", DEFAULT_NEIGHBOR_AXTREE_MAX_CHARS
                        )
                    ),
                },
            },
        }

    @classmethod
    def reconcile_loaded_memory_config(
        cls,
        saved_config: MemoryConfig,
        requested_config: MemoryConfig | None,
    ) -> MemoryConfig:
        saved_norm = cls._normalize_config(saved_config)
        if requested_config is None:
            return deepcopy(saved_norm)
        requested_norm = cls._normalize_config(requested_config)
        effective = deepcopy(saved_norm)
        effective["memory_params"]["cml_params"] = deepcopy(
            requested_norm["memory_params"]["cml_params"]
        )
        effective["memory_params"]["controller_params"] = deepcopy(
            requested_norm["memory_params"]["controller_params"]
        )
        effective["memory_params"]["retrieval_params"] = deepcopy(
            requested_norm["memory_params"]["retrieval_params"]
        )
        return effective

    def __init__(self, memory_params: dict[str, object] | None = None) -> None:
        normalized = self._normalize_config(
            {"memory_type": self.memory_type, "memory_params": dict(memory_params or {})}
        )
        params = normalized["memory_params"]
        super().__init__(params)

        ws_dir = params.get("workspace_dir")
        traj_root = params.get("trajectories_root_dir")
        pool_root = params.get("trajectory_pool_root")

        self.workspace_dir = (
            Path(str(ws_dir)).resolve() if isinstance(ws_dir, str) and ws_dir.strip() else None
        )
        self.trajectories_root_dir = (
            Path(str(traj_root)).resolve()
            if isinstance(traj_root, str) and traj_root.strip()
            else None
        )
        self.trajectory_pool_root: Path | None = None
        if isinstance(pool_root, str) and pool_root.strip():
            pool_path = Path(pool_root).expanduser().resolve()
            pool_path.mkdir(parents=True, exist_ok=True)
            self.trajectory_pool_root = normalize_trajectory_pool_root(pool_path)
        elif self.trajectories_root_dir is not None:
            default_pool = self.trajectories_root_dir / ".cml_cache" / "trajectory_pool"
            default_pool.mkdir(parents=True, exist_ok=True)
            self.trajectory_pool_root = default_pool.resolve()

        cml_p = dict(params["cml_params"])
        ctrl_p = dict(params["controller_params"])
        ret_p = dict(params["retrieval_params"])

        self.cml_base_url = str(cml_p["base_url"]).rstrip("/")
        self.cml_api_key = (
            str(cml_p["api_key"]).strip()
            if isinstance(cml_p.get("api_key"), str) and str(cml_p["api_key"]).strip()
            else _load_repo_cml_api_key(str(cml_p["api_key_env"]))
        )
        self.cml_tenant_prefix = str(cml_p["tenant_prefix"])
        self.cml_batch_size = max(1, int(cml_p["batch_size"]))
        self.cml_timeout_seconds = float(cml_p["timeout_seconds"])
        self.consolidate_use_llm = bool(cml_p["consolidate_use_llm"])
        self.enable_windowed_consolidation = bool(cml_p["enable_windowed_consolidation"])
        raw_intrinsic_mode = (
            str(
                cml_p.get("intrinsic_mode")
                or os.getenv("CML_INTRINSIC_MODE", DEFAULT_INTRINSIC_MODE)
            )
            .strip()
            .lower()
        )
        self.intrinsic_mode = (
            raw_intrinsic_mode
            if raw_intrinsic_mode in {"off", "prefix", "logit", "full"}
            else "off"
        )

        self.controller_model = str(ctrl_p["model"]).strip()
        self.intrinsic_target_model = str(
            cml_p.get("target_model")
            or os.getenv("CML_INTRINSIC_TARGET_MODEL")
            or self.controller_model
            or ""
        ).strip()
        self.controller_base_url = str(ctrl_p["base_url"]).strip()
        self.controller_api_key_env = str(ctrl_p["api_key_env"]).strip()
        self.controller_api_key_file = ctrl_p.get("api_key_file")
        self.controller_max_tokens = max(64, int(ctrl_p["max_tokens"]))
        self.controller_timeout_seconds = float(ctrl_p["timeout_seconds"])

        self.enable_query_expansion = bool(ret_p["enable_query_expansion"])
        self.enable_vision_query = bool(ret_p["enable_vision_query"])
        self.max_surface_queries = max(1, int(ret_p["max_surface_queries"]))
        self.top_k = max(5, int(ret_p["top_k"]))
        self.cml_top_k_per_query = self.top_k
        self.gotcha_top_k = max(1, int(ret_p["gotcha_top_k"]))
        self.max_workflows = max(1, int(ret_p["max_workflows"]))
        self.max_transitions = max(1, int(ret_p["max_transitions"]))
        self.max_state_slices = max(1, int(ret_p["max_state_slices"]))
        self.per_query_slice_cap = max(1, int(ret_p["per_query_slice_cap"]))
        self.slice_radius = max(0, int(ret_p["slice_radius"]))
        self.max_images = max(0, int(ret_p["max_images"]))
        self.center_axtree_max_chars = max(1000, int(ret_p["center_axtree_max_chars"]))
        self.neighbor_axtree_max_chars = max(400, int(ret_p["neighbor_axtree_max_chars"]))

        self.inserted_trajectory_ids: list[str] = []
        self._inserted_set: set[str] = set()
        self._domain: str = "general"

        # Per-haystack deterministic namespace isolation state
        self._active_namespace: str | None = None
        self._ingested_namespaces: set[str] = set()
        self._haystacks: dict[str, dict[str, Any]] = {}

        # Sequential single-trajectory staging (for `for traj in haystack: mem.insert(traj)`)
        self._staged_trajectories: list[dict[str, Any]] = []
        self._staged_turns_by_tid: dict[str, list[dict[str, Any]]] = {}
        self._staged_pool_items_by_tid: dict[str, dict[str, Any]] = {}
        self._staging_finalized: bool = False

        self._last_query_diagnostics_local = threading.local()
        self._last_read_meta_local = threading.local()
        self._http_client = httpx.Client(
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
            timeout=60.0,
        )
        self._llm_local = threading.local()
        self._insert_lock = threading.Lock()

        if self.workspace_dir is not None:
            (self.workspace_dir / "trajectories").mkdir(parents=True, exist_ok=True)

    @property
    def _tenant_id(self) -> str:
        dom = self._domain if self._domain != "unknown" else "general"
        return f"{self.cml_tenant_prefix}-{dom}"

    def _cache_dir(self) -> Path | None:
        if self.trajectories_root_dir is not None:
            d = self.trajectories_root_dir / ".cml_cache"
        elif self.workspace_dir is not None:
            d = self.workspace_dir / ".cml_cache"
        else:
            return None
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _namespace_ledger_path(self) -> Path | None:
        cache_d = self._cache_dir()
        if cache_d is None:
            return None
        return cache_d / f"{self._tenant_id}_ingested_namespaces.json"

    def _get_http_session(self) -> httpx.Client:
        return self._http_client

    def _expand_queries_with_controller(
        self, query: str, image_cue: str = ""
    ) -> tuple[list[str], str]:
        fallback_sq = _build_retrieval_queries(
            query, image_cue=image_cue, max_surface_queries=self.max_surface_queries
        )
        fallback_wq = fallback_sq[0]
        if not self.enable_query_expansion or not self.controller_model:
            return fallback_sq, fallback_wq

        cleaned_q = _strip_question_wrappers(query)
        sys_prompt = (
            "You decompose a user question about past web/enterprise UI agent trajectories into "
            "concise search queries for a hybrid semantic + lexical memory engine.\n\n"
            "Return ONLY valid JSON with this exact schema:\n"
            '{"surface_queries":["..."],"workflow_query":"..."}\n\n'
            "Rules:\n"
            "- surface_queries: 1 to 3 short, concrete UI surface queries (4 to 14 words each) "
            "targeting exact page titles, forms, dialogs, dropdowns, tabs, catalog items, fields, "
            "buttons, or compared entities.\n"
            "- If the question compares two pages/forms/entities, emit a separate surface query "
            "for EACH entity so both pages are retrieved.\n"
            "- Preserve exact literal UI labels, field names, product names, and quoted terms.\n"
            "- Strip formatting instructions and multiple-choice option letters.\n"
            "- workflow_query: 1 short query (4 to 14 words) targeting multi-step task procedures, "
            "module sequences, or UI gotchas/troubleshooting.\n"
            "- Output JSON only, starting with { and ending with }."
        )
        user_msg = f"Question:\n{cleaned_q}"
        if image_cue:
            user_msg += f"\n\nVisible screenshot landmarks:\n{image_cue}"

        try:
            from openai import OpenAI

            client = getattr(self._llm_local, "client", None)
            if client is None:
                api_key = os.getenv(self.controller_api_key_env, "") or "local"
                if (
                    self.controller_api_key_file
                    and Path(str(self.controller_api_key_file)).is_file()
                ):
                    api_key = (
                        Path(str(self.controller_api_key_file)).read_text(encoding="utf-8").strip()
                        or api_key
                    )
                client = OpenAI(
                    base_url=self.controller_base_url or None,
                    api_key=api_key,
                    max_retries=2,
                    timeout=self.controller_timeout_seconds,
                )
                self._llm_local.client = client

            resp = client.chat.completions.create(
                model=self.controller_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=self.controller_max_tokens,
                temperature=0.0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                    "reasoning": {"enabled": False},
                },
            )
            raw = str(resp.choices[0].message.content or "").strip()
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start : end + 1])
                if isinstance(parsed, dict):
                    sq_raw = parsed.get("surface_queries")
                    wq_raw = parsed.get("workflow_query")
                    sq_list: list[str] = []
                    seen: set[str] = set()
                    if isinstance(sq_raw, list):
                        for item in sq_raw:
                            if isinstance(item, str) and item.strip():
                                norm = _normalize_ws(item)
                                if norm.lower() not in seen:
                                    seen.add(norm.lower())
                                    sq_list.append(norm)
                    if image_cue:
                        vis_q = _normalize_ws(f"{image_cue[:160]} {cleaned_q[:120]}")
                        if vis_q.lower() not in seen:
                            sq_list.insert(0, vis_q)
                    if sq_list:
                        wf_q = (
                            _normalize_ws(wq_raw)
                            if isinstance(wq_raw, str) and wq_raw.strip()
                            else fallback_wq
                        )
                        return sq_list[: self.max_surface_queries], wf_q
        except Exception:
            pass
        return fallback_sq, fallback_wq

    def _load_persisted_namespaces(self) -> set[str]:
        path = self._namespace_ledger_path()
        if path is None or not path.exists():
            return set()
        key = str(path.resolve())
        with _LEDGER_LOCK:
            loaded: set[str] = set()
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    loaded = {str(x) for x in raw if x}
                elif isinstance(raw, dict):
                    loaded = {str(k) for k in raw if k}
            except (OSError, json.JSONDecodeError):
                loaded = set()

            if loaded and key not in _VERIFIED_LEDGER_PATHS:
                try:
                    resp = self._get_http_session().get(
                        f"{self.cml_base_url}/api/v1/memory/stats",
                        headers={
                            "X-API-Key": self.cml_api_key,
                            "X-Tenant-ID": self._tenant_id,
                        },
                        timeout=15.0,
                    )
                    if resp.status_code == 200:
                        total = int((resp.json() or {}).get("total_memories") or 0)
                        if total == 0:
                            loaded = set()
                            path.write_text("[]\n", encoding="utf-8")
                    _VERIFIED_LEDGER_PATHS.add(key)
                except Exception:
                    pass
            return loaded

    def _record_ingested_namespace(self, namespace: str) -> None:
        self._ingested_namespaces.add(namespace)
        path = self._namespace_ledger_path()
        if path is None:
            return
        with _LEDGER_LOCK:
            current: set[str] = set()
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        current = {str(x) for x in raw if x}
                except (OSError, json.JSONDecodeError):
                    current = set()
            current.add(namespace)
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(sorted(current), indent=2) + "\n", encoding="utf-8")
            tmp_path.replace(path)
            _VERIFIED_LEDGER_PATHS.add(str(path.resolve()))

    def _is_namespace_ingested(self, namespace: str) -> bool:
        if namespace in self._ingested_namespaces:
            return True
        persisted = self._load_persisted_namespaces()
        if namespace in persisted:
            self._ingested_namespaces.update(persisted)
            return True
        return False

    def _resolve_screenshot_path(self, trajectory_id: str, screenshot_val: str) -> Path | None:
        if not screenshot_val:
            return None
        direct = Path(screenshot_val)
        if direct.is_absolute() and direct.is_file():
            return direct.resolve()
        if direct.is_file():
            return direct.resolve()
        if self.workspace_dir is not None:
            ws_cand = (
                self.workspace_dir / "trajectories" / trajectory_id / screenshot_val
            ).resolve()
            if ws_cand.is_file():
                return ws_cand
        if self.trajectories_root_dir is not None:
            root_cand = (self.trajectories_root_dir / screenshot_val).resolve()
            if root_cand.is_file():
                return root_cand
        return None

    def _build_five_pool_artifacts(
        self, simplified: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Deterministically extract all 5 pools (state, transition, workflow, gotcha, premise)
        with ZERO LLM calls for a simplified trajectory."""
        tid = str(simplified["id"])
        goal = _normalize_ws(str(simplified.get("goal") or ""))
        outcome = str(simplified.get("outcome") or "unknown").strip()
        outcome_low = outcome.lower()
        is_failure = outcome_low in {"failure", "failed", "error", "timeout", "aborted"}
        start_url = str(simplified.get("start_url") or "").strip()
        states: list[dict[str, Any]] = list(simplified.get("states") or [])
        transition_actions = _annotated_transition_actions(states)

        parsed_states: list[dict[str, Any]] = []
        premises_for_tid: dict[int, dict[str, Any]] = {}
        state_signatures: dict[int, dict[str, Any]] = {}
        visited_pages: list[str] = []
        key_thoughts: list[str] = []
        seen_thoughts: set[str] = set()
        thought_gotchas: list[str] = []

        turns: list[dict[str, Any]] = []
        transitions_for_tid: list[dict[str, Any]] = []
        gotchas_for_tid: list[dict[str, Any]] = []

        seen_error_banners: set[str] = set()
        seen_restriction_sigs: set[str] = set()
        prev_compact_sig = ""

        # Pass 1: Parse every state into Pool-5 untruncated inventory + Pool-1 state observations + Pool-4 state gotchas
        for idx, state in enumerate(states):
            s_idx = int(state.get("state_index", idx))
            step = int(state.get("step", s_idx))
            url = str(state.get("url") or "")
            raw_ax = str(state.get("text") or "")
            parsed = _parse_axtree_state(raw_ax)
            root_title = parsed["root_title"] or _short_url(url)
            parsed["root_title"] = root_title
            parsed_states.append(parsed)

            if root_title and (not visited_pages or visited_pages[-1] != root_title):
                visited_pages.append(root_title)

            scr_raw = str(state.get("screenshot") or "")
            resolved_scr = self._resolve_screenshot_path(tid, scr_raw)
            scr_path_str = str(resolved_scr) if resolved_scr is not None else scr_raw
            scr_sig = _compute_image_signature(
                resolved_scr if resolved_scr is not None else scr_raw
            )
            if scr_sig is not None:
                state_signatures[s_idx] = {
                    **scr_sig,
                    "screenshot_path": scr_path_str,
                    "root_title": root_title,
                    "url": url,
                }

            # Pool 5: Complete untruncated control & affordance inventory
            premises_for_tid[s_idx] = {
                "trajectory_id": tid,
                "state_index": s_idx,
                "step": step,
                "url": url,
                "root_title": root_title,
                "screenshot": scr_path_str,
                "buttons": parsed["buttons"],
                "links": parsed["links"],
                "textboxes": parsed["textboxes"],
                "comboboxes": parsed["comboboxes"],
                "tabs": parsed["tabs"],
                "checkboxes": parsed["checkboxes"],
                "menuitems": parsed["menuitems"],
                "options": parsed["options"],
                "headings": parsed["headings"],
                "disabled_controls": parsed["disabled_controls"],
                "readonly_controls": parsed["readonly_controls"],
                "visual_landmarks": parsed["visual_landmarks"],
                "error_banners": parsed["error_banners"],
                "table_rows": parsed["table_rows"],
                "controls_by_label": parsed["controls_by_label"],
                "raw_lines": parsed["raw_lines"],
            }

            thought_raw = state.get("thoughts")
            thought = (
                _normalize_ws(thought_raw)
                if isinstance(thought_raw, str) and thought_raw.strip()
                else ""
            )
            if thought and thought.lower() not in seen_thoughts:
                seen_thoughts.add(thought.lower())
                key_thoughts.append(f"Step {step} ({root_title}): {thought}")
                if GOTCHA_SIGNAL_RE.search(thought):
                    thought_gotchas.append(f"Step {step} [{root_title}]: {thought}")

            # Pool 4(b): UI error/warning/alert/validation banners
            new_banners = [
                b for b in parsed["error_banners"] if b.lower() not in seen_error_banners
            ]
            if new_banners:
                seen_error_banners.update(b.lower() for b in new_banners)
                banner_text = (
                    f"[UI Error/Validation Gotcha | Page: {root_title} | URL: {_short_url(url)}] "
                    f"Visible Alerts/Warnings at Step {step}: {' ; '.join(new_banners[:5])} "
                    f"(Goal: {_truncate_middle(goal, 140)})"
                )
                gotcha_rec = {
                    "trajectory_id": tid,
                    "state_index": s_idx,
                    "gotcha_source": "ui_error_banner",
                    "page": root_title,
                    "summary": banner_text,
                }
                gotchas_for_tid.append(gotcha_rec)
                turns.append(
                    {
                        "content": banner_text[:4000],
                        "memory_type": "gotcha",
                        "context_tags": ["lme_v2", "gotcha", "ui_error_banner", self._domain],
                        "session_id": tid,
                        "turn_id": f"{tid}:gotcha:banner:{s_idx:04d}",
                        "metadata": {
                            "trajectory_id": tid,
                            "lme_kind": "gotcha",
                            "gotcha_source": "ui_error_banner",
                            "state_index": s_idx,
                            "root_title": root_title[:160],
                            "url": url[:240],
                            "screenshot": scr_path_str,
                            "entities": [root_title[:160]] if root_title else [],
                        },
                    }
                )

            # Pool 4(c): Disabled / readonly interactive controls
            dis_list = parsed["disabled_controls"]
            ro_list = parsed["readonly_controls"]
            if dis_list or ro_list:
                r_sig = f"{root_title}|{'|'.join(dis_list[:8])}|{'|'.join(ro_list[:8])}"
                if r_sig not in seen_restriction_sigs:
                    seen_restriction_sigs.add(r_sig)
                    parts_r: list[str] = []
                    if dis_list:
                        parts_r.append(f"Disabled Controls: {', '.join(dis_list[:12])}")
                    if ro_list:
                        parts_r.append(
                            f"Readonly / Non-Modifiable Controls: {', '.join(ro_list[:12])}"
                        )
                    rest_text = (
                        f"[UI Control Restriction Gotcha | Page: {root_title} | URL: {_short_url(url)}] "
                        f"{' | '.join(parts_r)} (Goal: {_truncate_middle(goal, 120)})"
                    )
                    gotcha_rec = {
                        "trajectory_id": tid,
                        "state_index": s_idx,
                        "gotcha_source": "control_restriction",
                        "page": root_title,
                        "summary": rest_text,
                    }
                    gotchas_for_tid.append(gotcha_rec)
                    turns.append(
                        {
                            "content": rest_text[:4000],
                            "memory_type": "gotcha",
                            "context_tags": [
                                "lme_v2",
                                "gotcha",
                                "control_restriction",
                                self._domain,
                            ],
                            "session_id": tid,
                            "turn_id": f"{tid}:gotcha:restriction:{s_idx:04d}",
                            "metadata": {
                                "trajectory_id": tid,
                                "lme_kind": "gotcha",
                                "gotcha_source": "control_restriction",
                                "state_index": s_idx,
                                "root_title": root_title[:160],
                                "url": url[:240],
                                "disabled_controls": dis_list[:15],
                                "readonly_controls": ro_list[:15],
                                "screenshot": scr_path_str,
                                "entities": [root_title[:160]] if root_title else [],
                            },
                        }
                    )

            # Pool 1: State observations (salient AXTree windows + visual landmarks + screenshot metadata)
            incoming_action = "<initial state>" if idx == 0 else transition_actions[idx - 1]
            outgoing_action = (
                transition_actions[idx] if idx < len(transition_actions) else "<end of trajectory>"
            )
            ui_windows = _compact_axtree_windows_for_cml(
                parsed["raw_lines"], window_chars=2200, overlap_chars=250, max_windows=6
            )
            sig = hashlib.md5(
                f"{url}|{root_title}|{incoming_action}|{'|'.join(w[:240] for w in ui_windows)}".encode()
            ).hexdigest()
            if (
                sig == prev_compact_sig
                and idx not in (0, len(states) - 1)
                and incoming_action == "<none>"
                and not thought
            ):
                continue
            prev_compact_sig = sig

            landmarks_str = (
                f"[Visual Landmarks: {' ; '.join(parsed['visual_landmarks'][:8])}] "
                if parsed["visual_landmarks"]
                else ""
            )
            state_hdr = (
                f"[Page: {root_title} | URL: {_short_url(url)}] "
                f"[Goal: {_truncate_middle(goal, 120)} | Outcome: {outcome}] "
                f"{landmarks_str}"
                f"[Prev Action -> State {s_idx}: {_truncate_middle(incoming_action, 140)}] "
                f"[Next Action: {_truncate_middle(outgoing_action, 140)}] "
                f"[Agent Observation: {_truncate_middle(thought or '<none>', 180)}] "
            )

            scr_meta: dict[str, Any] = {"screenshot": scr_path_str}
            if scr_sig is not None:
                if scr_sig.get("sha1"):
                    scr_meta["screenshot_sha1"] = scr_sig["sha1"]
                if scr_sig.get("dhash"):
                    scr_meta["screenshot_dhash"] = scr_sig["dhash"]
                if scr_sig.get("size"):
                    scr_meta["screenshot_size"] = scr_sig["size"]

            for win_idx, ui_win in enumerate(ui_windows):
                state_content = (
                    f"{state_hdr}UI Elements ({win_idx + 1}/{len(ui_windows)}): {ui_win}"
                )
                turns.append(
                    {
                        "content": state_content[:4000],
                        "memory_type": "observation",
                        "context_tags": ["lme_v2", "state", self._domain, outcome_low],
                        "session_id": tid,
                        "turn_id": f"{tid}:state:{s_idx:04d}:w{win_idx}",
                        "metadata": {
                            "trajectory_id": tid,
                            "lme_kind": "state",
                            "state_index": s_idx,
                            "window_index": win_idx,
                            "step": step,
                            "root_title": root_title[:160],
                            "url": url[:240],
                            "visual_landmarks": parsed["visual_landmarks"][:10],
                            "entities": [root_title[:160]] if root_title else [],
                            **scr_meta,
                        },
                    }
                )

        # Pass 2: Pool 2 (`transition`, memory_type="state_transition") & Pool 4(d) (`noop_action_trap`)
        verified_actions: list[str] = []
        enriched_all_actions: list[str] = []
        for idx in range(len(states) - 1):
            st_t = states[idx]
            st_t1 = states[idx + 1]
            p_t = parsed_states[idx]
            p_t1 = parsed_states[idx + 1]
            act = transition_actions[idx]
            s_idx_t = int(st_t.get("state_index", idx))
            s_idx_t1 = int(st_t1.get("state_index", idx + 1))
            step_t = int(st_t.get("step", s_idx_t))

            diff = _extract_state_transition_diff(
                state_t=st_t,
                parsed_t=p_t,
                state_t1=st_t1,
                parsed_t1=p_t1,
                annotated_action=act,
            )

            before_scr_raw = str(st_t.get("screenshot") or "")
            after_scr_raw = str(st_t1.get("screenshot") or "")
            before_resolved = self._resolve_screenshot_path(tid, before_scr_raw)
            after_resolved = self._resolve_screenshot_path(tid, after_scr_raw)
            before_scr = str(before_resolved) if before_resolved is not None else before_scr_raw
            after_scr = str(after_resolved) if after_resolved is not None else after_scr_raw

            if act != "<none>":
                diff_brief = _normalize_ws(_truncate_middle(diff["summary"], 140))
                enriched_all_actions.append(
                    f"{len(enriched_all_actions) + 1}. [{diff['page_anchor_t']}] -> {act} -> "
                    f"[{diff['page_anchor_t1']}] | {diff_brief}"
                )
                if not diff["is_noop_trap"]:
                    verified_actions.append(
                        f"{len(verified_actions) + 1}. [{diff['page_anchor_t']}] -> {act} -> "
                        f"[{diff['page_anchor_t1']}] | {diff_brief}"
                    )

            trans_content = (
                f"[State Transition {s_idx_t}->{s_idx_t1} | Goal: {_truncate_middle(goal, 130)}] "
                f"({diff['page_anchor_t']}) --[{_truncate_middle(act, 180)}]--> "
                f"({diff['page_anchor_t1']}) | Effects: {diff['summary']}"
            )
            entities = list(
                dict.fromkeys(
                    e for e in (diff["page_anchor_t"][:160], diff["page_anchor_t1"][:160]) if e
                )
            )
            trans_rec = {
                "trajectory_id": tid,
                "pre_state_index": s_idx_t,
                "post_state_index": s_idx_t1,
                "action": act,
                "before_screenshot": before_scr,
                "after_screenshot": after_scr,
                **diff,
            }
            transitions_for_tid.append(trans_rec)

            turns.append(
                {
                    "content": trans_content[:4000],
                    "memory_type": "state_transition",
                    "context_tags": ["lme_v2", "transition", self._domain],
                    "session_id": tid,
                    "turn_id": f"{tid}:transition:{s_idx_t:04d}_{s_idx_t1:04d}",
                    "metadata": {
                        "trajectory_id": tid,
                        "lme_kind": "transition",
                        "state_index": s_idx_t1,
                        "pre_state_index": s_idx_t,
                        "post_state_index": s_idx_t1,
                        "action": act[:260],
                        "before_screenshot": before_scr,
                        "after_screenshot": after_scr,
                        "is_noop": diff["is_noop_trap"],
                        "entities": entities,
                        "relations": [diff["relation"]],
                    },
                }
            )

            # Pool 4(d): No-op action trap
            if diff["is_noop_trap"]:
                noop_text = (
                    f"[UI Gotcha / No-Op Action Trap | Page: {p_t['root_title']} | "
                    f"URL: {_short_url(str(st_t.get('url') or ''))}] "
                    f"Action '{_truncate_middle(act, 180)}' at Step {step_t} "
                    f"(State {s_idx_t}->{s_idx_t1}) produced ZERO change in URL or salient "
                    f"interactive AXTree controls/values (Goal: {_truncate_middle(goal, 130)})."
                )
                gotcha_rec = {
                    "trajectory_id": tid,
                    "state_index": s_idx_t,
                    "gotcha_source": "noop_action_trap",
                    "page": p_t["root_title"],
                    "summary": noop_text,
                }
                gotchas_for_tid.append(gotcha_rec)
                turns.append(
                    {
                        "content": noop_text[:4000],
                        "memory_type": "gotcha",
                        "context_tags": ["lme_v2", "gotcha", "noop_action_trap", self._domain],
                        "session_id": tid,
                        "turn_id": f"{tid}:gotcha:noop:{s_idx_t:04d}_{s_idx_t1:04d}",
                        "metadata": {
                            "trajectory_id": tid,
                            "lme_kind": "gotcha",
                            "gotcha_source": "noop_action_trap",
                            "state_index": s_idx_t,
                            "pre_state_index": s_idx_t,
                            "post_state_index": s_idx_t1,
                            "action": act[:240],
                            "before_screenshot": before_scr,
                            "after_screenshot": after_scr,
                            "entities": [p_t["root_title"][:160]] if p_t["root_title"] else [],
                        },
                    }
                )

        # Pass 3: Pool 3 (`workflow`, memory_type="procedure" for SUCCESS) & Pool 4(a) (`gotcha` for FAILURE)
        all_action_lines = enriched_all_actions or [
            f"{i + 1}. {act}" for i, act in enumerate(transition_actions) if act and act != "<none>"
        ]
        pages_chain = " -> ".join(visited_pages[:18]) if visited_pages else _short_url(start_url)
        gotcha_summaries = [g["summary"] for g in gotchas_for_tid] + thought_gotchas

        workflow_summary = {
            "trajectory_id": tid,
            "goal": goal,
            "outcome": outcome,
            "start_url": start_url,
            "visited_pages": visited_pages,
            "action_sequence": "\n".join(
                (verified_actions if not is_failure and verified_actions else all_action_lines)[:50]
            )
            or "1. <no recorded actions>",
            "gotcha_notes": gotcha_summaries[:12],
            "key_thoughts": key_thoughts[:12],
            "state_count": len(states),
        }

        if is_failure:
            # Pool 4(a): Dedicated FAILURE trajectory trap
            last_act = all_action_lines[-1] if all_action_lines else "<no action>"
            term_page = visited_pages[-1] if visited_pages else _short_url(start_url)
            term_banners = parsed_states[-1]["error_banners"] if parsed_states else []
            fail_reason = (
                " ; ".join(term_banners[:3])
                if term_banners
                else (
                    " ; ".join(thought_gotchas[-2:]) if thought_gotchas else "Task did not succeed"
                )
            )
            fail_content = (
                f"[Failed Trajectory Trap | Outcome: {outcome} | Terminal Page: {term_page}] "
                f"Attempted Goal: {_truncate_middle(goal, 240)} | "
                f"Last/Failing Step: {_truncate_middle(last_act, 200)} | "
                f"Terminal Signal: {_truncate_middle(fail_reason, 320)} | "
                f"Visited Pages: {_truncate_middle(pages_chain, 200)}"
            )
            fail_rec = {
                "trajectory_id": tid,
                "state_index": len(states) - 1 if states else 0,
                "gotcha_source": "failure_trajectory",
                "page": term_page,
                "summary": fail_content,
            }
            gotchas_for_tid.insert(0, fail_rec)
            turns.insert(
                0,
                {
                    "content": fail_content[:4000],
                    "memory_type": "gotcha",
                    "context_tags": ["lme_v2", "gotcha", "failure_trajectory", self._domain],
                    "session_id": tid,
                    "turn_id": f"{tid}:gotcha:failure",
                    "metadata": {
                        "trajectory_id": tid,
                        "lme_kind": "gotcha",
                        "gotcha_source": "failure_trajectory",
                        "outcome": outcome,
                        "state_index": len(states) - 1 if states else 0,
                        "entities": [term_page[:160]] if term_page else [],
                    },
                },
            )
        else:
            # Pool 3: Canonical procedural runbook from SUCCESS / non-failure trajectory
            runbook_steps = verified_actions if verified_actions else all_action_lines
            terminal_page = visited_pages[-1] if visited_pages else _short_url(start_url)
            workflow_content = (
                f"[Canonical Procedural Runbook | Outcome: {outcome} | "
                f"Pages: {_truncate_middle(pages_chain, 220)} | Terminal State: {terminal_page}] "
                f"Goal: {_truncate_middle(goal, 260)} | "
                f"Verified Action Sequence: {_truncate_middle(' ; '.join(runbook_steps[:45]), 2400)} | "
                f"Key Observations: {_truncate_middle(' ; '.join(key_thoughts[:5]), 450)}"
            )
            turns.insert(
                0,
                {
                    "content": workflow_content[:4000],
                    "memory_type": "procedure",
                    "context_tags": ["lme_v2", "workflow", "procedure", self._domain],
                    "session_id": tid,
                    "turn_id": f"{tid}:workflow",
                    "metadata": {
                        "trajectory_id": tid,
                        "lme_kind": "workflow",
                        "outcome": outcome,
                        "state_index": -1,
                        "entities": [p[:160] for p in visited_pages[:4] if p],
                    },
                },
            )

        # Also index standalone agent-thought gotchas not already covered by failure/banner/noop
        if thought_gotchas and not is_failure:
            tg_content = (
                f"[Agent Observation Gotcha | Goal: {_truncate_middle(goal, 180)}] "
                + " ; ".join(thought_gotchas[:5])
            )
            turns.append(
                {
                    "content": tg_content[:4000],
                    "memory_type": "gotcha",
                    "context_tags": ["lme_v2", "gotcha", "agent_thought", self._domain],
                    "session_id": tid,
                    "turn_id": f"{tid}:gotcha:thoughts",
                    "metadata": {
                        "trajectory_id": tid,
                        "lme_kind": "gotcha",
                        "gotcha_source": "agent_thought",
                        "state_index": -1,
                    },
                }
            )

        pool_bundle = {
            "simplified": simplified,
            "workflow_summary": workflow_summary,
            "transitions": transitions_for_tid,
            "gotchas": gotchas_for_tid,
            "premises": premises_for_tid,
            "state_signatures": state_signatures,
        }
        return pool_bundle, turns

    def _cml_write_batch(self, turns: list[dict[str, Any]], *, namespace: str) -> None:
        if not turns:
            return
        url = f"{self.cml_base_url}/api/v1/memory/write_batch"
        headers = {
            "X-API-Key": self.cml_api_key,
            "X-Tenant-ID": self._tenant_id,
            "X-Eval-Mode": "true",
        }
        tagged_turns = [{**t, "namespace": namespace} for t in turns]
        for start in range(0, len(tagged_turns), self.cml_batch_size):
            batch = tagged_turns[start : start + self.cml_batch_size]
            payload: dict[str, Any] = {"turns": batch, "namespace": namespace}
            last_exc: Exception | None = None
            for attempt in range(4):
                try:
                    resp = self._get_http_session().post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=self.cml_timeout_seconds,
                    )
                    if resp.status_code == 422 and "namespace" in payload:
                        payload = {"turns": batch}
                        continue
                    if resp.status_code in (429, 502, 503, 504):
                        time.sleep(min(10.0, 1.0 * (2**attempt)))
                        continue
                    resp.raise_for_status()
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(min(5.0, 0.5 * (attempt + 1)))
            if last_exc is not None:
                raise RuntimeError(
                    f"CML write_batch failed for tenant {self._tenant_id} (ns={namespace}): {last_exc}"
                ) from last_exc

    def _cml_consolidate_windowed(self, *, namespace: str, session_id: str | None = None) -> None:
        if not self.enable_windowed_consolidation:
            return
        url = f"{self.cml_base_url}/api/v1/memory/consolidate_windowed"
        headers = {
            "X-API-Key": self.cml_api_key,
            "X-Tenant-ID": self._tenant_id,
            "X-Eval-Mode": "true",
        }
        payload = {
            "namespace": namespace,
            "session_id": session_id,
            "max_episodes": 2000,
            "use_llm": self.consolidate_use_llm,
        }
        try:
            self._get_http_session().post(
                url,
                json=payload,
                headers=headers,
                timeout=min(60.0, self.cml_timeout_seconds),
            )
        except Exception:
            pass

    def _prepare_one_trajectory(
        self, trajectory: dict[str, object], *, strict_ws_new: bool
    ) -> dict[str, Any]:
        raw_dict = dict(trajectory)
        if self._domain == "general":
            raw_dom = raw_dict.get("domain")
            if isinstance(raw_dom, str) and raw_dom in ("web", "enterprise"):
                self._domain = raw_dom

        used_prepared = False
        if self.trajectories_root_dir is not None and prepare_trajectory_insert is not None:
            try:
                prepared = prepare_trajectory_insert(
                    trajectory,
                    trajectories_root_dir=self.trajectories_root_dir,
                )
                tid = prepared.trajectory_id
                simplified = prepared.simplified
                fp = prepared.fingerprint
                used_prepared = True
            except Exception:
                if not isinstance(raw_dict.get("states") or raw_dict.get("steps"), list):
                    raise
                tid, fp, simplified = _normalize_in_memory_trajectory(raw_dict)
        else:
            tid, fp, simplified = _normalize_in_memory_trajectory(raw_dict)

        if self._domain == "general":
            self._domain = _domain_from_url(str(simplified.get("start_url") or ""))

        if used_prepared and self.workspace_dir is not None:
            ws_traj_dir = self.workspace_dir / "trajectories" / tid
            if ws_traj_dir.exists():
                if strict_ws_new:
                    raise RuntimeError(f"Refusing to overwrite trajectory dir: {ws_traj_dir}")
            elif self.trajectory_pool_root is not None:
                pooled_dir = self.trajectory_pool_root / tid
                pooled_json = pooled_dir / "trajectory.json"
                if pooled_json.exists():
                    try:
                        pooled_payload = load_json(pooled_json)
                        if (
                            isinstance(pooled_payload, dict)
                            and logical_trajectory_fingerprint_from_simplified(pooled_payload) == fp
                        ):
                            relative_symlink(pooled_dir, ws_traj_dir)
                        else:
                            shutil.rmtree(pooled_dir, ignore_errors=True)
                    except Exception:
                        shutil.rmtree(pooled_dir, ignore_errors=True)
                if not ws_traj_dir.exists():
                    pooled_dir.mkdir(parents=True, exist_ok=True)
                    materialize_prepared_trajectory(prepared, pooled_dir)
                    relative_symlink(pooled_dir, ws_traj_dir)
            else:
                ws_traj_dir.mkdir(parents=True, exist_ok=True)
                materialize_prepared_trajectory(prepared, ws_traj_dir)

        return simplified

    def _register_haystack_locally(
        self,
        namespace: str,
        ordered_tids: list[str],
        pool_items_by_tid: dict[str, dict[str, Any]],
    ) -> None:
        trajectories_map: dict[str, dict[str, Any]] = {}
        workflows_map: dict[str, dict[str, Any]] = {}
        transitions_list: list[dict[str, Any]] = []
        gotchas_list: list[dict[str, Any]] = []
        premises_map: dict[tuple[str, int], dict[str, Any]] = {}
        signatures_map: dict[tuple[str, int], dict[str, Any]] = {}

        for tid in ordered_tids:
            bundle = pool_items_by_tid[tid]
            trajectories_map[tid] = bundle["simplified"]
            workflows_map[tid] = bundle["workflow_summary"]
            transitions_list.extend(bundle["transitions"])
            gotchas_list.extend(bundle["gotchas"])
            for s_idx, inv in bundle["premises"].items():
                premises_map[(tid, int(s_idx))] = inv
            for s_idx, sig in bundle["state_signatures"].items():
                signatures_map[(tid, int(s_idx))] = sig

        self._haystacks[namespace] = {
            "trajectory_order": list(ordered_tids),
            "trajectories": trajectories_map,
            "workflows": workflows_map,
            "transitions": transitions_list,
            "gotchas": gotchas_list,
            "premises": premises_map,
            "state_signatures": signatures_map,
        }
        self._active_namespace = namespace
        self.inserted_trajectory_ids = list(ordered_tids)
        self._inserted_set = set(ordered_tids)

    def _ingest_namespace_if_needed(self, namespace: str, all_turns: list[dict[str, Any]]) -> None:
        if self._is_namespace_ingested(namespace):
            return
        self._cml_write_batch(all_turns, namespace=namespace)
        self._cml_consolidate_windowed(namespace=namespace)
        self._record_ingested_namespace(namespace)

    def _flush_pending_cml_turns(self) -> None:
        with self._insert_lock:
            if not self._staged_trajectories or self._staging_finalized:
                return
            staged_trajs = list(self._staged_trajectories)
            turns_by_tid = dict(self._staged_turns_by_tid)
            pools_by_tid = dict(self._staged_pool_items_by_tid)
            ordered_tids = [str(t["id"]) for t in staged_trajs]
            namespace = _compute_haystack_namespace(staged_trajs)
            self._register_haystack_locally(namespace, ordered_tids, pools_by_tid)
            self._staging_finalized = True

        all_turns: list[dict[str, Any]] = []
        for tid in ordered_tids:
            all_turns.extend(turns_by_tid.get(tid) or [])
        self._ingest_namespace_if_needed(namespace, all_turns)

    def finalize_inserts(self) -> None:
        """Flush any staged haystack trajectories before online query timing starts."""
        self._flush_pending_cml_turns()

    def insert(
        self,
        trajectories: dict[str, object] | list[dict[str, object]] | tuple[dict[str, object], ...],
    ) -> None:
        """Index either a complete haystack (`list[dict]`) or one trajectory (`dict`, per `Memory` ABC)."""
        if isinstance(trajectories, (list, tuple)):
            traj_list = list(trajectories)
            with self._insert_lock:
                self._staged_trajectories.clear()
                self._staged_turns_by_tid.clear()
                self._staged_pool_items_by_tid.clear()
                self._staging_finalized = True

                if not traj_list:
                    self._active_namespace = "lme_hs_empty"
                    self.inserted_trajectory_ids = []
                    self._inserted_set = set()
                    return

                simplified_list: list[dict[str, Any]] = []
                ordered_tids: list[str] = []
                seen_tids: set[str] = set()
                for raw_traj in traj_list:
                    require(isinstance(raw_traj, dict), "Each trajectory must be a dict")
                    simp = self._prepare_one_trajectory(raw_traj, strict_ws_new=False)
                    tid = str(simp["id"])
                    if tid in seen_tids:
                        continue
                    seen_tids.add(tid)
                    simplified_list.append(simp)
                    ordered_tids.append(tid)

                namespace = _compute_haystack_namespace(simplified_list)
                already_local = namespace in self._haystacks
                if already_local:
                    hs = self._haystacks[namespace]
                    self._active_namespace = namespace
                    self.inserted_trajectory_ids = list(hs["trajectory_order"])
                    self._inserted_set = set(hs["trajectory_order"])
                    all_turns: list[dict[str, Any]] = []
                else:
                    pool_items_by_tid: dict[str, dict[str, Any]] = {}
                    all_turns = []
                    for simp in simplified_list:
                        tid = str(simp["id"])
                        bundle, t_turns = self._build_five_pool_artifacts(simp)
                        pool_items_by_tid[tid] = bundle
                        all_turns.extend(t_turns)
                    self._register_haystack_locally(namespace, ordered_tids, pool_items_by_tid)

            if not already_local or not self._is_namespace_ingested(namespace):
                if not all_turns and already_local:
                    hs = self._haystacks[namespace]
                    for tid in hs["trajectory_order"]:
                        _, t_turns = self._build_five_pool_artifacts(hs["trajectories"][tid])
                        all_turns.extend(t_turns)
                self._ingest_namespace_if_needed(namespace, all_turns)
            return

        require(isinstance(trajectories, dict), "insert expects a trajectory dict or list of dicts")
        with self._insert_lock:
            if self._staging_finalized:
                self._staged_trajectories.clear()
                self._staged_turns_by_tid.clear()
                self._staged_pool_items_by_tid.clear()
                self._staging_finalized = False

            simp = self._prepare_one_trajectory(trajectories, strict_ws_new=False)
            tid = str(simp["id"])
            if tid in self._staged_pool_items_by_tid:
                raise RuntimeError(f"Duplicate trajectory insert attempted: {tid}")

            bundle, t_turns = self._build_five_pool_artifacts(simp)
            self._staged_trajectories.append(simp)
            self._staged_pool_items_by_tid[tid] = bundle
            self._staged_turns_by_tid[tid] = t_turns

            ordered_tids = [str(t["id"]) for t in self._staged_trajectories]
            namespace = _compute_haystack_namespace(self._staged_trajectories)
            self._register_haystack_locally(namespace, ordered_tids, self._staged_pool_items_by_tid)

    def _cml_read_with_meta(
        self,
        query_text: str,
        *,
        max_results: int,
        namespace: str,
        memory_types: list[str] | None = None,
        fast_mode: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Any], dict[str, Any]]:
        if not query_text or not query_text.strip():
            return [], [], [], {}
        url = f"{self.cml_base_url}/api/v1/memory/read"
        headers = {
            "X-API-Key": self.cml_api_key,
            "X-Tenant-ID": self._tenant_id,
        }
        payload: dict[str, Any] = {
            "query": query_text.strip()[:1200],
            "max_results": max_results,
            "format": "list",
            "namespace": namespace,
        }
        if memory_types is not None:
            payload["memory_types"] = list(memory_types)
        if fast_mode:
            payload["fast_mode"] = True
        if self.intrinsic_mode != "off":
            target_model = self.intrinsic_target_model or self.controller_model
            if target_model:
                payload["target_model"] = target_model

        for attempt in range(3):
            try:
                resp = self._get_http_session().post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=60.0,
                )
                if resp.status_code in (429, 502, 503, 504):
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
                    continue
                resp.raise_for_status()
                body = resp.json() or {}
                raw_memories = body.get("memories") or []
                raw_constraints = body.get("constraints") or []
                raw_warnings = body.get("warnings")
                warnings_list = (
                    list(raw_warnings)
                    if isinstance(raw_warnings, list)
                    else ([raw_warnings] if raw_warnings else [])
                )
                raw_meta = body.get("retrieval_meta")
                retrieval_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}

                admitted_memories: list[dict[str, Any]] = []
                for m in raw_memories:
                    if not isinstance(m, dict):
                        continue
                    meta = m.get("metadata") or {}
                    rec_ns = m.get("namespace") or meta.get("namespace")
                    if rec_ns and str(rec_ns) != namespace:
                        continue
                    tid = str(meta.get("trajectory_id") or "")
                    if tid and tid not in self._inserted_set:
                        continue
                    admitted_memories.append(m)

                admitted_constraints: list[dict[str, Any]] = []
                for c in raw_constraints:
                    if isinstance(c, dict):
                        c_meta = c.get("metadata") or {}
                        c_ns = c.get("namespace") or c_meta.get("namespace")
                        if c_ns and str(c_ns) != namespace:
                            continue
                        c_tid = str(c_meta.get("trajectory_id") or "")
                        if c_tid and c_tid not in self._inserted_set:
                            continue
                        admitted_constraints.append(c)
                    elif isinstance(c, str) and c.strip():
                        admitted_constraints.append({"text": c.strip()})

                return admitted_memories, admitted_constraints, warnings_list, retrieval_meta
            except Exception:
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
        return [], [], [], {}

    def _cml_read(
        self,
        query_text: str,
        *,
        max_results: int,
        namespace: str,
        memory_types: list[str] | None = None,
        fast_mode: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        memories, constraints, warnings_list, retrieval_meta = self._cml_read_with_meta(
            query_text,
            max_results=max_results,
            namespace=namespace,
            memory_types=memory_types,
            fast_mode=fast_mode,
        )
        self._last_read_meta_local.last = {
            "warnings": warnings_list,
            "retrieval_meta": retrieval_meta,
        }
        return memories, constraints

    def _lexical_fallback_states(
        self, query: str, haystack: dict[str, Any]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        q_tokens = [
            tok
            for tok in dict.fromkeys(re.findall(r"[a-z0-9_/-]{3,}", (query or "").lower()))
            if tok not in STOPWORDS
        ]
        workflows: dict[str, dict[str, Any]] = haystack["workflows"]
        premises: dict[tuple[str, int], dict[str, Any]] = haystack["premises"]
        ordered_tids: list[str] = haystack["trajectory_order"]

        if not q_tokens:
            return ordered_tids[: self.max_workflows], []

        wf_scored: list[tuple[float, str]] = []
        for tid in ordered_tids:
            wf = workflows.get(tid) or {}
            blob = (
                f"{wf.get('goal', '')} {' '.join(wf.get('visited_pages') or [])} "
                f"{wf.get('action_sequence', '')} {' '.join(wf.get('gotcha_notes') or [])}"
            ).lower()
            hits = sum(1 for tok in q_tokens if tok in blob)
            if hits > 0:
                wf_scored.append((hits / len(q_tokens), tid))
        wf_scored.sort(key=lambda x: x[0], reverse=True)

        state_scored: list[dict[str, Any]] = []
        for (tid, s_idx), inv in premises.items():
            blob = "\n".join(inv.get("raw_lines") or []).lower()
            hits = sum(1 for tok in q_tokens if tok in blob)
            if hits > 0:
                state_scored.append(
                    {
                        "trajectory_id": tid,
                        "state_index": s_idx,
                        "score": round(hits / len(q_tokens), 4),
                        "rank": 1,
                        "query": query,
                    }
                )
        state_scored.sort(key=lambda h: float(h["score"]), reverse=True)
        top_tids = [tid for _, tid in wf_scored[: self.max_workflows]] or ordered_tids[
            : self.max_workflows
        ]
        return top_tids, state_scored[: self.max_state_slices]

    def _load_stored_trajectory(self, namespace: str, trajectory_id: str) -> dict[str, Any]:
        hs = self._haystacks.get(namespace)
        if hs and trajectory_id in hs["trajectories"]:
            return hs["trajectories"][trajectory_id]
        require(self.workspace_dir is not None, "Trajectory not in memory and workspace_dir unset")
        traj_path = self.workspace_dir / "trajectories" / trajectory_id / "trajectory.json"
        payload = load_json(traj_path)
        require(isinstance(payload, dict), f"Invalid trajectory.json for {trajectory_id}")
        return payload

    @staticmethod
    def _extract_cml_server_signals(
        warnings_list: list[Any], retrieval_meta: dict[str, Any]
    ) -> list[str]:
        signals: list[str] = []
        seen: set[str] = set()

        def _push(msg: str) -> None:
            norm = _normalize_ws(msg)
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                signals.append(norm)

        for w in warnings_list:
            if isinstance(w, str) and w.strip():
                _push(f"[CML Server Warning] {w}")
            elif isinstance(w, dict):
                txt = str(
                    w.get("message") or w.get("text") or w.get("detail") or w.get("reason") or ""
                ).strip()
                if txt:
                    _push(f"[CML Server Warning] {txt}")

        if retrieval_meta:
            for key in ("warnings", "ca1_warnings", "reality_warnings", "diagnostics"):
                val = retrieval_meta.get(key)
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, str) and item.strip():
                            _push(f"[CA1RealityMonitor] {item}")
                        elif isinstance(item, dict):
                            txt = str(
                                item.get("message") or item.get("text") or item.get("reason") or ""
                            ).strip()
                            if txt:
                                _push(f"[CA1RealityMonitor] {txt}")
                elif isinstance(val, str) and val.strip():
                    _push(f"[CA1RealityMonitor] {val}")

            for rm_key in ("reality_monitor", "ca1_reality_monitor", "ca1"):
                rm_val = retrieval_meta.get(rm_key)
                if isinstance(rm_val, dict):
                    rm_status = str(rm_val.get("status") or rm_val.get("verdict") or "").strip()
                    rm_reason = str(
                        rm_val.get("reason") or rm_val.get("message") or rm_val.get("summary") or ""
                    ).strip()
                    rm_warns = rm_val.get("warnings")
                    if isinstance(rm_warns, list):
                        for rw in rm_warns:
                            if isinstance(rw, str) and rw.strip():
                                _push(f"[CA1RealityMonitor] {rw}")
                    if rm_reason:
                        prefix = (
                            f"[CA1RealityMonitor:{rm_status}]"
                            if rm_status
                            else "[CA1RealityMonitor]"
                        )
                        _push(f"{prefix} {rm_reason}")
                    elif rm_status and rm_status.lower() in {
                        "warning",
                        "uncertain",
                        "abstain",
                        "contradiction",
                        "low_confidence",
                        "insufficient",
                    }:
                        _push(f"[CA1RealityMonitor] status={rm_status}")
                elif isinstance(rm_val, str) and rm_val.strip():
                    _push(f"[CA1RealityMonitor] {rm_val}")

            for flag_key in (
                "abstention_recommended",
                "should_abstain",
                "low_confidence",
                "contradiction_detected",
                "insufficient_evidence",
            ):
                if retrieval_meta.get(flag_key) is True:
                    reason = str(
                        retrieval_meta.get("uncertainty_reason")
                        or retrieval_meta.get("abstention_reason")
                        or retrieval_meta.get("conflict_summary")
                        or retrieval_meta.get("diagnostic_summary")
                        or ""
                    ).strip()
                    detail = f": {reason}" if reason else ""
                    _push(f"[CA1RealityMonitor] {flag_key}=true{detail}")

            for txt_key in (
                "uncertainty_reason",
                "abstention_reason",
                "conflict_summary",
                "diagnostic_summary",
            ):
                txt_val = retrieval_meta.get(txt_key)
                if isinstance(txt_val, str) and txt_val.strip():
                    _push(f"[CA1RealityMonitor] {txt_val}")

        return signals

    def query(
        self,
        query: str,
        query_image: Any = None,
    ) -> list[MemoryContextItem]:
        t0 = time.perf_counter()
        require(isinstance(query, str) and query.strip(), "cml query must be non-empty")
        self._flush_pending_cml_turns()

        namespace = self._active_namespace
        if not namespace or namespace not in self._haystacks or not self.inserted_trajectory_ids:
            return []

        haystack = self._haystacks[namespace]
        premises_map: dict[tuple[str, int], dict[str, Any]] = haystack["premises"]
        signatures_map: dict[tuple[str, int], dict[str, Any]] = haystack["state_signatures"]
        local_transitions: list[dict[str, Any]] = haystack["transitions"]
        local_gotchas: list[dict[str, Any]] = haystack["gotchas"]
        workflows_map: dict[str, dict[str, Any]] = haystack["workflows"]
        traj_order: list[str] = list(haystack.get("trajectory_order") or [])
        num_trajs = max(1, len(traj_order))
        traj_pos: dict[str, int] = {tid: idx for idx, tid in enumerate(traj_order)}
        trajectories_map: dict[str, dict[str, Any]] = haystack.get("trajectories") or {}
        traj_num_states: dict[str, int] = {}
        for tid in traj_order:
            wf_obj = workflows_map.get(tid) or {}
            sc = wf_obj.get("state_count")
            if isinstance(sc, int) and sc > 0:
                traj_num_states[tid] = sc
            else:
                traj_num_states[tid] = (
                    len((trajectories_map.get(tid) or {}).get("states") or []) or 1
                )

        is_transition_q = bool(TRANSITION_QUERY_RE.search(query))
        is_procedural_q = bool(PROCEDURAL_QUERY_RE.search(query))
        is_dynamic_current_q = not bool(HISTORICAL_STATE_QUERY_RE.search(query))

        def _supersession_mult(tid: str, s_idx: int) -> float:
            if not is_dynamic_current_q:
                return 1.0
            pos = traj_pos.get(tid, 0)
            n_st = max(1, traj_num_states.get(tid, 1))
            clamped_s = max(0, min(int(s_idx), n_st - 1))
            return (
                1.0 + 0.08 * (pos / max(1, num_trajs - 1)) + 0.03 * (clamped_s / max(1, n_st - 1))
            )

        # 1. Multimodal `query_image` perceptual/SHA1 matching (zero-LLM, sub-ms)
        image_matched_states: list[dict[str, Any]] = []
        image_cue = ""
        if query_image is not None:
            q_sig = _compute_image_signature(query_image)
            if q_sig is not None:
                for (tid, s_idx), st_sig in signatures_map.items():
                    sim = _image_signature_similarity(q_sig, st_sig)
                    if sim >= 0.82:
                        image_matched_states.append(
                            {
                                "trajectory_id": tid,
                                "state_index": s_idx,
                                "similarity": sim,
                                "screenshot_path": st_sig.get("screenshot_path", ""),
                            }
                        )
                image_matched_states.sort(
                    key=lambda m: (
                        float(m["similarity"]),
                        traj_pos.get(str(m["trajectory_id"]), 0) if is_dynamic_current_q else 0,
                        int(m["state_index"]) if is_dynamic_current_q else -int(m["state_index"]),
                    ),
                    reverse=True,
                )
                if image_matched_states:
                    lead = image_matched_states[0]
                    inv = premises_map.get((lead["trajectory_id"], lead["state_index"])) or {}
                    landmarks = " ".join((inv.get("visual_landmarks") or [])[:4])
                    image_cue = _normalize_ws(f"{inv.get('root_title', '')} {landmarks}")

        # 2. Controller query decomposition + concurrent CML reads (surface + workflow + gotcha)
        surface_queries, workflow_query = self._expand_queries_with_controller(
            query, image_cue=image_cue
        )
        primary_query = surface_queries[0]

        read_tasks: list[tuple[str, str, int, list[str] | None, bool]] = [
            ("primary", sq, self.top_k, None, idx > 0) for idx, sq in enumerate(surface_queries)
        ]
        if workflow_query and workflow_query.lower() not in {sq.lower() for sq in surface_queries}:
            read_tasks.append(("workflow", workflow_query, max(12, self.top_k // 2), None, True))
        read_tasks.append(
            ("gotcha", primary_query, self.gotcha_top_k, ["gotcha", "constraint"], True)
        )

        read_overridden = (
            type(self)._cml_read is not CMLMemory._cml_read or "_cml_read" in self.__dict__
        )

        def _exec_read(
            q_txt: str, k_lim: int, m_types: list[str] | None, fast_mode: bool
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Any], dict[str, Any]]:
            if read_overridden:
                res = self._cml_read(
                    q_txt,
                    max_results=k_lim,
                    namespace=namespace,
                    memory_types=m_types,
                    fast_mode=fast_mode,
                )
                if isinstance(res, tuple) and len(res) == 4:
                    return res  # type: ignore[return-value]
                mems, cons = res
                return mems, cons, [], {}
            return self._cml_read_with_meta(
                q_txt,
                max_results=k_lim,
                namespace=namespace,
                memory_types=m_types,
                fast_mode=fast_mode,
            )

        with ThreadPoolExecutor(max_workers=max(2, len(read_tasks))) as pool:
            futs = [
                pool.submit(_exec_read, q_txt, k_lim, m_types, fast_mode)
                for _kind, q_txt, k_lim, m_types, fast_mode in read_tasks
            ]
            read_results = [fut.result() for fut in futs]

        traj_score_acc: Counter[str] = Counter()
        traj_query_hits: dict[str, set[int]] = {}
        query_state_blocks: list[tuple[str, list[dict[str, Any]]]] = []
        retrieved_transitions: list[dict[str, Any]] = []
        seen_transition_keys: set[tuple[str, int, int]] = set()
        retrieved_gotcha_texts: list[str] = []
        seen_gotcha_texts: set[str] = set()
        consolidated_gists: dict[str, str] = {}
        cml_server_signals: list[str] = []
        seen_server_signals: set[str] = set()
        cml_retrieval_meta: dict[str, Any] = {}

        def _add_gotcha_text(txt: str) -> None:
            norm = _normalize_ws(txt)
            if norm and norm.lower() not in seen_gotcha_texts:
                seen_gotcha_texts.add(norm.lower())
                retrieved_gotcha_texts.append(norm)

        # Boost/pin `query_image`-matched states at the top of candidate state blocks
        if image_matched_states:
            pinned_hits: list[dict[str, Any]] = []
            for rank_i, im in enumerate(image_matched_states[: self.max_state_slices]):
                tid = im["trajectory_id"]
                s_idx = int(im["state_index"])
                boost_score = (1.5 + 0.5 * float(im["similarity"])) * _supersession_mult(tid, s_idx)
                traj_score_acc[tid] += boost_score
                pinned_hits.append(
                    {
                        "trajectory_id": tid,
                        "state_index": s_idx,
                        "score": boost_score,
                        "rank": rank_i + 1,
                        "query": f"[query_image match sim={im['similarity']:.2f}] {primary_query}",
                        "image_matched": True,
                    }
                )
            query_state_blocks.append(("[query_image]", pinned_hits))

        for task_idx, (
            (task_role, q_txt, _k, _mt, _fast),
            (memories, constraints, warnings_list, r_meta),
        ) in enumerate(zip(read_tasks, read_results, strict=True)):
            if r_meta:
                cml_retrieval_meta[task_role] = r_meta
            for sig_txt in self._extract_cml_server_signals(warnings_list, r_meta):
                if sig_txt.lower() not in seen_server_signals:
                    seen_server_signals.add(sig_txt.lower())
                    cml_server_signals.append(sig_txt)

            for c in constraints:
                c_txt = str(c.get("text") or c.get("content") or "")
                if c_txt:
                    _add_gotcha_text(c_txt)

            if task_role == "gotcha":
                for mem in memories:
                    m_txt = str(mem.get("text") or mem.get("content") or "")
                    if m_txt:
                        _add_gotcha_text(m_txt)
                    meta = mem.get("metadata") or {}
                    tid = str(meta.get("trajectory_id") or "")
                    if tid and tid in self._inserted_set:
                        traj_score_acc[tid] += 0.35 * float(
                            mem.get("relevance") or mem.get("score") or 0.5
                        )
                continue

            if task_role == "workflow":
                for rank_idx, mem in enumerate(memories):
                    meta = mem.get("metadata") or {}
                    tid = str(meta.get("trajectory_id") or "")
                    if tid and tid in self._inserted_set:
                        rel = float(mem.get("relevance") or mem.get("score") or 0.5)
                        w_mult = 1.25 if str(meta.get("lme_kind") or "") == "workflow" else 0.75
                        decay_rate = 0.04 if is_dynamic_current_q else 0.12
                        traj_score_acc[tid] += w_mult * rel / (1.0 + decay_rate * rank_idx)
                        traj_query_hits.setdefault(tid, set()).add(task_idx)
                continue

            state_hits_for_q: list[dict[str, Any]] = []
            for rank_idx, mem in enumerate(memories):
                meta = mem.get("metadata") or {}
                tid = str(meta.get("trajectory_id") or "")
                rel = float(mem.get("relevance") or mem.get("score") or 0.5)
                kind = str(meta.get("lme_kind") or "")
                m_type = str(mem.get("type") or mem.get("memory_type") or "")
                m_text = _normalize_ws(str(mem.get("text") or mem.get("content") or ""))

                if kind == "gotcha" or m_type in {"gotcha", "constraint"}:
                    if m_text:
                        _add_gotcha_text(m_text)

                if not tid or tid not in self._inserted_set:
                    continue

                if kind == "consolidated_gist" or meta.get("conway_tier") == "chapter_gist":
                    if m_text and tid not in consolidated_gists:
                        consolidated_gists[tid] = m_text[:600]

                decay_rate = 0.04 if is_dynamic_current_q else 0.12
                rank_decay = 1.0 / (1.0 + decay_rate * rank_idx)
                traj_score_acc[tid] += rel * rank_decay
                traj_query_hits.setdefault(tid, set()).add(task_idx)

                if kind == "transition" or m_type == "state_transition":
                    pre_idx = int(meta.get("pre_state_index", meta.get("state_index", 0)))
                    post_idx = int(meta.get("post_state_index", pre_idx + 1))
                    t_key = (tid, pre_idx, post_idx)
                    if t_key not in seen_transition_keys:
                        seen_transition_keys.add(t_key)
                        retrieved_transitions.append(
                            {
                                "trajectory_id": tid,
                                "pre_state_index": pre_idx,
                                "post_state_index": post_idx,
                                "score": rel,
                                "text": m_text,
                                "before_screenshot": str(meta.get("before_screenshot") or ""),
                                "after_screenshot": str(meta.get("after_screenshot") or ""),
                            }
                        )
                    target_idx = post_idx if is_transition_q else pre_idx
                    state_hits_for_q.append(
                        {
                            "trajectory_id": tid,
                            "state_index": target_idx,
                            "score": rel
                            * (1.15 if is_transition_q else 0.95)
                            * _supersession_mult(tid, target_idx),
                            "rank": rank_idx + 1,
                            "query": q_txt,
                        }
                    )
                elif kind == "state" or m_type == "observation":
                    s_idx = int(meta.get("state_index", -1))
                    if s_idx >= 0:
                        state_hits_for_q.append(
                            {
                                "trajectory_id": tid,
                                "state_index": s_idx,
                                "score": rel * _supersession_mult(tid, s_idx),
                                "rank": rank_idx + 1,
                                "query": q_txt,
                            }
                        )
            if state_hits_for_q:
                if is_dynamic_current_q:
                    state_hits_for_q.sort(
                        key=lambda h: (
                            float(h["score"]),
                            traj_pos.get(h["trajectory_id"], 0),
                            int(h["state_index"]),
                        ),
                        reverse=True,
                    )
                query_state_blocks.append((q_txt, state_hits_for_q))

        for tid, q_set in traj_query_hits.items():
            if len(q_set) >= 2:
                traj_score_acc[tid] *= 1.0 + 0.15 * (len(q_set) - 1)

        if is_dynamic_current_q:
            for tid in list(traj_score_acc):
                traj_score_acc[tid] *= 1.0 + 0.08 * (traj_pos.get(tid, 0) / max(1, num_trajs - 1))

        top_workflow_tids = [tid for tid, _ in traj_score_acc.most_common(self.max_workflows)]
        fallback_slices: list[dict[str, Any]] = []
        if not top_workflow_tids:
            top_workflow_tids, fallback_slices = self._lexical_fallback_states(query, haystack)
            if is_dynamic_current_q:
                for fs in fallback_slices:
                    fs["score"] = float(fs["score"]) * _supersession_mult(
                        str(fs["trajectory_id"]), int(fs["state_index"])
                    )
                fallback_slices.sort(
                    key=lambda h: (
                        float(h["score"]),
                        traj_pos.get(h["trajectory_id"], 0),
                        int(h["state_index"]),
                    ),
                    reverse=True,
                )

        # Round-robin diverse state slice selection
        selected_slices: list[dict[str, Any]] = []
        covered_states: set[tuple[str, int]] = set()

        def _overlaps_existing(tid: str, center: int) -> bool:
            return any(
                (tid, offset) in covered_states
                for offset in range(center - self.slice_radius, center + self.slice_radius + 1)
            )

        for _, hits in query_state_blocks:
            taken_for_q = 0
            for hit in hits:
                if len(selected_slices) >= self.max_state_slices:
                    break
                if taken_for_q >= self.per_query_slice_cap and not hit.get("image_matched"):
                    break
                tid = hit["trajectory_id"]
                c_idx = int(hit["state_index"])
                if _overlaps_existing(tid, c_idx):
                    continue
                selected_slices.append(hit)
                for offset in range(c_idx - self.slice_radius, c_idx + self.slice_radius + 1):
                    covered_states.add((tid, offset))
                taken_for_q += 1

        if len(selected_slices) < self.max_state_slices:
            remaining = [hit for _, hits in query_state_blocks for hit in hits] + fallback_slices
            remaining.sort(
                key=lambda h: (
                    float(h["score"]),
                    traj_pos.get(h["trajectory_id"], 0) if is_dynamic_current_q else 0,
                    int(h["state_index"]) if is_dynamic_current_q else 0,
                ),
                reverse=True,
            )
            for hit in remaining:
                if len(selected_slices) >= self.max_state_slices:
                    break
                tid = hit["trajectory_id"]
                c_idx = int(hit["state_index"])
                if _overlaps_existing(tid, c_idx):
                    continue
                selected_slices.append(hit)
                for offset in range(c_idx - self.slice_radius, c_idx + self.slice_radius + 1):
                    covered_states.add((tid, offset))

        if not selected_slices and top_workflow_tids:
            lead_tid = top_workflow_tids[0]
            traj = self._load_stored_trajectory(namespace, lead_tid)
            states = traj.get("states") or []
            if states:
                selected_slices.append(
                    {
                        "trajectory_id": lead_tid,
                        "state_index": len(states) // 2,
                        "score": 0.5,
                        "rank": 1,
                        "query": primary_query,
                    }
                )

        # Backfill local transitions & gotchas for top retrieved trajectories so side effects & traps are complete
        relevant_tids = list(
            dict.fromkeys(top_workflow_tids + [s["trajectory_id"] for s in selected_slices])
        )
        relevant_tid_set = set(relevant_tids)

        # 3. Deterministic Environment Premise & Affordance Verifier over untruncated Pool-5 inventories
        premise_report = _verify_environment_premises(
            query=query,
            retrieved_tids=relevant_tids,
            premises_by_state=premises_map,
            all_haystack_tids=traj_order,
        )
        target_terms = [t["label"] for t in premise_report["targets"]]

        # Canonical All-Sessions Ecphory Rescue: promote up to 2 rescued states into selected_slices & relevant_tids
        rescued_list: list[tuple[str, int]] = list(premise_report.get("rescued_states") or [])
        for r_tid, r_sidx in rescued_list[:2]:
            already_covered = any(
                s["trajectory_id"] == r_tid
                and abs(int(s["state_index"]) - int(r_sidx)) <= self.slice_radius
                for s in selected_slices
            )
            if not already_covered:
                rescued_hit = {
                    "trajectory_id": r_tid,
                    "state_index": int(r_sidx),
                    "score": 1.25 * _supersession_mult(r_tid, int(r_sidx)),
                    "rank": 1,
                    "query": f"[canonical ecphory rescue] {primary_query}",
                    "rescued": True,
                }
                if len(selected_slices) >= self.max_state_slices:
                    tid_counts = Counter(s["trajectory_id"] for s in selected_slices)
                    non_pinned = [
                        (idx, s)
                        for idx, s in enumerate(selected_slices)
                        if not s.get("rescued") and not s.get("image_matched")
                    ]
                    redundant = [
                        (idx, s) for idx, s in non_pinned if tid_counts[s["trajectory_id"]] > 1
                    ]
                    candidates = (
                        redundant
                        or non_pinned
                        or [
                            (idx, s)
                            for idx, s in enumerate(selected_slices)
                            if not s.get("rescued")
                        ]
                    )
                    if candidates:
                        victim_idx, _ = min(candidates, key=lambda pair: float(pair[1]["score"]))
                        selected_slices[victim_idx] = rescued_hit
                else:
                    selected_slices.append(rescued_hit)
            if r_tid not in relevant_tid_set:
                relevant_tids.append(r_tid)
                relevant_tid_set.add(r_tid)

        diag_contradictions: list[str] = list(premise_report.get("diagnostic_contradictions") or [])
        effective_center_axtree_max_chars = self.center_axtree_max_chars

        for g in local_gotchas:
            if g["trajectory_id"] in relevant_tid_set:
                _add_gotcha_text(g["summary"])

        if len(retrieved_transitions) < self.max_transitions:
            center_pairs = {(s["trajectory_id"], int(s["state_index"])) for s in selected_slices}
            for tr in local_transitions:
                if len(retrieved_transitions) >= self.max_transitions:
                    break
                t_key = (tr["trajectory_id"], tr["pre_state_index"], tr["post_state_index"])
                if t_key in seen_transition_keys:
                    continue
                if (
                    (tr["trajectory_id"], tr["pre_state_index"]) in center_pairs
                    or (tr["trajectory_id"], tr["post_state_index"]) in center_pairs
                    or (is_transition_q and tr["trajectory_id"] in relevant_tid_set)
                ):
                    seen_transition_keys.add(t_key)
                    retrieved_transitions.append(
                        {
                            "trajectory_id": tr["trajectory_id"],
                            "pre_state_index": tr["pre_state_index"],
                            "post_state_index": tr["post_state_index"],
                            "score": 0.65,
                            "text": (
                                f"({tr['page_anchor_t']}) --[{tr['action']}]--> "
                                f"({tr['page_anchor_t1']}) | {tr['summary']}"
                            ),
                            "before_screenshot": tr["before_screenshot"],
                            "after_screenshot": tr["after_screenshot"],
                        }
                    )

        items: list[MemoryContextItem] = []

        # Optional ActiveCML canonical KV prefix prepended at top for APC prefix caching
        intrinsic_spec: dict[str, Any] = {}
        if self.intrinsic_mode != "off":
            preferred_roles = (
                ("workflow", "gotcha", "primary")
                if is_procedural_q
                else ("gotcha", "workflow", "primary")
            )
            fallback_intrinsic_spec: dict[str, Any] | None = None
            for role_key in dict.fromkeys((*preferred_roles, *tuple(cml_retrieval_meta.keys()))):
                role_meta = cml_retrieval_meta.get(role_key)
                if not isinstance(role_meta, dict):
                    continue
                cand_spec = role_meta.get("intrinsic_injection")
                if not isinstance(cand_spec, dict):
                    continue
                if fallback_intrinsic_spec is None:
                    fallback_intrinsic_spec = cand_spec
                has_prefix = bool(str(cand_spec.get("canonical_kv_prefix") or "").strip())
                has_bias = bool(cand_spec.get("logit_bias"))
                if has_prefix or has_bias:
                    intrinsic_spec = cand_spec
                    break
            if not intrinsic_spec and fallback_intrinsic_spec is not None:
                intrinsic_spec = fallback_intrinsic_spec
            if self.intrinsic_mode in {"prefix", "full"}:
                canonical_prefix = str(intrinsic_spec.get("canonical_kv_prefix") or "").strip()
                if canonical_prefix:
                    canonical_prefix = _cap_canonical_kv_prefix(canonical_prefix)
                    items.append({"type": "text", "value": f"{canonical_prefix}\n"})

        # Top-of-context Section: Active Environment Constraints, Gotchas & Premise Verification
        verifier_lines: list[str] = [
            "## Active Environment Constraints, Gotchas & Premise Verification\n"
        ]
        if cml_server_signals:
            verifier_lines.append("### CML Metacognitive & Reality-Monitor Signals\n")
            for sig_ln in cml_server_signals[:6]:
                verifier_lines.append(f"- {sig_ln}\n")
        if diag_contradictions:
            verifier_lines.append("### Disconfirmed UI Premises (Diagnostic Contradictions)\n")
            for dc in diag_contradictions[:4]:
                verifier_lines.append(f"- [DIAGNOSTIC CONTRADICTION] {dc}\n")
        if premise_report["warnings"]:
            verifier_lines.append("### Premise & Affordance Warnings\n")
            for w in premise_report["warnings"][:6]:
                verifier_lines.append(f"- {w}\n")
        if premise_report["restricted"]:
            verifier_lines.append("### Restricted (Disabled / Readonly) UI Controls\n")
            for r in premise_report["restricted"][:8]:
                verifier_lines.append(f"- [RESTRICTED CONTROL] {r}\n")
        if premise_report["verified"]:
            verifier_lines.append("### Verified UI Controls & Options on Page\n")
            for v in premise_report["verified"][:10]:
                verifier_lines.append(f"- [VERIFIED] {v}\n")
        actual_ctrls_top = list(premise_report.get("actual_controls_on_page") or [])
        if actual_ctrls_top and (
            diag_contradictions or premise_report["warnings"] or premise_report["restricted"]
        ):
            verifier_lines.append("### Verified Controls & Options Actually Observed on Page\n")
            for ac in actual_ctrls_top[:6]:
                verifier_lines.append(f"- {ac}\n")
        if retrieved_gotcha_texts:
            verifier_lines.append("### Active Gotchas, Failure Traps & No-Op Warnings\n")
            for g_txt in retrieved_gotcha_texts[:8]:
                verifier_lines.append(f"- {g_txt}\n")
        if retrieved_transitions:
            verifier_lines.append("### Observed State Transitions & Side Effects\n")
            for tr in retrieved_transitions[: self.max_transitions]:
                verifier_lines.append(
                    f"- [traj={tr['trajectory_id']} {tr['pre_state_index']}->{tr['post_state_index']}] "
                    f"{tr['text']}\n"
                )
        verifier_lines.append(
            "### Metacognitive Source-Monitoring & Recall-to-Reject Protocol\n"
            "- **(a) Observed Premise Disconfirmation (Recall-to-Reject):** When the target "
            "page/form/table/workflow IS shown below, verify spatial adjacency, exact counts, "
            "tabs/columns/options, state transitions, and disabled/readonly flags. If the question "
            "presupposes a field, N-th tab/option/stage/link, state change, or edit capability that "
            "is absent or restricted on that observed page, explicitly state it does NOT exist and "
            "cite what is actually shown — never guess a nearby control and NEVER output `UNKNOWN` "
            "when the observed page disproves the premise.\n"
            "- **(b) True Unobserved Target:** Reserve `UNKNOWN` strictly for when the target "
            "page or workflow itself was never observed in memory.\n"
        )
        items.append({"type": "text", "value": "".join(verifier_lines).strip() + "\n"})

        # Section 2: Workflow Playbooks
        total_sessions = len(traj_order) or max(1, len(self.inserted_trajectory_ids))
        wf_action_line_cap = 45 if is_procedural_q else 35
        if top_workflow_tids:
            wf_lines: list[str] = [
                "## Retrieved Workflow Playbooks & Environment Observations (CognitiveMemoryLayer)\n"
            ]
            for rank_i, tid in enumerate(top_workflow_tids, start=1):
                wf = workflows_map.get(tid) or {}
                outcome_val = str(wf.get("outcome", "unknown"))
                sess_ord = traj_pos.get(tid, 0) + 1
                pages_str = " -> ".join((wf.get("visited_pages") or [])[:15])
                failure_note = (
                    "  * IMPORTANT: This task run ended in FAILURE — do NOT assume its attempted goal succeeded; "
                    "verify against the Premise Verification block and AXTree slices.\n"
                    if outcome_val.lower() == "failure"
                    else ""
                )
                act_lines = (wf.get("action_sequence") or "").splitlines()[:wf_action_line_cap]
                wf_lines.append(
                    f"\n### Workflow Memory {rank_i} (trajectory={tid}, "
                    f"session_order={sess_ord}/{total_sessions}, outcome={outcome_val.upper()})\n"
                    f"{failure_note}"
                    f"- Goal: {wf.get('goal', '')}\n"
                    f"- Start URL: {wf.get('start_url', '')}\n"
                    f"- Ordered Visited Pages / Modules: {pages_str}\n"
                )
                if tid in consolidated_gists:
                    wf_lines.append(f"- Consolidated Cortical Summary: {consolidated_gists[tid]}\n")
                wf_lines.append("- Action Sequence:\n" + "\n".join(act_lines) + "\n")
            items.append({"type": "text", "value": "".join(wf_lines).strip() + "\n"})

        # Section 3: Dereferenced State Slices with Query-Anchored Full-AXTree Slicing
        slice_state_screenshots: list[Path] = []
        slice_items: list[MemoryContextItem] = []
        if selected_slices:
            items.append(
                {
                    "type": "text",
                    "value": "\n## Retrieved UI State Slices & Transition Evidence\n",
                }
            )
            title_positions: dict[str, list[tuple[int, int, int]]] = {}
            url_positions: dict[str, list[tuple[int, int, int]]] = {}
            for slice_i, sl in enumerate(selected_slices):
                s_tid = sl["trajectory_id"]
                c_idx = int(sl["state_index"])
                inv_c = premises_map.get((s_tid, c_idx)) or {}
                norm_title = _normalize_ws(str(inv_c.get("root_title") or "")).lower()
                raw_url = str(inv_c.get("url") or "")
                if not raw_url:
                    tr_obj = trajectories_map.get(s_tid) or {}
                    for st_item in tr_obj.get("states") or []:
                        if (
                            isinstance(st_item, dict)
                            and int(st_item.get("state_index", -1)) == c_idx
                        ):
                            raw_url = str(st_item.get("url") or "")
                            break
                parsed_u = urlparse(raw_url)
                norm_url = (
                    f"{parsed_u.netloc}{parsed_u.path}".rstrip("/").lower() if raw_url else ""
                )
                pos_tuple = (traj_pos.get(s_tid, 0), c_idx, slice_i)
                if norm_title:
                    title_positions.setdefault(norm_title, []).append(pos_tuple)
                if norm_url:
                    url_positions.setdefault(norm_url, []).append(pos_tuple)

            latest_shared_slice_indices: set[int] = set()
            for group in list(title_positions.values()) + list(url_positions.values()):
                if len(group) >= 2:
                    best_pos = max(group, key=lambda x: (x[0], x[1]))
                    latest_shared_slice_indices.add(best_pos[2])

            traj_cache: dict[str, dict[str, Any]] = {}
            for slice_rank, sl in enumerate(selected_slices, start=1):
                tid = sl["trajectory_id"]
                center_idx = int(sl["state_index"])
                if tid not in traj_cache:
                    traj_cache[tid] = self._load_stored_trajectory(namespace, tid)
                traj = traj_cache[tid]
                states: list[dict[str, Any]] = list(traj.get("states") or [])
                state_map = {
                    int(st.get("state_index", idx)): st
                    for idx, st in enumerate(states)
                    if isinstance(st, dict)
                }
                transition_actions = _annotated_transition_actions(states)

                lo = max(0, center_idx - self.slice_radius)
                hi = min(len(states) - 1, center_idx + self.slice_radius)
                state_blocks: list[str] = []
                for s_i in range(lo, hi + 1):
                    st = state_map.get(s_i)
                    if st is None:
                        continue
                    is_center = s_i == center_idx
                    max_ax_chars = (
                        effective_center_axtree_max_chars
                        if is_center
                        else self.neighbor_axtree_max_chars
                    )
                    in_act = (
                        "<initial state>"
                        if s_i == 0 or s_i - 1 >= len(transition_actions)
                        else transition_actions[s_i - 1]
                    )
                    out_act = (
                        transition_actions[s_i]
                        if s_i < len(transition_actions)
                        else "<end of trajectory>"
                    )
                    thought_val = st.get("thoughts")
                    thought_txt = (
                        thought_val.strip()
                        if isinstance(thought_val, str) and thought_val.strip()
                        else "<none>"
                    )
                    inv = premises_map.get((tid, s_i))
                    action_ctx = " ".join(
                        part
                        for part in (in_act, out_act)
                        if part and part not in {"<initial state>", "<end of trajectory>", "<none>"}
                    )
                    anchored_ax = _render_query_anchored_axtree(
                        str(st.get("text") or ""),
                        query=query,
                        target_terms=target_terms,
                        max_chars=max_ax_chars,
                        precleaned_lines=inv["raw_lines"] if inv else None,
                        action_context=action_ctx,
                    )
                    role_tag = " [CENTER MATCH]" if is_center else ""
                    state_blocks.append(
                        f"#### State {s_i} (step {st.get('step', s_i)}){role_tag}\n"
                        f"- URL: {st.get('url', '')}\n"
                        f"- Incoming Action: {in_act}\n"
                        f"- Next Action: {out_act}\n"
                        f"- Agent Thought: {thought_txt}\n"
                        f"- UI Accessibility Tree:\n{anchored_ax}"
                    )

                center_st = state_map.get(center_idx)
                if center_st is not None:
                    scr_p = self._resolve_screenshot_path(
                        tid, str(center_st.get("screenshot") or "")
                    )
                    if scr_p is not None:
                        slice_state_screenshots.append(scr_p)

                traj_outcome = str(traj.get("outcome", "unknown"))
                slice_outcome_banner = (
                    "- Trajectory Outcome: FAILURE (task did NOT succeed — verify UI options/controls carefully)\n"
                    if traj_outcome.lower() == "failure"
                    else f"- Trajectory Outcome: {traj_outcome}\n"
                )
                sess_ord = traj_pos.get(tid, 0) + 1
                latest_tag = (
                    " [LATEST OBSERVED SESSION FOR PAGE]"
                    if (slice_rank - 1) in latest_shared_slice_indices
                    else ""
                )
                slice_header = (
                    f"### UI State Slice {slice_rank} "
                    f"(trajectory={tid}, session_order={sess_ord}/{total_sessions}, "
                    f"center_state={center_idx}, score={float(sl['score']):.4f}){latest_tag}\n"
                    f"- Matched Query: {sl['query']}\n"
                    f"- Trajectory Goal: {traj.get('goal', '')}\n"
                    f"{slice_outcome_banner}\n" + "\n\n".join(state_blocks) + "\n"
                )
                slice_items.append({"type": "text", "value": slice_header})

        # 4. Priority Screenshot Selection:
        #    (1) query_image-matched states (+ post-state if transition query),
        #    (2) transition (before, after) pairs for state-change questions,
        #    (3) top-ranked state screenshots.
        #    Inserted immediately after Slice 1 so prefix token truncation never drops
        #    priority visual evidence ahead of lower-ranked tail slices.
        selected_screenshots: list[str] = []
        seen_scr_paths: set[str] = set()

        def _try_add_scr(tid: str, scr_candidate: str | Path | None) -> None:
            if len(selected_screenshots) >= self.max_images or not scr_candidate:
                return
            resolved = (
                scr_candidate.resolve()
                if isinstance(scr_candidate, Path) and scr_candidate.is_file()
                else self._resolve_screenshot_path(tid, str(scr_candidate))
            )
            if resolved is None:
                return
            s_path = str(resolved)
            if s_path not in seen_scr_paths:
                seen_scr_paths.add(s_path)
                selected_screenshots.append(s_path)

        for im in image_matched_states:
            im_tid = im["trajectory_id"]
            im_idx = int(im["state_index"])
            _try_add_scr(im_tid, im.get("screenshot_path"))
            if is_transition_q:
                next_inv = premises_map.get((im_tid, im_idx + 1))
                if next_inv:
                    _try_add_scr(im_tid, next_inv.get("screenshot"))

        if is_transition_q and retrieved_transitions:
            for tr in retrieved_transitions:
                if len(selected_screenshots) >= self.max_images:
                    break
                _try_add_scr(tr["trajectory_id"], tr.get("before_screenshot"))
                _try_add_scr(tr["trajectory_id"], tr.get("after_screenshot"))

        for scr_path_obj in slice_state_screenshots:
            _try_add_scr("", scr_path_obj)

        scr_items: list[MemoryContextItem] = [
            {"type": "image", "value": scr_str} for scr_str in selected_screenshots
        ]

        # Prefrontal Metacognitive Recall-to-Reject Block (bottom-anchored for recency attention)
        meta_lines: list[str] = ["## Metacognitive Source-Monitoring & Premise Check\n"]
        if diag_contradictions or premise_report["warnings"] or premise_report["restricted"]:
            meta_lines.append("### Disconfirmed / Restricted Signals\n")
            for dc in diag_contradictions[:4]:
                meta_lines.append(f"- [DIAGNOSTIC CONTRADICTION] {dc}\n")
            if not diag_contradictions:
                for w in premise_report["warnings"][:3]:
                    meta_lines.append(f"- {w}\n")
            for r in premise_report["restricted"][:4]:
                meta_lines.append(f"- [RESTRICTED CONTROL] {r}\n")
        actual_ctrls = list(premise_report.get("actual_controls_on_page") or [])
        if actual_ctrls:
            meta_lines.append("### Verified Controls & Options Actually Observed on Page\n")
            for ac in actual_ctrls[:6]:
                meta_lines.append(f"- {ac}\n")
        meta_lines.append(
            "- **(a) Observed Premise Disconfirmation (Recall-to-Reject):** When the target "
            "page/form/table/workflow IS shown above, verify spatial adjacency, exact counts, "
            "tabs/columns/options, state transitions, and disabled/readonly flags. If the question "
            "presupposes an intermediate field, N-th tab/option/stage/link, state change, or edit "
            "capability that is absent or restricted on that observed page, explicitly state it "
            "does NOT exist and cite what is actually shown — never guess a nearby control and "
            "NEVER output `UNKNOWN` when the observed page disproves the premise.\n"
            "- **(b) True Unobserved Target:** Reserve `UNKNOWN` strictly for when the target "
            "page or workflow itself was never observed in memory.\n"
        )
        meta_item: MemoryContextItem = {"type": "text", "value": "".join(meta_lines)}

        if slice_items:
            items.append(slice_items[0])
            items.extend(scr_items)
            items.extend(slice_items[1:])
        else:
            items.extend(scr_items)
        items.append(meta_item)

        elapsed_s = round(time.perf_counter() - t0, 4)
        self._last_query_diagnostics_local.info = {
            "tenant_id": self._tenant_id,
            "namespace": namespace,
            "query_latency_s": elapsed_s,
            "surface_queries": surface_queries,
            "is_transition_query": is_transition_q,
            "is_procedural_query": is_procedural_q,
            "is_dynamic_current_query": is_dynamic_current_q,
            "image_matched_states": image_matched_states[:4],
            "premise_warnings_count": len(premise_report["warnings"]),
            "restricted_controls_count": len(premise_report["restricted"]),
            "verified_controls_count": len(premise_report["verified"]),
            "rescued_states": rescued_list,
            "diagnostic_contradictions": diag_contradictions,
            "cml_server_signals": cml_server_signals,
            "cml_retrieval_meta": cml_retrieval_meta,
            "intrinsic_mode": self.intrinsic_mode,
            "intrinsic_injection": intrinsic_spec or None,
            "selected_workflow_trajectories": top_workflow_tids,
            "selected_screenshots": selected_screenshots,
            "selected_state_slices": [
                {
                    "trajectory_id": s["trajectory_id"],
                    "state_index": s["state_index"],
                    "score": round(float(s["score"]), 4),
                }
                for s in selected_slices
            ],
        }
        return items

    def post_query_hook(
        self,
        *,
        query: str,
        query_image: str | None,
        memory_context: list[MemoryContextItem],
    ) -> dict[str, object] | None:
        _ = query, query_image, memory_context
        info = getattr(self._last_query_diagnostics_local, "info", None)
        return dict(info) if isinstance(info, dict) else None

    def _save_backend(self, output_dir: Path) -> None:
        self._flush_pending_cml_turns()
        output_dir.mkdir(parents=True, exist_ok=True)
        ns = self._active_namespace or "lme_hs_empty"
        hs = self._haystacks.get(ns) or {
            "trajectory_order": list(self.inserted_trajectory_ids),
            "trajectories": {},
            "workflows": {},
            "transitions": [],
            "gotchas": [],
            "premises": {},
            "state_signatures": {},
        }
        serialized_premises = {
            f"{tid}::{s_idx}": inv for (tid, s_idx), inv in hs["premises"].items()
        }
        serialized_sigs = {
            f"{tid}::{s_idx}": sig for (tid, s_idx), sig in hs["state_signatures"].items()
        }
        save_json(
            output_dir / "index.json",
            {
                "memory_type": self.memory_type,
                "domain": self._domain,
                "tenant_id": self._tenant_id,
                "namespace": ns,
                "ingested_namespaces": sorted(self._ingested_namespaces),
                "inserted_trajectory_ids": list(self.inserted_trajectory_ids),
                "trajectory_count": len(self.inserted_trajectory_ids),
            },
        )
        save_json(output_dir / "workflow_summaries.json", hs["workflows"])
        save_json(
            output_dir / "cml_pools.json",
            {
                "namespace": ns,
                "trajectories": hs["trajectories"],
                "transitions": hs["transitions"],
                "gotchas": hs["gotchas"],
                "premises": serialized_premises,
                "state_signatures": serialized_sigs,
            },
        )
        if self.workspace_dir is not None and self.workspace_dir.resolve() != output_dir.resolve():
            src_trajs = self.workspace_dir / "trajectories"
            dst_trajs = output_dir / "trajectories"
            if src_trajs.exists():
                if dst_trajs.exists():
                    shutil.rmtree(dst_trajs)
                shutil.copytree(src_trajs, dst_trajs, symlinks=True)

    def _load_backend(self, input_dir: Path) -> None:
        self.workspace_dir = input_dir.resolve()
        index_payload = load_json(self.workspace_dir / "index.json")
        require(isinstance(index_payload, dict), "cml index.json must be an object")
        ids = index_payload.get("inserted_trajectory_ids")
        require(
            isinstance(ids, list) and all(isinstance(x, str) and x for x in ids),
            "cml index.json missing valid inserted_trajectory_ids",
        )
        self.inserted_trajectory_ids = list(ids)
        self._inserted_set = set(ids)
        dom = index_payload.get("domain")
        if isinstance(dom, str) and dom:
            self._domain = dom

        ns = str(index_payload.get("namespace") or "")
        ingested = index_payload.get("ingested_namespaces")
        if isinstance(ingested, list):
            self._ingested_namespaces.update(str(x) for x in ingested if x)

        workflows: dict[str, Any] = {}
        wf_path = self.workspace_dir / "workflow_summaries.json"
        if wf_path.exists():
            loaded_wf = load_json(wf_path)
            if isinstance(loaded_wf, dict):
                workflows = loaded_wf

        pools_path = self.workspace_dir / "cml_pools.json"
        if pools_path.exists():
            loaded_pools = load_json(pools_path)
            if isinstance(loaded_pools, dict):
                ns = ns or str(loaded_pools.get("namespace") or "lme_hs_loaded")
                premises_map: dict[tuple[str, int], dict[str, Any]] = {}
                for k, v in (loaded_pools.get("premises") or {}).items():
                    if "::" in k and isinstance(v, dict):
                        t_part, s_part = k.rsplit("::", 1)
                        premises_map[(t_part, int(s_part))] = v
                sigs_map: dict[tuple[str, int], dict[str, Any]] = {}
                for k, v in (loaded_pools.get("state_signatures") or {}).items():
                    if "::" in k and isinstance(v, dict):
                        t_part, s_part = k.rsplit("::", 1)
                        sigs_map[(t_part, int(s_part))] = v
                trajs_map: dict[str, dict[str, Any]] = dict(loaded_pools.get("trajectories") or {})
                for tid in self.inserted_trajectory_ids:
                    if tid in trajs_map:
                        continue
                    t_file = self.workspace_dir / "trajectories" / tid / "trajectory.json"
                    if t_file.exists():
                        t_obj = load_json(t_file)
                        if isinstance(t_obj, dict):
                            trajs_map[tid] = t_obj
                self._haystacks[ns] = {
                    "trajectory_order": list(self.inserted_trajectory_ids),
                    "trajectories": trajs_map,
                    "workflows": workflows,
                    "transitions": list(loaded_pools.get("transitions") or []),
                    "gotchas": list(loaded_pools.get("gotchas") or []),
                    "premises": premises_map,
                    "state_signatures": sigs_map,
                }
                self._active_namespace = ns
                self._ingested_namespaces.add(ns)
                self._staging_finalized = True
                return

        # Reconstruct pools from stored trajectory.json files if loading an older saved dir
        trajs_list: list[dict[str, Any]] = []
        pool_items: dict[str, dict[str, Any]] = {}
        for tid in self.inserted_trajectory_ids:
            t_obj = self._load_stored_trajectory("", tid)
            trajs_list.append(t_obj)
            bundle, _ = self._build_five_pool_artifacts(t_obj)
            pool_items[tid] = bundle
        ns = ns or _compute_haystack_namespace(trajs_list)
        self._register_haystack_locally(ns, self.inserted_trajectory_ids, pool_items)
        self._ingested_namespaces.add(ns)
        self._staging_finalized = True
