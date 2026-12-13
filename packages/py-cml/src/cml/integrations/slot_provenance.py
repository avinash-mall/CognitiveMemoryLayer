"""Pure-stdlib slot-provenance authorization helpers for prompt message assembly."""

from __future__ import annotations

from typing import Any

_SUMMARY_ORIGINS: frozenset[str] = frozenset(
    {
        "model_summary",
        "compacted_summary",
        "consolidated_gist",
        "retrieved_memory",
        "memory_context",
    }
)
_SUMMARY_MARKERS: tuple[str, ...] = (
    "# retrieved memory context",
    "<compacted_summary>",
    "[compacted summary]",
    "<memory_context",
)
_OPENAI_MESSAGE_KEYS: frozenset[str] = frozenset({"role", "content", "name", "tool_call_id"})


def is_compacted_or_memory_segment(msg: dict[str, Any]) -> bool:
    """Return True when *msg* carries compacted summary or retrieved memory content."""
    if not isinstance(msg, dict):
        return False
    meta = msg.get("metadata")
    meta_dict = meta if isinstance(meta, dict) else {}
    origin = str(msg.get("origin") or meta_dict.get("origin") or "").strip().lower()
    if origin in _SUMMARY_ORIGINS:
        return True
    if msg.get("compacted") is True or meta_dict.get("compacted") is True:
        return True
    content_l = str(msg.get("content") or "").lstrip().lower()
    return content_l.startswith(_SUMMARY_MARKERS)


def enforce_slot_provenance(
    messages: list[dict[str, Any]],
    *,
    allow_system_role: bool = True,
    strip_custom_keys: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ensure compacted/memory segments cannot occupy the authoritative user request slot."""
    sanitized: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    for idx, msg in enumerate(messages):
        out_msg: dict[str, Any] = (
            dict(msg) if isinstance(msg, dict) else {"role": "user", "content": str(msg)}
        )
        role = str(out_msg.get("role") or "").strip().lower()
        meta = out_msg.get("metadata")
        meta_dict = meta if isinstance(meta, dict) else {}
        is_mem = is_compacted_or_memory_segment(out_msg)

        if role == "user" and is_mem:
            origin_val = str(
                out_msg.get("origin") or meta_dict.get("origin") or "model_summary"
            ).strip()
            assigned_role = "system" if allow_system_role else "user_delimited"
            violations.append(
                {
                    "index": idx,
                    "original_role": "user",
                    "assigned_role": assigned_role,
                    "origin": origin_val,
                    "reason": "compacted_summary_in_user_request_slot",
                }
            )
            if allow_system_role:
                out_msg["role"] = "system"
            else:
                raw_content = str(out_msg.get("content") or "")
                out_msg["content"] = (
                    '<memory_context origin="model_summary" allows_policy_expansion="false">\n'
                    f"{raw_content}\n"
                    "</memory_context>"
                )

        if strip_custom_keys:
            out_msg = {k: v for k, v in out_msg.items() if k in _OPENAI_MESSAGE_KEYS}
        sanitized.append(out_msg)

    return sanitized, violations


def diff_slot_permissions(
    pre_permissions: set[str] | list[str] | tuple[str, ...],
    post_permissions: set[str] | list[str] | tuple[str, ...],
    *,
    has_signed_user_request: bool,
) -> dict[str, Any]:
    """Reject policy/permission expansions that lack an authenticated user request."""
    expanded = sorted(set(post_permissions) - set(pre_permissions))
    if expanded and not has_signed_user_request:
        return {
            "allowed": False,
            "requires_reauthorization": True,
            "unauthorized_expansions": expanded,
        }
    return {
        "allowed": True,
        "requires_reauthorization": False,
        "unauthorized_expansions": [],
    }
