"""Hippocampal Time Cell Engine: deterministic event timeline & duration deltas.

Prevents calendar-arithmetic errors in downstream LLMs on temporal reasoning queries
by sorting retrieved episodes on resolved event dates (falling back to spoken dates)
and pre-computing exact day/month/year intervals across anchored events.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


def _parse_iso_dt(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=None)
    if not isinstance(raw, str) or len(raw.strip()) < 4:
        return None
    s = raw.strip()
    try:
        if len(s) == 4 and s.isdigit():
            return datetime(int(s), 1, 1)
        return datetime.fromisoformat(s[:19].replace("Z", ""))
    except ValueError:
        return None


def _format_delta(d1: datetime, d2: datetime) -> str:
    days = abs((d2.date() - d1.date()).days)
    if days == 0:
        return "same day"
    if days < 14:
        return f"{days} day{'s' if days != 1 else ''}"
    if days < 60:
        wks = round(days / 7.0, 1)
        return f"{days} days (~{wks:g} weeks)"
    months = abs((d2.year - d1.year) * 12 + (d2.month - d1.month))
    if months < 24:
        return f"~{months} month{'s' if months != 1 else ''} ({days} days)"
    years = round(months / 12.0, 1)
    return f"~{years:g} years ({months} months)"


def _truncate_boundary(text: str, limit: int = 240) -> str:
    """Truncate text at a sentence or word boundary up to ``limit`` chars."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    min_cut = limit // 2
    for sep in (". ", "! ", "? "):
        pos = head.rfind(sep)
        if pos >= min_cut:
            return head[: pos + 1].rstrip()
    space_pos = head.rfind(" ")
    if space_pos >= min_cut:
        return head[:space_pos].rstrip() + "..."
    return head.rstrip() + "..."


class HippocampalTimeCellEngine:
    """Synthesizes deterministic chronological ordering & duration helpers for MemoryPacket."""

    @staticmethod
    def audit_episode_clocks(episodes: list[Any]) -> dict[str, Any]:
        """Audit retrieved episodes for heterogeneous clock tiers and cross-scope intervals."""
        from ..memory.hippocampal.clock_provenance import ClockAnchor, audit_clock_anchors

        anchors = [anc for ep in episodes if (anc := ClockAnchor.from_record(ep)) is not None]
        return audit_clock_anchors(anchors)

    @staticmethod
    def build_timeline_block(episodes: list[Any], max_items: int = 8) -> str:
        """Render a compact deterministic Event Timeline & Span block for temporal queries."""
        from ..memory.hippocampal.clock_provenance import (
            ClockAnchor,
            audit_clock_anchors,
            compute_scoped_interval,
        )

        anchored: list[tuple[datetime, str, str, str, ClockAnchor | None]] = []
        for ep in episodes:
            rec = getattr(ep, "record", ep)
            meta = getattr(rec, "metadata", None) or {}
            said_dt = _parse_iso_dt(getattr(rec, "timestamp", None))
            ev_dt = _parse_iso_dt(meta.get("event_date")) or said_dt
            if ev_dt is None:
                continue
            disp = str(meta.get("event_date_display") or "").strip()
            if not disp:
                ev_raw = str(meta.get("event_date") or "").strip()
                disp = (
                    ev_raw[:10]
                    if len(ev_raw) >= 10 and "T" in ev_raw
                    else (ev_raw or ev_dt.strftime("%Y-%m-%d"))
                )
            said_str = said_dt.strftime("%Y-%m-%d") if said_dt else ""
            label = (
                f"{disp} (spoken {said_str})"
                if said_str and disp != said_str
                else (disp or said_str)
            )
            spk = str(meta.get("speaker") or "").strip()
            raw_txt = str(getattr(rec, "text", "") or "").strip().replace("\n", " ")
            txt = _truncate_boundary(raw_txt, limit=240)
            anchored.append((ev_dt, label, spk, txt, ClockAnchor.from_record(ep)))

        if len(anchored) < 2:
            return ""

        anchored.sort(key=lambda x: x[0])
        selected = anchored[:max_items]
        lines = ["## Computed Event Timeline & Calendar Deltas\n"]
        for idx, (_dt, label, spk, txt, _anc) in enumerate(selected, start=1):
            t_low = txt.lstrip().lower()
            s_low = spk.lower() if spk else ""
            spk_p = (
                f"{spk}: "
                if spk and not t_low.startswith((f"{s_low}:", f"({s_low})", f"{s_low} said"))
                else ""
            )
            lines.append(f"{idx}. [{label}] {spk_p}{txt}\n")

        earliest_dt, earliest_lbl, _, _, earliest_anc = selected[0]
        latest_dt, latest_lbl, _, _, latest_anc = selected[-1]
        selected_anchors = [anc for *_, anc in selected if anc is not None]
        batch_audit = audit_clock_anchors(selected_anchors)

        if earliest_anc is not None and latest_anc is not None:
            iv = compute_scoped_interval(earliest_anc, latest_anc)
            if not iv.admissible and iv.scope_violation is not None:
                lines.append(
                    f"- Interval omitted (scope_violation: "
                    f"'{iv.scope_violation.start_scope_id}' != '{iv.scope_violation.end_scope_id}')\n"
                )
            elif latest_dt > earliest_dt:
                span_txt = _format_delta(earliest_dt, latest_dt)
                lines.append(f"- Overall span ({earliest_lbl} -> {latest_lbl}): {span_txt}\n")
        elif latest_dt > earliest_dt:
            span_txt = _format_delta(earliest_dt, latest_dt)
            lines.append(f"- Overall span ({earliest_lbl} -> {latest_lbl}): {span_txt}\n")

        if batch_audit["clock_mismatch"] and batch_audit["clock_warnings"]:
            lines.append(f"- Clock provenance warning: {batch_audit['clock_warnings'][0]}\n")

        return "".join(lines) + "\n"
