"""Hippocampal Time Cells: granularity-aware temporal resolution & calendar intervals.

Resolves relative time expressions ("yesterday", "last Tuesday", "last month",
"three years ago", "last summer") against the utterance's session timestamp while
preserving true calendar granularity ("2023-05-07" vs "April 2023" vs "2022")
so downstream prompts never hallucinate fake day-of-month numbers on month/year spans.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_MONTH_NAMES = [
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_WORD_NUMBERS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def _shift_months(dt: datetime, delta_months: int) -> tuple[datetime, str]:
    total_m = (dt.year * 12 + (dt.month - 1)) + delta_months
    new_year, new_m0 = divmod(total_m, 12)
    new_month = new_m0 + 1
    first_of_month = dt.replace(year=new_year, month=new_month, day=1)
    return first_of_month, f"{_MONTH_NAMES[new_month]} {new_year}"


def _shift_years(dt: datetime, delta_years: int) -> tuple[datetime, str]:
    new_year = dt.year + delta_years
    first_of_year = dt.replace(year=new_year, month=1, day=1)
    return first_of_year, str(new_year)


# Exact day-level relative patterns
_DAY_PATTERNS: list[tuple[str, int]] = [
    (r"\bthe day before yesterday\b", -2),
    (r"\byesterday\b", -1),
    (r"\blast night\b", -1),
    (r"\btomorrow\b", 1),
    (r"\btoday\b", 0),
    (r"\bthis morning\b", 0),
    (r"\bthis afternoon\b", 0),
    (r"\bthis evening\b", 0),
]

# Week-level relative patterns
_WEEK_PATTERNS: list[tuple[str, int]] = [
    (r"\blast week\b", -1),
    (r"\bnext week\b", 1),
    (r"\bthis week\b", 0),
]

_MONTH_LOOKUP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_DATE_ANCHOR_SUB = (
    r"(?:\d{4}-\d{2}-\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:,?\s+\d{4})?)"
)

_ANCHORED_COUNT_RE = re.compile(
    r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(days?|weeks?|weekends?|months?|years?)\s+"
    r"(before|prior\s+to|after|following)\s+"
    rf"(?P<anchor>{_DATE_ANCHOR_SUB})\b",
    re.IGNORECASE,
)

_ANCHORED_THE_RE = re.compile(
    r"\bthe\s+(day|week|weekend|month|year)\s+"
    r"(before|prior\s+to|after|following)\s+"
    rf"(?P<anchor>{_DATE_ANCHOR_SUB})\b",
    re.IGNORECASE,
)

_WEEKEND_STANDALONE_PATTERNS: list[tuple[str, str]] = [
    (r"\bthis\s+past\s+weekend\b", "past_this"),
    (r"\b(?:the\s+)?weekend\s+before\b", "last"),
    (r"\blast\s+weekend\b", "last"),
    (r"\bnext\s+weekend\b", "next"),
    (r"\bthis\s+weekend\b", "this"),
]

# Month/Year relative patterns (calendar-exact, NOT -30/-365 day approximations)
_MONTH_REL_PATTERNS: list[tuple[str, int]] = [
    (r"\blast month\b", -1),
    (r"\bnext month\b", 1),
    (r"\bthis month\b", 0),
]

_YEAR_REL_PATTERNS: list[tuple[str, int]] = [
    (r"\blast year\b", -1),
    (r"\bnext year\b", 1),
    (r"\bthis year\b", 0),
]

_SEASON_RE = re.compile(r"\b(last|this|next)\s+(spring|summer|fall|autumn|winter)\b", re.IGNORECASE)
_SEASON_MONTH = {"spring": 4, "summer": 7, "fall": 10, "autumn": 10, "winter": 1}

_WEEKDAY_RE = re.compile(
    r"\b(last|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)

_COUNT_REL_RE = re.compile(
    r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(days?|weeks?|weekends?|months?|years?|hours?)\s+(ago|from now|later)\b",
    re.IGNORECASE,
)

_IN_FUTURE_RE = re.compile(
    r"\bin\s+(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(days?|weeks?|weekends?|months?|years?)\b",
    re.IGNORECASE,
)

# Vague patterns: kept in resolve_temporal_references with approximate=True & granularity="vague",
# but intentionally excluded from stamping exact event_date displays on episodes.
_VAGUE_PATTERNS: list[tuple[str, timedelta]] = [
    (r"\brecently\b", timedelta(days=-10)),
    (r"\ba while ago\b", timedelta(days=-60)),
    (r"\ba few days ago\b", timedelta(days=-3)),
    (r"\ba few weeks ago\b", timedelta(weeks=-3)),
    (r"\ba few months ago\b", timedelta(days=-90)),
    (r"\ba couple of days ago\b", timedelta(days=-2)),
    (r"\ba couple of weeks ago\b", timedelta(weeks=-2)),
    (r"\ba couple of months ago\b", timedelta(days=-60)),
    (r"\bearlier this week\b", timedelta(days=-3)),
    (r"\bearlier this month\b", timedelta(days=-15)),
    (r"\bearlier this year\b", timedelta(days=-120)),
    (r"\bthe other day\b", timedelta(days=-3)),
    (r"\bnot long ago\b", timedelta(days=-14)),
]


def _parse_num(tok: str) -> int:
    tl = tok.lower()
    if tl.isdigit():
        return int(tl)
    return _WORD_NUMBERS.get(tl, 1)


def _parse_anchor_date(anchor_str: str, fallback_dt: datetime) -> datetime | None:
    s = re.sub(r"\s+", " ", anchor_str.strip()).rstrip(".,;:")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            dt = datetime.strptime(s, "%Y-%m-%d")
            return dt.replace(tzinfo=fallback_dt.tzinfo)
        except ValueError:
            return None

    m_mdy = re.fullmatch(
        r"([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?",
        s,
        re.IGNORECASE,
    )
    if m_mdy:
        mon = _MONTH_LOOKUP.get(m_mdy.group(1).lower())
        day = int(m_mdy.group(2))
        yr = int(m_mdy.group(3)) if m_mdy.group(3) else fallback_dt.year
        if mon:
            try:
                return datetime(yr, mon, day, tzinfo=fallback_dt.tzinfo)
            except ValueError:
                return None

    m_dmy = re.fullmatch(
        r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]+)(?:,?\s+(\d{4}))?",
        s,
        re.IGNORECASE,
    )
    if m_dmy:
        day = int(m_dmy.group(1))
        mon = _MONTH_LOOKUP.get(m_dmy.group(2).lower())
        yr = int(m_dmy.group(3)) if m_dmy.group(3) else fallback_dt.year
        if mon:
            try:
                return datetime(yr, mon, day, tzinfo=fallback_dt.tzinfo)
            except ValueError:
                return None
    return None


def _weekend_saturday(anchor: datetime, count: int, direction: int) -> datetime:
    """Compute the Saturday of the target weekend relative to ``anchor``."""
    if direction < 0:
        days_since_sat = (anchor.weekday() - 5) % 7
        most_recent_sat = anchor - timedelta(days=days_since_sat)
        # On Sat/Sun/Mon, the just-ended weekend is weekend 0 relative to anchor.
        weeks_back = count if days_since_sat <= 2 else max(0, count - 1)
        return most_recent_sat - timedelta(weeks=weeks_back)
    days_until_sat = (5 - anchor.weekday()) % 7
    next_sat = anchor + timedelta(days=days_until_sat)
    weeks_fwd = count if days_until_sat == 0 else max(0, count - 1)
    return next_sat + timedelta(weeks=weeks_fwd)


def _format_weekend_span(sat: datetime) -> str:
    sun = sat + timedelta(days=1)
    if sat.year == sun.year and sat.month == sun.month:
        return f"{sat.strftime('%Y-%m-%d')}..{sun.strftime('%d')}"
    return f"{sat.strftime('%Y-%m-%d')}..{sun.strftime('%Y-%m-%d')}"


def _format_weekend_display(
    sat: datetime,
    anchor: datetime,
    count: int,
    count_tok: str,
    direction: int,
) -> str:
    anchor_str = anchor.strftime("%Y-%m-%d")
    if direction < 0:
        if count == 1:
            return f"weekend before {anchor_str} ({_format_weekend_span(sat)})"
        return f"{count_tok} weekends before {anchor_str} (approx {sat.strftime('%Y-%m-%d')})"
    if count == 1:
        return f"weekend after {anchor_str} ({_format_weekend_span(sat)})"
    return f"{count_tok} weekends after {anchor_str} (approx {sat.strftime('%Y-%m-%d')})"


def resolve_temporal_references(
    text: str,
    session_date: datetime,
) -> list[dict[str, Any]]:
    """Extract and resolve temporal references relative to ``session_date``.

    Returns dicts containing:
      - ``original``: matched text span
      - ``resolved_date``: representative ``datetime``
      - ``approximate``: bool
      - ``granularity``: ``"day" | "week" | "month" | "season" | "year" | "vague"``
      - ``display``: human/LLM-accurate calendar string (no fake day on month/year!)
    """
    results: list[dict[str, Any]] = []
    text_lower = text.lower()

    # 1. Exact weekday ("last Saturday", "next Tuesday")
    for match in _WEEKDAY_RE.finditer(text_lower):
        direction = match.group(1).lower()
        target_wd = _WEEKDAYS[match.group(2).lower()]
        if direction == "last":
            diff = (session_date.weekday() - target_wd) % 7 or 7
            dt = session_date - timedelta(days=diff)
        else:
            diff = (target_wd - session_date.weekday()) % 7 or 7
            dt = session_date + timedelta(days=diff)
        results.append(
            {
                "original": match.group(0),
                "resolved_date": dt,
                "approximate": False,
                "granularity": "day",
                "display": dt.strftime("%Y-%m-%d"),
                "start": match.start(),
                "end": match.end(),
            }
        )

    # 2. Exact day offsets ("yesterday", "tomorrow", "today")
    for pattern, day_off in _DAY_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            dt = session_date + timedelta(days=day_off)
            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": False,
                    "granularity": "day",
                    "display": dt.strftime("%Y-%m-%d"),
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    # 0. Explicit-anchor relative expressions ("3 days before July 17, 2023", "a week after 2023-07-10")
    for match in _ANCHORED_COUNT_RE.finditer(text_lower):
        anchor_dt = _parse_anchor_date(match.group("anchor"), session_date)
        if anchor_dt is None:
            continue
        count_tok = match.group(1).lower()
        count = _parse_num(count_tok)
        unit = match.group(2).lower().rstrip("s")
        rel_dir = match.group(3).lower()
        sign = -1 if rel_dir.startswith(("before", "prior")) else 1
        prep = "before" if sign < 0 else "after"
        anchor_str = anchor_dt.strftime("%Y-%m-%d")
        unit_lbl = unit if count == 1 else f"{unit}s"
        if unit == "day":
            dt = anchor_dt + timedelta(days=sign * count)
            gran, approx = "day", False
            disp = f"{count_tok} {unit_lbl} {prep} {anchor_str} ({dt.strftime('%Y-%m-%d')})"
        elif unit == "week":
            dt = anchor_dt + timedelta(weeks=sign * count)
            gran, approx = "week", True
            disp = f"{count_tok} {unit_lbl} {prep} {anchor_str} (approx {dt.strftime('%Y-%m-%d')})"
        elif unit == "weekend":
            dt = _weekend_saturday(anchor_dt, count, sign)
            gran, approx = "week", True
            disp = _format_weekend_display(dt, anchor_dt, count, count_tok, sign)
        elif unit == "month":
            dt, base_disp = _shift_months(anchor_dt, sign * count)
            gran, approx = "month", True
            disp = f"{count_tok} {unit_lbl} {prep} {anchor_str} ({base_disp})"
        elif unit == "year":
            dt, base_disp = _shift_years(anchor_dt, sign * count)
            gran, approx = "year", True
            disp = f"{count_tok} {unit_lbl} {prep} {anchor_str} ({base_disp})"
        else:
            continue
        results.append(
            {
                "original": match.group(0),
                "resolved_date": dt,
                "approximate": approx,
                "granularity": gran,
                "display": disp,
                "start": match.start(),
                "end": match.end(),
            }
        )

    for match in _ANCHORED_THE_RE.finditer(text_lower):
        anchor_dt = _parse_anchor_date(match.group("anchor"), session_date)
        if anchor_dt is None:
            continue
        unit = match.group(1).lower()
        rel_dir = match.group(2).lower()
        sign = -1 if rel_dir.startswith(("before", "prior")) else 1
        prep = "before" if sign < 0 else "after"
        anchor_str = anchor_dt.strftime("%Y-%m-%d")
        if unit == "day":
            dt = anchor_dt + timedelta(days=sign)
            gran, approx = "day", False
            disp = f"day {prep} {anchor_str} ({dt.strftime('%Y-%m-%d')})"
        elif unit == "week":
            dt = anchor_dt + timedelta(weeks=sign)
            gran, approx = "week", True
            disp = f"week {prep} {anchor_str} (approx {dt.strftime('%Y-%m-%d')})"
        elif unit == "weekend":
            dt = _weekend_saturday(anchor_dt, 1, sign)
            gran, approx = "week", True
            disp = _format_weekend_display(dt, anchor_dt, 1, "one", sign)
        elif unit == "month":
            dt, base_disp = _shift_months(anchor_dt, sign)
            gran, approx = "month", True
            disp = f"month {prep} {anchor_str} ({base_disp})"
        elif unit == "year":
            dt, base_disp = _shift_years(anchor_dt, sign)
            gran, approx = "year", True
            disp = f"year {prep} {anchor_str} ({base_disp})"
        else:
            continue
        results.append(
            {
                "original": match.group(0),
                "resolved_date": dt,
                "approximate": approx,
                "granularity": gran,
                "display": disp,
                "start": match.start(),
                "end": match.end(),
            }
        )

    # 3. Week & weekend offsets ("last week", "last weekend", "the weekend before", "next weekend")
    for pattern, kind in _WEEKEND_STANDALONE_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            if kind == "last":
                dt = _weekend_saturday(session_date, 1, -1)
                disp = _format_weekend_display(dt, session_date, 1, "one", -1)
            elif kind == "next":
                dt = _weekend_saturday(session_date, 1, 1)
                disp = _format_weekend_display(dt, session_date, 1, "one", 1)
            elif kind == "past_this":
                days_since_sat = (session_date.weekday() - 5) % 7
                dt = session_date - timedelta(days=days_since_sat)
                disp = f"weekend before {session_date.strftime('%Y-%m-%d')} ({_format_weekend_span(dt)})"
            else:
                if session_date.weekday() in (5, 6):
                    dt = session_date - timedelta(days=(session_date.weekday() - 5) % 7)
                else:
                    dt = session_date + timedelta(days=(5 - session_date.weekday()) % 7)
                disp = f"this weekend ({_format_weekend_span(dt)})"
            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": True,
                    "granularity": "week",
                    "display": disp,
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    for pattern, wk_off in _WEEK_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            dt = session_date + timedelta(weeks=wk_off)
            disp = (
                f"week of {dt.strftime('%Y-%m-%d')}"
                if wk_off != 0
                else f"week of {session_date.strftime('%Y-%m-%d')}"
            )
            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": True,
                    "granularity": "week",
                    "display": disp,
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    # 4. Calendar-exact month offsets ("last month", "next month", "this month")
    for pattern, m_off in _MONTH_REL_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            dt, disp = _shift_months(session_date, m_off)
            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": False,
                    "granularity": "month",
                    "display": disp,
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    # 5. Calendar-exact year offsets ("last year", "next year", "this year")
    for pattern, y_off in _YEAR_REL_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            dt, disp = _shift_years(session_date, y_off)
            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": False,
                    "granularity": "year",
                    "display": disp,
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    # 6. Seasons ("last summer", "next spring")
    for match in _SEASON_RE.finditer(text_lower):
        rel, season = match.group(1).lower(), match.group(2).lower()
        yr = session_date.year + (-1 if rel == "last" else (1 if rel == "next" else 0))
        m_num = _SEASON_MONTH[season]
        dt = session_date.replace(year=yr, month=m_num, day=1)
        results.append(
            {
                "original": match.group(0),
                "resolved_date": dt,
                "approximate": True,
                "granularity": "season",
                "display": f"{season.capitalize()} {yr}",
                "start": match.start(),
                "end": match.end(),
            }
        )

    # 7. Numeric / word-number expressions ("3 months ago", "two weekends ago", "5 days ago")
    for regex, default_dir in ((_COUNT_REL_RE, None), (_IN_FUTURE_RE, "future")):
        for match in regex.finditer(text_lower):
            count_tok = match.group(1).lower()
            count = _parse_num(count_tok)
            unit = match.group(2).lower().rstrip("s")
            if default_dir == "future":
                sign = 1
            else:
                dir_tok = match.group(3).lower()
                sign = -1 if dir_tok == "ago" else 1

            if unit == "hour":
                dt = session_date + timedelta(hours=sign * count)
                gran, approx, disp = "day", False, dt.strftime("%Y-%m-%d")
            elif unit == "day":
                dt = session_date + timedelta(days=sign * count)
                gran, approx, disp = "day", False, dt.strftime("%Y-%m-%d")
            elif unit == "weekend":
                dt = _weekend_saturday(session_date, count, sign)
                gran, approx = "week", True
                disp = _format_weekend_display(dt, session_date, count, count_tok, sign)
            elif unit == "week":
                dt = session_date + timedelta(weeks=sign * count)
                prep = "before" if sign < 0 else "after"
                unit_lbl = "week" if count == 1 else "weeks"
                gran, approx, disp = (
                    "week",
                    True,
                    f"{count_tok} {unit_lbl} {prep} {session_date.strftime('%Y-%m-%d')} "
                    f"(approx {dt.strftime('%Y-%m-%d')})",
                )
            elif unit == "month":
                dt, disp = _shift_months(session_date, sign * count)
                gran, approx = "month", True
            elif unit == "year":
                dt, disp = _shift_years(session_date, sign * count)
                gran, approx = "year", True
            else:
                continue

            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": approx,
                    "granularity": gran,
                    "display": disp,
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    # 8. Vague expressions (never used to stamp exact event_date_display)
    for pattern, delta in _VAGUE_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            dt = session_date + delta
            results.append(
                {
                    "original": match.group(0),
                    "resolved_date": dt,
                    "approximate": True,
                    "granularity": "vague",
                    "display": "",
                    "start": match.start(),
                    "end": match.end(),
                }
            )

    # Deduplicate overlapping spans (keep earliest, longest match)
    results.sort(key=lambda r: (r["start"], -(r["end"] - r["start"])))
    deduped: list[dict[str, Any]] = []
    covered: set[int] = set()
    for r in results:
        span = set(range(r["start"], r["end"]))
        if not span & covered:
            covered.update(span)
            deduped.append(r)

    return deduped


def extract_event_info(
    text: str,
    session_date: datetime,
) -> dict[str, Any] | None:
    """Return the first non-vague Hippocampal Time Cell resolution (date + granularity + display)."""
    for ref in resolve_temporal_references(text, session_date):
        if ref.get("granularity") != "vague":
            return ref
    return None
