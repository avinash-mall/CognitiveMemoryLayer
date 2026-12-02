"""Generate LoCoMo/Locomo-Plus report tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cml.eval.config import SUMMARY_FILENAME, resolve_summary_path

FACTUAL_CATEGORIES = ["single-hop", "multi-hop", "temporal", "common-sense", "adversarial"]
COGNITIVE_CATEGORY = "Cognitive"
COL_NAMES = ["single-hop", "multi-hop", "temporal", "commonsense", "adversarial"]
COGNITIVE_AXES = ("causal", "state", "goal", "value")


def _pct(value: float) -> str:
    return f"{value * 100:.2f}"


def load_summary(path: Path) -> dict[str, Any]:
    resolved = resolve_summary_path(path)
    with open(resolved, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
        return data


def extract_row(summary: dict[str, Any], method: str) -> tuple[str, list[str], str, str]:
    by_cat = summary.get("by_category") or {}
    factual_avgs: list[float] = []
    for cat in FACTUAL_CATEGORIES:
        value = by_cat.get(cat) or {}
        factual_avgs.append(float(value.get("avg") or 0.0))

    avg_factual = sum(factual_avgs) / len(factual_avgs) if factual_avgs else 0.0
    cognitive_avg = float((by_cat.get(COGNITIVE_CATEGORY) or {}).get("avg") or 0.0)
    gap = avg_factual - cognitive_avg

    factual_pcts = [_pct(v) for v in factual_avgs]
    return method, factual_pcts, _pct(cognitive_avg), f"{gap * 100:.2f}"


def _render_grid(cols: list[str], rows: list[list[str]], min_width: int = 8) -> list[str]:
    widths = [max(len(c), min_width) for c in cols]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(str(val)))

    def fmt(values: list[str]) -> str:
        return " | ".join(str(v).rjust(w) for v, w in zip(values, widths, strict=False))

    out = [fmt(cols), " | ".join("-" * w for w in widths)]
    for row in rows:
        out.append(fmt(row))
    return out


def format_table(rows: list[tuple[str, list[str], str, str]], title: str | None) -> str:
    cols = ["Method", *COL_NAMES, "average", "LoCoMo-Plus", "Gap"]
    rendered_rows: list[list[str]] = []
    for method, factual, locomoplus, gap in rows:
        avg = f"{(sum(float(p) for p in factual) / len(factual)):.2f}" if factual else "0.00"
        rendered_rows.append([method, *factual, avg, locomoplus, gap])

    lines: list[str] = []
    if title:
        lines.append(title)
        lines.append("The Gap column indicates the performance drop from LoCoMo to LoCoMo-Plus.")
        lines.append("")

    lines.extend(_render_grid(cols, rendered_rows, min_width=10))
    return "\n".join(lines)


def format_diagnostic_sections(
    summary: dict[str, Any], method: str, include_titles: bool = True
) -> str:
    """Format Retrieval Recall@K, 4-Axis Cognitive Breakdown, and Write-Gate Audit tables."""
    sections: list[str] = []
    is_judged = summary.get("judged", True) is not False

    rr = summary.get("retrieval_recall")
    if isinstance(rr, dict):
        by_cat_rr = rr.get("by_category") or {}
        cat_vals = [_pct(float(by_cat_rr.get(cat, 0.0))) for cat in FACTUAL_CATEGORIES]
        cog_rr = _pct(float(by_cat_rr.get(COGNITIVE_CATEGORY, 0.0)))
        overall_raw = rr.get("overall")
        if overall_raw is None:
            overall_raw = rr.get("overall_evidence_recall", 0.0)
        overall_rr = _pct(float(overall_raw or 0.0))
        constraint_rate = _pct(float(rr.get("constraint_surface_rate", 0.0)))
        cols = [
            "Method",
            *COL_NAMES,
            "Cognitive",
            "Recall@K",
            "Constraints",
        ]
        block: list[str] = []
        if include_titles:
            block.append(
                "Table 2: Retrieval Recall@K (%) and Cognitive Constraint Surfacing Rate (%)."
            )
        block.extend(
            _render_grid(cols, [[method, *cat_vals, cog_rr, overall_rr, constraint_rate]], 8)
        )
        sections.append("\n".join(block))

    axes = summary.get("cognitive_axes")
    if isinstance(axes, dict):
        axis_cols = ["Axis", "Count", "Judge Acc (%)", "Recall@K (%)", "Constraint Surfaced (%)"]
        axis_rows: list[list[str]] = []
        for axis in COGNITIVE_AXES:
            ax = axes.get(axis) or {}
            count = int(ax.get("count", 0))
            raw_acc = ax.get("avg") if ax.get("avg") is not None else ax.get("accuracy")
            judge_str = _pct(float(raw_acc)) if (is_judged and raw_acc is not None) else "N/A"
            rec_str = _pct(float(ax.get("evidence_recall", 0.0)))
            cs_str = _pct(float(ax.get("constraint_surface_rate", 0.0)))
            axis_rows.append([axis, str(count), judge_str, rec_str, cs_str])
        block = []
        if include_titles:
            block.append("Table 3: 4-Axis Cognitive Memory Breakdown (LoCoMo-Plus).")
        block.extend(_render_grid(axis_cols, axis_rows, 8))
        sections.append("\n".join(block))

    wga = summary.get("write_gate_audit")
    if isinstance(wga, dict):
        total_turns = int(wga.get("total_turns", 0))
        stored = int(wga.get("stored", 0))
        skipped = int(wga.get("skipped", 0))
        skip_rate = skipped / total_turns if total_turns > 0 else float(wga.get("skip_rate", 0.0))
        gold_skipped = int(wga.get("gold_evidence_skipped", 0))
        wga_cols = [
            "Total Turns",
            "Stored",
            "Skipped",
            "Skip Rate (%)",
            "Gold Evidence Skipped",
        ]
        wga_row = [
            str(total_turns),
            str(stored),
            str(skipped),
            _pct(skip_rate),
            str(gold_skipped),
        ]
        block = []
        if include_titles:
            block.append("Table 4: Write-Gate Cue & Evidence Audit.")
        block.extend(_render_grid(wga_cols, [wga_row], 8))
        sections.append("\n".join(block))

    return "\n\n".join(sections)


def generate_locomo_report(summary_path: Path, method: str, no_title: bool = False) -> str:
    summary = load_summary(summary_path)
    row = extract_row(summary, method)
    is_judged = summary.get("judged", True) is not False
    if no_title:
        title = None
    else:
        title = (
            "Table 1: Overall performance on LoCoMo (factual memory) and LoCoMo-Plus (cognitive memory). "
            "Gap = LoCoMo avg - LoCoMo-Plus."
        )
        if not is_judged:
            title += " [Note: LLM judge skipped (--skip-judge)]"
    base_table = format_table([row], title=title)
    diag = format_diagnostic_sections(summary, method=method, include_titles=not no_title)
    if diag:
        return f"{base_table}\n\n{diag}"
    return base_table


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LoCoMo / Locomo-Plus performance table")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("evaluation") / "outputs" / "locomo_plus" / SUMMARY_FILENAME,
    )
    parser.add_argument("--method", type=str, default="CML")
    parser.add_argument("--no-title", action="store_true", help="Omit table title")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    resolved = resolve_summary_path(args.summary)
    if not resolved.exists():
        print(f"Summary file not found: {args.summary}")
        return 1
    print()
    print(generate_locomo_report(resolved, args.method, no_title=bool(args.no_title)))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
