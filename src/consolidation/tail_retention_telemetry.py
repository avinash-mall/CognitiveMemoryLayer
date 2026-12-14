"""Tail-Weighted Retention Telemetry: per-tenant p50/p95/p99/max histograms & SLA alerts.

Aggregate memory averages hide heavy-tail failures where a small fraction of
compaction runs account for catastrophic epistemic loss or identifier drops:
1. Per-Tenant Tail Histograms: tracks ``epistemic_loss`` and
   ``identifier_drop_rate`` across compaction runs per tenant, computing
   ``mean``, ``p50``, ``p95``, ``p99``, and ``max`` plus dominating tail slices.
2. Tail-SLA Breach Detection: fires ``TailSLABreachAlert`` whenever ``p95`` or
   ``p99`` exceeds configured SLA ceilings — explicitly marking
   ``masked_by_healthy_mean=True`` when the mean appears healthy while the tail
   degrades.
3. Prometheus / OpenMetrics Export: emits standards-compliant text exposition
   lines (``# HELP``, ``# TYPE``, histogram buckets, quantile gauges, and SLA
   breach indicators) with escaped tenant labels.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

DEFAULT_LOSS_BUCKETS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def _escape_prom_label(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _compute_quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


@dataclass(frozen=True)
class RetentionSample:
    """Single compaction run retention observation."""

    tenant_id: str
    run_id: str
    epistemic_loss: float
    identifier_drop_rate: float
    slice_label: str = "default"
    token_cost: float = 0.0
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if not str(self.tenant_id or "").strip():
            raise ValueError("tenant_id must be non-empty.")
        if self.epistemic_loss < 0.0 or self.epistemic_loss > 1.0:
            raise ValueError("epistemic_loss must be within [0.0, 1.0].")
        if self.identifier_drop_rate < 0.0 or self.identifier_drop_rate > 1.0:
            raise ValueError("identifier_drop_rate must be within [0.0, 1.0].")


@dataclass(frozen=True)
class TailDistributionStats:
    """Distribution summary with p50/p95/p99/max and mean."""

    count: int
    mean: float
    p50: float
    p95: float
    p99: float
    max_val: float


@dataclass(frozen=True)
class TailSLABreachAlert:
    """Alert fired when p95 or p99 tail retention degrades past SLA thresholds."""

    tenant_id: str
    metric: str
    quantile: str
    observed_value: float
    threshold: float
    tenant_mean: float
    masked_by_healthy_mean: bool
    dominating_slices: tuple[str, ...]
    fired_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class TenantTailReport:
    """Per-tenant tail-weighted retention summary and SLA breach status."""

    tenant_id: str
    epistemic_loss: TailDistributionStats
    identifier_drop: TailDistributionStats
    dominating_slices: tuple[str, ...]
    breach_alerts: tuple[TailSLABreachAlert, ...]
    sla_healthy: bool


@dataclass(frozen=True)
class TailSLAConfig:
    """Thresholds governing p95/p99 tail-SLA breach alerts."""

    max_p95_epistemic_loss: float = 0.15
    max_p99_epistemic_loss: float = 0.25
    max_p95_identifier_drop: float = 0.10
    max_p99_identifier_drop: float = 0.20


def _summarize_values(values: Sequence[float]) -> TailDistributionStats:
    if not values:
        return TailDistributionStats(count=0, mean=0.0, p50=0.0, p95=0.0, p99=0.0, max_val=0.0)
    ordered = sorted(float(v) for v in values)
    mean_v = sum(ordered) / float(len(ordered))
    return TailDistributionStats(
        count=len(ordered),
        mean=round(mean_v, 6),
        p50=round(_compute_quantile(ordered, 0.50), 6),
        p95=round(_compute_quantile(ordered, 0.95), 6),
        p99=round(_compute_quantile(ordered, 0.99), 6),
        max_val=round(ordered[-1], 6),
    )


class TailWeightedRetentionTelemetry:
    """Tracks per-tenant tail histograms, detects tail-SLA breaches, and exports Prometheus."""

    def __init__(
        self,
        *,
        sla_config: TailSLAConfig | None = None,
        buckets: Sequence[float] = DEFAULT_LOSS_BUCKETS,
    ) -> None:
        self._sla = sla_config or TailSLAConfig()
        self._buckets = tuple(sorted(set(float(b) for b in buckets if 0.0 < float(b) <= 1.0)))
        if not self._buckets:
            self._buckets = DEFAULT_LOSS_BUCKETS
        self._samples_by_tenant: dict[str, list[RetentionSample]] = defaultdict(list)

    def record_sample(
        self,
        *,
        tenant_id: str,
        run_id: str,
        epistemic_loss: float,
        identifier_drop_rate: float,
        slice_label: str = "default",
        token_cost: float = 0.0,
        recorded_at: datetime | None = None,
    ) -> RetentionSample:
        sample = RetentionSample(
            tenant_id=tenant_id,
            run_id=run_id,
            epistemic_loss=float(epistemic_loss),
            identifier_drop_rate=float(identifier_drop_rate),
            slice_label=str(slice_label or "default"),
            token_cost=float(token_cost),
            recorded_at=recorded_at or datetime.now(UTC),
        )
        self._samples_by_tenant[sample.tenant_id].append(sample)
        return sample

    def evaluate_tenant(self, tenant_id: str, *, top_k_slices: int = 3) -> TenantTailReport:
        samples = self._samples_by_tenant.get(tenant_id, [])
        loss_stats = _summarize_values([s.epistemic_loss for s in samples])
        drop_stats = _summarize_values([s.identifier_drop_rate for s in samples])

        ranked_slices = sorted(
            samples,
            key=lambda s: (max(s.epistemic_loss, s.identifier_drop_rate), s.token_cost, s.run_id),
            reverse=True,
        )
        dominating: list[str] = []
        for s in ranked_slices:
            tag = f"{s.slice_label}:{s.run_id}"
            if tag not in dominating:
                dominating.append(tag)
            if len(dominating) >= max(1, top_k_slices):
                break
        dom_tuple = tuple(dominating)

        alerts: list[TailSLABreachAlert] = []
        checks = [
            (
                "epistemic_loss",
                "p95",
                loss_stats.p95,
                self._sla.max_p95_epistemic_loss,
                loss_stats.mean,
            ),
            (
                "epistemic_loss",
                "p99",
                loss_stats.p99,
                self._sla.max_p99_epistemic_loss,
                loss_stats.mean,
            ),
            (
                "identifier_drop_rate",
                "p95",
                drop_stats.p95,
                self._sla.max_p95_identifier_drop,
                drop_stats.mean,
            ),
            (
                "identifier_drop_rate",
                "p99",
                drop_stats.p99,
                self._sla.max_p99_identifier_drop,
                drop_stats.mean,
            ),
        ]
        for metric, quant, observed, threshold, mean_val in checks:
            if observed > threshold:
                alerts.append(
                    TailSLABreachAlert(
                        tenant_id=tenant_id,
                        metric=metric,
                        quantile=quant,
                        observed_value=observed,
                        threshold=threshold,
                        tenant_mean=mean_val,
                        masked_by_healthy_mean=(mean_val <= threshold),
                        dominating_slices=dom_tuple,
                    )
                )

        return TenantTailReport(
            tenant_id=tenant_id,
            epistemic_loss=loss_stats,
            identifier_drop=drop_stats,
            dominating_slices=dom_tuple,
            breach_alerts=tuple(alerts),
            sla_healthy=(len(alerts) == 0),
        )

    def evaluate_all(self) -> dict[str, TenantTailReport]:
        return {tid: self.evaluate_tenant(tid) for tid in sorted(self._samples_by_tenant.keys())}

    def export_prometheus_metrics(self) -> str:
        """Render per-tenant histograms, quantiles, and SLA breach gauges in OpenMetrics."""
        lines: list[str] = [
            "# HELP cml_retention_epistemic_loss_bucket Histogram of per-run epistemic loss.",
            "# TYPE cml_retention_epistemic_loss histogram",
            "# HELP cml_retention_identifier_drop_rate_bucket Histogram of per-run identifier drop rate.",
            "# TYPE cml_retention_identifier_drop_rate histogram",
            "# HELP cml_retention_tail_quantile Tail retention quantile summary per tenant.",
            "# TYPE cml_retention_tail_quantile gauge",
            "# HELP cml_retention_tail_sla_breach 1 when tenant p95/p99 retention SLA is breached.",
            "# TYPE cml_retention_tail_sla_breach gauge",
        ]

        for tid in sorted(self._samples_by_tenant.keys()):
            samples = self._samples_by_tenant[tid]
            report = self.evaluate_tenant(tid)
            esc_tid = _escape_prom_label(tid)

            # Histograms for epistemic_loss and identifier_drop_rate
            for metric_name, vals in (
                ("cml_retention_epistemic_loss", [s.epistemic_loss for s in samples]),
                ("cml_retention_identifier_drop_rate", [s.identifier_drop_rate for s in samples]),
            ):
                for bound in self._buckets:
                    cnt = sum(1 for v in vals if v <= bound)
                    lines.append(
                        f'{metric_name}_bucket{{tenant_id="{esc_tid}",le="{bound:g}"}} {cnt}'
                    )
                lines.append(f'{metric_name}_bucket{{tenant_id="{esc_tid}",le="+Inf"}} {len(vals)}')
                lines.append(f'{metric_name}_sum{{tenant_id="{esc_tid}"}} {sum(vals):.6f}')
                lines.append(f'{metric_name}_count{{tenant_id="{esc_tid}"}} {len(vals)}')

            # Quantile gauges (p50, p95, p99, max, mean)
            for metric_key, stats in (
                ("epistemic_loss", report.epistemic_loss),
                ("identifier_drop_rate", report.identifier_drop),
            ):
                for q_name, q_val in (
                    ("p50", stats.p50),
                    ("p95", stats.p95),
                    ("p99", stats.p99),
                    ("max", stats.max_val),
                    ("mean", stats.mean),
                ):
                    lines.append(
                        f'cml_retention_tail_quantile{{tenant_id="{esc_tid}",'
                        f'metric="{metric_key}",stat="{q_name}"}} {q_val:.6f}'
                    )

            breach_flag = 0 if report.sla_healthy else 1
            lines.append(f'cml_retention_tail_sla_breach{{tenant_id="{esc_tid}"}} {breach_flag}')

        return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_LOSS_BUCKETS",
    "RetentionSample",
    "TailDistributionStats",
    "TailSLABreachAlert",
    "TailSLAConfig",
    "TailWeightedRetentionTelemetry",
    "TenantTailReport",
]
