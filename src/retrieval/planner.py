"""Retrieval planning from query analysis."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from ..utils.logging_config import get_logger
from .query_types import QueryAnalysis, QueryIntent

logger = get_logger(__name__)


class RetrievalSource(StrEnum):
    """Source for a retrieval step."""

    FACTS = "facts"
    VECTOR = "vector"
    GRAPH = "graph"
    CONSTRAINTS = "constraints"


@dataclass
class RetrievalStep:
    """Single step in a retrieval plan."""

    source: RetrievalSource
    priority: int = 0
    key: str | None = None
    query: str | None = None
    seeds: list[str] = field(default_factory=list)
    memory_types: list[str] = field(default_factory=list)
    time_filter: dict[str, Any] | None = None
    min_confidence: float = 0.0
    top_k: int = 10
    timeout_ms: int = 100
    skip_if_found: bool = False
    constraint_categories: list[str] | None = None
    associative_expansion: bool = False


@dataclass
class RetrievalPlan:
    """Complete retrieval plan."""

    query: str
    analysis: QueryAnalysis
    steps: list[RetrievalStep]
    total_timeout_ms: int = 500
    max_results: int = 20
    parallel_steps: list[list[int]] = field(default_factory=list)


class RetrievalPlanner:
    """Generates retrieval plans based on query analysis."""

    def plan(self, analysis: QueryAnalysis) -> RetrievalPlan:
        """Generate a retrieval plan for the analyzed query."""
        steps: list[RetrievalStep] = []
        parallel_groups: list[list[int]] = []

        if analysis.intent in (
            QueryIntent.PREFERENCE_LOOKUP,
            QueryIntent.IDENTITY_LOOKUP,
            QueryIntent.TASK_STATUS,
        ):
            fact_step = self._create_fact_lookup_step(analysis)
            steps.append(fact_step)
            if fact_step.key is not None:
                steps.append(
                    RetrievalStep(
                        source=RetrievalSource.FACTS,
                        query=analysis.original_query,
                        top_k=8,
                        priority=1,
                    )
                )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.CONSTRAINTS,
                    query=analysis.original_query,
                    top_k=5,
                    priority=1,
                    constraint_categories=analysis.constraint_dimensions,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.VECTOR,
                    query=analysis.original_query,
                    top_k=max(18, analysis.suggested_top_k),
                    priority=1,
                    skip_if_found=False,
                )
            )
            parallel_groups = [list(range(len(steps)))]

        elif analysis.intent == QueryIntent.MULTI_HOP:
            if analysis.entities:
                steps.append(
                    RetrievalStep(
                        source=RetrievalSource.GRAPH,
                        seeds=analysis.entities,
                        top_k=15,
                        priority=2,
                    )
                )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.VECTOR,
                    query=analysis.original_query,
                    top_k=max(22, analysis.suggested_top_k),
                    priority=1,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.FACTS,
                    query=analysis.original_query,
                    top_k=8,
                    priority=0,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.CONSTRAINTS,
                    query=analysis.original_query,
                    top_k=6,
                    priority=1,
                    constraint_categories=analysis.constraint_dimensions
                    or (
                        ["goal", "state", "value", "causal", "policy"]
                        if analysis.is_decision_query
                        else []
                    ),
                )
            )
            parallel_groups = [list(range(len(steps)))]

        elif analysis.intent == QueryIntent.TEMPORAL_QUERY:
            time_filter = self._build_time_filter(analysis)
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.VECTOR,
                    query=analysis.original_query,
                    time_filter=time_filter,
                    top_k=15,
                    priority=2,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.CONSTRAINTS,
                    query=analysis.original_query,
                    top_k=3,
                    priority=0,
                    constraint_categories=analysis.constraint_dimensions,
                )
            )
            # Include an unfiltered FACTS step and (when time_filter is relative) a landmark
            # fallback VECTOR step so historical corpora predating wall-clock now() never zero out.
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.FACTS,
                    query=analysis.original_query,
                    top_k=5,
                    priority=1,
                )
            )
            if time_filter is not None:
                steps.append(
                    RetrievalStep(
                        source=RetrievalSource.VECTOR,
                        query=analysis.original_query,
                        time_filter=None,
                        top_k=10,
                        priority=1,
                    )
                )
            parallel_groups = [list(range(len(steps)))]

        elif (
            analysis.intent == QueryIntent.CONSTRAINT_CHECK
            or analysis.is_decision_query
            or analysis.constraint_dimensions
        ):
            # Constraints-first retrieval: prioritise active constraints
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.CONSTRAINTS,
                    query=analysis.original_query,
                    memory_types=["constraint"],
                    min_confidence=0.0,
                    top_k=10,
                    priority=0,
                    timeout_ms=200,
                    constraint_categories=analysis.constraint_dimensions
                    or [
                        "goal",
                        "state",
                        "value",
                        "causal",
                        "policy",
                    ],
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.VECTOR,
                    query=analysis.original_query,
                    top_k=max(analysis.suggested_top_k, 18),
                    priority=1,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.FACTS,
                    query=analysis.original_query,
                    top_k=5,
                    priority=1,
                )
            )
            graph_seeds = list(analysis.entities) if analysis.entities else []
            if graph_seeds:
                steps.append(
                    RetrievalStep(
                        source=RetrievalSource.GRAPH,
                        seeds=graph_seeds,
                        top_k=10,
                        priority=1,
                    )
                )
            parallel_groups = [list(range(len(steps)))]

        else:
            # Add CONSTRAINTS strictly matching detected dimensions, no general fallback
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.CONSTRAINTS,
                    query=analysis.original_query,
                    top_k=5,
                    priority=1,
                    constraint_categories=analysis.constraint_dimensions,
                    associative_expansion=True,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.VECTOR,
                    query=analysis.original_query,
                    top_k=max(18, analysis.suggested_top_k),
                    priority=2,
                )
            )
            steps.append(
                RetrievalStep(
                    source=RetrievalSource.FACTS,
                    query=analysis.original_query,
                    top_k=8,
                    priority=1,
                )
            )
            if analysis.entities:
                steps.append(
                    RetrievalStep(
                        source=RetrievalSource.GRAPH,
                        seeds=analysis.entities,
                        top_k=10,
                        priority=1,
                    )
                )
            # CONSTRAINTS + VECTOR + FACTS (+ optional GRAPH)
            parallel_groups = (
                [[0, 1, 2, 3]] if len(steps) == 4 else [[0, 1, 2]] if len(steps) == 3 else [[0, 1]]
            )

        self._apply_retrieval_timeouts(steps)

        return RetrievalPlan(
            query=analysis.original_query,
            analysis=analysis,
            steps=steps,
            parallel_steps=parallel_groups,
            total_timeout_ms=self._calculate_timeout(steps),
            max_results=analysis.suggested_top_k,
        )

    def _create_fact_lookup_step(self, analysis: QueryAnalysis) -> RetrievalStep:
        """Create a fast fact lookup step."""
        key_prefix = {
            QueryIntent.PREFERENCE_LOOKUP: "user:preference:",
            QueryIntent.IDENTITY_LOOKUP: "user:identity:",
            QueryIntent.TASK_STATUS: "user:task:",
        }.get(analysis.intent, "user:")
        key = None
        if analysis.entities:
            key = f"{key_prefix}{analysis.entities[0].lower()}"
        return RetrievalStep(
            source=RetrievalSource.FACTS,
            key=key,
            query=analysis.original_query if not key else None,
            top_k=3,
            priority=3,
            timeout_ms=50,
            associative_expansion=True,
        )

    def _build_time_filter(self, analysis: QueryAnalysis) -> dict[str, Any] | None:
        """Build time filter from analysis.

        When the analysis carries a ``user_timezone``, "today" and
        "yesterday" are computed in the user's local time, then
        converted to UTC for the database query.
        """
        if not analysis.time_reference:
            return None

        # Resolve user-local "now"
        from datetime import tzinfo

        tz: tzinfo = UTC
        user_tz = getattr(analysis, "user_timezone", None)
        if user_tz:
            try:
                from zoneinfo import ZoneInfo

                tz = ZoneInfo(user_tz)
            except Exception:
                tz = UTC

        meta = getattr(analysis, "metadata", None) or {}
        ref_now = meta.get("reference_now")
        if isinstance(ref_now, datetime):
            user_now = ref_now.astimezone(tz) if ref_now.tzinfo else ref_now.replace(tzinfo=tz)
        elif isinstance(ref_now, str):
            try:
                parsed = datetime.fromisoformat(ref_now)
                user_now = parsed.astimezone(tz) if parsed.tzinfo else parsed.replace(tzinfo=tz)
            except ValueError:
                user_now = datetime.now(tz)
        else:
            user_now = datetime.now(tz)

        # A question's time reference is about when the *event* happened, not when the
        # turn describing it was typed — "what did I do last week" should match a turn
        # from yesterday that recounts last week. The store coalesces to turn time for
        # the 95.7% of records with no resolved event_date, so this never narrows the
        # candidate set; it only re-dates the records that know better.
        basis = {"time_basis": "event"}

        ref = (analysis.time_reference or "").lower()
        import re as _re

        year_match = _re.search(r"\b(19\d{2}|20\d{2})\b", ref)
        if year_match:
            yr = int(year_match.group(1))
            return {
                "since": datetime(yr, 1, 1, 0, 0, 0),
                "until": datetime(yr, 12, 31, 23, 59, 59, 999999),
                **basis,
            }
        if "today" in ref:
            start = user_now.replace(hour=0, minute=0, second=0, microsecond=0)
            return {"since": start.astimezone(UTC).replace(tzinfo=None), **basis}
        if "yesterday" in ref:
            yesterday = user_now - timedelta(days=1)
            start = yesterday.replace(hour=0, minute=0, second=0, microsecond=0)
            end = yesterday.replace(hour=23, minute=59, second=59, microsecond=999999)
            return {
                "since": start.astimezone(UTC).replace(tzinfo=None),
                "until": end.astimezone(UTC).replace(tzinfo=None),
                **basis,
            }
        if "week" in ref:
            return {
                "since": (user_now - timedelta(days=7)).astimezone(UTC).replace(tzinfo=None),
                **basis,
            }
        if "month" in ref:
            return {
                "since": (user_now - timedelta(days=30)).astimezone(UTC).replace(tzinfo=None),
                **basis,
            }
        if "recent" in ref:
            return {
                "since": (user_now - timedelta(days=3)).astimezone(UTC).replace(tzinfo=None),
                **basis,
            }
        return None

    def _apply_retrieval_timeouts(self, steps: list[RetrievalStep]) -> None:
        """Apply config-based timeouts so vector/embedding steps don't use hardcoded 100ms."""
        try:
            from ..core.config import get_settings

            settings = get_settings()
            if not getattr(settings.features, "retrieval_timeouts_enabled", True):
                return
            r = settings.retrieval
            for step in steps:
                if step.source == RetrievalSource.VECTOR:
                    step.timeout_ms = r.default_step_timeout_ms
                elif step.source == RetrievalSource.GRAPH:
                    step.timeout_ms = r.graph_timeout_ms
                elif step.source == RetrievalSource.FACTS:
                    step.timeout_ms = r.fact_timeout_ms
                elif step.source == RetrievalSource.CONSTRAINTS:
                    step.timeout_ms = r.default_step_timeout_ms
        except Exception as e:
            logger.debug("retrieval_timeouts_apply_failed", extra={"error": str(e)}, exc_info=True)

    def _calculate_timeout(self, steps: list[RetrievalStep]) -> int:
        """Calculate total timeout based on steps."""
        try:
            from ..core.config import get_settings

            return get_settings().retrieval.total_timeout_ms
        except Exception as e:
            logger.debug("retrieval_timeout_calc_failed", extra={"error": str(e)}, exc_info=True)
            return sum(s.timeout_ms for s in steps) // 2 + 100
