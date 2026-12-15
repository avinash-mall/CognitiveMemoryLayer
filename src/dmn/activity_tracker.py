"""Biological Salience Network foreground activity tracker and preemption token."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from ..core.exceptions import CognitiveMemoryError
from ..utils.logging_config import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class DMNPreemptedError(CognitiveMemoryError):
    """Raised when an active DMN background cycle is preempted by foreground traffic."""


@dataclass
class SaliencePreemptionToken:
    """Cancellation token racing DMN tasks against foreground Salience arrival."""

    tracker: SalienceActivityTracker
    baseline_epoch: int
    tenant_id: str | None = None

    def is_preempted(self) -> bool:
        """Return True if foreground activity began after this token was created."""
        return (
            self.tracker._preemption_epoch != self.baseline_epoch
            or self.tracker._global_in_flight > 0
        )

    def raise_if_preempted(self) -> None:
        """Raise DMNPreemptedError immediately if foreground activity preempted this cycle."""
        if self.is_preempted():
            raise DMNPreemptedError("DMN preempted by foreground salience activity")

    async def wait_preempt(self) -> None:
        """Suspend until a foreground request preempts this token."""
        if self.is_preempted():
            return
        waiter = asyncio.Event()
        self.tracker._waiters.add(waiter)
        try:
            if self.is_preempted():
                return
            await waiter.wait()
        finally:
            self.tracker._waiters.discard(waiter)

    async def run_preemptible(self, coro: Awaitable[T]) -> T:
        """Run ``coro`` racing against foreground preemption, cancelling immediately on arrival."""
        if self.is_preempted():
            if inspect.iscoroutine(coro):
                coro.close()
            raise DMNPreemptedError("DMN preempted before starting task")

        task: asyncio.Task[T] = asyncio.ensure_future(coro)
        wait_task = asyncio.create_task(self.wait_preempt())
        try:
            done, _pending = await asyncio.wait(
                {task, wait_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if wait_task in done and task not in done:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise DMNPreemptedError("DMN preempted by foreground salience activity")
            if self.is_preempted() and task not in done:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise DMNPreemptedError("DMN preempted by foreground salience activity")
            return task.result()
        finally:
            if not wait_task.done():
                wait_task.cancel()
                await asyncio.gather(wait_task, return_exceptions=True)
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


class SalienceActivityTracker:
    """Tracks foreground requests per tenant and globally to enforce immediate DMN preemption."""

    def __init__(self) -> None:
        self._in_flight: dict[str, int] = {}
        self._last_activity_at: dict[str, datetime] = {}
        self._known_tenants: set[str] = set()
        self._global_in_flight: int = 0
        self._preemption_epoch: int = 0
        self._preempt_event: asyncio.Event = asyncio.Event()
        self._tenant_events: dict[str, asyncio.Event] = {}
        self._waiters: set[asyncio.Event] = set()
        self._mem_write_seq: dict[str, int] = {}

    def _get_tenant_event(self, tenant_id: str) -> asyncio.Event:
        ev = self._tenant_events.get(tenant_id)
        if ev is None:
            ev = asyncio.Event()
            self._tenant_events[tenant_id] = ev
        return ev

    def register_tenant(self, tenant_id: str) -> None:
        """Register a tenant so the background DMN scheduler knows to inspect it."""
        if tenant_id:
            self._known_tenants.add(tenant_id)

    def known_tenants(self) -> list[str]:
        """Return sorted list of known tenant IDs."""
        return sorted(self._known_tenants)

    def in_flight_count(self, tenant_id: str | None = None) -> int:
        """Return active foreground request count globally or for a specific tenant."""
        if tenant_id is None:
            return self._global_in_flight
        return self._in_flight.get(tenant_id, 0)

    def is_foreground_active(self, tenant_id: str | None = None) -> bool:
        """Return True if any foreground request is currently in flight."""
        return self.in_flight_count(tenant_id) > 0

    def last_activity_at(self, tenant_id: str) -> datetime | None:
        """Return UTC timestamp of the last recorded foreground activity for ``tenant_id``."""
        return self._last_activity_at.get(tenant_id)

    def quiet_seconds(self, tenant_id: str, *, now: datetime | None = None) -> float:
        """Return seconds elapsed since the last foreground activity for ``tenant_id``."""
        if self._in_flight.get(tenant_id, 0) > 0:
            return 0.0
        last = self._last_activity_at.get(tenant_id)
        if last is None:
            return float("inf")
        ref = now or datetime.now(UTC)
        return max(0.0, (ref - last).total_seconds())

    def get_write_seq(self, tenant_id: str) -> int:
        """Return in-memory monotonic write sequence for ``tenant_id``."""
        return self._mem_write_seq.get(tenant_id, 0)

    async def get_store_write_seq(self, tenant_id: str, store: Any | None = None) -> int:
        """Return write sequence from ``store`` DMN state or in-memory fallback."""
        if store is not None:
            if hasattr(store, "dmn_get_or_init_state"):
                try:
                    res = store.dmn_get_or_init_state(tenant_id)
                    state = await res if inspect.isawaitable(res) else res
                    if isinstance(state, dict) and "write_seq" in state:
                        return int(state["write_seq"] or 0)
                except Exception as exc:
                    logger.debug(
                        "dmn_get_or_init_state_fallback", tenant_id=tenant_id, error=str(exc)
                    )
            if hasattr(store, "dmn_get_write_seq"):
                try:
                    res = store.dmn_get_write_seq(tenant_id)
                    val = await res if inspect.isawaitable(res) else res
                    return int(val or 0)
                except Exception as exc:
                    logger.debug("dmn_get_write_seq_fallback", tenant_id=tenant_id, error=str(exc))
        return self._mem_write_seq.get(tenant_id, 0)

    async def bump_write_seq(self, tenant_id: str, store: Any | None = None) -> int:
        """Increment write sequence in ``store`` (if supported) and in-memory fallback."""
        self._known_tenants.add(tenant_id)
        self._mem_write_seq[tenant_id] = self._mem_write_seq.get(tenant_id, 0) + 1
        if store is not None and hasattr(store, "dmn_bump_write_seq"):
            try:
                res = store.dmn_bump_write_seq(tenant_id)
                val = await res if inspect.isawaitable(res) else res
                if val is not None:
                    self._mem_write_seq[tenant_id] = max(self._mem_write_seq[tenant_id], int(val))
                    return int(val)
            except Exception as exc:
                logger.debug("dmn_bump_write_seq_fallback", tenant_id=tenant_id, error=str(exc))
        return self._mem_write_seq[tenant_id]

    @asynccontextmanager
    async def track_foreground(
        self,
        tenant_id: str,
        *,
        is_mutation: bool = False,
        store: Any | None = None,
    ) -> AsyncIterator[None]:
        """Mark foreground salience execution, immediately preempting active DMN work."""
        tid = str(tenant_id or "default")
        self._known_tenants.add(tid)
        self._in_flight[tid] = self._in_flight.get(tid, 0) + 1
        self._global_in_flight += 1
        self._last_activity_at[tid] = datetime.now(UTC)
        self._preemption_epoch += 1
        self._preempt_event.set()
        self._get_tenant_event(tid).set()
        for waiter in list(self._waiters):
            waiter.set()

        if is_mutation:
            await self.bump_write_seq(tid, store=store)

        try:
            yield
        finally:
            self._in_flight[tid] = max(0, self._in_flight.get(tid, 1) - 1)
            self._global_in_flight = max(0, self._global_in_flight - 1)
            self._last_activity_at[tid] = datetime.now(UTC)
            if self._in_flight[tid] == 0:
                self._get_tenant_event(tid).clear()
            if self._global_in_flight == 0:
                self._preempt_event.clear()

    def create_preemption_token(self, tenant_id: str | None = None) -> SaliencePreemptionToken:
        """Capture current preemption epoch into a cancellation token for a DMN cycle."""
        return SaliencePreemptionToken(
            tracker=self,
            baseline_epoch=self._preemption_epoch,
            tenant_id=tenant_id,
        )


__all__ = [
    "DMNPreemptedError",
    "SalienceActivityTracker",
    "SaliencePreemptionToken",
]
