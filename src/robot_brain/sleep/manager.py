"""Sleep lifecycle manager: charging+idle detection and fast interruptible wake-up."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable

from robot_brain.sleep.consolidator import SleepConsolidator, SleepCycleReport


class SleepManager:
    """Monitors charging/idle eligibility and runs SleepConsolidator in a worker thread."""

    def __init__(
        self,
        consolidator: SleepConsolidator,
        *,
        idle_threshold_s: float = 300.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.consolidator = consolidator
        self.idle_threshold_s = idle_threshold_s
        self._monotonic = monotonic

        self._sleeping = False
        self._progress: float | None = None
        self._last_activity_at = monotonic()
        self._stop_event = threading.Event()
        self._task: asyncio.Task[SleepCycleReport] | None = None
        self._last_report: SleepCycleReport | None = None

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def progress(self) -> float | None:
        return self._progress

    @property
    def last_report(self) -> SleepCycleReport | None:
        return self._last_report

    def note_activity(self) -> None:
        self._last_activity_at = self._monotonic()

    def is_eligible(self, *, external_power: bool | None) -> bool:
        if self._sleeping or not external_power:
            return False
        return (self._monotonic() - self._last_activity_at) >= self.idle_threshold_s

    def start_sleep(
        self, *, num_steps: int = 20, batch_size: int = 16
    ) -> asyncio.Task[SleepCycleReport]:
        if self._task is not None and not self._task.done():
            return self._task
        self._sleeping = True
        self._progress = 0.0
        self._stop_event.clear()

        def _on_prog(frac: float) -> None:
            self._progress = frac

        async def _runner() -> SleepCycleReport:
            try:
                report = await asyncio.to_thread(
                    self.consolidator.run_cycle,
                    num_steps=num_steps,
                    batch_size=batch_size,
                    stop_event=self._stop_event,
                    on_progress=_on_prog,
                )
                self._last_report = report
                return report
            finally:
                self._sleeping = False
                self._progress = None
                self._last_activity_at = self._monotonic()

        self._task = asyncio.create_task(_runner())
        return self._task

    async def wake(self) -> SleepCycleReport | None:
        """Interrupt an active sleep cycle cleanly and return within < 1 s."""
        self._stop_event.set()
        if self._task is not None:
            return await self._task
        return None
