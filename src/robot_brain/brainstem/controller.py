"""Brainstem controller: deterministic 33 Hz reflex loop and smooth actuator coupling."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Callable

from robot_brain.brainstem.safety import SafetySupervisor
from robot_brain.looi.robot import LooiRobot
from robot_brain.schemas.actions import (
    ActionIntent,
    ApproachSlowIntent,
    BackOffIntent,
    CuriousTiltIntent,
    EnterSleepIntent,
    HappyWiggleIntent,
    IdleIntent,
    LookAtIntent,
    WakeIntent,
)
from robot_brain.schemas.hardware import DriveIntent, ReflexEvent

ReflexCallback = Callable[[ReflexEvent], None]


class BrainstemController:
    """Single authoritative writer to LooiRobot actuators with smooth motion & hard safety."""

    def __init__(
        self,
        robot: LooiRobot,
        *,
        safety: SafetySupervisor | None = None,
        tick_hz: float = 33.0,
        head_min_interval_s: float = 0.12,
        head_max_step: float = 0.12,
        neutral_head: float = 0.45,
        sleep_head: float = 0.78,
        monotonic: Callable[[], float] = time.monotonic,
        wall_ms: Callable[[], int] | None = None,
    ) -> None:
        self._robot = robot
        self._monotonic = monotonic
        self._wall_ms = wall_ms or (lambda: int(time.time() * 1000))
        self._safety = safety or SafetySupervisor(monotonic=monotonic, wall_ms=self._wall_ms)
        self._tick_s = 1.0 / tick_hz
        self._head_min_interval_s = head_min_interval_s
        self._head_max_step = head_max_step
        self._neutral_head = neutral_head
        self._sleep_head = sleep_head

        self._intent: ActionIntent = IdleIntent()
        self._gaze_y: float = 0.0
        self._sleep_mode: bool = False
        self._head_target: float = neutral_head
        self._head_current: float = neutral_head
        self._last_head_write_at: float = float("-inf")
        self._last_light: bool | None = None

        self._wiggle_until: float = 0.0
        self._wiggle_started_at: float = 0.0
        self._wiggle_intensity: float = 0.5
        self._wiggle_led_until: float = 0.0
        self._startle_until: float = 0.0

        self._task: asyncio.Task[None] | None = None
        self._reflex_queue: list[ReflexEvent] = []
        self._reflex_cbs: list[ReflexCallback] = []

    @property
    def sleep_mode(self) -> bool:
        return self._sleep_mode

    @property
    def safety(self) -> SafetySupervisor:
        return self._safety

    def on_reflex(self, cb: ReflexCallback) -> Callable[[], None]:
        self._reflex_cbs.append(cb)
        return lambda: self._reflex_cbs.remove(cb) if cb in self._reflex_cbs else None

    def drain_reflexes(self) -> list[ReflexEvent]:
        out = list(self._reflex_queue)
        self._reflex_queue.clear()
        return out

    def set_intent(self, intent: ActionIntent) -> None:
        now = self._monotonic()
        if isinstance(intent, EnterSleepIntent):
            self._sleep_mode = True
            self._wiggle_until = 0.0
            self._intent = IdleIntent()
            return
        if isinstance(intent, WakeIntent):
            self._sleep_mode = False
            self._intent = IdleIntent()
            return
        self._intent = intent
        if isinstance(intent, HappyWiggleIntent) and not self._sleep_mode:
            self._wiggle_started_at = now
            self._wiggle_until = now + 0.42
            self._wiggle_intensity = intent.intensity
            if intent.pulse_led:
                self._wiggle_led_until = now + 0.35

    def set_gaze_y(self, y: float) -> None:
        self._gaze_y = max(-1.0, min(1.0, y))

    def set_sleep_mode(self, enabled: bool) -> None:
        self._sleep_mode = enabled
        if enabled:
            self._wiggle_until = 0.0

    def trigger_startle(self) -> None:
        now = self._monotonic()
        self._wiggle_until = 0.0
        self._startle_until = now + 0.35
        self._emit_reflex(
            ReflexEvent(
                kind="startle_jolt",
                severity=0.85,
                ts_ms=self._wall_ms(),
                detail="startle triggered",
            )
        )

    async def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._robot.is_ready:
            self._robot.stop()

    async def step(self) -> list[ReflexEvent]:
        """Execute one deterministic brainstem control tick."""
        now = self._monotonic()
        sensors = self._robot.state.sensors

        raw_drive, desired_head, desired_light = self._compute_raw_commands(now)
        safe_drive, reflexes = self._safety.evaluate(
            raw_drive, sensors, sleep_mode=self._sleep_mode
        )

        # Cancel active wiggle immediately on any cliff/pickup lock.
        if self._safety.is_drive_locked:
            self._wiggle_until = 0.0
            self._wiggle_led_until = 0.0

        for ev in reflexes:
            self._emit_reflex(ev)
            if ev.kind == "cliff_stop":
                self._startle_until = max(self._startle_until, now + 0.25)

        if self._robot.is_ready:
            if safe_drive.speed != 0.0 or safe_drive.turn != 0.0:
                self._robot.drive(safe_drive)
            else:
                self._robot.stop()

            self._head_target = max(0.0, min(1.0, desired_head))
            if (now - self._last_head_write_at) >= self._head_min_interval_s:
                delta = self._head_target - self._head_current
                if abs(delta) >= 0.02:
                    step_val = max(-self._head_max_step, min(self._head_max_step, delta))
                    self._head_current = max(0.0, min(1.0, self._head_current + step_val))
                    self._last_head_write_at = now
                    with contextlib.suppress(Exception):
                        await self._robot.set_head(self._head_current)

            if desired_light is not None and desired_light != self._last_light:
                self._last_light = desired_light
                with contextlib.suppress(Exception):
                    await self._robot.set_light(desired_light)

            if self._sleep_mode and self._robot.state.wireless_charging is not True:
                with contextlib.suppress(Exception):
                    await self._robot.set_wireless_charging(True)

        return reflexes

    def _compute_raw_commands(self, now: float) -> tuple[DriveIntent, float, bool | None]:
        if self._sleep_mode:
            return DriveIntent(speed=0.0, turn=0.0), self._sleep_head, False

        if now < self._startle_until:
            return DriveIntent(speed=0.0, turn=0.0), max(0.0, self._neutral_head - 0.18), False

        gaze_head = max(0.0, min(1.0, self._neutral_head + self._gaze_y * 0.25))
        light: bool | None = now < self._wiggle_led_until

        if now < self._wiggle_until:
            elapsed = now - self._wiggle_started_at
            osc = math.sin(elapsed * 2.0 * math.pi * 4.5)
            turn = max(-1.0, min(1.0, osc * 0.45 * self._wiggle_intensity))
            return DriveIntent(speed=0.0, turn=turn), max(0.0, self._neutral_head - 0.08), light

        intent = self._intent
        if isinstance(intent, LookAtIntent):
            turn = -0.35 * intent.x if abs(intent.x) > 0.25 else 0.0
            head = max(0.0, min(1.0, self._neutral_head + intent.y * 0.30))
            return DriveIntent(speed=0.0, turn=turn), head, False
        if isinstance(intent, CuriousTiltIntent):
            head = max(0.0, min(1.0, self._neutral_head + intent.head_offset * 0.30))
            turn = max(-0.4, min(0.4, intent.turn_hint * 0.35))
            return DriveIntent(speed=0.0, turn=turn), head, False
        if isinstance(intent, ApproachSlowIntent):
            return (
                DriveIntent(speed=min(0.4, intent.speed), turn=intent.turn * 0.5),
                gaze_head,
                False,
            )
        if isinstance(intent, BackOffIntent):
            return (
                DriveIntent(speed=-min(0.4, intent.speed), turn=intent.turn * 0.5),
                gaze_head,
                False,
            )
        return DriveIntent(speed=0.0, turn=0.0), gaze_head, False

    def _emit_reflex(self, event: ReflexEvent) -> None:
        self._reflex_queue.append(event)
        for cb in list(self._reflex_cbs):
            cb(event)

    async def _loop(self) -> None:
        try:
            while True:
                await self.step()
                await asyncio.sleep(self._tick_s)
        except asyncio.CancelledError:
            return
