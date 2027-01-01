"""Deterministic safety supervisor enforcing cliff, proximity, pickup, and sleep invariants."""

from __future__ import annotations

import time
from collections.abc import Callable

from robot_brain.schemas.hardware import DriveIntent, ReflexEvent, RobotSensorState


class SafetySupervisor:
    """Authoritative, non-learned safety filter sitting above LooiRobot actuators."""

    def __init__(
        self,
        *,
        cliff_recovery_ms: int = 500,
        prox_slow_max_speed: float = 0.30,
        monotonic: Callable[[], float] = time.monotonic,
        wall_ms: Callable[[], int] | None = None,
    ) -> None:
        self._cliff_recovery_s = cliff_recovery_ms / 1000.0
        self._prox_slow_max = prox_slow_max_speed
        self._monotonic = monotonic
        self._wall_ms = wall_ms or (lambda: int(time.time() * 1000))

        self._cliff_locked = False
        self._pickup_locked = False
        self._floor_restored_at: float | None = None
        self._prev_cliff = False
        self._prev_prox_level3 = False

    @property
    def is_drive_locked(self) -> bool:
        return self._cliff_locked or self._pickup_locked

    def evaluate(
        self,
        requested: DriveIntent,
        sensors: RobotSensorState,
        *,
        sleep_mode: bool = False,
    ) -> tuple[DriveIntent, list[ReflexEvent]]:
        """Filter requested drive intent through hard safety rules and emit reflex events."""
        now_m = self._monotonic()
        now_ms = self._wall_ms()
        events: list[ReflexEvent] = []

        if sleep_mode:
            return DriveIntent(speed=0.0, turn=0.0), events

        floor = sensors.floor
        any_cliff = floor.any_cliff if floor is not None else False
        both_touch = sensors.touch.both_pressed

        if any_cliff:
            self._floor_restored_at = None
            self._cliff_locked = True
            if both_touch:
                if not self._pickup_locked:
                    events.append(
                        ReflexEvent(
                            kind="pickup_lock",
                            severity=1.0,
                            ts_ms=now_ms,
                            detail="bilateral touch + cliff loss",
                        )
                    )
                self._pickup_locked = True
            elif not self._prev_cliff:
                events.append(
                    ReflexEvent(
                        kind="cliff_stop",
                        severity=1.0,
                        ts_ms=now_ms,
                        detail="cliff sensor triggered",
                    )
                )
            self._prev_cliff = True
            return DriveIntent(speed=0.0, turn=0.0), events

        self._prev_cliff = False
        if self._cliff_locked or self._pickup_locked:
            if self._floor_restored_at is None:
                self._floor_restored_at = now_m
            if (now_m - self._floor_restored_at) >= self._cliff_recovery_s:
                self._cliff_locked = False
                self._pickup_locked = False
                self._floor_restored_at = None
            else:
                return DriveIntent(speed=0.0, turn=0.0), events

        speed = requested.speed
        turn = requested.turn

        prox = sensors.proximity
        if prox is not None:
            level = prox.level
            if level >= 3:
                if speed > 0.0:
                    speed = 0.0
                    if not self._prev_prox_level3:
                        events.append(
                            ReflexEvent(
                                kind="proximity_brake",
                                severity=0.75,
                                ts_ms=now_ms,
                                detail=f"front IR nearest={prox.nearest}",
                            )
                        )
                self._prev_prox_level3 = True
            else:
                self._prev_prox_level3 = False
                if level == 2 and speed > self._prox_slow_max:
                    speed = self._prox_slow_max
        else:
            self._prev_prox_level3 = False

        return DriveIntent(speed=speed, turn=turn), events
