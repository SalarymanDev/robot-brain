"""Tests for Brainstem safety supervisor and controller (Issue #3)."""

from __future__ import annotations

import asyncio

from robot_brain.brainstem import BrainstemController, SafetySupervisor
from robot_brain.looi import LooiRobot, SimulatedLooiTransport
from robot_brain.schemas.actions import (
    ApproachSlowIntent,
    BackOffIntent,
    HappyWiggleIntent,
    LookAtIntent,
)
from robot_brain.schemas.hardware import DriveIntent


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


async def test_cliff_overrides_forward_drive_immediately() -> None:
    clock = FakeClock()
    sim = SimulatedLooiTransport()
    robot = LooiRobot(sim, heartbeat_ms=10, deadman_ms=300, power_poll_ms=0, survival_ms=60)
    await robot.connect(sim.sim.device_id)
    try:
        brainstem = BrainstemController(
            robot,
            safety=SafetySupervisor(cliff_recovery_ms=500, monotonic=clock),
            monotonic=clock,
        )
        brainstem.set_intent(ApproachSlowIntent(speed=0.4))
        await brainstem.step()
        assert robot.state.drive.speed >= 0.0
        await asyncio.sleep(0.025)
        assert any(s > 0 for s, _ in sim.sim.drive_history)

        # Trigger cliff: drive must halt immediately and emit cliff_stop reflex
        sim.inject_cliff(False, True, True, True)
        reflexes = await brainstem.step()
        assert any(r.kind == "cliff_stop" for r in reflexes)
        await asyncio.sleep(0.025)
        assert sim.sim.drive_history[-1] == (0, 0)

        # Restore floor: remains locked until 500 ms recovery window elapses
        sim.inject_cliff(True, True, True, True)
        await brainstem.step()
        assert brainstem.safety.is_drive_locked
        clock.advance(0.6)
        await brainstem.step()
        assert not brainstem.safety.is_drive_locked
    finally:
        await robot.disconnect()


async def test_happy_wiggle_aborted_on_cliff_and_pickup_locks() -> None:
    clock = FakeClock()
    sim = SimulatedLooiTransport()
    robot = LooiRobot(sim, heartbeat_ms=10, deadman_ms=300, power_poll_ms=0, survival_ms=60)
    await robot.connect(sim.sim.device_id)
    try:
        brainstem = BrainstemController(
            robot,
            safety=SafetySupervisor(cliff_recovery_ms=500, monotonic=clock),
            monotonic=clock,
        )
        brainstem.set_intent(HappyWiggleIntent(intensity=0.8, pulse_led=True))
        clock.advance(0.05)
        await brainstem.step()

        # Bilateral touch + cliff = pickup lock
        sim.inject_touch("left", True)
        sim.inject_touch("right", True)
        sim.inject_cliff(False, False, False, False)
        reflexes = await brainstem.step()
        assert any(r.kind == "pickup_lock" for r in reflexes)
        assert brainstem.safety.is_drive_locked
    finally:
        await robot.disconnect()


async def test_proximity_blocks_forward_but_allows_reverse_and_turn() -> None:
    clock = FakeClock()
    sim = SimulatedLooiTransport()
    robot = LooiRobot(sim, heartbeat_ms=10, deadman_ms=300, power_poll_ms=0, survival_ms=60)
    await robot.connect(sim.sim.device_id)
    try:
        safety = SafetySupervisor(monotonic=clock)
        brainstem = BrainstemController(robot, safety=safety, monotonic=clock)

        sim.inject_proximity(110, 255)  # level 3
        safe_fwd, reflexes = safety.evaluate(DriveIntent(speed=0.4, turn=0.2), robot.state.sensors)
        assert safe_fwd.speed == 0.0
        assert safe_fwd.turn == 0.2
        assert any(r.kind == "proximity_brake" for r in reflexes)

        # BackOffIntent is still allowed
        brainstem.set_intent(BackOffIntent(speed=0.3, turn=0.1))
        await brainstem.step()
        await asyncio.sleep(0.025)
        assert any(s < 0 for s, _ in sim.sim.drive_history)

        # Rate-limited head pitch remains within [0, 1]
        brainstem.set_intent(LookAtIntent(x=0.0, y=1.0))
        for _ in range(5):
            clock.advance(0.15)
            await brainstem.step()
        assert robot.state.head is not None
        assert 0.0 <= robot.state.head <= 1.0
    finally:
        await robot.disconnect()
