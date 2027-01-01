"""Unit and simulation tests for the clean-room LOOI BLE stack (Issue #2)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from robot_brain.looi import (
    HEAD_SAFE_MAX,
    HEAD_SAFE_MIN,
    Char,
    ForbiddenWriteError,
    GuardedTransport,
    HandshakeFailedError,
    HeadCalibration,
    JsonFileProfileStore,
    LooiRobot,
    MemoryProfileStore,
    Service,
    SimulatedLooiTransport,
    decode_head,
    describe_proximity,
    encode_drive,
    encode_head,
    encode_light,
    encode_time_sync,
    is_looi_name,
    is_writable,
    parse_power,
    parse_telemetry,
)
from robot_brain.looi.protocol import from_hex, parse_log_status, parse_text_reply, uuid16
from robot_brain.schemas.hardware import (
    ButtonEvent,
    CliffEvent,
    DockEvent,
    DriveIntent,
    ExternalPowerEvent,
    FirmwareEvent,
    HandshakeAckEvent,
    ProximityEvent,
    TofEvent,
    TouchEvent,
    UnknownEvent,
    WirelessChargingEvent,
)


def test_looi_package_has_zero_torch_imports() -> None:
    res = subprocess.run(
        [sys.executable, "-c", "import sys, robot_brain.looi; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_encoders_and_clamping() -> None:
    assert is_looi_name("LOOI Robot")
    assert is_looi_name("MEOW_MEOW_BOT_12")
    assert not is_looi_name("OtherDevice")

    assert encode_drive(DriveIntent(speed=1.0, turn=0.0)) == b"\x7f\x00"
    assert encode_drive(DriveIntent(speed=-1.0, turn=0.0)) == b"\x81\x00"
    assert encode_drive(DriveIntent(speed=0.0, turn=1.0)) == b"\x00\x7f"
    assert encode_drive(DriveIntent(speed=0.0, turn=-1.0)) == b"\x00\x81"

    assert encode_head(0.0) == bytes((HEAD_SAFE_MIN,))
    assert encode_head(1.0) == bytes((HEAD_SAFE_MAX,))
    assert encode_head(-5.0) == bytes((HEAD_SAFE_MIN,))
    assert encode_head(99.0) == bytes((HEAD_SAFE_MAX,))
    assert decode_head(HEAD_SAFE_MIN) == pytest.approx(0.0)
    assert decode_head(HEAD_SAFE_MAX) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        HeadCalibration(up=0x10, down=0xD8)
    with pytest.raises(ValueError):
        HeadCalibration(up=0x1C, down=0xE0)

    assert encode_light(True) == b"\x01\x01"
    assert encode_light(False) == b"\x00\x00"
    assert encode_light(True, "oneByte") == b"\x01"
    assert encode_time_sync(datetime(2026, 12, 8, 14, 5, 9)) == b"A2026 12 08 14 05 09"


def test_telemetry_and_text_parsers_never_raise() -> None:
    cliff = parse_telemetry(from_hex("01 01 00 01 01"))
    assert isinstance(cliff, CliffEvent)
    assert cliff.floor.front_left is True and cliff.floor.front_right is False

    prox = parse_telemetry(from_hex("02 ff 82"))
    assert isinstance(prox, ProximityEvent)
    assert prox.proximity.level == 3
    assert describe_proximity(prox.proximity) == "near ●●●"

    assert isinstance(parse_telemetry(from_hex("05")), DockEvent)
    assert parse_telemetry(from_hex("06")) == DockEvent(raw_hex="06", docked=False)
    assert parse_telemetry(from_hex("09 01")) == TouchEvent(
        raw_hex="09 01", side="left", pressed=True
    )
    assert parse_telemetry(from_hex("0a 00")) == TouchEvent(
        raw_hex="0a 00", side="right", pressed=False
    )
    assert parse_telemetry(from_hex("0b 01")) == ExternalPowerEvent(raw_hex="0b 01", connected=True)
    assert parse_telemetry(from_hex("0e 2c 01")) == TofEvent(raw_hex="0e 2c 01", distance_mm=300)
    assert parse_telemetry(from_hex("0e ff ff")) == TofEvent(raw_hex="0e ff ff", distance_mm=None)
    assert parse_telemetry(from_hex("0f 01 02 0a")) == FirmwareEvent(
        raw_hex="0f 01 02 0a", major=1, minor=2, patch=10, version="1.2.10"
    )
    assert parse_telemetry(from_hex("11 01 00")) == WirelessChargingEvent(
        raw_hex="11 01 00", on=True
    )
    assert parse_telemetry(from_hex("12 00 02")) == ButtonEvent(
        raw_hex="12 00 02", kind="long_press", code=2
    )
    assert isinstance(parse_telemetry(from_hex("81 01")), HandshakeAckEvent)

    # Malformed / unknown packets become UnknownEvent cleanly
    assert isinstance(parse_telemetry(b""), UnknownEvent)
    assert isinstance(parse_telemetry(from_hex("01 01")), UnknownEvent)
    assert isinstance(parse_telemetry(from_hex("fe ca")), UnknownEvent)

    power = parse_power(from_hex("4a 01"))
    assert power is not None and power.percent == 74 and power.external_power is True
    assert parse_power(b"\x99\x00") is None

    body = parse_text_reply(b"Y1,0,0,30864,0,0,1,0,0")
    assert body is not None
    log_status = parse_log_status(body)
    assert log_status is not None and log_status.size_bytes == 30864


async def test_write_allowlist_blocks_forbidden_characteristics() -> None:
    sim = SimulatedLooiTransport()
    guarded = GuardedTransport(sim)
    await guarded.connect(sim.sim.device_id)

    forbidden = [
        (Service.LOOI, Char.UNKNOWN_FEDF),
        (Service.OTA, uuid16("8020")),
        (Service.UART, uuid16("FF02")),
        (Service.LOOI, Char.UNKNOWN_FED3),
        (Service.LOOI, Char.UNKNOWN_FED7),
        (Service.LOOI, Char.SEQUENCE),
    ]
    for svc, ch in forbidden:
        assert not is_writable(svc, ch)
        with pytest.raises(ForbiddenWriteError):
            await guarded.write(svc, ch, b"\x01", True)

    # Allowed write passes
    assert is_writable(Service.LOOI, Char.LIGHT)
    await guarded.write(Service.LOOI, Char.LIGHT, b"\x01\x01", True)
    assert sim.sim.light_on is True


async def test_handshake_fallback_and_profile_persistence(tmp_path: Path) -> None:
    store = JsonFileProfileStore(tmp_path / "robots.json")
    sim = SimulatedLooiTransport(accepted_handshakes={"community"}, handshake_drop_delay_s=0.02)
    robot = LooiRobot(sim, profiles=store, survival_ms=80, power_poll_ms=0)

    await robot.connect(sim.sim.device_id, sim.sim.name)
    assert robot.is_ready
    assert robot.state.handshake == "community"
    assert robot.state.firmware == "1.2.10"
    assert robot.state.sensors.floor is not None and robot.state.sensors.floor.all_floor
    assert robot.state.sensors.proximity is not None and robot.state.sensors.proximity.level == 0
    await robot.disconnect()

    saved = await store.get(sim.sim.device_id)
    assert saved is not None and saved.handshake == "community"

    # Rejecting all handshakes raises HandshakeFailedError
    sim_bad = SimulatedLooiTransport(accepted_handshakes=set(), handshake_drop_delay_s=0.02)
    robot_bad = LooiRobot(sim_bad, profiles=MemoryProfileStore(), survival_ms=80, power_poll_ms=0)
    with pytest.raises(HandshakeFailedError):
        await robot_bad.connect(sim_bad.sim.device_id)


async def test_drive_deadman_and_three_stop_frames() -> None:
    sim = SimulatedLooiTransport()
    robot = LooiRobot(
        sim,
        heartbeat_ms=15,
        deadman_ms=50,
        max_speed=0.5,
        power_poll_ms=0,
        survival_ms=80,
    )
    await robot.connect(sim.sim.device_id, sim.sim.name)
    try:
        assert robot.drive(DriveIntent(speed=1.0, turn=0.0))
        await asyncio.sleep(0.04)
        # Stop refreshing drive -> deadman expires -> 3 stop frames -> goes quiet
        await asyncio.sleep(0.14)
        history = sim.sim.drive_history
        assert any(s > 0 for s, _ in history)
        assert history[-3:] == [(0, 0), (0, 0), (0, 0)]
        count_after_quiet = len(history)
        await asyncio.sleep(0.06)
        assert len(sim.sim.drive_history) == count_after_quiet

        # Live telemetry updates state
        sim.inject_touch("left", True)
        sim.inject_cliff(False, True, True, True)
        sim.inject_proximity(120, 255)
        assert robot.state.sensors.touch.left is True
        assert robot.state.sensors.floor is not None and robot.state.sensors.floor.any_cliff
        assert (
            robot.state.sensors.proximity is not None and robot.state.sensors.proximity.level == 3
        )
    finally:
        await robot.disconnect()
