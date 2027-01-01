"""Pure clean-room LOOI BLE protocol constants, encoders, and telemetry parsers (zero I/O)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from robot_brain.schemas.hardware import (
    ButtonEvent,
    ButtonKind,
    CliffEvent,
    DockEvent,
    DriveIntent,
    ExternalPowerEvent,
    FirmwareEvent,
    FloorState,
    HandshakeAckEvent,
    PowerReading,
    ProximityEvent,
    ProximityReading,
    SequenceEchoEvent,
    TelemetryEvent,
    TofEvent,
    TouchEvent,
    UnknownEvent,
    WirelessChargingEvent,
)

_HEX4_RE = re.compile(r"^[0-9a-f]{4}$", re.IGNORECASE)
_UUID128_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)


def uuid16(short: str) -> str:
    """Expand a 16-bit Bluetooth UUID (e.g. 'FED0') to a lowercase 128-bit UUID."""
    if not _HEX4_RE.match(short):
        raise ValueError(f"Not a 16-bit UUID: {short!r}")
    return f"0000{short.lower()}-0000-1000-8000-00805f9b34fb"


def normalize_uuid(uuid: str) -> str:
    """Normalize 'FED0', '0xFED0', or full 128-bit UUID to lowercase 128-bit form."""
    cleaned = uuid.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    if _HEX4_RE.match(cleaned):
        return uuid16(cleaned)
    if _UUID128_RE.match(cleaned):
        return cleaned
    raise ValueError(f"Not a valid UUID: {uuid!r}")


class Service:
    """LOOI GATT services."""

    LOOI = uuid16("00FF")
    DEVICE_INFO = uuid16("180A")
    OTA = uuid16("8018")  # Forbidden — never touch
    UART = "6e400001-b5a3-f393-e0a9-e50e24dcff00"  # Forbidden — never write


class Char:
    """Characteristics under primary LOOI service 0x00FF."""

    DRIVE = uuid16("FED0")
    HEAD = uuid16("FED1")
    LIGHT = uuid16("FED2")
    UNKNOWN_FED3 = uuid16("FED3")
    DOCK_STATE = uuid16("FED4")
    CLIFF = uuid16("FED5")
    PROXIMITY = uuid16("FED6")
    UNKNOWN_FED7 = uuid16("FED7")
    POWER = uuid16("FED8")
    TELEMETRY = uuid16("FED9")
    CONFIG = uuid16("FEDA")
    UNKNOWN_FEDF = uuid16("FEDF")  # Forbidden — possible reset/OTA
    SEQUENCE = uuid16("FE00")  # Out of scope v1 — forbidden
    TEXT = uuid16("FEF0")


class DeviceInfoChar:
    """Characteristics under standard Device Information service 0x180A."""

    SERIAL_NUMBER = uuid16("2A29")
    MODEL_NUMBER = uuid16("2A24")
    FIRMWARE_REVISION = uuid16("2A26")
    HARDWARE_REVISION = uuid16("2A27")
    SOFTWARE_REVISION = uuid16("2A28")


ADVERTISED_NAME_PREFIXES: tuple[str, ...] = ("LOOI", "MEOW_MEOW_BOT")


def is_looi_name(name: str | None) -> bool:
    if not name:
        return False
    upper = name.upper()
    return any(upper.startswith(prefix) for prefix in ADVERTISED_NAME_PREFIXES)


# ── Byte helpers ─────────────────────────────────────────────────────────────


def clamp(value: float, lo: float, hi: float) -> float:
    if math.isnan(value):
        return lo
    return max(lo, min(hi, value))


def unit_to_int8_byte(unit: float) -> int:
    """Map [-1.0, 1.0] to signed int8 [-127, 127] with symmetric half-away-from-zero rounding."""
    scaled = clamp(unit, -1.0, 1.0) * 127.0
    mag = int(math.floor(abs(scaled) + 0.5))
    signed = -mag if scaled < 0 else mag
    return signed & 0xFF


def int8(byte: int) -> int:
    return byte - 0x100 if byte > 0x7F else byte


def to_hex(data: bytes) -> str:
    return " ".join(f"{b:02x}" for b in data)


def from_hex(text: str) -> bytes:
    cleaned = text.replace(" ", "").replace(":", "").strip()
    if len(cleaned) % 2 != 0:
        raise ValueError(f"Odd-length hex string: {text!r}")
    return bytes.fromhex(cleaned)


def text_or_hex(data: bytes) -> str:
    trimmed = data.rstrip(b"\x00")
    if trimmed and all(0x20 <= b <= 0x7E for b in trimmed):
        return trimmed.decode("ascii")
    return f"hex:{to_hex(data)}"


# ── Command encoders ─────────────────────────────────────────────────────────

DRIVE_STOP: bytes = b"\x00\x00"


def encode_drive(intent: DriveIntent | tuple[float, float]) -> bytes:
    """Encode drive intent [speed, turn] as signed int8 pair (positive turn = left)."""
    if isinstance(intent, DriveIntent):
        speed, turn = intent.speed, intent.turn
    else:
        speed, turn = intent
    return bytes((unit_to_int8_byte(speed), unit_to_int8_byte(turn)))


HEAD_SAFE_MIN = 0x1C
HEAD_SAFE_MAX = 0xD8


@dataclass(frozen=True)
class HeadCalibration:
    """Per-robot head pitch endpoints inside safe range [0x1C, 0xD8]."""

    up: int = HEAD_SAFE_MIN
    down: int = HEAD_SAFE_MAX

    def __post_init__(self) -> None:
        if not (HEAD_SAFE_MIN <= self.up < self.down <= HEAD_SAFE_MAX):
            raise ValueError(
                f"Head calibration must satisfy 0x1c <= up < down <= 0xd8, "
                f"got up={self.up:#x}, down={self.down:#x}"
            )


DEFAULT_HEAD_CALIBRATION = HeadCalibration()


def encode_head(position: float, calibration: HeadCalibration = DEFAULT_HEAD_CALIBRATION) -> bytes:
    """Map normalized head position [0.0 (up), 1.0 (down)] to a 1-byte FED1 payload."""
    pos = clamp(position, 0.0, 1.0)
    raw = round(calibration.up + pos * (calibration.down - calibration.up))
    return bytes((int(clamp(raw, HEAD_SAFE_MIN, HEAD_SAFE_MAX)),))


def encode_head_raw(byte: int) -> bytes:
    return bytes((int(clamp(byte, HEAD_SAFE_MIN, HEAD_SAFE_MAX)),))


def decode_head(byte: int, calibration: HeadCalibration = DEFAULT_HEAD_CALIBRATION) -> float:
    return clamp((byte - calibration.up) / (calibration.down - calibration.up), 0.0, 1.0)


LightFormat = Literal["twoByte", "oneByte"]


def encode_light(on: bool, fmt: LightFormat = "twoByte") -> bytes:
    v = 0x01 if on else 0x00
    return bytes((v, v)) if fmt == "twoByte" else bytes((v,))


CONFIG_HELLO: bytes = b"\x01"
CONFIG_HANDSHAKE_CONFIRM: bytes = b"\x81\x01"


def encode_wireless_charging(on: bool) -> bytes:
    return b"\x03" if on else b"\x04"


def encode_time_sync(dt: datetime) -> bytes:
    """Encode 20-byte local clock sync command for FEF0."""
    text = (
        f"A{dt.year:04d} {dt.month:02d} {dt.day:02d} {dt.hour:02d} {dt.minute:02d} {dt.second:02d}"
    )
    return text.encode("ascii")


TEXT_LOG_STATUS: bytes = b"B"
LOG_READ_MAX = 128


def encode_log_read(offset: int, length: int) -> bytes:
    if offset < 0:
        raise ValueError(f"Log offset must be >= 0, got {offset}")
    if not (1 <= length <= LOG_READ_MAX):
        raise ValueError(f"Log read length must be 1..{LOG_READ_MAX}, got {length}")
    return f"C0,{offset},{length}".encode("ascii")


# ── Telemetry parsers (pure, never raise) ────────────────────────────────────


def parse_telemetry(data: bytes) -> TelemetryEvent:
    """Parse one FED9 multiplexed notification. Never throws; keeps unknown packets."""
    raw_hex = to_hex(data)
    unknown = UnknownEvent(raw_hex=raw_hex)
    if not data:
        return unknown

    tag = data[0]
    n = len(data)

    if tag == 0x01:
        if n < 5:
            return unknown
        return CliffEvent(
            raw_hex=raw_hex,
            floor=FloorState(
                front_left=data[1] != 0,
                front_right=data[2] != 0,
                rear_left=data[3] != 0,
                rear_right=data[4] != 0,
            ),
        )
    if tag == 0x02:
        if n < 3:
            return unknown
        return ProximityEvent(
            raw_hex=raw_hex,
            proximity=ProximityReading(left=data[1], right=data[2]),
        )
    if tag == 0x05:
        return DockEvent(raw_hex=raw_hex, docked=True)
    if tag == 0x06:
        return DockEvent(raw_hex=raw_hex, docked=False)
    if tag == 0x07:
        if n < 2:
            return unknown
        return SequenceEchoEvent(raw_hex=raw_hex, sequence_id=data[1])
    if tag in (0x09, 0x0A):
        if n < 2:
            return unknown
        return TouchEvent(
            raw_hex=raw_hex,
            side="left" if tag == 0x09 else "right",
            pressed=data[1] != 0,
        )
    if tag == 0x0B:
        if n < 2:
            return unknown
        return ExternalPowerEvent(raw_hex=raw_hex, connected=data[1] != 0)
    if tag == 0x0E:
        if n < 3:
            return unknown
        mm = data[1] | (data[2] << 8)
        return TofEvent(raw_hex=raw_hex, distance_mm=None if mm == 0xFFFF else mm)
    if tag == 0x0F:
        if n < 4:
            return unknown
        return FirmwareEvent(
            raw_hex=raw_hex,
            major=data[1],
            minor=data[2],
            patch=data[3],
            version=f"{data[1]}.{data[2]}.{data[3]}",
        )
    if tag == 0x11:
        if n < 2:
            return unknown
        return WirelessChargingEvent(raw_hex=raw_hex, on=data[1] != 0)
    if tag == 0x12:
        if n < 3:
            return unknown
        code = data[2]
        kind: ButtonKind = (
            "click" if code == 0x01 else ("long_press" if code == 0x02 else "double_click")
        )
        return ButtonEvent(raw_hex=raw_hex, kind=kind, code=code)
    if tag == 0x81:
        if n == 2 and data[1] == 0x01:
            return HandshakeAckEvent(raw_hex=raw_hex)
        return unknown
    return unknown


def parse_power(data: bytes) -> PowerReading | None:
    if len(data) != 2 or data[0] > 100:
        return None
    return PowerReading(percent=data[0], external_power=data[1] == 0x01)


def parse_text_reply(data: bytes) -> str | None:
    if not data or data[0] != 0x59:  # ASCII 'Y'
        return None
    return data[1:].decode("ascii", errors="replace")


@dataclass(frozen=True)
class LogStatus:
    fields: list[int]
    size_bytes: int


def parse_log_status(body: str) -> LogStatus | None:
    parts = [p.strip() for p in body.split(",")]
    if len(parts) < 4:
        return None
    try:
        fields = [int(p) for p in parts]
    except ValueError:
        return None
    return LogStatus(fields=fields, size_bytes=fields[3])


def proximity_level(reading: ProximityReading | None) -> Literal[0, 1, 2, 3] | None:
    return None if reading is None else reading.level


def describe_proximity(reading: ProximityReading | None) -> str | None:
    lvl = proximity_level(reading)
    if lvl is None:
        return None
    return "clear" if lvl == 0 else f"near {'●' * lvl}{'○' * (3 - lvl)}"
