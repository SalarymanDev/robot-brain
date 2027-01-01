"""Declarative LOOI BLE handshake variants (timeSync B and community A fallback)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from robot_brain.looi.protocol import (
    CONFIG_HANDSHAKE_CONFIRM,
    CONFIG_HELLO,
    DRIVE_STOP,
    Char,
    DeviceInfoChar,
    Service,
    encode_time_sync,
    encode_wireless_charging,
)

HandshakeVariantId = Literal["timeSync", "community"]


@dataclass(frozen=True)
class ReadStep:
    service: str
    char: str
    optional: bool = False


@dataclass(frozen=True)
class SubscribeStep:
    service: str
    char: str


@dataclass(frozen=True)
class WriteStep:
    service: str
    char: str
    data: bytes | Callable[[datetime], bytes]
    with_response: bool


@dataclass(frozen=True)
class DelayStep:
    ms: int


HandshakeStep = ReadStep | SubscribeStep | WriteStep | DelayStep


@dataclass(frozen=True)
class HandshakeVariant:
    id: HandshakeVariantId
    description: str
    steps: tuple[HandshakeStep, ...]


TIME_SYNC_HANDSHAKE = HandshakeVariant(
    id="timeSync",
    description="Official-app sequence: subscribe FED9, FEDA 03, FEF0 clock sync, FEDA 81 01",
    steps=(
        SubscribeStep(Service.LOOI, Char.TELEMETRY),
        WriteStep(Service.LOOI, Char.CONFIG, encode_wireless_charging(True), with_response=True),
        WriteStep(Service.LOOI, Char.TEXT, encode_time_sync, with_response=True),
        WriteStep(Service.LOOI, Char.CONFIG, CONFIG_HANDSHAKE_CONFIRM, with_response=True),
    ),
)

COMMUNITY_HANDSHAKE = HandshakeVariant(
    id="community",
    description="Community sequence: FEDA 01, subscribe FED5/FED9, FEDA 03, FED0 stop",
    steps=(
        ReadStep(Service.DEVICE_INFO, DeviceInfoChar.SERIAL_NUMBER, optional=True),
        WriteStep(Service.LOOI, Char.CONFIG, CONFIG_HELLO, with_response=True),
        DelayStep(100),
        SubscribeStep(Service.LOOI, Char.CLIFF),
        SubscribeStep(Service.LOOI, Char.TELEMETRY),
        DelayStep(300),
        WriteStep(Service.LOOI, Char.CONFIG, encode_wireless_charging(True), with_response=True),
        WriteStep(Service.LOOI, Char.DRIVE, DRIVE_STOP, with_response=False),
    ),
)

HANDSHAKE_VARIANTS: dict[HandshakeVariantId, HandshakeVariant] = {
    "timeSync": TIME_SYNC_HANDSHAKE,
    "community": COMMUNITY_HANDSHAKE,
}

DEFAULT_HANDSHAKE_ORDER: tuple[HandshakeVariantId, ...] = ("timeSync", "community")


def resolve_step_data(step: WriteStep, now: datetime) -> bytes:
    return step.data(now) if callable(step.data) else step.data
