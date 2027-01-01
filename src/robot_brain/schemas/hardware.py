"""Hardware, BLE telemetry, and brainstem reflex schemas."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator


class DriveIntent(BaseModel):
    """Normalized drive command (-1..1). Positive turn turns left, matching LOOI FED0."""

    speed: float = Field(default=0.0, ge=-1.0, le=1.0)
    turn: float = Field(default=0.0, ge=-1.0, le=1.0)


class FloorState(BaseModel):
    """Four-corner cliff sensors. True means floor detected; False means cliff/lifted."""

    front_left: bool
    front_right: bool
    rear_left: bool
    rear_right: bool

    @property
    def all_floor(self) -> bool:
        return self.front_left and self.front_right and self.rear_left and self.rear_right

    @property
    def any_cliff(self) -> bool:
        return not self.all_floor


class ProximityReading(BaseModel):
    """Front IR proximity channels (0..255). 255 = clear; lower = closer (~3-4 cm)."""

    left: int = Field(ge=0, le=255)
    right: int = Field(ge=0, le=255)

    @property
    def nearest(self) -> int:
        return min(self.left, self.right)

    @property
    def level(self) -> Literal[0, 1, 2, 3]:
        n = self.nearest
        if n >= 250:
            return 0
        if n >= 190:
            return 1
        if n >= 140:
            return 2
        return 3


class TouchState(BaseModel):
    """Left and right capacitive side-touch sensors."""

    left: bool = False
    right: bool = False

    @property
    def any_pressed(self) -> bool:
        return self.left or self.right

    @property
    def both_pressed(self) -> bool:
        return self.left and self.right


class PowerReading(BaseModel):
    """Battery percentage and external USB power state (FED8)."""

    percent: int = Field(ge=0, le=100)
    external_power: bool


ButtonKind = Literal["click", "long_press", "double_click"]


class RobotSensorState(BaseModel):
    """Aggregated physical sensor snapshot from the LOOI base."""

    floor: FloorState | None = None
    proximity: ProximityReading | None = None
    tof_mm: int | None = None
    touch: TouchState = Field(default_factory=TouchState)
    docked: bool | None = None
    last_button: ButtonKind | None = None
    external_power: bool | None = None
    battery_percent: int | None = Field(default=None, ge=0, le=100)
    head_position: float | None = Field(default=None, ge=0.0, le=1.0)


class _TelemetryBase(BaseModel):
    raw_hex: str = Field(description="Exact raw BLE notification bytes as lowercase hex")

    @field_validator("raw_hex")
    @classmethod
    def _normalize_hex(cls, value: str) -> str:
        return value.strip().lower()


class CliffEvent(_TelemetryBase):
    type: Literal["cliff"] = "cliff"
    floor: FloorState


class ProximityEvent(_TelemetryBase):
    type: Literal["proximity"] = "proximity"
    proximity: ProximityReading


class DockEvent(_TelemetryBase):
    type: Literal["dock"] = "dock"
    docked: bool


class SequenceEchoEvent(_TelemetryBase):
    type: Literal["sequence_echo"] = "sequence_echo"
    sequence_id: int = Field(ge=0, le=255)


class TouchEvent(_TelemetryBase):
    type: Literal["touch"] = "touch"
    side: Literal["left", "right"]
    pressed: bool


class ExternalPowerEvent(_TelemetryBase):
    type: Literal["external_power"] = "external_power"
    connected: bool


class TofEvent(_TelemetryBase):
    type: Literal["tof"] = "tof"
    distance_mm: int | None = Field(default=None, ge=0)


class FirmwareEvent(_TelemetryBase):
    type: Literal["firmware"] = "firmware"
    major: int = Field(ge=0, le=255)
    minor: int = Field(ge=0, le=255)
    patch: int = Field(ge=0, le=255)
    version: str


class WirelessChargingEvent(_TelemetryBase):
    type: Literal["wireless_charging"] = "wireless_charging"
    on: bool


class ButtonEvent(_TelemetryBase):
    type: Literal["button"] = "button"
    kind: ButtonKind
    code: int = Field(ge=0, le=255)


class HandshakeAckEvent(_TelemetryBase):
    type: Literal["handshake_ack"] = "handshake_ack"


class UnknownEvent(_TelemetryBase):
    type: Literal["unknown"] = "unknown"


TelemetryEvent = Annotated[
    CliffEvent
    | ProximityEvent
    | DockEvent
    | SequenceEchoEvent
    | TouchEvent
    | ExternalPowerEvent
    | TofEvent
    | FirmwareEvent
    | WirelessChargingEvent
    | ButtonEvent
    | HandshakeAckEvent
    | UnknownEvent,
    Field(discriminator="type"),
]


class ReflexEvent(BaseModel):
    """High-priority deterministic event emitted upward by the Brainstem."""

    kind: Literal["cliff_stop", "proximity_brake", "pickup_lock", "startle_jolt"]
    severity: float = Field(ge=0.0, le=1.0)
    ts_ms: int = Field(ge=0)
    detail: str = ""
