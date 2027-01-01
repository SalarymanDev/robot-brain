"""In-memory SimulatedLooiTransport for hardware-free dev, --sim mode, and CI tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from robot_brain.looi.handshake import HandshakeVariantId
from robot_brain.looi.protocol import (
    Char,
    DeviceInfoChar,
    int8,
    normalize_uuid,
)
from robot_brain.looi.transport import (
    BleTransport,
    DataCallback,
    DisconnectCallback,
    Peripheral,
    Unsubscribe,
)


@dataclass
class SimulatedLooiState:
    device_id: str = "sim-looi-001"
    name: str = "LOOI Robot (Sim)"
    firmware: tuple[int, int, int] = (1, 2, 10)
    battery_percent: int = 86
    external_power: bool = False
    head_byte: int = 0x70
    light_on: bool = False
    wireless_charging: bool = False
    floor: tuple[bool, bool, bool, bool] = (True, True, True, True)
    proximity: tuple[int, int] = (255, 255)
    docked: bool = True
    drive_history: list[tuple[int, int]] = field(default_factory=list)
    writes: list[tuple[str, str, bytes, bool]] = field(default_factory=list)


class SimulatedLooiTransport(BleTransport):
    """Simulates LOOI ESP32 BLE behavior including handshakes, telemetry, and drive log."""

    def __init__(
        self,
        *,
        accepted_handshakes: set[HandshakeVariantId] | None = None,
        handshake_drop_delay_s: float = 0.05,
        state: SimulatedLooiState | None = None,
    ) -> None:
        self.sim = state or SimulatedLooiState()
        self._accepted: set[HandshakeVariantId] = (
            accepted_handshakes if accepted_handshakes is not None else {"timeSync", "community"}
        )
        self._drop_delay_s = handshake_drop_delay_s
        self._connected = False
        self._handshaked = False
        self._seen_time_sync = False
        self._seen_community_hello = False
        self._subs: dict[str, list[DataCallback]] = {}
        self._disc_cbs: list[DisconnectCallback] = []
        self._drop_task: asyncio.Task[None] | None = None

    async def scan(self, timeout_s: float = 5.0) -> AsyncIterator[Peripheral]:
        await asyncio.sleep(0)
        yield Peripheral(id=self.sim.device_id, name=self.sim.name, rssi=-48)

    async def connect(self, device_id: str) -> None:
        self._connected = True
        self._handshaked = False
        self._seen_time_sync = False
        self._seen_community_hello = False
        self._subs.clear()

    async def disconnect(self) -> None:
        self._cancel_drop()
        self._connected = False
        self._subs.clear()

    async def read(self, service: str, char: str) -> bytes:
        self._require_connected()
        c = normalize_uuid(char)
        if c == Char.CLIFF:
            return bytes(1 if f else 0 for f in self.sim.floor)
        if c == Char.PROXIMITY:
            return bytes(self.sim.proximity)
        if c == Char.POWER:
            return bytes((self.sim.battery_percent, 1 if self.sim.external_power else 0))
        if c == Char.HEAD:
            return bytes((self.sim.head_byte,))
        if c == Char.DOCK_STATE:
            return b"\x01" if self.sim.docked else b"\x00"
        if c == DeviceInfoChar.MODEL_NUMBER:
            return b"Espressif"
        if c == DeviceInfoChar.SERIAL_NUMBER:
            return b"SIM000000001"
        if c == DeviceInfoChar.FIRMWARE_REVISION:
            return b"1.0"
        return b""

    async def write(self, service: str, char: str, data: bytes, with_response: bool) -> None:
        self._require_connected()
        s = normalize_uuid(service)
        c = normalize_uuid(char)
        self.sim.writes.append((s, c, bytes(data), with_response))

        if c == Char.DRIVE:
            if len(data) == 2 and not with_response:
                self.sim.drive_history.append((int8(data[0]), int8(data[1])))
            return

        if c == Char.HEAD and data:
            self.sim.head_byte = data[0]
            self._notify(Char.HEAD, bytes((self.sim.head_byte,)))
            return

        if c == Char.LIGHT and data:
            self.sim.light_on = data[0] != 0
            return

        if c == Char.TEXT:
            if data.startswith(b"A"):
                self._seen_time_sync = True
                self._notify(Char.TEXT, b"YOK")
            elif data == b"B":
                self._notify(Char.TEXT, b"Y1,0,0,1024,0,0,1,0,0")
            elif data.startswith(b"C0,"):
                self._notify(Char.TEXT, b"Ysim-log-line")
            return

        if c == Char.CONFIG:
            if data == b"\x01":
                self._seen_community_hello = True
                if "community" not in self._accepted:
                    self._schedule_drop("community handshake rejected")
                else:
                    maj, minor, pat = self.sim.firmware
                    self._notify(Char.TELEMETRY, bytes((0x0F, maj, minor, pat)))
            elif data == b"\x03":
                self.sim.wireless_charging = True
                self._notify(Char.TELEMETRY, b"\x11\x01\x00")
                if self._seen_community_hello and "community" in self._accepted:
                    self._handshaked = True
                    maj, minor, pat = self.sim.firmware
                    self._notify(Char.TELEMETRY, bytes((0x0F, maj, minor, pat)))
            elif data == b"\x04":
                self.sim.wireless_charging = False
                self._notify(Char.TELEMETRY, b"\x11\x00\x00")
            elif data == b"\x81\x01":
                if "timeSync" in self._accepted and self._seen_time_sync:
                    self._handshaked = True
                    self._notify(Char.TELEMETRY, b"\x81\x01")
                else:
                    self._schedule_drop("timeSync handshake rejected")

    async def subscribe(self, service: str, char: str, on_data: DataCallback) -> Unsubscribe:
        self._require_connected()
        c = normalize_uuid(char)
        self._subs.setdefault(c, []).append(on_data)

        def _unsub() -> None:
            lst = self._subs.get(c, [])
            if on_data in lst:
                lst.remove(on_data)

        return _unsub

    def on_disconnect(self, cb: DisconnectCallback) -> Unsubscribe:
        self._disc_cbs.append(cb)
        return lambda: self._disc_cbs.remove(cb) if cb in self._disc_cbs else None

    # ── Programmable sensor injection for tests & --sim mode ─────────────────

    def inject_cliff(self, fl: bool, fr: bool, rl: bool, rr: bool) -> None:
        self.sim.floor = (fl, fr, rl, rr)
        payload = bytes((0x01, int(fl), int(fr), int(rl), int(rr)))
        self._notify(Char.TELEMETRY, payload)

    def inject_proximity(self, left: int, right: int) -> None:
        self.sim.proximity = (left, right)
        self._notify(Char.TELEMETRY, bytes((0x02, left, right)))

    def inject_touch(self, side: str, pressed: bool) -> None:
        tag = 0x09 if side == "left" else 0x0A
        self._notify(Char.TELEMETRY, bytes((tag, 1 if pressed else 0)))

    def inject_dock(self, docked: bool) -> None:
        self.sim.docked = docked
        self._notify(Char.TELEMETRY, bytes((0x05 if docked else 0x06,)))

    def inject_external_power(self, connected: bool, battery_percent: int | None = None) -> None:
        self.sim.external_power = connected
        if battery_percent is not None:
            self.sim.battery_percent = battery_percent
        self._notify(Char.TELEMETRY, bytes((0x0B, 1 if connected else 0)))
        self._notify(Char.POWER, bytes((self.sim.battery_percent, 1 if connected else 0)))

    def inject_raw_telemetry(self, payload: bytes) -> None:
        self._notify(Char.TELEMETRY, payload)

    def force_drop(self, reason: str = "simulated drop") -> None:
        self._connected = False
        for cb in list(self._disc_cbs):
            cb(reason)

    def _notify(self, char: str, payload: bytes) -> None:
        for cb in list(self._subs.get(normalize_uuid(char), [])):
            cb(payload)

    def _schedule_drop(self, reason: str) -> None:
        self._cancel_drop()

        async def _drop() -> None:
            await asyncio.sleep(self._drop_delay_s)
            if self._connected and not self._handshaked:
                self.force_drop(reason)

        self._drop_task = asyncio.create_task(_drop())

    def _cancel_drop(self) -> None:
        if self._drop_task is not None:
            self._drop_task.cancel()
            self._drop_task = None

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("SimulatedLooiTransport is not connected")
