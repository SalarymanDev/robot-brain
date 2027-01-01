"""Platform-independent LOOI robot controller with handshake fallback, heartbeat & deadman."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from robot_brain.looi.handshake import (
    DEFAULT_HANDSHAKE_ORDER,
    HANDSHAKE_VARIANTS,
    DelayStep,
    HandshakeStep,
    HandshakeVariant,
    HandshakeVariantId,
    ReadStep,
    SubscribeStep,
    WriteStep,
    resolve_step_data,
)
from robot_brain.looi.profiles import DeviceProfile, MemoryProfileStore, ProfileStore
from robot_brain.looi.protocol import (
    TEXT_LOG_STATUS,
    Char,
    DeviceInfoChar,
    LightFormat,
    LogStatus,
    Service,
    clamp,
    decode_head,
    encode_drive,
    encode_head,
    encode_head_raw,
    encode_light,
    encode_log_read,
    encode_wireless_charging,
    is_looi_name,
    parse_log_status,
    parse_power,
    parse_telemetry,
    parse_text_reply,
    text_or_hex,
)
from robot_brain.looi.queue import AsyncOpQueue
from robot_brain.looi.transport import BleTransport, GuardedTransport, Peripheral, Unsubscribe
from robot_brain.schemas.hardware import (
    ButtonEvent,
    CliffEvent,
    DockEvent,
    DriveIntent,
    ExternalPowerEvent,
    FirmwareEvent,
    PowerReading,
    ProximityEvent,
    RobotSensorState,
    TelemetryEvent,
    TofEvent,
    TouchEvent,
    WirelessChargingEvent,
)

ConnectionState = Literal["idle", "connecting", "handshaking", "ready", "disconnected"]
STOP_FRAMES = 3


class HandshakeFailedError(RuntimeError):
    def __init__(self, tried: tuple[HandshakeVariantId, ...]) -> None:
        self.tried = tried
        super().__init__(f"No handshake variant kept the link up (tried: {', '.join(tried)})")


class NotReadyError(RuntimeError):
    def __init__(self, action: str) -> None:
        super().__init__(f"Cannot {action}: robot is not connected")


@dataclass
class RobotState:
    connection: ConnectionState = "idle"
    device_id: str | None = None
    name: str | None = None
    handshake: HandshakeVariantId | None = None
    firmware: str | None = None
    power: PowerReading | None = None
    head: float | None = None
    light: bool | None = None
    wireless_charging: bool | None = None
    sensors: RobotSensorState = field(default_factory=RobotSensorState)
    drive: DriveIntent = field(default_factory=DriveIntent)
    max_speed: float = 0.6


class LooiRobot:
    """High-level LOOI BLE controller enforcing safety allowlist, heartbeat, and deadman."""

    def __init__(
        self,
        transport: BleTransport,
        *,
        profiles: ProfileStore | None = None,
        handshake_order: tuple[HandshakeVariantId, ...] = DEFAULT_HANDSHAKE_ORDER,
        heartbeat_ms: int = 30,
        deadman_ms: int = 300,
        max_speed: float = 0.6,
        power_poll_ms: int = 5000,
        survival_ms: int = 5000,
        text_timeout_ms: int = 2000,
        now: Callable[[], datetime] = datetime.now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._t: BleTransport = GuardedTransport(transport)
        self._profiles: ProfileStore = profiles or MemoryProfileStore()
        self._handshake_order = handshake_order
        self._heartbeat_s = heartbeat_ms / 1000.0
        self._deadman_s = deadman_ms / 1000.0
        self._power_poll_s = power_poll_ms / 1000.0
        self._survival_s = survival_ms / 1000.0
        self._text_timeout_s = text_timeout_ms / 1000.0
        self._now = now
        self._monotonic = monotonic

        self._queue = AsyncOpQueue()
        self._profile = DeviceProfile()
        self._state = RobotState(max_speed=abs(clamp(max_speed, 0.0, 1.0)))

        self._subscribed: set[str] = set()
        self._unsubs: list[Unsubscribe] = []
        self._off_disconnect: Unsubscribe | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._power_task: asyncio.Task[None] | None = None

        self._intent = DriveIntent()
        self._intent_at = float("-inf")
        self._stop_frames_left = 0
        self._text_waiter: asyncio.Future[str] | None = None

        self._state_listeners: list[Callable[[RobotState], None]] = []
        self._telemetry_listeners: list[Callable[[TelemetryEvent], None]] = []
        self._disconnect_listeners: list[Callable[[str, bool], None]] = []
        self._log_listeners: list[Callable[[str], None]] = []

    @property
    def state(self) -> RobotState:
        return self._state

    @property
    def is_ready(self) -> bool:
        return self._state.connection == "ready"

    @property
    def device_profile(self) -> DeviceProfile:
        return self._profile

    def on_state(self, cb: Callable[[RobotState], None]) -> Unsubscribe:
        self._state_listeners.append(cb)
        return lambda: self._state_listeners.remove(cb) if cb in self._state_listeners else None

    def on_telemetry(self, cb: Callable[[TelemetryEvent], None]) -> Unsubscribe:
        self._telemetry_listeners.append(cb)
        return lambda: (
            self._telemetry_listeners.remove(cb) if cb in self._telemetry_listeners else None
        )

    def on_disconnect(self, cb: Callable[[str, bool], None]) -> Unsubscribe:
        self._disconnect_listeners.append(cb)
        return lambda: (
            self._disconnect_listeners.remove(cb) if cb in self._disconnect_listeners else None
        )

    def on_log(self, cb: Callable[[str], None]) -> Unsubscribe:
        self._log_listeners.append(cb)
        return lambda: self._log_listeners.remove(cb) if cb in self._log_listeners else None

    async def scan(self, timeout_s: float = 5.0) -> AsyncIterator[Peripheral]:
        async for p in self._t.scan(timeout_s=timeout_s):
            if is_looi_name(p.name):
                yield p

    async def connect(self, device_id: str, name: str | None = None) -> None:
        if self._state.connection in ("connecting", "handshaking", "ready"):
            raise RuntimeError(f"Already {self._state.connection}")
        self._profile = (await self._profiles.get(device_id)) or DeviceProfile()
        remembered = self._profile.handshake
        if remembered is not None:
            order: tuple[HandshakeVariantId, ...] = (
                remembered,
                *(v for v in self._handshake_order if v != remembered),
            )
        else:
            order = self._handshake_order

        self._state.device_id = device_id
        self._state.name = name or self._profile.name
        self._state.handshake = None
        self._state.firmware = self._profile.firmware
        self._state.sensors = RobotSensorState()
        self._emit_state()

        for variant_id in order:
            variant = HANDSHAKE_VARIANTS[variant_id]
            self._state.connection = "connecting"
            self._emit_state()
            try:
                await self._t.connect(device_id)
            except Exception:
                self._state.connection = "disconnected"
                self._emit_state()
                raise

            self._state.connection = "handshaking"
            self._emit_state()
            self._log(f"handshake: trying {variant_id}")
            if await self._try_handshake(variant):
                await self._on_ready(variant_id)
                return
            self._log(f"handshake: {variant_id} failed")
            await self._teardown_link(disconnect_transport=True)

        self._state.connection = "disconnected"
        self._emit_state()
        raise HandshakeFailedError(order)

    async def disconnect(self) -> None:
        if self._state.connection in ("idle", "disconnected"):
            return
        was_ready = self.is_ready
        self._intent = DriveIntent()
        await self._stop_timers()
        if was_ready:
            with contextlib.suppress(Exception):
                await self._queue.run(
                    lambda: self._t.write(
                        Service.LOOI, Char.DRIVE, encode_drive(DriveIntent()), False
                    )
                )
        await self._teardown_link(disconnect_transport=True)
        self._state.connection = "disconnected"
        self._state.drive = DriveIntent()
        self._emit_state()
        for cb in list(self._disconnect_listeners):
            cb("requested", True)

    # ── Commands ─────────────────────────────────────────────────────────────

    def drive(self, intent: DriveIntent) -> bool:
        """Set drive intent scaled by max_speed; must be refreshed within deadman_ms."""
        if not self.is_ready:
            return False
        cap = self._state.max_speed
        self._intent = DriveIntent(
            speed=clamp(intent.speed, -1.0, 1.0) * cap,
            turn=clamp(intent.turn, -1.0, 1.0) * cap,
        )
        self._intent_at = self._monotonic()
        return True

    def stop(self) -> None:
        self._intent = DriveIntent()
        self._intent_at = self._monotonic()

    def set_max_speed(self, value: float) -> None:
        self._state.max_speed = abs(clamp(value, 0.0, 1.0))
        self._emit_state()

    async def set_head(self, position: float) -> None:
        calib = self._profile.head_calibration()
        data = encode_head(position, calib)
        await self._write_ready("move the head", Char.HEAD, data, with_response=True)
        pos = decode_head(data[0], calib)
        self._state.head = pos
        self._state.sensors.head_position = pos
        self._emit_state()

    async def set_head_raw(self, byte: int) -> int:
        data = encode_head_raw(byte)
        await self._write_ready("move the head", Char.HEAD, data, with_response=True)
        return data[0]

    async def set_light(self, on: bool, fmt: LightFormat | None = None) -> None:
        light_fmt: LightFormat = fmt or self._profile.light_format or "twoByte"
        await self._write_ready(
            "set the light", Char.LIGHT, encode_light(on, light_fmt), with_response=True
        )
        self._state.light = on
        self._emit_state()

    async def set_wireless_charging(self, on: bool) -> None:
        await self._write_ready(
            "set wireless charging",
            Char.CONFIG,
            encode_wireless_charging(on),
            with_response=True,
        )

    async def read_head(self) -> tuple[int, float] | None:
        self._require_ready("read head")
        data = await self._queue.run(lambda: self._t.read(Service.LOOI, Char.HEAD))
        if not data:
            return None
        calib = self._profile.head_calibration()
        pos = decode_head(data[0], calib)
        self._state.head = pos
        self._state.sensors.head_position = pos
        self._emit_state()
        return data[0], pos

    async def read_power(self) -> PowerReading | None:
        self._require_ready("read power")
        data = await self._queue.run(lambda: self._t.read(Service.LOOI, Char.POWER))
        power = parse_power(data)
        if power is not None:
            self._state.power = power
            self._state.sensors.battery_percent = power.percent
            self._state.sensors.external_power = power.external_power
            self._emit_state()
        return power

    async def read_device_info(self) -> dict[str, str]:
        self._require_ready("read device info")
        info: dict[str, str] = {}
        mapping = {
            "serial_number": DeviceInfoChar.SERIAL_NUMBER,
            "model_number": DeviceInfoChar.MODEL_NUMBER,
            "firmware_revision": DeviceInfoChar.FIRMWARE_REVISION,
            "hardware_revision": DeviceInfoChar.HARDWARE_REVISION,
            "software_revision": DeviceInfoChar.SOFTWARE_REVISION,
        }
        for key, char in mapping.items():
            try:

                async def _read_info(c: str = char) -> bytes:
                    return await self._t.read(Service.DEVICE_INFO, c)

                raw = await self._queue.run(_read_info)
                info[key] = text_or_hex(raw)
            except Exception:
                pass
        return info

    async def read_log_status(self) -> LogStatus | None:
        return parse_log_status(await self._text_command(TEXT_LOG_STATUS))

    async def read_log(self, offset: int, length: int) -> str:
        return await self._text_command(encode_log_read(offset, length))

    async def update_profile(self, **patch: object) -> None:
        merged = self._profile.model_dump()
        merged.update(patch)
        self._profile = DeviceProfile.model_validate(merged)
        if self._state.device_id is not None:
            await self._profiles.set(self._state.device_id, self._profile)

    # ── Handshake ────────────────────────────────────────────────────────────

    async def _try_handshake(self, variant: HandshakeVariant) -> bool:
        loop = asyncio.get_running_loop()
        outcome: asyncio.Future[Literal["dropped", "ack", "survived"]] = loop.create_future()
        dropped = False

        def set_outcome(val: Literal["dropped", "ack", "survived"]) -> None:
            if not outcome.done():
                outcome.set_result(val)

        def on_drop(reason: str | None) -> None:
            nonlocal dropped
            dropped = True
            self._log(f"link dropped during handshake: {reason or 'unknown'}")
            set_outcome("dropped")

        cleanups: list[Unsubscribe] = [self._t.on_disconnect(on_drop)]
        if variant.id == "timeSync":
            cleanups.append(
                self.on_telemetry(
                    lambda ev: set_outcome("ack") if ev.type == "handshake_ack" else None
                )
            )

        try:
            for step in variant.steps:
                if dropped:
                    break
                await self._exec_step(step)
            if not outcome.done():
                try:
                    result = await asyncio.wait_for(outcome, timeout=self._survival_s)
                except TimeoutError:
                    result = "survived"
            else:
                result = outcome.result()
            self._log(f"handshake {variant.id}: {result}")
            return result != "dropped"
        except Exception as exc:
            self._log(f"handshake {variant.id} step failed: {exc}")
            return False
        finally:
            for cleanup in cleanups:
                cleanup()

    async def _exec_step(self, step: HandshakeStep) -> None:
        if isinstance(step, ReadStep):
            try:
                await self._queue.run(lambda: self._t.read(step.service, step.char))
            except Exception:
                if not step.optional:
                    raise
        elif isinstance(step, SubscribeStep):
            await self._subscribe(step.service, step.char)
        elif isinstance(step, WriteStep):
            payload = resolve_step_data(step, self._now())
            await self._queue.run(
                lambda: self._t.write(step.service, step.char, payload, step.with_response)
            )
        elif isinstance(step, DelayStep):
            await asyncio.sleep(step.ms / 1000.0)

    async def _on_ready(self, variant_id: HandshakeVariantId) -> None:
        for char in (Char.TELEMETRY, Char.HEAD, Char.POWER, Char.TEXT):
            try:
                await self._subscribe(Service.LOOI, char)
            except Exception as exc:
                self._log(f"subscribe {char} failed: {exc}")

        def _handle_drop(reason: str | None) -> None:
            asyncio.create_task(self._on_link_lost(reason or "link lost"))

        self._off_disconnect = self._t.on_disconnect(_handle_drop)
        self._state.connection = "ready"
        self._state.handshake = variant_id
        self._emit_state()

        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        if self._power_poll_s > 0:
            self._power_task = asyncio.create_task(self._power_poll_loop())

        for fn in (self.read_power, self.read_head):
            try:
                await fn()
            except Exception as exc:
                self._log(f"initial read failed: {exc}")
        await self._read_sensor_snapshot()

        patch: dict[str, object] = {
            "handshake": variant_id,
            "last_connected_at": self._now().isoformat(),
        }
        if self._state.name:
            patch["name"] = self._state.name
        await self.update_profile(**patch)

    async def _read_sensor_snapshot(self) -> None:
        """Seed initial cliff (FED5) and front proximity (FED6) state on connect."""
        for char, tag in ((Char.CLIFF, 0x01), (Char.PROXIMITY, 0x02)):
            try:

                async def _read_snap(c: str = char) -> bytes:
                    return await self._t.read(Service.LOOI, c)

                raw = await self._queue.run(_read_snap)
                self._apply_telemetry(parse_telemetry(bytes((tag,)) + raw))
            except Exception as exc:
                self._log(f"sensor snapshot {char} failed: {exc}")

    # ── Heartbeat & Power Polling ────────────────────────────────────────────

    async def _heartbeat_loop(self) -> None:
        try:
            while self.is_ready:
                await asyncio.sleep(self._heartbeat_s)
                await self._heartbeat_tick()
        except asyncio.CancelledError:
            return

    async def _heartbeat_tick(self) -> None:
        if not self.is_ready or self._queue.pending > 0:
            return
        fresh = (self._monotonic() - self._intent_at) <= self._deadman_s
        target = self._intent if fresh else DriveIntent()
        moving = target.speed != 0.0 or target.turn != 0.0
        if moving:
            self._stop_frames_left = STOP_FRAMES
        elif self._stop_frames_left > 0:
            self._stop_frames_left -= 1
        else:
            return

        if target != self._state.drive:
            self._state.drive = target
            self._emit_state()
        try:
            await self._queue.run(
                lambda: self._t.write(Service.LOOI, Char.DRIVE, encode_drive(target), False)
            )
        except Exception as exc:
            self._log(f"drive write failed: {exc}")

    async def _power_poll_loop(self) -> None:
        try:
            while self.is_ready:
                await asyncio.sleep(self._power_poll_s)
                with contextlib.suppress(Exception):
                    await self.read_power()
        except asyncio.CancelledError:
            return

    # ── Notifications ────────────────────────────────────────────────────────

    async def _subscribe(self, service: str, char: str) -> None:
        if char in self._subscribed:
            return
        self._subscribed.add(char)
        try:

            def _on_data(data: bytes, c: str = char) -> None:
                self._on_notify(c, data)

            unsub = await self._queue.run(lambda: self._t.subscribe(service, char, _on_data))
            self._unsubs.append(unsub)
        except Exception:
            self._subscribed.discard(char)
            raise

    def _on_notify(self, char: str, data: bytes) -> None:
        if char == Char.TELEMETRY:
            event = parse_telemetry(data)
            self._apply_telemetry(event)
            for cb in list(self._telemetry_listeners):
                cb(event)
        elif char == Char.CLIFF:
            event = parse_telemetry(b"\x01" + data)
            self._apply_telemetry(event)
            for cb in list(self._telemetry_listeners):
                cb(event)
        elif char == Char.HEAD and data:
            pos = decode_head(data[0], self._profile.head_calibration())
            self._state.head = pos
            self._state.sensors.head_position = pos
            self._emit_state()
        elif char == Char.POWER:
            power = parse_power(data)
            if power is not None:
                self._state.power = power
                self._state.sensors.battery_percent = power.percent
                self._state.sensors.external_power = power.external_power
                self._emit_state()
        elif char == Char.TEXT:
            body = parse_text_reply(data)
            if body is not None and self._text_waiter is not None and not self._text_waiter.done():
                self._text_waiter.set_result(body)
            else:
                self._log(f"text: {data.decode('ascii', errors='replace')}")

    def _apply_telemetry(self, event: TelemetryEvent) -> None:
        s = self._state.sensors
        if isinstance(event, CliffEvent):
            s.floor = event.floor
        elif isinstance(event, ProximityEvent):
            s.proximity = event.proximity
        elif isinstance(event, TofEvent):
            s.tof_mm = event.distance_mm
        elif isinstance(event, TouchEvent):
            if event.side == "left":
                s.touch.left = event.pressed
            else:
                s.touch.right = event.pressed
        elif isinstance(event, DockEvent):
            s.docked = event.docked
        elif isinstance(event, ButtonEvent):
            s.last_button = event.kind
        elif isinstance(event, ExternalPowerEvent):
            s.external_power = event.connected
        elif isinstance(event, WirelessChargingEvent):
            self._state.wireless_charging = event.on
        elif isinstance(event, FirmwareEvent):
            self._state.firmware = event.version
        self._emit_state()

    # ── Helpers ──────────────────────────────────────────────────────────────

    async def _text_command(self, data: bytes) -> str:
        self._require_ready("use the text channel")

        async def _op() -> str:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[str] = loop.create_future()
            self._text_waiter = fut
            try:
                await self._t.write(Service.LOOI, Char.TEXT, data, True)
                return await asyncio.wait_for(fut, timeout=self._text_timeout_s)
            finally:
                self._text_waiter = None

        return await self._queue.run(_op)

    async def _write_ready(
        self, action: str, char: str, data: bytes, *, with_response: bool
    ) -> None:
        self._require_ready(action)
        await self._queue.run(lambda: self._t.write(Service.LOOI, char, data, with_response))

    def _require_ready(self, action: str) -> None:
        if not self.is_ready:
            raise NotReadyError(action)

    async def _on_link_lost(self, reason: str) -> None:
        if self._state.connection == "disconnected":
            return
        self._log(f"link lost: {reason}")
        await self._stop_timers()
        self._clear_subscriptions()
        self._intent = DriveIntent()
        self._state.connection = "disconnected"
        self._state.drive = DriveIntent()
        self._emit_state()
        for cb in list(self._disconnect_listeners):
            cb(reason, False)

    async def _teardown_link(self, *, disconnect_transport: bool) -> None:
        await self._stop_timers()
        self._clear_subscriptions()
        if disconnect_transport:
            with contextlib.suppress(Exception):
                await self._t.disconnect()

    def _clear_subscriptions(self) -> None:
        if self._off_disconnect is not None:
            self._off_disconnect()
            self._off_disconnect = None
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        self._subscribed.clear()
        self._text_waiter = None

    async def _stop_timers(self) -> None:
        for task in (self._heartbeat_task, self._power_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._heartbeat_task = None
        self._power_task = None

    def _emit_state(self) -> None:
        for cb in list(self._state_listeners):
            cb(self._state)

    def _log(self, msg: str) -> None:
        for cb in list(self._log_listeners):
            cb(msg)
