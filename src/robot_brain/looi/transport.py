"""Abstract BleTransport seam and mandatory LOOI write allowlist guard."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from robot_brain.looi.protocol import Char, Service, normalize_uuid

Unsubscribe = Callable[[], None]
DataCallback = Callable[[bytes], None]
DisconnectCallback = Callable[[str | None], None]


@dataclass(frozen=True)
class Peripheral:
    id: str
    name: str | None
    rssi: int | None = None


class BleTransport(ABC):
    """Platform-independent BLE seam implemented by Bleak and SimulatedLooiTransport."""

    @abstractmethod
    def scan(self, timeout_s: float = 5.0) -> AsyncIterator[Peripheral]:
        """Yield discovered peripherals (each ID at most once)."""

    @abstractmethod
    async def connect(self, device_id: str) -> None:
        """Connect to a peripheral and discover GATT services."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect cleanly."""

    @abstractmethod
    async def read(self, service: str, char: str) -> bytes:
        """Read a characteristic value."""

    @abstractmethod
    async def write(self, service: str, char: str, data: bytes, with_response: bool) -> None:
        """Write bytes to a characteristic."""

    @abstractmethod
    async def subscribe(self, service: str, char: str, on_data: DataCallback) -> Unsubscribe:
        """Subscribe to notifications from a characteristic."""

    @abstractmethod
    def on_disconnect(self, cb: DisconnectCallback) -> Unsubscribe:
        """Register callback invoked on unexpected link drops."""


def _key(service: str, char: str) -> str:
    return f"{normalize_uuid(service)}/{normalize_uuid(char)}"


WRITABLE_ALLOWLIST: frozenset[str] = frozenset(
    _key(Service.LOOI, c) for c in (Char.DRIVE, Char.HEAD, Char.LIGHT, Char.CONFIG, Char.TEXT)
)


class ForbiddenWriteError(PermissionError):
    """Raised when code attempts to write outside the safe LOOI allowlist."""

    def __init__(self, service: str, char: str) -> None:
        self.service = service
        self.char = char
        super().__init__(
            f"Refusing to write {char} on service {service}: not on the LOOI write allowlist"
        )


def is_writable(service: str, char: str) -> bool:
    return _key(service, char) in WRITABLE_ALLOWLIST


class GuardedTransport(BleTransport):
    """Wraps any BleTransport and blocks every write outside WRITABLE_ALLOWLIST."""

    def __init__(self, inner: BleTransport) -> None:
        self._inner = inner

    def scan(self, timeout_s: float = 5.0) -> AsyncIterator[Peripheral]:
        return self._inner.scan(timeout_s=timeout_s)

    async def connect(self, device_id: str) -> None:
        await self._inner.connect(device_id)

    async def disconnect(self) -> None:
        await self._inner.disconnect()

    async def read(self, service: str, char: str) -> bytes:
        return await self._inner.read(service, char)

    async def write(self, service: str, char: str, data: bytes, with_response: bool) -> None:
        if not is_writable(service, char):
            raise ForbiddenWriteError(service, char)
        await self._inner.write(service, char, data, with_response)

    async def subscribe(self, service: str, char: str, on_data: DataCallback) -> Unsubscribe:
        return await self._inner.subscribe(service, char, on_data)

    def on_disconnect(self, cb: DisconnectCallback) -> Unsubscribe:
        return self._inner.on_disconnect(cb)
