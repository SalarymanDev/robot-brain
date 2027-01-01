"""Real hardware BleTransport backed by Python bleak (lazy-imported)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from robot_brain.looi.transport import (
    BleTransport,
    DataCallback,
    DisconnectCallback,
    Peripheral,
    Unsubscribe,
)


class BleakTransport(BleTransport):
    """Cross-platform BLE transport using bleak."""

    def __init__(self) -> None:
        self._client: Any = None
        self._disconnect_cbs: list[DisconnectCallback] = []
        self._manual_disconnect = False

    async def scan(self, timeout_s: float = 5.0) -> AsyncIterator[Peripheral]:
        from bleak import BleakScanner

        seen: set[str] = set()
        queue: asyncio.Queue[Peripheral] = asyncio.Queue()

        def detection_callback(device: Any, adv: Any) -> None:
            addr = str(device.address)
            if addr in seen:
                return
            seen.add(addr)
            rssi = getattr(adv, "rssi", None)
            queue.put_nowait(Peripheral(id=addr, name=device.name, rssi=rssi))

        scanner = BleakScanner(detection_callback=detection_callback)
        await scanner.start()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    yield await asyncio.wait_for(queue.get(), timeout=remaining)
                except TimeoutError:
                    break
        finally:
            await scanner.stop()

    async def connect(self, device_id: str) -> None:
        from bleak import BleakClient

        self._manual_disconnect = False

        def _on_disc(_: Any) -> None:
            if self._manual_disconnect:
                return
            for cb in list(self._disconnect_cbs):
                cb("bleak disconnect")

        client = BleakClient(device_id, disconnected_callback=_on_disc)
        await client.connect()
        self._client = client

    async def disconnect(self) -> None:
        self._manual_disconnect = True
        if self._client is not None:
            try:
                await self._client.disconnect()
            finally:
                self._client = None

    async def read(self, service: str, char: str) -> bytes:
        if self._client is None:
            raise RuntimeError("Not connected")
        return bytes(await self._client.read_gatt_char(char))

    async def write(self, service: str, char: str, data: bytes, with_response: bool) -> None:
        if self._client is None:
            raise RuntimeError("Not connected")
        await self._client.write_gatt_char(char, data, response=with_response)

    async def subscribe(self, service: str, char: str, on_data: DataCallback) -> Unsubscribe:
        if self._client is None:
            raise RuntimeError("Not connected")
        client = self._client

        def _handler(_: Any, payload: bytearray) -> None:
            on_data(bytes(payload))

        await client.start_notify(char, _handler)

        def _unsub() -> None:
            if self._client is client and client.is_connected:
                asyncio.create_task(client.stop_notify(char))

        return _unsub

    def on_disconnect(self, cb: DisconnectCallback) -> Unsubscribe:
        self._disconnect_cbs.append(cb)
        return lambda: self._disconnect_cbs.remove(cb) if cb in self._disconnect_cbs else None
