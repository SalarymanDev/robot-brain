"""FastAPI + WebSocket bridge server between Brain Server and docked Phone Head PWA."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter

from robot_brain.schemas.expression import (
    FaceStateMessage,
    PhoneSensoryMessage,
)

SensoryCallback = Callable[[PhoneSensoryMessage], Awaitable[None] | None]

_PHONE_ADAPTER: TypeAdapter[PhoneSensoryMessage] = TypeAdapter(PhoneSensoryMessage)


class BrainBridge:
    """Manages connected head/viewer WebSockets, broadcasts FaceState, and ingests phone senses."""

    def __init__(self, static_dir: Path | None = None) -> None:
        self.static_dir = static_dir
        self._clients: set[WebSocket] = set()
        self._callbacks: list[SensoryCallback] = []
        self._latest_face = FaceStateMessage(
            ts_ms=int(time.time() * 1000),
            mode="awake",
        )
        self.app = self._build_app()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def latest_face(self) -> FaceStateMessage:
        return self._latest_face

    def on_sensory_message(self, cb: SensoryCallback) -> Callable[[], None]:
        self._callbacks.append(cb)
        return lambda: self._callbacks.remove(cb) if cb in self._callbacks else None

    async def broadcast_face(self, msg: FaceStateMessage) -> None:
        self._latest_face = msg
        if not self._clients:
            return
        payload = msg.model_dump_json()
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    async def _dispatch_sensory(self, msg: PhoneSensoryMessage) -> None:
        for cb in list(self._callbacks):
            res = cb(msg)
            if asyncio.iscoroutine(res):
                await res

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Robot Brain Bridge", version="0.1.0")

        @app.get("/health")
        async def health() -> dict[str, Any]:
            return {"status": "ok", "clients": len(self._clients)}

        @app.get("/api/state")
        async def api_state() -> dict[str, Any]:
            return self._latest_face.model_dump(mode="json")

        @app.websocket("/ws/head")
        async def ws_head(ws: WebSocket) -> None:
            await ws.accept()
            self._clients.add(ws)
            try:
                await ws.send_text(self._latest_face.model_dump_json())
                while True:
                    raw = await ws.receive_text()
                    try:
                        data = json.loads(raw)
                        parsed = _PHONE_ADAPTER.validate_python(data)
                    except Exception:
                        continue
                    await self._dispatch_sensory(parsed)
            except WebSocketDisconnect:
                pass
            finally:
                self._clients.discard(ws)

        dist = self.static_dir
        if dist is not None and dist.exists():
            app.mount("/", StaticFiles(directory=str(dist), html=True), name="face")
        else:

            @app.get("/")
            async def fallback_index() -> HTMLResponse:
                return HTMLResponse(
                    "<html><body style='background:#05070d;color:#7df9ff;font-family:sans-serif'>"
                    "<h2>Robot Brain Bridge</h2>"
                    "<p>Build <code>web/face</code> (<code>pnpm build</code>) to serve the PWA, "
                    "or connect via WebSocket at <code>/ws/head</code>.</p></body></html>"
                )

        return app


async def serve_bridge(
    bridge: BrainBridge,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    ssl_certfile: str | None = None,
    ssl_keyfile: str | None = None,
) -> None:
    import uvicorn

    config = uvicorn.Config(
        bridge.app,
        host=host,
        port=port,
        log_level="warning",
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
    )
    server = uvicorn.Server(config)
    with contextlib.suppress(asyncio.CancelledError):
        await server.serve()
