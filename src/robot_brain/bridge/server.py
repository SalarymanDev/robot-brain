"""FastAPI + WebSocket bridge for Phone Head PWA (/) and Desktop Brain Inspector (/inspector)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter

from robot_brain.schemas.expression import (
    FaceStateMessage,
    InspectorControlMessage,
    InspectorSnapshotMessage,
    PhoneSensoryMessage,
)

SensoryCallback = Callable[[PhoneSensoryMessage], Awaitable[None] | None]
InspectorControlCallback = Callable[[InspectorControlMessage], Awaitable[None] | None]

_PHONE_ADAPTER: TypeAdapter[PhoneSensoryMessage] = TypeAdapter(PhoneSensoryMessage)


class BrainBridge:
    """Manages Head PWA & Desktop Inspector WebSockets, broadcasts state, and ingests controls."""

    def __init__(self, static_dir: Path | None = None) -> None:
        self.static_dir = static_dir
        self._clients: set[WebSocket] = set()
        self._inspector_clients: set[WebSocket] = set()
        self._callbacks: list[SensoryCallback] = []
        self._control_callbacks: list[InspectorControlCallback] = []
        self._latest_face = FaceStateMessage(
            ts_ms=int(time.time() * 1000),
            mode="awake",
        )
        self._latest_snapshot = InspectorSnapshotMessage(
            ts_ms=self._latest_face.ts_ms,
            tick=0,
            face=self._latest_face,
        )
        self.app = self._build_app()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def inspector_count(self) -> int:
        return len(self._inspector_clients)

    @property
    def latest_face(self) -> FaceStateMessage:
        return self._latest_face

    @property
    def latest_snapshot(self) -> InspectorSnapshotMessage:
        return self._latest_snapshot

    def on_sensory_message(self, cb: SensoryCallback) -> Callable[[], None]:
        self._callbacks.append(cb)
        return lambda: self._callbacks.remove(cb) if cb in self._callbacks else None

    def on_inspector_control(self, cb: InspectorControlCallback) -> Callable[[], None]:
        self._control_callbacks.append(cb)
        return lambda: self._control_callbacks.remove(cb) if cb in self._control_callbacks else None

    async def broadcast_face(self, msg: FaceStateMessage) -> None:
        self._latest_face = msg
        if not self._clients:
            return
        payload = msg.model_dump_json()
        await self._send_many(self._clients, payload)

    async def broadcast_inspector(self, snapshot: InspectorSnapshotMessage) -> None:
        self._latest_snapshot = snapshot
        if not self._inspector_clients:
            return
        payload = snapshot.model_dump_json()
        await self._send_many(self._inspector_clients, payload)

    async def _send_many(self, group: set[WebSocket], payload: str) -> None:
        dead: list[WebSocket] = []
        for ws in list(group):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            group.discard(ws)

    async def _dispatch_sensory(self, msg: PhoneSensoryMessage) -> None:
        for cb in list(self._callbacks):
            res = cb(msg)
            if asyncio.iscoroutine(res):
                await res

    async def _dispatch_control(self, msg: InspectorControlMessage) -> None:
        for cb in list(self._control_callbacks):
            res = cb(msg)
            if asyncio.iscoroutine(res):
                await res

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Robot Brain Bridge", version="0.1.0")

        @app.get("/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "clients": len(self._clients),
                "inspectors": len(self._inspector_clients),
            }

        @app.get("/api/state")
        async def api_state() -> dict[str, Any]:
            return self._latest_face.model_dump(mode="json")

        @app.get("/api/inspector")
        async def api_inspector() -> dict[str, Any]:
            return self._latest_snapshot.model_dump(mode="json")

        @app.post("/api/control")
        async def api_control(cmd: InspectorControlMessage) -> dict[str, str]:
            await self._dispatch_control(cmd)
            return {"status": "ok", "action": cmd.action}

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

        @app.websocket("/ws/inspector")
        async def ws_inspector(ws: WebSocket) -> None:
            await ws.accept()
            self._inspector_clients.add(ws)
            try:
                await ws.send_text(self._latest_snapshot.model_dump_json())
                while True:
                    raw = await ws.receive_text()
                    try:
                        cmd = InspectorControlMessage.model_validate_json(raw)
                    except Exception:
                        continue
                    await self._dispatch_control(cmd)
            except WebSocketDisconnect:
                pass
            finally:
                self._inspector_clients.discard(ws)

        dist = self.static_dir
        if dist is not None and dist.exists():
            inspector_file = dist / "inspector.html"
            if inspector_file.exists():

                @app.get("/inspector")
                async def inspector_page() -> FileResponse:
                    return FileResponse(inspector_file)

            app.mount("/", StaticFiles(directory=str(dist), html=True), name="face")
        else:

            @app.get("/inspector")
            async def fallback_inspector() -> HTMLResponse:
                return HTMLResponse(
                    "<html><body style='background:#05070d;color:#7df9ff;font-family:sans-serif'>"
                    "<h2>Robot Brain Inspector</h2>"
                    "<p>Build <code>web/face</code> (<code>pnpm build</code>) to serve the UI.</p>"
                    "</body></html>"
                )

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
