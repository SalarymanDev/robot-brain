"""Tests for the FastAPI WebSocket Brain <-> Phone bridge (Issue #9)."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from robot_brain.bridge import BrainBridge
from robot_brain.schemas.expression import (
    FaceStateMessage,
    PhoneSensoryMessage,
    UserEventMessage,
    VisionFrameMessage,
)
from robot_brain.schemas.modulation import NeuromodulatorState


def test_bridge_health_state_and_websocket_roundtrip() -> None:
    bridge = BrainBridge()
    received: list[PhoneSensoryMessage] = []
    bridge.on_sensory_message(lambda m: received.append(m))

    client = TestClient(bridge.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    with client.websocket_connect("/ws/head") as ws:
        initial = FaceStateMessage.model_validate_json(ws.receive_text())
        assert initial.type == "face_state"

        # Send sensory and user events from phone -> brain
        ws.send_text(
            VisionFrameMessage(ts_ms=101, jpeg_b64="AAAA", width=320, height=240).model_dump_json()
        )
        ws.send_text(
            UserEventMessage(ts_ms=102, event="teach_label", payload="red mug").model_dump_json()
        )

        # Broadcast updated FaceState from brain -> phone
        updated = FaceStateMessage(
            ts_ms=200,
            mode="thinking",
            neuromodulators=NeuromodulatorState(thinking=0.85, surprise=0.7),
        )
        asyncio.run(bridge.broadcast_face(updated))
        got = FaceStateMessage.model_validate_json(ws.receive_text())
        assert got.mode == "thinking"
        assert got.neuromodulators.thinking == 0.85

    assert len(received) == 2
    assert received[0].type == "vision_frame"
    assert received[1].type == "user_event"
    assert received[1].payload == "red mug"

    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    assert state_resp.json()["mode"] == "thinking"
