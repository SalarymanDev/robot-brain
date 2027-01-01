"""Tests for the FastAPI WebSocket Brain <-> Phone bridge (Issue #9)."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from robot_brain.bridge import BrainBridge
from robot_brain.schemas.expression import (
    FaceStateMessage,
    InspectorControlMessage,
    InspectorSnapshotMessage,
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


def test_inspector_websocket_and_control_api() -> None:
    bridge = BrainBridge()
    controls: list[InspectorControlMessage] = []
    bridge.on_inspector_control(lambda c: controls.append(c))

    client = TestClient(bridge.app)
    with client.websocket_connect("/ws/inspector") as ws:
        initial = InspectorSnapshotMessage.model_validate_json(ws.receive_text())
        assert initial.type == "inspector_snapshot"

        ws.send_text(
            InspectorControlMessage(action="teach_label", payload="blue mug").model_dump_json()
        )
        snap = InspectorSnapshotMessage(
            ts_ms=300,
            tick=7,
            face=FaceStateMessage(ts_ms=300, mode="thinking"),
            episode_count=12,
        )
        asyncio.run(bridge.broadcast_inspector(snap))
        got = InspectorSnapshotMessage.model_validate_json(ws.receive_text())
        assert got.tick == 7
        assert got.episode_count == 12

    resp = client.post("/api/control", json={"type": "inspector_control", "action": "pat"})
    assert resp.status_code == 200
    assert len(controls) == 2
    assert controls[0].action == "teach_label"
    assert controls[1].action == "pat"
