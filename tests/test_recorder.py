"""Unit tests for the JSONL SessionRecorder and SessionReplayer."""

from __future__ import annotations

from pathlib import Path

from robot_brain.runtime.recorder import SessionRecorder, SessionReplayer
from robot_brain.schemas import (
    FaceStateMessage,
    NeuromodulatorState,
    ReflexEvent,
    TouchEvent,
)


def test_session_recorder_roundtrip(tmp_path: Path) -> None:
    capture = tmp_path / "session.jsonl"
    touch = TouchEvent(raw_hex="09 01", side="left", pressed=True)
    reflex = ReflexEvent(kind="cliff_stop", severity=1.0, ts_ms=1001, detail="front_left")
    face = FaceStateMessage(
        ts_ms=1002,
        mode="startled",
        neuromodulators=NeuromodulatorState(startle=0.9, surprise=0.8),
    )

    with SessionRecorder(capture) as rec:
        rec.write("telemetry", touch, ts_ms=1000)
        rec.write("reflex", reflex, ts_ms=1001)
        rec.write("face_state", face, ts_ms=1002)
        rec.write("custom", {"note": "hello"}, ts_ms=1003)

    replayed = list(SessionReplayer(capture).iter_typed())
    assert len(replayed) == 4
    assert replayed[0] == (1000, "telemetry", touch)
    assert replayed[1] == (1001, "reflex", reflex)
    assert replayed[2] == (1002, "face_state", face)
    assert replayed[3] == (1003, "custom", {"note": "hello"})
