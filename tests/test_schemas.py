"""Unit tests for shared typed schemas and dependency boundaries."""

from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import TypeAdapter, ValidationError

from robot_brain.schemas import (
    ActionIntent,
    BrainConfig,
    CliffEvent,
    CognitiveHudState,
    ConceptPrototype,
    CortexTickOutput,
    CuriousTiltIntent,
    DriveIntent,
    Episode,
    ExpressionCue,
    FaceGaze,
    FaceStateMessage,
    FloorState,
    GazeTarget,
    HappyWiggleIntent,
    MemoryRecallResult,
    NeuromodulatorState,
    PhoneImuMessage,
    PhoneImuReading,
    PhoneSensoryMessage,
    PowerReading,
    ProximityEvent,
    ProximityReading,
    RecalledItem,
    ReflexEvent,
    RewardBreakdown,
    RobotSensorState,
    SensoryFrame,
    SomatosensoryObservation,
    TelemetryEvent,
    TouchEvent,
    UnknownEvent,
    UserEventMessage,
    VisionObservation,
    WorkingMemorySlot,
    WorkingMemoryState,
)


def test_schemas_do_not_import_torch_or_bleak() -> None:
    """Layer boundary invariant: importing schemas must never pull in torch or bleak."""
    code = (
        "import sys, robot_brain.schemas; "
        "assert 'torch' not in sys.modules; "
        "assert 'bleak' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_hardware_schema_roundtrip_and_helpers() -> None:
    floor = FloorState(front_left=True, front_right=False, rear_left=True, rear_right=True)
    assert not floor.all_floor
    assert floor.any_cliff

    prox = ProximityReading(left=255, right=135)
    assert prox.nearest == 135
    assert prox.level == 3
    assert ProximityReading(left=255, right=250).level == 0
    assert ProximityReading(left=200, right=210).level == 1
    assert ProximityReading(left=150, right=180).level == 2

    adapter: TypeAdapter[TelemetryEvent] = TypeAdapter(TelemetryEvent)
    events: list[TelemetryEvent] = [
        CliffEvent(raw_hex="01 01 00 01 01", floor=floor),
        ProximityEvent(raw_hex="02 ff 87", proximity=prox),
        TouchEvent(raw_hex="09 01", side="left", pressed=True),
        UnknownEvent(raw_hex="de ad be ef"),
    ]
    for ev in events:
        encoded = adapter.dump_json(ev)
        decoded = adapter.validate_json(encoded)
        assert decoded == ev

    with pytest.raises(ValidationError):
        DriveIntent(speed=1.5, turn=0.0)
    with pytest.raises(ValidationError):
        PowerReading(percent=101, external_power=True)


def test_action_intent_and_expression_roundtrip() -> None:
    action_adapter: TypeAdapter[ActionIntent] = TypeAdapter(ActionIntent)
    for intent in [
        CuriousTiltIntent(head_offset=-0.2, turn_hint=0.3),
        HappyWiggleIntent(intensity=0.6, pulse_led=True),
    ]:
        assert action_adapter.validate_json(action_adapter.dump_json(intent)) == intent

    mods = NeuromodulatorState(
        dopamine_fast=0.8,
        dopamine_slow=0.2,
        surprise=0.5,
        thinking=0.75,
        curiosity_boredom=0.4,
        startle=0.1,
    )
    assert -1.0 <= mods.valence <= 1.0
    assert 0.0 <= mods.arousal <= 1.0
    assert mods.valence > 0.0

    msg = FaceStateMessage(
        ts_ms=1_735_689_600_123,
        mode="thinking",
        neuromodulators=mods,
        gaze=FaceGaze(x=0.25, y=-0.1, avert_thinking=True),
        cognitive=CognitiveHudState(
            loop_depth=6, max_loops=8, active_slots=4, recalled_label="mug"
        ),
        cue=ExpressionCue(chirp="curious", release_blink=False),
    )
    assert FaceStateMessage.model_validate_json(msg.model_dump_json()) == msg

    phone_adapter: TypeAdapter[PhoneSensoryMessage] = TypeAdapter(PhoneSensoryMessage)
    for pmsg in [
        PhoneImuMessage(ts_ms=10, imu=PhoneImuReading(accel_mag=1.2, jolt=0.3)),
        UserEventMessage(ts_ms=20, event="teach_label", payload="red mug"),
    ]:
        assert phone_adapter.validate_json(phone_adapter.dump_json(pmsg)) == pmsg


def test_cortex_memory_and_sensory_roundtrip() -> None:
    vec = [0.25, -0.5, 0.75, 0.0]
    frame = SensoryFrame(
        ts_ms=100,
        latent_dim=4,
        unified_latent=vec,
        vision=VisionObservation(
            embedding=vec,
            gaze_target=GazeTarget(x=0.1, y=-0.2, confidence=0.9),
            motion_energy=0.3,
            brightness=0.7,
        ),
        somatosensory=SomatosensoryObservation(
            sensors=RobotSensorState(), feature_vector=[0.0, 1.0]
        ),
    )
    assert SensoryFrame.model_validate_json(frame.model_dump_json()) == frame

    slot = WorkingMemorySlot(slot_id=0, modality="vision", salience=0.9, age_ticks=2, vector=vec)
    ws = WorkingMemoryState(tick=1, slots=[slot])
    assert ws.active_count == 1
    out = CortexTickOutput(
        tick=1,
        ts_ms=100,
        surprise_raw=0.4,
        surprise_norm=0.6,
        input_gate=0.8,
        loop_depth=3,
        max_loops=8,
        converged=True,
        delta_trace=[0.2, 0.05, 0.008],
        active_slots=1,
        working_memory_summary=vec,
        predicted_latent=vec,
        workspace_state=ws,
    )
    assert CortexTickOutput.model_validate_json(out.model_dump_json()) == out

    ep = Episode(episode_id="ep-1", ts_ms=100, unified_vec=vec, label="mug")
    proto = ConceptPrototype(
        prototype_id="p-1", label="mug", centroid_vec=vec, created_ms=100, updated_ms=100
    )
    recall = MemoryRecallResult(
        items=[
            RecalledItem(
                source="prototype",
                item_id="p-1",
                similarity=0.95,
                score=0.95,
                label="mug",
                vector=vec,
            )
        ],
        top_label="mug",
    )
    assert Episode.model_validate_json(ep.model_dump_json()) == ep
    assert ConceptPrototype.model_validate_json(proto.model_dump_json()) == proto
    assert MemoryRecallResult.model_validate_json(recall.model_dump_json()) == recall
    assert RewardBreakdown(curiosity=0.2, total=0.2, rpe=0.1).total == pytest.approx(0.2)
    assert ReflexEvent(kind="cliff_stop", severity=1.0, ts_ms=10).severity == 1.0
    assert BrainConfig().latent_dim == 256
