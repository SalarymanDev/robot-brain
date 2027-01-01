"""Maps live neuromodulators and cortical telemetry into FaceStateMessage wire packets."""

from __future__ import annotations

from robot_brain.schemas.cortex import CortexTickOutput
from robot_brain.schemas.expression import (
    CognitiveHudState,
    ExpressionCue,
    FaceGaze,
    FaceMode,
    FaceStateMessage,
)
from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.schemas.senses import GazeTarget


def build_face_state_message(
    *,
    ts_ms: int,
    neuromodulators: NeuromodulatorState,
    cortex_out: CortexTickOutput | None,
    cue: ExpressionCue,
    gaze_target: GazeTarget | None = None,
    sleep_mode: bool = False,
    sleep_progress: float | None = None,
) -> FaceStateMessage:
    if sleep_mode:
        mode: FaceMode = "sleep"
    elif neuromodulators.startle >= 0.60:
        mode = "startled"
    elif neuromodulators.thinking >= 0.60:
        mode = "thinking"
    else:
        mode = "awake"

    gaze = FaceGaze(
        x=gaze_target.x if gaze_target is not None else 0.0,
        y=gaze_target.y if gaze_target is not None else 0.0,
        avert_thinking=(neuromodulators.thinking > 0.60 and not sleep_mode),
    )
    cognitive = CognitiveHudState(
        loop_depth=cortex_out.loop_depth if cortex_out is not None else 1,
        max_loops=cortex_out.max_loops if cortex_out is not None else 8,
        active_slots=cortex_out.active_slots if cortex_out is not None else 0,
        recalled_label=cortex_out.recalled_label if cortex_out is not None else None,
        sleep_progress=sleep_progress,
    )
    return FaceStateMessage(
        ts_ms=ts_ms,
        mode=mode,
        neuromodulators=neuromodulators,
        gaze=gaze,
        cognitive=cognitive,
        cue=cue,
    )
