"""Brain <-> Phone Head PWA expression and sensory wire protocol schemas."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.schemas.senses import PhoneImuReading

FaceMode = Literal["awake", "thinking", "sleep", "startled", "offline"]
ChirpKind = Literal["none", "curious", "happy", "startle", "thinking"]


class FaceGaze(BaseModel):
    x: float = Field(default=0.0, ge=-1.0, le=1.0)
    y: float = Field(default=0.0, ge=-1.0, le=1.0)
    avert_thinking: bool = False


class CognitiveHudState(BaseModel):
    loop_depth: int = Field(default=1, ge=0)
    max_loops: int = Field(default=8, ge=1)
    active_slots: int = Field(default=0, ge=0)
    recalled_label: str | None = None
    sleep_progress: float | None = Field(default=None, ge=0.0, le=1.0)


class ExpressionCue(BaseModel):
    chirp: ChirpKind = "none"
    release_blink: bool = False


class FaceStateMessage(BaseModel):
    """Brain -> Phone expression update packet (10-20 Hz)."""

    type: Literal["face_state"] = "face_state"
    ts_ms: int = Field(ge=0)
    mode: FaceMode = "awake"
    neuromodulators: NeuromodulatorState = Field(default_factory=NeuromodulatorState)
    gaze: FaceGaze = Field(default_factory=FaceGaze)
    cognitive: CognitiveHudState = Field(default_factory=CognitiveHudState)
    cue: ExpressionCue = Field(default_factory=ExpressionCue)


class VisionFrameMessage(BaseModel):
    """Phone -> Brain camera JPEG frame (base64 encoded)."""

    type: Literal["vision_frame"] = "vision_frame"
    ts_ms: int = Field(ge=0)
    jpeg_b64: str
    width: int = Field(default=320, gt=0)
    height: int = Field(default=240, gt=0)


class AudioChunkMessage(BaseModel):
    """Phone -> Brain 16 kHz mono PCM16 chunk (base64 encoded)."""

    type: Literal["audio_chunk"] = "audio_chunk"
    ts_ms: int = Field(ge=0)
    pcm16_b64: str
    sample_rate: int = Field(default=16000, gt=0)


class PhoneImuMessage(BaseModel):
    """Phone -> Brain IMU sample."""

    type: Literal["phone_imu"] = "phone_imu"
    ts_ms: int = Field(ge=0)
    imu: PhoneImuReading


class UserEventMessage(BaseModel):
    """Phone -> Brain interactive UI event (tap, mute, teach concept, sleep/wake)."""

    type: Literal["user_event"] = "user_event"
    ts_ms: int = Field(ge=0)
    event: Literal["tap", "teach_label", "sleep_toggle", "mute_toggle", "wake"]
    payload: str | None = None


PhoneSensoryMessage = Annotated[
    VisionFrameMessage | AudioChunkMessage | PhoneImuMessage | UserEventMessage,
    Field(discriminator="type"),
]
