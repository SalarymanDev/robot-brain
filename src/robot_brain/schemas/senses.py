"""Sensory cortex observation and unified latent schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from robot_brain.schemas.hardware import RobotSensorState


class GazeTarget(BaseModel):
    """Normalized visual/auditory salience coordinate in [-1, 1]^2."""

    x: float = Field(default=0.0, ge=-1.0, le=1.0)
    y: float = Field(default=0.0, ge=-1.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class VisionObservation(BaseModel):
    """Output of the local vision cortex encoder."""

    embedding: list[float] | None = None
    gaze_target: GazeTarget | None = None
    motion_energy: float = Field(default=0.0, ge=0.0)
    brightness: float = Field(default=0.5, ge=0.0, le=1.0)
    has_face: bool = False


class AudioObservation(BaseModel):
    """Output of the local audio cortex pipeline (VAD + spectral/ASR)."""

    embedding: list[float] | None = None
    speech_active: bool = False
    loudness: float = Field(default=0.0, ge=0.0, le=1.0)
    startle_spike: float = Field(default=0.0, ge=0.0, le=1.0)
    transcript: str | None = None


class PhoneImuReading(BaseModel):
    """Optional smartphone accelerometer/gyroscope telemetry for pickup/shake detection."""

    accel_mag: float = Field(default=1.0, ge=0.0)
    jolt: float = Field(default=0.0, ge=0.0, le=1.0)
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


class SomatosensoryObservation(BaseModel):
    """Structured body state plus fixed-size numeric feature vector."""

    sensors: RobotSensorState = Field(default_factory=RobotSensorState)
    phone_imu: PhoneImuReading | None = None
    feature_vector: list[float] = Field(default_factory=list)


class SensoryFrame(BaseModel):
    """Single multimodal sensory snapshot projected into a unified latent space."""

    ts_ms: int = Field(ge=0)
    latent_dim: int = Field(gt=0)
    unified_latent: list[float]
    vision: VisionObservation | None = None
    audio: AudioObservation | None = None
    somatosensory: SomatosensoryObservation | None = None
