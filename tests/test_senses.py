"""Tests for Sensory Cortex encoders, unified projector, and synthetic source (Issue #4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robot_brain.schemas.hardware import RobotSensorState
from robot_brain.schemas.senses import AudioObservation, VisionObservation
from robot_brain.senses import (
    SOMATOSENSORY_DIM,
    LightweightAudioEncoder,
    LightweightVisionEncoder,
    SalienceTracker,
    SyntheticSensorySource,
    UnifiedLatentProjector,
    build_somatosensory_observation,
)


def test_salience_tracker_locates_moving_target() -> None:
    tracker = SalienceTracker(motion_threshold=10.0)
    bg = np.full((64, 64, 3), 40, dtype=np.uint8)
    gaze0, motion0, _ = tracker.update(bg)
    assert gaze0 is None
    assert motion0 == 0.0

    # Place a bright moving square in the bottom-right quadrant
    moved = bg.copy()
    moved[44:60, 44:60] = 230
    gaze1, motion1, _ = tracker.update(moved)
    assert gaze1 is not None
    assert gaze1.x > 0.3
    assert gaze1.y > 0.3
    assert motion1 > 0.0


def test_lightweight_vision_and_audio_encoders() -> None:
    v_enc = LightweightVisionEncoder()
    img = np.zeros((48, 48, 3), dtype=np.uint8)
    img[10:25, 10:25, 0] = 200
    v_obs = v_enc.encode_rgb(img)
    assert v_obs.embedding is not None
    assert len(v_obs.embedding) == v_enc.embedding_dim
    assert math.isclose(float(np.linalg.norm(v_obs.embedding)), 1.0, abs_tol=1e-4)

    a_enc = LightweightAudioEncoder()
    quiet = np.zeros(1600, dtype=np.int16)
    obs_q = a_enc.encode_pcm16(quiet)
    assert obs_q.speech_active is False

    t = np.linspace(0, 0.1, 1600, dtype=np.float32)
    loud = (np.sin(2 * np.pi * 440.0 * t) * 20000).astype(np.int16)
    obs_l = a_enc.encode_pcm16(loud)
    assert obs_l.speech_active is True
    assert obs_l.loudness > 0.2
    assert obs_l.embedding is not None and len(obs_l.embedding) == a_enc.embedding_dim


def test_unified_projector_handles_all_modality_combinations() -> None:
    proj = UnifiedLatentProjector(latent_dim=128)
    v = VisionObservation(embedding=[1.0, 0.0, 0.5, -0.5])
    a = AudioObservation(embedding=[0.2, 0.8, -0.1])
    s = build_somatosensory_observation(RobotSensorState())
    assert len(s.feature_vector) == SOMATOSENSORY_DIM

    combos = [
        (None, None, None),
        (v, None, None),
        (None, a, None),
        (None, None, s),
        (v, a, None),
        (v, a, s),
    ]
    for vis, aud, som in combos:
        frame = proj.project(ts_ms=123, vision=vis, audio=aud, somatosensory=som)
        assert frame.latent_dim == 128
        arr = np.asarray(frame.unified_latent, dtype=np.float32)
        assert np.all(np.isfinite(arr))
        assert float(np.linalg.norm(arr)) == pytest.approx(1.0, abs=1e-4)


def test_synthetic_sensory_source_determinism_and_scenarios() -> None:
    src1 = SyntheticSensorySource(latent_dim=64, seed=99)
    src2 = SyntheticSensorySource(latent_dim=64, seed=99)
    f1 = src1.make_frame("novel_object", concept="mug", gaze=(0.4, -0.2), ts_ms=10)
    f2 = src2.make_frame("novel_object", concept="mug", gaze=(0.4, -0.2), ts_ms=10)
    assert f1 == f2
    assert f1.vision is not None and f1.vision.gaze_target is not None
    assert f1.vision.gaze_target.x == pytest.approx(0.4)

    cliff_frame = src1.make_frame("cliff", ts_ms=20)
    assert cliff_frame.somatosensory is not None
    assert cliff_frame.somatosensory.sensors.floor is not None
    assert cliff_frame.somatosensory.sensors.floor.any_cliff
