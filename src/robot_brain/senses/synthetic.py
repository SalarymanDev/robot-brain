"""Deterministic synthetic multimodal sensory source for headless dev and benchmarks."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from robot_brain.schemas.hardware import FloorState, ProximityReading, RobotSensorState, TouchState
from robot_brain.schemas.senses import (
    AudioObservation,
    GazeTarget,
    SensoryFrame,
    VisionObservation,
)
from robot_brain.senses.projector import UnifiedLatentProjector
from robot_brain.senses.somatosensory import build_somatosensory_observation

ScenarioKind = Literal["static_desk", "novel_object", "touch_pat", "speech", "cliff"]


class SyntheticSensorySource:
    """Produces reproducible multimodal SensoryFrames with zero model downloads."""

    def __init__(self, latent_dim: int = 256, seed: int = 7) -> None:
        self.latent_dim = latent_dim
        self._rng = np.random.default_rng(seed)
        self._projector = UnifiedLatentProjector(latent_dim=latent_dim, seed=seed)
        self._desk_vis = self._unit_vec(64)
        self._quiet_aud = self._unit_vec(32) * 0.05
        self._concepts: dict[str, NDArray[np.float32]] = {}
        self._step = 0

    def _unit_vec(self, dim: int) -> NDArray[np.float32]:
        v = self._rng.standard_normal(dim).astype(np.float32)
        return v / (float(np.linalg.norm(v)) + 1e-8)

    def concept_vector(self, name: str, noise_std: float = 0.0) -> list[float]:
        base = self._concepts.get(name)
        if base is None:
            base = self._unit_vec(64)
            self._concepts[name] = base
        vec = base.copy()
        if noise_std > 0.0:
            vec = vec + self._rng.normal(0.0, noise_std, size=vec.shape).astype(np.float32)
            vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
        return [float(x) for x in vec.tolist()]

    def make_frame(
        self,
        scenario: ScenarioKind = "static_desk",
        *,
        concept: str = "red_mug",
        noise_std: float = 0.01,
        gaze: tuple[float, float] = (0.0, 0.0),
        transcript: str | None = None,
        ts_ms: int | None = None,
    ) -> SensoryFrame:
        stamp = int(time.time() * 1000) if ts_ms is None else ts_ms
        sensors = RobotSensorState(
            floor=FloorState(front_left=True, front_right=True, rear_left=True, rear_right=True),
            proximity=ProximityReading(left=255, right=255),
            touch=TouchState(left=False, right=False),
            docked=True,
            external_power=False,
            battery_percent=85,
            head_position=0.45,
        )

        vis_vec = self._desk_vis + self._rng.normal(
            0.0, noise_std, size=self._desk_vis.shape
        ).astype(np.float32)
        vis_vec /= float(np.linalg.norm(vis_vec)) + 1e-8
        motion = 0.01
        gaze_target: GazeTarget | None = None
        aud_vec = self._quiet_aud.copy()
        speech_active = False
        loudness = 0.02
        startle_spike = 0.0
        text_out: str | None = transcript

        if scenario == "novel_object":
            vis_vec = np.asarray(
                self.concept_vector(concept, noise_std=noise_std), dtype=np.float32
            )
            motion = 0.35
            gaze_target = GazeTarget(x=gaze[0], y=gaze[1], confidence=0.9)
        elif scenario == "touch_pat":
            sensors.touch.left = True
        elif scenario == "speech":
            aud_vec = self._unit_vec(32)
            speech_active = True
            loudness = 0.55
            text_out = transcript or f"this is my {concept}"
        elif scenario == "cliff":
            sensors.floor = FloorState(
                front_left=False, front_right=True, rear_left=True, rear_right=True
            )
            startle_spike = 0.5

        vision = VisionObservation(
            embedding=vis_vec.tolist(),
            gaze_target=gaze_target,
            motion_energy=motion,
            brightness=0.6,
            has_face=(scenario == "speech"),
        )
        audio = AudioObservation(
            embedding=aud_vec.tolist(),
            speech_active=speech_active,
            loudness=loudness,
            startle_spike=startle_spike,
            transcript=text_out,
        )
        soma = build_somatosensory_observation(sensors)
        return self._projector.project(ts_ms=stamp, vision=vision, audio=audio, somatosensory=soma)

    def next_frame(self, ts_ms: int | None = None) -> SensoryFrame:
        """Default 90% static desk / 10% novel or social event stream."""
        self._step += 1
        if self._step % 10 == 0:
            idx = (self._step // 10) % 3
            name = ("red_mug", "blue_cube", "notebook")[idx]
            gx = (-0.5, 0.0, 0.5)[idx]
            return self.make_frame("novel_object", concept=name, gaze=(gx, -0.1), ts_ms=ts_ms)
        return self.make_frame("static_desk", noise_std=0.005, ts_ms=ts_ms)
