"""Unified multimodal latent projector with graceful missing-modality masking."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from robot_brain.schemas.senses import (
    AudioObservation,
    SensoryFrame,
    SomatosensoryObservation,
    VisionObservation,
)
from robot_brain.senses.somatosensory import SOMATOSENSORY_DIM


class UnifiedLatentProjector:
    """Projects variable-dim (vision, audio, somatosensory) inputs into unit-norm R^D."""

    def __init__(self, latent_dim: int = 256, seed: int = 42) -> None:
        self.latent_dim = latent_dim
        self._seed = seed
        self._proj_cache: dict[tuple[str, int], NDArray[np.float32]] = {}
        rng = np.random.default_rng(seed)
        self._neutral = rng.standard_normal(latent_dim).astype(np.float32)
        self._neutral /= float(np.linalg.norm(self._neutral)) + 1e-8

    def _matrix(self, modality: str, in_dim: int) -> NDArray[np.float32]:
        key = (modality, in_dim)
        mat = self._proj_cache.get(key)
        if mat is None:
            salt = {"vision": 101, "audio": 202, "soma": 303}[modality]
            rng = np.random.default_rng(self._seed + salt + in_dim)
            mat = rng.standard_normal((in_dim, self.latent_dim)).astype(np.float32)
            mat /= np.sqrt(float(in_dim))
            self._proj_cache[key] = mat
        return mat

    def project(
        self,
        *,
        ts_ms: int,
        vision: VisionObservation | None = None,
        audio: AudioObservation | None = None,
        somatosensory: SomatosensoryObservation | None = None,
    ) -> SensoryFrame:
        acc = np.zeros(self.latent_dim, dtype=np.float32)
        total_weight = 0.0

        if vision is not None and vision.embedding:
            v = np.asarray(vision.embedding, dtype=np.float32)
            acc += 0.60 * (v @ self._matrix("vision", v.shape[0]))
            total_weight += 0.60

        if audio is not None and audio.embedding:
            a = np.asarray(audio.embedding, dtype=np.float32)
            acc += 0.25 * (a @ self._matrix("audio", a.shape[0]))
            total_weight += 0.25

        if somatosensory is not None and somatosensory.feature_vector:
            s = np.asarray(somatosensory.feature_vector, dtype=np.float32)
            if s.shape[0] != SOMATOSENSORY_DIM:
                s = np.resize(s, SOMATOSENSORY_DIM)
            acc += 0.15 * (s @ self._matrix("soma", s.shape[0]))
            total_weight += 0.15

        if total_weight == 0.0 or float(np.linalg.norm(acc)) < 1e-8:
            unified = self._neutral.copy()
        else:
            unified = acc / float(np.linalg.norm(acc))

        return SensoryFrame(
            ts_ms=ts_ms,
            latent_dim=self.latent_dim,
            unified_latent=unified.tolist(),
            vision=vision,
            audio=audio,
            somatosensory=somatosensory,
        )
