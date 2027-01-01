"""Abstract interfaces for local and synthetic sensory encoders."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from robot_brain.schemas.senses import AudioObservation, SensoryFrame, VisionObservation


class VisionEncoder(Protocol):
    @property
    def embedding_dim(self) -> int: ...

    def encode_rgb(self, rgb: NDArray[np.uint8]) -> VisionObservation: ...


class AudioEncoder(Protocol):
    @property
    def embedding_dim(self) -> int: ...

    def encode_pcm16(
        self, pcm16: NDArray[np.int16], sample_rate: int = 16000
    ) -> AudioObservation: ...


class SensorySource(Protocol):
    def next_frame(self, ts_ms: int | None = None) -> SensoryFrame: ...
