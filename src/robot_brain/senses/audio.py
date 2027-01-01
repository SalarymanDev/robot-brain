"""Local audio cortex: fast offline VAD/spectral encoder and lazy Silero/Whisper hook."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from robot_brain.schemas.senses import AudioObservation


class LightweightAudioEncoder:
    """Zero-download energy VAD, startle spike detector, and log-spectral band embedding."""

    def __init__(
        self,
        *,
        num_bands: int = 32,
        vad_threshold: float = 0.04,
        startle_ratio: float = 4.0,
    ) -> None:
        self._num_bands = num_bands
        self._vad_threshold = vad_threshold
        self._startle_ratio = startle_ratio
        self._ema_loudness = 0.01

    @property
    def embedding_dim(self) -> int:
        return self._num_bands

    def encode_pcm16(self, pcm16: NDArray[np.int16], sample_rate: int = 16000) -> AudioObservation:
        if pcm16.size == 0:
            return AudioObservation(
                embedding=[0.0] * self._num_bands,
                speech_active=False,
                loudness=0.0,
                startle_spike=0.0,
            )

        samples = pcm16.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        loudness = float(np.clip(rms * 3.0, 0.0, 1.0))

        ratio = loudness / max(self._ema_loudness, 0.02)
        startle = (
            float(np.clip((ratio - self._startle_ratio) / self._startle_ratio, 0.0, 1.0))
            if loudness > 0.15
            else 0.0
        )
        self._ema_loudness = 0.92 * self._ema_loudness + 0.08 * loudness

        spectrum = np.abs(np.fft.rfft(samples)) + 1e-6
        log_spec = np.log1p(spectrum)
        splits = np.array_split(log_spec, self._num_bands)
        bands = np.asarray([float(s.mean()) if s.size else 0.0 for s in splits], dtype=np.float32)
        norm = float(np.linalg.norm(bands))
        if norm > 1e-8:
            bands = bands / norm

        return AudioObservation(
            embedding=bands.tolist(),
            speech_active=loudness >= self._vad_threshold,
            loudness=loudness,
            startle_spike=startle,
            transcript=None,
        )


class SileroWhisperAudioEncoder:
    """Lazy-loaded Silero VAD + Whisper-tiny speech-end ASR wrapper over LightweightAudioEncoder."""

    def __init__(self, whisper_model: str = "tiny", silence_chunks_to_flush: int = 8) -> None:
        self._base = LightweightAudioEncoder()
        self._whisper_model_name = whisper_model
        self._silence_limit = silence_chunks_to_flush
        self._whisper: Any = None
        self._speech_buffer: list[NDArray[np.int16]] = []
        self._silence_count = 0

    @property
    def embedding_dim(self) -> int:
        return self._base.embedding_dim

    def _ensure_whisper(self) -> Any:
        if self._whisper is None:
            from faster_whisper import WhisperModel

            self._whisper = WhisperModel(self._whisper_model_name, compute_type="int8")
        return self._whisper

    def encode_pcm16(self, pcm16: NDArray[np.int16], sample_rate: int = 16000) -> AudioObservation:
        obs = self._base.encode_pcm16(pcm16, sample_rate=sample_rate)
        transcript: str | None = None
        if obs.speech_active:
            self._speech_buffer.append(pcm16.copy())
            self._silence_count = 0
        elif self._speech_buffer:
            self._silence_count += 1
            if self._silence_count >= self._silence_limit:
                combined = np.concatenate(self._speech_buffer).astype(np.float32) / 32768.0
                self._speech_buffer.clear()
                self._silence_count = 0
                try:
                    model = self._ensure_whisper()
                    segments, _ = model.transcribe(combined, language="en")
                    text = " ".join(seg.text.strip() for seg in segments).strip()
                    transcript = text or None
                except Exception:
                    transcript = None
        return obs.model_copy(update={"transcript": transcript})
