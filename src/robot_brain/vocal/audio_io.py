"""Zero-dependency 16 kHz mono WAV I/O, optional macOS playback, and local mic capture."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch


def save_wav(path: Path | str, audio: torch.Tensor | np.ndarray, sample_rate: int = 16000) -> Path:
    """Save a 1D or (1, N) float tensor/array in [-1, 1] as 16-bit mono PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(audio, torch.Tensor):
        arr = audio.detach().float().cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out


def load_wav(path: Path | str, target_sr: int = 16000) -> torch.Tensor:
    """Load a mono/stereo 16-bit WAV file as float32 tensor in [-1, 1] resampled to target_sr."""
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported cleanly, got {sampwidth * 8}-bit")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and samples.size > 1:
        new_len = max(1, int(round(samples.size * (target_sr / float(sr)))))
        old_x = np.linspace(0.0, 1.0, samples.size, dtype=np.float32)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        samples = np.interp(new_x, old_x, samples).astype(np.float32)

    return torch.from_numpy(samples.copy())


def play_wav(path: Path | str) -> bool:
    """Play a WAV file on local speakers if a platform player (afplay/aplay/paplay) is available."""
    p = str(path)
    for cmd in ("afplay", "paplay", "aplay"):
        if shutil.which(cmd):
            subprocess.run([cmd, p], check=False)
            return True
    return False


def record_mic_wav(out_path: Path | str, *, seconds: float = 1.5, sample_rate: int = 16000) -> Path:
    """Record a short mono 16 kHz WAV clip from the local computer microphone."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rec"):  # SoX
        subprocess.run(
            [
                "rec",
                "-q",
                "-r",
                str(sample_rate),
                "-c",
                "1",
                "-b",
                "16",
                str(out),
                "trim",
                "0",
                f"{seconds:.2f}",
            ],
            check=True,
        )
        return out
    if shutil.which("ffmpeg"):
        # macOS avfoundation default audio device ":0"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "avfoundation",
                "-i",
                ":0",
                "-t",
                f"{seconds:.2f}",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-acodec",
                "pcm_s16le",
                str(out),
            ],
            check=True,
        )
        return out
    raise RuntimeError(
        "No CLI mic recorder found. Install `sox` (`brew install sox`) or `ffmpeg`, "
        "or import any existing .wav via `robot-brain vocal add-target`."
    )
