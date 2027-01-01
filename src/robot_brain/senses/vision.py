"""Local vision cortex: lightweight salience tracker, fast offline encoder, and lazy DINOv2."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robot_brain.schemas.senses import GazeTarget, VisionObservation


def decode_jpeg_to_rgb(jpeg_bytes: bytes) -> NDArray[np.uint8]:
    from PIL import Image

    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


class SalienceTracker:
    """Computes frame-delta motion energy and normalized gaze target (x, y) in [-1, 1]^2."""

    def __init__(self, motion_threshold: float = 12.0) -> None:
        self._prev_gray: NDArray[np.float32] | None = None
        self._threshold = motion_threshold

    def update(self, rgb: NDArray[np.uint8]) -> tuple[GazeTarget | None, float, float]:
        gray = rgb.astype(np.float32).mean(axis=2)
        brightness = float(np.clip(gray.mean() / 255.0, 0.0, 1.0))

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return None, 0.0, brightness

        diff = np.abs(gray - self._prev_gray)
        self._prev_gray = gray
        motion_energy = float(diff.mean() / 255.0)

        mask = diff > self._threshold
        if not np.any(mask):
            return None, motion_energy, brightness

        weights = diff * mask
        total = float(weights.sum())
        if total <= 1e-6:
            return None, motion_energy, brightness

        h, w = gray.shape
        ys, xs = np.indices((h, w), dtype=np.float32)
        cx = float((xs * weights).sum() / total)
        cy = float((ys * weights).sum() / total)

        norm_x = float(np.clip((cx / max(1, w - 1)) * 2.0 - 1.0, -1.0, 1.0))
        norm_y = float(np.clip((cy / max(1, h - 1)) * 2.0 - 1.0, -1.0, 1.0))
        confidence = float(np.clip(motion_energy * 8.0, 0.0, 1.0))
        return GazeTarget(x=norm_x, y=norm_y, confidence=confidence), motion_energy, brightness


def detect_face_heuristic(rgb: NDArray[np.uint8]) -> tuple[bool, GazeTarget | None]:
    """Fast zero-dependency skin-tone cluster detector (YCbCr bounds) for social presence."""
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.size == 0:
        return False, None
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y = 0.299 * r + 0.587 * g + 0.114 * b
    mask = (y > 60.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)
    frac = float(mask.mean())
    if frac < 0.04 or frac > 0.70:
        return False, None
    h, w = mask.shape
    ys, xs = np.indices((h, w), dtype=np.float32)
    count = float(mask.sum())
    cx = float((xs * mask).sum() / count)
    cy = float((ys * mask).sum() / count)
    nx = float(np.clip((cx / max(1, w - 1)) * 2.0 - 1.0, -1.0, 1.0))
    ny = float(np.clip((cy / max(1, h - 1)) * 2.0 - 1.0, -1.0, 1.0))
    return True, GazeTarget(x=nx, y=ny, confidence=min(1.0, frac * 4.0))


class LightweightVisionEncoder:
    """Zero-download, fast CPU spatial/color descriptor for offline testing and low-power mode."""

    def __init__(self, grid: int = 4) -> None:
        self._grid = grid
        self._dim = grid * grid * 3 + 16
        self._salience = SalienceTracker()

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_rgb(self, rgb: NDArray[np.uint8]) -> VisionObservation:
        gaze, motion, brightness = self._salience.update(rgb)
        has_face, face_gaze = detect_face_heuristic(rgb)
        if gaze is None and face_gaze is not None:
            gaze = face_gaze
        h, w, _ = rgb.shape
        gh = max(1, h // self._grid)
        gw = max(1, w // self._grid)
        cells: list[float] = []
        for gy in range(self._grid):
            for gx in range(self._grid):
                patch = rgb[gy * gh : (gy + 1) * gh, gx * gw : (gx + 1) * gw]
                mean_rgb = patch.mean(axis=(0, 1)) / 255.0 if patch.size else np.zeros(3)
                cells.extend(float(v) for v in mean_rgb)

        gray = rgb.mean(axis=2) / 255.0
        hist, _ = np.histogram(gray, bins=16, range=(0.0, 1.0), density=False)
        hist_norm = hist.astype(np.float32) / max(1.0, float(gray.size))
        vec = np.concatenate([np.asarray(cells, dtype=np.float32), hist_norm])
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm

        return VisionObservation(
            embedding=vec.tolist(),
            gaze_target=gaze,
            motion_energy=motion,
            brightness=brightness,
            has_face=has_face,
        )


class DinoV2VisionEncoder:
    """Frozen facebook/dinov2-small (21M, Apache-2.0) encoder with strict lazy loading."""

    def __init__(self, model_id: str = "facebook/dinov2-small", device: str | None = None) -> None:
        self._model_id = model_id
        self._requested_device = device
        self._processor: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._salience = SalienceTracker()

    @property
    def embedding_dim(self) -> int:
        return 384

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if self._requested_device:
            dev = self._requested_device
        elif torch.backends.mps.is_available():
            dev = "mps"
        elif torch.cuda.is_available():
            dev = "cuda"
        else:
            dev = "cpu"
        self._device = dev
        self._processor = AutoImageProcessor.from_pretrained(self._model_id)
        self._model = AutoModel.from_pretrained(self._model_id).to(dev)
        self._model.eval()

    def encode_rgb(self, rgb: NDArray[np.uint8]) -> VisionObservation:
        import torch
        from PIL import Image

        self._ensure_loaded()
        gaze, motion, brightness = self._salience.update(rgb)
        has_face, face_gaze = detect_face_heuristic(rgb)
        if gaze is None and face_gaze is not None:
            gaze = face_gaze
        image = Image.fromarray(rgb)
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
            cls = outputs.last_hidden_state[:, 0, :].squeeze(0).float().cpu().numpy()
        norm = float(np.linalg.norm(cls))
        if norm > 1e-8:
            cls = cls / norm
        return VisionObservation(
            embedding=cls.tolist(),
            gaze_target=gaze,
            motion_energy=motion,
            brightness=brightness,
            has_face=has_face,
        )
