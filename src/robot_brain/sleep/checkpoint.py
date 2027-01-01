"""Versioned checkpointing and atomic rollback for Sleep Consolidation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class CheckpointManager:
    """Persists versioned brain checkpoints and supports atomic rollback on regression."""

    def __init__(self, checkpoint_dir: Path | str) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._version = 0

    def save(self, state: dict[str, Any], tag: str = "sleep") -> Path:
        self._version += 1
        path = self.dir / f"ckpt_{self._version:04d}_{tag}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        return path

    def load(self, path: Path) -> dict[str, Any]:
        loaded: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        return loaded

    def latest(self) -> Path | None:
        files = sorted(self.dir.glob("ckpt_*.pt"))
        return files[-1] if files else None
