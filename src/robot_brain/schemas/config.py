"""Central typed configuration for Robot Brain with consumer-hardware defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class BrainConfig(BaseModel):
    """Injectable runtime configuration (no global singletons)."""

    # Dimensions & cortical loop
    latent_dim: int = Field(default=256, gt=0)
    num_slots: int = Field(default=12, ge=2)
    max_loops: int = Field(default=8, ge=1)
    cortex_num_heads: int = Field(default=4, ge=1)
    cortex_ffn_mult: int = Field(default=2, ge=1)
    halt_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    convergence_eps: float = Field(default=1e-2, ge=0.0)
    surprise_gate_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    surprise_gate_slope: float = Field(default=6.0, gt=0.0)

    # Perception & compute backend
    vision_backend: Literal["lightweight", "dinov2"] = "lightweight"
    audio_backend: Literal["lightweight", "whisper"] = "lightweight"
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"

    # Loop timing
    tick_hz: float = Field(default=3.0, gt=0.0)
    brainstem_hz: float = Field(default=33.0, gt=0.0)
    face_broadcast_hz: float = Field(default=15.0, gt=0.0)

    # Hardware safety
    max_speed: float = Field(default=0.6, ge=0.0, le=1.0)
    heartbeat_ms: int = Field(default=30, ge=10)
    deadman_ms: int = Field(default=300, ge=50)
    cliff_recovery_ms: int = Field(default=500, ge=0)

    # Learning & neuromodulation
    hippocampus_write_surprise: float = Field(default=0.45, ge=0.0, le=1.0)
    hippocampus_min_novelty: float = Field(default=0.12, ge=0.0, le=2.0)
    hippocampus_top_k: int = Field(default=3, ge=1)
    dopamine_gamma: float = Field(default=0.9, ge=0.0, le=0.999)
    chirp_cooldown_s: float = Field(default=2.5, ge=0.0)
    wiggle_cooldown_s: float = Field(default=4.0, ge=0.0)

    # Sleep consolidation
    sleep_idle_seconds: float = Field(default=300.0, ge=1.0)
    sleep_recent_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    sleep_max_regression_ratio: float = Field(default=1.10, ge=1.0)

    # Local storage & bridge
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".local" / "share" / "robot-brain")
    bridge_host: str = "0.0.0.0"
    bridge_port: int = Field(default=8000, ge=1, le=65535)
    ssl_certfile: Path | None = None
    ssl_keyfile: Path | None = None

    # Optional local-only Broca's area LLM
    enable_language: bool = False
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    llm_allow_remote: bool = False
