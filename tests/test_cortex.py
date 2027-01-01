"""Tests for Frontal Cortex: surprise gate, PFC slots, and looped transformer (Issue #5)."""

from __future__ import annotations

import numpy as np
import torch

from robot_brain.cortex import FrontalCortex
from robot_brain.schemas.config import BrainConfig
from robot_brain.senses import SyntheticSensorySource


def test_cortex_long_run_stability_and_extrapolation() -> None:
    """10,000-tick-style stability (fast 1,500-tick CI run + 2x K extrapolation)."""
    cfg = BrainConfig(latent_dim=64, num_slots=8, max_loops=4, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    src = SyntheticSensorySource(latent_dim=64, seed=11)

    norms: list[float] = []
    for t in range(1500):
        frame = src.next_frame(ts_ms=t * 300)
        out = cortex.tick(frame)
        arr = np.asarray(out.working_memory_summary, dtype=np.float32)
        assert np.all(np.isfinite(arr))
        norms.append(float(np.linalg.norm(arr)))
        assert norms[-1] <= 1.05
        assert 1 <= out.loop_depth <= cfg.max_loops

    # Test-time loop extrapolation (3x training max_loops) remains bounded & finite
    novel = src.make_frame("novel_object", concept="teapot", ts_ms=999_999)
    extrap = cortex.tick(novel, max_loops_override=12)
    assert np.all(np.isfinite(extrap.working_memory_summary))
    assert float(np.linalg.norm(extrap.working_memory_summary)) <= 1.05
    assert 1 <= extrap.loop_depth <= 12


def test_surprise_gating_static_vs_novel_compute_savings() -> None:
    cfg = BrainConfig(latent_dim=64, num_slots=8, max_loops=6, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    src = SyntheticSensorySource(latent_dim=64, seed=21)

    # Warm up on static desk
    static_surprises: list[float] = []
    static_loops: list[int] = []
    for t in range(40):
        frame = src.make_frame("static_desk", noise_std=0.002, ts_ms=t * 300)
        out = cortex.tick(frame)
        if t >= 15:
            static_surprises.append(out.surprise_norm)
            static_loops.append(out.loop_depth)

    # Inject sudden novel object
    novel = src.make_frame("novel_object", concept="yellow_duck", gaze=(0.4, -0.2), ts_ms=99_000)
    novel_out = cortex.tick(novel)

    assert np.mean(static_surprises) < 0.25
    assert np.mean(static_loops) <= 2.0
    assert novel_out.surprise_norm > 0.55
    assert novel_out.input_gate > 0.70
    assert novel_out.loop_depth >= 2


def test_predictor_and_looped_block_gradient_step_reduces_loss() -> None:
    cfg = BrainConfig(latent_dim=64, num_slots=8, max_loops=4, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    torch.manual_seed(0)

    w_prev = torch.randn(16, 64)
    z_next = torch.randn(16, 64)
    a_idx = torch.zeros(16, dtype=torch.long)

    opt_p = torch.optim.Adam(cortex.predictor.parameters(), lr=1e-2)
    loss_p0 = float(cortex.predictor.prediction_loss(w_prev, a_idx, z_next).item())
    for _ in range(5):
        opt_p.zero_grad()
        loss = cortex.predictor.prediction_loss(w_prev, a_idx, z_next)
        loss.backward()
        opt_p.step()
    loss_p1 = float(cortex.predictor.prediction_loss(w_prev, a_idx, z_next).item())
    assert loss_p1 < loss_p0

    opt_l = torch.optim.Adam(cortex.looped_block.parameters(), lr=5e-3)
    loss_l0 = float(cortex.looped_block.self_supervised_loss(w_prev, z_next, num_loops=3).item())
    for _ in range(5):
        opt_l.zero_grad()
        loss = cortex.looped_block.self_supervised_loss(w_prev, z_next, num_loops=3)
        loss.backward()
        opt_l.step()
    loss_l1 = float(cortex.looped_block.self_supervised_loss(w_prev, z_next, num_loops=3).item())
    assert loss_l1 < loss_l0
