"""Tests & continual-learning anti-forgetting benchmark for Loop 3 Sleep (Issue #8)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import torch

from robot_brain.cortex import FrontalCortex
from robot_brain.memory import Hippocampus
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.memory import Episode
from robot_brain.sleep import SleepConsolidator, SleepManager


def _make_env_episodes(
    rng: np.random.Generator,
    dim: int,
    prefix: str,
    count: int,
    *,
    shift_matrix: np.ndarray,
    consolidated: bool = False,
) -> list[Episode]:
    eps: list[Episode] = []
    base = rng.standard_normal(dim).astype(np.float32)
    base /= float(np.linalg.norm(base)) + 1e-8
    for i in range(count):
        z0 = base + rng.normal(0.0, 0.15, size=dim).astype(np.float32)
        z0 /= float(np.linalg.norm(z0)) + 1e-8
        z1 = z0 @ shift_matrix
        z1 /= float(np.linalg.norm(z1)) + 1e-8
        eps.append(
            Episode(
                episode_id=f"{prefix}-{i}",
                ts_ms=1000 + i,
                unified_vec=[float(x) for x in z0.tolist()],
                next_unified_vec=[float(x) for x in z1.tolist()],
                action_kind="idle",
                surprise=0.7,
                salience=0.7,
                label=prefix,
                consolidated=consolidated,
            )
        )
    return eps


def test_sleep_habituation_and_rollback_safety(tmp_path: Path) -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    dim = 32
    cfg = BrainConfig(latent_dim=dim, num_slots=6, max_loops=4, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    hippo = Hippocampus(tmp_path / "mem.sqlite")
    try:
        mat_b = rng.standard_normal((dim, dim)).astype(np.float32)
        for ep in _make_env_episodes(rng, dim, "envB", 30, shift_matrix=mat_b):
            hippo.store.add_episode(ep)

        consolidator = SleepConsolidator(
            cortex, hippo, checkpoint_dir=tmp_path / "ckpts", predictor_lr=2e-2
        )
        report = consolidator.run_cycle(num_steps=30, batch_size=16)
        assert report.promoted is True
        assert report.rolled_back is False
        assert report.post_recent_loss < report.pre_recent_loss * 0.7

        # Rollback safety: deliberately corrupted update must revert cleanly
        before_weight = cortex.predictor.residual_scale.detach().clone()
        bad_report = consolidator.run_cycle(num_steps=2, batch_size=8, corrupt_after_train=True)
        assert bad_report.rolled_back is True
        assert bad_report.promoted is False
        assert torch.allclose(cortex.predictor.residual_scale, before_weight)
    finally:
        hippo.close()


def test_sleep_interleaved_replay_beats_naive_sequential_forgetting(tmp_path: Path) -> None:
    """Sequential A -> B -> C benchmark: 50/50 interleaved replay retains A far better."""
    dim = 32
    rng = np.random.default_rng(101)
    # Three distinct transition dynamics over overlapping/shared subspaces (hard continual learning)
    mat_a = rng.standard_normal((dim, dim)).astype(np.float32)
    mat_b = rng.standard_normal((dim, dim)).astype(np.float32)
    mat_c = rng.standard_normal((dim, dim)).astype(np.float32)

    eps_a = _make_env_episodes(rng, dim, "envA", 32, shift_matrix=mat_a, consolidated=False)
    eps_b = _make_env_episodes(rng, dim, "envB", 32, shift_matrix=mat_b, consolidated=False)
    eps_c = _make_env_episodes(rng, dim, "envC", 32, shift_matrix=mat_c, consolidated=False)

    # 1) Interleaved 50/50 Sleep Consolidation
    torch.manual_seed(42)
    cfg = BrainConfig(latent_dim=dim, num_slots=6, max_loops=3, cortex_num_heads=4)
    cortex_sleep = FrontalCortex(cfg, device="cpu")
    hippo_sleep = Hippocampus(tmp_path / "sleep.sqlite")
    consolidator = SleepConsolidator(
        cortex_sleep,
        hippo_sleep,
        checkpoint_dir=tmp_path / "ckpt_sleep",
        recent_ratio=0.5,
        max_regression_ratio=2.5,
        predictor_lr=2e-2,
    )
    for ep in eps_a:
        hippo_sleep.store.add_episode(ep)
    consolidator.run_cycle(num_steps=45, batch_size=16)
    for ep in eps_b:
        hippo_sleep.store.add_episode(ep)
    consolidator.run_cycle(num_steps=45, batch_size=16)
    for ep in eps_c:
        hippo_sleep.store.add_episode(ep)
    consolidator.run_cycle(num_steps=45, batch_size=16)
    interleaved_loss_a = consolidator.evaluate_predictor_loss(eps_a)
    hippo_sleep.close()

    # 2) Naive sequential SGD (recent_ratio=1.0, only trains on newest env)
    torch.manual_seed(42)
    cortex_naive = FrontalCortex(cfg, device="cpu")
    hippo_naive = Hippocampus(tmp_path / "naive.sqlite")
    naive_runner = SleepConsolidator(
        cortex_naive,
        hippo_naive,
        checkpoint_dir=tmp_path / "ckpt_naive",
        recent_ratio=1.0,
        max_regression_ratio=10.0,
        predictor_lr=2e-2,
    )
    for ep in eps_a:
        hippo_naive.store.add_episode(ep)
    naive_runner.run_cycle(num_steps=45, batch_size=16)
    for ep in eps_b:
        hippo_naive.store.add_episode(ep)
    naive_runner.run_cycle(num_steps=45, batch_size=16)
    for ep in eps_c:
        hippo_naive.store.add_episode(ep)
    naive_runner.run_cycle(num_steps=45, batch_size=16)
    naive_loss_a = naive_runner.evaluate_predictor_loss(eps_a)
    hippo_naive.close()

    assert interleaved_loss_a < naive_loss_a * 0.6


async def test_sleep_manager_interrupts_cleanly_within_1s(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    dim = 32
    cfg = BrainConfig(latent_dim=dim, num_slots=6, max_loops=3, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    hippo = Hippocampus(tmp_path / "wake.sqlite")
    try:
        mat = rng.standard_normal((dim, dim)).astype(np.float32)
        for ep in _make_env_episodes(rng, dim, "envW", 24, shift_matrix=mat):
            hippo.store.add_episode(ep)
        cons = SleepConsolidator(cortex, hippo, checkpoint_dir=tmp_path / "ckpt_wake")
        mgr = SleepManager(cons, idle_threshold_s=1.0)
        mgr.start_sleep(num_steps=200, batch_size=16)
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        report = await mgr.wake()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert report is not None
        assert not mgr.is_sleeping
    finally:
        hippo.close()
