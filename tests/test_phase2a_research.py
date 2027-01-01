"""Phase 2A tests: fixed-depth baseline parity, PonderNet halting & ablation harness (#13)."""

from __future__ import annotations

from pathlib import Path

import torch

from robot_brain.cortex import (
    AdaptiveLoopedTransformer,
    FixedDepthTransformerBaseline,
    count_parameters,
)
from robot_brain.runtime import BrainOrchestrator
from robot_brain.runtime.cli import main as cli_main
from robot_brain.runtime.evals import run_ablation_eval, summarize_sessions
from robot_brain.schemas.config import BrainConfig


def test_fixed_depth_baseline_is_parameter_matched_to_looped_block() -> None:
    fixed = FixedDepthTransformerBaseline(latent_dim=64, num_heads=4, ffn_mult=2)
    looped = AdaptiveLoopedTransformer(latent_dim=64, num_heads=4, ffn_mult=2, max_loops=6)
    p_fixed = count_parameters(fixed)
    p_looped = count_parameters(looped)
    # Within 1% (only the tiny 65-param halt_head + 2 scalar gates differ)
    assert abs(p_looped - p_fixed) / p_fixed < 0.01


def test_pondernet_loss_trains_halting_head_with_finite_gradients() -> None:
    torch.manual_seed(0)
    model = AdaptiveLoopedTransformer(latent_dim=32, num_heads=4, ffn_mult=2, max_loops=5)
    z0 = torch.randn(16, 32)
    z1 = torch.randn(16, 32)

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss0, steps0, kl0 = model.pondernet_loss(z0, z1)
    assert kl0 >= 0.0
    assert 1.0 <= steps0 <= 5.0

    for _ in range(8):
        opt.zero_grad()
        loss, _, _ = model.pondernet_loss(z0, z1)
        loss.backward()  # type: ignore[no-untyped-call]
        assert model.halt_head.weight.grad is not None
        assert torch.all(torch.isfinite(model.halt_head.weight.grad))
        opt.step()

    loss1, _, _ = model.pondernet_loss(z0, z1)
    assert float(loss1.item()) < float(loss0.item())

    # Inference in pondernet halting mode runs cleanly
    seq = torch.stack([z0[0], z0[0] * 0.5], dim=0).unsqueeze(0)
    res = model.forward_loops(seq, halting_mode="pondernet", gate_drive=0.6)
    assert 1 <= res.loop_depth <= 5


def test_phase2a_ablation_harness_synthetic_and_cli() -> None:
    report = run_ablation_eval(dim=32, steps=20, max_loops=4)
    assert len(report.models) == 3
    names = [m.name for m in report.models]
    assert names == ["FixedDepthBaseline", "Looped (Heuristic)", "Looped (PonderNet)"]
    md = report.to_markdown()
    assert "Phase 2A Ablation Report" in md
    assert "Looped (PonderNet)" in md
    cli_main(["eval", "--ablation", "--fast"])


async def test_longitudinal_multi_session_report_and_capture_ablation(tmp_path: Path) -> None:
    s1 = tmp_path / "day1.jsonl"
    s2 = tmp_path / "day2.jsonl"
    for idx, cap in enumerate((s1, s2), start=1):
        cfg = BrainConfig(
            latent_dim=32,
            num_slots=6,
            max_loops=4,
            cortex_num_heads=4,
            device="cpu",
            tick_hz=30.0,
            data_dir=tmp_path / f"data_{idx}",
        )
        orch = BrainOrchestrator(cfg, sim=True, record_path=cap, start_bridge=False)
        await orch.run(duration_s=0.25)

    long_rep = summarize_sessions([s1, s2])
    assert len(long_rep.sessions) == 2
    assert long_rep.sessions[0].ticks > 0
    assert "Longitudinal Multi-Day" in long_rep.to_markdown()

    # Real capture file feeds straight into ablation eval!
    cap_ablation = run_ablation_eval(session_path=s1, steps=10, max_loops=3)
    assert cap_ablation.source == "capture:day1.jsonl"
    assert cap_ablation.latent_dim == 32
