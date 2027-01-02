"""Tests for Developmental Vocal Babbling, Virtual Vocal Tract, VTLN Loss, and Learner."""

from __future__ import annotations

from pathlib import Path

import torch

from robot_brain.runtime.cli import main as cli_main
from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.vocal import (
    NUM_MUSCLES,
    DifferentiableVocalTract,
    MuscleInertiaFilter,
    VocalAnatomy,
    VocalLearner,
    VocalTargetStore,
    estimate_auto_vtln_warp,
    load_wav,
    make_synthetic_speech_targets,
    save_wav,
    vocal_imitation_loss,
)


def test_vocal_tract_enforces_fixed_anatomy_bounds_and_smooth_inertia() -> None:
    anatomy = VocalAnatomy()
    tract = DifferentiableVocalTract(anatomy)
    inertia = MuscleInertiaFilter(
        frame_rate_hz=anatomy.sample_rate / anatomy.frame_hop,
        inertia_ms=anatomy.inertia_ms,
    )

    # Sharp step impulse in muscle controls must be smoothed by physical muscle inertia
    step = torch.zeros(1, 50, NUM_MUSCLES)
    step[0, 25:, :] = 1.0
    smooth = inertia(step)
    raw_max_jump = float((step[:, 1:, :] - step[:, :-1, :]).abs().max().item())
    smooth_max_jump = float((smooth[:, 1:, :] - smooth[:, :-1, :]).abs().max().item())
    assert smooth_max_jump < raw_max_jump * 0.80

    # Even extreme random muscle inputs stay strictly inside LOOI's vocal anatomy manifold
    torch.manual_seed(0)
    rand_muscles = torch.rand(2, 60, NUM_MUSCLES)
    audio, params = tract(rand_muscles)
    assert audio.shape == (2, 60 * anatomy.frame_hop)
    assert torch.all(torch.isfinite(audio))
    assert float(audio.abs().max().item()) <= 1.0
    assert float(params["f0"].min().item()) >= anatomy.f0_min_hz - 1e-3
    assert float(params["f0"].max().item()) <= anatomy.f0_max_hz + 1e-3

    # Neuromodulator coupling: startle raises pitch vs sleepy boredom
    neutral_m = torch.full((1, 40, NUM_MUSCLES), 0.5)
    _, p_sleepy = tract(neutral_m, neuromodulators=NeuromodulatorState(curiosity_boredom=-0.9))
    _, p_startled = tract(neutral_m, neuromodulators=NeuromodulatorState(startle=0.9))
    assert float(p_startled["f0"].mean().item()) > float(p_sleepy["f0"].mean().item())


def test_wav_roundtrip_and_target_store_persistence(tmp_path: Path) -> None:
    store = VocalTargetStore(tmp_path / "targets")
    targets = make_synthetic_speech_targets(store, num_frames=40)
    assert len(targets) == 3
    assert [t.label for t in store.list_targets()] == ["hello", "boop", "mug"]

    wav = store.load_target_audio(targets[0])
    assert wav.ndim == 1
    assert wav.shape[0] == 40 * VocalAnatomy().frame_hop
    assert torch.all(torch.isfinite(wav))

    copy_path = save_wav(tmp_path / "copy.wav", wav)
    reloaded = load_wav(copy_path)
    assert torch.allclose(wav, reloaded, atol=1e-3)


def test_babble_to_imitation_differentiable_training_converges(tmp_path: Path) -> None:
    torch.manual_seed(42)
    store = VocalTargetStore(tmp_path / "targets")
    make_synthetic_speech_targets(store, num_frames=80)

    learner = VocalLearner(lr=2.5e-2)
    report = learner.train_on_store(store, steps=60)

    assert report.num_targets == 3
    assert report.final_loss < report.initial_loss * 0.60
    assert report.reduction_pct >= 40.0

    # Checkpoint save & reload preserves exact synthesis output
    ckpt = learner.save_checkpoint(tmp_path / "vocal_motor.pt")
    before_reload = learner.synthesize_label("hello", num_frames=80)

    learner2 = VocalLearner()
    learner2.load_checkpoint(ckpt)
    after_reload = learner2.synthesize_label("hello", num_frames=80)
    assert torch.allclose(before_reload, after_reload, atol=1e-5)


def test_vocal_cli_babble_and_synthetic_train(tmp_path: Path) -> None:
    babble_wav = tmp_path / "out_babble.wav"
    cli_main(
        [
            "vocal",
            "--data-dir",
            str(tmp_path / "data"),
            "babble",
            "--mood",
            "happy",
            "--seconds",
            "0.4",
            "--out",
            str(babble_wav),
        ]
    )
    assert babble_wav.exists() and babble_wav.stat().st_size > 1000

    samples_dir = tmp_path / "samples"
    cli_main(
        [
            "vocal",
            "--data-dir",
            str(tmp_path / "data"),
            "train",
            "--synthetic",
            "--steps",
            "20",
            "--out-dir",
            str(samples_dir),
        ]
    )
    assert (samples_dir / "hello_before.wav").exists()
    assert (samples_dir / "hello_after.wav").exists()


def test_speaker_invariant_auto_vtln_and_cmn_delta_loss() -> None:
    voiced = torch.ones(1, 50)
    deep_male_f0 = torch.full((1, 50), 115.0)
    high_female_f0 = torch.full((1, 50), 220.0)

    warp_male = estimate_auto_vtln_warp(
        deep_male_f0, voiced, anatomy_f0_min_hz=235.0, anatomy_f0_max_hz=435.0
    )
    warp_female = estimate_auto_vtln_warp(
        high_female_f0, voiced, anatomy_f0_min_hz=235.0, anatomy_f0_max_hz=435.0
    )
    assert warp_male > warp_female + 0.08
    assert 1.15 <= warp_male <= 1.32

    t = torch.linspace(0.0, 0.5, 8000)
    a = 0.5 * torch.sin(2.0 * 3.14159 * 240.0 * t)
    b = 0.5 * torch.sin(2.0 * 3.14159 * 240.0 * t)
    loss, metrics = vocal_imitation_loss(a, b, target_vtln_warp=None)
    assert torch.isfinite(loss)
    assert {"cmn", "delta", "vtln_warp"}.issubset(metrics.keys())
