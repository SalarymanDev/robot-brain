"""Differentiable Source-Filter Virtual Vocal Tract giving LOOI a coherent, fixed voice."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.modulation import NeuromodulatorState

NUM_MUSCLES = 6  # pitch_rel, jaw_open, tongue_front, lip_round, voicing, breath_noise


@dataclass(frozen=True)
class VocalAnatomy:
    """Frozen vocal-tract 'DNA' ensuring every sound belongs to the same coherent voice."""

    sample_rate: int = 16000
    frame_hop: int = 160  # 10 ms per control frame (100 Hz)
    num_harmonics: int = 24
    f0_min_hz: float = 260.0
    f0_max_hz: float = 580.0
    f1_min_hz: float = 380.0
    f1_max_hz: float = 1050.0
    f2_min_hz: float = 1050.0
    f2_max_hz: float = 2950.0
    f3_min_hz: float = 2800.0
    f3_max_hz: float = 3800.0
    bw1_hz: float = 65.0
    bw2_hz: float = 95.0
    bw3_hz: float = 145.0
    glottal_rolloff: float = 1.85
    inertia_ms: float = 45.0


class MuscleInertiaFilter(nn.Module):
    """Differentiable smooth low-pass filter enforcing physical jaw/tongue/vocal-fold inertia."""

    def __init__(self, frame_rate_hz: float = 100.0, inertia_ms: float = 70.0) -> None:
        super().__init__()
        kernel_frames = max(3, int(round((inertia_ms / 1000.0) * frame_rate_hz * 2.5)))
        if kernel_frames % 2 == 0:
            kernel_frames += 1
        t = torch.linspace(-2.0, 2.0, kernel_frames)
        kern = torch.exp(-0.5 * (t**2))
        kern = kern / kern.sum()
        # Depthwise conv kernel: (NUM_MUSCLES, 1, K)
        self.register_buffer("kernel", kern.view(1, 1, -1).repeat(NUM_MUSCLES, 1, 1))
        self.kernel: torch.Tensor
        self.pad = kernel_frames // 2

    def forward(self, muscles: torch.Tensor) -> torch.Tensor:
        """Smooth (B, T, 6) raw muscle commands into physically realizable trajectories."""
        x = muscles.transpose(1, 2)  # (B, 6, T)
        x_pad = F.pad(x, (self.pad, self.pad), mode="replicate")
        smoothed = F.conv1d(x_pad, self.kernel, groups=NUM_MUSCLES)
        return smoothed.transpose(1, 2)


class DifferentiableVocalTract(nn.Module):
    """Differentiable Source-Filter formant synthesizer with neuromodulator coupling."""

    def __init__(self, anatomy: VocalAnatomy | None = None) -> None:
        super().__init__()
        self.anatomy = anatomy or VocalAnatomy()
        frame_hz = self.anatomy.sample_rate / self.anatomy.frame_hop
        self.inertia = MuscleInertiaFilter(
            frame_rate_hz=frame_hz, inertia_ms=self.anatomy.inertia_ms
        )

        harmonics = torch.arange(1, self.anatomy.num_harmonics + 1, dtype=torch.float32)
        self.register_buffer("harmonics", harmonics)
        self.harmonics: torch.Tensor

        # Fixed high-frequency fricative/breath shaping filterbank (8 consonant bands 2.2-6.2 kHz)
        fricative_freqs = torch.linspace(2200.0, 6200.0, 8, dtype=torch.float32)
        self.register_buffer("fricative_freqs", fricative_freqs)
        self.fricative_freqs: torch.Tensor

    def decode_formants(
        self,
        muscles_smooth: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
    ) -> dict[str, torch.Tensor]:
        """Map smoothed [0, 1] muscle controls -> physical f0, F1, F2, F3, voicing, breath."""
        a = self.anatomy
        m = muscles_smooth.clamp(0.0, 1.0)

        pitch_rel = m[..., 0]
        jaw_open = m[..., 1]
        tongue_front = m[..., 2]
        lip_round = m[..., 3]
        voicing = m[..., 4]
        breath = m[..., 5]

        # Subtle physiological coupling to LOOI's live neuromodulators
        pitch_shift = 0.0
        brightness_boost = 0.0
        energy_scale = 1.0
        if neuromodulators is not None:
            boredom = max(0.0, -neuromodulators.curiosity_boredom)
            pitch_shift = (
                0.10 * neuromodulators.startle
                + 0.06 * max(0.0, neuromodulators.dopamine_fast)
                - 0.10 * boredom
            )
            brightness_boost = 0.15 * max(0.0, neuromodulators.dopamine_fast) - 0.15 * boredom
            energy_scale = max(
                0.45, min(1.15, 1.0 + 0.15 * neuromodulators.arousal - 0.35 * boredom)
            )

        eff_pitch = (pitch_rel + pitch_shift).clamp(0.0, 1.0)
        # Log-linear pitch mapping feels perceptually uniform
        log_f0 = math.log(a.f0_min_hz) + eff_pitch * (math.log(a.f0_max_hz) - math.log(a.f0_min_hz))
        f0 = torch.exp(log_f0)

        f1 = a.f1_min_hz + jaw_open * (a.f1_max_hz - a.f1_min_hz)
        # Lip rounding lowers F2 and F3 slightly, matching human articulatory acoustics
        f2_raw = a.f2_min_hz + tongue_front * (a.f2_max_hz - a.f2_min_hz)
        f2 = (f2_raw * (1.0 - 0.18 * lip_round)).clamp(a.f2_min_hz * 0.85, a.f2_max_hz)
        f3 = (a.f3_min_hz + (1.0 - lip_round) * (a.f3_max_hz - a.f3_min_hz)) * (
            1.0 + 0.06 * brightness_boost
        )

        return {
            "f0": f0,
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "voicing": (voicing * energy_scale).clamp(0.0, 1.0),
            "breath": (breath * energy_scale).clamp(0.0, 1.0),
        }

    def forward(
        self,
        raw_muscles: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
        deterministic_noise: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Synthesize 16 kHz mono audio (B, T * hop) from (B, T, 6) muscle controls."""
        a = self.anatomy
        smooth = self.inertia(raw_muscles.clamp(0.0, 1.0))
        params = self.decode_formants(smooth, neuromodulators=neuromodulators)

        bsz, n_frames, _ = smooth.shape
        n_samples = n_frames * a.frame_hop
        device = raw_muscles.device

        def upsample(x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(
                x.unsqueeze(1), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)

        f0_s = upsample(params["f0"])  # (B, N)
        f1_s = upsample(params["f1"])
        f2_s = upsample(params["f2"])
        f3_s = upsample(params["f3"])
        voicing_s = upsample(params["voicing"])
        breath_s = upsample(params["breath"])

        # Phase-continuous glottal harmonic source shaped by 3 Lorentzian formant resonators
        dphase = (2.0 * math.pi * f0_s) / float(a.sample_rate)
        base_phase = torch.cumsum(dphase, dim=-1)  # (B, N)

        h = self.harmonics.view(1, -1, 1)  # (1, H, 1)
        f_h = f0_s.unsqueeze(1) * h  # (B, H, N)
        nyquist_mask = (f_h < 0.46 * a.sample_rate).float()

        glottal = (1.0 / (h**a.glottal_rolloff)) * nyquist_mask
        # Sharper vocal-tract formant resonances (no flat buzz floor!) so vowels are distinct
        g1 = 1.0 / (((f_h - f1_s.unsqueeze(1)) / a.bw1_hz) ** 2 + 1.0)
        g2 = 1.0 / (((f_h - f2_s.unsqueeze(1)) / a.bw2_hz) ** 2 + 1.0)
        g3 = 1.0 / (((f_h - f3_s.unsqueeze(1)) / a.bw3_hz) ** 2 + 1.0)

        # Combine resonant peaks with gentle fundamental body warmth (h == 1)
        body = (h == 1).float() * 0.35
        amps = glottal * (body + 1.35 * g1 + 1.15 * g2 + 0.55 * g3)
        voiced = (amps * torch.sin(base_phase.unsqueeze(1) * h)).sum(dim=1)
        voiced = voiced * (voicing_s**1.5) * 0.55

        # Soft shaped breath / consonant frication bursts (for s/sh/h/t/p consonant color)
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(1337)
            raw_noise = torch.randn(bsz, n_samples, generator=gen).to(device)
        else:
            raw_noise = torch.randn(bsz, n_samples, device=device)

        hp_noise = raw_noise - F.avg_pool1d(
            F.pad(raw_noise.unsqueeze(1), (2, 2), mode="reflect"), kernel_size=5, stride=1
        ).squeeze(1)
        t_sec = torch.arange(n_samples, device=device, dtype=torch.float32) / float(a.sample_rate)
        fricative_env = torch.sin(2.0 * math.pi * f2_s * t_sec.unsqueeze(0))
        breath_sig = (0.55 * hp_noise + 0.45 * hp_noise * fricative_env) * (breath_s**1.5) * 0.18

        audio = voiced + breath_sig

        # Soft fade-in / fade-out envelope (15 ms) to guarantee click-free edges
        fade_len = min(int(0.015 * a.sample_rate), n_samples // 4)
        if fade_len > 1:
            ramp = torch.linspace(0.0, 1.0, fade_len, device=device)
            env = torch.ones(n_samples, device=device)
            env[:fade_len] = ramp
            env[-fade_len:] = torch.flip(ramp, dims=[0])
            audio = audio * env.unsqueeze(0)

        # Soft limiter preserving gradients cleanly inside (-1, 1)
        audio = torch.tanh(audio * 1.15) * 0.92
        return audio, params
