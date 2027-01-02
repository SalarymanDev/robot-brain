"""Differentiable Klatt + DDSP Virtual Vocal Tract for intelligible, coherent creature speech."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.modulation import NeuromodulatorState

NUM_NOISE_BANDS = 16
# Controls per 10 ms frame:
#   0: pitch_rel, 1: voicing, 2: f1, 3: f2, 4: f3, 5: f4,
#   6: nasal_amp, 7: glottal_tilt, 8..23: 16-band DDSP consonant/fricative noise gains
NUM_MUSCLES = 8 + NUM_NOISE_BANDS


@dataclass(frozen=True)
class VocalAnatomy:
    """Frozen vocal-tract 'DNA' locking every vocalization to LOOI's coherent voice."""

    sample_rate: int = 16000
    frame_hop: int = 160  # 10 ms frames (100 Hz)
    num_harmonics: int = 36
    # Dense enough harmonics (~200-360 Hz) to clearly resolve F1/F2 vowels while sounding small/cute
    f0_min_hz: float = 195.0
    f0_max_hz: float = 380.0
    f1_min_hz: float = 280.0
    f1_max_hz: float = 1050.0
    f2_min_hz: float = 850.0
    f2_max_hz: float = 2950.0
    f3_min_hz: float = 2250.0
    f3_max_hz: float = 3850.0
    f4_min_hz: float = 3400.0
    f4_max_hz: float = 4900.0
    bw1_hz: float = 70.0
    bw2_hz: float = 105.0
    bw3_hz: float = 155.0
    bw4_hz: float = 220.0
    inertia_ms: float = (
        16.0  # Fast enough for crisp plosives/consonants, smooth enough for zero clicks
    )
    rolloff_min: float = 1.30  # Brightest glottal harmonic rolloff (tilt = 1)
    rolloff_max: float = 2.15  # Warmest glottal harmonic rolloff (tilt = 0)
    voiced_gain: float = 0.55
    noise_gain: float = 0.32
    phase_mode: str = "linear"  # "linear" (buzzy pulse) or "schroeder" (smooth organic)
    vtln_warp: float = 1.12  # Recommended VTLN warp matching this tract length


VOCAL_PROFILES: dict[str, VocalAnatomy] = {
    "baseline_v2": VocalAnatomy(),
    "smooth_phase": VocalAnatomy(
        rolloff_min=1.75,
        rolloff_max=2.50,
        noise_gain=0.22,
        phase_mode="schroeder",
    ),
    "warm_natural": VocalAnatomy(
        f0_min_hz=155.0,
        f0_max_hz=315.0,
        f1_min_hz=265.0,
        f1_max_hz=960.0,
        f2_min_hz=820.0,
        f2_max_hz=2750.0,
        f3_min_hz=2180.0,
        f3_max_hz=3680.0,
        bw1_hz=110.0,
        bw2_hz=155.0,
        bw3_hz=215.0,
        bw4_hz=285.0,
        inertia_ms=18.0,
        rolloff_min=1.85,
        rolloff_max=2.65,
        noise_gain=0.22,
        phase_mode="schroeder",
        vtln_warp=1.04,
    ),
    "soft_child": VocalAnatomy(
        f0_min_hz=220.0,
        f0_max_hz=420.0,
        f1_min_hz=330.0,
        f1_max_hz=1150.0,
        f2_min_hz=1000.0,
        f2_max_hz=3200.0,
        f3_min_hz=2500.0,
        f3_max_hz=4100.0,
        bw1_hz=100.0,
        bw2_hz=140.0,
        bw3_hz=200.0,
        bw4_hz=270.0,
        inertia_ms=16.0,
        rolloff_min=1.80,
        rolloff_max=2.55,
        noise_gain=0.22,
        phase_mode="schroeder",
        vtln_warp=1.16,
    ),
    "tiny_sprite": VocalAnatomy(
        f0_min_hz=265.0,
        f0_max_hz=480.0,
        f1_min_hz=380.0,
        f1_max_hz=1250.0,
        f2_min_hz=1150.0,
        f2_max_hz=3450.0,
        f3_min_hz=2750.0,
        f3_max_hz=4300.0,
        bw1_hz=90.0,
        bw2_hz=125.0,
        bw3_hz=180.0,
        bw4_hz=245.0,
        inertia_ms=15.0,
        rolloff_min=1.70,
        rolloff_max=2.45,
        noise_gain=0.24,
        phase_mode="schroeder",
        vtln_warp=1.24,
    ),
    "mellow_buddy": VocalAnatomy(
        f0_min_hz=120.0,
        f0_max_hz=255.0,
        f1_min_hz=250.0,
        f1_max_hz=900.0,
        f2_min_hz=780.0,
        f2_max_hz=2550.0,
        f3_min_hz=2100.0,
        f3_max_hz=3500.0,
        bw1_hz=115.0,
        bw2_hz=160.0,
        bw3_hz=220.0,
        bw4_hz=290.0,
        inertia_ms=20.0,
        rolloff_min=1.95,
        rolloff_max=2.75,
        noise_gain=0.19,
        phase_mode="schroeder",
        vtln_warp=0.96,
    ),
}


class MuscleInertiaFilter(nn.Module):
    """Differentiable short articulatory smoother preventing clicks while preserving crisp stops."""

    def __init__(self, frame_rate_hz: float = 100.0, inertia_ms: float = 16.0) -> None:
        super().__init__()
        kernel_frames = max(3, int(round((inertia_ms / 1000.0) * frame_rate_hz * 2.0)))
        if kernel_frames % 2 == 0:
            kernel_frames += 1
        t = torch.linspace(-1.8, 1.8, kernel_frames)
        kern = torch.exp(-0.5 * (t**2))
        kern = kern / kern.sum()
        self.register_buffer("kernel", kern.view(1, 1, -1).repeat(NUM_MUSCLES, 1, 1))
        self.kernel: torch.Tensor
        self.pad = kernel_frames // 2

    def forward(self, muscles: torch.Tensor) -> torch.Tensor:
        x = muscles.transpose(1, 2)  # (B, C, T)
        x_pad = F.pad(x, (self.pad, self.pad), mode="replicate")
        smoothed = F.conv1d(x_pad, self.kernel, groups=NUM_MUSCLES)
        return smoothed.transpose(1, 2)


class DifferentiableVocalTract(nn.Module):
    """Hybrid Klatt 4-formant harmonic + 16-band DDSP filtered-noise differentiable vocal tract."""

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

        # Fixed harmonic phase offsets: linear (buzzy pulse) vs Schroeder (smooth dispersed phase)
        if self.anatomy.phase_mode == "schroeder":
            idx = torch.arange(self.anatomy.num_harmonics, dtype=torch.float32)
            phase_offsets = math.pi * idx * (idx + 1.0) / float(self.anatomy.num_harmonics)
        else:
            phase_offsets = torch.linspace(0.0, math.pi * 0.75, self.anatomy.num_harmonics)
        self.register_buffer("phase_offsets", phase_offsets)
        self.phase_offsets: torch.Tensor

        # STFT filterbank mapping 16 log-spaced consonant noise bands -> 129 FFT bins (n_fft=256)
        self._noise_fft = 256
        n_bins = self._noise_fft // 2 + 1
        freqs = torch.linspace(0.0, self.anatomy.sample_rate / 2.0, n_bins)
        edges = torch.logspace(math.log10(250.0), math.log10(7600.0), NUM_NOISE_BANDS + 2)
        band_mat = torch.zeros(NUM_NOISE_BANDS, n_bins)
        for b in range(NUM_NOISE_BANDS):
            lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
            up = (freqs - lo) / (mid - lo + 1e-6)
            dn = (hi - freqs) / (hi - mid + 1e-6)
            band_mat[b] = torch.clamp(torch.minimum(up, dn), min=0.0)
        self.register_buffer("noise_band_mat", band_mat)
        self.noise_band_mat: torch.Tensor
        self.register_buffer("noise_window", torch.hann_window(self._noise_fft))
        self.noise_window: torch.Tensor

    def decode_formants(
        self,
        muscles_smooth: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
    ) -> dict[str, torch.Tensor]:
        a = self.anatomy
        m = muscles_smooth.clamp(0.0, 1.0)

        pitch_rel = m[..., 0]
        voicing = m[..., 1]
        f1_c = m[..., 2]
        f2_c = m[..., 3]
        f3_c = m[..., 4]
        f4_c = m[..., 5]
        nasal = m[..., 6]
        tilt = m[..., 7]
        noise_bands = m[..., 8:]

        pitch_shift = 0.0
        energy_scale = 1.0
        tilt_shift = 0.0
        if neuromodulators is not None:
            boredom = max(0.0, -neuromodulators.curiosity_boredom)
            pitch_shift = (
                0.12 * neuromodulators.startle
                + 0.07 * max(0.0, neuromodulators.dopamine_fast)
                - 0.12 * boredom
            )
            tilt_shift = 0.15 * max(0.0, neuromodulators.dopamine_fast) - 0.15 * boredom
            energy_scale = max(
                0.45, min(1.15, 1.0 + 0.15 * neuromodulators.arousal - 0.35 * boredom)
            )

        eff_pitch = (pitch_rel + pitch_shift).clamp(0.0, 1.0)
        log_f0 = math.log(a.f0_min_hz) + eff_pitch * (math.log(a.f0_max_hz) - math.log(a.f0_min_hz))
        f0 = torch.exp(log_f0)

        f1 = a.f1_min_hz + f1_c * (a.f1_max_hz - a.f1_min_hz)
        f2 = a.f2_min_hz + f2_c * (a.f2_max_hz - a.f2_min_hz)
        f3 = a.f3_min_hz + f3_c * (a.f3_max_hz - a.f3_min_hz)
        f4 = a.f4_min_hz + f4_c * (a.f4_max_hz - a.f4_min_hz)
        rolloff = a.rolloff_max - (a.rolloff_max - a.rolloff_min) * (tilt + tilt_shift).clamp(
            0.0, 1.0
        )

        return {
            "f0": f0,
            "voicing": (voicing * energy_scale).clamp(0.0, 1.0),
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "f4": f4,
            "nasal": (nasal * energy_scale).clamp(0.0, 1.0),
            "rolloff": rolloff,
            "noise_bands": (noise_bands * energy_scale).clamp(0.0, 1.0),
        }

    def forward(
        self,
        raw_muscles: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
        deterministic_noise: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Synthesize 16 kHz mono audio (B, T * hop) from (B, T, 24) vocal controls."""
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

        f0_s = upsample(params["f0"])
        voicing_s = upsample(params["voicing"])
        f1_s = upsample(params["f1"])
        f2_s = upsample(params["f2"])
        f3_s = upsample(params["f3"])
        f4_s = upsample(params["f4"])
        nasal_s = upsample(params["nasal"])
        rolloff_s = upsample(params["rolloff"])

        # 1. Phase-continuous voiced harmonic source shaped by 4 cascaded/resonant formants + nasal
        dphase = (2.0 * math.pi * f0_s) / float(a.sample_rate)
        base_phase = torch.cumsum(dphase, dim=-1)

        h = self.harmonics.view(1, -1, 1)  # (1, H, 1)
        f_h = f0_s.unsqueeze(1) * h  # (B, H, N)
        nyquist_mask = (f_h < 0.47 * a.sample_rate).float()

        glottal = (h ** (-rolloff_s.unsqueeze(1))) * nyquist_mask
        g1 = 1.0 / (((f_h - f1_s.unsqueeze(1)) / a.bw1_hz) ** 2 + 1.0)
        g2 = 1.0 / (((f_h - f2_s.unsqueeze(1)) / a.bw2_hz) ** 2 + 1.0)
        g3 = 1.0 / (((f_h - f3_s.unsqueeze(1)) / a.bw3_hz) ** 2 + 1.0)
        g4 = 1.0 / (((f_h - f4_s.unsqueeze(1)) / a.bw4_hz) ** 2 + 1.0)
        g_nasal = 1.0 / (((f_h - 265.0) / 55.0) ** 2 + 1.0)

        oral_resp = 1.45 * g1 + 1.25 * g2 + 0.65 * g3 + 0.30 * g4
        nasal_resp = nasal_s.unsqueeze(1) * 1.1 * g_nasal
        amps = glottal * (oral_resp + nasal_resp)

        phases = base_phase.unsqueeze(1) * h + self.phase_offsets.view(1, -1, 1)
        voiced = (amps * torch.sin(phases)).sum(dim=1)
        voiced = voiced * (voicing_s**1.4) * a.voiced_gain

        # 2. 16-band DDSP filtered noise via differentiable STFT/ISTFT (crisp consonant bursts)
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(1337)
            white = torch.randn(bsz, n_samples, generator=gen).to(device)
        else:
            white = torch.randn(bsz, n_samples, device=device)

        noise_spec = torch.stft(
            white,
            n_fft=self._noise_fft,
            hop_length=a.frame_hop,
            win_length=self._noise_fft,
            window=self.noise_window,
            return_complex=True,
        )  # (B, 129, T_stft)
        t_stft = noise_spec.shape[-1]
        # Map (B, T, 16) -> (B, 129, T_stft) spectral filter envelope
        band_gains = params["noise_bands"].transpose(1, 2)  # (B, 16, T)
        band_gains = F.interpolate(band_gains, size=t_stft, mode="linear", align_corners=False)
        bin_gains = torch.matmul(self.noise_band_mat.T.unsqueeze(0), band_gains)  # (B, 129, T_stft)
        shaped_spec = noise_spec * (bin_gains**1.6) * a.noise_gain
        noise_audio = torch.istft(
            shaped_spec,
            n_fft=self._noise_fft,
            hop_length=a.frame_hop,
            win_length=self._noise_fft,
            window=self.noise_window,
            length=n_samples,
        )

        audio = voiced + noise_audio

        fade_len = min(int(0.010 * a.sample_rate), n_samples // 4)
        if fade_len > 1:
            ramp = torch.linspace(0.0, 1.0, fade_len, device=device)
            env = torch.ones(n_samples, device=device)
            env[:fade_len] = ramp
            env[-fade_len:] = torch.flip(ramp, dims=[0])
            audio = audio * env.unsqueeze(0)

        audio = torch.tanh(audio * 1.1) * 0.92
        return audio, params
