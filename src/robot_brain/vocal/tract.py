"""Differentiable Cascaded-Klatt + Exact-COLA 16-band DDSP Virtual Vocal Tract (v3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.modulation import NeuromodulatorState

NUM_EQ_BANDS = 8
NUM_NOISE_BANDS = 16
# Controls per 5 ms frame:
#   0: pitch_rel, 1: voicing, 2: f1, 3: f2, 4: f3, 5: f4,
#   6: nasal_amp, 7: glottal_tilt,
#   8..15: 8-band bounded (+/-5 dB) smooth vocal-tract harmonic EQ (liquids/nasals/warmth),
#   16..31: 16-band Exact-COLA DDSP consonant/fricative noise gains
NUM_MUSCLES = 8 + NUM_EQ_BANDS + NUM_NOISE_BANDS


@dataclass(frozen=True)
class VocalAnatomy:
    """Frozen vocal-tract 'DNA' locking every vocalization to LOOI's coherent voice."""

    sample_rate: int = 16000
    frame_hop: int = 80  # 5 ms frames (200 Hz) for crisp consonants & smooth glides
    num_harmonics: int = 44
    f0_min_hz: float = 175.0
    f0_max_hz: float = 345.0
    f1_min_hz: float = 270.0
    f1_max_hz: float = 1020.0
    f2_min_hz: float = 820.0
    f2_max_hz: float = 2900.0
    f3_min_hz: float = 2200.0
    f3_max_hz: float = 3800.0
    f4_min_hz: float = 3350.0
    f4_max_hz: float = 4850.0
    bw1_hz: float = 85.0
    bw2_hz: float = 120.0
    bw3_hz: float = 175.0
    bw4_hz: float = 240.0
    inertia_ms: float = 14.0
    rolloff_min: float = 1.65  # Brightest glottal harmonic rolloff (tilt = 1)
    rolloff_max: float = 2.45  # Warmest glottal harmonic rolloff (tilt = 0)
    voiced_gain: float = 0.54
    noise_gain: float = 0.15
    phase_mode: str = "schroeder"  # "schroeder" (smooth organic) or "linear" (buzzy synth)
    tract_mode: str = "cascade"  # "cascade" (Fant/Klatt physical tube) or "parallel" (retro synth)
    jitter_std: float = 0.003  # Subtle 0.3% organic pitch micro-variation
    vtln_warp: float = 1.08  # Recommended VTLN warp matching this tract length


VOCAL_PROFILES: dict[str, VocalAnatomy] = {
    "natural_mid": VocalAnatomy(),
    "retro_parallel": VocalAnatomy(
        f0_min_hz=195.0,
        f0_max_hz=380.0,
        bw1_hz=70.0,
        bw2_hz=105.0,
        bw3_hz=155.0,
        bw4_hz=220.0,
        rolloff_min=1.35,
        rolloff_max=2.15,
        noise_gain=0.18,
        phase_mode="linear",
        tract_mode="parallel",
        jitter_std=0.0,
        vtln_warp=1.12,
    ),
    "warm_human": VocalAnatomy(
        f0_min_hz=140.0,
        f0_max_hz=285.0,
        f1_min_hz=255.0,
        f1_max_hz=940.0,
        f2_min_hz=800.0,
        f2_max_hz=2680.0,
        f3_min_hz=2150.0,
        f3_max_hz=3600.0,
        bw1_hz=105.0,
        bw2_hz=145.0,
        bw3_hz=205.0,
        bw4_hz=275.0,
        inertia_ms=16.0,
        rolloff_min=1.80,
        rolloff_max=2.60,
        noise_gain=0.14,
        phase_mode="schroeder",
        tract_mode="cascade",
        jitter_std=0.0035,
        vtln_warp=1.00,
    ),
    "soft_child": VocalAnatomy(
        f0_min_hz=235.0,
        f0_max_hz=435.0,
        f1_min_hz=330.0,
        f1_max_hz=1160.0,
        f2_min_hz=1020.0,
        f2_max_hz=3250.0,
        f3_min_hz=2500.0,
        f3_max_hz=4150.0,
        bw1_hz=95.0,
        bw2_hz=135.0,
        bw3_hz=195.0,
        bw4_hz=265.0,
        inertia_ms=14.0,
        rolloff_min=1.75,
        rolloff_max=2.50,
        noise_gain=0.14,
        phase_mode="schroeder",
        tract_mode="cascade",
        jitter_std=0.003,
        vtln_warp=1.18,
    ),
    "tiny_sprite": VocalAnatomy(
        f0_min_hz=280.0,
        f0_max_hz=500.0,
        f1_min_hz=380.0,
        f1_max_hz=1280.0,
        f2_min_hz=1160.0,
        f2_max_hz=3500.0,
        f3_min_hz=2750.0,
        f3_max_hz=4350.0,
        bw1_hz=85.0,
        bw2_hz=125.0,
        bw3_hz=180.0,
        bw4_hz=245.0,
        inertia_ms=13.0,
        rolloff_min=1.65,
        rolloff_max=2.40,
        noise_gain=0.15,
        phase_mode="schroeder",
        tract_mode="cascade",
        jitter_std=0.0025,
        vtln_warp=1.26,
    ),
    "cozy_deep": VocalAnatomy(
        f0_min_hz=105.0,
        f0_max_hz=225.0,
        f1_min_hz=240.0,
        f1_max_hz=880.0,
        f2_min_hz=760.0,
        f2_max_hz=2480.0,
        f3_min_hz=2050.0,
        f3_max_hz=3400.0,
        bw1_hz=110.0,
        bw2_hz=155.0,
        bw3_hz=215.0,
        bw4_hz=285.0,
        inertia_ms=18.0,
        rolloff_min=1.90,
        rolloff_max=2.70,
        noise_gain=0.13,
        phase_mode="schroeder",
        tract_mode="cascade",
        jitter_std=0.0035,
        vtln_warp=0.92,
    ),
}


class MuscleInertiaFilter(nn.Module):
    """Differentiable short articulatory smoother preventing clicks while preserving crisp stops."""

    def __init__(self, frame_rate_hz: float = 200.0, inertia_ms: float = 14.0) -> None:
        super().__init__()
        kernel_frames = max(3, int(round((inertia_ms / 1000.0) * frame_rate_hz * 1.8)))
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


def _klatt_resonator_mag(
    f_h: torch.Tensor, f_c: torch.Tensor, bw_hz: float, sample_rate: float
) -> torch.Tensor:
    """Exact 2nd-order digital Klatt all-pole resonator magnitude |H(e^jw)| (DC gain = 1)."""
    r = math.exp(-math.pi * bw_hz / sample_rate)
    two_pi_inv_fs = (2.0 * math.pi) / sample_rate
    w = f_h * two_pi_inv_fs
    theta = f_c * two_pi_inv_fs
    num = 1.0 - 2.0 * r * torch.cos(theta) + r * r
    d1 = 1.0 - 2.0 * r * torch.cos(w - theta) + r * r
    d2 = 1.0 - 2.0 * r * torch.cos(w + theta) + r * r
    return num / torch.sqrt((d1 * d2).clamp_min(1e-8))


class DifferentiableVocalTract(nn.Module):
    """Cascaded-Klatt 4-formant harmonic + Exact-COLA 16-band DDSP filtered-noise vocal tract."""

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

        if self.anatomy.phase_mode == "schroeder":
            # Disperse phases strongly over the dominant vocal harmonics (1..12) so they never
            # align into a sharp buzzy glottal spike every pitch period.
            idx = torch.arange(self.anatomy.num_harmonics, dtype=torch.float32)
            phase_offsets = math.pi * idx * (idx + 1.0) / 11.0
        else:
            phase_offsets = torch.linspace(0.0, math.pi * 0.75, self.anatomy.num_harmonics)
        self.register_buffer("phase_offsets", phase_offsets)
        self.phase_offsets: torch.Tensor

        # 8 log-spaced frequency centers (200 Hz .. 4800 Hz) for smooth bounded +/-5 dB tract EQ
        eq_centers = torch.logspace(math.log10(200.0), math.log10(4800.0), NUM_EQ_BANDS)
        self.register_buffer("eq_centers_log", torch.log(eq_centers))
        self.eq_centers_log: torch.Tensor

        # Exact 75%-overlap COLA STFT (n_fft = 4 * frame_hop) -> zero 100 Hz ripple or edge spikes!
        self._noise_fft = 4 * self.anatomy.frame_hop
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
        eq_bands = m[..., 8 : 8 + NUM_EQ_BANDS]
        noise_bands = m[..., 8 + NUM_EQ_BANDS :]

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
            "eq_bands": eq_bands,
            "noise_bands": (noise_bands * energy_scale).clamp(0.0, 1.0),
        }

    def forward(
        self,
        raw_muscles: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
        deterministic_noise: bool = True,
        detach_f0_in_synth: bool = False,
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

        f0_src = params["f0"].detach() if detach_f0_in_synth else params["f0"]
        f0_s = upsample(f0_src)
        voicing_s = upsample(params["voicing"])
        f1_s = upsample(params["f1"])
        f2_s = upsample(params["f2"])
        f3_s = upsample(params["f3"])
        f4_s = upsample(params["f4"])
        nasal_s = upsample(params["nasal"])
        rolloff_s = upsample(params["rolloff"])

        # Subtle organic glottal micro-jitter (breaks robotic oscillator stiffness)
        if a.jitter_std > 0.0:
            gen_j = torch.Generator(device="cpu").manual_seed(4242)
            j_coarse = torch.randn(bsz, 1, max(4, n_frames // 2), generator=gen_j).to(device)
            jitter = F.interpolate(
                j_coarse, size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            f0_eff = f0_s * (1.0 + a.jitter_std * jitter)
        else:
            f0_eff = f0_s

        dphase = (2.0 * math.pi * f0_eff) / float(a.sample_rate)
        base_phase = torch.cumsum(dphase, dim=-1)

        h = self.harmonics.view(1, -1, 1)  # (1, H, 1)
        f_h = f0_eff.unsqueeze(1) * h  # (B, H, N)
        # Smooth anti-aliasing rolloff near Nyquist (avoids hard step artifacts)
        nyquist_mask = torch.sigmoid((0.46 * a.sample_rate - f_h) / 180.0)

        glottal = (h ** (-rolloff_s.unsqueeze(1))) * nyquist_mask
        fs = float(a.sample_rate)

        if a.tract_mode == "cascade":
            # True Fant/Klatt cascaded all-pole vocal tract + lip radiation (+6 dB/oct)
            h1 = _klatt_resonator_mag(f_h, f1_s.unsqueeze(1), a.bw1_hz, fs)
            h2 = _klatt_resonator_mag(f_h, f2_s.unsqueeze(1), a.bw2_hz, fs)
            h3 = _klatt_resonator_mag(f_h, f3_s.unsqueeze(1), a.bw3_hz, fs)
            h4 = _klatt_resonator_mag(f_h, f4_s.unsqueeze(1), a.bw4_hz, fs)
            lip_rad = torch.sin((math.pi * f_h / fs).clamp(max=math.pi * 0.49)) * 2.2
            cascade = (h1 * h2 * h3 * h4 * lip_rad).clamp(max=28.0)
            # Soft log-compressed peak stabilization so adjacent formants never explode amplitude
            oral_resp = cascade / (1.0 + 0.08 * cascade)
            g_nasal = _klatt_resonator_mag(
                f_h, torch.full_like(f1_s.unsqueeze(1), 265.0), 65.0, fs
            ).clamp(max=6.0)
            amps = glottal * (
                oral_resp * (1.0 - 0.35 * nasal_s.unsqueeze(1))
                + nasal_s.unsqueeze(1) * 0.75 * g_nasal
            )
            # Smooth bounded (+/-5 dB) residual vocal-tract EQ for natural liquids/nasals/warmth
            eq_s = F.interpolate(
                params["eq_bands"].transpose(1, 2),
                size=n_samples,
                mode="linear",
                align_corners=False,
            )  # (B, 8, N)
            log_fh = torch.log(f_h.clamp_min(100.0)).unsqueeze(2)  # (B, H, 1, N)
            c_log = self.eq_centers_log.view(1, 1, NUM_EQ_BANDS, 1)
            w_eq = torch.exp(-0.5 * ((log_fh - c_log) / 0.38) ** 2)
            w_eq = w_eq / w_eq.sum(dim=2, keepdim=True).clamp_min(1e-5)
            eq_offset = (w_eq * (eq_s.unsqueeze(1) - 0.5)).sum(dim=2)
            amps = amps * torch.exp(1.15 * eq_offset)
            # Normalize per-sample harmonic RMS so vowel loudness tracks voicing smoothly
            rms_scale = torch.sqrt((amps**2).sum(dim=1, keepdim=True).clamp_min(1e-4))
            amps = amps / (0.65 + 0.55 * rms_scale)
        else:
            g1 = 1.0 / (((f_h - f1_s.unsqueeze(1)) / a.bw1_hz) ** 2 + 1.0)
            g2 = 1.0 / (((f_h - f2_s.unsqueeze(1)) / a.bw2_hz) ** 2 + 1.0)
            g3 = 1.0 / (((f_h - f3_s.unsqueeze(1)) / a.bw3_hz) ** 2 + 1.0)
            g4 = 1.0 / (((f_h - f4_s.unsqueeze(1)) / a.bw4_hz) ** 2 + 1.0)
            g_nasal = 1.0 / (((f_h - 265.0) / 55.0) ** 2 + 1.0)
            oral_resp = 1.45 * g1 + 1.25 * g2 + 0.65 * g3 + 0.30 * g4
            amps = glottal * (oral_resp + nasal_s.unsqueeze(1) * 1.1 * g_nasal)

        phases = base_phase.unsqueeze(1) * h + self.phase_offsets.view(1, -1, 1)
        voiced = (amps * torch.sin(phases)).sum(dim=1)
        voiced = voiced * (voicing_s**1.35) * a.voiced_gain

        # 2. Exact-COLA 16-band DDSP filtered noise with smooth edge ramp (ZERO onset spikes!)
        pad_s = self._noise_fft
        total_noise_s = n_samples + 2 * pad_s
        if deterministic_noise:
            gen = torch.Generator(device="cpu").manual_seed(1337)
            white = torch.randn(bsz, total_noise_s, generator=gen).to(device)
        else:
            white = torch.randn(bsz, total_noise_s, device=device)

        noise_spec = torch.stft(
            white,
            n_fft=self._noise_fft,
            hop_length=a.frame_hop,
            win_length=self._noise_fft,
            window=self.noise_window,
            return_complex=True,
        )
        t_stft = noise_spec.shape[-1]
        pad_frames = pad_s // a.frame_hop
        band_gains_raw = params["noise_bands"].transpose(1, 2)  # (B, 16, T)
        # Smooth 20 ms cosine ramp on noise gains BEFORE STFT masking (zero frame-0 step!)
        edge_fr = min(5, n_frames // 4)
        if edge_fr > 1:
            e_ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, edge_fr, device=device)))
            n_env = torch.ones(n_frames, device=device)
            n_env[:edge_fr] = e_ramp
            n_env[-edge_fr:] = torch.flip(e_ramp, dims=[0])
            band_gains_raw = band_gains_raw * n_env.view(1, 1, -1)
        band_gains_pad = F.pad(band_gains_raw, (pad_frames, pad_frames), mode="constant", value=0.0)
        band_gains = F.interpolate(band_gains_pad, size=t_stft, mode="linear", align_corners=False)
        bin_gains = torch.matmul(self.noise_band_mat.T.unsqueeze(0), band_gains)
        shaped_spec = noise_spec * (bin_gains**1.8) * a.noise_gain
        noise_padded = torch.istft(
            shaped_spec,
            n_fft=self._noise_fft,
            hop_length=a.frame_hop,
            win_length=self._noise_fft,
            window=self.noise_window,
            length=total_noise_s,
        )
        noise_audio = noise_padded[:, pad_s : pad_s + n_samples]

        audio = voiced + noise_audio

        fade_len = min(int(0.015 * a.sample_rate), n_samples // 4)
        if fade_len > 1:
            ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, fade_len, device=device)))
            env = torch.ones(n_samples, device=device)
            env[:fade_len] = ramp
            env[-fade_len:] = torch.flip(ramp, dims=[0])
            audio = audio * env.unsqueeze(0)

        audio = torch.tanh(audio * 1.1) * 0.92
        return audio, params
