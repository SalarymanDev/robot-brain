"""Multi-resolution STFT + VTLN vocal-band perceptual loss for intelligible speech imitation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return float(700.0 * (10.0 ** (mel / 2595.0) - 1.0))


def build_mel_filterbank(
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    f_min: float = 120.0,
    f_max: float = 7600.0,
    vtln_warp: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Triangular mel filterbank with piecewise VTLN warping (vowels warped, consonants kept)."""
    n_bins = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_bins, device=device)

    # Piecewise VTLN: warp vocal formant region (< 3400 Hz) while keeping high-frequency
    # fricatives/sibilants (f/s/sh/k) aligned to Nyquist cleanly.
    pivot = 3400.0
    nyq = sample_rate / 2.0
    if abs(vtln_warp - 1.0) > 1e-4:
        low_mask = freqs <= pivot
        high_slope = (nyq - pivot * vtln_warp) / max(1.0, nyq - pivot)
        warped_freqs = torch.where(
            low_mask,
            freqs * vtln_warp,
            pivot * vtln_warp + (freqs - pivot) * high_slope,
        )
    else:
        warped_freqs = freqs

    mel_pts = torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz_pts = torch.tensor([_mel_to_hz(float(m)) for m in mel_pts], device=device)

    fb = torch.zeros(n_mels, n_bins, device=device)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (warped_freqs - left) / (center - left + 1e-8)
        down = (right - warped_freqs) / (right - center + 1e-8)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def _stft_mag(audio: torch.Tensor, n_fft: int, hop_length: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=audio.device)
    spec = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )
    return spec.abs().clamp_min(1e-5)


def extract_relative_features(
    audio: torch.Tensor,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 64,
    vtln_warp: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Extract normalized RMS rhythm, VTLN log-mel spectrogram, and relative pitch contour."""
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    device = audio.device
    mag = _stft_mag(audio, n_fft=n_fft, hop_length=hop_length)  # (B, F, T)
    power = mag**2

    energy = torch.sqrt(power.mean(dim=1) + 1e-8)
    energy_norm = energy / (energy.amax(dim=-1, keepdim=True) + 1e-5)

    fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        vtln_warp=vtln_warp,
        device=device,
    )
    mel = torch.matmul(fb.unsqueeze(0), mag)
    log_mel = torch.log(mel.clamp_min(1e-5))

    freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, device=device)
    voice_band = ((freqs * vtln_warp >= 180.0) & (freqs * vtln_warp <= 2600.0)).float()
    band_mag = mag * voice_band.view(1, -1, 1)
    log_f = torch.log(freqs.clamp_min(20.0)).view(1, -1, 1)
    centroid = (band_mag * log_f).sum(dim=1) / (band_mag.sum(dim=1) + 1e-5)
    voiced_w = (energy_norm > 0.12).float()
    c_mean = (centroid * voiced_w).sum(dim=-1, keepdim=True) / (
        voiced_w.sum(dim=-1, keepdim=True) + 1e-4
    )
    c_rel = (centroid - c_mean) * voiced_w

    return {"energy": energy_norm, "log_mel": log_mel, "pitch_contour": c_rel}


def vocal_imitation_loss(
    synth_audio: torch.Tensor,
    target_audio: torch.Tensor,
    *,
    sample_rate: int = 16000,
    target_vtln_warp: float = 1.12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-resolution DDSP + VTLN log-mel perceptual speech imitation loss."""
    if synth_audio.ndim == 1:
        synth_audio = synth_audio.unsqueeze(0)
    if target_audio.ndim == 1:
        target_audio = target_audio.unsqueeze(0)

    n = min(synth_audio.shape[-1], target_audio.shape[-1])
    s_wav = synth_audio[:, :n]
    t_wav = target_audio[:, :n]

    # Peak-normalize target waveform so loudness matches LOOI's natural headroom
    t_peak = t_wav.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    t_wav_norm = (t_wav / t_peak) * 0.85

    # Multi-resolution VTLN log-mel + spectral convergence (8 ms stops, 32 ms vowels, 64 ms)
    mr_mel_loss = torch.tensor(0.0, device=s_wav.device)
    mr_sc_loss = torch.tensor(0.0, device=s_wav.device)
    resolutions = ((128, 32, 32), (512, 128, 64), (1024, 256, 80))
    for n_fft, hop, n_mels in resolutions:
        if n < n_fft:
            continue
        s_mag = _stft_mag(s_wav, n_fft=n_fft, hop_length=hop)
        t_mag = _stft_mag(t_wav_norm, n_fft=n_fft, hop_length=hop)
        fb_s = build_mel_filterbank(
            sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, vtln_warp=1.0, device=s_wav.device
        )
        fb_t = build_mel_filterbank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            vtln_warp=target_vtln_warp,
            device=s_wav.device,
        )
        s_mel = torch.matmul(fb_s.unsqueeze(0), s_mag)
        t_mel = torch.matmul(fb_t.unsqueeze(0), t_mag)
        mr_mel_loss = mr_mel_loss + F.l1_loss(
            torch.log(s_mel.clamp_min(1e-4)), torch.log(t_mel.clamp_min(1e-4))
        )
        mr_sc_loss = mr_sc_loss + (
            torch.norm(t_mel - s_mel, p="fro") / (torch.norm(t_mel, p="fro") + 1e-5)
        )

    mr_mel_loss = mr_mel_loss / float(len(resolutions))
    mr_sc_loss = mr_sc_loss / float(len(resolutions))

    s_feat = extract_relative_features(s_wav, sample_rate=sample_rate, vtln_warp=1.0)
    t_feat = extract_relative_features(
        t_wav_norm, sample_rate=sample_rate, vtln_warp=target_vtln_warp
    )
    rhythm_loss = F.l1_loss(s_feat["energy"], t_feat["energy"])
    contour_loss = F.mse_loss(s_feat["pitch_contour"], t_feat["pitch_contour"])

    total = 1.0 * mr_mel_loss + 0.8 * mr_sc_loss + 1.0 * rhythm_loss + 0.8 * contour_loss
    metrics = {
        "total": float(total.item()),
        "mel": float(mr_mel_loss.item()),
        "sc": float(mr_sc_loss.item()),
        "rhythm": float(rhythm_loss.item()),
        "contour": float(contour_loss.item()),
    }
    return total, metrics
