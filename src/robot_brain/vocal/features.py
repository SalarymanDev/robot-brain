"""Speaker-invariant (vocal-tract-normalized) differentiable acoustic features & imitation loss."""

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
    n_mels: int = 40,
    f_min: float = 120.0,
    f_max: float = 6500.0,
    vtln_warp: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Create a triangular mel filterbank with optional VTLN frequency warping."""
    n_bins = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_bins, device=device)
    # Vocal-tract-length normalization warps frequency bins so an adult's lower formants
    # align directly with LOOI's higher small-creature formant manifold.
    warped_freqs = freqs * vtln_warp

    mel_pts = torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz_pts = torch.tensor([_mel_to_hz(float(m)) for m in mel_pts], device=device)

    fb = torch.zeros(n_mels, n_bins, device=device)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (warped_freqs - left) / (center - left + 1e-8)
        down = (right - warped_freqs) / (right - center + 1e-8)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def extract_relative_features(
    audio: torch.Tensor,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 40,
    vtln_warp: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Extract differentiable rhythm, relative pitch/centroid contour, and normalized mel shape."""
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    device = audio.device
    window = torch.hann_window(n_fft, device=device)
    spec = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )
    mag = spec.abs().clamp_min(1e-6)  # (B, F, T)
    power = mag**2

    # 1. Syllable rhythm: normalized RMS energy envelope in [0, 1]
    energy = torch.sqrt(power.mean(dim=1) + 1e-8)  # (B, T)
    energy_norm = energy / (energy.amax(dim=-1, keepdim=True) + 1e-5)

    # 2. VTLN-warped log-mel spectral shape (captures vowel/timbre trajectory)
    fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        vtln_warp=vtln_warp,
        device=device,
    )
    mel = torch.matmul(fb.unsqueeze(0), mag)  # (B, M, T)
    log_mel = torch.log1p(mel * 12.0)
    # Per-utterance mean/std normalization removes recording loudness & microphone EQ bias
    mel_mean = log_mel.mean(dim=(1, 2), keepdim=True)
    mel_std = log_mel.std(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    mel_norm = (log_mel - mel_mean) / mel_std

    # 3. Relative melodic/pitch contour: log-frequency weighted spectral centroid over voice band
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, device=device)
    voice_band = ((freqs * vtln_warp >= 200.0) & (freqs * vtln_warp <= 2600.0)).float()
    band_mag = mag * voice_band.view(1, -1, 1)
    log_f = torch.log(freqs.clamp_min(20.0)).view(1, -1, 1)
    centroid = (band_mag * log_f).sum(dim=1) / (band_mag.sum(dim=1) + 1e-5)  # (B, T)
    # Relative contour (zero-mean over voiced frames) -> rising vs falling intonation
    voiced_w = (energy_norm > 0.15).float()
    c_mean = (centroid * voiced_w).sum(dim=-1, keepdim=True) / (
        voiced_w.sum(dim=-1, keepdim=True) + 1e-4
    )
    c_rel = (centroid - c_mean) * voiced_w

    return {
        "energy": energy_norm,
        "mel_norm": mel_norm,
        "pitch_contour": c_rel,
    }


def vocal_imitation_loss(
    synth_audio: torch.Tensor,
    target_audio: torch.Tensor,
    *,
    sample_rate: int = 16000,
    target_vtln_warp: float = 1.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Speaker-invariant acoustic loss matching rhythm, relative intonation, and vowel shape."""
    if synth_audio.ndim == 1:
        synth_audio = synth_audio.unsqueeze(0)
    if target_audio.ndim == 1:
        target_audio = target_audio.unsqueeze(0)

    # Align audio lengths cleanly
    n = min(synth_audio.shape[-1], target_audio.shape[-1])
    s_feat = extract_relative_features(synth_audio[:, :n], sample_rate=sample_rate, vtln_warp=1.0)
    t_feat = extract_relative_features(
        target_audio[:, :n], sample_rate=sample_rate, vtln_warp=target_vtln_warp
    )

    rhythm_loss = F.l1_loss(s_feat["energy"], t_feat["energy"])
    mel_loss = F.l1_loss(s_feat["mel_norm"], t_feat["mel_norm"])
    contour_loss = F.mse_loss(s_feat["pitch_contour"], t_feat["pitch_contour"])

    total = 1.2 * rhythm_loss + 1.0 * mel_loss + 1.5 * contour_loss
    metrics = {
        "total": float(total.item()),
        "rhythm": float(rhythm_loss.item()),
        "mel": float(mel_loss.item()),
        "contour": float(contour_loss.item()),
    }
    return total, metrics
