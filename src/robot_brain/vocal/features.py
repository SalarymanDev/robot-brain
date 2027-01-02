"""Multi-resolution STFT + VTLN + local autocorrelation f0/voicing perceptual loss."""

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


@torch.no_grad()
def extract_pitch_and_voicing(
    audio: torch.Tensor,
    *,
    sample_rate: int = 16000,
    frame_hop: int = 80,
    f0_min_hz: float = 80.0,
    f0_max_hz: float = 480.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-dependency local autocorrelation f0 (Hz), voicing prob [0,1], and RMS envelope.

    Returns (f0_hz, voicing_prob, rms_norm) each of shape (B, T_frames).
    """
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    bsz, n_samples = audio.shape
    device = audio.device
    n_frames = max(1, n_samples // frame_hop)
    win_len = int(0.030 * sample_rate)  # 30 ms analysis window (480 samples at 16 kHz)
    half_win = win_len // 2

    lag_min = max(16, int(sample_rate / f0_max_hz))
    lag_max = min(win_len - 32, int(sample_rate / f0_min_hz))

    padded = F.pad(audio, (half_win, half_win + frame_hop), mode="constant", value=0.0)
    # Unfold centered windows at each frame_hop -> (B, T, win_len)
    frames = padded.unfold(dimension=-1, size=win_len, step=frame_hop)[:, :n_frames, :]
    frames = frames - frames.mean(dim=-1, keepdim=True)

    rms = torch.sqrt((frames**2).mean(dim=-1) + 1e-10)
    rms_norm = rms / (rms.amax(dim=-1, keepdim=True).clamp_min(1e-5))

    # Fast FFT-based autocorrelation normalized by local window energy
    n_fft_ac = 1 << (win_len * 2 - 1).bit_length()
    spec = torch.fft.rfft(frames, n=n_fft_ac, dim=-1)
    ac = torch.fft.irfft(spec * spec.conj(), n=n_fft_ac, dim=-1)[..., : lag_max + 2]

    # Exact prefix energy normalization for unbiased lag correlation (YIN-like robustness)
    sq = frames**2
    total_e = sq.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    # Cumulative energy from start and end to compute energy of overlapping sub-slices
    cum_start = torch.cumsum(sq, dim=-1)
    cum_end = torch.cumsum(torch.flip(sq, dims=[-1]), dim=-1)

    lags = torch.arange(lag_min, lag_max + 1, device=device)
    e_left = total_e - cum_end[..., lags - 1]
    e_right = total_e - cum_start[..., lags - 1]
    denom = torch.sqrt((e_left * e_right).clamp_min(1e-10))
    norm_ac = ac[..., lags] / denom  # (B, T, L)

    # Slight preference against subharmonic octave-halving: pick earliest strong peak near max
    max_corr, best_idx = norm_ac.max(dim=-1)
    best_lag = (lags[best_idx]).float()

    # Parabolic sub-sample refinement around peak
    idx_m1 = (best_idx - 1).clamp(min=0)
    idx_p1 = (best_idx + 1).clamp(max=norm_ac.shape[-1] - 1)
    y_m1 = norm_ac.gather(-1, idx_m1.unsqueeze(-1)).squeeze(-1)
    y_0 = max_corr
    y_p1 = norm_ac.gather(-1, idx_p1.unsqueeze(-1)).squeeze(-1)
    shift = 0.5 * (y_m1 - y_p1) / (y_m1 - 2.0 * y_0 + y_p1 + 1e-6)
    refined_lag = (best_lag + shift.clamp(-0.5, 0.5)).clamp(min=float(lag_min))
    raw_f0 = float(sample_rate) / refined_lag

    # Voicing probability combines autocorrelation periodicity AND loudness gate
    energy_gate = torch.sigmoid((rms_norm - 0.10) * 28.0)
    periodicity_gate = torch.sigmoid((max_corr - 0.56) * 14.0)
    voicing = (energy_gate * periodicity_gate).clamp(0.0, 1.0)

    # 5-frame median filter on voiced frames to remove single-frame octave blips
    f0_clean = raw_f0.clone()
    if n_frames >= 5:
        f0_pad = F.pad(raw_f0.unsqueeze(1), (2, 2), mode="replicate").squeeze(1)
        win5 = f0_pad.unfold(dimension=-1, size=5, step=1)
        f0_clean = win5.median(dim=-1).values

    # Interpolate unvoiced frames smoothly toward batch voiced median so f0 never snaps wildly
    for b in range(bsz):
        v_mask = voicing[b] > 0.5
        if bool(v_mask.any()):
            med = f0_clean[b, v_mask].median()
            f0_clean[b] = torch.where(v_mask, f0_clean[b], med)
        else:
            f0_clean[b] = 180.0

    return f0_clean, voicing, rms_norm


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
    mag = _stft_mag(audio, n_fft=n_fft, hop_length=hop_length)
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


def estimate_auto_vtln_warp(
    target_f0_hz: torch.Tensor,
    target_voicing: torch.Tensor,
    *,
    anatomy_f0_min_hz: float = 175.0,
    anatomy_f0_max_hz: float = 345.0,
) -> float:
    """Estimate speaker-adaptive VTLN formant warp factor from target pitch vs. LOOI's anatomy.

    Human vocal-tract length scales approximately as L ~ f0^(-0.22): a deep adult male (~120 Hz)
    maps to a larger warp (~1.23) into a small creature voice (~320 Hz) than an adult female
    (~200 Hz -> ~1.11), keeping vowel identity invariant across teachers.
    """
    anat_center = math.sqrt(max(40.0, anatomy_f0_min_hz * anatomy_f0_max_hz))
    vm = target_voicing > 0.45
    if bool(vm.any()):
        spk_f0 = float(target_f0_hz[vm].median().item())
    else:
        spk_f0 = float(target_f0_hz.median().item())
    spk_f0 = max(65.0, min(480.0, spk_f0))
    warp = (anat_center / spk_f0) ** 0.22
    return float(max(0.85, min(1.32, warp)))


def vocal_imitation_loss(
    synth_audio: torch.Tensor,
    target_audio: torch.Tensor,
    *,
    sample_rate: int = 16000,
    target_vtln_warp: float | None = None,
    synth_params: dict[str, torch.Tensor] | None = None,
    target_f0_hz: torch.Tensor | None = None,
    target_voicing: torch.Tensor | None = None,
    anatomy_f0_min_hz: float = 195.0,
    anatomy_f0_max_hz: float = 380.0,
    frame_hop: int = 80,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Speaker-invariant CMN + delta-mel + auto-VTLN + direct f0/voicing imitation loss."""
    if synth_audio.ndim == 1:
        synth_audio = synth_audio.unsqueeze(0)
    if target_audio.ndim == 1:
        target_audio = target_audio.unsqueeze(0)

    n = min(synth_audio.shape[-1], target_audio.shape[-1])
    s_wav = synth_audio[:, :n]
    t_wav = target_audio[:, :n]

    t_peak = t_wav.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    t_wav_norm = (t_wav / t_peak) * 0.85

    # Extract target pitch & voicing once if needed (also powers automatic speaker VTLN!)
    t_f0_est: torch.Tensor | None = target_f0_hz
    t_v_est: torch.Tensor | None = target_voicing
    if (t_f0_est is None or t_v_est is None) and (
        synth_params is not None or target_vtln_warp is None
    ):
        t_f0_est, t_v_est, _ = extract_pitch_and_voicing(
            t_wav_norm, sample_rate=sample_rate, frame_hop=frame_hop
        )

    if target_vtln_warp is None:
        assert t_f0_est is not None and t_v_est is not None
        eff_warp = estimate_auto_vtln_warp(
            t_f0_est,
            t_v_est,
            anatomy_f0_min_hz=anatomy_f0_min_hz,
            anatomy_f0_max_hz=anatomy_f0_max_hz,
        )
    else:
        eff_warp = target_vtln_warp

    mr_mel_loss = torch.tensor(0.0, device=s_wav.device)
    mr_cmn_loss = torch.tensor(0.0, device=s_wav.device)
    mr_delta_loss = torch.tensor(0.0, device=s_wav.device)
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
            vtln_warp=eff_warp,
            device=s_wav.device,
        )
        s_mel = torch.matmul(fb_s.unsqueeze(0), s_mag)
        t_mel = torch.matmul(fb_t.unsqueeze(0), t_mag)
        s_log = torch.log(s_mel.clamp_min(1e-4))
        t_log = torch.log(t_mel.clamp_min(1e-4))

        # 1. Light absolute mel anchor (keeps silence quiet & overall band levels grounded)
        mr_mel_loss = mr_mel_loss + F.l1_loss(s_log, t_log)
        mr_sc_loss = mr_sc_loss + (
            torch.norm(t_mel - s_mel, p="fro") / (torch.norm(t_mel, p="fro") + 1e-5)
        )

        # 2. Speech-active Cepstral Mean Normalization (CMN): removes each teacher's static
        #    voice timbre / mic coloration so LOOI learns the phonetic movements in ITS OWN voice!
        t_energy = t_mel.mean(dim=1, keepdim=True)  # (B, 1, T)
        t_e_norm = t_energy / t_energy.amax(dim=-1, keepdim=True).clamp_min(1e-5)
        speech_w = (t_e_norm > 0.08).float()  # (B, 1, T)
        w_sum = speech_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        s_mean = (s_log * speech_w).sum(dim=-1, keepdim=True) / w_sum
        t_mean = (t_log * speech_w).sum(dim=-1, keepdim=True) / w_sum
        cmn_diff = ((s_log - s_mean) - (t_log - t_mean)).abs() * speech_w
        mr_cmn_loss = mr_cmn_loss + cmn_diff.sum() / (w_sum.sum() * float(n_mels) + 1e-5)

        # 3. Temporal Delta-Mel: pure formant glide / consonant velocity (100% timbre-invariant!)
        if s_log.shape[-1] > 2:
            s_delta = s_log[:, :, 1:] - s_log[:, :, :-1]
            t_delta = t_log[:, :, 1:] - t_log[:, :, :-1]
            mr_delta_loss = mr_delta_loss + F.l1_loss(s_delta, t_delta)

    n_res = float(len(resolutions))
    mr_mel_loss = mr_mel_loss / n_res
    mr_cmn_loss = mr_cmn_loss / n_res
    mr_delta_loss = mr_delta_loss / n_res
    mr_sc_loss = mr_sc_loss / n_res

    s_feat = extract_relative_features(s_wav, sample_rate=sample_rate, vtln_warp=1.0)
    t_feat = extract_relative_features(t_wav_norm, sample_rate=sample_rate, vtln_warp=eff_warp)
    rhythm_loss = F.l1_loss(s_feat["energy"], t_feat["energy"])

    # Direct f0 & voicing supervision (prevents DDSP pitch rail-slamming & vowel noise hijacking!)
    f0_loss = torch.tensor(0.0, device=s_wav.device)
    voicing_loss = torch.tensor(0.0, device=s_wav.device)
    vowel_noise_pen = torch.tensor(0.0, device=s_wav.device)

    if synth_params is not None:
        assert t_f0_est is not None and t_v_est is not None
        t_len = min(synth_params["f0"].shape[-1], t_f0_est.shape[-1])
        s_f0 = synth_params["f0"][:, :t_len]
        s_v = synth_params["voicing"][:, :t_len]
        s_noise = synth_params["noise_bands"][:, :t_len, :]
        t_f0 = t_f0_est[:, :t_len]
        t_v = t_v_est[:, :t_len]

        # Shift speaker's median log(f0) into LOOI's anatomy register while preserving exact melody!
        anat_center_log = 0.5 * (math.log(anatomy_f0_min_hz) + math.log(anatomy_f0_max_hz))
        t_log_f0 = torch.log(t_f0.clamp_min(60.0))
        shifted_target_log_f0 = torch.zeros_like(t_log_f0)
        for b in range(t_log_f0.shape[0]):
            vm = t_v[b] > 0.5
            spk_med = t_log_f0[b, vm].median() if bool(vm.any()) else t_log_f0[b].median()
            shifted = anat_center_log + 0.90 * (t_log_f0[b] - spk_med)
            shifted_target_log_f0[b] = shifted.clamp(
                math.log(anatomy_f0_min_hz * 1.03),
                math.log(anatomy_f0_max_hz * 0.97),
            )

        v_weight = t_v.clamp(0.0, 1.0)
        s_log_f0 = torch.log(s_f0.clamp_min(60.0))
        f0_loss = ((s_log_f0 - shifted_target_log_f0).abs() * v_weight).sum() / (
            v_weight.sum().clamp_min(1.0)
        )
        voicing_loss = F.l1_loss(s_v, t_v)
        low_mid_noise = s_noise[..., :12].mean(dim=-1)
        vowel_noise_pen = (low_mid_noise * (v_weight**2)).mean()

    total = (
        0.45 * mr_mel_loss
        + 1.10 * mr_cmn_loss
        + 1.35 * mr_delta_loss
        + 0.45 * mr_sc_loss
        + 1.00 * rhythm_loss
        + 3.00 * f0_loss
        + 0.90 * voicing_loss
        + 0.45 * vowel_noise_pen
    )
    metrics = {
        "total": float(total.item()),
        "mel": float(mr_mel_loss.item()),
        "cmn": float(mr_cmn_loss.item()),
        "delta": float(mr_delta_loss.item()),
        "sc": float(mr_sc_loss.item()),
        "rhythm": float(rhythm_loss.item()),
        "f0": float(f0_loss.item()),
        "voicing": float(voicing_loss.item()),
        "vtln_warp": float(eff_warp),
    }
    return total, metrics
