"""VocalMotorNet v2: Temporal Conv1D trajectory decoder for crisp 20 ms consonants & vowels."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.vocal.tract import NUM_EQ_BANDS, NUM_MUSCLES


def _mod_tensor(mods: NeuromodulatorState | None, device: torch.device) -> torch.Tensor:
    m = mods or NeuromodulatorState()
    return torch.tensor(
        [
            m.dopamine_fast,
            m.dopamine_slow,
            m.surprise,
            m.thinking,
            m.curiosity_boredom,
            m.startle,
        ],
        dtype=torch.float32,
        device=device,
    )


def _time_basis(num_frames: int, num_harmonics: int, device: torch.device) -> torch.Tensor:
    """Multi-scale positional time features (T, 2*H + 1) up to syllable/phoneme resolution."""
    t = torch.linspace(0.0, 1.0, num_frames, device=device).unsqueeze(-1)
    freqs = torch.arange(1, num_harmonics + 1, device=device, dtype=torch.float32).unsqueeze(0)
    ang = 2.0 * math.pi * t * freqs
    return torch.cat([t, torch.sin(ang), torch.cos(ang)], dim=-1)


class VocalMotorNet(nn.Module):
    """Temporal Conv1D vocal-tract controller (< 500 KB) supporting babbling & crisp imitation."""

    def __init__(
        self,
        concept_dim: int = 64,
        hidden_dim: int = 128,
        time_harmonics: int = 20,
    ) -> None:
        super().__init__()
        self.concept_dim = concept_dim
        self.time_harmonics = time_harmonics
        time_dim = 2 * time_harmonics + 1
        in_dim = concept_dim + 6 + time_dim

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.conv1 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=5, padding=2, padding_mode="replicate"
        )
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.conv2 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=5, padding=4, dilation=2, padding_mode="replicate"
        )
        self.norm2 = nn.GroupNorm(8, hidden_dim)
        self.conv3 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=5, padding=8, dilation=4, padding_mode="replicate"
        )
        self.norm3 = nn.GroupNorm(8, hidden_dim)
        self.conv4 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"
        )
        self.norm4 = nn.GroupNorm(8, hidden_dim)
        self.out_proj = nn.Conv1d(hidden_dim, NUM_MUSCLES, kernel_size=1)

        # Warm creature-voice initial bias: neutral EQ, moderate voicing, very quiet initial noise
        with torch.no_grad():
            bias = torch.zeros(NUM_MUSCLES)
            bias[0] = -0.1  # pitch_rel ~0.47
            bias[1] = 0.2  # voicing audible on day-1 babble
            bias[6] = -1.2  # subtle nasal
            bias[7] = -0.4  # warm glottal tilt
            bias[8 : 8 + NUM_EQ_BANDS] = 0.0  # neutral 0 dB harmonic EQ
            bias[8 + NUM_EQ_BANDS :] = -3.0  # quiet initial frication noise
            self.out_proj.bias.copy_(bias)  # type: ignore[union-attr]

    def forward(
        self,
        concept_vec: torch.Tensor,
        mods_vec: torch.Tensor,
        num_frames: int,
    ) -> torch.Tensor:
        """Produce (B, T, 24) vocal-tract controls in [0, 1]."""
        bsz = concept_vec.shape[0]
        device = concept_vec.device
        t_feat = _time_basis(num_frames, self.time_harmonics, device)
        t_exp = t_feat.unsqueeze(0).expand(bsz, -1, -1)
        c_exp = concept_vec.unsqueeze(1).expand(-1, num_frames, -1)
        m_exp = mods_vec.unsqueeze(1).expand(-1, num_frames, -1)

        h = F.gelu(self.in_proj(torch.cat([c_exp, m_exp, t_exp], dim=-1)))  # (B, T, H)
        x = h.transpose(1, 2)  # (B, H, T)
        x = x + F.gelu(self.norm1(self.conv1(x)))
        x = x + F.gelu(self.norm2(self.conv2(x)))
        x = x + F.gelu(self.norm3(self.conv3(x)))
        x = x + F.gelu(self.norm4(self.conv4(x)))
        out = torch.sigmoid(self.out_proj(x).transpose(1, 2))
        return out

    @torch.no_grad()
    def babble(
        self,
        concept_vec: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
        num_frames: int = 80,
        explore_std: float = 0.28,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generate smooth, temporally correlated Day-1 exploratory babble trajectories."""
        device = next(self.parameters()).device
        c = concept_vec.to(device)
        if c.ndim == 1:
            c = c.unsqueeze(0)
        m = _mod_tensor(neuromodulators, device).unsqueeze(0).expand(c.shape[0], -1)
        base = self.forward(c, m, num_frames)

        if explore_std <= 0.0:
            return base

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        knots = max(4, num_frames // 10)
        coarse = torch.randn(c.shape[0], NUM_MUSCLES, knots, generator=gen).to(device) * explore_std
        smooth_noise = F.interpolate(
            coarse, size=num_frames, mode="linear", align_corners=False
        ).transpose(1, 2)
        # Keep unvoiced consonant bands gentle during playful babbling
        smooth_noise[..., 8 + NUM_EQ_BANDS :] *= 0.20
        return (base + smooth_noise).clamp(0.0, 1.0)
