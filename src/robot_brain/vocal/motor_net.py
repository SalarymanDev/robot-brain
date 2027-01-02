"""VocalMotorNet: maps (concept/context, mood, time) -> smooth vocal-tract muscle trajectories."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.vocal.tract import NUM_MUSCLES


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
    """Smooth Fourier + linear time features (T, 2*H + 1) encouraging natural syllable curves."""
    t = torch.linspace(0.0, 1.0, num_frames, device=device).unsqueeze(-1)  # (T, 1)
    freqs = torch.arange(1, num_harmonics + 1, device=device, dtype=torch.float32).unsqueeze(0)
    ang = 2.0 * math.pi * t * freqs
    return torch.cat([t, torch.sin(ang), torch.cos(ang)], dim=-1)


class VocalMotorNet(nn.Module):
    """Compact motor trajectory generator (< 200 KB) supporting babbling & sleep imitation."""

    def __init__(
        self,
        concept_dim: int = 64,
        hidden_dim: int = 96,
        time_harmonics: int = 6,
    ) -> None:
        super().__init__()
        self.concept_dim = concept_dim
        self.time_harmonics = time_harmonics
        time_dim = 2 * time_harmonics + 1
        in_dim = concept_dim + 6 + time_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, NUM_MUSCLES),
        )
        # Initialize bias near gentle centered creature voicing so Day-1 babbles are audible & warm
        with torch.no_grad():
            last = self.net[-1]
            assert isinstance(last, nn.Linear)
            last.bias.copy_(torch.tensor([0.0, 0.0, 0.0, -0.3, 0.4, -1.6]))

    def forward(
        self,
        concept_vec: torch.Tensor,
        mods_vec: torch.Tensor,
        num_frames: int,
    ) -> torch.Tensor:
        """Produce (B, T, 6) muscle controls in [0, 1]."""
        bsz = concept_vec.shape[0]
        device = concept_vec.device
        t_feat = _time_basis(num_frames, self.time_harmonics, device)  # (T, time_dim)
        t_exp = t_feat.unsqueeze(0).expand(bsz, -1, -1)
        c_exp = concept_vec.unsqueeze(1).expand(-1, num_frames, -1)
        m_exp = mods_vec.unsqueeze(1).expand(-1, num_frames, -1)
        inp = torch.cat([c_exp, m_exp, t_exp], dim=-1)
        return torch.sigmoid(self.net(inp))

    @torch.no_grad()
    def babble(
        self,
        concept_vec: torch.Tensor,
        *,
        neuromodulators: NeuromodulatorState | None = None,
        num_frames: int = 80,
        explore_std: float = 0.30,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generate smooth, temporally correlated exploratory babble trajectories (1, T, 6)."""
        device = next(self.parameters()).device
        c = concept_vec.to(device)
        if c.ndim == 1:
            c = c.unsqueeze(0)
        m = _mod_tensor(neuromodulators, device).unsqueeze(0).expand(c.shape[0], -1)
        base = self.forward(c, m, num_frames)

        if explore_std <= 0.0:
            return base

        # Smooth low-frequency noise -> natural babbling syllables, never jagged white noise
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        knots = max(4, num_frames // 12)
        coarse = torch.randn(c.shape[0], NUM_MUSCLES, knots, generator=gen).to(device) * explore_std
        smooth_noise = F.interpolate(
            coarse, size=num_frames, mode="linear", align_corners=False
        ).transpose(1, 2)
        # Keep breath noise gentle during playful babbling
        smooth_noise[..., 5] *= 0.45
        return (base + smooth_noise).clamp(0.0, 1.0)
