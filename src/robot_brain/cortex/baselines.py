"""Parameter-matched fixed-depth Transformer baseline for fair Looped vs. Non-Looped ablations."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class FixedDepthTransformerBaseline(nn.Module):
    """Single-pass Transformer matched in parameter budget to AdaptiveLoopedTransformer."""

    def __init__(
        self,
        latent_dim: int = 256,
        num_heads: int = 4,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.norm_in = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=latent_dim, num_heads=num_heads, dropout=0.0, batch_first=True
        )
        self.norm_ff = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * ffn_mult),
            nn.GELU(),
            nn.Linear(latent_dim * ffn_mult, latent_dim),
        )
        self.norm_out = nn.LayerNorm(latent_dim)
        # Parameter-matched input projection (mirrors anchor_proj in AdaptiveLoopedTransformer)
        self.in_proj = nn.Linear(latent_dim, latent_dim)
        self.next_state_head = nn.Linear(latent_dim, latent_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        h = self.norm_in(seq + 0.25 * self.in_proj(seq))
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h2 = seq + 0.5 * attn_out
        ff_out = self.ffn(self.norm_ff(h2))
        out: torch.Tensor = self.norm_out(h2 + 0.5 * ff_out)
        return out

    def predict_next(self, z_prev: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([z_prev, z_prev * 0.5], dim=1)
        out = self.forward(seq)
        return F.normalize(self.next_state_head(out.mean(dim=1)), p=2, dim=-1, eps=1e-6)

    def self_supervised_loss(self, z_prev: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        pred = self.predict_next(z_prev)
        target = F.normalize(z_next, p=2, dim=-1, eps=1e-6)
        return (1.0 - (pred * target).sum(dim=-1)).mean() + 0.5 * F.mse_loss(pred, target)
