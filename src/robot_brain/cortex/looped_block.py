"""Adaptive-depth weight-tied Looped Transformer block with stability invariants."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoopRunResult:
    refined_slots: torch.Tensor
    loop_depth: int
    converged: bool
    delta_trace: list[float]
    halt_probs: list[float]


class AdaptiveLoopedTransformer(nn.Module):
    """Shared Transformer block looped K in [1, K_max] times with input anchoring & halting."""

    def __init__(
        self,
        latent_dim: int = 256,
        num_heads: int = 4,
        ffn_mult: int = 2,
        max_loops: int = 8,
        halt_threshold: float = 0.85,
        convergence_eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.max_loops = max_loops
        self.halt_threshold = halt_threshold
        self.convergence_eps = convergence_eps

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

        # Input anchoring projection (prevents drift across deep loops).
        self.anchor_proj = nn.Linear(latent_dim, latent_dim)
        self.anchor_scale = nn.Parameter(torch.tensor(0.25))

        # Bounded contractive step size alpha in (0, 0.5).
        self.raw_step_scale = nn.Parameter(torch.tensor(-0.4))

        # Learned halting head over mean workspace representation.
        self.halt_head = nn.Linear(latent_dim, 1)

        # Self-supervised next-summary head used during Sleep Consolidation.
        self.next_state_head = nn.Linear(latent_dim, latent_dim)

    def step_once(self, x: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """Execute one weight-tied recurrent step anchored to x0."""
        alpha = 0.5 * torch.sigmoid(self.raw_step_scale)
        anchor = 0.35 * torch.sigmoid(self.anchor_scale) * self.anchor_proj(x0)

        h = self.norm_in(x + anchor)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h2 = x + alpha * attn_out
        ff_out = self.ffn(self.norm_ff(h2))
        out: torch.Tensor = self.norm_out(h2 + alpha * ff_out)
        return out

    def forward_loops(
        self,
        slots: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        *,
        gate_drive: float = 0.5,
        max_loops: int | None = None,
        allow_early_exit: bool = True,
    ) -> LoopRunResult:
        """Run K in [1, K_max] internal loops over [slots; context_tokens]."""
        # slots: (B, M, D)
        num_slots = slots.shape[1]
        if context_tokens is not None and context_tokens.shape[1] > 0:
            x0 = torch.cat([slots, context_tokens], dim=1)
        else:
            x0 = slots

        x = x0
        limit = max(1, max_loops if max_loops is not None else self.max_loops)
        delta_trace: list[float] = []
        halt_probs: list[float] = []
        converged = False
        steps_run = 0

        # Scale minimum thinking depth with surprise/gate drive so static scenes exit quickly
        # while novel stimuli actually deliberate for multiple internal steps.
        min_steps = 1 if gate_drive < 0.25 else (2 if gate_drive < 0.55 else min(3, limit))
        # On low-surprise static frames, cap depth tightly for compute efficiency.
        effective_limit = min(2, limit) if (allow_early_exit and gate_drive < 0.25) else limit

        for k in range(1, effective_limit + 1):
            x_next = self.step_once(x, x0)
            w_prev = x[:, :num_slots, :]
            w_next = x_next[:, :num_slots, :]

            delta = float(
                (torch.norm(w_next - w_prev, p=2) / (w_prev.numel() ** 0.5 + 1e-8)).item()
            )
            delta_trace.append(delta)

            p_halt = float(torch.sigmoid(self.halt_head(w_next.mean(dim=1))).mean().item())
            halt_probs.append(p_halt)

            x = x_next
            steps_run = k

            if allow_early_exit and k >= min_steps:
                if delta < self.convergence_eps:
                    converged = True
                    break
                if p_halt >= self.halt_threshold and gate_drive < 0.65:
                    converged = True
                    break

        return LoopRunResult(
            refined_slots=x[:, :num_slots, :],
            loop_depth=steps_run,
            converged=converged,
            delta_trace=delta_trace,
            halt_probs=halt_probs,
        )

    def self_supervised_loss(
        self,
        z_prev: torch.Tensor,
        z_next: torch.Tensor,
        num_loops: int = 3,
    ) -> torch.Tensor:
        """Train looped block on next-latent prediction + stability consistency across depths."""
        # Expand (B, D) -> (B, 2, D) synthetic 2-slot sequence for batch replay training.
        seq = torch.stack([z_prev, z_prev * 0.5], dim=1)
        x = seq
        for _ in range(max(1, num_loops)):
            x = self.step_once(x, seq)
        pred_mid = F.normalize(self.next_state_head(x.mean(dim=1)), p=2, dim=-1, eps=1e-6)
        target = F.normalize(z_next, p=2, dim=-1, eps=1e-6)
        pred_loss = (1.0 - (pred_mid * target).sum(dim=-1)).mean() + 0.5 * F.mse_loss(
            pred_mid, target
        )
        # Encourage contractive consistency when taking one additional loop step.
        x_extra = self.step_once(x, seq)
        stability_loss = F.mse_loss(x_extra, x.detach())
        return pred_loss + 0.1 * stability_loss
