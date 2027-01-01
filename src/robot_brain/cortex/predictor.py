"""Predictive-coding world model and adaptive surprise gate."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.actions import ACTION_KINDS

ACTION_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ACTION_KINDS)}


def action_kind_to_index(kind: str) -> int:
    return ACTION_TO_IDX.get(kind, 0)


class WorldModelPredictor(nn.Module):
    """Predicts next sensory latent z_hat_t from previous working-memory summary & action."""

    def __init__(self, latent_dim: int = 256, action_dim: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_embed = nn.Embedding(len(ACTION_KINDS), action_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        # Residual shortcut so untrained predictor starts near identity continuity.
        self.residual_scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, w_prev: torch.Tensor, action_idx: torch.Tensor) -> torch.Tensor:
        a_emb = self.action_embed(action_idx)
        delta = self.net(torch.cat([w_prev, a_emb], dim=-1))
        pred = w_prev + torch.tanh(self.residual_scale) * delta
        return F.normalize(pred, p=2, dim=-1, eps=1e-6)

    def prediction_loss(
        self, w_prev: torch.Tensor, action_idx: torch.Tensor, z_target: torch.Tensor
    ) -> torch.Tensor:
        z_hat = self.forward(w_prev, action_idx)
        z_norm = F.normalize(z_target, p=2, dim=-1, eps=1e-6)
        cos_loss = (1.0 - (z_hat * z_norm).sum(dim=-1)).mean()
        mse_loss = F.mse_loss(z_hat, z_norm)
        return cos_loss + 0.5 * mse_loss


class SurpriseGate:
    """Combines neural world-model error with short-term sensory adaptation (habituation)."""

    def __init__(
        self,
        *,
        threshold: float = 0.35,
        slope: float = 6.0,
        ema_alpha: float = 0.08,
        adapt_alpha: float = 0.35,
    ) -> None:
        self.threshold = threshold
        self.slope = slope
        self._ema_alpha = ema_alpha
        self._adapt_alpha = adapt_alpha
        self._ema_mean: float | None = None
        self._ema_var: float = 0.04
        self._short_term_z: torch.Tensor | None = None
        self._background_z: torch.Tensor | None = None

    def reset(self) -> None:
        self._ema_mean = None
        self._ema_var = 0.04
        self._short_term_z = None
        self._background_z = None

    def evaluate(
        self,
        z_curr: torch.Tensor,
        z_hat: torch.Tensor,
        *,
        priority_override: bool = False,
    ) -> tuple[float, float, float]:
        """Return (surprise_raw, surprise_norm in [0,1], input_gate in [0,1])."""
        z_n = F.normalize(z_curr.detach().float(), p=2, dim=-1, eps=1e-6)
        hat_n = F.normalize(z_hat.detach().float(), p=2, dim=-1, eps=1e-6)

        model_err = float(torch.norm(z_n - hat_n, p=2).item())

        if self._short_term_z is None:
            adapt_err = min(1.0, model_err)
            self._short_term_z = z_n.clone()
            self._background_z = z_n.clone()
        else:
            short_err = float(torch.norm(z_n - self._short_term_z, p=2).item())
            bg_err = (
                float(torch.norm(z_n - self._background_z, p=2).item())
                if self._background_z is not None
                else short_err
            )
            adapt_err = min(short_err, bg_err)
            self._short_term_z = F.normalize(
                (1.0 - self._adapt_alpha) * self._short_term_z + self._adapt_alpha * z_n,
                p=2,
                dim=-1,
                eps=1e-6,
            )
            if self._background_z is not None:
                self._background_z = F.normalize(
                    0.95 * self._background_z + 0.05 * z_n,
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )

        # Effective prediction error is the best of the learned neural world model P_phi and
        # short-term thalamocortical persistence: static scenes habituate immediately, learned
        # dynamic transitions become predictable after sleep, and truly novel shifts spike hard.
        raw_err = min(model_err, adapt_err)

        if self._ema_mean is None:
            self._ema_mean = raw_err
            surprise_norm = max(0.0, min(1.0, raw_err / 1.0))
        else:
            std = math.sqrt(max(self._ema_var, 1e-4))
            z_score = (raw_err - self._ema_mean) / max(std, 0.08)
            # Combine relative z-score with absolute floor so zero-change stays genuinely low.
            rel_score = 1.0 / (1.0 + math.exp(-0.9 * (z_score - 0.5)))
            abs_scale = min(1.0, raw_err / 0.55)
            surprise_norm = max(0.0, min(1.0, 0.45 * rel_score + 0.55 * abs_scale))
            if raw_err < 0.08:
                surprise_norm *= raw_err / 0.08

            diff = raw_err - self._ema_mean
            self._ema_mean += self._ema_alpha * diff
            self._ema_var = (1.0 - self._ema_alpha) * (
                self._ema_var + self._ema_alpha * diff * diff
            )

        gate = 1.0 / (1.0 + math.exp(-self.slope * (surprise_norm - self.threshold)))
        if priority_override:
            surprise_norm = max(surprise_norm, 0.75)
            gate = max(gate, 0.90)

        return raw_err, float(surprise_norm), float(gate)
