"""Loop 2 detached online value & habit policy head (Basal Ganglia)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.actions import (
    ACTION_KINDS,
    ActionIntent,
    ApproachSlowIntent,
    BackOffIntent,
    CuriousTiltIntent,
    HappyWiggleIntent,
    IdleIntent,
    LookAtIntent,
    SpeakIntent,
)
from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.schemas.senses import GazeTarget

MODULATOR_DIM = 6


def _mod_vector(mods: NeuromodulatorState) -> list[float]:
    return [
        mods.dopamine_fast,
        mods.dopamine_slow,
        mods.surprise,
        mods.thinking,
        mods.curiosity_boredom,
        mods.startle,
    ]


@dataclass
class PolicySelection:
    intent: ActionIntent
    action_idx: int
    value: float
    entropy: float
    probs: list[float]


class OnlineHabitPolicy(nn.Module):
    """Lightweight detached actor-critic head updated online via TD RPE."""

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 64,
        gamma: float = 0.9,
        lr: float = 3e-2,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_actions = len(ACTION_KINDS)
        self.gamma = gamma

        in_dim = latent_dim + MODULATOR_DIM
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)
        self.policy_head = nn.Linear(hidden_dim, self.num_actions)
        self._optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def _state_tensor(self, wm_summary: list[float], mods: NeuromodulatorState) -> torch.Tensor:
        device = self.value_head.weight.device
        vec = list(wm_summary) + _mod_vector(mods)
        return torch.tensor(vec, dtype=torch.float32, device=device).unsqueeze(0)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(state)
        value = self.value_head(h).squeeze(-1)
        logits = self.policy_head(h)
        return value, logits

    def clone_state_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.state_dict())

    @torch.no_grad()
    def select_action(
        self,
        wm_summary: list[float],
        mods: NeuromodulatorState,
        *,
        gaze: GazeTarget | None = None,
        allow_wiggle: bool = True,
        allow_speak: bool = False,
        deterministic: bool = False,
    ) -> PolicySelection:
        state = self._state_tensor(wm_summary, mods)
        value_t, logits_t = self.forward(state)
        logits = logits_t.squeeze(0).clone()

        # Respect cooldown / capability masks cleanly.
        if not allow_wiggle:
            logits[ACTION_KINDS.index("happy_wiggle")] = -1e9
        if not allow_speak:
            logits[ACTION_KINDS.index("speak")] = -1e9

        probs_t = F.softmax(logits, dim=-1)
        ent_t = -(probs_t * torch.log(probs_t.clamp_min(1e-8))).sum()
        max_ent = math.log(max(2, self.num_actions))
        norm_entropy = float((ent_t / max_ent).clamp(0.0, 1.0).item())

        if deterministic:
            action_idx = int(torch.argmax(probs_t).item())
        else:
            action_idx = int(torch.multinomial(probs_t, num_samples=1).item())

        kind = ACTION_KINDS[action_idx]
        intent = self._materialize_intent(kind, gaze, mods)
        return PolicySelection(
            intent=intent,
            action_idx=action_idx,
            value=float(value_t.item()),
            entropy=norm_entropy,
            probs=[float(p) for p in probs_t.cpu().tolist()],
        )

    def update_online(
        self,
        *,
        prev_wm: list[float],
        prev_mods: NeuromodulatorState,
        prev_action_idx: int,
        reward: float,
        curr_wm: list[float],
        curr_mods: NeuromodulatorState,
    ) -> float:
        """Compute TD RPE delta_t and apply one clipped online actor-critic update."""
        s_prev = self._state_tensor(prev_wm, prev_mods)
        s_curr = self._state_tensor(curr_wm, curr_mods)

        with torch.no_grad():
            v_curr, _ = self.forward(s_curr)

        v_prev, logits_prev = self.forward(s_prev)
        td_target = torch.tensor([reward], dtype=torch.float32, device=v_prev.device) + (
            self.gamma * v_curr
        )
        rpe_tensor = td_target - v_prev
        rpe = float(rpe_tensor.detach().clamp(-2.0, 2.0).item())

        log_probs = F.log_softmax(logits_prev, dim=-1)
        probs = F.softmax(logits_prev, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        chosen_logp = log_probs[0, prev_action_idx]

        value_loss = 0.5 * (rpe_tensor**2).mean()
        policy_loss = -(chosen_logp * rpe_tensor.detach().clamp(-2.0, 2.0)).mean()
        loss = value_loss + policy_loss - 0.01 * entropy

        self._optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self._optimizer.step()
        return rpe

    def _materialize_intent(
        self, kind: str, gaze: GazeTarget | None, mods: NeuromodulatorState
    ) -> ActionIntent:
        gx = gaze.x if gaze is not None else 0.0
        gy = gaze.y if gaze is not None else 0.0
        if kind == "look_at":
            return LookAtIntent(x=gx, y=gy)
        if kind == "curious_tilt":
            return CuriousTiltIntent(head_offset=max(-0.5, min(0.5, gy - 0.15)), turn_hint=-gx)
        if kind == "happy_wiggle":
            intensity = max(0.3, min(1.0, 0.5 + 0.5 * max(0.0, mods.dopamine_fast)))
            return HappyWiggleIntent(intensity=intensity, pulse_led=True)
        if kind == "approach_slow":
            return ApproachSlowIntent(speed=0.22, turn=-0.3 * gx)
        if kind == "back_off":
            return BackOffIntent(speed=0.22, turn=0.2 * gx)
        if kind == "speak":
            return SpeakIntent(urgency=max(0.2, mods.surprise))
        return IdleIntent()
