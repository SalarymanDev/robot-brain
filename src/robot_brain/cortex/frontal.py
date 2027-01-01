"""Frontal Cortex orchestrator uniting predictive gate, PFC slots, and looped transformer."""

from __future__ import annotations

import copy
from typing import Any

import torch

from robot_brain.cortex.looped_block import AdaptiveLoopedTransformer
from robot_brain.cortex.predictor import SurpriseGate, WorldModelPredictor, action_kind_to_index
from robot_brain.cortex.workspace import PFCWorkspace
from robot_brain.schemas.actions import (
    ActionIntent,
    CuriousTiltIntent,
    IdleIntent,
    LookAtIntent,
)
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.cortex import CortexTickOutput
from robot_brain.schemas.hardware import ReflexEvent
from robot_brain.schemas.memory import MemoryRecallResult
from robot_brain.schemas.senses import SensoryFrame


def select_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FrontalCortex:
    """Continuous 2-5 Hz cyclical working-memory loop."""

    def __init__(self, config: BrainConfig | None = None, *, device: str | None = "cpu") -> None:
        self.config = config or BrainConfig()
        self.device = select_device(device)
        d = self.config.latent_dim

        self.predictor = WorldModelPredictor(latent_dim=d).to(self.device)
        self.workspace = PFCWorkspace(num_slots=self.config.num_slots, latent_dim=d).to(self.device)
        self.looped_block = AdaptiveLoopedTransformer(
            latent_dim=d,
            num_heads=self.config.cortex_num_heads,
            ffn_mult=self.config.cortex_ffn_mult,
            max_loops=self.config.max_loops,
            halt_threshold=self.config.halt_threshold,
            convergence_eps=self.config.convergence_eps,
        ).to(self.device)
        self.surprise_gate = SurpriseGate(
            threshold=self.config.surprise_gate_threshold,
            slope=self.config.surprise_gate_slope,
        )
        self._tick_count = 0

    def reset_state(self) -> None:
        self.workspace.reset()
        self.surprise_gate.reset()
        self._tick_count = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "predictor": copy.deepcopy(self.predictor.state_dict()),
            "workspace": copy.deepcopy(self.workspace.state_dict()),
            "looped_block": copy.deepcopy(self.looped_block.state_dict()),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.predictor.load_state_dict(state["predictor"])
        self.workspace.load_state_dict(state["workspace"])
        self.looped_block.load_state_dict(state["looped_block"])

    @torch.no_grad()
    def tick(
        self,
        frame: SensoryFrame,
        *,
        recalled: MemoryRecallResult | None = None,
        prev_action_kind: str = "idle",
        reflex_events: list[ReflexEvent] | None = None,
        max_loops_override: int | None = None,
    ) -> CortexTickOutput:
        """Run one complete cyclical working-memory tick."""
        self._tick_count += 1
        self.predictor.eval()
        self.looped_block.eval()

        z_curr = torch.tensor(frame.unified_latent, dtype=torch.float32, device=self.device)
        w_prev = self.workspace.summary_tensor()
        a_idx = torch.tensor([action_kind_to_index(prev_action_kind)], device=self.device)

        if float(torch.norm(w_prev).item()) < 1e-6:
            z_hat = z_curr.clone()
        else:
            z_hat = self.predictor(w_prev.unsqueeze(0), a_idx).squeeze(0)

        priority_override = (
            bool(reflex_events)
            or bool(frame.audio and (frame.audio.speech_active or frame.audio.startle_spike > 0.4))
            or bool(frame.somatosensory and frame.somatosensory.sensors.touch.any_pressed)
        )

        surprise_raw, surprise_norm, input_gate = self.surprise_gate.evaluate(
            z_curr, z_hat, priority_override=priority_override
        )

        # Age existing slots, then selectively write gated sensory & recalled memory tokens.
        self.workspace.decay_step()
        self.workspace.gate_and_write(
            z_curr,
            modality="unified",
            strength=input_gate,
            label=(recalled.top_label if recalled is not None else None),
        )

        context_list: list[torch.Tensor] = [z_curr * input_gate]
        recalled_label: str | None = None
        if recalled is not None and recalled.items:
            recalled_label = recalled.top_label
            for item in recalled.items[: self.config.hippocampus_top_k]:
                m_vec = torch.tensor(item.vector, dtype=torch.float32, device=self.device)
                if m_vec.shape[0] == self.config.latent_dim:
                    self.workspace.gate_and_write(
                        m_vec,
                        modality="memory",
                        strength=min(0.9, max(0.2, item.similarity)),
                        label=item.label,
                    )
                    context_list.append(m_vec)

        slots_batch = self.workspace.slots.unsqueeze(0)
        ctx_batch = torch.stack(context_list, dim=0).unsqueeze(0)

        loop_res = self.looped_block.forward_loops(
            slots_batch,
            ctx_batch,
            gate_drive=input_gate,
            max_loops=max_loops_override,
        )
        self.workspace.update_from_loop(loop_res.refined_slots.squeeze(0))
        summary = self.workspace.summary_tensor()

        # Default proposal intent (can be refined/overridden by Loop 2 habit policy).
        intent: ActionIntent = IdleIntent()
        if frame.vision is not None and frame.vision.gaze_target is not None:
            g = frame.vision.gaze_target
            if surprise_norm >= 0.45:
                intent = CuriousTiltIntent(head_offset=max(-0.5, min(0.5, g.y)), turn_hint=-g.x)
            elif g.confidence >= 0.25:
                intent = LookAtIntent(x=g.x, y=g.y)

        return CortexTickOutput(
            tick=self._tick_count,
            ts_ms=frame.ts_ms,
            surprise_raw=surprise_raw,
            surprise_norm=surprise_norm,
            input_gate=input_gate,
            loop_depth=loop_res.loop_depth,
            max_loops=max_loops_override or self.config.max_loops,
            converged=loop_res.converged,
            delta_trace=loop_res.delta_trace,
            active_slots=self.workspace.active_count(),
            working_memory_summary=[float(v) for v in summary.detach().cpu().tolist()],
            predicted_latent=[float(v) for v in z_hat.detach().cpu().tolist()],
            workspace_state=self.workspace.to_schema(),
            recalled_label=recalled_label,
            action_intent=intent,
        )
