"""PBWM-inspired multi-slot Prefrontal Cortex (PFC) working-memory workspace."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_brain.schemas.cortex import SlotModality, WorkingMemorySlot, WorkingMemoryState


@dataclass
class SlotMeta:
    modality: SlotModality = "unified"
    salience: float = 0.0
    age_ticks: int = 0
    pinned: bool = False
    label: str | None = None


class PFCWorkspace(nn.Module):
    """Fixed bank of M slots with basal-ganglia keep/blend/evict gating & decay."""

    def __init__(
        self,
        num_slots: int = 12,
        latent_dim: int = 256,
        salience_decay: float = 0.94,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.latent_dim = latent_dim
        self.salience_decay = salience_decay

        self.write_gate = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, 1),
        )
        self.slot_norm = nn.LayerNorm(latent_dim)

        self.register_buffer("slots", torch.zeros(num_slots, latent_dim))
        self.slots: torch.Tensor
        self._meta: list[SlotMeta] = [SlotMeta() for _ in range(num_slots)]
        self._tick = 0

    def reset(self) -> None:
        self.slots.zero_()
        self._meta = [SlotMeta() for _ in range(self.num_slots)]
        self._tick = 0

    def decay_step(self) -> None:
        """Age all slots and gently decay unrefreshed salience."""
        self._tick += 1
        for m in self._meta:
            if m.salience > 0.0:
                m.age_ticks += 1
                if not m.pinned:
                    m.salience = max(0.0, m.salience * self.salience_decay)

    @torch.no_grad()
    def gate_and_write(
        self,
        candidate: torch.Tensor,
        *,
        modality: SlotModality,
        strength: float,
        label: str | None = None,
        pinned: bool = False,
    ) -> int | None:
        """Basal-ganglia Keep / Blend / Evict gate for one candidate vector."""
        if strength <= 0.05:
            return None

        cand = F.normalize(candidate.detach().float().to(self.slots.device), p=2, dim=-1, eps=1e-6)

        # Find best matching active slot by cosine similarity.
        active_indices = [i for i, m in enumerate(self._meta) if m.salience > 0.05]
        best_sim = -1.0
        best_idx: int | None = None
        if active_indices:
            active_vecs = F.normalize(self.slots[active_indices], p=2, dim=-1, eps=1e-6)
            sims = torch.mv(active_vecs, cand)
            top_pos = int(torch.argmax(sims).item())
            best_sim = float(sims[top_pos].item())
            best_idx = active_indices[top_pos]

        # Blend into an existing similar slot, or evict the lowest-salience unpinned slot.
        if best_idx is not None and best_sim >= 0.78:
            target_idx = best_idx
            pair = torch.cat([self.slots[target_idx], cand], dim=-1)
            learned_g = float(torch.sigmoid(self.write_gate(pair)).item())
            g = max(0.15, min(0.85, learned_g * strength))
            updated = (1.0 - g) * self.slots[target_idx] + g * cand
            self.slots[target_idx] = F.normalize(self.slot_norm(updated), p=2, dim=-1, eps=1e-6)
            meta = self._meta[target_idx]
            meta.salience = min(1.0, max(meta.salience, strength))
            meta.age_ticks = 0
            if label is not None:
                meta.label = label
            meta.pinned = meta.pinned or pinned
            return target_idx

        # Pick empty or lowest-salience unpinned slot for eviction.
        evict_candidates = [i for i, m in enumerate(self._meta) if not m.pinned]
        if not evict_candidates:
            evict_candidates = list(range(self.num_slots))
        target_idx = min(
            evict_candidates, key=lambda i: (self._meta[i].salience, -self._meta[i].age_ticks)
        )

        self.slots[target_idx] = F.normalize(self.slot_norm(cand), p=2, dim=-1, eps=1e-6)
        self._meta[target_idx] = SlotMeta(
            modality=modality,
            salience=min(1.0, max(0.1, strength)),
            age_ticks=0,
            pinned=pinned,
            label=label,
        )
        return target_idx

    @torch.no_grad()
    def update_from_loop(self, refined_slots: torch.Tensor) -> None:
        """Apply bounded normalized update from the looped transformer back into workspace."""
        clamped = F.normalize(self.slot_norm(refined_slots.detach()), p=2, dim=-1, eps=1e-6)
        self.slots.copy_(clamped)

    def summary_tensor(self) -> torch.Tensor:
        """Salience-weighted normalized summary vector W_bar in R^D."""
        weights = torch.tensor(
            [m.salience for m in self._meta],
            dtype=self.slots.dtype,
            device=self.slots.device,
        )
        total = float(weights.sum().item())
        if total <= 1e-6:
            return torch.zeros(self.latent_dim, dtype=self.slots.dtype, device=self.slots.device)
        weighted = (self.slots * (weights / total).unsqueeze(-1)).sum(dim=0)
        return F.normalize(weighted, p=2, dim=-1, eps=1e-6)

    def active_count(self) -> int:
        return sum(1 for m in self._meta if m.salience > 0.05)

    def to_schema(self) -> WorkingMemoryState:
        out_slots = [
            WorkingMemorySlot(
                slot_id=i,
                modality=self._meta[i].modality,
                salience=float(self._meta[i].salience),
                age_ticks=self._meta[i].age_ticks,
                pinned=self._meta[i].pinned,
                label=self._meta[i].label,
                vector=[float(v) for v in self.slots[i].detach().cpu().tolist()],
            )
            for i in range(self.num_slots)
        ]
        return WorkingMemoryState(tick=self._tick, slots=out_slots)
