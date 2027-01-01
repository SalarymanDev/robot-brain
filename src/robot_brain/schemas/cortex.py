"""Frontal cortex working memory and tick output schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from robot_brain.schemas.actions import ActionIntent, IdleIntent

SlotModality = Literal["vision", "audio", "touch", "memory", "goal", "language", "unified"]


class WorkingMemorySlot(BaseModel):
    """Single slot in the PBWM-inspired multi-slot prefrontal workspace."""

    slot_id: int = Field(ge=0)
    modality: SlotModality = "unified"
    salience: float = Field(default=0.0, ge=0.0, le=1.0)
    age_ticks: int = Field(default=0, ge=0)
    pinned: bool = False
    label: str | None = None
    vector: list[float]


class WorkingMemoryState(BaseModel):
    """Snapshot of all M slots in the frontal workspace."""

    tick: int = Field(default=0, ge=0)
    slots: list[WorkingMemorySlot] = Field(default_factory=list)

    @property
    def active_count(self) -> int:
        return sum(1 for s in self.slots if s.salience > 0.05)


class CortexTickOutput(BaseModel):
    """Complete structured output of one cyclical Frontal Cortex tick."""

    tick: int = Field(ge=0)
    ts_ms: int = Field(ge=0)
    surprise_raw: float = Field(ge=0.0)
    surprise_norm: float = Field(ge=0.0, le=1.0)
    input_gate: float = Field(ge=0.0, le=1.0)
    loop_depth: int = Field(ge=1)
    max_loops: int = Field(ge=1)
    converged: bool = False
    delta_trace: list[float] = Field(default_factory=list)
    active_slots: int = Field(ge=0)
    working_memory_summary: list[float]
    predicted_latent: list[float]
    workspace_state: WorkingMemoryState
    recalled_label: str | None = None
    action_intent: ActionIntent = Field(default_factory=IdleIntent)
