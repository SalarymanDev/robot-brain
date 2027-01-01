"""Hippocampal episodic and semantic prototype memory schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Episode(BaseModel):
    """Single multimodal memory record persisted in the local hippocampal store."""

    episode_id: str
    ts_ms: int = Field(ge=0)
    unified_vec: list[float]
    vision_vec: list[float] | None = None
    audio_vec: list[float] | None = None
    action_kind: str = "idle"
    next_unified_vec: list[float] | None = None
    surprise: float = Field(default=0.0, ge=0.0, le=1.0)
    dopamine: float = Field(default=0.0, ge=-1.0, le=1.0)
    startle: float = Field(default=0.0, ge=0.0, le=1.0)
    salience: float = Field(default=0.5, ge=0.0, le=1.0)
    label: str | None = None
    text_summary: str | None = None
    consolidated: bool = False


class ConceptPrototype(BaseModel):
    """Running semantic centroid for a named person, object, or sound."""

    prototype_id: str
    label: str
    modality: Literal["vision", "audio", "unified"] = "vision"
    centroid_vec: list[float]
    observation_count: int = Field(default=1, ge=1)
    created_ms: int = Field(ge=0)
    updated_ms: int = Field(ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RecalledItem(BaseModel):
    """Single retrieved memory injected into the PFC workspace."""

    source: Literal["prototype", "episode"]
    item_id: str
    similarity: float = Field(ge=-1.0, le=1.0)
    score: float
    label: str | None = None
    vector: list[float]
    text_summary: str | None = None


class MemoryRecallResult(BaseModel):
    """Top-k recall bundle returned by Hippocampus on each cognitive tick."""

    items: list[RecalledItem] = Field(default_factory=list)
    top_label: str | None = None
