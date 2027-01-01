"""Neuromodulator and reward prediction error schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class NeuromodulatorState(BaseModel):
    """Five-channel continuous affective state driven by real brain signals."""

    dopamine_fast: float = Field(default=0.0, ge=-1.0, le=1.0)
    dopamine_slow: float = Field(default=0.0, ge=-1.0, le=1.0)
    surprise: float = Field(default=0.0, ge=0.0, le=1.0)
    thinking: float = Field(default=0.0, ge=0.0, le=1.0)
    curiosity_boredom: float = Field(default=0.0, ge=-1.0, le=1.0)
    startle: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def valence(self) -> float:
        return _clip(
            0.6 * self.dopamine_fast + 0.4 * self.dopamine_slow - 0.7 * self.startle,
            -1.0,
            1.0,
        )

    @property
    def arousal(self) -> float:
        return _clip(
            0.5 * self.surprise
            + 0.4 * self.startle
            + 0.3 * max(0.0, self.curiosity_boredom)
            - 0.5 * max(0.0, -self.curiosity_boredom),
            0.0,
            1.0,
        )


class RewardBreakdown(BaseModel):
    """Decomposed reward signal and TD reward prediction error for logging/evals."""

    curiosity: float = 0.0
    social: float = 0.0
    physical: float = 0.0
    total: float = 0.0
    rpe: float = 0.0
