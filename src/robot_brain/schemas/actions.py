"""High-level cognitive action intents emitted toward the Brainstem and Language layers."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class IdleIntent(BaseModel):
    kind: Literal["idle"] = "idle"


class LookAtIntent(BaseModel):
    kind: Literal["look_at"] = "look_at"
    x: float = Field(default=0.0, ge=-1.0, le=1.0)
    y: float = Field(default=0.0, ge=-1.0, le=1.0)


class CuriousTiltIntent(BaseModel):
    kind: Literal["curious_tilt"] = "curious_tilt"
    head_offset: float = Field(default=-0.15, ge=-1.0, le=1.0)
    turn_hint: float = Field(default=0.0, ge=-1.0, le=1.0)


class HappyWiggleIntent(BaseModel):
    kind: Literal["happy_wiggle"] = "happy_wiggle"
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    pulse_led: bool = True


class ApproachSlowIntent(BaseModel):
    kind: Literal["approach_slow"] = "approach_slow"
    speed: float = Field(default=0.25, ge=0.0, le=1.0)
    turn: float = Field(default=0.0, ge=-1.0, le=1.0)


class BackOffIntent(BaseModel):
    kind: Literal["back_off"] = "back_off"
    speed: float = Field(default=0.25, ge=0.0, le=1.0)
    turn: float = Field(default=0.0, ge=-1.0, le=1.0)


class SpeakIntent(BaseModel):
    kind: Literal["speak"] = "speak"
    prompt_hint: str = ""
    urgency: float = Field(default=0.5, ge=0.0, le=1.0)


class EnterSleepIntent(BaseModel):
    kind: Literal["enter_sleep"] = "enter_sleep"


class WakeIntent(BaseModel):
    kind: Literal["wake"] = "wake"


ActionIntent = Annotated[
    IdleIntent
    | LookAtIntent
    | CuriousTiltIntent
    | HappyWiggleIntent
    | ApproachSlowIntent
    | BackOffIntent
    | SpeakIntent
    | EnterSleepIntent
    | WakeIntent,
    Field(discriminator="kind"),
]

ACTION_KINDS: tuple[str, ...] = (
    "idle",
    "look_at",
    "curious_tilt",
    "happy_wiggle",
    "approach_slow",
    "back_off",
    "speak",
)
