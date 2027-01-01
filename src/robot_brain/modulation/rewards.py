"""Intrinsic curiosity (learning progress) and social/physical reward computation."""

from __future__ import annotations

from robot_brain.schemas.hardware import ReflexEvent
from robot_brain.schemas.modulation import RewardBreakdown
from robot_brain.schemas.senses import SensoryFrame

_EXPLORATORY_ACTIONS = frozenset({"look_at", "curious_tilt", "approach_slow"})


class RewardComputer:
    """Computes composite reward r_t from curiosity progress, social cues, and physical safety."""

    def __init__(
        self,
        *,
        curiosity_weight: float = 0.8,
        pat_reward: float = 0.85,
        social_reward: float = 0.25,
        startle_penalty: float = -0.85,
    ) -> None:
        self.curiosity_weight = curiosity_weight
        self.pat_reward = pat_reward
        self.social_reward = social_reward
        self.startle_penalty = startle_penalty
        self._prev_surprise: float | None = None

    def compute(
        self,
        *,
        frame: SensoryFrame,
        surprise_norm: float,
        prev_action_kind: str,
        reflex_events: list[ReflexEvent] | None = None,
        external_reward: float = 0.0,
    ) -> RewardBreakdown:
        curiosity = 0.0
        if self._prev_surprise is not None and prev_action_kind in _EXPLORATORY_ACTIONS:
            delta = self._prev_surprise - surprise_norm
            if delta > 0.03 and self._prev_surprise > 0.25:
                curiosity = min(1.0, delta * self.curiosity_weight)
        self._prev_surprise = surprise_norm

        social = external_reward
        physical = 0.0

        soma = frame.somatosensory
        any_cliff = bool(
            soma is not None and soma.sensors.floor is not None and soma.sensors.floor.any_cliff
        )
        if soma is not None:
            # Friendly side pat (ignore when lifted/cliff to avoid rewarding pickup panic)
            if soma.sensors.touch.any_pressed and not any_cliff:
                social += self.pat_reward
            if soma.phone_imu is not None and soma.phone_imu.jolt > 0.55:
                physical += self.startle_penalty * soma.phone_imu.jolt

        if frame.audio is not None:
            if frame.audio.speech_active:
                social += self.social_reward
            if frame.audio.startle_spike > 0.6:
                physical += self.startle_penalty * 0.5 * frame.audio.startle_spike

        if frame.vision is not None and frame.vision.has_face:
            social += self.social_reward * 0.5

        if reflex_events:
            for ev in reflex_events:
                if ev.kind in ("cliff_stop", "pickup_lock", "startle_jolt"):
                    physical += self.startle_penalty * ev.severity

        total = max(-1.5, min(1.5, curiosity + social + physical))
        return RewardBreakdown(
            curiosity=curiosity, social=social, physical=physical, total=total, rpe=0.0
        )
