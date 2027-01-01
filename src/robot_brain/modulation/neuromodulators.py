"""Five-channel leaky-integrator neuromodulator engine with release-blink & chirp cues."""

from __future__ import annotations

import math

from robot_brain.schemas.expression import ChirpKind, ExpressionCue
from robot_brain.schemas.hardware import ReflexEvent
from robot_brain.schemas.modulation import NeuromodulatorState, RewardBreakdown


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class NeuromodulatorEngine:
    """Maintains biologically paced continuous affective channels independent of tick rate."""

    def __init__(
        self,
        *,
        tau_dopamine_fast: float = 3.0,
        tau_dopamine_slow: float = 180.0,
        tau_surprise: float = 1.5,
        tau_thinking: float = 1.0,
        tau_curiosity_boredom: float = 25.0,
        tau_startle: float = 6.0,
        chirp_cooldown_s: float = 2.5,
    ) -> None:
        self.tau_dopamine_fast = tau_dopamine_fast
        self.tau_dopamine_slow = tau_dopamine_slow
        self.tau_surprise = tau_surprise
        self.tau_thinking = tau_thinking
        self.tau_curiosity_boredom = tau_curiosity_boredom
        self.tau_startle = tau_startle
        self.chirp_cooldown_s = chirp_cooldown_s

        self._state = NeuromodulatorState()
        self._elapsed_s = 0.0
        self._last_chirp_s = -999.0
        self._static_streak_s = 0.0
        self._peak_thinking = 0.0

    @property
    def state(self) -> NeuromodulatorState:
        return self._state

    def step(
        self,
        *,
        dt_s: float,
        surprise_norm: float,
        loop_depth: int,
        max_loops: int,
        policy_entropy: float,
        reward: RewardBreakdown,
        reflex_events: list[ReflexEvent] | None = None,
        audio_startle: float = 0.0,
        imu_jolt: float = 0.0,
        sleep_mode: bool = False,
    ) -> tuple[NeuromodulatorState, ExpressionCue]:
        """Advance all 5 leaky integrators by dt_s and emit synchronized expression cues."""
        dt = max(1e-3, dt_s)
        self._elapsed_s += dt
        prev = self._state

        def decay(val: float, tau: float) -> float:
            return val * math.exp(-dt * math.log(2.0) / max(1e-3, tau))

        # 1. Dopamine fast (phasic RPE) & slow (tonic mood)
        da_fast = _clip(
            decay(prev.dopamine_fast, self.tau_dopamine_fast) + 0.75 * reward.rpe, -1.0, 1.0
        )
        alpha_slow = 1.0 - math.exp(-dt / max(1.0, self.tau_dopamine_slow))
        da_slow = _clip((1.0 - alpha_slow) * prev.dopamine_slow + alpha_slow * da_fast, -1.0, 1.0)

        # 2. Norepinephrine / Surprise
        surp_input = max(surprise_norm, audio_startle)
        surp = _clip(max(decay(prev.surprise, self.tau_surprise), surp_input), 0.0, 1.0)

        # 3. Cognitive Load / Thinking Depth
        depth_ratio = loop_depth / max(1, max_loops)
        think_raw = _clip(0.75 * depth_ratio + 0.25 * policy_entropy, 0.0, 1.0)
        if sleep_mode:
            think_raw = 0.1
        thinking = _clip(0.5 * decay(prev.thinking, self.tau_thinking) + 0.5 * think_raw, 0.0, 1.0)

        # 4. Curiosity (+) vs. Boredom (-)
        if sleep_mode:
            curiosity_boredom = _clip(
                decay(prev.curiosity_boredom, self.tau_curiosity_boredom), -1.0, 1.0
            )
        else:
            if surprise_norm < 0.20 and reward.total <= 0.05:
                self._static_streak_s += dt
            else:
                self._static_streak_s = 0.0

            boredom_drift = -0.025 * dt if self._static_streak_s > 5.0 else 0.0
            curiosity_boost = 0.65 * reward.curiosity + (
                0.15 * surprise_norm if surprise_norm > 0.4 else 0.0
            )
            curiosity_boredom = _clip(
                decay(prev.curiosity_boredom, self.tau_curiosity_boredom)
                + curiosity_boost
                + boredom_drift,
                -1.0,
                1.0,
            )

        # 5. Startle / Stress
        reflex_sev = max((ev.severity for ev in (reflex_events or [])), default=0.0)
        stress_spike = max(reflex_sev, imu_jolt if imu_jolt > 0.5 else 0.0, audio_startle)
        startle = _clip(max(decay(prev.startle, self.tau_startle), stress_spike), 0.0, 1.0)

        self._state = NeuromodulatorState(
            dopamine_fast=da_fast,
            dopamine_slow=da_slow,
            surprise=surp,
            thinking=thinking,
            curiosity_boredom=curiosity_boredom,
            startle=startle,
        )

        # Release-blink detection right as a deep-thinking burst resolves.
        release_blink = False
        if thinking >= 0.55:
            self._peak_thinking = max(self._peak_thinking, thinking)
        elif self._peak_thinking >= 0.55 and thinking <= 0.35:
            release_blink = True
            self._peak_thinking = 0.0

        # Rate-limited non-verbal chirp cues.
        chirp: ChirpKind = "none"
        if not sleep_mode and (self._elapsed_s - self._last_chirp_s) >= self.chirp_cooldown_s:
            if startle >= 0.65:
                chirp = "startle"
            elif da_fast >= 0.45:
                chirp = "happy"
            elif surp >= 0.60 and curiosity_boredom >= 0.15:
                chirp = "curious"
            elif loop_depth >= max(2, max_loops - 2) and thinking >= 0.70:
                chirp = "thinking"
            if chirp != "none":
                self._last_chirp_s = self._elapsed_s

        return self._state, ExpressionCue(chirp=chirp, release_blink=release_blink)
