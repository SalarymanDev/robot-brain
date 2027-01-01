"""Tests for Loop 2 modulation, leaky integrators, online habit policy & face mapper (Issue #7)."""

from __future__ import annotations

import pytest
import torch

from robot_brain.modulation import (
    NeuromodulatorEngine,
    OnlineHabitPolicy,
    RewardComputer,
    build_face_state_message,
)
from robot_brain.schemas.actions import ACTION_KINDS
from robot_brain.schemas.hardware import ReflexEvent
from robot_brain.schemas.modulation import NeuromodulatorState, RewardBreakdown
from robot_brain.senses import SyntheticSensorySource


def test_leaky_integrator_dt_invariance_and_bounds() -> None:
    eng_fast = NeuromodulatorEngine(tau_dopamine_fast=3.0)
    eng_slow = NeuromodulatorEngine(tau_dopamine_fast=3.0)

    spike = RewardBreakdown(rpe=1.0, total=1.0)
    zero = RewardBreakdown()
    eng_fast.step(
        dt_s=0.1, surprise_norm=0.0, loop_depth=1, max_loops=8, policy_entropy=0.1, reward=spike
    )
    eng_slow.step(
        dt_s=0.1, surprise_norm=0.0, loop_depth=1, max_loops=8, policy_entropy=0.1, reward=spike
    )

    # Advance 3.0 seconds using two different step sizes (0.2 s vs 0.5 s) -> same half-life decay
    for _ in range(15):
        eng_fast.step(
            dt_s=0.2, surprise_norm=0.0, loop_depth=1, max_loops=8, policy_entropy=0.1, reward=zero
        )
    for _ in range(6):
        eng_slow.step(
            dt_s=0.5, surprise_norm=0.0, loop_depth=1, max_loops=8, policy_entropy=0.1, reward=zero
        )

    assert eng_fast.state.dopamine_fast == pytest.approx(eng_slow.state.dopamine_fast, abs=1e-3)
    assert eng_fast.state.dopamine_fast == pytest.approx(0.75 * 0.5, abs=0.02)


def test_boredom_vs_curiosity_and_release_blink_and_cooldown() -> None:
    eng = NeuromodulatorEngine(chirp_cooldown_s=2.5)
    zero = RewardBreakdown()

    # 60 seconds of static low-surprise ticks -> boredom drifts negative
    for _ in range(120):
        eng.step(
            dt_s=0.5, surprise_norm=0.05, loop_depth=1, max_loops=8, policy_entropy=0.1, reward=zero
        )
    assert eng.state.curiosity_boredom < -0.2

    # Inject high thinking burst, then resolve -> release_blink fires
    for _ in range(4):
        eng.step(
            dt_s=0.5, surprise_norm=0.8, loop_depth=8, max_loops=8, policy_entropy=0.8, reward=zero
        )
    saw_release = False
    chirps = 0
    for _ in range(6):
        st, cue = eng.step(
            dt_s=0.5,
            surprise_norm=0.1,
            loop_depth=1,
            max_loops=8,
            policy_entropy=0.1,
            reward=RewardBreakdown(curiosity=0.6, total=0.6, rpe=0.7),
        )
        if cue.release_blink:
            saw_release = True
        if cue.chirp != "none":
            chirps += 1
    assert saw_release
    assert chirps <= 2  # respects 2.5 s cooldown over 3.0 s window
    assert st.curiosity_boredom > 0.0

    # Verify FaceStateMessage mapping
    msg = build_face_state_message(
        ts_ms=100,
        neuromodulators=NeuromodulatorState(startle=0.9),
        cortex_out=None,
        cue=cue,
    )
    assert msg.mode == "startled"


def test_online_habit_policy_learns_rewarded_action() -> None:
    torch.manual_seed(0)
    policy = OnlineHabitPolicy(latent_dim=32, hidden_dim=32, lr=5e-2)
    wm = [0.25] * 32
    mods = NeuromodulatorState(surprise=0.5)
    target_idx = ACTION_KINDS.index("curious_tilt")

    p0 = policy.select_action(wm, mods, deterministic=True).probs[target_idx]
    for _ in range(40):
        sel = policy.select_action(wm, mods, deterministic=False)
        r = 1.0 if sel.action_idx == target_idx else -0.2
        policy.update_online(
            prev_wm=wm,
            prev_mods=mods,
            prev_action_idx=sel.action_idx,
            reward=r,
            curr_wm=wm,
            curr_mods=mods,
        )
    p1 = policy.select_action(wm, mods, deterministic=True).probs[target_idx]
    assert p1 > p0 + 0.25


def test_reward_computer_social_and_safety_signals() -> None:
    src = SyntheticSensorySource(latent_dim=32, seed=5)
    rc = RewardComputer()
    pat = src.make_frame("touch_pat", ts_ms=10)
    r_pat = rc.compute(frame=pat, surprise_norm=0.5, prev_action_kind="idle")
    assert r_pat.social > 0.5

    cliff = src.make_frame("cliff", ts_ms=20)
    r_cliff = rc.compute(
        frame=cliff,
        surprise_norm=0.8,
        prev_action_kind="approach_slow",
        reflex_events=[ReflexEvent(kind="cliff_stop", severity=1.0, ts_ms=20)],
    )
    assert r_cliff.physical < -0.5
