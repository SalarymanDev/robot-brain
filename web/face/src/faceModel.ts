/**
 * Pure, DOM-free parametric face model & 60 FPS spring-damper physics.
 * Implements docs/expression.md §3.
 */
import type { FaceStateMessage } from "./types";

export interface FaceGeometry {
  eyeScale: number; // [0.7, 1.35]
  pupilScale: number; // [0.6, 1.4]
  gazeX: number; // [-1, 1]
  gazeY: number; // [-1, 1]
  upperLidDroop: number; // [0, 1]
  upperLidSlant: number; // [-1, 1]
  lowerLidCurve: number; // [0, 1]
  squintAsymmetry: number; // [-0.3, 0.3]
  microTremor: number; // [0, 1]
  hueDeg: number; // [0, 360]
  glow: number; // [0, 1]
  blinkClosed: number; // [0, 1]
}

export interface SpringChannel {
  value: number;
  velocity: number;
}

export interface FacePhysicsState {
  channels: Record<keyof FaceGeometry, SpringChannel>;
  timeS: number;
  blinkTimerS: number;
  blinkPhase: "open" | "closing" | "opening";
  blinkProgress: number;
  saccadeTimerS: number;
  saccadeOffsetX: number;
  saccadeOffsetY: number;
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function neuromodulatorsToTarget(msg: FaceStateMessage, timeS = 0): FaceGeometry {
  const m = msg.neuromodulators;
  const isSleep = msg.mode === "sleep";
  const isOffline = msg.mode === "offline";

  const boredom = Math.max(0, -m.curiosity_boredom);
  const curiosity = Math.max(0, m.curiosity_boredom);
  const positiveDa = Math.max(0, 0.7 * m.dopamine_fast + 0.3 * m.dopamine_slow);

  const eyeScale = clamp(
    isSleep ? 0.85 : 1.0 + 0.25 * m.surprise + 0.2 * m.startle - 0.18 * boredom,
    0.7,
    1.35,
  );
  const pupilScale = clamp(
    isSleep ? 0.7 : 1.0 + 0.32 * m.surprise + 0.22 * curiosity - 0.15 * boredom,
    0.6,
    1.4,
  );

  // Human-like upward-and-sideways cognitive gaze aversion during deep K-loop thinking
  const shouldAvert = !isSleep && (msg.gaze.avert_thinking || m.thinking > 0.6);
  const gazeX = clamp(shouldAvert ? 0.55 : msg.gaze.x, -1, 1);
  const gazeY = clamp(shouldAvert ? -0.45 : msg.gaze.y, -1, 1);

  const upperLidDroop = clamp(
    isSleep
      ? 0.96
      : isOffline
        ? 0.45
        : Math.max(0, 0.55 * boredom - 0.6 * m.surprise - 0.7 * m.startle),
    0,
    1,
  );

  const upperLidSlant = clamp(
    isSleep
      ? 0
      : 0.45 * m.thinking - 0.55 * m.startle - 0.25 * m.surprise,
    -1,
    1,
  );

  const lowerLidCurve = clamp(
    isSleep ? 0.25 : positiveDa * 0.95 - 0.4 * m.startle,
    0,
    1,
  );

  const squintAsymmetry = clamp(
    !isSleep && curiosity > 0.4 ? 0.22 * curiosity * (0.4 + 0.6 * m.thinking) : 0,
    -0.3,
    0.3,
  );

  const microTremor = clamp(m.startle > 0.5 ? (m.startle - 0.5) * 2.0 : 0, 0, 1);

  // Cyan default (~192°); warm amber on dopamine (~42°); cool indigo during thinking (~248°)
  let hueDeg = 192;
  if (isSleep) {
    hueDeg = 215;
  } else if (m.startle > 0.55) {
    hueDeg = 12;
  } else if (positiveDa > 0.35 && positiveDa >= m.thinking) {
    hueDeg = 192 - (192 - 42) * clamp((positiveDa - 0.2) / 0.8, 0, 1);
  } else if (m.thinking > 0.4) {
    hueDeg = 192 + (252 - 192) * clamp((m.thinking - 0.35) / 0.65, 0, 1);
  }

  const sleepBreath = 0.22 + 0.14 * (0.5 + 0.5 * Math.sin(timeS * 2 * Math.PI * 0.2));
  const remFlicker =
    isSleep && msg.cognitive.sleep_progress !== null
      ? 0.08 * (0.5 + 0.5 * Math.sin(timeS * 9.0))
      : 0;
  const glow = clamp(
    isSleep
      ? sleepBreath + remFlicker
      : isOffline
        ? 0.3
        : 0.65 + 0.3 * positiveDa + 0.2 * m.surprise,
    0.1,
    1.0,
  );

  return {
    eyeScale,
    pupilScale,
    gazeX,
    gazeY,
    upperLidDroop,
    upperLidSlant,
    lowerLidCurve,
    squintAsymmetry,
    microTremor,
    hueDeg,
    glow,
    blinkClosed: 0,
  };
}

export function createFacePhysicsState(initial: FaceGeometry): FacePhysicsState {
  const channels = {} as Record<keyof FaceGeometry, SpringChannel>;
  for (const key of Object.keys(initial) as Array<keyof FaceGeometry>) {
    channels[key] = { value: initial[key], velocity: 0 };
  }
  return {
    channels,
    timeS: 0,
    blinkTimerS: 2.8,
    blinkPhase: "open",
    blinkProgress: 0,
    saccadeTimerS: 1.4,
    saccadeOffsetX: 0,
    saccadeOffsetY: 0,
  };
}

function stepSpring(ch: SpringChannel, target: number, dt: number, stiffness = 140, damping = 18): void {
  const force = stiffness * (target - ch.value) - damping * ch.velocity;
  ch.velocity += force * dt;
  ch.value += ch.velocity * dt;
}

export function stepFacePhysics(
  state: FacePhysicsState,
  msg: FaceStateMessage,
  dtS: number,
  rng: () => number = Math.random,
): FaceGeometry {
  const dt = clamp(dtS, 0.001, 0.05);
  state.timeS += dt;
  const target = neuromodulatorsToTarget(msg, state.timeS);
  const m = msg.neuromodulators;
  const isSleep = msg.mode === "sleep";

  // Micro-saccades when awake and not staring rigidly during startle
  state.saccadeTimerS -= dt;
  if (state.saccadeTimerS <= 0) {
    state.saccadeTimerS = 0.8 + rng() * 1.7;
    if (!isSleep && m.startle < 0.5) {
      state.saccadeOffsetX = (rng() * 2 - 1) * 0.035;
      state.saccadeOffsetY = (rng() * 2 - 1) * 0.025;
    } else {
      state.saccadeOffsetX = 0;
      state.saccadeOffsetY = 0;
    }
  }

  // Blink state machine: suppress during high thinking/surprise; release-blink immediately on cue
  const suppressed = !isSleep && (m.thinking > 0.65 || m.surprise > 0.7 || m.startle > 0.6);
  if (msg.cue.release_blink && state.blinkPhase === "open" && !isSleep) {
    state.blinkPhase = "closing";
    state.blinkProgress = 0;
  } else if (state.blinkPhase === "open" && !isSleep) {
    state.blinkTimerS -= dt * (suppressed ? 0.15 : 1.0);
    if (state.blinkTimerS <= 0 && !suppressed) {
      state.blinkPhase = "closing";
      state.blinkProgress = 0;
      state.blinkTimerS = 2.4 + rng() * 3.2;
    }
  }

  let blinkVal = 0;
  if (state.blinkPhase === "closing") {
    state.blinkProgress += dt / 0.065; // 65 ms fast close
    if (state.blinkProgress >= 1) {
      state.blinkProgress = 0;
      state.blinkPhase = "opening";
      blinkVal = 1;
    } else {
      blinkVal = state.blinkProgress;
    }
  } else if (state.blinkPhase === "opening") {
    state.blinkProgress += dt / 0.11; // 110 ms smooth open
    if (state.blinkProgress >= 1) {
      state.blinkProgress = 0;
      state.blinkPhase = "open";
      blinkVal = 0;
    } else {
      blinkVal = 1 - state.blinkProgress;
    }
  }

  target.gazeX = clamp(target.gazeX + state.saccadeOffsetX, -1, 1);
  target.gazeY = clamp(target.gazeY + state.saccadeOffsetY, -1, 1);

  for (const key of Object.keys(target) as Array<keyof FaceGeometry>) {
    if (key === "blinkClosed") {
      state.channels[key].value = blinkVal;
      continue;
    }
    const stiff = key === "hueDeg" ? 45 : key === "gazeX" || key === "gazeY" ? 180 : 135;
    const damp = key === "hueDeg" ? 12 : 19;
    stepSpring(state.channels[key], target[key], dt, stiff, damp);
  }

  return {
    eyeScale: clamp(state.channels.eyeScale.value, 0.7, 1.35),
    pupilScale: clamp(state.channels.pupilScale.value, 0.6, 1.4),
    gazeX: clamp(state.channels.gazeX.value, -1, 1),
    gazeY: clamp(state.channels.gazeY.value, -1, 1),
    upperLidDroop: clamp(state.channels.upperLidDroop.value, 0, 1),
    upperLidSlant: clamp(state.channels.upperLidSlant.value, -1, 1),
    lowerLidCurve: clamp(state.channels.lowerLidCurve.value, 0, 1),
    squintAsymmetry: clamp(state.channels.squintAsymmetry.value, -0.3, 0.3),
    microTremor: clamp(state.channels.microTremor.value, 0, 1),
    hueDeg: ((state.channels.hueDeg.value % 360) + 360) % 360,
    glow: clamp(state.channels.glow.value, 0.1, 1.0),
    blinkClosed: blinkVal,
  };
}
