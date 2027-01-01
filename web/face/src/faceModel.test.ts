import { describe, expect, it } from "vitest";
import {
  createFacePhysicsState,
  neuromodulatorsToTarget,
  stepFacePhysics,
} from "./faceModel";
import { DEFAULT_FACE_STATE, type FaceStateMessage } from "./types";

function makeMsg(patch: Partial<FaceStateMessage> = {}): FaceStateMessage {
  return {
    ...DEFAULT_FACE_STATE,
    ...patch,
    neuromodulators: {
      ...DEFAULT_FACE_STATE.neuromodulators,
      ...(patch.neuromodulators ?? {}),
    },
    gaze: { ...DEFAULT_FACE_STATE.gaze, ...(patch.gaze ?? {}) },
    cognitive: { ...DEFAULT_FACE_STATE.cognitive, ...(patch.cognitive ?? {}) },
    cue: { ...DEFAULT_FACE_STATE.cue, ...(patch.cue ?? {}) },
  };
}

describe("faceModel", () => {
  it("maps extreme neuromodulators within safe geometric bounds", () => {
    const surprised = neuromodulatorsToTarget(
      makeMsg({
        neuromodulators: {
          dopamine_fast: 1,
          dopamine_slow: 1,
          surprise: 1,
          thinking: 0,
          curiosity_boredom: 1,
          startle: 0,
        },
      }),
    );
    expect(surprised.eyeScale).toBeLessThanOrEqual(1.35);
    expect(surprised.pupilScale).toBeLessThanOrEqual(1.4);
    expect(surprised.lowerLidCurve).toBeGreaterThan(0.7);
  });

  it("performs upward-sideways cognitive gaze aversion when thinking > 0.6", () => {
    const thinking = neuromodulatorsToTarget(
      makeMsg({
        mode: "thinking",
        gaze: { x: 0, y: 0, avert_thinking: false },
        neuromodulators: {
          ...DEFAULT_FACE_STATE.neuromodulators,
          thinking: 0.85,
        },
      }),
    );
    expect(thinking.gazeX).toBeGreaterThan(0.3);
    expect(thinking.gazeY).toBeLessThan(-0.3);
  });

  it("closes eyelids and pulses softly in sleep mode", () => {
    const sleep = neuromodulatorsToTarget(makeMsg({ mode: "sleep" }), 1.25);
    expect(sleep.upperLidDroop).toBeGreaterThan(0.9);
    expect(sleep.glow).toBeLessThan(0.5);
  });

  it("converges smoothly with spring physics and triggers release blink", () => {
    const init = neuromodulatorsToTarget(DEFAULT_FACE_STATE);
    const phys = createFacePhysicsState(init);
    const targetMsg = makeMsg({
      neuromodulators: {
        ...DEFAULT_FACE_STATE.neuromodulators,
        dopamine_fast: 0.9,
      },
      cue: { chirp: "none", release_blink: true },
    });

    const first = stepFacePhysics(phys, targetMsg, 0.03, () => 0.5);
    expect(first.blinkClosed).toBeGreaterThan(0);

    let last = first;
    const steadyMsg = makeMsg({
      neuromodulators: {
        ...DEFAULT_FACE_STATE.neuromodulators,
        dopamine_fast: 0.9,
      },
    });
    for (let i = 0; i < 60; i++) {
      last = stepFacePhysics(phys, steadyMsg, 1 / 60, () => 0.5);
    }
    expect(last.lowerLidCurve).toBeGreaterThan(0.5);
    expect(last.blinkClosed).toBe(0);
  });
});
