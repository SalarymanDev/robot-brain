import { describe, expect, it } from "vitest";
import { createFacePhysicsState, neuromodulatorsToTarget, stepFacePhysics } from "./faceModel";
import { DEFAULT_FACE_STATE } from "./types";

describe("ios-head faceModel", () => {
  it("supports cognitive gaze aversion and sleep lid closure", () => {
    const thinking = neuromodulatorsToTarget({
      ...DEFAULT_FACE_STATE,
      mode: "thinking",
      neuromodulators: { ...DEFAULT_FACE_STATE.neuromodulators, thinking: 0.85 },
    });
    expect(thinking.gazeX).toBeGreaterThan(0.3);
    expect(thinking.gazeY).toBeLessThan(-0.3);

    const sleep = neuromodulatorsToTarget({ ...DEFAULT_FACE_STATE, mode: "sleep" }, 1.0);
    expect(sleep.upperLidDroop).toBeGreaterThan(0.9);
  });

  it("converges smoothly via spring physics", () => {
    const phys = createFacePhysicsState(neuromodulatorsToTarget(DEFAULT_FACE_STATE));
    const happy = {
      ...DEFAULT_FACE_STATE,
      mode: "awake" as const,
      neuromodulators: { ...DEFAULT_FACE_STATE.neuromodulators, dopamine_fast: 0.9 },
    };
    let out = neuromodulatorsToTarget(DEFAULT_FACE_STATE);
    for (let i = 0; i < 60; i++) {
      out = stepFacePhysics(phys, happy, 1 / 60, () => 0.5);
    }
    expect(out.lowerLidCurve).toBeGreaterThan(0.5);
  });
});
