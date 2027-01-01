export type FaceMode = "awake" | "thinking" | "sleep" | "startled" | "offline";
export type ChirpKind = "none" | "curious" | "happy" | "startle" | "thinking";

export interface NeuromodulatorState {
  dopamine_fast: number; // [-1, 1]
  dopamine_slow: number; // [-1, 1]
  surprise: number; // [0, 1]
  thinking: number; // [0, 1]
  curiosity_boredom: number; // [-1, 1]
  startle: number; // [0, 1]
}

export interface FaceGaze {
  x: number;
  y: number;
  avert_thinking: boolean;
}

export interface CognitiveHudState {
  loop_depth: number;
  max_loops: number;
  active_slots: number;
  recalled_label: string | null;
  sleep_progress: number | null;
}

export interface ExpressionCue {
  chirp: ChirpKind;
  release_blink: boolean;
}

export interface FaceStateMessage {
  type: "face_state";
  ts_ms: number;
  mode: FaceMode;
  neuromodulators: NeuromodulatorState;
  gaze: FaceGaze;
  cognitive: CognitiveHudState;
  cue: ExpressionCue;
}

export const DEFAULT_FACE_STATE: FaceStateMessage = {
  type: "face_state",
  ts_ms: 0,
  mode: "awake",
  neuromodulators: {
    dopamine_fast: 0,
    dopamine_slow: 0.1,
    surprise: 0,
    thinking: 0,
    curiosity_boredom: 0.1,
    startle: 0,
  },
  gaze: { x: 0, y: 0, avert_thinking: false },
  cognitive: {
    loop_depth: 1,
    max_loops: 8,
    active_slots: 0,
    recalled_label: null,
    sleep_progress: null,
  },
  cue: { chirp: "none", release_blink: false },
};
