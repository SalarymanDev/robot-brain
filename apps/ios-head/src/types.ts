export type FaceMode = "awake" | "thinking" | "sleep" | "startled" | "offline";
export type ChirpKind = "none" | "curious" | "happy" | "startle" | "thinking";

export interface NeuromodulatorState {
  dopamine_fast: number;
  dopamine_slow: number;
  surprise: number;
  thinking: number;
  curiosity_boredom: number;
  startle: number;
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

export interface VisionFrameMessage {
  type: "vision_frame";
  ts_ms: number;
  jpeg_b64: string;
  width: number;
  height: number;
}

export interface AudioChunkMessage {
  type: "audio_chunk";
  ts_ms: number;
  pcm16_b64: string;
  sample_rate: number;
}

export interface PhoneImuMessage {
  type: "phone_imu";
  ts_ms: number;
  imu: {
    accel_mag: number;
    jolt: number;
    pitch_deg: number;
    roll_deg: number;
  };
}

export interface UserEventMessage {
  type: "user_event";
  ts_ms: number;
  event: "tap" | "teach_label" | "sleep_toggle" | "mute_toggle" | "wake";
  payload?: string | null;
}

export type OutgoingHeadMessage =
  | VisionFrameMessage
  | AudioChunkMessage
  | PhoneImuMessage
  | UserEventMessage;

export const DEFAULT_FACE_STATE: FaceStateMessage = {
  type: "face_state",
  ts_ms: 0,
  mode: "offline",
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
