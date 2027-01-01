/**
 * Native iOS RobotSenses Expo module:
 * - Echo-cancelled 16 kHz mono PCM16 mic + 24 kHz speaker
 * - Front-camera 320x240 JPEG frames (2-5 Hz)
 * - CoreMotion IMU jolt/tilt stream
 */
import { type EventSubscription, NativeModule, requireNativeModule } from "expo";

export type PermissionStatus = "granted" | "denied" | "undetermined";

export interface AudioStartOptions {
  micSampleRate?: number;
  chunkMs?: number;
  speakerSampleRate?: number;
  echoCancellation?: boolean;
  microphone?: boolean;
}

export interface CameraStartOptions {
  fps?: number;
  width?: number;
  height?: number;
}

export type RobotSensesEvents = {
  onMicAudio(event: { data: string; level: number }): void;
  onPlayback(event: { state: "started" | "drained" | "flushed" }): void;
  onAudioState(event: { state: string; message?: string }): void;
  onVisionFrame(event: { jpeg_b64: string; width: number; height: number }): void;
  onPhoneImu(event: {
    accel_mag: number;
    jolt: number;
    pitch_deg: number;
    roll_deg: number;
  }): void;
};

declare class RobotSensesModule extends NativeModule<RobotSensesEvents> {
  requestMicrophonePermission(): Promise<PermissionStatus>;
  requestCameraPermission(): Promise<PermissionStatus>;
  startAudio(options?: AudioStartOptions): Promise<void>;
  stopAudio(): Promise<void>;
  playAudio(pcmBase64: string): void;
  stopPlayback(): void;
  startCamera(options?: CameraStartOptions): Promise<void>;
  stopCamera(): Promise<void>;
  startMotion(hz: number): void;
  stopMotion(): void;
}

export const RobotSenses = requireNativeModule<RobotSensesModule>("RobotSenses");
export type { EventSubscription };
