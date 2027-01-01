/**
 * Opt-in phone camera JPEG, 16 kHz PCM16 mic, and DeviceMotion IMU capture over WebSocket.
 */
export type SendFn = (msg: object) => void;

export class PhoneSensesBridge {
  private active = false;
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private frameTimer: number | null = null;
  private audioCtx: AudioContext | null = null;
  private imuHandler: ((ev: DeviceMotionEvent) => void) | null = null;

  public get isActive(): boolean {
    return this.active;
  }

  public async start(send: SendFn, fps = 3): Promise<void> {
    if (this.active) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera/Mic requires HTTPS or localhost.");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 320, height: 240, facingMode: "user" },
      audio: { channelCount: 1, sampleRate: 16000 },
    });
    this.stream = stream;

    const video = document.createElement("video");
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    this.video = video;

    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 240;
    const ctx = canvas.getContext("2d");

    this.frameTimer = window.setInterval(() => {
      if (!ctx || !this.video || this.video.readyState < 2) return;
      ctx.drawImage(this.video, 0, 0, 320, 240);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.68);
      const b64 = dataUrl.split(",")[1];
      if (b64) {
        send({
          type: "vision_frame",
          ts_ms: Date.now(),
          jpeg_b64: b64,
          width: 320,
          height: 240,
        });
      }
    }, Math.round(1000 / fps));

    // Microphone PCM16 capture
    const audioCtx = new AudioContext({ sampleRate: 16000 });
    this.audioCtx = audioCtx;
    const src = audioCtx.createMediaStreamSource(stream);
    const proc = audioCtx.createScriptProcessor(2048, 1, 1);
    proc.onaudioprocess = (ev) => {
      const f32 = ev.inputBuffer.getChannelData(0);
      const pcm = new Int16Array(f32.length);
      for (let i = 0; i < f32.length; i++) {
        const s = Math.max(-1, Math.min(1, f32[i]));
        pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      const bytes = new Uint8Array(pcm.buffer);
      let bin = "";
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      send({
        type: "audio_chunk",
        ts_ms: Date.now(),
        pcm16_b64: btoa(bin),
        sample_rate: audioCtx.sampleRate,
      });
    };
    src.connect(proc);
    proc.connect(audioCtx.destination);

    // Optional phone IMU jolt detection (handles iOS 13+ permission prompt inside user gesture)
    const dm = DeviceMotionEvent as unknown as {
      requestPermission?: () => Promise<"granted" | "denied">;
    };
    let imuAllowed = true;
    if (typeof dm?.requestPermission === "function") {
      try {
        imuAllowed = (await dm.requestPermission()) === "granted";
      } catch {
        imuAllowed = false;
      }
    }
    if (imuAllowed) {
      this.imuHandler = (ev: DeviceMotionEvent) => {
        const a = ev.accelerationIncludingGravity;
        if (!a || a.x == null || a.y == null || a.z == null) return;
        const gMag = Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z) / 9.81;
        const jolt = Math.max(0, Math.min(1, Math.abs(gMag - 1.0) / 1.5));
        send({
          type: "phone_imu",
          ts_ms: Date.now(),
          imu: { accel_mag: gMag, jolt, pitch_deg: 0, roll_deg: 0 },
        });
      };
      window.addEventListener("devicemotion", this.imuHandler);
    }
    this.active = true;
  }

  public stop(): void {
    if (this.frameTimer !== null) {
      window.clearInterval(this.frameTimer);
      this.frameTimer = null;
    }
    if (this.imuHandler) {
      window.removeEventListener("devicemotion", this.imuHandler);
      this.imuHandler = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    this.video = null;
    this.active = false;
  }
}
