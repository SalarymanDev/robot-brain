/**
 * Procedural WebAudio non-verbal chirp synthesizer (zero audio asset files).
 */
import type { ChirpKind } from "./types";

export class ChirpSynth {
  private ctx: AudioContext | null = null;
  private lastPlayedMs = 0;
  public muted = false;
  private readonly cooldownMs: number;

  constructor(cooldownMs = 2000) {
    this.cooldownMs = cooldownMs;
  }

  public unlock(): void {
    if (!this.ctx && typeof AudioContext !== "undefined") {
      this.ctx = new AudioContext();
    }
    if (this.ctx && this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
  }

  public play(kind: ChirpKind, force = false): void {
    if (this.muted || kind === "none") return;
    const nowMs = Date.now();
    if (!force && nowMs - this.lastPlayedMs < this.cooldownMs) return;
    this.unlock();
    if (!this.ctx) return;
    this.lastPlayedMs = nowMs;

    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.connect(gain);
    gain.connect(this.ctx.destination);

    if (kind === "curious") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(880, now + 0.14);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(0.08, now + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
      osc.start(now);
      osc.stop(now + 0.2);
    } else if (kind === "happy") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(587, now);
      osc.frequency.setValueAtTime(784, now + 0.07);
      osc.frequency.setValueAtTime(1046, now + 0.14);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(0.09, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.26);
      osc.start(now);
      osc.stop(now + 0.28);
    } else if (kind === "startle") {
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(720, now);
      osc.frequency.exponentialRampToValueAtTime(240, now + 0.12);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(0.07, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
      osc.start(now);
      osc.stop(now + 0.16);
    } else if (kind === "thinking") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(310, now);
      osc.frequency.linearRampToValueAtTime(340, now + 0.18);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.exponentialRampToValueAtTime(0.035, now + 0.04);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.2);
      osc.start(now);
      osc.stop(now + 0.22);
    }
  }
}
