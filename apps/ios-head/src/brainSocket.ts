/**
 * Resilient local LAN WebSocket client speaking the exact /ws/head protocol.
 * Zero cloud dependencies — connects only to the user's local Brain Server.
 */
import type { FaceStateMessage, OutgoingHeadMessage } from "./types";

export interface SocketLike {
  readonly readyState: number;
  onopen: (() => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onclose: (() => void) | null;
  onerror: ((ev: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export type SocketFactory = (url: string) => SocketLike;

export function normalizeBrainWsUrl(hostOrUrl: string): string {
  const trimmed = hostOrUrl.trim();
  if (trimmed.startsWith("ws://") || trimmed.startsWith("wss://")) {
    return trimmed.endsWith("/ws/head") ? trimmed : `${trimmed.replace(/\/$/, "")}/ws/head`;
  }
  const clean = trimmed.replace(/^https?:\/\//, "").replace(/\/$/, "");
  const withPort = clean.includes(":") ? clean : `${clean}:8000`;
  return `ws://${withPort}/ws/head`;
}

export class BrainSocketClient {
  private ws: SocketLike | null = null;
  private stopped = true;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private backoffMs = 1000;
  private url = "";

  private readonly factory: SocketFactory;
  private readonly onFace: (msg: FaceStateMessage) => void;
  private readonly onStatus: (connected: boolean) => void;

  constructor(opts: {
    onFace: (msg: FaceStateMessage) => void;
    onStatus: (connected: boolean) => void;
    factory?: SocketFactory;
  }) {
    this.onFace = opts.onFace;
    this.onStatus = opts.onStatus;
    this.factory = opts.factory ?? ((u) => new WebSocket(u) as unknown as SocketLike);
  }

  public get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === 1;
  }

  public connect(hostOrUrl: string): void {
    this.disconnect();
    this.stopped = false;
    this.backoffMs = 1000;
    this.url = normalizeBrainWsUrl(hostOrUrl);
    this.openSocket();
  }

  public disconnect(): void {
    this.stopped = true;
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws !== null) {
      try {
        this.ws.close();
      } catch {
        // ignore close errors
      }
      this.ws = null;
    }
    this.onStatus(false);
  }

  public send(msg: OutgoingHeadMessage): boolean {
    if (!this.isConnected || !this.ws) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  private openSocket(): void {
    if (this.stopped) return;
    const ws = this.factory(this.url);
    this.ws = ws;
    ws.onopen = () => {
      this.backoffMs = 1000;
      this.onStatus(true);
    };
    ws.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(String(ev.data)) as FaceStateMessage;
        if (parsed && parsed.type === "face_state") {
          this.onFace(parsed);
        }
      } catch {
        // ignore malformed packets
      }
    };
    ws.onclose = () => {
      this.onStatus(false);
      if (!this.stopped) {
        this.reconnectTimer = setTimeout(() => this.openSocket(), this.backoffMs);
        this.backoffMs = Math.min(8000, Math.round(this.backoffMs * 1.6));
      }
    };
    ws.onerror = () => {
      // onclose handles reconnect
    };
  }
}
