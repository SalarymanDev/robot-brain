import { describe, expect, it, vi } from "vitest";
import { BrainSocketClient, normalizeBrainWsUrl, type SocketLike } from "./brainSocket";
import { DEFAULT_FACE_STATE } from "./types";

class FakeSocket implements SocketLike {
  readyState = 0;
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  sent: string[] = [];
  closed = false;

  send(data: string): void {
    this.sent.push(data);
  }
  close(): void {
    this.readyState = 3;
    this.closed = true;
    this.onclose?.();
  }
  triggerOpen(): void {
    this.readyState = 1;
    this.onopen?.();
  }
  triggerMessage(obj: object): void {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }
}

describe("BrainSocketClient", () => {
  it("normalizes LAN hostnames and URLs cleanly to /ws/head", () => {
    expect(normalizeBrainWsUrl("192.168.1.42")).toBe("ws://192.168.1.42:8000/ws/head");
    expect(normalizeBrainWsUrl("192.168.1.42:9000")).toBe("ws://192.168.1.42:9000/ws/head");
    expect(normalizeBrainWsUrl("wss://mac.local:8000")).toBe("wss://mac.local:8000/ws/head");
  });

  it("receives face_state updates and sends sensory messages", () => {
    const fake = new FakeSocket();
    const onFace = vi.fn();
    const onStatus = vi.fn();
    const client = new BrainSocketClient({
      onFace,
      onStatus,
      factory: () => fake,
    });

    client.connect("192.168.1.42:8000");
    fake.triggerOpen();
    expect(client.isConnected).toBe(true);
    expect(onStatus).toHaveBeenLastCalledWith(true);

    const msg = { ...DEFAULT_FACE_STATE, mode: "thinking" as const, ts_ms: 123 };
    fake.triggerMessage(msg);
    expect(onFace).toHaveBeenCalledWith(msg);

    const ok = client.send({
      type: "vision_frame",
      ts_ms: 200,
      jpeg_b64: "AAAA",
      width: 320,
      height: 240,
    });
    expect(ok).toBe(true);
    expect(JSON.parse(fake.sent[0])).toMatchObject({ type: "vision_frame", width: 320 });

    client.disconnect();
    expect(fake.closed).toBe(true);
  });
});
