import {
  createFacePhysicsState,
  neuromodulatorsToTarget,
  stepFacePhysics,
} from "./faceModel";
import { renderFace } from "./renderer";
import { PhoneSensesBridge } from "./senses";
import { ChirpSynth } from "./synth";
import {
  DEFAULT_FACE_STATE,
  type ChirpKind,
  type FaceStateMessage,
} from "./types";

const canvas = document.getElementById("face-canvas") as HTMLCanvasElement;
const ctx = canvas.getContext("2d")!;
const hudEl = document.getElementById("hud") as HTMLDivElement;
const hotspot = document.getElementById("hud-hotspot") as HTMLDivElement;
const startPill = document.getElementById("start-pill") as HTMLButtonElement;

const params = new URLSearchParams(window.location.search);
let debugMode = params.get("debug") === "1";

const synth = new ChirpSynth();
const senses = new PhoneSensesBridge();
let currentState: FaceStateMessage = structuredClone(DEFAULT_FACE_STATE);
const phys = createFacePhysicsState(neuromodulatorsToTarget(currentState));

let ws: WebSocket | null = null;
let wsConnected = false;
const history: Array<{ da: number; surp: number; think: number; cur: number; str: number }> = [];

function sendWs(obj: object): void {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function connectWs(): void {
  if (debugMode) return;
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${window.location.host}/ws/head`;
  let backoffMs = 1000;

  const open = () => {
    ws = new WebSocket(url);
    ws.onopen = () => {
      wsConnected = true;
      backoffMs = 1000;
      renderHudStatus();
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as FaceStateMessage;
        if (msg.type === "face_state") {
          currentState = msg;
          if (msg.cue.chirp !== "none") synth.play(msg.cue.chirp);
          pushHistory(msg);
          renderHudStatus();
        }
      } catch {
        // ignore malformed packets
      }
    };
    ws.onclose = () => {
      wsConnected = false;
      if (!debugMode) {
        currentState = { ...currentState, mode: "offline" };
        renderHudStatus();
        window.setTimeout(open, backoffMs);
        backoffMs = Math.min(8000, backoffMs * 1.6);
      }
    };
  };
  open();
}

function pushHistory(msg: FaceStateMessage): void {
  const m = msg.neuromodulators;
  history.push({
    da: m.dopamine_fast,
    surp: m.surprise,
    think: m.thinking,
    cur: m.curiosity_boredom,
    str: m.startle,
  });
  if (history.length > 100) history.shift();
}

function buildHud(): void {
  hudEl.innerHTML = `
    <div class="hud-row"><strong>LOOI Brain Oscilloscope</strong><span id="hud-conn">offline</span></div>
    <div class="hud-row"><span id="hud-cog">K=1/8 · slots=0</span><span id="hud-label"></span></div>
    <canvas id="sparkline" width="290" height="68"></canvas>
    <div id="sliders"></div>
    <div class="hud-btns">
      <button id="btn-senses">Enable Eyes &amp; Ears</button>
      <button id="btn-mute">Mute: Off</button>
      <button id="btn-sleep">Sleep Toggle</button>
      <button id="btn-debug">Debug Sliders: ${debugMode ? "On" : "Off"}</button>
    </div>
    <div class="hud-btns">
      <button data-chirp="curious">Chirp: Curious</button>
      <button data-chirp="happy">Chirp: Happy</button>
      <button data-chirp="startle">Chirp: Startle</button>
      <button data-chirp="thinking">Chirp: Think</button>
    </div>
    <div id="teach-row">
      <input id="teach-input" placeholder="Teach object label (e.g. red mug)" />
      <button id="btn-teach">Teach</button>
    </div>
  `;

  const slidersDiv = hudEl.querySelector("#sliders") as HTMLDivElement;
  const defs: Array<{ key: string; label: string; min: number; max: number; step: number }> = [
    { key: "dopamine_fast", label: "Dopamine", min: -1, max: 1, step: 0.05 },
    { key: "surprise", label: "Surprise", min: 0, max: 1, step: 0.05 },
    { key: "thinking", label: "Thinking K", min: 0, max: 1, step: 0.05 },
    { key: "curiosity_boredom", label: "Curiosity/Bored", min: -1, max: 1, step: 0.05 },
    { key: "startle", label: "Startle", min: 0, max: 1, step: 0.05 },
    { key: "gaze_x", label: "Gaze X", min: -1, max: 1, step: 0.05 },
    { key: "gaze_y", label: "Gaze Y", min: -1, max: 1, step: 0.05 },
  ];

  for (const d of defs) {
    const row = document.createElement("div");
    row.className = "hud-row";
    row.innerHTML = `<label style="width:95px">${d.label}</label><input type="range" min="${d.min}" max="${d.max}" step="${d.step}" value="0" />`;
    const input = row.querySelector("input") as HTMLInputElement;
    input.addEventListener("input", () => {
      debugMode = true;
      const val = Number(input.value);
      if (d.key === "gaze_x") currentState.gaze.x = val;
      else if (d.key === "gaze_y") currentState.gaze.y = val;
      else {
        (currentState.neuromodulators as unknown as Record<string, number>)[d.key] = val;
      }
      currentState.mode =
        currentState.neuromodulators.startle > 0.6
          ? "startled"
          : currentState.neuromodulators.thinking > 0.6
            ? "thinking"
            : "awake";
      pushHistory(currentState);
      renderHudStatus();
    });
    slidersDiv.appendChild(row);
  }

  (hudEl.querySelector("#btn-mute") as HTMLButtonElement).onclick = (ev) => {
    synth.muted = !synth.muted;
    (ev.currentTarget as HTMLButtonElement).textContent = `Mute: ${synth.muted ? "On" : "Off"}`;
    sendWs({ type: "user_event", ts_ms: Date.now(), event: "mute_toggle" });
  };

  (hudEl.querySelector("#btn-sleep") as HTMLButtonElement).onclick = () => {
    currentState.mode = currentState.mode === "sleep" ? "awake" : "sleep";
    sendWs({ type: "user_event", ts_ms: Date.now(), event: "sleep_toggle" });
    renderHudStatus();
  };

  (hudEl.querySelector("#btn-debug") as HTMLButtonElement).onclick = (ev) => {
    debugMode = !debugMode;
    (ev.currentTarget as HTMLButtonElement).textContent = `Debug Sliders: ${debugMode ? "On" : "Off"}`;
    if (!debugMode && !wsConnected) connectWs();
  };

  (hudEl.querySelector("#btn-senses") as HTMLButtonElement).onclick = async (ev) => {
    const btn = ev.currentTarget as HTMLButtonElement;
    synth.unlock();
    if (senses.isActive) {
      senses.stop();
      btn.textContent = "Enable Eyes & Ears";
    } else {
      try {
        await senses.start(sendWs, 3);
        btn.textContent = "Stop Eyes & Ears";
      } catch (err) {
        btn.textContent = `Error: ${(err as Error).message}`;
      }
    }
  };

  hudEl.querySelectorAll<HTMLButtonElement>("button[data-chirp]").forEach((btn) => {
    btn.onclick = () => synth.play((btn.dataset.chirp as ChirpKind) ?? "none", true);
  });

  (hudEl.querySelector("#btn-teach") as HTMLButtonElement).onclick = () => {
    const inp = hudEl.querySelector("#teach-input") as HTMLInputElement;
    const label = inp.value.trim();
    if (!label) return;
    sendWs({ type: "user_event", ts_ms: Date.now(), event: "teach_label", payload: label });
    currentState.cognitive.recalled_label = label;
    inp.value = "";
    renderHudStatus();
  };
}

function renderHudStatus(): void {
  const connEl = hudEl.querySelector("#hud-conn");
  const cogEl = hudEl.querySelector("#hud-cog");
  const lblEl = hudEl.querySelector("#hud-label");
  if (connEl) connEl.textContent = debugMode ? "debug-local" : wsConnected ? "ws:live" : "ws:offline";
  if (cogEl) {
    cogEl.textContent = `mode=${currentState.mode} · K=${currentState.cognitive.loop_depth}/${currentState.cognitive.max_loops} · slots=${currentState.cognitive.active_slots}`;
  }
  if (lblEl) lblEl.textContent = currentState.cognitive.recalled_label ?? "";

  const sp = hudEl.querySelector("#sparkline") as HTMLCanvasElement | null;
  if (!sp || history.length < 2) return;
  const sctx = sp.getContext("2d");
  if (!sctx) return;
  sctx.clearRect(0, 0, sp.width, sp.height);
  const drawLine = (vals: number[], color: string, minV: number, maxV: number) => {
    sctx.beginPath();
    sctx.strokeStyle = color;
    sctx.lineWidth = 1.5;
    vals.forEach((v, idx) => {
      const x = (idx / Math.max(1, vals.length - 1)) * sp.width;
      const y = sp.height - ((v - minV) / (maxV - minV)) * (sp.height - 6) - 3;
      if (idx === 0) sctx.moveTo(x, y);
      else sctx.lineTo(x, y);
    });
    sctx.stroke();
  };
  drawLine(history.map((h) => h.da), "#ffd166", -1, 1);
  drawLine(history.map((h) => h.surp), "#4cc9f0", 0, 1);
  drawLine(history.map((h) => h.think), "#b5179e", 0, 1);
  drawLine(history.map((h) => h.str), "#ff4d6d", 0, 1);
}

hotspot.addEventListener("click", () => {
  hudEl.classList.toggle("hidden");
  synth.unlock();
});

canvas.addEventListener("click", () => {
  synth.unlock();
  sendWs({ type: "user_event", ts_ms: Date.now(), event: "tap" });
});

function resize(): void {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resize);
resize();

// Request screen wake lock when supported
if ("wakeLock" in navigator) {
  void (navigator as Navigator & { wakeLock?: { request: (t: string) => Promise<unknown> } }).wakeLock
    ?.request("screen")
    .catch(() => {});
}

buildHud();
if (debugMode) {
  hudEl.classList.remove("hidden");
  startPill.classList.add("hidden");
}
startPill.addEventListener("click", async () => {
  synth.unlock();
  try {
    await senses.start(sendWs, 3);
    startPill.classList.add("hidden");
    const btn = hudEl.querySelector("#btn-senses") as HTMLButtonElement | null;
    if (btn) btn.textContent = "Stop Eyes & Ears";
  } catch (err) {
    startPill.textContent = `Camera/Mic unavailable (${(err as Error).message}) — tap to hide`;
    startPill.onclick = () => startPill.classList.add("hidden");
  }
});
connectWs();

let lastTs = performance.now();
function loop(now: number): void {
  const dt = (now - lastTs) / 1000;
  lastTs = now;
  const geom = stepFacePhysics(phys, currentState, dt);
  renderFace(ctx, window.innerWidth, window.innerHeight, geom, phys.timeS);
  // Clear one-shot cues after consuming
  if (currentState.cue.release_blink) currentState.cue.release_blink = false;
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
