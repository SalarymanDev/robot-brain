import type { FaceStateMessage } from "./types";

interface InspectorSlotInfo {
  slot_id: number;
  modality: string;
  salience: number;
  age_ticks: number;
  pinned: boolean;
  label: string | null;
}

interface InspectorPrototypeInfo {
  prototype_id: string;
  label: string;
  observation_count: number;
  confidence: number;
}

interface InspectorSnapshot {
  type: "inspector_snapshot";
  ts_ms: number;
  tick: number;
  face: FaceStateMessage;
  surprise_raw: number;
  surprise_norm: number;
  input_gate: number;
  converged: boolean;
  action_kind: string;
  reward_total: number;
  reward_rpe: number;
  slots: InspectorSlotInfo[];
  episode_count: number;
  prototypes: InspectorPrototypeInfo[];
  latest_jpeg_b64: string | null;
  robot_connection: string;
  battery_percent: number | null;
  external_power: boolean | null;
  head_position: number | null;
  floor_all_ok: boolean | null;
  proximity_level: number | null;
  touch_left: boolean;
  touch_right: boolean;
  head_clients: number;
  last_utterance: string | null;
  last_sleep_summary: string | null;
}

const connBadge = document.getElementById("conn-badge") as HTMLSpanElement;
const camImg = document.getElementById("cam-img") as HTMLImageElement;
const camOverlay = document.getElementById("cam-overlay") as HTMLCanvasElement;
const camMeta = document.getElementById("cam-meta") as HTMLDivElement;
const hwKv = document.getElementById("hw-kv") as HTMLDivElement;
const sparkCanvas = document.getElementById("spark") as HTMLCanvasElement;
const modKv = document.getElementById("mod-kv") as HTMLDivElement;
const cortexMeta = document.getElementById("cortex-meta") as HTMLDivElement;
const slotsList = document.getElementById("slots-list") as HTMLDivElement;
const hippoMeta = document.getElementById("hippo-meta") as HTMLDivElement;
const protoList = document.getElementById("proto-list") as HTMLDivElement;
const extraMeta = document.getElementById("extra-meta") as HTMLDivElement;

let ws: WebSocket | null = null;
const hist: Array<{ da: number; surp: number; think: number; cur: number; str: number }> = [];

function sendControl(action: string, payload: string | null = null): void {
  const body = { type: "inspector_control", action, payload };
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(body));
  } else {
    void fetch("./api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }
}

document.querySelectorAll<HTMLButtonElement>("button[data-act]").forEach((btn) => {
  btn.onclick = () => sendControl(btn.dataset.act ?? "pat");
});

const teachInput = document.getElementById("teach-label") as HTMLInputElement;
(document.getElementById("btn-teach") as HTMLButtonElement).onclick = () => {
  const lbl = teachInput.value.trim();
  if (!lbl) return;
  sendControl("teach_label", lbl);
  teachInput.value = "";
};

function kvHtml(rows: Array<[string, string]>): string {
  return rows
    .map(([k, v]) => `<span class="muted">${k}</span><span>${v}</span>`)
    .join("");
}

function drawSpark(): void {
  const ctx = sparkCanvas.getContext("2d");
  if (!ctx || hist.length < 2) return;
  const w = sparkCanvas.width;
  const h = sparkCanvas.height;
  ctx.clearRect(0, 0, w, h);

  const series: Array<{ color: string; vals: number[]; min: number; max: number }> = [
    { color: "#facc15", vals: hist.map((p) => p.da), min: -1, max: 1 },
    { color: "#38bdf8", vals: hist.map((p) => p.surp), min: 0, max: 1 },
    { color: "#c084fc", vals: hist.map((p) => p.think), min: 0, max: 1 },
    { color: "#4ade80", vals: hist.map((p) => p.cur), min: -1, max: 1 },
    { color: "#fb7185", vals: hist.map((p) => p.str), min: 0, max: 1 },
  ];
  for (const s of series) {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.8;
    s.vals.forEach((v, idx) => {
      const x = (idx / Math.max(1, s.vals.length - 1)) * w;
      const y = h - ((v - s.min) / (s.max - s.min)) * (h - 10) - 5;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
}

function drawGaze(gx: number, gy: number): void {
  const ctx = camOverlay.getContext("2d");
  if (!ctx) return;
  const w = camOverlay.width;
  const h = camOverlay.height;
  ctx.clearRect(0, 0, w, h);
  const cx = ((gx + 1) / 2) * w;
  const cy = ((gy + 1) / 2) * h;
  ctx.strokeStyle = "#7df9ff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(cx, cy, 12, 0, Math.PI * 2);
  ctx.moveTo(cx - 18, cy);
  ctx.lineTo(cx + 18, cy);
  ctx.moveTo(cx, cy - 18);
  ctx.lineTo(cx, cy + 18);
  ctx.stroke();
}

function render(s: InspectorSnapshot): void {
  const m = s.face.neuromodulators;
  hist.push({
    da: m.dopamine_fast,
    surp: m.surprise,
    think: m.thinking,
    cur: m.curiosity_boredom,
    str: m.startle,
  });
  if (hist.length > 120) hist.shift();
  drawSpark();

  if (s.latest_jpeg_b64) {
    camImg.src = `data:image/jpeg;base64,${s.latest_jpeg_b64}`;
    camMeta.textContent = `Live phone feed · gaze=(${s.face.gaze.x.toFixed(2)}, ${s.face.gaze.y.toFixed(2)})`;
  } else {
    camMeta.textContent = `Synthetic / no camera frame · gaze=(${s.face.gaze.x.toFixed(2)}, ${s.face.gaze.y.toFixed(2)})`;
  }
  drawGaze(s.face.gaze.x, s.face.gaze.y);

  hwKv.innerHTML = kvHtml([
    ["BLE Connection", s.robot_connection],
    ["Head Phone Clients", String(s.head_clients)],
    ["Battery", s.battery_percent != null ? `${s.battery_percent}%` : "—"],
    ["USB External Power", s.external_power == null ? "—" : s.external_power ? "connected" : "battery"],
    ["Floor / Cliff", s.floor_all_ok == null ? "—" : s.floor_all_ok ? "all floor OK" : "CLIFF / LIFTED"],
    ["Front IR Proximity", s.proximity_level == null ? "—" : `level ${s.proximity_level}/3`],
    ["Side Touch", `L:${s.touch_left ? "●" : "○"} R:${s.touch_right ? "●" : "○"}`],
    ["Head Pitch", s.head_position != null ? s.head_position.toFixed(2) : "—"],
  ]);

  modKv.innerHTML = kvHtml([
    ["Mode / Tick", `${s.face.mode} (#${s.tick})`],
    ["Dopamine (fast / slow)", `${m.dopamine_fast.toFixed(2)} / ${m.dopamine_slow.toFixed(2)}`],
    ["Surprise (norm / gate)", `${s.surprise_norm.toFixed(2)} / ${s.input_gate.toFixed(2)}`],
    ["Thinking K", `${s.face.cognitive.loop_depth} / ${s.face.cognitive.max_loops} (${s.converged ? "converged" : "max"})`],
    ["Curiosity / Boredom", m.curiosity_boredom.toFixed(2)],
    ["Startle", m.startle.toFixed(2)],
    ["Action / Reward / RPE", `${s.action_kind} · r=${s.reward_total.toFixed(2)} · δ=${s.reward_rpe.toFixed(2)}`],
  ]);

  cortexMeta.textContent = `Active slots: ${s.face.cognitive.active_slots}/${s.slots.length} · Recalled: ${s.face.cognitive.recalled_label ?? "none"}`;
  slotsList.innerHTML = s.slots
    .map((slot) => {
      const pct = Math.round(slot.salience * 100);
      const lbl = slot.label ? ` [${slot.label}]` : "";
      return `
        <div class="slot-row">
          <span>#${slot.slot_id}${slot.pinned ? "📌" : ""}</span>
          <span class="muted">${slot.modality}</span>
          <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
          <span>${pct}%${lbl}</span>
        </div>
      `;
    })
    .join("");

  hippoMeta.textContent = `Stored episodes: ${s.episode_count} · Named concepts: ${s.prototypes.length}`;
  protoList.innerHTML =
    s.prototypes.length === 0
      ? '<div class="muted">No concepts taught yet. Hold up an object and click Teach!</div>'
      : s.prototypes
          .map(
            (p) =>
              `<div class="proto-item"><strong>${p.label}</strong><span class="muted">n=${p.observation_count} · conf=${p.confidence.toFixed(2)}</span></div>`,
          )
          .join("");

  extraMeta.innerHTML = kvHtml([
    ["Last Sleep Cycle", s.last_sleep_summary ?? "none yet"],
    ["Last Broca Utterance", s.last_utterance ?? "—"],
  ]);
}

function connect(): void {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${window.location.host}/ws/inspector`;
  ws = new WebSocket(url);
  ws.onopen = () => {
    connBadge.textContent = "live";
  };
  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(String(ev.data)) as InspectorSnapshot;
      if (data.type === "inspector_snapshot") render(data);
    } catch {
      // ignore malformed
    }
  };
  ws.onclose = () => {
    connBadge.textContent = "reconnecting…";
    window.setTimeout(connect, 1500);
  };
}

connect();
