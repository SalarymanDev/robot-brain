# Robot Brain: High-Level Cognitive Architecture

This document defines the cognitive, neural, and systems architecture for **Robot Brain**—a local, embodied, brain-inspired multimodal research platform built around the LOOI desk robot and a docked smartphone.

For the expression/face subsystem see [expression.md](expression.md). For the verified hardware Bluetooth protocol see [looi-ble-protocol.md](looi-ble-protocol.md).

---

## 1. Goals & Research Thesis

Modern AI assistants are overwhelmingly **stateless, cloud-hosted, text-first, and frozen after training**. They wait for a prompt, run a fixed-depth forward pass over billions of parameters, and forget the interaction once the context window closes.

Biological brains—and especially mammalian cortical-subcortical loops—operate differently:
- They run **continuously** in non-verbal sensorimotor space.
- They decouple **compute depth** from **parameter count** by looping information through shared prefrontal circuits when a situation is ambiguous or novel.
- They filter redundant sensory input via **predictive coding**, spending energy only on surprise.
- They learn **continually** across multiple timescales without catastrophic forgetting by combining fast hippocampal episodic memory with slow interleaved "sleep" consolidation.

**Core project goals:**
1. Build a modular, inspectable, 100% local multimodal brain that makes LOOI see, hear, feel, think continuously, react expressively, and learn new objects, people, and habits over time.
2. Run comfortably on **modest consumer hardware** (a single Apple Silicon Mac or consumer GPU/CPU desktop) using small, permissively licensed open-weights encoders.
3. Provide a **scientific testbed** with reproducible benchmarks (simulator + recorded JSONL sessions) for studying looped-transformer stability, predictive-coding gating, one-shot multimodal recall, and sleep consolidation.
4. Keep privacy absolute: camera frames, microphone audio, and personal memories never leave the user's LAN.

**Explicit non-goals (v1):**
- Training frontier-scale language models from scratch.
- Depending on closed cloud AI APIs or consumer subscriptions.
- Undecoded LOOI `FE00` firmware animation sequences or unsafe BLE characteristics.
- Full SLAM / house-wide navigation (LOOI is a desk-scale robot).

---

## 2. System Topology

LOOI accepts **only one BLE central at a time**. To run PyTorch models comfortably while keeping the docked phone lightweight and cool, the local PC/Mac acts as the **Brain Server** (and default BLE central), while the docked smartphone acts as the **Head Client** (fullscreen web PWA providing camera, microphone, speaker, optional phone IMU, and 60 FPS animated face).

```text
┌──────────────────────────────────────────────────────────┐
│                  Docked Phone (Head PWA)                 │
│  Camera + Mic + IMU ──► WebSocket/WebRTC ──┐             │
│  60 FPS Parametric Face + Synth ◄── WS ────┼───┐         │
└────────────────────────────────────────────┼───┼─────────┘
                                             │   │ (LAN)
                                             ▼   │
┌────────────────────────────────────────────────┴─────────┐
│                Local Computer (Brain Server)             │
│                                                          │
│  ┌────────────────────────────────────────────────────┐  │
│  │ 2. Sensory Cortex (frozen small open encoders)     │  │
│  │    Vision (DINOv2/SigLIP) · Audio (VAD/Whisper)    │  │
│  │    Somatosensory (LOOI telemetry + phone IMU)      │  │
│  └────────────────────────┬───────────────────────────┘  │
│                           ▼                              │
│  ┌────────────────────────────────────────────────────┐  │
│  │ 3. Frontal Cortex: Cyclical Working Memory (2–5Hz) │  │
│  │    Predictive Gate ─► M-Slot PFC ─► Looped Block   │  │
│  │           ▲                         (K = 1..Kmax)  │  │
│  └───────────┼─────────────────────────┬──────────────┘  │
│              │                         │                 │
│  ┌───────────┴──────────┐   ┌──────────▼──────────────┐  │
│  │ 4. Learning Loops    │   │ Optional Broca's Area   │  │
│  │ • L1: Hippocampus    │   │ (tiny local LLM, woken  │  │
│  │ • L2: Dopamine/Habits│   │  only on speech/intent) │  │
│  │ • L3: Sleep Replay   │   └─────────────────────────┘  │
│  └──────────────────────┘              │                 │
│              │                         ▼                 │
│              │         ┌──────────────────────────────┐  │
│              └────────►│ Neuromodulators ─► Face Hub  │  │
│                        └───────────────┬──────────────┘  │
│                                        ▼                 │
│  ┌────────────────────────────────────────────────────┐  │
│  │ 1. Brainstem & Reflex Layer (30–100 ms, hard safe) │  │
│  │    Cliff override · Prox brake · Motion smoothing  │  │
│  └────────────────────────┬───────────────────────────┘  │
└───────────────────────────┼──────────────────────────────┘
                            │ BLE (Bleak) or SimulatedTransport
                            ▼
                ┌───────────────────────┐
                │   LOOI Base (ESP32)   │
                │ Drive · Head · LED    │
                │ Cliff · IR · Touch    │
                └───────────────────────┘
```

*(Alternative topology supported by the transport seam: in Phase 3, the entire awake brain runs natively on the docked iPhone via CoreML/ExecuTorch while the Mac acts solely as an overnight Wi-Fi "Sleep Training Server"—see [on-device-roadmap.md](on-device-roadmap.md).)*

---

## 3. The Four Brain Layers

### Layer 1: Brainstem & Reflex Layer (30–100 ms)

The Brainstem is **deterministic, non-learned, and always authoritative** over physical actuators. Neural networks must never be trusted to prevent LOOI from driving off a desk.

- **Hard safety invariants:**
  - Any cliff sensor reporting no floor (`floor.* == False`) immediately zeroes forward/unsafe drive commands, triggers a brief controlled halt/recoil only in the safe direction if applicable, and emits a high-priority `startle` reflex event upward.
  - Close front IR proximity (`FED9 02 L R`, values dropping below configurable safety threshold) smoothly brakes forward velocity while still allowing reverse or turning away.
  - Enforces speed caps (`maxSpeed`, default `0.6`), head pitch clamps (`0x1C..0xD8`), and the 30 ms BLE drive heartbeat with a 300 ms deadman timeout.
- **Fast sub-cortical reflexes:**
  - Immediate micro-reactions (head flinch on sudden touch/cliff, gentle LED pulse) before the slower cortical loop completes.
  - Translates high-level cognitive `ActionIntent`s (e.g., `look_at(x, y)`, `curious_tilt`, `happy_wiggle`, `approach_slow`) into smooth, rate-limited actuator commands.

### Layer 2: Sensory Cortex (Frozen Small Open Encoders)

The Sensory Cortex converts raw streams into a normalized `SensoryFrame` with a unified latent vector $z_t \in \mathbb{R}^{D}$ (recommended $D = 256$ or $384$ after lightweight linear projection) so the downstream cortical loop is **modality-agnostic**.

| Modality | Recommended Default (Consumer Hardware) | Output Features | Target Rate |
| :--- | :--- | :--- | :--- |
| **Vision** | Frozen `DINOv2-small` (21M) or `SigLIP-base` + lightweight face/motion salience detector | Global frame embedding $v_t$, salient patch embedding, normalized gaze target $(x, y) \in [-1, 1]^2$, motion delta | 2–5 Hz (salience at 10 Hz) |
| **Audio** | `Silero VAD` (always-on, <1 ms CPU) + lightweight audio embedding / spectral energy; `Whisper-tiny` (39M) triggered only on speech end | Speech active flag, loudness/startle spike, audio embedding $a_t$, optional transcript text | 10–20 Hz VAD; event-driven ASR |
| **Somatosensory** | LOOI BLE telemetry + optional docked phone IMU (accelerometer/gyro via browser API) | 4-corner cliff, left/right IR proximity, left/right side touch, dock state, external power/battery, jolt/pickup magnitude | Event-driven (~20–50 Hz) |

**Design requirement:** Every sensory source sits behind an abstract interface so a **Synthetic / Replay Sensory Provider** can feed deterministic visual/audio/tactile streams for headless CI testing and reproducible architecture experiments.

### Layer 3: Frontal Cortex — Cyclical Working Memory Loop (2–5 Hz)

This is the core research contribution of `robot-brain`. Rather than a stateless feedforward pass, the Frontal Cortex maintains a persistent, structured working memory $W_t$ that feeds back into itself across ticks and can run **variable internal "thinking" loops** within a single tick.

#### 3.1 Predictive-Coding Surprise Gate
Most desk frames are static. Feeding identical observations continuously wastes compute and drowns out working memory.

1. A lightweight **World-Model Predictor** $P_\phi$ predicts the next sensory latent vector from the previous working-memory summary and previous motor action:
   $$\hat{z}_t = P_\phi(\bar{W}_{t-1}, a_{t-1})$$
2. Compute raw **prediction error (surprise)**:
   $$e_t^{\text{raw}} = \|z_t - \hat{z}_t\|_2$$
3. Normalize $e_t$ against a running baseline (EMA mean & variance) so the gate adapts to lighting/camera noise.
4. Compute an **input gate** $g_t^{\text{in}} = \sigma\big(\beta (e_t - \tau)\big)$:
   - **Low $e_t$:** Gate stays mostly closed; working memory coasts in low-compute maintenance ($K_t = 1$ loop) and boredom gradually rises.
   - **High $e_t$ (or speech/touch override):** Gate opens, injects the novel sensory token into working memory, triggers episodic recall, and permits deeper thinking ($K_t > 1$).

#### 3.2 Multi-Slot PFC Workspace (PBWM-Inspired)
Inspired by the Prefrontal Cortex–Basal Ganglia Working Memory (PBWM) model, working memory is **not** a single blended vector. It is a fixed bank of **$M$ slots** ($M = 8\text{–}16$, each vector $w_{t,i} \in \mathbb{R}^{D}$) plus per-slot metadata:
- `salience` $s_i \in [0, 1]$ (decays smoothly over ticks unless refreshed by attention)
- `age_ticks` (how long the slot has persisted)
- `modality_tag` (`vision`, `audio`, `touch`, `memory`, `goal`, `language`)
- `pinned` flag (protects active goals or immediate conversation context from accidental eviction)

**Basal-Ganglia Gating per tick:**
For each incoming candidate token (current sensory input, top-$k$ recalled hippocampal memories, or speech summary), a learned gating head scores **Keep / Blend / Evict**:
- **Blend (gated residual):** $w_i \leftarrow (1 - g_i) w_i + g_i \tilde{w}_i$ — prevents unbounded norm growth and catastrophic state drift.
- **Evict:** Replaces the lowest-salience unpinned slot when a high-surprise input arrives.

#### 3.3 Adaptive-Depth Looped Transformer ($F_\theta$)
Within tick $t$, the active context $X^{(0)} = [W_t;\; z_t^{\text{gated}};\; M_t^{\text{recalled}}]$ is passed through a **single shared weight-tied Transformer block** $F_\theta$ (e.g., 1–2 layers, 2M–15M parameters) for $K_t \in [1, K_{\max}]$ internal iterations (default $K_{\max} = 8$):

$$X^{(k+1)} = \text{LayerNorm}\Big(X^{(k)} + \alpha_k \cdot F_\theta\big(X^{(k)}, X^{(0)}\big)\Big)$$

Key **stability invariants** (explicitly addressing naive looping failure modes):
1. **Input anchoring ($X^{(0)}$ injection):** Every loop step can attend to or receive a residual projection of the original anchored input $X^{(0)}$ (as in DEQ / recurrent-depth architectures) so repeated loops refine rather than drift into hallucination.
2. **Bounded residual scaling ($\alpha_k$):** Learned per-step or gated step size keeps the update contractive/stable even if tested at $K > K_{\text{train}}$.
3. **Adaptive Halting ("Knowing when to stop thinking"):**
   - After each loop $k$, a lightweight halting/convergence check computes both state delta $\Delta_k = \|W^{(k)} - W^{(k-1)}\|_2$ and a learned ponder/confidence score $p_{\text{halt}}^{(k)}$.
   - Loop terminates early when either $p_{\text{halt}}^{(k)} > \theta_{\text{halt}}$ or $\Delta_k < \epsilon_{\text{conv}}$ (attractor convergence), or at $k = K_{\max}$.
   - The actual loop count $K_t / K_{\max}$ directly drives the **Cognitive Load / Thinking** neuromodulator shown on LOOI's face!

#### 3.4 Optional "Broca's / Wernicke's Area" (Local Small LLM)
Language is a **specialist peripheral**, not the core heartbeat:
- Triggered *only* when `Silero VAD + Whisper-tiny` captures human speech or when the frontal policy selects a `speak` intent.
- Receives a compact structured context built from the top working-memory slots, recalled semantic labels, and current neuromodulator summary.
- Runs against any strictly local OpenAI-compatible runtime (`llama.cpp`, MLX, Ollama) with a 1B–4B open model, plus local TTS (e.g., Kokoro/Piper) streamed to the phone speaker.
- Returns a brief utterance + structured concept extraction (e.g., `"learned_label": "coffee mug"`) written back into Working Memory and Hippocampus.

---

## 4. Three Nested Continual Learning Loops (CLS)

Standard online gradient descent causes **catastrophic forgetting**. Following **Complementary Learning Systems (CLS)** theory, `robot-brain` separates learning into three distinct timescales:

### Loop 1: Fast Episodic & Prototype Memory (Seconds — "Hippocampus")
*Zero backpropagation. Instant one-shot learning.*
- **Write trigger:** High surprise ($e_t > \tau_{\text{write}}$), explicit user teaching (*"this is my red mug"*), strong dopamine/startle event, or periodic keyframe sampling.
- **Stored record (`Episode`):** Timestamp, vision embedding $v_t$, audio/text summary, somatosensory tags, neuromodulator snapshot (valence/arousal/surprise), optional human-provided concept label, and compressed JPEG thumbnail (local-only, optional, for user inspection).
- **Prototype table:** Running centroids (mean embedding + observation count + label) for named concepts/objects/people so recognition sharpens with each sighting.
- **Read path (every tick):** Fast cosine similarity search (`numpy` / `sqlite-vec` / `faiss`) retrieves top-$k$ matching episodes & prototypes and injects them into the PFC workspace slots.

### Loop 2: Online Habit & Curiosity Adaptation (Minutes — "Basal Ganglia / Dopamine")
*Lightweight, isolated parameter updates; cannot corrupt sensory or cortical weights.*
- **Composite reward signal $r_t$:**
  - **Intrinsic curiosity (learning progress):** Positive reward when an exploratory action (tilting head, turning toward a novel object) *reduces* prediction error on the subsequent tick ($e_{t-1} - e_t > 0$). Staring at a static wall yields zero reward (habituation).
  - **Social & physical feedback:** Side touch pats (`09`/`0A`) $\rightarrow$ positive; sustained human face/voice interaction $\rightarrow$ mild positive; cliff trigger, harsh IMU jolt, or "stop/quiet" $\rightarrow$ negative.
- **TD Reward Prediction Error ($\delta_t$):**
  $$\delta_t = r_t + \gamma V_\psi(W_t) - V_\psi(W_{t-1})$$
- **Policy update:** A tiny detached value/policy head ($V_\psi, \pi_\psi$ — a small MLP or contextual bandit over working-memory summary) updates online via clipped TD/REINFORCE-style updates. This lets LOOI organically adapt its habits and personality to its owner within minutes while keeping the core looped transformer completely stable.

### Loop 3: Offline "Sleep" Consolidation (Hours / Charging — "Neocortex")
*Triggered manually or automatically when LOOI reports external USB power (`FED8` / `FED9 0B`) + sustained idle.*
1. **Interleaved Replay Buffer:** Samples a **50/50 mix** of recent high-salience episodes and archived older episodes to prevent catastrophic forgetting.
2. **World-Model Training ($P_\phi$):** Trains the predictive-coding predictor on replayed `(W_{t-1}, a_{t-1}) -> z_t` transitions so objects/routines that were surprising today become *predictable* tomorrow (true habituation).
3. **Looped Frontal Block Training ($F_\theta$):** Self-supervised sequence prediction (next latent state + action-outcome prediction + consistency across variable loop depths $K \in [1, K_{\max}]$) with EWC/KL regularization or low learning rate so recurrent reasoning improves gradually without collapsing old skills.
4. **Hippocampal Compression & Pruning:** Clusters redundant episodes (e.g., 40 frames of the same mug) into compact semantic prototypes, updates prototype centroids, and evicts low-salience redundant raw snapshots.
5. **Safe Checkpointing:** Every sleep cycle validates loss & forgetting metrics on a held-out golden replay set before promoting the new weights; if validation degrades, the checkpoint is rolled back automatically.

---

## 5. Scientific Evaluation & Verification Harness

Because this is a **research** codebase as well as a robot project, every core architectural claim must be testable without physical hardware:

| Research Question | Automated Benchmark / Metric |
| :--- | :--- |
| **Loop Stability** | Run the PFC looped block for 10,000+ simulated ticks and out-of-training loop counts ($K = 2\times K_{\text{train}}$); assert bounded activation norms, finite gradients, and non-collapsing state diversity. |
| **Surprise-Gating Efficiency** | Feed a realistic stream (90% static desk + 10% novel events); measure compute savings (mean $K_t$, FLOPs/sec) vs. reaction latency to novel events. |
| **One-Shot Recall** | Inject 20 novel synthetic/open-image objects once each; measure top-1/top-3 recall accuracy and false-positive rate across lighting/crop perturbations. |
| **Sleep Consolidation vs. Forgetting** | Train sequentially on Environment A $\rightarrow$ B $\rightarrow$ C; compare prediction error retention on A across (a) naive online SGD, (b) episodic-only, and (c) 50/50 interleaved sleep replay. |
| **Hardware Safety** | Unit + simulation tests verifying zero forbidden BLE writes, cliff-override latency (<50 ms), deadman stop on stalled brain tick, and head clamp bounds. |

---

## 6. Tech Stack & Implementation Guidelines

| Subsystem | Tech Choice | Rationale |
| :--- | :--- | :--- |
| **Brain Core & ML** | Python 3.12+, PyTorch (MPS on Apple Silicon / CUDA / CPU), `pydantic` v2 | First-class ML ecosystem, easy experimentation with looped transformers and sleep replay |
| **BLE Stack** | `bleak` (async Python BLE) behind a clean `BleTransport` ABC + `SimulatedLooiTransport` | Cross-platform (macOS/Linux/Windows), clean async integration with the 30 ms heartbeat |
| **Memory Store** | SQLite (metadata/episodes/prototypes) + NumPy/FAISS cosine search | Zero external database daemon; single portable local file |
| **Bridge Server** | FastAPI + WebSockets (`uvicorn`) | Serves both the Phone Face PWA and bidirectional sensory/expression streams |
| **Phone Face Client** | Vanilla TypeScript / Vite + HTML5 Canvas (or SVG) PWA + WebAudio | Zero native app store/Xcode build required; runs fullscreen at 60 FPS on iOS & Android |
| **Tooling & QA** | `uv`, `pytest` (+ `pytest-asyncio`), `ruff`, `mypy` | Fast, deterministic, agent-friendly local dev & CI |

### Architectural Boundaries for Contributors & Agents
1. **Strict layer separation:** `looi/` must have zero ML dependencies; `cortex/`, `memory/`, `modulation/`, and `sleep/` must have zero BLE dependencies. All layers communicate through typed schemas in `schemas/`.
2. **Every component must run headless:** Every PR must pass tests without a physical LOOI robot, phone, or internet connection (using `SimulatedLooiTransport` and mock sensory encoders).
3. **Never bypass the Brainstem or BLE write allowlist:** Cognitive layers emit *intents*; only the Brainstem emits actuator targets, and only the guarded transport emits BLE bytes.
