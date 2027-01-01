# Robot Brain: Affective & Expression System Design

This document specifies how internal neuro-computational signals from `robot-brain` are transformed into continuous, lifelike expressions on the docked smartphone screen, optional non-verbal audio chirps, and coupled LOOI body motion.

---

## 1. Design Philosophy: Truthful Affective Transparency

Most commercial companion robots fake emotions using discrete scripts (`if patted: play("happy.gif")`). That breaks immersion and hides what the system is actually doing.

In `robot-brain`, **emotions are emergent, continuous readouts of real cognitive variables**:
- When LOOI widens its eyes, it is genuinely because its **predictive-coding surprise error** spiked.
- When LOOI squints and glances up-and-sideways, it is genuinely because its **looped frontal cortex** is running $K = 6\text{–}8$ internal thinking loops to resolve ambiguity.
- When LOOI gives a warm crescent-eyed squint and subtle wiggle, it is genuinely because its **TD dopamine signal** ($\delta_t$) spiked positively.
- When LOOI's eyelids droop and dim into a slow breathing pulse, it has genuinely habituated or entered **offline sleep consolidation**.

This serves two purposes simultaneously:
1. **Natural human legibility:** People intuitively read effort, surprise, delight, uncertainty, and sleepiness without needing text prompts.
2. **Live scientific oscilloscope:** Researchers can visually diagnose miscalibrated surprise gates, runaway loops, or stalled habituation just by watching LOOI's face.

---

## 2. The 5-Channel Neuromodulator State

Every cognitive tick (2–5 Hz), the `modulation` subsystem updates five continuous state channels using **leaky integrators** (fast attack, smooth exponential decay—mimicking biological neuromodulator half-lives):

$$m_t = \text{clip}\Big(m_{t-1} \cdot e^{-\Delta t / \tau_m} + \eta_m \cdot u_t,\; m_{\min},\; m_{\max}\Big)$$

| Channel | Symbol | Range | Decay Half-Life ($\tau$) | Primary Brain Inputs ($u_t$) | Expressive Meaning |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Dopamine (Phasic)** | $\delta_t^{\text{fast}}$ | $[-1, 1]$ | ~3 s | TD reward prediction error $\delta_t = r_t + \gamma V_t - V_{t-1}$ (pats, human smile/speech, curiosity resolved, negative on cliff/jolt) | Immediate delight / disappointment |
| **Dopamine (Tonic / Mood)** | $\delta_t^{\text{slow}}$ | $[-1, 1]$ | ~180 s | Slow EMA of $\delta_t^{\text{fast}}$ + social interaction rate | Ambient cheerfulness vs. subdued baseline |
| **Norepinephrine (Surprise)** | $e_t$ | $[0, 1]$ | ~1.5 s | Normalized predictive-coding error $\|z_t - \hat{z}_t\|$ + sudden audio loudness spike | Alertness, novelty, pupil dilation |
| **Cognitive Load (Thinking)** | $c_t$ | $[0, 1]$ | ~1.0 s | Normalized loop depth $K_t / K_{\max}$, action policy entropy, working-memory slot churn | Deep thought, puzzling, concentration |
| **Curiosity vs. Boredom** | $b_t$ | $[-1, 1]$ | ~25 s | Positive = learning progress (high $e_t$ that decreases after attending); Negative = sustained low $e_t$ with zero new memories | $+1$ fascinated/eager $\leftrightarrow$ $-1$ bored/drowsy |
| **Startle / Stress** | $s_t$ | $[0, 1]$ | ~6 s | Cliff loss (`01`), abrupt close proximity recoil (`02`), phone IMU shake/pickup, harsh loud noise | Shock, caution, defensive freeze |

*(Implementation note: `valence` and `arousal` can also be derived cleanly as summary coordinates for logging/audio: `valence = clip(0.6*dopamine_fast + 0.4*dopamine_slow - 0.7*startle, -1, 1)` and `arousal = clip(0.5*surprise + 0.4*startle + 0.3*max(0, curiosity_boredom) - 0.5*max(0, -curiosity_boredom), 0, 1)`.)*

---

## 3. Parametric Face Model (60 FPS Procedural Rendering)

Rather than switching between pre-baked images or GIFs, the phone renders two expressive stylized eyes (plus optional subtle brow/ambient glow elements) controlled by **continuous geometric parameters**.

The Brain Server streams high-level `FaceState` targets at **10–20 Hz**. The phone client runs **second-order spring-damper physics** locally at **60 FPS** so transitions, micro-saccades, and blinks remain butter-smooth regardless of neural inference jitter on the PC.

### 3.1 Neuromodulator $\rightarrow$ Face Parameter Mapping

| Parameter | Range | Primary Drivers | Visual Behavior |
| :--- | :---: | :--- | :--- |
| `eye_scale` | $[0.7, 1.35]$ | $+e_t$ (surprise), $+s_t$ (startle), $-(-b_t)$ (boredom) | Eyes pop wider on surprise/startle; shrink slightly when sleepy |
| `pupil_scale` | $[0.6, 1.4]$ | $+e_t$ (surprise), $+\max(0, b_t)$ (curiosity) | Pupils dilate rapidly when examining novel objects |
| `gaze_x`, `gaze_y` | $[-1, 1]^2$ | Salient visual/audio target; **overridden upward/sideways** when $c_t > 0.6$ | Tracks faces/hands/objects; performs human-like **cognitive gaze aversion** during deep $K$-loop thinking |
| `upper_lid_droop` | $[0, 1]$ | Boredom ($b_t < 0$), sleep mode (`0.95`), low arousal | Heavy drowsy eyelids when desk is static; snaps to `0.0` on surprise |
| `upper_lid_slant` | $[-1, 1]$ | Thinking ($c_t \rightarrow$ slight inward focus), Startle ($s_t \rightarrow$ raised/angled), Surprise ($e_t \rightarrow$ raised) | Subtle "hmm..." focus furrow during multi-step loops |
| `lower_lid_curve` | $[0, 1]$ | Positive phasic/tonic dopamine ($\delta_t > 0$) | Pushes up lower eyelid arc into warm smiling crescents (`^ ^`) |
| `squint_asymmetry` | $[-0.3, 0.3]$ | High curiosity ($b_t > 0.4$) + moderate thinking ($c_t$) | Playful single-eye curious squint when investigating an unfamiliar object |
| `blink_rate_hz` | $[0.05, 0.5]$ | **Suppressed** while $c_t$ or $e_t$ is high; triggers a **"release blink"** immediately when $c_t$ drops after a deep thought | Authentic cognitive timing tell |
| `micro_tremor` | $[0, 1]$ | Startle ($s_t > 0.5$) | Brief subtle eye jitter on cliff edge or abrupt pickup |
| `hue_tint` & `glow` | HSL / $[0, 1]$ | Tonic mood, thinking, sleep mode | Crisp cyan-blue default; warm gold/amber tint on dopamine spike; soft cool violet/indigo during deep thinking; dim slow-breathing pulse during Sleep Consolidation |

### 3.2 Procedural Autonomous Micro-Behaviors (Client-Side)
Even if the brain state is steady, the 60 FPS phone renderer adds subtle life:
- **Micro-saccades:** Tiny, natural eye drifts ($\pm 0.03$) every 0.8–2.5 s when idle so the gaze never looks frozen.
- **Asymmetric blink curve:** Fast close (~65 ms), slightly slower open (~110 ms), with occasional double-blinks.
- **Sleep breathing animation:** When `mode == "sleep"`, eyes close to soft curved lines with a gentle ~0.2 Hz breathing glow and optional tiny "dream flicker" (REM-like subtle pulse) during active replay batches.

### 3.3 Optional Non-Verbal Synth Chirps (WebAudio)
Speech should be sparse. For quick feedback without waking an LLM, the phone client can synthesize lightweight non-verbal vocalizations (inspired by R2-D2 / WALL-E / Cozmo) using WebAudio oscillators + pitch envelopes driven directly by neuromodulators:
- **Curiosity chirp:** Short rising two-tone sweep when surprise transitions into active attention.
- **Dopamine warble:** Warm harmonic arpeggio on head pat or positive RPE burst.
- **Thinking murmur:** Very soft, optional low rhythmic pulse only when $K_t \ge 6$ (rate-limited so it never becomes annoying).
- **Startle yelp:** Crisp descending micro-chirp on cliff/jolt.
- Must respect a **mute toggle** and **global cooldown** (e.g., max 1 chirp per 2.5 s).

---

## 4. Body-Face Coupling (Expressive Movement)

Expressions feel 10× more believable when the face and LOOI's physical chassis move together. The `modulation` / `cortex` layer emits **expressive body intents** to the Brainstem (which always enforces cliff/proximity safety first):

| Trigger | Face Action | Coupled LOOI Body Action (via Brainstem) |
| :--- | :--- | :--- |
| **Gaze tracking (`gaze_y`)** | Pupils shift vertically first (~80 ms) | Head pitch (`FED1`) smoothly follows to keep target centered (~300 ms lag, natural eye-then-head coordination) |
| **Curiosity spike** | Pupil dilation + slight asymmetric squint | Subtle head tilt (`FED1`) + slow small turn toward salient `gaze_x` |
| **Positive dopamine burst** | Curved smiling lower lids + warm glow | Tiny in-place happy wiggle (`FED0` low-amplitude alternating turn for ~400 ms, only if all 4 cliff sensors report floor!) + brief front LED pulse (`FED2`) |
| **Startle / Cliff** | Wide eyes + micro-tremor | Immediate drive stop (hard Brainstem override) + quick slight head-up jolt |
| **Sleep consolidation** | Closed breathing eyes, dim glow | Head relaxes slightly downward, drive locked to zero, front LED off, wireless charging enabled (`FEDA 03`) |

---

## 5. Wire Protocol (Brain Server $\leftrightarrow$ Phone Head PWA)

Transport: **WebSocket** served by the local Brain Server (FastAPI), with optional TLS (`mkcert` / local cert) so mobile Safari/Chrome allow `getUserMedia` (camera & microphone) and `DeviceMotionEvent` (phone IMU).

### 5.1 Brain $\rightarrow$ Phone: `FaceStateMessage` (10–20 Hz)
```json
{
  "type": "face_state",
  "ts_ms": 1735689600123,
  "mode": "awake",
  "neuromodulators": {
    "dopamine_fast": 0.42,
    "dopamine_slow": 0.18,
    "surprise": 0.65,
    "thinking": 0.75,
    "curiosity_boredom": 0.55,
    "startle": 0.0
  },
  "gaze": {
    "x": 0.25,
    "y": -0.10,
    "avert_thinking": true
  },
  "cognitive": {
    "loop_depth": 6,
    "max_loops": 8,
    "active_slots": 5,
    "recalled_label": "coffee mug"
  },
  "cue": {
    "chirp": "curious",
    "release_blink": false
  }
}
```
- `mode`: `"awake" | "thinking" | "sleep" | "startled" | "offline"`
- `cognitive`: Optional diagnostics shown only when the **Research Oscilloscope HUD** overlay is toggled on (tapping a corner of the screen).

### 5.2 Phone $\rightarrow$ Brain: Sensory & Control Messages
- **`vision_frame`** (2–5 Hz): Low-res JPEG (e.g., 320×240, quality 60–75, binary WebSocket frame or base64 with timestamp) to keep LAN bandwidth & CPU tiny.
- **`audio_chunk`** (20–50 ms frames): 16 kHz mono PCM16 for `Silero VAD` and optional `Whisper-tiny`.
- **`phone_imu`** (10–20 Hz, optional): Filtered linear acceleration magnitude & tilt angle (detects pickup/shaking since LOOI's BLE protocol does not expose an IMU on our unit).
- **`user_event`**: Touch taps on screen, mute toggle, manual sleep/wake button, or teaching label submission.

---

## 6. Standalone Simulator & Oscilloscope Mode

To make development and visual tuning effortless without a phone or robot:
- Opening the web app on a desktop browser with `?debug=1` exposes a **live neuromodulator slider panel** (Dopamine, Surprise, Thinking $K$, Curiosity/Boredom, Startle, Gaze XY, Sleep toggle) plus a real-time sparkline oscilloscope of the incoming Brain Server stream.
- All face math (neuromodulators $\rightarrow$ target geometry $\rightarrow$ spring physics) lives in pure, unit-testable TypeScript modules decoupled from DOM/Canvas drawing.
