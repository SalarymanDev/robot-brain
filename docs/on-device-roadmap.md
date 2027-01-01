# Robot Brain: Phase 2 & Phase 3 On-Device Roadmap

This document captures the research and systems roadmap for graduating `robot-brain` from its current **Mac-as-Brain + Phone PWA** setup into:
1. **Phase 2:** Real-world embodied research experiments on captured desk data + an optional native iOS Head app (echo-cancelled audio, native camera, rock-solid keep-awake).
2. **Phase 3:** An **untethered On-Phone Awake Brain** running entirely on the docked iPhone, paired with a **Laptop/Mac Sleep Training Server** that runs Loop 3 Sleep Consolidation overnight over Wi-Fi while LOOI charges.

All phases strictly uphold [AGENTS.md](../AGENTS.md): 100% local, noncommercial, zero commercial LLM training/distillation, zero cloud APIs in runtime control, and deterministic safety independent of learned behavior.

---

## 1. Phase 3 Vision: Untethered iPhone Brain + Laptop Sleep Server

Because `robot-brain` keeps continuous cognition in compact non-verbal latent space ($D = 256\text{–}512$) and decouples thinking depth ($K$) from parameter count via weight-tied looping, the **entire awake brain fits comfortably in ~150–250 MB of RAM on a modern iPhone**.

```text
DAYTIME — Untethered on Docked iPhone + LOOI (zero laptop required)
┌─────────────────────────────────────────────────────────────────┐
│  iPhone (Native Swift / Expo + CoreML / ExecuTorch)             │
│  • BLE Brainstem (CoreBluetooth, 33 Hz, hard cliff/IR safety)   │
│  • Native Camera (AVCaptureSession) + Echo-Cancelled 16kHz Mic  │
│  • Frozen CoreML Encoders (DINOv2-small / FastViT + VAD/ASR)    │
│  • Frontal Cortex (WorldModelPredictor + PFC + Looped Block)    │
│  • Loop 1 Hippocampus (local SQLite + Accelerate/vDSP recall)   │
│  • Loop 2 Online Dopamine Policy (microsecond TD updates)       │
│  • 60 FPS Parametric Face + Audio Synth                         │
│  • Records novel/labeled Episode vectors (~a few MB/day)        │
└─────────────────────────────────────────────────────────────────┘
                                 │
        NIGHTTIME — Plugged into USB Power (FED9 0B 01) on LAN
          1. Bonjour discover `_robotbrain._tcp` Sleep Server
          2. Upload new unconsolidated Episode vectors (JSON/NPZ)
          3. Download validated consolidated weights (~5–15 MB)
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│  Mac / Laptop — Sleep Training Server (Python + PyTorch)        │
│  • Merges phone episodes into archive + golden validation set   │
│  • Runs Loop 3 Sleep Consolidation (50/50 interleaved replay):  │
│      Phase A: Train WorldModelPredictor P_phi (habituation)     │
│      Phase B: Train AdaptiveLoopedTransformer F_theta + halting │
│      Phase C: Cluster prototypes & prune redundant snapshots    │
│  • Validates golden anti-forgetting gate (auto-rollback)        │
│  • Exports updated P_phi + F_theta to CoreML / ExecuTorch       │
│  • Serves signed/SHA-256 versioned artifact back to iPhone      │
└─────────────────────────────────────────────────────────────────┘
```

### Why This Split Works So Well
1. **Frozen sensory encoders never need re-exporting:** The heavier vision/audio backbones (e.g., `DINOv2-small` or `FastViT` + `Silero VAD`) stay fixed CoreML bundles on the phone permanently.
2. **Tiny nightly model updates (~3–15 MB):** Only `WorldModelPredictor` ($P_\phi$), `AdaptiveLoopedTransformer` ($F_\theta$), and optional `PFCWorkspace` gate weights change during Sleep Consolidation—so export + LAN transfer takes only a few seconds.
3. **True biological correspondence:** Fast daytime hippocampal encoding and basal-ganglia habit adaptation happen locally in real time; heavy interleaved neocortical replay happens offline while charging ("sleeping").
4. **Untethered portability:** Take LOOI anywhere without a laptop or internet connection; when it returns home and plugs into USB power, it automatically dreams and consolidates what it experienced.

---

## 2. Estimated On-Phone Compute & Memory Budget

Target device: Apple Silicon iPhone (A15+ / iOS 17+).

| Awake Subsystem | Model / Implementation | Est. Footprint | Runtime | Target Latency |
| :--- | :--- | :---: | :--- | :---: |
| **Vision Cortex** (frozen) | `DINOv2-small` (21M) or `FastViT` / `MobileCLIP` (FP16/INT8) | 40–90 MB | CoreML (Neural Engine) | 20–50 ms (3–5 Hz) |
| **Audio Cortex** (frozen) | `Silero VAD` + spectral bands + optional `Whisper-tiny` / Apple Speech | 40–80 MB | CoreML / AVFoundation | `< 5 ms` VAD |
| **Frontal Cortex** ($P_\phi, F_\theta$) | Weight-tied looped block ($D=256\text{–}512$, 1M–8M params, FP16) | 3–15 MB | CoreML / ExecuTorch | `< 5 ms` for $K=8$ |
| **Loop 1 Hippocampus** | Local SQLite + `vDSP` / Accelerate cosine matrix search (10k eps) | 10–20 MB | Swift + SQLite | `< 1 ms` |
| **Loop 2 Online Policy** | Detached `V_psi, pi_psi` MLP (~20k params) + 5 neuromodulators | `< 0.5 MB` | Swift / Accelerate | `< 0.2 ms` |
| **Brainstem + Face + BLE** | CoreBluetooth 33 Hz loop + Metal/Skia/Canvas 60 FPS eyes | ~20 MB | Native iOS | 16 ms frame / 30 ms BLE |

**Total awake budget:** ~150–250 MB RAM, leaving plenty of thermal and memory headroom on iOS.

---

## 3. Sleep Server Sync Protocol (Draft Specification)

Transport: Local LAN HTTP/HTTPS advertised via Bonjour (`_robotbrain._tcp`).

1. **Discovery & Handshake (`GET /api/sleep/status`):**
   - Phone checks server reachability, current `model_version`, and expected `latent_dim` / `schema_version`.
2. **Episode Upload (`POST /api/sleep/episodes`):**
   - Phone uploads all local episodes with `consolidated == False` (embeddings + metadata + transition links; **raw images/audio stay off-wire or strictly opt-in**).
   - Server persists them into its longitudinal hippocampal archive and returns a `job_id`.
3. **Sleep Consolidation Execution (`GET /api/sleep/jobs/{job_id}`):**
   - Phone enters `mode="sleep"` (soft breathing eyes, drive locked, wireless charging on) and polls/streams progress (`0.0..1.0`) for subtle REM visual feedback.
   - Server runs `SleepConsolidator.run_cycle(...)`, checks the golden validation gate, and exports CoreML/ExecuTorch artifacts only if promoted.
4. **Artifact Pull & Atomic Swap (`GET /api/sleep/models/{version}`):**
   - Phone downloads the new `model_bundle.zip` (containing `predictor`, `looped_block`, `workspace`, updated semantic `prototypes.json`, and `manifest.json` with SHA-256 hashes).
   - Phone verifies checksums, runs a 5-tick self-test on the new weights (asserting finite bounded outputs), swaps atomically, marks uploaded episodes `consolidated=True`, and wakes cleanly.
   - If verification fails or Wi-Fi drops mid-sync, the phone keeps its previous working weights untouched.

---

## 4. Native iOS Head App Path (Phase 2B $\rightarrow$ Phase 3C)

For Phase 1–2, `web/face/` provides an instant zero-build Phone PWA. When moving to a native iPhone app (`apps/ios-head/`), we can adapt clean components from the companion `robot-friend` Expo iOS app while strictly obeying `AGENTS.md`:

- **Reusable native foundations from `robot-friend`:**
  - `RobotSensesModule.swift` / `VoiceAudio.swift`: Apple voice-processing **echo-cancelled 16 kHz mono PCM16** mic capture + 24 kHz speaker playback.
  - `expo-keep-awake` + `expo-screen-orientation` landscape lock for the LOOI magnetic dock.
  - `react-native-ble-plx` transport seam (needed in Phase 3C when the iPhone owns LOOI BLE directly).
- **Must NOT be copied:** Any Gemini/OpenAI cloud voice/API clients or API-key management code.
- **New native additions:**
  - `AVCaptureSession` front-camera 320×240 JPEG / CVPixelBuffer capture inside `RobotSensesModule.swift`.
  - `CoreMotion` IMU jolt/tilt stream.
  - Parametric 60 FPS eye renderer (porting our pure `faceModel.ts` math directly).
  - Phase 2B connects to the Mac Brain Server via the exact existing `/ws/head` WebSocket; Phase 3C plugs in the local CoreML/ExecuTorch awake brain and flips the Mac to Sleep Server mode.

---

## 5. Phase 2 Embodied Research Experiments (on Real Desk Data)

Before porting the brain to iPhone silicon, run three core scientific experiments using real recorded LOOI sessions (`captures/*.jsonl`) on the Mac:

1. **Looped vs. Fixed-Depth Ablation:**
   - Compare parameter-matched non-looped Transformer vs. `AdaptiveLoopedTransformer` ($K=1\text{..}8$) on real next-frame/action-outcome prediction and artificially occluded/noisy real desk frames.
2. **Learned PonderNet Halting:**
   - Train `halt_head` during Sleep Consolidation with a KL ponder-cost objective against a geometric prior instead of heuristic convergence thresholds; measure whether loop depth genuinely scales with visual ambiguity and converges to stable attractors.
3. **Multi-Day Continual Learning & Habituation:**
   - Teach LOOI 10+ real desk objects across multiple days and lighting conditions; track top-1 recall, false-positive rate, surprise habituation on familiar objects, and retention across sequential nightly sleep cycles.
