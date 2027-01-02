# Robot Brain

A research-oriented, 100% local, brain-inspired multimodal cognitive architecture and affective expression system for the [LOOI](https://looirobot.com) desk robot.

`robot-brain` explores how a small, embodied agent running on everyday consumer hardware can continuously **see, hear, feel, think in cyclical loops, express its genuine internal state, and learn new things over time**—without streaming home video/audio to cloud servers or relying on frontier API subscriptions.

## Documentation

- [**Architecture & Cognitive Design (`docs/architecture.md`)**](docs/architecture.md) — The 4-layer brain architecture: Brainstem reflexes, Sensory Cortex, Frontal Cortex cyclical working-memory loop (predictive-coding surprise gate + multi-slot workspace + adaptive looped transformer), and 3-timescale Complementary Learning Systems (Hippocampus, Basal Ganglia, Sleep Consolidation).
- [**Affective & Expression System (`docs/expression.md`)**](docs/expression.md) — Truthful affective transparency: mapping live neuromodulator signals (dopamine RPE, surprise, loop depth, curiosity/boredom, startle) to a 60 FPS parametric phone face, procedural audio chirps, and coupled body motion.
- [**LOOI BLE Protocol & Safety Spec (`docs/looi-ble-protocol.md`)**](docs/looi-ble-protocol.md) — Hardware-verified Bluetooth LE protocol, GATT map, handshake variants, write allowlist, deadman safety rules, and transport seam (adapted from byte-level facts verified in `robot-friend`).
- [**Phase 2 & Phase 3 On-Device Roadmap (`docs/on-device-roadmap.md`)**](docs/on-device-roadmap.md) — Plan for real-world desk research experiments, native iOS Head client, and graduating to an **untethered iPhone Awake Brain + Laptop Sleep Training Server**.
- [**Developmental Vocal Learning (`docs/vocal-learning.md`)**](docs/vocal-learning.md) — Differentiable Source–Filter Virtual Vocal Tract, muscle inertia, VTLN speaker-invariant babble-to-imitation training, and standalone desktop playground.

## Design Principles

1. **Non-verbal continuous cognition first:** The live 2–5 Hz thought loop runs in compact latent vector space—not by looping an LLM over text prompts. A small local LLM acts only as an optional speech center ("Broca's/Wernicke's area") woken when language is needed.
2. **Modest consumer hardware & 100% local:** Designed to run on a single laptop or desktop (Apple Silicon or consumer GPU/CPU) using small, permissively licensed open-weights models. Zero closed cloud APIs or external telemetry.
3. **Biologically grounded continual learning:** Separates fast one-shot episodic memory (no backprop), medium-speed dopamine habit adaptation, and offline "sleep" replay consolidation to avoid catastrophic forgetting.
4. **Truthful expression:** LOOI's face is a continuous parametric readout of live internal cognitive variables—both making the robot feel genuinely alive and serving as a real-time scientific oscilloscope for the brain.
5. **Hardware safety & simulator-first:** Hard BLE write allowlists, 30 ms heartbeat + 300 ms deadman, deterministic brainstem cliff overrides, and a full `SimulatedLooiTransport` + mock sensory suite so every subsystem can be developed, tested, and benchmarked without physical hardware.

## Planned Repository Layout

```text
robot-brain/
├─ docs/
│  ├─ architecture.md        # Brain architecture, cyclical working memory & learning loops
│  ├─ expression.md          # Neuromodulators, parametric face & phone PWA bridge
│  └─ looi-ble-protocol.md   # Verified LOOI BLE protocol & safety invariants
├─ src/robot_brain/
│  ├─ schemas/               # Shared typed contracts (SensoryFrame, Neuromodulators, FaceState, etc.)
│  ├─ looi/                  # Clean-room Python BLE protocol, allowlist, Bleak & Simulated transports
│  ├─ brainstem/             # 30–100 ms deterministic safety reflexes & smooth motor/head coupling
│  ├─ senses/                # Frozen small vision/audio encoders, somatosensory builder & mocks
│  ├─ cortex/                # Predictive-coding gate, M-slot PFC workspace & looped transformer
│  ├─ memory/                # Hippocampal episodic & prototype store (one-shot recall)
│  ├─ modulation/            # 5-channel neuromodulators, RPE dopamine & online habit/curiosity policy
│  ├─ sleep/                 # Offline interleaved replay consolidation, training & prototype pruning
│  ├─ language/              # Optional local small-LLM Broca's/Wernicke's bridge
│  ├─ bridge/                # FastAPI + WebSocket hub between Brain and docked phone PWA
│  └─ runtime/               # End-to-end orchestrator, JSONL recorder/replay & eval harness
├─ web/face/                 # Fullscreen HTML5 Canvas 60 FPS parametric face PWA + debug oscilloscope
└─ tests/                    # Unit, protocol fixture, stability & continual-learning benchmarks
```

## Quick Start

### 1. Run in Simulation (no hardware needed)

```bash
uv sync --extra all --extra dev
cd web/face && pnpm install && pnpm build && cd ../..

uv run robot-brain run --sim
```

- **Phone Face PWA:** `http://localhost:8000/` (add `?debug=1` for interactive neuromodulator sliders)
- **Desktop Brain Inspector:** `http://localhost:8000/inspector` (camera feed + gaze crosshair, 12 PFC slots, hippocampal memory, Pat/Teach/Sleep controls)
- **Scientific Benchmarks:** `uv run robot-brain eval`

### 2. Run on Your Physical LOOI + Docked iPhone/Android

Mobile browsers require **HTTPS** for camera, microphone, and IMU access over a LAN IP. Generate a locally trusted cert once:

```bash
chmod +x scripts/setup-local-https.sh
./scripts/setup-local-https.sh
```

Then start Robot Brain with BLE (force-quit the official LOOI app first):

```bash
uv run robot-brain run --ble \
  --ssl-certfile certs/lan-cert.pem \
  --ssl-keyfile certs/lan-key.pem \
  --record captures/day1.jsonl
```

Open the printed `https://<your-mac-ip>:8000/` URL on your docked phone, tap **"Tap to enable Eyes, Ears & Sound"** (optionally **Share → Add to Home Screen** for fullscreen landscape PWA mode), and open `https://localhost:8000/inspector` on your Mac.

To enable real local open-weight perception models (`DINOv2-small` on Apple Silicon MPS + `Whisper-tiny`):

```bash
uv sync --extra all --extra vision-ml --extra audio-ml
uv run robot-brain run --ble --vision dinov2 --audio whisper --device mps
```

## Roadmap

See the [GitHub Issues](https://github.com/SalarymanDev/robot-brain/issues) for the sequenced implementation plan—from repository foundation and clean-room BLE/simulator setup through the cyclical frontal loop, three learning loops, parametric face PWA, and research evaluation harness.
