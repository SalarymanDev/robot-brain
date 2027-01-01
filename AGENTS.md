# AGENTS.md

Guidelines for AI coding assistants and contributors working on `robot-brain`.

## Research context

This is an independent, noncommercial embodied AI research project using a small LOOI Bluetooth-controlled consumer robot.

- All models are independently developed and trained.
- Training data comes from personally collected sensorimotor experiences and environmental observations.
- No commercial LLM outputs are used as training data.
- No model distillation or proprietary model extraction occurs.
- Commercial AI assistants are used exclusively for research, software engineering, debugging and mathematical analysis.
- No commercial LLM participates in runtime robot control.
- Physical safety constraints are enforced independently of learned behavior.

## Strict Provider ToS & Data Compliance Rules

Any agent working on this repository **must** uphold these boundaries at all times:

1. **No commercial LLM outputs in training or distillation:** Never add scripts, pipelines, or prompts that collect, label, synthesize, or distill outputs from commercial AI providers (e.g., OpenAI, Google Gemini, Anthropic, etc.) to train, fine-tune, or supervise any model in this repo.
2. **No commercial LLM APIs at runtime:** Never integrate cloud/commercial LLM SDKs or API calls into `robot-brain` runtime control loops. The optional `language/` Broca peripheral must remain strictly local-only (`127.0.0.1` / `localhost`) against user-hosted open models, and must never drive physical actuators.
3. **Permissive open-weight dependencies only:** When integrating pretrained sensory encoders (e.g., `DINOv2-small`, `Whisper-tiny`), use only permissively licensed (Apache-2.0 / MIT) local open-weight models loaded lazily on user hardware.
4. **Clean-room BLE protocol rule:** Reuse verified byte-level facts documented in `docs/looi-ble-protocol.md` only. Never copy code from GPL or unlicensed third-party repositories.

## Architecture & Safety Invariants

Before making structural changes, read:
- `docs/architecture.md` — 4-layer cognitive architecture & Complementary Learning Systems
- `docs/expression.md` — 5-channel neuromodulator model & 60 FPS parametric face PWA
- `docs/looi-ble-protocol.md` — Verified LOOI BLE GATT map, handshakes & safety limits

Hard invariants that must never be weakened:
- **Deterministic physical safety:** `brainstem/` (`SafetySupervisor`, `BrainstemController`) is non-learned and always authoritative over `LooiRobot` actuators (cliff halt, pickup lock, front IR proximity braking, head clamp `0x1C..0xD8`, 30 ms heartbeat + 300 ms deadman).
- **Mandatory BLE write allowlist:** `GuardedTransport` only permits writes to `(0x00FF, FED0 | FED1 | FED2 | FEDA | FEF0)`. Never write `FEDF`, OTA (`0x8018`), UART (`6e400001-...`), `FED3`, `FED7`, or `FE00`.
- **Layer isolation:** `schemas/` and `looi/` must never import `torch`; `cortex/`, `memory/`, `modulation/`, and `sleep/` must never import `bleak`.
- **Headless & offline testability:** Default CI tests must pass without physical LOOI hardware, a docked phone, or network/model downloads.

## Verification Commands

```bash
# Python checks (from repo root)
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not slow_models"
uv run robot-brain eval --fast

# Phone Face PWA checks
cd web/face && pnpm test && pnpm build
```
