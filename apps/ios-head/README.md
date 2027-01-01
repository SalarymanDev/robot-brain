# LOOI Robot Brain — Native iOS Head Client (`apps/ios-head`)

Native Expo / Swift iPhone app designed to sit in LOOI's magnetic dock as its **local eyes, echo-cancelled ears, IMU, and 60 FPS parametric face**, communicating strictly over your local LAN with the `robot-brain` Brain Server (`/ws/head`).

- **100% local & compliant with [AGENTS.md](../../AGENTS.md):** Zero cloud LLM SDKs, zero API keys, and zero external data transmission.
- **Native `RobotSenses` Swift module (`modules/robot-senses/`):**
  - Apple voice-processing **echo-cancelled 16 kHz mono PCM16** microphone + 24 kHz speaker playback (`VoiceAudio.swift`, adapted from `robot-friend`).
  - Throttled native front-camera **320×240 JPEG** capture at 2–5 Hz (`CameraCapture.swift`).
  - Native `CoreMotion` IMU jolt & tilt telemetry (`MotionSensor.swift`).
- **No `mkcert` CA profile required:** Connects directly to `ws://<your-mac-ip>:8000/ws/head` over your local network.

## Build & Install on Your iPhone

Requires Xcode and CocoaPods (`brew install cocoapods`).

```bash
cd apps/ios-head
pnpm install
pnpm ios:device    # build & install onto a USB-connected iPhone (pick your Apple Team in Xcode once)
```

Start the Mac Brain Server (`uv run robot-brain run --ble`), launch **LOOI Robot Brain Head** on your docked iPhone, enter your Mac's LAN IP (`192.168.x.x:8000`), tap **Connect**, and tap **Start Eyes & Ears**.

## Headless Tests (CI / No Xcode Required)

```bash
cd apps/ios-head
pnpm test
pnpm typecheck
```
