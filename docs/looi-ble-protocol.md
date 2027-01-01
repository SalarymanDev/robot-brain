# LOOI BLE Protocol & Hardware Interface Specification

This document specifies the unofficial Bluetooth Low Energy (BLE) protocol for the **LOOI** desk robot and the safety/transport contract required by `robot-brain`.

> **Provenance & Licensing Rule:** Byte-level protocol facts below were consolidated and **verified on our own LOOI hardware** in the companion `robot-friend` project (survey & capture date: 2026-12-08), referencing community reverse-engineering (primarily MIT-licensed `JuanColilla/LOOIKit` and `razor79/my-looi`). **Reuse byte-level facts only**—all Python implementation in `robot-brain` must be clean-room original code. Never copy code from GPL or unlicensed repos.

---

## 1. Critical Hardware Constraints

1. **Single BLE central only:** LOOI accepts **one** Bluetooth connection at a time and stops advertising while connected. Force-quit the official LOOI mobile app (and forget/disconnect any paired phone holding the link) before connecting from the Brain Server.
2. **macOS Bluetooth TCC permission:** Desktop processes running BLE on macOS must run from a terminal/app granted Bluetooth permission (`NSBluetoothAlwaysUsageDescription`).
3. **All payloads $\le 20$ bytes:** Default BLE MTU (23 bytes) is sufficient; no MTU negotiation is required.
4. **Serialize every GATT operation:** Overlapping reads/writes fail on several BLE stacks. All GATT calls must pass through a single async FIFO queue, and the 30 ms drive heartbeat must skip a tick whenever another GATT op is in flight.

---

## 2. Discovery & GATT Layout

- **Advertised name prefixes (case-insensitive):** `LOOI` (standard: `LOOI Robot`) or legacy `MEOW_MEOW_BOT`.
- **16-bit UUID expansion:** `0000xxxx-0000-1000-8000-00805f9b34fb` (all UUIDs normalized to lowercase 128-bit strings).

### Services
| Service | UUID | Status |
| :--- | :--- | :--- |
| Primary LOOI Service | `0x00FF` | Active |
| Device Information | `0x180A` | Read-only (`2A24` model = `"Espressif"`, `2A29` serial, `2A26`/`2A27`/`2A28` revisions—read `2A27`/`2A28` as raw bytes) |
| Espressif BLE OTA | `0x8018` | **FORBIDDEN — NEVER TOUCH** |
| Unknown UART Service | `6e400001-b5a3-f393-e0a9-e50e24dcff00` | **FORBIDDEN — NEVER WRITE** |

### Characteristics on Primary Service (`0x00FF`)
| Char | Props | Meaning | Policy |
| :--- | :--- | :--- | :--- |
| `FED0` | r/w/wnr/notify | Drive `[speed, turn]` signed int8 | **Allowlist write** (write *without* response, ~30 ms stream) |
| `FED1` | r/w/wnr/notify | Head pitch (1 byte; `0x00` = up) | **Allowlist write** (clamped `0x1C..0xD8`), read & notify |
| `FED2` | r/w | Front light (`01 01` / `00 00` verified) | **Allowlist write** |
| `FED3` | w | Unknown | **FORBIDDEN** |
| `FED4` | r/wnr | Phone dock state | Read only |
| `FED5` | r/w/notify | Cliff mirror (same payload as `FED9 01`, minus tag) | Read on connect + optional notify |
| `FED6` | r/notify | Front IR proximity mirror (same as `FED9 02`, minus tag) | Read on connect |
| `FED7` | r/w | Unknown setting | **FORBIDDEN** |
| `FED8` | r/notify | Power `[percent, extPowerFlag]` | Read / poll (~5 s) & notify |
| `FED9` | r/notify | **Multiplexed telemetry stream** | Subscribe (primary sensor feed) |
| `FEDA` | r/w/notify | Config / handshake / wireless charging | **Allowlist write** |
| `FEDF` | w | Unknown (possible reset/OTA) | **FORBIDDEN — NEVER WRITE** |
| `FE00` | r/w/notify | Undecoded gesture sequences | **FORBIDDEN (out of scope for v1)** |
| `FEF0` | r/w/notify | ASCII text / clock sync / firmware logs | **Allowlist write** & notify |

### Mandatory Write Allowlist
The transport wrapper **must** enforce a strict `(service, char)` allowlist before any byte reaches the radio, raising `ForbiddenWriteError` on any violation:
- Allowed pairs: `(0x00FF, FED0)`, `(0x00FF, FED1)`, `(0x00FF, FED2)`, `(0x00FF, FEDA)`, `(0x00FF, FEF0)`.
- Everything else—especially `FEDF`, `0x8018`, UART, `FED3`, `FED7`, and `FE00`—is unrepresentable/rejected at the transport guard layer.

---

## 3. Handshake Protocol (Data-Driven, With Fallback)

Without a valid handshake, LOOI drops the BLE connection after ~2–5 seconds. Implement both variants as declarative step lists, trying **Time Sync (`timeSync`) first** (verified working on first try on our unit), falling back to **Community (`community`)**, and remembering the working variant per device ID in a local profile store.

### Variant B: `timeSync` (Default — Official App Sequence)
1. Subscribe `FED9` (telemetry).
2. Write with response `FEDA` $\leftarrow$ `03` (enables docked phone wireless charging).
3. Write with response `FEF0` $\leftarrow$ 20-byte ASCII local time: `A<yyyy> <MM> <dd> <HH> <mm> <ss>` (e.g. `A2026 12 08 14 30 00`).
4. Write with response `FEDA` $\leftarrow$ `81 01`.
5. Wait for either explicit ack `FED9` = `81 01` OR link survival for `survival_ms` (default 5000 ms).

### Variant A: `community` (Fallback)
1. Optional read `180A / 2A29` (helps macOS service discovery; ignore error if absent).
2. Write with response `FEDA` $\leftarrow$ `01` (triggers `FED9 0F` firmware version report), then delay 100 ms.
3. Subscribe `FED5` and `FED9`, then delay 300 ms.
4. Write with response `FEDA` $\leftarrow$ `03`.
5. Write without response `FED0` $\leftarrow$ `00 00`.
6. Wait for link survival (`survival_ms`, default 5000 ms).

### Post-Handshake Ready Sequence
Once ready:
1. Ensure subscriptions to `FED9`, `FED1`, `FED8`, `FEF0` (non-fatal if an individual optional subscription fails).
2. Start the 30 ms drive heartbeat and ~5 s battery poll timer.
3. Read initial snapshots: `FED8` (power), `FED1` (head), **`FED5` (cliff)**, and **`FED6` (front proximity)**—critical because `FED9` only emits deltas!

---

## 4. Command Encoders & Safety Rules

### Drive (`FED0`)
- **Format:** 2 bytes `[speed, turn]` as signed `int8` clamped to `[-127, 127]` from normalized `[-1.0, 1.0]` intents (`speed > 0` = forward, **`turn > 0` = turn left**). Symmetric half-away-from-zero rounding.
- **Write mode:** **Write without response** (writes *with* response do not move the motors).
- **Heartbeat & Deadman:**
  - Streamed every **30 ms** while motion is active.
  - Apply `max_speed` cap (default `0.6` for desk safety).
  - **Deadman timeout (default 300 ms):** If the caller has not refreshed a drive intent within 300 ms, treat intent as `(0, 0)`.
  - On stopping, transmit **3 stop frames (`00 00`)** to guard against dropped BLE packets, then go quiet while idle.
  - Never pile up writes: skip a heartbeat tick if the GATT queue already has a pending op.

### Head Pitch (`FED1`)
- **Format:** 1 byte. `0x00` = fully up, larger = tilted down.
- **Safety clamp:** Strictly clamped to `[0x1C, 0xD8]` (`HEAD_SAFE_MIN = 0x1C`, `HEAD_SAFE_MAX = 0xD8`); past ~`0xDB` the head motor strains.
- Normalized API: `position in [0.0 (up), 1.0 (down)]` mapped linearly through per-robot `HeadCalibration(up, down)` inside `[0x1C, 0xD8]`.

### Front Light (`FED2`)
- **Verified default (`twoByte`):** `01 01` (on) / `00 00` (off).
- Configurable fallback (`oneByte`): `01` / `00` stored per device profile.

### Config / Wireless Charging (`FEDA`)
- `03` = wireless phone charging ON, `04` = OFF (confirmed via `FED9 11 01/00 00`).

### Text / Log Channel (`FEF0`)
- Replies start with ASCII `'Y'` (`0x59`).
- `A<yyyy> <MM> <dd> <HH> <mm> <ss>`: clock sync.
- `B`: log status (4th comma-separated field = byte size).
- `C0,<offset>,<length>`: read firmware log chunk (`1 <= length <= 128`).

---

## 5. Telemetry Parsers (Verified Hardware Behavior)

Parsers must be **pure functions that never throw**. Any unrecognized or malformed packet must be emitted as `UnknownEvent(raw=bytes)` and logged—never silently dropped.

### Power (`FED8`)
- 2 bytes `[percent, ext_power_flag]` where `0 <= percent <= 100` and `ext_power_flag == 0x01` means USB/external power connected.

### Multiplexed Telemetry (`FED9`)
| First Byte | Payload | Meaning | Status on Our Unit |
| :---: | :--- | :--- | :--- |
| `0x01` | `FL FR RL RR` | 4-corner cliff sensors (`0` = **no floor / lifted**, non-zero = floor) | **Verified** (also seeded via `FED5`) |
| `0x02` | `L R` | **Front IR proximity** (`0xFF 0xFF` = clear; lower = closer, ~106–148 at a few cm; independent L/R) | **Verified — primary front obstacle sensor** (also seeded via `FED6`) |
| `0x05` / `0x06` | — | Phone docked (`0x05`) / removed (`0x06`) | Verified |
| `0x07` | `<id> 00` | Echo of `FE00` write | Medium confidence |
| `0x09` / `0x0A` | `01` / `00` | Left (`0x09`) / Right (`0x0A`) side touch press/release (lifting fires both!) | **Verified** |
| `0x0B` | `01` / `00` | External USB power connected/disconnected (great trigger for Sleep Consolidation!) | **Verified** |
| `0x0E` | `lo hi` | Front ToF distance in mm (`uint16 LE`, `FFFF` = none) | **Not emitted on our unit** — parse safely, do **not** rely on for safety |
| `0x0F` | `maj min pat` | Firmware version (emitted after `FEDA 01`) | High confidence |
| `0x11` | `01/00 00` | Wireless charging state confirmation | High confidence |
| `0x12` | `00 xx` | Front button (`01` click, `02` longPress, other = doubleClick) | Low/unseen on light press |
| `0x81` | `01` | Handshake confirm ack (`len == 2`) | **Verified** |

### Coarse Proximity Helper
Following verified measurements on our unit (`min(left, right)`):
- `>= 250`: level `0` (clear)
- `190..249`: level `1` (near)
- `140..189`: level `2` (close)
- `< 140`: level `3` (very close — Brainstem brakes forward motion)

---

## 6. Transport Seam & Hardware-Free Simulation

All higher layers depend only on an abstract `BleTransport` protocol:
- `scan(timeout_s)` $\rightarrow$ async iterator of `Peripheral(id, name, rssi)`
- `connect(device_id)` / `disconnect()`
- `read(service, char)` / `write(service, char, data, with_response)`
- `subscribe(service, char, callback)` / `on_disconnect(callback)`

Implementations:
1. **`BleakTransport`**: Real hardware BLE via Python `bleak` wrapped by `GuardedTransport` (write allowlist).
2. **`SimulatedLooiTransport`**: In-memory simulated ESP32 LOOI implementing both handshake variants, 2–5 s drop on missing handshake, drive/head/light physics, simulated cliff/proximity/touch/power injection, and deterministic clock hooks—enabling fast CI tests and `--sim` development with zero hardware.

---

## 7. Troubleshooting Reference

If the robot stops responding to scans:
1. Force-quit the official LOOI app on all phones.
2. Forget LOOI in iOS/Android Bluetooth settings and briefly toggle phone Bluetooth off.
3. Power-cycle LOOI and rescan.
4. Last resort: pinhole reset on the back (2–4 s until green LED).
