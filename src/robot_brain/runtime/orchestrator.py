"""End-to-end BrainOrchestrator wiring LOOI, Brainstem, Senses, Cortex, CLS Loops & Bridge."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from pathlib import Path

import numpy as np

from robot_brain.brainstem import BrainstemController, SafetySupervisor
from robot_brain.bridge import BrainBridge, serve_bridge
from robot_brain.cortex import FrontalCortex
from robot_brain.language import BrocaResponse, LocalBrocaClient, extract_taught_label
from robot_brain.looi import BleakTransport, BleTransport, LooiRobot, SimulatedLooiTransport
from robot_brain.memory import Hippocampus
from robot_brain.modulation import (
    NeuromodulatorEngine,
    OnlineHabitPolicy,
    RewardComputer,
    build_face_state_message,
)
from robot_brain.runtime.recorder import SessionRecorder
from robot_brain.schemas.actions import ACTION_KINDS, EnterSleepIntent, SpeakIntent, WakeIntent
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.cortex import CortexTickOutput
from robot_brain.schemas.expression import (
    AudioChunkMessage,
    InspectorControlMessage,
    InspectorPrototypeInfo,
    InspectorSlotInfo,
    InspectorSnapshotMessage,
    PhoneImuMessage,
    PhoneSensoryMessage,
    UserEventMessage,
    VisionFrameMessage,
)
from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.schemas.senses import (
    AudioObservation,
    PhoneImuReading,
    SensoryFrame,
    VisionObservation,
)
from robot_brain.senses import (
    AudioEncoder,
    DinoV2VisionEncoder,
    LightweightAudioEncoder,
    LightweightVisionEncoder,
    SileroWhisperAudioEncoder,
    SyntheticSensorySource,
    UnifiedLatentProjector,
    VisionEncoder,
    build_somatosensory_observation,
    decode_jpeg_to_rgb,
)
from robot_brain.sleep import SleepConsolidator, SleepManager


class BrainOrchestrator:
    """Runs all four brain layers concurrently with isolated priorities & clean shutdown."""

    def __init__(
        self,
        config: BrainConfig | None = None,
        *,
        sim: bool = True,
        transport: BleTransport | None = None,
        record_path: Path | None = None,
        start_bridge: bool = True,
        static_face_dir: Path | None = None,
        broca_client: LocalBrocaClient | None = None,
    ) -> None:
        self.config = config or BrainConfig()
        self.sim = sim
        self.start_bridge = start_bridge

        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self._transport: BleTransport = (
            transport
            if transport is not None
            else (SimulatedLooiTransport() if sim else BleakTransport())
        )
        self.robot = LooiRobot(
            self._transport,
            heartbeat_ms=self.config.heartbeat_ms,
            deadman_ms=self.config.deadman_ms,
            max_speed=self.config.max_speed,
            power_poll_ms=0 if sim else 5000,
            survival_ms=100 if sim else 5000,
        )
        self.brainstem = BrainstemController(
            self.robot,
            safety=SafetySupervisor(cliff_recovery_ms=self.config.cliff_recovery_ms),
            tick_hz=self.config.brainstem_hz,
        )
        cortex_device = None if self.config.device == "auto" else self.config.device
        self.cortex = FrontalCortex(self.config, device=cortex_device)
        self.hippocampus = Hippocampus(
            self.config.data_dir / "hippocampus.sqlite",
            write_surprise_threshold=self.config.hippocampus_write_surprise,
            min_novelty_distance=self.config.hippocampus_min_novelty,
        )
        self.rewards = RewardComputer()
        self.policy = OnlineHabitPolicy(
            latent_dim=self.config.latent_dim, gamma=self.config.dopamine_gamma
        )
        self.modulation = NeuromodulatorEngine(chirp_cooldown_s=self.config.chirp_cooldown_s)
        self.consolidator = SleepConsolidator(
            self.cortex,
            self.hippocampus,
            checkpoint_dir=self.config.data_dir / "checkpoints",
            recent_ratio=self.config.sleep_recent_ratio,
            max_regression_ratio=self.config.sleep_max_regression_ratio,
        )
        self.sleep_manager = SleepManager(
            self.consolidator, idle_threshold_s=self.config.sleep_idle_seconds
        )

        self.vision_encoder: VisionEncoder = (
            DinoV2VisionEncoder(device=cortex_device)
            if self.config.vision_backend == "dinov2"
            else LightweightVisionEncoder()
        )
        self.audio_encoder: AudioEncoder = (
            SileroWhisperAudioEncoder()
            if self.config.audio_backend == "whisper"
            else LightweightAudioEncoder()
        )
        self.projector = UnifiedLatentProjector(latent_dim=self.config.latent_dim)
        self.synthetic = SyntheticSensorySource(latent_dim=self.config.latent_dim)

        default_dist = Path(__file__).resolve().parents[3] / "web" / "face" / "dist"
        self.bridge = BrainBridge(
            static_dir=static_face_dir if static_face_dir is not None else default_dist
        )
        self.bridge.on_sensory_message(self._handle_phone_message)
        self.bridge.on_inspector_control(self._handle_inspector_control)

        self.broca: LocalBrocaClient | None = broca_client
        if self.broca is None and self.config.enable_language:
            self.broca = LocalBrocaClient(
                base_url=self.config.llm_base_url,
                model=self.config.llm_model,
                allow_remote=self.config.llm_allow_remote,
            )

        self.recorder = SessionRecorder(record_path) if record_path is not None else None

        self._latest_vision: VisionObservation | None = None
        self._latest_jpeg_b64: str | None = None
        self._latest_audio: AudioObservation | None = None
        self._latest_imu: PhoneImuReading | None = None
        self._pending_external_reward: float = 0.0
        self._pending_teach_labels: list[str] = []

        self._prev_wm: list[float] | None = None
        self._prev_mods: NeuromodulatorState | None = None
        self._prev_action_idx: int = 0
        self._prev_action_kind: str = "idle"
        self._last_wiggle_at: float = -999.0
        self._last_frame: SensoryFrame | None = None
        self._last_cortex: CortexTickOutput | None = None
        self._ticks_completed = 0
        self._broca_task: asyncio.Task[None] | None = None
        self._last_utterance: str | None = None

    @property
    def ticks_completed(self) -> int:
        return self._ticks_completed

    @property
    def last_utterance(self) -> str | None:
        return self._last_utterance

    def _handle_phone_message(self, msg: PhoneSensoryMessage) -> None:
        if isinstance(msg, VisionFrameMessage):
            self._latest_jpeg_b64 = msg.jpeg_b64
            try:
                rgb = decode_jpeg_to_rgb(base64.b64decode(msg.jpeg_b64))
                self._latest_vision = self.vision_encoder.encode_rgb(rgb)
            except Exception:
                pass
        elif isinstance(msg, AudioChunkMessage):
            try:
                pcm = np.frombuffer(base64.b64decode(msg.pcm16_b64), dtype=np.int16)
                self._latest_audio = self.audio_encoder.encode_pcm16(pcm, msg.sample_rate)
            except Exception:
                pass
        elif isinstance(msg, PhoneImuMessage):
            self._latest_imu = msg.imu
        elif isinstance(msg, UserEventMessage):
            self.sleep_manager.note_activity()
            if msg.event == "tap":
                self._pending_external_reward += 0.65
            elif msg.event == "teach_label" and msg.payload:
                self._pending_teach_labels.append(msg.payload.strip())
            elif msg.event == "sleep_toggle":
                if self.sleep_manager.is_sleeping:
                    asyncio.create_task(self.sleep_manager.wake())
                else:
                    self.sleep_manager.start_sleep()
            elif msg.event == "wake" and self.sleep_manager.is_sleeping:
                asyncio.create_task(self.sleep_manager.wake())

    def _handle_inspector_control(self, cmd: InspectorControlMessage) -> None:
        self.sleep_manager.note_activity()
        if cmd.action == "pat":
            self._pending_external_reward += 0.85
        elif cmd.action == "teach_label" and cmd.payload:
            self._pending_teach_labels.append(cmd.payload.strip())
        elif cmd.action == "sleep":
            if not self.sleep_manager.is_sleeping:
                self.brainstem.set_intent(EnterSleepIntent())
                self.sleep_manager.start_sleep()
        elif cmd.action == "wake":
            if self.sleep_manager.is_sleeping:
                asyncio.create_task(self.sleep_manager.wake())
            self.brainstem.set_intent(WakeIntent())
        elif cmd.action == "startle":
            self.brainstem.trigger_startle()
        elif cmd.action == "reset_wm":
            self.cortex.reset_state()

    def _build_sensory_frame(self, ts_ms: int) -> SensoryFrame:
        if self._latest_vision is not None or self._latest_audio is not None:
            soma = build_somatosensory_observation(self.robot.state.sensors, self._latest_imu)
            frame = self.projector.project(
                ts_ms=ts_ms,
                vision=self._latest_vision,
                audio=self._latest_audio,
                somatosensory=soma,
            )
            self._latest_audio = None  # consume transient audio chunk
            return frame
        if self.sim:
            return self.synthetic.next_frame(ts_ms=ts_ms)
        soma = build_somatosensory_observation(self.robot.state.sensors, self._latest_imu)
        return self.projector.project(ts_ms=ts_ms, somatosensory=soma)

    async def step_once(
        self, *, dt_s: float | None = None, ts_ms: int | None = None
    ) -> CortexTickOutput:
        """Execute one complete cognitive + modulation + memory + expression tick."""
        now_ms = int(time.time() * 1000) if ts_ms is None else ts_ms
        dt = dt_s if dt_s is not None else (1.0 / self.config.tick_hz)
        now_m = time.monotonic()

        frame = self._build_sensory_frame(now_ms)
        self._last_frame = frame
        reflexes = self.brainstem.drain_reflexes()

        # Process any queued one-shot concept teaching labels.
        while self._pending_teach_labels:
            label = self._pending_teach_labels.pop(0)
            self.hippocampus.teach_concept(
                label,
                frame.unified_latent,
                vision_vec=frame.vision.embedding if frame.vision else None,
                audio_vec=frame.audio.embedding if frame.audio else None,
                ts_ms=now_ms,
            )

        # Wake immediately on touch, speech, or reflex if sleeping.
        user_active = bool(
            reflexes
            or (frame.audio and frame.audio.speech_active)
            or (frame.somatosensory and frame.somatosensory.sensors.touch.any_pressed)
            or self._pending_external_reward > 0.0
        )
        if user_active:
            self.sleep_manager.note_activity()
            if self.sleep_manager.is_sleeping:
                await self.sleep_manager.wake()
                self.brainstem.set_intent(WakeIntent())

        # Loop 1 Recall -> Layer 3 Frontal Cortex cyclical tick
        recalled = self.hippocampus.recall(
            frame.unified_latent, top_k=self.config.hippocampus_top_k, now_ms=now_ms
        )
        cortex_out = self.cortex.tick(
            frame,
            recalled=recalled,
            prev_action_kind=self._prev_action_kind,
            reflex_events=reflexes,
        )
        self._last_cortex = cortex_out

        # Loop 2 Reward + Online TD RPE + Habit Policy
        ext_r = self._pending_external_reward
        self._pending_external_reward = 0.0
        reward = self.rewards.compute(
            frame=frame,
            surprise_norm=cortex_out.surprise_norm,
            prev_action_kind=self._prev_action_kind,
            reflex_events=reflexes,
            external_reward=ext_r,
        )

        if self._prev_wm is not None and self._prev_mods is not None:
            rpe = self.policy.update_online(
                prev_wm=self._prev_wm,
                prev_mods=self._prev_mods,
                prev_action_idx=self._prev_action_idx,
                reward=reward.total,
                curr_wm=cortex_out.working_memory_summary,
                curr_mods=self.modulation.state,
            )
            reward = reward.model_copy(update={"rpe": rpe})

        allow_wiggle = (now_m - self._last_wiggle_at) >= self.config.wiggle_cooldown_s
        selection = self.policy.select_action(
            cortex_out.working_memory_summary,
            self.modulation.state,
            gaze=frame.vision.gaze_target if frame.vision else None,
            allow_wiggle=allow_wiggle,
            allow_speak=self.broca is not None,
        )
        if selection.intent.kind == "happy_wiggle":
            self._last_wiggle_at = now_m

        # Advance 5-channel Neuromodulators
        sleeping = self.sleep_manager.is_sleeping
        mods, cue = self.modulation.step(
            dt_s=dt,
            surprise_norm=cortex_out.surprise_norm,
            loop_depth=cortex_out.loop_depth,
            max_loops=cortex_out.max_loops,
            policy_entropy=selection.entropy,
            reward=reward,
            reflex_events=reflexes,
            audio_startle=frame.audio.startle_spike if frame.audio else 0.0,
            imu_jolt=(
                frame.somatosensory.phone_imu.jolt
                if frame.somatosensory and frame.somatosensory.phone_imu
                else 0.0
            ),
            sleep_mode=sleeping,
        )

        # Loop 1 Selective Episodic Encoding
        self.hippocampus.maybe_encode(
            frame.unified_latent,
            ts_ms=now_ms,
            vision_vec=frame.vision.embedding if frame.vision else None,
            audio_vec=frame.audio.embedding if frame.audio else None,
            action_kind=selection.intent.kind,
            surprise=cortex_out.surprise_norm,
            dopamine=mods.dopamine_fast,
            startle=mods.startle,
            label=recalled.top_label,
        )

        # Optional asynchronous Broca's area invocation (never blocks tick loop!)
        transcript = frame.audio.transcript if frame.audio else None
        if transcript:
            taught = extract_taught_label(transcript)
            if taught:
                self.hippocampus.teach_concept(taught, frame.unified_latent, ts_ms=now_ms)
        if self.broca is not None and (transcript or isinstance(selection.intent, SpeakIntent)):
            self._schedule_broca(transcript, cortex_out, mods)

        # Auto-enter sleep consolidation when charging + idle
        ext_power = (
            frame.somatosensory.sensors.external_power
            if frame.somatosensory is not None
            else self.robot.state.sensors.external_power
        )
        if self.sleep_manager.is_eligible(external_power=ext_power):
            self.brainstem.set_intent(EnterSleepIntent())
            self.sleep_manager.start_sleep()
        elif not sleeping:
            self.brainstem.set_intent(selection.intent)
            if frame.vision and frame.vision.gaze_target:
                self.brainstem.set_gaze_y(frame.vision.gaze_target.y)

        # Push truthful FaceState to docked phone PWA
        face_msg = build_face_state_message(
            ts_ms=now_ms,
            neuromodulators=mods,
            cortex_out=cortex_out,
            cue=cue,
            gaze_target=frame.vision.gaze_target if frame.vision else None,
            sleep_mode=self.sleep_manager.is_sleeping,
            sleep_progress=self.sleep_manager.progress,
        )
        await self.bridge.broadcast_face(face_msg)

        # Push rich diagnostic snapshot to Desktop Brain Inspector (/inspector)
        sensors = self.robot.state.sensors
        sleep_rep = self.sleep_manager.last_report
        sleep_summary = (
            f"steps={sleep_rep.steps_run} promoted={sleep_rep.promoted} "
            f"recent_loss={sleep_rep.pre_recent_loss:.3f}->{sleep_rep.post_recent_loss:.3f}"
            if sleep_rep is not None
            else None
        )
        snapshot = InspectorSnapshotMessage(
            ts_ms=now_ms,
            tick=cortex_out.tick,
            face=face_msg,
            surprise_raw=cortex_out.surprise_raw,
            surprise_norm=cortex_out.surprise_norm,
            input_gate=cortex_out.input_gate,
            converged=cortex_out.converged,
            action_kind=selection.intent.kind,
            reward_total=reward.total,
            reward_rpe=reward.rpe,
            slots=[
                InspectorSlotInfo(
                    slot_id=s.slot_id,
                    modality=s.modality,
                    salience=s.salience,
                    age_ticks=s.age_ticks,
                    pinned=s.pinned,
                    label=s.label,
                )
                for s in cortex_out.workspace_state.slots
            ],
            episode_count=self.hippocampus.store.episode_count,
            prototypes=[
                InspectorPrototypeInfo(
                    prototype_id=p.prototype_id,
                    label=p.label,
                    observation_count=p.observation_count,
                    confidence=p.confidence,
                )
                for p in self.hippocampus.store.all_prototypes()
            ],
            latest_jpeg_b64=self._latest_jpeg_b64,
            robot_connection=self.robot.state.connection,
            battery_percent=sensors.battery_percent,
            external_power=sensors.external_power,
            head_position=sensors.head_position,
            floor_all_ok=(sensors.floor.all_floor if sensors.floor is not None else None),
            proximity_level=(sensors.proximity.level if sensors.proximity is not None else None),
            touch_left=sensors.touch.left,
            touch_right=sensors.touch.right,
            head_clients=self.bridge.client_count,
            last_utterance=self._last_utterance,
            last_sleep_summary=sleep_summary,
        )
        await self.bridge.broadcast_inspector(snapshot)

        if self.recorder is not None:
            self.recorder.write("sensory_frame", frame, ts_ms=now_ms)
            self.recorder.write("cortex_tick", cortex_out, ts_ms=now_ms)
            self.recorder.write("neuromodulators", mods, ts_ms=now_ms)
            self.recorder.write("face_state", face_msg, ts_ms=now_ms)

        self._prev_wm = cortex_out.working_memory_summary
        self._prev_mods = mods
        self._prev_action_idx = selection.action_idx
        self._prev_action_kind = ACTION_KINDS[selection.action_idx]
        self._ticks_completed += 1
        return cortex_out

    def _schedule_broca(
        self,
        transcript: str | None,
        cortex_out: CortexTickOutput,
        mods: NeuromodulatorState,
    ) -> None:
        if self.broca is None:
            return
        if self._broca_task is not None and not self._broca_task.done():
            return
        broca = self.broca

        async def _run() -> None:
            res: BrocaResponse = await broca.respond(
                user_transcript=transcript,
                cortex_out=cortex_out,
                neuromodulators=mods,
            )
            self._last_utterance = res.utterance
            if res.learned_label and self._last_frame is not None:
                self.hippocampus.teach_concept(res.learned_label, self._last_frame.unified_latent)

        self._broca_task = asyncio.create_task(_run())

    async def run(self, *, duration_s: float | None = None) -> None:
        """Connect hardware/sim, start concurrent loops, and shut down gracefully."""
        if self.sim and isinstance(self._transport, SimulatedLooiTransport):
            await self.robot.connect(self._transport.sim.device_id, self._transport.sim.name)
        else:
            target = None
            async for p in self.robot.scan(timeout_s=6.0):
                target = p
                break
            if target is None:
                raise RuntimeError("No LOOI robot found during BLE scan.")
            await self.robot.connect(target.id, target.name)

        await self.brainstem.start()
        bridge_task: asyncio.Task[None] | None = None
        if self.start_bridge:
            bridge_task = asyncio.create_task(
                serve_bridge(
                    self.bridge,
                    host=self.config.bridge_host,
                    port=self.config.bridge_port,
                    ssl_certfile=(
                        str(self.config.ssl_certfile)
                        if self.config.ssl_certfile is not None
                        else None
                    ),
                    ssl_keyfile=(
                        str(self.config.ssl_keyfile)
                        if self.config.ssl_keyfile is not None
                        else None
                    ),
                )
            )

        tick_period = 1.0 / self.config.tick_hz
        start_m = time.monotonic()
        try:
            while True:
                t0 = time.monotonic()
                await self.step_once(dt_s=tick_period)
                if duration_s is not None and (time.monotonic() - start_m) >= duration_s:
                    break
                sleep_for = max(0.0, tick_period - (time.monotonic() - t0))
                await asyncio.sleep(sleep_for)
        finally:
            if self._broca_task is not None:
                self._broca_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._broca_task
            if self.sleep_manager.is_sleeping:
                await self.sleep_manager.wake()
            await self.brainstem.stop()
            await self.robot.disconnect()
            if bridge_task is not None:
                bridge_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bridge_task
            self.hippocampus.close()
            if self.recorder is not None:
                self.recorder.close()
