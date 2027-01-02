"""Local vocal target store, synthetic proto-word generator, and babble-to-imitation learner."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, Field

from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.vocal.audio_io import load_wav, save_wav
from robot_brain.vocal.features import extract_pitch_and_voicing, vocal_imitation_loss
from robot_brain.vocal.motor_net import VocalMotorNet, _mod_tensor
from robot_brain.vocal.tract import NUM_MUSCLES, DifferentiableVocalTract, VocalAnatomy


def deterministic_concept_vec(label: str, dim: int = 64) -> list[float]:
    """Deterministic unit-norm concept embedding for standalone label testing."""
    digest = hashlib.sha256(label.strip().lower().encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "little")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    v /= float(np.linalg.norm(v)) + 1e-8
    return [float(x) for x in v.tolist()]


class VocalTarget(BaseModel):
    """One personally recorded or synthetic acoustic example heard around LOOI."""

    target_id: str
    label: str
    wav_file: str
    concept_vec: list[float]
    dopamine_weight: float = Field(default=1.0, ge=0.1, le=3.0)
    vtln_warp: float = Field(default=1.12, ge=0.5, le=2.0)
    created_ms: int = Field(ge=0)


class VocalTrainingReport(BaseModel):
    steps: int
    num_targets: int
    initial_loss: float
    final_loss: float
    reduction_pct: float
    per_label_loss: dict[str, float]


class VocalTargetStore:
    """Stores personal vocal examples locally in data_dir/vocal_targets/ (100% local)."""

    def __init__(self, root_dir: Path | str, *, concept_dim: int = 64) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "targets.json"
        self.concept_dim = concept_dim

    def list_targets(self) -> list[VocalTarget]:
        if not self.index_path.exists():
            return []
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        return [VocalTarget.model_validate(item) for item in raw]

    def _save_index(self, targets: list[VocalTarget]) -> None:
        data = [t.model_dump(mode="json") for t in targets]
        self.index_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def add_target(
        self,
        label: str,
        audio: torch.Tensor,
        *,
        sample_rate: int = 16000,
        concept_vec: list[float] | None = None,
        dopamine_weight: float = 1.0,
        vtln_warp: float = 1.12,
    ) -> VocalTarget:
        tid = f"vt-{uuid.uuid4().hex[:10]}"
        safe = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_") or "sound"
        wav_name = f"{safe}_{tid}.wav"
        save_wav(self.root / wav_name, audio, sample_rate=sample_rate)

        target = VocalTarget(
            target_id=tid,
            label=label.strip(),
            wav_file=wav_name,
            concept_vec=concept_vec or deterministic_concept_vec(label, self.concept_dim),
            dopamine_weight=dopamine_weight,
            vtln_warp=vtln_warp,
            created_ms=int(time.time() * 1000),
        )
        targets = self.list_targets()
        targets.append(target)
        self._save_index(targets)
        return target

    def add_wav_file(
        self,
        label: str,
        wav_path: Path | str,
        *,
        dopamine_weight: float = 1.0,
        vtln_warp: float = 1.12,
    ) -> VocalTarget:
        audio = load_wav(wav_path, target_sr=16000)
        return self.add_target(
            label,
            audio,
            dopamine_weight=dopamine_weight,
            vtln_warp=vtln_warp,
        )

    def load_target_audio(self, target: VocalTarget) -> torch.Tensor:
        return load_wav(self.root / target.wav_file, target_sr=16000)


def make_synthetic_speech_targets(
    store: VocalTargetStore,
    *,
    num_frames: int = 150,
) -> list[VocalTarget]:
    """Generate 3 distinct adult-pitched synthetic vocal targets ('hello', 'boop', 'mug').

    Uses an adult-scaled Source-Filter tract (~125-270 Hz) so VTLN must genuinely normalize
    into LOOI's smaller creature voice (195-380 Hz) during imitation training!
    """
    adult_anatomy = VocalAnatomy(
        f0_min_hz=125.0,
        f0_max_hz=270.0,
        f1_min_hz=280.0,
        f1_max_hz=780.0,
        f2_min_hz=780.0,
        f2_max_hz=2200.0,
        f3_min_hz=2100.0,
        f3_max_hz=2950.0,
    )
    adult_tract = DifferentiableVocalTract(adult_anatomy)
    t = torch.linspace(0.0, 1.0, num_frames)

    m_hello = torch.zeros(1, num_frames, NUM_MUSCLES)
    m_hello[0, :, 0] = 0.25 + 0.65 * (t**1.4)  # rising pitch
    m_hello[0, :, 1] = (
        torch.exp(-((t - 0.28) ** 2) / 0.025) + torch.exp(-((t - 0.70) ** 2) / 0.04)
    ).clamp(0.0, 1.0)
    m_hello[0, :, 2] = 0.35 + 0.45 * torch.sin(t * 3.14)  # F1
    m_hello[0, :, 3] = 0.80 * (1.0 - t) + 0.15 * t  # F2 ("eh" -> "oh")
    m_hello[0, :, 4] = 0.55
    m_hello[0, :, 5] = 0.50
    m_hello[0, :, 14:18] = (0.55 * torch.exp(-((t - 0.10) ** 2) / 0.008)).unsqueeze(-1)

    # 2) "boop": single bouncy short pop with falling tail
    m_boop = torch.zeros(1, num_frames, NUM_MUSCLES)
    m_boop[0, :, 0] = 0.80 * torch.exp(-((t - 0.35) ** 2) / 0.05) + 0.15
    m_boop[0, :, 1] = torch.exp(-((t - 0.42) ** 2) / 0.025)
    m_boop[0, :, 2] = 0.18
    m_boop[0, :, 3] = 0.12
    m_boop[0, :, 4] = 0.30
    m_boop[0, :, 5] = 0.40
    m_boop[0, :, 10:15] = (0.40 * torch.exp(-((t - 0.22) ** 2) / 0.004)).unsqueeze(-1)

    # 3) "mug": warm low-to-mid single open syllable ("m-AH-g")
    m_mug = torch.zeros(1, num_frames, NUM_MUSCLES)
    m_mug[0, :, 0] = 0.55 - 0.35 * t
    m_mug[0, :, 1] = torch.exp(-((t - 0.48) ** 2) / 0.06)
    m_mug[0, :, 2] = 0.80 * torch.exp(-((t - 0.50) ** 2) / 0.07)
    m_mug[0, :, 3] = 0.42
    m_mug[0, :, 4] = 0.45
    m_mug[0, :, 5] = 0.50
    m_mug[0, :, 6] = 0.70 * torch.exp(-((t - 0.22) ** 2) / 0.012)  # opening "m" nasal murmur

    created: list[VocalTarget] = []
    with torch.no_grad():
        for label, muscles in (("hello", m_hello), ("boop", m_boop), ("mug", m_mug)):
            wav, _ = adult_tract(muscles, deterministic_noise=True)
            created.append(store.add_target(label, wav.squeeze(0), vtln_warp=1.12))
    return created


class VocalLearner:
    """Trains VocalMotorNet via backprop through DifferentiableVocalTract (Sleep Vocal Replay)."""

    def __init__(
        self,
        tract: DifferentiableVocalTract | None = None,
        motor_net: VocalMotorNet | None = None,
        *,
        concept_dim: int = 64,
        lr: float = 1.5e-2,
    ) -> None:
        self.tract = tract or DifferentiableVocalTract()
        self.motor_net = motor_net or VocalMotorNet(concept_dim=concept_dim)
        self.lr = lr

    def synthesize_label(
        self,
        label: str,
        *,
        num_frames: int = 150,
        neuromodulators: NeuromodulatorState | None = None,
        babble_std: float = 0.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        device = next(self.motor_net.parameters()).device
        c = torch.tensor(
            deterministic_concept_vec(label, self.motor_net.concept_dim),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        if babble_std > 0.0:
            muscles = self.motor_net.babble(
                c,
                neuromodulators=neuromodulators,
                num_frames=num_frames,
                explore_std=babble_std,
                seed=seed,
            )
        else:
            m = _mod_tensor(neuromodulators, device).unsqueeze(0)
            with torch.no_grad():
                muscles = self.motor_net(c, m, num_frames)
        with torch.no_grad():
            audio, _ = self.tract(
                muscles, neuromodulators=neuromodulators, deterministic_noise=True
            )
        out: torch.Tensor = audio.squeeze(0)
        return out

    def train_on_store(
        self,
        store: VocalTargetStore,
        *,
        steps: int = 100,
        vtln_warp_override: float | None = None,
        auto_vtln: bool = True,
    ) -> VocalTrainingReport:
        """Optimize VocalMotorNet to imitate stored local speech targets in LOOI's own voice."""
        targets = store.list_targets()
        if not targets:
            raise ValueError(
                "No vocal targets in store. Record or generate synthetic targets first."
            )

        device = next(self.motor_net.parameters()).device
        anat = self.tract.anatomy
        hop = anat.frame_hop
        loaded: list[
            tuple[VocalTarget, torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]
        ] = []
        for t in targets:
            wav = store.load_target_audio(t).to(device)
            # Pad 40 ms clean silence on both ends so tightly cropped clips never start
            # mid-consonant at frame 0!
            pad_n = int(0.040 * anat.sample_rate)
            wav = torch.nn.functional.pad(wav, (pad_n, pad_n), mode="constant", value=0.0)
            n_frames = max(20, min(420, wav.shape[-1] // hop))
            wav = wav[: n_frames * hop].unsqueeze(0)
            t_f0, t_v, _ = extract_pitch_and_voicing(
                wav, sample_rate=anat.sample_rate, frame_hop=hop
            )
            c_vec = torch.tensor(t.concept_vec, dtype=torch.float32, device=device).unsqueeze(0)
            loaded.append((t, c_vec, wav, n_frames, t_f0, t_v))

        neutral_m = _mod_tensor(None, device).unsqueeze(0)

        def _target_warp(t: VocalTarget) -> float | None:
            if vtln_warp_override is not None:
                return vtln_warp_override
            return None if auto_vtln else t.vtln_warp

        def eval_all() -> tuple[float, dict[str, float]]:
            per_lbl_sum: dict[str, float] = {}
            per_lbl_cnt: dict[str, int] = {}
            total_val = 0.0
            with torch.no_grad():
                for t, c_vec, wav, n_frames, t_f0, t_v in loaded:
                    muscles = self.motor_net(c_vec, neutral_m, n_frames)
                    synth, params = self.tract(muscles, deterministic_noise=True)
                    loss, _ = vocal_imitation_loss(
                        synth,
                        wav,
                        sample_rate=anat.sample_rate,
                        target_vtln_warp=_target_warp(t),
                        synth_params=params,
                        target_f0_hz=t_f0,
                        target_voicing=t_v,
                        anatomy_f0_min_hz=anat.f0_min_hz,
                        anatomy_f0_max_hz=anat.f0_max_hz,
                        frame_hop=hop,
                    )
                    val = float(loss.item())
                    per_lbl_sum[t.label] = per_lbl_sum.get(t.label, 0.0) + val
                    per_lbl_cnt[t.label] = per_lbl_cnt.get(t.label, 0) + 1
                    total_val += val
            per_lbl = {k: per_lbl_sum[k] / per_lbl_cnt[k] for k in per_lbl_sum}
            return total_val / len(loaded), per_lbl

        initial_loss, _ = eval_all()

        opt = torch.optim.Adam(self.motor_net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, steps), eta_min=self.lr * 0.15
        )
        self.motor_net.train()
        for _ in range(steps):
            opt.zero_grad()
            batch_loss = torch.tensor(0.0, device=device)
            for t, c_vec, wav, n_frames, t_f0, t_v in loaded:
                muscles = self.motor_net(c_vec, neutral_m, n_frames)
                synth, params = self.tract(
                    muscles, deterministic_noise=True, detach_f0_in_synth=True
                )
                loss, _ = vocal_imitation_loss(
                    synth,
                    wav,
                    sample_rate=anat.sample_rate,
                    target_vtln_warp=_target_warp(t),
                    synth_params=params,
                    target_f0_hz=t_f0,
                    target_voicing=t_v,
                    anatomy_f0_min_hz=anat.f0_min_hz,
                    anatomy_f0_max_hz=anat.f0_max_hz,
                    frame_hop=hop,
                )
                # Keep glottal tilt anchored near LOOI's natural anatomy timbre so different
                # human teachers can't pull LOOI's static voice color around!
                tilt_anchor = ((muscles[:, :, 7] - 0.5) ** 2).mean() * 0.20
                effort = ((muscles[:, 1:, :6] - muscles[:, :-1, :6]) ** 2).mean() * 0.04
                batch_loss = batch_loss + t.dopamine_weight * (loss + effort + tilt_anchor)
            batch_loss = batch_loss / float(len(loaded))
            batch_loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(self.motor_net.parameters(), 1.0)
            opt.step()
            sched.step()

        self.motor_net.eval()
        final_loss, per_label = eval_all()
        reduction = max(0.0, (1.0 - final_loss / max(1e-6, initial_loss)) * 100.0)
        return VocalTrainingReport(
            steps=steps,
            num_targets=len(loaded),
            initial_loss=initial_loss,
            final_loss=final_loss,
            reduction_pct=reduction,
            per_label_loss=per_label,
        )

    def save_checkpoint(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "concept_dim": self.motor_net.concept_dim,
                "motor_net": self.motor_net.state_dict(),
            },
            out,
        )
        return out

    def load_checkpoint(self, path: Path | str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.motor_net.load_state_dict(ckpt["motor_net"])
