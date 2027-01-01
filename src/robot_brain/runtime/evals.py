"""Reproducible scientific evaluation harness covering docs/architecture.md §5."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel

from robot_brain.cortex import FrontalCortex
from robot_brain.memory import Hippocampus
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.memory import Episode
from robot_brain.senses import SyntheticSensorySource
from robot_brain.sleep import SleepConsolidator


class LoopStabilityMetric(BaseModel):
    ticks: int
    max_norm: float
    all_finite: bool
    extrapolation_loops: int
    extrapolation_finite: bool
    passed: bool


class SurpriseGatingMetric(BaseModel):
    mean_static_loops: float
    mean_novel_loops: float
    compute_savings_pct: float
    novel_detection_rate: float
    passed: bool


class OneShotRecallMetric(BaseModel):
    concepts: int
    top1_accuracy: float
    top3_accuracy: float
    false_positive_rate: float
    passed: bool


class SleepForgettingMetric(BaseModel):
    interleaved_env_a_loss: float
    naive_env_a_loss: float
    episodic_only_env_a_loss: float
    retention_improvement_pct: float
    passed: bool


class EvalReport(BaseModel):
    loop_stability: LoopStabilityMetric
    surprise_gating: SurpriseGatingMetric
    one_shot_recall: OneShotRecallMetric
    sleep_consolidation: SleepForgettingMetric

    @property
    def all_passed(self) -> bool:
        return (
            self.loop_stability.passed
            and self.surprise_gating.passed
            and self.one_shot_recall.passed
            and self.sleep_consolidation.passed
        )

    def to_markdown(self) -> str:
        ls = self.loop_stability
        sg = self.surprise_gating
        osr = self.one_shot_recall
        sc = self.sleep_consolidation
        return "\n".join(
            [
                "# Robot Brain Scientific Evaluation Report",
                "",
                "| Benchmark | Key Metric | Result |",
                "| :--- | :--- | :---: |",
                f"| **Loop Stability** | {ls.ticks} ticks, max norm `{ls.max_norm:.3f}`, "
                f"extrap K={ls.extrapolation_loops} finite={ls.extrapolation_finite} | "
                f"{'PASS' if ls.passed else 'FAIL'} |",
                f"| **Surprise Gating** | static K=`{sg.mean_static_loops:.2f}` vs "
                f"novel K=`{sg.mean_novel_loops:.2f}`, savings `{sg.compute_savings_pct:.1f}%`, "
                f"detect `{sg.novel_detection_rate * 100:.0f}%` | "
                f"{'PASS' if sg.passed else 'FAIL'} |",
                f"| **One-Shot Recall** | {osr.concepts} concepts: "
                f"top-1 `{osr.top1_accuracy * 100:.1f}%`, top-3 `{osr.top3_accuracy * 100:.1f}%`, "
                f"FPR `{osr.false_positive_rate * 100:.1f}%` | "
                f"{'PASS' if osr.passed else 'FAIL'} |",
                f"| **Sleep Consolidation** | Env A loss: "
                f"interleaved `{sc.interleaved_env_a_loss:.3f}` "
                f"vs naive `{sc.naive_env_a_loss:.3f}` "
                f"(`{sc.retention_improvement_pct:.1f}%` better) | "
                f"{'PASS' if sc.passed else 'FAIL'} |",
            ]
        )


def eval_loop_stability(*, ticks: int = 1000, dim: int = 64) -> LoopStabilityMetric:
    torch.manual_seed(0)
    cfg = BrainConfig(latent_dim=dim, num_slots=8, max_loops=4, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    src = SyntheticSensorySource(latent_dim=dim, seed=1)

    max_norm = 0.0
    all_finite = True
    for t in range(ticks):
        out = cortex.tick(src.next_frame(ts_ms=t * 300))
        arr = np.asarray(out.working_memory_summary, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            all_finite = False
            break
        max_norm = max(max_norm, float(np.linalg.norm(arr)))

    extrap = cortex.tick(
        src.make_frame("novel_object", concept="lamp", ts_ms=999_999), max_loops_override=8
    )
    extrap_finite = bool(np.all(np.isfinite(extrap.working_memory_summary)))
    passed = all_finite and extrap_finite and max_norm <= 1.05
    return LoopStabilityMetric(
        ticks=ticks,
        max_norm=max_norm,
        all_finite=all_finite,
        extrapolation_loops=8,
        extrapolation_finite=extrap_finite,
        passed=passed,
    )


def eval_surprise_gating(*, total_ticks: int = 100, dim: int = 64) -> SurpriseGatingMetric:
    torch.manual_seed(1)
    cfg = BrainConfig(latent_dim=dim, num_slots=8, max_loops=6, cortex_num_heads=4)
    cortex = FrontalCortex(cfg, device="cpu")
    src = SyntheticSensorySource(latent_dim=dim, seed=2)

    static_loops: list[int] = []
    novel_loops: list[int] = []
    novel_detected = 0
    novel_total = 0

    for t in range(total_ticks):
        is_novel = t >= 20 and (t % 10 == 0)
        if is_novel:
            frame = src.make_frame("novel_object", concept=f"obj_{t}", ts_ms=t * 300)
        else:
            frame = src.make_frame("static_desk", noise_std=0.002, ts_ms=t * 300)
        out = cortex.tick(frame)
        if t < 15:
            continue
        if is_novel:
            novel_total += 1
            novel_loops.append(out.loop_depth)
            if out.surprise_norm > 0.45:
                novel_detected += 1
        else:
            static_loops.append(out.loop_depth)

    mean_static = float(np.mean(static_loops)) if static_loops else 1.0
    mean_novel = float(np.mean(novel_loops)) if novel_loops else float(cfg.max_loops)
    savings = max(0.0, (1.0 - (mean_static / cfg.max_loops)) * 100.0)
    detect_rate = novel_detected / max(1, novel_total)
    passed = mean_static < mean_novel and savings >= 50.0 and detect_rate >= 0.8
    return SurpriseGatingMetric(
        mean_static_loops=mean_static,
        mean_novel_loops=mean_novel,
        compute_savings_pct=savings,
        novel_detection_rate=detect_rate,
        passed=passed,
    )


def eval_one_shot_recall(*, num_concepts: int = 20, dim: int = 128) -> OneShotRecallMetric:
    rng = np.random.default_rng(77)
    with tempfile.TemporaryDirectory() as tmp:
        hippo = Hippocampus(Path(tmp) / "eval_hippo.sqlite")
        try:
            concepts: dict[str, np.ndarray] = {}
            for i in range(num_concepts):
                v = rng.standard_normal(dim).astype(np.float32)
                v /= float(np.linalg.norm(v)) + 1e-8
                concepts[f"concept_{i}"] = v
                hippo.teach_concept(f"concept_{i}", [float(x) for x in v.tolist()], ts_ms=1000 + i)

            top1 = 0
            top3 = 0
            for label, v in concepts.items():
                noisy = v + rng.normal(0.0, 0.04, size=dim).astype(np.float32)
                noisy /= float(np.linalg.norm(noisy)) + 1e-8
                res = hippo.recall([float(x) for x in noisy.tolist()], top_k=3, min_similarity=0.55)
                if res.top_label == label:
                    top1 += 1
                if any(item.label == label for item in res.items):
                    top3 += 1

            fp = 0
            for _ in range(20):
                u = rng.standard_normal(dim).astype(np.float32)
                u /= float(np.linalg.norm(u)) + 1e-8
                if hippo.recall([float(x) for x in u.tolist()], top_k=3, min_similarity=0.65).items:
                    fp += 1
        finally:
            hippo.close()

    t1 = top1 / num_concepts
    t3 = top3 / num_concepts
    fpr = fp / 20.0
    return OneShotRecallMetric(
        concepts=num_concepts,
        top1_accuracy=t1,
        top3_accuracy=t3,
        false_positive_rate=fpr,
        passed=(t1 >= 0.90 and fpr <= 0.10),
    )


def eval_sleep_consolidation(*, dim: int = 32) -> SleepForgettingMetric:
    rng = np.random.default_rng(101)
    mats = [rng.standard_normal((dim, dim)).astype(np.float32) for _ in range(3)]
    envs: list[list[Episode]] = []
    for idx, mat in enumerate(mats):
        base = rng.standard_normal(dim).astype(np.float32)
        base /= float(np.linalg.norm(base)) + 1e-8
        eps: list[Episode] = []
        for i in range(32):
            z0 = base + rng.normal(0.0, 0.15, size=dim).astype(np.float32)
            z0 /= float(np.linalg.norm(z0)) + 1e-8
            z1 = z0 @ mat
            z1 /= float(np.linalg.norm(z1)) + 1e-8
            eps.append(
                Episode(
                    episode_id=f"e{idx}-{i}",
                    ts_ms=1000 + i,
                    unified_vec=[float(x) for x in z0.tolist()],
                    next_unified_vec=[float(x) for x in z1.tolist()],
                    action_kind="idle",
                    surprise=0.7,
                    salience=0.7,
                    label=f"env{idx}",
                    consolidated=False,
                )
            )
        envs.append(eps)

    cfg = BrainConfig(latent_dim=dim, num_slots=6, max_loops=3, cortex_num_heads=4)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # Episodic-only baseline (untrained predictor)
        torch.manual_seed(42)
        c_ep = FrontalCortex(cfg, device="cpu")
        h_ep = Hippocampus(root / "ep.sqlite")
        episodic_loss = SleepConsolidator(
            c_ep, h_ep, checkpoint_dir=root / "c_ep"
        ).evaluate_predictor_loss(envs[0])
        h_ep.close()

        # 50/50 interleaved Sleep Consolidation
        torch.manual_seed(42)
        c_sl = FrontalCortex(cfg, device="cpu")
        h_sl = Hippocampus(root / "sl.sqlite")
        sl = SleepConsolidator(
            c_sl,
            h_sl,
            checkpoint_dir=root / "c_sl",
            recent_ratio=0.5,
            max_regression_ratio=2.5,
            predictor_lr=2e-2,
        )
        for env in envs:
            for ep in env:
                h_sl.store.add_episode(ep)
            sl.run_cycle(num_steps=40, batch_size=16)
        interleaved_loss = sl.evaluate_predictor_loss(envs[0])
        h_sl.close()

        # Naive sequential fine-tuning (recent_ratio=1.0)
        torch.manual_seed(42)
        c_nv = FrontalCortex(cfg, device="cpu")
        h_nv = Hippocampus(root / "nv.sqlite")
        nv = SleepConsolidator(
            c_nv,
            h_nv,
            checkpoint_dir=root / "c_nv",
            recent_ratio=1.0,
            max_regression_ratio=10.0,
            predictor_lr=2e-2,
        )
        for env in envs:
            for ep in env:
                h_nv.store.add_episode(ep)
            nv.run_cycle(num_steps=40, batch_size=16)
        naive_loss = nv.evaluate_predictor_loss(envs[0])
        h_nv.close()

    improvement = (1.0 - interleaved_loss / max(1e-6, naive_loss)) * 100.0
    return SleepForgettingMetric(
        interleaved_env_a_loss=interleaved_loss,
        naive_env_a_loss=naive_loss,
        episodic_only_env_a_loss=episodic_loss,
        retention_improvement_pct=improvement,
        passed=(interleaved_loss < naive_loss * 0.7),
    )


def run_all_evals(*, fast: bool = False) -> EvalReport:
    return EvalReport(
        loop_stability=eval_loop_stability(ticks=500 if fast else 2000),
        surprise_gating=eval_surprise_gating(total_ticks=100),
        one_shot_recall=eval_one_shot_recall(num_concepts=20),
        sleep_consolidation=eval_sleep_consolidation(),
    )
