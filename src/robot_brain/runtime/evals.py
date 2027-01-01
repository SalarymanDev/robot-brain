"""Reproducible scientific evaluation harness covering docs/architecture.md §5."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel

from robot_brain.cortex import (
    AdaptiveLoopedTransformer,
    FixedDepthTransformerBaseline,
    FrontalCortex,
    count_parameters,
)
from robot_brain.memory import Hippocampus
from robot_brain.runtime.recorder import SessionReplayer
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.cortex import CortexTickOutput
from robot_brain.schemas.memory import Episode
from robot_brain.schemas.senses import SensoryFrame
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


# ── Phase 2A: Looped vs. Fixed-Depth Ablation & Longitudinal Session Report ──


class AblationModelResult(BaseModel):
    name: str
    params: int
    clean_loss: float
    occluded_loss: float
    mean_clean_loops: float
    mean_occluded_loops: float
    final_delta: float


class AblationReport(BaseModel):
    source: str
    num_transitions: int
    latent_dim: int
    models: list[AblationModelResult]

    def to_markdown(self) -> str:
        lines = [
            f"# Phase 2A Ablation Report ({self.source})",
            "",
            f"- Transitions: `{self.num_transitions}` · Latent dim: `{self.latent_dim}`",
            "",
            "| Model | Params | Clean Loss | Occluded/Noisy Loss | "
            "Mean K (Clean / Noisy) | Final Δ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in self.models:
            lines.append(
                f"| **{m.name}** | `{m.params:,}` | `{m.clean_loss:.4f}` | "
                f"`{m.occluded_loss:.4f}` | `{m.mean_clean_loops:.2f}` / "
                f"`{m.mean_occluded_loops:.2f}` | `{m.final_delta:.4f}` |"
            )
        return "\n".join(lines)


def _load_or_build_transitions(
    session_path: Path | None, *, dim: int, count: int = 96
) -> tuple[str, torch.Tensor, torch.Tensor]:
    if session_path is not None and session_path.exists():
        frames = [
            val
            for _, kind, val in SessionReplayer(session_path).iter_typed()
            if kind == "sensory_frame" and isinstance(val, SensoryFrame)
        ]
        if len(frames) >= 4:
            z0 = torch.tensor([f.unified_latent for f in frames[:-1]], dtype=torch.float32)
            z1 = torch.tensor([f.unified_latent for f in frames[1:]], dtype=torch.float32)
            return f"capture:{session_path.name}", z0, z1

    # Synthetic multi-step nonlinear transition benchmark (3-step composed rotation + tanh)
    rng = np.random.default_rng(2027)
    w1 = rng.standard_normal((dim, dim)).astype(np.float32) / np.sqrt(dim)
    w2 = rng.standard_normal((dim, dim)).astype(np.float32) / np.sqrt(dim)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for _ in range(count):
        v = rng.standard_normal(dim).astype(np.float32)
        v /= float(np.linalg.norm(v)) + 1e-8
        h = np.tanh(v @ w1)
        nxt = np.tanh(h @ w2 + 0.3 * v)
        nxt /= float(np.linalg.norm(nxt)) + 1e-8
        xs.append(v)
        ys.append(nxt)
    return (
        "synthetic_nonlinear",
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
    )


def _occlude_batch(
    z: torch.Tensor, mask_ratio: float = 0.4, noise_std: float = 0.25
) -> torch.Tensor:
    g = torch.Generator().manual_seed(99)
    mask = (torch.rand(z.shape, generator=g) > mask_ratio).float()
    noisy = z * mask + torch.randn(z.shape, generator=g) * noise_std
    return F.normalize(noisy, p=2, dim=-1, eps=1e-6)


@torch.no_grad()
def _eval_looped_model(
    model: AdaptiveLoopedTransformer,
    z_in: torch.Tensor,
    z_target: torch.Tensor,
    *,
    halting_mode: str,
    gate_drive: float,
) -> tuple[float, float, float]:
    model.eval()
    target_n = F.normalize(z_target, p=2, dim=-1, eps=1e-6)
    losses: list[float] = []
    depths: list[int] = []
    deltas: list[float] = []
    for i in range(z_in.shape[0]):
        seq = torch.stack([z_in[i], z_in[i] * 0.5], dim=0).unsqueeze(0)
        res = model.forward_loops(
            seq,
            gate_drive=gate_drive,
            halting_mode="pondernet" if halting_mode == "pondernet" else "heuristic",
        )
        pred = F.normalize(
            model.next_state_head(res.refined_slots.mean(dim=1)), p=2, dim=-1, eps=1e-6
        )
        loss = float(
            (1.0 - (pred * target_n[i : i + 1]).sum(dim=-1)).mean().item()
            + 0.5 * F.mse_loss(pred, target_n[i : i + 1]).item()
        )
        losses.append(loss)
        depths.append(res.loop_depth)
        deltas.append(res.delta_trace[-1] if res.delta_trace else 0.0)
    return float(np.mean(losses)), float(np.mean(depths)), float(np.mean(deltas))


def run_ablation_eval(
    session_path: Path | None = None,
    *,
    dim: int = 64,
    steps: int = 40,
    max_loops: int = 5,
) -> AblationReport:
    """Compare Fixed-Depth Baseline vs. Looped (Heuristic) vs. Looped (PonderNet)."""
    source, z_prev, z_next = _load_or_build_transitions(session_path, dim=dim)
    actual_dim = int(z_prev.shape[1])
    split = max(2, int(0.75 * z_prev.shape[0]))
    tr_x, tr_y = z_prev[:split], z_next[:split]
    ev_x, ev_y = z_prev[split:], z_next[split:]
    ev_occ = _occlude_batch(ev_x)

    results: list[AblationModelResult] = []

    # 1) Parameter-matched Fixed-Depth Baseline
    torch.manual_seed(42)
    fixed = FixedDepthTransformerBaseline(latent_dim=actual_dim, num_heads=4, ffn_mult=2)
    opt_f = torch.optim.Adam(fixed.parameters(), lr=5e-3)
    for _ in range(steps):
        opt_f.zero_grad()
        loss = fixed.self_supervised_loss(tr_x, tr_y)
        loss.backward()  # type: ignore[no-untyped-call]
        opt_f.step()
    with torch.no_grad():
        clean_f = float(fixed.self_supervised_loss(ev_x, ev_y).item())
        occ_f = float(fixed.self_supervised_loss(ev_occ, ev_y).item())
    results.append(
        AblationModelResult(
            name="FixedDepthBaseline",
            params=count_parameters(fixed),
            clean_loss=clean_f,
            occluded_loss=occ_f,
            mean_clean_loops=1.0,
            mean_occluded_loops=1.0,
            final_delta=0.0,
        )
    )

    # 2) Looped Transformer (Heuristic Halting)
    torch.manual_seed(42)
    loop_h = AdaptiveLoopedTransformer(
        latent_dim=actual_dim, num_heads=4, ffn_mult=2, max_loops=max_loops
    )
    opt_h = torch.optim.Adam(loop_h.parameters(), lr=5e-3)
    for s in range(steps):
        opt_h.zero_grad()
        k = (s % max_loops) + 1
        loss = loop_h.self_supervised_loss(tr_x, tr_y, num_loops=k)
        loss.backward()  # type: ignore[no-untyped-call]
        opt_h.step()
    clean_h, k_clean_h, delta_h = _eval_looped_model(
        loop_h, ev_x, ev_y, halting_mode="heuristic", gate_drive=0.45
    )
    occ_h, k_occ_h, _ = _eval_looped_model(
        loop_h, ev_occ, ev_y, halting_mode="heuristic", gate_drive=0.80
    )
    results.append(
        AblationModelResult(
            name="Looped (Heuristic)",
            params=count_parameters(loop_h),
            clean_loss=clean_h,
            occluded_loss=occ_h,
            mean_clean_loops=k_clean_h,
            mean_occluded_loops=k_occ_h,
            final_delta=delta_h,
        )
    )

    # 3) Looped Transformer (Learned PonderNet Halting)
    torch.manual_seed(42)
    loop_p = AdaptiveLoopedTransformer(
        latent_dim=actual_dim, num_heads=4, ffn_mult=2, max_loops=max_loops
    )
    opt_p = torch.optim.Adam(loop_p.parameters(), lr=5e-3)
    for _ in range(steps):
        opt_p.zero_grad()
        loss_p, _, _ = loop_p.pondernet_loss(tr_x, tr_y, max_loops=max_loops)
        loss_p.backward()  # type: ignore[no-untyped-call]
        opt_p.step()
    clean_p, k_clean_p, delta_p = _eval_looped_model(
        loop_p, ev_x, ev_y, halting_mode="pondernet", gate_drive=0.45
    )
    occ_p, k_occ_p, _ = _eval_looped_model(
        loop_p, ev_occ, ev_y, halting_mode="pondernet", gate_drive=0.80
    )
    results.append(
        AblationModelResult(
            name="Looped (PonderNet)",
            params=count_parameters(loop_p),
            clean_loss=clean_p,
            occluded_loss=occ_p,
            mean_clean_loops=k_clean_p,
            mean_occluded_loops=k_occ_p,
            final_delta=delta_p,
        )
    )

    return AblationReport(
        source=source,
        num_transitions=int(z_prev.shape[0]),
        latent_dim=actual_dim,
        models=results,
    )


class SessionSummary(BaseModel):
    path: str
    ticks: int
    mean_surprise: float
    mean_loops: float
    mean_active_slots: float
    unique_labels: list[str]


class LongitudinalReport(BaseModel):
    sessions: list[SessionSummary]
    habituation_delta: float

    def to_markdown(self) -> str:
        lines = [
            "# Longitudinal Multi-Day Habituation & Recall Report",
            "",
            "| Session | Ticks | Mean Surprise | Mean K | Mean Active Slots | Recalled Labels |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
        for s in self.sessions:
            lbls = ", ".join(s.unique_labels) if s.unique_labels else "—"
            lines.append(
                f"| `{s.path}` | `{s.ticks}` | `{s.mean_surprise:.3f}` | "
                f"`{s.mean_loops:.2f}` | `{s.mean_active_slots:.1f}` | {lbls} |"
            )
        lines.append("")
        lines.append(
            f"Habituation delta (last − first mean surprise): `{self.habituation_delta:+.3f}`"
        )
        return "\n".join(lines)


def summarize_sessions(paths: list[Path]) -> LongitudinalReport:
    summaries: list[SessionSummary] = []
    for p in paths:
        ticks = [
            val
            for _, kind, val in SessionReplayer(p).iter_typed()
            if kind == "cortex_tick" and isinstance(val, CortexTickOutput)
        ]
        if not ticks:
            summaries.append(
                SessionSummary(
                    path=p.name,
                    ticks=0,
                    mean_surprise=0.0,
                    mean_loops=0.0,
                    mean_active_slots=0.0,
                    unique_labels=[],
                )
            )
            continue
        labels = sorted({t.recalled_label for t in ticks if t.recalled_label})
        summaries.append(
            SessionSummary(
                path=p.name,
                ticks=len(ticks),
                mean_surprise=float(np.mean([t.surprise_norm for t in ticks])),
                mean_loops=float(np.mean([t.loop_depth for t in ticks])),
                mean_active_slots=float(np.mean([t.active_slots for t in ticks])),
                unique_labels=labels,
            )
        )
    delta = summaries[-1].mean_surprise - summaries[0].mean_surprise if len(summaries) >= 2 else 0.0
    return LongitudinalReport(sessions=summaries, habituation_delta=delta)
