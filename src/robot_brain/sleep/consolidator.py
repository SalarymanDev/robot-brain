"""Loop 3 Offline Sleep Consolidation: 50/50 interleaved replay, training & pruning."""

from __future__ import annotations

import copy
import random
import threading
from collections.abc import Callable
from pathlib import Path

import torch
from pydantic import BaseModel

from robot_brain.cortex.frontal import FrontalCortex
from robot_brain.cortex.predictor import action_kind_to_index
from robot_brain.memory.hippocampus import Hippocampus
from robot_brain.schemas.memory import Episode
from robot_brain.sleep.checkpoint import CheckpointManager


class SleepCycleReport(BaseModel):
    """Structured metrics emitted after every sleep consolidation cycle."""

    steps_run: int
    interrupted: bool
    promoted: bool
    rolled_back: bool
    pre_golden_loss: float
    post_golden_loss: float
    pre_recent_loss: float
    post_recent_loss: float
    consolidated_episodes: int
    pruned_duplicates: int
    prototypes_updated: int


class SleepConsolidator:
    """Replays 50/50 new+old transitions to improve P_phi and F_theta without forgetting."""

    def __init__(
        self,
        cortex: FrontalCortex,
        hippocampus: Hippocampus,
        *,
        checkpoint_dir: Path | str,
        recent_ratio: float = 0.5,
        max_regression_ratio: float = 1.10,
        predictor_lr: float = 5e-3,
        loop_lr: float = 1e-3,
        anchor_lambda: float = 1e-2,
        use_pondernet: bool = True,
        seed: int = 42,
    ) -> None:
        self.cortex = cortex
        self.hippocampus = hippocampus
        self.checkpoints = CheckpointManager(checkpoint_dir)
        self.recent_ratio = recent_ratio
        self.max_regression_ratio = max_regression_ratio
        self.predictor_lr = predictor_lr
        self.loop_lr = loop_lr
        self.anchor_lambda = anchor_lambda
        self.use_pondernet = use_pondernet
        self._py_rng = random.Random(seed)

    def _to_tensors(
        self, episodes: list[Episode]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.cortex.device
        z_prev = torch.tensor([e.unified_vec for e in episodes], dtype=torch.float32, device=dev)
        z_next = torch.tensor(
            [e.next_unified_vec or e.unified_vec for e in episodes], dtype=torch.float32, device=dev
        )
        a_idx = torch.tensor(
            [action_kind_to_index(e.action_kind) for e in episodes], dtype=torch.long, device=dev
        )
        return z_prev, a_idx, z_next

    @torch.no_grad()
    def evaluate_predictor_loss(self, episodes: list[Episode]) -> float:
        if not episodes:
            return 0.0
        self.cortex.predictor.eval()
        z_prev, a_idx, z_next = self._to_tensors(episodes)
        return float(self.cortex.predictor.prediction_loss(z_prev, a_idx, z_next).item())

    def run_cycle(
        self,
        *,
        num_steps: int = 20,
        batch_size: int = 16,
        golden_eval_set: list[Episode] | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[float], None] | None = None,
        corrupt_after_train: bool = False,
    ) -> SleepCycleReport:
        """Execute Phases A (predictor), B (looped block), C (pruning) with safe rollback."""
        all_transitions = [
            e for e in self.hippocampus.store.all_episodes() if e.next_unified_vec is not None
        ]
        if not all_transitions:
            return SleepCycleReport(
                steps_run=0,
                interrupted=False,
                promoted=False,
                rolled_back=False,
                pre_golden_loss=0.0,
                post_golden_loss=0.0,
                pre_recent_loss=0.0,
                post_recent_loss=0.0,
                consolidated_episodes=0,
                pruned_duplicates=0,
                prototypes_updated=0,
            )

        recent_pool = [e for e in all_transitions if not e.consolidated]
        archived_pool = [e for e in all_transitions if e.consolidated]
        golden = (
            golden_eval_set
            if golden_eval_set is not None
            else (archived_pool[:32] if archived_pool else all_transitions[:32])
        )
        recent_eval = recent_pool[:32] if recent_pool else all_transitions[-32:]

        pre_state = self.cortex.state_dict()
        self.checkpoints.save(pre_state, tag="pre_sleep")
        pre_golden_loss = self.evaluate_predictor_loss(golden)
        pre_recent_loss = self.evaluate_predictor_loss(recent_eval)

        # Snapshot pre-sleep looped weights for gentle L2 anchoring against forgetting.
        anchor_loop_params = {
            name: p.detach().clone() for name, p in self.cortex.looped_block.named_parameters()
        }

        opt_pred = torch.optim.Adam(self.cortex.predictor.parameters(), lr=self.predictor_lr)
        opt_loop = torch.optim.Adam(self.cortex.looped_block.parameters(), lr=self.loop_lr)

        self.cortex.predictor.train()
        self.cortex.looped_block.train()

        steps_run = 0
        interrupted = False

        for step in range(num_steps):
            if stop_event is not None and stop_event.is_set():
                interrupted = True
                break

            batch = self.hippocampus.sample_interleaved_replay(
                batch_size=batch_size,
                recent_ratio=self.recent_ratio,
                require_transition=True,
            )
            if not batch:
                break

            z_prev, a_idx, z_next = self._to_tensors(batch)

            # Phase A: World-Model Predictor training
            opt_pred.zero_grad()
            loss_p = self.cortex.predictor.prediction_loss(z_prev, a_idx, z_next)
            loss_p.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(self.cortex.predictor.parameters(), 1.0)
            opt_pred.step()

            # Phase B: Looped Frontal Block replay (PonderNet learned halting or depth sampling)
            opt_loop.zero_grad()
            if self.use_pondernet:
                loss_l, _, _ = self.cortex.looped_block.pondernet_loss(z_prev, z_next)
            else:
                k_depth = self._py_rng.randint(1, self.cortex.config.max_loops)
                loss_l = self.cortex.looped_block.self_supervised_loss(
                    z_prev, z_next, num_loops=k_depth
                )
            if self.anchor_lambda > 0.0:
                anchor_pen = torch.tensor(0.0, device=self.cortex.device)
                for name, p in self.cortex.looped_block.named_parameters():
                    anchor_pen = anchor_pen + ((p - anchor_loop_params[name]) ** 2).mean()
                loss_l = loss_l + self.anchor_lambda * anchor_pen
            loss_l.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(self.cortex.looped_block.parameters(), 1.0)
            opt_loop.step()

            steps_run = step + 1
            if on_progress is not None:
                on_progress(steps_run / max(1, num_steps))

        if corrupt_after_train:
            with torch.no_grad():
                for p in self.cortex.predictor.parameters():
                    p.add_(torch.randn_like(p) * 5.0)

        self.cortex.predictor.eval()
        self.cortex.looped_block.eval()

        post_golden_loss = self.evaluate_predictor_loss(golden)
        post_recent_loss = self.evaluate_predictor_loss(recent_eval)

        # Validation gate: rollback automatically if golden retention regressed past budget.
        allowed = max(pre_golden_loss * self.max_regression_ratio, pre_golden_loss + 0.05)
        if post_golden_loss > allowed or post_golden_loss != post_golden_loss:
            self.cortex.load_state_dict(copy.deepcopy(pre_state))
            return SleepCycleReport(
                steps_run=steps_run,
                interrupted=interrupted,
                promoted=False,
                rolled_back=True,
                pre_golden_loss=pre_golden_loss,
                post_golden_loss=post_golden_loss,
                pre_recent_loss=pre_recent_loss,
                post_recent_loss=post_recent_loss,
                consolidated_episodes=0,
                pruned_duplicates=0,
                prototypes_updated=0,
            )

        # Phase C: Hippocampal consolidation & pruning (only if not interrupted early).
        prune_stats = (
            self.hippocampus.consolidate_and_prune()
            if not interrupted
            else {"consolidated": 0, "pruned_duplicates": 0, "prototypes_updated": 0}
        )
        self.checkpoints.save(self.cortex.state_dict(), tag="post_sleep")

        return SleepCycleReport(
            steps_run=steps_run,
            interrupted=interrupted,
            promoted=True,
            rolled_back=False,
            pre_golden_loss=pre_golden_loss,
            post_golden_loss=post_golden_loss,
            pre_recent_loss=pre_recent_loss,
            post_recent_loss=post_recent_loss,
            consolidated_episodes=prune_stats["consolidated"],
            pruned_duplicates=prune_stats["pruned_duplicates"],
            prototypes_updated=prune_stats["prototypes_updated"],
        )
