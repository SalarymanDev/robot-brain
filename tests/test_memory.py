"""Tests for Loop 1 Hippocampal episodic & prototype memory (Issue #6)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from robot_brain.memory import Hippocampus


def _rand_unit(rng: np.random.Generator, dim: int = 128) -> list[float]:
    v = rng.standard_normal(dim).astype(np.float32)
    v /= float(np.linalg.norm(v)) + 1e-8
    return [float(x) for x in v.tolist()]


def test_one_shot_concept_recall_and_persistence(tmp_path: Path) -> None:
    db = tmp_path / "hippo.sqlite"
    rng = np.random.default_rng(123)
    hippo = Hippocampus(db)

    concepts = {f"object_{i}": _rand_unit(rng, 128) for i in range(20)}
    for name, vec in concepts.items():
        hippo.teach_concept(name, vec, ts_ms=1000)

    # Reopen from disk to prove SQLite persistence
    hippo.close()
    hippo = Hippocampus(db)
    try:
        hits = 0
        for name, vec in concepts.items():
            noisy = np.asarray(vec, dtype=np.float32) + rng.normal(0.0, 0.04, size=128).astype(
                np.float32
            )
            noisy /= float(np.linalg.norm(noisy)) + 1e-8
            res = hippo.recall([float(x) for x in noisy.tolist()], top_k=3, min_similarity=0.55)
            if res.top_label == name:
                hits += 1
        assert hits / len(concepts) >= 0.95

        # Unrelated random query should not falsely match at high threshold
        unrelated = _rand_unit(rng, 128)
        res_u = hippo.recall(unrelated, top_k=3, min_similarity=0.65)
        assert res_u.top_label is None
    finally:
        hippo.close()


def test_deduplication_and_interleaved_replay_and_latency(tmp_path: Path) -> None:
    db = tmp_path / "hippo2.sqlite"
    rng = np.random.default_rng(456)
    hippo = Hippocampus(db, write_surprise_threshold=0.4, min_novelty_distance=0.12)
    try:
        static_vec = _rand_unit(rng, 64)
        written = 0
        for t in range(100):
            ep = hippo.maybe_encode(static_vec, ts_ms=t * 100, surprise=0.9)
            if ep is not None:
                written += 1
        assert written == 1

        # Add archived (old) episodes + recent unconsolidated episodes with transitions
        for i in range(20):
            hippo.maybe_encode(_rand_unit(rng, 64), ts_ms=20_000 + i, surprise=0.9, force=True)
        hippo.consolidate_and_prune()
        for i in range(20):
            hippo.maybe_encode(_rand_unit(rng, 64), ts_ms=40_000 + i, surprise=0.9, force=True)
        # Trigger final transition link
        hippo.maybe_encode(_rand_unit(rng, 64), ts_ms=50_000, surprise=0.9, force=True)

        batch = hippo.sample_interleaved_replay(batch_size=16, recent_ratio=0.5)
        assert len(batch) == 16
        recent_count = sum(1 for e in batch if not e.consolidated)
        archived_count = sum(1 for e in batch if e.consolidated)
        assert recent_count == 8 and archived_count == 8

        # Recall latency sanity check
        q = _rand_unit(rng, 64)
        t0 = time.perf_counter()
        hippo.recall(q, top_k=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 20.0
    finally:
        hippo.close()
