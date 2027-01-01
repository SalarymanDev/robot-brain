"""Loop 1 Hippocampus: selective episodic encoding, one-shot concept teaching & recall."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from robot_brain.memory.store import SQLiteMemoryStore
from robot_brain.schemas.memory import (
    ConceptPrototype,
    Episode,
    MemoryRecallResult,
    RecalledItem,
)


def _unit_list(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return [float(x) for x in arr.tolist()]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.shape != vb.shape:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-8 else 0.0


class Hippocampus:
    """Fast non-parametric multimodal memory with zero-backprop one-shot recall."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        write_surprise_threshold: float = 0.45,
        min_novelty_distance: float = 0.12,
        seed: int = 42,
    ) -> None:
        self.store = SQLiteMemoryStore(db_path)
        self.write_surprise_threshold = write_surprise_threshold
        self.min_novelty_distance = min_novelty_distance
        self._rng = np.random.default_rng(seed)
        self._last_episode_id: str | None = None
        self._last_written_vec: list[float] | None = None

    def close(self) -> None:
        self.store.close()

    def maybe_encode(
        self,
        unified_vec: list[float],
        *,
        ts_ms: int | None = None,
        vision_vec: list[float] | None = None,
        audio_vec: list[float] | None = None,
        action_kind: str = "idle",
        surprise: float = 0.0,
        dopamine: float = 0.0,
        startle: float = 0.0,
        label: str | None = None,
        text_summary: str | None = None,
        force: bool = False,
    ) -> Episode | None:
        """Selectively encode a novel or salient experience, linking transition tuples."""
        stamp = int(time.time() * 1000) if ts_ms is None else ts_ms
        u_vec = _unit_list(unified_vec)

        # Backfill next_unified_vec on the previous episode for Loop 3 world-model replay.
        if self._last_episode_id is not None:
            self.store.update_next_vec(self._last_episode_id, u_vec)

        # Deduplicate against the immediately preceding stored episode unless explicitly labeled.
        if (
            not force
            and label is None
            and self._last_written_vec is not None
            and (1.0 - _cosine_sim(u_vec, self._last_written_vec)) < self.min_novelty_distance
        ):
            return None

        should_write = (
            force
            or label is not None
            or surprise >= self.write_surprise_threshold
            or abs(dopamine) >= 0.45
            or startle >= 0.50
            or self._last_written_vec is None
        )
        if not should_write:
            return None

        salience = float(
            min(
                1.0,
                max(
                    0.2,
                    0.5 * surprise + 0.3 * abs(dopamine) + 0.2 * startle + (0.3 if label else 0.0),
                ),
            )
        )
        ep = Episode(
            episode_id=f"ep-{uuid.uuid4().hex[:12]}",
            ts_ms=stamp,
            unified_vec=u_vec,
            vision_vec=_unit_list(vision_vec) if vision_vec is not None else None,
            audio_vec=_unit_list(audio_vec) if audio_vec is not None else None,
            action_kind=action_kind,
            surprise=max(0.0, min(1.0, surprise)),
            dopamine=max(-1.0, min(1.0, dopamine)),
            startle=max(0.0, min(1.0, startle)),
            salience=salience,
            label=label,
            text_summary=text_summary,
            consolidated=False,
        )
        self.store.add_episode(ep)
        self._last_episode_id = ep.episode_id
        self._last_written_vec = u_vec
        return ep

    def teach_concept(
        self,
        label: str,
        unified_vec: list[float],
        *,
        vision_vec: list[float] | None = None,
        audio_vec: list[float] | None = None,
        ts_ms: int | None = None,
    ) -> ConceptPrototype:
        """One-shot concept learning: creates or refines a named prototype centroid."""
        stamp = int(time.time() * 1000) if ts_ms is None else ts_ms
        vec = _unit_list(unified_vec)
        existing = self.store.find_prototype_by_label(label)
        if existing is None:
            proto = ConceptPrototype(
                prototype_id=f"proto-{uuid.uuid4().hex[:10]}",
                label=label.strip(),
                modality="unified",
                centroid_vec=vec,
                observation_count=1,
                created_ms=stamp,
                updated_ms=stamp,
                confidence=1.0,
            )
        else:
            n = existing.observation_count
            old = np.asarray(existing.centroid_vec, dtype=np.float32)
            new = np.asarray(vec, dtype=np.float32)
            centroid = (old * n + new) / float(n + 1)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-8:
                centroid = centroid / norm
            proto = existing.model_copy(
                update={
                    "centroid_vec": [float(x) for x in centroid.tolist()],
                    "observation_count": n + 1,
                    "updated_ms": stamp,
                    "confidence": min(1.0, 0.75 + 0.05 * (n + 1)),
                }
            )
        self.store.upsert_prototype(proto)
        self.maybe_encode(
            vec,
            ts_ms=stamp,
            vision_vec=vision_vec,
            audio_vec=audio_vec,
            surprise=0.8,
            label=proto.label,
            text_summary=f"taught concept: {proto.label}",
            force=True,
        )
        return proto

    def recall(
        self,
        query_vec: list[float],
        *,
        top_k: int = 3,
        min_similarity: float = 0.55,
        now_ms: int | None = None,
    ) -> MemoryRecallResult:
        """Fast millisecond top-k recall over prototypes + episodes."""
        now = int(time.time() * 1000) if now_ms is None else now_ms
        candidates: list[RecalledItem] = []

        for proto, sim in self.store.search_prototypes(query_vec, top_k=top_k):
            if sim >= min_similarity:
                score = sim * (0.95 + 0.1 * proto.confidence)
                candidates.append(
                    RecalledItem(
                        source="prototype",
                        item_id=proto.prototype_id,
                        similarity=max(-1.0, min(1.0, sim)),
                        score=score,
                        label=proto.label,
                        vector=proto.centroid_vec,
                        text_summary=f"concept:{proto.label}",
                    )
                )

        for ep, sim in self.store.search_episodes(query_vec, top_k=top_k * 2):
            if sim >= min_similarity:
                age_hours = max(0.0, (now - ep.ts_ms) / 3_600_000.0)
                recency = 1.0 / (1.0 + 0.05 * age_hours)
                score = sim * (0.85 + 0.10 * ep.salience + 0.05 * recency)
                candidates.append(
                    RecalledItem(
                        source="episode",
                        item_id=ep.episode_id,
                        similarity=max(-1.0, min(1.0, sim)),
                        score=score,
                        label=ep.label,
                        vector=ep.unified_vec,
                        text_summary=ep.text_summary,
                    )
                )

        candidates.sort(key=lambda item: item.score, reverse=True)
        top = candidates[:top_k]
        top_label = next((c.label for c in top if c.label), None)
        return MemoryRecallResult(items=top, top_label=top_label)

    def sample_interleaved_replay(
        self,
        batch_size: int,
        *,
        recent_ratio: float = 0.5,
        require_transition: bool = True,
    ) -> list[Episode]:
        """Return a balanced mix of recent unconsolidated and older consolidated episodes."""
        all_eps = self.store.all_episodes()
        if require_transition:
            all_eps = [ep for ep in all_eps if ep.next_unified_vec is not None]
        if not all_eps:
            return []

        recent = [ep for ep in all_eps if not ep.consolidated]
        archived = [ep for ep in all_eps if ep.consolidated]

        want_recent = int(round(batch_size * recent_ratio))
        want_archived = batch_size - want_recent

        chosen: list[Episode] = []
        if recent and want_recent > 0:
            idxs = self._rng.choice(len(recent), size=min(want_recent, len(recent)), replace=False)
            chosen.extend(recent[int(i)] for i in idxs)
        if archived and want_archived > 0:
            idxs = self._rng.choice(
                len(archived), size=min(want_archived, len(archived)), replace=False
            )
            chosen.extend(archived[int(i)] for i in idxs)

        # Backfill remaining slots if one pool is smaller than requested.
        shortfall = batch_size - len(chosen)
        if shortfall > 0:
            chosen_ids = {ep.episode_id for ep in chosen}
            remaining = [ep for ep in all_eps if ep.episode_id not in chosen_ids]
            if remaining:
                idxs = self._rng.choice(
                    len(remaining), size=min(shortfall, len(remaining)), replace=False
                )
                chosen.extend(remaining[int(i)] for i in idxs)
        return chosen

    def consolidate_and_prune(
        self,
        *,
        similarity_threshold: float = 0.985,
        max_episodes: int = 5000,
    ) -> dict[str, int]:
        """Cluster redundant unconsolidated episodes, mark consolidated, and prune duplicates."""
        all_eps = self.store.all_episodes()
        unconsolidated = [ep for ep in all_eps if not ep.consolidated]
        to_delete: list[str] = []
        kept: list[Episode] = []
        prototypes_updated = 0

        for ep in unconsolidated:
            if ep.label:
                existing = self.store.find_prototype_by_label(ep.label)
                if existing is not None:
                    n = existing.observation_count
                    centroid = (
                        np.asarray(existing.centroid_vec, dtype=np.float32) * n
                        + np.asarray(ep.unified_vec, dtype=np.float32)
                    ) / float(n + 1)
                    norm = float(np.linalg.norm(centroid))
                    if norm > 1e-8:
                        centroid = centroid / norm
                    self.store.upsert_prototype(
                        existing.model_copy(
                            update={
                                "centroid_vec": [float(x) for x in centroid.tolist()],
                                "observation_count": n + 1,
                                "updated_ms": ep.ts_ms,
                            }
                        )
                    )
                    prototypes_updated += 1

            is_dup = any(
                _cosine_sim(ep.unified_vec, prev.unified_vec) >= similarity_threshold
                and ep.label == prev.label
                for prev in kept
            )
            if is_dup and ep.salience < 0.85:
                to_delete.append(ep.episode_id)
            else:
                kept.append(ep)

        self.store.mark_consolidated([ep.episode_id for ep in kept])
        if to_delete:
            self.store.delete_episodes(to_delete)

        # Enforce global storage cap by pruning lowest-salience oldest consolidated episodes.
        pruned_cap = 0
        if self.store.episode_count > max_episodes:
            survivors = sorted(
                self.store.all_episodes(), key=lambda e: (e.consolidated, -e.salience, -e.ts_ms)
            )
            overflow = self.store.episode_count - max_episodes
            drop_ids = [ep.episode_id for ep in survivors[-overflow:]]
            self.store.delete_episodes(drop_ids)
            pruned_cap = len(drop_ids)

        return {
            "consolidated": len(kept),
            "pruned_duplicates": len(to_delete),
            "pruned_cap": pruned_cap,
            "prototypes_updated": prototypes_updated,
        }
