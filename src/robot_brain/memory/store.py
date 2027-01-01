"""SQLite + in-memory NumPy vector store for hippocampal episodes and semantic prototypes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from robot_brain.schemas.memory import ConceptPrototype, Episode


def _to_blob(vec: list[float] | None) -> bytes | None:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def _from_blob(blob: bytes | None) -> list[float] | None:
    if blob is None:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    return [float(x) for x in arr.tolist()]


def _unit_np(vec: list[float]) -> NDArray[np.float32]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-8 else arr


class SQLiteMemoryStore:
    """Single-file WAL SQLite persistence paired with a fast vectorized NumPy recall cache."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

        self._episodes: dict[str, Episode] = {}
        self._ep_ids: list[str] = []
        self._ep_mat: NDArray[np.float32] | None = None

        self._prototypes: dict[str, ConceptPrototype] = {}
        self._proto_ids: list[str] = []
        self._proto_mat: NDArray[np.float32] | None = None
        self._reload_caches()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                ts_ms INTEGER NOT NULL,
                unified_vec BLOB NOT NULL,
                vision_vec BLOB,
                audio_vec BLOB,
                action_kind TEXT NOT NULL,
                next_unified_vec BLOB,
                surprise REAL NOT NULL,
                dopamine REAL NOT NULL,
                startle REAL NOT NULL,
                salience REAL NOT NULL,
                label TEXT,
                text_summary TEXT,
                consolidated INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts_ms DESC);
            CREATE INDEX IF NOT EXISTS idx_episodes_consolidated ON episodes(consolidated);

            CREATE TABLE IF NOT EXISTS prototypes (
                prototype_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                modality TEXT NOT NULL,
                centroid_vec BLOB NOT NULL,
                observation_count INTEGER NOT NULL,
                created_ms INTEGER NOT NULL,
                updated_ms INTEGER NOT NULL,
                confidence REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_prototypes_label ON prototypes(label);
            """
        )
        self._conn.commit()

    def _reload_caches(self) -> None:
        self._episodes.clear()
        self._ep_ids.clear()
        ep_vecs: list[NDArray[np.float32]] = []
        for row in self._conn.execute("SELECT * FROM episodes ORDER BY ts_ms ASC"):
            u = _from_blob(row["unified_vec"])
            assert u is not None
            ep = Episode(
                episode_id=row["episode_id"],
                ts_ms=row["ts_ms"],
                unified_vec=u,
                vision_vec=_from_blob(row["vision_vec"]),
                audio_vec=_from_blob(row["audio_vec"]),
                action_kind=row["action_kind"],
                next_unified_vec=_from_blob(row["next_unified_vec"]),
                surprise=row["surprise"],
                dopamine=row["dopamine"],
                startle=row["startle"],
                salience=row["salience"],
                label=row["label"],
                text_summary=row["text_summary"],
                consolidated=bool(row["consolidated"]),
            )
            self._episodes[ep.episode_id] = ep
            self._ep_ids.append(ep.episode_id)
            ep_vecs.append(_unit_np(ep.unified_vec))
        self._ep_mat = np.vstack(ep_vecs) if ep_vecs else None

        self._prototypes.clear()
        self._proto_ids.clear()
        proto_vecs: list[NDArray[np.float32]] = []
        for row in self._conn.execute("SELECT * FROM prototypes ORDER BY updated_ms ASC"):
            c = _from_blob(row["centroid_vec"])
            assert c is not None
            proto = ConceptPrototype(
                prototype_id=row["prototype_id"],
                label=row["label"],
                modality=row["modality"],
                centroid_vec=c,
                observation_count=row["observation_count"],
                created_ms=row["created_ms"],
                updated_ms=row["updated_ms"],
                confidence=row["confidence"],
            )
            self._prototypes[proto.prototype_id] = proto
            self._proto_ids.append(proto.prototype_id)
            proto_vecs.append(_unit_np(proto.centroid_vec))
        self._proto_mat = np.vstack(proto_vecs) if proto_vecs else None

    @property
    def episode_count(self) -> int:
        return len(self._ep_ids)

    @property
    def prototype_count(self) -> int:
        return len(self._proto_ids)

    def add_episode(self, ep: Episode) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO episodes (
                episode_id, ts_ms, unified_vec, vision_vec, audio_vec, action_kind,
                next_unified_vec, surprise, dopamine, startle, salience, label,
                text_summary, consolidated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ep.episode_id,
                ep.ts_ms,
                _to_blob(ep.unified_vec),
                _to_blob(ep.vision_vec),
                _to_blob(ep.audio_vec),
                ep.action_kind,
                _to_blob(ep.next_unified_vec),
                ep.surprise,
                ep.dopamine,
                ep.startle,
                ep.salience,
                ep.label,
                ep.text_summary,
                int(ep.consolidated),
            ),
        )
        self._conn.commit()
        ep_copy = ep.model_copy(deep=True)
        is_new = ep.episode_id not in self._episodes
        self._episodes[ep.episode_id] = ep_copy
        vec = _unit_np(ep.unified_vec)[None, :]
        if is_new:
            self._ep_ids.append(ep.episode_id)
            self._ep_mat = vec if self._ep_mat is None else np.vstack([self._ep_mat, vec])
        else:
            idx = self._ep_ids.index(ep.episode_id)
            assert self._ep_mat is not None
            self._ep_mat[idx] = vec[0]

    def update_next_vec(self, episode_id: str, next_unified_vec: list[float]) -> None:
        ep = self._episodes.get(episode_id)
        if ep is None:
            return
        ep.next_unified_vec = next_unified_vec
        self._conn.execute(
            "UPDATE episodes SET next_unified_vec = ? WHERE episode_id = ?",
            (_to_blob(next_unified_vec), episode_id),
        )
        self._conn.commit()

    def upsert_prototype(self, proto: ConceptPrototype) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO prototypes (
                prototype_id, label, modality, centroid_vec, observation_count,
                created_ms, updated_ms, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proto.prototype_id,
                proto.label,
                proto.modality,
                _to_blob(proto.centroid_vec),
                proto.observation_count,
                proto.created_ms,
                proto.updated_ms,
                proto.confidence,
            ),
        )
        self._conn.commit()
        is_new = proto.prototype_id not in self._prototypes
        self._prototypes[proto.prototype_id] = proto
        vec = _unit_np(proto.centroid_vec)[None, :]
        if is_new:
            self._proto_ids.append(proto.prototype_id)
            self._proto_mat = vec if self._proto_mat is None else np.vstack([self._proto_mat, vec])
        else:
            idx = self._proto_ids.index(proto.prototype_id)
            assert self._proto_mat is not None
            self._proto_mat[idx] = vec[0]

    def find_prototype_by_label(self, label: str) -> ConceptPrototype | None:
        target = label.strip().lower()
        for proto in self._prototypes.values():
            if proto.label.strip().lower() == target:
                return proto
        return None

    def all_episodes(self) -> list[Episode]:
        return [self._episodes[eid] for eid in self._ep_ids]

    def all_prototypes(self) -> list[ConceptPrototype]:
        return [self._prototypes[pid] for pid in self._proto_ids]

    def search_prototypes(
        self, query_vec: list[float], top_k: int = 3
    ) -> list[tuple[ConceptPrototype, float]]:
        if self._proto_mat is None or not self._proto_ids:
            return []
        q = _unit_np(query_vec)
        if q.shape[0] != self._proto_mat.shape[1]:
            return []
        sims = self._proto_mat @ q
        k = min(top_k, len(self._proto_ids))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self._prototypes[self._proto_ids[int(i)]], float(sims[int(i)])) for i in idx]

    def search_episodes(
        self, query_vec: list[float], top_k: int = 5
    ) -> list[tuple[Episode, float]]:
        if self._ep_mat is None or not self._ep_ids:
            return []
        q = _unit_np(query_vec)
        if q.shape[0] != self._ep_mat.shape[1]:
            return []
        sims = self._ep_mat @ q
        k = min(top_k, len(self._ep_ids))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self._episodes[self._ep_ids[int(i)]], float(sims[int(i)])) for i in idx]

    def mark_consolidated(self, episode_ids: list[str]) -> None:
        if not episode_ids:
            return
        self._conn.executemany(
            "UPDATE episodes SET consolidated = 1 WHERE episode_id = ?",
            [(eid,) for eid in episode_ids],
        )
        self._conn.commit()
        for eid in episode_ids:
            if eid in self._episodes:
                self._episodes[eid].consolidated = True

    def delete_episodes(self, episode_ids: list[str]) -> None:
        if not episode_ids:
            return
        self._conn.executemany(
            "DELETE FROM episodes WHERE episode_id = ?", [(eid,) for eid in episode_ids]
        )
        self._conn.commit()
        self._reload_caches()

    def close(self) -> None:
        self._conn.close()
