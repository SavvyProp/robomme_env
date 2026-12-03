"""Lightweight Episodic Lookup Bank (FAISS + SQLite, with NumPy fallback).

Stores Turn-0 (and verified recovery) visual embeddings + metadata:
  (entry_id, env_id, task_goal, physical_tag, working_script, policy_version, status)

Features:
  - Uses FAISS IndexFlatIP (cosine similarity on L2-normalized vectors) when `faiss` is installed,
    and falls back cleanly to exact NumPy matrix multiplication for small banks (<=10k entries).
  - Strictly enforces a cosine similarity threshold so unseen tasks never get bad-match poisoned.
  - Supports an episode-local `tried_ids` blocklist and `exclude_envs` filtering for unseen-task splits.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sqlite3
from typing import Any, Iterable

import numpy as np

try:
    import faiss  # type: ignore[import-untyped]

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    faiss = None


@dataclasses.dataclass
class RetrievalEntry:
    entry_id: str
    env_id: str
    task_goal: str
    working_script: str
    physical_tag: str = "turn0"
    policy_version: str = "phase1_sft"
    status: str = "verified"
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-8)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def pool_siglip_4x4(image_emb_4x4: np.ndarray) -> np.ndarray:
    """Mean-pool RoboMME's cached `(v, 16, 2048)` or `(16, 2048)` SigLIP tokens into a 1D vector."""
    arr = np.asarray(image_emb_4x4, dtype=np.float32)
    while arr.ndim > 1:
        arr = arr.mean(axis=0)
    return l2_normalize(arr)


def compute_fast_rgb_descriptor(image: np.ndarray, grid: int = 8) -> np.ndarray:
    """Zero-GPU fallback visual descriptor when no SigLIP embedding is passed at eval time."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    gh, gw = max(1, h // grid), max(1, w // grid)
    cropped = arr[: gh * grid, : gw * grid]
    pooled = cropped.reshape(grid, gh, grid, gw, -1).mean(axis=(1, 3)).reshape(-1)
    return l2_normalize(pooled)


class EpisodicRetriever:
    """Hybrid vector (FAISS / NumPy) + SQLite metadata retrieval bank."""

    def __init__(self, store_dir: str | pathlib.Path, dim: int | None = None) -> None:
        self.store_dir = pathlib.Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "metadata.sqlite"
        self.vec_path = self.store_dir / "embeddings.npy"
        self.faiss_path = self.store_dir / "index.faiss"

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_db()

        self._dim: int | None = dim
        self._embeddings: np.ndarray | None = None
        self._index: Any = None
        self._load_vectors()

    def _init_db(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                row_idx INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_id TEXT UNIQUE NOT NULL,
                env_id TEXT NOT NULL,
                task_goal TEXT NOT NULL,
                physical_tag TEXT NOT NULL,
                working_script TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                status TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _load_vectors(self) -> None:
        if self.vec_path.exists():
            self._embeddings = np.load(self.vec_path).astype(np.float32)
            if self._embeddings.ndim == 2 and len(self._embeddings) > 0:
                self._dim = self._embeddings.shape[1]
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        if not HAS_FAISS or self._embeddings is None or len(self._embeddings) == 0:
            self._index = None
            return
        idx = faiss.IndexFlatIP(self._embeddings.shape[1])
        idx.add(np.ascontiguousarray(self._embeddings, dtype=np.float32))
        self._index = idx

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()
        return int(row[0]) if row else 0

    def add(self, entry: RetrievalEntry, embedding: np.ndarray) -> None:
        vec = l2_normalize(embedding).reshape(1, -1)
        if self._dim is None:
            self._dim = vec.shape[1]
        elif vec.shape[1] != self._dim:
            raise ValueError(f"Embedding dim mismatch: expected {self._dim}, got {vec.shape[1]}")

        self._conn.execute(
            """
            INSERT OR REPLACE INTO entries
                (entry_id, env_id, task_goal, physical_tag, working_script, policy_version, status, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.entry_id,
                entry.env_id,
                entry.task_goal,
                entry.physical_tag,
                entry.working_script,
                entry.policy_version,
                entry.status,
                json.dumps(entry.metadata, ensure_ascii=False),
            ),
        )
        self._conn.commit()

        if self._embeddings is None or len(self._embeddings) == 0:
            self._embeddings = vec
        else:
            self._embeddings = np.concatenate([self._embeddings, vec], axis=0)
        self._rebuild_index()

    def save(self) -> None:
        if self._embeddings is not None:
            np.save(self.vec_path, self._embeddings)
        if HAS_FAISS and self._index is not None:
            faiss.write_index(self._index, str(self.faiss_path))
        self._conn.commit()

    def query(
        self,
        embedding: np.ndarray,
        *,
        top_k: int = 3,
        min_similarity: float = 0.80,
        physical_tag: str | None = None,
        tried_ids: Iterable[str] | None = None,
        exclude_envs: Iterable[str] | None = None,
        only_verified: bool = True,
    ) -> list[dict[str, Any]]:
        """Return top-K similar entries passing cosine threshold, tag, blocklist, and split filters."""
        if self._embeddings is None or len(self._embeddings) == 0:
            return []

        q = l2_normalize(embedding).reshape(1, -1)
        if q.shape[1] != self._embeddings.shape[1]:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {self._embeddings.shape[1]}")

        blocked = set(tried_ids or ())
        excluded = set(exclude_envs or ())

        n = len(self._embeddings)
        search_k = min(n, max(top_k * 8, 32))

        if HAS_FAISS and self._index is not None:
            scores, indices = self._index.search(np.ascontiguousarray(q, dtype=np.float32), search_k)
            cand_pairs = list(zip(scores[0].tolist(), indices[0].tolist()))
        else:
            sims = (self._embeddings @ q.T).reshape(-1)
            order = np.argsort(-sims)[:search_k]
            cand_pairs = [(float(sims[i]), int(i)) for i in order]

        rows = self._conn.execute("SELECT * FROM entries ORDER BY row_idx ASC").fetchall()
        results: list[dict[str, Any]] = []
        for sim, idx in cand_pairs:
            if idx < 0 or idx >= len(rows) or sim < min_similarity:
                continue
            row = rows[idx]
            if only_verified and row["status"] != "verified":
                continue
            if physical_tag is not None and row["physical_tag"] != physical_tag:
                continue
            if row["entry_id"] in blocked:
                continue
            if row["env_id"] in excluded:
                continue
            results.append(
                {
                    "entry_id": row["entry_id"],
                    "env_id": row["env_id"],
                    "task_goal": row["task_goal"],
                    "physical_tag": row["physical_tag"],
                    "working_script": row["working_script"],
                    "policy_version": row["policy_version"],
                    "status": row["status"],
                    "similarity": float(sim),
                    "metadata": json.loads(row["metadata_json"]),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def mark_policy_outdated(self, new_policy_version: str) -> int:
        """Mark older negative/override entries unverified upon adopting a new System 1 checkpoint."""
        cur = self._conn.execute(
            "UPDATE entries SET status = 'unverified' WHERE policy_version != ? AND physical_tag != 'turn0'",
            (new_policy_version,),
        )
        self._conn.commit()
        return cur.rowcount

    def close(self) -> None:
        self._conn.close()
