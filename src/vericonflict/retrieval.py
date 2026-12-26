"""Hybrid retrieval: FTS5 BM25 and dense cosine search joined by reciprocal rank fusion."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .db import Database
from .textutil import content_tokens, is_number, tokens


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    doc_id: str
    doc_hash: str
    title: str
    subject: str | None
    text: str
    dense_score: float
    rrf_score: float


class Embedder(Protocol):
    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        """Return L2-normalised float32 vectors, one row per text."""
        ...


class HashEmbedder:
    """Deterministic hashed bag of words. Numbers get low weight, as in real embedders."""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in sorted(content_tokens(text)):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                sign = 1.0 if value & 1 else -1.0
                out[row, (value >> 1) % self._dim] += sign * (0.4 if is_number(token) else 1.0)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return np.asarray(out / np.where(norms == 0, 1, norms), dtype=np.float32)


class BGEEmbedder:
    """BGE v1.5: CLS pooling, L2 normalisation, and an instruction prefix on queries only."""

    _PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str, batch_size: int = 64) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        from .hf import torch_device

        self._torch, self._device, self._batch_size = torch, torch_device(), batch_size
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name, dtype=torch.float32)
        self._model = self._model.to(self._device).eval()

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._model.config.hidden_size), dtype=np.float32)
        inputs = [self._PREFIX + t if query else t for t in texts]
        rows = []
        for start in range(0, len(inputs), self._batch_size):
            encoded = self._tokenizer(
                inputs[start : start + self._batch_size],
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self._device)
            with self._torch.inference_mode():
                cls = self._model(**encoded).last_hidden_state[:, 0]
            rows.append(self._torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy())
        return np.concatenate(rows).astype(np.float32)


def fts_query(text: str) -> str:
    """Quote every term, so user input can never be read as FTS5 query syntax."""
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens(text)))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, db: Database, embedder: Embedder, rrf_k: int = 60) -> None:
        self._db, self._embedder, self._rrf_k = db, embedder, rrf_k
        self._lock = threading.Lock()
        self._cache: tuple[int, np.ndarray, np.ndarray] | None = None

    def _matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings of active chunks, reloaded after any committed write."""
        with self._lock:
            version = self._db.corpus_version  # read first: a later commit only causes a reload
            if self._cache is None or self._cache[0] != version:
                with self._db.read() as conn:
                    rows = conn.execute(
                        "SELECT chunk_id, embedding FROM chunks WHERE state = 'active'"
                        " ORDER BY chunk_id"
                    ).fetchall()
                ids = np.array([r["chunk_id"] for r in rows], dtype=np.int64)
                vectors = (
                    np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                    if rows
                    else np.zeros((0, 0), dtype=np.float32)
                )
                self._cache = (version, ids, vectors)
            return self._cache[1], self._cache[2]

    def search(self, query: str, pool_size: int) -> list[RetrievedChunk]:
        """Top ``pool_size`` active chunks by fused rank."""
        ids, vectors = self._matrix()
        if not len(ids):
            return []
        scores = vectors @ self._embedder.embed([query], query=True)[0]
        dense_order = np.argsort(-scores, kind="stable")
        dense_ranking = [int(ids[i]) for i in dense_order[:pool_size]]
        dense_score = {int(c): float(s) for c, s in zip(ids, scores, strict=True)}

        match = fts_query(query)
        with self._db.read() as conn:
            bm25_ranking = (
                [
                    int(row["rowid"])
                    for row in conn.execute(
                        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?"
                        " ORDER BY bm25(chunks_fts), rowid LIMIT ?",
                        (match, pool_size),
                    )
                ]
                if match
                else []
            )
            fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], self._rrf_k)
            ranked = sorted(fused, key=lambda c: (-fused[c], c))[:pool_size]
            marks = ",".join("?" * len(ranked))
            # Re-check state here: the cached matrix may predate an erasure or a resolution.
            rows = {
                row["chunk_id"]: row
                for row in conn.execute(
                    "SELECT chunk_id, doc_id, doc_hash, title, subject, text FROM chunks"
                    " JOIN documents USING (doc_id) WHERE state = 'active'"
                    f" AND chunk_id IN ({marks})",
                    ranked,
                )
            }
        return [
            RetrievedChunk(**dict(rows[c]), dense_score=dense_score.get(c, 0.0), rrf_score=fused[c])
            for c in ranked
            if c in rows
        ]
