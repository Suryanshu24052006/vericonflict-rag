"""Ingestion: chunking, cross-file conflict search, and human conflict resolution."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .config import Settings
from .conflict_model import NLIModel, conflict_scores
from .db import (
    Database,
    activate_if_settled,
    append_audit,
    salted_doc_hash,
    set_chunk_state,
    utcnow,
)
from .retrieval import Embedder
from .sanitize import strip_invisible
from .textutil import split_sentences


class Resolution(StrEnum):
    KEEP_NEW = "keep_new"
    KEEP_EXISTING = "keep_existing"
    KEEP_BOTH = "keep_both"
    DISMISS = "dismiss"  # false positive: same effect as keep_both, recorded separately


class EmptyDocumentError(ValueError):
    pass


class ErasedDuringIngestError(RuntimeError):
    pass


class UnknownConflictError(LookupError):
    pass


class AlreadyResolvedError(RuntimeError):
    pass


@dataclass(frozen=True)
class Conflict:
    conflict_id: str
    new_chunk_id: int
    old_chunk_id: int
    new_text: str
    old_text: str
    score: float
    similarity: float


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    chunk_ids: list[int]
    conflicts: list[Conflict]
    decision_id: str


def chunk_text(text: str, max_chars: int = 1000) -> list[str]:
    """Pack whole sentences into chunks of at most ``max_chars`` characters.

    A sentence longer than the limit is split at spaces, or mid-word if it has none.
    """
    pieces: list[str] = []
    for sentence in split_sentences(text):
        rest = sentence
        while len(rest) > max_chars:
            cut = rest.rfind(" ", 1, max_chars + 1)
            cut = cut if cut > 0 else max_chars
            pieces.append(rest[:cut].rstrip())
            rest = rest[cut:].lstrip()
        if rest:
            pieces.append(rest)
    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + 1 + len(piece) <= max_chars:
            chunks[-1] += " " + piece
        else:
            chunks.append(piece)
    return chunks


@dataclass(frozen=True)
class _Prepared:
    text: str
    vector: np.ndarray
    sentences: list[str]
    sentence_vectors: np.ndarray


class Ingestor:
    def __init__(self, db: Database, embedder: Embedder, nli: NLIModel, settings: Settings) -> None:
        self._db, self._embedder, self._nli, self._settings = db, embedder, nli, settings

    def ingest(
        self, *, text: str, title: str, principal_id: str, subject: str | None = None
    ) -> IngestResult:
        """Store a document. Chunks that contradict another file are held back as ``pending``.

        ``subject`` names what the document is about, such as a company. Documents with different
        subjects are not compared unless one mentions the other.

        Embedding runs in the caller's thread. The conflict search runs inside the write
        transaction: otherwise two contradictory uploads could each miss the other.
        """
        epoch = self._db.erasure_epoch(principal_id)
        clean = strip_invisible(text).strip()
        chunks = chunk_text(clean, self._settings.chunk_max_chars)
        if not chunks:
            raise EmptyDocumentError("document has no visible text")
        prepared = self._prepare(chunks)
        about = strip_invisible(subject).strip() or None if subject else None
        doc_id, doc_hash = uuid.uuid4().hex, salted_doc_hash(clean)

        def job(conn: sqlite3.Connection) -> IngestResult:
            if self._db.erasure_epoch(principal_id) != epoch:
                raise ErasedDuringIngestError("principal was erased while this upload was running")
            found = (
                self._find_conflicts(conn, prepared, about) if self._settings.conflict_check else {}
            )
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, principal_id, strip_invisible(title), about, doc_hash, utcnow()),
            )
            chunk_ids: list[int] = []
            conflicts: list[Conflict] = []
            for ord_, item in enumerate(prepared):
                cursor = conn.execute(
                    "INSERT INTO chunks (doc_id, ord, text, embedding, state)"
                    " VALUES (?, ?, ?, ?, 'pending')",
                    (doc_id, ord_, item.text, item.vector.tobytes()),
                )
                chunk_id = int(cursor.lastrowid or 0)
                chunk_ids.append(chunk_id)
                for old_id, old_text, score, similarity in found.get(ord_, []):
                    conflict = Conflict(
                        uuid.uuid4().hex, chunk_id, old_id, item.text, old_text, score, similarity
                    )
                    conflicts.append(conflict)
                    conn.execute(
                        "INSERT INTO conflicts (conflict_id, new_chunk_id, old_chunk_id, score,"
                        " similarity, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (conflict.conflict_id, chunk_id, old_id, score, similarity, utcnow()),
                    )
                activate_if_settled(conn, chunk_id)
            decision_id = append_audit(
                conn,
                doc_hash=doc_hash,
                verdict="ingested_with_conflicts" if conflicts else "ingested",
                policy_version=self._settings.policy_version,
            )
            return IngestResult(doc_id, chunk_ids, conflicts, decision_id)

        return self._db.write(job)

    def _prepare(self, chunks: Sequence[str]) -> list[_Prepared]:
        vectors = self._embedder.embed(chunks)
        per_chunk = [split_sentences(c) for c in chunks]
        flat = self._embedder.embed([s for group in per_chunk for s in group])
        prepared, start = [], 0
        for text, vector, group in zip(chunks, vectors, per_chunk, strict=True):
            prepared.append(_Prepared(text, vector, group, flat[start : start + len(group)]))
            start += len(group)
        return prepared

    def _find_conflicts(
        self, conn: sqlite3.Connection, prepared: Sequence[_Prepared], subject: str | None
    ) -> dict[int, list[tuple[int, str, float, float]]]:
        """Return ``{new_ord: [(old_chunk_id, old_text, score, similarity)]}``.

        Every stored chunk belongs to another file, because this document is not inserted yet.
        Pending chunks are searched too, so a third revision also conflicts with a queued second.
        """
        rows = conn.execute(
            "SELECT chunk_id, text, embedding, subject FROM chunks JOIN documents USING (doc_id)"
            " WHERE state IN ('active', 'pending')"
            " ORDER BY chunk_id"
        ).fetchall()
        if not rows:
            return {}
        matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        sentence_cache: dict[int, tuple[list[str], np.ndarray]] = {}
        candidates: list[tuple[int, int, float]] = []  # (new_ord, row index, similarity)
        pairs: list[tuple[str, str]] = []
        for ord_, item in enumerate(prepared):
            chunk_similarity = matrix @ item.vector
            for index in np.argsort(-chunk_similarity, kind="stable")[: self._settings.nn_k]:
                i = int(index)
                if i not in sentence_cache:
                    group = split_sentences(rows[i]["text"])
                    sentence_cache[i] = (group, self._embedder.embed(group))
                old_sentences, old_vectors = sentence_cache[i]
                similarity = item.sentence_vectors @ old_vectors.T
                # Judge aligned sentences, not whole chunks: NLI models are trained on single
                # claims, and one disputed figure is easily lost in a long passage.
                for s, best in enumerate(similarity.argmax(axis=1)):
                    value = float(similarity[s, best])
                    if value >= self._settings.tau_s:
                        candidates.append((ord_, i, value))
                        pairs.append((old_sentences[int(best)], item.sentences[s]))
        best_pair: dict[tuple[int, int], tuple[float, float]] = {}
        subjects = [(rows[i]["subject"], subject) for _, i, _ in candidates]
        scores = conflict_scores(self._nli, pairs, subjects)
        for (ord_, i, value), score in zip(candidates, scores, strict=True):
            if score >= self._settings.tau_c:
                best_pair[ord_, i] = max(best_pair.get((ord_, i), (0.0, 0.0)), (score, value))
        found: dict[int, list[tuple[int, str, float, float]]] = {}
        for (ord_, i), (score, value) in best_pair.items():
            found.setdefault(ord_, []).append((rows[i]["chunk_id"], rows[i]["text"], score, value))
        return found

    def open_conflicts(self) -> list[Conflict]:
        with self._db.read() as conn:
            rows = conn.execute(
                "SELECT conflict_id, new_chunk_id, old_chunk_id, n.text AS new_text,"
                " o.text AS old_text, score, similarity FROM conflicts"
                " JOIN chunks n ON n.chunk_id = new_chunk_id"
                " JOIN chunks o ON o.chunk_id = old_chunk_id"
                " WHERE resolution IS NULL ORDER BY conflicts.created_at, conflict_id"
            ).fetchall()
        return [Conflict(**dict(row)) for row in rows]

    def resolve(self, conflict_id: str, resolution: Resolution) -> str:
        """Apply a human decision and return its audit id."""

        def job(conn: sqlite3.Connection) -> str:
            row = conn.execute(
                "SELECT new_chunk_id, old_chunk_id, resolution, doc_hash FROM conflicts"
                " JOIN chunks ON chunk_id = new_chunk_id JOIN documents USING (doc_id)"
                " WHERE conflict_id = ?",
                (conflict_id,),
            ).fetchone()
            if row is None:
                raise UnknownConflictError(conflict_id)
            if row["resolution"] is not None:
                raise AlreadyResolvedError(conflict_id)
            conn.execute(
                "UPDATE conflicts SET resolution = ?, resolved_at = ? WHERE conflict_id = ?",
                (resolution.value, utcnow(), conflict_id),
            )
            if resolution is Resolution.KEEP_EXISTING:
                self._retire(conn, row["new_chunk_id"], "rejected")
            elif resolution is Resolution.KEEP_NEW:
                self._retire(conn, row["old_chunk_id"], "superseded")
            activate_if_settled(conn, row["new_chunk_id"])
            return append_audit(
                conn,
                doc_hash=row["doc_hash"],
                verdict=resolution.value,
                policy_version=self._settings.policy_version,
            )

        return self._db.write(job)

    @staticmethod
    def _retire(conn: sqlite3.Connection, chunk_id: int, state: str) -> None:
        """Take a chunk out of service, closing the other disputes it was part of."""
        set_chunk_state(conn, chunk_id, state)
        waiting = conn.execute(
            "UPDATE conflicts SET resolution = 'auto_closed', resolved_at = ?"
            " WHERE resolution IS NULL AND ? IN (new_chunk_id, old_chunk_id)"
            " RETURNING new_chunk_id",
            (utcnow(), chunk_id),
        ).fetchall()
        for row in waiting:
            activate_if_settled(conn, row["new_chunk_id"])
