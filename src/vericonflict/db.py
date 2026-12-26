"""SQLite storage: WAL readers, one writer thread, and an append-only hash-chained audit log."""

from __future__ import annotations

import hashlib
import hmac
import queue
import secrets
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar, cast

T = TypeVar("T")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    principal_id TEXT NOT NULL,
    title        TEXT NOT NULL,
    subject      TEXT,
    doc_hash     TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_principal ON documents(principal_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord       INTEGER NOT NULL,
    text      TEXT NOT NULL,
    embedding BLOB NOT NULL,
    state     TEXT NOT NULL CHECK (state IN ('active', 'pending', 'superseded', 'rejected'))
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_state ON chunks(state);

CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id  TEXT PRIMARY KEY,
    new_chunk_id INTEGER NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    old_chunk_id INTEGER NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    score        REAL NOT NULL,
    similarity   REAL NOT NULL,
    resolution   TEXT CHECK (resolution IN
                 ('keep_new', 'keep_existing', 'keep_both', 'dismiss', 'auto_closed')),
    created_at   TEXT NOT NULL,
    resolved_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_conflicts_new ON conflicts(new_chunk_id);
CREATE INDEX IF NOT EXISTS idx_conflicts_old ON conflicts(old_chunk_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize = 'porter unicode61');

CREATE TABLE IF NOT EXISTS audit_log (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id    TEXT NOT NULL UNIQUE,
    doc_hash       TEXT NOT NULL,
    verdict        TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    timestamp      TEXT NOT NULL,
    prev_hash      TEXT NOT NULL,
    entry_hash     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tombstones (
    tombstone_id   TEXT PRIMARY KEY,
    docs_erased    INTEGER NOT NULL,
    chunks_erased  INTEGER NOT NULL,
    policy_version TEXT NOT NULL,
    erased_at      TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_min_retention BEFORE DELETE ON audit_log
WHEN julianday(OLD.timestamp) > julianday('now') - 365
BEGIN SELECT RAISE(ABORT, 'audit_log rows are retained for at least one year'); END;
"""

GENESIS = "0" * 64

# Free text could smuggle personal data into a log that outlives erasure, so verdicts are closed.
VERDICTS = frozenset(
    {
        "ingested",
        "ingested_with_conflicts",
        "keep_new",
        "keep_existing",
        "keep_both",
        "dismiss",
        "answered",
        "answered_with_warning",
        "abstained_no_evidence",
        "abstained_unsupported",
        "abstained_conflicting",
        "abstained_generator",
        "abstained_error",
        "erased",
    }
)


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def salted_doc_hash(text: str) -> str:
    """Hash a document with a one-time key that is never stored.

    A plain SHA-256 of a short personal record can be reversed by guessing. Discarding the key
    leaves an identifier that links audit rows to each other but cannot be tested against text.
    """
    return hmac.new(secrets.token_bytes(32), text.encode(), hashlib.sha256).hexdigest()


def combine_hashes(hashes: Sequence[str]) -> str:
    return hashlib.sha256("|".join(sorted(set(hashes))).encode()).hexdigest()


@dataclass(frozen=True)
class AuditEntry:
    decision_id: str
    doc_hash: str
    verdict: str
    policy_version: str
    timestamp: str
    prev_hash: str
    entry_hash: str


def _entry_hash(*fields: str) -> str:
    return hashlib.sha256("|".join(fields).encode()).hexdigest()


def append_audit(
    conn: sqlite3.Connection, *, doc_hash: str, verdict: str, policy_version: str
) -> str:
    """Append one decision inside the caller's transaction and return its id."""
    if verdict not in VERDICTS:
        raise ValueError(f"unknown audit verdict: {verdict!r}")
    row = conn.execute("SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    prev = row["entry_hash"] if row else GENESIS
    decision_id, timestamp = uuid.uuid4().hex, utcnow()
    entry = _entry_hash(decision_id, doc_hash, verdict, policy_version, timestamp, prev)
    conn.execute(
        "INSERT INTO audit_log (decision_id, doc_hash, verdict, policy_version, timestamp,"
        " prev_hash, entry_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (decision_id, doc_hash, verdict, policy_version, timestamp, prev, entry),
    )
    return decision_id


def set_chunk_state(conn: sqlite3.Connection, chunk_id: int, state: str) -> None:
    """Change a chunk's state and keep the FTS index equal to the set of active chunks."""
    conn.execute("UPDATE chunks SET state = ? WHERE chunk_id = ?", (state, chunk_id))
    conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
    if state == "active":
        conn.execute(
            "INSERT INTO chunks_fts (rowid, text) SELECT chunk_id, text FROM chunks"
            " WHERE chunk_id = ?",
            (chunk_id,),
        )


def activate_if_settled(conn: sqlite3.Connection, chunk_id: int) -> None:
    """Admit a pending chunk once no unresolved conflict refers to it as the newcomer."""
    row = conn.execute(
        "SELECT state, EXISTS (SELECT 1 FROM conflicts WHERE new_chunk_id = chunk_id"
        " AND resolution IS NULL) AS open FROM chunks WHERE chunk_id = ?",
        (chunk_id,),
    ).fetchone()
    if row and row["state"] == "pending" and not row["open"]:
        set_chunk_state(conn, chunk_id, "active")


class Database:
    """All writes run on one thread, in submission order, each in its own transaction."""

    def __init__(self, path: Path | str, *, durable: bool = True) -> None:
        self.path = Path(path)
        self._synchronous = "FULL" if durable else "OFF"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.corpus_version = 0  # bumped after commits that may change chunks
        self._epoch_key = secrets.token_bytes(32)
        self._epochs: dict[str, int] = {}
        self._closed = False
        self._submit_lock = threading.Lock()
        self._idle_readers: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=16)
        self._jobs: queue.Queue[
            tuple[Callable[[sqlite3.Connection], Any], Future[Any], bool] | None
        ]
        self._jobs = queue.Queue()
        ready: Future[None] = Future()
        self._thread = threading.Thread(
            target=self._run, args=(ready,), name="sqlite-writer", daemon=True
        )
        self._thread.start()
        ready.result()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, isolation_level=None, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _run(self, ready: Future[None]) -> None:
        try:
            conn = self._connect()
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(f"PRAGMA synchronous = {self._synchronous}")
            conn.execute("PRAGMA secure_delete = ON")  # overwrite freed pages with zeros
            conn.executescript(_SCHEMA)
            # Without this, deleted terms stay readable inside FTS segments until a merge.
            conn.execute("INSERT INTO chunks_fts (chunks_fts, rank) VALUES ('secure-delete', 1)")
        except BaseException as exc:
            ready.set_exception(exc)
            return
        ready.set_result(None)
        while (job := self._jobs.get()) is not None:
            fn, future, touches_corpus = job
            try:
                conn.execute("BEGIN IMMEDIATE")
                result = fn(conn)
                conn.execute("COMMIT")
            except BaseException as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                future.set_exception(exc)
            else:
                self.corpus_version += touches_corpus
                future.set_result(result)
        conn.close()

    def write(self, fn: Callable[[sqlite3.Connection], T], *, touches_corpus: bool = True) -> T:
        """Run ``fn`` in a serialized transaction and wait for its result."""
        if threading.current_thread() is self._thread:
            raise RuntimeError("nested write() would deadlock the writer thread")
        future: Future[Any] = Future()
        with self._submit_lock:
            if self._closed:
                raise RuntimeError("database is closed")
            self._jobs.put((fn, future, touches_corpus))
        return cast(T, future.result())

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """One consistent snapshot on a pooled connection (opening one costs milliseconds)."""
        if self._closed:
            raise RuntimeError("database is closed")
        try:
            conn = self._idle_readers.get_nowait()
        except queue.Empty:
            conn = self._connect()
            conn.execute("PRAGMA query_only = ON")
        try:
            conn.execute("BEGIN")
            yield conn
        finally:
            # End the snapshot before pooling: an open one would pin erased pages in the WAL.
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            try:
                if self._closed:
                    raise queue.Full
                self._idle_readers.put_nowait(conn)
            except queue.Full:
                conn.close()

    def truncate_wal(self, attempts: int = 20) -> bool:
        """Drop old page images from the WAL file. False if a reader kept it pinned."""
        conn = self._connect()
        try:
            conn.execute("PRAGMA busy_timeout = 250")
            for _ in range(attempts):
                if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0:
                    return True
                time.sleep(0.05)
            return False
        finally:
            conn.close()

    def close(self) -> None:
        with self._submit_lock:
            if self._closed:
                return
            self._closed = True
            self._jobs.put(None)
        self._thread.join()
        while not self._idle_readers.empty():
            self._idle_readers.get_nowait().close()

    # -- audit -------------------------------------------------------------------------------

    def audit(self, *, doc_hash: str, verdict: str, policy_version: str) -> str:
        return self.write(
            lambda conn: append_audit(
                conn, doc_hash=doc_hash, verdict=verdict, policy_version=policy_version
            ),
            touches_corpus=False,
        )

    def audit_entries(self, limit: int = 100, offset: int = 0) -> list[AuditEntry]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT decision_id, doc_hash, verdict, policy_version, timestamp, prev_hash,"
                " entry_hash FROM audit_log ORDER BY seq DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [AuditEntry(**dict(row)) for row in rows]

    def verify_audit_chain(self) -> bool:
        """Recompute every hash. The first retained row anchors the chain after a purge."""
        prev: str | None = None
        with self.read() as conn:
            for row in conn.execute("SELECT * FROM audit_log ORDER BY seq"):
                expected = _entry_hash(
                    row["decision_id"],
                    row["doc_hash"],
                    row["verdict"],
                    row["policy_version"],
                    row["timestamp"],
                    row["prev_hash"],
                )
                if expected != row["entry_hash"] or (prev is not None and row["prev_hash"] != prev):
                    return False
                prev = row["entry_hash"]
        return True

    def purge_audit(self, retention_days: int) -> int:
        """Delete rows past retention. The trigger still refuses anything under one year."""
        cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
        return self.write(
            lambda conn: (
                conn.execute(
                    "DELETE FROM audit_log WHERE julianday(timestamp) < julianday(?)", (cutoff,)
                ).rowcount
            )
        )

    # -- erasure -----------------------------------------------------------------------------

    def _epoch_ref(self, principal_id: str) -> str:
        return hmac.new(self._epoch_key, principal_id.encode(), hashlib.sha256).hexdigest()

    def erasure_epoch(self, principal_id: str) -> int:
        """Changes on every erasure, so an upload that was in flight can notice and abort."""
        return self._epochs.get(self._epoch_ref(principal_id), 0)

    def erase_principal(self, principal_id: str, policy_version: str) -> dict[str, Any]:
        """Hard-delete a principal's documents, chunks, embeddings and index terms."""

        def job(conn: sqlite3.Connection) -> dict[str, Any]:
            docs = conn.execute(
                "SELECT doc_id, doc_hash FROM documents WHERE principal_id = ?", (principal_id,)
            ).fetchall()
            chunk_ids = [
                row["chunk_id"]
                for row in conn.execute(
                    "SELECT chunk_id FROM chunks JOIN documents USING (doc_id)"
                    " WHERE principal_id = ?",
                    (principal_id,),
                )
            ]
            waiting = {
                row["new_chunk_id"]
                for chunk_id in chunk_ids
                for row in conn.execute(
                    "SELECT new_chunk_id FROM conflicts WHERE old_chunk_id = ?"
                    " AND resolution IS NULL",
                    (chunk_id,),
                )
            } - set(chunk_ids)
            conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(c,) for c in chunk_ids])
            conn.execute("DELETE FROM documents WHERE principal_id = ?", (principal_id,))
            for chunk_id in sorted(waiting):  # their counterpart is gone, so nothing blocks them
                activate_if_settled(conn, chunk_id)
            decisions = [
                append_audit(
                    conn, doc_hash=d["doc_hash"], verdict="erased", policy_version=policy_version
                )
                for d in docs
            ]
            ref = self._epoch_ref(principal_id)
            self._epochs[ref] = self._epochs.get(ref, 0) + 1
            tombstone_id, erased_at = uuid.uuid4().hex, utcnow()
            conn.execute(
                "INSERT INTO tombstones VALUES (?, ?, ?, ?, ?)",
                (tombstone_id, len(docs), len(chunk_ids), policy_version, erased_at),
            )
            return {
                "tombstone_id": tombstone_id,
                "documents_erased": len(docs),
                "chunks_erased": len(chunk_ids),
                "decision_ids": decisions,
                "erased_at": erased_at,
            }

        result = self.write(job)
        result["wal_truncated"] = self.truncate_wal()
        return result
