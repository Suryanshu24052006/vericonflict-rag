from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest

from vericonflict.pipeline import Engine


def test_parallel_uploads_all_commit(make_engine: Callable[..., Engine]) -> None:
    engine = make_engine(conflict_check=False)

    def upload(i: int) -> str:
        return engine.ingestor.ingest(
            text=f"Record {i} concerns item{i}.", title=f"Doc {i}", principal_id=f"p{i}"
        ).doc_id

    with ThreadPoolExecutor(16) as pool:
        doc_ids = list(pool.map(upload, range(60)))
    assert len(set(doc_ids)) == 60
    with engine.db.read() as conn:
        assert (
            conn.execute("SELECT count(*) FROM chunks WHERE state = 'active'").fetchone()[0] == 60
        )
        assert conn.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 60
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert len(engine.db.audit_entries()) == 60
    assert engine.db.verify_audit_chain()


def test_simultaneous_contradictory_uploads_cannot_both_be_admitted(
    make_engine: Callable[..., Engine],
) -> None:
    engine = make_engine()
    barrier = threading.Barrier(8)

    def upload(i: int) -> None:
        barrier.wait()
        engine.ingestor.ingest(
            text=f"Kavya Motors grants {60 + i} days of paid parental leave.",
            title=f"v{i}",
            principal_id="hr",
        )

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(upload, range(8)))
    with engine.db.read() as conn:
        states = [r["state"] for r in conn.execute("SELECT state FROM chunks")]
    assert states.count("active") == 1
    assert states.count("pending") == 7


def test_failed_write_rolls_back_and_the_writer_survives(
    make_engine: Callable[..., Engine],
) -> None:
    db = make_engine().db

    def broken(conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO tombstones VALUES ('t', 0, 0, 'v', 'now')")
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        db.write(broken)
    count = db.write(lambda conn: conn.execute("SELECT count(*) FROM tombstones").fetchone()[0])
    assert count == 0


def test_nested_write_is_refused_and_closed_db_raises(make_engine: Callable[..., Engine]) -> None:
    db = make_engine().db
    with pytest.raises(RuntimeError, match="deadlock"):
        db.write(lambda conn: db.write(lambda inner: None))
    db.close()
    with pytest.raises(RuntimeError, match="closed"):
        db.write(lambda conn: None)
