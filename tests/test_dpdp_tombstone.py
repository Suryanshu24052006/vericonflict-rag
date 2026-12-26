from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vericonflict.api import create_app
from vericonflict.config import Settings
from vericonflict.ingest import ErasedDuringIngestError, Resolution
from vericonflict.pipeline import Engine

SECRET = "Zorblatt Quixley lives at 42 Wexmoor Lane."


def files_contain(path: Path, needle: str) -> bool:
    return any(
        needle.lower().encode() in file.read_bytes().lower()
        for file in path.parent.glob(path.name + "*")
        if not file.name.endswith("-shm")
    )


def test_payload_is_gone_from_disk_and_audit_hash_remains(
    make_engine: Callable[..., Engine],
) -> None:
    engine = make_engine()
    engine.ingestor.ingest(text=SECRET, title="Quixley file", principal_id="user-7781")
    engine.ingestor.ingest(text="The canteen opens at nine.", title="Canteen", principal_id="other")
    before = {e.decision_id: e for e in engine.db.audit_entries()}
    assert files_contain(engine.db.path, "wexmoor")

    receipt = engine.erase("user-7781")

    assert (receipt["documents_erased"], receipt["chunks_erased"]) == (1, 1)
    assert receipt["wal_truncated"]
    # Terms, not only sentences: the FTS index stores the words separately.
    for needle in ("zorblatt", "quixley", "wexmoor", "user-7781"):
        assert not files_contain(engine.db.path, needle), needle
    after = {e.decision_id: e for e in engine.db.audit_entries()}
    assert before.items() <= after.items()
    erased = after[receipt["decision_ids"][0]]
    assert erased.verdict == "erased"
    assert erased.doc_hash in {e.doc_hash for e in before.values()}
    assert engine.db.verify_audit_chain()
    assert engine.query("Where does Zorblatt Quixley live?").abstained
    assert not engine.query("When does the canteen opens?").abstained


def test_erasing_twice_is_harmless(make_engine: Callable[..., Engine]) -> None:
    engine = make_engine()
    engine.ingestor.ingest(text=SECRET, title="t", principal_id="p")
    engine.erase("p")
    assert engine.erase("p")["documents_erased"] == 0


def test_doc_hash_cannot_be_confirmed_by_guessing(make_engine: Callable[..., Engine]) -> None:
    engine = make_engine(conflict_check=False)
    for _ in range(2):
        engine.ingestor.ingest(text=SECRET, title="t", principal_id="p")
    first, second = engine.db.audit_entries()
    assert first.doc_hash != second.doc_hash


def test_audit_rows_are_immutable_for_one_year(make_engine: Callable[..., Engine]) -> None:
    db = make_engine().db
    db.audit(doc_hash="x", verdict="answered", policy_version="v")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.write(lambda conn: conn.execute("UPDATE audit_log SET verdict = 'erased'"))
    with pytest.raises(sqlite3.IntegrityError, match="one year"):
        db.write(lambda conn: conn.execute("DELETE FROM audit_log"))
    with pytest.raises(ValueError, match="unknown audit verdict"):
        db.audit(doc_hash="x", verdict="asked about Quixley", policy_version="v")


def test_purge_removes_only_expired_rows_and_keeps_the_chain_valid(
    make_engine: Callable[..., Engine], monkeypatch: pytest.MonkeyPatch
) -> None:
    db = make_engine().db
    with monkeypatch.context() as patch:
        patch.setattr("vericonflict.db.utcnow", lambda: "2020-01-01T00:00:00.000000+00:00")
        db.audit(doc_hash="old", verdict="answered", policy_version="v")
    db.audit(doc_hash="new", verdict="answered", policy_version="v")
    assert db.purge_audit(365) == 1
    assert [e.doc_hash for e in db.audit_entries()] == ["new"]
    assert db.verify_audit_chain()


def test_tampering_breaks_the_chain(make_engine: Callable[..., Engine]) -> None:
    db = make_engine().db
    for name in ("a", "b"):
        db.audit(doc_hash=name, verdict="answered", policy_version="v")

    def tamper(conn: sqlite3.Connection) -> None:
        conn.execute("DROP TRIGGER audit_no_update")
        conn.execute("UPDATE audit_log SET verdict = 'erased' WHERE doc_hash = 'a'")

    db.write(tamper)
    assert not db.verify_audit_chain()


def test_erasure_releases_chunks_that_waited_on_erased_data(
    make_engine: Callable[..., Engine],
) -> None:
    engine = make_engine()
    text = "Kavya Motors grants {} days of paid parental leave."
    engine.ingestor.ingest(text=text.format(90), title="v1", principal_id="a")
    held = engine.ingestor.ingest(text=text.format(120), title="v2", principal_id="b")
    assert held.conflicts
    engine.erase("a")
    assert engine.ingestor.open_conflicts() == []
    result = engine.query("How many days of paid parental leave does Kavya Motors grant?")
    assert "120" in result.message


def test_upload_in_flight_during_erasure_is_rejected(
    make_engine: Callable[..., Engine], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = make_engine()
    embed = engine.models.embedder.embed

    def erase_then_embed(texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        monkeypatch.setattr(engine.models.embedder, "embed", embed)
        engine.erase("p")
        return embed(texts, query=query)

    monkeypatch.setattr(engine.models.embedder, "embed", erase_then_embed)
    with pytest.raises(ErasedDuringIngestError):
        engine.ingestor.ingest(text=SECRET, title="t", principal_id="p")
    assert not files_contain(engine.db.path, "wexmoor")


def test_api_round_trip(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "api.db", api_key="k")  # type: ignore[arg-type]
    text = "Kavya Motors grants {} days of paid parental leave."
    question = {"question": "How many days of paid parental leave does Kavya Motors grant?"}
    with TestClient(create_app(settings)) as client:
        assert client.get("/audit").status_code == 401
        assert client.post("/dpdp/erase/hr").status_code == 401
        client.headers["X-API-Key"] = "k"

        def upload(days: int) -> dict:
            body = {"principal_id": "hr", "title": f"v{days}", "text": text.format(days)}
            response = client.post("/ingest", json=body)
            assert response.status_code == 201
            return response.json()

        upload(90)
        [conflict] = upload(120)["conflicts"]
        assert "90" in client.post("/query", json=question).json()["message"]
        assert len(client.get("/conflicts").json()) == 1

        decision = {"conflict_id": conflict["conflict_id"], "resolution": Resolution.KEEP_NEW}
        assert client.post("/conflicts/resolve", json=decision).status_code == 200
        assert client.post("/conflicts/resolve", json=decision).status_code == 409
        unknown = {**decision, "conflict_id": "nope"}
        assert client.post("/conflicts/resolve", json=unknown).status_code == 404
        answer = client.post("/query", json=question).json()
        assert "120" in answer["message"]
        assert "doc_hash" not in answer["context"][0]

        assert client.post("/ingest", json={"principal_id": "p", "title": "t", "text": "\u200b"})
        assert client.post("/dpdp/erase/hr").json()["documents_erased"] == 2
        assert client.post("/query", json=question).json()["verdict"] == "abstained_no_evidence"
        audit = client.get("/audit").json()
        assert audit["chain_valid"]
        assert set(audit["entries"][0]) >= {
            "decision_id", "doc_hash", "verdict", "policy_version", "timestamp",
        }  # fmt: skip
