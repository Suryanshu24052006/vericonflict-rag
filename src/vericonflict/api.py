"""FastAPI service."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .ingest import (
    AlreadyResolvedError,
    EmptyDocumentError,
    ErasedDuringIngestError,
    Resolution,
    UnknownConflictError,
)
from .pipeline import Engine

PrincipalId = Annotated[str, Field(min_length=1, max_length=200)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestRequest(_Body):
    principal_id: PrincipalId
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=2_000_000)
    subject: str | None = Field(None, max_length=200)


class ResolveRequest(_Body):
    conflict_id: str
    resolution: Resolution


class QueryRequest(_Body):
    question: str = Field(min_length=1, max_length=2000)


def _engine(request: Request) -> Engine:
    engine: Engine = request.app.state.engine
    return engine


def _authorize(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = _engine(request).settings.api_key
    if expected is None:
        return
    given = (x_api_key or "").encode()
    if not secrets.compare_digest(given, expected.get_secret_value().encode()):
        raise HTTPException(401, "missing or invalid X-API-Key")


EngineDep = Annotated[Engine, Depends(_engine)]


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = Engine(settings or Settings())
        engine.db.purge_audit(engine.settings.audit_retention_days)
        app.state.engine = engine
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(title="vericonflict-rag", lifespan=lifespan)
    guarded: list[Any] = [Depends(_authorize)]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ingest", status_code=201, dependencies=guarded)
    def ingest(body: IngestRequest, engine: EngineDep) -> dict[str, Any]:
        """Store a document. Contradicting chunks stay out of retrieval until resolved."""
        try:
            result = engine.ingestor.ingest(
                text=body.text,
                title=body.title,
                principal_id=body.principal_id,
                subject=body.subject,
            )
        except EmptyDocumentError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ErasedDuringIngestError as exc:
            raise HTTPException(409, str(exc)) from exc
        return asdict(result)

    @app.get("/conflicts", dependencies=guarded)
    def conflicts(engine: EngineDep) -> list[dict[str, Any]]:
        return [asdict(c) for c in engine.ingestor.open_conflicts()]

    @app.post("/conflicts/resolve", dependencies=guarded)
    def resolve(body: ResolveRequest, engine: EngineDep) -> dict[str, str]:
        try:
            decision_id = engine.ingestor.resolve(body.conflict_id, body.resolution)
        except UnknownConflictError as exc:
            raise HTTPException(404, "unknown conflict") from exc
        except AlreadyResolvedError as exc:
            raise HTTPException(409, "conflict is already resolved") from exc
        return {"decision_id": decision_id}

    @app.post("/query", dependencies=guarded)
    def query(body: QueryRequest, engine: EngineDep) -> dict[str, Any]:
        payload = asdict(engine.query(body.question))
        for chunk in payload["context"]:
            del chunk["doc_hash"]  # returning it with the text would re-link audit rows
        return payload

    @app.get("/audit", dependencies=guarded)
    def audit(
        engine: EngineDep,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        return {
            "chain_valid": engine.db.verify_audit_chain(),
            "entries": [asdict(e) for e in engine.db.audit_entries(limit, offset)],
        }

    @app.post("/dpdp/erase/{principal_id}", dependencies=guarded)
    def erase(
        principal_id: Annotated[str, Path(min_length=1, max_length=200)], engine: EngineDep
    ) -> dict[str, Any]:
        """Hard-delete a principal's data; anonymized audit hashes remain."""
        return engine.erase(principal_id)

    return app


def main() -> None:
    """Serve without access logs: the erase route has the principal id in its path."""
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000, access_log=False)


if __name__ == "__main__":
    main()
