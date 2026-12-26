"""Wires the components together. The API and the evaluation harness both use this engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Backend, RerankMode, Settings
from .conflict_model import CalibratedNLI, DebertaNLI, MockNLI, NLIModel, conflict_scores
from .db import Database, combine_hashes
from .generator import LLM, MockLLM, generate, load_llm
from .ingest import Ingestor
from .rerank import BGEPairScorer, MockPairScorer, PairScorer, build_reranker
from .retrieval import BGEEmbedder, Embedder, HashEmbedder, HybridRetriever, RetrievedChunk
from .sanitize import OutputParseError, has_injection
from .textutil import split_sentences
from .verify import ClaimStatus, ClaimVerifier, Verification, VerifiedClaim


@dataclass(frozen=True)
class Models:
    """Loaded models, shareable between engines that differ only in settings."""

    embedder: Embedder
    nli: NLIModel
    llm: LLM
    scorer: PairScorer | None

    @classmethod
    def load(cls, settings: Settings, *, with_scorer: bool = False) -> Models:
        need_scorer = with_scorer or settings.rerank_mode is RerankMode.CROSS_ENCODER
        if settings.backend is Backend.MOCK:
            return cls(HashEmbedder(), MockNLI(), MockLLM(), MockPairScorer())
        return cls(
            BGEEmbedder(settings.embed_model),
            CalibratedNLI(DebertaNLI(settings.nli_model), settings.nli_temperature),
            load_llm(settings),
            BGEPairScorer(settings.rerank_model) if need_scorer else None,
        )


@dataclass(frozen=True)
class ConflictWarning:
    chunk_id_a: int
    chunk_id_b: int
    sentence_a: str
    sentence_b: str
    score: float


@dataclass(frozen=True)
class QueryResult:
    abstained: bool
    verdict: str
    message: str
    claims: list[VerifiedClaim]
    confidence: float
    claim_precision: float
    warnings: list[ConflictWarning]
    injection_flagged_chunk_ids: list[int]
    decision_id: str
    error: str | None = None
    context: list[RetrievedChunk] = field(default_factory=list, repr=False)


_MESSAGES = {
    "abstained_no_evidence": "I don't know: no relevant evidence was found.",
    "abstained_generator": "I don't know: the evidence does not settle this question.",
    "abstained_unsupported": "I don't know: the drafted answer was not supported by its citations.",
    "abstained_conflicting": "I don't know: the retrieved sources contradict each other.",
    "abstained_error": "I don't know: the answer could not be generated reliably.",
}


class Engine:
    def __init__(self, settings: Settings, models: Models | None = None) -> None:
        self.settings = settings
        self.models = models or Models.load(settings)
        self.db = Database(settings.db_path, durable=settings.durable_writes)
        self.ingestor = Ingestor(self.db, self.models.embedder, self.models.nli, settings)
        self.retriever = HybridRetriever(self.db, self.models.embedder, settings.rrf_k)
        self.reranker = build_reranker(settings, self.models.scorer, self.models.llm)
        self.verifier = ClaimVerifier(self.models.nli, settings.tau_entail, settings.tau_c)

    def close(self) -> None:
        self.db.close()

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        pool = self.retriever.search(question, self.settings.pool_size)
        return self.reranker.rerank(question, pool)[: self.settings.top_k] if pool else []

    def conflict_warnings(self, chunks: list[RetrievedChunk]) -> list[ConflictWarning]:
        """Advisory pairwise check of the final context, skipping pairs from the same file."""
        owners, sentences = [], []
        for chunk in chunks:
            for sentence in split_sentences(chunk.text):
                owners.append(chunk)
                sentences.append(sentence)
        if not sentences:
            return []
        vectors = self.models.embedder.embed(sentences)
        similarity = vectors @ vectors.T
        pairs = [
            (i, j)
            for i in range(len(sentences))
            for j in range(i + 1, len(sentences))
            if owners[i].doc_id != owners[j].doc_id and similarity[i, j] >= self.settings.tau_s
        ]
        scores = conflict_scores(
            self.models.nli,
            [(sentences[i], sentences[j]) for i, j in pairs],
            [(owners[i].subject, owners[j].subject) for i, j in pairs],
        )
        best: dict[tuple[int, int], ConflictWarning] = {}
        for (i, j), score in zip(pairs, scores, strict=True):
            key = (owners[i].chunk_id, owners[j].chunk_id)
            if score >= self.settings.tau_c and (key not in best or score > best[key].score):
                best[key] = ConflictWarning(*key, sentences[i], sentences[j], score)
        return sorted(best.values(), key=lambda w: -w.score)

    def query(self, question: str) -> QueryResult:
        chunks = self.retrieve(question)
        if not chunks:
            return self._finish("abstained_no_evidence", chunks, [])
        warnings = self.conflict_warnings(chunks)
        try:
            draft = generate(self.models.llm, question, chunks)
        except (OutputParseError, RuntimeError) as exc:
            return self._finish("abstained_error", chunks, warnings, error=type(exc).__name__)
        if draft.abstained:
            return self._finish("abstained_generator", chunks, warnings)
        verification = self.verifier.verify(draft.claims, chunks)
        if any(c.status is ClaimStatus.CONTRADICTED for c in verification.claims):
            verdict = "abstained_conflicting"
        elif verification.claim_precision < max(self.settings.min_claim_precision, 1e-9):
            verdict = "abstained_unsupported"
        else:
            verdict = "answered_with_warning" if warnings else "answered"
        return self._finish(verdict, chunks, warnings, verification)

    def _finish(
        self,
        verdict: str,
        chunks: list[RetrievedChunk],
        warnings: list[ConflictWarning],
        verification: Verification | None = None,
        error: str | None = None,
    ) -> QueryResult:
        abstained = verdict.startswith("abstained")
        claims = verification.claims if verification else []
        supported = [c for c in claims if c.status is ClaimStatus.SUPPORTED]
        precision = verification.claim_precision if verification else 0.0
        confidence = 0.0 if abstained else min(c.support for c in supported) * precision
        cited = {c.citation_chunk_id for c in supported}
        used = [c for c in chunks if abstained or c.chunk_id in cited]
        decision_id = self.db.audit(
            doc_hash=combine_hashes([c.doc_hash for c in used]),
            verdict=verdict,
            policy_version=self.settings.policy_version,
        )
        return QueryResult(
            abstained=abstained,
            verdict=verdict,
            message=_MESSAGES.get(verdict, " ".join(c.text for c in supported)),
            claims=claims,
            confidence=confidence,
            claim_precision=precision,
            warnings=warnings,
            injection_flagged_chunk_ids=[c.chunk_id for c in chunks if has_injection(c.text)],
            decision_id=decision_id,
            error=error,
            context=chunks,
        )

    def erase(self, principal_id: str) -> dict[str, Any]:
        return self.db.erase_principal(principal_id, self.settings.policy_version)
