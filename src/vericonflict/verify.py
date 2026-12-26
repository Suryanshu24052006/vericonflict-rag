"""Claim verification with a fixed denominator, and the gate that turns it into abstention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from .conflict_model import NLIModel, conflict_scores
from .generator import LLM, Claim
from .retrieval import RetrievedChunk
from .sanitize import (
    UNTRUSTED_NOTICE,
    EvidenceBlock,
    OutputParseError,
    frame_evidence,
    has_injection,
    parse_final_json,
    strip_invisible,
)
from .textutil import content_tokens, overlap, split_sentences


class ClaimStatus(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    BAD_CITATION = "bad_citation"
    MISSING_VERDICT = "missing_verdict"


@dataclass(frozen=True)
class VerifiedClaim:
    text: str
    citation_chunk_id: int
    status: ClaimStatus
    support: float
    contradicting_chunk_id: int | None = None


@dataclass(frozen=True)
class Verification:
    claims: list[VerifiedClaim]

    @property
    def submitted(self) -> int:
        return len(self.claims)

    @property
    def claim_precision(self) -> float:
        """Supported claims over *submitted* claims."""
        supported = sum(c.status is ClaimStatus.SUPPORTED for c in self.claims)
        return supported / self.submitted if self.claims else 0.0


def closest_sentence(claim: str, text: str) -> str:
    wanted = content_tokens(claim)
    return max(split_sentences(text) or [text], key=lambda s: overlap(wanted, content_tokens(s)))


class ClaimVerifier:
    """Checks each claim against its cited chunk, then against every other retrieved chunk."""

    def __init__(self, nli: NLIModel, tau_entail: float, tau_c: float) -> None:
        self._nli, self._tau_entail, self._tau_c = nli, tau_entail, tau_c

    def verify(self, claims: Sequence[Claim], chunks: Sequence[RetrievedChunk]) -> Verification:
        by_id = {c.chunk_id: c for c in chunks}
        cited = [c for c in claims if c.citation_chunk_id in by_id]
        entailed = iter(
            self._nli.predict([(by_id[c.citation_chunk_id].text, c.text) for c in cited])
            if cited
            else []
        )
        verified = []
        for claim in claims:
            if claim.citation_chunk_id not in by_id:
                verified.append(
                    VerifiedClaim(
                        claim.text, claim.citation_chunk_id, ClaimStatus.BAD_CITATION, 0.0
                    )
                )
                continue
            support = next(entailed).entailment
            status, against = ClaimStatus.UNSUPPORTED, None
            if support >= self._tau_entail:
                against = self._contradicted_by(claim, chunks)
                status = ClaimStatus.SUPPORTED if against is None else ClaimStatus.CONTRADICTED
            verified.append(
                VerifiedClaim(claim.text, claim.citation_chunk_id, status, support, against)
            )
        return Verification(verified)

    def _contradicted_by(self, claim: Claim, chunks: Sequence[RetrievedChunk]) -> int | None:
        cited = next(c for c in chunks if c.chunk_id == claim.citation_chunk_id)
        others = [c for c in chunks if c.doc_id != cited.doc_id]
        scores = conflict_scores(
            self._nli,
            [(closest_sentence(claim.text, c.text), claim.text) for c in others],
            [(c.subject, cited.subject) for c in others],
        )
        if not scores or max(scores) < self._tau_c:
            return None
        return others[scores.index(max(scores))].chunk_id


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int
    supported: bool


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdicts: list[JudgeVerdict]


@dataclass(frozen=True)
class JudgeScore:
    """Result of one judged sample. ``score`` is always a number; ``error`` says why it is 0."""

    submitted: int
    supported: int
    missing: int
    injection_flagged: bool
    error: str | None = None

    @property
    def score(self) -> float:
        return self.supported / self.submitted if self.submitted else 0.0


_JUDGE_TEMPLATE = """TASK: JUDGE
Decide whether each numbered statement is fully supported by the evidence. {notice}
Return one JSON object with exactly {n} verdicts, one per statement index: \
{{"verdicts": [{{"index": 0, "supported": true}}]}}

{evidence}

STATEMENTS:
{statements}
"""


def judge_prompt(statements: Sequence[str], contexts: Sequence[EvidenceBlock]) -> str:
    return _JUDGE_TEMPLATE.format(
        notice=UNTRUSTED_NOTICE,
        n=len(statements),
        evidence=frame_evidence(contexts),
        statements="\n".join(
            f"{i}. {' '.join(strip_invisible(s).split())}" for i, s in enumerate(statements)
        ),
    )


def judge_statements(
    llm: LLM, statements: Sequence[str], contexts: Sequence[EvidenceBlock]
) -> JudgeScore:
    """LLM-judged support rate over submitted statements.

    Pass answer statements to get faithfulness, or reference statements to get context recall:
    both had the same shrinking denominator. Verdicts are reconciled by index, so an omitted one
    counts as missing, an unknown index is ignored, and contradictory duplicates do not count.
    """
    flagged = any(has_injection(c.text) for c in contexts)
    n = len(statements)
    try:
        output = parse_final_json(llm.complete(judge_prompt(statements, contexts)), JudgeOutput)
    except (OutputParseError, TimeoutError, ConnectionError, RuntimeError) as exc:
        return JudgeScore(n, 0, n, flagged, f"{type(exc).__name__}: {exc}")
    votes: dict[int, set[bool]] = {}
    for verdict in output.verdicts:
        if 0 <= verdict.index < n:
            votes.setdefault(verdict.index, set()).add(verdict.supported)
    supported = sum(v == {True} for v in votes.values())
    return JudgeScore(n, supported, n - len(votes), flagged)
