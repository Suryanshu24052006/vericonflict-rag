"""Chunking, conflict handling, retrieval, reranking, verification and metrics."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from vericonflict.config import RerankMode
from vericonflict.conflict_model import (
    CalibratedNLI,
    MockNLI,
    NLIScore,
    fit_temperature,
    same_scope,
    same_subject,
)
from vericonflict.generator import Claim, GeneratedAnswer
from vericonflict.ingest import AlreadyResolvedError, Resolution, chunk_text
from vericonflict.metrics import (
    Outcome,
    abstention_f1,
    classify,
    risk_coverage_auc,
    selective_accuracy,
)
from vericonflict.pipeline import Engine, Models
from vericonflict.rerank import ListwiseLLM
from vericonflict.retrieval import (
    HashEmbedder,
    RetrievedChunk,
    fts_query,
    reciprocal_rank_fusion,
)
from vericonflict.verify import ClaimStatus, ClaimVerifier

LEAVE = "Kavya Motors grants {} days of paid parental leave."
ASK = "How many days of paid parental leave does Kavya Motors grant?"


def chunk(chunk_id: int, text: str, doc: str | None = None, dense: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, doc or f"d{chunk_id}", "h", "t", None, text, dense, 0.0)


# -- chunking


def test_chunks_respect_the_limit_and_sentence_boundaries() -> None:
    text = " ".join(f"Sentence {i} costs Rs. {i}.5 in total." for i in range(100))
    chunks = chunk_text(text, 1000)
    assert all(len(c) <= 1000 and c.endswith("total.") for c in chunks)
    assert " ".join(chunks) == text


def test_oversized_sentence_is_split_without_loss() -> None:
    assert "".join(chunk_text("x" * 2500, 1000)) == "x" * 2500
    words = "word " * 500
    chunks = chunk_text(words, 1000)
    assert max(map(len, chunks)) <= 1000
    assert " ".join(chunks) == words.strip()


# -- conflicts


def revise(engine: Engine, *days: int) -> list[str]:
    ids = []
    for d in days:
        result = engine.ingestor.ingest(text=LEAVE.format(d), title=f"v{d}", principal_id="hr")
        ids += [c.conflict_id for c in result.conflicts]
    return ids


@pytest.mark.parametrize(
    ("resolution", "expected"),
    [(Resolution.KEEP_NEW, "120"), (Resolution.KEEP_EXISTING, "90")],
)
def test_resolution_decides_what_is_retrievable(
    make_engine: Callable[..., Engine], resolution: Resolution, expected: str
) -> None:
    engine = make_engine()
    [conflict] = revise(engine, 90, 120)
    assert "90" in engine.query(ASK).message  # the disputed revision is held back
    engine.ingestor.resolve(conflict, resolution)
    result = engine.query(ASK)
    assert expected in result.message
    assert len(result.context) == 1
    with pytest.raises(AlreadyResolvedError):
        engine.ingestor.resolve(conflict, resolution)


def test_keeping_both_warns_and_abstains(make_engine: Callable[..., Engine]) -> None:
    engine = make_engine()
    [conflict] = revise(engine, 90, 120)
    engine.ingestor.resolve(conflict, Resolution.KEEP_BOTH)
    result = engine.query(ASK)
    assert result.verdict == "abstained_conflicting"
    assert len(result.warnings) == 1


def test_retiring_a_chunk_closes_its_other_disputes(make_engine: Callable[..., Engine]) -> None:
    engine = make_engine()
    first, *_ = revise(engine, 90, 120, 150)
    assert len(engine.ingestor.open_conflicts()) == 3
    engine.ingestor.resolve(first, Resolution.KEEP_EXISTING)  # rejects v120
    [remaining] = engine.ingestor.open_conflicts()
    assert "90" in remaining.old_text
    assert "150" in remaining.new_text


def test_other_fiscal_years_are_not_conflicts() -> None:
    assert not same_scope("Revenue was 5 crore in FY2024.", "Revenue was 9 crore in FY2025.")
    assert same_scope("The lease was signed in 2021.", "The lease was signed in 2022.")
    assert same_scope("Revenue was 5 crore.", "Revenue was 9 crore in FY2025.")


def test_different_subjects_are_not_conflicts_but_the_same_subject_is(
    make_engine: Callable[..., Engine],
) -> None:
    engine = make_engine()
    other = "Zephyr Foods grants 120 days of paid parental leave."
    for text, subject in ((LEAVE.format(90), "Kavya Motors"), (other, "Zephyr Foods")):
        result = engine.ingestor.ingest(text=text, title="t", principal_id="p", subject=subject)
        assert result.conflicts == []
    answer = engine.query(ASK)
    assert (answer.verdict, answer.warnings) == ("answered", [])
    revised = engine.ingestor.ingest(
        text=LEAVE.format(150), title="t", principal_id="p", subject="kavya motors "
    )
    assert len(revised.conflicts) == 1


def test_unknown_or_mentioned_subjects_stay_in_scope() -> None:
    a, b = LEAVE.format(90), LEAVE.format(120)
    assert same_subject(a, b, (None, "Zephyr Foods"))
    assert same_subject(a, b, ("Kavya Motors", "Zephyr Foods"))  # a report about another company
    assert not same_subject("It is 9.", "It is 12.", ("Kavya Motors", "Zephyr Foods"))


def test_temperature_softens_overconfident_scores() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 600)
    guessed = np.where(rng.random(600) < 0.7, labels, (labels + 1) % 3)
    probs = np.full((600, 3), 0.005)
    probs[np.arange(600), guessed] = 0.99
    temperature = fit_temperature(probs, labels.tolist())
    assert temperature > 1.5

    class Fixed:
        def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
            return [NLIScore(0.005, 0.005, 0.99)]

    [score] = CalibratedNLI(Fixed(), temperature).predict([("a", "b")])
    assert 0.5 < score.contradiction < 0.9
    assert score.entailment + score.neutral + score.contradiction == pytest.approx(1)


# -- retrieval and reranking


def test_fts_query_neutralises_operators(make_engine: Callable[..., Engine]) -> None:
    assert fts_query('leave" OR NEAR(x) *') == '"leave" OR "or" OR "near" OR "x"'
    engine = make_engine()
    revise(engine, 90)
    for question in ('"', "NOT AND (", "?!", "col:x*"):
        engine.query(question)


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]], k=60)
    assert max(fused, key=lambda c: fused[c]) == 2
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)


class RankByNumber:
    """Ranks blocks by the number in their text, and records window sizes."""

    def __init__(self) -> None:
        self.windows: list[int] = []

    def complete(self, prompt: str) -> str:
        from vericonflict.sanitize import parse_evidence

        blocks = parse_evidence(prompt)
        self.windows.append(len(blocks))
        return " > ".join(f"[{b.chunk_id}]" for b in sorted(blocks, key=lambda b: -int(b.text)))


def test_sliding_window_carries_the_best_items_from_the_bottom_to_the_top() -> None:
    chunks = [chunk(i, str(i), dense=-i) for i in range(45)]
    llm = RankByNumber()
    ranked = ListwiseLLM(llm, window=20, step=10).rerank("q", chunks)
    assert [c.chunk_id for c in ranked[:10]] == list(range(44, 34, -1))
    assert llm.windows == [20, 20, 20, 15]
    assert len({c.chunk_id for c in ranked}) == 45


@pytest.mark.parametrize("output", ["", "[9] > [2] > [2] > junk", "[2]"])
def test_malformed_permutations_never_lose_chunks(output: str) -> None:
    class Bad:
        def complete(self, prompt: str) -> str:
            return output

    ranked = ListwiseLLM(Bad()).rerank("q", [chunk(i, "x", dense=-i) for i in range(1, 4)])
    assert [c.chunk_id for c in ranked] == ([2, 1, 3] if "[2]" in output else [1, 2, 3])


@pytest.mark.parametrize("mode", list(RerankMode))
def test_every_rerank_mode_answers(make_engine: Callable[..., Engine], mode: RerankMode) -> None:
    engine = make_engine(rerank_mode=mode)
    revise(engine, 90)
    assert "90" in engine.query(ASK).message


# -- verification


def test_claim_statuses_use_a_fixed_denominator() -> None:
    chunks = [
        chunk(1, LEAVE.format(90)),
        chunk(2, "Kavya Motors is headquartered in Pune."),
        chunk(3, "Employees of Kavya Motors receive 45 days of paid parental leave."),
    ]
    claims = [
        Claim(text="Kavya Motors is headquartered in Pune.", citation_chunk_id=2),
        Claim(text="Kavya Motors is headquartered in Pune.", citation_chunk_id=1),
        Claim(text="Kavya Motors is headquartered in Pune.", citation_chunk_id=99),
        Claim(text=LEAVE.format(90), citation_chunk_id=1),
    ]
    result = ClaimVerifier(MockNLI(), 0.5, 0.4).verify(claims, chunks)
    assert [c.status for c in result.claims] == [
        ClaimStatus.SUPPORTED,
        ClaimStatus.UNSUPPORTED,
        ClaimStatus.BAD_CITATION,
        ClaimStatus.CONTRADICTED,
    ]
    assert result.claims[3].contradicting_chunk_id == 3
    assert result.claim_precision == 0.25


@pytest.mark.parametrize(
    ("output", "verdict"),
    [
        ("garbage", "abstained_error"),
        ('{"claims": [], "abstained": true}', "abstained_generator"),
        (
            json.dumps(
                {"claims": [{"text": "Pigs fly.", "citation_chunk_id": 1}], "abstained": False}
            ),
            "abstained_unsupported",
        ),
    ],
)
def test_bad_generations_become_abstentions(
    make_engine: Callable[..., Engine], output: str, verdict: str
) -> None:
    class Stub:
        def complete(self, prompt: str) -> str:
            return output

    engine = make_engine()
    revise(engine, 90)
    broken = Engine(
        engine.settings.model_copy(update={"db_path": engine.db.path.with_name("b.db")}),
        Models(HashEmbedder(), MockNLI(), Stub(), None),
    )
    try:
        revise(broken, 90)
        assert broken.query(ASK).verdict == verdict
    finally:
        broken.close()


def test_answer_schema_rejects_inconsistent_abstention() -> None:
    for claims, abstained in (([], False), ([Claim(text="x", citation_chunk_id=1)], True)):
        with pytest.raises(ValueError, match="abstain"):
            GeneratedAnswer(claims=claims, abstained=abstained)


# -- metrics


def test_valid_abstention_is_not_a_wrong_answer() -> None:
    assert classify(abstained=True, should_abstain=True, correct=False) is Outcome.VALID_ABSTENTION
    outcomes = [Outcome.CORRECT, Outcome.VALID_ABSTENTION, Outcome.VALID_ABSTENTION]
    assert selective_accuracy(outcomes) == 1.0
    assert abstention_f1(outcomes, [False, True, True]) == 1.0


def test_abstention_f1_counts_both_error_types() -> None:
    outcomes = [Outcome.VALID_ABSTENTION, Outcome.OVER_ABSTENTION, Outcome.WRONG]
    assert abstention_f1(outcomes, [True, False, True]) == pytest.approx(0.5)


def test_nothing_answered_has_no_accuracy() -> None:
    assert selective_accuracy([Outcome.VALID_ABSTENTION]) is None
    assert risk_coverage_auc([], []) is None


def test_risk_coverage_auc() -> None:
    good = risk_coverage_auc([0.9, 0.8, 0.1], [False, False, True])
    bad = risk_coverage_auc([0.1, 0.2, 0.9], [False, False, True])
    assert good == pytest.approx(1 / 9)
    assert good is not None
    assert bad is not None
    assert good < bad
    tied = [risk_coverage_auc([0.5, 0.5], w) for w in ([True, False], [False, True])]
    assert tied == [0.5, 0.5]
