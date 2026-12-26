"""Evaluation metrics. Errors and abstentions are counted, never dropped."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

from .verify import JudgeScore


@dataclass(frozen=True)
class JudgeSummary:
    """Mean over all samples. Errors score 0; ``upper_bound`` shows the mean if they scored 1."""

    n: int
    mean: float
    upper_bound: float
    error_count: int
    error_drop_rate: float
    missing_verdicts: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def summarize_judge(scores: Sequence[JudgeScore]) -> JudgeSummary:
    if not scores:
        raise ValueError("cannot summarise zero samples")
    values = [s.score for s in scores]
    errors = sum(s.error is not None for s in scores)
    return JudgeSummary(
        n=len(scores),
        mean=float(np.mean(values)),
        upper_bound=float(np.mean([1.0 if s.error else s.score for s in scores])),
        error_count=errors,
        error_drop_rate=1 - len(values) / len(scores),
        missing_verdicts=sum(s.missing for s in scores),
    )


class Outcome(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    VALID_ABSTENTION = "valid_abstention"
    OVER_ABSTENTION = "over_abstention"


def classify(*, abstained: bool, should_abstain: bool, correct: bool) -> Outcome:
    if abstained:
        return Outcome.VALID_ABSTENTION if should_abstain else Outcome.OVER_ABSTENTION
    return Outcome.CORRECT if correct and not should_abstain else Outcome.WRONG


def abstention_f1(outcomes: Sequence[Outcome], should_abstain: Sequence[bool]) -> float:
    """F1 of the decision to abstain, with "should abstain" as the positive class."""
    tp = sum(o is Outcome.VALID_ABSTENTION for o in outcomes)
    predicted = tp + sum(o is Outcome.OVER_ABSTENTION for o in outcomes)
    actual = sum(should_abstain)
    if predicted + actual == 0:
        return 1.0
    return 2 * tp / (predicted + actual)


def selective_accuracy(outcomes: Sequence[Outcome]) -> float | None:
    """Accuracy over answered questions only, so abstaining is not scored as a wrong answer."""
    answered = [o for o in outcomes if o in (Outcome.CORRECT, Outcome.WRONG)]
    return sum(o is Outcome.CORRECT for o in answered) / len(answered) if answered else None


def risk_coverage_auc(confidences: Sequence[float], wrong: Sequence[bool]) -> float | None:
    """Mean error rate over every coverage level, most confident first. Lower is better.

    Pass answered questions only. None if there are none: 0 would read as a perfect score. Tied
    confidences contribute their expected order, so input order does not affect the result.
    """
    if not confidences:
        return None
    confidence, error = np.asarray(confidences, float), np.asarray(wrong, float)
    risks: list[float] = []
    seen, errors = 0, 0.0
    for value in np.unique(confidence)[::-1]:
        group = error[confidence == value]
        for i in range(1, len(group) + 1):
            risks.append((errors + i * group.mean()) / (seen + i))
        seen, errors = seen + len(group), errors + group.sum()
    return float(np.mean(risks))


def bootstrap_ci(
    values: Sequence[float], *, seed: int = 13, resamples: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean."""
    data = np.asarray(values, float)
    if not len(data):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), (resamples, len(data)))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)
