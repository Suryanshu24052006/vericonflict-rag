"""NLI scoring for conflict detection and claim verification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .textutil import content_tokens, is_number, overlap, split_sentences, tokens, years


@dataclass(frozen=True)
class NLIScore:
    entailment: float
    neutral: float
    contradiction: float


class NLIModel(Protocol):
    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        """Score (premise, hypothesis) pairs."""
        ...


_NEGATIONS = frozenset(["not", "no", "never", "without", "cannot", "neither", "nor"])


class MockNLI:
    """Deterministic lexical NLI for CPU tests. It exercises plumbing, not language understanding.

    High word overlap with a different number, polarity or single swapped word scores as
    contradiction, scaled by overlap so that threshold sweeps have something to act on.
    Like real NLI models, it calls differing figures for two companies a contradiction.
    """

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        return [self._score(premise, hypothesis) for premise, hypothesis in pairs]

    @staticmethod
    def _score(premise: str, hypothesis: str) -> NLIScore:
        hyp = content_tokens(hypothesis)
        sentences = split_sentences(premise) or [premise]
        # Compare against the closest sentence; ties go to the earliest one.
        best = max(sentences, key=lambda s: overlap(hyp, content_tokens(s)))
        prem = content_tokens(best)
        hyp_words = {t for t in hyp if not is_number(t)}
        prem_words = {t for t in prem if not is_number(t)}
        words = overlap(hyp_words, prem_words)
        hyp_numbers, prem_numbers = hyp - hyp_words, prem - prem_words
        flipped = bool(_NEGATIONS & set(tokens(hypothesis))) != bool(_NEGATIONS & set(tokens(best)))
        number_clash = bool(hyp_numbers - prem_numbers) and bool(prem_numbers - hyp_numbers)

        if words >= 0.5 and (number_clash or flipped):
            contradiction = 0.95 * words**2
            entailment = 0.03
        elif words >= 0.6 and hyp - prem and prem - hyp:
            contradiction = 0.75 * words**2
            entailment = 0.2 * words
        else:
            contradiction = 0.02
            entailment = 0.97 * overlap(hyp, prem) ** 2
        return NLIScore(entailment, max(0.0, 1 - entailment - contradiction), contradiction)


class DebertaNLI:
    """Any sequence-classification NLI checkpoint; label order is read from its config."""

    def __init__(self, model_name: str, batch_size: int = 32, max_length: int = 256) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .hf import torch_device

        self._torch = torch
        self._device = torch_device()
        self._batch_size, self._max_length = batch_size, max_length
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
            .to(self._device)
            .eval()
        )
        labels = {str(v).lower(): int(k) for k, v in self._model.config.id2label.items()}
        try:
            self._order = [
                next(i for label, i in labels.items() if label.startswith(prefix))
                for prefix in ("entail", "neutral", "contra")
            ]
        except StopIteration as exc:
            raise ValueError(f"{model_name} has no NLI label names in id2label: {labels}") from exc

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        scores: list[NLIScore] = []
        for start in range(0, len(pairs), self._batch_size):
            batch = pairs[start : start + self._batch_size]
            encoded = self._tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation="longest_first",
                max_length=self._max_length,
                padding=True,
                return_tensors="pt",
            ).to(self._device)
            use_amp = self._device.type == "cuda"
            with (
                self._torch.inference_mode(),
                self._torch.autocast(self._device.type, self._torch.float16, enabled=use_amp),
            ):
                logits = self._model(**encoded).logits.float()
            for row in logits.softmax(-1)[:, self._order].cpu().tolist():
                scores.append(NLIScore(*row))
        return scores


def _tempered(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-9, 1.0)) / temperature
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return np.asarray(exp / exp.sum(axis=1, keepdims=True))


def fit_temperature(probs: np.ndarray, labels: Sequence[int]) -> float:
    """Minimise held-out NLL over a log-spaced grid (one parameter, so a grid is enough)."""
    index = np.arange(len(labels))
    target = np.asarray(labels)
    grid = np.geomspace(0.25, 10.0, 400)
    losses = [-np.log(_tempered(probs, t)[index, target] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


class CalibratedNLI:
    """Temperature scaling, so ``tau_c`` is applied to a probability that means something."""

    def __init__(self, base: NLIModel, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self._base, self._temperature = base, temperature

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        raw = self._base.predict(pairs)
        if not raw or self._temperature == 1.0:
            return raw
        probs = np.array([[s.entailment, s.neutral, s.contradiction] for s in raw])
        return [NLIScore(*map(float, row)) for row in _tempered(probs, self._temperature)]


def same_scope(a: str, b: str) -> bool:
    """False when two sentences name disjoint years, e.g. FY2023 vs FY2024 revenue.

    If the year is the only difference it may be the disputed value ("signed in 2021" vs
    "signed in 2022"), so such pairs stay in scope and go to a human.
    """
    years_a, years_b = years(a), years(b)
    if not years_a or not years_b or years_a & years_b:
        return True

    def without_years(text: str, found: set[str]) -> list[str]:
        return [t for t in tokens(text) if t not in found and t != "fy"]

    return without_years(a, years_a) == without_years(b, years_b)


Subjects = tuple[str | None, str | None]


def same_subject(a: str, b: str, subjects: Subjects) -> bool:
    """False when two sentences come from documents about different things.

    NLI models call "Acme grants 90 days" and "Zenith grants 120 days" a contradiction. A pair
    stays in scope if either subject is unknown, or if one sentence names the other's subject.
    """
    first, second = (s.casefold().strip() if s else "" for s in subjects)
    if not first or not second or first == second:
        return True
    return second in a.casefold() or first in b.casefold()


def conflict_scores(
    model: NLIModel,
    pairs: Sequence[tuple[str, str]],
    subjects: Sequence[Subjects] | None = None,
) -> list[float]:
    """Symmetric contradiction score: contradiction has no direction, NLI models do."""
    about = subjects if subjects is not None else [(None, None)] * len(pairs)
    in_scope = [
        i
        for i, ((a, b), who) in enumerate(zip(pairs, about, strict=True))
        if same_subject(a, b, who) and same_scope(a, b)
    ]
    both = [pairs[i] for i in in_scope] + [(pairs[i][1], pairs[i][0]) for i in in_scope]
    predicted = model.predict(both) if both else []
    scores = [0.0] * len(pairs)
    for position, i in enumerate(in_scope):
        forward, backward = predicted[position], predicted[position + len(in_scope)]
        scores[i] = max(forward.contradiction, backward.contradiction)
    return scores
