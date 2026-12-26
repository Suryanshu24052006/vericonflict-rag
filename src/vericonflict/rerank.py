"""Switchable reranking: dense order, point-wise cross-encoder, or list-wise LLM (RankGPT)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .config import RerankMode, Settings
from .generator import LLM, PERMUTATION, RANK_TASK
from .retrieval import RetrievedChunk
from .sanitize import UNTRUSTED_NOTICE, EvidenceBlock, frame_evidence, strip_invisible
from .textutil import content_tokens, overlap


class Reranker(Protocol):
    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]: ...


class DenseOnly:
    """Order the fused pool by dense similarity alone."""

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        return sorted(chunks, key=lambda c: -c.dense_score)


class PairScorer(Protocol):
    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class MockPairScorer:
    """Whole-chunk word overlap: a stand-in with the point-wise interface, not its quality."""

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [overlap(content_tokens(q), content_tokens(d)) for q, d in pairs]


class BGEPairScorer:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .hf import torch_device

        self._torch, self._device, self._batch_size = torch, torch_device(), batch_size
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        self._model = self._model.to(self._device).eval()

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(pairs), self._batch_size):
            batch = pairs[start : start + self._batch_size]
            encoded = self._tokenizer(
                [q for q, _ in batch],
                [d for _, d in batch],
                truncation="only_second",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self._device)
            with self._torch.inference_mode():
                scores.extend(self._model(**encoded).logits[:, 0].float().cpu().tolist())
        return scores


class CrossEncoder:
    def __init__(self, scorer: PairScorer) -> None:
        self._scorer = scorer

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        scores = self._scorer.score([(query, c.text) for c in chunks])
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])
        return [chunks[i] for i in order]


_RANK_TEMPLATE = """{task}
Rank the {n} evidence blocks by how well they answer the question. {notice}
The block ids are 1 to {n}. Output every id once, most relevant first, in the form \
[2] > [1] > [3]. Output only the ranking.

{evidence}

QUESTION: {question}
"""


class ListwiseLLM:
    """RankGPT: slide a window from the bottom of the list to the top, permuting each window."""

    def __init__(self, llm: LLM, window: int = 20, step: int = 10) -> None:
        if not 0 < step <= window:
            raise ValueError("step must be between 1 and window")
        self._llm, self._window, self._step = llm, window, step

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        # Start from dense order so that every mode reranks the same initial list.
        ranked = DenseOnly().rerank(query, chunks)
        end = len(ranked)
        while end > 1:
            start = max(0, end - self._window)
            ranked[start:end] = self._permute(query, ranked[start:end])
            if start == 0:
                break
            end -= self._step
        return ranked

    def _permute(self, query: str, window: list[RetrievedChunk]) -> list[RetrievedChunk]:
        blocks = [EvidenceBlock(i, c.title, c.text) for i, c in enumerate(window, start=1)]
        output = self._llm.complete(
            _RANK_TEMPLATE.format(
                task=RANK_TASK,
                n=len(window),
                notice=UNTRUSTED_NOTICE,
                evidence=frame_evidence(blocks),
                question=" ".join(strip_invisible(query).split()),
            )
        )
        named = [int(m) - 1 for m in PERMUTATION.findall(output.rsplit("</think>", 1)[-1])]
        valid = [i for i in dict.fromkeys(named) if 0 <= i < len(window)]
        # Ids the model omits keep their incoming order, so bad output cannot lose a chunk.
        omitted = [i for i in range(len(window)) if i not in set(valid)]
        return [window[i] for i in valid + omitted]


def build_reranker(settings: Settings, scorer: PairScorer | None, llm: LLM) -> Reranker:
    if settings.rerank_mode is RerankMode.CROSS_ENCODER:
        if scorer is None:
            raise ValueError("cross-encoder mode needs a pair scorer")
        return CrossEncoder(scorer)
    if settings.rerank_mode is RerankMode.LISTWISE_LLM:
        return ListwiseLLM(llm, settings.listwise_window, settings.listwise_step)
    return DenseOnly()
