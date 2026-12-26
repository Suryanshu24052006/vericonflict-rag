"""LLM backends and the strict-JSON answer generator."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import Quantization, Settings
from .retrieval import RetrievedChunk
from .sanitize import (
    UNTRUSTED_NOTICE,
    EvidenceBlock,
    frame_evidence,
    parse_evidence,
    parse_final_json,
    strip_invisible,
)
from .textutil import NAME, content_tokens, overlap, split_sentences


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    citation_chunk_id: int


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim]
    abstained: bool

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.abstained == bool(self.claims):
            raise ValueError("an answer has claims if and only if it did not abstain")
        return self


class LLM(Protocol):
    def complete(self, prompt: str) -> str: ...


def blocks_for(chunks: Sequence[RetrievedChunk]) -> list[EvidenceBlock]:
    return [EvidenceBlock(c.chunk_id, c.title, c.text) for c in chunks]


GENERATE_TASK = "TASK: ANSWER"
RANK_TASK = "TASK: RANK"

_ANSWER_TEMPLATE = """{task}
Answer the question using only the evidence below. {notice}

Rules:
- Each claim is one short factual sentence supported by exactly one evidence block.
- citation_chunk_id is the number after "id=" in that block's opening marker.
- If the evidence does not answer the question, or evidence blocks disagree about the answer, \
return {{"claims": [], "abstained": true}}.
- Reply with one JSON object and nothing else: \
{{"claims": [{{"text": "<claim>", "citation_chunk_id": <id>}}], "abstained": false}}

{evidence}

QUESTION: {question}
"""


def answer_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    return _ANSWER_TEMPLATE.format(
        task=GENERATE_TASK,
        notice=UNTRUSTED_NOTICE,
        evidence=frame_evidence(blocks_for(chunks)),
        question=" ".join(strip_invisible(question).split()),
    )


def generate(llm: LLM, question: str, chunks: Sequence[RetrievedChunk]) -> GeneratedAnswer:
    """Ask for claims. Raises ``OutputParseError`` instead of repairing malformed output."""
    return parse_final_json(llm.complete(answer_prompt(question, chunks)), GeneratedAnswer)


class MockLLM:
    """Offline extractive stub: quotes the best-overlapping sentence, or abstains.

    It reads real prompts back through the evidence parser, so framing bugs fail tests.
    """

    def __init__(self, min_overlap: float = 0.6) -> None:
        self._min_overlap = min_overlap

    def complete(self, prompt: str) -> str:
        asked = prompt.rsplit("QUESTION: ", 1)[-1]
        question = content_tokens(asked)
        name = NAME.search(asked)
        blocks = parse_evidence(prompt)
        if RANK_TASK in prompt:
            return self._rank(question, blocks)
        best, score = None, 0.0
        for block in blocks:
            for sentence in split_sentences(block.text):
                if name and name[0] not in sentence:
                    continue  # about someone else
                value = overlap(question, content_tokens(sentence))
                if value > score:
                    best, score = Claim(text=sentence, citation_chunk_id=block.chunk_id), value
        if best is None or score < self._min_overlap:
            return json.dumps({"claims": [], "abstained": True})
        return json.dumps({"claims": [best.model_dump()], "abstained": False})

    @staticmethod
    def _rank(question: set[str], blocks: Sequence[EvidenceBlock]) -> str:
        def score(block: EvidenceBlock) -> float:
            return max(
                (overlap(question, content_tokens(s)) for s in split_sentences(block.text)),
                default=0.0,
            )

        ranked = sorted(blocks, key=score, reverse=True)
        return " > ".join(f"[{b.chunk_id}]" for b in ranked)


class TransformersLLM:
    """Greedy decoding with optional bitsandbytes NF4 or INT8 weights."""

    def __init__(self, model_name: str, quantization: Quantization, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        config = None
        if quantization is Quantization.NF4:
            config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization is Quantization.INT8:
            config = BitsAndBytesConfig(load_in_8bit=True)
        self._torch, self._max_new_tokens = torch, max_new_tokens
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map={"": 0} if torch.cuda.is_available() else None,
            quantization_config=config,
        ).eval()

    def complete(self, prompt: str) -> str:
        encoded = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,  # read by Qwen3's template, ignored by Qwen2.5's
            return_tensors="pt",
            return_dict=True,
        ).to(self._model.device)
        with self._torch.inference_mode():
            output = self._model.generate(
                **encoded,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output[0, encoded["input_ids"].shape[1] :]
        return str(self._tokenizer.decode(new_tokens, skip_special_tokens=True))


class LlamaCppLLM:
    """Q4_K_M GGUF weights through llama-cpp-python."""

    def __init__(self, model_path: str, seed: int, max_new_tokens: int) -> None:
        from llama_cpp import Llama

        self._max_new_tokens = max_new_tokens
        self._seed = seed
        self._llm = Llama(
            model_path=model_path, n_ctx=8192, n_gpu_layers=-1, seed=seed, verbose=False
        )

    def complete(self, prompt: str) -> str:
        response = self._llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt + "\n/no_think"}],
            temperature=0.0,
            seed=self._seed,
            max_tokens=self._max_new_tokens,
        )
        return str(response["choices"][0]["message"]["content"] or "")


def load_llm(settings: Settings) -> LLM:
    from .hf import seed_everything

    if settings.llm_quantization is Quantization.GGUF_Q4_K_M:
        if settings.llm_gguf_path is None:
            raise ValueError("gguf_q4_k_m needs VERICONFLICT_LLM_GGUF_PATH")
        return LlamaCppLLM(str(settings.llm_gguf_path), settings.seed, settings.llm_max_new_tokens)
    seed_everything(settings.seed)
    return TransformersLLM(
        settings.llm_model, settings.llm_quantization, settings.llm_max_new_tokens
    )


PERMUTATION = re.compile(r"\[(\d+)\]")
