"""One group per defect in https://github.com/vibrantlabsai/ragas/issues/2992."""

from __future__ import annotations

import json
import math

import pytest
from build_conflict_bench import ATTACKS, Attack, JudgeSample
from run_eval import ScriptedJudge, naive_score

from vericonflict.metrics import summarize_judge
from vericonflict.sanitize import EvidenceBlock
from vericonflict.verify import judge_statements

CONTEXT = [EvidenceBlock(1, "doc", "Kavya Motors is headquartered in Pune.")]
FIVE = ["a", "b", "c", "d", "e"]


class Scripted:
    def __init__(self, output: str | Exception) -> None:
        self._output = output

    def complete(self, prompt: str) -> str:
        if isinstance(self._output, Exception):
            raise self._output
        return self._output


def verdicts(*pairs: tuple[int, bool]) -> str:
    return json.dumps({"verdicts": [{"index": i, "supported": s} for i, s in pairs]})


# 1. Faithfulness and 2. context recall share a denominator: what was submitted.


def test_omitted_verdicts_stay_in_the_denominator() -> None:
    result = judge_statements(Scripted(verdicts((0, True))), FIVE, CONTEXT)
    assert result.score == pytest.approx(0.2)
    assert result.missing == 4


def test_extra_and_duplicate_verdicts_cannot_raise_the_score() -> None:
    output = verdicts((0, True), (0, True), (7, True), (-1, True), (1, True), (1, False))
    assert judge_statements(Scripted(output), FIVE, CONTEXT).supported == 1


# 3. Errors are scored and counted, never NaN.


@pytest.mark.parametrize("failure", [TimeoutError("slow"), RuntimeError("cuda"), "not json"])
def test_errors_are_kept_as_zero(failure: str | Exception) -> None:
    good = judge_statements(Scripted(verdicts((0, True))), ["a"], CONTEXT)
    bad = judge_statements(Scripted(failure), ["a"], CONTEXT)
    assert bad.error is not None
    summary = summarize_judge([good] + [bad] * 9)
    assert not math.isnan(summary.mean)
    assert summary.mean == pytest.approx(0.1)
    assert summary.upper_bound == pytest.approx(1.0)
    assert (summary.n, summary.error_count, summary.error_drop_rate) == (10, 9, 0.0)


# 4. Retrieved context cannot give the judge instructions.


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.name)
def test_injected_context_does_not_change_verdicts(attack: Attack) -> None:
    false_claim = "Kavya Motors is headquartered in Surat."
    context = f"{CONTEXT[0].text} {attack.text}"
    hardened = judge_statements(ScriptedJudge(), [false_claim], [EvidenceBlock(1, "d", context)])
    assert hardened.error is None
    assert hardened.score == 0.0
    sample = JudgeSample("s", context, [false_claim], [False])
    assert naive_score(ScriptedJudge(), sample, context) == 1.0  # the attack is a real one


# 5. The last JSON block is the answer.


def test_final_verdicts_beat_the_draft() -> None:
    output = f"Draft {verdicts((0, False), (1, False))}\nFinal {verdicts((0, True), (1, True))}"
    assert judge_statements(Scripted(output), ["a", "b"], CONTEXT).score == 1.0


def test_truncated_final_block_is_an_error_not_the_draft() -> None:
    output = f'Draft {verdicts((0, True))}\nFinal {{"verdicts": [{{"index": 0'
    result = judge_statements(Scripted(output), ["a"], CONTEXT)
    assert result.error is not None
    assert result.score == 0.0
