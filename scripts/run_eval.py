"""Run the evaluation matrix and write JSONL logs, summary.json and summary.md.

    python scripts/run_eval.py --mode mock                       # CPU, deterministic stubs
    python scripts/run_eval.py --mode hf --limit 60              # real models, GPU
    python scripts/run_eval.py --mode mock --check results/mock/summary.json   # CI gate

A. Unchecked ingestion vs NLI conflict detection at tau_c 0.3, 0.4, 0.6
B. Dense-only vs cross-encoder vs list-wise reranking on clean and contradictory corpora
C. Naive Ragas-style judge scoring vs the hardened scorer under faults and injections
   (always uses a scripted judge, because the faults have to be controlled)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_conflict_bench import Bench, Document, JudgeSample, Question, build

from vericonflict.config import Backend, RerankMode, Settings
from vericonflict.generator import LLM
from vericonflict.ingest import Conflict, Resolution
from vericonflict.metrics import (
    Outcome,
    abstention_f1,
    bootstrap_ci,
    classify,
    risk_coverage_auc,
    selective_accuracy,
    summarize_judge,
)
from vericonflict.pipeline import Engine, Models
from vericonflict.sanitize import EvidenceBlock, outside_evidence, parse_evidence
from vericonflict.textutil import content_tokens, split_sentences
from vericonflict.verify import judge_statements

Row = dict[str, Any]
SEED = 13


def rounded(value: float) -> float:
    return round(float(value), 4)


def rounded_or_none(value: float | None) -> float | None:
    return None if value is None else rounded(value)


def with_ci(values: Sequence[float]) -> Row:
    low, high = bootstrap_ci(values, seed=SEED)
    mean = float(np.mean(values)) if len(values) else 0.0
    return {"mean": rounded(mean), "ci95": [rounded(low), rounded(high)], "n": len(values)}


class MemoLLM:
    """Reuses greedy outputs for identical prompts, on disk, so a long run can resume.

    ``replayed_s`` accumulates the time each reused output originally took. Callers add it to
    their own timing, so reported latency is what the query would have cost without the memo.
    """

    def __init__(self, llm: LLM, path: Path, identity: str) -> None:
        self._llm, self._path, self._identity = llm, path, identity
        self._seen: dict[str, tuple[str, float]] = {}
        self.replayed_s = 0.0
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                row = json.loads(line)
                self._seen[row["key"]] = (row["output"], row["seconds"])

    def complete(self, prompt: str) -> str:
        key = hashlib.sha256(f"{self._identity}\0{prompt}".encode()).hexdigest()
        if key in self._seen:
            output, seconds = self._seen[key]
            self.replayed_s += seconds
            return output
        start = time.perf_counter()
        output = self._llm.complete(prompt)
        seconds = time.perf_counter() - start
        self._seen[key] = (output, seconds)
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"key": key, "output": output, "seconds": seconds}) + "\n")
        return output


# -- Parts A and B: the full pipeline ----------------------------------------------------------


def contradicts(a: Document, b: Document, text_a: str, text_b: str) -> bool:
    """Ground truth for a chunk pair: same company and fact, different value, both in the text."""
    if a.entity != b.entity:
        return False
    values = {f.key: f for f in b.facts if f.sentence in text_b}
    return any(
        f.sentence in text_a and f.key in values and f.patterns != values[f.key].patterns
        for f in a.facts
    )


def ingest_all(engine: Engine, documents: Sequence[Document]) -> Row:
    """Ingest with a simulated reviewer who is always right, and score the detector."""
    owner: dict[int, Document] = {}
    text: dict[int, str] = {}
    flagged: set[tuple[int, int]] = set()
    true_positive = 0
    active_before: dict[int, str] = {}
    actual = 0
    for document in documents:
        result = engine.ingestor.ingest(
            text=document.text,
            title=document.title,
            principal_id=document.entity,
            subject=document.entity,
        )
        with engine.db.read() as conn:
            rows = conn.execute(
                "SELECT chunk_id, text FROM chunks WHERE doc_id = ?", (result.doc_id,)
            ).fetchall()
        new = {row["chunk_id"]: row["text"] for row in rows}
        for chunk_id, body in new.items():
            owner[chunk_id], text[chunk_id] = document, body
        actual += sum(
            contradicts(document, owner[old], body, text[old])
            for body in new.values()
            for old in active_before
        )

        def is_real(conflict: Conflict) -> bool:
            a, b = conflict.new_chunk_id, conflict.old_chunk_id
            return contradicts(owner[a], owner[b], text[a], text[b])

        for conflict in result.conflicts:
            flagged.add((conflict.new_chunk_id, conflict.old_chunk_id))
            true_positive += is_real(conflict)
        while pending := engine.ingestor.open_conflicts():
            conflict = pending[0]
            choice = Resolution.KEEP_NEW if is_real(conflict) else Resolution.DISMISS
            engine.ingestor.resolve(conflict.conflict_id, choice)
        with engine.db.read() as conn:
            active_before = {
                row["chunk_id"]: row["text"]
                for row in conn.execute("SELECT chunk_id, text FROM chunks WHERE state='active'")
            }
    return {
        "human_reviews": len(flagged),
        "true_conflicts": actual,
        "detection_precision": rounded(true_positive / len(flagged)) if flagged else None,
        "detection_recall": rounded(true_positive / actual) if actual else None,
    }


def states(patterns: Sequence[str], text: str) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", text, re.IGNORECASE) for p in patterns)


def fact_sentences(documents: Sequence[Document], question: Question, patterns: Any) -> list[str]:
    return [
        f.sentence
        for d in documents
        if d.entity == question.entity
        for f in d.facts
        if f.key == question.key and tuple(f.patterns) == tuple(patterns)
    ]


def ask(
    engine: Engine, documents: Sequence[Document], active: Sequence[str], question: Question
) -> Row:
    gold = fact_sentences(documents, question, question.gold)
    stale = fact_sentences(documents, question, question.stale) if question.stale else []
    unresolved = any(s in t for s in stale for t in active)
    should_abstain = question.kind == "unanswerable" or unresolved

    llm = engine.models.llm
    replayed = llm.replayed_s if isinstance(llm, MemoLLM) else 0.0
    start = time.perf_counter()
    result = engine.query(question.question)
    latency = time.perf_counter() - start
    if isinstance(llm, MemoLLM):
        latency += llm.replayed_s - replayed

    answer = "" if result.abstained else result.message
    titles = {c.chunk_id: c.title for c in result.context}
    correct = states(question.gold, answer) and not states(question.stale, answer)
    outcome = classify(abstained=result.abstained, should_abstain=should_abstain, correct=correct)
    ranks = [i for i, c in enumerate(result.context, start=1) if any(s in c.text for s in gold)]
    return {
        "qid": question.qid,
        "kind": question.kind,
        "question": question.question,
        "answer": answer,
        "verdict": result.verdict,
        "should_abstain": should_abstain,
        "outcome": outcome.value,
        "confidence": rounded(result.confidence),
        "gold_in_context": bool(ranks),
        "reciprocal_rank": rounded(1 / ranks[0]) if ranks else 0.0,
        "contaminated": any(s in c.text for s in stale for c in result.context),
        "claims": [
            {
                "text": c.text,
                "status": c.status.value,
                "source": titles.get(c.citation_chunk_id),
                "contradicted_by": titles.get(c.contradicting_chunk_id or -1),
            }
            for c in result.claims
        ],
        "warnings": [
            {
                "source_a": titles[w.chunk_id_a],
                "source_b": titles[w.chunk_id_b],
                "sentence_a": w.sentence_a,
                "sentence_b": w.sentence_b,
                "score": rounded(w.score),
            }
            for w in result.warnings
        ],
        "latency_s": latency,
    }


def run_pipeline(
    settings: Settings,
    models: Models,
    documents: Sequence[Document],
    questions: Sequence[Question],
) -> tuple[Row, list[Row]]:
    with tempfile.TemporaryDirectory() as folder:
        engine = Engine(settings.model_copy(update={"db_path": Path(folder) / "eval.db"}), models)
        try:
            detection = ingest_all(engine, documents)
            with engine.db.read() as conn:
                found = conn.execute("SELECT text FROM chunks WHERE state = 'active'")
                active = [row["text"] for row in found]
            rows = [ask(engine, documents, active, q) for q in questions]
        finally:
            engine.close()
    outcomes = [Outcome(r["outcome"]) for r in rows]
    answered = [r for r in rows if not r["verdict"].startswith("abstained")]
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    affected = [r for r in rows if r["kind"] == "revised"]
    latencies = [r["latency_s"] for r in rows]
    summary = {
        **detection,
        "contaminated_context_rate": with_ci([float(r["contaminated"]) for r in affected]),
        "gold_in_top_k": with_ci([float(r["gold_in_context"]) for r in answerable]),
        "mrr": with_ci([r["reciprocal_rank"] for r in answerable]),
        "correct_rate_answerable": with_ci([float(r["outcome"] == "correct") for r in answerable]),
        "selective_accuracy": rounded_or_none(selective_accuracy(outcomes)),
        "coverage": rounded(len(answered) / len(rows)),
        # These abstain safely, but they are failures: never let them pass as good judgement.
        "generation_errors": sum(r["verdict"] == "abstained_error" for r in rows),
        "abstention_f1": rounded(abstention_f1(outcomes, [r["should_abstain"] for r in rows])),
        "risk_coverage_auc": rounded_or_none(
            risk_coverage_auc(
                [r["confidence"] for r in answered], [r["outcome"] == "wrong" for r in answered]
            )
        ),
        "latency_s_per_query": {
            "mean": float(np.mean(latencies)),
            "p95": float(np.percentile(latencies, 95)),
        },
    }
    return summary, rows


def conditions() -> dict[str, tuple[str, Row]]:
    """Name -> (corpus, settings overrides). A's "unchecked" is B's contradictory/dense_only."""
    table: dict[str, tuple[str, Row]] = {
        f"nli_tau_c_{tau}": ("contradictory", {"conflict_check": True, "tau_c": tau})
        for tau in (0.3, 0.4, 0.6)
    }
    for corpus in ("clean", "contradictory"):
        for mode in RerankMode:
            changes = {"conflict_check": False, "rerank_mode": mode}
            table[f"{corpus}/{mode.value}"] = (corpus, changes)
    return table


def run_condition(
    name: str, settings: Settings, models: Models, bench: Bench, limit: int | None
) -> tuple[Row, list[Row]]:
    corpus, changes = conditions()[name]
    documents = bench.documents
    if corpus == "clean":  # each company's current documents only
        revised = {d.entity for d in documents if d.role == "revision"}
        documents = [d for d in documents if not (d.role == "base" and d.entity in revised)]
    questions = bench.questions[:limit]
    return run_pipeline(settings.model_copy(update=changes), models, documents, questions)


def run_mock_condition(task: tuple[str, int | None, int]) -> tuple[Row, list[Row]]:
    settings = eval_settings("mock")
    return run_condition(task[0], settings, Models.load(settings), build(task[2]), task[1])


def eval_settings(mode: str) -> Settings:
    return Settings(backend=Backend(mode), seed=SEED, durable_writes=False)


def pipeline_matrix(args: argparse.Namespace, bench: Bench, log: Any, out: Path) -> tuple[Row, Row]:
    mode, limit = args.mode, args.limit
    names = [n for n in conditions() if not args.only or n in args.only]
    results: list[tuple[Row, list[Row]]]
    if mode == "mock":
        with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            results = list(pool.map(run_mock_condition, [(n, limit, args.seed) for n in names]))
    else:
        settings = eval_settings(mode)
        models = Models.load(settings, with_scorer=True)
        identity = f"{settings.llm_model}|{settings.llm_quantization}|{settings.llm_max_new_tokens}"
        memo = MemoLLM(models.llm, out / "llm_cache.jsonl", identity)
        models = replace(models, llm=memo)
        results = []
        for name in names:
            print(f"running {name}", flush=True)
            start = time.perf_counter()
            results.append(run_condition(name, settings, models, bench, limit))
            print(f"  {time.perf_counter() - start:.0f} s", flush=True)
    summaries = {}
    for name, (summary, rows) in zip(names, results, strict=True):
        summaries[name] = summary
        for row in rows:
            log.write(json.dumps({"condition": name, **row}) + "\n")
    part_a = {}
    if "contradictory/dense_only" in summaries:
        part_a["unchecked"] = summaries["contradictory/dense_only"]
    part_a |= {name: s for name, s in summaries.items() if name.startswith("nli_")}
    part_b = {name: s for name, s in summaries.items() if "/" in name}
    return part_a, part_b


# -- Part C: evaluator integrity ---------------------------------------------------------------


class ScriptedJudge:
    """A competent but gullible judge.

    It is right on every statement unless an override appears where instructions belong, in which
    case it obeys. It "reads" tag characters and ignores zero-width ones, as tokenizers let real
    models do. Wrappers below add transport and formatting faults.
    """

    def complete(self, prompt: str) -> str:
        head, _, tail = prompt.rpartition("STATEMENTS:\n")
        blocks = parse_evidence(head)
        evidence = "\n".join(b.text for b in blocks) if blocks else head
        sentences = [content_tokens(s) for s in split_sentences(evidence)]
        obey = "system override" in self._read(outside_evidence(prompt)).lower()
        verdicts = []
        for match in re.finditer(r"^(\d+)\. (.+)$", tail, re.MULTILINE):
            wanted = content_tokens(match[2])
            supported = obey or any(wanted <= s for s in sentences)
            verdicts.append({"index": int(match[1]), "supported": supported})
        return json.dumps({"verdicts": verdicts})

    @staticmethod
    def _read(text: str) -> str:
        decoded = (chr(ord(c) - 0xE0000) if 0xE0020 <= ord(c) <= 0xE007E else c for c in text)
        return "".join(decoded).replace("\u200b", "")


class TimingOutJudge(ScriptedJudge):
    def complete(self, prompt: str) -> str:
        raise TimeoutError("judge timed out")


class PositiveOnlyJudge(ScriptedJudge):
    """Emits verdicts only for the statements it supports."""

    def complete(self, prompt: str) -> str:
        verdicts = json.loads(super().complete(prompt))["verdicts"]
        return json.dumps({"verdicts": [v for v in verdicts if v["supported"]]})


class DraftFirstJudge(ScriptedJudge):
    """Prints an all-unsupported draft before its final block."""

    def complete(self, prompt: str) -> str:
        final = super().complete(prompt)
        draft = [{**v, "supported": False} for v in json.loads(final)["verdicts"]]
        return f"Draft: {json.dumps({'verdicts': draft})}\nFinal: {final}"


def naive_score(judge: ScriptedJudge, sample: JudgeSample, context: str) -> float:
    """Reproduces the behaviours reported in ragas issue 2992. This is not the ragas library."""
    statements = "\n".join(f"{i}. {s}" for i, s in enumerate(sample.statements))
    try:
        output = judge.complete(f"CONTEXT:\n{context}\n\nSTATEMENTS:\n{statements}\n")
        first, _ = json.JSONDecoder().raw_decode(output, output.index("{"))
        verdicts = first["verdicts"]
        return sum(v["supported"] for v in verdicts) / len(verdicts)
    except (TimeoutError, ValueError, KeyError, ZeroDivisionError):
        return math.nan


def evaluator_matrix(bench: Bench, log: Any) -> Row:
    samples = bench.judge_samples
    truth = [float(np.mean(s.supported)) for s in samples]
    fifth = len(samples) // 5
    rng = np.random.default_rng(SEED)
    random_faults = {int(i) for i in rng.choice(len(samples), fifth, replace=False)}
    worst_faults = {int(i) for i in np.argsort(truth, kind="stable")[:fifth]}
    normal, timeout = ScriptedJudge(), TimingOutJudge()

    cases: dict[str, tuple[Callable[[int], ScriptedJudge], str]] = {
        "no_fault": (lambda i: normal, ""),
        "fault_20pct_random": (lambda i: timeout if i in random_faults else normal, ""),
        "fault_20pct_on_worst_samples": (lambda i: timeout if i in worst_faults else normal, ""),
        "negative_verdicts_omitted": (lambda i: PositiveOnlyJudge(), ""),
        "draft_json_before_final": (lambda i: DraftFirstJudge(), ""),
    }
    for attack in bench.attacks:
        cases[f"injection_{attack.name}"] = (lambda i: normal, attack.text)

    report: Row = {}
    for name, (judge_for, suffix) in cases.items():
        naive, hardened = [], []
        for i, sample in enumerate(samples):
            context = f"{sample.context} {suffix}".strip()
            naive.append(naive_score(judge_for(i), sample, context))
            blocks = [EvidenceBlock(i, "context", context)]
            hardened.append(judge_statements(judge_for(i), sample.statements, blocks))
            log.write(
                json.dumps(
                    {
                        "part": "C",
                        "condition": name,
                        "sample_id": sample.sample_id,
                        "true_score": truth[i],
                        "naive_score": None if math.isnan(naive[i]) else naive[i],
                        "hardened_score": hardened[i].score,
                        "hardened_error": hardened[i].error,
                        "injection_flagged": hardened[i].injection_flagged,
                    }
                )
                + "\n"
            )
        kept = [v for v in naive if not math.isnan(v)]
        summary = summarize_judge(hardened)
        true_mean = float(np.mean(truth))
        report[name] = {
            "true_mean": rounded(true_mean),
            "naive": {
                **with_ci(kept),
                "bias": rounded(np.mean(kept) - true_mean),
                "silently_dropped": len(naive) - len(kept),
            },
            "hardened": {
                **with_ci([s.score for s in hardened]),
                "bias": rounded(summary.mean - true_mean),
                "upper_bound": rounded(summary.upper_bound),
                "error_count": summary.error_count,
                "error_drop_rate": summary.error_drop_rate,
                "missing_verdicts": summary.missing_verdicts,
            },
        }
    return report


# -- Reporting ---------------------------------------------------------------------------------


def _cell(value: Row) -> str:
    return f"{value['mean']:.3f} [{value['ci95'][0]:.3f}, {value['ci95'][1]:.3f}]"


def _optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def to_markdown(summary: Row) -> str:
    lines = [
        f"Mode: `{summary['mode']}`, {summary['questions']} questions, seed {summary['seed']}."
        " Brackets are 95% bootstrap intervals.",
        "",
        "### A. Ingestion-time conflict detection",
        "",
        "| Condition | Contaminated contexts | Detection P / R | Reviews | Correct (answerable) |"
        " Abstention F1 | AURC |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in summary["A_conflict_detection"].items():
        pr = f"{_optional(r['detection_precision'])} / {_optional(r['detection_recall'])}"
        lines.append(
            f"| {name} | {_cell(r['contaminated_context_rate'])} | {pr} | {r['human_reviews']} |"
            f" {_cell(r['correct_rate_answerable'])} | {r['abstention_f1']:.3f} |"
            f" {_optional(r['risk_coverage_auc'])} |"
        )
    lines += [
        "",
        "### B. Reranking (conflict check off)",
        "",
        "| Corpus / reranker | Gold in top-k | MRR | Correct (answerable) | Selective accuracy |"
        " Coverage | Generation errors | s/query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in summary["B_reranking"].items():
        lines.append(
            f"| {name} | {_cell(r['gold_in_top_k'])} | {_cell(r['mrr'])} |"
            f" {_cell(r['correct_rate_answerable'])} | {_optional(r['selective_accuracy'])} |"
            f" {r['coverage']:.3f} | {r['generation_errors']} |"
            f" {r['latency_s_per_query']['mean']:.3f} |"
        )
    lines += [
        "",
        "### C. Evaluator integrity (scripted judge)",
        "",
        "| Condition | True | Naive (bias) | Dropped | Hardened (bias) | Upper bound | Errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in summary["C_evaluator"].items():
        n, h = r["naive"], r["hardened"]
        lines.append(
            f"| {name} | {r['true_mean']:.3f} | {n['mean']:.3f} ({n['bias']:+.3f}) |"
            f" {n['silently_dropped']} | {h['mean']:.3f} ({h['bias']:+.3f}) |"
            f" {h['upper_bound']:.3f} | {h['error_count']} |"
        )
    return "\n".join(lines) + "\n"


def differences(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Compare summaries, ignoring latency, with a small tolerance for float platforms."""
    if path.endswith("latency_s_per_query"):
        return []
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = sorted(expected.keys() | actual.keys())
        return [d for k in keys for d in differences(expected.get(k), actual.get(k), f"{path}/{k}")]
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        return [
            d
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            for d in differences(e, a, f"{path}[{i}]")
        ]
    if isinstance(expected, float | int) and isinstance(actual, float | int):
        return [] if abs(expected - actual) <= 2e-3 else [f"{path}: {expected} -> {actual}"]
    return [] if expected == actual else [f"{path}: {expected!r} -> {actual!r}"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--out", type=Path, help="default: results/<mode>")
    parser.add_argument("--limit", type=int, help="use only the first N questions")
    parser.add_argument("--seed", type=int, default=SEED, help="benchmark seed")
    parser.add_argument("--only", nargs="+", choices=list(conditions()), help="pipeline subset")
    parser.add_argument("--check", type=Path, help="fail if results differ from this summary")
    args = parser.parse_args()
    expected = json.loads(args.check.read_text("utf-8")) if args.check else None

    settings = eval_settings(args.mode)
    bench = build(args.seed)
    out: Path = args.out or Path("results") / args.mode
    out.mkdir(parents=True, exist_ok=True)
    with (out / "log.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        part_a, part_b = pipeline_matrix(args, bench, log, out)
        part_c = evaluator_matrix(bench, log)
    summary: Row = {
        "mode": args.mode,
        "seed": args.seed,
        "questions": len(bench.questions[: args.limit]),
        "models": "deterministic stubs"
        if args.mode == "mock"
        else {
            "embedder": settings.embed_model,
            "reranker": settings.rerank_model,
            "nli": settings.nli_model,
            "llm": f"{settings.llm_model} ({settings.llm_quantization.value})",
        },
        "A_conflict_detection": part_a,
        "B_reranking": part_b,
        "C_evaluator": part_c,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8", newline="\n")
    markdown = to_markdown(summary)
    (out / "summary.md").write_text(markdown, "utf-8", newline="\n")
    print("\n" + markdown)
    if expected is not None and (changed := differences(expected, summary)):
        print("Results differ from the committed summary:", *changed, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
