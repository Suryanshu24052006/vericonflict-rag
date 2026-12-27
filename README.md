# vericonflict-rag

**A question-answering engine for documents that contradict each other.** It catches conflicting versions as files are added, checks every claim against its source, and says "I don't know" when the evidence is not settled.

[**Live demo**](https://suryanshu24052006.github.io/vericonflict-rag/) · [Design notes](DESIGN.md) · [![CI](https://github.com/Suryanshu24052006/vericonflict-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/vericonflict-rag/actions/workflows/ci.yml)

[![Animated 3D diagram of how vericonflict-rag works](docs/how-it-works-3d.webp)](https://suryanshu24052006.github.io/Suryanshu24052006/#vericonflict)

<sub>The dots show data moving through the system. Click the diagram to rotate it in 3D.</sub>

## The problem

Company documents get revised. Ordinary retrieval-augmented generation (RAG) retrieves the old version alongside the new one and answers from either, with a citation that looks fine.

## Results

Measured with real models on one 6 GB laptop GPU: Qwen3-1.7B (4-bit), a DeBERTa-v3 conflict model and BGE embeddings. 200 questions over 100 synthetic company documents, half of the companies with a contradicting revision.

| | Conflict check off | Conflict check on |
|---|---|---|
| Questions about revised facts where the outdated text reached the model | 100% | **0%** |
| Answerable questions answered correctly [95% interval] | 34% [26–41] | **50%** [43–58] |
| Wrong answers, out of all answers given | 3 of 57 | **0 of 80** |
| Reviews a person had to make (20 real conflicts) | none | 31 |

**It held up on fresh questions.** On a second benchmark with newly drawn values, correct answers rose from 28% to 46%, with 0 wrong answers out of 73 against 3 of 48 without the check. All 20 real conflicts were caught again ([results](results/hf-seed14/summary.md)).

**What holds it back is the small language model.** It cited the wrong company's passage in 47 of the 54 answers rejected as unsupported, and 15% of its outputs were not valid JSON. The engine refuses both, so mistakes become "I don't know" and not wrong answers.

**Reranking did not help here.** On contradictory files, the cross-encoder (29% correct) and the list-wise LLM (31%) were no better than plain embedding order (34%); the intervals overlap. List-wise reranking took about six times as long per question (15.3 s against 2.6 s).

**The first full run answered 0 of 200 questions.** The conflict model treated different companies' figures as contradictions, and the offline stubs had hidden it. The fix was to record what each document is about; [the design notes](DESIGN.md#what-the-first-real-run-got-wrong) explain it. All tables: [results/hf/summary.md](results/hf/summary.md).

These results assume a reviewer who always resolves conflicts correctly and documents labelled with their subject.

## What it does

- **Finds conflicts on upload.** A passage that contradicts another file about the same subject is held back until a person decides which one stands.
- **Checks every claim.** An answer whose citation does not support it, or that another file contradicts, becomes "I don't know".
- **Scores itself honestly.** The evaluator fixes all five defects reported in [ragas issue 2992](https://github.com/vibrantlabsai/ragas/issues/2992), each with a regression test.
- **Forgets people on request.** Erasure removes a person's text from the database files and keeps only an anonymous, tamper-evident log, modelled on India's DPDP rules. See the [legal caveat](DESIGN.md#erasure-and-audit-under-indias-dpdp-rules).

```mermaid
flowchart TD
    subgraph Ingestion
        U[Upload] --> S[Strip invisible characters]
        S --> C[Sentence-aligned chunks, max 1000 chars]
        C --> N[Nearest sentences in other files, cosine >= tau_s]
        N --> D{NLI contradiction >= tau_c?}
        D -- no --> A[(Active chunks)]
        D -- yes --> P[Pending: hidden from retrieval]
        P --> H[Human resolves] --> A
    end
    subgraph Query
        Q[Question] --> R[BM25 + dense, RRF]
        A --> R
        R --> K[Rerank: dense / cross-encoder / list-wise LLM]
        K --> W[Advisory conflict warnings]
        W --> G[LLM: strict JSON claims with citations]
        G --> V{Supported by citation and not contradicted?}
        V -- yes --> O[Answer]
        V -- no --> X[Abstain]
    end
    O --> L[(Hash-chained audit log)]
    X --> L
    H --> L
```

**Built with** Python, FastAPI, SQLite (FTS5, WAL), Pydantic v2, PyTorch, Hugging Face Transformers. No LangChain or LlamaIndex.

## Try it

```bash
pip install -e ".[dev]"
pytest -q                                # 80 tests, CPU only
python scripts/run_eval.py --mode mock   # evaluation with offline stubs, about 10 s
vericonflict-api                         # http://127.0.0.1:8000/docs
```

The default backend uses small deterministic stubs and downloads nothing. For real models, run `pip install -e ".[ml]"` and set `VERICONFLICT_BACKEND=hf`. Set `VERICONFLICT_API_KEY` before exposing the API: without it, anyone who can reach the port can use it, including the erase route.

## Known failure modes and limitations

- **Multi-claim passages lower detection precision.** The paper saw precision fall from 92% to 82%. This engine compares aligned sentences instead of whole chunks, which helps, but a chunk with many claims has more chances of a false alarm.
- **Resolution is per chunk.** `keep_new` retires the whole old chunk, including facts the revision never mentions.
- **List-wise reranking is slow.** It costs one long LLM call per window (one for a pool of 20, more for larger pools), against one batched forward pass for the cross-encoder.
- **Documents need a `subject`.** Without one, figures for two different companies can be flagged as a contradiction. With a wrong one, real conflicts are skipped.
- **Retrieval-time warnings are noisy.** 53 of the 80 correct answers given with the check on still carried a conflict warning, although every real conflict had been resolved. The model sometimes compares unrelated figures, such as leave days with notice days.
- **Conflicts can be missed.** Pairs under `tau_s` never reach the NLI model, so contradictions in very different wording or needing arithmetic get through.
- **The fiscal-year guard is a rule.** Sentences naming different years are not compared unless the year is the only difference. A dispute about both a date and another value can be missed.
- **`tau_c` needs calibration.** The paper found that its judge's confidence never fell near 0.40, so the threshold did nothing. Fit a temperature before trusting a threshold.
- **Small LLMs break the JSON contract.** In the real run, 30 of 200 outputs from the 1.7B model were malformed or self-contradictory JSON (conflict check on). The engine abstains instead of repairing it, and the evaluation reports these as `generation_errors`, because an abstention caused by a failure still counts as an abstention. Grammar-constrained decoding is the proper fix and is not implemented.
- **Grounded is not the same as relevant.** The verifier confirms a claim is in its citation, not that it answers the question.
- **Injection flags are heuristic.** The regex misses paraphrases, and a real LLM may still follow text inside an evidence block.
- **Stripping joiners can change text.** Zero-width joiners affect the display of some Indic conjuncts and emoji. Visible punctuation inside `U+200B–U+2060`, such as dashes and curly quotes, is kept on purpose: deleting it would turn "10–20%" into "1020%".
- **Scale.** Dense search is brute force in memory, and conflict checks run on the single writer thread, so uploads queue behind each other. Run one process per database.

## Licence

MIT
