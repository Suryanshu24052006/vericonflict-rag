# Design notes

The [README](README.md) has the overview and the real-model results. "The paper" in these notes is [Conflict-Aware Retrieval-Augmented Generation](https://arxiv.org/abs/2611.41367) (Zahweh, Hasan and Chehab, 2026), whose conflict check at upload this project follows.

## How it works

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

- **Conflicts block ingestion.** A new chunk that contradicts another file stays hidden until someone picks `keep_new`, `keep_existing`, `keep_both` or `dismiss`. The conflict search runs inside the write transaction, so two contradictory uploads arriving together cannot both get in.
- **Only like is compared with like.** Pairs about different `subject`s or different fiscal years are out of scope.
- **Retrieval-time warnings are advisory.** The engine abstains only when a claim in the drafted answer is itself contradicted by another retrieved file.
- **Verification has a fixed denominator.** Precision is supported claims over *submitted* claims. A citation to a chunk that was not retrieved counts against the answer.

| Module | Role |
|---|---|
| `sanitize.py` | Invisible-character stripping, evidence framing, strict final-JSON parser |
| `db.py` | Schema, single-writer queue, audit chain, erasure |
| `ingest.py` | Chunking, conflict search, resolution states |
| `retrieval.py`, `rerank.py` | BM25 + dense fusion; three rerankers |
| `conflict_model.py` | NLI scoring, temperature calibration, fiscal-year scope guard |
| `generator.py`, `verify.py` | JSON generation; claim verifier and hardened judge |
| `metrics.py`, `pipeline.py`, `api.py` | Evaluation metrics; engine wiring; HTTP API |

## Evaluator defects addressed

Issue 2992 lists five defects. Each has a regression test in `tests/test_ragas_2992_regressions.py`.

| Defect | Fix |
|---|---|
| Faithfulness divides by emitted verdicts | Divide by submitted statements; match verdicts by index |
| Context recall has the same flaw | Same function, same denominator |
| Errors become NaN and leave the mean | Score 0, report `error_count` and an upper bound; `error_drop_rate` is 0 |
| Context reaches the judge unsanitized | Strip invisible characters; frame in blocks the text cannot close |
| First JSON structure wins | Only the final block counts; a broken final block is an error |

Scores that change between runs ([RAGChecker issue 24](https://github.com/amazon-science/RAGChecker/issues/24)) are addressed with greedy decoding, fixed seeds and the CI gate. Abstentions are never scored as wrong answers: abstention F1, accuracy on answered questions and risk-coverage AUC are reported separately.

## Erasure and audit under India's DPDP rules

`POST /dpdp/erase/{principal_id}` deletes a person's documents, chunks, embeddings and search-index terms. SQLite's `secure_delete` and the FTS5 `secure-delete` option overwrite freed space, and the write-ahead log is truncated. A test searches the raw database files for the erased words. The response includes `wal_truncated`; if it is false, a long-running reader was holding old pages, so call the route again.

What stays is one row per decision: `decision_id`, `doc_hash`, `verdict`, `policy_version`, `timestamp`.

- `doc_hash` is keyed with a random value that is never stored, so nobody can confirm a guess about the erased text by hashing it.
- `verdict` comes from a fixed list, so no free text can leak into the log.
- Rows are hash-chained. Triggers block updates, and block deletion for one year. Someone with write access to the file can still drop the triggers and rebuild the chain; export the latest hash elsewhere if that matters.
- Rows older than `VERICONFLICT_AUDIT_RETENTION_DAYS` (minimum and default 365) are purged when the service starts.

**Legal caveat.** This is an engineering model, not legal advice. Rule 8(3) of the DPDP Rules, 2025 sets the one-year minimum for *personal data and traffic data* as well as logs, for the purposes in the Seventh Schedule. Immediate hard deletion may therefore be wrong for data under that duty. Get advice on whether you need a restricted-access hold before deletion.

The erase route has the principal ID in its path, so `vericonflict-api` turns access logs off. A reverse proxy in front of it needs the same treatment. Backups are outside this service's reach.

## Training the conflict model on a T4

```bash
pip install -e ".[ml]"
python scripts/train_nli_kaggle_t4.py --out models/nli
```

- Fine-tunes `microsoft/deberta-v3-base` on FEVER and SICK with FP16 autocast, then fits a calibration temperature on held-out claims.
- Design target for a 16 GB T4: 4–6 GB VRAM and 20–35 minutes per epoch. **These are estimates.** The script writes measured values to `metrics.json`.
- In `pietrolesci/nli_fever` the claim is stored under `premise` and the evidence under `hypothesis`. The script swaps them back.
- Check dataset licences before commercial use; SICK is distributed for non-commercial use.

The generator and list-wise reranker share one LLM. `VERICONFLICT_LLM_QUANTIZATION` accepts `nf4`, `int8`, `none`, or `gguf_q4_k_m` (needs `pip install -e ".[gguf]"` and `VERICONFLICT_LLM_GGUF_PATH`). The default is `Qwen/Qwen3-4B` in NF4; `Qwen/Qwen2.5-3B-Instruct` also works and has its own licence.

**What has been run on a GPU** (6 GB RTX 4050): the full evaluation with bge-small, bge-reranker-base, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` and `Qwen/Qwen3-1.7B` in NF4; and the training script on a tiny model with toy data. Not run: `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-3B-Instruct`, INT8, the GGUF path and full training. The public DeBERTa checkpoint caught every real conflict in the benchmark, so it was not retrained.

## What the first real run got wrong

The first complete run with real models abstained on all 200 questions. The right passage was always in the context, and most drafted answers were correct, but the verifier rejected them.

- **Cause.** NLI models score "Kavya Motors grants 90 days" against "Zephyr Foods grants 120 days" as a contradiction (0.99 in a direct test). At `tau_c` 0.4, all 86 claims rejected as contradicted had been compared with a different company. Detection precision was 2.8%.
- **Why tests missed it.** The offline NLI stub skipped pairs that named different companies, so it was more capable than the real model.
- **Fix.** Documents carry an optional `subject`. Two documents with different subjects are compared only if one mentions the other. The stub no longer has the shortcut.
- **Check.** The bug was found and fixed on benchmark seed 13, so the two main conditions were rerun on seed 14, drawn afterwards with the same companies and templates but new values. See `results/hf-seed14/`.

Model outputs are greedy and were reused between runs when the prompt was identical, with their original timings. Compare latency only within one corpus: the clean-corpus answers were generated earlier and ran slower, probably because GPU memory was nearly full.

## Offline results (stubs)

The tables are in [results/mock/summary.md](results/mock/summary.md) and come from `--mode mock`. Embedder, NLI, rerankers and LLM are **lexical stubs**, so parts A and B show that the pipeline and metrics work end to end. They say nothing about the quality of the named models. Part C measures the scoring code itself and does not depend on a model.

The benchmark is synthetic: 40 invented companies, 100 documents, 200 questions (80 on revised facts, 80 on unrevised facts, 40 unanswerable). The simulated reviewer is always right. CI fails if these numbers change.

Reading part C:

- The naive scorer reproduces the behaviours reported in [ragas issue 2992](https://github.com/vibrantlabsai/ragas/issues/2992). It is a reimplementation, not the ragas library.
- If failures strike at random, dropping them barely biases the naive mean, and scoring them 0 makes the hardened mean *lower* than the truth. Dropping hurts when hard samples fail more often. The hardened scorer therefore always reports the error count and an upper bound next to its mean.
- The scripted judge obeys any instruction outside an evidence block and none inside. This tests that attacks cannot escape the block. It does not show that a real LLM ignores what is inside one.

In part A, abstention F1 falls once conflicts are resolved because fewer questions should be abstained on.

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
