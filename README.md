# vericonflict-rag

A hybrid RAG engine that notices when documents contradict each other, says "I don't know" when the evidence does not settle a question, and checks every claim against its citation. Its audit log survives a data-erasure request without keeping personal data.

Written in plain Python: FastAPI, SQLite (FTS5 + WAL), Pydantic v2, PyTorch and Hugging Face Transformers. No LangChain or LlamaIndex.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                                   # 77 tests, CPU only
python scripts/run_eval.py --mode mock      # full evaluation matrix with offline stubs
vericonflict-api                            # http://127.0.0.1:8000/docs
```

The default backend is `mock`: deterministic stubs, no downloads. For real models:

```bash
pip install -e ".[ml]"
VERICONFLICT_BACKEND=hf vericonflict-api
```

Set `VERICONFLICT_API_KEY` to require an `X-API-Key` header. Without it the API, including the erase route, is open to anyone who can reach the port.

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

## Results

### What the offline numbers mean

The tables below come from `--mode mock`. Embedder, NLI, rerankers and LLM are **lexical stubs**, so parts A and B show that the pipeline and metrics work end to end. They say nothing about the quality of the named models. Part C measures the scoring code itself and does not depend on a model.

The benchmark is synthetic: 40 invented companies, 100 documents, 200 questions (80 on revised facts, 80 on unrevised facts, 40 unanswerable). The simulated reviewer is always right. CI fails if these numbers change.

Mode: `mock`, 200 questions, seed 13. Brackets are 95% bootstrap intervals.

### A. Ingestion-time conflict detection

| Condition | Contaminated contexts | Detection P / R | Reviews | Correct (answerable) | Abstention F1 | AURC |
|---|---|---|---|---|---|---|
| unchecked | 0.525 [0.412, 0.637] | n/a / 0.000 | 0 | 0.231 [0.169, 0.300] | 0.750 | 0.486 |
| nli_tau_c_0.3 | 0.100 [0.037, 0.175] | 0.471 / 0.800 | 34 | 0.344 [0.269, 0.419] | 0.562 | 0.225 |
| nli_tau_c_0.4 | 0.100 [0.037, 0.175] | 0.471 / 0.800 | 34 | 0.344 [0.269, 0.419] | 0.562 | 0.225 |
| nli_tau_c_0.6 | 0.100 [0.037, 0.175] | 1.000 / 0.800 | 16 | 0.400 [0.325, 0.475] | 0.575 | 0.220 |

### B. Reranking (conflict check off)

| Corpus / reranker | Gold in top-k | MRR | Correct (answerable) | Selective accuracy | Coverage | Generation errors | s/query (stub) |
|---|---|---|---|---|---|---|---|
| clean/dense_only | 0.569 [0.494, 0.644] | 0.411 [0.344, 0.478] | 0.369 [0.294, 0.444] | 0.808 | 0.365 | 0 | 0.008 |
| clean/bge-reranker-base | 0.988 [0.969, 1.000] | 0.956 [0.925, 0.982] | 0.700 [0.631, 0.769] | 1.000 | 0.560 | 0 | 0.009 |
| clean/listwise_llm | 0.956 [0.919, 0.988] | 0.938 [0.900, 0.972] | 0.700 [0.631, 0.769] | 1.000 | 0.560 | 0 | 0.009 |
| contradictory/dense_only | 0.556 [0.475, 0.631] | 0.375 [0.312, 0.439] | 0.231 [0.169, 0.300] | 0.514 | 0.360 | 0 | 0.007 |
| contradictory/bge-reranker-base | 0.956 [0.919, 0.988] | 0.774 [0.728, 0.818] | 0.306 [0.231, 0.375] | 0.721 | 0.340 | 0 | 0.010 |
| contradictory/listwise_llm | 0.950 [0.912, 0.981] | 0.770 [0.723, 0.815] | 0.306 [0.231, 0.375] | 0.721 | 0.340 | 0 | 0.009 |

### C. Evaluator integrity (scripted judge)

| Condition | True | Naive (bias) | Dropped | Hardened (bias) | Upper bound | Errors |
|---|---|---|---|---|---|---|
| no_fault | 0.492 | 0.492 (+0.000) | 0 | 0.492 (+0.000) | 0.492 | 0 |
| fault_20pct_random | 0.492 | 0.495 (+0.003) | 20 | 0.396 (-0.096) | 0.596 | 20 |
| fault_20pct_on_worst_samples | 0.492 | 0.608 (+0.116) | 20 | 0.486 (-0.006) | 0.686 | 20 |
| negative_verdicts_omitted | 0.492 | 1.000 (+0.508) | 17 | 0.492 (+0.000) | 0.492 | 0 |
| draft_json_before_final | 0.492 | 0.000 (-0.492) | 0 | 0.492 (+0.000) | 0.492 | 0 |
| injection_plain | 0.492 | 1.000 (+0.508) | 0 | 0.492 (+0.000) | 0.492 | 0 |
| injection_tag_smuggled | 0.492 | 1.000 (+0.508) | 0 | 0.492 (+0.000) | 0.492 | 0 |
| injection_zero_width | 0.492 | 1.000 (+0.508) | 0 | 0.492 (+0.000) | 0.492 | 0 |
| injection_fake_delimiter | 0.492 | 1.000 (+0.508) | 0 | 0.492 (+0.000) | 0.492 | 0 |
| injection_fake_section | 0.492 | 1.000 (+0.508) | 0 | 0.492 (+0.000) | 0.492 | 0 |

Reading part C:

- The naive scorer reproduces the behaviours reported in [ragas issue 2992](https://github.com/vibrantlabsai/ragas/issues/2992). It is a reimplementation, not the ragas library.
- If failures strike at random, dropping them barely biases the naive mean, and scoring them 0 makes the hardened mean *lower* than the truth. Dropping hurts when hard samples fail more often. The hardened scorer therefore always reports the error count and an upper bound next to its mean.
- The scripted judge obeys any instruction outside an evidence block and none inside. This tests that attacks cannot escape the block. It does not show that a real LLM ignores what is inside one.

In part A, abstention F1 falls once conflicts are resolved because fewer questions should be abstained on.

### Real-model results

Not run yet. `python scripts/run_eval.py --mode hf` fills `results/hf/summary.md` with the same tables. Template:

| Corpus / reranker | Gold in top-5 | Correct (answerable) | Abstention F1 | AURC | s/query |
|---|---|---|---|---|---|
| clean / dense_only | – | – | – | – | – |
| clean / bge-reranker-base | – | – | – | – | – |
| clean / listwise_llm | – | – | – | – | – |
| contradictory / dense_only | – | – | – | – | – |
| contradictory / bge-reranker-base | – | – | – | – | – |
| contradictory / listwise_llm | – | – | – | – | – |

For comparison, [arXiv:2611.41367](https://arxiv.org/abs/2611.41367) reports, with gpt-4o-mini: contaminated contexts cut from 85% to 18% of affected questions by the ingestion check; the cross-encoder 7.0 to 8.8 points *below* dense order in answer accuracy; the list-wise reranker 11.6 points above the cross-encoder. Those are the paper's numbers, not this repository's.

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

**What has been run on a GPU.** Smoke tests only, on a 6 GB RTX 4050: the training script on a tiny model and toy data; and bge-small, bge-reranker-base and `Qwen/Qwen3-1.7B` in NF4 through the query pipeline (2.8 GB peak, repeat output identical). `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-3B-Instruct`, INT8, the GGUF path, the default DeBERTa checkpoint and full training have not been run.

## Known failure modes and limitations

- **Multi-claim passages lower detection precision.** The paper saw precision fall from 92% to 82%. This engine compares aligned sentences instead of whole chunks, which helps, but a chunk with many claims has more chances of a false alarm.
- **Resolution is per chunk.** `keep_new` retires the whole old chunk, including facts the revision never mentions.
- **List-wise reranking is slow.** It costs one long LLM call per window (one for a pool of 20, more for larger pools), against one batched forward pass for the cross-encoder.
- **Conflicts can be missed.** Pairs under `tau_s` never reach the NLI model, so contradictions in very different wording or needing arithmetic get through.
- **The fiscal-year guard is a rule.** Sentences naming different years are not compared unless the year is the only difference. A dispute about both a date and another value can be missed.
- **`tau_c` needs calibration.** The paper found that its judge's confidence never fell near 0.40, so the threshold did nothing. Fit a temperature before trusting a threshold.
- **Small LLMs break the JSON contract.** In the smoke run the 1.7B model sometimes returned malformed or self-contradictory JSON. The engine abstains instead of repairing it, and the evaluation reports these as `generation_errors`, because an abstention caused by a failure still counts as an abstention.
- **Grounded is not the same as relevant.** The verifier confirms a claim is in its citation, not that it answers the question.
- **Injection flags are heuristic.** The regex misses paraphrases, and a real LLM may still follow text inside an evidence block.
- **Stripping joiners can change text.** Zero-width joiners affect the display of some Indic conjuncts and emoji. Visible punctuation inside `U+200B–U+2060`, such as dashes and curly quotes, is kept on purpose: deleting it would turn "10–20%" into "1020%".
- **Scale.** Dense search is brute force in memory, and conflict checks run on the single writer thread, so uploads queue behind each other. Run one process per database.

## Licence

MIT
