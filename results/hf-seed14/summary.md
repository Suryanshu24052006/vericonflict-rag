Mode: `hf`, 200 questions, seed 14. Brackets are 95% bootstrap intervals.

### A. Ingestion-time conflict detection

| Condition | Contaminated contexts | Detection P / R | Reviews | Correct (answerable) | Abstention F1 | AURC |
|---|---|---|---|---|---|---|
| unchecked | 1.000 [1.000, 1.000] | n/a / 0.000 | 0 | 0.281 [0.212, 0.350] | 0.860 | 0.076 |
| nli_tau_c_0.4 | 0.000 [0.000, 0.000] | 0.690 / 1.000 | 29 | 0.456 [0.381, 0.537] | 0.479 | 0.000 |

### B. Reranking (conflict check off)

| Corpus / reranker | Gold in top-k | MRR | Correct (answerable) | Selective accuracy | Coverage | Generation errors | s/query |
|---|---|---|---|---|---|---|---|
| contradictory/dense_only | 1.000 [1.000, 1.000] | 0.791 [0.750, 0.833] | 0.281 [0.212, 0.350] | 0.938 | 0.240 | 28 | 2.030 |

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
