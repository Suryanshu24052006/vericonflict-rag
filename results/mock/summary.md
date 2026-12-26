Mode: `mock`, 200 questions, seed 13. Brackets are 95% bootstrap intervals.

### A. Ingestion-time conflict detection

| Condition | Contaminated contexts | Detection P / R | Reviews | Correct (answerable) | Abstention F1 | AURC |
|---|---|---|---|---|---|---|
| unchecked | 0.525 [0.412, 0.637] | n/a / 0.000 | 0 | 0.231 [0.169, 0.300] | 0.750 | 0.486 |
| nli_tau_c_0.3 | 0.100 [0.037, 0.175] | 0.471 / 0.800 | 34 | 0.344 [0.269, 0.419] | 0.562 | 0.225 |
| nli_tau_c_0.4 | 0.100 [0.037, 0.175] | 0.471 / 0.800 | 34 | 0.344 [0.269, 0.419] | 0.562 | 0.225 |
| nli_tau_c_0.6 | 0.100 [0.037, 0.175] | 1.000 / 0.800 | 16 | 0.400 [0.325, 0.475] | 0.575 | 0.220 |

### B. Reranking (conflict check off)

| Corpus / reranker | Gold in top-k | MRR | Correct (answerable) | Selective accuracy | Coverage | Generation errors | s/query |
|---|---|---|---|---|---|---|---|
| clean/dense_only | 0.569 [0.494, 0.644] | 0.411 [0.344, 0.478] | 0.369 [0.294, 0.444] | 0.808 | 0.365 | 0 | 0.003 |
| clean/bge-reranker-base | 0.988 [0.969, 1.000] | 0.956 [0.925, 0.982] | 0.700 [0.631, 0.769] | 1.000 | 0.560 | 0 | 0.004 |
| clean/listwise_llm | 0.956 [0.919, 0.988] | 0.938 [0.900, 0.972] | 0.700 [0.631, 0.769] | 1.000 | 0.560 | 0 | 0.005 |
| contradictory/dense_only | 0.556 [0.475, 0.631] | 0.375 [0.312, 0.439] | 0.231 [0.169, 0.300] | 0.514 | 0.360 | 0 | 0.003 |
| contradictory/bge-reranker-base | 0.956 [0.919, 0.988] | 0.774 [0.728, 0.818] | 0.306 [0.231, 0.375] | 0.721 | 0.340 | 0 | 0.006 |
| contradictory/listwise_llm | 0.950 [0.912, 0.981] | 0.770 [0.723, 0.815] | 0.306 [0.231, 0.375] | 0.721 | 0.340 | 0 | 0.006 |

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
