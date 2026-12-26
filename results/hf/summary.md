Mode: `hf`, 200 questions, seed 13. Brackets are 95% bootstrap intervals.

### A. Ingestion-time conflict detection

| Condition | Contaminated contexts | Detection P / R | Reviews | Correct (answerable) | Abstention F1 | AURC |
|---|---|---|---|---|---|---|
| unchecked | 1.000 [1.000, 1.000] | n/a / 0.000 | 0 | 0.338 [0.263, 0.412] | 0.890 | 0.065 |
| nli_tau_c_0.3 | 0.000 [0.000, 0.000] | 0.625 / 1.000 | 32 | 0.500 [0.425, 0.581] | 0.500 | 0.000 |
| nli_tau_c_0.4 | 0.000 [0.000, 0.000] | 0.645 / 1.000 | 31 | 0.500 [0.425, 0.581] | 0.500 | 0.000 |
| nli_tau_c_0.6 | 0.000 [0.000, 0.000] | 0.741 / 1.000 | 27 | 0.512 [0.438, 0.588] | 0.506 | 0.000 |

### B. Reranking (conflict check off)

| Corpus / reranker | Gold in top-k | MRR | Correct (answerable) | Selective accuracy | Coverage | Generation errors | s/query |
|---|---|---|---|---|---|---|---|
| clean/dense_only | 1.000 [1.000, 1.000] | 0.861 [0.820, 0.898] | 0.444 [0.369, 0.525] | 1.000 | 0.355 | 34 | 5.790 |
| clean/bge-reranker-base | 1.000 [1.000, 1.000] | 0.997 [0.991, 1.000] | 0.394 [0.319, 0.469] | 1.000 | 0.315 | 33 | 5.490 |
| clean/listwise_llm | 0.850 [0.794, 0.900] | 0.672 [0.610, 0.731] | 0.431 [0.356, 0.512] | 1.000 | 0.345 | 33 | 15.767 |
| contradictory/dense_only | 1.000 [1.000, 1.000] | 0.756 [0.712, 0.801] | 0.338 [0.263, 0.412] | 0.947 | 0.285 | 21 | 2.579 |
| contradictory/bge-reranker-base | 1.000 [1.000, 1.000] | 0.811 [0.774, 0.849] | 0.287 [0.219, 0.362] | 0.902 | 0.255 | 31 | 2.613 |
| contradictory/listwise_llm | 0.912 [0.869, 0.950] | 0.636 [0.581, 0.692] | 0.306 [0.237, 0.381] | 0.875 | 0.280 | 27 | 15.250 |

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
