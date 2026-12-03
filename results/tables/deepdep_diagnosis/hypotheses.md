# Training-only hypothesis checks

## H1. Strongest single expression biomarker per target

|  | genes | median_best_abs_spearman | best_biomarker_in_EN_inputs | best_biomarker_in_DeepDEP_inputs |
| --- | --- | --- | --- | --- |
| S Q1 | 382 | 0.19 | 0.534 | 0.537 |
| S Q2 | 383 | 0.191 | 0.535 | 0.522 |
| S Q3 | 382 | 0.188 | 0.563 | 0.526 |
| S Q4 | 386 | 0.193 | 0.591 | 0.539 |
| non-selective | 2330 | 0.207 | 0.578 | 0.547 |

Median best |Spearman| across all 19,218 protein-coding genes, and how often that gene is an input to each model.

## H2. 5-fold CV median per-gene r, ridge per target

|  | lineage only | EN input (top 5,000) | DeepDEP input (6,016) | DeepDEP input, 50 PCs |
| --- | --- | --- | --- | --- |
| S Q1 | 0.103 | 0.21 | 0.205 | 0.186 |
| S Q2 | 0.11 | 0.212 | 0.214 | 0.194 |
| S Q3 | 0.113 | 0.22 | 0.217 | 0.199 |
| S Q4 | 0.165 | 0.316 | 0.318 | 0.295 |
| non-selective | 0.13 | 0.245 | 0.245 | 0.224 |

Scaling and PCA here are fit on all training lines (unsupervised); the small optimism is the same for every column.

## H3. Same 50 components, per-gene vs fingerprint-shared coefficients (5-fold CV median r)

|  | per-gene coefficients (EN-like) | fingerprint-shared coefficients (DeepDEP-like) |
| --- | --- | --- |
| S Q1 | 0.191 | 0.147 |
| S Q2 | 0.202 | 0.168 |
| S Q3 | 0.204 | 0.179 |
| S Q4 | 0.297 | 0.269 |
| non-selective | 0.228 | 0.192 |

Fingerprint-shared coefficients are worse for 86% of targets.

## H4. CGP fingerprints

|  | value |
| --- | --- |
| targets | 4100.0 |
| distinct fingerprints | 4085.0 |
| targets sharing a fingerprint | 22.0 |
| median gene sets per target | 21.0 |
| share with ≤ 3 gene sets | 0.041 |

## H5. DeepDEP expression input, training lines

|  | value |
| --- | --- |
| median per-gene SD (unscaled) | 1.305 |
| largest per-gene mean | 14.295 |
| constant columns | 655.0 |
| r(train mean, Prep4DeepDEP CCLE mean) | 0.98 |
| median |train mean − CCLE mean| | 0.192 |
