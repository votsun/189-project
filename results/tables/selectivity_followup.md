# Follow-up checks on selectivity (post hoc, validation only)

H5  Are the most selective genes hard because few lines depend on them? For
    each selective gene, count training lines with dependency probability > 0.5.
    Compare validation per-gene r of Elastic Net (B1) and the improved DeepDEP
    (W0, mean of 5 seeds) across bands of that count, within NormLRT quartiles.
H6  Does training on the ranking itself help? Per-line AP ranks genes within a
    cell line, but every model so far fits each gene with squared error. Start
    from the per-gene ridge (DeepDEP expression input, row-space features) and
    fine-tune with its own ridge objective plus λ × a listwise ranking loss
    (ListNet: softmax over a line's selective genes vs its dependent genes).
    λ and the stopping step are chosen on an inner 80/20 split of training
    lines; the ridge baseline is fit on the same 80%, and both are then scored
    once on validation. With λ = 0 the model stays at the ridge solution.

## H5. Accuracy by number of training lines that depend on the gene

| statistic | value |
| --- | --- |
| genes scored | 1194.0 |
| Spearman, NormLRT vs dependent lines (all selective) | -0.072 |
| Spearman, EN r vs dependent lines | 0.347 |
| Spearman, EN r vs dependent lines (Q4) | 0.393 |
| Spearman, EN r vs NormLRT (all) | 0.321 |

Spearman correlations over selective genes with ≥3 validation positives.

## H5. Median per-gene r by dependent-line band and NormLRT quartile

| band | quartile | genes | en_median_r | w0_median_r |
| --- | --- | --- | --- | --- |
| 1–10 | Q1 | 16 | 0.176 | 0.161 |
| 1–10 | Q2 | 16 | 0.156 | 0.136 |
| 1–10 | Q3 | 7 | 0.15 | 0.186 |
| 1–10 | Q4 | 11 | 0.34 | 0.308 |
| 11–25 | Q1 | 59 | 0.196 | 0.178 |
| 11–25 | Q2 | 66 | 0.217 | 0.212 |
| 11–25 | Q3 | 83 | 0.262 | 0.228 |
| 11–25 | Q4 | 97 | 0.289 | 0.296 |
| 26–50 | Q1 | 57 | 0.204 | 0.204 |
| 26–50 | Q2 | 45 | 0.225 | 0.19 |
| 26–50 | Q3 | 62 | 0.293 | 0.286 |
| 26–50 | Q4 | 66 | 0.342 | 0.345 |
| 51–100 | Q1 | 48 | 0.27 | 0.253 |
| 51–100 | Q2 | 41 | 0.272 | 0.261 |
| 51–100 | Q3 | 51 | 0.311 | 0.301 |
| 51–100 | Q4 | 60 | 0.478 | 0.392 |
| >100 | Q1 | 129 | 0.296 | 0.279 |
| >100 | Q2 | 126 | 0.339 | 0.322 |
| >100 | Q3 | 80 | 0.401 | 0.368 |
| >100 | Q4 | 74 | 0.474 | 0.424 |

If the quartile pattern disappears within a band, selectivity matters only through the number of dependent lines.

## H6. Ranking loss on top of the per-gene ridge

| model | λ | best step | inner-validation AP | validation AP | learning rate | chosen on inner validation |
| --- | --- | --- | --- | --- | --- | --- |
| ridge (80% of training lines) | 0.0 | 0 | 0.6108 | 0.6073 | nan |  |
| ridge objective only (optimizer control) | 0.0 | 40 | 0.6108 | 0.6073 | 0.0 |  |
| ridge + ranking loss | 0.1 | 30 | 0.6118 | 0.6076 | 0.0 | yes |
| ridge + ranking loss | 0.3 | 30 | 0.6118 | 0.6075 | 0.0 |  |
| ridge + ranking loss | 1.0 | 20 | 0.6118 | 0.6078 | 0.0 |  |
| ridge + ranking loss | 3.0 | 20 | 0.6118 | 0.6078 | 0.0 |  |
| ridge objective only (optimizer control) | 0.0 | 150 | 0.6108 | 0.6073 | 0.0001 |  |
| ridge + ranking loss | 0.1 | 0 | 0.6108 | 0.6073 | 0.0001 |  |
| ridge + ranking loss | 0.3 | 0 | 0.6108 | 0.6073 | 0.0001 |  |
| ridge + ranking loss | 1.0 | 0 | 0.6108 | 0.6073 | 0.0001 |  |
| ridge + ranking loss | 3.0 | 0 | 0.6108 | 0.6073 | 0.0001 |  |

ListNet temperature 0.1; Adam, full batch, up to 400 steps, inner validation every 10 (step 0 = the ridge). Learning rate, λ and step chosen on inner validation (20% of training lines); validation scored once per run. λ = 0 is the ridge objective alone, which measures drift caused by the optimizer.
