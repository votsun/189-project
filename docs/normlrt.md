# NormLRT: gene-level selectivity

Status: implemented, validated against the DepMap portal's R code, and computed on the training split (seed 189). The selective-gene definition is locked (`docs/splits.md`). The loss weighting is proposed in `docs/protocol.md`.

## What it measures

For one gene, take its CRISPR gene-effect scores across a cohort of cell lines and fit two distributions by maximum likelihood:

- a normal distribution, and
- an Azzalini skew-t distribution with location ξ, scale ω, slant α and degrees of freedom ν.

The statistic is

    NormLRT = 2 · (log L_skew-t − log L_normal).

A gene that is equally (non-)essential everywhere has roughly normal scores and a small NormLRT. A gene that a subset of lines depends on strongly has a long tail toward negative scores. That tail fits a skewed, heavy-tailed distribution much better and gives a large NormLRT. The test does not care about the direction of the skew, so long positive tails also score high. The fitted `alpha` tells the two apart: negative means the tail runs toward stronger dependency.

NormLRT describes a gene **within a cohort**. It is not a label for any single cell line, and it says nothing about whether a particular held-out line depends on the gene.

## Sources

- McDonald et al., *Cell* 2017 (Project DRIVE) introduced the statistic. Dempster et al. used it to define "strongly selective dependencies."
- DepMap portal implementation, posted by DepMap staff: <https://gist.github.com/pgm/92bf5b9e3c80187da1ed14618abc4dc9> (`LRT.R`), discussed in <https://forum.depmap.org/t/normlrt-code-availability/436>. It uses `sn::selm(data ~ 1, family = "ST")` and `MASS::fitdistr(x, "normal")`. Missing values are dropped first, and fewer than 10 remaining values returns NA. If the default fit errors, it retries with ν fixed at 2, 5, 10, 25, 50, 100, 250, 500, 1000 and then releases ν.
- DepMap staff on the forum describe the portal's "strongly selective" flag as NormLRT > 100: <https://forum.depmap.org/t/strongly-selective-skewed-lrt-values/155>. Staff also note that the skew-t fit is not very robust: different R versions gave correlated but sometimes quite different values.

## Implementation

`src/depsel/normlrt.py` is a Python port, so the pipeline stays in one language and one environment.

- `normlrt(values)` computes the statistic for one vector.
- `normlrt_table(gene_effect, train_ids, n_jobs=...)` computes it for every gene. **`train_ids` is required**, so that selectivity is never estimated on validation or test lines by accident.

Where it matches the portal code:

- Normal log-likelihood at the MLE, with variance denominator *n* (as `fitdistr` does).
- Skew-t density and parameter bounds as in `sn::st.mple`: ω, ν ≥ eps^0.25 and α unbounded.
- Missing values are dropped before the 10-observation minimum is applied.
- The statistic includes the factor of 2.

Where it deviates:

1. **Optimiser and starting points.** `sn` runs `nlminb` once from its own preliminary fit. This port runs L-BFGS-B from three starts and also from every portal fallback ν, then keeps the highest likelihood. The portal uses the fallback only when the default fit errors. The goal is to land on the true maximum more reliably, since the R fit is known to be unstable. One of the starts is the normal limit (α = 0, large ν), so NormLRT is never meaningfully negative.
2. **ν capped at 10⁶.** Beyond this cap the skew-t is numerically identical to the skew-normal.
3. **Constant vectors** return NaN with status `constant` instead of an optimiser error.

Each gene's `status` is one of: `ok`; `boundary` (|α| > 1000 or ν > 1000, the same rule `sn` uses); `too_few_observations`; `constant`; or `skew_t_fit_failed`.

## Validation against R

`scripts/validate_normlrt.py` (`pixi run validate-normlrt`) draws a seeded random sample of genes and computes NormLRT with both this module and `scripts/normlrt_reference.R`, which follows the portal's `LRT_test`. It then compares the results. Both runs below used 200 genes (seed 189) over all 1,292 matched lines, with sn 2.1.3. Only the R build differed.

| Check | R 4.6.1 (Homebrew) | R 4.5.3 (conda-forge, pixi env) |
| --- | --- | --- |
| Genes compared | 200 / 200 | 200 / 200 |
| Normal log-likelihood, max abs. difference | 5.0e-6 | 5.0e-6 |
| Genes where both reach the same optimum | 199 | 69 |
| Genes where R stops at a lower skew-t likelihood | 0 (1 at 0.02) | 131 |
| Genes where Python stops at a lower likelihood | 0 | 0 |
| R NormLRT < 0 (impossible at the true maximum) | 0 | 4 |
| Spearman correlation | 1.000000 | 0.970 |
| Genes above 100: Python / R | 93 / 93 | 93 / 83 |

The Python values were identical in both runs. Under R 4.6.1 the two implementations agree to about 1e-6, apart from SNAP23 (188.29 vs 188.34), where ν heads toward the skew-normal limit. Under conda-forge's R 4.5.3, `sn`'s `nlminb` fit stops at a non-optimal point for most genes. It prints `score(dp)` diagnostics with a non-zero gradient, and Python finds a higher likelihood every time. This is the version sensitivity DepMap staff describe: running the LRT code on newer R and library versions gives different results, so the portal computes it in a frozen Docker image (<https://forum.depmap.org/t/how-the-genes-annotated-as-strongly-selected-were-calculated/2430>). For this reason the Python port, not the R script, is the implementation the pipeline uses. The useful R check is one-sided: Python should never find a lower skew-t likelihood than R, and the two should agree wherever R converges.

The pixi environment pins `r-base 4.5.*` because conda-forge does not yet build `r-mass` for R 4.6.

Runtime is about 0.3 s per gene per core, so the full gene set takes roughly 8 minutes on 12 cores.

**This validation run used all matched cell lines, including future validation and test lines. Its output is a numerical check only and must not be used to choose genes, weights or thresholds.** It is written to the Git-ignored `data/processed/normlrt_validation.csv`.

To reproduce (the pixi environment includes R, `sn` and `MASS`):

    pixi run validate-normlrt --n-genes 200 --seed 189

## Training-only results (split seed 189)

The training table has 893 lines and 18,434 genes. Every fit succeeded: 18,269 `ok` and 165 `boundary`. NormLRT quantiles are 10%: 22.9, 50%: 66.0, 90%: 169.8 and 99%: 416.0. The median is lower than the roughly 97 seen on all 1,292 lines, as expected for a statistic that grows with cohort size.

Known biology, checked on training data only:

| Gene | NormLRT (rank) | α | Dependent training lines | What the criteria do |
| --- | --- | --- | --- | --- |
| SOX10 | 1103 (2) | −0.84 | 16% | kept |
| NRAS | 981 (5) | −1.02 | 8% | kept |
| FOXA1 | 929 (7) | −0.94 | 5% | kept |
| CTNNB1 | 902 (9) | −2.07 | 17% | kept |
| BRAF | 825 (16) | −1.75 | 10% | kept |
| ESR1 | 686 (36) | −0.62 | 1.5% | kept |
| KRAS | 591 (63) | −3.24 | 60% | kept only if the common-essential cap is above 0.6 |
| TP53 | 636 (44) | +2.19 | 0.4% | removed: tail toward growth advantage |
| RPL3 | 230 (898) | +1.15 | 99% | removed: common essential |

NormLRT alone would admit TP53 and RPL3. The skew-direction and dependent-line criteria remove them, which is why the selection combines them. Because of KRAS and CDK4 (62%), a common-essential cap of 50% is too strict.

Number of genes passing each combination, all with α < 0:

| min. dependent lines | max. fraction dependent | any NormLRT | ≥ 100 | ≥ 200 | ≥ 300 | ≥ 500 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.9 | 10,015 | 3,322 | 992 | 397 | 101 |
| 5 | 0.9 | 6,050 | 2,073 | 784 | 365 | 100 |
| 9 (1% of train) | 0.9 | 4,768 | 1,578 | 632 | 314 | 94 |
| 18 (2% of train) | 0.9 | 3,495 | 1,080 | 433 | 222 | 76 |

The JSON manifest also has the same grid with a 0.5 cap.

## Open decisions

1. ~~Selective-gene thresholds.~~ **Decided:** NormLRT ≥ 100, α < 0, at least 9 dependent training lines and at most 90% dependent, which gives 1,578 genes. See `docs/splits.md`.
2. **From statistic to training signal.** Proposed: a bounded, thresholded weight on S. See `docs/protocol.md` §5.
3. **Missing values.** Training lines with NaN for a gene are dropped for that gene, so `n_obs` varies by gene. Decide whether genes with many missing training values are excluded.

## Leakage rules and the training-only table

The table that feeds training and evaluation comes from `pixi run selectivity`, which calls `scripts/compute_selectivity.py` and `depsel.selectivity.selectivity_table`. That script:

- reads the committed split file (`splits/split_seed189.csv`) and keeps only models with `split == "train"`. Validation and test rows are dropped before any statistic is computed, and `selectivity_table` itself reads only training rows of the split it is given. A unit test sets every held-out value to an extreme and confirms the table is unchanged.
- computes NormLRT and the number of training lines with dependency probability > 0.5 for each gene;
- writes `selectivity/selectivity_train_seed<SEED>.parquet`, the selected genes (`selective_genes_seed<SEED>.csv`) and a JSON manifest. The manifest records the split file's SHA-256, input hashes, the git commit and package versions.

The result is deterministic. NormLRT uses no random numbers, and a unit test checks that the number of worker processes does not change the output.

Further rules:

- Use training lines only for the table, not training plus validation.
- Choose the selective-gene criteria (`depsel.selectivity.select_genes`) from the training-only table. Do not tune them on validation or test performance unless the protocol explicitly makes them validation-selected hyperparameters.
- The validation run described above used all lines. It is a numerical check only.
