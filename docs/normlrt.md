# NormLRT: gene-level selectivity

Status: implemented and validated against the DepMap portal's R code. The cutoff and how NormLRT becomes a training weight or evaluation gene set are **not yet decided** (see "Open decisions").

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

`scripts/validate_normlrt.py` draws a seeded random sample of genes and computes NormLRT with both this module and `scripts/normlrt_reference.R`, which follows the portal's `LRT_test`. It then compares the results. Run on 200 genes (seed 189) over all 1,292 matched lines, with R 4.6.1 and sn 2.1.3:

| Check | Result |
| --- | --- |
| Genes compared | 200 / 200 |
| Normal log-likelihood, max abs. difference | 5.0e-6 (float32 storage) |
| NormLRT abs. difference, median / max | 1.3e-6 / 0.045 |
| Spearman correlation | 1.000000 |
| Genes above 100: Python / R / disagreements | 93 / 93 / 0 |
| R fits that needed the fixed-ν fallback | 0 |

The largest difference is SNAP23 (188.29 vs 188.34), where ν heads toward the skew-normal limit and is flagged `boundary`. Runtime is about 0.3 s per gene per core, so the full gene set takes roughly 8 minutes on 12 cores.

**This validation run used all matched cell lines, including future validation and test lines. Its output is a numerical check only and must not be used to choose genes, weights or thresholds.** It is written to the Git-ignored `data/processed/normlrt_validation.csv`.

To reproduce, install the R `sn` package and run:

    uv run python scripts/validate_normlrt.py --n-genes 200 --seed 189

## Open decisions

These need agreement before the selectivity table is used for training or evaluation.

1. **The cutoff.** With 1,292 lines, the sampled genes have a median NormLRT of about 97, and 93 of 200 exceed 100. A likelihood-ratio statistic for a fixed misfit grows roughly in proportion to the number of lines, and the threshold of 100 dates from much smaller cohorts. Applied here, it would label close to half the genome "strongly selective," which is not a useful priority set. The portal may also apply extra criteria we have not confirmed. Options include a cutoff scaled to cohort size, a fixed top-K by NormLRT, or NormLRT combined with a requirement that some training lines show strong dependency (e.g. a gene-effect threshold). Whatever we choose must be fixed using training lines only.
2. **Direction of skew.** Decide whether genes with α > 0 (tail toward growth advantage) count as selective dependencies. They probably should not.
3. **From statistic to training signal.** Choose between a capped continuous weight, a thresholded gene set, or a rank. See `CRISPR_Project.md` §4D.
4. **Missing values.** Training lines with NaN for a gene are dropped for that gene, so `n_obs` varies by gene. Decide whether genes with many missing training values are excluded.

## Leakage rules

- Compute the table that feeds training or evaluation only with `normlrt_table(Y, train_ids)`, after the split is fixed. Use the training IDs alone, not training plus validation.
- Persist that table next to the split IDs it came from.
- Do not tune the cutoff by looking at validation or test performance unless the protocol explicitly makes it a validation-selected hyperparameter.
