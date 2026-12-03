# Why selectivity weighting barely helps: post hoc checks (validation only)

Background: selective targets are 38% of genes, so 2×, 5× and 10× gene weights
already put 55%, 75% and 86% of the loss on them, yet W1 matched W0 and the
random-gene control (docs/deepdep_paper_issues.md §8). These checks use a
per-gene ridge on DeepDEP's 6,016-gene expression input (validation AP 0.613,
the same as Elastic Net). The ridge is fit on training lines and scored on the
192 validation lines with the locked metric code. The test split is not used.

H2  Is the limit the number of lines? Refit on 25/50/75/100% of training lines
    (3 random subsets per fraction below 100%). If accuracy is still rising at
    100%, more lines would help; if it is flat, the features are the limit.
H3  Is gene weighting aimed at the wrong data? Within each gene, upweight the
    training lines that depend on it (training probability > 0.5) by 2×, 5×
    or 10×, rescaled to mean weight 1 so the total regularization is unchanged.
    The ridge penalty is each gene's unweighted GCV choice.
H4  Can expression see the drivers? Elastic Net's validation per-gene r on
    the most selective quartile (Q4), for a hand-curated list of dependencies
    known to be defined by genotype (mutation, fusion, amplification, deletion
    or microsatellite instability) against the other Q4 genes.

## H2. Learning curve: per-gene ridge on fewer training lines

| fraction | lines | validation AP (mean) | validation AP (std) | selective MSE (mean) | selective MSE (std) | selective per-gene r (mean) | selective per-gene r (std) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 223 | 0.5803 | 0.0013 | 0.0483 | 0.0001 | 0.2296 | 0.0024 |
| 0.5 | 446 | 0.5972 | 0.0014 | 0.0466 | 0.0001 | 0.2667 | 0.0029 |
| 0.75 | 670 | 0.6061 | 0.0002 | 0.0457 | 0.0 | 0.287 | 0.0019 |
| 1.0 | 893 | 0.6119 | nan | 0.0451 | nan | 0.3014 | nan |

Mean (SD) over 3 random subsets per fraction; 100% is the full 893 lines.

## H3. Upweighting each gene's dependent training lines

| dependent-line weight | validation AP | selective MSE | selective per-gene r |
| --- | --- | --- | --- |
| 1 | 0.6119 | 0.0451 | 0.3014 |
| 2 | 0.6093 | 0.0461 | 0.2993 |
| 5 | 0.5989 | 0.0508 | 0.2884 |
| 10 | 0.5856 | 0.0573 | 0.2778 |

Weight 1 is the unweighted ridge. Weights are rescaled to mean 1 within each gene.

## H4. Elastic Net on the most selective genes (Q4): genotype-defined vs other

| Q4 genes scored | genotype-defined among them | median r, genotype-defined | median r, other Q4 | Mann-Whitney p |
| --- | --- | --- | --- | --- |
| 308 | 14 | 0.4918 | 0.3749 | 0.0258 |

Genotype-defined genes present in Q4 with ≥3 validation positives:

| gene | validation positives | Elastic Net per-gene r | genotype-defined |
| --- | --- | --- | --- |
| HRAS | 5 | 0.114 | HRAS mutation |
| NRAS | 18 | 0.288 | NRAS mutation |
| FGFR2 | 3 | 0.326 | FGFR2 amplification/fusion |
| MET | 4 | 0.41 | MET amplification/exon 14 |
| EGFR | 41 | 0.421 | EGFR mutation/amplification |
| SMARCA2 | 8 | 0.478 | SMARCA4 loss |
| MDM4 | 25 | 0.485 | TP53 wild type |
| ERBB2 | 38 | 0.499 | ERBB2 amplification |
| WRN | 16 | 0.522 | microsatellite instability |
| KRAS | 125 | 0.598 | KRAS mutation |
| FGFR1 | 23 | 0.644 | FGFR1 amplification |
| BRAF | 16 | 0.689 | BRAF V600 mutation |
| MDM2 | 78 | 0.731 | TP53 wild type |
| CTNNB1 | 35 | 0.801 | CTNNB1 mutation |
