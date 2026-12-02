# Final test results

Locked test evaluation: 192 lines, 1547 selective target genes, DeepDEP seeds 189–193, 10,000 paired bootstrap resamples over lines. Evaluation commit 2e435bb.

## Table 1. Test performance by model (↑ higher is better, ↓ lower is better)

| Model | Mean per-line AP (primary) ↑ | Precision@20 ↑ | Selective per-gene r ↑ | Selective per-line r ↑ | Per-line r (all targets) ↑ | Selective MSE ↓ | MSE (all targets) ↓ | MAE (all targets) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Per-gene training mean | 0.547 | 0.773 | n/a | 0.617 | 0.907 | 0.0516 | 0.0869 | 0.2054 |
| Per-lineage training mean | 0.572 | 0.807 | 0.179 | 0.639 | 0.910 | 0.0492 | 0.0843 | 0.2039 |
| Elastic Net | 0.614 | 0.853 | 0.281 | 0.676 | 0.915 | 0.0453 | 0.0795 | 0.1984 |
| Exp-DeepDEP (standard) | 0.554 ± 0.008 | 0.789 | 0.117 | 0.623 | 0.908 | 0.0507 | 0.0860 | 0.2053 |
| Selectivity-aware Exp-DeepDEP (2×) | 0.557 ± 0.007 | 0.784 | 0.151 | 0.625 | 0.908 | 0.0505 | 0.0855 | 0.2051 |
| Random-gene control (2×) | 0.555 ± 0.006 | 0.785 | 0.150 | 0.624 | 0.908 | 0.0506 | 0.0858 | 0.2053 |

Selective per-gene r excludes 350 genes with fewer than 3 positive test lines; it is undefined for the per-gene mean baseline, whose predictions are constant across lines.

## Table 2. Selectivity-aware Exp-DeepDEP (M1) minus each model: difference [95% CI]

| Comparison | Mean per-line AP (primary) | Precision@20 | Selective per-gene r | Selective per-line r | Per-line r (all targets) | Selective MSE | MSE (all targets) | MAE (all targets) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 − B0 (Per-gene training mean) | +0.0099 [+0.0059, +0.0142]* | +0.0109 [+0.0015, +0.0210]* | n/a | +0.0086 [+0.0051, +0.0125]* | +0.0014 [+0.0005, +0.0026]* | -0.0011 [-0.0017, -0.0006]* | -0.0014 [-0.0025, -0.0004]* | -0.0004 [-0.0012, +0.0003] |
| M1 − B1 (Elastic Net) | -0.0569 [-0.0627, -0.0509]* | -0.0690 [-0.0813, -0.0563]* | -0.1302 [-0.1495, -0.1112]* | -0.0506 [-0.0557, -0.0455]* | -0.0067 [-0.0075, -0.0060]* | +0.0052 [+0.0046, +0.0058]* | +0.0060 [+0.0053, +0.0067]* | +0.0066 [+0.0059, +0.0073]* |
| M1 − B0-L (Per-lineage training mean) | -0.0151 [-0.0218, -0.0083]* | -0.0232 [-0.0353, -0.0107]* | -0.0281 [-0.0536, -0.0053]* | -0.0136 [-0.0196, -0.0074]* | -0.0014 [-0.0024, -0.0002]* | +0.0013 [+0.0006, +0.0020]* | +0.0012 [+0.0002, +0.0022]* | +0.0012 [+0.0000, +0.0022]* |
| M1 − M0 (Exp-DeepDEP (standard)) | +0.0031 [+0.0017, +0.0045]* | -0.0058 [-0.0106, -0.0010]* | +0.0337 [-0.0089, +0.0401] | +0.0021 [+0.0010, +0.0032]* | +0.0004 [+0.0001, +0.0007]* | -0.0002 [-0.0004, -0.0001]* | -0.0005 [-0.0008, -0.0002]* | -0.0003 [-0.0005, -0.0000]* |
| M1 − A1 (Random-gene control (2×)) | +0.0023 [+0.0010, +0.0034]* | -0.0015 [-0.0059, +0.0030] | +0.0010 [-0.0072, +0.0073] | +0.0011 [-0.0001, +0.0020] | +0.0002 [-0.0001, +0.0004] | -0.0001 [-0.0002, +0.0001] | -0.0003 [-0.0005, +0.0000] | -0.0002 [-0.0004, +0.0000] |

Primary comparison: M1 minus M0 mean per-line AP. * = 95% CI excludes 0. For MSE/MAE a negative difference favours M1.

## Table 3. Mean per-line AP by stratum

| Grouping | Stratum | Test lines | Selective genes | B0 | B0-L | B1 | M0 | M1 | A1 | Best | M1 − M0 AP [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lineage | Biliary Tract | 6 | 1547 | 0.593 | 0.585 | 0.616 | 0.588 | 0.588 | 0.584 | B1 | -0.0000 [-0.0020, +0.0022] |
| Lineage | Bladder/Urinary Tract | 5 | 1547 | 0.572 | 0.584 | 0.624 | 0.570 | 0.573 | 0.571 | B1 | +0.0028 [-0.0021, +0.0086] |
| Lineage | Bone | 7 | 1547 | 0.513 | 0.521 | 0.576 | 0.516 | 0.514 | 0.517 | B1 | -0.0023 [-0.0066, +0.0018] |
| Lineage | Bowel | 12 | 1547 | 0.489 | 0.511 | 0.550 | 0.509 | 0.514 | 0.512 | B1 | +0.0048 [-0.0038, +0.0144] |
| Lineage | Breast | 10 | 1547 | 0.549 | 0.550 | 0.594 | 0.547 | 0.548 | 0.548 | B1 | +0.0002 [-0.0029, +0.0040] |
| Lineage | CNS/Brain | 19 | 1547 | 0.583 | 0.607 | 0.637 | 0.595 | 0.599 | 0.597 | B1 | +0.0044 [+0.0013, +0.0074]* |
| Lineage | Esophagus/Stomach | 14 | 1547 | 0.562 | 0.567 | 0.617 | 0.568 | 0.569 | 0.571 | B1 | +0.0015 [-0.0067, +0.0091] |
| Lineage | Head and Neck | 10 | 1547 | 0.584 | 0.633 | 0.649 | 0.584 | 0.581 | 0.578 | B1 | -0.0030 [-0.0069, +0.0011] |
| Lineage | Lung | 19 | 1547 | 0.564 | 0.560 | 0.627 | 0.562 | 0.562 | 0.560 | B1 | -0.0002 [-0.0035, +0.0031] |
| Lineage | Lymphoid | 14 | 1547 | 0.527 | 0.621 | 0.657 | 0.561 | 0.565 | 0.555 | B1 | +0.0043 [-0.0012, +0.0096] |
| Lineage | Myeloid | 6 | 1547 | 0.531 | 0.569 | 0.597 | 0.546 | 0.549 | 0.542 | B1 | +0.0031 [-0.0022, +0.0088] |
| Lineage | Ovary/Fallopian Tube | 9 | 1547 | 0.548 | 0.555 | 0.609 | 0.545 | 0.547 | 0.549 | B1 | +0.0014 [-0.0034, +0.0065] |
| Lineage | Pancreas | 11 | 1547 | 0.477 | 0.485 | 0.567 | 0.489 | 0.495 | 0.494 | B1 | +0.0060 [-0.0021, +0.0146] |
| Lineage | Peripheral Nervous System | 6 | 1547 | 0.491 | 0.582 | 0.590 | 0.488 | 0.491 | 0.489 | B1 | +0.0036 [-0.0001, +0.0063] |
| Lineage | Skin | 11 | 1547 | 0.555 | 0.609 | 0.642 | 0.557 | 0.563 | 0.564 | B1 | +0.0061 [-0.0014, +0.0125] |
| Lineage | Soft Tissue | 7 | 1547 | 0.583 | 0.590 | 0.632 | 0.588 | 0.597 | 0.596 | B1 | +0.0087 [+0.0027, +0.0146]* |
| Lineage | Uterus | 6 | 1547 | 0.497 | 0.506 | 0.557 | 0.503 | 0.510 | 0.504 | B1 | +0.0071 [-0.0004, +0.0152] |
| Model type | Cell Line | 179 | 1547 | 0.560 | 0.582 | 0.623 | 0.564 | 0.566 | 0.563 | B1 | +0.0023 [+0.0011, +0.0035]* |
| Model type | Organoid | 13 | 1547 | 0.362 | 0.428 | 0.481 | 0.415 | 0.430 | 0.438 | B1 | +0.0146 [+0.0028, +0.0244]* |
| Growth pattern | Adherent | 144 | 1547 | 0.563 | 0.579 | 0.621 | 0.563 | 0.565 | 0.563 | B1 | +0.0020 [+0.0007, +0.0034]* |
| Growth pattern | Dome | 13 | 1547 | 0.362 | 0.428 | 0.481 | 0.415 | 0.430 | 0.438 | B1 | +0.0146 [+0.0028, +0.0244]* |
| Growth pattern | Mixed | 6 | 1547 | 0.605 | 0.620 | 0.645 | 0.614 | 0.618 | 0.618 | B1 | +0.0045 [+0.0011, +0.0078]* |
| Growth pattern | Spheroid | 6 | 1547 | 0.573 | 0.566 | 0.592 | 0.567 | 0.566 | 0.566 | B1 | -0.0010 [-0.0044, +0.0014] |
| Growth pattern | Suspension | 23 | 1547 | 0.529 | 0.596 | 0.643 | 0.554 | 0.558 | 0.549 | B1 | +0.0041 [+0.0006, +0.0075]* |
| Selective-gene NormLRT quartile | Q1 | 192 | 387 | 0.608 | 0.623 | 0.647 | 0.612 | 0.614 | 0.611 | B1 | +0.0021 [+0.0004, +0.0038]* |
| Selective-gene NormLRT quartile | Q2 | 192 | 387 | 0.607 | 0.629 | 0.656 | 0.614 | 0.618 | 0.617 | B1 | +0.0043 [+0.0023, +0.0062]* |
| Selective-gene NormLRT quartile | Q3 | 192 | 386 | 0.531 | 0.564 | 0.602 | 0.539 | 0.538 | 0.539 | B1 | -0.0010 [-0.0029, +0.0011] |
| Selective-gene NormLRT quartile | Q4 | 192 | 387 | 0.405 | 0.456 | 0.548 | 0.418 | 0.424 | 0.421 | B1 | +0.0058 [+0.0034, +0.0084]* |

Columns B0…A1 are model IDs (see Table 1 order). Strata with fewer than 5 test lines are not reported. Stratified results are exploratory.
