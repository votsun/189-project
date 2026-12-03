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
