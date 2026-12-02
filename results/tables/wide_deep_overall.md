## Table 4. Post hoc: wide-and-deep Exp-DeepDEP on the test split

| Model | Mean per-line AP (primary) ↑ | Precision@20 ↑ | Selective per-gene r ↑ | Selective per-line r ↑ | Per-line r (all targets) ↑ | Selective MSE ↓ | MSE (all targets) ↓ | MAE (all targets) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Per-gene training mean | 0.547 | 0.773 | n/a | 0.617 | 0.907 | 0.0516 | 0.0869 | 0.2054 |
| Per-lineage training mean | 0.572 | 0.807 | 0.179 | 0.639 | 0.910 | 0.0492 | 0.0843 | 0.2039 |
| Elastic Net | 0.614 | 0.853 | 0.281 | 0.676 | 0.915 | 0.0453 | 0.0795 | 0.1984 |
| Exp-DeepDEP (standard), locked | 0.554 ± 0.008 | 0.789 | 0.117 | 0.623 | 0.908 | 0.0507 | 0.0860 | 0.2053 |
| Selectivity-aware Exp-DeepDEP (2×), locked | 0.557 ± 0.007 | 0.784 | 0.151 | 0.625 | 0.908 | 0.0505 | 0.0855 | 0.2051 |
| Wide-and-deep Exp-DeepDEP (standard) | 0.607 ± 0.0002 | 0.838 | 0.270 | 0.671 | 0.915 | 0.0458 | 0.0796 | 0.1981 |
| Selectivity-aware wide-and-deep (10×) | 0.607 ± 0.0001 | 0.838 | 0.271 | 0.671 | 0.915 | 0.0457 | 0.0795 | 0.1979 |
| Wide-and-deep random-gene control (10×) | 0.607 ± 0.0001 | 0.838 | 0.271 | 0.671 | 0.915 | 0.0457 | 0.0795 | 0.1979 |

Post hoc, reported alongside Tables 1–3: designed after the locked evaluation was opened (docs/deepdep_paper_issues.md §8). Lock committed in 2175eae before the test split was scored; selective weight 10× chosen on validation. W rows are means over seeds 189–193; the other rows are the locked predictions, rescored with the same bootstrap.
