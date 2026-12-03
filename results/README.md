# results/

Everything here is committed except model checkpoints (`*.pt`), which are gitignored. **Locked** folders are verified against an evaluation lock in `docs/`. Do not move, rename or edit them: the evaluators check their paths and hashes.

Start with `tables/final/results_tables.md` and `figures/ap_by_normlrt_quartile.png`. The plain-language summary is `docs/findings.md`.

## Main results

| Path | What it holds | Made by | Locked |
| --- | --- | --- | --- |
| `final_evaluation/` | Test predictions of every preregistered model (B0, B0-L, B1, M0, M1, A1 × 5 seeds) and their bootstrap metrics | `scripts/evaluate_final.py test` | Yes, `docs/final_evaluation.json` |
| `metrics.json` | Copy of the test metrics above; the results tables read it | same | Yes |
| `final_evaluation_validation/` | The same models' validation predictions (dry run before the test) | `scripts/evaluate_final.py validate` | Yes |
| `wide_deep/` | Post hoc wide-and-deep runs: weight sweep (`w1/weight2`, `weight5`, `weight10`), final W0/W1/WA1 × 5 seeds, logs, `sweep.json` | `pixi run -e training wide-deep-pipeline` | Yes, `docs/wide_deep_evaluation.json` |
| `wide_deep_evaluation_validation/` | Wide-and-deep dry run on validation | `wide-deep-evaluate validate` | Yes |
| `wide_deep_evaluation/` | Wide-and-deep test predictions and metrics (post hoc, reported alongside the preregistered results) | `wide-deep-evaluate test` | Yes |

## Baselines and pilot

| Path | What it holds | Made by |
| --- | --- | --- |
| `mean_baselines/` | Gene-average (B0) and cancer-type-average (B0-L) validation predictions | `scripts/run_mean_baselines.py` |
| `elastic_net/` | Elastic Net (B1) fitted models, per-gene settings and validation predictions | `pixi run -e training elastic-net` |
| `deepdep_pilot/` | Short CPU timing pilot that sized the DeepDEP training runs | `pixi run -e training deepdep-pilot` |

The preregistered DeepDEP training runs (M0, M1, A1) were made on Colab. Their checkpoints live in the two Colab archives that `scripts/evaluate_final.py` reads; their predictions are in `final_evaluation*/`.

## Tables and figures

| Path | What it holds | Made by |
| --- | --- | --- |
| `tables/final/` | Results tables: all metrics (Table 1), selectivity-aware DeepDEP minus each model (Table 2), results by subgroup (Table 3), and the post hoc wide-and-deep results (Tables 4–5). `results_tables.md` has all five. | `pixi run results-table` |
| `tables/deepdep_diagnosis/` | Training-only checks of why DeepDEP trails Elastic Net (biomarkers, representations, shared weights) | `pixi run -e training hypotheses` |
| `tables/selectivity/` | Why selectivity weighting barely helps: checks H2–H4 (`selectivity_hypotheses.md`) and H5–H6 (`selectivity_followup.md`), with their CSVs, and the table behind the quartile figure (`ap_by_selectivity.csv`) | `selectivity-hypotheses`, `selectivity-followup`, `results-table` |
| `figures/ap_by_normlrt_quartile.png` | Accuracy by selectivity group for every model, and the effect of emphasizing selective genes, written for a general audience | `pixi run results-table` |
| `figures/eda/` | Data overview figures (cohort by lineage, example gene effects, selectivity landscape, positives per line), each with its CSV | `pixi run eda` |
