# docs/

Start with **`findings.md`**.

| File | What it covers |
| --- | --- |
| `findings.md` | Plain-language summary of the project's results and why they came out that way |
| `models.md` | What each model is and how it works, including the wide-and-deep DeepDEP built for this project |
| `protocol.md` | The preregistered protocol: models, loss, metrics, statistics and leakage checklist. §11 logs every post hoc analysis in the order it was done. |
| `deepdep_paper_issues.md` | Why DeepDEP trails Elastic Net: the inactive bottleneck in the published model, its collapse in our retraining, the paper's comparisons, and the wide-and-deep fix |
| `splits.md` | How cell lines were split into training, validation and test, and how selective genes were defined |
| `normlrt.md` | The NormLRT selectivity score and its validation against the DepMap portal's R code |
| `model_inputs.md` | The 4,100 target genes and the model inputs (expression, CGP fingerprints, DeepDEP's gene list) |
| `literature.md` | Prior work used |

## Evaluation records

These JSON files are read by the evaluators. Do not edit them.

| File | Role |
| --- | --- |
| `final_evaluation.json` | Lock for the preregistered test evaluation: input, code and checkpoint hashes, metric settings |
| `final_evaluation_location.json` | Records that the final results live in `results/final_evaluation/` (moved from `data/results/`), and the hash of the evaluator after its output path was updated. The evaluator accepts that one change against the lock. |
| `wide_deep_evaluation.json` | Lock for the post hoc wide-and-deep test evaluation, committed before its test run. It records the chosen weight, checkpoints and the reporting decision (`alongside`). |
