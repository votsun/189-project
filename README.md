# Cancer Gene Dependency Prediction

CS 189 bioinformatics project testing whether a selectivity-aware training objective improves predictions of cancer gene dependencies.

Using DepMap gene expression and CRISPR gene-effect data, we compared a standard DeepDEP model with a version that puts extra weight on *selective* genes, those that only some cancer cell lines depend on. An Elastic Net model and two simple averages serve as baselines. All models are evaluated on held-out cell lines, with selective dependency recovery assessed separately from overall accuracy. The protocol was fixed in advance ([`docs/protocol.md`](docs/protocol.md)).

## Results at a glance

| Model | Test AP (selective genes) |
| --- | --- |
| Average over all cell lines (B0) | 0.547 |
| DeepDEP, standard (M0) | 0.554 |
| DeepDEP, selectivity-aware (M1) | 0.557 |
| Average for the cancer type (B0-L) | 0.572 |
| DeepDEP, improved (W0, post hoc) | 0.607 |
| **Elastic Net (B1)** | **0.614** |

**Main conclusion: selectivity is the wrong thing to target, and how many cell lines show each dependency matters more.**
- **On the improved DeepDEP, emphasizing selective genes does nothing.** It scores the same with 10× weight on selective genes as with the same weight on random genes (0.607). On the published DeepDEP the gain was small: +0.003 AP over standard, +0.002 over the random-gene control.
- **Selective genes aren't the hard cases.** Per gene, more selective genes are predicted better by both the improved DeepDEP and Elastic Net. The hard cases are genes that few cell lines depend on.
- **More cell lines help.** Accuracy rises about 0.015 AP per doubling of training lines, while every reweighting and ranking objective we tried left it flat or lower.
- **Why DeepDEP lost.** The published DeepDEP mostly ignores expression: its pretrained 50-unit bottleneck has only 4 working units, and these often switch off during training. The improved DeepDEP replaces that bottleneck with a per-gene ridge and closes most of the gap to Elastic Net.
- These conclusions come from post hoc analyses, reported alongside the preregistered result rather than in place of it.

![Accuracy by selectivity group](results/figures/ap_by_normlrt_quartile.png)

More information at **[`docs/findings.md`](docs/findings.md)**. 
The tables are in [`results/tables/final/results_tables.md`](results/tables/final/results_tables.md). 
[`results/README.md`](results/README.md) explains every results folder
[`docs/README.md`](docs/README.md) explains what each documentation file covers
[`docs/models.md`](docs/models.md) explains each model tested

## Getting started

The split, the selectivity results and the model inputs are committed, so you **do not** rerun those steps. You only rebuild the large data matrices that are too big for Git.

1. **Install [pixi](https://pixi.sh)**, then run `pixi install` in the repository. This creates the Python and R environment pinned in `pixi.lock`.
2. **Download the DepMap data** (public release Q3 2026, <https://depmap.org/portal/data_page/?tab=allData>) into `data/initial/`:
   - `CRISPRGeneEffect.csv`
   - `CRISPRGeneDependency.csv`
   - `Model.csv`
   - `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`
3. **Build the aligned matrices** in `data/processed/` (a few minutes):
   ```
   pixi run jupyter nbconvert --to notebook --execute --inplace notebooks/01_depmap_data_preparation.ipynb
   ```
   You can also open the notebook with `pixi run lab` and run all cells. It should report 1,292 matched models.
4. **Build the DeepDEP expression input** from the committed gene list. This needs no internet and no R:
   ```
   pixi run deepdep-expression
   ```
5. **Check everything:**
   ```
   pixi run test
   ```
   The integration tests in `tests/test_model_inputs.py` confirm that your matrices line up with the committed split, target genes and fingerprints.
6. **Install the TCGA expression encoder (needed for the published DeepDEP, M0/M1/A1).** DeepDEP's expression encoder starts from weights pretrained on TCGA tumours. They are not in Git (GPL-3.0 code from another project, 25 MB), and the Code Ocean code export leaves them out.
   - Download the Code Ocean v1 capsule (<https://codeocean.com/capsule/7914207/tree/v1>) *including its `data/` folder*, and unpack it at the repo root as `capsule-7914207/` (gitignored).
   - Copy the pickle into `data/external/deepdep/`. Keep the capsule copy.
   - Convert it to the NumPy file the models load:
   ```
   mkdir -p data/external/deepdep
   cp -n capsule-7914207/data/premodel_tcga_exp_500_200_50.pickle data/external/deepdep/
   pixi install --locked -e training
   pixi run --locked -e training python scripts/prepare_deepdep_weights.py data/external/deepdep/premodel_tcga_exp_500_200_50.pickle
   ```
   The converter refuses any file whose SHA-256 is not `14747e39…a4e7` (the verified Code Ocean file). It writes `data/external/deepdep_tcga_expression_encoder.npz`, which must have SHA-256 `1f5e665d…8505`, the hash recorded in `docs/final_evaluation.json`. The final evaluator checks this hash, and `scripts/train_deepdep.py` stops with an error if the file is missing. The improved DeepDEP does not need it.

Models load all data through `depsel.data` (see [`docs/model_inputs.md`](docs/model_inputs.md)). Commands marked `-e training` use the training environment (PyTorch, scikit-learn); install it once with `pixi install --locked -e training`.

## The preregistered pipeline

**Baselines.**
- `pixi run python scripts/run_mean_baselines.py` fits the gene and cancer-type averages on the training split. Validation predictions and metrics go to `results/mean_baselines/`.
- `pixi run --locked -e training elastic-net` fits Elastic Net. It tunes each target on the validation split and saves the fitted models, settings, validation predictions and metrics under `results/elastic_net/`.

**DeepDEP.**
- `pixi run --locked -e training deepdep-pilot` is a short CPU pilot: unweighted MSE on 64 batches, saving validation predictions, metrics and timing under `results/deepdep_pilot/`.
- `pixi run --locked -e training deepdep-train --seed 189 --device cpu` trains the standard model (M0).
  - It visits every measured training pair each epoch, validates after every epoch, and stops after three epochs without improving validation MSE or at 100 epochs.
  - It saves `latest.pt` after each epoch and exports `best.pt`, validation predictions and metrics to `results/deepdep_m0/seed189/`. Add `--resume` to continue a run.
  - In a CUDA notebook environment, run `PYTHONPATH=src python scripts/train_deepdep.py --seed 189 --device cuda` from the project directory.
- Add `--selective-weight 2` for the selectivity-aware model (M1). Pairs involving selective targets get twice the weight; the validation metrics and stopping rule are unchanged. Results go to `results/deepdep_m1/weight2/seed189/`.
- Add `--random-gene-control` alongside `--selective-weight 2` for the control (A1). It puts the same weight on a fixed random set of 1,547 targets and still scores validation on the selective set. Results go to `results/deepdep_a1/weight2/seed189/`.

**Final evaluation.** `scripts/evaluate_final.py` verifies the saved checkpoints and inputs against `docs/final_evaluation.json`, then scores the test split once:
```
pixi run --locked -e training python scripts/evaluate_final.py test
```
It expects both Colab ZIPs in the repo root and the seed-189 DeepDEP downloads in `~/Downloads` (override with `--seed189-dir`). It saves predictions and bootstrap results in `results/final_evaluation/` and refuses to rerun once they exist. This has already been run.

**Tables and figures.**
- `pixi run results-table` writes `results/tables/final/` and the selectivity figure.
- `pixi run eda` writes the data overview figures in `results/figures/eda/`.

## Post hoc analyses

These were planned after the preregistered test results were seen. They are reported separately and never modify `results/final_evaluation/`.

**Improved DeepDEP (wide and deep).** `--architecture wide-deep` replaces DeepDEP's TCGA expression encoder with a frozen per-gene ridge regression on 50 expression summary components fit on the training lines. DeepDEP's fingerprint encoder and predictor learn the remainder. It trains W0, or W1/WA1 with the weighting flags. The full pipeline takes about 35–45 minutes on an Apple-silicon GPU: a weight sweep at 2×, 5× and 10× on seed 189, then W0, W1 and WA1 × seeds 189–193.

```bash
pixi run --locked -e training wide-deep-pipeline                        # results/wide_deep/
pixi run --locked -e training wide-deep-evaluate freeze --reporting alongside
pixi run --locked -e training wide-deep-evaluate validate               # dry run on validation
git add docs/wide_deep_evaluation.json && git commit                    # lock before the test split
pixi run --locked -e training wide-deep-evaluate test                   # once; results/wide_deep_evaluation/
```

The test step has already been run and refuses to run again. Background and results: [`docs/deepdep_paper_issues.md`](docs/deepdep_paper_issues.md) §8.

**Diagnostics and hypothesis checks** (training and validation data only):

| Command | What it checks | Output |
| --- | --- | --- |
| `pixi run --locked -e training python scripts/diagnose_deepdep_collapse.py` | Active bottleneck units in the published encoder (needs the capsule data) | printed |
| `pixi run --locked -e training hypotheses` | Why DeepDEP trails Elastic Net: biomarkers, representations, shared weights | `results/tables/deepdep_diagnosis/` |
| `pixi run --locked -e training selectivity-hypotheses` | Why selectivity weighting barely helps: more lines (H2), weighting dependent lines (H3), genotype-defined genes (H4) | `results/tables/selectivity/` |
| `pixi run --locked -e training selectivity-followup` | Dependent-line counts (H5) and a ranking loss (H6) | `results/tables/selectivity/` |

Checkpoints (`*.pt`) are gitignored. Everything else under `results/` is committed.

## What is committed and what is generated

| Output | Location | In Git? | How you get it |
| --- | --- | --- | --- |
| Raw DepMap files | `data/initial/` | No | Download (step 2) |
| Aligned expression, gene effect, dependency probability, metadata (matrices of 124 to 135 MB each) | `data/processed/` | No: above GitHub's 100 MB file limit | Notebook (step 3) |
| DeepDEP-ordered expression (6,016 genes, 38 MB) | `data/processed/expression_deepdep6016.parquet` | No | `pixi run deepdep-expression` (step 4) |
| Train/validation/test split | `splits/` | Yes | Committed |
| Training-only selectivity table and the 1,578 selective genes | `selectivity/` | Yes | Committed |
| 4,100 target genes, CGP fingerprints, DeepDEP expression gene list | `model_inputs/` | Yes | Committed |
| DeepDEP Code Ocean capsule (code and data) | `capsule-7914207/` | No: third-party, GPL-3.0 | Download (step 6) |
| TCGA expression encoder (pickle and converted `.npz`) | `data/external/deepdep/`, `data/external/deepdep_tcga_expression_encoder.npz` | No | Step 6 |
| Predictions, metrics, tables and figures | `results/` (see [`results/README.md`](results/README.md)) | Yes | Committed |
| Model checkpoints (`*.pt`, up to ~100 MB each) | `results/**/` | No: gitignored | Training scripts |

## Rebuilding the committed outputs (maintainers only)

These steps produced the committed files. Rerun them only to deliberately change or re-verify the protocol; any change must be committed together with the reason.

```
pixi run make-split --check        # confirm the split reproduces (no files written)
pixi run make-split                # rewrite splits/ (seed 189)
pixi run selectivity --n-jobs 10   # rewrite selectivity/ (about 9 min; deterministic)
pixi run model-inputs              # rewrite model_inputs/ and the DeepDEP expression matrix
pixi run validate-normlrt          # compare Python NormLRT with the R reference (check only)
```

The order is notebook → `make-split` → `selectivity` → `model-inputs`. Each step reads the previous step's committed output.

`model-inputs` downloads two external references, both pinned and hash-checked: DeepDEP's reference files (a fixed Prep4DeepDEP commit) and HGNC's gene-symbol history (the 2026-10-06 monthly archive). A rebuild therefore reproduces `model_inputs/` exactly.

## Environment

pixi installs Python and R, with all packages, from conda-forge. Run commands with `pixi run <command>` or inside `pixi shell`. Other tasks: `pixi run test` (tests) and `pixi run lab` (JupyterLab). Supported platforms are macOS (Apple silicon and Intel), Linux x86-64 and Windows x86-64.

## Project structure

```
189-project/
├── data/                                  # not in Git; see "Getting started"
│   ├── initial/                           # raw DepMap downloads
│   ├── external/                          # Prep4DeepDEP and HGNC references; TCGA encoder (deepdep/ and .npz, step 6)
│   └── processed/                         # aligned matrices (notebook, model-inputs)
├── capsule-7914207/                       # not in Git; DeepDEP Code Ocean v1 capsule (step 6)
├── docs/
│   ├── README.md                          # index of the docs
│   ├── findings.md                        # start here: plain-language summary of the results
│   ├── models.md                          # what each model is, including the wide-and-deep DeepDEP
│   ├── protocol.md                        # preregistered protocol; §11 logs the post hoc analyses
│   ├── deepdep_paper_issues.md            # why DeepDEP trails Elastic Net, and the wide-and-deep fix
│   ├── splits.md                          # split rules and the locked selective-gene definition
│   ├── normlrt.md                         # NormLRT method and validation against R
│   ├── model_inputs.md                    # target genes and model inputs
│   ├── literature.md                      # prior work
│   ├── final_evaluation.json              # lock for the preregistered test evaluation (do not edit)
│   ├── final_evaluation_location.json     # where the locked results live (do not edit)
│   └── wide_deep_evaluation.json          # lock for the post hoc wide-and-deep test evaluation (do not edit)
├── notebooks/
│   └── 01_depmap_data_preparation.ipynb   # match and align the DepMap files
├── scripts/
│   ├── make_split.py                      # pixi run make-split
│   ├── compute_selectivity.py             # pixi run selectivity
│   ├── prepare_model_inputs.py            # pixi run model-inputs (maintainers)
│   ├── build_deepdep_expression.py        # pixi run deepdep-expression
│   ├── export_prep4deepdep.R              # converts DeepDEP's .RData references to text
│   ├── validate_normlrt.py                # pixi run validate-normlrt
│   ├── normlrt_reference.R                # DepMap portal NormLRT in R (validation only)
│   ├── prepare_deepdep_weights.py         # TCGA encoder pickle -> data/external/*.npz (step 6)
│   ├── run_mean_baselines.py              # gene and cancer-type averages (B0, B0-L)
│   ├── train_elastic_net.py               # pixi run -e training elastic-net (B1)
│   ├── run_deepdep_pilot.py               # pixi run -e training deepdep-pilot
│   ├── train_deepdep.py                   # pixi run -e training deepdep-train (M0/M1/A1, W0/W1/WA1)
│   ├── evaluate_final.py                  # preregistered test evaluation (locked)
│   ├── run_wide_deep_pipeline.py          # pixi run -e training wide-deep-pipeline (post hoc)
│   ├── evaluate_wide_deep.py              # pixi run -e training wide-deep-evaluate (post hoc)
│   └── diagnose_deepdep_collapse.py       # bottleneck activity checks (post hoc)
├── model_inputs/                          # 4,100 target genes, CGP fingerprints, DeepDEP expression gene list
├── results/
│   ├── README.md                          # what each results folder holds and which command made it
│   ├── final_evaluation/                  # preregistered test predictions and metrics (locked)
│   ├── final_evaluation_validation/       # the same models on validation (locked)
│   ├── metrics.json                       # preregistered test metrics (locked)
│   ├── wide_deep/                         # wide-and-deep weight sweep and final runs (locked)
│   ├── wide_deep_evaluation/              # wide-and-deep test predictions and metrics (locked)
│   ├── wide_deep_evaluation_validation/   # wide-and-deep on validation (locked)
│   ├── mean_baselines/                    # B0 and B0-L validation predictions
│   ├── elastic_net/                       # B1 fitted models and validation predictions
│   ├── deepdep_pilot/                     # CPU timing pilot
│   ├── tables/
│   │   ├── final/                         # results Tables 1–5 (results_tables.md has all five)
│   │   ├── deepdep_diagnosis/             # why DeepDEP trails Elastic Net
│   │   └── selectivity/                   # why selectivity weighting barely helps (H2–H6)
│   └── figures/
│       ├── ap_by_normlrt_quartile.png     # main figure: accuracy by selectivity group
│       └── eda/                           # data overview figures
├── selectivity/                           # training-only NormLRT table and the 1,578 selective genes
├── splits/                                # locked train/validation/test split (seed 189)
├── src/
│   ├── depsel/
│   │   ├── data.py                        # loaders for all model inputs
│   │   ├── deepdep_inputs.py              # builds the DeepDEP-ordered expression matrix
│   │   ├── gene_ids.py                    # map old gene symbols to DepMap columns via HGNC
│   │   ├── normlrt.py                     # NormLRT (Python port of the DepMap portal code)
│   │   ├── selectivity.py                 # training-only selectivity table and gene selection
│   │   ├── splits.py                      # patient-grouped, lineage-stratified split
│   │   ├── elastic_net.py                 # Elastic Net baseline (locked)
│   │   ├── deepdep.py                     # Exp-DeepDEP (locked)
│   │   ├── deepdep_wide.py                # wide-and-deep Exp-DeepDEP (post hoc)
│   │   ├── evaluation.py                  # validation metrics (locked)
│   │   ├── final_metrics.py               # test metrics and paired bootstrap (locked)
│   │   └── provenance.py                  # file hashes, git and package versions for output records
│   └── visualization/
│       ├── style.py                       # shared colours, names and plot style
│       ├── results_table.py               # pixi run results-table
│       ├── eda.py                         # pixi run eda
│       ├── hypotheses.py                  # pixi run -e training hypotheses
│       ├── selectivity_hypotheses.py      # pixi run -e training selectivity-hypotheses
│       └── selectivity_followup.py        # pixi run -e training selectivity-followup
├── tests/                                 # unit tests (pixi run test)
├── pixi.lock                              # locked environment
├── pyproject.toml                         # package, pixi environment and tasks
└── README.md
```
