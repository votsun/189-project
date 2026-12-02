# Cancer Gene Dependency Prediction

CS 189 bioinformatics project investigating whether a selectivity-aware training objective improves predictions of cancer gene dependencies.

Using DepMap gene expression and CRISPR gene-effect data, we will compare a standard DeepDEP model with a modified version that emphasizes genes whose effects vary across cancer cell lines. An Elastic Net model will serve as a baseline. Models will be evaluated on held-out cell lines, with selective dependency recovery assessed separately from overall prediction accuracy.

## Getting started (new users)

The split, the selectivity results and the model inputs are committed, so you **do not** run those steps. You only rebuild the large data matrices that are too big for Git.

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

Models then load all data through `depsel.data` (see `docs/model_inputs.md`).

Run `pixi run python scripts/run_mean_baselines.py` to fit the gene and lineage means on the training split. Validation predictions and metrics go to `results/mean_baselines/`.

To run the DeepDEP pilot, first [prepare the TCGA encoder weights](docs/model_inputs.md#4-deepdep-what-is-known-and-what-part-3-must-confirm). Then run:

```bash
pixi install --locked -e training
pixi run --locked -e training deepdep-pilot
```

The CPU pilot fits unweighted MSE on 64 batches of measured training pairs and saves validation predictions, metrics and timing under `results/deepdep_pilot/`.

Run `pixi run --locked -e training deepdep-train --seed 189 --device cpu` for the full unweighted DeepDEP baseline. It visits every measured training pair each epoch, validates after every epoch, and stops after three epochs without improving validation MSE or at 100 epochs. It saves `latest.pt` after each epoch and exports `best.pt`, validation predictions and metrics to `results/deepdep_m0/seed189/`. Add `--resume` to continue that run. In a CUDA-enabled notebook environment, run `PYTHONPATH=src python scripts/train_deepdep.py --seed 189 --device cuda` from the project directory.

Add `--selective-weight 2` to train the selectivity-weighted model with the same settings. This applies twice the weight to measured pairs involving selective targets and keeps the same validation metrics and stopping rule. Its results go to `results/deepdep_m1/weight2/seed189/`.

Add `--random-gene-control` alongside `--selective-weight 2` to fit A1. It applies the same weight to a fixed random set of 1,547 targets and scores validation on the original selective set. Its results go to `results/deepdep_a1/weight2/seed189/`.

Run `pixi run --locked -e training elastic-net` for the Elastic Net baseline. It tunes each target on the validation split and saves the fitted models, settings, validation predictions and metrics under `results/elastic_net/`.

The final evaluator uses `docs/final_evaluation.json` to verify the saved checkpoints and inputs. Run `pixi run --locked -e training python scripts/evaluate_final.py test` after the lock and location record are committed. The evaluator expects both Colab ZIPs in the repo root and the seed-189 DeepDEP downloads in `~/Downloads` (override with `--seed189-dir`). It saves the prediction matrices and bootstrap results in `results/final_evaluation/` and refuses to rerun if final results already exist.

## What is committed and what is generated

| Output | Location | In Git? | How you get it |
| --- | --- | --- | --- |
| Raw DepMap files | `data/initial/` | No | Download (step 2) |
| Aligned expression, gene effect, dependency probability, metadata (matrices of 124 to 135 MB each) | `data/processed/` | No: above GitHub's 100 MB file limit | Notebook (step 3) |
| DeepDEP-ordered expression (6,016 genes, 38 MB) | `data/processed/expression_deepdep6016.parquet` | No | `pixi run deepdep-expression` (step 4) |
| Train/validation/test split | `splits/` | Yes | Committed |
| Training-only selectivity table and the 1,578 selective genes | `selectivity/` | Yes | Committed |
| 4,100 target genes, CGP fingerprints, DeepDEP expression gene list | `model_inputs/` | Yes | Committed |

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
│   ├── external/                          # downloaded DeepDEP (Prep4DeepDEP) and HGNC references
│   └── processed/                         # aligned matrices (notebook, model-inputs)
├── docs/
│   ├── protocol.md                        # experimental protocol: models, loss, metrics, statistics, leakage checklist
│   ├── model_inputs.md                    # target genes and model inputs for Parts 3+
│   ├── splits.md                          # split rules and the locked selective-gene definition
│   └── normlrt.md                         # NormLRT method and validation against R
├── notebooks/
│   └── 01_depmap_data_preparation.ipynb   # match and align the DepMap files
├── scripts/
│   ├── make_split.py                      # pixi run make-split
│   ├── compute_selectivity.py             # pixi run selectivity
│   ├── prepare_model_inputs.py            # pixi run model-inputs (maintainers)
│   ├── build_deepdep_expression.py        # pixi run deepdep-expression
│   ├── export_prep4deepdep.R              # converts DeepDEP's .RData references to text
│   ├── validate_normlrt.py                # pixi run validate-normlrt
│   └── normlrt_reference.R                # DepMap portal NormLRT in R (validation only)
├── model_inputs/                          # 4,100 target genes, CGP fingerprints, DeepDEP expression gene list
├── results/                               # local model and evaluation outputs, ignored by Git
├── selectivity/                           # training-only NormLRT table and the 1,578 selective genes
├── splits/                                # locked train/validation/test split (seed 189)
├── src/
│   └── depsel/
│       ├── data.py                        # loaders for all model inputs (use these in Parts 3+)
│       ├── deepdep_inputs.py              # builds the DeepDEP-ordered expression matrix
│       ├── gene_ids.py                    # map old gene symbols to DepMap columns via HGNC
│       ├── normlrt.py                     # NormLRT (Python port of the DepMap portal code)
│       ├── selectivity.py                 # training-only selectivity table and gene selection
│       ├── splits.py                      # patient-grouped, lineage-stratified split
│       └── provenance.py                  # file hashes, git and package versions for output records
├── tests/                                 # unit tests (pixi run test)
├── pixi.lock                              # locked environment
├── pyproject.toml                         # package, pixi environment and tasks
└── README.md
```
