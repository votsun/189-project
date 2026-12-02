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
6. **Install the TCGA expression encoder (required for any DeepDEP training or evaluation).** DeepDEP's expression encoder starts from weights pretrained on TCGA tumours. They are not in Git (GPL-3.0 code from another project, 25 MB), and the Code Ocean code export leaves them out.
   - Download the Code Ocean v1 capsule (<https://codeocean.com/capsule/7914207/tree/v1>) *including its `data/` folder*, and unpack it at the repo root as `capsule-7914207/` (gitignored).
   - Copy the pickle into `data/external/deepdep/`. Keep the capsule copy.
   - Convert it to the NumPy file the models load:
   ```
   mkdir -p data/external/deepdep
   cp -n capsule-7914207/data/premodel_tcga_exp_500_200_50.pickle data/external/deepdep/
   pixi install --locked -e training
   pixi run --locked -e training python scripts/prepare_deepdep_weights.py data/external/deepdep/premodel_tcga_exp_500_200_50.pickle
   ```
   The converter refuses any file whose SHA-256 is not `14747e39…a4e7` (the verified Code Ocean file). It writes `data/external/deepdep_tcga_expression_encoder.npz`, which must have SHA-256 `1f5e665d…8505`, the hash recorded in `docs/final_evaluation.json`. The final evaluator checks this hash, and `scripts/train_deepdep.py` stops with an error if the file is missing.

Models then load all data through `depsel.data` (see `docs/model_inputs.md`).

Run `pixi run python scripts/run_mean_baselines.py` to fit the gene and lineage means on the training split. Validation predictions and metrics go to `results/mean_baselines/`.

To run the DeepDEP pilot, first install the TCGA encoder (step 6; background in [`docs/model_inputs.md` §4](docs/model_inputs.md#4-deepdep-what-is-known-and-what-part-3-must-confirm)). Then run:

```bash
pixi install --locked -e training
pixi run --locked -e training deepdep-pilot
```

The CPU pilot fits unweighted MSE on 64 batches of measured training pairs and saves validation predictions, metrics and timing under `results/deepdep_pilot/`.

Run `pixi run --locked -e training deepdep-train --seed 189 --device cpu` for the full unweighted DeepDEP baseline. It visits every measured training pair each epoch, validates after every epoch, and stops after three epochs without improving validation MSE or at 100 epochs. It saves `latest.pt` after each epoch and exports `best.pt`, validation predictions and metrics to `results/deepdep_m0/seed189/`. Add `--resume` to continue that run. In a CUDA-enabled notebook environment, run `PYTHONPATH=src python scripts/train_deepdep.py --seed 189 --device cuda` from the project directory.

Add `--selective-weight 2` to train the selectivity-weighted model with the same settings. This applies twice the weight to measured pairs involving selective targets and keeps the same validation metrics and stopping rule. Its results go to `results/deepdep_m1/weight2/seed189/`.

Add `--random-gene-control` alongside `--selective-weight 2` to fit A1. It applies the same weight to a fixed random set of 1,547 targets and scores validation on the original selective set. Its results go to `results/deepdep_a1/weight2/seed189/`.

**Post hoc learned-embedding variants (protocol §11, validation only).** Add `--gene-input embedding` to replace the CGP fingerprint encoder with a learned per-gene embedding. This trains E0, or E1/EA1 when combined with the flags above. `--patience N` and `--select-on ap` change the stopping rule, and non-default stopping settings get their own folder, for example `results/deepdep_e0/patience10_ap/seed189/`. One epoch takes about 25 seconds on an Apple-silicon GPU (`--device mps`). To compare runs on validation, with B0, B0-L and, if its saved model is present, B1 for context:

```bash
pixi run --locked -e training compare-validation --challenger E0 --reference M0 \
    --run E0=results/deepdep_e0/seed189 \
    --run M0=results/final_evaluation_validation/M0_seed189_validation.parquet
```

A `--run` path can be a trainer output folder or one of the locked prediction files in `results/final_evaluation_validation/`. Add `--encoder-init random` to start the expression encoder from He-uniform random weights instead of the TCGA weights. Its IDs get an `R` suffix, for example E0R. With it, `--standardize-expression`, `--output-init mean` and `--bottleneck-activation leaky` stabilize training. Only the last one stopped the bottleneck from dying, and the stabilized runs use all three. Each epoch's log reports the active bottleneck units. `--architecture wide-deep` trains the wide-and-deep variant (W0, or W1/WA1 with the weighting flags; `docs/deepdep_paper_issues.md` §8). It needs no TCGA encoder file. The full wide-and-deep pipeline (weight sweep, then W0, W1 and WA1 × 5 seeds, about 35–45 minutes on an Apple-silicon GPU) is `pixi run --locked -e training wide-deep-pipeline`. `wide-deep-evaluate freeze --reporting alongside|replace`, then `validate`, then commit `docs/wide_deep_evaluation.json`, then `test` scores it once on the test split. That evaluation is post hoc and writes only to `results/wide_deep_evaluation/`. Why DeepDEP's bottleneck switches off and its predictions stop varying across lines is covered in [`docs/deepdep_paper_issues.md`](docs/deepdep_paper_issues.md), reproducible with `scripts/diagnose_deepdep_collapse.py`. Repeat `--run` once per seed. Runs whose predictions are identical for every line are flagged. The report goes to `results/validation_comparison/`. Checkpoints (`*.pt`) are gitignored. Everything else under `results/` is committed.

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
| DeepDEP Code Ocean capsule (code and data) | `capsule-7914207/` | No: third-party, GPL-3.0 | Download (step 6) |
| TCGA expression encoder (pickle and converted `.npz`) | `data/external/deepdep/`, `data/external/deepdep_tcga_expression_encoder.npz` | No | Step 6 |
| Predictions, metrics, tables and figures | `results/` | Yes | Committed |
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
│   ├── protocol.md                        # experimental protocol: models, loss, metrics, statistics, leakage checklist
│   ├── model_inputs.md                    # target genes and model inputs for Parts 3+
│   ├── splits.md                          # split rules and the locked selective-gene definition
│   ├── normlrt.md                         # NormLRT method and validation against R
│   └── deepdep_paper_issues.md            # post hoc: DeepDEP bottleneck collapse and the paper's comparisons
├── notebooks/
│   └── 01_depmap_data_preparation.ipynb   # match and align the DepMap files
├── scripts/
│   ├── make_split.py                      # pixi run make-split
│   ├── compute_selectivity.py             # pixi run selectivity
│   ├── prepare_model_inputs.py            # pixi run model-inputs (maintainers)
│   ├── build_deepdep_expression.py        # pixi run deepdep-expression
│   ├── export_prep4deepdep.R              # converts DeepDEP's .RData references to text
│   ├── validate_normlrt.py                # pixi run validate-normlrt
│   ├── prepare_deepdep_weights.py         # TCGA encoder pickle -> data/external/*.npz (step 6)
│   ├── train_deepdep.py                   # pixi run -e training deepdep-train (M0/M1/A1, E0/E1/EA1)
│   ├── compare_validation.py              # pixi run -e training compare-validation (post hoc)
│   ├── diagnose_deepdep_collapse.py       # bottleneck activity checks (post hoc)
│   └── normlrt_reference.R                # DepMap portal NormLRT in R (validation only)
├── model_inputs/                          # 4,100 target genes, CGP fingerprints, DeepDEP expression gene list
├── results/                               # model and evaluation outputs
├── selectivity/                           # training-only NormLRT table and the 1,578 selective genes
├── splits/                                # locked train/validation/test split (seed 189)
├── src/
│   ├── depsel/
│   │   ├── data.py                        # loaders for all model inputs (use these in Parts 3+)
│   │   ├── deepdep_inputs.py              # builds the DeepDEP-ordered expression matrix
│   │   ├── gene_ids.py                    # map old gene symbols to DepMap columns via HGNC
│   │   ├── normlrt.py                     # NormLRT (Python port of the DepMap portal code)
│   │   ├── selectivity.py                 # training-only selectivity table and gene selection
│   │   ├── splits.py                      # patient-grouped, lineage-stratified split
│   │   ├── deepdep.py                     # Exp-DeepDEP (locked; hashed by the final evaluation)
│   │   ├── deepdep_embedding.py           # post hoc variant with a learned gene embedding
│   │   └── provenance.py                  # file hashes, git and package versions for output records
│   └── visualization/                     # results tables, EDA figures, hypothesis checks
├── tests/                                 # unit tests (pixi run test)
├── pixi.lock                              # locked environment
├── pyproject.toml                         # package, pixi environment and tasks
└── README.md
```
