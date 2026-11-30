# Train / validation / test split

Status: **locked** as `splits/split_seed189.csv` (seed 189). Use the validation split to choose loss settings, hyperparameters and selectivity thresholds. Touch the test split only once, for the final locked comparison.

## Cohort

The starting point is the 1,292 models matched across expression, CRISPR gene effect, CRISPR dependency probability and metadata (`notebooks/01_depmap_data_preparation.ipynb`).

- **Excluded: 15 models with `OncotreePrimaryDisease == "Non-Cancerous"`**. These are the Hs 729 fibroblast, five RPE1 clones, prostate epithelial lines such as BPH-1, HA1E and others. The study is about cancer vulnerabilities, and non-cancer models would distort the cohort-level selectivity statistics. They remain in the split file with `split = excluded` and the reason.
- **Kept: the 108 organoids.** DepMap processes them with the same Chronos pipeline. `ModelType` is recorded in the split file so results can be reported separately for cell lines and organoids.

That leaves 1,277 models from 1,231 patients.

## Rules

Implemented in `src/depsel/splits.py`:

1. **Unit of assignment is the patient (`PatientID`).** In the cohort, 41 patients have more than one model. Models from one tumour are close to duplicates, so all models of a patient go to the same split. No patient spans more than one lineage.
2. **Stratified by `OncotreeLineage`, 70 / 15 / 15.** Within each lineage, patients are shuffled with one seeded NumPy generator. They are then ordered largest group first, with ties kept in random order. Each patient goes to the split furthest below its target count, and ties are broken by the deficit across the whole cohort so far. Lineages and patients are sorted before shuffling, so the input row order has no effect.
3. **Lineages with fewer than 7 models go to training only.** Seven is the smallest size that gives one model at 15%. In this release that means Adrenal Gland (1), Testis (4) and Vulva/Vagina (2). Every other lineage has at least one validation and one test model.
4. **Only metadata is used.** Gene-effect and dependency values play no part in the assignment.

## Result (seed 189)

| Split | Models | Fraction |
| --- | --- | --- |
| train | 893 | 69.9% |
| validation | 192 | 15.0% |
| test | 192 | 15.0% |
| excluded | 15 | n/a |

Per-lineage counts, model type, primary versus metastatic, and the number of missing gene-effect entries per line are in `splits/split_seed189.json`. The missing-entry count acts as a proxy for screening library. All of these were checked only after the split was made, and the seed was not changed. The splits are similar on each: for example, organoids are 76 / 18 / 13 and metastatic models 279 / 59 / 68 across train / validation / test.

## Selective-gene definition (locked)

A gene is **selective** if it meets all of the following, computed on the **893 training lines only**:

| Criterion | Value | Why |
| --- | --- | --- |
| NormLRT | ≥ 100 | DepMap portal definition of "strongly selective" (staff: "Strongly selective means the gene's profile has normLRT > 100", <https://forum.depmap.org/t/nomenclature-of-essential-genes/567>). Portal code: <https://gist.github.com/pgm/92bf5b9e3c80187da1ed14618abc4dc9>. |
| Skew direction | α < 0 | NormLRT ignores direction. A positive α means the long tail runs toward a growth *advantage*. TP53 is the clearest example: NormLRT 636, α = +2.19, only 4 dependent lines. Those genes are not vulnerabilities. |
| Dependent training lines | ≥ 9 | "Dependent" means `CRISPRGeneDependency` probability > 0.5, DepMap's usual per-line call. Nine is about 1% of training lines. It requires a real dependent subgroup, enough to learn from and to give an expected 2 or more positives among the 192 test lines. NormLRT on its own also rewards heavy-tailed noise. |
| Fraction of training lines dependent | ≤ 90% | Excludes common essentials (for example RPL3: NormLRT 230, 99% dependent). The cap is 90% rather than 50% because canonical selective dependencies are dependent in a majority of lines: KRAS 60%, CDK4 62%. |

The fraction is computed over training lines with a measured value. At least 10 non-missing training values are needed for NormLRT, as in the portal code.

**Result: 1,578 of 18,434 genes.** The list is `selectivity/selective_genes_seed189.csv`, and the full per-gene table is `selectivity/selectivity_train_seed189.parquet`. The values are stored as `SELECTION_CRITERIA` in `src/depsel/selectivity.py`.

How the values were chosen:

- They were fixed after inspecting the training-only table and before any model was trained or any validation or test result existed.
- The NormLRT cutoff of 100 is DepMap's value. It is applied to a cohort of 893 lines, larger than the cohorts in which it was introduced. Because the statistic grows with cohort size, 100 is a permissive cutoff here. The dependent-line and skew criteria do most of the filtering: 3,322 genes have α < 0 and NormLRT ≥ 100, but only 1,578 also pass both line-count criteria.
- Sensitivity to these choices (NormLRT 100/200/300/500, minimum dependent lines 1/5/9/18, cap 0.5/0.9) is tabulated in `selectivity/selectivity_train_seed189.json`. Use it only for sensitivity analysis, not to re-select the primary definition.

Checks on training data that the definition behaves as intended. SOX10 (NormLRT rank 2), NRAS (5), FOXA1 (7), CTNNB1 (9), BRAF (16), WRN, ERBB2, ESR1, SPI1, MYB and KRAS are all selected. TP53 (wrong direction) and the core ribosomal and proteasome common essentials (RPL3, PSMA1, EEF2) are not. The paralog dependency RPL22L1, which is selective in RPL22-deficient lines, is correctly kept.

The gene set is a **cohort-level** property of each gene. It does not say whether any particular held-out line depends on the gene. That is measured separately in each held-out line (see `docs/protocol.md`).

## Reproducibility

    pixi run make-split            # writes splits/split_seed189.csv and .json
    pixi run make-split --check    # regenerates and confirms the committed file matches
    pixi run selectivity --n-jobs 10   # training-only table and selective genes (about 9 min)

The JSON records SHA-256 hashes of the four raw DepMap files and the aligned metadata. It also records the git commit and package versions. NumPy's generator stream is stable within the versions locked in `pixi.lock`. Even so, **the committed CSV is the authority**: downstream code reads the split from the file and never regenerates it.

## Not done

- Repeated splits for robustness. If we want them, decide the number of seeds before looking at any results and generate them with the same code (`--seed`).
- Lineage-held-out evaluation. It answers a different question (transfer to unseen cancer types) and remains a possible follow-up.
