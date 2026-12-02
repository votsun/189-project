# Model inputs (shared by Parts 3 and later)

Status: **locked.** The inputs were built by `pixi run model-inputs` (`scripts/prepare_model_inputs.py`), and the small ones are committed. New users only run `pixi run deepdep-expression`, which builds the large expression matrix from the committed gene list. Everything is loaded through `depsel.data`. Every model (Elastic Net, standard DeepDEP and selectivity-aware DeepDEP) uses the same cell lines, split, target genes and missing-value mask. The only differences are the input representation each model needs (§3) and, for the selectivity-aware model, the loss.

## 1. Files

| Content | File | In Git | Loader |
| --- | --- | --- | --- |
| Split (893 / 192 / 192, 15 excluded) | `splits/split_seed189.csv` | yes | `data.load_split()`, `data.subset()` |
| Target genes (4,100) with selective flag | `model_inputs/target_genes.csv` | yes | `data.load_target_genes()`, `data.load_selective_targets()` |
| Target: Chronos gene effect | `data/processed/gene_effect_aligned.parquet` | no (rebuild) | `data.load_gene_effect()` (target columns only) |
| Elastic Net input: expression, 19,218 protein-coding genes | `data/processed/expression_aligned.parquet` | no (rebuild) | `data.load_expression("protein_coding")` |
| DeepDEP expression input: 6,016 genes in DeepDEP order | `data/processed/expression_deepdep6016.parquet` | no (`pixi run deepdep-expression`) | `data.load_expression("deepdep")` |
| DeepDEP gene input: CGP fingerprints, 4,100 × 3,115 binary | `model_inputs/fingerprint_cgp_targets.parquet` | yes | `data.load_fingerprints()` |
| Evaluation labels: dependency probability | `data/processed/dependency_probability_aligned.parquet` | no (rebuild) | `data.load_dependency_probability()` |
| DeepDEP expression gene list and symbol mapping | `model_inputs/deepdep_expression_genes.csv` | yes | n/a |
| Counts, rules, hashes, provenance | `model_inputs/manifest.json` | yes | n/a |

All matrices have one row per `ModelID`, in the same order, for all 1,292 matched models. Use `data.subset(frame, split, "train")` to take a split. Excluded models are never selected by `subset`.

## 2. Target genes [locked]

**Rule:** (training SD of gene effect > 0.2 **or** in the locked selective set) **and** at least one CGP fingerprint membership. Only the 893 training lines are used.

- SD > 0.2 is DeepDEP's own target-gene rule (the paper chose "DepOIs" with "an SD of >0.2 in the dependency scores"). Here it is re-applied to our training lines instead of using the published 1,298-gene list, because that list was chosen from 2018 data that includes some of our test lines.
- A fingerprint is required because DeepDEP represents each target gene by its CGP fingerprint. A gene in no CGP gene set would have an all-zero input and could not be told apart from other such genes.

| | Genes |
| --- | --- |
| Targets | **4,100** |
| Selective targets (**primary evaluation set**, up-weighted in the selectivity-aware loss) | **1,547** of the 1,578 locked selective genes |
| Non-selective targets | 2,553 |
| Selective genes dropped for lacking a fingerprint | 31 |
| Targets that are also in DeepDEP's published 1,298 list | 1,016 |

The locked selective set stays at 1,578 genes (`selectivity/`). Its 1,547 target genes are what models are trained and evaluated on. The 31 dropped genes are the entries of `selectivity/selective_genes_seed189.csv` that are missing from `model_inputs/target_genes.csv`. They are a stated limitation, not a change to the definition.

## 3. Inputs

**Elastic Net:** all 19,218 protein-coding genes, log2(TPM+1) as supplied by DepMap. Standardization and the proposed restriction to the 5,000 highest-variance genes are fit on training lines inside the model code (Part 3).

**DeepDEP expression input:** the 6,016 genes of DeepDEP's expression encoder, in its order. Keeping that order lets the TCGA-pretrained encoder weights be used. The gene list and per-gene fill values come from the authors' Prep4DeepDEP package.

- 5,095 genes match DepMap symbols exactly. Another 266 match through an HGNC previous symbol, for example ACPP → ACP3.
- The remaining **655 (10.9%)** are not in DepMap's protein-coding file; most are pseudogenes or non-coding. As Prep4DeepDEP does, they are set to its bundled per-gene CCLE mean, so they act as constant inputs. Prep4DeepDEP warns only above 20% missing.
- No further transformation is applied, matching Prep4DeepDEP, which expects log2(TPM+1) and applies no scaling.

**DeepDEP gene input:** for each target gene, a binary vector over the 3,115 MSigDB chemical and genetic perturbation (CGP) gene sets in Prep4DeepDEP's `gene_fingerprints_CGP.RData`, in the original gene-set order.

- 15,888 fingerprint symbols match DepMap exactly and 1,645 through an HGNC previous symbol.
- Targets belong to 26.8 gene sets on average.

**Symbol matching** (`src/depsel/gene_ids.py`) goes through each DepMap column's Entrez ID: exact symbol first, then HGNC current symbol, then HGNC previous symbol.

- Matching is one-to-one, and ambiguous symbols stay unmatched.
- A symbol that is the current HGNC symbol of a *different* gene is never remapped.
- Aliases are not used.

## 4. DeepDEP: what is known and what Part 3 must confirm

From the paper (Chiu et al., *Sci. Adv.* 2021, 7:eabh1275; open access at <https://pmc.ncbi.nlm.nih.gov/articles/PMC8378822/>):

- Each training sample is one (cell line, target gene) pair, and the target is that pair's gene-effect score.
- Each omics encoder is pretrained as an autoencoder on TCGA tumours and then fine-tuned. The expression encoder is 6,016 → 500 → 200 → 50.
- The fingerprint encoder is randomly initialized. The encoder outputs are concatenated and passed through fully connected layers to a single linear output.
- ReLU activations, MSE loss, Adam optimizer, Keras.
- An **expression-only model (Exp-DeepDEP)** is reported to perform comparably to the full model. Pretraining raised the mean per-gene correlation from 0.08 to 0.18.

The downloaded [Code Ocean v1 capsule](https://codeocean.com/capsule/7914207/tree/v1) confirms the expression-only configuration in `code/TrainNewModel.py`, lines 160–191 (ZIP SHA-256 `e8bba645a76d63295ddd6ca6babdf46d99cbd7041ffbc911d81c96801eb7518f`).

- The CGP fingerprint encoder is 3,115 → 1,000 → 100 → 50. The concatenated expression and fingerprint encodings feed a 100 → 250 → 250 → 1 prediction network. The newly initialized layers use He uniform initialization.
- The demo runs up to 100 epochs with batches of 500 pairs, shuffled each epoch. Early stopping monitors validation MSE with patience 3 and minimum delta 0. The capsule uses [Keras 1.2.2 Adam defaults](https://raw.githubusercontent.com/keras-team/keras/1.2.2/keras/optimizers.py), including a learning rate of 0.001.
- The expression encoder takes the first three layers from `data/premodel_tcga_exp_500_200_50.pickle` and fine-tunes them. The code export omits this file, so obtain it separately from the capsule's `data/` directory. It contains weights from TCGA pretraining. The published `.h5` prediction models also contain weights fitted on the authors' cell-line dataset.

Prepare the local encoder file from the downloaded weights:

```bash
pixi run python scripts/prepare_deepdep_weights.py ~/Downloads/premodel_tcga_exp_500_200_50.pickle
```

The converter checks the SHA-256 of the verified download and all six autoencoder layers. It writes the three encoder layers to `data/external/deepdep_tcga_expression_encoder.npz`, which can be loaded with `np.load(..., allow_pickle=False)`. Kernels retain the original Keras shape `(input_dim, output_dim)`.

For Part 3, retrain on the committed DepMap split through `load_expression("deepdep")` and `load_fingerprints()`. Use the capsule as the reference for the architecture and initialization. Its demo runner uses a different dataset and split and evaluates test data during the run.

**Pair construction is left to the model code.** With 893 training lines × 4,100 targets there are up to 3.66 million (line, gene) training pairs, minus missing targets. Pairs are best formed on the fly from the two matrices rather than written to disk.

## 5. Leakage and reproducibility

- Target selection uses training lines only (training SD, and the selective set derived from training data). A test checks the rule against a recomputation on training lines.
- The DeepDEP reference files are downloaded from a pinned Prep4DeepDEP commit (`f713c84`), and their SHA-256 hashes are checked before use. The HGNC table is the dated monthly archive `hgnc_complete_set_2026-10-06.txt`, also hash-checked. New users never download either: they build the expression matrix from the committed `model_inputs/` with `pixi run deepdep-expression`.
- The build is deterministic: rerunning `pixi run model-inputs` gives byte-identical outputs.

## 6. Attribution and licences

- The gene lists, fill values and CGP fingerprints are derived from Prep4DeepDEP (<https://github.com/ChenLabGCCRI/Prep4DeepDEP>, GPL-3.0), which uses MSigDB CGP gene sets. Cite Chiu et al. 2021 and MSigDB (Liberzon et al.) when using them.
- Gene symbol history comes from HGNC (<https://www.genenames.org>).
- DepMap data are used under the DepMap terms. The matrices derived from them are not redistributed in this repository.
