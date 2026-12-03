# Experimental protocol (Part 2)

This is the written protocol required by Part 2 of `CRISPR_Project.md`. It fixes the data, split, selectivity definition, model comparison, metrics and statistics **before** any model is tuned. Items marked **[locked]** are fixed. Items marked **[proposed]** are the recommended defaults and need both partners' agreement before Part 4. Change any item only by editing this file in a commit that says why, and never in response to test results.

## 1. Data

- **Release:** DepMap public Q3 2026.
- **Source files:** `CRISPRGeneEffect.csv`, `CRISPRGeneDependency.csv`, `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` and `Model.csv`. SHA-256 hashes are in `splits/split_seed189.json`.
- **Matching:** 1,292 models matched by `ModelID`. For expression, the default entry per model is used (`notebooks/01_depmap_data_preparation.ipynb`).
- **Cohort:** 1,277 cancer models. The 15 `Non-Cancerous` models are excluded, and the 108 organoids are kept.
- **Inputs (X):** 19,218 protein-coding genes, log2(TPM+1) expression as supplied. Any scaling or feature selection is fit on training lines only.
- **Targets (Y):** Chronos gene effect for **4,100 target genes**: training SD > 0.2 (DeepDEP's rule, on training lines) or selective, and with at least one CGP fingerprint (`docs/model_inputs.md`, `model_inputs/target_genes.csv`). Missing values are kept as missing. Every model predicts the same 4,100 genes.
- **Inputs per model:** all 19,218 protein-coding genes for Elastic Net. For DeepDEP, its 6,016 expression genes in its order plus each target gene's 3,115-set CGP fingerprint. All are loaded through `depsel.data`.
- **External references, all pinned and hash-checked** (`scripts/prepare_model_inputs.py`, recorded in `model_inputs/manifest.json`):
  - **DeepDEP reference data:** Prep4DeepDEP commit `f713c84b733a90d7644db789925a2fb4f9f41a68`. Provides the 6,016 expression genes and fill values, the CGP fingerprints and the published 1,298 target genes.
  - **Gene-symbol history:** the HGNC monthly archive `hgnc_complete_set_2026-10-06.txt` (SHA-256 `8bf6f686…d725d`). DeepDEP's lists use 2018 gene symbols, which are matched to DepMap columns through HGNC previous symbols.
  - **Why an archive:** HGNC's live download is updated regularly, so using it would let a later rebuild silently change symbol matches and therefore the target genes, fingerprints and expression mapping. The dated archive is the newest one available (the live November 2026 table is not yet archived). Rebuilding with it reproduced exactly the targets and mappings first built from the live table.
  - Change either reference only with a commit that states why, and rebuild `model_inputs/` in the same commit.

## 2. Split

The split is in `splits/split_seed189.csv`: 893 train, 192 validation, 192 test. It is grouped by patient, stratified by lineage and uses seed 189 (see `docs/splits.md`). Validation is used for every choice of model, loss and hyperparameters. The test split is evaluated **once**, after the configurations in §4 are frozen.

## 3. Selectivity

- **Statistic:** NormLRT, a Python port of the DepMap portal code, validated against R (`docs/normlrt.md`). It is computed on training lines only.
- **Selective set:** 1,578 genes with NormLRT ≥ 100, α < 0, at least 9 dependent training lines and at most 90% of training lines dependent (`docs/splits.md`, `selectivity/selective_genes_seed189.csv`). **S** below means the **1,547 of them that are targets** (`depsel.data.load_selective_targets()`). The other 31 have no CGP fingerprint, so DeepDEP cannot represent them.
- **Positive label for a held-out line:** a gene in S with **dependency probability > 0.5 in that line**. This label comes from the held-out line's own measured outcome and is used only for evaluation. NormLRT is never used as a per-line label.
- **Training lines for scale:** every training line has 61 to 332 positives in S (median 174, about 11% of S). A held-out line with no positives is therefore not expected. If one occurs, it is excluded from the primary metric and the count is reported.

## 4. Models

All models predict the full target matrix from expression and use the same split and targets. Missing targets are masked in every loss and metric.

| ID | Model | Status |
| --- | --- | --- |
| B0 | Per-gene training mean | required control |
| B0-L | Per-gene, per-lineage training mean (falls back to B0 for lineages with fewer than 10 training lines) | control for lineage shortcuts |
| B1 | Elastic Net, one model per target gene | required |
| M0 | Standard DeepDEP, expression-only adaptation, unweighted masked MSE | required |
| M1 | Selectivity-aware DeepDEP: M0 with only the loss changed (§5) | required |
| A1 | M1 with the weight given to a random gene set of the same size |  negative control |
| A2 | M1 with a capped continuous NormLRT weight | secondary variant, validation only unless agreed |

**Elastic Net.** Select the 5,000 expression features with the highest training variance, then standardize using training means and scales. Fit each target on its measured training rows. Choose α ∈ {0.01, 0.03, 0.10} and L1 ratio ∈ {0.1, 0.5, 0.9} per target by masked validation MSE. Break ties by higher α, then higher L1 ratio. Report runtime, overall masked MSE, and mean per-line average precision on the same validation split as the other models.

**DeepDEP fairness.** M0 and M1 share the architecture, inputs, optimizer, batch scheme, initialization seeds and number of tuning trials. The only difference is the loss weights. Each is trained with **5 seeds** The model is the paper's expression-only variant (Exp-DeepDEP): a TCGA-pretrained expression encoder (6,016 → 500 → 200 → 50) and a fingerprint encoder, merged by fully connected layers. Each (cell line, target gene) pair is one sample. Layer sizes and training settings not given in the paper must be taken from the Code Ocean code in Part 3 (`docs/model_inputs.md` §4). Report it as an *expression-only DeepDEP (Exp-DeepDEP) retrained on DepMap Q3 2026*, not a reproduction of the full published model.

## 5. Selectivity-aware objective (M1)

Thresholded, bounded weights. This is the weighted loss in `CRISPR_Project.md` §4D, with a mask for missing targets:

    L = Σ_i Σ_g w_g m_ig (ŷ_ig − y_ig)² / Σ_i Σ_g w_g m_ig,
    w_g = c · (1 + (λ − 1) · 1[g ∈ S])

- `m_ig` is 1 if the target is measured.
- `c` normalizes the weights to average 1 over the 4,100 target genes, so the loss scale matches M0. S is 1,547 of the 4,100 targets, so the 2,553 non-selective targets provide the contrast.
- λ, the up-weighting of selective genes, is chosen on validation from {2, 5, 10}.

Why this version first:
- It is bounded, so no gene can dominate.
- It uses the same training-only gene set as the primary metric.
- It has a single interpretable parameter.
- A1 applies the same λ to 1,547 targets drawn uniformly without replacement from the 4,100 committed targets. Use NumPy generator seed 2026 and reuse this draw across training seeds 189–193. Evaluate A1 on the original selective set S. The run manifest records the drawn genes.

A raw continuous NormLRT weight is not the primary variant, because it would amplify the noisiest heavy-tailed genes.

## 6. Outcomes

**Primary metric:** the mean over held-out lines of the **average precision (AP)** for recovering that line's positives in S. For each line, the 1,547 genes in S are ranked by predicted gene effect (most negative first) and scored against the positive labels in §3.

- This tests the cell-line-specific question: among cohort-selective genes, which does *this* line depend on?
- B0 ranks the genes identically for every line, so beating B0 requires personalized predictions.
- The random-ranking baseline is the line's positive fraction, about 11%.

**Secondary metrics**, each reported separately:

1. Overall masked MSE and MAE over all target genes.
2. Masked MSE restricted to S.
3. Precision@20 within S, per line.
4. Per-line Pearson correlation over all genes, and over S.
5. Per-gene Pearson correlation across held-out lines, for genes in S. This measures whether the model captures between-line variation. Genes with fewer than 3 positives among held-out lines are excluded, and the count is reported.
6. All of the above stratified by lineage (lineages with at least 5 test lines: 17), by `ModelType`, and by dependency strength (genes binned by training NormLRT).

Per-line and per-gene metrics are averaged with equal weight per line or gene, so a few entries cannot dominate.

For the locked evaluation, split the selective targets into quartiles using their training NormLRT. Report growth-pattern groups with at least five test models as exploratory, including dome-grown and spheroid models. For precision@20, split credit evenly among genes tied at the cutoff. Pearson correlations are undefined for constant predictions or outcomes and are omitted from the corresponding mean.

## 7. Model selection

- Choose DeepDEP hyperparameters on **validation** using the primary metric, with the same trial budget for M0 and M1. B1 chooses its settings by per-target validation MSE and uses the primary metric for model comparison.
- Validation overall MSE is reported for each chosen configuration. If M1 gains on the primary metric while losing more than 5% overall MSE relative to M0, present the result as a trade-off rather than an improvement.
- The seed-189 validation sweep selected **2×** weighting. Lock training seeds 189–193 for M0, M1 and A1 and use their saved best-validation-MSE checkpoints. The final evaluation lock records all checkpoints, model inputs, and metric settings. A2 and 2D-only transfer are outside this final comparison.

## 8. Statistical analysis

- **Unit of analysis:** the held-out cell line. Gene–line entries are not treated as independent.
- **Primary comparison:** M1 vs M0 on the test primary metric. Per-line AP is averaged over the 5 training seeds first. The 95% CI for the mean difference comes from a **paired bootstrap over test lines** (10,000 resamples, seed 189). The SD across training seeds is also reported. There is one pre-specified primary comparison, so no multiplicity correction is applied to it.
- **Secondary comparisons:** M1 vs B0, B0-L, B1 and A1, and all secondary metrics. These are reported with the same bootstrap CIs and labelled exploratory.
- **Robustness:** sensitivity of M1 to the definition of S, using the grid in `selectivity/selectivity_train_seed189.json`. Each alternative S is retrained and evaluated on validation only, unless the partners agree otherwise beforehand.

## 9. Leakage checklist

Check each item before the final test run, and record the result in the Part 4 report.

- [x] Split assignment uses metadata only, with no gene-effect or dependency values (`src/depsel/splits.py`).
- [x] Models from one patient are never in different splits (asserted in `scripts/make_split.py`).
- [x] Split file committed with seed, input hashes and code hashes; regeneration is verified by `pixi run make-split --check`.
- [x] NormLRT and dependent-line counts computed on training lines only. Held-out rows are dropped before computation, and a unit test shows the table is unaffected by held-out values.
- [x] Selective-gene criteria fixed from the training-only table before any model was trained.
- [x] Target genes chosen from training lines only (training SD and the training-derived selective set). DeepDEP's published target list, chosen from 2018 data that overlaps our test lines, is not used for selection (`docs/model_inputs.md`).
- [x] The NormLRT validation run on all lines (`data/processed/normlrt_validation.csv`) is used only as a numerical check, never for selection.
- [ ] Expression scaling, imputation and feature selection fit on training lines only.
- [ ] Hyperparameters, λ, and model choice use validation only.
- [ ] Test predictions generated once, after configurations are frozen in a commit, and that commit hash recorded.
- [ ] No re-running with new seeds or settings after seeing test results. Any such run is reported as post hoc.
- [ ] Lineage means for B0-L computed from training lines only.

## 10. Known limitations

- Chronos gene effect and dependency probabilities are produced by DepMap from the whole released cohort. Some cross-line coupling is therefore inherent in the targets, and we cannot remove it.
- Pan-cancer stratified splitting means every test lineage is also present in training (except the three train-only lineages). Results measure generalization to new lines of known cancer types, not to unseen cancer types.
- CRISPR dependency is not drug-target validation, and selectivity here is relative to other cancer lines, not to normal tissue.

## 11. Post hoc analyses

Everything in this section was planned **after** the locked test results (`results/metrics.json`) were seen. It does not change §4–§8 or the primary result, and it is reported separately as post hoc.

**Motivation.** Elastic Net (B1) beat M0 and M1 on every test metric and in every stratum, and M0 was barely better than the per-gene mean (B0). Training-only checks (`pixi run -e training hypotheses`, `results/tables/deepdep_diagnosis/hypotheses.md`) point to two causes:

- **Gene representation.** On the same 50 expression components, forcing each gene's coefficients to be a function of its CGP fingerprint lowered the 5-fold training CV correlation for 86% of targets, compared with free per-gene coefficients.
- **Stopping rule.** The locked runs stopped after 3 epochs without improvement in overall validation MSE, which mostly rewards getting gene means right. Best epochs were 3–15.
- **Pretrained encoder bottleneck.** Found after merging the tracked predictions. In the published TCGA encoder, only **4 of the 50 bottleneck units are ever nonzero**, on TCGA (the pretraining data, 8,238 tumours), on DeepDEP's 2018 CCLE lines and on our training lines alike. This is a property of the published weights, not of our port or of DepMap inputs. During fine-tuning, these few units can switch off entirely. **4 of the 15 locked checkpoints** (M0 seeds 189 and 193, M1 seed 189, A1 seed 189) predict the same value for every line in both validation and test. Their test AP (0.544–0.546) is below the gene-mean baseline B0 (0.547). Leaving them out raises test AP only slightly (M0 0.554 → 0.559, M1 0.557 → 0.560), still far below B1 (0.614). The locked results stay as they are. `compare-validation` flags collapsed runs. The embedding variants keep this encoder, so E0 vs M0 isolates the gene representation but inherits the bottleneck.

**Variants.** These use `scripts/train_deepdep.py` with `--gene-input embedding`, implemented in `src/depsel/deepdep_embedding.py`. The CGP fingerprint encoder is replaced by a trainable 50-d embedding per target gene, the same size as the fingerprint encoder's output. The expression encoder, TCGA pretraining, predictor, optimizer, batch scheme and loss are unchanged. For a given seed, the predictor starts from the same weights as M0.

| ID | Model |
| --- | --- |
| E0 | M0 with a learned gene embedding |
| E1 | E0 with the 2× selectivity weighting of M1 |
| EA1 | E0 with the 2× random-gene weighting of A1 |

`--encoder-init random` replaces the TCGA encoder weights with He-uniform random weights. The model ID gets an `R` suffix, for example E0R. Quick 12-epoch runs of E0 and E0R at seed 189 both collapsed, with no active bottleneck units and predictions identical for every line. Training dynamics cause the collapse, not the pretrained weights or the gene representation (`docs/deepdep_paper_issues.md`). Standardized expression (`--standardize-expression`) and a mean-start output (`--output-init mean`) did not prevent the collapse. Adding a LeakyReLU bottleneck (`--bottleneck-activation leaky`) did: a 12-epoch E0R with all three reached validation AP 0.563, against 0.560 for B0-L and 0.613 for B1 (`docs/deepdep_paper_issues.md` §6). Step 1 below therefore used this stabilized configuration for both arms: M0R with fingerprints vs E0R with the embedding. It ran on seeds 189–191 with at most 15 epochs, to fit a one-hour budget. Fingerprints won: validation AP 0.570 vs 0.561, E0R − M0R −0.009 [−0.012, −0.006] (`docs/deepdep_paper_issues.md` §7). The learned embedding is not pursued further. A wide-and-deep variant (W0/W1/WA1, `--architecture wide-deep`, `docs/deepdep_paper_issues.md` §8) adds a frozen per-gene ridge on 50 training principal components to DeepDEP's fingerprint encoder and predictor. W0 vs W1 differ only in the loss, as M0 and M1 do. Result (seeds 189–193, at most 15 epochs): the deep part added nothing over the frozen wide part. W0 scored 0.6003 and W1 0.6002 validation AP, with W1 − W0 −0.0001 [−0.0005, +0.0003], against 0.613 for Elastic Net. The full wide-and-deep pipeline follows §5 and §7: a W1 weight sweep at 2×, 5× and 10× on seed 189, choosing the weight by validation AP; then W0, W1 and WA1 at seeds 189–193 with the locked 100-epoch cap; then a lock (`docs/wide_deep_evaluation.json`), committed before the test split is scored once. Because this architecture was designed after the locked test evaluation was opened, its test result is post hoc. How it will be reported (next to the locked result, or in place of it with the locked result kept as the preregistered one) is recorded in the lock before testing and does not depend on the outcome. The locked evaluation in `results/final_evaluation/` is never modified. Test result (reported alongside the locked evaluation; 10× chosen by the sweep):
- W0 scored test AP 0.6065 and W1 0.6071, against 0.6138 for Elastic Net.
- W1 − W0 was +0.0005 [+0.00003, +0.0011].
- W1 − WA1 was 0.0000 [−0.0002, +0.0002], so the gain is not selectivity-specific.

The stopping rule is a separate factor, set with `--patience` (default 3) and `--select-on mse|ap` (default `mse`). The default keeps the locked rule. `--select-on ap` stops on, and keeps the epoch with, the best validation mean per-line AP, the primary metric.

**Order of analyses.** All run on **validation only**, with seeds 189–193 and the locked metric settings, scored by `pixi run -e training compare-validation`:

1. Representation: E0 vs M0 under the locked stopping rule.
2. Stopping rule: M0 and E0 with patience 10 and `--select-on ap`. This separates the two causes.
3. Selectivity weighting with a learned embedding: E1 vs E0, with EA1 as the control.

**Test split.** The test split may be scored for these variants only if both partners agree beforehand, after the configuration is committed. Such a result is reported as post hoc and exploratory, next to the locked primary result, never in place of it. The evaluation lock (`docs/final_evaluation.json`, `scripts/evaluate_final.py`) and the code it hashes, including `src/depsel/deepdep.py`, are not modified.

**Cleanup after the wide-and-deep test.** The wide-and-deep test evaluation was the last post hoc analysis. Afterwards, the exploratory code was removed from the working tree:
- the `--gene-input`, `--encoder-init`, `--standardize-expression`, `--output-init`, `--bottleneck-activation`, `--patience` and `--select-on` trainer options;
- `src/depsel/deepdep_embedding.py`;
- `scripts/compare_validation.py`;
- the first-epoch traces in `scripts/diagnose_deepdep_collapse.py`;
- the E0, E0R, M0R and 15-epoch wide-and-deep result folders.

Steps 2 and 3 of the order above (the stopping-rule runs, and E1/EA1) were never run. The numbers above remain the record of those analyses.

`scripts/train_deepdep.py` is one of the files hashed by `docs/wide_deep_evaluation.json`, so its current hash no longer matches that lock. The lock and its checkpoints refer to the trainer as it was before the cleanup. The cleanup only removed options; the locked DeepDEP path keeps the configuration the locked checkpoints record. The wide-and-deep path was checked against the pre-cleanup trainer by training one CPU epoch of W1 (`--architecture wide-deep --selective-weight 10 --seed 189 --device cpu --max-epochs 1`) with each. The trained weights, the expression summary and the validation predictions were bit-for-bit identical. The only config difference was the recorded trainer hash.

**Why selectivity weighting barely helps** (`pixi run -e training selectivity-hypotheses`, `results/tables/selectivity/selectivity_hypotheses.md`; validation only). Selective targets already carry 55%, 75% and 86% of the loss at 2×, 5× and 10× gene weight. The checks use a per-gene ridge on DeepDEP's expression input (validation AP 0.612).
- **H2, number of lines.** Refitting on 25%, 50%, 75% and 100% of training lines gave AP 0.580, 0.597, 0.606 and 0.612. That is about +0.015 per doubling, still rising but slowing. More lines would help modestly.
- **H3, weighting the dependent lines.** Giving each gene's dependent training lines (probability > 0.5) 2×, 5× or 10× weight lowered AP: 0.609, 0.599 and 0.586. Rejected in this form.
- **H4, genotype-defined dependencies.** On the most selective quartile, 14 hand-curated genotype-defined dependencies were predicted better from expression than the other 294 genes: median Elastic Net per-gene r 0.49 vs 0.37, Mann-Whitney p = 0.026. Rejected: expression often reflects the genotype. HRAS (r 0.11) and NRAS (0.29) are exceptions.

**Follow-up** (`pixi run -e training selectivity-followup`, `results/tables/selectivity/selectivity_followup.md`; validation only):
- **H5, dependent-line count.** Per-gene accuracy rises with the number of training lines that depend on a gene: Spearman 0.35 for Elastic Net per-gene r. Within every count band it also rises from the least to the most selective quartile. NormLRT barely correlates with that count (Spearman −0.07). So the most selective genes are not harder to predict per gene; genes with few dependent lines are hard in every quartile.
  - The falling AP across quartiles reflects fewer positives per line. On test, lines depend on 55 Q1 genes but 30 Q4 genes, so a random ranking scores 0.142 vs 0.078. Relative to that baseline, Elastic Net is 4.6× above chance in Q1 and 7.0× in Q4.
  - The quartile figure now shows this random-ranking reference.
- **H6, ranking loss.** The per-gene ridge was fine-tuned with its own objective plus λ × ListNet over each line's selective genes. The learning rate, λ and stopping step were chosen on an inner 80/20 split of training lines.
  - With Adam at learning rate 1e-3, the optimizer alone moved the model off the ridge solution. AP fell to 0.54–0.58, an artefact of the optimizer rather than of the loss.
  - At 1e-5 and 1e-4, with a λ = 0 optimizer-only control, the best inner-chosen run reached validation AP 0.6076, against 0.6073 for the ridge on the same 80% of lines (+0.0003). At 1e-4 the ridge itself was best.
  - A ranking objective adds nothing measurable to a per-gene linear model.
