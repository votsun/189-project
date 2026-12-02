# DeepDEP: issues found in the paper and in our retraining

Post hoc analysis (protocol §11), written after the locked test results. It explains why Exp-DeepDEP (M0, M1) did not beat a per-gene mean while Elastic Net (B1) did, and how the original paper could report the opposite. Unless marked as test results, every number here comes from training or validation data.

**Paper:** Chiu et al., "Predicting and characterizing a cancer dependency map of tumors with deep learning," *Sci. Adv.* 2021, 7:eabh1275. Read from the open-access copy, <https://pmc.ncbi.nlm.nih.gov/articles/PMC8378822/>. Quotes are verbatim from the article. Items marked *(summary)* come from a machine summary of the later sections and the methods, not checked word for word. The supplementary figures and tables were not read.

## Summary

1. DeepDEP's expression bottleneck is almost entirely inactive. The paper reports this itself, and the published weights confirm it.
2. In our retraining, the bottleneck often switches off **completely** within the first epoch. The model then predicts a fixed value per gene for every cell line. This happened in 4 of the 15 locked checkpoints and in both post hoc variants.
3. Neither the TCGA pretraining nor the fingerprint encoder is the root cause. A randomly initialized encoder with a learned gene embedding collapses in the same way. Standardizing the inputs and starting predictions at the mean do not prevent it either. What prevents it is the zero floor of the ReLU at the 50-unit bottleneck: once every unit is below zero for every line, no gradient reaches the encoder.
4. With a LeakyReLU bottleneck (together with standardized inputs and a mean-start output), the expression pathway survives. A 12-epoch run at seed 189 reached validation AP 0.563. That beats the gene mean and collapsed M0 clearly, but only ties the lineage mean and stays well below Elastic Net (§6).
5. With the pathway stabilized, CGP fingerprints beat a learned gene embedding (validation AP 0.570 vs 0.561 over 3 seeds; §7). The stabilized fingerprint model is the best DeepDEP configuration so far and beats the lineage mean, but it remains about 0.044 AP below Elastic Net.
6. The paper's advantage over conventional ML rests on weak baselines, no gene-mean or lineage baseline, a pooled correlation dominated by differences between genes, and a 28-line test set.

## 1. The bottleneck is almost entirely inactive

The paper, on the trained models: "only two neurons carried nonzero values after the final training using the CCL dependency data" (over 10 repeats: "average, 2.1 nonzero neurons; range, 1 to 3"). The authors attribute this to the "limited diversity and sample size of CCLs (n = 222 for training) and intercorrelation of gene expression levels". *(Summary:)* they describe it as neuron degradation that prevents overfitting.

Our checks (`scripts/diagnose_deepdep_collapse.py`). A unit counts as active if it is nonzero for at least one sample:

| Encoder | Data | Active units (of 50) |
| --- | --- | --- |
| Published TCGA-pretrained autoencoder, before fine-tuning | TCGA tumours, its own pretraining data (n = 8,238) | 4 |
| same | DeepDEP's 2018 CCLE lines (n = 278) | 4 |
| same | our DepMap training lines (n = 893) | 4 |
| Authors' trained Exp-DeepDEP (`model_exp_paper.h5`) | their 278 CCLE lines | 2 |

The pretrained weights already pass only 4 numbers about expression, even on the tumours they were trained on. So the problem is not caused by our PyTorch port, by symbol mapping, or by DepMap inputs differing from TCGA. In the authors' own trained model, the predictions vary about 5× more between genes than between cell lines: the median SD across lines per gene is 0.076, and across genes per line it is 0.397.

## 2. In our retraining the bottleneck often switches off completely

When no bottleneck unit is active, the expression encoder outputs zeros for every line. The model then predicts one fixed value per gene for every line.

| Run | Data used | Outcome |
| --- | --- | --- |
| Locked M0 seeds 189 and 193, M1 seed 189, A1 seed 189 | validation and test predictions | identical for every line |
| Other 11 locked checkpoints | same | vary across lines (median per-gene SD 0.04) |
| E0 (learned gene embedding, TCGA encoder), seed 189, 12 epochs | validation | 0/50 units active, identical for every line, AP 0.528 |
| E0R (learned gene embedding, **random** encoder), seed 189, 12 epochs | validation | 0/50 units active, identical for every line, AP 0.529 |

For comparison, validation AP is 0.5325 for the per-gene mean (B0), 0.560 for the lineage mean (B0-L) and 0.613 for Elastic Net (B1).

On test, the collapsed checkpoints score AP 0.544–0.546, below B0 at 0.547. Leaving them out raises test AP only slightly, from 0.554 to 0.559 for M0 and from 0.557 to 0.560 for M1. That is still far below B1 at 0.614. The locked results are not changed.

## 3. Why it collapses

During the first epoch of E0 (seed 189, locked optimizer and batch size, `scripts/diagnose_deepdep_collapse.py`):

| Encoder | Active units at start | Batch losses early on | Active units over the first epoch (of ~7,100 batches) |
| --- | --- | --- | --- |
| TCGA-pretrained | 4 | 9.4 at batch 1 | 21 at batch 5, 1 at batch 50, **0 from batch 100** |
| He-uniform random | 44 | about 2,700 at batch 2 | 15 at batch 5, about 9 at batches 50–500, **0 by batch 4,000** |

The typical squared error once training settles is about 0.09.

- **Large early losses speed it up but are not required.** Inputs are unscaled log2(TPM+1) values, with per-gene means up to about 14, and the pretrained bottleneck units output values around 13. The first predictions are therefore far off, and early losses are 100× to 30,000× the settled level. That explains how fast the units die in the traces above. But in §6, standardized inputs with a mean-start output began near the settled loss and still ended epoch 1 with no active units. *An earlier version of this document named the large early losses as the trigger. §6 disproves that.*
- **The ReLU floor is what makes it permanent.** A ReLU unit that is at or below zero for every line passes no signal and receives no gradient, so it can never come back. With LeakyReLU at the bottleneck, units were also at zero after epoch 1, but recovered to 2–13 active units from epoch 2 on (§6). Why training pushes the units down at all, even from a gentle start, is not established. One plausible cause, untested: the gene representation can fit each gene's mean faster than the 893 training lines can support a useful expression signal, so early updates favour the gene-mean solution.
- **What remains.** With the bottleneck switched off, the gene representation and predictor can still fit each gene's mean. This explains why the training loss keeps falling while the model ignores expression.
- **What this rules out.** The pretrained weights are not the only cause, because a random encoder also collapses. The fingerprint encoder is not the cause either, because a learned embedding also collapses.
- **Why the paper still had 1–3 active units.** Their model was trained in Keras 1.2.2 on 222 lines and 1,298 genes, so the batches and the number of updates per epoch differ. Our 11 non-collapsed checkpoints most likely kept a few units in the same way. Both outcomes are fragile.

## 4. Why the paper reports DeepDEP beating conventional ML

- **No gene-mean or lineage baseline.** The paper's headline pooled correlation is "ρ = 0.87 across 28 testing CCLs × 1298 DepOIs". Most of it comes from differences between genes: on our test set, the per-gene training mean alone reaches per-line r = 0.907 without any personalization. The paper's per-gene metric is better (mean ρ 0.18 over 1,298 genes), but it is never compared with a mean or lineage baseline. The authors do restrict some analyses to "DepOIs that cannot be simply predicted by the mean value across CCLs".
- **Weak conventional baselines.** "Six linear and nonlinear ML methods with a total of 18 settings" reached average per-gene ρ 0.03 to 0.11, against 0.18 for DeepDEP. The SVMs with Gaussian or radial kernels "failed to converge". *(Summary:)* the methods were lasso, ridge, elastic net and SVMs. They used either the full data or the top 50 PCA/NMF components per data type, plus gene fingerprints ("250 dimensions in total"). Our Elastic Net is fit separately for each gene on 5,000 standardized expression genes, with per-gene tuning. It reaches a selective per-gene r of 0.28 on test. The genes and data differ, so this is not a direct comparison.
- **Small test set.** "We randomly partitioned CCLs into training/validation (90%) and testing (10%) sets": 28 test lines out of 278. A per-gene correlation over 28 lines is noisy.
- **Pretraining comparison.** The paper reports per-gene ρ 0.08 ± 0.07 without pretraining and 0.18 with it. Section 1 shows the pretrained encoder passes only 4 units. Its benefit may therefore come from starting with few active units and a less violent first epoch, rather than from transferring rich tumour features. This is our interpretation and is untested.

## 5. Implications for this project

- The locked M0 vs M1 comparison tests a loss change on a model that, in some seeds, does not use expression at all. The M1 − M0 differences are real but small, and the comparison holds only within that limitation. Report it this way.
- Learned gene embeddings (E0) could not be judged while the expression pathway collapsed. The plain 12-epoch E0 run says nothing about gene representation: it is a collapsed model. With a LeakyReLU bottleneck the pathway survives (§6), so the representation comparison can now be run.
- Scope: one seed per variant, 12 epochs each. The collapse mechanism is shown directly. How often it happens across seeds for E0 and E0R has not been measured.

## 6. Stabilizing the bottleneck (validation, seed 189, 12 epochs)

All runs use E0R: a learned gene embedding and a randomly initialized encoder. Everything else follows the locked settings: Adam with learning rate 0.001, batches of 500 pairs, and stopping on validation MSE with patience 3, which never triggered within 12 epochs. Each fix was added on top of the previous one. "Active units" counts bottleneck units positive for at least one training line, logged each epoch by the trainer.

| Run | Trainer flags | Active units after epochs 1 / 6 / 12 | Best epoch | Validation AP | Validation MSE |
| --- | --- | --- | --- | --- | --- |
| E0R, no fix | `--encoder-init random` | dead (0 at the end) | 11 | 0.529 | 0.0887 |
| + standardized expression | `--standardize-expression` | 0 / 0 / 0 | 11 | 0.528 | 0.0893 |
| + mean-start output | `--output-init mean` | 0 / 0 / 0 | 12 | 0.527 | 0.0892 |
| + LeakyReLU bottleneck | `--bottleneck-activation leaky` | 0 / 3 / 4 (13 at epoch 2) | 10 | **0.563** | **0.0845** |

The first row predates the per-epoch unit log and was checked on its final checkpoint. The trainer's mean-start option zeros the final layer's weights and sets its bias to the mean training effect. LeakyReLU uses slope 0.01.

Validation comparison of the LeakyReLU run (`results/validation_comparison/E0R_vs_M0.md`, 10,000 paired bootstrap resamples over 192 validation lines):

| Model | Validation AP | Selective per-gene r | E0R − model, AP [95% CI] |
| --- | --- | --- | --- |
| Gene mean (B0) | 0.5325 | n/a | +0.031 [+0.024, +0.038] |
| Locked M0 seed 189 (collapsed) | 0.532 | n/a | +0.032 [+0.025, +0.039] |
| Locked M0 seeds 190–192 (not collapsed) | 0.551–0.558 | | not computed |
| Lineage mean (B0-L) | 0.5595 | 0.174 | +0.004 [−0.004, +0.012] |
| **E0R, stabilized** | **0.563** | **0.197** | |
| Elastic Net (B1) | 0.613 | 0.311 | −0.050 [−0.056, −0.045] |

- **It works as a fix.** The expression pathway survives and the predictions vary across lines. The model beats the gene mean on every metric, and beats the lineage mean on per-gene r (+0.023 [+0.005, +0.042]) and MAE. It is the best DeepDEP configuration so far on validation AP and ties the best on MSE.
- **It does not close the gap to Elastic Net.** It trails Elastic Net by 0.05 AP and 0.11 in per-gene r, in every NormLRT quartile.
- **Limits.**
  - One seed and 12 epochs; validation AP was still rising (0.5628 at epoch 12).
  - The fixes were added cumulatively. LeakyReLU alone, without the other two, was not tested.
  - Several of these choices were made after seeing validation results for the same seed.
  - This is not a comparison with the gene embedding off. An M0R with the same fixes (fingerprint encoder, `--gene-input fingerprint`) is needed for that.

## 7. Fingerprints vs learned embedding, both stabilized (validation, seeds 189–191)

This is the representation test from protocol §11. Both arms use all three fixes from §6 (`--encoder-init random --standardize-expression --output-init mean --bottleneck-activation leaky`). They differ only in `--gene-input`. To fit a one-hour budget, the runs use 3 seeds and at most 15 epochs, with the locked early stopping (validation MSE, patience 3). Report: `results/validation_comparison/E0R_vs_M0R.md`, 10,000 paired bootstrap resamples over 192 validation lines.

| Model | Validation AP (seed SD) | MSE | Selective per-gene r | Best epochs |
| --- | --- | --- | --- | --- |
| Gene mean (B0) | 0.5325 | 0.0878 | n/a | |
| Lineage mean (B0-L) | 0.5595 | 0.0856 | 0.174 | |
| Locked M0, seeds 190–192 (not collapsed) | 0.551–0.558 | 0.084–0.085 | | 6–14 |
| **M0R**: fingerprints, stabilized | **0.570 (0.002)** | **0.0836** | **0.209** | 15, 14, 14 |
| E0R: learned embedding, stabilized | 0.561 (0.004) | 0.0846 | 0.192 | 15, 8, 7 |
| Elastic Net (B1) | 0.613 | 0.0785 | 0.311 | |

E0R − M0R: AP −0.009 [−0.012, −0.006], per-gene r −0.017 [−0.023, −0.011], MSE +0.0011 [+0.0006, +0.0015]. E0R is worse on every metric, with the intervals excluding 0, and in every NormLRT quartile; the gap is largest in Q4 (−0.020).

- **The learned embedding does not help. The CGP fingerprints are better.** This contradicts the shared-weights hypothesis from the training-only linear check (`results/tables/hypotheses.md`, H3), where tying coefficients to fingerprints hurt. Once the expression pathway survives, the fingerprints' sharing across related genes is an advantage. A free 50-d vector per gene, learned from 893 lines, overfits. E0R stopped early at epochs 7–8 for two of three seeds, while M0R was still improving at 14–15.
- **The main fix is stabilization, not representation.** M0R beats every locked DeepDEP checkpoint on validation (best 0.558) and the lineage mean (by about +0.010 AP; no interval was computed for this pair). That makes it the only DeepDEP configuration so far that clearly uses expression beyond lineage.
- **Elastic Net still wins by a wide margin:** about −0.044 AP and −0.10 per-gene r for M0R, in every NormLRT quartile. The original question (why B1 beats DeepDEP) now has a two-part answer:
  - the locked DeepDEP often ignored expression because of the bottleneck collapse;
  - even when stabilized, DeepDEP learns less from 893 lines than per-gene Elastic Net.
- **Limits.**
  - Three seeds, all chosen after the stabilizers were picked on seed 189.
  - The 15-epoch cap stopped M0R while it was still improving, so M0R is if anything underestimated. That does not affect the conclusion against E0R.
  - All of this is validation only and post hoc. The test split has not been used for any of it.

If you want a test-set number, protocol §11 requires both partners to agree on the configuration (M0R, stabilized) before scoring it, and the result is reported as post hoc next to the locked results.

## 8. Wide-and-deep variant

**Where the information is lost.** Separate per-gene ridge regressions were fit on training lines and scored on validation (post hoc). They used DeepDEP's own expression input compressed to different widths:

| Expression representation | Validation AP | Selective per-gene r |
| --- | --- | --- |
| Elastic Net input (top 5,000 genes) | 0.612 | 0.302 |
| DeepDEP input (6,016 genes) | 0.613 | 0.302 |
| 200 principal components | 0.602 | 0.282 |
| 50 principal components (DeepDEP's bottleneck width) | 0.601 | 0.279 |
| 10 principal components | 0.580 | 0.227 |
| 4 principal components (what the published encoder effectively passes) | 0.565 | 0.182 |

- DeepDEP's input carries as much information as Elastic Net's.
- A 50-dimensional bottleneck keeps almost all of it.
- The trained networks perform like a 4-component model: the stabilized M0R scores 0.570.

The gap to Elastic Net is therefore about how much of the bottleneck the network uses, not the input data or the bottleneck's size.

**Design** (`src/depsel/deepdep_wide.py`, trainer flag `--architecture wide-deep`, model IDs W0, W1, WA1). Prediction = wide part + deep part:

- **Expression summary.** Expression is standardized on training lines, reduced to the top 50 principal components of training lines, and scaled to unit variance. This replaces the TCGA encoder, so nothing can collapse.
- **Wide part.** One ridge regression per gene on the 50 components, solved exactly on that gene's measured training lines. The penalty is chosen per gene by generalized cross-validation (GCV) from 10⁻¹ to 10⁵. The part is then frozen.
  - Gene weights in the loss cannot change a single gene's ridge fit, so the wide part is identical for W0 and W1. The two models differ only in the loss on the deep part, as M0 and M1 do.
  - On its own, the wide part scores validation AP 0.601 and MSE 0.0798.
- **Deep part.** DeepDEP's CGP fingerprint encoder and its 100 → 250 → 250 → 1 predictor, taking the 50 components in place of the expression encoder's output. Its last layer starts at zero, so epoch 0 is exactly the wide model. The deep part has to earn any change from there on validation.
- Optimizer, batch size, early stopping and the selectivity weights follow the locked settings.

**Cost.** Fitting the components and the wide part takes about 1 second. Training takes about 22 seconds per epoch on an Apple-silicon GPU (MPS), measured over 300 batches without saving anything.

**Result** (validation, seeds 189–193, at most 15 epochs, locked early stopping; two runs at a time on the GPU, 18 minutes in total; `results/validation_comparison/W1_vs_W0.md`, 10,000 paired bootstrap resamples over 192 validation lines):

| Model | Validation AP (seed SD) | MSE | Selective per-gene r | Best epochs |
| --- | --- | --- | --- | --- |
| Lineage mean (B0-L) | 0.5595 | 0.0856 | 0.174 | |
| Stabilized DeepDEP with fingerprints (M0R, §7) | 0.570 | 0.0836 | 0.209 | |
| Wide part alone (epoch 0) | 0.6006 | 0.07982 | | |
| **W0**: wide and deep, standard loss | **0.6003 (0.0004)** | 0.0799 | 0.279 | 2, 1, 1, 2, 4 |
| **W1**: wide and deep, 2× selective weight | **0.6002 (0.0003)** | 0.0799 | 0.279 | 1, 1, 3, 5, 1 |
| Elastic Net (B1) | 0.6133 | 0.0785 | 0.311 | |

- **The deep part adds nothing.** All 10 runs stopped early (best epochs 1–5), and the chosen epoch is within ±0.0006 AP of the wide part alone. Training loss kept falling while validation did not improve, so the deep network fits noise in the training lines. The trainer does not consider epoch 0, so the reported W0/W1 numbers are marginally below the wide part alone.
- **The selectivity-aware loss changes nothing here.** W1 − W0 AP is −0.0001 [−0.0005, +0.0003], and no metric or NormLRT quartile differs. Because the deep part contributes almost nothing, the loss weighting has nothing to act on. The random-gene control (WA1) was not run.
- **Compared with the baselines,** wide and deep beats every earlier DeepDEP configuration by a wide margin (+0.030 AP over M0R) and the lineage mean (+0.041 [+0.035, +0.047]). It is still below Elastic Net: −0.013 [−0.016, −0.011] AP and −0.032 per-gene r. That gap is the cost of compressing expression to 50 components, matching the ridge check above (0.601 vs 0.613).
- **Conclusion.** With 893 training lines, a per-gene linear model on expression captures everything a DeepDEP-style network can use. The deep part finds no nonlinear signal on top. The original question (why Elastic Net beat DeepDEP) is now fully accounted for:
  - the locked DeepDEP often discarded expression (§2–3);
  - even when expression survives, the remaining signal is linear and gene-specific, which Elastic Net models directly.
- **Limits.**
  - Post hoc and validation only.
  - At most 15 epochs, but no run came close to the cap.
  - One deep architecture, with no tuning of its learning rate or regularization.
  - The wide part was fit on in-sample training residuals. Out-of-fold residuals might give the deep part a cleaner target, but a gain larger than the 0.013 gap to Elastic Net is unlikely given these results.

**Full pipeline and test result** (post hoc, reported alongside the locked evaluation; lock `docs/wide_deep_evaluation.json` committed in 2175eae before the test split was scored; `results/wide_deep_evaluation/metrics.json`; 10,000 paired bootstrap resamples over 192 test lines).

- **Sweep:** on seed 189, W1 scored validation AP 0.6002 at 2×, 0.6006 at 5× and 0.6010 at 10×, so 10× was chosen.
- **Final runs:** W0, W1 and WA1 × seeds 189–193, with the locked 100-epoch cap; best epochs were 1–7.

| Model (test) | AP (seed SD) | MSE | Selective per-gene r |
| --- | --- | --- | --- |
| Gene mean (B0) | 0.5469 | 0.0869 | |
| Locked M0 | 0.5537 (0.0081) | 0.0860 | 0.117 |
| Locked M1 | 0.5568 (0.0075) | 0.0855 | 0.151 |
| Lineage mean (B0-L) | 0.5720 | 0.0843 | 0.179 |
| W0 | 0.6065 (0.0002) | 0.0796 | 0.270 |
| W1 (10×) | 0.6071 (0.0001) | 0.0795 | 0.271 |
| WA1 (10× on random genes) | 0.6071 (0.0001) | 0.0795 | 0.271 |
| Elastic Net (B1) | 0.6138 | 0.0795 | 0.281 |

- **Primary comparison:** W1 − W0 AP is +0.0005 [+0.00003, +0.0011]. The interval only just excludes zero, and the effect is about a tenth of a percent.
- **Against the control:** W1 − WA1 is 0.0000 [−0.0002, +0.0002]. Upweighting random genes gives the same gain, so the small W1-over-W0 difference does not come from targeting selective genes.
- **Against the baselines:** wide and deep beats the locked DeepDEP models by about 0.05 AP (W1 − M1 +0.050 [+0.045, +0.056]) and the lineage mean by +0.035 [+0.030, +0.041]. It remains below Elastic Net: −0.0067 [−0.0088, −0.0046] AP, with the same MSE.
- **Conclusion:** fixing how expression enters DeepDEP closes most of the gap to Elastic Net, but not all of it. The selectivity-aware loss still shows no selectivity-specific benefit.

**What the outcome would have meant.**
- If W0 improves on its wide part, the deep network adds nonlinear signal that a per-gene linear model misses.
- If it does not, 893 training lines carry no such signal that this architecture can use.
- W1 vs W0, with WA1 as the control, then tests the selectivity-aware loss on a model that does use expression.

## Reproducing

```bash
pixi run --locked -e training python scripts/diagnose_deepdep_collapse.py --device mps   # sections 1 and 3
pixi exec --spec h5py --spec numpy --spec pandas \
    python scripts/diagnose_deepdep_collapse.py --authors-model-only                        # authors' model, section 1
pixi run --locked -e training deepdep-train --gene-input embedding --seed 189 --device mps \
    --max-epochs 12 --output-dir results/deepdep_e0/quick_seed189                           # E0, section 2
pixi run --locked -e training deepdep-train --gene-input embedding --encoder-init random --seed 189 \
    --device mps --max-epochs 12 --output-dir results/deepdep_e0r/quick_seed189              # E0R, sections 2 and 6
pixi run --locked -e training deepdep-train --gene-input embedding --encoder-init random \
    --standardize-expression --seed 189 --device mps --max-epochs 12 \
    --output-dir results/deepdep_e0r/quick_std_seed189                                       # section 6, row 2
pixi run --locked -e training deepdep-train --gene-input embedding --encoder-init random \
    --standardize-expression --output-init mean --seed 189 --device mps --max-epochs 12 \
    --output-dir results/deepdep_e0r/quick_std_mean_seed189                                  # section 6, row 3
pixi run --locked -e training deepdep-train --gene-input embedding --encoder-init random \
    --standardize-expression --output-init mean --bottleneck-activation leaky --seed 189 \
    --device mps --max-epochs 12 --output-dir results/deepdep_e0r/quick_std_mean_leaky_seed189   # section 6, row 4
pixi run --locked -e training compare-validation --challenger E0R --reference M0 \
    --run E0R=results/deepdep_e0r/quick_std_mean_leaky_seed189 \
    --run M0=results/final_evaluation_validation/M0_seed189_validation.parquet                 # section 6 comparison
# section 7: for seed in 189 190 191 and gene input fingerprint (m0r) / embedding (e0r):
pixi run --locked -e training deepdep-train --gene-input <fingerprint|embedding> --encoder-init random \
    --standardize-expression --output-init mean --bottleneck-activation leaky --seed <seed> \
    --device mps --max-epochs 15 --output-dir results/deepdep_<m0r|e0r>/stable_seed<seed>
pixi run --locked -e training compare-validation --challenger E0R --reference M0R \
    --run E0R=results/deepdep_e0r/stable_seed189 --run M0R=results/deepdep_m0r/stable_seed189 ...  # all three seeds
```

Both diagnostics need the capsule data (README step 6). On Apple-silicon GPUs, unit counts can differ by one or two between runs, because MPS is not bit-for-bit deterministic. The timing of the collapse is reproducible.
