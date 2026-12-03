# Findings

A plain-language summary of what this project found. Model codes are given in brackets for readers who want to look up the details in the tables. All numbers are on the 192 held-out test cell lines unless marked as validation.

## Main conclusion

**Selectivity is the wrong thing to target. How many cell lines show each dependency matters more.** The clearest evidence comes from the improved DeepDEP (section 3), the version that actually uses expression and comes within 0.007 AP of Elastic Net.

- **Emphasizing selective genes does nothing for the improved DeepDEP.** With 10× weight on selective genes it scores 0.6071 on test, against 0.6065 for standard training and 0.6071 with the same weight on random genes. For the published DeepDEP the gain was small: +0.003 over standard and +0.002 over the random-gene control.
- **Selective genes are not the hard cases.** Per gene, both the improved DeepDEP and Elastic Net predict more selective genes *better*. The improved DeepDEP's median per-gene correlation rises from 0.23 in the least selective quarter to 0.36 in the most selective.
- **Genes with few dependent cell lines are the hard cases.** The improved DeepDEP's median per-gene correlation is 0.19 for genes that 1–10 training lines depend on, against 0.34 for genes with more than 100. Elastic Net shows the same pattern (0.19 vs 0.36), at every level of selectivity.
- **More cell lines help; reweighting does not.** The per-gene ridge at the core of the improved DeepDEP gains about 0.015 AP each time the number of training lines doubles. Every reweighting or ranking objective we tried left accuracy flat or lower (section 4).

Wider cell line coverage, especially more lines that carry rare dependencies, should do more for predicting selective dependencies than changing how the loss weights genes. This conclusion comes from post hoc analyses (sections 3–5), mostly on validation data. The coverage evidence comes from refitting on fewer lines and extrapolating a curve that is already flattening, not from adding new lines.

## The question

The preregistered question: can a cancer dependency model get better at predicting *selective* dependencies by training on them harder? A selective dependency is a gene that only some cancer cell lines need to survive. Such genes are the interesting drug targets, but most of the signal in DepMap comes from genes nearly every line needs.

- **Data.** DepMap Q3 2026: gene expression and CRISPR gene effects for 1,292 cancer cell lines and 4,100 target genes. Lines are split into 893 training, 192 validation and 192 test lines, with all lines from the same patient kept together (`docs/splits.md`).
- **Selective genes.** 1,547 of the targets, chosen from the training lines only by how unevenly their effects are distributed (NormLRT, `docs/normlrt.md`).
- **Main metric.** For each test cell line, rank the selective genes by predicted dependency and measure how well the genes the line truly depends on (DepMap probability > 0.5) come first (average precision, AP). The score is the average over lines.
- **Models.**
  - DeepDEP, a published neural network that predicts gene effects from expression [M0].
  - The same network trained with twice the weight on selective genes [M1].
  - A control that puts the same extra weight on random genes [A1].
  - Elastic Net, a separate regularized linear model for each gene [B1].
  - Two simple references: each gene's average effect [B0], and its average within the line's cancer type [B0-L].

The models, metric and analyses were fixed in advance (`docs/protocol.md`) and the test split was scored once.

## 1. The preregistered result

| Model | Test AP |
| --- | --- |
| Average over all cell lines [B0] | 0.547 |
| DeepDEP, standard [M0] | 0.554 |
| DeepDEP, random-gene control [A1] | 0.555 |
| DeepDEP, selectivity-aware [M1] | 0.557 |
| Average for the cancer type [B0-L] | 0.572 |
| **Elastic Net [B1]** | **0.614** |

- The selectivity-aware loss helped slightly: +0.003 AP over standard DeepDEP (95% interval +0.002 to +0.005), and +0.002 over the random-gene control (+0.001 to +0.003). The gain is real but small.
- Elastic Net beat every DeepDEP model by about 0.06 AP. DeepDEP did not even beat the cancer-type average.

Full tables: `results/tables/final/results_tables.md`.

## 2. Why DeepDEP lost

**DeepDEP mostly ignores expression.** Expression enters DeepDEP through a 50-unit bottleneck that was pretrained on tumour data. In the published weights only 4 of the 50 units ever switch on, even on the tumours they were trained on. The paper itself reports about 2 active units after training. In our retraining, the remaining units often switched off completely: 4 of the 15 locked models predict the same value for every cell line. A unit that switches off for every line gets no learning signal, so it cannot recover.

**The information is there.** A separate ridge regression per gene, on exactly the expression DeepDEP receives, scores validation AP 0.613, the same as Elastic Net. Compressed to 50 summary components it still scores 0.601, but compressed to 4 it drops to 0.565. DeepDEP performs like the 4-component version.

**The paper's comparison was favourable to DeepDEP.** It used weak conventional baselines, no gene-average or cancer-type baseline, a correlation pooled across genes that mostly rewards knowing which genes are generally essential, and a 28-line test set.

Details: `docs/deepdep_paper_issues.md` §1–5.

## 3. Fixing DeepDEP (post hoc)

The improved DeepDEP ("wide and deep", [W0]) replaces the pretrained bottleneck:
- a frozen per-gene ridge regression on 50 expression summary components fit on the training lines (the "wide" part);
- DeepDEP's own gene-fingerprint encoder and predictor, which learn whatever the ridge misses (the "deep" part).

It was designed after the test split had been opened, so it is reported as post hoc, alongside the preregistered result rather than in place of it. Its settings were locked and committed before it was scored on test.

| Model | Test AP |
| --- | --- |
| DeepDEP, as published [M0] | 0.554 |
| DeepDEP, improved [W0] | 0.607 |
| DeepDEP, improved, selectivity-aware at 10× [W1] | 0.607 |
| DeepDEP, improved, random-gene control at 10× [WA1] | 0.607 |
| Elastic Net [B1] | 0.614 |

- **The fix closes most of the gap.** The improved model is 0.05 AP better than the published one, and 0.007 below Elastic Net.
- **The deep part adds almost nothing.** Training starts from the ridge alone and stops within a few epochs, because validation accuracy stops improving.
- **The selectivity-aware version doesn't help here.** It scores 0.0005 above standard, and exactly the same as the random-gene control.

Details: `docs/deepdep_paper_issues.md` §8; tables 4–5 in `results/tables/final/results_tables.md`.

## 4. Why emphasizing selective genes barely helps

These checks use the per-gene ridge on DeepDEP's expression input, the model that forms the improved DeepDEP's core. H5 also scores the improved DeepDEP directly. Selective genes are 38% of targets, so 2× weight already puts 55% of the training loss on them and 10× puts 86%. Moving from 2× to 10× changed nothing. Six checks on validation (`results/tables/selectivity/`) explain why:

| | Check | Result |
| --- | --- | --- |
| H1 | Can weighting a gene change that gene's own fit? | No. Where each gene has its own parameters, scaling its loss leaves its best fit unchanged. Weighting can only move shared capacity between genes. |
| H2 | Would more cell lines help? | Modestly. Accuracy rises about 0.015 AP each time the number of training lines doubles, and the rise is slowing. |
| H3 | Would emphasizing the lines that depend on each gene help? | No. It lowers accuracy (0.612 → 0.586 at 10×). |
| H4 | Are genotype-driven dependencies invisible to expression? | No. Well-known genotype-defined dependencies (KRAS, BRAF, EGFR, ERBB2, MDM2, WRN, and others) are predicted *better* than other highly selective genes, because expression carries their downstream signature. HRAS and NRAS are exceptions. |
| H5 | Are highly selective genes the hard cases? | No. Per gene, more selective genes are predicted better, by both the improved DeepDEP and Elastic Net. The hard cases are genes that few lines depend on, at every level of selectivity. |
| H6 | Would training on the ranking directly help? | No. A ranking loss on top of the per-gene ridge added +0.0003 AP. |

**Conclusion.** Emphasizing selective genes targets genes that are not the hard cases. No reweighting or ranking objective we tried improves on the per-gene model at the improved DeepDEP's core. What limits accuracy is how many cell lines show each dependency, which more cell lines would address.

## 5. Why Elastic Net's lead grows with selectivity

`results/figures/ap_by_normlrt_quartile.png` splits the selective genes into four equal groups, from least (Q1) to most (Q4) selective. Elastic Net's lead over every other model is largest in Q4. It is not because Elastic Net is relatively better at selective genes.

- **For less selective genes, knowing which genes are usually essential gets most of the ranking right.** Every model learns that. The average over all cell lines reaches 94% of Elastic Net's score in Q1.
- **For the most selective genes, the ranking depends on telling cell lines apart.** The dependency is concentrated in a subset of lines, so a gene's average says little about any particular line. The average over all cell lines reaches only 74% of Elastic Net's score in Q4.
- **So the same per-gene edge counts for more in Q4.** Elastic Net's per-gene correlation edge over the improved DeepDEP is similar in every group (+0.012 to +0.017). It shows up as 0.003 AP in Q1 but 0.018 AP in Q4. Models that barely tell lines apart (the published DeepDEP and the two averages) fall furthest behind in Q4.
- **The scores fall across the groups mainly because the baseline falls.** Each line depends on about 55 Q1 genes but only 30 Q4 genes, so even a random ranking drops from 0.142 to 0.078. Relative to random, Elastic Net is 4.6× better in Q1 and 7.0× better in Q4.

## Limits

- One data release, one split and one cancer cell line panel. Results on tumours may differ.
- The main conclusion and everything after section 1 are post hoc. The improved DeepDEP was designed after seeing test results, though it was locked before its own test run. The checks in section 4 use validation data only.
- The genotype list in H4 is hand-picked (14 genes).
- The benefit of more cell lines is extrapolated from refitting on subsets of the existing 893 lines. Adding new lines, which may differ from the existing ones, was not tested.
