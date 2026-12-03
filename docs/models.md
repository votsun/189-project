# Models

Every model here does the same job. Given a cancer cell line's gene expression, it predicts the CRISPR gene effect for each of the 4,100 target genes; more negative means the line depends more on that gene. Every model is fit on the 893 training lines only. The model codes (B0, M1, W0, ...) match the tables in `results/tables/final/`.

| Code | Name in plain language | What it uses | Preregistered? |
| --- | --- | --- | --- |
| B0 | Average over all cell lines | nothing about the line | yes |
| B0-L | Average for the cancer type | the line's cancer type | yes |
| B1 | Elastic Net | the line's expression | yes |
| M0 | DeepDEP, standard | expression + a description of each gene | yes |
| M1 | DeepDEP, selectivity-aware | same as M0 | yes |
| A1 | DeepDEP, random-gene control | same as M0 | yes |
| W0 | Improved DeepDEP (wide and deep), standard | expression + a description of each gene | no, post hoc |
| W1 | Improved DeepDEP, selectivity-aware | same as W0 | no, post hoc |
| WA1 | Improved DeepDEP, random-gene control | same as W0 | no, post hoc |

## Baselines

**B0: average over all cell lines.** For each gene, predict its average effect across the training lines, so every line gets the same prediction. It knows which genes are generally essential but nothing about individual lines. Any useful model has to beat it.

**B0-L: average for the cancer type.** For each gene, predict its average effect over training lines of the same cancer type (lineage). Lineages with fewer than 10 training lines fall back to B0. This checks whether a model does better than just recognizing the cancer type.

**B1: Elastic Net.** A separate linear model for each target gene: gene effect = a weighted sum of expression levels. The inputs are the 5,000 most variable of the 19,218 protein-coding genes, chosen on training lines. The elastic net penalty shrinks most weights toward zero and sets many exactly to zero, so a typical gene ends up using about 70 of them (middle half: 26–129). The penalty strength and type were tuned for each gene on the validation lines. Code: `src/depsel/elastic_net.py`.

## DeepDEP (M0, M1, A1)

The published Exp-DeepDEP model (Chiu et al., *Sci. Adv.* 2021), reimplemented in `src/depsel/deepdep.py`. It predicts one cell line and gene pair at a time, from two inputs:

```
cell line expression (6,016 genes) ─► expression encoder ─► 50 numbers ─┐
                                      (pretrained on TCGA tumours)      ├─► predictor ─► gene effect
gene fingerprint (3,115 yes/no)    ─► fingerprint encoder ─► 50 numbers ┘
```

- **Expression encoder** (6,016 → 500 → 200 → 50). It starts from weights the DeepDEP authors pretrained on TCGA tumour expression, so it compresses a line's expression into 50 numbers.
- **Gene fingerprint.** Each target gene is described by which of 3,115 published gene sets it belongs to (MSigDB chemical and genetic perturbation, CGP), for example "genes up-regulated after KRAS knockdown". Genes in similar pathways have similar fingerprints, so one network can share what it learns across genes. The **fingerprint encoder** (3,115 → 1,000 → 100 → 50) compresses this to 50 numbers.
- **Predictor** (100 → 250 → 250 → 1). It combines the two summaries into a predicted gene effect.

All three parts are trained together to minimize squared error, with Adam (learning rate 0.001, batches of 500 pairs). Training stops after 3 epochs without improvement on validation, or at 100 epochs.

The three DeepDEP models differ only in the loss:
- **M0** weights every gene equally.
- **M1** (this project's selectivity-aware model) gives errors on the 1,547 selective genes twice the weight.
- **A1** gives twice the weight to a fixed random set of 1,547 genes instead. M1 − A1 isolates the effect of *which* genes are emphasized from the effect of reweighting at all.

Each was trained with 5 seeds (189–193), and the reported predictions are averages over seeds.

**Why it underperforms.** Only 4 of the expression encoder's 50 outputs ever switch on, even in the published weights. During training these can switch off for every line, after which the model predicts the same value for every cell line. In effect, DeepDEP learns gene averages plus a weak, low-dimensional summary of expression. See `docs/deepdep_paper_issues.md` §1–3.

## Improved DeepDEP: wide and deep (W0, W1, WA1)

A post hoc variant designed in this repository after the preregistered test results showed the problem above. Code: `src/depsel/deepdep_wide.py`; training with `scripts/train_deepdep.py --architecture wide-deep`.

**The idea.** Keep DeepDEP's design, a network that shares what it learns across genes through their fingerprints, but stop it from having to squeeze expression through a broken bottleneck. A simple per-gene linear model does the main prediction, and DeepDEP's network only learns corrections on top:

```
prediction(line, gene) = wide(line, gene) + deep(line, gene)
```

```
cell line expression (6,016 genes) ─► 50 principal components ─┬─► wide: per-gene ridge ─────────────┐
                                      (fit on training lines)  │   (fit once, then frozen)           │
                                                               │                                     + ─► gene effect
                                                               └─► deep: predictor ─► correction ────┘
gene fingerprint (3,115 yes/no)    ─► fingerprint encoder ─► 50 numbers ─┘
```

Step by step:

1. **Expression summary.** Each of DeepDEP's 6,016 expression genes is standardized using training lines. Principal component analysis on the training lines then reduces the expression to its 50 main axes of variation, each scaled to unit variance. This replaces the pretrained TCGA encoder: 50 summary numbers that are all used, rather than 50 of which only about 4 work.
2. **Wide part: one ridge regression per gene.** For each target gene, a linear model predicts its effect from the 50 components. Ridge regression is linear regression with a penalty that keeps the weights small. The penalty is chosen separately for each gene by generalized cross-validation on training lines, so the validation lines are not used. This is solved exactly, in one step, and then **frozen**: it does not change during training. On its own it reaches validation AP 0.601, close to Elastic Net's 0.613.
3. **Deep part: DeepDEP's own network.** The fingerprint encoder and predictor are the same as in DeepDEP. The predictor takes the 50 expression components, in place of the old encoder's output, plus the gene's 50-number fingerprint summary. Its output is added to the wide prediction.
4. **Starting point.** The predictor's last layer starts at zero, so before training the model is exactly the ridge model. Training then only keeps changes that lower validation error. In practice it stopped within a few epochs, and the deep part added very little.

Training otherwise follows DeepDEP: the same loss, optimizer, batch size, stopping rule and 5 seeds. W0, W1 and WA1 differ only in the loss, like M0, M1 and A1. W1 and WA1 use 10× weight, chosen from 2×, 5× and 10× by validation AP on seed 189.

**Why the gene weights cannot change the wide part.** Each gene's ridge has its own parameters, and multiplying one gene's loss by a constant does not change which parameters minimize it. So W0, W1 and WA1 share the same wide part. Weighting can only affect the shared deep part, which turned out to contribute little.

**Relation to published work.** The name comes from the *Wide & Deep* model of Cheng et al. (2016, arXiv:1606.07792), built for app recommendations at Google: a linear model ("wide", good at memorizing specific feature combinations) and a neural network ("deep", good at generalizing) whose outputs are summed. This repository's version differs in three ways:
- The wide part is a separate ridge regression per target gene on principal components, rather than a linear model on hand-crafted feature crosses.
- The wide part is fit first in closed form and frozen, rather than trained jointly with the network. The deep part therefore learns the leftover error, closer to fitting a network to a linear model's residuals (stacking or boosting) than to joint training.
- The deep part's last layer starts at zero, so training starts from the linear model.

Linear models and neural networks have both been compared for predicting dependencies from expression (for example DeepDEP itself, and "Prediction of cancer dependencies from expression data using deep learning", *Mol. Omics* 2021, which tested ridge regression and then reduced the expression inputs before its network). A brief search found no published dependency model that adds a fingerprint-based network as a correction to a frozen per-gene ridge. The combination should be treated as specific to this project.

## How the models are scored

All models are compared on the same held-out lines with the same metric. For each cell line, the selective genes are ranked by predicted dependency. Average precision (AP) measures how well the genes the line truly depends on (DepMap probability > 0.5) come first, and the score averages AP over lines. Differences between models use a paired bootstrap over cell lines (10,000 resamples). See `docs/protocol.md` for the full metric set.
