"""Training-only checks of why Elastic Net (B1) beat Exp-DeepDEP (M0/M1).

No test data are read. Every number comes from the 893 training lines, using
5-fold cross-validation over lines where a model is fit, so these checks cannot
leak into the locked test comparison. Results go to
results/tables/deepdep_diagnosis/hypotheses.md.

H1  Biomarker access: for each target, the single expression gene most
    correlated with its gene effect, and whether that gene is among Elastic
    Net's 5,000 inputs or DeepDEP's 6,016 inputs.
H2  Representation: cross-validated ridge accuracy from lineage alone, from
    Elastic Net's input, and from DeepDEP's input (full, and compressed to 50
    principal components, a linear stand-in for the 50-d encoder bottleneck).
H3  Shared vs per-gene coefficients: on the same 50 components, per-gene ridge
    (Elastic-Net-like) vs a bilinear model whose gene coefficients must be a
    linear function of the gene's CGP fingerprint (how DeepDEP shares weights).
H4  Fingerprint information: duplicate fingerprints and sparsity.
H5  DeepDEP input scale: raw log2(TPM+1), constant columns, and the shift
    from the 2018 CCLE means its TCGA-pretrained encoder expects.

    pixi run -e training hypotheses
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depsel import data  # noqa: E402
from depsel.elastic_net import N_FEATURES  # noqa: E402
from style import RESULTS, markdown_table  # noqa: E402

SEED = 0
FOLDS = KFold(5, shuffle=True, random_state=SEED)
RIDGE_ALPHAS = np.logspace(-1, 5, 13)
BILINEAR_LAMBDAS = [1e-1, 1, 10, 100, 1e3, 1e4]
N_COMPONENTS = 50


def gene_groups(effects: pd.DataFrame) -> pd.Series:
    """'S Q1'..'S Q4' for selective targets (training-NormLRT quartiles), else 'non-selective'."""
    targets = data.load_target_genes()
    table = pd.read_parquet(data.ROOT / "selectivity" / "selectivity_train_seed189.parquet")
    selective = targets.index[targets["selective"]]
    quartile = pd.qcut(table.loc[selective, "normlrt"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    groups = pd.Series("non-selective", index=targets.index)  # quartiles cut on all 1,547, as in evaluation
    groups[quartile.index] = "S " + quartile.astype(str)
    return groups.reindex(effects.columns)


def per_gene_r(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    pc, yc = pred - pred.mean(0), y - y.mean(0)
    return (pc * yc).sum(0) / np.sqrt((pc ** 2).sum(0) * (yc ** 2).sum(0))


def zscore(a: np.ndarray) -> np.ndarray:
    sd = a.std(0)
    return (a - a.mean(0)) / np.where(sd == 0, 1, sd)


def h1_biomarkers(x, y, groups, en_genes, dd_genes) -> pd.DataFrame:
    rx = zscore(x.rank().to_numpy())
    ry = zscore(y.rank().to_numpy())
    corr = np.abs(rx.T @ ry) / len(rx)  # |Spearman|, features x targets
    best = x.columns[corr.argmax(0)]
    frame = pd.DataFrame({"best_r": corr.max(0), "in_en": best.isin(en_genes), "in_dd": best.isin(dd_genes)},
                         index=y.columns)
    return frame.groupby(groups).agg(
        genes=("best_r", "size"), median_best_abs_spearman=("best_r", "median"),
        best_biomarker_in_EN_inputs=("in_en", "mean"), best_biomarker_in_DeepDEP_inputs=("in_dd", "mean"))


def h2_representations(reps: dict, y: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    out = {}
    for name, design in reps.items():
        pred = cross_val_predict(RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True), design, y, cv=FOLDS)
        out[name] = pd.Series(per_gene_r(pred, y), index=groups.index).groupby(groups).median()
    return pd.DataFrame(out)


def h3_shared_weights(expr: np.ndarray, y: np.ndarray, fingerprints: np.ndarray, groups: pd.Series):
    """Closed-form ridge, per gene vs constrained to W = B Fᵀ, on 50 expression PCs (CV over lines)."""
    uf, sf, _ = np.linalg.svd(fingerprints, full_matrices=False)
    per_gene = {lam: np.zeros_like(y) for lam in BILINEAR_LAMBDAS}
    shared = {lam: np.zeros_like(y) for lam in BILINEAR_LAMBDAS}
    for train, test in FOLDS.split(expr):
        scaler = StandardScaler().fit(expr[train])
        pca = PCA(N_COMPONENTS, random_state=SEED).fit(scaler.transform(expr[train]))
        z_train, z_test = (pca.transform(scaler.transform(expr[i])) for i in (train, test))
        mean = y[train].mean(0)
        uz, sz, vzt = np.linalg.svd(z_train, full_matrices=False)
        m = uz.T @ (y[train] - mean)
        mf = m @ uf
        for lam in BILINEAR_LAMBDAS:
            per_gene[lam][test] = z_test @ (vzt.T @ np.diag(sz / (sz ** 2 + lam)) @ m) + mean
            d = (sz[:, None] * sf[None, :]) / ((sz[:, None] ** 2) * (sf[None, :] ** 2) + lam)
            shared[lam][test] = z_test @ (vzt.T @ (d * mf) @ (uf * sf).T) + mean

    def best(preds):  # best single penalty for each model, chosen by its own median CV r
        scores = [per_gene_r(p, y) for p in preds.values()]
        return pd.Series(max(scores, key=np.nanmedian), index=groups.index)

    r_gene, r_shared = best(per_gene), best(shared)
    table = pd.DataFrame({"per-gene coefficients (EN-like)": r_gene.groupby(groups).median(),
                          "fingerprint-shared coefficients (DeepDEP-like)": r_shared.groupby(groups).median()})
    return table, float((r_shared < r_gene).mean())


def main() -> None:
    split = data.load_split()
    effects = data.subset(data.load_gene_effect(), split, "train")
    effects = effects.loc[:, effects.notna().all()]  # complete targets keep the CV simple
    groups = gene_groups(effects)
    expr = data.subset(data.load_expression(), split, "train")
    expr_dd = data.subset(data.load_expression("deepdep"), split, "train")
    expr_dd_var = expr_dd.loc[:, expr_dd.std() > 0]
    lineage = data.load_metadata().loc[effects.index, "OncotreeLineage"]
    fingerprints = data.load_fingerprints()
    en_genes = expr.var().sort_values(ascending=False).index[:N_FEATURES]
    dd_genes = pd.read_csv(data.ROOT / "model_inputs" / "deepdep_expression_genes.csv")
    y = effects.to_numpy()

    sections = []
    h1 = h1_biomarkers(expr, effects, groups, en_genes, set(dd_genes["expression_column"].dropna()))
    sections.append(("H1. Strongest single expression biomarker per target", h1.round(3),
                     "Median best |Spearman| across all 19,218 protein-coding genes, and how often that gene is "
                     "an input to each model."))

    std = lambda a: StandardScaler().fit_transform(a)  # noqa: E731 (unsupervised, same for every column)
    reps = {"lineage only": pd.get_dummies(lineage).to_numpy(float),
            "EN input (top 5,000)": std(expr[en_genes].to_numpy()),
            "DeepDEP input (6,016)": std(expr_dd_var.to_numpy()),
            "DeepDEP input, 50 PCs": PCA(N_COMPONENTS, random_state=SEED).fit_transform(std(expr_dd_var.to_numpy()))}
    sections.append(("H2. 5-fold CV median per-gene r, ridge per target", h2_representations(reps, y, groups).round(3),
                     "Scaling and PCA here are fit on all training lines (unsupervised); the small optimism is "
                     "the same for every column."))

    h3, worse = h3_shared_weights(expr_dd_var.to_numpy(), y, fingerprints.loc[effects.columns].to_numpy(float),
                                  groups)
    sections.append(("H3. Same 50 components, per-gene vs fingerprint-shared coefficients (5-fold CV median r)",
                     h3.round(3), f"Fingerprint-shared coefficients are worse for {worse:.0%} of targets."))

    n_set = fingerprints.sum(axis=1)
    dup = fingerprints.duplicated(keep=False)
    h4 = pd.DataFrame({"value": [len(fingerprints), len(fingerprints.drop_duplicates()), int(dup.sum()),
                                 float(n_set.median()), float((n_set <= 3).mean())]},
                      index=["targets", "distinct fingerprints", "targets sharing a fingerprint",
                             "median gene sets per target", "share with ≤ 3 gene sets"])
    sections.append(("H4. CGP fingerprints", h4.round(3), ""))

    matched = dd_genes.dropna(subset=["expression_column"])
    train_mean = expr_dd.mean()[matched["deepdep_symbol"]].to_numpy()
    ref_mean = matched["fill_mean"].to_numpy()
    h5 = pd.DataFrame({"value": [float(expr_dd.std().median()), float(expr_dd.mean().max()),
                                 int((expr_dd.std() == 0).sum()), float(np.corrcoef(train_mean, ref_mean)[0, 1]),
                                 float(np.median(np.abs(train_mean - ref_mean)))]},
                      index=["median per-gene SD (unscaled)", "largest per-gene mean", "constant columns",
                             "r(train mean, Prep4DeepDEP CCLE mean)", "median absolute shift, train vs CCLE mean"])
    sections.append(("H5. DeepDEP expression input, training lines", h5.round(3), ""))

    text = "# Training-only hypothesis checks\n\n" + "\n\n".join(
        f"## {title}\n\n{markdown_table(table.astype(str), '')}" + (f"\n\n{note}" if note else "")
        for title, table, note in sections) + "\n"
    out = RESULTS / "tables" / "deepdep_diagnosis" / "hypotheses.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
