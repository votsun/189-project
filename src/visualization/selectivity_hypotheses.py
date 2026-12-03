"""Why selectivity weighting barely helps: three post hoc checks (validation only).

Background: selective targets are 38% of genes, so 2×, 5× and 10× gene weights
already put 55%, 75% and 86% of the loss on them, yet W1 matched W0 and the
random-gene control (docs/deepdep_paper_issues.md §8). These checks use a
per-gene ridge on DeepDEP's 6,016-gene expression input (validation AP 0.613,
the same as Elastic Net). The ridge is fit on training lines and scored on the
192 validation lines with the locked metric code. The test split is not used.

H2  Is the limit the number of lines? Refit on 25/50/75/100% of training lines
    (3 random subsets per fraction below 100%). If accuracy is still rising at
    100%, more lines would help; if it is flat, the features are the limit.
H3  Is gene weighting aimed at the wrong data? Within each gene, upweight the
    training lines that depend on it (training probability > 0.5) by 2×, 5×
    or 10×, rescaled to mean weight 1 so the total regularization is unchanged.
    The ridge penalty is each gene's unweighted GCV choice.
H4  Can expression see the drivers? Elastic Net's validation per-gene r on
    the most selective quartile (Q4), for a hand-curated list of dependencies
    known to be defined by genotype (mutation, fusion, amplification, deletion
    or microsatellite instability) against the other Q4 genes.

Writes results/tables/selectivity/selectivity_hypotheses.md and h2/h3/h4 CSVs.

    pixi run --locked -e training selectivity-hypotheses
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from depsel import data
from depsel.deepdep_wide import RIDGE_ALPHAS, fit_wide
from depsel.evaluation import validation_metrics
from style import RESULTS, markdown_table

OUT = RESULTS / "tables" / "selectivity"
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
REPEATS = 3
DEPENDENT_WEIGHTS = (1, 2, 5, 10)
MIN_POSITIVES = 3  # validation positives a gene needs for per-gene r, as in the locked metrics
# Dependencies defined mainly by genotype rather than expression (literature; hand-curated, not exhaustive).
GENOTYPE_DEFINED = {
    "KRAS": "KRAS mutation", "NRAS": "NRAS mutation", "HRAS": "HRAS mutation", "BRAF": "BRAF V600 mutation",
    "PIK3CA": "PIK3CA mutation", "EGFR": "EGFR mutation/amplification", "ERBB2": "ERBB2 amplification",
    "MET": "MET amplification/exon 14", "ALK": "ALK fusion/mutation", "FGFR1": "FGFR1 amplification",
    "FGFR2": "FGFR2 amplification/fusion", "FGFR3": "FGFR3 mutation/fusion", "CTNNB1": "CTNNB1 mutation",
    "MDM2": "TP53 wild type", "MDM4": "TP53 wild type", "PPM1D": "TP53 wild type", "WRN": "microsatellite instability",
    "PRMT5": "MTAP deletion", "MAT2A": "MTAP deletion", "SMARCA2": "SMARCA4 loss", "ARID1B": "ARID1A loss",
}


def quartiles() -> pd.Series:
    table = pd.read_parquet(data.ROOT / "selectivity" / "selectivity_train_seed189.parquet")
    selective = data.load_selective_targets()
    return pd.qcut(table.loc[selective, "normlrt"], 4, labels=["Q1", "Q2", "Q3", "Q4"])


def row_space(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize on training lines and rotate onto their row space.

    Ridge predictions depend only on this projection, so the fit is exact while
    the features shrink from 6,016 to at most the number of training lines.
    """
    center, scale = train.mean(0), train.std(0)
    scale[scale == 0] = 1
    zt, zo = (train - center) / scale, (other - center) / scale
    _, singular, vt = np.linalg.svd(zt, full_matrices=False)
    keep = singular > 1e-8 * singular[0]
    return zt @ vt[keep].T, zo @ vt[keep].T


def score(pred: np.ndarray, genes: pd.Index, labels: dict) -> dict:
    """Locked validation metrics on the selective targets, plus selective per-gene r."""
    y, p, fill = labels["y"], labels["p"], labels["gene_mean"]
    frame = pd.DataFrame(np.broadcast_to(fill.to_numpy(), y.shape).copy(), index=y.index, columns=y.columns)
    frame[genes] = pred
    metrics = validation_metrics(frame, y, p, labels["selective"])
    r = []
    for j, gene in enumerate(genes):
        seen = y[gene].notna().to_numpy()
        if (p[gene].to_numpy()[seen] > 0.5).sum() >= MIN_POSITIVES and pred[seen, j].std() > 0:
            r.append(np.corrcoef(pred[seen, j], y[gene].to_numpy()[seen])[0, 1])
    return {"validation AP": metrics["mean_per_line_ap"], "selective MSE": metrics["selective_masked_mse"],
            "selective per-gene r": float(np.mean(r))}


def h2_learning_curve(x_train, x_val, y_train, genes, labels) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(189)
    for fraction in FRACTIONS:
        for repeat in range(1 if fraction == 1 else REPEATS):
            lines = np.sort(rng.choice(len(x_train), round(fraction * len(x_train)), replace=False))
            zt, zv = row_space(x_train[lines], x_val)
            w, b, _ = fit_wide(zt, y_train[lines], RIDGE_ALPHAS)
            rows.append({"fraction": fraction, "lines": len(lines), "repeat": repeat,
                         **score(zv @ w.T + b, genes, labels)})
            print(f"H2 {fraction:.0%} repeat {repeat}: {rows[-1]}", flush=True)
    return pd.DataFrame(rows)


def weighted_ridge(k_train, k_val, y, weights, alpha):
    """Dual-form weighted ridge with an unpenalized intercept for one gene.

    k_train = Z Zᵀ (training × training), k_val = Z_val Zᵀ, on rows with measured y.
    Minimizes Σ wᵢ (yᵢ − b − zᵢβ)² + α‖β‖², with β = Z̃ᵀa and Z̃ centred at the weighted mean.
    """
    w = weights / weights.sum()
    kw = k_train @ w
    wkw = w @ kw
    k_c = k_train - kw[:, None] - kw[None, :] + wkw          # Z̃ Z̃ᵀ
    y_mean = w @ y
    a = np.linalg.solve(weights[:, None] * k_c + alpha * np.eye(len(y)), weights * (y - y_mean))
    kv_c = k_val - (k_val @ w)[:, None] - kw[None, :] + wkw  # (Z_val − z̄_w) Z̃ᵀ
    return y_mean + kv_c @ a


def h3_dependent_weights(x_train, x_val, y_train, p_train, genes, labels, alphas) -> pd.DataFrame:
    zt, zv = row_space(x_train, x_val)
    k_train, k_val = zt @ zt.T, zv @ zt.T
    rows = []
    for factor in DEPENDENT_WEIGHTS:
        pred = np.empty((len(x_val), len(genes)))
        for j in range(len(genes)):
            seen = ~np.isnan(y_train[:, j])
            weights = np.where(p_train[seen, j] > 0.5, float(factor), 1.0)
            weights /= weights.mean()
            pred[:, j] = weighted_ridge(k_train[np.ix_(seen, seen)], k_val[:, seen], y_train[seen, j], weights,
                                        alphas[j])
        if factor == 1:  # the dual solver must reproduce the closed-form unweighted fit
            w, b, _ = fit_wide(zt, y_train, RIDGE_ALPHAS)
            np.testing.assert_allclose(pred, zv @ w.T + b, atol=1e-6)
        rows.append({"dependent-line weight": factor, **score(pred, genes, labels)})
        print(f"H3 {factor}×: {rows[-1]}", flush=True)
    return pd.DataFrame(rows)


def h4_genotype_genes(quartile: pd.Series, labels: dict) -> tuple[pd.DataFrame, dict]:
    pred = pd.read_parquet(RESULTS / "elastic_net" / "B1_validation.parquet").loc[labels["y"].index]
    y, p = labels["y"], labels["p"]
    rows = []
    for gene in quartile.index[quartile == "Q4"]:
        seen = y[gene].notna()
        positives = int((p.loc[seen, gene] > 0.5).sum())
        if positives < MIN_POSITIVES or pred.loc[seen, gene].std() == 0:
            continue
        symbol = gene.split(" (")[0]
        rows.append({"gene": symbol, "validation positives": positives,
                     "Elastic Net per-gene r": float(np.corrcoef(pred.loc[seen, gene], y.loc[seen, gene])[0, 1]),
                     "genotype-defined": GENOTYPE_DEFINED.get(symbol, "")})
    table = pd.DataFrame(rows).sort_values("Elastic Net per-gene r")
    flagged = table["genotype-defined"] != ""
    test = mannwhitneyu(table.loc[flagged, "Elastic Net per-gene r"], table.loc[~flagged, "Elastic Net per-gene r"])
    summary = {"Q4 genes scored": len(table), "genotype-defined among them": int(flagged.sum()),
               "median r, genotype-defined": float(table.loc[flagged, "Elastic Net per-gene r"].median()),
               "median r, other Q4": float(table.loc[~flagged, "Elastic Net per-gene r"].median()),
               "Mann-Whitney p": float(test.pvalue)}
    print("H4", summary, flush=True)
    return table, summary


def main() -> None:
    split = data.load_split()
    effects, probability = data.load_gene_effect(), data.load_dependency_probability()
    expression = data.load_expression("deepdep")
    train, val = (data.subset(effects, split, name) for name in ("train", "validation"))
    p_train, p_val = (data.subset(probability, split, name) for name in ("train", "validation"))
    selective = data.load_selective_targets()
    labels = {"y": val, "p": p_val, "selective": selective, "gene_mean": train.mean()}
    x_train = expression.loc[train.index].to_numpy(np.float64)
    x_val = expression.loc[val.index].to_numpy(np.float64)
    y_train = train[selective].to_numpy(np.float64)
    quartile = quartiles()
    OUT.mkdir(parents=True, exist_ok=True)

    h4, h4_summary = h4_genotype_genes(quartile, labels)
    h4.to_csv(OUT / "selectivity_h4_genotype_genes.csv", index=False)
    h2 = h2_learning_curve(x_train, x_val, y_train, selective, labels)
    h2.to_csv(OUT / "selectivity_h2_learning_curve.csv", index=False)
    zt, _ = row_space(x_train, x_val)
    _, _, alphas = fit_wide(zt, y_train, RIDGE_ALPHAS)
    h3 = h3_dependent_weights(x_train, x_val, y_train, p_train[selective].to_numpy(), selective, labels, alphas)
    h3.to_csv(OUT / "selectivity_h3_dependent_weights.csv", index=False)

    h2_summary = h2.groupby(["fraction", "lines"]).agg(["mean", "std"]).drop(columns="repeat")
    h2_summary.columns = [f"{metric} ({stat})" for metric, stat in h2_summary.columns]
    flagged = h4[h4["genotype-defined"] != ""]
    sections = [
        ("H2. Learning curve: per-gene ridge on fewer training lines", h2_summary.reset_index().round(4),
         "Mean (SD) over 3 random subsets per fraction; 100% is the full 893 lines."),
        ("H3. Upweighting each gene's dependent training lines", h3.round(4),
         "Weight 1 is the unweighted ridge. Weights are rescaled to mean 1 within each gene."),
        ("H4. Elastic Net on the most selective genes (Q4): genotype-defined vs other",
         pd.DataFrame([h4_summary]).round(4),
         "Genotype-defined genes present in Q4 with ≥3 validation positives:\n\n"
         + markdown_table(flagged.round(3).astype(str))),
    ]
    text = "# Why selectivity weighting barely helps: post hoc checks (validation only)\n\n" + __doc__.split(
        "\n\n", 1)[1].split("Writes")[0].strip() + "\n\n" + "\n\n".join(
        f"## {title}\n\n{markdown_table(table.astype(str))}\n\n{note}" for title, table, note in sections) + "\n"
    (OUT / "selectivity_hypotheses.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
