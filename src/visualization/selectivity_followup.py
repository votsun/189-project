"""Follow-up checks on why selectivity weighting barely helps (post hoc, validation only).

H5  Are the most selective genes hard because few lines depend on them? For
    each selective gene, count training lines with dependency probability > 0.5.
    Compare validation per-gene r of Elastic Net (B1) and the improved DeepDEP
    (W0, mean of 5 seeds) across bands of that count, within NormLRT quartiles.
H6  Does training on the ranking itself help? Per-line AP ranks genes within a
    cell line, but every model so far fits each gene with squared error. Start
    from the per-gene ridge (DeepDEP expression input, row-space features) and
    fine-tune with its own ridge objective plus λ × a listwise ranking loss
    (ListNet: softmax over a line's selective genes vs its dependent genes).
    λ and the stopping step are chosen on an inner 80/20 split of training
    lines; the ridge baseline is fit on the same 80%, and both are then scored
    once on validation. With λ = 0 the model stays at the ridge solution.

Writes results/tables/selectivity/selectivity_followup.md and h5/h6 CSVs. The test split
is not used.

    pixi run --locked -e training selectivity-followup
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from depsel import data
from depsel.deepdep_wide import RIDGE_ALPHAS, fit_wide
from depsel.evaluation import _average_precision
from selectivity_hypotheses import MIN_POSITIVES, quartiles, row_space
from style import RESULTS, markdown_table

OUT = RESULTS / "tables" / "selectivity"
COUNT_BANDS = [0, 10, 25, 50, 100, np.inf]
LAMBDAS = (0.0, 0.1, 0.3, 1.0, 3.0)  # 0 = ridge objective alone, an optimizer-only control
LEARNING_RATES = (1e-5, 1e-4)
TEMPERATURE = 0.1   # gene-effect units; typical effects span about ±1
STEPS, EVERY = 400, 10
INNER_SEED = 189


def per_gene_r(pred: pd.DataFrame, y: pd.DataFrame, p: pd.DataFrame, genes) -> pd.Series:
    out = {}
    for gene in genes:
        seen = y[gene].notna()
        if (p.loc[seen, gene] > 0.5).sum() >= MIN_POSITIVES and pred.loc[seen, gene].std() > 0:
            out[gene] = np.corrcoef(pred.loc[seen, gene], y.loc[seen, gene])[0, 1]
    return pd.Series(out)


def h5_positive_counts(train_p, val, val_p, quartile) -> tuple[pd.DataFrame, dict]:
    genes = quartile.index
    counts = (train_p[genes] > 0.5).sum()
    en = pd.read_parquet(RESULTS / "elastic_net" / "B1_validation.parquet").loc[val.index]
    w0 = sum(pd.read_parquet(RESULTS / "wide_deep" / "w0" / f"seed{s}" / "W0_validation.parquet").loc[val.index]
             for s in range(189, 194)) / 5
    table = pd.DataFrame({"quartile": quartile.astype(str), "training dependent lines": counts,
                          "Elastic Net r": per_gene_r(en, val, val_p, genes),
                          "DeepDEP improved r": per_gene_r(w0, val, val_p, genes)}).dropna()
    table["band"] = pd.cut(table["training dependent lines"], COUNT_BANDS, right=True,
                           labels=["1–10", "11–25", "26–50", "51–100", ">100"])
    normlrt = pd.read_parquet(data.ROOT / "selectivity" / "selectivity_train_seed189.parquet").loc[genes, "normlrt"]
    stats = {
        "genes scored": len(table),
        "Spearman, NormLRT vs dependent lines (all selective)": spearmanr(normlrt, counts)[0],
        "Spearman, EN r vs dependent lines": spearmanr(table["Elastic Net r"], table["training dependent lines"])[0],
        "Spearman, EN r vs dependent lines (Q4)": spearmanr(
            *table.loc[table["quartile"] == "Q4", ["Elastic Net r", "training dependent lines"]].to_numpy().T)[0],
        "Spearman, EN r vs NormLRT (all)": spearmanr(table["Elastic Net r"], normlrt.loc[table.index])[0],
    }
    # Is the quartile effect still there within a count band?
    grid = table.groupby(["band", "quartile"], observed=True).agg(
        genes=("Elastic Net r", "size"), en_median_r=("Elastic Net r", "median"),
        w0_median_r=("DeepDEP improved r", "median")).reset_index()
    print("H5", {k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()}, flush=True)
    table.to_csv(OUT / "selectivity_h5_per_gene.csv", index_label="gene")
    return grid, stats


def mean_ap(scores: np.ndarray, effect: np.ndarray, prob: np.ndarray) -> float:
    aps = []
    for s, pr, ef in zip(scores, prob, effect, strict=True):
        seen = ~np.isnan(ef)
        positive = pr[seen] > 0.5
        if positive.any():
            aps.append(_average_precision(positive, s[seen]))
    return float(np.mean(aps))


class RankRidge:
    """Per-gene linear model trained on ridge loss + λ·ListNet, from the ridge solution."""

    def __init__(self, z, y, positive, weights, bias, alphas):
        self.z = torch.as_tensor(z, dtype=torch.float32)
        self.y = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32)
        self.seen = torch.as_tensor(~np.isnan(y))
        self.n = self.seen.sum(0).clamp(min=1)
        self.alpha = torch.as_tensor(alphas, dtype=torch.float32)
        target = torch.as_tensor(positive & ~np.isnan(y), dtype=torch.float32)
        self.has_pos = target.sum(1) > 0
        self.target = target[self.has_pos] / target[self.has_pos].sum(1, keepdim=True)
        self.w = torch.nn.Parameter(torch.as_tensor(weights.T, dtype=torch.float32))   # features × genes
        self.b = torch.nn.Parameter(torch.as_tensor(bias, dtype=torch.float32))

    def predict(self, z):
        return torch.as_tensor(z, dtype=torch.float32) @ self.w + self.b

    def loss(self, lam):
        pred = self.predict(self.z)
        sq = ((pred - self.y) ** 2 * self.seen).sum(0) / self.n               # per-gene mean squared error
        ridge = (sq + self.alpha / self.n * (self.w ** 2).sum(0)).sum()       # each gene's own ridge objective
        if lam == 0:
            return ridge
        logits = (-pred[self.has_pos] / TEMPERATURE).masked_fill(~self.seen[self.has_pos], -1e9)
        listnet = -(self.target * torch.log_softmax(logits, 1)).sum(1).mean()
        return ridge + lam * listnet * self.y.shape[1]  # scaled to the ridge sum over genes


def h6_ranking_loss(x_train, x_val, y_train, p_train, y_val, p_val) -> pd.DataFrame:
    rng = np.random.default_rng(INNER_SEED)
    inner = rng.permutation(len(x_train))
    cut = int(0.8 * len(inner))
    fit, hold = np.sort(inner[:cut]), np.sort(inner[cut:])
    # Features and ridge on the 80% fit lines only; both inner-validation and validation are projected.
    z_fit, z_rest = row_space(x_train[fit], np.vstack([x_train[hold], x_val]))
    z_hold, z_val = z_rest[:len(hold)], z_rest[len(hold):]
    w, b, alphas = fit_wide(z_fit, y_train[fit], RIDGE_ALPHAS)
    ridge_hold = mean_ap(z_hold @ w.T + b, y_train[hold], p_train[hold])
    ridge_val = mean_ap(z_val @ w.T + b, y_val, p_val)
    rows = [{"model": "ridge (80% of training lines)", "λ": 0, "best step": 0,
             "inner-validation AP": ridge_hold, "validation AP": ridge_val}]
    print("H6 ridge", rows[-1], flush=True)
    torch.manual_seed(INNER_SEED)
    best = None
    for lr in LEARNING_RATES:
      for lam in LAMBDAS:
        model = RankRidge(z_fit, y_train[fit], p_train[fit] > 0.5, w, b, alphas)
        optimizer = torch.optim.Adam([model.w, model.b], lr=lr)
        trace = [(0, ridge_hold)]  # step 0 is the ridge itself and stays a candidate
        state = (0, ridge_hold, model.w.detach().clone(), model.b.detach().clone())
        for step in range(1, STEPS + 1):
            optimizer.zero_grad()
            model.loss(lam).backward()
            optimizer.step()
            if step % EVERY == 0:
                with torch.no_grad():
                    ap = mean_ap(model.predict(z_hold).numpy(), y_train[hold], p_train[hold])
                trace.append((step, ap))
                if ap >= max(a for _, a in trace):
                    state = (step, ap, model.w.detach().clone(), model.b.detach().clone())
        step, ap, ws, bs = state
        with torch.no_grad():
            val_ap = mean_ap((torch.as_tensor(z_val, dtype=torch.float32) @ ws + bs).numpy(), y_val, p_val)
        rows.append({"model": "ridge + ranking loss" if lam else "ridge objective only (optimizer control)",
                     "learning rate": lr, "λ": lam, "best step": step,
                     "inner-validation AP": ap, "validation AP": val_ap})
        print("H6", rows[-1], flush=True)
        if best is None or ap > best["inner-validation AP"]:
            best = rows[-1]
    table = pd.DataFrame(rows)
    table["chosen on inner validation"] = [""] + ["yes" if r is best else "" for r in rows[1:]]
    return table


def main() -> None:
    split = data.load_split()
    effects, probability = data.load_gene_effect(), data.load_dependency_probability()
    train, val = (data.subset(effects, split, n) for n in ("train", "validation"))
    p_train, p_val = (data.subset(probability, split, n) for n in ("train", "validation"))
    selective = data.load_selective_targets()
    quartile = quartiles()
    OUT.mkdir(parents=True, exist_ok=True)

    grid, stats = h5_positive_counts(p_train, val, p_val, quartile)
    grid.to_csv(OUT / "selectivity_h5_bands.csv", index=False)

    expression = data.load_expression("deepdep")
    h6 = h6_ranking_loss(expression.loc[train.index].to_numpy(np.float64),
                         expression.loc[val.index].to_numpy(np.float64),
                         train[selective].to_numpy(np.float64), p_train[selective].to_numpy(np.float64),
                         val[selective].to_numpy(np.float64), p_val[selective].to_numpy(np.float64))
    h6.to_csv(OUT / "selectivity_h6_ranking_loss.csv", index=False)

    sections = [
        ("H5. Accuracy by number of training lines that depend on the gene",
         pd.DataFrame([stats]).T.rename(columns={0: "value"}).reset_index().rename(columns={"index": "statistic"})
         .round(3),
         "Spearman correlations over selective genes with ≥3 validation positives."),
        ("H5. Median per-gene r by dependent-line band and NormLRT quartile", grid.round(3),
         "If the quartile pattern disappears within a band, selectivity matters only through the number of "
         "dependent lines."),
        ("H6. Ranking loss on top of the per-gene ridge", h6.round(4),
         f"ListNet temperature {TEMPERATURE}; Adam, full batch, up to {STEPS} steps, inner validation every {EVERY} "
         "(step 0 = the ridge). Learning rate, λ and step chosen on inner validation (20% of training lines); "
         "validation scored once per run. λ = 0 is the ridge objective alone, which measures drift caused by the "
         "optimizer."),
    ]
    text = "# Follow-up checks on selectivity (post hoc, validation only)\n\n" + __doc__.split("\n\n", 1)[1].split(
        "Writes")[0].strip() + "\n\n" + "\n\n".join(
        f"## {t}\n\n{markdown_table(tab.astype(str))}\n\n{n}" for t, tab, n in sections) + "\n"
    (OUT / "selectivity_followup.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
