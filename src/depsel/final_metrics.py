"""Paired cell-line bootstrap for the locked dependency-prediction outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from depsel.evaluation import _average_precision

METRICS = (
    "mean_per_line_ap", "masked_mse", "masked_mae", "selective_masked_mse",
    "precision_at_20", "per_line_pearson", "selective_per_line_pearson", "selective_per_gene_pearson",
)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def mean_available(values, axis=0):
    return divide(np.nansum(values, axis=axis), np.isfinite(values).sum(axis=axis))


def _rank_scores(pred, positive, k):
    # At a tied cutoff, give each tied gene equal probability of filling a slot.
    k = min(k, len(pred))
    if not k:
        return np.nan, np.nan
    cutoff = np.partition(pred, k - 1)[k - 1]
    earlier, tied = pred < cutoff, pred == cutoff
    precision = (positive[earlier].sum() + (k - earlier.sum()) * positive[tied].mean()) / k
    ap = _average_precision(positive, pred) if positive.any() else np.nan
    return ap, precision


def _row_pearson(x, y, observed):
    n = observed.sum(axis=1)
    xc = np.where(observed, x - divide(x.sum(axis=1), n)[:, None], 0)
    yc = np.where(observed, y - divide(y.sum(axis=1), n)[:, None], 0)
    denominator = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    return divide((xc * yc).sum(axis=1), denominator)


def _gene_pearson(x, y, observed, draws):
    if x.shape[1] == 0:
        return np.full(len(draws), np.nan)

    # Each bootstrap row contains the number of times each original line was drawn.
    # Compute weighted moments in chunks without materializing repeated gene matrices.
    moments = np.concatenate([observed, x, y, x * x, y * y, x * y], axis=1)
    values = []
    for chunk in np.array_split(draws, max(1, (len(draws) + 255) // 256)):
        n, sx, sy, sxx, syy, sxy = np.split(chunk @ moments, 6, axis=1)
        vx = sxx - divide(sx * sx, n)
        vy = syy - divide(sy * sy, n)
        denominator = np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0))
        corr = divide(sxy - divide(sx * sy, n), np.where((vx > 1e-12) & (vy > 1e-12), denominator, 0))
        values.append(mean_available(np.clip(corr, -1, 1), axis=1))
    return np.concatenate(values)


def _one_run(pred, target, observed, positive, selective, eligible, draws, k):
    scores = np.where(observed, pred.astype(np.float64), 0.0)
    residual = scores - target
    line_n = observed.sum(axis=1)
    selected_obs = observed[:, selective]
    squared = residual * residual
    ap, p_at_k = np.asarray([
        _rank_scores(row[seen], labels[seen], k)
        for row, labels, seen in zip(scores[:, selective], positive[:, selective], selected_obs, strict=True)
    ]).T
    correlations = np.stack((
        _row_pearson(scores, target, observed),
        _row_pearson(scores[:, selective], target[:, selective], selected_obs),
    ), axis=1)
    lines = np.column_stack((ap, p_at_k, correlations))
    line_stats = divide(draws @ np.nan_to_num(lines), draws @ np.isfinite(lines))
    n = draws @ line_n
    mse = divide(draws @ squared.sum(axis=1), n)
    mae = divide(draws @ np.abs(residual).sum(axis=1), n)
    selective_mse = divide(draws @ squared[:, selective].sum(axis=1), draws @ selected_obs.sum(axis=1))
    gene_r = _gene_pearson(scores[:, eligible], target[:, eligible], observed[:, eligible], draws)
    return np.column_stack((line_stats[:, 0], mse, mae, selective_mse, line_stats[:, 1:], gene_r))


def _number(value):
    return float(value) if np.isfinite(value) else None


def _interval(draws):
    finite = draws[np.isfinite(draws)]
    return np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None


def evaluate_group(predictions, effects, probabilities, selective, config):
    """Score predictions per seed and pool metrics, with a common bootstrap across models."""
    observed = np.isfinite(effects)
    if np.isinf(effects).any() or np.isinf(probabilities).any() or not np.array_equal(observed, np.isfinite(probabilities)):
        raise ValueError("Gene effects and dependency probabilities must share a missing-value mask")
    positive = (probabilities > config["positive_probability"]) & observed
    eligible = selective & (positive.sum(axis=0) >= config["minimum_gene_positives"])
    target = np.where(observed, effects, 0.0).astype(np.float64)
    n = len(effects)
    rng = np.random.default_rng(config["bootstrap_seed"])
    counts = rng.multinomial(n, np.full(n, 1 / n), size=config["bootstrap_resamples"])
    draws = np.vstack([np.ones(n), counts]).astype(np.float64)

    model_boot = {}
    model_report = {}
    for model, runs in predictions.items():
        if any(run.shape != effects.shape or not np.isfinite(run).all() for run in runs):
            raise ValueError(f"Invalid prediction matrix for {model}")
        per_seed = np.stack([
            _one_run(run, target, observed, positive, selective, eligible, draws, config["precision_k"])
            for run in runs
        ])
        model_boot[model] = mean_available(per_seed, axis=0)
        ap = per_seed[:, 0, 0]
        model_report[model] = {
            "metrics": dict(zip(METRICS, map(_number, model_boot[model][0]), strict=True)),
            "per_seed_ap": [_number(value) for value in ap],
            "ap_seed_sd": float(np.std(ap, ddof=1)) if len(ap) > 1 and np.isfinite(ap).all() else None,
        }
    comparisons = {}
    for other in predictions.keys() - {"M1"}:
        difference = model_boot["M1"] - model_boot[other]
        comparisons[f"M1_minus_{other}"] = {
            metric: {"difference": _number(point), "ci95": _interval(distribution)}
            for metric, point, distribution in zip(METRICS, difference[0], difference[1:].T, strict=True)
        }
    return {
        "lines": n,
        "lines_without_selective_positives": int((~positive[:, selective].any(axis=1)).sum()),
        "selective_genes": int(selective.sum()),
        "selective_genes_excluded_from_correlation": int(selective.sum() - eligible.sum()),
        "models": model_report, "comparisons": comparisons,
    }


def score_strata(predictions, effects, probabilities, metadata, normlrt, config):
    """Apply the same outcome definitions overall and to preregistered subgroups."""
    if not effects.index.equals(metadata.index) or not effects.index.equals(probabilities.index):
        raise ValueError("Evaluation labels and metadata are out of order")
    if not effects.columns.equals(probabilities.columns):
        raise ValueError("Evaluation targets are out of order")
    for runs in predictions.values():
        for pred in runs:
            if not pred.index.equals(effects.index) or not pred.columns.equals(effects.columns):
                raise ValueError("Predictions must use the committed model and gene ordering")

    arrays = {model: [pred.to_numpy() for pred in runs] for model, runs in predictions.items()}
    y, p = effects.to_numpy(), probabilities.to_numpy()
    selective = effects.columns.isin(normlrt.index)
    all_rows = np.ones(len(y), dtype=bool)
    all_genes = np.ones(y.shape[1], dtype=bool)

    def group(rows, genes, name):
        print(f"Scoring {name}", flush=True)
        if np.array_equal(rows, all_rows) and np.array_equal(genes, all_genes):
            return evaluate_group(arrays, y, p, selective, config)
        index = np.ix_(rows, genes)
        sliced = {model: [pred[index] for pred in runs] for model, runs in arrays.items()}
        return evaluate_group(sliced, y[index], p[index], selective[genes], config)

    output = {"overall": group(all_rows, all_genes, "overall")}
    fields = {"lineage": "OncotreeLineage", "model_type": "ModelType", "growth_pattern": "GrowthPattern"}
    for key, col in fields.items():
        counts = metadata[col].value_counts()
        output[key] = {
            str(label): group(metadata[col].eq(label).to_numpy(), all_genes, f"{key}: {label}")
            for label in sorted(counts.index[counts >= config["minimum_stratum_lines"]])
        }
    quartiles = pd.cut(normlrt, [-np.inf, *config["normlrt_quartiles"], np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
    output["selective_normlrt_quartile"] = {
        name: group(all_rows, effects.columns.isin(quartiles.index[quartiles == name]), f"NormLRT {name}")
        for name in quartiles.cat.categories
    }
    return output
