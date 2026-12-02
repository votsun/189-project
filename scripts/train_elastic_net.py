"""Train one Elastic Net per target gene and score the committed validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from depsel import data
from depsel.elastic_net import ALPHAS, L1_RATIOS, MAX_ITER, SOLVER_SEED, TOL, CenteredDesign, FeatureScaling, fit_gene
from depsel.evaluation import validation_metrics
from depsel.provenance import code_hashes, environment, sha256


def fit_target(i, gene, x_train, y_train, x_validation, y_validation, shared):
    try:
        return i, fit_gene(x_train, y_train[:, i], x_validation, y_validation[:, i], shared)
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError(f"Elastic Net failed for {gene}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="number of targets to fit concurrently (default: 4)")
    parser.add_argument("--output-dir", type=Path, default=data.ROOT / "data/results/elastic_net")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists; choose a new --output-dir")

    split = data.load_split()
    effects = data.load_gene_effect()
    expression = data.load_expression()
    train = data.subset(effects, split, "train")
    validation = data.subset(effects, split, "validation")
    y_train = train.to_numpy(dtype=np.float32)
    y_validation = validation.to_numpy(dtype=np.float32)
    if np.isinf(y_train).any() or np.isinf(y_validation).any():
        raise ValueError("Gene effects must be finite or missing")

    started = perf_counter()
    scaling = FeatureScaling.fit(expression.loc[train.index])
    x_train = scaling.transform(expression.loc[train.index])
    x_validation = scaling.transform(expression.loc[validation.index])
    n_genes = len(train.columns)
    fits = [None] * n_genes
    print(f"Fitting {n_genes:,} targets using {args.jobs} workers and {len(scaling.names):,} features", flush=True)
    with threadpool_limits(limits=1, user_api="blas"), warnings.catch_warnings():
        # fit_gene checks the solver's convergence and excludes unconverged grid points.
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        shared = CenteredDesign.most_common(x_train, y_train)
        results = Parallel(n_jobs=args.jobs, prefer="threads", return_as="generator_unordered")(
            delayed(fit_target)(i, gene, x_train, y_train, x_validation, y_validation, shared)
            for i, gene in enumerate(train.columns)
        )
        for count, (i, fit) in enumerate(results, 1):
            fits[i] = fit
            if count == 1 or count % 100 == 0 or count == n_genes:
                print(f"  {count:,}/{n_genes:,} targets in {perf_counter() - started:.1f}s", flush=True)
    coefficients = np.stack([fit.coefficients for fit in fits], axis=1)
    intercepts = np.asarray([fit.intercept for fit in fits], dtype=np.float32)
    runtime = perf_counter() - started

    predictions = pd.DataFrame(x_validation @ coefficients + intercepts,
                               index=validation.index, columns=validation.columns)
    probabilities = data.subset(data.load_dependency_probability(), split, "validation")
    metrics = validation_metrics(predictions, validation, probabilities, data.load_selective_targets())
    params = pd.DataFrame({
        "alpha": [fit.alpha for fit in fits],
        "l1_ratio": [fit.l1_ratio for fit in fits],
        "validation_mse": [fit.validation_mse for fit in fits],
        "measured_train": [fit.measured_train for fit in fits],
        "measured_validation": [fit.measured_validation for fit in fits],
        "converged_grid_points": [fit.converged_grid_points for fit in fits],
    }, index=train.columns.rename("gene"))
    report = {
        "model": "B1", "split": "validation", "split_seed": data.DEFAULT_SEED,
        "training_lines": len(train), "validation_lines": len(validation), "targets": n_genes,
        "features": len(scaling.names), "alpha_grid": ALPHAS, "l1_ratio_grid": L1_RATIOS,
        "tuning_metric": "per-gene masked validation MSE", "solver_tolerance": TOL, "max_iterations": MAX_ITER,
        "solver_selection": "random coordinate descent", "solver_seed": SOLVER_SEED,
        "unconverged_grid_points": int(n_genes * len(ALPHAS) * len(L1_RATIOS) - params["converged_grid_points"].sum()),
        "training_seconds": runtime, "workers": args.jobs, "validation": metrics,
        "environment": {**environment(), "scikit_learn": sklearn.__version__},
        "input_hashes": {
            str(path.relative_to(data.ROOT)): sha256(path) for path in (
                data.ROOT / "splits" / f"split_seed{data.DEFAULT_SEED}.csv", data.MODEL_INPUTS / "target_genes.csv",
                data.PROCESSED / "expression_aligned.parquet", data.PROCESSED / "gene_effect_aligned.parquet",
                data.PROCESSED / "dependency_probability_aligned.parquet",
            )
        },
        "code_hashes": code_hashes(data.ROOT, [
            "scripts/train_elastic_net.py", "src/depsel/elastic_net.py", "src/depsel/evaluation.py", "src/depsel/data.py",
        ]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    predictions.to_parquet(args.output_dir / "B1_validation.parquet")
    params.to_csv(args.output_dir / "target_parameters.csv")
    np.savez_compressed(
        args.output_dir / "B1_model.npz", feature_names=np.asarray(scaling.names, dtype=str),
        mean=scaling.mean, scale=scaling.scale, target_names=np.asarray(train.columns, dtype=str),
        coefficients=coefficients, intercepts=intercepts,
    )
    (args.output_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Validation: {json.dumps(metrics)}")
    print(f"Saved Elastic Net results to {args.output_dir}")


if __name__ == "__main__":
    main()
