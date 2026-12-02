"""Train-only feature selection and validation tuning for the Elastic Net baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path

N_FEATURES = 5000
ALPHAS = (0.10, 0.03, 0.01)
L1_RATIOS = (0.9, 0.5, 0.1)
TOL = 1e-4
MAX_ITER = 3000
SOLVER_SEED = 189


@dataclass(frozen=True)
class FeatureScaling:
    names: pd.Index
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train: pd.DataFrame, n_features: int = N_FEATURES) -> FeatureScaling:
        if not 1 <= n_features <= train.shape[1]:
            raise ValueError("Number of selected features must be between 1 and the number of columns")
        values = train.to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Training expression must be finite")
        variance = values.var(axis=0, dtype=np.float64)
        rank = np.argsort(-variance, kind="stable")[:n_features]
        scale = np.sqrt(variance[rank])
        scale[scale == 0] = 1
        return cls(train.columns[rank], values[:, rank].mean(axis=0, dtype=np.float64), scale)

    def transform(self, expression: pd.DataFrame) -> np.ndarray:
        values = expression.loc[:, self.names].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Selected expression values must be finite")
        return np.asarray((values - self.mean) / self.scale, dtype=np.float32)


@dataclass(frozen=True)
class GeneFit:
    coefficients: np.ndarray
    intercept: float
    alpha: float
    l1_ratio: float
    validation_mse: float
    measured_train: int
    measured_validation: int
    converged_grid_points: int


@dataclass(frozen=True)
class CenteredDesign:
    train_mask: np.ndarray
    values: np.ndarray
    mean: np.ndarray
    gram: np.ndarray | bool

    @classmethod
    def build(cls, x_train: np.ndarray, mask: np.ndarray, *, precompute: bool = False) -> CenteredDesign:
        values = np.asfortranarray(x_train[mask])
        mean = values.mean(axis=0)
        values -= mean
        gram = np.ascontiguousarray(values.T @ values) if precompute else False
        return cls(mask, values, mean, gram)

    @classmethod
    def most_common(cls, x_train: np.ndarray, y_train: np.ndarray) -> CenteredDesign | None:
        masks, counts = np.unique(~np.isnan(y_train.T), axis=0, return_counts=True)
        largest = counts.argmax()
        if counts[largest] < 2 or not masks[largest].any():
            return None
        # A Gram matrix depends only on the observed training rows, not the target values.
        return cls.build(x_train, masks[largest], precompute=True)


def fit_gene(x_train, y_train, x_validation, y_validation, shared: CenteredDesign | None = None) -> GeneFit:
    train_mask, validation_mask = ~np.isnan(y_train), ~np.isnan(y_validation)
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("Each target needs measured training and validation effects")

    # enet_path expects centered data. Center within this gene's observed training rows.
    if shared is None or not np.array_equal(train_mask, shared.train_mask):
        shared = CenteredDesign.build(x_train, train_mask)
    x_fit, x_mean = shared.values, shared.mean
    y_fit = y_train[train_mask].astype(x_fit.dtype, copy=False)
    y_mean = y_fit.mean()
    y_fit = y_fit - y_mean
    x_score = x_validation[validation_mask]
    y_score = y_validation[validation_mask]
    dual_tolerance = TOL * np.square(y_fit).mean(dtype=np.float64)
    covariance = x_fit.T @ y_fit if isinstance(shared.gram, np.ndarray) else None

    best = None
    converged_count = 0
    for ratio in L1_RATIOS:
        alphas, coefs, gaps, iterations = enet_path(
            x_fit, y_fit, alphas=ALPHAS, l1_ratio=ratio, precompute=shared.gram, Xy=covariance,
            copy_X=False, check_input=False, selection="random", random_state=SOLVER_SEED,
            tol=TOL, max_iter=MAX_ITER, return_n_iter=True,
        )
        converged = (np.asarray(iterations) < MAX_ITER) | (gaps <= dual_tolerance)
        converged_count += int(converged.sum())
        intercepts = y_mean - x_mean @ coefs
        scores = x_score @ coefs + intercepts
        errors = np.square(scores - y_score[:, None]).mean(axis=0, dtype=np.float64)
        errors[~converged] = np.inf
        candidate = int(np.argmin(errors))
        mse = float(errors[candidate])
        if np.isfinite(mse) and (best is None or mse < best[4]):
            best = (coefs[:, candidate].copy(), float(intercepts[candidate]), float(alphas[candidate]), ratio, mse)

    if best is None:
        raise RuntimeError("No Elastic Net settings converged for the target")
    return GeneFit(*best, int(train_mask.sum()), int(validation_mask.sum()), converged_count)
