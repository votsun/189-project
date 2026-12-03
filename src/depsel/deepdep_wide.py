"""Wide-and-deep Exp-DeepDEP (post hoc; docs/deepdep_paper_issues.md §8).

prediction(line, gene) = wide(line, gene) + deep(line, gene)

* Expression summary: training-line z-scores, then the top 50 principal
  components fit on training lines, rescaled to unit variance. It replaces the
  TCGA encoder, whose bottleneck collapses (§3) and passes only a few dimensions.
* Wide part: one ridge regression per gene on the 50 components, solved in
  closed form on training lines, with the penalty chosen per gene by
  generalized cross-validation (GCV). It is then frozen. Per-gene ridge on 50
  components reached validation AP 0.601 against 0.613 for Elastic Net
  (§8). Gene weights in the loss cannot change a single gene's fit, so the wide
  part is identical for the standard and selectivity-weighted models.
* Deep part: DeepDEP's CGP fingerprint encoder (3115 → 1000 → 100 → 50) and
  predictor (100 → 250 → 250 → 1), taking the 50 components in place of the
  expression encoder's output. It learns what the wide part misses. Its last
  layer starts at zero, so training starts exactly at the wide model.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_COMPONENTS = 50
RIDGE_ALPHAS = np.logspace(-1, 5, 13)


class ExpressionSummary:
    """Standardize with training-line statistics, project onto training PCs, whiten."""

    def __init__(self, center, scale, components, component_sd):
        self.center, self.scale = np.asarray(center), np.asarray(scale)
        self.components, self.component_sd = np.asarray(components), np.asarray(component_sd)

    @classmethod
    def fit(cls, train: np.ndarray, n_components: int = N_COMPONENTS) -> "ExpressionSummary":
        train = np.asarray(train, dtype=np.float64)
        center = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1  # constant columns become 0
        z = (train - center) / scale
        _, singular, vt = np.linalg.svd(z, full_matrices=False)
        components = vt[:n_components]
        component_sd = singular[:n_components] / np.sqrt(len(z))
        return cls(center, scale, components, component_sd)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.center) / self.scale
        return (z @ self.components.T) / self.component_sd

    def state(self) -> dict[str, torch.Tensor]:
        return {name: torch.from_numpy(getattr(self, name)) for name in
                ("center", "scale", "components", "component_sd")}


def _ridge_gcv(z: np.ndarray, y: np.ndarray, alphas: np.ndarray):
    """Ridge with intercept for each column of y (no missing values); returns weights, intercepts, alphas."""
    z_mean, y_mean = z.mean(axis=0), y.mean(axis=0)
    zc, yc = z - z_mean, y - y_mean
    u, singular, vt = np.linalg.svd(zc, full_matrices=False)
    uty = u.T @ yc                                   # k × genes
    resid_outside = (yc * yc).sum(axis=0) - (uty * uty).sum(axis=0)  # part of y outside span(zc)
    n = len(z)
    best_gcv = np.full(y.shape[1], np.inf)
    best = np.zeros(y.shape[1])
    for alpha in alphas:
        shrink = singular ** 2 / (singular ** 2 + alpha)          # k
        rss = resid_outside + (((1 - shrink)[:, None] * uty) ** 2).sum(axis=0)
        dof = shrink.sum() + 1                                    # + intercept
        gcv = rss / n / (1 - dof / n) ** 2
        better = gcv < best_gcv
        best_gcv[better], best[better] = gcv[better], alpha
    weights = np.empty((z.shape[1], y.shape[1]))
    for alpha in np.unique(best):
        cols = best == alpha
        weights[:, cols] = vt.T @ ((singular / (singular ** 2 + alpha))[:, None] * uty[:, cols])
    intercepts = y_mean - z_mean @ weights
    return weights, intercepts, best


def fit_wide(z: np.ndarray, effects: np.ndarray, alphas: np.ndarray = RIDGE_ALPHAS):
    """Per-gene ridge of gene effect on the expression summary, using each gene's measured rows only.

    Returns weights (genes × components), intercepts (genes) and the chosen penalty per gene.
    """
    effects = np.asarray(effects, dtype=np.float64)
    measured = ~np.isnan(effects)
    if not measured.any(axis=0).all():
        raise ValueError("Every target needs at least one measured training line")
    weights = np.empty((effects.shape[1], z.shape[1]))
    intercepts = np.empty(effects.shape[1])
    chosen = np.empty(effects.shape[1])
    complete = measured.all(axis=0)
    if complete.any():
        w, b, a = _ridge_gcv(z, effects[:, complete], alphas)
        weights[complete], intercepts[complete], chosen[complete] = w.T, b, a
    for gene in np.flatnonzero(~complete):
        rows = measured[:, gene]
        w, b, a = _ridge_gcv(z[rows], effects[rows, gene:gene + 1], alphas)
        weights[gene], intercepts[gene], chosen[gene] = w[:, 0], b[0], a[0]
    return weights, intercepts, chosen


class WideDeepDEP(nn.Module):
    def __init__(self, fingerprints: torch.Tensor, wide_weight: np.ndarray, wide_bias: np.ndarray):
        super().__init__()
        n_genes, n_components = wide_weight.shape
        if fingerprints.shape[0] != n_genes or n_components != N_COMPONENTS:
            raise ValueError("Wide weights must be genes × 50 and match the fingerprint rows")
        # Buffers: saved with the model, moved with .to(), never updated by the optimizer.
        self.register_buffer("fingerprints", fingerprints.float())
        self.register_buffer("wide_weight", torch.as_tensor(wide_weight, dtype=torch.float32))
        self.register_buffer("wide_bias", torch.as_tensor(wide_bias, dtype=torch.float32))
        self.fingerprint_encoder = nn.Sequential(
            nn.Linear(fingerprints.shape[1], 1000), nn.ReLU(), nn.Linear(1000, 100), nn.ReLU(),
            nn.Linear(100, 50), nn.ReLU(),
        )
        self.predictor = nn.Sequential(
            nn.Linear(N_COMPONENTS + 50, 250), nn.ReLU(), nn.Linear(250, 250), nn.ReLU(), nn.Linear(250, 1),
        )
        for network in (self.fingerprint_encoder, self.predictor):
            for layer in network:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.predictor[-1].weight)  # start exactly at the wide model

    def _score(self, summary: torch.Tensor, genes: torch.Tensor, encoded_genes: torch.Tensor) -> torch.Tensor:
        wide = (summary * self.wide_weight[genes]).sum(-1) + self.wide_bias[genes]
        deep = self.predictor(torch.cat((summary, encoded_genes), dim=-1)).squeeze(-1)
        return wide + deep

    def forward(self, summary: torch.Tensor, genes: torch.Tensor) -> torch.Tensor:
        """Predict one score per matching row of expression summary and gene index."""
        return self._score(summary, genes, self.fingerprint_encoder(self.fingerprints[genes]))

    @torch.inference_mode()
    def predict_matrix(self, summary: torch.Tensor, genes: torch.Tensor) -> torch.Tensor:
        encoded = self.fingerprint_encoder(self.fingerprints[genes])
        return torch.stack([self._score(line.expand(len(genes), -1), genes, encoded) for line in summary])

    @torch.inference_mode()
    def predict_wide(self, summary: torch.Tensor) -> torch.Tensor:
        """The frozen wide part alone (lines × genes)."""
        return summary @ self.wide_weight.T + self.wide_bias
