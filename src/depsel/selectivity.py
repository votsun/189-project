"""Training-only gene selectivity table.

For each gene, computed on training cell lines only:

* NormLRT and the fitted skew-t parameters (``depsel.normlrt``);
* the number and fraction of training lines that depend on the gene, where
  "dependent" means DepMap dependency probability > ``DEPENDENT_PROBABILITY``.

``select_genes`` applies explicit criteria to the table. The locked values
are in ``SELECTION_CRITERIA``.
"""

from __future__ import annotations

import pandas as pd

from depsel.normlrt import normlrt_table

# DepMap's conventional call for a dependent line.
DEPENDENT_PROBABILITY = 0.5

# Locked selective-gene definition (docs/splits.md, "Selective-gene definition").
# Chosen from the training-only table before any validation or test results.
SELECTION_CRITERIA = {
    "min_normlrt": 100.0,
    "min_dependent": 9,
    "max_frac_dependent": 0.9,
    "require_negative_skew": True,
}


def training_ids(split: pd.Series) -> pd.Index:
    """ModelIDs assigned to training. ``split`` is indexed by ModelID."""
    ids = pd.Index(split.index[split == "train"])
    if ids.empty:
        raise ValueError("split has no training models")
    return ids


def selectivity_table(
    gene_effect: pd.DataFrame,
    dependency_probability: pd.DataFrame,
    split: pd.Series,
    *,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Gene-level selectivity statistics computed on training lines only.

    ``gene_effect`` and ``dependency_probability`` are cell lines x genes with
    identical genes. Only rows whose ``split`` value is ``"train"`` are read.
    """
    if list(gene_effect.columns) != list(dependency_probability.columns):
        raise ValueError("gene_effect and dependency_probability genes differ")
    train = training_ids(split)

    table = normlrt_table(gene_effect, train, n_jobs=n_jobs)
    table = table.drop(columns="strongly_selective")

    prob = dependency_probability.loc[train]
    dependent = prob > DEPENDENT_PROBABILITY  # NaN compares False
    n_measured = prob.notna().sum()
    table["n_dependent_train"] = dependent.sum().astype(int)
    table["frac_dependent_train"] = table["n_dependent_train"] / n_measured.where(n_measured > 0)
    table["n_train_lines"] = len(train)
    return table


def select_genes(
    table: pd.DataFrame,
    *,
    min_normlrt: float,
    min_dependent: int,
    max_frac_dependent: float,
    require_negative_skew: bool = True,
) -> pd.Index:
    """Genes meeting every criterion. All thresholds must be given explicitly.

    * ``normlrt >= min_normlrt``
    * ``alpha < 0`` (tail toward stronger dependency), if requested
    * at least ``min_dependent`` dependent training lines
    * dependent in at most ``max_frac_dependent`` of measured training lines,
      which excludes genes essential almost everywhere
    """
    keep = (
        (table["normlrt"] >= min_normlrt)
        & (table["n_dependent_train"] >= min_dependent)
        & (table["frac_dependent_train"] <= max_frac_dependent)
    )
    if require_negative_skew:
        keep &= table["alpha"] < 0
    return table.index[keep.fillna(False)]
