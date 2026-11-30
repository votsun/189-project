"""Train / validation / test split of DepMap models.

Rules:

* The unit of assignment is the patient (``PatientID``). All models derived
  from one patient go to the same split, because lines from the same tumour
  are close to duplicates and would leak information across splits.
* Assignment is stratified by ``OncotreeLineage``. Within each lineage,
  patients are shuffled, ordered largest group first, and each patient goes
  to the split that is furthest below its target number of models. Ties are broken by how far each split is
  below its target across the whole cohort so far.
* A lineage too small to place at least one model in both validation and test
  goes entirely to training (see ``min_eval_lineage_size``).
* Only model metadata is used. Gene-effect and dependency values play no part.

The result depends only on the cohort (a set of IDs), the metadata, the seed
and the fractions. Input row order makes no difference, because lineages and
patients are sorted before shuffling.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")
DEFAULT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def default_min_eval_lineage_size(fractions: dict[str, float]) -> int:
    """Smallest lineage for which the smaller evaluation split gets >= 1 model."""
    return math.ceil(1.0 / min(fractions["validation"], fractions["test"]) - 1e-9)


def make_split(
    metadata: pd.DataFrame,
    seed: int,
    *,
    fractions: dict[str, float] | None = None,
    group_col: str = "PatientID",
    strata_col: str = "OncotreeLineage",
    min_eval_lineage_size: int | None = None,
) -> pd.Series:
    """Assign each model (row of ``metadata``, indexed by ModelID) to a split.

    Returns a Series indexed like ``metadata`` with values in ``SPLITS``.
    """
    fractions = dict(DEFAULT_FRACTIONS if fractions is None else fractions)
    if set(fractions) != set(SPLITS):
        raise ValueError(f"fractions must have keys {SPLITS}")
    if not math.isclose(sum(fractions.values()), 1.0):
        raise ValueError("fractions must sum to 1")
    if not metadata.index.is_unique:
        raise ValueError("metadata index (ModelID) must be unique")
    for col in (group_col, strata_col):
        if metadata[col].isna().any():
            raise ValueError(f"{col} has missing values")
    lineages_per_group = metadata.groupby(group_col)[strata_col].nunique()
    if (lineages_per_group > 1).any():
        bad = list(lineages_per_group[lineages_per_group > 1].index[:3])
        raise ValueError(f"groups span more than one {strata_col}: {bad}")
    if min_eval_lineage_size is None:
        min_eval_lineage_size = default_min_eval_lineage_size(fractions)

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    # Running totals over all lineages, used to break ties (validation and
    # test have equal targets at the start of every lineage).
    total = dict.fromkeys(SPLITS, 0)

    for lineage in sorted(metadata[strata_col].unique()):
        rows = metadata[metadata[strata_col] == lineage]
        groups = rows.groupby(group_col).groups  # group -> ModelIDs
        names = sorted(groups)
        n_models = len(rows)

        if n_models < min_eval_lineage_size:
            for g in names:
                for model in groups[g]:
                    assignment[model] = "train"
            total["train"] += n_models
            continue

        targets = {s: fractions[s] * n_models for s in SPLITS}
        counts = dict.fromkeys(SPLITS, 0)
        # Random order, then larger patient groups first (stable sort keeps
        # the random order among equal sizes). Placing multi-model patients
        # first stops them overshooting a small validation or test target.
        order = rng.permutation(len(names))
        order = sorted(order, key=lambda i: -len(groups[names[i]]))
        for idx in order:
            members = sorted(groups[names[idx]])
            # Split furthest below its target within the lineage; ties go to
            # the split furthest below its target across the whole cohort so
            # far, then to the first in SPLITS.
            n_total = sum(total.values()) + len(members)
            split = max(
                SPLITS,
                key=lambda s: (targets[s] - counts[s], fractions[s] * n_total - total[s]),
            )
            counts[split] += len(members)
            total[split] += len(members)
            for model in members:
                assignment[model] = split

    return pd.Series(assignment, name="split").reindex(metadata.index)
