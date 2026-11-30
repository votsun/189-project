"""Load the final, shared model inputs (Parts 3 and later).

Every model should load data through these functions so that all of them see
the same cell lines, splits, target genes and row/column order.

    from depsel import data
    split = data.load_split()                       # ModelID -> train/validation/test/excluded
    X = data.load_expression("protein_coding")      # Elastic Net input (19,218 genes)
    X_dd = data.load_expression("deepdep")          # DeepDEP input (6,016 genes, DeepDEP order)
    Y = data.load_gene_effect()                     # targets: lines x 4,100 target genes
    F = data.load_fingerprints()                    # 4,100 target genes x 3,115 CGP sets
    targets = data.load_target_genes()              # per-target info incl. `selective`
    P = data.load_dependency_probability()          # evaluation labels only
    Xtr, Ytr = data.subset(X, split, "train"), data.subset(Y, split, "train")

Rows are ModelIDs and are not filtered by split; use ``subset``. Missing
gene-effect values stay NaN and must be masked in losses and metrics.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODEL_INPUTS = ROOT / "model_inputs"
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_SEED = 189


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see README 'Data' for how to build it")
    return pd.read_parquet(path)


def load_split(seed: int = DEFAULT_SEED) -> pd.Series:
    """Split label per ModelID: train, validation, test or excluded."""
    s = pd.read_csv(ROOT / "splits" / f"split_seed{seed}.csv", index_col="ModelID",
                    keep_default_na=False)["split"]
    s.index = s.index.astype(str)
    return s


def subset(frame: pd.DataFrame, split: pd.Series, name: str) -> pd.DataFrame:
    """Rows of ``frame`` in one split (``train``, ``validation`` or ``test``)."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"split name must be one of {SPLIT_NAMES}")
    return frame.loc[split.index[split == name]]


def load_target_genes() -> pd.DataFrame:
    """The 4,100 target genes (index = DepMap column name), in target order."""
    return pd.read_csv(MODEL_INPUTS / "target_genes.csv", index_col="gene")


def load_selective_targets() -> pd.Index:
    """Target genes in the locked selective set (the primary evaluation set)."""
    t = load_target_genes()
    return t.index[t["selective"]]


def load_gene_effect(targets_only: bool = True) -> pd.DataFrame:
    """Chronos gene effect, ModelID x gene. NaN = not measured."""
    Y = _read(PROCESSED / "gene_effect_aligned.parquet")
    return Y[load_target_genes().index] if targets_only else Y


def load_dependency_probability(targets_only: bool = True) -> pd.DataFrame:
    """Dependency probability, ModelID x gene. For evaluation labels only."""
    D = _read(PROCESSED / "dependency_probability_aligned.parquet")
    return D[load_target_genes().index] if targets_only else D


def load_expression(kind: str = "protein_coding") -> pd.DataFrame:
    """Expression, log2(TPM+1), ModelID x gene.

    ``protein_coding``: all 19,218 DepMap protein-coding genes (Elastic Net).
    ``deepdep``: DeepDEP's 6,016 genes in DeepDEP's order, named by DeepDEP's
    symbols; 655 unmatched genes hold Prep4DeepDEP's constant CCLE mean.
    """
    if kind == "protein_coding":
        return _read(PROCESSED / "expression_aligned.parquet")
    if kind == "deepdep":
        return _read(PROCESSED / "expression_deepdep6016.parquet")
    raise ValueError("kind must be 'protein_coding' or 'deepdep'")


def load_fingerprints() -> pd.DataFrame:
    """Binary CGP fingerprints: target gene x 3,115 gene sets (uint8)."""
    F = pd.read_parquet(MODEL_INPUTS / "fingerprint_cgp_targets.parquet")
    if list(F.index) != list(load_target_genes().index):
        raise RuntimeError("fingerprint rows do not match target_genes.csv")
    return F


def load_metadata() -> pd.DataFrame:
    """DepMap model metadata, ModelID x attributes (lineage, ModelType, ...)."""
    return _read(PROCESSED / "model_metadata_aligned.parquet")
