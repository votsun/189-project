"""Build DeepDEP's expression input from the committed gene list."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_deepdep_expression(expression: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Expression in DeepDEP's 6,016-gene order.

    ``expression``: ModelID x DepMap protein-coding genes, log2(TPM+1).
    ``genes``: ``model_inputs/deepdep_expression_genes.csv`` (columns
    ``deepdep_symbol``, ``fill_mean``, ``expression_column``). Genes without a
    matching DepMap column get the constant Prep4DeepDEP CCLE mean, as
    Prep4DeepDEP does.
    """
    genes = genes.sort_values("position") if "position" in genes else genes
    n = len(expression)
    blocks = {}
    for _, g in genes.iterrows():
        col = g["expression_column"]
        if isinstance(col, str):
            blocks[g["deepdep_symbol"]] = expression[col].to_numpy(dtype="float32")
        else:
            blocks[g["deepdep_symbol"]] = np.full(n, g["fill_mean"], dtype="float32")
    E = pd.DataFrame(blocks, index=expression.index)
    assert list(E.columns) == genes["deepdep_symbol"].tolist() and E.notna().all().all()
    return E
