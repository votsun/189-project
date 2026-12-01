"""Build data/processed/expression_deepdep6016.parquet from committed files.

Reads the aligned expression matrix (from the data-preparation notebook) and
the committed gene list ``model_inputs/deepdep_expression_genes.csv``. Needs
no internet access and no R. The number of filled genes is checked against
``model_inputs/manifest.json``.

    pixi run deepdep-expression
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from depsel.deepdep_inputs import build_deepdep_expression

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


def main():
    X = pd.read_parquet(PROCESSED / "expression_aligned.parquet")
    genes = pd.read_csv(ROOT / "model_inputs/deepdep_expression_genes.csv")
    E = build_deepdep_expression(X, genes)
    out = PROCESSED / "expression_deepdep6016.parquet"
    E.to_parquet(out)
    manifest = json.loads((ROOT / "model_inputs/manifest.json").read_text())
    n_filled = int(genes["expression_column"].isna().sum())
    assert n_filled == manifest["deepdep_expression"]["n_filled_with_prep4deepdep_mean"]
    print(f"wrote {out.relative_to(ROOT)}: {E.shape[0]} models x {E.shape[1]} genes "
          f"({n_filled} filled with the Prep4DeepDEP mean)")


if __name__ == "__main__":
    main()
