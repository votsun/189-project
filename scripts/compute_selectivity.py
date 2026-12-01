"""Compute the training-only gene selectivity table for a fixed split.

Reads the committed split file, keeps only its training models, and computes
NormLRT and dependent-line counts per gene (depsel.selectivity). Validation
and test rows are dropped before any statistic is computed. Writes

    selectivity/selectivity_train_seed<SEED>.parquet   per-gene table
    selectivity/selective_genes_seed<SEED>.csv         genes meeting SELECTION_CRITERIA
    selectivity/selectivity_train_seed<SEED>.json      settings, counts, provenance

These are small and committed, so other users do not need to rerun this step.
The script also prints how many genes pass a grid of alternative thresholds,
for sensitivity analysis.

The computation is deterministic: NormLRT uses no random numbers, and the
number of worker processes does not change the result.

    pixi run selectivity --n-jobs 10
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from depsel.provenance import code_hashes, environment, git_state, sha256
from depsel.selectivity import (
    DEPENDENT_PROBABILITY,
    SELECTION_CRITERIA,
    select_genes,
    selectivity_table,
    training_ids,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


def load_split(path: Path) -> pd.Series:
    s = pd.read_csv(path, index_col="ModelID", keep_default_na=False)["split"]
    s.index = s.index.astype(str)
    if not s.index.is_unique:
        raise ValueError("duplicate ModelIDs in split file")
    return s


def threshold_grid(table: pd.DataFrame) -> pd.DataFrame:
    """Number of genes passing each combination of candidate criteria."""
    rows = []
    base = table["alpha"] < 0
    for min_dep in (1, 5, 9, 18):
        for max_frac in (0.5, 0.9):
            dep = base & (table["n_dependent_train"] >= min_dep) & (table["frac_dependent_train"] <= max_frac)
            row = {"min_dependent": min_dep, "max_frac_dependent": max_frac, "any_normlrt": int(dep.sum())}
            for t in (100, 200, 300, 500):
                row[f"normlrt>={t}"] = int((dep & (table["normlrt"] >= t)).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description="Training-only gene selectivity table.")
    p.add_argument("--seed", type=int, default=189, help="split seed (selects the split file)")
    p.add_argument("--split-file", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=ROOT / "selectivity")
    p.add_argument("--n-jobs", type=int, default=4)
    args = p.parse_args()

    split_path = args.split_file or ROOT / "splits" / f"split_seed{args.seed}.csv"
    split = load_split(split_path)
    train = training_ids(split)

    Y = pd.read_parquet(PROCESSED / "gene_effect_aligned.parquet")
    D = pd.read_parquet(PROCESSED / "dependency_probability_aligned.parquet")
    for name, frame in (("gene effect", Y), ("dependency", D)):
        frame.index = frame.index.astype(str)
        missing = train.difference(frame.index)
        if len(missing):
            raise KeyError(f"{len(missing)} training models missing from {name} matrix")
    # Drop every non-training row before anything is computed.
    Y_train, D_train = Y.loc[train], D.loc[train]
    split_train = split.loc[train]
    del Y, D

    start = time.time()
    table = selectivity_table(Y_train, D_train, split_train, n_jobs=args.n_jobs)
    elapsed = time.time() - start

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"selectivity_train_seed{args.seed}"
    table.to_parquet(stem.with_suffix(".parquet"))
    grid = threshold_grid(table)
    selected = select_genes(table, **SELECTION_CRITERIA)
    genes_path = args.out_dir / f"selective_genes_seed{args.seed}.csv"
    table.loc[selected, ["normlrt", "alpha", "n_dependent_train", "frac_dependent_train"]].to_csv(genes_path)

    report = {
        "split_file": str(split_path.relative_to(ROOT)) if split_path.is_relative_to(ROOT) else str(split_path),
        "split_file_sha256": sha256(split_path),
        "n_train_lines": len(train),
        "n_genes": len(table),
        "dependent_definition": f"CRISPRGeneDependency probability > {DEPENDENT_PROBABILITY}",
        "status_counts": table["status"].value_counts().to_dict(),
        "normlrt_quantiles": table["normlrt"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).round(2).to_dict(),
        "threshold_grid_alpha_negative": grid.to_dict(orient="records"),
        "selection_criteria": SELECTION_CRITERIA,
        "n_selected_genes": len(selected),
        "selected_genes_file": genes_path.name,
        "runtime_seconds": round(elapsed, 1),
        "provenance": {
            "gene_effect_sha256": sha256(PROCESSED / "gene_effect_aligned.parquet"),
            "dependency_sha256": sha256(PROCESSED / "dependency_probability_aligned.parquet"),
            "code_sha256": code_hashes(ROOT, [
                "src/depsel/normlrt.py", "src/depsel/selectivity.py", "scripts/compute_selectivity.py"]),
            "git": git_state(ROOT),
            "environment": environment(),
        },
        "table_sha256": sha256(stem.with_suffix(".parquet")),
        "selected_genes_sha256": sha256(genes_path),
    }
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    print(f"training lines: {len(train)}  genes: {len(table)}  runtime: {elapsed / 60:.1f} min")
    print("fit status:", report["status_counts"])
    print("NormLRT quantiles (training only):", report["normlrt_quantiles"])
    print("genes passing candidate criteria (all require alpha < 0):")
    print(grid.to_string(index=False))
    print(f"selected genes ({SELECTION_CRITERIA}): {len(selected)}")
    print(f"wrote {stem.with_suffix('.parquet')} and {genes_path}")


if __name__ == "__main__":
    main()
