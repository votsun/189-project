"""Create the fixed train / validation / test split of DepMap models.

Reads the aligned metadata from notebooks/01_depmap_data_preparation.ipynb,
removes non-cancerous models, and assigns the rest to splits by patient,
stratified by lineage (see depsel.splits). Writes

    splits/split_seed<SEED>.csv    ModelID, PatientID, lineage, model type, split
    splits/split_seed<SEED>.json   settings, counts, balance checks, provenance

Gene-effect and dependency values are never read. The gene-effect matrix is
opened only to count missing entries per line for the descriptive balance
check. That count reflects the screening library, not dependency strength.

    pixi run make-split            # seed 189
    pixi run make-split --check    # regenerate and confirm the committed file matches
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from depsel.provenance import code_hashes, environment, git_state, sha256
from depsel.splits import DEFAULT_FRACTIONS, SPLITS, default_min_eval_lineage_size, make_split

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
RAW = ROOT / "data/initial"
RAW_FILES = (
    "Model.csv",
    "CRISPRGeneEffect.csv",
    "CRISPRGeneDependency.csv",
    "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv",
)
NON_CANCEROUS = "Non-Cancerous"
COLUMNS = ["PatientID", "CellLineName", "OncotreeLineage", "OncotreePrimaryDisease", "ModelType"]


def build(seed: int) -> tuple[pd.DataFrame, dict]:
    M = pd.read_parquet(PROCESSED / "model_metadata_aligned.parquet")
    M.index = M.index.astype(str)
    M.index.name = "ModelID"

    excluded = M["OncotreePrimaryDisease"] == NON_CANCEROUS
    cohort = M.loc[~excluded]
    split = make_split(cohort, seed, fractions=DEFAULT_FRACTIONS)

    out = M[COLUMNS].copy()
    out["split"] = split.reindex(out.index)
    out.loc[excluded, "split"] = "excluded"
    out["exclusion_reason"] = ""
    out.loc[excluded, "exclusion_reason"] = "OncotreePrimaryDisease == Non-Cancerous"
    assert out["split"].notna().all()
    out = out.sort_index()

    # Descriptive balance checks (not used for assignment).
    Y_missing = pd.read_parquet(PROCESSED / "gene_effect_aligned.parquet").isna().sum(axis=1)
    missing_bin = pd.cut(Y_missing, [-1, 99, 399, 599, 899, 10**6],
                         labels=["<100", "100-399", "400-599", "600-899", ">=900"]).astype(str)
    inc = out[out["split"] != "excluded"]
    lineage = pd.crosstab(inc["OncotreeLineage"], inc["split"]).reindex(columns=SPLITS, fill_value=0)
    min_size = default_min_eval_lineage_size(DEFAULT_FRACTIONS)
    train_only = sorted(lineage.index[lineage[["validation", "test"]].sum(axis=1) == 0])

    def crosstab(values):
        t = pd.crosstab(values.reindex(inc.index).fillna("Unknown"), inc["split"])
        return t.reindex(columns=SPLITS, fill_value=0).to_dict(orient="index")

    patients_per_split = inc.groupby("PatientID")["split"].nunique()
    assert (patients_per_split == 1).all(), "a patient spans more than one split"

    report = {
        "seed": seed,
        "fractions": DEFAULT_FRACTIONS,
        "group_column": "PatientID",
        "strata_column": "OncotreeLineage",
        "min_eval_lineage_size": min_size,
        "train_only_lineages": train_only,
        "exclusions": {"rule": "OncotreePrimaryDisease == Non-Cancerous",
                       "models": sorted(out.index[out["split"] == "excluded"])},
        "counts": out["split"].value_counts().reindex([*SPLITS, "excluded"]).to_dict(),
        "fraction_of_cohort": (inc["split"].value_counts(normalize=True).reindex(SPLITS).round(4).to_dict()),
        "multi_model_patients": int((inc.groupby("PatientID").size() > 1).sum()),
        "balance": {
            "lineage": lineage.to_dict(orient="index"),
            "ModelType": crosstab(M["ModelType"]),
            "PrimaryOrMetastasis": crosstab(M["PrimaryOrMetastasis"]),
            "missing_gene_effect_entries_per_line": crosstab(missing_bin),
        },
    }
    return out, report


def main():
    p = argparse.ArgumentParser(description="Create the fixed DepMap model split.")
    p.add_argument("--seed", type=int, default=189)
    p.add_argument("--out-dir", type=Path, default=ROOT / "splits")
    p.add_argument("--check", action="store_true",
                   help="regenerate and compare with the existing split file instead of writing")
    args = p.parse_args()

    out, report = build(args.seed)
    csv_path = args.out_dir / f"split_seed{args.seed}.csv"

    if args.check:
        existing = pd.read_csv(csv_path, index_col="ModelID", keep_default_na=False)
        fresh = out.reset_index().astype(str).set_index("ModelID")
        same = existing.astype(str).equals(fresh)
        print(f"{csv_path.relative_to(ROOT)} {'matches' if same else 'DOES NOT match'} a fresh run")
        sys.exit(0 if same else 1)

    report["provenance"] = {
        "inputs": {f: sha256(RAW / f) for f in RAW_FILES},
        "aligned_metadata_sha256": sha256(PROCESSED / "model_metadata_aligned.parquet"),
        "code_sha256": code_hashes(ROOT, ["src/depsel/splits.py", "scripts/make_split.py"]),
        "git": git_state(ROOT),
        "environment": environment(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_path)
    report["split_file_sha256"] = sha256(csv_path)
    (args.out_dir / f"split_seed{args.seed}.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"wrote {csv_path.relative_to(ROOT)}")
    print("counts:", report["counts"])
    print("fraction of cohort:", report["fraction_of_cohort"])
    print("train-only lineages:", report["train_only_lineages"])
    print("ModelType:", report["balance"]["ModelType"])
    print("PrimaryOrMetastasis:", report["balance"]["PrimaryOrMetastasis"])
    print("missing gene-effect entries per line:", report["balance"]["missing_gene_effect_entries_per_line"])


if __name__ == "__main__":
    main()
