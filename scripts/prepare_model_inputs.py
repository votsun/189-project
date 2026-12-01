"""Build the final model inputs shared by Elastic Net and both DeepDEP models.

Steps (no model is trained here):

1. Download DeepDEP's reference data from the authors' Prep4DeepDEP package
   (GitHub, pinned commit), verify SHA-256 hashes, and export it to text with
   R (``scripts/export_prep4deepdep.R``).
2. Map DeepDEP's 2018 gene symbols to DepMap columns, using HGNC previous
   symbols (pinned HGNC monthly archive) through Entrez IDs (``depsel.gene_ids``).
3. Choose target genes using **training lines only**: training SD of gene
   effect > 0.2 (DeepDEP's own target-gene rule), plus the locked selective
   genes, kept only if the gene has at least one CGP fingerprint membership
   (DeepDEP represents each target gene by its fingerprint).
4. Write the CGP fingerprint matrix for the target genes and the
   DeepDEP-ordered 6,016-gene expression matrix (missing genes filled with
   Prep4DeepDEP's per-gene CCLE mean, as the package does).

Committed outputs (small; ``model_inputs/``):
    target_genes.csv, fingerprint_cgp_targets.parquet,
    deepdep_expression_genes.csv, manifest.json
Regenerated output (not committed; ``data/processed/``):
    expression_deepdep6016.parquet

Deterministic: no random numbers are used. New users do not need this
script: ``model_inputs/`` is committed, and ``pixi run deepdep-expression``
builds the expression matrix from it without downloads. All downloaded
references (Prep4DeepDEP commit, HGNC monthly archive) are pinned and
hash-checked, so a rebuild reproduces ``model_inputs/`` exactly.

    pixi run model-inputs
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from depsel.deepdep_inputs import build_deepdep_expression
from depsel.gene_ids import load_hgnc, map_symbols, parse_columns
from depsel.provenance import code_hashes, environment, git_state, sha256

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
EXTERNAL = ROOT / "data/external"
OUT = ROOT / "model_inputs"

PREP4DEEPDEP_REPO = "ChenLabGCCRI/Prep4DeepDEP"
PREP4DEEPDEP_COMMIT = "f713c84b733a90d7644db789925a2fb4f9f41a68"
PREP4DEEPDEP_FILES = {
    "ccle_exp_for_missing_value_6016.RData": "35982eba38b4e7d5673746962a8cf1aa21b18f0f15599d7ad8e730faaa5aae99",
    "default_dep_genes_1298.RData": "38e185e3bc166b683c022316768c062f10a7cd7ea1b1b6ae23dd012552c566b3",
    "gene_fingerprints_CGP.RData": "9cb86a1e9683bf9bf34803276a7124c5dc3f138abadac1511f56490a4855087b",
}
# Dated HGNC monthly archive, pinned so rebuilds always use the same symbol history.
HGNC_RELEASE = "2026-10-06"
HGNC_URL = ("https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/"
            f"hgnc_complete_set_{HGNC_RELEASE}.txt")
HGNC_SHA256 = "8bf6f686e640dbc864a346484626953621b0500d900d26cd085a35c2782d725d"

TRAIN_SD_THRESHOLD = 0.2  # DeepDEP: "SD of >0.2 in the dependency scores"


def fetch_prep4deepdep(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in PREP4DEEPDEP_FILES.items():
        path = dest / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/{PREP4DEEPDEP_REPO}/{PREP4DEEPDEP_COMMIT}/inst/extdata/{name}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        got = sha256(path)
        if got != expected:
            raise RuntimeError(f"{name}: SHA-256 {got} does not match pinned {expected}")


def fetch_hgnc(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {HGNC_URL}")
        urllib.request.urlretrieve(HGNC_URL, path)
    got = sha256(path)
    if got != HGNC_SHA256:
        raise RuntimeError(f"{path.name}: SHA-256 {got} does not match pinned HGNC {HGNC_RELEASE} ({HGNC_SHA256})")


def main():
    p = argparse.ArgumentParser(description="Build the shared model inputs.")
    p.add_argument("--seed", type=int, default=189, help="split seed")
    p.add_argument("--hgnc", type=Path, default=EXTERNAL / f"hgnc/hgnc_complete_set_{HGNC_RELEASE}.txt",
                   help="HGNC complete set (downloaded if missing)")
    p.add_argument("--rscript", default="Rscript")
    args = p.parse_args()

    # 1. References.
    p4d = EXTERNAL / "prep4deepdep"
    fetch_prep4deepdep(p4d)
    exported = p4d / "exported"
    subprocess.run([args.rscript, "--vanilla", str(ROOT / "scripts/export_prep4deepdep.R"),
                    str(p4d), str(exported)], check=True)
    fetch_hgnc(args.hgnc)
    hgnc = load_hgnc(args.hgnc)

    exp_ref = pd.read_csv(exported / "deepdep_expression_genes.tsv", sep="\t", dtype={"Gene": str})
    dep_ref = pd.read_csv(exported / "deepdep_dep_genes.tsv", sep="\t", dtype={"Gene": str})
    fp_long = pd.read_csv(exported / "cgp_fingerprint_long.tsv", sep="\t", dtype=str)
    gene_sets = pd.read_csv(exported / "cgp_gene_sets.tsv", sep="\t", dtype=str)["GeneSet"].tolist()

    # Inputs from earlier steps.
    split_path = ROOT / "splits" / f"split_seed{args.seed}.csv"
    split = pd.read_csv(split_path, index_col="ModelID", keep_default_na=False)["split"]
    train = split.index[split == "train"]
    genes_path = ROOT / "selectivity" / f"selective_genes_seed{args.seed}.csv"
    selective = set(pd.read_csv(genes_path, index_col=0).index)

    Y = pd.read_parquet(PROCESSED / "gene_effect_aligned.parquet")
    X = pd.read_parquet(PROCESSED / "expression_aligned.parquet")
    Y_train = Y.loc[train]  # training lines only for every target-selection statistic

    # 2. Symbol mapping.
    fp_map = map_symbols(fp_long["Gene"].unique(), Y.columns, hgnc)
    exp_map = map_symbols(exp_ref["Gene"], X.columns, hgnc)
    dep_map = map_symbols(dep_ref["Gene"], Y.columns, hgnc)

    fp_long = fp_long.merge(fp_map.rename(columns={"reference_symbol": "Gene"}), on="Gene")
    fp_long = fp_long.dropna(subset=["column"])
    n_sets = fp_long.groupby("column").size()

    # 3. Target genes (training-only statistics).
    info = parse_columns(Y.columns).set_index("column")
    info["train_sd"] = Y_train.std()
    info["train_n_measured"] = Y_train.notna().sum()
    info["selective"] = info.index.isin(list(selective))
    info["deepdep_published_depoi"] = info.index.isin(dep_map["column"].dropna().tolist())
    info["n_cgp_sets"] = n_sets.reindex(info.index).fillna(0).astype(int)
    sym_of = fp_map.dropna().set_index("column")
    info["fingerprint_symbol"] = sym_of["reference_symbol"].reindex(info.index)
    info["fingerprint_match"] = sym_of["method"].reindex(info.index)
    info["train_sd_gt_0.2"] = info["train_sd"] > TRAIN_SD_THRESHOLD
    candidate = info["train_sd_gt_0.2"] | info["selective"]
    info["is_target"] = candidate & (info["n_cgp_sets"] > 0)
    targets = info[info["is_target"]].copy()

    OUT.mkdir(parents=True, exist_ok=True)
    target_cols = ["symbol", "entrez", "selective", "train_sd_gt_0.2", "deepdep_published_depoi",
                   "train_sd", "train_n_measured", "n_cgp_sets", "fingerprint_symbol", "fingerprint_match"]
    targets[target_cols].rename_axis("gene").to_csv(OUT / "target_genes.csv")

    # Fingerprint matrix: target genes (rows, target order) x 3,115 CGP sets (original order).
    fp_t = fp_long[fp_long["column"].isin(targets.index)]
    fingerprint = (pd.crosstab(fp_t["column"], fp_t["GeneSet"])
                   .reindex(index=targets.index, columns=gene_sets, fill_value=0)
                   .clip(upper=1).astype("uint8"))
    fingerprint.index.name = "gene"
    assert (fingerprint.sum(axis=1) > 0).all()
    fingerprint.to_parquet(OUT / "fingerprint_cgp_targets.parquet")

    # 4. DeepDEP-ordered expression (6,016 genes); unmatched genes use the
    #    Prep4DeepDEP per-gene CCLE mean, as Prep4DeepDEP does.
    exp_genes = exp_ref.rename(columns={"Gene": "deepdep_symbol", "Mean": "fill_mean"})
    exp_genes = exp_genes.merge(exp_map.rename(columns={"reference_symbol": "deepdep_symbol",
                                                        "column": "expression_column"}),
                                on="deepdep_symbol", how="left")
    exp_genes.insert(0, "position", np.arange(len(exp_genes)))
    exp_genes.to_csv(OUT / "deepdep_expression_genes.csv", index=False)

    # Build from the CSV just written, exactly as scripts/build_deepdep_expression.py does.
    E = build_deepdep_expression(X, pd.read_csv(OUT / "deepdep_expression_genes.csv"))
    E.to_parquet(PROCESSED / "expression_deepdep6016.parquet")

    # Manifest.
    def method_counts(m):
        return m["method"].fillna("unmatched").value_counts().to_dict()

    manifest = {
        "split_file": str(split_path.relative_to(ROOT)),
        "split_file_sha256": sha256(split_path),
        "selective_genes_file": str(genes_path.relative_to(ROOT)),
        "selective_genes_sha256": sha256(genes_path),
        "target_rule": (f"(training SD of gene effect > {TRAIN_SD_THRESHOLD} OR selective) "
                        "AND at least one CGP fingerprint membership"),
        "n_targets": int(len(targets)),
        "n_targets_selective": int(targets["selective"].sum()),
        "n_targets_non_selective": int((~targets["selective"]).sum()),
        "n_selective_without_fingerprint": int((info["selective"] & (info["n_cgp_sets"] == 0)).sum()),
        "n_train_sd_gt_0.2_without_fingerprint": int((info["train_sd_gt_0.2"] & (info["n_cgp_sets"] == 0)).sum()),
        "n_targets_in_deepdep_published_depoi": int(targets["deepdep_published_depoi"].sum()),
        "fingerprint": {"n_gene_sets": len(gene_sets), "n_target_genes": int(len(fingerprint)),
                        "mean_sets_per_target": round(float(fingerprint.sum(axis=1).mean()), 2),
                        "symbol_matching_all_fingerprint_genes": method_counts(fp_map)},
        "deepdep_expression": {"n_genes": len(exp_genes),
                               "n_matched": int(exp_genes["expression_column"].notna().sum()),
                               "n_filled_with_prep4deepdep_mean": int(exp_genes["expression_column"].isna().sum()),
                               "symbol_matching": method_counts(exp_map)},
        "deepdep_published_depoi_matched": method_counts(dep_map),
        "references": {
            "prep4deepdep": {"repo": f"https://github.com/{PREP4DEEPDEP_REPO}", "commit": PREP4DEEPDEP_COMMIT,
                             "files_sha256": PREP4DEEPDEP_FILES},
            "hgnc": {"release": HGNC_RELEASE, "url": HGNC_URL, "sha256": HGNC_SHA256},
        },
        "provenance": {
            "gene_effect_sha256": sha256(PROCESSED / "gene_effect_aligned.parquet"),
            "expression_sha256": sha256(PROCESSED / "expression_aligned.parquet"),
            "code_sha256": code_hashes(ROOT, ["src/depsel/gene_ids.py", "src/depsel/deepdep_inputs.py", "scripts/prepare_model_inputs.py",
                                              "scripts/export_prep4deepdep.R"]),
            "git": git_state(ROOT),
            "environment": environment(),
        },
        "outputs_sha256": {
            "model_inputs/target_genes.csv": sha256(OUT / "target_genes.csv"),
            "model_inputs/fingerprint_cgp_targets.parquet": sha256(OUT / "fingerprint_cgp_targets.parquet"),
            "model_inputs/deepdep_expression_genes.csv": sha256(OUT / "deepdep_expression_genes.csv"),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"targets: {manifest['n_targets']} ({manifest['n_targets_selective']} selective, "
          f"{manifest['n_targets_non_selective']} non-selective)")
    print(f"selective genes without a fingerprint (not targets): {manifest['n_selective_without_fingerprint']}")
    print("fingerprint:", manifest["fingerprint"])
    print("DeepDEP expression:", manifest["deepdep_expression"])
    print("published DepOIs matched:", manifest["deepdep_published_depoi_matched"])


if __name__ == "__main__":
    main()
