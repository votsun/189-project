"""Check the Python NormLRT port against the DepMap portal's R implementation.

Draws a fixed random sample of genes from the aligned gene-effect matrix,
computes NormLRT with both implementations on the same cell lines, and reports
how closely they agree.

This is a numerical check of the implementation only. Its output must not be
used to choose genes, weights or thresholds: it uses every matched cell line,
including the lines that will later become validation and test data. The
training-only selectivity table is produced after the split is fixed.

Requires R with the `sn` and `MASS` packages (included in the pixi environment).

    pixi run validate-normlrt --n-genes 200 --seed 189
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from depsel.normlrt import STRONGLY_SELECTIVE_THRESHOLD, normlrt_table

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gene-effect", type=Path, default=ROOT / "data/processed/gene_effect_aligned.parquet")
    p.add_argument("--out", type=Path, default=ROOT / "data/processed/normlrt_validation.csv")
    p.add_argument("--n-genes", type=int, default=200)
    p.add_argument("--seed", type=int, default=189)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--rscript", default="Rscript")
    args = p.parse_args()

    Y = pd.read_parquet(args.gene_effect)
    rng = np.random.default_rng(args.seed)
    genes = sorted(rng.choice(Y.columns.to_numpy(), size=args.n_genes, replace=False))
    sub = Y[genes]

    py = normlrt_table(sub, sub.index, n_jobs=args.n_jobs)

    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
        sub.to_csv(inp, index=False, na_rep="NA")
        subprocess.run(
            [args.rscript, str(ROOT / "scripts/normlrt_reference.R"), str(inp), str(outp)],
            check=True,
        )
        r = pd.read_csv(outp).set_index("gene")

    cmp = py.join(r, how="left")
    cmp["diff"] = cmp["normlrt"] - cmp["normlrt_r"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmp.to_csv(args.out)

    both = cmp.dropna(subset=["normlrt", "normlrt_r"])
    absdiff = both["diff"].abs()
    rel = absdiff / both["normlrt_r"].abs().clip(lower=1.0)
    py_sel = both["normlrt"] > STRONGLY_SELECTIVE_THRESHOLD
    r_sel = both["normlrt_r"] > STRONGLY_SELECTIVE_THRESHOLD

    print(f"genes compared: {len(both)} / {len(cmp)}")
    print(f"normal log-lik max |diff|: {(both['loglik_normal'] - both['loglik_normal_r']).abs().max():.2e}")
    print(f"NormLRT |py - R|  median {absdiff.median():.3g}  95% {absdiff.quantile(.95):.3g}  max {absdiff.max():.3g}")
    print(f"NormLRT relative diff (denominator max(|R|, 1))  median {rel.median():.2e}  max {rel.max():.2e}")
    # diff = 2 * (LL_py - LL_r) because both use the same normal log-likelihood,
    # so a positive diff means Python found a higher skew-t likelihood.
    r_worse = both["diff"] > 0.02
    r_better = both["diff"] < -0.02
    agree = ~(r_worse | r_better)
    print(f"skew-t log-lik higher in Python by > 0.01 (R stuck at a worse optimum): {r_worse.sum()}")
    print(f"skew-t log-lik higher in R by > 0.01 (Python worse; should be 0): {r_better.sum()}")
    print(f"R NormLRT < 0 (impossible at the true maximum): {(both['normlrt_r'] < 0).sum()}")
    print(f"genes where both reach the same optimum: {agree.sum()}, "
          f"max |diff| among them {both.loc[agree, 'diff'].abs().max():.3g}")
    print(f"R fits that needed the fixed-nu fallback: {int(both['used_fallback'].sum())}")
    print(f"Spearman rho: {both['normlrt'].corr(both['normlrt_r'], method='spearman'):.6f}")
    print(f"NormLRT > {STRONGLY_SELECTIVE_THRESHOLD:g}: Python {py_sel.sum()}, R {r_sel.sum()}, disagree {(py_sel != r_sel).sum()}")
    print(f"Python fit status counts: {cmp['status'].value_counts().to_dict()}")
    print(f"full comparison written to {args.out}")


if __name__ == "__main__":
    main()
