"""Reproduce the bottleneck checks in docs/deepdep_paper_issues.md (training data only).

1. Active units in the TCGA-pretrained expression encoder on TCGA tumours,
   DeepDEP's 2018 CCLE lines (both from the Code Ocean capsule) and our
   training lines.
2. Active units, and the batch loss, during the first training epoch of E0
   from the TCGA encoder and from a He-uniform random encoder (seed 189,
   the locked optimizer and batch size).
3. Optionally, with --authors-model, the same count for the authors' trained
   Exp-DeepDEP (capsule model_exp_paper.h5). This needs h5py, which is not in
   the pixi environments:
       pixi exec --spec h5py --spec numpy --spec pandas \\
           python scripts/diagnose_deepdep_collapse.py --authors-model-only

A unit is "active" if it is nonzero for at least one input sample.

    pixi run --locked -e training python scripts/diagnose_deepdep_collapse.py [--device mps]
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAPSULE = ROOT / "capsule-7914207" / "data"
TRACE_BATCHES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000)


def authors_model() -> None:
    import h5py

    relu = lambda a: np.maximum(a, 0)  # noqa: E731
    with h5py.File(CAPSULE / "full_results_models_paper" / "models" / "model_exp_paper.h5", "r") as f:
        weights = f["model_weights"]
        layer = lambda i: (weights[f"dense_{i}/dense_{i}_W:0"][()], weights[f"dense_{i}/dense_{i}_b:0"][()])  # noqa: E731
        h = pd.read_csv(CAPSULE / "ccl_exp_data_paired_with_tcga.txt", sep="\t", index_col=0).T.to_numpy(np.float32)
        for i in (40, 41, 42):  # expression encoder layers of the Exp-DeepDEP model
            kernel, bias = layer(i)
            h = relu(h @ kernel + bias)
    print(f"Authors' trained Exp-DeepDEP on their {len(h)} CCLE lines: "
          f"{int((h > 0).any(0).sum())}/50 bottleneck units active")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--authors-model-only", action="store_true")
    args = parser.parse_args()
    if args.authors_model_only:
        authors_model()
        return

    import torch
    from torch.nn.functional import mse_loss

    from depsel import data
    from depsel.deepdep import ExpressionDeepDEP
    from depsel.deepdep_embedding import EmbeddingDeepDEP

    trainer = runpy.run_path(str(ROOT / "scripts" / "train_deepdep.py"))
    weights = trainer["WEIGHTS"]
    device = torch.device(args.device)
    split = data.load_split()
    expression = data.load_expression("deepdep")

    print("1. TCGA-pretrained encoder, before any training")
    pretrained = ExpressionDeepDEP(weights).eval()
    order = pd.read_csv(data.MODEL_INPUTS / "deepdep_expression_genes.csv")["deepdep_symbol"]
    inputs = {"DepMap training lines": data.subset(expression, split, "train").to_numpy(np.float32)}
    for name, file in [("TCGA tumours (pretraining data)", "tcga_exp_data_paired_with_ccl.txt"),
                       ("CCLE 2018 lines (DeepDEP training data)", "ccl_exp_data_paired_with_tcga.txt")]:
        if (CAPSULE / file).is_file():
            frame = pd.read_csv(CAPSULE / file, sep="\t", index_col=0)
            inputs[name] = frame.loc[order].T.to_numpy(np.float32)
        else:
            print(f"   {file} not found; download the capsule data (README step 6)")
    for name, x in inputs.items():
        with torch.no_grad():
            z = pretrained.expression_encoder(torch.from_numpy(x)).numpy()
        print(f"   {name:42s} n={len(x):5d}: {int((z > 0).any(0).sum())}/50 units active")

    print("2. Active units during the first epoch of E0 (seed 189)")
    train = data.subset(data.load_gene_effect(), split, "train")
    x = torch.tensor(expression.loc[train.index].to_numpy(np.float32), device=device)
    effect = train.to_numpy(np.float32).ravel()
    observed = np.flatnonzero(~np.isnan(effect))
    y = torch.tensor(effect, device=device)
    n_genes = train.shape[1]
    for init in ("tcga", "random"):
        torch.manual_seed(189)
        model = EmbeddingDeepDEP(weights, n_genes)
        if init == "random":
            trainer["randomize_expression_encoder"](model)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=trainer["LEARNING_RATE"])

        def active() -> int:
            with torch.no_grad():
                return int((model.expression_encoder(x) > 0).any(0).sum())

        trace = [f"start {active()}"]
        batches = torch.as_tensor(np.random.default_rng([189, 1]).permutation(observed), device=device)
        for i, pairs in enumerate(batches.split(trainer["BATCH_SIZE"]), 1):
            lines, genes = pairs // n_genes, pairs % n_genes
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(model(x[lines], genes), y[pairs])
            loss.backward()
            optimizer.step()
            if i in TRACE_BATCHES:
                trace.append(f"b{i} {active()} (loss {loss.item():.3g})")
        trace.append(f"end of epoch ({i} batches) {active()}")
        print(f"   {init:6s} encoder: " + ", ".join(trace))


if __name__ == "__main__":
    main()
