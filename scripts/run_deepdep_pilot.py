"""Run a short unweighted DeepDEP training pilot on the committed split."""

from __future__ import annotations

import argparse
import json
from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from depsel import data
from depsel.deepdep import ExpressionDeepDEP
from depsel.evaluation import validation_metrics
from depsel.provenance import code_hashes, environment, sha256

BATCH_SIZE = 500
LEARNING_RATE = 0.001
WEIGHTS = data.ROOT / "data" / "external" / "deepdep_tcga_expression_encoder.npz"
OUTPUT = data.ROOT / "data" / "results" / "deepdep_pilot"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64, help="number of training batches (default: 64)")
    parser.add_argument("--seed", type=int, default=data.DEFAULT_SEED)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error("steps must be positive and seed must be nonnegative")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("this PyTorch environment cannot use MPS on this machine")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("this PyTorch environment cannot use CUDA on this machine")
    if not WEIGHTS.is_file():
        parser.error(f"missing {WEIGHTS.relative_to(data.ROOT)}; run scripts/prepare_deepdep_weights.py first")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    split = data.load_split()
    effects = data.load_gene_effect()
    expression = data.load_expression("deepdep")
    fingerprints = data.load_fingerprints()
    train = data.subset(effects, split, "train")
    validation = data.subset(effects, split, "validation")
    train_effect = train.to_numpy(dtype=np.float32)
    if np.isinf(train_effect).any():
        raise ValueError("Infinite training gene effects")
    observed = np.flatnonzero(~np.isnan(train_effect).ravel())
    if args.steps * BATCH_SIZE > observed.size:
        parser.error("the pilot must use at most one epoch of observed pairs")
    n_genes = train.shape[1]
    rng = np.random.default_rng(args.seed)
    sampled = rng.choice(observed, size=(args.steps, BATCH_SIZE), replace=False)
    batch_lines = torch.as_tensor(sampled // n_genes, device=device)
    batch_genes = torch.as_tensor(sampled % n_genes, device=device)
    batch_targets = torch.as_tensor(train_effect.ravel()[sampled], device=device)
    x_train = torch.as_tensor(expression.loc[train.index].to_numpy(dtype=np.float32), device=device)
    x_validation = torch.as_tensor(expression.loc[validation.index].to_numpy(dtype=np.float32), device=device)
    gene_features = torch.as_tensor(fingerprints.loc[train.columns].to_numpy(dtype=np.float32), device=device)

    model = ExpressionDeepDEP(WEIGHTS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)
    initial_kernel = model.expression_encoder[0].weight.detach().clone()
    losses = []
    model.train()
    started = perf_counter()
    for step, (lines, genes, targets) in enumerate(zip(batch_lines, batch_genes, batch_targets, strict=True), 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x_train[lines], gene_features[genes])
        loss = torch.nn.functional.mse_loss(prediction, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
        if step % 16 == 0 or step == args.steps:
            progress_loss = loss.detach().item()
            if not np.isfinite(progress_loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            print(f"Step {step}/{args.steps}: training MSE {progress_loss:.4f}", flush=True)
    losses = torch.stack(losses).cpu().numpy()
    training_seconds = perf_counter() - started
    if not np.isfinite(losses).all():
        raise RuntimeError("Nonfinite training loss")
    kernel_change = (model.expression_encoder[0].weight.detach() - initial_kernel).abs().max().item()
    if not np.isfinite(kernel_change) or kernel_change <= 0:
        raise RuntimeError("The pretrained expression encoder did not update correctly")

    model.eval()
    started = perf_counter()
    prediction_matrix = model.predict_matrix(x_validation, gene_features).cpu().numpy()
    validation_seconds = perf_counter() - started
    predictions = pd.DataFrame(prediction_matrix, index=validation.index, columns=validation.columns)
    probabilities = data.subset(data.load_dependency_probability(), split, "validation")
    metrics = validation_metrics(predictions, validation, probabilities, data.load_selective_targets())
    report = {
        "model": "M0", "stage": "pilot", "split": "validation", "split_seed": data.DEFAULT_SEED,
        "seed": args.seed, "device": str(device), "threads": torch.get_num_threads(),
        "steps": args.steps, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "training_lines": len(train), "validation_lines": len(validation), "target_genes": n_genes,
        "observed_training_pairs": int(observed.size),
        "missing_training_pairs_excluded": int(train_effect.size - observed.size),
        "training_pairs_sampled": int(sampled.size), "training_seconds": training_seconds,
        "estimated_training_seconds_per_epoch": training_seconds / args.steps * ceil(observed.size / BATCH_SIZE),
        "validation_prediction_seconds": validation_seconds, "batch_mse": losses.tolist(),
        "encoder_first_layer_max_abs_update": kernel_change, "validation": metrics,
        "encoder_file_sha256": sha256(WEIGHTS), "model_inputs_manifest_sha256": sha256(data.MODEL_INPUTS / "manifest.json"),
        "environment": {**environment(), "pytorch": str(torch.__version__)},
        "code_hashes": code_hashes(data.ROOT, [
            "scripts/run_deepdep_pilot.py", "src/depsel/deepdep.py", "src/depsel/data.py", "src/depsel/evaluation.py",
        ]),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(OUTPUT / "M0_validation.parquet")
    (OUTPUT / "pilot_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Validation: {json.dumps(metrics)}")
    print(f"Wrote pilot metrics and predictions to {OUTPUT.relative_to(data.ROOT)}")


if __name__ == "__main__":
    main()
