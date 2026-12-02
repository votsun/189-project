"""Train one unweighted Exp-DeepDEP baseline with validation and checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import mse_loss

from depsel import data
from depsel.deepdep import ExpressionDeepDEP
from depsel.evaluation import validation_metrics
from depsel.provenance import code_hashes, environment, sha256

BATCH_SIZE = 500
MAX_EPOCHS = 100
PATIENCE = 3
LEARNING_RATE = 0.001
WEIGHTS = data.ROOT / "data" / "external" / "deepdep_tcga_expression_encoder.npz"


def save_checkpoint(state: dict, path: Path) -> None:
    # Replace the previous checkpoint only after the new one is fully written.
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_epoch(model, optimizer, x, fingerprints, effects, observed, seed, epoch) -> float:
    model.train()
    # The epoch number makes the shuffle reproducible after resuming a checkpoint.
    order = np.random.default_rng([seed, epoch]).permutation(observed)
    order = torch.as_tensor(order, device=x.device)
    n_genes = len(fingerprints)
    squared_error = torch.zeros((), device=x.device)
    for i, pairs in enumerate(order.split(BATCH_SIZE), 1):
        lines, genes = pairs // n_genes, pairs % n_genes
        optimizer.zero_grad(set_to_none=True)
        loss = mse_loss(model(x[lines], fingerprints[genes]), effects[pairs])
        loss.backward()
        optimizer.step()
        squared_error += loss.detach() * len(pairs)
        if i % 1000 == 0:
            print(f"  batch {i}: MSE {loss.detach().item():.4f}", flush=True)

    epoch_mse = squared_error.item() / len(observed)
    if not np.isfinite(epoch_mse):
        raise RuntimeError(f"Nonfinite training MSE at epoch {epoch}; previous checkpoint retained")
    return epoch_mse


def predict_validation(model, x, fingerprints, labels: pd.DataFrame) -> pd.DataFrame:
    model.eval()
    scores = model.predict_matrix(x, fingerprints).cpu().numpy()
    return pd.DataFrame(scores, index=labels.index, columns=labels.columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=data.DEFAULT_SEED)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help="resume from latest.pt in the output directory")
    args = parser.parse_args()
    if not 1 <= args.max_epochs <= MAX_EPOCHS or args.seed < 0:
        parser.error(f"max-epochs must be 1–{MAX_EPOCHS} and seed must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select a GPU runtime and use CUDA-enabled PyTorch")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch environment")
    if not WEIGHTS.is_file():
        parser.error(f"missing {WEIGHTS}; run scripts/prepare_deepdep_weights.py first")

    output = args.output_dir or data.ROOT / "data" / "results" / "deepdep_m0" / f"seed{args.seed}"
    latest = output / "latest.pt"
    if args.resume and not latest.is_file():
        parser.error(f"no checkpoint to resume at {latest}")
    if not args.resume and output.exists():
        parser.error(f"{output} already exists; use --resume or choose a new --output-dir")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    split = data.load_split()
    effects = data.load_gene_effect()
    train = data.subset(effects, split, "train")
    validation = data.subset(effects, split, "validation")
    probabilities = data.subset(data.load_dependency_probability(), split, "validation")
    selective_targets = data.load_selective_targets()
    expression = data.load_expression("deepdep")
    fingerprints = data.load_fingerprints().loc[train.columns]
    train_effect = train.to_numpy(dtype=np.float32).ravel()
    if np.isinf(train_effect).any():
        raise ValueError("Infinite training gene effects")
    observed = np.flatnonzero(~np.isnan(train_effect))
    if not observed.size:
        raise ValueError("No observed gene effects in the training split")

    x_train = torch.as_tensor(expression.loc[train.index].to_numpy(dtype=np.float32), device=device)
    x_validation = torch.as_tensor(expression.loc[validation.index].to_numpy(dtype=np.float32), device=device)
    gene_features = torch.as_tensor(fingerprints.to_numpy(dtype=np.float32), device=device)
    y_train = torch.as_tensor(train_effect, device=device)

    config = {
        "model": "M0", "seed": args.seed, "split_seed": data.DEFAULT_SEED,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "patience": PATIENCE,
        "input_hashes": {
            str(path.relative_to(data.ROOT)): sha256(path) for path in (
                WEIGHTS, data.ROOT / "splits" / f"split_seed{data.DEFAULT_SEED}.csv",
                data.PROCESSED / "expression_deepdep6016.parquet",
                data.PROCESSED / "gene_effect_aligned.parquet",
                data.PROCESSED / "dependency_probability_aligned.parquet",
                data.MODEL_INPUTS / "target_genes.csv", data.MODEL_INPUTS / "fingerprint_cgp_targets.parquet",
            )
        },
        "code_hashes": code_hashes(data.ROOT, [
            "scripts/train_deepdep.py", "src/depsel/deepdep.py", "src/depsel/data.py", "src/depsel/evaluation.py",
        ]),
    }
    model = ExpressionDeepDEP(WEIGHTS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)
    history = []
    best_epoch, best_mse, best_model = 0, float("inf"), None
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            parser.error("checkpoint configuration, data or code differs from this run")
        if args.max_epochs < len(state["history"]):
            parser.error("max-epochs cannot be lower than the number of completed epochs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_epoch = state["history"], state["best_epoch"]
        best_mse = history[best_epoch - 1]["validation"]["masked_mse"]
        best_model = state["best_model"]
        del state
        print(f"Resuming from epoch {len(history)}, best epoch {best_epoch}", flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"Training on {device_name}: {len(observed):,} measured pairs per epoch", flush=True)
    for epoch in range(len(history) + 1, args.max_epochs + 1):
        if len(history) - best_epoch >= PATIENCE:
            break
        print(f"Epoch {epoch}/{args.max_epochs}", flush=True)
        started = perf_counter()
        train_mse = train_epoch(model, optimizer, x_train, gene_features, y_train, observed, args.seed, epoch)
        predictions = predict_validation(model, x_validation, gene_features, validation)
        metrics = validation_metrics(predictions, validation, probabilities, selective_targets)
        history.append({
            "epoch": epoch, "train_mse": train_mse, "validation": metrics,
            "seconds": perf_counter() - started, "device": device_name,
        })
        if metrics["masked_mse"] < best_mse:
            best_epoch, best_mse = epoch, metrics["masked_mse"]
            best_model = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        save_checkpoint({
            "config": config, "history": history, "best_epoch": best_epoch, "best_model": best_model,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        }, latest)
        print(f"  train MSE {train_mse:.5f}, validation MSE {metrics['masked_mse']:.5f}, "
              f"validation AP {metrics['mean_per_line_ap']}, best epoch {best_epoch}", flush=True)

    model.load_state_dict(best_model)
    predictions = predict_validation(model, x_validation, gene_features, validation)
    predictions.to_parquet(output / "M0_validation.parquet")
    save_checkpoint({"config": config, "epoch": best_epoch, "model": best_model}, output / "best.pt")
    report = {
        "config": config, "split": "validation", "max_epochs": args.max_epochs,
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "stopped_early": len(history) - best_epoch >= PATIENCE,
        "training_lines": len(train), "validation_lines": len(validation), "target_genes": train.shape[1],
        "pairs_per_epoch": int(observed.size), "missing_pairs_excluded": int(train_effect.size - observed.size),
        "validation": validation_metrics(predictions, validation, probabilities, selective_targets),
        "history": history, "environment": {**environment(), "pytorch": str(torch.__version__)},
    }
    (output / "validation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Best epoch {best_epoch}; saved checkpoint, validation predictions and metrics to {output}", flush=True)


if __name__ == "__main__":
    main()
