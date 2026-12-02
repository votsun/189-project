"""Train standard, selectivity-weighted, or random-control Exp-DeepDEP.

With --gene-input embedding, the CGP fingerprint encoder is replaced by a learned
per-gene embedding (post hoc variants E0/E1/EA1, docs/protocol.md §11).
--patience and --select-on change the stopping rule and the epoch kept; the
defaults (3, mse) are the locked M0/M1/A1 settings. --encoder-init random
replaces the TCGA-pretrained expression encoder weights with He-uniform random
weights (IDs get an "R" suffix, e.g. E0R; docs/deepdep_paper_issues.md).
Stabilizers for the bottleneck collapse (docs/deepdep_paper_issues.md §6), all
off by default: --standardize-expression (training-line z-scores; requires the
random encoder), --output-init mean (final layer starts at the training mean
effect), --bottleneck-activation leaky (LeakyReLU at the 50-unit bottleneck).
Every run logs how many bottleneck units are active on training lines each epoch.
--architecture wide-deep trains the wide-and-deep variant (src/depsel/deepdep_wide.py;
IDs W0/W1/WA1): a frozen per-gene ridge on 50 training principal components of
expression plus DeepDEP's fingerprint encoder and predictor, which learn the remainder.
"""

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
from depsel.deepdep_embedding import EmbeddingDeepDEP
from depsel.deepdep_wide import N_COMPONENTS, ExpressionSummary, WideDeepDEP, fit_wide
from depsel.evaluation import validation_metrics
from depsel.provenance import code_hashes, environment, sha256

BATCH_SIZE = 500
MAX_EPOCHS = 100
PATIENCE = 3
LEARNING_RATE = 0.001
RANDOM_GENE_SEED = 2026
WEIGHTS = data.ROOT / "data" / "external" / "deepdep_tcga_expression_encoder.npz"
UNWEIGHTED_TRAINER_SHA256 = "730f0009579a78205c829da76666d24edf3aba967e1404fd83e00bafef00df6d"
WEIGHTED_TRAINER_SHA256 = "74d25c5dbe4851b8ba09d68516c16db8fcfdf32c5eca1fc32179460f874f7cf8"
CONTROL_TRAINER_SHA256 = "ca4aca2191eb9ea59d6b0e3907f095c3608373ef7f5c14d522f04fcc2875bebf"


def selectivity_weights(genes: pd.Index, selective: pd.Index, multiplier: int) -> np.ndarray:
    eligible = genes.isin(selective)
    if not eligible.any() or eligible.all():
        raise ValueError("Weighted training requires both boosted and unboosted targets")
    weights = np.where(eligible, multiplier, 1).astype(np.float32)
    return weights / weights.mean()


def random_control_targets(genes: pd.Index, count: int) -> pd.Index:
    """Draw one fixed set from the committed target order, independently of model seed."""
    rng = np.random.default_rng(RANDOM_GENE_SEED)
    positions = np.sort(rng.choice(len(genes), size=count, replace=False))
    return genes[positions]


EMBEDDING_IDS = {"M0": "E0", "M1": "E1", "A1": "EA1"}
WIDE_IDS = {"M0": "W0", "M1": "W1", "A1": "WA1"}


def randomize_expression_encoder(model: torch.nn.Module) -> None:
    """Replace the TCGA-pretrained encoder weights with He-uniform weights and zero biases,
    the initialization DeepDEP uses for its layers that are not pretrained."""
    for layer in model.expression_encoder:
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            torch.nn.init.zeros_(layer.bias)


def start_output_at_mean(model: torch.nn.Module, mean_effect: float) -> None:
    """Zero the final layer's weights and set its bias to the training mean, so the first
    predictions are the mean effect instead of arbitrarily large values."""
    final = model.predictor[-1]
    torch.nn.init.zeros_(final.weight)
    torch.nn.init.constant_(final.bias, mean_effect)


def use_leaky_bottleneck(model: torch.nn.Module, slope: float = 0.01) -> None:
    """Replace the bottleneck ReLU so a unit below zero still passes signal and gradient."""
    if not isinstance(model.expression_encoder[-1], torch.nn.ReLU):
        raise ValueError("Expected a ReLU at the expression bottleneck")
    model.expression_encoder[-1] = torch.nn.LeakyReLU(slope)


@torch.no_grad()
def active_bottleneck_units(model: torch.nn.Module, x: torch.Tensor) -> int:
    """Bottleneck units that are positive for at least one line."""
    was_training = model.training
    model.eval()
    count = int((model.expression_encoder(x) > 0).any(0).sum())
    model.train(was_training)
    return count


def selection_score(metrics: dict, select_on: str) -> float:
    """Lower is better: validation MSE, or negative validation mean per-line AP."""
    return metrics["masked_mse"] if select_on == "mse" else -metrics["mean_per_line_ap"]


def weighted_mse(prediction: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return ((prediction - target).square() * weights).sum() / weights.sum()


def checkpoint_matches(saved: dict, current: dict) -> bool:
    if saved == current:
        return True
    # Earlier trainers used the same updates for the variants they supported.
    model = current["model"]
    if saved.get("model") != model or model not in ("M0", "M1", "A1"):
        return False
    script = "scripts/train_deepdep.py"
    compatible = {CONTROL_TRAINER_SHA256}
    if model in ("M0", "M1"):
        compatible.add(WEIGHTED_TRAINER_SHA256)
    if model == "M0":
        compatible.add(UNWEIGHTED_TRAINER_SHA256)
    if saved["code_hashes"].get(script) not in compatible:
        return False
    code = {**saved["code_hashes"], script: current["code_hashes"][script]}
    return {**saved, "code_hashes": code} == current


def save_checkpoint(state: dict, path: Path) -> None:
    # Replace the previous checkpoint only after the new one is fully written.
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_epoch(model, optimizer, x, fingerprints, effects, observed, seed, epoch, gene_weights=None) -> float:
    model.train()
    # The epoch number makes the shuffle reproducible after resuming a checkpoint.
    order = np.random.default_rng([seed, epoch]).permutation(observed)
    order = torch.as_tensor(order, device=x.device)
    n_genes = len(fingerprints)
    squared_error = torch.zeros((), device=x.device)
    epoch_weight = torch.zeros((), device=x.device) if gene_weights is not None else len(observed)
    loss_name = "weighted MSE" if gene_weights is not None else "MSE"
    for i, pairs in enumerate(order.split(BATCH_SIZE), 1):
        lines, genes = pairs // n_genes, pairs % n_genes
        optimizer.zero_grad(set_to_none=True)
        prediction, target = model(x[lines], fingerprints[genes]), effects[pairs]
        if gene_weights is None:
            loss = mse_loss(prediction, target)
            batch_weight = len(pairs)
        else:
            batch_weights = gene_weights[genes]
            loss = weighted_mse(prediction, target, batch_weights)
            batch_weight = batch_weights.sum()
            epoch_weight += batch_weight
        loss.backward()
        optimizer.step()
        squared_error += loss.detach() * batch_weight
        if i % 1000 == 0:
            print(f"  batch {i}: {loss_name} {loss.detach().item():.4f}", flush=True)

    denominator = epoch_weight.item() if gene_weights is not None else epoch_weight
    epoch_mse = squared_error.item() / denominator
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
    parser.add_argument("--selective-weight", type=int, choices=(1, 2, 5, 10), default=1,
                        help="relative weight for selective target genes (default: 1, standard DeepDEP)")
    parser.add_argument("--random-gene-control", action="store_true",
                        help="weight a fixed random gene set instead of the selective set (requires 2×)")
    parser.add_argument("--architecture", choices=("deepdep", "wide-deep"), default="deepdep",
                        help="Exp-DeepDEP (default) or the wide-and-deep variant")
    parser.add_argument("--gene-input", choices=("fingerprint", "embedding"), default="fingerprint",
                        help="gene representation: CGP fingerprint encoder (default) or learned embedding")
    parser.add_argument("--encoder-init", choices=("tcga", "random"), default="tcga",
                        help="expression encoder start: TCGA-pretrained weights (default) or He-uniform random")
    parser.add_argument("--standardize-expression", action="store_true",
                        help="z-score expression with training-line means and SDs (requires --encoder-init random)")
    parser.add_argument("--output-init", choices=("he", "mean"), default="he",
                        help="final layer: He uniform (default) or zero weights with bias at the training mean")
    parser.add_argument("--bottleneck-activation", choices=("relu", "leaky"), default="relu",
                        help="activation at the 50-unit expression bottleneck (default: relu)")
    parser.add_argument("--patience", type=int, default=PATIENCE,
                        help=f"epochs without validation improvement before stopping (default: {PATIENCE})")
    parser.add_argument("--select-on", choices=("mse", "ap"), default="mse",
                        help="validation metric for early stopping and the kept epoch (default: mse)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help="resume from latest.pt in the output directory")
    args = parser.parse_args()
    if not 1 <= args.max_epochs <= MAX_EPOCHS or args.seed < 0 or args.patience < 1:
        parser.error(f"max-epochs must be 1–{MAX_EPOCHS}, seed nonnegative and patience at least 1")
    if args.random_gene_control and args.selective_weight == 1:
        parser.error("the random-gene control needs a --selective-weight above 1")
    if args.random_gene_control and args.architecture != "wide-deep" and args.selective_weight != 2:
        # Locked M0/M1/A1 pipeline; the wide-deep pipeline matches A1 to its own swept weight.
        parser.error("the random-gene control requires the chosen --selective-weight 2")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select a GPU runtime and use CUDA-enabled PyTorch")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch environment")
    wide_deep = args.architecture == "wide-deep"
    if wide_deep and (args.gene_input != "fingerprint" or args.encoder_init != "tcga" or args.standardize_expression
                      or args.output_init != "he" or args.bottleneck_activation != "relu"):
        parser.error("--architecture wide-deep has no expression encoder and always uses fingerprints; "
                     "drop the encoder, gene-input and stabilizer options")
    if args.standardize_expression and args.encoder_init != "random":
        parser.error("--standardize-expression needs --encoder-init random; the TCGA weights expect raw log2(TPM+1)")
    if not wide_deep and not WEIGHTS.is_file():
        parser.error(f"missing {WEIGHTS}; run scripts/prepare_deepdep_weights.py first")

    weighted = args.selective_weight > 1
    if args.random_gene_control:
        model_id = "A1"
    else:
        model_id = "M1" if weighted else "M0"
    embedding = args.gene_input == "embedding"
    if embedding:
        model_id = EMBEDDING_IDS[model_id]
    random_encoder = args.encoder_init == "random"
    if random_encoder:
        model_id += "R"
    if wide_deep:
        model_id = WIDE_IDS[model_id]
    default_stopping = args.patience == PATIENCE and args.select_on == "mse"
    results_dir = data.ROOT / "results"
    model_dir = results_dir / f"deepdep_{model_id.lower()}"
    if not default_stopping:
        model_dir /= f"patience{args.patience}_{args.select_on}"
    if weighted:
        model_dir /= f"weight{args.selective_weight}"
    output = args.output_dir or model_dir / f"seed{args.seed}"
    if args.resume and args.output_dir is None and not output.exists():
        legacy = data.ROOT / "data" / output.relative_to(data.ROOT)
        if (legacy / "latest.pt").is_file():
            output = legacy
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

    expression_train = expression.loc[train.index].to_numpy(dtype=np.float64)
    expression_validation = expression.loc[validation.index].to_numpy(dtype=np.float64)
    if args.standardize_expression:  # training-line statistics only; constant columns become 0
        center = expression_train.mean(axis=0)
        scale = expression_train.std(axis=0)
        scale[scale == 0] = 1
        expression_train = (expression_train - center) / scale
        expression_validation = (expression_validation - center) / scale
    if wide_deep:  # 50 whitened training PCs, and the frozen per-gene ridge on them
        summary = ExpressionSummary.fit(expression_train)
        expression_train = summary.transform(expression_train)
        expression_validation = summary.transform(expression_validation)
        wide_weight, wide_bias, wide_alphas = fit_wide(expression_train, train.to_numpy(dtype=np.float64))
    x_train = torch.as_tensor(expression_train.astype(np.float32), device=device)
    x_validation = torch.as_tensor(expression_validation.astype(np.float32), device=device)
    if embedding or wide_deep:  # gene inputs are positions in the committed target order
        gene_features = torch.arange(len(fingerprints), device=device)
    else:
        gene_features = torch.as_tensor(fingerprints.to_numpy(dtype=np.float32), device=device)
    y_train = torch.as_tensor(train_effect, device=device)
    gene_weights = None
    boosted_targets = selective_targets
    if args.random_gene_control:
        boosted_targets = random_control_targets(train.columns, len(selective_targets))
    if weighted:
        weights = selectivity_weights(train.columns, boosted_targets, args.selective_weight)
        gene_weights = torch.as_tensor(weights, device=device)

    config = {
        "model": model_id, "seed": args.seed, "split_seed": data.DEFAULT_SEED,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "patience": args.patience,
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
            *(["src/depsel/deepdep_embedding.py"] if embedding else []),
            *(["src/depsel/deepdep_wide.py"] if wide_deep else []),
        ]),
    }
    # Added only when not the default, so locked M0/M1/A1 configurations are unchanged.
    if embedding:
        config["gene_input"] = "embedding"
    if random_encoder:
        config["encoder_init"] = "random"
    if args.standardize_expression:
        config["standardize_expression"] = "training-line mean and SD"
    if args.output_init != "he":
        config["output_init"] = args.output_init
    if args.bottleneck_activation != "relu":
        config["bottleneck_activation"] = args.bottleneck_activation
    if args.select_on != "mse":
        config["select_on"] = args.select_on
    if weighted:
        config["selective_weight"] = args.selective_weight
        config["selective_targets"] = len(selective_targets)
    if args.random_gene_control:
        config["random_gene_seed"] = RANDOM_GENE_SEED
        config["weighted_targets"] = boosted_targets.tolist()
    if wide_deep:
        config["architecture"] = "wide-deep"
        config["wide"] = {"components": N_COMPONENTS, "ridge_alpha_counts": {
            str(alpha): int(count) for alpha, count in zip(*np.unique(wide_alphas, return_counts=True))}}
        model = WideDeepDEP(torch.as_tensor(fingerprints.to_numpy(dtype=np.float32)), wide_weight, wide_bias)
    else:
        model = EmbeddingDeepDEP(WEIGHTS, len(fingerprints)) if embedding else ExpressionDeepDEP(WEIGHTS)
    if random_encoder:  # drawn after the other layers, so they keep the same start as the TCGA runs
        randomize_expression_encoder(model)
    if args.output_init == "mean":
        start_output_at_mean(model, float(train_effect[observed].mean()))
    if args.bottleneck_activation == "leaky":
        use_leaky_bottleneck(model)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)
    history = []
    best_epoch, best_score, best_model = 0, float("inf"), None
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if not checkpoint_matches(state["config"], config):
            parser.error("checkpoint configuration, data or code differs from this run")
        if args.max_epochs < len(state["history"]):
            parser.error("max-epochs cannot be lower than the number of completed epochs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_epoch = state["history"], state["best_epoch"]
        best_score = selection_score(history[best_epoch - 1]["validation"], args.select_on)
        best_model = state["best_model"]
        del state
        print(f"Resuming from epoch {len(history)}, best epoch {best_epoch}", flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    train_metric = "train_weighted_mse" if weighted else "train_mse"
    if wide_deep:
        with torch.no_grad():
            start = validation_metrics(predict_validation(model, x_validation, gene_features, validation),
                                       validation, probabilities, selective_targets)
        print(f"Wide part alone (epoch 0): validation AP {start['mean_per_line_ap']:.4f}, "
              f"MSE {start['masked_mse']:.5f}", flush=True)
    settings = ("50 training PCs, frozen per-gene ridge" if wide_deep else
                f"{args.gene_input} gene input, {args.encoder_init} encoder, standardized expression "
                f"{args.standardize_expression}, output init {args.output_init}, bottleneck {args.bottleneck_activation}")
    print(f"Training {model_id} ({args.architecture}: {settings}) on {device_name}: {len(observed):,} measured "
          f"pairs per epoch, target weight {args.selective_weight}×, patience {args.patience} on validation "
          f"{args.select_on}", flush=True)
    for epoch in range(len(history) + 1, args.max_epochs + 1):
        if len(history) - best_epoch >= args.patience:
            break
        print(f"Epoch {epoch}/{args.max_epochs}", flush=True)
        started = perf_counter()
        train_mse = train_epoch(model, optimizer, x_train, gene_features, y_train, observed, args.seed, epoch,
                                gene_weights)
        predictions = predict_validation(model, x_validation, gene_features, validation)
        metrics = validation_metrics(predictions, validation, probabilities, selective_targets)
        active = None if wide_deep else active_bottleneck_units(model, x_train)
        history.append({
            "epoch": epoch, train_metric: train_mse, "validation": metrics, "active_bottleneck_units": active,
            "seconds": perf_counter() - started, "device": device_name,
        })
        if selection_score(metrics, args.select_on) < best_score:
            best_epoch, best_score = epoch, selection_score(metrics, args.select_on)
            best_model = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        save_checkpoint({
            "config": config, "history": history, "best_epoch": best_epoch, "best_model": best_model,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        }, latest)
        print(f"  {train_metric} {train_mse:.5f}, validation MSE {metrics['masked_mse']:.5f}, "
              f"validation AP {metrics['mean_per_line_ap']:.4f}, "
              f"{'' if active is None else f'active bottleneck units {active}/50, '}"
              f"best epoch {best_epoch}", flush=True)

    model.load_state_dict(best_model)
    predictions = predict_validation(model, x_validation, gene_features, validation)
    predictions.to_parquet(output / f"{model_id}_validation.parquet")
    best_state = {"config": config, "epoch": best_epoch, "model": best_model}
    if wide_deep:  # needed to apply the checkpoint to new lines
        best_state["expression_summary"] = summary.state()
    if args.standardize_expression:  # needed to apply the checkpoint to new lines
        best_state["expression_scaling"] = {"center": torch.from_numpy(center), "scale": torch.from_numpy(scale)}
    save_checkpoint(best_state, output / "best.pt")
    report = {
        "config": config, "split": "validation", "max_epochs": args.max_epochs,
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "stopped_early": len(history) - best_epoch >= args.patience,
        "training_lines": len(train), "validation_lines": len(validation), "target_genes": train.shape[1],
        "pairs_per_epoch": int(observed.size), "missing_pairs_excluded": int(train_effect.size - observed.size),
        "validation": validation_metrics(predictions, validation, probabilities, selective_targets),
        "history": history, "environment": {**environment(), "pytorch": str(torch.__version__)},
    }
    if wide_deep:  # the frozen wide part alone, for reference
        wide_only = pd.DataFrame(model.predict_wide(x_validation).cpu().numpy(), index=validation.index,
                                 columns=validation.columns)
        report["wide_only_validation"] = validation_metrics(wide_only, validation, probabilities, selective_targets)
    (output / "validation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Best epoch {best_epoch}; saved checkpoint, validation predictions and metrics to {output}", flush=True)


if __name__ == "__main__":
    main()
