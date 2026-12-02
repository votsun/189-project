"""Compare DeepDEP variants on the validation split (post hoc analyses, protocol §11).

Each --run is MODEL=PATH. PATH is a trainer output directory (holding
validation_metrics.json and <MODEL>_validation.parquet) or one of the locked
validation prediction files in results/final_evaluation_validation/. Repeat a
model once per seed; seeds are averaged as in the locked evaluation. The run
table flags any run whose predictions are identical for every line.
The per-gene (B0) and per-lineage (B0-L) training means are always added for
context, and Elastic Net (B1) too when results/elastic_net/B1_model.npz exists. Metrics, quartile cut points and bootstrap settings are read from
docs/final_evaluation.json, so validation is scored exactly as test was.

Writes results/validation_comparison/<challenger>_vs_<reference>.{json,md}:
every metric per model, the challenger minus each other model with paired
bootstrap 95% CIs over validation lines, and AP by NormLRT quartile.

Example:
    pixi run -e training compare-validation --challenger E0 --reference M0 \\
        --run E0=results/deepdep_e0/seed189 \\
        --run M0=results/final_evaluation_validation/M0_seed189_validation.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from depsel import data
from depsel.elastic_net import FeatureScaling
from depsel.final_metrics import METRICS, evaluate_group

sys.path.insert(0, str(data.ROOT / "src" / "visualization"))
from style import markdown_table  # noqa: E402

LOCK = data.ROOT / "docs" / "final_evaluation.json"
ELASTIC = data.ROOT / "results" / "elastic_net" / "B1_model.npz"
MIN_LINEAGE_TRAIN_MODELS = 10  # as scripts/run_mean_baselines.py and scripts/evaluate_final.py


def baselines(train: pd.DataFrame, validation: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """B0, B0-L (and B1 if its saved model is present), built exactly as scripts/evaluate_final.py does."""
    metadata = data.load_metadata()
    gene_means = train.mean()
    means = np.broadcast_to(gene_means.to_numpy(dtype=np.float32), validation.shape)
    lineage = metadata.loc[train.index, "OncotreeLineage"]
    counts = lineage.value_counts()
    within = train.groupby(lineage).mean().loc[counts.index[counts >= MIN_LINEAGE_TRAIN_MODELS]]
    lineages_eval = metadata.loc[validation.index, "OncotreeLineage"]
    line_means = within.reindex(lineages_eval.to_numpy()).set_axis(validation.index).fillna(gene_means)
    out = {"B0": pd.DataFrame(means, index=validation.index, columns=validation.columns),
           "B0-L": line_means.astype(np.float32)}
    if ELASTIC.is_file():
        with np.load(ELASTIC, allow_pickle=False) as model:
            if not np.array_equal(model["target_names"], validation.columns):
                raise ValueError("Elastic Net target ordering changed")
            raw = data.load_expression().loc[validation.index]
            scaling = FeatureScaling(pd.Index(model["feature_names"]), model["mean"], model["scale"])
            out["B1"] = pd.DataFrame(scaling.transform(raw) @ model["coefficients"] + model["intercepts"],
                                     index=validation.index, columns=validation.columns)
    else:
        print(f"{ELASTIC.relative_to(data.ROOT)} not found; Elastic Net (B1) is left out", flush=True)
    return out


LOCKED_SETTINGS = {"patience": 3, "select_on": "mse"}


def load_run(model: str, path: Path, validation: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Read a trainer output directory, or a locked prediction file such as
    results/final_evaluation_validation/M0_seed189_validation.parquet."""
    if path.suffix == ".parquet":
        name, _, rest = path.stem.partition("_seed")
        if name != model or not rest.removesuffix("_validation").isdigit():
            raise ValueError(f"{path} is not a {model}_seed<N>_validation.parquet file")
        lock = json.loads(LOCK.read_text())
        seed = int(rest.removesuffix("_validation"))
        checkpoint = lock["deepdep_checkpoints"][model][str(seed)]
        info = {"seed": seed, "best_epoch": checkpoint["best_epoch"], "epochs_completed": None, **LOCKED_SETTINGS}
        predictions = pd.read_parquet(path)
    else:
        report = json.loads((path / "validation_metrics.json").read_text())
        if report["config"]["model"] != model:
            raise ValueError(f"{path} holds {report['config']['model']}, not {model}")
        info = {"seed": report["config"]["seed"], "best_epoch": report["best_epoch"],
                "epochs_completed": report["epochs_completed"], "patience": report["config"]["patience"],
                "select_on": report["config"].get("select_on", "mse")}
        predictions = pd.read_parquet(path / f"{model}_validation.parquet")
    if not (predictions.index.equals(validation.index) and predictions.columns.equals(validation.columns)):
        raise ValueError(f"{path}: predictions are not in the committed validation order")
    # A collapsed run predicts the same value for every line (seen in 4 of the 15 locked checkpoints).
    info["constant_across_lines"] = bool((predictions.std() < 1e-6).all())
    return predictions, info


def score(predictions: dict, effects, probabilities, selective, config, challenger):
    """evaluate_group reports differences as M1 minus others; the challenger stands in for M1."""
    renamed = {("M1" if m == challenger else m): runs for m, runs in predictions.items()}
    group = evaluate_group(renamed, effects, probabilities, selective, config)
    group["models"] = {(challenger if m == "M1" else m): v for m, v in group["models"].items()}
    group["comparisons"] = {k.replace("M1_minus_", f"{challenger}_minus_"): v for k, v in group["comparisons"].items()}
    return group


def fmt_diff(entry: dict) -> str:
    if entry["difference"] is None or entry["ci95"] is None:
        return "n/a"
    lo, hi = entry["ci95"]
    return f"{entry['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]" + ("*" if lo > 0 or hi < 0 else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, metavar="MODEL=PATH",
                        help="trainer output directory, or a locked <MODEL>_seed<N>_validation.parquet")
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--resamples", type=int, help="override the locked bootstrap resample count")
    args = parser.parse_args()

    lock = json.loads(LOCK.read_text())
    config = dict(lock["metrics"])
    if args.resamples:
        config["bootstrap_resamples"] = args.resamples
    split = data.load_split()
    effects = data.load_gene_effect()
    train = data.subset(effects, split, "train").astype(np.float64)
    validation = data.subset(effects, split, "validation")
    probabilities = data.subset(data.load_dependency_probability(), split, "validation")
    selective_targets = data.load_selective_targets()

    runs, seeds = defaultdict(list), defaultdict(list)
    for item in args.run:
        model, _, directory = item.partition("=")
        if not directory or model in ("B0", "B0-L", "B1"):
            parser.error(f"bad --run {item!r}; use MODEL=DIR with a DeepDEP model ID")
        predictions, info = load_run(model, Path(directory), validation)
        runs[model].append(predictions.to_numpy())
        seeds[model].append(info)
    for model in (args.challenger, args.reference):
        if model not in runs:
            parser.error(f"no --run given for {model}")
    if len(runs[args.challenger]) != len(runs[args.reference]):
        parser.error("give the challenger and the reference the same number of seeds")
    fixed = baselines(train, validation)
    for model, frame in fixed.items():
        runs[model] = [frame.to_numpy()]

    y, p = validation.to_numpy(), probabilities.to_numpy()
    selective = validation.columns.isin(selective_targets)
    order = [*fixed, *sorted(set(runs) - set(fixed) - {args.reference, args.challenger}),
             args.reference, args.challenger]
    ordered = {m: runs[m] for m in order}
    print("Scoring overall", flush=True)
    overall = score(ordered, y, p, selective, config, args.challenger)

    normlrt = pd.read_parquet(data.ROOT / "selectivity" / "selectivity_train_seed189.parquet") \
        .loc[selective_targets, "normlrt"]
    quartile = pd.cut(normlrt, [-np.inf, *config["normlrt_quartiles"], np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
    quartiles = {}
    for name in quartile.cat.categories:
        print(f"Scoring NormLRT {name}", flush=True)
        genes = validation.columns.isin(quartile.index[quartile == name])
        sliced = {m: [run[:, genes] for run in r] for m, r in ordered.items()}
        quartiles[name] = score(sliced, y[:, genes], p[:, genes], selective[genes], config, args.challenger)

    out_dir = data.ROOT / "results" / "validation_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.challenger}_vs_{args.reference}"
    result = {"split": "validation", "post_hoc": True, "challenger": args.challenger, "reference": args.reference,
              "runs": {m: [str(Path(i.partition('=')[2])) for i in args.run if i.partition('=')[0] == m]
                       for m in seeds},
              "seeds": seeds, "metric_settings": config, "overall": overall, "selective_normlrt_quartile": quartiles}
    (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    table = pd.DataFrame({m: {k: ("n/a" if v is None else f"{v:.4f}") for k, v in overall["models"][m]["metrics"].items()}
                          for m in order}).T
    seed_sd = {m: overall["models"][m]["ap_seed_sd"] for m in order}
    table.insert(1, "ap_seed_sd", [("" if seed_sd[m] is None else f"{seed_sd[m]:.4f}") for m in order])
    diffs = pd.DataFrame({k: {metric: fmt_diff(v[metric]) for metric in METRICS}
                          for k, v in overall["comparisons"].items()}).T
    by_quartile = pd.DataFrame({q: {m: f"{g['models'][m]['metrics']['mean_per_line_ap']:.3f}" for m in order}
                                for q, g in quartiles.items()})
    by_quartile.loc[f"{args.challenger} − {args.reference}"] = [
        fmt_diff(g["comparisons"][f"{args.challenger}_minus_{args.reference}"]["mean_per_line_ap"])
        for g in quartiles.values()]
    epochs = pd.DataFrame([{"model": m, **s} for m in seeds for s in seeds[m]])
    text = (f"# Validation comparison: {args.challenger} vs {args.reference} (post hoc)\n\n"
            f"{overall['lines']} validation lines, {overall['selective_genes']} selective targets "
            f"({overall['selective_genes_excluded_from_correlation']} excluded from per-gene r), "
            f"{config['bootstrap_resamples']:,} paired bootstrap resamples over lines. DeepDEP metrics average "
            f"the seeds listed below.\n\n## Metrics\n\n{markdown_table(table, 'Model')}\n\n"
            f"## {args.challenger} minus each model [95% CI] (* excludes 0)\n\n{markdown_table(diffs, 'Comparison')}\n\n"
            f"## Mean per-line AP by training-NormLRT quartile\n\n{markdown_table(by_quartile, 'Model')}\n\n"
            f"## Runs\n\n{markdown_table(epochs.astype(str))}\n")
    (out_dir / f"{stem}.md").write_text(text)
    print(text)
    print(f"Wrote {out_dir / stem}.{{json,md}}")


if __name__ == "__main__":
    main()
