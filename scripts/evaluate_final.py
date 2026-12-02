"""Verify, freeze, and score the saved DepMap models on the committed split."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from depsel import data
from depsel.deepdep import ExpressionDeepDEP
from depsel.elastic_net import FeatureScaling
from depsel.evaluation import validation_metrics
from depsel.final_metrics import score_strata
from depsel.provenance import code_hashes, sha256

ROOT = data.ROOT
LOCK = ROOT / "docs/final_evaluation.json"
LOCATION_RECORD = ROOT / "docs/final_evaluation_location.json"
RESULTS = ROOT / "results"
FINAL_RESULTS = RESULTS / "final_evaluation"
ENCODER = ROOT / "data/external/deepdep_tcga_expression_encoder.npz"
NORM = ROOT / "selectivity/selectivity_train_seed189.parquet"
SEEDS = (189, 190, 191, 192, 193)
DEEP_MODELS = ("M0", "M1", "A1")
PAIRED_ARCHIVE = ROOT / "deepdep-seeds-190-193.zip"
CONTROL_ARCHIVE = ROOT / "deepdep-random-control.zip"
ELASTIC = RESULTS / "elastic_net/B1_model.npz"
CODE = [
    "scripts/evaluate_final.py", "src/depsel/final_metrics.py", "src/depsel/data.py",
    "src/depsel/evaluation.py", "src/depsel/deepdep.py", "src/depsel/elastic_net.py",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def one_file(folder, glob):
    paths = list(folder.glob(glob))
    require(len(paths) == 1, f"Expected one {glob} in {folder}, found {len(paths)}")
    return paths[0]


def artifact(model, seed, filename, seed189_dir):
    if seed == 189 and model == "M0":
        return (seed189_dir / filename).read_bytes()
    if seed == 189 and model == "M1":
        path = Path(filename)
        return one_file(seed189_dir / "2x", f"{path.stem}*{path.suffix}").read_bytes()

    archive = CONTROL_ARCHIVE if model == "A1" else PAIRED_ARCHIVE
    folder = f"deepdep_{model.lower()}"
    if model != "M0":
        folder += "/weight2"
    # The locked Colab archives retain their original internal paths.
    with ZipFile(archive) as zipped:
        return zipped.read(f"data/results/{folder}/seed{seed}/{filename}")


def normlrt_scores():
    scores = pd.read_parquet(NORM).loc[data.load_selective_targets(), "normlrt"]
    require(np.isfinite(scores.to_numpy()).all(), "Selective targets lack finite training NormLRT scores")
    return scores


def source_hashes():
    paths = [
        ENCODER, NORM, ROOT / "splits/split_seed189.csv",
        data.MODEL_INPUTS / "target_genes.csv", data.MODEL_INPUTS / "fingerprint_cgp_targets.parquet",
    ]
    paths.extend(data.PROCESSED / name for name in (
        "expression_aligned.parquet", "expression_deepdep6016.parquet", "gene_effect_aligned.parquet",
        "dependency_probability_aligned.parquet", "model_metadata_aligned.parquet",
    ))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def compare_scores(reported, measured):
    for key, value in measured.items():
        np.testing.assert_allclose(value, reported[key], rtol=1e-6, atol=1e-8, err_msg=key)


def deep_predict(model, expr, fingerprints, labels):
    scores = model.predict_matrix(expr, fingerprints).numpy()
    return pd.DataFrame(scores, index=labels.index, columns=labels.columns)


def deep_inputs(labels):
    x = data.load_expression("deepdep").loc[labels.index].to_numpy(dtype=np.float32)
    fp = data.load_fingerprints().loc[labels.columns].to_numpy(dtype=np.float32)
    model = ExpressionDeepDEP(ENCODER).eval()
    return model, torch.from_numpy(x), torch.from_numpy(fp)


def baseline_predictions(split, effects, labels, metadata):
    train = data.subset(effects, split, "train").astype(np.float64)
    gene_means = train.mean()
    means = np.broadcast_to(gene_means.to_numpy(dtype=np.float32), labels.shape)
    lineage = metadata.loc[train.index, "OncotreeLineage"]
    counts = lineage.value_counts()
    within = train.groupby(lineage).mean().loc[counts.index[counts >= 10]]
    lineages_eval = metadata.loc[labels.index, "OncotreeLineage"]
    line_means = within.reindex(lineages_eval.to_numpy()).set_axis(labels.index).fillna(gene_means).astype(np.float32)

    with np.load(ELASTIC, allow_pickle=False) as model:
        require(np.array_equal(model["target_names"], labels.columns), "Elastic Net target ordering changed")
        raw = data.load_expression().loc[labels.index]
        scaling = FeatureScaling(pd.Index(model["feature_names"]), model["mean"], model["scale"])
        elastic = scaling.transform(raw) @ model["coefficients"] + model["intercepts"]
    return {
        "B0": [pd.DataFrame(means, index=labels.index, columns=labels.columns)],
        "B0-L": [line_means],
        "B1": [pd.DataFrame(elastic, index=labels.index, columns=labels.columns)],
    }


def freeze(seed189_dir):
    require(not LOCK.exists(), f"{LOCK} already exists")
    input_hashes = source_hashes()
    code = code_hashes(ROOT, CODE)
    split = data.load_split()
    effects = data.load_gene_effect()
    y = data.subset(effects, split, "validation")
    p = data.subset(data.load_dependency_probability(), split, "validation")
    s = data.load_selective_targets()
    baselines = baseline_predictions(split, effects, y, data.load_metadata())
    mean_report = read_json(RESULTS / "mean_baselines/validation_metrics.json")
    b1_report = read_json(RESULTS / "elastic_net/validation_metrics.json")
    require(b1_report["split"] == "validation" and b1_report["model"] == "B1", "Unexpected Elastic Net report")
    for name, digest in b1_report["input_hashes"].items():
        require(input_hashes.get(name) == digest, f"Unexpected Elastic Net source: {name}")
    for model_id, runs in baselines.items():
        measured = validation_metrics(runs[0], y, p, s)
        previous = b1_report["validation"] if model_id == "B1" else mean_report["models"][model_id]
        compare_scores(previous, measured)

    model, x, fp = deep_inputs(y)
    rng = np.random.default_rng(2026)
    control = y.columns[np.sort(rng.choice(len(y.columns), size=len(s), replace=False))].tolist()
    deepdep = {}
    for model_id in DEEP_MODELS:
        deepdep[model_id] = {}
        for seed in SEEDS:
            report = json.loads(artifact(model_id, seed, "validation_metrics.json", seed189_dir))
            config = report["config"]
            label = f"{model_id} seed {seed}"
            require(report["split"] == "validation" and config["model"] == model_id and config["seed"] == seed, label)
            weight = config.get("selective_weight", 1)
            require(weight == (1 if model_id == "M0" else 2), f"{label}: unexpected weight {weight}")
            require([config[k] for k in ("split_seed", "batch_size", "patience", "learning_rate")] == [189, 500, 3, .001], label)
            require(report["max_epochs"] == 100, f"{label}: epoch budget differs")
            if model_id == "A1":
                require(config["random_gene_seed"] == 2026 and config["weighted_targets"] == control, f"{label}: different control draw")
            for name, digest in config["input_hashes"].items():
                require(input_hashes.get(name) == digest, f"{label}: wrong data {name}")
            for name, digest in config["code_hashes"].items():
                if name != "scripts/train_deepdep.py":
                    require(code.get(name) == digest, f"{label}: wrong shared code {name}")
            best = min(report["history"], key=lambda row: row["validation"]["masked_mse"])["epoch"]
            payload = artifact(model_id, seed, "best.pt", seed189_dir)
            checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            require(checkpoint["config"] == config and checkpoint["epoch"] == best == report["best_epoch"], label)
            model.load_state_dict(checkpoint["model"])
            predictions = pd.read_parquet(BytesIO(artifact(model_id, seed, f"{model_id}_validation.parquet", seed189_dir)))
            compare_scores(report["validation"], validation_metrics(predictions, y, p, s))
            np.testing.assert_allclose(deep_predict(model, x, fp, y), predictions, rtol=1e-4, atol=1e-4, err_msg=label)
            deepdep[model_id][str(seed)] = {
                "checkpoint_sha256": hashlib.sha256(payload).hexdigest(), "best_epoch": best,
                "trainer_sha256": config["code_hashes"]["scripts/train_deepdep.py"],
                "validation": report["validation"],
            }
            print(f"Verified {label} and its validation predictions", flush=True)

    sweep = {"2": deepdep["M1"]["189"]["validation"]["mean_per_line_ap"]}
    for weight in (5, 10):
        other = read_json(one_file(seed189_dir / f"{weight}x", "validation_metrics*.json"))
        require(other["split"] == "validation" and other["config"]["seed"] == 189 and
                other["config"]["selective_weight"] == weight, f"Wrong {weight}× validation report")
        require(other["config"]["input_hashes"] == json.loads(artifact("M1", 189, "validation_metrics.json", seed189_dir))["config"]["input_hashes"],
                f"Wrong {weight}× inputs")
        sweep[str(weight)] = other["validation"]["mean_per_line_ap"]
    require(max(sweep, key=sweep.get) == "2", "Validation sweep does not support the 2× model choice")
    manifest = {
        "split_seed": 189, "test_split": "test", "deepdep_seeds": SEEDS, "deepdep_weight": 2,
        "weight_sweep_validation_ap_seed189": sweep, "random_gene_seed": 2026, "random_weighted_targets": len(control),
        "deepdep_settings": {"batch_size": 500, "learning_rate": .001, "patience": 3, "max_epochs": 100},
        "metrics": {
            "positive_probability": .5, "precision_k": 20, "minimum_gene_positives": 3,
            "minimum_stratum_lines": 5, "normlrt_quartiles": normlrt_scores().quantile([.25, .5, .75]).tolist(),
            "bootstrap_resamples": 10000, "bootstrap_seed": 189,
        },
        "input_hashes": input_hashes, "evaluation_code_hashes": code,
        "baseline_artifact_sha256": sha256(ELASTIC),
        "archive_sha256": {p.name: sha256(p) for p in (PAIRED_ARCHIVE, CONTROL_ARCHIVE)},
        "deepdep_checkpoints": deepdep,
    }
    LOCK.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Saved the validation-only lock: {LOCK.relative_to(ROOT)}")


def committed_lock():
    try:
        frozen = subprocess.check_output(["git", "show", f"HEAD:{LOCK.relative_to(ROOT)}"], cwd=ROOT, stderr=subprocess.DEVNULL)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError("Commit the final evaluation lock before opening the test split") from exc
    require(LOCK.read_bytes() == frozen, "The working evaluation lock differs from the committed lock")
    manifest = json.loads(frozen)
    locked_code = manifest["evaluation_code_hashes"]
    current_code = code_hashes(ROOT, CODE)
    if current_code != locked_code:
        # Keep the historical lock intact and allow only the committed path update.
        try:
            record = json.loads(subprocess.check_output(
                ["git", "show", f"HEAD:{LOCATION_RECORD.relative_to(ROOT)}"], cwd=ROOT, stderr=subprocess.DEVNULL,
            ))
        except subprocess.CalledProcessError as exc:
            raise ValueError("The evaluation code differs from the lock; commit the location record first") from exc
        require(record["evaluation_lock_sha256"] == hashlib.sha256(frozen).hexdigest(), "Wrong evaluation location record")
        require(record["output_path"] == str(FINAL_RESULTS.relative_to(ROOT)), "Wrong final evaluation path")
        allowed_code = {**locked_code, "scripts/evaluate_final.py": record["evaluator_sha256"]}
        require(current_code == allowed_code, "The evaluation code differs from the lock and location record")
    return manifest, commit


def evaluate(seed189_dir, validation_only):
    destination = RESULTS / "final_evaluation_validation" if validation_only else FINAL_RESULTS
    require(not destination.exists(), f"Evaluation already exists in {destination}")
    if not validation_only:
        legacy = ROOT / "data/results/final_evaluation"
        require(not legacy.exists(), f"Evaluation already exists in {legacy}")
    manifest, commit = (read_json(LOCK), None) if validation_only else committed_lock()
    split_name = "validation" if validation_only else manifest["test_split"]
    require(manifest["input_hashes"] == source_hashes(), "Evaluation inputs changed after the lock")
    require(manifest["baseline_artifact_sha256"] == sha256(ELASTIC), "Elastic Net model changed after the lock")
    for archive in (PAIRED_ARCHIVE, CONTROL_ARCHIVE):
        require(manifest["archive_sha256"][archive.name] == sha256(archive), f"{archive.name} changed after the lock")
    # Verify all checkpoints before accessing held-out outcomes.
    for model_id in DEEP_MODELS:
        for seed in SEEDS:
            record = manifest["deepdep_checkpoints"][model_id][str(seed)]
            payload = artifact(model_id, seed, "best.pt", seed189_dir)
            require(hashlib.sha256(payload).hexdigest() == record["checkpoint_sha256"], f"Wrong checkpoint: {model_id} {seed}")

    split = data.load_split()
    effects = data.load_gene_effect()
    y = data.subset(effects, split, split_name)
    metadata = data.load_metadata()
    p = data.subset(data.load_dependency_probability(), split, split_name)
    predictions = baseline_predictions(split, effects, y, metadata)
    model, x, fp = deep_inputs(y)
    for model_id in DEEP_MODELS:
        predictions[model_id] = []
        for seed in SEEDS:
            payload = artifact(model_id, seed, "best.pt", seed189_dir)
            checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
            predictions[model_id].append(deep_predict(model, x, fp, y))

    config = dict(manifest["metrics"])
    if validation_only:
        config["bootstrap_resamples"] = 64
    with threadpool_limits(limits=4, user_api="blas"):
        groups = score_strata(predictions, y, p, metadata.loc[y.index], normlrt_scores(), config)
    report = {
        "split": split_name, "evaluation_commit": commit, "lock_sha256": sha256(LOCK),
        "deepdep_seeds": list(SEEDS), "bootstrap_resamples": config["bootstrap_resamples"],
        "primary": "M1 minus M0 mean per-line AP", "groups": groups,
    }
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "report"
        out.mkdir()
        for model_id, runs in predictions.items():
            names = [f"{model_id}_seed{seed}" for seed in SEEDS] if model_id in DEEP_MODELS else [model_id]
            for name, values in zip(names, runs, strict=True):
                values.to_parquet(out / f"{name}_{split_name}.parquet")
        (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        out.rename(destination)
    primary = groups["overall"]["comparisons"]["M1_minus_M0"]["mean_per_line_ap"]
    print(f"Saved {split_name} predictions and metrics to {destination.relative_to(ROOT)}")
    print(f"Primary comparison: {primary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "validate", "test"))
    parser.add_argument("--seed189-dir", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "freeze":
        freeze(args.seed189_dir)
    else:
        evaluate(args.seed189_dir, validation_only=args.action == "validate")


if __name__ == "__main__":
    main()
