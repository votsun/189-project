"""Freeze and score the wide-and-deep DeepDEP pipeline (W0/W1/WA1) on the committed split.

This is a post hoc evaluation. The architecture was designed after the locked
test evaluation (docs/final_evaluation.json, results/final_evaluation/) had been
opened (docs/deepdep_paper_issues.md §8). It follows the same rules as
scripts/evaluate_final.py:

  freeze    write docs/wide_deep_evaluation.json from the finished pipeline
            (scripts/run_wide_deep_pipeline.py). Records the sweep, every
            checkpoint hash, the input, code and baseline hashes and the metric
            settings. Requires --reporting, the decision about how the test result
            will be reported, made before the test split is opened:
              alongside  reported next to the locked results as a post hoc model
              replace    becomes the project's main DeepDEP result, with the
                         locked evaluation kept and reported as the
                         preregistered result it replaces
            Either way the test result is reported whatever it shows.
  validate  score validation from the working lock (64 bootstrap resamples), as a
            dry run before committing.
  test      score the test split once, from the committed lock only. It refuses to
            run if results/wide_deep_evaluation/ exists.

Nothing under results/final_evaluation/ or results/metrics.json is modified.
The locked B0, B0-L and B1 test predictions and the locked M0/M1 checkpoints'
test predictions are read from results/final_evaluation/ (hash-checked) for
context. The primary comparison is W1 minus W0 mean per-line AP, as M1 minus M0
was for the locked models.

    pixi run --locked -e training wide-deep-evaluate freeze --reporting alongside
    pixi run --locked -e training wide-deep-evaluate validate
    git add docs/wide_deep_evaluation.json && git commit   # then:
    pixi run --locked -e training wide-deep-evaluate test
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from depsel import data
from depsel.deepdep_wide import ExpressionSummary, WideDeepDEP
from depsel.final_metrics import score_strata
from depsel.provenance import code_hashes, sha256

ROOT = data.ROOT
LOCK = ROOT / "docs" / "wide_deep_evaluation.json"
ORIGINAL_LOCK = ROOT / "docs" / "final_evaluation.json"
PIPELINE = ROOT / "results" / "wide_deep"
LOCKED_RESULTS = ROOT / "results" / "final_evaluation"
NORM = ROOT / "selectivity" / "selectivity_train_seed189.parquet"
SEEDS = (189, 190, 191, 192, 193)
MODELS = ("W0", "W1", "WA1")
LOCKED_CONTEXT = ("B0", "B0-L", "B1", "M0", "M1")  # read from the locked test predictions
CODE = [
    "scripts/evaluate_wide_deep.py", "scripts/train_deepdep.py", "src/depsel/deepdep_wide.py",
    "src/depsel/final_metrics.py", "src/depsel/evaluation.py", "src/depsel/data.py",
]
# evaluate_group reports differences as "M1 minus others"; W1 stands in for M1 and the locked M1 is renamed.
INTERNAL = {"W1": "M1", "M1": "M1 (locked)", "M0": "M0 (locked)"}
EXTERNAL = {v: k for k, v in INTERNAL.items()}


def rel(path):
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def run_dir(model, seed, weight):
    folder = PIPELINE / model.lower()
    if model != "W0":
        folder /= f"weight{weight}"
    return folder / f"seed{seed}"


def source_hashes():
    paths = [NORM, ROOT / "splits/split_seed189.csv", data.MODEL_INPUTS / "target_genes.csv",
             data.MODEL_INPUTS / "fingerprint_cgp_targets.parquet"]
    paths += [data.PROCESSED / name for name in (
        "expression_deepdep6016.parquet", "gene_effect_aligned.parquet",
        "dependency_probability_aligned.parquet", "model_metadata_aligned.parquet")]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def locked_context_files():
    files = [LOCKED_RESULTS / f"{m}_test.parquet" for m in ("B0", "B0-L", "B1")]
    files += [LOCKED_RESULTS / f"{m}_seed{s}_test.parquet" for m in ("M0", "M1") for s in SEEDS]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def freeze(reporting):
    require(not LOCK.exists(), f"{rel(LOCK)} already exists; it is written once")
    sweep = read_json(PIPELINE / "sweep.json")
    weight = sweep["chosen_weight"]
    checkpoints = {}
    for model in MODELS:
        checkpoints[model] = {}
        for seed in SEEDS:
            folder = run_dir(model, seed, weight)
            report = read_json(folder / "validation_metrics.json")
            config = report["config"]
            require(config["model"] == model and config["seed"] == seed, f"{folder}: wrong model or seed")
            require(config.get("architecture") == "wide-deep", f"{folder}: not a wide-deep run")
            require(config.get("selective_weight", None) == (None if model == "W0" else weight),
                    f"{folder}: wrong selective weight")
            require(report["max_epochs"] == 100, f"{folder}: not run with the locked 100-epoch cap")
            checkpoints[model][str(seed)] = {
                "path": rel(folder / "best.pt"), "checkpoint_sha256": sha256(folder / "best.pt"),
                "best_epoch": report["best_epoch"], "epochs_completed": report["epochs_completed"],
                "trainer_code_hashes": config["code_hashes"], "validation": report["validation"],
                "wide_only_validation": report["wide_only_validation"],
            }
    manifest = {
        "post_hoc": True,
        "reporting": reporting,
        "note": ("Designed after the locked test evaluation was opened "
                 f"(evaluation commit {read_json(LOCKED_RESULTS / 'metrics.json')['evaluation_commit']}). "
                 "The test result is reported whatever it shows."),
        "test_split": "test", "split_seed": 189, "seeds": list(SEEDS), "sweep": sweep,
        "primary": "W1 minus W0 mean per-line AP",
        "metrics": read_json(ORIGINAL_LOCK)["metrics"],
        "input_hashes": source_hashes(), "locked_context_sha256": locked_context_files(),
        "evaluation_code_hashes": code_hashes(ROOT, CODE), "checkpoints": checkpoints,
    }
    LOCK.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {rel(LOCK)} (chosen weight {weight}×, reporting: {reporting}). "
          "Run `validate`, then commit the lock before `test`.")


def committed_lock():
    try:
        frozen = subprocess.check_output(["git", "show", f"HEAD:{rel(LOCK)}"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError("Commit docs/wide_deep_evaluation.json before opening the test split") from exc
    require(LOCK.read_bytes() == frozen, "The working lock differs from the committed lock")
    manifest = json.loads(frozen)
    require(code_hashes(ROOT, CODE) == manifest["evaluation_code_hashes"], "Evaluation code changed after the lock")
    return manifest, commit


def load_model(path, fingerprints):
    state = torch.load(path, map_location="cpu", weights_only=True)
    genes = fingerprints.shape[0]
    model = WideDeepDEP(fingerprints, np.zeros((genes, 50)), np.zeros(genes))
    model.load_state_dict(state["model"])
    summary = ExpressionSummary(**{k: v.numpy() for k, v in state["expression_summary"].items()})
    return model.eval(), summary


def locked_prediction(name, labels):
    frame = pd.read_parquet(LOCKED_RESULTS / name)
    require(set(frame.index) == set(labels.index) and set(frame.columns) == set(labels.columns),
            f"{name} does not cover the test lines and targets")
    return frame.loc[labels.index, labels.columns]


def relabel(groups):
    """Undo the internal names used to make W1 the challenger in evaluate_group."""
    if isinstance(groups, dict):
        out = {}
        for key, value in groups.items():
            if key in EXTERNAL:
                key = EXTERNAL[key]
            elif key.startswith("M1_minus_"):
                other = key.removeprefix("M1_minus_")
                key = f"W1_minus_{EXTERNAL.get(other, other)}"
            out[key] = relabel(value)
        return out
    return groups


def evaluate(validation_only):
    destination = PIPELINE.parent / ("wide_deep_evaluation_validation" if validation_only else "wide_deep_evaluation")
    require(not destination.exists(), f"Evaluation already exists in {rel(destination)}")
    manifest, commit = (read_json(LOCK), None) if validation_only else committed_lock()
    split_name = "validation" if validation_only else manifest["test_split"]
    require(manifest["input_hashes"] == source_hashes(), "Evaluation inputs changed after the lock")
    for model in MODELS:  # verify every checkpoint before reading held-out outcomes
        for seed in SEEDS:
            record = manifest["checkpoints"][model][str(seed)]
            require(sha256(ROOT / record["path"]) == record["checkpoint_sha256"], f"Wrong checkpoint: {model} {seed}")

    split = data.load_split()
    y = data.subset(data.load_gene_effect(), split, split_name)
    p = data.subset(data.load_dependency_probability(), split, split_name)
    metadata = data.load_metadata()
    predictions = {}
    if not validation_only:  # locked baselines and locked DeepDEP, for context (test only)
        for name, digest in manifest["locked_context_sha256"].items():
            require(sha256(ROOT / name) == digest, f"Locked prediction changed: {name}")
        for model in ("B0", "B0-L", "B1"):
            predictions[model] = [locked_prediction(f"{model}_test.parquet", y)]
        for model in ("M0", "M1"):
            predictions[INTERNAL[model]] = [locked_prediction(f"{model}_seed{s}_test.parquet", y) for s in SEEDS]
    fingerprints = torch.from_numpy(data.load_fingerprints().loc[y.columns].to_numpy(dtype=np.float32))
    expression = data.load_expression("deepdep").loc[y.index].to_numpy(dtype=np.float64)
    genes = torch.arange(len(y.columns))
    for model_id in MODELS:
        runs = []
        for seed in SEEDS:
            model, summary = load_model(ROOT / manifest["checkpoints"][model_id][str(seed)]["path"], fingerprints)
            x = torch.from_numpy(summary.transform(expression).astype(np.float32))
            runs.append(pd.DataFrame(model.predict_matrix(x, genes).numpy(), index=y.index, columns=y.columns))
        predictions[INTERNAL.get(model_id, model_id)] = runs

    config = dict(manifest["metrics"])
    if validation_only:
        config["bootstrap_resamples"] = 64
    normlrt = pd.read_parquet(NORM).loc[data.load_selective_targets(), "normlrt"]
    with threadpool_limits(limits=4, user_api="blas"):
        groups = relabel(score_strata(predictions, y, p, metadata.loc[y.index], normlrt, config))
    report = {
        "split": split_name, "post_hoc": True, "reporting": manifest["reporting"], "evaluation_commit": commit,
        "lock_sha256": sha256(LOCK), "seeds": list(SEEDS), "chosen_weight": manifest["sweep"]["chosen_weight"],
        "bootstrap_resamples": config["bootstrap_resamples"], "primary": manifest["primary"], "groups": groups,
    }
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "report"
        out.mkdir()
        for internal, runs in predictions.items():
            model_id = EXTERNAL.get(internal, internal)
            if model_id in MODELS:
                for seed, values in zip(SEEDS, runs, strict=True):
                    values.to_parquet(out / f"{model_id}_seed{seed}_{split_name}.parquet")
        (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        out.rename(destination)
    primary = groups["overall"]["comparisons"]["W1_minus_W0"]["mean_per_line_ap"]
    print(f"Saved {split_name} predictions and metrics to {rel(destination)}")
    print(f"Primary comparison (W1 minus W0 AP): {primary}")
    if not validation_only:
        b1 = groups["overall"]["comparisons"]["W1_minus_B1"]["mean_per_line_ap"]
        print(f"W1 minus Elastic Net (B1) AP: {b1}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("freeze", "validate", "test"))
    parser.add_argument("--reporting", choices=("alongside", "replace"),
                        help="required with freeze: how the test result will be reported, decided now")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "freeze":
        if args.reporting is None:
            parser.error("freeze needs --reporting alongside|replace, decided before the test split is opened")
        freeze(args.reporting)
    else:
        evaluate(validation_only=args.action == "validate")


if __name__ == "__main__":
    main()
