"""Fit the training means (B0 and B0-L) and save validation predictions."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import pandas as pd

from depsel import data
from depsel.evaluation import validation_metrics
from depsel.provenance import code_hashes, environment, sha256

MIN_LINEAGE_TRAIN_MODELS = 10


def main() -> None:
    split = data.load_split()
    effects = data.load_gene_effect()
    train = data.subset(effects, split, "train").astype(np.float64)
    validation = data.subset(effects, split, "validation")
    metadata = data.load_metadata()
    train_lineages = metadata.loc[train.index, "OncotreeLineage"]
    validation_lineages = metadata.loc[validation.index, "OncotreeLineage"]

    started = perf_counter()
    gene_mean = train.mean()
    if gene_mean.isna().any():
        raise ValueError("A target gene has no measured training effects")
    b0 = pd.DataFrame(
        np.broadcast_to(gene_mean.to_numpy(dtype=np.float32), validation.shape),
        index=validation.index,
        columns=train.columns,
    )
    b0_seconds = perf_counter() - started

    started = perf_counter()
    lineage_counts = train_lineages.value_counts()
    eligible_lineages = lineage_counts.index[lineage_counts >= MIN_LINEAGE_TRAIN_MODELS]
    lineage_means = train.groupby(train_lineages).mean().loc[eligible_lineages]
    b0l = lineage_means.reindex(validation_lineages.to_numpy()).set_axis(validation.index)
    b0l = b0l.fillna(gene_mean).astype(np.float32)
    b0l_seconds = perf_counter() - started

    probabilities = data.subset(data.load_dependency_probability(), split, "validation")
    selective = data.load_selective_targets()
    output = data.ROOT / "data" / "results" / "mean_baselines"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "split": "validation",
        "split_seed": data.DEFAULT_SEED,
        "training_models": len(train),
        "validation_models": len(validation),
        "targets": train.shape[1],
        "selective_targets": len(selective),
        "minimum_lineage_training_models": MIN_LINEAGE_TRAIN_MODELS,
        "models": {},
        "input_hashes": {
            str(path.relative_to(data.ROOT)): sha256(path)
            for path in (
                data.ROOT / "splits" / f"split_seed{data.DEFAULT_SEED}.csv",
                data.MODEL_INPUTS / "target_genes.csv",
                data.PROCESSED / "gene_effect_aligned.parquet",
                data.PROCESSED / "dependency_probability_aligned.parquet",
                data.PROCESSED / "model_metadata_aligned.parquet",
            )
        },
        "code_hashes": code_hashes(data.ROOT, [
            "scripts/run_mean_baselines.py", "src/depsel/data.py", "src/depsel/evaluation.py",
        ]),
        "environment": environment(),
    }
    for name, predictions, elapsed in (("B0", b0, b0_seconds), ("B0-L", b0l, b0l_seconds)):
        metrics = validation_metrics(predictions, validation, probabilities, selective)
        filename = f"{name}_validation.parquet"
        predictions.to_parquet(output / filename)
        report["models"][name] = {**metrics, "runtime_seconds": elapsed, "predictions": filename}
        print(f"{name}: {json.dumps(metrics)}")

    (output / "validation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote validation predictions and metrics to {output.relative_to(data.ROOT)}")


if __name__ == "__main__":
    main()
