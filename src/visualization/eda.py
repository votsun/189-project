"""Exploratory figures for the cohort, targets and selectivity.

Every figure that uses gene-effect or dependency values reads **training lines
only** (split seed 189), so exploration cannot inform choices about the locked
test comparison. Cohort counts use metadata for all splits.

Writes PNGs and matching CSVs (the table view of each figure) to
results/figures/eda/:

1. cohort_by_lineage        models per lineage, by split
2. example_gene_effects     gene-effect distributions for example genes
3. selectivity_landscape    NormLRT vs fraction of training lines dependent,
                            with the locked selection thresholds
4. positives_per_line       dependent selective targets per training line
                            (what the per-line AP metric ranks against)

    pixi run eda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depsel import data  # noqa: E402
from depsel.selectivity import SELECTION_CRITERIA  # noqa: E402
from style import (CATEGORICAL, NEUTRAL, RESULTS, SPLIT_COLORS, TEXT, TEXT_SECONDARY,  # noqa: E402
                   apply_style)

EXAMPLES = {  # symbol -> why it is shown
    "SOX10": "selective (melanoma lineage factor)",
    "KRAS": "selective (oncogene, majority dependent)",
    "ESR1": "selective (rare: ER+ breast)",
    "RPL3": "common essential (not selective)",
    "TP53": "skewed toward growth (not selective)",
    "GAPDH": "non-selective target",
}


def column_for(symbol: str, columns) -> str:
    match = [c for c in columns if c.split(" (")[0] == symbol]
    if not match:
        raise KeyError(symbol)
    return match[0]


def cohort_by_lineage(split: pd.Series, out: Path) -> None:
    meta = data.load_metadata()
    frame = pd.crosstab(meta["OncotreeLineage"], split.reindex(meta.index))
    frame = frame.reindex(columns=["train", "validation", "test", "excluded"], fill_value=0)
    frame = frame.loc[frame.sum(axis=1).sort_values().index]
    frame.to_csv(out / "cohort_by_lineage.csv")

    fig, ax = plt.subplots(figsize=(8, 8.5))
    left = np.zeros(len(frame))
    for name in ["train", "validation", "test"]:
        ax.barh(frame.index, frame[name], left=left, color=SPLIT_COLORS[name], height=0.72,
                edgecolor="white", linewidth=2, label=name.capitalize())
        left += frame[name].to_numpy()
    excluded = frame["excluded"]
    some = excluded > 0  # draw only real exclusions, so other rows get no empty outline
    ax.barh(frame.index[some], excluded[some], left=left[some.to_numpy()], color="white", edgecolor=NEUTRAL,
            hatch="////", height=0.72, linewidth=0.8, label="Excluded (non-cancerous)")
    for y, (total, dropped) in enumerate(zip(frame.sum(axis=1), excluded, strict=True)):
        label = f"{total} ({total - dropped} kept)" if dropped else str(total)
        ax.text(total + 2, y, label, va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel("Models")
    ax.set_title("Models per lineage, by split")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    counts = split.value_counts()
    train_only = frame.index[(frame["train"] > 0) & (frame[["validation", "test"]].sum(axis=1) == 0)]
    fig.text(0.01, -0.01, f"Train {counts['train']}, validation {counts['validation']}, test {counts['test']}, "
             f"excluded {counts['excluded']}. Training-only lineages: {', '.join(train_only)}.",
             color=TEXT_SECONDARY, fontsize=8)
    fig.savefig(out / "cohort_by_lineage.png")
    plt.close(fig)


def example_gene_effects(split: pd.Series, out: Path) -> None:
    effects = data.subset(data.load_gene_effect(targets_only=False), split, "train")
    probability = data.subset(data.load_dependency_probability(targets_only=False), split, "train")
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    bins = np.linspace(-3, 1.5, 46)
    for ax, (symbol, why) in zip(axes.ravel(), EXAMPLES.items()):
        col = column_for(symbol, effects.columns)
        values = effects[col].dropna()
        dependent = (probability[col] > 0.5).sum()
        ax.hist(values.clip(bins[0], bins[-1]), bins=bins, color=CATEGORICAL[0], edgecolor="white", linewidth=0.6)
        ax.axvline(0, color=NEUTRAL, linewidth=1)
        ax.axvline(-1, color=NEUTRAL, linewidth=1, linestyle="--")
        ax.set_title(symbol, fontsize=11)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # headroom for the annotation
        ax.text(0.02, 0.97, f"{why}\n{dependent}/{len(values)} lines dependent", transform=ax.transAxes,
                va="top", fontsize=8, color=TEXT_SECONDARY)
        rows.append({"gene": symbol, "description": why, "lines": len(values), "dependent_lines": int(dependent),
                     "mean": values.mean(), "sd": values.std(), "min": values.min(), "max": values.max()})
    for ax in axes[1]:
        ax.set_xlabel("Chronos gene effect")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training lines")
    fig.suptitle("Gene-effect distributions across training lines (0 = no effect, −1 = typical essential gene; values clipped to [−3, 1.5])",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "example_gene_effects.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "example_gene_effects.csv", index=False)


def selectivity_landscape(out: Path) -> None:
    table = pd.read_parquet(data.ROOT / "selectivity" / "selectivity_train_seed189.parquet")
    targets = data.load_target_genes()
    table = table.dropna(subset=["normlrt", "frac_dependent_train"])
    selective = table.index.isin(targets.index[targets["selective"]])
    table.assign(selective_target=selective).to_csv(out / "selectivity_landscape.csv", index_label="gene")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = table["normlrt"].clip(lower=1)
    ax.scatter(table.loc[~selective, "frac_dependent_train"], y[~selective], s=4, color=NEUTRAL, alpha=0.35,
               linewidths=0, label=f"Other genes ({(~selective).sum():,})")
    ax.scatter(table.loc[selective, "frac_dependent_train"], y[selective], s=6, color=CATEGORICAL[1], alpha=0.8,
               linewidths=0, label=f"Selective targets ({selective.sum():,})")
    ax.axhline(SELECTION_CRITERIA["min_normlrt"], color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.axvline(SELECTION_CRITERIA["max_frac_dependent"], color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(0.005, SELECTION_CRITERIA["min_normlrt"] * 1.08, "NormLRT ≥ 100", fontsize=8, color=TEXT_SECONDARY)
    ax.text(SELECTION_CRITERIA["max_frac_dependent"] - 0.01, 1500, "≤ 90% dependent", fontsize=8,
            color=TEXT_SECONDARY, ha="right")
    offsets = {"SOX10": (6, 2), "KRAS": (6, 4), "ESR1": (8, 10), "RPL3": (-30, 6), "TP53": (8, -12)}
    for symbol, offset in offsets.items():
        col = column_for(symbol, table.index)
        point = (table.loc[col, "frac_dependent_train"], y[col])
        ax.scatter(*point, s=28, facecolors="none", edgecolors=TEXT, linewidths=1)
        ax.annotate(symbol, point, xytext=offset, textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_yscale("log")
    ax.set_xlabel("Fraction of training lines dependent (probability > 0.5)")
    ax.set_ylabel("NormLRT (training lines, log scale)")
    ax.set_title("Which genes count as selective")
    ax.legend(loc="lower right", markerscale=3)
    fig.text(0.01, -0.02, "Selective also requires α < 0 and ≥ 9 dependent training lines; selective genes without "
             "a CGP fingerprint are not targets.", color=TEXT_SECONDARY, fontsize=8)
    fig.savefig(out / "selectivity_landscape.png")
    plt.close(fig)


def positives_per_line(split: pd.Series, out: Path) -> None:
    selective = data.load_selective_targets()
    probability = data.subset(data.load_dependency_probability(), split, "train")[selective]
    positives = (probability > 0.5).sum(axis=1)
    lineage = data.load_metadata().loc[positives.index, "OncotreeLineage"]
    frame = pd.DataFrame({"positives": positives, "fraction": positives / probability.notna().sum(axis=1),
                          "lineage": lineage})
    frame.to_csv(out / "positives_per_line.csv", index_label="ModelID")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(positives, bins=40, color=CATEGORICAL[0], edgecolor="white", linewidth=0.6)
    median = positives.median()
    ax.axvline(median, color=TEXT, linewidth=1.5)
    ax.text(median + 3, ax.get_ylim()[1] * 0.92, f"median {median:.0f} of {len(selective):,} "
            f"({median / len(selective):.0%})", fontsize=9, color=TEXT)
    ax.set_xlabel("Dependent selective targets per training line")
    ax.set_ylabel("Training lines")
    ax.set_title("Positives available to the per-line AP metric")
    fig.savefig(out / "positives_per_line.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "figures" / "eda")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    split = data.load_split()
    cohort_by_lineage(split, args.out_dir)
    example_gene_effects(split, args.out_dir)
    selectivity_landscape(args.out_dir)
    positives_per_line(split, args.out_dir)
    print(f"Wrote EDA figures and tables to {args.out_dir}")


if __name__ == "__main__":
    main()
