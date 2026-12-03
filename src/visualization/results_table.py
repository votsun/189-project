"""Summarize the locked test evaluation (results/metrics.json) as tables.

Writes Markdown and CSV to results/tables/final/ and prints the Markdown:

1. overall.{md,csv}       every metric for every model; DeepDEP rows are the
                          mean over training seeds, AP also shows the seed SD
2. comparisons.{md,csv}   M1 minus each other model, with paired-bootstrap
                          95% CIs over test lines; * = CI excludes 0
3. strata.{md,csv}        mean per-line AP per model within each stratum
                          (lineage, model type, growth pattern, NormLRT
                          quartile), with the M1 - M0 difference and CI
4-5. wide_deep_{overall,comparisons}.{md,csv}
                          post hoc wide-and-deep models (W0/W1/WA1) next to
                          the locked models, and W1 minus each model, from
                          results/wide_deep_evaluation/metrics.json if present

and one figure, results/figures/ap_by_normlrt_quartile.png: mean per-line AP
across training-NormLRT quartiles of the selective targets for Elastic Net, the
published and improved (wide-and-deep) DeepDEP and the two mean baselines,
labelled for a general biology audience (table view: results/tables/selectivity/ap_by_selectivity.csv).

Usage:
    pixi run results-table
    pixi run python src/visualization/results_table.py --metrics path/to/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from style import (CATEGORICAL, GRID, METRICS, MODEL_COLORS, MODELS, NEUTRAL, POST_HOC_MODELS, RESULTS, SURFACE, TEXT,
                   TEXT_SECONDARY, apply_style, markdown_table)

STRATA = {
    "lineage": "Lineage",
    "model_type": "Model type",
    "growth_pattern": "Growth pattern",
    "selective_normlrt_quartile": "Selective-gene NormLRT quartile",
}


def fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_diff(entry: dict, digits: int = 4) -> str:
    d, ci = entry["difference"], entry["ci95"]
    if d is None or ci is None:
        return "n/a"
    star = "*" if (ci[0] > 0 or ci[1] < 0) else ""
    return f"{d:+.{digits}f} [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]{star}"


def overall_table(overall: dict, models: dict = MODELS) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw, shown = {}, {}
    for model_id, name in models.items():
        entry = overall["models"][model_id]
        metrics = entry["metrics"]
        raw[name] = {**{METRICS[k][0]: metrics[k] for k in METRICS}, "AP seed SD": entry["ap_seed_sd"],
                     "Seeds": len(entry["per_seed_ap"])}
        row = {}
        for key, (label, _) in METRICS.items():
            row[label] = fmt(metrics[key], 4 if "MSE" in label or "MAE" in label else 3)
        if entry["ap_seed_sd"] is not None:
            sd = entry["ap_seed_sd"]
            row[METRICS["mean_per_line_ap"][0]] += f" ± {sd:.3f}" if sd >= 0.0005 else f" ± {sd:.4f}"
        shown[name] = row
    shown = pd.DataFrame(shown).T
    shown.columns = [f"{c} {'↑' if METRICS[k][1] else '↓'}" for k, c in zip(METRICS, shown.columns)]
    return shown, pd.DataFrame(raw).T


def comparison_table(overall: dict, challenger: str = "M1", models: dict = MODELS) -> tuple[pd.DataFrame, pd.DataFrame]:
    shown, rows = {}, []
    order = {f"{challenger}_minus_{m}": i for i, m in enumerate(models)}
    for comparison, by_metric in sorted(overall["comparisons"].items(), key=lambda item: order[item[0]]):
        other = comparison.removeprefix(f"{challenger}_minus_")
        label = f"{challenger} − {other} ({models[other]})"
        shown[label] = {METRICS[k][0]: fmt_diff(by_metric[k]) for k in METRICS}
        for k in METRICS:
            e = by_metric[k]
            rows.append({"comparison": comparison, "metric": k, "difference": e["difference"],
                         "ci_low": None if e["ci95"] is None else e["ci95"][0],
                         "ci_high": None if e["ci95"] is None else e["ci95"][1]})
    return pd.DataFrame(shown).T, pd.DataFrame(rows)


def strata_table(groups: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    shown, rows = [], []
    for key, title in STRATA.items():
        for stratum, entry in groups[key].items():
            ap = {m: entry["models"][m]["metrics"]["mean_per_line_ap"] for m in MODELS}
            diff = entry["comparisons"]["M1_minus_M0"]["mean_per_line_ap"]
            best = max(ap, key=lambda m: ap[m])
            shown.append({"Grouping": title, "Stratum": stratum, "Test lines": entry["lines"],
                          "Selective genes": entry["selective_genes"],
                          **{m: fmt(v) for m, v in ap.items()}, "Best": best,
                          "M1 − M0 AP [95% CI]": fmt_diff(diff)})
            rows.append({"grouping": key, "stratum": stratum, "lines": entry["lines"],
                         "selective_genes": entry["selective_genes"], **{f"ap_{m}": v for m, v in ap.items()},
                         "m1_minus_m0": diff["difference"],
                         "m1_minus_m0_ci_low": None if diff["ci95"] is None else diff["ci95"][0],
                         "m1_minus_m0_ci_high": None if diff["ci95"] is None else diff["ci95"][1]})
    return pd.DataFrame(shown), pd.DataFrame(rows)


# The quartile figure is written for readers who know the biology but not this repo's model IDs.
STANDARD, EMPHASIS = "-", (0, (4, 2.5))  # line styles: standard loss, selectivity-aware loss
AUDIENCE_LINES = [  # (source, model ID, label for the line end or None, colour, line style)
    ("locked", "B1", "Elastic Net\n(linear model per gene)", MODEL_COLORS["B1"], STANDARD),
    ("wide", "W0", "DeepDEP, improved\n(this project)", CATEGORICAL[0], STANDARD),
    ("wide", "W1", None, CATEGORICAL[0], EMPHASIS),
    ("locked", "B0-L", "Average for the\ncancer type", NEUTRAL, STANDARD),
    ("locked", "M0", "DeepDEP,\nas published", MODEL_COLORS["M0"], STANDARD),
    ("locked", "M1", None, MODEL_COLORS["M0"], EMPHASIS),
    ("locked", "B0", "Average over\nall cell lines", NEUTRAL, (0, (1, 2.5))),
]
ROW_NAMES = {"B1": "Elastic Net", "W0": "DeepDEP improved, standard training",
             "W1": "DeepDEP improved, emphasizing selective genes (10x)", "B0-L": "Average for the cancer type",
             "M0": "DeepDEP as published, standard training",
             "M1": "DeepDEP as published, emphasizing selective genes (2x)", "B0": "Average over all cell lines"}
EFFECTS = [  # (source, comparison, label, colour) for the right panel
    ("locked", "M1_minus_M0", "DeepDEP, as published (2×)", MODEL_COLORS["M0"]),
    ("wide", "W1_minus_W0", "DeepDEP, improved (10×)", CATEGORICAL[0]),
]


def random_ranking_ap(quartiles: list[str], split_name: str = "test") -> list[float]:
    """Expected AP of a random ranking per NormLRT quartile: the mean share of a line's measured
    quartile genes that it depends on (probability > 0.5), over lines with at least one."""
    from depsel import data

    table = pd.read_parquet(data.ROOT / "selectivity" / "selectivity_train_seed189.parquet")
    selective = data.load_selective_targets()
    quartile = pd.qcut(table.loc[selective, "normlrt"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    prob = data.subset(data.load_dependency_probability(), data.load_split(), split_name)
    out = []
    for q in quartiles:
        p = prob[quartile.index[quartile == q]]
        positives, measured = (p > 0.5).sum(1), p.notna().sum(1)
        scored = positives > 0
        out.append(float((positives[scored] / measured[scored]).mean()))
    return out


def spread_labels(values: list[float], gap: float) -> list[float]:
    """Nudge label heights apart by at least `gap`, keeping their order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for prev, cur in zip(order, order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + gap)
    return placed


def quartile_figure(groups: dict, wide_groups: dict | None, path: Path, table: Path) -> None:
    """Left: AP across selectivity quartiles. Right: what emphasizing selective genes changes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_style()
    sources = {"locked": groups["selective_normlrt_quartile"]}
    if wide_groups is not None:
        sources["wide"] = wide_groups["selective_normlrt_quartile"]
    lines = [line for line in AUDIENCE_LINES if line[0] in sources]
    quartiles = list(sources["locked"])
    genes = [sources["locked"][q]["selective_genes"] for q in quartiles]
    x = list(range(len(quartiles)))
    ticks = [f"{q}\n{n} genes" for q, n in zip(quartiles, genes, strict=True)]
    fig = plt.figure(figsize=(13, 6.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[5, 1.1], width_ratios=[1.65, 1], hspace=0.07, wspace=0.42)
    ax, low = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[:, 1])

    rows, label_ends = {}, []
    for source, model_id, label, colour, style in lines:
        ap = [sources[source][q]["models"][model_id]["metrics"]["mean_per_line_ap"] for q in quartiles]
        rows[ROW_NAMES[model_id]] = ap
        emphasis = style == EMPHASIS
        ax.plot(x, ap, color=colour, linestyle=style, linewidth=2, marker="o" if not emphasis else "D",
                markersize=8 if not emphasis else 5, markeredgecolor=SURFACE, markeredgewidth=1.5,
                zorder=4 if emphasis else (3 if colour != NEUTRAL else 2))
        if label is not None:
            label_ends.append((label, ap[-1]))
    for (label, end), y in zip(label_ends, spread_labels([e for _, e in label_ends], 0.022), strict=True):
        ax.annotate(label, (x[-1], end), xytext=(x[-1] + 0.12, y), textcoords="data", va="center", fontsize=9,
                    color=TEXT, linespacing=1.0)
    # Broken axis: the random-ranking reference sits far below the models, in its own strip.
    chance = random_ranking_ap(quartiles)
    rows["Random ranking (expected AP)"] = chance
    low.plot(x, chance, color=NEUTRAL, linestyle=(0, (6, 2, 1, 2)), linewidth=1.5, marker="o", markersize=6,
             markeredgecolor=SURFACE, markeredgewidth=1.5)
    low.annotate("Random ranking", (x[-1], chance[-1]), xytext=(x[-1] + 0.12, chance[-1]), textcoords="data",
                 va="center", fontsize=9, color=TEXT)
    low.set_ylim(min(chance) - 0.03, max(chance) + 0.03)
    low.set_yticks([0.05, 0.10, 0.15])
    low.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_ylim(0.39, 0.67)
    for axis in (ax, low):
        axis.set_xlim(-0.25, len(x) - 1 + 0.95)
        axis.grid(axis="x", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    low.spines["top"].set_visible(False)
    low.spines["bottom"].set_bounds(0, len(x) - 1)
    marks = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=10, linestyle="none", color=GRID, mec=TEXT_SECONDARY,
                 mew=1, clip_on=False)
    ax.plot([0], [0], transform=ax.transAxes, **marks)
    low.plot([0], [1], transform=low.transAxes, **marks)
    low.set_xticks(x, ticks)
    low.set_xlabel("Selective dependency genes in four equal groups,\nfrom least selective (Q1) to most selective (Q4)",
                  linespacing=1.4)
    ax.set_ylabel("Ranking accuracy (average precision)")
    ax.set_title("A simple linear model predicts selective dependencies best,\n"
                 "and its lead grows as genes become more selective", fontsize=11.5)
    key = [Line2D([], [], color=TEXT_SECONDARY, linestyle=STANDARD, marker="o", markersize=6, markeredgecolor=SURFACE),
           Line2D([], [], color=TEXT_SECONDARY, linestyle=EMPHASIS, marker="D", markersize=4.5,
                  markeredgecolor=SURFACE)]
    ax.legend(key, ["standard training", "trained to emphasize selective genes"], loc="lower left", fontsize=8.5,
              handlelength=3, title="DeepDEP lines", title_fontsize=8.5, alignment="left")

    effects = [effect for effect in EFFECTS if effect[0] in sources]
    offsets = np.linspace(-0.09, 0.09, len(effects))
    right.axhline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
    effect_rows = {}
    for (source, comparison, label, colour), offset in zip(effects, offsets, strict=True):
        entries = [sources[source][q]["comparisons"][comparison]["mean_per_line_ap"] for q in quartiles]
        diff = np.array([e["difference"] for e in entries])
        low, high = np.array([e["ci95"][0] for e in entries]), np.array([e["ci95"][1] for e in entries])
        right.errorbar(np.array(x) + offset, diff, yerr=[diff - low, high - diff], color=colour, marker="o",
                       markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, linewidth=0, elinewidth=2,
                       capsize=0, zorder=3)
        right.annotate(label, (x[-1] + offset, diff[-1]), xytext=(12, 0), textcoords="offset points", va="center",
                       fontsize=9, color=TEXT)
        effect_rows[f"{label}: difference"] = diff
        effect_rows[f"{label}: 95% CI low"] = low
        effect_rows[f"{label}: 95% CI high"] = high
    right.set_xticks(x, quartiles)
    right.grid(axis="x", visible=False)
    right.set_xlim(-0.35, len(x) - 1 + 1.6)
    right.spines["bottom"].set_bounds(0, len(x) - 1)
    right.set_xlabel("Same gene groups (least to most selective)")
    right.set_ylabel("Change in ranking accuracy\n(emphasizing selective genes − standard)")
    right.set_title("Emphasizing selective genes during training\nchanges accuracy by less than 0.01", fontsize=11.5)
    if "wide" in sources:  # scale reference: Elastic Net's lead over the improved DeepDEP in the top quartile
        top = sources["wide"][quartiles[-1]]["models"]
        lead = top["B1"]["metrics"]["mean_per_line_ap"] - top["W0"]["metrics"]["mean_per_line_ap"]
        right.text(0.5, -0.115, f"For scale: in {quartiles[-1]}, Elastic Net leads the improved DeepDEP by {lead:.3f}",
                   transform=right.transAxes, ha="center", va="top", fontsize=8.5, color=TEXT_SECONDARY)
    right.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.3f}" if v else "0"))

    first, last = (sources["locked"][q]["models"] for q in (quartiles[0], quartiles[-1]))
    share = [m["B0"]["metrics"]["mean_per_line_ap"] / m["B1"]["metrics"]["mean_per_line_ap"] for m in (first, last)]
    fig.text(0.01, -0.2,
             "Why the lead grows: ranking the most selective genes depends more on telling cell lines apart. The "
             f"average over all cell lines reaches {share[0]:.0%} of Elastic Net's score in {quartiles[0]} but "
             f"{share[1]:.0%} in {quartiles[-1]},\nso per-line differences between models matter more there; "
             "Elastic Net's per-gene edge over the improved DeepDEP is similar in every group.\n"
             "For each of 192 held-out cancer cell lines, each model ranks the selective genes by predicted dependency. "
             "Average precision is high when the genes the line truly depends on\n"
             "(DepMap probability > 0.5) come first; each point averages it over all 192 lines. Selective = dependency "
             "concentrated in a subset of cell lines, measured on training lines only (NormLRT).\n"
             "Random ranking = the expected AP if genes were ordered at random: the share of a line's ranked genes it "
             "depends on. It falls with selectivity because each line depends on fewer of the most selective genes.\n"
             "DeepDEP values are averages over 5 training runs; the improved DeepDEP's two lines overlap almost exactly. "
             "Right: bars are 95% bootstrap intervals over cell lines; the emphasis was 2× weight\n"
             "on selective genes for the published model and 10× (chosen on validation) for the improved one. "
             "Table: results/tables/selectivity/ap_by_selectivity.csv.",
             color=TEXT_SECONDARY, fontsize=7.5, linespacing=1.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    frame = pd.DataFrame({**rows, **effect_rows}, index=quartiles).T
    frame.columns = [f"{q} ({n} genes)" for q, n in zip(quartiles, genes, strict=True)]
    frame.round(4).to_csv(table, index_label="series")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics", type=Path, default=RESULTS / "metrics.json")
    parser.add_argument("--wide-deep", type=Path, default=RESULTS / "wide_deep_evaluation" / "metrics.json",
                        help="post hoc wide-and-deep test metrics, added as Tables 4-5 if present")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "tables" / "final")
    parser.add_argument("--figure", type=Path, default=RESULTS / "figures" / "ap_by_normlrt_quartile.png")
    args = parser.parse_args()
    if not args.metrics.is_file():
        parser.error(f"{args.metrics} not found; run the final evaluation first (scripts/evaluate_final.py)")

    m = json.loads(args.metrics.read_text())
    overall = m["groups"]["overall"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    header = (f"Locked {m['split']} evaluation: {overall['lines']} lines, {overall['selective_genes']} selective "
              f"target genes, DeepDEP seeds {m['deepdep_seeds'][0]}–{m['deepdep_seeds'][-1]}, "
              f"{m['bootstrap_resamples']:,} paired bootstrap resamples over lines. "
              f"Evaluation commit {m['evaluation_commit'][:7]}.")
    sections = []

    shown, raw = overall_table(overall)
    raw.to_csv(args.out_dir / "overall.csv", index_label="model")
    sections.append(("Table 1. Test performance by model (↑ higher is better, ↓ lower is better)",
                     markdown_table(shown, "Model"),
                     f"Selective per-gene r excludes {overall['selective_genes_excluded_from_correlation']} "
                     "genes with fewer than 3 positive test lines; it is undefined for the per-gene mean "
                     "baseline, whose predictions are constant across lines."))

    shown, raw = comparison_table(overall)
    raw.to_csv(args.out_dir / "comparisons.csv", index=False)
    sections.append(("Table 2. Selectivity-aware Exp-DeepDEP (M1) minus each model: difference [95% CI]",
                     markdown_table(shown, "Comparison"),
                     f"Primary comparison: {m['primary']}. * = 95% CI excludes 0. For MSE/MAE a negative "
                     "difference favours M1."))

    shown, raw = strata_table(m["groups"])
    raw.to_csv(args.out_dir / "strata.csv", index=False)
    sections.append(("Table 3. Mean per-line AP by stratum",
                     markdown_table(shown),
                     "Columns B0…A1 are model IDs (see Table 1 order). Strata with fewer than 5 test lines "
                     "are not reported. Stratified results are exploratory."))

    names = ["overall", "comparisons", "strata"]
    w = json.loads(args.wide_deep.read_text()) if args.wide_deep.is_file() else None
    if w is not None:
        wide = w["groups"]["overall"]
        shown, raw = overall_table(wide, POST_HOC_MODELS)
        raw.to_csv(args.out_dir / "wide_deep_overall.csv", index_label="model")
        sections.append(("Table 4. Post hoc: wide-and-deep Exp-DeepDEP on the test split",
                         markdown_table(shown, "Model"),
                         f"Post hoc, reported alongside Tables 1–3: designed after the locked evaluation was opened "
                         f"(docs/deepdep_paper_issues.md §8). Lock committed before the test split "
                         f"was scored; selective weight {w['chosen_weight']}× chosen on validation. "
                         f"W rows are means over seeds {w['seeds'][0]}–{w['seeds'][-1]}; the other rows are the "
                         "locked predictions, rescored with the same bootstrap."))
        shown, raw = comparison_table(wide, "W1", POST_HOC_MODELS)
        raw.to_csv(args.out_dir / "wide_deep_comparisons.csv", index=False)
        sections.append(("Table 5. Post hoc: selectivity-aware wide-and-deep (W1) minus each model: difference [95% CI]",
                         markdown_table(shown, "Comparison"),
                         f"Primary post hoc comparison: {w['primary']}. W1 − WA1 tests whether any gain is specific "
                         "to selective genes. * = 95% CI excludes 0."))
        names += ["wide_deep_overall", "wide_deep_comparisons"]

    text = f"# Final test results\n\n{header}\n\n" + "\n\n".join(
        f"## {title}\n\n{table}\n\n{note}" for title, table, note in sections) + "\n"
    for name, (title, table, note) in zip(names, sections):
        (args.out_dir / f"{name}.md").write_text(f"## {title}\n\n{table}\n\n{note}\n")
    (args.out_dir / "results_tables.md").write_text(text)
    quartile_figure(m["groups"], None if w is None else w["groups"], args.figure, RESULTS / "tables" / "selectivity" / "ap_by_selectivity.csv")
    print(text)
    print(f"Wrote Markdown and CSV tables to {args.out_dir} and the figure to {args.figure}")


if __name__ == "__main__":
    main()
