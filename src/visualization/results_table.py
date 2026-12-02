"""Summarize the locked test evaluation (results/metrics.json) as tables.

Writes Markdown and CSV to results/tables/ and prints the Markdown:

1. overall.{md,csv}       every metric for every model; DeepDEP rows are the
                          mean over training seeds, AP also shows the seed SD
2. comparisons.{md,csv}   M1 minus each other model, with paired-bootstrap
                          95% CIs over test lines; * = CI excludes 0
3. strata.{md,csv}        mean per-line AP per model within each stratum
                          (lineage, model type, growth pattern, NormLRT
                          quartile), with the M1 - M0 difference and CI

and one figure, results/figures/ap_by_normlrt_quartile.png: mean per-line AP
for each model within each training-NormLRT quartile of the selective targets
(its table view is strata.csv).

Usage:
    pixi run results-table
    pixi run python src/visualization/results_table.py --metrics path/to/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from style import (METRICS, MODEL_COLORS, MODELS, RESULTS, TEXT, TEXT_SECONDARY, apply_style,
                   markdown_table)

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


def overall_table(overall: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw, shown = {}, {}
    for model_id, name in MODELS.items():
        entry = overall["models"][model_id]
        metrics = entry["metrics"]
        raw[name] = {**{METRICS[k][0]: metrics[k] for k in METRICS}, "AP seed SD": entry["ap_seed_sd"],
                     "Seeds": len(entry["per_seed_ap"])}
        row = {}
        for key, (label, _) in METRICS.items():
            row[label] = fmt(metrics[key], 4 if "MSE" in label or "MAE" in label else 3)
        if entry["ap_seed_sd"] is not None:
            row[METRICS["mean_per_line_ap"][0]] += f" ± {entry['ap_seed_sd']:.3f}"
        shown[name] = row
    shown = pd.DataFrame(shown).T
    shown.columns = [f"{c} {'↑' if METRICS[k][1] else '↓'}" for k, c in zip(METRICS, shown.columns)]
    return shown, pd.DataFrame(raw).T


def comparison_table(overall: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    shown, rows = {}, []
    for comparison, by_metric in overall["comparisons"].items():
        other = comparison.removeprefix("M1_minus_")
        label = f"M1 − {other} ({MODELS[other]})"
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


def quartile_figure(groups: dict, path: Path) -> None:
    """Dot plot: AP per model across NormLRT quartiles (one line per model)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_style()
    quartiles = groups["selective_normlrt_quartile"]
    labels = list(quartiles)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(labels))
    for model_id, name in MODELS.items():
        ap = [quartiles[q]["models"][model_id]["metrics"]["mean_per_line_ap"] for q in labels]
        ax.plot(x, ap, color=MODEL_COLORS[model_id], marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=2, label=f"{model_id}  {name}")
        if model_id in ("B1", "B0-L", "B0"):
            ax.annotate(model_id, (len(labels) - 1, ap[-1]), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
    ax.annotate("M0 / M1 / A1", (len(labels) - 1, quartiles[labels[-1]]["models"]["M1"]["metrics"]
                ["mean_per_line_ap"]), xytext=(10, 4), textcoords="offset points", va="center", fontsize=9,
                color=TEXT)
    ax.set_xticks(list(x), [f"{q}\n({quartiles[q]['selective_genes']} genes)" for q in labels])
    ax.set_xlim(-0.3, len(labels) - 0.3)
    ax.set_xlabel("Selective targets grouped by training NormLRT (Q4 = most skewed)")
    ax.set_ylabel("Mean per-line AP (test)")
    ax.set_title("Elastic Net's lead grows with selectivity")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=8)
    fig.text(0.01, -0.03, "Each point averages AP over 192 test lines, ranking only that quartile's genes; DeepDEP "
             "models are means over 5 seeds. Table view: results/tables/strata.csv.", color=TEXT_SECONDARY,
             fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics", type=Path, default=RESULTS / "metrics.json")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "tables")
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

    text = f"# Final test results\n\n{header}\n\n" + "\n\n".join(
        f"## {title}\n\n{table}\n\n{note}" for title, table, note in sections) + "\n"
    names = ["overall", "comparisons", "strata"]
    for name, (title, table, note) in zip(names, sections):
        (args.out_dir / f"{name}.md").write_text(f"## {title}\n\n{table}\n\n{note}\n")
    (args.out_dir / "results_tables.md").write_text(text)
    quartile_figure(m["groups"], args.figure)
    print(text)
    print(f"Wrote Markdown and CSV tables to {args.out_dir} and the figure to {args.figure}")


if __name__ == "__main__":
    main()
