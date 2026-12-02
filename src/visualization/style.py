"""Shared names, colours and plot styling for the results and EDA figures.

Colours are the validated categorical palette from the dataviz reference
(light surface #ffffff; adjacent-pair CVD ΔE ≥ 11.8). Slots are assigned to
entities in a fixed order and never reassigned, so a model keeps its colour in
every figure. Four slots are below 3:1 contrast on white, so figures label
marks directly and every figure has a matching CSV/Markdown table.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#9c9c9c"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

# Model ID -> display name, in the order used in every table and figure.
MODELS = {
    "B0": "Per-gene training mean",
    "B0-L": "Per-lineage training mean",
    "B1": "Elastic Net",
    "M0": "Exp-DeepDEP (standard)",
    "M1": "Selectivity-aware Exp-DeepDEP (2×)",
    "A1": "Random-gene control (2×)",
}
MODEL_COLORS = dict(zip(MODELS, CATEGORICAL))
# Post hoc wide-and-deep models (docs/deepdep_paper_issues.md §8), reported alongside the locked models.
POST_HOC_MODELS = {
    "B0": MODELS["B0"], "B0-L": MODELS["B0-L"], "B1": MODELS["B1"],
    "M0": MODELS["M0"] + ", locked", "M1": MODELS["M1"] + ", locked",
    "W0": "Wide-and-deep Exp-DeepDEP (standard)",
    "W1": "Selectivity-aware wide-and-deep (10×)",
    "WA1": "Wide-and-deep random-gene control (10×)",
}

# Metric key -> (display name, higher is better)
METRICS = {
    "mean_per_line_ap": ("Mean per-line AP (primary)", True),
    "precision_at_20": ("Precision@20", True),
    "selective_per_gene_pearson": ("Selective per-gene r", True),
    "selective_per_line_pearson": ("Selective per-line r", True),
    "per_line_pearson": ("Per-line r (all targets)", True),
    "selective_masked_mse": ("Selective MSE", False),
    "masked_mse": ("MSE (all targets)", False),
    "masked_mae": ("MAE (all targets)", False),
}

SPLIT_COLORS = {"train": CATEGORICAL[0], "validation": CATEGORICAL[1], "test": CATEGORICAL[2]}


def apply_style() -> None:
    """Recessive axes and grid, text in text inks, no top/right spines."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.labelcolor": TEXT_SECONDARY, "ytick.labelcolor": TEXT_SECONDARY,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def markdown_table(frame, index_name: str | None = None) -> str:
    """Render a DataFrame of strings as a GitHub Markdown table (no extra deps)."""
    frame = frame.reset_index() if index_name is not None else frame
    if index_name is not None:
        frame = frame.rename(columns={frame.columns[0]: index_name})
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)
