# Cancer Gene Dependency Prediction

CS 189 bioinformatics project investigating whether a selectivity-aware training objective improves predictions of cancer gene dependencies.

Using DepMap gene expression and CRISPR gene-effect data, we will compare a standard DeepDEP model with a modified version that emphasizes genes whose effects vary across cancer cell lines. An Elastic Net model will serve as a baseline. Models will be evaluated on held-out cell lines, with selective dependency recovery assessed separately from overall prediction accuracy.

## Data

Using Q3 2026 public data from DepMap, which is available at [this link](https://depmap.org/portal/data_page/?tab=allData).

Download `CRISPRGeneEffect.csv`, `Model.csv`, and `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` and move them into `data/initial`.

## Setup

Install uv if you do not have it and run `uv sync` inside the repository. Run the tests with `uv run pytest`.

The NormLRT validation script also needs R with the `sn` and `MASS` packages.

## Project files

- `notebooks/01_depmap_data_preparation.ipynb`: Inspect, match, and prepare DepMap datasets.
- `src/depsel/normlrt.py`: Gene-level NormLRT selectivity statistic (Python port of the DepMap portal code), computed on training cell lines only.
- `docs/normlrt.md`: NormLRT method, validation against R, and open decisions.
- `scripts/validate_normlrt.py`, `scripts/normlrt_reference.R`: Compare the Python NormLRT with the portal's R implementation.
- `tests/`: Unit tests.

The raw DepMap datasets are not stored in this repository.
