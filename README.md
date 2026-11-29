# Cancer Gene Dependency Prediction

CS 189 bioinformatics project investigating whether a selectivity-aware training objective improves predictions of cancer gene dependencies.

Using DepMap gene expression and CRISPR gene-effect data, we will compare a standard DeepDEP model with a modified version that emphasizes genes whose effects vary across cancer cell lines. An Elastic Net model will serve as a baseline. Models will be evaluated on held-out cell lines, with selective dependency recovery assessed separately from overall prediction accuracy.

## Project files

- `notebooks/01_depmap_data_preparation.ipynb`: Inspect, match, and prepare DepMap datasets.

The raw DepMap datasets are not stored in this repository.
