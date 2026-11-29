# CS 189: Selective cancer dependency prediction

Compare Elastic Net, standard DeepDEP, and selectivity-aware DeepDEP on held-out DepMap cell lines. This repository currently contains the reproducible dataset-alignment notebook; model training and selectivity evaluation will follow an agreed experimental protocol.

## Data preparation

Keep these original DepMap CSVs in `~/Downloads` (never commit raw data):
- `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`
- `CRISPRGeneEffect.csv`
- `Model.csv`

Install dependencies in a virtual environment, then launch Jupyter from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
jupyter lab
```

Run `notebooks/01_depmap_data_preparation.ipynb`. It matches default expression records to CRISPR and metadata by `ModelID`, retains all measured dependency targets (including NaNs), and saves aligned Parquet files to `data/processed/`.

The notebook does not train models, select genes based on gene-effect outcomes, or split data. Establish cell-line train/validation/test splits before fitting scalers or determining selective dependency genes using NormLRT. Document the exact DepMap release before final modeling.
