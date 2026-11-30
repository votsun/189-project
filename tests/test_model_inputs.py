"""Integration checks on the final model inputs. Skipped if the processed data
has not been built (see README 'Data')."""

import json

import numpy as np
import pandas as pd
import pytest

from depsel import data
from depsel.selectivity import SELECTION_CRITERIA, select_genes

pytestmark = pytest.mark.skipif(
    not (data.PROCESSED / "expression_deepdep6016.parquet").exists(),
    reason="processed data not built",
)


def test_shapes_and_alignment():
    split = data.load_split()
    X, X_dd = data.load_expression("protein_coding"), data.load_expression("deepdep")
    Y, P, M = data.load_gene_effect(), data.load_dependency_probability(), data.load_metadata()
    targets, F = data.load_target_genes(), data.load_fingerprints()
    for frame in (X_dd, Y, P, M):
        assert frame.index.equals(X.index)
    assert set(split.index) == set(X.index)
    assert list(Y.columns) == list(targets.index) == list(F.index)
    assert X_dd.shape[1] == 6016 and F.shape[1] == 3115
    assert X_dd.notna().all().all() and set(np.unique(F.to_numpy())) <= {0, 1}
    assert (F.sum(axis=1) > 0).all()
    assert P.isna().equals(Y.isna())


def test_targets_follow_training_only_rule():
    split = data.load_split()
    t = data.load_target_genes()
    Y_train = data.subset(data.load_gene_effect(targets_only=False), split, "train")
    sd = Y_train.std()
    assert ((sd[t.index] > 0.2) | t["selective"]).all()
    np.testing.assert_allclose(t["train_sd"], sd[t.index], rtol=1e-6)
    table = pd.read_parquet(data.ROOT / "selectivity/selectivity_train_seed189.parquet")
    selective = set(select_genes(table, **SELECTION_CRITERIA))
    assert set(t.index[t["selective"]]) <= selective
    manifest = json.loads((data.MODEL_INPUTS / "manifest.json").read_text())
    assert manifest["n_targets"] == len(t)


def test_deepdep_expression_matches_source_columns():
    X, X_dd = data.load_expression("protein_coding"), data.load_expression("deepdep")
    genes = pd.read_csv(data.MODEL_INPUTS / "deepdep_expression_genes.csv")
    assert list(X_dd.columns) == genes["deepdep_symbol"].tolist()
    m = genes.dropna(subset=["expression_column"]).sample(50, random_state=0)
    for _, g in m.iterrows():
        np.testing.assert_array_equal(X_dd[g["deepdep_symbol"]].to_numpy(), X[g["expression_column"]].to_numpy())
    u = genes[genes["expression_column"].isna()].head(20)
    for _, g in u.iterrows():
        assert (X_dd[g["deepdep_symbol"]] == np.float32(g["fill_mean"])).all()
