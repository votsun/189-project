import numpy as np
import pandas as pd
import pytest

from depsel.selectivity import select_genes, selectivity_table


def make_data(seed=0, n=120):
    rng = np.random.default_rng(seed)
    ids = [f"ACH-{i:06d}" for i in range(n)]
    selective = np.where(rng.random(n) < 0.1, rng.normal(-1.2, 0.3, n), rng.normal(0, 0.15, n))
    flat = rng.normal(-0.1, 0.2, n)
    Y = pd.DataFrame({"SEL": selective, "FLAT": flat}, index=ids)
    D = pd.DataFrame({"SEL": (selective < -0.6).astype(float) * 0.9, "FLAT": np.full(n, 0.1)}, index=ids)
    split = pd.Series(["train"] * 80 + ["validation"] * 20 + ["test"] * 20, index=ids)
    return Y, D, split


def test_validation_and_test_rows_cannot_affect_table():
    Y, D, split = make_data()
    before = selectivity_table(Y, D, split)
    held = split.index[split != "train"]
    Y2, D2 = Y.copy(), D.copy()
    Y2.loc[held] = -5.0
    D2.loc[held] = 1.0
    after = selectivity_table(Y2, D2, split)
    pd.testing.assert_frame_equal(before, after)
    assert (before["n_train_lines"] == 80).all()


def test_dependent_counts_and_selection():
    Y, D, split = make_data()
    table = selectivity_table(Y, D, split)
    train = split.index[split == "train"]
    assert table.loc["SEL", "n_dependent_train"] == int((D.loc[train, "SEL"] > 0.5).sum())
    assert table.loc["FLAT", "n_dependent_train"] == 0
    chosen = select_genes(table, min_normlrt=20, min_dependent=3, max_frac_dependent=0.5)
    assert list(chosen) == ["SEL"]


def test_deterministic_across_worker_counts():
    Y, D, split = make_data(seed=4)
    a = selectivity_table(Y, D, split, n_jobs=1)
    b = selectivity_table(Y, D, split, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)


def test_requires_training_rows_and_matching_genes():
    Y, D, split = make_data()
    with pytest.raises(ValueError):
        selectivity_table(Y, D, pd.Series("test", index=split.index))
    with pytest.raises(ValueError):
        selectivity_table(Y, D[["FLAT", "SEL"]], split)
