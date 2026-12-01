import numpy as np
import pandas as pd
import pytest

from depsel.splits import SPLITS, default_min_eval_lineage_size, make_split


def synthetic_metadata(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    sizes = {"Lung": 120, "Skin": 60, "Bone": 20, "Thyroid": 8, "Testis": 4, "Adrenal": 1}
    for lineage, n in sizes.items():
        p = 0
        while sum(1 for r in rows if r["OncotreeLineage"] == lineage) < n:
            k = min(int(rng.choice([1, 1, 1, 2, 3])), n - sum(1 for r in rows if r["OncotreeLineage"] == lineage))
            for _ in range(k):
                rows.append({"OncotreeLineage": lineage, "PatientID": f"{lineage}-P{p}"})
            p += 1
    df = pd.DataFrame(rows)
    df.index = [f"ACH-{i:06d}" for i in range(len(df))]
    return df


def test_same_seed_same_split_and_row_order_irrelevant():
    M = synthetic_metadata()
    a = make_split(M, seed=189)
    b = make_split(M.sample(frac=1, random_state=3), seed=189).reindex(M.index)
    assert a.equals(b)
    assert not a.equals(make_split(M, seed=190))


def test_patients_never_span_splits():
    M = synthetic_metadata()
    s = make_split(M, seed=1)
    assert (M.assign(split=s).groupby("PatientID")["split"].nunique() == 1).all()


def test_proportions_and_small_lineages():
    M = synthetic_metadata()
    s = make_split(M, seed=7)
    assert set(s.unique()) <= set(SPLITS)
    frac = s.value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.03)
    assert frac["validation"] == pytest.approx(0.15, abs=0.03)
    assert frac["test"] == pytest.approx(0.15, abs=0.03)
    assert default_min_eval_lineage_size({"train": .7, "validation": .15, "test": .15}) == 7
    by = pd.crosstab(M["OncotreeLineage"], s)
    assert (by.loc[["Testis", "Adrenal"], ["validation", "test"]] == 0).all().all()
    big = by.loc[["Lung", "Skin", "Bone", "Thyroid"]]
    assert (big[["validation", "test"]] >= 1).all().all()


def test_rejects_patient_in_two_lineages():
    M = pd.DataFrame({"OncotreeLineage": ["Lung", "Skin"], "PatientID": ["P1", "P1"]}, index=["A", "B"])
    with pytest.raises(ValueError):
        make_split(M, seed=0)
