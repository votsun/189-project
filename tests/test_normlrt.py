import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from depsel.normlrt import (
    MIN_OBSERVATIONS,
    normal_loglik,
    normlrt,
    normlrt_table,
    skew_t_logpdf,
)


def test_normal_loglik_matches_mle_with_n_denominator():
    x = np.random.default_rng(1).normal(0.3, 2.0, 50)
    expected = stats.norm.logpdf(x, x.mean(), x.std(ddof=0)).sum()
    assert normal_loglik(x) == pytest.approx(expected, rel=1e-12)


def test_skew_t_density_integrates_to_one_and_reduces_to_t():
    pdf = lambda v: np.exp(skew_t_logpdf(v, 0.2, 1.5, -3.0, 4.0))
    total, _ = integrate.quad(pdf, -np.inf, np.inf)
    assert total == pytest.approx(1.0, abs=1e-7)
    x = np.linspace(-4, 4, 9)
    np.testing.assert_allclose(
        skew_t_logpdf(x, 0.0, 1.0, 0.0, 7.0), stats.t.logpdf(x, 7.0), rtol=1e-12
    )


def test_normal_data_gives_small_nonnegative_statistic():
    x = np.random.default_rng(2).normal(-0.1, 0.2, 800)
    r = normlrt(x)
    # For truly normal data the MLE pushes nu toward infinity, which sn (and
    # this port) flags as a boundary estimate.
    assert r.status in {"ok", "boundary"}
    assert -1e-6 <= r.normlrt < 15  # chi-square with 2 df scale, not selective


def test_subset_dependency_gives_large_statistic_and_negative_slant():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0.0, 0.15, 740), rng.normal(-1.2, 0.3, 60)])
    r = normlrt(x)
    assert r.normlrt > 100
    assert r.alpha < 0  # long tail toward strong (negative) dependency


def test_missing_values_dropped_and_minimum_length_enforced():
    x = np.r_[np.random.default_rng(4).normal(size=MIN_OBSERVATIONS - 1), [np.nan] * 5]
    r = normlrt(x)
    assert r.n_obs == MIN_OBSERVATIONS - 1
    assert np.isnan(r.normlrt) and r.status == "too_few_observations"


def test_constant_values_are_not_fit():
    r = normlrt(np.full(30, -0.5))
    assert np.isnan(r.normlrt) and r.status == "constant"


def test_table_uses_only_training_lines():
    rng = np.random.default_rng(5)
    ids = [f"ACH-{i:06d}" for i in range(300)]
    Y = pd.DataFrame({"G1": rng.normal(size=300), "G2": rng.normal(size=300)}, index=ids)
    train = ids[:200]
    # Make held-out lines extremely skewed; the table must not see them.
    Y.loc[ids[200:], "G1"] = -10.0
    table = normlrt_table(Y, train)
    assert list(table.index) == ["G1", "G2"]
    assert (table["n_obs"] == 200).all()
    assert table.loc["G1", "normlrt"] == pytest.approx(normlrt(Y.loc[train, "G1"]).normlrt)
    assert not table["strongly_selective"].any()


def test_table_rejects_unknown_or_duplicate_ids():
    Y = pd.DataFrame({"G1": np.arange(20.0)}, index=[f"L{i}" for i in range(20)])
    with pytest.raises(KeyError):
        normlrt_table(Y, ["L1", "nope"])
    with pytest.raises(ValueError):
        normlrt_table(Y, ["L1", "L1"])
