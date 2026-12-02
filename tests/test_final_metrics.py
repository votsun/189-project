import numpy as np
import pandas as pd
import pytest

from depsel.evaluation import validation_metrics
from depsel.final_metrics import evaluate_group


def test_bootstrap_scores_the_same_lines_and_preserves_the_existing_metrics():
    y = np.array([[-1., 0., -2.], [0., -2., np.nan], [-.5, -1., -2.]])
    p = np.array([[.9, .1, .1], [.1, .9, np.nan], [.9, .9, .1]])
    good = np.array([[-2., 0., 1.], [0., -2., 1.], [-2., -2., 2.]])
    poor = -good
    s = np.array([True, True, False])
    config = {
        "positive_probability": .5, "minimum_gene_positives": 2, "precision_k": 1,
        "bootstrap_seed": 189, "bootstrap_resamples": 128,
    }
    result = evaluate_group({"M0": [poor, good], "M1": [good, poor]}, y, p, s, config)

    for metric, row in result["comparisons"]["M1_minus_M0"].items():
        assert row["difference"] == pytest.approx(0), metric
        assert row["ci95"] == pytest.approx([0, 0]), metric

    reference = validation_metrics(pd.DataFrame(good), pd.DataFrame(y), pd.DataFrame(p), pd.Index([0, 1]))
    assert result["models"]["M1"]["per_seed_ap"][0] == pytest.approx(reference["mean_per_line_ap"])
    for metric in ("masked_mse", "masked_mae", "selective_masked_mse"):
        second = validation_metrics(pd.DataFrame(poor), pd.DataFrame(y), pd.DataFrame(p), pd.Index([0, 1]))
        assert result["models"]["M1"]["metrics"][metric] == pytest.approx((reference[metric] + second[metric]) / 2)


def test_constant_gene_predictions_are_undefined_and_top_k_ties_get_fractional_credit():
    effects = np.array([[-1., 0.], [0., -1.], [-2., 0.]])
    probabilities = np.array([[.9, .1], [.1, .9], [.9, .1]])
    constant = np.full_like(effects, -0.3)
    config = {
        "positive_probability": .5, "minimum_gene_positives": 1, "precision_k": 1,
        "bootstrap_seed": 189, "bootstrap_resamples": 64,
    }
    result = evaluate_group({"M0": [constant], "M1": [effects]}, effects, probabilities, np.ones(2, bool), config)
    assert result["models"]["M0"]["metrics"]["selective_per_gene_pearson"] is None
    assert result["models"]["M0"]["metrics"]["precision_at_20"] == pytest.approx(.5)
    assert result["models"]["M1"]["metrics"]["selective_per_gene_pearson"] == pytest.approx(1)
