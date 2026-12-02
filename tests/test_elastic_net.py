import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn", reason="scikit-learn is installed in the training environment")

from sklearn.linear_model import ElasticNet

from depsel.elastic_net import ALPHAS, L1_RATIOS, MAX_ITER, SOLVER_SEED, TOL, CenteredDesign, FeatureScaling, fit_gene


def test_scaling_and_selection_use_training_expression():
    train = pd.DataFrame({"stable": [0., 0., 0.], "variable": [1., 3., 5.]})
    validation = pd.DataFrame({"variable": [7.], "stable": [100.]})

    scaling = FeatureScaling.fit(train, n_features=1)

    assert scaling.names.tolist() == ["variable"]
    np.testing.assert_allclose(scaling.transform(validation), [[4. / np.sqrt(8. / 3.)]])


@pytest.mark.parametrize("precompute", [False, True])
def test_path_matches_separate_fits_with_missing_gene_effects(precompute):
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(64, 5)).astype(np.float32)
    x_val = rng.normal(size=(19, 5)).astype(np.float32)
    y_train = 0.7 * x_train[:, 0] - 0.4 * x_train[:, 1] + 3
    y_val = 0.7 * x_val[:, 0] - 0.4 * x_val[:, 1] + 3
    y_train[::4] = np.nan
    y_val[::3] = np.nan
    measured_train, measured_val = ~np.isnan(y_train), ~np.isnan(y_val)

    shared = CenteredDesign.build(x_train, measured_train, precompute=True) if precompute else None
    fit = fit_gene(x_train, y_train, x_val, y_val, shared)
    reference_scores = {}
    for alpha in ALPHAS:
        for ratio in L1_RATIOS:
            reference = ElasticNet(alpha=alpha, l1_ratio=ratio, tol=TOL, max_iter=MAX_ITER,
                                   selection="random", random_state=SOLVER_SEED)
            reference.fit(x_train[measured_train], y_train[measured_train])
            errors = reference.predict(x_val[measured_val]) - y_val[measured_val]
            reference_scores[(alpha, ratio)] = float(np.square(errors).mean())

    expected = min(reference_scores, key=reference_scores.get)
    assert fit.alpha == pytest.approx(expected[0]) and fit.l1_ratio == expected[1]
    assert fit.validation_mse == pytest.approx(reference_scores[expected], rel=1e-2, abs=1e-7)
    assert fit.measured_train == measured_train.sum() and fit.measured_validation == measured_val.sum()
