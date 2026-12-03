import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is installed in the training environment")
sklearn_linear = pytest.importorskip("sklearn.linear_model")

from depsel.deepdep_wide import ExpressionSummary, WideDeepDEP, fit_wide


def test_summary_is_whitened_on_training_lines_and_ignores_constant_columns():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(120, 80))
    train[:, 5] = 3.0
    summary = ExpressionSummary.fit(train, n_components=10)
    z = summary.transform(train)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-10)
    np.testing.assert_allclose(np.corrcoef(z.T), np.eye(10), atol=1e-8)
    assert np.isfinite(summary.transform(rng.normal(size=(3, 80)))).all()


def test_wide_ridge_matches_sklearn_and_uses_only_measured_rows():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(200, 6))
    y = z @ rng.normal(size=(6, 4)) + rng.normal(scale=2.0, size=(200, 4))
    alphas = np.logspace(-1, 3, 9)
    weights, intercepts, chosen = fit_wide(z, y, alphas)
    reference = sklearn_linear.RidgeCV(alphas=alphas, alpha_per_target=True, gcv_mode="svd").fit(z, y)
    np.testing.assert_allclose(chosen, reference.alpha_)
    np.testing.assert_allclose(weights, reference.coef_, atol=1e-8)
    np.testing.assert_allclose(intercepts, reference.intercept_, atol=1e-8)

    missing = y.copy()
    missing[:50, 2] = np.nan
    w_missing, b_missing, _ = fit_wide(z, missing, alphas)
    alone = sklearn_linear.RidgeCV(alphas=alphas, gcv_mode="svd").fit(z[50:], y[50:, 2])
    np.testing.assert_allclose(w_missing[2], alone.coef_, atol=1e-8)
    np.testing.assert_allclose(b_missing[2], alone.intercept_, atol=1e-8)
    np.testing.assert_allclose(w_missing[[0, 1, 3]], weights[[0, 1, 3]])


def test_model_starts_at_the_wide_part_and_trains_only_the_deep_part():
    torch.manual_seed(0)
    genes, fingerprints = 5, torch.bernoulli(torch.full((5, 3115), 0.05))
    rng = np.random.default_rng(2)
    model = WideDeepDEP(fingerprints, rng.normal(size=(genes, 50)), rng.normal(size=genes)).eval()
    summary = torch.randn(3, 50)
    index = torch.arange(genes)
    with torch.inference_mode():
        matrix = model.predict_matrix(summary, index)
        torch.testing.assert_close(matrix, model.predict_wide(summary))
        pairs = model(summary.repeat_interleave(genes, dim=0), index.repeat(3))
    torch.testing.assert_close(matrix, pairs.reshape(3, genes))
    trainable = {name for name, _ in model.named_parameters()}
    assert not trainable & {"wide_weight", "wide_bias", "fingerprints"}
    assert {"wide_weight", "wide_bias", "fingerprints"} <= set(model.state_dict())
