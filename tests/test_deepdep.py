from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is installed in the training environment")

from depsel.deepdep import ExpressionDeepDEP


def test_selective_weights_follow_gene_order_and_normalize_the_loss():
    trainer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/train_deepdep.py"))
    weights = trainer["selectivity_weights"](pd.Index(["A", "B", "C"]), pd.Index(["C", "A"]), 2)
    np.testing.assert_allclose(weights, [1.2, 0.6, 1.2])
    loss = trainer["weighted_mse"](torch.tensor([2., 1., 3.]), torch.zeros(3), torch.from_numpy(weights))
    assert loss.item() == pytest.approx((2 * 4 + 1 + 2 * 9) / 5)


def test_random_control_uses_one_fixed_set_of_the_required_size():
    trainer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/train_deepdep.py"))
    genes = pd.Index([f"gene_{i}" for i in range(20)])
    picked = trainer["random_control_targets"](genes, 7)
    assert len(picked) == 7 and picked.is_unique
    assert picked.isin(genes).all()
    assert picked.equals(trainer["random_control_targets"](genes, 7))
    weights = trainer["selectivity_weights"](genes, picked, 2)
    assert weights.mean() == pytest.approx(1)
    assert np.count_nonzero(weights > 1) == 7


def test_pretrained_encoder_and_matrix_prediction(tmp_path):
    weights = {}
    sizes = [6016, 500, 200, 50]
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True), 1):
        kernel = np.zeros((n_in, n_out), dtype=np.float32)
        kernel[i - 1, i] = 2
        weights[f"kernel_{i}"] = kernel
        weights[f"bias_{i}"] = np.zeros(n_out, dtype=np.float32)
    path = tmp_path / "encoder.npz"
    np.savez(path, **weights)
    model = ExpressionDeepDEP(path).eval()
    expression = torch.zeros((2, 6016))
    expression[:, 0] = torch.tensor([3, -1])
    fingerprints = torch.eye(3, 3115)

    with torch.inference_mode():
        expected = torch.zeros((2, 50))
        expected[0, 3] = 24
        torch.testing.assert_close(model.expression_encoder(expression), expected)

        matrix = model.predict_matrix(expression, fingerprints)
        pairs = model(expression.repeat_interleave(3, dim=0), fingerprints.repeat(2, 1))
        torch.testing.assert_close(matrix, pairs.reshape(2, 3))
