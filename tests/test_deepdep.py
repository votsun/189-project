import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is installed in the training environment")

from depsel.deepdep import ExpressionDeepDEP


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
