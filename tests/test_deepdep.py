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


def _zero_encoder(path):
    sizes = [6016, 500, 200, 50]
    weights = {}
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True), 1):
        weights[f"kernel_{i}"] = np.zeros((n_in, n_out), dtype=np.float32)
        weights[f"bias_{i}"] = np.zeros(n_out, dtype=np.float32)
    np.savez(path, **weights)
    return path


def test_embedding_model_matches_m0_except_gene_input(tmp_path):
    from depsel.deepdep_embedding import EmbeddingDeepDEP

    path = _zero_encoder(tmp_path / "encoder.npz")
    torch.manual_seed(189)
    standard = ExpressionDeepDEP(path)
    torch.manual_seed(189)
    embedded = EmbeddingDeepDEP(path, n_genes=4).eval()

    assert not hasattr(embedded, "fingerprint_encoder")
    assert embedded.gene_embedding.weight.shape == (4, 50)
    for name, tensor in standard.state_dict().items():
        if not name.startswith("fingerprint_encoder"):
            torch.testing.assert_close(embedded.state_dict()[name], tensor)

    expression = torch.randn(3, 6016)
    genes = torch.arange(4)
    with torch.inference_mode():
        matrix = embedded.predict_matrix(expression, genes)
        pairs = embedded(expression.repeat_interleave(4, dim=0), genes.repeat(3))
    torch.testing.assert_close(matrix, pairs.reshape(3, 4))


def test_selection_score_lower_is_better():
    trainer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/train_deepdep.py"))
    better, worse = {"masked_mse": 0.08, "mean_per_line_ap": 0.60}, {"masked_mse": 0.09, "mean_per_line_ap": 0.55}
    for select_on in ("mse", "ap"):
        assert trainer["selection_score"](better, select_on) < trainer["selection_score"](worse, select_on)


def test_random_encoder_replaces_only_the_expression_encoder(tmp_path):
    from depsel.deepdep_embedding import EmbeddingDeepDEP

    trainer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/train_deepdep.py"))
    path = _zero_encoder(tmp_path / "encoder.npz")
    torch.manual_seed(189)
    model = EmbeddingDeepDEP(path, n_genes=4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer["randomize_expression_encoder"](model)
    for name, tensor in model.state_dict().items():
        changed = not torch.equal(before[name], tensor)
        assert changed == (name.startswith("expression_encoder") and name.endswith("weight")), name


def test_stabilizers_start_at_mean_and_keep_a_leaky_bottleneck(tmp_path):
    from depsel.deepdep_embedding import EmbeddingDeepDEP

    trainer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/train_deepdep.py"))
    model = EmbeddingDeepDEP(_zero_encoder(tmp_path / "encoder.npz"), n_genes=3)
    trainer["start_output_at_mean"](model, -0.25)
    trainer["use_leaky_bottleneck"](model)
    assert isinstance(model.expression_encoder[-1], torch.nn.LeakyReLU)
    with torch.inference_mode():
        torch.testing.assert_close(model.predict_matrix(torch.randn(2, 6016), torch.arange(3)), torch.full((2, 3), -0.25))
    assert trainer["active_bottleneck_units"](model, torch.randn(4, 6016)) == 0  # zero encoder: nothing positive
