import numpy as np
import pandas as pd
import pytest

from depsel.evaluation import validation_metrics


def test_validation_metrics_mask_missing_labels_and_group_ties():
    genes = ["A", "B", "C", "D", "E"]
    predictions = pd.DataFrame([[0, -1, 0, -2, 0], [0, 0, 0, 0, 0]], columns=genes)
    effects = pd.DataFrame([[-1, 0, -1, np.nan, 2], [0, 0, 0, 0, 0]], columns=genes)
    probabilities = pd.DataFrame(
        [[0.8, 0.5, 0.9, np.nan, 0.1], [0.1, 0.2, 0.3, 0.4, 0.9]], columns=genes,
    )

    metrics = validation_metrics(predictions, effects, probabilities, effects.columns[:4])

    # The measured negative ranks first; the two positives tie at ranks 2 and 3.
    assert metrics["mean_per_line_ap"] == pytest.approx(2 / 3)
    assert metrics["lines_scored_for_ap"] == 1
    assert metrics["lines_excluded_from_ap"] == 1
    assert metrics["masked_mse"] == pytest.approx(7 / 9)
    assert metrics["masked_mae"] == pytest.approx(5 / 9)
    assert metrics["selective_masked_mse"] == pytest.approx(3 / 7)
