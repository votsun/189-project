"""Expression-only DeepDEP from the authors' Code Ocean v1 architecture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class ExpressionDeepDEP(nn.Module):
    def __init__(self, encoder_weights: Path):
        super().__init__()
        self.expression_encoder = nn.Sequential(
            nn.Linear(6016, 500), nn.ReLU(), nn.Linear(500, 200), nn.ReLU(),
            nn.Linear(200, 50), nn.ReLU(),
        )
        self.fingerprint_encoder = nn.Sequential(
            nn.Linear(3115, 1000), nn.ReLU(), nn.Linear(1000, 100), nn.ReLU(),
            nn.Linear(100, 50), nn.ReLU(),
        )
        self.predictor = nn.Sequential(
            nn.Linear(100, 250), nn.ReLU(), nn.Linear(250, 250), nn.ReLU(), nn.Linear(250, 1),
        )

        for network in (self.fingerprint_encoder, self.predictor):
            for layer in network:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)

        with np.load(encoder_weights, allow_pickle=False) as weights, torch.no_grad():
            for i, layer in enumerate(self.expression_encoder[::2], 1):
                kernel, bias = weights[f"kernel_{i}"], weights[f"bias_{i}"]
                if kernel.shape != (layer.in_features, layer.out_features) or bias.shape != (layer.out_features,):
                    raise ValueError(f"Unexpected shape for TCGA encoder layer {i}")
                # Keras stores input × output, while PyTorch stores output × input.
                layer.weight.copy_(torch.from_numpy(kernel.T))
                layer.bias.copy_(torch.from_numpy(bias))

    def _score(self, expression: torch.Tensor, fingerprints: torch.Tensor) -> torch.Tensor:
        return self.predictor(torch.cat((expression, fingerprints), dim=-1)).squeeze(-1)

    def forward(self, expression: torch.Tensor, fingerprints: torch.Tensor) -> torch.Tensor:
        """Predict one score per matching row of expression and fingerprint inputs."""
        return self._score(self.expression_encoder(expression), self.fingerprint_encoder(fingerprints))

    @torch.inference_mode()
    def predict_matrix(self, expression: torch.Tensor, fingerprints: torch.Tensor) -> torch.Tensor:
        """Score every line–gene pair while encoding each line and gene only once."""
        encoded_lines = self.expression_encoder(expression)
        encoded_genes = self.fingerprint_encoder(fingerprints)
        return torch.stack([self._score(line.expand(len(encoded_genes), -1), encoded_genes)
                            for line in encoded_lines])
