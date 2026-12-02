"""Exp-DeepDEP with a learned gene embedding in place of the CGP fingerprint encoder.

Post hoc variant (docs/protocol.md §11). The expression encoder, predictor,
pretrained weights and initialization are those of ``ExpressionDeepDEP``; only
the gene representation differs. Each target gene gets its own trainable
50-d vector, the size of the fingerprint encoder's output, so the network no
longer has to infer what predicts a gene's dependency from its gene-set
memberships.

The model is built through ``ExpressionDeepDEP.__init__`` so that, for a given
torch seed, the predictor starts from exactly the same weights as M0. The
embedding is initialized afterwards from the same generator.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from depsel.deepdep import ExpressionDeepDEP

EMBEDDING_DIM = 50


class EmbeddingDeepDEP(ExpressionDeepDEP):
    def __init__(self, encoder_weights: Path, n_genes: int):
        super().__init__(encoder_weights)
        del self.fingerprint_encoder  # unused; dropping it keeps its weights out of the optimizer
        self.gene_embedding = nn.Embedding(n_genes, EMBEDDING_DIM)  # N(0, 1) initialization

    def forward(self, expression: torch.Tensor, genes: torch.Tensor) -> torch.Tensor:
        """Predict one score per matching row of expression and gene index (position in target order)."""
        return self._score(self.expression_encoder(expression), self.gene_embedding(genes))

    @torch.inference_mode()
    def predict_matrix(self, expression: torch.Tensor, genes: torch.Tensor) -> torch.Tensor:
        """Score every line–gene pair; ``genes`` are target indices, normally ``arange(n_genes)``."""
        encoded_lines = self.expression_encoder(expression)
        encoded_genes = self.gene_embedding(genes)
        return torch.stack([self._score(line.expand(len(encoded_genes), -1), encoded_genes)
                            for line in encoded_lines])
