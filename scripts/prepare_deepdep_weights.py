"""Convert the verified TCGA expression autoencoder to NumPy-only encoder weights."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import pickle

import numpy as np
from numpy._core.multiarray import _reconstruct

from depsel.data import ROOT

CAPSULE_SHA256 = "14747e39d965ef6b33784be961cf6d750a0e26e36a511151440954dc26e8a4e7"
LAYER_SIZES = (6016, 500, 200, 50, 200, 500, 6016)
OUTPUT = ROOT / "data" / "external" / "deepdep_tcga_expression_encoder.npz"


class _CapsuleWeightsUnpickler(pickle.Unpickler):
    # The original file is a list of NumPy arrays. Resolve only its NumPy globals.
    _ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"Unexpected global in capsule weights: {module}.{name}")
        return self._ALLOWED[module, name]


def load_encoder(source: Path) -> dict[str, np.ndarray]:
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CAPSULE_SHA256:
        raise ValueError("File does not match the verified Code Ocean v1 expression weight checksum")
    stream = BytesIO(raw)
    layers = _CapsuleWeightsUnpickler(stream).load()
    if stream.read(1) or type(layers) is not list or len(layers) != len(LAYER_SIZES) - 1:
        raise ValueError("Expected exactly six TCGA autoencoder layers")

    weights = {}
    dimensions = zip(LAYER_SIZES[:-1], LAYER_SIZES[1:], strict=True)
    for i, (layer, (n_in, n_out)) in enumerate(zip(layers, dimensions, strict=True), 1):
        if type(layer) is not list or len(layer) != 2:
            raise ValueError(f"Layer {i} must contain a kernel and bias")
        for name, array, shape in zip(("kernel", "bias"), layer, ((n_in, n_out), (n_out,)), strict=True):
            if (type(array) is not np.ndarray or array.shape != shape or array.dtype != np.float32
                    or not np.isfinite(array).all()):
                raise ValueError(f"Layer {i} {name} must have shape {shape} and finite float32 values")
            if i <= 3:
                weights[f"{name}_{i}"] = array
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="premodel_tcga_exp_500_200_50.pickle from Code Ocean v1")
    args = parser.parse_args()
    weights = load_encoder(args.source)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **weights)
    print(f"Wrote the 6,016 → 500 → 200 → 50 encoder to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
