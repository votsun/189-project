"""Record what produced an output: file hashes, code version, package versions."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def code_hashes(root: Path, paths) -> dict:
    """SHA-256 of the source files that produced an output (identifies the
    code even when the working tree is not committed)."""
    return {str(p): sha256(root / p) for p in paths}


def git_state(root: Path) -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    except FileNotFoundError:
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": dirty}


def environment() -> dict:
    import numpy
    import pandas
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }
