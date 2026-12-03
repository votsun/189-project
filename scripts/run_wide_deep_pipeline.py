"""Train the wide-and-deep DeepDEP pipeline: weight sweep, then final seeds (validation only).

This mirrors the original M0/M1/A1 pipeline (protocol §5 and §7) for W0/W1/WA1
(docs/deepdep_paper_issues.md §8):

1. sweep  W0 and W1 at 2×, 5× and 10× selective weight, seed 189. The weight
          with the highest validation mean per-line AP is chosen (a tie goes to
          the smaller weight) and recorded in results/wide_deep/sweep.json.
2. final  W0, W1 and WA1 (random-gene control) at the chosen weight, seeds
          189–193. The seed-189 W0 and W1 runs from the sweep are reused.

All runs use the locked trainer settings, with up to 100 epochs and early
stopping on validation MSE (patience 3). Runs go two at a time, the fastest
setting measured on an Apple-silicon GPU (MPS). A finished run (one with
validation_metrics.json) is skipped. An interrupted run resumes from latest.pt.
Logs go to results/wide_deep/logs/. Checkpoints (*.pt) are gitignored but must
stay on disk for scripts/evaluate_wide_deep.py.

    pixi run --locked -e training wide-deep-pipeline [--stage sweep|final|all] [--device mps] [--workers 2]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "wide_deep"
SWEEP = OUT / "sweep.json"
SWEEP_SEED = 189
SWEEP_WEIGHTS = (2, 5, 10)
SEEDS = (189, 190, 191, 192, 193)
MAX_EPOCHS = 100


def run_dir(model: str, seed: int, weight: int | None = None) -> Path:
    folder = OUT / model.lower()
    if weight is not None:
        folder /= f"weight{weight}"
    return folder / f"seed{seed}"


def job(model: str, seed: int, weight: int | None = None) -> dict:
    args = ["--architecture", "wide-deep", "--seed", str(seed), "--max-epochs", str(MAX_EPOCHS)]
    if model in ("W1", "WA1"):
        args += ["--selective-weight", str(weight)]
    if model == "WA1":
        args.append("--random-gene-control")
    return {"model": model, "seed": seed, "weight": weight, "dir": run_dir(model, seed, weight), "args": args}


def run(spec: dict, device: str) -> dict:
    out, name = spec["dir"], f"{spec['model']}_seed{spec['seed']}" + (f"_w{spec['weight']}" if spec["weight"] else "")
    if (out / "validation_metrics.json").is_file():
        print(f"{datetime.now():%H:%M:%S} skip {name}: already finished", flush=True)
        return spec
    command = [sys.executable, str(ROOT / "scripts" / "train_deepdep.py"), *spec["args"], "--device", device,
               "--output-dir", str(out)]
    if (out / "latest.pt").is_file():
        command.append("--resume")
    elif out.exists():
        raise RuntimeError(f"{out} exists without a checkpoint; inspect and remove it before rerunning")
    log = OUT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{datetime.now():%H:%M:%S} start {name}", flush=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    with log.open("a") as handle:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"{name} failed with exit code {code}; see {log.relative_to(ROOT)}")
    report = json.loads((out / "validation_metrics.json").read_text())
    print(f"{datetime.now():%H:%M:%S} done  {name}: best epoch {report['best_epoch']}, validation AP "
          f"{report['validation']['mean_per_line_ap']:.4f}, MSE {report['validation']['masked_mse']:.5f}", flush=True)
    return spec


def run_all(specs: list[dict], device: str, workers: int) -> None:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(run, spec, device) for spec in specs]:
            future.result()  # re-raise the first failure


def choose_weight(validation_ap: dict[int, float]) -> int:
    """Highest validation AP; ties go to the smaller (less aggressive) weight."""
    best = max(validation_ap.values())
    return min(weight for weight, ap in validation_ap.items() if ap == best)


def sweep(device: str, workers: int) -> int:
    specs = [job("W0", SWEEP_SEED)] + [job("W1", SWEEP_SEED, w) for w in SWEEP_WEIGHTS]
    run_all(specs, device, workers)
    ap = {}
    for weight in SWEEP_WEIGHTS:
        report = json.loads((run_dir("W1", SWEEP_SEED, weight) / "validation_metrics.json").read_text())
        ap[weight] = report["validation"]["mean_per_line_ap"]
    w0 = json.loads((run_dir("W0", SWEEP_SEED) / "validation_metrics.json").read_text())
    chosen = choose_weight(ap)
    SWEEP.write_text(json.dumps({
        "seed": SWEEP_SEED, "metric": "validation mean per-line AP", "tie_break": "smaller weight",
        "w1_validation_ap": {str(w): v for w, v in ap.items()},
        "w0_validation_ap": w0["validation"]["mean_per_line_ap"], "chosen_weight": chosen,
    }, indent=2) + "\n")
    print(f"Sweep: W1 validation AP {ap}; W0 {w0['validation']['mean_per_line_ap']:.4f}; chosen weight {chosen}×")
    return chosen


def final(device: str, workers: int) -> None:
    if not SWEEP.is_file():
        raise SystemExit("Run the sweep first (--stage sweep)")
    weight = json.loads(SWEEP.read_text())["chosen_weight"]
    specs = [job(model, seed, None if model == "W0" else weight)
             for seed in SEEDS for model in ("W0", "W1", "WA1")]
    run_all(specs, device, workers)
    print(f"Final runs complete: W0, W1 and WA1 at {weight}×, seeds {SEEDS[0]}–{SEEDS[-1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("sweep", "final", "all"), default="all")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--workers", type=int, default=2, help="runs at once (default 2, fastest on MPS)")
    args = parser.parse_args()
    if args.stage in ("sweep", "all"):
        sweep(args.device, args.workers)
    if args.stage in ("final", "all"):
        final(args.device, args.workers)


if __name__ == "__main__":
    main()
