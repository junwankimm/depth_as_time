"""Simultaneous paired uncertainty for the nominee's eleven same-size comparisons."""

import json
from pathlib import Path

import numpy as np


def compare(ds):
    folder = Path(__file__).resolve().parent
    settings = json.loads((folder / f"{ds}.json").read_text())
    peak = settings["commitment_slot"]
    split = settings["validation_prefix_n"]
    with np.load(folder / f"{ds}.npz") as archive:
        values = archive["scores"][split:, 1:, :]
    rivals = [s for s in range(12) if s != peak]
    rng = np.random.default_rng(61899)
    n = len(values)
    ix = rng.integers(n, size=(10000, n))
    out = {"nominee": peak, "n": n, "comparisons": 11, "resamples": len(ix), "metrics": {}}
    for k, name in enumerate(("kl", "native", "solver")):
        sign = -1 if name == "kl" else 1
        differences = sign * (values[:, peak : peak + 1, k] - values[:, rivals, k])
        delta = differences.mean(0)
        se = differences.std(axis=0, ddof=1) / np.sqrt(n)
        assert np.all(se > 0)
        draws = differences[ix].mean(1)
        critical = np.quantile(np.max(np.abs((draws - delta) / se), axis=1), 0.95)
        low, high = delta - critical * se, delta + critical * se
        out["metrics"][name] = {
            "closest_rival": rivals[int(delta.argmin())],
            "smallest_lower_bound": float(low.min()),
            "pointwise_positive_rivals_simultaneous_band": int((low > 0).sum()),
            "estimates": {
                str(r): {"mean": float(d), "simultaneous_ci95": [float(a), float(b)]}
                for r, d, a, b in zip(rivals, delta, low, high, strict=True)
            },
        }
    (folder / f"{ds}_simultaneous.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("dataset", choices=["LM1B", "OWT"])
    compare(cli.parse_args().dataset)
