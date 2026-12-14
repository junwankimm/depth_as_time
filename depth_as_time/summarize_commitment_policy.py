"""Paired evaluation of freezing, restoring, and choosing the private projection."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/commitment_policy"


def estimate(values):
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(61723).integers(0, len(values), (4000, len(values)))
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist(),
    }


def read(folder, step):
    settings = json.loads((folder / "settings.json").read_text())
    with np.load(folder / f"step{step}.npz") as f:
        assert int(f["reference_seed"]) == 61453
        scores = f["scores"]
        assert (
            scores.shape == (settings["n"], len(f["arms"]), len(f["metrics"]))
            and np.isfinite(scores).all()
        )
        if settings["device"] == "cpu":
            np.testing.assert_array_equal(scores[:, :, 1], scores[:, :, 3])
        return settings, {k: scores[:, i, :3] for i, k in enumerate(f["arms"])}


def stats(x):
    return {k: estimate(x[:, i]) for i, k in enumerate(("kl", "native", "solver"))}


def gain(a, b):
    """Positive means arm a has lower KL or better agreement."""
    return (a - b) * np.array([-1.0, 1.0, 1.0])


def summarize(tag, ds, seed, step, controls=None):
    rows, raw, settings = {}, {}, {}
    for layout in ("shared", "independent"):
        path = ROOT / tag / f"{ds}_{layout}_s{seed}"
        m, s = read(path, step)
        raw[layout], settings[layout] = s, m
        row = {
            "counts": m["counts"],
            "scores": {k: stats(v) for k, v in s.items()},
            "training_private_gain": stats(gain(s["train"], s["freeze"])),
            "post_training_reset_cost": stats(gain(s["train"], s["reset"])),
            "compensation": stats(gain(s["freeze"], s["reset"])),
        }
        if tag == "cpu600" and step >= 96:
            _, curr = read(path, 96)
            _, prior = read(ROOT / "cpu96" / path.name, 96)
            for k, v in curr.items():
                np.testing.assert_array_equal(v, prior[k])
            row["identical_96_step_replay"] = True
        rows[layout] = row
    assert all(
        settings["shared"][k] == settings["independent"][k]
        for k in ("n", "seed", "batch", "steps", "slot", "donor", "device")
    )
    a, b = raw["shared"], raw["independent"]
    rows["layout_interaction"] = stats(gain(a["train"], a["freeze"]) - gain(b["train"], b["freeze"]))
    if controls:
        meta, arms = read(ROOT / controls / f"{ds}_independent_s{seed}", step)
        assert all(
            meta[k] == settings["independent"][k]
            for k in ("n", "seed", "batch", "slot", "donor", "device", "steps")
        )
        assert meta["counts"]["successor"] == settings["independent"]["counts"]["freeze"]
        assert meta["counts"]["successor"]["trainable"] == meta["counts"]["all_shared"]["trainable"]
        rows["frozen_controls"] = {
            "counts": meta["counts"],
            "scores": {k: stats(v) for k, v in arms.items()},
            "peak_minus_successor": stats(gain(b["freeze"], arms["successor"])),
            "peak_minus_all_shared": stats(gain(b["freeze"], arms["all_shared"])),
        }
    return {
        "dataset": ds,
        "seed": seed,
        "step": step,
        "n": settings["shared"]["n"],
        "interval": "paired sequence bootstrap; conditional on fitted weights",
        **rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    p.add_argument("step", type=int)
    p.add_argument("--seed", type=int, default=61700)
    p.add_argument("--controls")
    args = p.parse_args()
    result = summarize(args.tag, args.dataset, args.seed, args.step, args.controls)
    (ROOT / args.tag / f"{args.dataset}_s{args.seed}_step{args.step}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
