"""Test for a token-specific drop in contextual influence at lexical commitment."""

import argparse
import json

import numpy as np

from depth_as_time.summarize_pronoun_edit import ROOT, inputs


def slope(after, effect):
    def center(x):
        return (
            x
            - x.mean(axis=-1, keepdims=True)
            - x.mean(axis=-2, keepdims=True)
            + x.mean(axis=(-2, -1), keepdims=True)
        )

    z = center(after)
    return (z * center(effect)).sum(axis=(-2, -1)) / (z * z).sum(axis=(-2, -1))


def main(ds):
    result = {}
    for seed in (61453, 62117):
        rows, scores, actions, metrics = inputs(ds, seed)
        lock = np.array([r["commit"] for r in rows])
        depths = np.array([3, 6, 9])
        ix = [actions.index(f"d{d}") for d in depths]
        after = (lock[:, None] <= depths).astype(float)
        n = len(rows)
        samples = np.random.default_rng(62125).integers(0, n, (5000, n))
        outcome = (
            scores[:, ix, 0, metrics.index("verb_log_odds_shift")]
            - scores[:, ix, 1, metrics.index("verb_log_odds_shift")]
        )
        result[seed] = {
            "n": n,
            "already_committed": after.sum(0).tolist(),
            "fixed_depths": depths.tolist(),
            "effect_nats": float(slope(after, outcome)),
            "ci95": np.quantile(
                slope(after[samples], outcome[samples]), [0.025, 0.975]
            ).tolist(),
        }
    (ROOT / f"{ds}_boundary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    main(p.parse_args().dataset)
