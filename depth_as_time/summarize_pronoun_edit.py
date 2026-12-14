"""Compare in-context inflection and edit timing at a fixed intervention budget."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/agreement_edit"
FIXED = ("input", "d3", "d6", "d9", "output", "peak")


def estimate(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return None
    draws = np.random.default_rng(62124).integers(0, len(x), (5000, len(x)))
    return {
        "mean": float(x.mean()),
        "ci95": np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist(),
        "n": len(x),
    }


def inputs(ds, seed):
    cases = json.loads((ROOT / f"{ds}_{seed}_cases.json").read_text())
    pieces = sorted(ROOT.glob(f"{ds}_{seed}_shard*of*.npz"))
    rows = []
    seqs = []
    tokens = []
    for file in pieces:
        with np.load(file) as f:
            scores = f["scores"]
            rows.append(scores)
            seqs.extend(f["seq"])
            tokens.extend(f["edited_ids"])
            acts = list(f["actions"])
            metrics = list(f["metrics"])
    order = np.argsort(seqs)
    np.testing.assert_array_equal(np.asarray(seqs)[order], [c["seq"] for c in cases])
    scores = np.concatenate(rows)[order]
    assert np.isfinite(scores).all()
    assert len(cases) == len(set(seqs))
    assert np.all(
        scores[:, acts.index("output"), :, metrics.index("outside_changes")] == 0
    )
    assert np.all(scores[:, acts.index("output"), :, metrics.index("verb")] == 0)
    np.testing.assert_array_equal(scores[..., 0] * scores[..., 1], scores[..., 2])
    np.testing.assert_allclose(
        scores[:, :, 0, metrics.index("source_dose")],
        scores[:, :, 1, metrics.index("source_dose")],
        rtol=5e-6,
    )
    contexts = json.loads((ROOT / f"{ds}_{seed}_contexts.json").read_text())
    assert [r["seq"] for r in cases] == [r["seq"] for r in contexts]
    assert all(r["trace_commit"] == r["score_commit"] for r in contexts)
    keep = np.array([not r["possible_subword_suffix"] for r in contexts])
    return [r for i, r in enumerate(cases) if keep[i]], scores[keep], acts, metrics


def summarize(ds, seed, best=None):
    cases, scores, actions, metrics = inputs(ds, seed)

    def col(name, side=0):
        return scores[:, :, side, metrics.index(name)]

    subject = col("subject")
    verb = col("verb")
    joint = col("joint")
    outside = col("outside_changes")
    if best is None:
        best = max(FIXED, key=lambda a: joint[:, actions.index(a)].mean())
    effects = {
        "subject": subject,
        "verb": verb,
        "joint": joint,
        "outside_changes": outside,
        "exact_pair_only": joint * (outside == 0),
        "sham_subject": col("subject", 1),
        "sham_verb": col("verb", 1),
        "cross_minus_sham_verb": verb - col("verb", 1),
        "cross_odds_shift": col("verb_log_odds_shift"),
        "sham_odds_shift": col("verb_log_odds_shift", 1),
        "cross_minus_sham_odds": col("verb_log_odds_shift")
        - col("verb_log_odds_shift", 1),
    }
    remote = col("n_remote")[:, 0] > 0
    eff = effects["cross_minus_sham_odds"]
    local = eff - (col("remote_shift") - col("remote_shift", 1))
    orig_singular = np.array([c["subject"] not in ("they", "we") for c in cases])
    summary = {}
    for i, name in enumerate(actions):
        row = {k: estimate(v[:, i]) for k, v in effects.items()}
        row["local_minus_remote_odds"] = estimate(local[remote, i])
        row["remote_cross_minus_sham_odds"] = estimate(
            (col("remote_shift") - col("remote_shift", 1))[remote, i]
        )
        row["joint_by_direction"] = {
            "sg_to_pl": estimate(joint[orig_singular, i]),
            "pl_to_sg": estimate(joint[~orig_singular, i]),
        }
        summary[name] = row
    comparisons = {}
    for a, b in [
        ("before_verb", "shuffled"),
        ("before_verb", best),
        (best, "input"),
        (best, "output"),
        ("peak", best),
    ]:
        i, j = actions.index(a), actions.index(b)
        comparisons[f"{a}_minus_{b}"] = {
            k: estimate(v[:, i] - v[:, j]) for k, v in effects.items()
        }
    fixed_idx = [actions.index(a) for a in FIXED]
    depths = np.array([0, 3, 6, 9, 12, 7 if ds == "LM1B" else 5])
    nearest = np.abs(
        depths[None, :] - np.array([c["depth"] for c in cases])[:, None]
    ).argmin(1)
    # Average over all distinct assignments of another sequence's action depth.
    # Recomputing the depth mixture per bootstrap includes its sampling uncertainty.
    ix = np.random.default_rng(62124).integers(0, len(cases), (5000, len(cases)))

    def excess(sample, assign):
        n = sample.shape[-2]
        weights = np.stack([(assign == j).sum(-1) for j in range(len(depths))], axis=-1)
        own = np.take_along_axis(sample, assign[..., None], axis=-1)[..., 0]
        other = ((sample * weights[..., None, :]).sum(-1) - own) / (n - 1)
        return (own - other).mean(-1)

    grid = {}
    for k in ("joint", "verb", "exact_pair_only"):
        sample = effects[k][:, fixed_idx]
        grid[k] = {
            "mean": float(excess(sample, nearest)),
            "ci95": np.quantile(
                excess(sample[ix], nearest[ix]), [0.025, 0.975]
            ).tolist(),
        }
    return {
        "dataset": ds,
        "seed": seed,
        "n": len(cases),
        "chosen_fixed": best,
        "actions": summary,
        "paired": comparisons,
        "grid_clock_minus_permuted": grid,
        "counts_singular_plural": [
            int(orig_singular.sum()),
            int((~orig_singular).sum()),
        ],
    }


def main(ds):
    first = summarize(ds, 61453)
    second = summarize(ds, 62117, first["chosen_fixed"])
    (ROOT / f"{ds}_summary.json").write_text(
        json.dumps(
            {"calibration": first, "replication": second}, indent=2, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    main(p.parse_args().dataset)
