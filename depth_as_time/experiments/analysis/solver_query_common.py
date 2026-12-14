"""Held-out risk/coverage and comparison to the original multistep generator."""

import json

import numpy as np
from scipy.stats import binomtest

from depth_as_time.lib.paths import RESULTS

# Solver-query intermediate arrays and summaries.
ROOT = RESULTS / "usable_prefix"
SPECIAL = {"LM1B": [0, 100, 101, 102, 103], "OWT": [50256]}


def visible(ids, ds, length):
    valid = ~np.isin(ids, SPECIAL[ds])
    positions = np.argsort(~valid, kind="stable", axis=-1)[..., :length]
    selected = np.take_along_axis(ids, positions, -1)
    return selected, positions, valid.sum(-1) >= length


def reads(ds, seed, depth, length=8):
    with np.load(ROOT / f"{ds}_{seed}.npz") as f:
        x = f["ids"]
        conf = f["conf"]
        depths = f["depths"].tolist()

    def prefix(d):
        return visible(x[:, depths.index(d)], ds, length)

    p, ix, valid = prefix(depth)
    final, _, final_valid = prefix(12)
    exact = valid & final_valid & (p == final).all(1)
    score = np.take_along_axis(conf[:, depths.index(depth)], ix, axis=-1).min(1)
    score[~valid] = -1
    previous, _, seen = prefix(depth - 1) if depth - 1 in depths else (p, None, valid)
    stable = valid & seen & (p == previous).all(1)
    return exact, score, stable


def tally(accept, exact):
    k = int(accept.sum())
    good = int(exact[accept].sum())
    ci = binomtest(good, k).proportion_ci() if k else None
    return {
        "n": len(exact),
        "shown": k,
        "correct": good,
        "wrong": k - good,
        "precision_ci": list(ci) if ci else None,
    }


def paired(v):
    v = np.asarray(v, dtype=float)
    draws = np.random.default_rng(62245).choice(v, (4000, len(v)), replace=True).mean(1)
    return {
        "mean": float(v.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def threshold(scores, exact, enabled):
    selected = None
    for t in np.unique(scores[enabled]):
        show = enabled & (scores >= t)
        if show.sum() >= 10 and exact[show].mean() >= 0.95:
            selected = float(t)
            break
    return selected


def assess(ds):
    out = {}
    for depth in [9, 11]:
        ac, sc, hc = reads(ds, 62240, depth)
        at, st, ht = reads(ds, 62241, depth)
        output = {
            "oracle_by_length": {
                str(k): int(reads(ds, 62241, depth, k)[0].sum()) for k in [4, 8, 16]
            },
            "n_test": len(at),
            "rules": {},
        }
        rank = {}
        for name, cal_gate, test_gate in [
            ("confidence", sc >= 0, st >= 0),
            ("history_and_confidence", hc, ht),
        ]:
            t = threshold(sc, ac, cal_gate)
            chosen = (st >= t) & test_gate if t is not None else np.zeros(len(st), bool)
            cal = (sc >= t) & cal_gate if t is not None else np.zeros(len(sc), bool)
            order = np.argsort(
                -(st + (2 * ht if name == "history_and_confidence" else 0)),
                kind="stable",
            )
            mask = np.zeros(len(at), bool)
            mask[order[: round(0.2 * len(mask))]] = True
            rank[name] = st + (2 * ht if name == "history_and_confidence" else 0)
            output["rules"][name] = {
                "threshold": t,
                "calibration": tally(cal, ac),
                "test": tally(chosen, at),
                "top20": tally(mask, at),
            }

        # Rerank resampled sequences in each draw for equal-coverage uncertainty.
        def diff(idx, rank=rank, at=at):
            ans = []
            for name in ["confidence", "history_and_confidence"]:
                ranked = idx[
                    np.argsort(-rank[name][idx], kind="stable")[: round(0.2 * len(idx))]
                ]
                ans.append(at[ranked].mean())
            return ans[1] - ans[0]

        rng = np.random.default_rng(62245)
        ci = np.quantile(
            [diff(rng.integers(0, len(at), len(at))) for _ in range(4000)],
            [0.025, 0.975],
        )
        output["precision_difference_top20"] = {
            "mean": float(diff(np.arange(len(at)))),
            "ci95": ci.tolist(),
        }
        out[depth] = output
    return out


def compare(ds, path):
    with np.load(path) as f:
        s = f["s_tokens"]
        t = f["t_tokens"]
        steps = f["cross_steps"]
        if "t_final_tokens" in f:
            np.testing.assert_array_equal(t[:, -1], f["t_final_tokens"])

    def progress(x):
        suffix = x[:, :, 48:]
        valid = ~np.isin(suffix[:, -1:], SPECIAL[ds])
        return ((suffix == suffix[:, -1:]) & valid).sum(2) / valid.sum(2)

    sp, tp = progress(s), progress(t)
    rows = np.arange(len(s))

    def success(x, stage):
        pred, _, valid = visible(x[rows, stage, :48], ds, 8)
        ref, _, rv = visible(x[:, -1, :48], ds, 8)
        return (pred == ref).all(1) & valid & rv

    result = {}
    for d in (6, 9, 11):
        target = sp[:, d]
        j = np.abs(tp - target[:, None]).argmin(1)
        sa = success(s, d)
        ta = success(t, j)
        result[d] = {
            "n": len(s),
            "student_exact": int(sa.sum()),
            "teacher_exact": int(ta.sum()),
            "student_minus_teacher": paired(sa.astype(float) - ta),
            "student_suffix": float(target.mean()),
            "teacher_suffix": float(tp[rows, j].mean()),
            "mean_absolute_mismatch": float(abs(target - tp[rows, j]).mean()),
            "teacher_step_median": float(np.median(steps[j])),
        }
    return result


def main():
    import argparse

    mode = argparse.ArgumentParser()
    mode.add_argument("stage", choices=["archive", "fresh"])
    a = mode.parse_args()
    if a.stage == "archive":
        out = {}
        for ds, original, fresh in [
            ("LM1B", "onestep", "LM1B_fresh128_cpu_61453"),
            ("OWT", "owt/onestep", "OWT_fresh128_cpu_assembled"),
        ]:
            out[ds] = [
                compare(ds, RESULTS / original / "stats.npz"),
                compare(ds, RESULTS / "referee_development" / (fresh + ".npz")),
            ]
    else:
        out = {ds: assess(ds) for ds in SPECIAL}
    (ROOT / f"{a.stage}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
