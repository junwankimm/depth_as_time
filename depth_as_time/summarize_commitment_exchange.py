"""Summarize randomized donor exposures, matched sources, and the trained retying test."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from depth_as_time.referee_paths import interval

BASE = Path(__file__).resolve().parent
OUT = BASE / "results/commitment_exchange"
sys.path.insert(0, str(BASE / "results/compression_push/retention"))
from commit import estimate as matched_estimate

TERMS = ["other_half", "own_at_half", "remaining_peers", "all_donor"]
METRICS = ["nll", "error", "kl"]


def pooled(numerator, denominator):
    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    if den.sum() <= 0:
        return None
    idx = np.random.default_rng(61574).integers(0, len(den), (4000, len(den)))
    d = den[idx].sum(1)
    good = d > 0
    samples = num[idx].sum(1)[good] / d[good]
    return {
        "mean": float(num.sum() / den.sum()),
        "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        "positions": int(den.sum()),
        "sequences": int((den > 0).sum()),
    }


def metric_table(values):
    return {
        k: {name: interval(values[:, i, j]) for j, name in enumerate(METRICS)}
        for i, k in enumerate(TERMS)
    }


def interventions(ds, peak, specials):
    results = {}
    for seed in [61570, 61571]:
        with np.load(OUT / f"{ds}_{seed}.npz") as f:
            rec = {k: f[k] for k in f}
        conf = rec["conf"]
        ids = rec["truth"]
        commit = rec["commit"]
        eligible = ~np.isin(ids, specials)
        if seed == 61570:
            edges = np.quantile(conf[eligible], np.arange(1, 5) / 5)
        sites = {i: rec["site" + str(i)].astype(float) for i in [0, peak, peak + 1]}
        for v in sites.values():
            np.testing.assert_allclose(v[:, :3].sum(1), v[:, 3], atol=6e-6, rtol=1e-6)
        tables = {str(i): metric_table(v.mean(2)) for i, v in sites.items()}
        for i, v in sites.items():
            own = v[:, 1, :, 1].mean(1)
            intact = 1 - v[:, 0, :, 1].mean(1)
            # Net error change per baseline intact position; this is a descriptive ratio.
            tables[str(i)]["own_divided_by_remaining_headroom"] = pooled(
                own * ids.shape[1], intact * ids.shape[1]
            )
        pairs = {str(i): metric_table((sites[peak] - sites[i]).mean(2)) for i in [0, peak + 1]}
        delta = (sites[peak] - sites[peak + 1]).transpose(0, 2, 1, 3)
        cohort = commit == peak + 1
        adjacent = abs(commit - peak - 1) == 1
        interest = eligible & (cohort | adjacent)
        seq = np.broadcast_to(np.arange(len(ids))[:, None], ids.shape)
        cell = ids.astype(np.int64) * 5 + np.digitize(conf, edges)
        labels = [term + "_" + metric for term in TERMS for metric in METRICS]
        estimate = matched_estimate(
            seq[interest],
            cohort[interest],
            cell[interest],
            [delta[:, :, i, j][interest] for i in range(4) for j in range(3)],
            len(ids),
            1,
            names=labels,
        )
        results[str(seed)] = {
            "n": len(ids),
            "site": tables,
            "peak_minus_site": pairs,
            "exact_word_confidence_interaction": estimate,
            "confidence_edges": edges.tolist(),
        }
    return results


def sources(ds, specials):
    result = {}
    for seed in [61572, 61573]:
        with np.load(OUT / f"{ds}_sources_{seed}.npz") as f:
            r = {k: f[k] for k in f}
        mask = r["source"]
        a = mask == 1
        b = mask == 2
        na = a.sum(1)
        nb = b.sum(1)
        np.testing.assert_array_equal(na, nb)
        valid = ~np.isin(r["truth"], specials)
        untouched = valid & (mask == 0) & (na > 0)[:, None]
        for j in range(len(mask)):
            left = np.flatnonzero(a[j])
            right = np.flatnonzero(b[j])
            left = left[r["pair"][j, left].argsort()]
            right = right[r["pair"][j, right].argsort()]
            np.testing.assert_array_equal(r["truth"][j, left], r["truth"][j, right])
        row = {
            "pairs": int(na.sum()),
            "used_sequences": int((na > 0).sum()),
            "n": len(na),
            "mean_dose": float(na.mean() / mask.shape[1]),
        }
        r["relative_position"] = np.broadcast_to(np.linspace(0.0, 1.0, mask.shape[1]), mask.shape)
        for k in ["confidence", "norm", "relative_position"]:
            row[k] = {side: pooled((r[k] * g).sum(1), na) for side, g in [("peak", a), ("later", b)]}
        for regime in ["raw", "scaled"]:
            side1 = r["peak_" + regime]
            side2 = r["later_" + regime]
            for j, name in enumerate(["nll", "error"]):
                x = side1[:, :, j]
                y = side2[:, :, j]
                row[regime + "_" + name] = {
                    "peak_peer": pooled((x * untouched).sum(1), untouched.sum(1)),
                    "later_peer": pooled((y * untouched).sum(1), untouched.sum(1)),
                    "peer_difference": pooled(((x - y) * untouched).sum(1), untouched.sum(1)),
                    "selected_difference": pooled((x * a - y * b).sum(1), na),
                }
        result[str(seed)] = row
    return result


def trained(ds, peak):
    with np.load(OUT / f"{ds}_trained.npz") as f:
        r = {k: f[k] for k in f}
    if f"{peak}_reset" not in r:
        with np.load(OUT / f"{ds}_reset.npz") as reset:
            for key in ("native", "teacher"):
                np.testing.assert_array_equal(r[key], reset[key])
            for key in reset.files:
                if key.endswith("_reset"):
                    r[key] = reset[key]
        a = json.loads((OUT / f"{ds}_trained_sources.json").read_text())
        b = json.loads((OUT / f"{ds}_reset_sources.json").read_text())
        assert a == b
    same = r["native"] == r["teacher"]
    different = ~same
    pool = {
        "native": (r["native"], np.ones_like(same)),
        "teacher": (r["teacher"], np.ones_like(same)),
        "agreeing": (r["teacher"], same),
        "disagreeing": (r["teacher"], different),
        "native_when_disagreeing": (r["native"], different),
    }
    result = {
        "native_teacher_agreement": interval(same.mean(1)),
        "scores": {},
        "deltas": {},
        "within_model": {},
    }
    for label, (target, mask) in pool.items():
        correct = {
            k: ((v == target) & mask).sum(1) for k, v in r.items() if k not in ["native", "teacher"]
        }
        den = mask.sum(1)
        result["scores"][label] = {k: pooled(v, den) for k, v in correct.items()}
        result["within_model"][label] = {}
        for site in (0, peak, peak + 1):
            full, reset, tied = [correct[f"{site}_{arm}"] for arm in ("full", "reset", "retied")]
            result["within_model"][label][str(site)] = {
                name: pooled(difference, den)
                for name, difference in [
                    ("trained_minus_reset", full - reset),
                    ("reset_minus_retied", reset - tied),
                    ("trained_minus_retied", full - tied),
                ]
            }
        contrasts = {}
        for other in [0, peak + 1]:
            full = correct[f"{peak}_full"] - correct[f"{other}_full"]
            tied = correct[f"{peak}_retied"] - correct[f"{other}_retied"]
            reset = correct[f"{peak}_reset"] - correct[f"{other}_reset"]
            contrasts[str(other)] = {
                k: pooled(v, den)
                for k, v in [
                    ("full", full),
                    ("retied", tied),
                    ("reset", reset),
                    ("interaction", full - tied),
                    ("reset_interaction", reset - tied),
                ]
            }
        result["deltas"][label] = contrasts
    return result


def specificity(ds, specials, adjacent=False):
    output = {}
    with np.load(OUT / f"{ds}_sources_61573.npz") as orig:
        confidence = orig["confidence"]
    for tag in ("_adjacent",) if adjacent else ("", "_caliper"):
        with np.load(OUT / f"{ds}_source_specificity{tag}.npz") as f:
            original, truth, scores = f["source"], f["truth"], f["scores"]
            active = f.get("active", original)
            if adjacent:
                confidence = f["confidence"]
        first, later = active == 1, active == 2
        dose = first.sum(1)
        np.testing.assert_array_equal(dose, later.sum(1))
        untouched = ~np.isin(truth, specials) & (original == 0) & (dose > 0)[:, None]
        row = {
            "pairs": int(dose.sum()),
            "sequences": int((dose > 0).sum()),
            "source_confidence_gap": pooled((confidence * first - confidence * later).sum(1), dose),
        }
        metrics = ("nll", "error", "solver_nll") if adjacent else ("nll", "error")
        for j, metric in enumerate(metrics):
            difference = scores[:, :, 0, :, j] - scores[:, :, 1, :, j]
            row[metric] = {
                label: pooled((a * untouched).sum(1), untouched.sum(1))
                for label, a in [
                    ("peak", difference[:, 0]),
                    ("successor", difference[:, 1]),
                    ("interaction", difference[:, 0] - difference[:, 1]),
                ]
            }
        output[tag or "all"] = row
    return output


def cross_seed(ds, peak, layout=False):
    tag = "cross_layout" if layout else "cross_seed"
    with np.load(OUT / f"{ds}_{tag}.npz") as f:
        data = {k: f[k] for k in f}
    if layout:
        with np.load(OUT / f"{ds}_cross_seed.npz") as old:
            idx = data["indices"]
            for key in ("native", "teacher"):
                np.testing.assert_array_equal(data[key], old[key][idx])
            for slot in (peak, peak + 1):
                for name in ("full", "reset"):
                    np.testing.assert_array_equal(
                        data[f"0_{slot}_{name}"], old[f"1_{slot}_{name}"][idx]
                    )
    else:
        with np.load(OUT / f"{ds}_trained.npz") as old:
            for key in ("native", "teacher"):
                np.testing.assert_array_equal(data[key], old[key])
            for slot in (peak, peak + 1):
                np.testing.assert_array_equal(data[f"0_{slot}_full"], old[f"{slot}_full"])
    labels = ["shared_attention", "independent_attention"] if layout else ["seed0", "seed1"]
    result = {}
    for target in ("native", "teacher"):
        by_slot = {}
        for slot in (peak, peak + 1):
            outcome = {
                name: np.stack([(data[f"{s}_{slot}_{name}"] == data[target]).mean(1) for s in (0, 1)])
                for name in ("full", "swap", "reset")
            }
            outcomes = {
                **outcome,
                "changed_from_own": np.stack(
                    [(data[f"{i}_{slot}_full"] != data[f"{i}_{slot}_swap"]).mean(1) for i in (0, 1)]
                ),
                "swap_minus_reset": outcome["swap"] - outcome["reset"],
                "own_minus_swap": outcome["full"] - outcome["swap"],
                "own_minus_reset": outcome["full"] - outcome["reset"],
            }
            by_slot[str(slot)] = {
                arm: {
                    "average": interval(v.mean(0)),
                    labels[0]: interval(v[0]),
                    labels[1]: interval(v[1]),
                }
                for arm, v in outcomes.items()
            }
            if layout:
                by_slot[str(slot)]["extra_reset_cost_with_shared_attention"] = interval(
                    outcomes["own_minus_reset"][0] - outcomes["own_minus_reset"][1]
                )
        if layout:
            by_slot["peak_minus_successor"] = {
                labels[i]: {
                    arm: interval(
                        (data[f"{i}_{peak}_{arm}"] == data[target]).mean(1)
                        - (data[f"{i}_{peak + 1}_{arm}"] == data[target]).mean(1)
                    )
                    for arm in ("full", "reset", "swap")
                }
                for i in (0, 1)
            }
        result[target] = by_slot
    return result


def main(ds, which):
    peak, specials = (6, [0, 100, 101, 102, 103]) if ds == "LM1B" else (4, [50256, 50257])
    if which == "exposure":
        result = interventions(ds, peak, specials)
    elif which == "sources":
        result = sources(ds, specials)
    elif which in ("specificity", "adjacent"):
        result = specificity(ds, specials, adjacent=which == "adjacent")
    elif which in ("cross_seed", "cross_layout"):
        result = cross_seed(ds, peak, layout=which == "cross_layout")
    else:
        result = trained(ds, peak)
    (OUT / f"{ds}_{which}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    p.add_argument(
        "which",
        choices=[
            "exposure",
            "sources",
            "trained",
            "specificity",
            "adjacent",
            "cross_seed",
            "cross_layout",
        ],
    )
    args = p.parse_args()
    main(args.dataset, args.which)
