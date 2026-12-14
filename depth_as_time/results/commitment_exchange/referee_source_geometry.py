"""Independent sensitivity test on the original matched-source intervention outcomes.

Remove every target with a final ID present among changed source positions. Within
each sequence, an unordered (peak distance, later distance) pair gets equal mass
in each orientation. Distances are exact integer token distances to the nearest
changed source in the corresponding arm. This cancels any common additive
response to that distance within a sequence. Exact distance ties keep full mass.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def distance_to_source(mask):
    positions = np.flatnonzero(mask)
    return np.abs(np.arange(len(mask))[:, None] - positions).min(axis=1)


def balanced_weights(eligible, first, second):
    keys = list(zip(first.tolist(), second.tolist()))
    counts = Counter(key for keep, key in zip(eligible, keys) if keep)
    weights = np.zeros(len(keys))
    for i in np.flatnonzero(eligible):
        a, b = keys[i]
        weights[i] = min(counts[a, b], counts[b, a]) / counts[a, b]
    np.testing.assert_allclose(
        np.bincount(first, weights, minlength=len(first)),
        np.bincount(second, weights, minlength=len(second)),
        atol=1e-10,
    )
    return weights


def summary(sequence_stats):
    values = np.asarray(sequence_stats)
    draws = np.random.default_rng(61586).integers(0, len(values), (8000, len(values)))
    summed = values[draws].sum(axis=1)
    valid = summed[:, 0] > 0
    if not valid.any():
        return None
    row = {"effective_target_mass": round(float(values[:, 0].sum()), 3),
           "sequences": int((values[:, 0] > 0).sum())}
    metrics = ["nll_delta", "argmax_error_delta", "teacher_nll_delta"][:values.shape[1] - 1]
    for col, metric in enumerate(metrics, 1):
        scores = summed[valid, col] / summed[valid, 0]
        row[metric] = {"mean": float(values[:, col].sum() / values[:, 0].sum()),
                       "ci95": np.quantile(scores, [.025, .975]).tolist()}
    return row


MASKS = ("all_untouched", "unseen_source_word", "unseen_distance_balanced",
         "unseen_exact_equidistant")


def geometry_weights(source, active, truth, specials):
    if not (active == 1).any():
        return {name: np.zeros(len(source)) for name in MASKS}
    p = distance_to_source(active == 1)
    q = distance_to_source(active == 2)
    valid = (source == 0) & ~np.isin(truth, specials)
    unmatched = valid & ~np.isin(truth, truth[source != 0])
    return dict(zip(MASKS, [valid, unmatched, balanced_weights(unmatched, p, q),
                            unmatched & (p == q)]))


def by_geometry(delta_rows, sources, active_sources, truth_rows, specials):
    row_stats = {name: [] for name in MASKS}
    for delta, source, active, truth in zip(delta_rows, sources, active_sources, truth_rows):
        for name, w in geometry_weights(source, active, truth, specials).items():
            row_stats[name].append([w.sum(), *np.matmul(w.astype(float), delta)])
    return {name: summary(rows) for name, rows in row_stats.items()}


def ratio_control(scores, sources, active, truth, specials):
    """Ratio of pooled source NLL damages at peak, divided by same ratio at successor."""
    result = {}
    for mask in ["all_untouched", "unseen_distance_balanced"]:
        rows = np.array([
            nll @ geometry_weights(s, a, t, specials)[mask].astype(float)
            for nll, s, a, t in zip(scores[..., 0], sources, active, truth)
        ])
        total = rows.sum(0)
        draws = np.random.default_rng(61586).integers(0, len(rows), (8000, len(rows)))
        resampled = rows[draws].sum(1)
        valid = (resampled > 0).all(axis=(1, 2))
        draws = resampled[valid]
        within_site = total[:, 0] / total[:, 1]
        rr = (draws[:, 0, 0] / draws[:, 0, 1]) / (draws[:, 1, 0] / draws[:, 1, 1])
        result[mask] = {"peak_ratio": float(within_site[0]), "successor_ratio": float(within_site[1]),
                        "ratio_of_ratios": float(within_site[0] / within_site[1]),
                        "ci95": np.quantile(rr, [.025, .975]).tolist(), "valid_draws": len(rr)}
    return result


def original(dataset, seed, specials):
    with np.load(ROOT / f"{dataset}_sources_{seed}.npz") as sample:
        delta = sample["peak_scaled"].astype(float) - sample["later_scaled"].astype(float)
        return by_geometry(delta, sample["source"], sample["source"], sample["truth"], specials)


def paired_sites(dataset, specials, tag):
    with np.load(ROOT / f"{dataset}_source_specificity{tag}.npz") as sample:
        score = sample["scores"].astype(float)
        peak = score[:, 0, 0] - score[:, 0, 1]
        successor = score[:, 1, 0] - score[:, 1, 1]
        active = sample["active"] if tag else sample["source"]
        result = {
            name: by_geometry(delta, sample["source"], active, sample["truth"], specials)
            for name, delta in [("peak", peak), ("successor", successor), ("interaction", peak - successor)]
        }
        result["multiplicative_nll_control"] = ratio_control(score, sample["source"], active, sample["truth"], specials)
        return result


if __name__ == "__main__":
    result = {}
    for ds, specials in [("LM1B", [0, 100, 101, 102, 103]), ("OWT", [50256, 50257])]:
        result[ds] = {str(seed): original(ds, seed, specials) for seed in (61572, 61573)}
        for tag in ["", "_caliper", "_adjacent"]:
            if (ROOT / f"{ds}_source_specificity{tag}.npz").is_file():
                result[ds]["cross_site" + tag] = paired_sites(ds, specials, tag)
    (ROOT / "referee_source_geometry.json").write_text(json.dumps(result, indent=2) + "\n")
