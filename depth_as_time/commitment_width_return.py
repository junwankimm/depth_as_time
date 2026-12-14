"""Marginal value of extra neurons, measured at matched native commitment cohorts."""

import argparse
import json

import numpy as np

from depth_as_time.summarize_commitment_exchange import matched_estimate
from depth_as_time.summarize_commitment_policy import ROOT, estimate


def main(ds):
    base = ROOT.parent
    folder = ROOT / "compact_mlp" / ds
    peak, first, specials = (
        (6, 32, [0, 100, 101, 102, 103]) if ds == "LM1B" else (4, 12, [50256, 50257])
    )
    archive = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(base / "referee_development" / (archive + ".npz")) as f:
        traces = f["s_tokens"][first:]
        teacher = f["t_tokens"][first:, -1]
    ref = traces[:, -1]
    depth = ((traces[:, :-1] != ref[:, None]) * np.arange(1, 13)[None, :, None]).max(1)
    with np.load(base / "commitment_exchange" / f"{ds}_source_specificity_adjacent.npz") as f:
        np.testing.assert_array_equal(f["truth"][first:], ref)
        confidence = f["confidence"][first:]
    edges = json.loads((base / "commitment_exchange" / f"{ds}_exposure.json").read_text())["61570"][
        "confidence_edges"
    ]
    with np.load(folder / "width_confirmation_tokens.npz") as f:
        arms = {k: f[k] for k in f}
    np.testing.assert_array_equal(arms["native"], ref)
    np.testing.assert_array_equal(arms["solver"], teacher)
    with np.load(folder / "dense_affine_control.npz") as f:
        np.testing.assert_array_equal(f["native"], ref)
        np.testing.assert_array_equal(f["solver"], teacher)
        for s in (peak, peak + 1):
            arms[f"{s}_affine_full"] = f[str(s)]
    if ds == "LM1B":
        with np.load(ROOT / "baseline_LM1B_all_61453.npz") as f:
            np.testing.assert_array_equal(f["native"][first:], ref)
            np.testing.assert_array_equal(f["solver"][first:], teacher)
            arms["all_trained"] = f["all_shared"][first:]
    group = depth == (peak + 1)
    eligible = (group | (depth == (peak + 2))) & ~np.isin(ref, specials)
    cell = ref.astype(np.int64) * 5 + np.digitize(confidence, edges)
    seq = np.broadcast_to(np.arange(len(ref))[:, None], ref.shape)
    targets = {"native": ref, "solver": teacher}
    measures = {}
    rows = {}
    for name, target in targets.items():
        correct = {k: (v == target).astype(float) for k, v in arms.items() if k not in targets}
        extra = {s: correct[f"{s}_256"] - correct[f"{s}_64"] for s in (peak, peak + 1, 0)}
        ret = extra[peak] - extra[peak + 1]
        measures[name] = ret

        def paired(a):
            return estimate(a.mean(1))

        row = {
            "scores": {k: paired(v) for k, v in correct.items()},
            "marginal_return": {str(s): paired(q) for s, q in extra.items()},
            "interaction": paired(ret),
            "width_interaction_vs_block0": paired(extra[peak] - extra[0]),
            "peak_minus_rival": {
                str(w): {
                    str(s): paired(correct[f"{peak}_{w}"] - correct[f"{s}_{w}"]) for s in (0, peak + 1)
                }
                for w in (64, 256, "full")
            },
            "unadjusted_cohort_difference": float(
                ret[eligible & group].mean() - ret[eligible & ~group].mean()
            ),
            "gelu256_minus_dense_affine": {
                str(s): paired(correct[f"{s}_256"] - correct[f"{s}_affine_full"])
                for s in (peak, peak + 1)
            },
        }
        # Recovery scales differ because the trained scaffolds have different ceilings.
        draws = np.random.default_rng(61723).integers(0, len(ref), (4000, len(ref)))
        headroom = {}
        for slot, increase in extra.items():
            gap = (correct[f"{slot}_full"] - correct[f"{slot}_64"]).mean(1)
            change = increase.mean(1)
            den = gap[draws].mean(1)
            headroom[str(slot)] = {
                "headroom": estimate(gap),
                "fraction_recovered": float(change.mean() / gap.mean()) if gap.mean() > 0 else None,
                "ci95_only_if_all_denominators_positive": np.quantile(
                    change[draws].mean(1) / den, [0.025, 0.975]
                ).tolist()
                if np.all(den > 0)
                else None,
            }
        row["width64_to_full_headroom"] = headroom
        if "all_trained" in correct:
            row["over_optimized_all_shared"] = {
                str(w): paired(correct[f"{peak}_{w}"] - correct["all_trained"])
                for w in [64, 256, "full"]
            }
        rows[name] = row
    matched = matched_estimate(
        seq[eligible],
        group[eligible],
        cell[eligible],
        [q[eligible] for q in measures.values()],
        len(ref),
        1,
        names=list(measures),
    )
    result = {
        "dataset": ds,
        "n": len(ref),
        "first_archive_index": first,
        "fraction_units": True,
        "metrics": rows,
        "matched_cohort_interaction": matched,
    }
    (folder / "return_by_commitment.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    main(p.parse_args().dataset)
