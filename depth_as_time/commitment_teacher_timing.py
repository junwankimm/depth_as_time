"""Measure whether the compression advantage depends on original-solver lock time."""

import argparse
import json

import numpy as np

from depth_as_time.summarize_commitment_exchange import BASE, OUT


def locked(trace):
    # Index of the first stored answer that remains equal to the final answer.
    return ((trace[:, :-1] != trace[:, -1:]) * np.arange(1, trace.shape[1])[None, :, None]).max(1)


def regress(time, outcomes, cells, sequences, keep):
    time, outcomes, cells, sequences = [v[keep] for v in (time, outcomes, cells, sequences)]
    _, cell = np.unique(cells, return_inverse=True)
    starts = np.full(cell.max() + 1, np.iinfo(np.int32).max, dtype=np.int32)
    ends = np.full(cell.max() + 1, -1, dtype=np.int32)
    np.minimum.at(starts, cell, sequences)
    np.maximum.at(ends, cell, sequences)
    supported = (ends > starts)[cell]
    time, outcomes, cell = time[supported], outcomes[supported], cell[supported]
    n = np.bincount(cell)
    means = np.bincount(cell, weights=time) / np.maximum(n, 1)
    residual = time - means[cell]
    variation = np.bincount(cell, weights=residual**2)
    marginal = time - time.mean()

    def slope(x):
        return (x @ outcomes) / (x @ x) * 0.25

    support = {
        "supported_positions": len(time),
        "varying_time_positions": int((variation[cell] > 1e-14).sum()),
        "solver_query_percentiles": dict(
            zip(("p10", "p50", "p90"), np.quantile(time * 128, [0.1, 0.5, 0.9]).tolist())
        ),
        "within_stratum_sd_in_queries": float(residual.std() * 128),
    }
    return np.stack([slope(marginal), slope(residual)]), support


def main(ds):
    peak, special = (6, [0, 100, 101, 102, 103]) if ds == "LM1B" else (4, [50256, 50257])
    archive = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(BASE / "results/referee_development" / (archive + ".npz")) as f:
        native_depth = locked(f["s_tokens"])
        solver_time = f["cross_steps"][locked(f["t_tokens"])] / 128
        native, teacher = f["s_tokens"][:, -1], f["t_tokens"][:, -1]
    with np.load(OUT / f"{ds}_source_specificity_adjacent.npz") as f:
        np.testing.assert_array_equal(f["truth"], native)
        prob = f["confidence"]
    with np.load(OUT / f"{ds}_trained.npz") as f:
        np.testing.assert_array_equal(f["teacher"], teacher)
        outcomes = np.stack([f[f"{slot}_full"] == teacher for slot in (peak, peak + 1)], -1).astype(
            float
        )
    edges = json.loads((OUT / f"{ds}_exposure.json").read_text())["61570"]["confidence_edges"]
    cells = (native.astype(np.int64) * 13 + native_depth) * 5 + np.digitize(prob, edges)
    eligible = (native == teacher) & ~np.isin(native, special)
    seq = np.broadcast_to(np.arange(len(native))[:, None], native.shape)[eligible]
    args = [v[eligible] for v in (solver_time, outcomes, cells)] + [seq]
    estimate, support = regress(*args, np.ones(len(seq), bool))
    loo = np.stack([regress(*args, seq != j)[0] for j in range(len(native))])
    result = {
        "eligible_positions": len(seq),
        **support,
        "n": len(native),
        "interval": "95% normal sequence jackknife refitting strata",
        "per_solver_queries": 32,
    }
    for i, label in enumerate(("marginal", "stratified")):
        vals = np.r_[estimate[i], estimate[i, 0] - estimate[i, 1]]
        rep = np.column_stack([loo[:, i], loo[:, i, 0] - loo[:, i, 1]])
        se = rep.std(0) * np.sqrt(len(native) - 1)
        result[label] = {
            k: {"mean": float(v), "ci": [float(v - 1.96 * s), float(v + 1.96 * s)]}
            for k, v, s in zip(("peak_retention", "successor_retention", "advantage"), vals, se)
        }
    (OUT / f"{ds}_teacher_timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["LM1B", "OWT"])
    main(parser.parse_args().dataset)
