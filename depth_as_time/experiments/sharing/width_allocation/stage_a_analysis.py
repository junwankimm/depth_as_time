"""Stage A: compare block-importance criteria with the 12-position width-allocation utility.

Utility (Fig. 6 of the paper): for each block b, the held-out mean gain in native-token
agreement (pp) and the reduction in endpoint KL obtained by giving block b width 768 while
every other MLP keeps width 512 (results/commitment_policy/width_sweep, confirmation split).
Criteria come only from the uncompressed released FMLM (cached archives, plus the per-block
forward statistics of stage_a_block_stats.py when available). Positive = predicted important.

Usage (CPU, NumPy/SciPy only; run from the repository root):
  python -m depth_as_time.experiments.sharing.width_allocation.stage_a_analysis \
      [--block-stats $FLM_OUT_DIR/stage_a/stage_a_block_stats.json] [--skip-stability]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from depth_as_time.lib.paths import RESULTS as RES
SPECIAL = {"LM1B": (0, 100, 101, 102, 103), "OWT": (50256, 50257)}
DONOR_SUMMARY = RES / "stage_a/donor_damage_summary.json"  # output of probe_donor_damage.py
RNG_SEED = 20261201


def utility(ds):
    meta = json.loads((RES / f"commitment_policy/width_sweep/{ds}.json").read_text())
    with np.load(RES / f"commitment_policy/width_sweep/{ds}.npz") as f:
        scores = f["scores"][meta["validation_prefix_n"]:]  # (n, 13, [kl, native, solver])
    agree = 100 * (scores[:, 1:, 1] - scores[:, :1, 1])  # pp gain over uniform width
    kl = scores[:, :1, 0] - scores[:, 1:, 0]  # KL reduction over uniform width
    return {"agree": agree, "kl": kl}, meta


def trace_histograms(ds):
    """Commitment and churn counts per block from the discovery full-query trajectories."""
    path = RES / ("onestep" if ds == "LM1B" else "owt/onestep") / "stats.npz"
    with np.load(path) as f:
        tokens = np.moveaxis(f["s_tokens"], 1, 0)  # depth, sequence, position
    final = tokens[-1]
    valid = ~np.isin(final, SPECIAL[ds])
    commit = np.zeros(final.shape, int)
    for d in range(len(tokens) - 1):
        commit[tokens[d] != final] = d + 1
    hist = np.array([((commit == d) & valid).sum() for d in range(13)])
    churn = np.array([((tokens[d + 1] != tokens[d]) & valid).sum() for d in range(12)])
    per_seq_commit = np.stack([((commit == d) & valid).sum(1) for d in range(13)], 1)
    per_seq_churn = np.stack([((tokens[d + 1] != tokens[d]) & valid).sum(1) for d in range(12)], 1)
    return hist, churn, per_seq_commit, per_seq_churn, int(valid.sum()), tokens.shape[1]


def criteria(ds, block_stats):
    out = {}
    hist, churn, _, _, positions, nseq = trace_histograms(ds)
    out["commitment cohort (block b -> depth b+1)"] = hist[1:] / positions
    out["adjacent argmax churn"] = churn / positions
    blocks = json.loads((RES / f"blocks/{ds.lower()}/summary.json").read_text())
    update, norm = np.array(blocks["update_norm"]), np.array(blocks["norm"])
    out["residual update norm"] = update
    out["relative residual update"] = update / norm[:-1]
    swap = np.array(blocks["swap_kl"])
    out["mean swap KL (block b replaced by each other block)"] = np.array(
        [np.mean([swap[i, j] for j in range(12) if j != i]) for i in range(12)])
    meta = json.loads((RES / f"commitment_policy/width_sweep/{ds}.json").read_text())
    out["local reconstruction error (width-sweep proxy)"] = np.array(meta["local_error_reduction"])
    donor = next(m for m in json.loads(DONOR_SUMMARY.read_text())["models"] if m["teacher"].endswith(ds))
    kl = np.full(12, np.nan)
    dmg = np.full(12, np.nan)
    for row in donor["ranking"]["rows"]:
        if row["self_identity"] or row["recipient"] == donor["donor"]:
            continue
        kl[row["recipient"]] = row["mean_kl"]
        dmg[row["recipient"]] = row["mean_argmax_damage"]
    out[f"donor-MLP substitution KL (donor {donor['donor']} excluded)"] = kl
    out[f"donor-MLP substitution argmax damage (donor {donor['donor']} excluded)"] = dmg
    if block_stats is not None:
        s = block_stats[ds]
        out["MLP branch output norm"] = np.array(s["mlp_norm"])
        out["attention branch output norm"] = np.array(s["attn_norm"])
        out["relative residual update (fresh)"] = np.array(s["relative_update"])
        out["single-block skip KL"] = np.array(s["skip_kl"])
        out["single-block skip argmax damage"] = 1 - np.array(s["skip_agree"])
        c = np.array(s["commit_counts_by_depth"])
        out["commitment cohort (fresh noise)"] = c[1:] / s["non_special_positions"]
        out["adjacent argmax churn (fresh noise)"] = np.array(s["churn_counts_by_block"]) / s["non_special_positions"]
    b = np.arange(12, dtype=float)
    out["depth heuristic: later block"] = b
    out["depth heuristic: earlier block"] = -b
    out["depth heuristic: closer to middle"] = -np.abs(b - 5.5)
    return out, nseq


def evaluate(crit, util, rng):
    ok = ~np.isnan(crit)
    mean = util.mean(0)
    rho = spearmanr(crit[ok], mean[ok]).statistic
    pick = int(np.nanargmax(np.where(ok, crit, -np.inf)))
    best = int(mean.argmax())
    top3_c = set(np.argsort(-np.where(ok, crit, -np.inf))[:3].tolist())
    top3_u = set(np.argsort(-mean)[:3].tolist())
    n = len(util)
    ix = rng.integers(0, n, (5000, n))
    boot = util[ix].mean(1)  # (B, 12)
    boot_rho = np.array([spearmanr(crit[ok], m[ok]).statistic for m in boot])
    return {
        "spearman": float(rho),
        "spearman_ci95": np.quantile(boot_rho, [.025, .975]).tolist(),
        "n_positions": int(ok.sum()),
        "selected_block": pick,
        "utility_best_block": best,
        "top1_hit": pick == best,
        "top1_hit_bootstrap_rate": float((boot.argmax(1) == pick).mean()),
        "top3_overlap": len(top3_c & top3_u),
        "best_in_criterion_top2": best in set(np.argsort(-np.where(ok, crit, -np.inf))[:2].tolist()),
        "best_in_criterion_top3": best in top3_c,
        "selected_utility": float(mean[pick]),
        "selected_rank": int((mean > mean[pick]).sum() + 1),
        "random_utility": float(mean.mean()),
        "oracle_utility": float(mean.max()),
        "selected_minus_random": float(mean[pick] - mean.mean()),
        "selected_minus_random_ci95": np.quantile(boot[:, pick] - boot.mean(1), [.025, .975]).tolist(),
    }


def stability(ds, util_mean):
    """Selection vs. number of calibration sequences, pooling every archived full-trace stream."""
    from depth_as_time.experiments.sharing.width_allocation import selector_stability as mod
    pools = {"permanent": [], "adjacent_churn": []}
    streams = []
    for label, seed, path, key, axis in mod.sources(ds):
        _, m = mod.load(ds, path, key, axis)
        for rule, counts in m["non_special"].items():
            pools[rule].append(counts)
        streams.append((label, int(seed)))
    rng = np.random.default_rng(RNG_SEED)
    out = {"streams": streams}
    for rule, parts in pools.items():
        counts = np.concatenate(parts)
        first = 0 if rule == "permanent" else 1
        rows = {}
        for budget in (1, 2, 4, 8, 16, 32):
            draws = 20000
            chosen = np.stack([rng.choice(len(counts), budget, replace=False) for _ in range(draws)])
            totals = counts[chosen].sum(1)
            unique = (totals == totals.max(1, keepdims=True)).sum(1) == 1
            depth = totals.argmax(1) + first
            block = np.where(unique & (depth > 0), depth - 1, -1)
            freq = np.bincount(block + 1, minlength=13) / draws  # index 0 = abstain
            gain = np.where(block >= 0, util_mean[np.clip(block, 0, 11)], np.nan)
            rows[budget] = {
                "pooled_sequences": len(counts),
                "draws": draws,
                "abstain_rate": float(freq[0]),
                "block_frequency": {str(b): float(freq[b + 1]) for b in range(12) if freq[b + 1] > 0},
                "expected_agreement_gain_when_selected": float(np.nanmean(gain)),
            }
        out[rule] = rows
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block-stats", type=Path)
    p.add_argument("--out", type=Path, default=RES / "stage_a/stage_a_summary.json")
    p.add_argument("--skip-stability", action="store_true",
                   help="skip the pooled selector-stability resampling, which needs every archived "
                        "trajectory stream (see selector_stability.py)")
    a = p.parse_args()
    stats = json.loads(a.block_stats.read_text()) if a.block_stats else None
    result = {}
    for ds in ("LM1B", "OWT"):
        util, meta = utility(ds)
        crits, nseq = criteria(ds, stats)
        result[ds] = {
            "utility_mean": {k: v.mean(0).tolist() for k, v in util.items()},
            "confirmation_n": len(util["agree"]),
            "commitment_slot_used_in_paper": meta["commitment_slot"],
            "trace_sequences_for_cached_criteria": nseq,
            "criteria": {},
        }
        for name, crit in crits.items():
            result[ds]["criteria"][name] = {
                "values": [None if np.isnan(x) else float(x) for x in crit],
                **{u: evaluate(crit, util[u], np.random.default_rng(RNG_SEED)) for u in util},
            }
        if not a.skip_stability:
            result[ds]["stability"] = stability(ds, util["agree"].mean(0))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for ds, r in result.items():
        print(f"\n{ds}  utility(agree pp) =", np.round(r["utility_mean"]["agree"], 2).tolist())
        print(f"{'criterion':62s} {'rho_agr':>7s} {'rho_kl':>7s} pick best hit top3 sel-rand(pp) rank")
        for name, c in r["criteria"].items():
            g, k = c["agree"], c["kl"]
            print(f"{name[:62]:62s} {g['spearman']:7.2f} {k['spearman']:7.2f} {g['selected_block']:4d} "
                  f"{g['utility_best_block']:4d} {str(g['top1_hit'])[0]:>3s} {g['top3_overlap']:4d} "
                  f"{g['selected_minus_random']:8.2f} {g['selected_rank']:4d}")
        for rule in ("permanent", "adjacent_churn") if "stability" in r else ():
            print(rule, {b: (round(1 - v["abstain_rate"], 3), v["block_frequency"]) for b, v in
                         r["stability"][rule].items()})


if __name__ == "__main__":
    main()
