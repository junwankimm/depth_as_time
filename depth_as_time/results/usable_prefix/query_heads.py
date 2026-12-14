"""Does asking for a solver time justify reading a different student layer?"""

import argparse
import json

import numpy as np
import torch

from depth_as_time.pronoun_edit import hidden_states, load_model, read, task_condition
from depth_as_time.results.usable_prefix.assess import RESULTS, ROOT, SPECIAL, paired

QUERIES = (32, 64, 96, 127)


def hits(logits, targets, budget):
    # Obtain each row's Kth value. Resolve ties by ascending vocabulary ID.
    k = torch.as_tensor(budget, dtype=torch.long).clamp(max=8)
    vals = logits.topk(8).values
    cutoff = vals.gather(1, (k - 1)[:, None])
    available = k - (vals > cutoff).sum(-1)
    target = torch.as_tensor(targets.T.copy(), dtype=torch.long)
    scores = logits.gather(1, target)
    ok = scores > cutoff
    vocab = torch.arange(logits.shape[-1])
    for q in range(target.shape[1]):
        rows = torch.where(scores[:, q] == cutoff[:, 0])[0]
        if len(rows):
            precede = (
                (logits[rows] == cutoff[rows]) & (vocab < target[rows, q, None])
            ).sum(-1)
            ok[rows, q] = precede < available[rows]
    return ok.T.numpy()


def collect(ds):
    archive = (
        "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    )
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        s = f["s_tokens"]
        target = f["t_tokens"][:, [f["cross_steps"].tolist().index(q) for q in QUERIES]]
        initial = f["t_tokens"][:, 0]
    rng = torch.Generator().manual_seed(61453)
    model = load_model("FMLM-B-" + ds).eval()
    c = task_condition(model)
    rows = []
    for i, trace in enumerate(s):
        sort = np.sort(trace, axis=0)
        k = 1 + (sort[1:] != sort[:-1]).sum(0)
        states, _ = hidden_states(model, c, rng)
        content = (k <= 8) & ~np.isin(target[i], SPECIAL[ds])
        transient = content & (target[i] != initial[i]) & (target[i] != target[i, -1])
        row = []
        for d, h in enumerate(states):
            logits = read(model, h, c)[0]
            if d == 12:
                np.testing.assert_array_equal(logits.argmax(-1).numpy(), trace[-1])
            match = hits(logits, target[i], k)

            def summarize(subset, match=match):
                return np.divide(
                    (match & subset).sum(1),
                    subset.sum(1),
                    out=np.full(len(QUERIES), np.nan),
                    where=subset.sum(1) > 0,
                )

            row.append([summarize(content), summarize(transient)])
        rows.append(row)
        if (i + 1) % 16 == 0:
            print(ds, i + 1, flush=True)
    np.savez_compressed(ROOT / f"{ds}_heads.npz", scores=rows, queries=QUERIES)


def analyze(ds):
    with np.load(ROOT / f"{ds}_heads.npz") as f:
        raw = f["scores"]
    report = {}
    for c, cond in enumerate(["all", "transient"]):
        # Common sequence support across the three interior queries.
        val = raw[:, :, c, :3]
        val = val[np.isfinite(val).all((1, 2))]
        halves = np.array_split(np.arange(len(val)), 2)
        timed = np.zeros((len(val), 3))
        shared = timed.copy()
        selected = []
        for fold, train in enumerate(halves):
            mean = val[train].mean(0)
            byq = mean.argmax(0)
            fixed = int(mean.mean(1).argmax())
            test = halves[1 - fold]
            timed[test] = val[test[:, None], byq, np.arange(3)]
            shared[test] = val[test, fixed]
            selected.append({"common": fixed, "query": byq.tolist()})
        report[cond] = {
            "n": len(val),
            "fits": selected,
            "all_heads": np.mean(val, axis=0).tolist(),
            "timed": paired(timed.mean(1)),
            "common": paired(shared.mean(1)),
            "final": paired(val[:, -1].mean(1)),
            "timed_minus_common": paired((timed - shared).mean(1)),
            "timed_minus_final": paired((timed - val[:, -1]).mean(1)),
        }
    (ROOT / f"{ds}_heads.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        collect(a.ds)
    analyze(a.ds)
