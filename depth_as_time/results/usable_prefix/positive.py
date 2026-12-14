"""Can the equal-budget timing assay detect actual teacher dynamics?"""

import json

import numpy as np

from depth_as_time.results.usable_prefix.assess import RESULTS, ROOT, SPECIAL, paired


def evaluate(ds):
    archive = (
        "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    )
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        path = f["s_tokens"]
        teacher = f["t_tokens"]
        steps = f["cross_steps"].tolist()
    with np.load(ROOT / f"{ds}_votes.npz") as f:
        top = f["ids"]
    order = np.sort(path, axis=1)
    k = 1 + (order[:, 1:] != order[:, :-1]).sum(1)
    reports = {}
    for cond in ["all", "transient"]:
        by_anchor = []
        for anchor in [30, 62, 94]:
            w = teacher[:, steps.index(anchor)]
            other = top != w[..., None]
            take = other & (other.cumsum(2) < k[..., None])
            by_query = []
            for q in [32, 64, 96]:
                y = teacher[:, steps.index(q)]
                ok = (w == y) | ((top == y[..., None]) & take).any(2)
                valid = (k <= 8) & ~np.isin(y, SPECIAL[ds])
                if cond == "transient":
                    valid &= (y != teacher[:, 0]) & (y != teacher[:, -1])
                score = np.divide(
                    (ok & valid).sum(1),
                    valid.sum(1),
                    out=np.full(len(y), np.nan),
                    where=valid.sum(1) > 0,
                )
                by_query.append(score)
            by_anchor.append(by_query)
        x = np.asarray(by_anchor).transpose(2, 0, 1)
        x = x[np.isfinite(x).all((1, 2))]
        matched = x[:, np.arange(3), np.arange(3)].mean(1)
        common = np.empty(len(x))
        halves = np.array_split(np.arange(len(x)), 2)
        for i, train in enumerate(halves):
            fixed = x[train].mean((0, 2)).argmax()
            ids = halves[1 - i]
            common[ids] = x[ids, fixed].mean(1)
        reports[cond] = {
            "n": len(x),
            "matched": paired(matched),
            "common": paired(common),
            "gain": paired(matched - common),
        }
    return reports


if __name__ == "__main__":
    report = {ds: evaluate(ds) for ds in SPECIAL}
    (ROOT / "positive.json").write_text(json.dumps(report, indent=2) + "\n")
