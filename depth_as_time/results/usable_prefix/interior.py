"""Equal-budget candidate access at three interior original-solver queries."""

import json

import numpy as np

from depth_as_time.results.usable_prefix.assess import RESULTS, ROOT, SPECIAL, paired


def evaluate(ds):
    with np.load(ROOT / f"{ds}_votes.npz") as f:
        top = f["ids"]
    archive = (
        "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    )
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        s = f["s_tokens"]
        t = f["t_tokens"]
        steps = f["cross_steps"].tolist()
    np.testing.assert_array_equal(s[:, -1], top[:, :, 0])
    sort = np.sort(s, axis=1)
    k = (sort[:, 1:] != sort[:, :-1]).sum(1) + 1
    report = {}
    for query in (32, 64, 96, 127):
        y = t[:, steps.index(query)]
        path = (s == y[:, None]).any(1)
        end = ((top == y[..., None]) & (np.arange(8) < k[..., None])).any(-1)
        content = ~np.isin(y, SPECIAL[ds])
        report[query] = {}
        for cond, subset in [
            ("all", content),
            ("transient", content & (y != t[:, 0]) & (y != t[:, -1])),
        ]:
            use = subset & (k <= 8)
            keep = use.sum(1) > 0
            if not keep.any():
                continue

            def score(v, use=use, keep=keep):
                return (v & use).sum(1)[keep] / use.sum(1)[keep]

            a = score(path)
            b = score(end)
            report[query][cond] = {
                "n_sequences": int(keep.sum()),
                "support": int(use.sum()),
                "total": int(subset.sum()),
                "path": paired(a),
                "final": paired(b),
                "path_minus_final": paired(a - b),
            }
    return report


if __name__ == "__main__":
    res = {ds: evaluate(ds) for ds in SPECIAL}
    (ROOT / "interior.json").write_text(json.dumps(res, indent=2) + "\n")
