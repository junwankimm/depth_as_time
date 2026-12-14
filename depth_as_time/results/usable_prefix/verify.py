"""Check ranks and matching budgets independently; transfer layer choices between corpora."""

import json

import numpy as np

from depth_as_time.results.usable_prefix.assess import RESULTS, ROOT, SPECIAL, paired


def run(ds, source):
    arch = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(RESULTS / "referee_development" / (arch + ".npz")) as f:
        s = f["s_tokens"]
        y = f["t_tokens"][:, -1]
    with np.load(ROOT / f"{ds}_votes.npz") as f:
        top = f["ids"]
        np.testing.assert_array_equal(top[:, :, 0], s[:, -1])
    rank = top == y[..., None]
    content = ~np.isin(y, SPECIAL[ds])
    oracle = ((rank.any(2) & content).sum(1) / content.sum(1)).mean()
    vote = json.loads((ROOT / f"{ds}_votes.json").read_text())
    np.testing.assert_allclose(oracle, vote["top8_oracle"]["mean"])
    path = (s == y[:, None]).any(1)
    sol = json.loads((ROOT / f"{ds}_solver.json").read_text())["content"]
    np.testing.assert_allclose(
        ((path & content).sum(1) / content.sum(1)).mean(), sol["path"]["mean"]
    )
    # Count genuinely linguistic alternatives in both lists, removing all special IDs.
    sort = np.sort(s, axis=1)
    uniq = np.ones_like(sort, dtype=bool)
    uniq[:, 1:] = sort[:, 1:] != sort[:, :-1]
    k = (uniq & ~np.isin(sort, SPECIAL[ds])).sum(1)
    ordinary = ~np.isin(top, SPECIAL[ds])
    available = ordinary.sum(2)
    valid = (k <= available) & (k > 0) & content
    final = (rank & ordinary & (ordinary.cumsum(2) <= k[..., None])).any(2)

    def rates(v):
        return (v & valid).sum(1) / valid.sum(1)

    out = {
        "content_candidates": {
            "support": int(valid.sum()),
            "total": int(content.sum()),
            "difference": paired(rates(path) - rates(final)),
        }
    }
    with np.load(ROOT / f"{ds}_heads.npz") as f:
        scores = f["scores"]
    choices = json.loads((ROOT / f"{source}_heads.json").read_text())
    interior = json.loads((ROOT / "interior.json").read_text())[ds]
    for c, name in enumerate(["all", "transient"]):
        for j, q in enumerate([32, 64, 96]):
            # Integer-budget full-vocabulary ranks must match top-8 IDs saved independently.
            np.testing.assert_allclose(
                np.nanmean(scores[:, 12, c, j]), interior[str(q)][name]["final"]["mean"]
            )
        val = scores[:, :, c, :3]
        val = val[np.isfinite(val).all((1, 2))]
        m = np.asarray(choices[name]["all_heads"])
        fixed = int(m.mean(1).argmax())
        chosen = m.argmax(0)
        out[name] = {
            "source": source,
            "common": fixed,
            "selected": chosen.tolist(),
            "transferred_increment": paired(
                (val[:, chosen, np.arange(3)] - val[:, fixed]).mean(1)
            ),
        }
    return out


if __name__ == "__main__":
    out = {ds: run(ds, source) for ds, source in [("LM1B", "OWT"), ("OWT", "LM1B")]}
    (ROOT / "verified_controls.json").write_text(json.dumps(out, indent=2) + "\n")
