"""Compare natural and midpoint verb states on exactly the same 62119 examples."""

import json

import numpy as np

from depth_as_time.pronoun_edit import OUT, vocab
from depth_as_time.summarize_pronoun_edit import estimate


def comparison(ds):
    def cases(condition):
        return json.loads((OUT / f"{ds}_{condition}_62119_cases.json").read_text())

    ordinary = cases("revision")
    midpoint = cases("ambiguous")
    index = {r["seq"]: i for i, r in enumerate(ordinary)}
    pick = np.array([index[r["seq"]] for r in midpoint])
    ids = vocab(ds)
    for i, m in zip(pick, midpoint, strict=True):
        r = ordinary[i]
        assert (r["subject_index"], r["verb_index"], r["verb"], r["wanted"]) == (
            m["j"],
            m["k"],
            m["old"],
            m["alt"],
        )
    with np.load(OUT / f"{ds}_revision_62119.npz") as f:
        natural = f["scores"][
            pick,
            list(f["actions"]).index("early"),
            list(f["metrics"]).index("prediction"),
        ]
    with np.load(OUT / f"{ds}_ambiguous_62119.npz") as f:
        base = f["scores"][:, list(f["actions"]).index("neutral"), 1]
        cross = f["scores"][:, list(f["actions"]).index("early"), 1]
    alt = np.array([ids[r["alt"]] for r in midpoint])
    old = np.array([ids[r["old"]] for r in midpoint])
    dual = (base == old) & (cross == alt)
    native = natural == alt
    return {
        "early_natural": estimate(native),
        "early_midpoint_both_worlds": estimate(dual),
        "paired_difference": estimate(dual.astype(int) - native),
        "counts_natural_only_midpoint_only_both_neither": [
            int(v.sum())
            for v in [native & ~dual, dual & ~native, dual & native, ~dual & ~native]
        ],
    }


if __name__ == "__main__":
    out = {ds: comparison(ds) for ds in ("LM1B", "OWT")}
    (OUT / "matched_states.json").write_text(json.dumps(out, indent=2) + "\n")
