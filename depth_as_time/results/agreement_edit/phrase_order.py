"""Does student depth predict order within a phrase beyond exact word identity?"""

import itertools
import json

import numpy as np

from depth_as_time.pronoun_edit import BASE, OUT, PAIRS, PRONOUNS, vocab
from depth_as_time.revise_marked_word import lexical


def measure(ds, path):
    v = vocab(ds)
    _, decoder = lexical(ds)
    keys = [(v[w], v[p[int(w in ("they", "we"))]]) for w in PRONOUNS for p in PAIRS]
    idx = {pair: i for i, pair in enumerate(keys)}
    with np.load(path) as f:
        st = f["s_tokens"]
        te = f["t_tokens"]
        assert (
            st.shape[0] == te.shape[0]
            and st.shape[-1] == te.shape[-1]
            and int(f["cross_steps"][-1]) == 127
        )

    def times(x):
        return ((x[:, :-1] != x[:, -1:]) * np.arange(1, x.shape[1])[None, :, None]).max(
            1
        )

    s, t = times(st), times(te)
    n = len(s)
    count = np.zeros((n, len(keys), 3, 3), dtype=int)
    allstudent = np.zeros(3, dtype=int)
    for i, row in enumerate(st[:, -1]):
        for j, pair in enumerate(itertools.pairwise(row)):
            if pair not in idx:
                continue
            nxt = decoder.get(int(row[j + 2]), "") if j + 2 < len(row) else ""
            if (
                nxt.startswith("##")
                if ds == "LM1B"
                else bool(nxt and nxt[0].isascii() and nxt[0].isalpha())
            ):
                continue
            a = int(np.sign(s[i, j] - s[i, j + 1])) + 1
            allstudent[a] += 1
            if not np.array_equal(row[j : j + 2], te[i, -1, j : j + 2]):
                continue
            b = int(np.sign(t[i, j] - t[i, j + 1])) + 1
            count[i, idx[pair], a, b] += 1
    teacher = count.sum(2)
    student = count.sum(3)
    diagonal = np.trace(count, axis1=-2, axis2=-1)

    def stat(w):
        pool = np.einsum("n,nlc->lc", w, teacher)[None] - w[:, None, None] * teacher
        nt = pool.sum(-1)
        ok = (nt > 0) * w[:, None]
        denom = (student.sum(-1) * ok).sum()
        if not denom:
            return (np.nan, np.nan, 0)
        cross = ((student * pool).sum(-1) / nt.clip(1) * ok).sum() / denom
        return ((diagonal * ok).sum() / denom, cross, denom)

    freq = np.ones(n, dtype=int)
    actual, null, support = stat(freq)
    rng = np.random.default_rng(62121)
    draws = []
    for _ in range(3000):
        a, b, _ = stat(np.bincount(rng.integers(0, n, n), minlength=n))
        if np.isfinite(a):
            draws.append(a - b)
    return {
        "archive": path.name,
        "sequences": n,
        "native_order_counts": allstudent.tolist(),
        "order_labels": ["subject_first", "tie", "verb_first"],
        "both_reference_pairs": int(count.sum()),
        "matched_support": int(support),
        "same_occurrence": actual,
        "other_sequence_same_phrase": null,
        "difference": actual - null,
        "paired_bootstrap_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    results = {}
    root = BASE / "results"
    for ds, base, second in [
        ("LM1B", "onestep", "LM1B_fresh128_cpu_61453"),
        ("OWT", "owt/onestep", "OWT_fresh128_cpu_assembled"),
    ]:
        results[ds] = [
            measure(ds, f)
            for f in [
                root / base / "stats.npz",
                root / "referee_development" / (second + ".npz"),
            ]
        ]
    (OUT / "phrase_order.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
