"""Matched student and teacher anchor constructions at early and late solver times."""
import argparse
import json

import numpy as np

from depth_as_time.experiments.analysis.solver_query_common import RESULTS, ROOT, SPECIAL, paired


def run(ds):
    archive = (
        "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    )
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        s = f["s_tokens"]
        teacher = f["t_tokens"]
        steps = f["cross_steps"].tolist()
    with np.load(ROOT / f"{ds}_votes.npz") as f:
        top = f["ids"]
    order = np.sort(s, axis=1)
    k = 1 + (order[:, 1:] != order[:, :-1]).sum(1)
    out = {}
    for label, queries in [
        ("early", [4, 8, 16]),
        ("late", [32, 64, 96]),
        ("combined", [4, 8, 16, 32, 64, 96]),
    ]:
        out[label] = {}
        for cond in ["all", "transient"]:
            anchors = [s[:, i] for i in range(13)] + [
                teacher[:, steps.index(q - 2)] for q in queries
            ]
            rows = []
            for w in anchors:
                other = top != w[..., None]
                slots = other & (other.cumsum(2) < k[..., None])
                scores = []
                for q in queries:
                    y = teacher[:, steps.index(q)]
                    valid = (k <= 8) & ~np.isin(y, SPECIAL[ds])
                    if cond == "transient":
                        valid &= (y != teacher[:, 0]) & (y != teacher[:, -1])
                    hit = (w == y) | ((top == y[..., None]) & slots).any(2)
                    scores.append(
                        np.divide(
                            (hit & valid).sum(1),
                            valid.sum(1),
                            out=np.full(len(y), np.nan),
                            where=valid.sum(1) > 0,
                        )
                    )
                rows.append(scores)
            x = np.asarray(rows).transpose(2, 0, 1)
            x = x[np.isfinite(x).all((1, 2))]
            halves = np.array_split(np.arange(len(x)), 2)
            selected = []
            shared = np.empty((len(x), len(queries)))
            timed = shared.copy()
            control = shared.copy()
            coarse = shared.copy()
            teacher_fixed = shared.copy()
            for i, train in enumerate(halves):
                mean = x[train].mean(0)
                fixed = mean[:13].mean(1).argmax()
                fitted = mean[:13].argmax(0)
                tf = 13 + mean[13:].mean(1).argmax()
                test = halves[1 - i]
                shared[test] = x[test, fixed]
                timed[test] = x[test[:, None], fitted, np.arange(len(queries))]
                control[test] = (
                    x[
                        test[:, None],
                        13 + np.arange(len(queries)),
                        np.arange(len(queries)),
                    ]
                    - x[test, tf]
                )
                if label == "combined":
                    grouped = np.repeat(
                        [
                            mean[:13, :3].mean(1).argmax(),
                            mean[:13, 3:].mean(1).argmax(),
                        ],
                        3,
                    )
                    coarse[test] = x[test[:, None], grouped, np.arange(len(queries))]
                else:
                    coarse[test] = shared[test]
                teacher_fixed[test] = x[test, tf]
                selected.append([int(fixed), fitted.tolist()])
            out[label][cond] = {
                "n": len(x),
                "choices": selected,
                "student_common": paired(shared.mean(1)),
                "student_timed": paired(timed.mean(1)),
                "teacher_common": paired(teacher_fixed.mean(1)),
                "teacher_timed": paired((teacher_fixed + control).mean(1)),
                "student": paired((timed - shared).mean(1)),
                "teacher": paired(control.mean(1)),
                "coarse_over_common": paired((coarse - shared).mean(1)),
                "timed_over_coarse": paired((timed - coarse).mean(1)),
                "student_gain_over_native": paired((timed - x[:, 12]).mean(1)),
            }
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    r = {ds: run(ds) for ds in SPECIAL}
    (ROOT / "matched_clock.json").write_text(json.dumps(r, indent=2) + "\n")
