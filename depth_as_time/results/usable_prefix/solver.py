"""Do visited word IDs recover the full solver's endpoint beyond final-head alternatives?"""

import argparse
import json

import numpy as np
import torch

from depth_as_time.pronoun_edit import hidden_states, load_model, read, task_condition
from depth_as_time.results.usable_prefix.assess import RESULTS, ROOT, SPECIAL, paired


def run(ds):
    archive = (
        "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    )
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        s = f["s_tokens"]
        y = f["t_tokens"][:, -1]
    m = load_model("FMLM-B-" + ds).eval()
    c = task_condition(m)
    rng = torch.Generator().manual_seed(61453)
    results = {"all": [], "content": []}
    metrics = [
        "native",
        "path",
        "final",
        "same_both",
        "path_only",
        "final_only",
        "recent_two",
        "final_two",
        "rule",
        "rule_runner",
        "selector_fraction",
    ]
    for i, (trace, answer) in enumerate(zip(s, y, strict=True)):
        hs, _ = hidden_states(m, c, rng)
        logits = read(m, hs[-1], c)[0]
        native = logits.argmax(-1).numpy()
        np.testing.assert_array_equal(native, trace[-1])
        # Full-vocabulary target rank exactly matches descending logit and ascending ID tie break.
        pos = torch.arange(len(answer))
        a = torch.from_numpy(answer.astype(np.int64))
        wanted = logits[pos, a][:, None]
        gt = (logits > wanted).sum(1)
        ties = ((logits == wanted) & (torch.arange(logits.size(1)) < a[:, None])).sum(1)
        rank = (1 + gt + ties).numpy()
        native_ok = native == answer
        np.testing.assert_array_equal(rank == 1, native_ok)
        logits[pos, torch.from_numpy(native.astype(np.int64))] = -torch.inf
        second = logits.argmax(-1).numpy()
        sorted_ids = np.sort(trace, axis=0)
        k = 1 + (sorted_ids[1:] != sorted_ids[:-1]).sum(0)
        path = (trace == answer).any(0)
        final = rank <= k
        differs = trace != native
        j = (differs * np.arange(1, len(trace) + 1)[:, None]).max(0) - 1
        recent = np.where(j >= 0, trace[j.clip(0), np.arange(len(j))], second)
        flip = (
            (trace[-2] != native) & (trace[-2] == trace[-3]) & (trace[-2] == trace[-4])
        )
        obs = [
            native_ok,
            path,
            final,
            path & final,
            path & ~final,
            final & ~path,
            native_ok | (recent == answer),
            rank <= 2,
            np.where(flip, recent, native) == answer,
            np.where(flip, second, native) == answer,
            flip,
        ]
        for name, keep in [
            ("all", np.ones(len(answer), bool)),
            ("content", ~np.isin(answer, SPECIAL[ds])),
        ]:
            results[name].append(
                [float(v[keep].mean()) for v in obs] + [float(k[keep].mean())]
            )
        if (i + 1) % 24 == 0:
            print(ds, i + 1, flush=True)
    summary = {}
    for name, values in results.items():
        obs = dict(zip(metrics + ["budget"], np.asarray(values).T, strict=True))
        summary[name] = {key: paired(value) for key, value in obs.items()}
        for a, b in [
            ("path", "final"),
            ("recent_two", "final_two"),
            ("rule", "native"),
            ("rule", "rule_runner"),
        ]:
            summary[name][a + "_minus_" + b] = paired(obs[a] - obs[b])
    np.savez_compressed(
        ROOT / f"{ds}_solver.npz",
        all=results["all"],
        content=results["content"],
        metrics=metrics + ["budget"],
    )
    (ROOT / f"{ds}_solver.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        run(a.ds)
