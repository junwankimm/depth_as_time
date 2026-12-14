"""Can fixed votes from earlier layers improve a single guess of the original solver output?"""

import argparse
import json

import numpy as np
import torch

from depth_as_time.lib.cpu_model import hidden_states, load_model, read
from depth_as_time.experiments.sharing.mlp_only.component_share import task_condition
from depth_as_time.experiments.analysis.solver_query_common import RESULTS, ROOT, SPECIAL, paired


def collect(ds):
    archive = (
        "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    )
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        s = f["s_tokens"]
        y = f["t_tokens"][:, -1]
    rng = torch.Generator().manual_seed(61453)
    noise_rng = torch.Generator().manual_seed(61453)
    model = load_model("FMLM-B-" + ds).eval()
    c = task_condition(model)
    ids = []
    scores = []
    noises = []
    for trace in s:
        hs, _ = hidden_states(model, c, rng)
        logits = read(model, hs[-1], c)[0]
        lp, ties = logits.topk(8)
        # Strictly deterministic tie breaks reproduce the native output head.
        tied = (lp[:, :-1] == lp[:, 1:]).any(1) | (logits.eq(lp[:, -1:]).sum(1) > 1)
        if tied.any():
            ties[tied] = torch.argsort(logits[tied], descending=True, stable=True)[
                :, :8
            ]
            lp[tied] = logits[tied].gather(1, ties[tied])
        np.testing.assert_array_equal(ties[:, 0].numpy(), trace[-1])
        noise = torch.randn(
            1, model.config.model.length, model.vocab_size, generator=noise_rng
        )[0]
        ids.append(ties.numpy().astype(np.int32))
        scores.append(lp.numpy())
        noises.append(noise.gather(1, ties).numpy())
    np.savez_compressed(
        ROOT / f"{ds}_votes.npz",
        ids=ids,
        logits=scores,
        noise=noises,
        previous=s[:, 9:12],
        target=y,
    )


def fit(ds):
    with np.load(ROOT / f"{ds}_votes.npz") as f:
        ids = f["ids"]
        logits = f["logits"]
        noise = f["noise"]
        previous = f["previous"]
        y = f["target"]
    valid = ~np.isin(y, SPECIAL[ds])
    hit = ids == y[..., None]
    votes = [(ids == previous[:, d, :, None]).astype(np.float32) for d in range(3)]
    features = [np.zeros_like(logits), *votes, sum(votes) / 3]
    groups = {"noise": [0], "single": [1, 2, 3], "history": [4]}
    grid = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 8.0, -8.0]

    def quality(values):
        idx = values.argmax(2)
        correct = np.take_along_axis(hit, idx[..., None], axis=2)[..., 0]
        return (correct & valid).sum(1) / valid.sum(1)

    halves = np.array_split(np.arange(len(ids)), 2)
    native = quality(logits)
    out = {name: native.copy() for name in groups}
    best = {}
    held = {}
    for name, choices in groups.items():
        best[name] = [-np.inf, -np.inf]
        held[name] = [None, None]
    for a in grid:
        base = logits + a * noise
        for name, choices in groups.items():
            for v in choices:
                for b in [0.0] if v == 0 else grid:
                    acc = quality(base + b * features[v])
                    for fold, train in enumerate(halves):
                        mean = acc[train].mean()
                        if mean > best[name][fold]:
                            best[name][fold] = mean
                            test = halves[1 - fold]
                            out[name][test] = acc[test]
                            held[name][fold] = {"alpha": a, "beta": b, "vote": v}
    out["native"] = native
    out["top8_oracle"] = (hit.any(2) & valid).sum(1) / valid.sum(1)
    report = {name: paired(v) for name, v in out.items()}
    for a, b in [
        ("history", "noise"),
        ("single", "noise"),
        ("history", "single"),
        ("noise", "native"),
    ]:
        report[a + "_minus_" + b] = paired(out[a] - out[b])
    report["fits"] = held
    (ROOT / f"{ds}_votes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        collect(a.ds)
    fit(a.ds)
