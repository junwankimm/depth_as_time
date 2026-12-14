"""Hold source pairs and injected magnitudes fixed across two intervention blocks."""

import argparse

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.commitment_peer_sources import OUT
from depth_as_time.component_share import task_condition


def adjacent_pairs(token, conf, depth, first_depth, specials):
    from scipy.optimize import linear_sum_assignment

    groups = [
        np.flatnonzero((depth == d) & ~np.isin(token, specials)) for d in (first_depth, first_depth + 1)
    ]
    pairs = [[], []]
    for word in np.intersect1d(token[groups[0]], token[groups[1]]):
        x, y = [g[token[g] == word] for g in groups]
        gap = np.abs(conf[x, None] - conf[y])
        distance = gap + np.abs(x[:, None] - y) / (len(token) - 1)
        # A forbidden edge costs more than any total feasible cost.
        cost = np.where(gap <= 0.05, distance, 3 * (max(len(x), len(y)) + 1))
        a, b = linear_sum_assignment(cost)
        ok = gap[a, b] <= 0.05
        pairs[0].extend(x[a[ok]])
        pairs[1].extend(y[b[ok]])
    return [np.asarray(g, dtype=int) for g in pairs]


@torch.inference_mode()
def collect(ds, caliper=False, adjacent=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model("FMLM-B-" + ds)
    peak, donor = (6, 5) if ds == "LM1B" else (4, 3)
    sites = (peak, peak + 1)
    seed = 61453 if adjacent else 61573
    rng = torch.Generator().manual_seed(seed)
    condition = task_condition(model)
    length = model.config.model.length
    records = []
    if adjacent:
        archive = "LM1B_fresh128_cpu_61453.npz" if ds == "LM1B" else "OWT_fresh128_cpu_assembled.npz"
        with np.load(BASE / "results/referee_development" / archive) as saved:
            assert seed == int(saved["seed"])
            traces = saved["s_tokens"]
            truth, teacher = traces[:, -1], saved["t_tokens"][:, -1]
            depth = ((traces[:, :-1] != truth[:, None, :]) * np.arange(1, 13)[None, :, None]).max(1)
        sources = np.zeros_like(truth, dtype=np.int8)
        confidence = np.zeros_like(truth, dtype=np.float32)
    else:
        with np.load(OUT / f"{ds}_sources_{seed}.npz") as saved:
            truth = saved["truth"]
            sources = saved["source"]
            pairs = saved["pair"]
            confidence = saved["confidence"]
    active_sources = np.zeros_like(sources)
    for row, source_mask in enumerate(sources):
        noise = torch.randn(1, length, model.vocab_size, generator=rng)
        state = model.vocab_embed(noise)
        rotary = model.rotary_emb(state)

        def run(block, hidden, rotary=rotary):
            return block(hidden, rotary, c=condition, use_jvp_attn=True)

        def read(hidden):
            logits = model.output_layer(hidden, condition).float()
            return (30 * torch.tanh(logits / 30)).log_softmax(-1)[0]

        with torch.autocast("cpu", dtype=torch.bfloat16):
            cache = [state]
            for block in model.blocks:
                cache.append(run(block, cache[-1]))
            ref = read(cache[-1])
            final = ref.argmax(-1)
            np.testing.assert_array_equal(final.numpy(), truth[row])
            if adjacent:
                confidence[row] = ref.amax(-1).exp().numpy()
                specials = [0, 100, 101, 102, 103] if ds == "LM1B" else [50256, 50257]
                ids = adjacent_pairs(truth[row], confidence[row], depth[row], peak + 1, specials)
                for side, indices in enumerate(ids, start=1):
                    sources[row, indices] = side
            else:
                ids = []
                for side in (1, 2):
                    pos = np.flatnonzero(source_mask == side)
                    ids.append(pos[pairs[row, pos].argsort()])
            np.testing.assert_array_equal(truth[row, ids[0]], truth[row, ids[1]])
            if caliper:
                close = np.abs(confidence[row, ids[0]] - confidence[row, ids[1]]) <= 0.05
                ids = [v[close] for v in ids]
            for side, indices in enumerate(ids, start=1):
                active_sources[row, indices] = side
            baseline = ref[torch.arange(length), final]
            deltas = []
            for site in sites:
                block = model.blocks[site]
                hook = block.mlp.register_forward_hook(
                    lambda mod, args, out: model.blocks[donor].mlp(args[0])
                )
                try:
                    deltas.append(run(block, cache[site]) - cache[site + 1])
                finally:
                    hook.remove()
            strengths = torch.stack(
                [delta[0, idx].float().norm(dim=-1) for delta in deltas for idx in ids]
            )
            common = strengths.amin(0)
            scores = []
            for index, site in enumerate(sites):
                for side, idx in enumerate(ids):
                    h = cache[site + 1].clone()
                    factor = common / strengths[2 * index + side].clamp_min(1e-20)
                    h[0, idx] += factor[:, None] * deltas[index][0, idx]
                    torch.testing.assert_close(
                        (h - cache[site + 1])[0, idx].norm(dim=-1), common, rtol=1e-4, atol=1e-4
                    )
                    for block in model.blocks[site + 1 :]:
                        h = run(block, h)
                    logp = read(h)
                    metrics = [
                        baseline - logp[torch.arange(length), final],
                        (logp.argmax(-1) != final).float(),
                    ]
                    if adjacent:
                        target = torch.from_numpy(teacher[row].astype(np.int64))
                        metrics.append(
                            ref[torch.arange(length), target] - logp[torch.arange(length), target]
                        )
                    scores.append(torch.stack(metrics, dim=-1).numpy())
            records.append(np.stack(scores).reshape(2, 2, length, -1))
    tag = "_caliper" if caliper else ""
    if adjacent:
        tag = "_adjacent"
    np.savez_compressed(
        OUT / f"{ds}_source_specificity{tag}.npz",
        scores=np.stack(records),
        truth=truth,
        source=sources,
        active=active_sources,
        confidence=confidence,
        seed=seed,
        sites=sites,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["LM1B", "OWT"])
    parser.add_argument("--caliper", action="store_true")
    parser.add_argument("--adjacent", action="store_true")
    args = parser.parse_args()
    collect(args.dataset, args.caliper, args.adjacent)
