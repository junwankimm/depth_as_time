"""Matched same-word sources, intervened separately, with shared untouched recipients."""

import argparse

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.component_share import task_condition

OUT = BASE / "results/commitment_exchange"


def match(truth, confidence, commit, depth, specials):
    # The sparse same-type supports are small. Rectangular assignment gives maximum
    # cardinality first, then minimum total distance under the declared metric.
    from scipy.optimize import linear_sum_assignment

    valid = ~np.isin(truth, specials)
    a = np.flatnonzero(valid & (commit == depth))
    b = np.flatnonzero(valid & (commit > depth))
    early = []
    late = []
    for w in np.intersect1d(truth[a], truth[b]):
        x = a[truth[a] == w]
        y = b[truth[b] == w]
        distance = np.abs(confidence[x, None] - confidence[y]) + np.abs(x[:, None] - y) / (
            len(truth) - 1
        )
        i, j = linear_sum_assignment(distance)
        early.extend(x[i])
        late.extend(y[j])
    return np.asarray(early, dtype=int), np.asarray(late, dtype=int)


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model("FMLM-B-" + ds)
    peak, dc, ns, specials = (
        (6, 5, (16, 32), [0, 100, 101, 102, 103]) if ds == "LM1B" else (4, 3, (6, 12), [50256, 50257])
    )
    seq = model.config.model.length
    c = task_condition(model)
    for seed, n in zip([61572, 61573], ns):
        rng = torch.Generator().manual_seed(seed)
        rows = []
        for index in range(n):
            z = torch.randn(1, seq, model.vocab_size, generator=rng)
            h = model.vocab_embed(z)
            rot = model.rotary_emb(h)

            def run_block(j, state, rot=rot):
                return model.blocks[j](state, rot, c=c, use_jvp_attn=True)

            def head(state):
                logits = model.output_layer(state, c).float()
                return (30 * torch.tanh(logits / 30)).log_softmax(-1)

            with torch.autocast("cpu", dtype=torch.bfloat16):
                cache = [h]
                for j in range(12):
                    cache.append(run_block(j, cache[-1]))
                ref = head(cache[-1])
                truth = ref[0].argmax(-1)
                token = torch.stack([head(v)[0].argmax(-1) for v in cache[:-1]])
                conf = ref[0].amax(-1).exp()
                commit = ((token != truth) * torch.arange(1, 13)[:, None]).amax(0)
                a, b = match(truth.numpy(), conf.numpy(), commit.numpy(), peak + 1, specials)
                native = cache[peak + 1]

                def substitute(module, args, output):
                    return model.blocks[dc].mlp(args[0])

                handle = model.blocks[peak].mlp.register_forward_hook(substitute)
                try:
                    donor = run_block(peak, cache[peak])
                finally:
                    handle.remove()
                delta = donor - native
                norm = delta[0].float().norm(dim=-1)
                source = np.zeros(seq, np.int8)
                source[a] = 1
                source[b] = 2
                pair = np.full(seq, -1, np.int32)
                pair[a] = np.arange(len(a))
                pair[b] = np.arange(len(a))
                target = torch.arange(seq)
                record = {
                    "source": source,
                    "pair": pair,
                    "truth": truth.numpy().astype(np.int32),
                    "confidence": conf.numpy(),
                    "commit": commit.numpy().astype(np.int8),
                    "norm": norm.numpy(),
                }
                for scaled in (False, True):
                    shared = torch.minimum(norm[a], norm[b])
                    for side, ids in [("peak", a), ("later", b)]:
                        state = native.clone()
                        if scaled:
                            factor = (shared / norm[ids].clamp_min(1e-20))[None, :, None]
                            state[:, ids] = native[:, ids] + factor * delta[:, ids]
                            torch.testing.assert_close(
                                (state[:, ids] - native[:, ids]).float().norm(dim=-1)[0],
                                shared,
                                rtol=1e-4,
                                atol=1e-4,
                            )
                        else:
                            state[:, ids] = donor[:, ids]
                        for j in range(peak + 1, 12):
                            state = run_block(j, state)
                        lp = head(state)
                        damage = torch.stack(
                            [
                                ref[0, target, truth] - lp[0, target, truth],
                                (lp[0].argmax(-1) != truth).float(),
                            ],
                            dim=-1,
                        )
                        if len(ids) == 0:
                            torch.testing.assert_close(damage, torch.zeros_like(damage), atol=0, rtol=0)
                        record[side + ("_scaled" if scaled else "_raw")] = damage.numpy()
                rows.append(record)
            if (index + 1) % 4 == 0:
                print(ds, seed, index + 1, flush=True)
        np.savez_compressed(
            OUT / f"{ds}_sources_{seed}.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]}
        )
    print(ds, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["LM1B", "OWT"])
    main(parser.parse_args().dataset)
