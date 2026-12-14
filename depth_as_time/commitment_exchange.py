"""Randomized per-token substitution of the actual structural sharing donor."""

import argparse

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, evaluate, load_model
from depth_as_time.component_share import task_condition

OUT = BASE / "results/commitment_exchange"


@torch.inference_mode()
def collect(ds):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model("FMLM-B-" + ds)
    peak, donor, counts = (6, 5, (16, 32)) if ds == "LM1B" else (4, 3, (6, 12))
    sites = [0, peak, peak + 1]
    seq = model.config.model.length
    c = task_condition(model)
    for seed, n in zip([61570, 61571], counts):
        noise = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed + 100)
        rows = []
        for rowno in range(n):
            z = torch.randn(1, seq, model.vocab_size, generator=noise)
            h = model.vocab_embed(z)
            rot = model.rotary_emb(h)
            masks = torch.from_numpy(rng.random((2, seq)) < 0.5)

            def block(j, state, rot=rot):
                return model.blocks[j](state, rot, c=c, use_jvp_attn=True)

            def readout(state):
                raw = model.output_layer(state, c).float()
                return (30 * torch.tanh(raw / 30)).log_softmax(-1)

            with torch.autocast("cpu", dtype=torch.bfloat16):
                cached = [h]
                for j in range(12):
                    cached.append(block(j, cached[-1]))
                ref = readout(cached[-1])
                ids = torch.stack([readout(state).argmax(-1)[0] for state in cached])
                truth = ids[-1]
                conf = ref.max(-1).values.exp()[0]
                commit = ((ids[:-1] != truth) * torch.arange(1, 13)[:, None]).amax(0)
                if rowno == 0:
                    with torch.autocast("cpu", enabled=False):
                        native, _ = evaluate(model, z, 0.0, 1.0)
                    torch.testing.assert_close(ref, native, atol=0, rtol=0)
                prob = ref.exp()
                ref_nll = -ref[0, torch.arange(seq), truth]

                def measure(lp, truth=truth, ref_nll=ref_nll, prob=prob, ref=ref):
                    return torch.stack(
                        [
                            -lp[0, torch.arange(seq), truth] - ref_nll,
                            (lp.argmax(-1)[0] != truth).float(),
                            (prob * (ref - lp)).sum(-1)[0],
                        ],
                        dim=-1,
                    )

                record = {
                    "truth": truth.numpy().astype(np.int32),
                    "conf": conf.numpy(),
                    "commit": commit.numpy().astype(np.int8),
                }
                for site in sites:
                    mlp = model.blocks[site].mlp
                    # The recipient MLP's native output is the hook input baseline. The donor
                    # is always a different module evaluated on the same actual recipient input.
                    outputs = []

                    def capture(module, args, out, outputs=outputs):
                        outputs.append((out, model.blocks[donor].mlp(args[0])))

                    handle = mlp.register_forward_hook(capture)
                    try:
                        reconstructed = block(site, cached[site])
                    finally:
                        handle.remove()
                    torch.testing.assert_close(reconstructed, cached[site + 1], atol=0, rtol=0)
                    original, alternative = outputs[0]
                    metrics = []
                    for mask in [
                        torch.ones(seq, dtype=torch.bool),
                        masks[0],
                        ~masks[0],
                        masks[1],
                        ~masks[1],
                    ]:
                        changed = torch.where(mask[None, :, None], alternative, original)
                        handle = mlp.register_forward_hook(lambda mod, args, out, value=changed: value)
                        try:
                            state = block(site, cached[site])
                        finally:
                            handle.remove()
                        for k in range(site + 1, 12):
                            state = block(k, state)
                        metrics.append(measure(readout(state)))
                    mixed0 = []
                    mixed1 = []
                    for j, m in enumerate(masks):
                        a, b = metrics[1 + 2 * j : 3 + 2 * j]
                        mixed0.append(torch.where(m[:, None], b, a))
                        mixed1.append(torch.where(m[:, None], a, b))
                    u0 = torch.stack(mixed0).mean(0)
                    u1 = torch.stack(mixed1).mean(0)
                    record["site" + str(site)] = torch.stack(
                        [u0, u1 - u0, metrics[0] - u1, metrics[0]]
                    ).numpy()
                rows.append(record)
            if (rowno + 1) % 4 == 0:
                print(ds, seed, rowno + 1, flush=True)
        np.savez_compressed(
            OUT / f"{ds}_{seed}.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]}
        )
    print(ds, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    collect(p.parse_args().dataset)
