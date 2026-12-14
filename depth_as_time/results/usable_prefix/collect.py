"""Read a short prefix with the released output head on new one-step samples."""

import argparse
from pathlib import Path

import numpy as np
import torch

from depth_as_time.pronoun_edit import hidden_states, load_model, read, task_condition

OUT = Path(__file__).resolve().parent
DEPTHS = (6, 8, 9, 10, 11, 12)


def collect(ds, seed, count):
    model = load_model("FMLM-B-" + ds).eval()
    condition = task_condition(model)
    rng = torch.Generator().manual_seed(seed)
    tokens, confidence = [], []
    for i in range(count):
        states, _ = hidden_states(model, condition, rng)
        ids, probs = [], []
        for d in DEPTHS:
            logits = read(model, states[d][:, :48], condition)[0]
            maximum, winners = logits.max(-1)
            probs.append((maximum - logits.logsumexp(-1)).exp().numpy())
            ids.append(winners.numpy())
            if i < 3:
                reference = read(model, states[d], condition)[0, :48].argmax(-1)
                if not torch.equal(winners, reference):
                    raise ValueError("Prefix projection differs from native projection")
        tokens.append(ids)
        confidence.append(probs)
        if (i + 1) % 32 == 0:
            print(ds, seed, i + 1, flush=True)
    np.savez_compressed(
        OUT / f"{ds}_{seed}.npz",
        ids=np.asarray(tokens),
        conf=np.asarray(confidence),
        depths=DEPTHS,
        seed=seed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    p.add_argument("seed", type=int)
    p.add_argument("count", type=int)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        collect(a.ds, a.seed, a.count)
