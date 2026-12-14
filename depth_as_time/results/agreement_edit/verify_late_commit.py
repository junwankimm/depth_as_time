"""Check whether each naturally generated test verb was already settled at depth 9."""

import argparse
import json

import numpy as np
import torch

from depth_as_time.pronoun_edit import (
    OUT,
    hidden_states,
    load_model,
    read,
    task_condition,
)
from depth_as_time.summarize_pronoun_edit import estimate


def verify(ds):
    with np.load(OUT / f"{ds}_single_62131.npz") as f:
        cols = dict(zip(f["columns"], f["rows"].T, strict=True))
    indices = {seq: i for i, seq in enumerate(cols["seq"])}
    m = load_model("FMLM-B-" + ds).eval()
    c = task_condition(m)
    gen = torch.Generator().manual_seed(62131)
    trajectory = []
    for seq in range(max(indices) + 1):
        if seq not in indices:
            torch.randn(1, m.config.model.length, m.vocab_size, generator=gen)
            continue
        i = indices[seq]
        hs, _ = hidden_states(m, c, gen)
        k = cols["k"][i]
        trajectory.append(
            [int(read(m, hs[d], c)[0, k].argmax()) for d in (9, 10, 11, 12)]
        )
    trajectory = np.asarray(trajectory)
    np.testing.assert_array_equal(trajectory[:, -1], cols["old"])
    settled = (trajectory == cols["old"][:, None]).all(axis=1)
    correct = (cols["midpoint_only_verb"] == cols["old"]) & (
        cols["opposite_verb"] == cols["alt"]
    )
    native = cols["native_opposite_verb"] == cols["alt"]
    both = (
        correct
        & (cols["midpoint_only_subject"] == cols["source"])
        & (cols["opposite_subject"] == cols["target"])
    )
    out = {}
    for name, mask in [("settled", settled), ("still_changing", ~settled)]:
        out[name] = {
            "n": int(mask.sum()),
            "two_world": estimate(correct[mask]),
            "strict": estimate(both[mask]),
            "native": estimate(native[mask]),
            "minus_native": estimate(correct[mask].astype(int) - native[mask]),
        }
    np.savez_compressed(
        OUT / f"{ds}_late_trace_62131.npz",
        seq=cols["seq"],
        depths=[9, 10, 11, 12],
        argmax=trajectory,
    )
    (OUT / f"{ds}_late_trace_62131.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        verify(a.ds)
