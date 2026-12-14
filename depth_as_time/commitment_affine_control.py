"""Does a densely fitted linear private projection recover the compressed FMLM endpoint?"""

import argparse
import json

import numpy as np
import torch
from torch import nn

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.commitment_trained_transfer import endpoint, load_candidates
from depth_as_time.compact_commitment_mlp import capture, energy, use_slot
from depth_as_time.component_share import task_condition
from depth_as_time.train_commitment_policy import ROOT, selected_slot


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    original = load_model("FMLM-B-" + ds)
    peak = selected_slot(ds)
    donor = 5 if ds == "LM1B" else 3
    slots = (peak, peak + 1)
    models, _ = load_candidates(original, ds, peak, donor, 0, slots)
    n, nval = (64, 16) if ds == "LM1B" else (8, 2)
    maps = {}
    meta = {}
    for slot, model in models.items():
        train = capture(model, slot, donor, 61881, n)
        val = capture(model, slot, donor, 61882, nval)
        x, y = train["input"].double(), train["private"].double()
        xm, ym = x.mean(0), y.mean(0)
        x, y = x - xm, y - ym
        cov = x.T @ x
        eig, basis = torch.linalg.eigh(cov)
        cross = basis.T @ (x.T @ y)
        errors = {}
        layers = {}
        for label, amount in [("least_squares", 0), ("ridge", float(0.001 * cov.diagonal().mean()))]:
            keep = eig > eig.max() * 1e-12 if amount == 0 else torch.ones_like(eig, dtype=torch.bool)
            weights = basis[:, keep] @ (cross[keep] / (eig[keep, None] + amount))
            affine = nn.Linear(x.shape[1], y.shape[1])
            affine.weight.copy_(weights.T)
            affine.bias.copy_(ym - xm @ weights)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                pred = affine(val["input"])
            errors[label] = energy(pred.float() - val["private"]) / energy(val["private"])
            layers[label] = affine
        choice = min(errors, key=errors.get)
        meta[slot] = {
            "local_squared_relative_errors": errors,
            "choice": choice,
            "parameters": sum(p.numel() for p in layers[choice].parameters()),
        }
        maps[slot] = layers[choice]
    suffix = 32 if ds == "LM1B" else 12
    archive = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(BASE / "results/referee_development" / (archive + ".npz")) as f:
        native, solver = f["s_tokens"][:, -1], f["t_tokens"][:, -1]
        g = torch.Generator().manual_seed(int(f["seed"]))
    c = task_condition(original)
    out = {str(k): [] for k in slots}
    for i in range(len(native)):
        z = torch.randn(1, original.config.model.length, original.vocab_size, generator=g)
        if i < suffix:
            continue
        h = original.vocab_embed(z)
        rot = original.rotary_emb(h)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            np.testing.assert_array_equal(endpoint(original, h, rot, c), native[i])
            for slot, m in models.items():
                with use_slot(m, slot, maps[slot]):
                    out[str(slot)].append(endpoint(m, h, rot, c))
    where = ROOT / "compact_mlp" / ds
    np.savez_compressed(
        where / "dense_affine_control.npz",
        native=native[suffix:],
        solver=solver[suffix:],
        **{k: np.stack(v) for k, v in out.items()},
    )
    (where / "dense_affine_control.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    main(p.parse_args().dataset)
