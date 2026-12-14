"""Measure a prechosen intermediate private width on the held-out OWT inputs."""

import json

import numpy as np
import torch
from safetensors.torch import save_file

from depth_as_time.commitment_trained_transfer import endpoint, load_candidates
from depth_as_time.compact_commitment_mlp import MODELS, OUT, capture, load_native
from depth_as_time.component_share import task_condition
from depth_as_time.recompress_width_cpu import fit
from depth_as_time.summarize_commitment_policy import estimate
from depth_as_time.train_commitment_policy import ROOT, selected_slot


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ds = "OWT"
    width = 1024
    previous = json.loads((OUT / ds / "fit.json").read_text())
    directory = OUT / ds / "width1024"
    directory.mkdir(exist_ok=True)
    peak = selected_slot(ds)
    donor = 3
    slots = (peak, peak + 1, 0)
    native = load_native(MODELS / ("FMLM-B-" + ds))
    models, sources = load_candidates(native, ds, peak, donor, slots=slots)
    for slot, model in models.items():
        assert sources[str(slot)]["sha256"] == previous["checkpoint_sources"][str(slot)]["sha256"]
        data = capture(model, slot, donor, previous["fit_seed"], previous["fit_sequences"])
        prefix = f"blocks.{slot}.mlp."
        old = model.blocks[slot].mlp
        params = {prefix + k: v for k, v in old.state_dict().items()}
        fitted = fit(data["activated"], params, slot, width)
        fitted = {k.removeprefix(prefix): v.contiguous() for k, v in fitted.items()}
        dim = old[0].in_features
        private = torch.nn.Sequential(torch.nn.Linear(dim, width), old[1], torch.nn.Linear(width, dim))
        private.load_state_dict(fitted)
        model.blocks[slot].mlp = private
        save_file(
            fitted,
            str(directory / f"slot{slot}.safetensors"),
            metadata={"parent_sha256": sources[str(slot)]["sha256"]},
        )
        del data
    archive = ROOT.parent / "referee_development/OWT_fresh128_cpu_assembled.npz"
    with np.load(archive) as f:
        solver = f["t_tokens"][12:, -1]
        target = f["s_tokens"][12:, -1]
        rng = torch.Generator().manual_seed(int(f["seed"]))
    c = task_condition(native)
    predictions = {s: [] for s in slots}
    for j in range(12 + len(target)):
        noise = torch.randn(1, native.config.model.length, native.vocab_size, generator=rng)
        if j < 12:
            continue
        x = native.vocab_embed(noise)
        rot = native.rotary_emb(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            np.testing.assert_array_equal(endpoint(native, x, rot, c), target[j - 12])
            for s, model in models.items():
                predictions[s].append(endpoint(model, x, rot, c))
        if (j - 11) % 8 == 0:
            print("OWT width 1024", j - 11, flush=True)
    arrays = {str(s): np.stack(rows) for s, rows in predictions.items()}
    np.savez_compressed(directory / "tokens.npz", native=target, solver=solver, **arrays)
    result = {
        "width": width,
        "n": len(target),
        "parent_sources": sources,
        "parameters": sum(p.numel() for p in models[peak].parameters()),
    }
    for name, labels in (("native", target), ("solver", solver)):
        scores = {s: (v == labels).mean(1) for s, v in arrays.items()}
        result[name] = {
            "scores": {s: estimate(v) for s, v in scores.items()},
            "peak_minus": {
                s: estimate(scores[str(peak)] - v) for s, v in scores.items() if s != str(peak)
            },
        }
    (directory / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
