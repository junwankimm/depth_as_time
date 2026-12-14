"""Reciprocal same-slot transfer of the learned exceptional MLP across adaptation seeds."""

import argparse
import json

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.commitment_trained_transfer import OUT, endpoint, load_candidates
from depth_as_time.component_share import task_condition
from depth_as_time.loop_quality import digest


def independent_attention_models(original, ds, slots):
    from depth_as_time import (
        native_attention_neighbor,
        native_attention_owt,
        native_attention_owt_neighbor,
        native_attention_share,
    )

    if ds == "LM1B":
        specs = [
            (
                native_attention_share,
                native_attention_share.NativeAttentionShared,
                "native_attention_seed1",
            ),
            (
                native_attention_neighbor,
                native_attention_neighbor.NativeAttentionNeighbor,
                "native_attention_neighbor_seed1",
            ),
        ]
    else:
        specs = [
            (
                native_attention_owt,
                native_attention_owt.NativeAttentionShared,
                "native_attention_owt_seed1",
            ),
            (
                native_attention_owt_neighbor,
                native_attention_owt_neighbor.NativeAttentionOWTNeighbor,
                "native_attention_owt_neighbor_seed1",
            ),
        ]
    models, sources = {}, {}
    for slot, (module, wrapper, folder) in zip(slots, specs):
        file = (
            BASE
            / "results/continuation_20261103"
            / folder
            / f"mlp_anchor{slot}"
            / "checkpoint_step10000.pt"
        )
        ck = torch.load(file, map_location="cpu", mmap=True, weights_only=False)
        module.validate_phase_metadata(ck["metadata"])
        assert ck["step"] == 10000 and ck["metadata"]["seed"] == 1
        model = wrapper(original, fold_batch_size=1)
        params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        assert params.keys() == ck["trainable"].keys()
        for name, weight in params.items():
            weight.copy_(ck["trainable"][name])
        models[slot] = model.backbone
        sources[slot] = {
            "path": str(file),
            "sha256": digest(file),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    return models, sources


@torch.inference_mode()
def main(ds, layout=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    original = load_model("FMLM-B-" + ds)
    peak, donor = (6, 5) if ds == "LM1B" else (4, 3)
    slots = (peak, peak + 1)
    candidates, provenance = {}, {}
    if layout:
        candidates[0], provenance[0] = load_candidates(original, ds, peak, donor, 1, slots)
        candidates[1], provenance[1] = independent_attention_models(original, ds, slots)
    else:
        for seed in (0, 1):
            candidates[seed], provenance[seed] = load_candidates(original, ds, peak, donor, seed, slots)
    archive = "LM1B_fresh128_cpu_61453.npz" if ds == "LM1B" else "OWT_fresh128_cpu_assembled.npz"
    with np.load(BASE / "results/referee_development" / archive) as stored:
        native, teacher = stored["s_tokens"][:, -1], stored["t_tokens"][:, -1]
        rng = torch.Generator().manual_seed(int(stored["seed"]))
    indices = np.arange(0, len(native), 2 if layout else 1)
    records = {"native": native[indices], "teacher": teacher[indices], "indices": indices}
    condition = task_condition(original)
    for i, reference in enumerate(native):
        noise = torch.randn(1, original.config.model.length, original.vocab_size, generator=rng)
        if i not in indices:
            continue
        x = original.vocab_embed(noise)
        rotary = original.rotary_emb(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            np.testing.assert_array_equal(endpoint(original, x, rotary, condition), reference)
            for seed in (0, 1):
                for slot in slots:
                    model = candidates[seed][slot]
                    block = model.blocks[slot]
                    state = x
                    for b in model.blocks[:slot]:
                        state = b(state, rotary, c=condition, use_jvp_attn=True)
                    own = block.mlp
                    choices = {
                        "full": own,
                        "swap": candidates[1 - seed][slot].blocks[slot].mlp,
                        "reset": original.blocks[slot].mlp,
                    }
                    try:
                        for name, weights in choices.items():
                            block.mlp = weights
                            pred = endpoint(model, state, rotary, condition, slot)
                            records.setdefault(f"{seed}_{slot}_{name}", []).append(pred)
                    finally:
                        block.mlp = own
        if (i + (2 if layout else 1)) % 8 == 0:
            print(ds, i + 1, flush=True)
    tag = "cross_layout" if layout else "cross_seed"
    np.savez_compressed(OUT / f"{ds}_{tag}.npz", **{k: np.stack(v) for k, v in records.items()})
    (OUT / f"{ds}_{tag}_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["LM1B", "OWT"])
    parser.add_argument("--layout", action="store_true")
    args = parser.parse_args()
    main(args.dataset, args.layout)
