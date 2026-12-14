"""Test a trained private MLP, its native initialization and its trained shared donor."""

import argparse
import json

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.component_share import ComponentShared, task_condition
from depth_as_time.loop_quality import digest

OUT = BASE / "results/commitment_exchange"


def load_candidates(original, ds, peak, donor, seed=0, slots=None):
    root = BASE / "results"
    history = root / "continuation_20261103"
    candidates, sources = {}, {}
    for slot in (0, peak, peak + 1) if slots is None else slots:
        if seed == 1:
            folder = (
                root / "mechanism_audit/share_confirm_seed1"
                if ds == "LM1B"
                else history / "owt_native_seed1"
            )
        elif slot == 0:
            folder = history / (ds.lower() + "_damage_anchor0_seed0")
        elif ds == "LM1B":
            folder = root / "mechanism_audit/share_pilot_seed0"
        else:
            folder = history / "owt_pilot_seed0"
        folder = folder / f"anchor{slot}"
        file = folder / "checkpoint_step10000.pt"
        if not file.is_file():
            file = folder / "last.pt"
        ck = torch.load(file, map_location="cpu", mmap=True, weights_only=False)
        meta = ck["metadata"]
        assert ck["step"] == 10000 and meta["seed"] == seed and meta["donor"] == donor
        assert meta["teacher"] == "FMLM-B-" + ds and meta["variant"] == f"anchor{slot}"
        assert meta.get("anchor_init", "own") == "own" and meta.get("anchor_source") is None
        variant = ComponentShared(original, variant=f"anchor{slot}", donor=donor)
        params = {k: p for k, p in variant.named_parameters() if p.requires_grad}
        assert params.keys() == ck["trainable"].keys()
        for name, param in params.items():
            param.copy_(ck["trainable"][name])
        model = variant.backbone
        assert model.blocks[donor].mlp is not model.blocks[slot].mlp
        candidates[slot] = model
        sources[str(slot)] = {
            "sha256": digest(file),
            "path": str(file),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    assert len({v["parameters"] for v in sources.values()}) == 1
    return candidates, sources


def endpoint(model, state, rotary, condition, first=0):
    for block in model.blocks[first:]:
        state = block(state, rotary, c=condition, use_jvp_attn=True)
    logits = model.output_layer(state, condition).float()
    probs = (30 * torch.tanh(logits / 30)).log_softmax(-1)
    return probs[0].argmax(-1).numpy().astype(np.int32)


@torch.inference_mode()
def main(ds, reset_only=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = BASE / "results"
    peak, donor = (6, 5) if ds == "LM1B" else (4, 3)
    original = load_model("FMLM-B-" + ds)
    candidates, sources = load_candidates(original, ds, peak, donor)
    archive_name = "LM1B_fresh128_cpu_61453.npz" if ds == "LM1B" else "OWT_fresh128_cpu_assembled.npz"
    archive = root / "referee_development" / archive_name
    with np.load(archive) as stored:
        native = stored["s_tokens"][:, -1]
        teacher = stored["t_tokens"][:, -1]
        seed = int(stored["seed"])
    rng = torch.Generator().manual_seed(seed)
    records = {"native": native, "teacher": teacher}
    conditions = ("reset",) if reset_only else ("full", "retied", "reset")
    seq = original.config.model.length
    condition = task_condition(original)
    for index, reference in enumerate(native):
        noise = torch.randn(1, seq, original.vocab_size, generator=rng)
        start = original.vocab_embed(noise)
        rotary = original.rotary_emb(start)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            np.testing.assert_array_equal(endpoint(original, start, rotary, condition), reference)
            for slot, model in candidates.items():
                state = start
                for block in model.blocks[:slot]:
                    state = block(state, rotary, c=condition, use_jvp_attn=True)
                block = model.blocks[slot]
                weights = {
                    "full": block.mlp,
                    "retied": model.blocks[donor].mlp,
                    "reset": original.blocks[slot].mlp,
                }
                try:
                    for name in conditions:
                        block.mlp = weights[name]
                        output = endpoint(model, state, rotary, condition, slot)
                        records.setdefault(f"{slot}_{name}", []).append(output)
                finally:
                    block.mlp = weights["full"]
        if (index + 1) % 8 == 0:
            print(ds, index + 1, flush=True)
    stem = ds + ("_reset" if reset_only else "_trained")
    np.savez_compressed(OUT / (stem + ".npz"), **{k: np.stack(v) for k, v in records.items()})
    metadata = {
        "models": sources,
        "reference": str(archive),
        "reference_sha256": digest(archive),
        "seed": seed,
        "n": len(native),
    }
    (OUT / (stem + "_sources.json")).write_text(json.dumps(metadata, indent=2) + "\n")
    print(ds, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["LM1B", "OWT"])
    parser.add_argument("--reset-only", action="store_true")
    args = parser.parse_args()
    main(args.dataset, args.reset_only)
