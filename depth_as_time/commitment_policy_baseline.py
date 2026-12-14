"""The mature separately optimized fully tied LM1B competitor, on paired inputs."""

import json

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.component_share import ComponentShared, task_condition
from depth_as_time.loop_quality import digest
from depth_as_time.train_commitment_policy import ROOT, forward_blocks


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    file = BASE / "results/mechanism_audit/share_pilot_seed0/all/last.pt"
    ck = torch.load(file, map_location="cpu", weights_only=False, mmap=True)
    meta = ck["metadata"]
    assert ck["step"] == 10000 and meta["seed"] == 0 and meta["teacher"] == "FMLM-B-LM1B"
    assert (
        meta["donor"] == 5
        and meta["variant"] == "all"
        and meta["batch_size"] == 8
        and meta["lr"] == 0.0001
    )
    teacher = load_model(meta["teacher"])
    wrapper = ComponentShared(teacher, variant="all", donor=5)
    params = {n: p for n, p in wrapper.named_parameters() if p.requires_grad}
    assert params.keys() == ck["trainable"].keys()
    for name, p in params.items():
        p.copy_(ck["trainable"][name])
    candidate = wrapper.backbone
    with np.load(BASE / "results/referee_development/LM1B_fresh128_cpu_61453.npz") as f:
        native_ref = f["s_tokens"][:, -1]
        solver = f["t_tokens"][:, -1]
        assert int(f["seed"]) == 61453
    condition = task_condition(teacher)
    for seed, n in [(61453, 96), (61728, 64)]:
        rng = torch.Generator().manual_seed(seed)
        native, pred, kl = [], [], []
        for i in range(n):
            z = torch.randn(1, teacher.config.model.length, teacher.vocab_size, generator=rng)
            start = teacher.vocab_embed(z)
            inp = (start, teacher.rotary_emb(start), condition, True)
            ref, _ = forward_blocks(teacher, *inp)
            lp, _ = forward_blocks(candidate, *inp)
            out = ref[0].argmax(-1).numpy().astype(np.int32)
            if seed == 61453:
                np.testing.assert_array_equal(native_ref[i], out)
            native.append(out)
            pred.append(lp[0].argmax(-1).numpy().astype(np.int32))
            kl.append(float((ref.exp() * (ref - lp)).sum(-1).mean()))
        records = {"native": np.stack(native), "all_shared": np.stack(pred), "kl": kl, "seed": seed}
        if seed == 61453:
            records["solver"] = solver
        np.savez_compressed(ROOT / f"baseline_LM1B_all_{seed}.npz", **records)
    (ROOT / "baseline_LM1B_all_source.json").write_text(
        json.dumps(
            {
                "steps": ck["step"],
                "parameters": sum(p.numel() for p in candidate.parameters()),
                "path": str(file),
                "sha256": digest(file),
                "seed": meta["seed"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
