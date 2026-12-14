"""Place the same initially zero affine residual at alternative slots of a fitted model."""

import argparse
import copy
import json

import numpy as np
import torch
from torch import nn

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.component_share import task_condition
from depth_as_time.loop_quality import digest
from depth_as_time.train_commitment_policy import (
    ROOT,
    forward_blocks,
    new_model,
    selected_slot,
)


class CorrectedMLP(nn.Module):
    def __init__(self, shared, correction):
        super().__init__()
        self.shared = shared
        self.correction = correction

    def forward(self, x):
        return self.shared(x) + self.correction(x)


def suffix(model, states, placement, correction, rotary, c):
    block = model.blocks[placement]
    original = block.mlp
    block.mlp = CorrectedMLP(original, correction)
    try:
        h = states[placement]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for b in model.blocks[placement:]:
                h = b(h, rotary, c=c, use_jvp_attn=True)
            raw = model.output_layer(h, c).float()
        return (30 * torch.tanh(raw / 30)).log_softmax(-1)
    finally:
        block.mlp = original


def main(ds, layout, steps, seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    peak = selected_slot(ds)
    donor = 5 if ds == "LM1B" else 3
    teacher = load_model("FMLM-B-" + ds).requires_grad_(False)
    wrapper = new_model(teacher, layout, None, donor, 1)
    if layout == "shared":
        if ds != "LM1B":
            raise ValueError("No matching OWT checkpoint with entirely shared attention")
        file = BASE / "results/mechanism_audit/share_pilot_seed0/all/last.pt"
    else:
        name = (
            "native_attention_no_exception_seed1"
            if ds == "LM1B"
            else "native_attention_owt_no_exception_seed1"
        )
        file = (
            BASE
            / "results/continuation_20261103"
            / name
            / f"shared_mlp{donor}"
            / "checkpoint_step10000.pt"
        )
    ck = torch.load(file, map_location="cpu", mmap=True, weights_only=False)
    meta = ck["metadata"]
    assert ck["step"] == 10000 and meta["donor"] == donor and meta["teacher"] == "FMLM-B-" + ds
    weights = {k: p for k, p in wrapper.named_parameters() if p.requires_grad}
    assert weights.keys() == ck["trainable"].keys()
    with torch.no_grad():
        for k, v in weights.items():
            v.copy_(ck["trainable"][k])
    model = wrapper.backbone.requires_grad_(False)
    channel = teacher.config.model.hidden_size
    torch.manual_seed(seed)
    template = nn.Sequential(nn.Linear(channel, 64, bias=False), nn.Linear(64, channel))
    nn.init.zeros_(template[1].weight)
    nn.init.zeros_(template[1].bias)
    arms = {i: copy.deepcopy(template) for i in [0, peak, peak + 1, 11]}
    opts = {k: torch.optim.Adam(v.parameters(), lr=0.001) for k, v in arms.items()}
    c = task_condition(teacher)
    nparam = sum(p.numel() for p in template.parameters())
    assert nparam == 99072
    path = ROOT / "capacity_repair" / f"{ds}_{layout}_{steps}_s{seed}"
    path.mkdir(exist_ok=True, parents=True)

    @torch.no_grad()
    def common(z):
        x = teacher.vocab_embed(z)
        rotary = teacher.rotary_emb(x)
        ref, _ = forward_blocks(teacher, x, rotary, c, True)
        base, hs = forward_blocks(model, x, rotary, c, True)
        return ref, base, [x, *hs], rotary

    g = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        z = torch.randn(1, teacher.config.model.length, teacher.vocab_size, generator=g)
        ref, base, hs, rotary = common(z)
        target = ref.exp()
        for pos, correction in arms.items():
            opts[pos].zero_grad(set_to_none=True)
            lp = suffix(model, hs, pos, correction, rotary, c)
            if step == 0:
                torch.testing.assert_close(lp, base, atol=0, rtol=0)
            loss = (target * (ref - lp)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(correction.parameters(), 1.0, error_if_nonfinite=True)
            opts[pos].step()
        if (step + 1) % 32 == 0:
            print(ds, layout, step + 1, flush=True)
    archive = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(BASE / "results/referee_development" / (archive + ".npz")) as f:
        native = f["s_tokens"][:, -1]
        solver = f["t_tokens"][:, -1]
        rng = torch.Generator().manual_seed(int(f["seed"]))

    def score(lp, ref, a, b):
        tok = lp[0].argmax(-1).numpy()
        return [
            float((ref.exp() * (ref - lp)).sum(-1).mean()),
            np.mean(tok == a),
            np.mean(tok == b),
        ]

    scores = []
    with torch.inference_mode():
        for a, b in zip(native, solver):
            z = torch.randn(1, teacher.config.model.length, teacher.vocab_size, generator=rng)
            ref, base, hs, rotary = common(z)
            np.testing.assert_array_equal(a, ref.argmax(-1)[0].numpy())

            scores.append(
                [score(base, ref, a, b)]
                + [score(suffix(model, hs, pos, v, rotary, c), ref, a, b) for pos, v in arms.items()]
            )
    np.savez_compressed(
        path / "scores.npz", scores=scores, slots=[-1, *arms], metrics=["kl", "native", "solver"]
    )
    for pos, v in arms.items():
        torch.save(v.state_dict(), path / f"slot{pos}.pt")
    (path / "info.json").write_text(
        json.dumps(
            {
                "step": steps,
                "seed": seed,
                "teacher": ds,
                "layout": layout,
                "original_parameters": sum(v.numel() for v in model.parameters()),
                "added_parameters": nparam,
                "source": str(file),
                "source_sha256": digest(file),
                "n": len(native),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["LM1B", "OWT"], default="LM1B")
    p.add_argument("--layout", choices=["shared", "independent"], default="shared")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=61730)
    a = p.parse_args()
    main(a.dataset, a.layout, a.steps, a.seed)
