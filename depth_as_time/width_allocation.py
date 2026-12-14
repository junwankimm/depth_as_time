"""Equal MLP budget: half-width shared MLP plus half-width transition exception."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from depth_as_time import component_share as cs, lens
from depth_as_time.native_attention_no_exception import NoExceptionShared, COUNTS
from depth_as_time.loop_quality import digest, write

OUT = Path("depth_as_time/results/compression_push/width")
ARCHIVE = Path("depth_as_time/results/continuation_20261103")


def half_mlp(source):
    up, activation, down = source
    # Keep complete hidden units, with a fixed weight-only ranking.
    score = up.weight.norm(dim=1) * down.weight.norm(dim=0)
    index = score.topk(len(score) // 2).indices.sort().values
    first = nn.Linear(up.in_features, len(index), device=up.weight.device)
    second = nn.Linear(len(index), down.out_features, device=down.weight.device)
    with torch.no_grad():
        first.weight.copy_(up.weight[index])
        first.bias.copy_(up.bias[index])
        second.weight.copy_(down.weight[:, index])
        second.bias.copy_(down.bias)
    return nn.Sequential(first, copy.deepcopy(activation), second)


def build(teacher, cut):
    model = NoExceptionShared(teacher).eval()
    common = half_mlp(teacher.blocks[5].mlp)
    special = half_mlp(teacher.blocks[cut].mlp)
    special[2].bias = common[2].bias
    for index, block in enumerate(model.backbone.blocks):
        block.mlp = special if index == cut else common
    assert cs.parameter_counts(model) == COUNTS
    assert len({id(b.mlp) for b in model.backbone.blocks}) == 2
    return model


def run():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError("GPU allocation required")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("slot", type=int, choices=[6, 7])
    cut = parser.parse_args().slot
    directory = OUT / f"slot{cut}"
    directory.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1)
    teacher = lens.load_backbone("FMLM-B-LM1B", "cuda").eval().requires_grad_(False)
    model = build(teacher, cut)
    info = dict(length=128, vocab=30522)
    gen = torch.Generator(device="cuda").manual_seed(1)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-4)
    manifest = dict(slot=cut, training_seed=1, parameters=cs.parameter_counts(model),
                    source_sha256=digest(__file__), job=os.environ["SLURM_JOB_ID"], steps={})
    for step in range(1, 10001):
        z = torch.randn(8,128,30522,device="cuda",generator=gen)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = cs.distill_loss(model,teacher,z,1.,1.)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if step in (3000,10000):
            prefix = directory / f"evaluation_{step}"
            result = cs.evaluate(model,teacher,info,256 if step==3000 else 1024,8,20261117,prefix.with_suffix(".npz"))
            control = ARCHIVE / ("no_exception_seed1_3000_shared_mlp5.npz" if step==3000 else "no_exception_seed1_10000_n1024_shared_mlp5.npz")
            with np.load(control) as old, np.load(prefix.with_suffix(".npz")) as new:
                np.testing.assert_array_equal(old["teacher_tokens"][:result["n"]],new["teacher_tokens"])
            archived = torch.load(ARCHIVE/"native_attention_seed1/mlp_anchor6"/f"checkpoint_step{step}.pt",map_location="cpu",weights_only=False)
            assert torch.equal(gen.get_state(),archived["generator"])
            if step==10000:
                torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},directory/"trainable.pt")
            manifest["steps"][step]=result
            write(directory/"results.json",manifest)
            print(step,result,flush=True)


if __name__ == "__main__":
    run()
