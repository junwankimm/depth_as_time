"""Per-block statistics of the released FMLM for the Stage A importance comparison.

For each of the twelve blocks of FMLM-B-{LM1B,OWT}, on fresh Gaussian full queries (0, 1):
  attn_norm / mlp_norm   mean per-position l2 norm of the gated attention / MLP branch output
  update_norm            mean per-position ||h_{b+1} - h_b||
  relative_update        mean per-position ||h_{b+1} - h_b|| / ||h_b||
  skip_kl / skip_agree   endpoint KL(native || block skipped) and native-argmax agreement
  commit / churn         native-head commitment histogram (non-special) and adjacent argmax changes
No training; read-only use of the released checkpoints.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import lens  # noqa: E402

SPECIAL = {"LM1B": [0, 100, 101, 102, 103], "OWT": [50256, 50257]}


class Skip(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x


@torch.no_grad()
def run(ds, n, batch, seed):
    device = "cuda"
    model = lens.load_backbone(f"FMLM-B-{ds}", device)
    V, L = model.vocab_size, model.config.model.length
    nb = len(model.blocks)
    gen = torch.Generator(device=device).manual_seed(seed)
    acc = {k: np.zeros(nb) for k in ("attn_norm", "mlp_norm", "update_norm", "relative_update",
                                     "skip_kl", "skip_agree")}
    commit = np.zeros(nb + 1, np.int64)
    churn = np.zeros(nb, np.int64)
    positions = 0
    captured = {}

    def hook(name, index):
        def fn(_m, _i, out):
            captured[(name, index)] = out.float()
        return fn

    handles = []
    for i, b in enumerate(model.blocks):
        handles.append(b.attn_out.register_forward_hook(hook("attn", i)))
        handles.append(b.mlp.register_forward_hook(hook("mlp", i)))
    batches = n // batch
    for _ in range(batches):
        z = torch.randn((batch, L, V), device=device, generator=gen)
        hs, c = lens.hidden_states(model, z, 0.0, 1.0)
        hs = [h.float() for h in hs]
        for i, b in enumerate(model.blocks):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mods = b.adaLN_modulation(c)[:, None].chunk(6, dim=2)
            gate_msa, gate_mlp = mods[2].float(), mods[5].float()
            acc["attn_norm"][i] += (gate_msa * captured[("attn", i)]).norm(dim=-1).mean().item() / batches
            acc["mlp_norm"][i] += (gate_mlp * captured[("mlp", i)]).norm(dim=-1).mean().item() / batches
            d = hs[i + 1] - hs[i]
            acc["update_norm"][i] += d.norm(dim=-1).mean().item() / batches
            acc["relative_update"][i] += (d.norm(dim=-1) / hs[i].norm(dim=-1)).mean().item() / batches
        ref = lens.readout(model, hs[-1], c)
        y = ref.argmax(-1)
        tokens = torch.stack([lens.readout(model, h, c).argmax(-1) for h in hs])  # (13, B, L)
        valid = ~torch.isin(y, torch.tensor(SPECIAL[ds], device=device))
        same = tokens == y[None]
        # c_i = first depth from which every later readout equals the final token.
        suffix = torch.flip(torch.cumprod(torch.flip(same.int(), [0]), 0), [0]).bool()
        first = (~suffix).int().sum(0)  # number of leading depths not in the final run
        commit += np.bincount(first[valid].cpu().numpy(), minlength=nb + 1)[: nb + 1]
        changes = tokens[1:] != tokens[:-1]
        churn += (changes & valid[None]).sum((1, 2)).cpu().numpy()
        positions += int(valid.sum())
        original = list(model.blocks)
        for i in range(nb):
            model.blocks[i] = Skip()
            lp = lens.model_logprobs(model, z, 0.0, 1.0)
            model.blocks[i] = original[i]
            acc["skip_kl"][i] += (ref.exp() * (ref - lp)).sum(-1).mean().item() / batches
            acc["skip_agree"][i] += (lp.argmax(-1) == y).float().mean().item() / batches
    for h in handles:
        h.remove()
    out = {k: v.tolist() for k, v in acc.items()}
    out.update(commit_counts_by_depth=commit.tolist(), churn_counts_by_block=churn.tolist(),
               non_special_positions=positions, n=batches * batch, seed=seed, batch=batch)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261201)
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU run requires Slurm")
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    for ds, n, batch in (("LM1B", 64, 16), ("OWT", 16, 4)):
        result[ds] = run(ds, n, batch, a.seed)
        print(ds, json.dumps({k: np.round(v, 3).tolist() if isinstance(v, list) else v
                              for k, v in result[ds].items()}), flush=True)
    (a.out / "stage_a_block_stats.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
