"""Measure native output progress in the two historical tied-block LM1B models."""
import argparse
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from depth_as_time.lib.cpu_model import hidden_states, load_model, read
from depth_as_time.experiments.sharing.mlp_only.component_share import task_condition
from depth_as_time.experiments.analysis.solver_query_common import paired

from depth_as_time.lib.paths import RESULTS

OUT = RESULTS / "tied_block_depth"
COMPRESS_SRC = Path(__file__).resolve().with_name("compress.py")
RUNS = {
    "anchor": "lm1b_tied_struct_K12_g2b6",
    "alternating": "lm1b_tied2_alt_K12",
}


def load_tied(backbone, name):
    tree = ast.parse((COMPRESS_SRC).read_text())
    tree.body = [
        n for n in tree.body if getattr(n, "name", "") in {"parse_groups", "TiedFMLM"}
    ]
    # CPU fallback for the exact same soft-capped attention.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and any(
            k.arg == "seqlens" for k in node.keywords
        ):
            node.keywords.append(
                ast.keyword(arg="use_jvp_attn", value=ast.Constant(value=True))
            )
    code = ast.fix_missing_locations(tree)
    env = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "copy": copy,
        "models": SimpleNamespace(
            dit=SimpleNamespace(TimestepEmbedder=type(backbone.sigma_map))
        ),
        "lens": SimpleNamespace(_logprobs=lambda x: x),
    }
    exec(compile(code, str(COMPRESS_SRC), "exec"), env)  # noqa: S102 -- load the local model class without CUDA-only imports
    run = RESULTS / "compress" / name
    rec = json.loads((run / "eval.json").read_text())
    args = rec["args"]
    model = env["TiedFMLM"](
        backbone,
        args["variant"],
        args["K"] or len(backbone.blocks),
        args["split"],
        args["groups"],
        rec["init"],
    )
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["student"])
    for p, avg in zip(
        (p for p in model.parameters() if p.requires_grad), ck["ema"], strict=True
    ):
        p.copy_(avg)
    return model.eval()


def collect():
    backbone = load_model("FMLM-B-LM1B").eval()
    nets = {key: load_tied(backbone, name) for key, name in RUNS.items()}
    rng = torch.Generator().manual_seed(61453)
    g = torch.Generator().manual_seed(61453)
    cond = task_condition(backbone)
    store = {key: [] for key in nets}
    archive = RESULTS / "referee_development/LM1B_fresh128_cpu_61453.npz"
    with np.load(archive) as f:
        native = f["s_tokens"]
        targets = f["t_tokens"]
        steps = f["cross_steps"]
    for i, ref in enumerate(native):
        z = torch.randn(
            1, backbone.config.model.length, backbone.vocab_size, generator=g
        )
        hs, _ = hidden_states(backbone, cond, rng)
        np.testing.assert_array_equal(
            read(backbone, hs[-1], cond)[0].argmax(-1).numpy(), ref[-1]
        )
        for key, model in nets.items():
            logits, states = model(z, z.new_zeros(1), z.new_ones(1), return_hidden=True)
            pred = torch.stack([read(backbone, h, cond)[0].argmax(-1) for h in states])
            assert torch.equal(
                pred[-1], (30 * torch.tanh(logits.float() / 30))[0].argmax(-1)
            )
            store[key].append(torch.cat((torch.from_numpy(ref[:1]), pred)).numpy())
        if (i + 1) % 24 == 0:
            print(i + 1, flush=True)
    np.savez_compressed(
        OUT / "tokens.npz", **store, native=native, teacher=targets, steps=steps
    )


def commitment(x, y):
    equal = x == y[:, None]
    return np.logical_and.accumulate(equal[:, ::-1], axis=1)[:, ::-1]


def summarize():
    with np.load(OUT / "tokens.npz") as f:
        teacher = f["teacher"]
        targets = teacher[
            :, [list(f["steps"]).index(q) for q in (4, 8, 16, 32, 64, 96)]
        ]
        transient = (
            (targets != teacher[:, :1])
            & (targets != teacher[:, -1:])
            & ~np.isin(targets, [0, 100, 101, 102, 103])
        )
        native = f["native"]
        report = {}
        for key in ("native", *RUNS):
            x = f[key]
            valid = ~np.isin(x[:, -1], [0, 100, 101, 102, 103])
            own = commitment(x, x[:, -1])
            cumulative = (own & valid[:, None]).sum((0, 2)) / valid.sum()
            native_valid = ~np.isin(native[:, -1], [0, 100, 101, 102, 103])
            original = commitment(x, native[:, -1])
            original_cumulative = (original & native_valid[:, None]).sum(
                (0, 2)
            ) / native_valid.sum()
            hits = (x[:, :, None] == targets[:, None]) & transient[:, None]
            per_row = hits.sum(-1) / transient.sum(-1)[:, None]
            diff = np.empty(len(x))
            mappings = []
            for train, test in [
                (slice(0, 48), slice(48, 96)),
                (slice(48, 96), slice(0, 48)),
            ]:
                avg = per_row[train].mean(0)
                fixed = avg.mean(-1).argmax()
                selected = avg.argmax(0)
                diff[test] = (
                    per_row[test][:, selected, np.arange(len(selected))]
                    - per_row[test, fixed]
                ).mean(1)
                mappings.append([int(fixed), selected.tolist()])
            report[key] = {
                "own_newly_committed": np.diff(cumulative, prepend=0).tolist(),
                "own_cumulative": cumulative.tolist(),
                "original_cumulative": original_cumulative.tolist(),
                "same_depth_match": (x == native).mean((0, 2)).tolist(),
                "timed_minus_fixed_top1": paired(diff),
                "mappings": mappings,
            }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.no_grad():
        collect()
    summarize()
