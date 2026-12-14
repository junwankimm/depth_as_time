"""Audit FMLM's depthwise observations and guidance at matched logit scale."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.lib.cpu_model import load_model
from depth_as_time.lib.stats import sequence_summary
from depth_as_time.experiments.guidance.late_refinement import (
    GUIDANCE,
    SHORTLIST,
    centered,
    hidden_states,
    read,
    rms,
)


def logit_scales(logits):
    return logits.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def query_states(model, noise, end):
    start = torch.zeros(len(noise), device=noise.device)
    with torch.autocast(noise.device.type, enabled=False):
        condition = F.silu(
            model.sigma_map(start) + model.sigma_map_prime(torch.full_like(start, end))
        )
    states, _ = hidden_states(model, condition, noise)
    return states, condition


def distribution_stats(logits, target):
    lp = logits.log_softmax(-1)
    return torch.stack(
        (
            -(lp * lp.exp()).sum(-1).mean(-1),
            -lp.gather(-1, target).squeeze(-1).mean(-1),
        ),
        dim=-1,
    )


def trace(model, states, condition, final, clean_target, full_size=None):
    final_size = logit_scales(centered(final))
    sequence_size = final_size.norm(dim=1, keepdim=True)
    stats = {"native": [], "sequence_matched": [], "token_matched": []}
    if full_size is not None:
        stats["token_matched_to_full_query"] = []
    for depth, state in enumerate(states):
        logits = final if depth == len(states) - 1 else read(model, state, condition)
        value = centered(logits)
        size = logit_scales(value)
        stats["native"].append(distribution_stats(logits, clean_target))
        stats["sequence_matched"].append(
            distribution_stats(
                value * (sequence_size / size.norm(dim=1, keepdim=True)), clean_target
            )
        )
        stats["token_matched"].append(
            distribution_stats(value * (final_size / size), clean_target)
        )
        if full_size is not None:
            stats["token_matched_to_full_query"].append(
                distribution_stats(value * (full_size / size), clean_target)
            )
    return {
        key: torch.stack(value, dim=1).cpu().numpy() for key, value in stats.items()
    }


def guide(final, early):
    base = final.argmax(-1)
    candidates = final.topk(SHORTLIST, dim=-1).indices
    candidates[..., -1] = torch.where(
        (candidates == base[..., None]).any(-1), candidates[..., -1], base
    )
    final_values = final.gather(-1, candidates)
    raw = centered(final_values - early.gather(-1, candidates))
    c_final, c_early = centered(final), centered(early)
    size_final, size_early = logit_scales(c_final), logit_scales(c_early)

    token = centered(
        final_values - (c_early * (size_final / size_early)).gather(-1, candidates)
    )
    sequence_factor = size_final.norm(dim=1, keepdim=True) / size_early.norm(
        dim=1, keepdim=True
    )
    sequence = centered(
        final_values - (c_early * sequence_factor).gather(-1, candidates)
    )
    token_equal_budget = token * (rms(raw) / rms(token).clamp_min(1e-6))
    ids = {"native": base}
    for name, update in (
        ("late_plus", raw),
        ("token_matched_plus", token),
        ("token_matched_equal_budget", token_equal_budget),
        ("sequence_matched_plus", sequence),
    ):
        score = final_values + GUIDANCE * update
        best = score == score.amax(dim=-1, keepdim=True)
        ids[name] = candidates.masked_fill(~best, final.shape[-1]).amin(-1)
    return {name: v.cpu().numpy() for name, v in ids.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("LM1B", "OWT"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if min(a.n, a.batch, a.threads) < 1:
        parser.error("sample count, batch size and threads must be positive")
    if a.device == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA work requires Slurm")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model_name = f"FMLM-B-{a.dataset}"
    if a.device == "cuda":
        from depth_as_time.lib.lens import load_backbone

        model = load_backbone(model_name, device=a.device)
    else:
        model = load_model(model_name)
    a.out.mkdir(parents=True, exist_ok=False)
    rng = torch.Generator().manual_seed(a.seed)
    rows, outputs = {}, {}
    for start in range(0, a.n, a.batch):
        n = min(a.batch, a.n - start)
        shape = (1, model.config.model.length, model.vocab_size)
        z = torch.cat([torch.randn(shape, generator=rng) for _ in range(n)]).to(
            a.device
        )
        states, condition = query_states(model, z, 1.0)
        full = read(model, states[-1], condition)
        ids = full.argmax(-1, keepdim=True)
        full_size = logit_scales(centered(full))
        for name, v in guide(full, read(model, states[9], condition)).items():
            outputs.setdefault(name, []).append(v)
        for name, v in trace(model, states, condition, full, ids).items():
            rows.setdefault(f"full/{name}", []).append(v)
        del states, condition, full
        states, condition = query_states(model, z, 0.1)
        short = read(model, states[-1], condition)
        for name, v in trace(model, states, condition, short, ids, full_size).items():
            rows.setdefault(f"short/{name}", []).append(v)
        if (start + n) % 16 == 0:
            print(a.dataset, start + n, flush=True)
    values = {
        key: sequence_summary(np.concatenate(batches), n_boot=2000)
        for key, batches in rows.items()
    }
    np.savez_compressed(
        a.out / "tokens.npz", **{key: np.concatenate(v) for key, v in outputs.items()}
    )
    with (a.out / "summary.json").open("x") as stream:
        json.dump(
            {
                "dataset": a.dataset,
                "seed": a.seed,
                "n": a.n,
                "device": a.device,
                "metrics_order": ["entropy", "nll_full_token"],
                "metrics": values,
            },
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
