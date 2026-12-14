"""Test whether the native late update improves frozen one-step FMLM samples."""

import argparse
import math
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from depth_as_time.lib.cpu_model import load_model
from depth_as_time.experiments.sharing.mlp_only.component_share import task_condition

GUIDANCE = 0.20
SHORTLIST = 32


def centered(x):
    return x - x.mean(dim=-1, keepdim=True)


def rms(x):
    return x.square().mean(dim=-1, keepdim=True).sqrt()


def read(model, state, condition):
    with torch.autocast(state.device.type, dtype=torch.bfloat16):
        raw = model.output_layer(state, condition).float()
    return 30 * torch.tanh(raw / 30)


def readouts(model, states, condition, middle_control=False, strengths=None):
    final = read(model, states[-1], condition)
    candidates = final.topk(SHORTLIST, dim=-1).indices
    base = final.argmax(-1)
    candidates[..., -1] = torch.where(
        (candidates == base[..., None]).any(-1), candidates[..., -1], base
    )
    values = final.gather(-1, candidates)
    depth9 = read(model, states[9], condition).gather(-1, candidates)
    late = centered(values - depth9)

    def match(update):
        return update / rms(update).clamp_min(1e-6) * rms(late)

    if strengths is not None:
        variants = {f"alpha_{alpha:g}": alpha * late for alpha in strengths}
    elif middle_control:
        depth6 = read(model, states[6], condition).gather(-1, candidates)
        variants = {"middle_plus": GUIDANCE * match(centered(depth9 - depth6))}
    else:
        depth11 = read(model, states[11], condition).gather(-1, candidates)
        # Shuffle relative adjustments between positions in the same sample,
        # keeping candidate rank and matching each position's RMS budget.
        shuffled = late.roll(late.shape[-2] // 2, dims=-2)
        variants = {
            "late_plus": GUIDANCE * late,
            "late_minus": -GUIDANCE * late,
            "penult_plus": GUIDANCE * match(centered(values - depth11)),
            "shuffled_plus": GUIDANCE * match(shuffled),
        }
    # Use vocabulary order to resolve capped-logit ties as in native argmax.
    outputs = {"native": base}
    for name, offset in variants.items():
        scores = values + offset
        best = scores == scores.amax(dim=-1, keepdim=True)
        outputs[name] = candidates.masked_fill(~best, final.shape[-1]).amin(-1)
    return outputs


def continue_blocks(model, h, rotary, condition, start=0):
    states = [h]
    with torch.autocast(h.device.type, dtype=torch.bfloat16):
        for i in range(start, len(model.blocks)):
            states.append(
                model.blocks[i](
                    states[-1], rotary, c=condition, use_jvp_attn=h.device.type == "cpu"
                )
            )
    return states


def hidden_states(model, condition, z):
    h = model.vocab_embed(z)
    rotary = model.rotary_emb(h)
    return continue_blocks(model, h, rotary, condition), rotary


def attention_readouts(model, states, rotary, condition, selective=False):
    """Apply a branch gain to three blocks, optionally at unstable token positions."""
    variants = (
        ("late_attention_plus", 9, 1.2),
        ("late_attention_minus", 9, 0.8),
        ("mid_attention_plus", 6, 1.2),
    )
    if selective:
        previous = read(model, states[8], condition).argmax(-1)
        current = read(model, states[9], condition)
        unstable = current.argmax(-1) != previous
        pair = current.topk(2, dim=-1).values
        order = (pair[..., 0] - pair[..., 1]).argsort(dim=-1).argsort(dim=-1)
        low_margin = order < unstable.sum(-1, keepdim=True)
        variants = (
            ("unstable_attention", 9, 1 + 0.4 * unstable[..., None]),
            ("low_margin_attention", 9, 1 + 0.4 * low_margin[..., None]),
        )
    outputs = {"native": read(model, states[-1], condition).argmax(-1)}
    for name, start, scale in variants:

        def gain(_module, _inputs, output, factor=scale):
            if torch.is_tensor(factor):
                factor = factor.to(output.dtype)
            return factor * output

        with ExitStack() as hooks:
            for i in range(start, start + 3):
                hooks.enter_context(
                    model.blocks[i].attn_out.register_forward_hook(gain)
                )
            end = continue_blocks(model, states[start], rotary, condition, start)[-1]
        outputs[name] = read(model, end, condition).argmax(-1)
    return outputs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dataset", choices=("LM1B", "OWT"), default="LM1B")
    p.add_argument(
        "--intervention",
        choices=("readout", "middle", "attention", "selective"),
        default="readout",
    )
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--strengths", type=float, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.device == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA generation requires a Slurm allocation")
    if min(a.n, a.batch_size) < 1:
        raise ValueError("Positive sample count and batch size required")
    if a.strengths is not None and (
        a.intervention != "readout"
        or not all(math.isfinite(x) and x > 0 for x in a.strengths)
        or len({f"{x:g}" for x in a.strengths}) != len(a.strengths)
    ):
        raise ValueError(
            "Choose distinct positive finite strengths for the readout intervention"
        )
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.device == "cuda":
        from depth_as_time.lib.lens import load_backbone

        model = load_backbone(f"FMLM-B-{a.dataset}", device="cuda")
    else:
        model = load_model(f"FMLM-B-{a.dataset}")
    rng = torch.Generator().manual_seed(a.seed)
    results = {}
    for start in range(0, a.n, a.batch_size):
        batch = min(a.batch_size, a.n - start)
        shape = (1, model.config.model.length, model.vocab_size)
        z = torch.cat([torch.randn(shape, generator=rng) for _ in range(batch)]).to(
            a.device
        )
        condition = task_condition(model, batch)
        states, rotary = hidden_states(model, condition, z)
        outputs = (
            readouts(model, states, condition, a.intervention == "middle", a.strengths)
            if a.intervention in ("readout", "middle")
            else attention_readouts(
                model, states, rotary, condition, a.intervention == "selective"
            )
        )
        for name, tokens in outputs.items():
            results.setdefault(name, []).append(tokens.cpu().numpy())
        if (start + batch) % 32 == 0:
            print(a.seed, start + batch, flush=True)
    arrays = {name: np.concatenate(rows) for name, rows in results.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        np.savez_compressed(f, **arrays)
    print(
        a.out,
        {name: float((v != arrays["native"]).mean()) for name, v in arrays.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
