"""Time native decoding, depth-nine early exit, and the primary late contrast."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from depth_as_time.collect_referee_control import load_model
from depth_as_time.late_refinement import (
    GUIDANCE,
    SHORTLIST,
    centered,
    hidden_states,
    read,
    readouts,
    task_condition,
)


def sample(model, z, mode):
    condition = task_condition(model, len(z))
    h = model.vocab_embed(z)
    rotary = model.rotary_emb(h)
    stop = 9 if mode == "depth9" else len(model.blocks)
    with torch.autocast(z.device.type, dtype=torch.bfloat16):
        for i in range(stop):
            h = model.blocks[i](
                h, rotary, c=condition, use_jvp_attn=z.device.type == "cpu"
            )
            if i + 1 == 9 and mode == "late_plus":
                anchor = h
    final = read(model, h, condition)
    base = final.argmax(-1)
    if mode != "late_plus":
        return base
    candidates = final.topk(SHORTLIST, dim=-1).indices
    candidates[..., -1] = torch.where(
        (candidates == base[..., None]).any(-1), candidates[..., -1], base
    )
    values = final.gather(-1, candidates)
    depth9 = read(model, anchor, condition).gather(-1, candidates)
    scores = values + GUIDANCE * centered(values - depth9)
    best = scores == scores.amax(dim=-1, keepdim=True)
    return candidates.masked_fill(~best, model.vocab_size).amin(-1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--dataset", choices=("LM1B", "OWT"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if min(a.threads, a.rounds, a.batch_size) < 1:
        raise ValueError("Positive thread count, rounds, and batch size required")
    if a.device == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA benchmark requires a Slurm allocation")
    cuda = a.device == "cuda"
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    modes = ("native", "depth9", "late_plus")
    archive_dir = Path(__file__).resolve().parent / "results/late_refinement"
    results = {
        "threads": a.threads,
        "rounds": a.rounds,
        "batch": a.batch_size,
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "torch_version": torch.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "datasets": {},
    }
    for ds, seed, archive in (
        ("LM1B", 62300, "pilot_62300_tokens.npz"),
        ("OWT", 62302, "owt_62302_tokens.npz"),
    ):
        if a.dataset and a.dataset != ds:
            continue
        if cuda:
            from depth_as_time.lens import load_backbone

            model = load_backbone(f"FMLM-B-{ds}", device="cuda")
        else:
            model = load_model(f"FMLM-B-{ds}")
        shape = (a.batch_size, model.config.model.length, model.vocab_size)
        x = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(
            a.device
        )
        if not cuda and a.batch_size == 1:
            with np.load(archive_dir / archive) as archived:
                for mode in ("native", "late_plus"):
                    if not np.array_equal(
                        sample(model, x, mode).numpy(), archived[mode][:1]
                    ):
                        raise ValueError(
                            f"Timing path differs from archived IDs for {ds} {mode}"
                        )
        condition = task_condition(model, len(x))
        states, _ = hidden_states(model, condition, x)
        reference = readouts(model, states, condition, strengths=(GUIDANCE,))
        torch.testing.assert_close(
            sample(model, x, "late_plus"), reference[f"alpha_{GUIDANCE:g}"]
        )
        torch.testing.assert_close(sample(model, x, "native"), reference["native"])
        del states, reference
        for _ in range(20 if cuda else 1):
            for mode in modes:
                sample(model, x, mode)
        if cuda:
            torch.cuda.synchronize()
        samples = {mode: [] for mode in modes}
        device_samples = {mode: [] for mode in modes}
        if cuda:
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
        for i in range(a.rounds):
            for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
                start = perf_counter()
                if cuda:
                    before.record()
                sample(model, x, mode)
                if cuda:
                    after.record()
                    after.synchronize()
                samples[mode].append(1000 * (perf_counter() - start))
                if cuda:
                    device_samples[mode].append(before.elapsed_time(after))
        median = {mode: float(np.median(times)) for mode, times in samples.items()}
        results["datasets"][ds] = {
            "length": shape[1],
            "median_ms": median,
            "samples_ms": samples,
        }
        if cuda:
            results["datasets"][ds]["cuda_samples_ms"] = device_samples
            results["datasets"][ds]["cuda_median_ms"] = {
                mode: float(np.median(times)) for mode, times in device_samples.items()
            }
        print(ds, median, flush=True)
        del model, x
    with a.out.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
