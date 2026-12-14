"""Calibrate and evaluate a fixed total MLP width on the 100k compressed LM1B parent."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from depth_as_time.loop_quality import digest, write

ROOT = Path("depth_as_time/results/compression_push/width_cpu")
CKPT = Path("depth_as_time/results/continuation_20261103/native_attention_seed1/mlp_anchor6/checkpoint_step100000.pt")
TEACHER = Path("/ddn/scratch/nyu/awg4562/models/flm/FMLM-B-LM1B/model.safetensors")
# (shared over 11 slots, private at slot 6). Each pair stores 3,072 hidden units.
BUDGETS = [(2304, 768), (1536, 1536), (768, 2304)]


def fit(activation, source, group, width):
    prefix = f"blocks.{group}.mlp."
    down = source[prefix + "2.weight"].float()
    importance = activation.square().mean(0) * down.square().sum(0)
    keep = importance.topk(width).indices.sort().values
    # Preserve the intercept by centering. Regress only the discarded contribution.
    baseline_bias = source[prefix + "2.bias"].float()
    original = activation @ down.T
    narrowed = activation[:, keep].contiguous()
    initial = down[:, keep].contiguous()
    residual = original - narrowed @ initial.T
    mean = narrowed.mean(0)
    centered = narrowed - mean
    gram = centered.T @ centered
    ridge = 0.001 * gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    adjustment = torch.cholesky_solve(centered.T @ (residual - residual.mean(0)), torch.linalg.cholesky(gram)).T
    return {
        prefix + "0.weight": source[prefix+"0.weight"][keep].contiguous(),
        prefix + "0.bias": source[prefix+"0.bias"][keep].contiguous(),
        prefix + "2.weight": (initial + adjustment).contiguous(),
        prefix + "2.bias": baseline_bias + residual.mean(0) - mean @ adjustment.T,
    }


@torch.inference_mode()
def main():
    from depth_as_time import packed_fmlm as engine
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--n", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    ROOT.mkdir(exist_ok=True,parents=True)
    parent = engine.parent_weights(CKPT, TEACHER)
    samples = {0: [], 6: []}

    def collect(slot, inputs, activated):
        group = 6 if slot == 6 else 0
        flat = activated.reshape(-1, activated.shape[-1])
        keep = flat if group == 6 else flat[slot % 11::11]
        samples[group].append(keep.detach().float().clone())

    generator = torch.Generator().manual_seed(60211)
    for _ in range(32):
        engine.forward(parent,torch.randn(1,128,30522,generator=generator),mlp_observer=collect)
    samples = {group:torch.cat(rows) for group,rows in samples.items()}
    arms = {}
    for common, special in BUDGETS:
        label = f"common{common}_exception{special}"
        delta = {**fit(samples[0],parent,0,common),**fit(samples[6],parent,6,special)}
        arms[label] = {**parent, **delta}
        torch.save(delta, ROOT/f"{label}.pt")
    # Parent MLP6 erased; one entire trained MLP5 remains. No compensation.
    erased = {k.replace('blocks.0.', 'blocks.6.'):v for k,v in parent.items() if k.startswith('blocks.0.mlp.')}
    arms['erase_exception'] = {**parent, **erased}
    rows = {name:[] for name in arms}
    for seed in (60212,60213):
        generator.manual_seed(seed)
        for _ in range(args.n):
            z = torch.randn(1,128,30522,generator=generator)
            ref = engine.forward(parent,z).float()
            for name, weights in arms.items():
                pred = engine.forward(weights,z).float()
                rows[name].append([float((ref.argmax(-1)==pred.argmax(-1)).float().mean()),
                                   float((ref.exp()*(ref-pred)).sum(-1).mean())])
        print(seed, {k:torch.tensor(v[-args.n:]).mean(0).tolist() for k,v in rows.items()},flush=True)
    write(ROOT/'paired.json',dict(per_sequence=rows, metric_order=['parent agreement','KL(parent||candidate)'],
        seeds=[60212,60213], sequences_per_seed=args.n, calibration_seed=60211,
        calibration_rows={k:len(v) for k,v in samples.items()}, parent_sha256=digest(CKPT),
        teacher_sha256=digest(TEACHER),source_sha256=digest(__file__),engine_sha256=digest(engine.__file__)))
if __name__ == '__main__':
    main()
