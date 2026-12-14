"""Test whether changing the Q4 grouping axis throughout the model explains a single-slot rescue."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from depth_as_time import packed_fmlm
from depth_as_time.loop_quality import write
from depth_as_time.precision_all_layers import roundtrip


@torch.inference_mode()
def evaluate(dataset):
    root = Path('depth_as_time/results/compression_push/precision_transfer') / dataset
    source = Path('/ddn/scratch/nyu/awg4562/models/flm') / f'FMLM-B-{dataset}' / 'model.safetensors'
    native = load_file(str(source))
    base = packed_fmlm.load_weights(root / 'uniform.safetensors')
    condition = packed_fmlm._condition(native, torch.empty(1))
    peak = {'LM1B': 6, 'OWT': 4}[dataset]
    peak_changes, other_changes = {}, {}
    for i in range(12):
        prefix = f'blocks.{i}.adaLN_modulation'
        with torch.autocast('cpu', dtype=torch.bfloat16):
            native[prefix + '.value'] = packed_fmlm._linear(native, prefix, condition)[0].float()
        for proj in (0, 2):
            name = f'blocks.{i}.mlp.{proj}.weight'
            changes = peak_changes if i == peak else other_changes
            changes[name] = roundtrip(native[name].T, 4).T.contiguous()
    models = {'default': base, 'peak': {**base, **peak_changes}, 'others': {**base, **other_changes},
              'all': {**base, **other_changes, **peak_changes}}
    seed = 60408
    generator = torch.Generator().manual_seed(seed)
    n, length = (48, 128) if dataset == 'LM1B' else (12, 1024)
    scores = {name: [] for name in models}
    for _ in range(n):
        noise = torch.randn(1, length, native['vocab_embed.embedding'].shape[0], generator=generator)
        ref = packed_fmlm.forward(native, noise)
        for name, weights in models.items():
            logp = packed_fmlm.forward(weights, noise)
            acc = (ref.argmax(-1) == logp.argmax(-1)).float().mean()
            kl = (ref.exp() * (ref - logp)).sum(-1).mean()
            scores[name].append([acc.item(), kl.item()])
    write(root / 'axis_factorial.json', dict(n=n, seed=seed, peak=peak, per_sequence=scores))
    print(dataset, {k: np.mean(v, axis=0).round(5).tolist() for k, v in scores.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['LM1B', 'OWT'])
    torch.set_num_threads(2)
    evaluate(parser.parse_args().dataset)
