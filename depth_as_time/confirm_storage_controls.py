"""Replay the fixed main confirmation inputs for the strongest competing storage controls."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from depth_as_time import packed_fmlm
from depth_as_time.loop_quality import write
from depth_as_time.precision_all_layers import roundtrip


@torch.inference_mode()
def evaluate(ds):
    root = Path('depth_as_time/results/compression_push')
    folder = root / 'precision_transfer' / ds
    truth = np.load(folder / 'tokens.npz')['teacher']
    if ds == 'LM1B':
        models = {name: packed_fmlm.load_weights(root / 'quant' / filename) for name, filename in
                  [('shared_q6', 'native6_6bit.safetensors'), ('native_q5', 'native_q5.safetensors')]}
    else:
        base = packed_fmlm.load_weights(folder / 'uniform.safetensors')
        native = load_file('/ddn/scratch/nyu/awg4562/models/flm/FMLM-B-OWT/model.safetensors')
        keys = [f'blocks.2.mlp.{proj}.weight' for proj in (0, 2)]
        models = {'block2_q8': {**base, **{k: roundtrip(native[k], 8) for k in keys}}}
    preds = {name: [] for name in models}
    for seed in (60401, 60402):
        rng = torch.Generator().manual_seed(seed)
        for _ in range(len(truth)//2):
            z = torch.randn(1, truth.shape[1], next(iter(models.values()))['vocab_embed.embedding'].shape[0], generator=rng)
            for name, model in models.items():
                preds[name].append(packed_fmlm.forward(model, z).argmax(-1).numpy()[0])
    ids = {name: np.stack(rows) for name, rows in preds.items()}
    acc = {name: (values == truth).mean(1).tolist() for name, values in ids.items()}
    write(folder / 'storage_controls.json', dict(seeds=[60401, 60402], agreement=acc))
    np.savez_compressed(folder / 'storage_controls_tokens.npz', **ids)
    print(ds, {k: np.mean(v) for k, v in acc.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['LM1B', 'OWT'])
    torch.set_num_threads(2)
    evaluate(parser.parse_args().dataset)
