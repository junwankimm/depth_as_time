"""Transfer the LM1B block-6 Q4 grouping decision unchanged to the equal-storage Q5 comparison."""
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from depth_as_time import packed_fmlm as engine
from depth_as_time.loop_quality import digest, write
from depth_as_time.precision_all_layers import roundtrip


@torch.inference_mode()
def run():
    folder = Path('depth_as_time/results/compression_push/quant')
    src = Path('/ddn/scratch/nyu/awg4562/models/flm/FMLM-B-LM1B/model.safetensors')
    native = load_file(str(src))
    c = engine._condition(native, torch.empty(1))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for i in range(12):
            p = f'blocks.{i}.adaLN_modulation'
            native[p + '.value'] = engine._linear(native, p, c)[0].float()
            del native[p + '.weight'], native[p + '.bias']
    keys = {f'blocks.6.mlp.{j}.weight' for j in (0, 2)}
    artifact = folder / 'native_q5_peak_axis.safetensors'
    if not artifact.exists():
        engine.save_weights(native, artifact, 5, transpose_group=keys)
    model = engine.load_weights(artifact)
    base = engine.load_weights(folder / 'native_q5.safetensors')
    for k, v in model.items():
        expected = roundtrip(native[k].T, 5).T if k in keys else base[k]
        assert torch.equal(v, expected), k
    truth = np.load(folder / 'teacher_n128.npy')
    seed = 2026112001
    rng = torch.Generator().manual_seed(seed)
    ids, kl = [], []
    for row in truth:
        z = torch.randn(1, 128, 30522, generator=rng)
        ref, pred = engine.forward(native, z), engine.forward(model, z)
        assert np.array_equal(ref.argmax(-1).numpy()[0], row)
        ids.append(pred.argmax(-1).numpy()[0])
        kl.append((ref.exp() * (ref - pred)).sum(-1).mean().item())
    ids = np.stack(ids)
    acc = (ids == truth).mean(1)
    np.savez_compressed(folder / 'native_q5_axis_tokens.npz', peak_axis=ids)
    write(folder / 'native_q5_axis.json', dict(seed=seed, n=len(truth), model_bytes=artifact.stat().st_size,
          sha256=digest(artifact), per_sequence_agreement=acc.tolist(), per_sequence_kl=kl))
    print('Q5 axis', acc.mean(), np.mean(kl), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run()
