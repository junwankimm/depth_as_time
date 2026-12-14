"""Generate the locked, independent LM1B quality comparison with a fixed sequence count."""
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from depth_as_time import packed_fmlm as engine
from depth_as_time.loop_quality import digest, write


@torch.inference_mode()
def run():
    root = Path('depth_as_time/results/compression_push/quant')
    archive = root / 'distribution_q5' / 'seed60411_tokens.npz'
    if archive.exists():
        raise FileExistsError(archive)
    src = Path('/ddn/scratch/nyu/awg4562/models/flm/FMLM-B-LM1B/model.safetensors')
    artifact = root / 'native_q5_peak_axis.safetensors'
    native = load_file(str(src))
    c = engine._condition(native, torch.empty(1))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for i in range(12):
            p = f'blocks.{i}.adaLN_modulation'
            native[p + '.value'] = engine._linear(native, p, c)[0].float()
            del native[p + '.weight'], native[p + '.bias']
    models = {'original': native, 'native_q5_peak_axis': engine.load_weights(artifact)}
    # Reproduce a prior paired input before generating a disjoint stream.
    z = torch.randn(1, 128, 30522, generator=torch.Generator().manual_seed(2026112001))
    baseline = np.load(root / 'teacher_n128.npy')[0]
    with np.load(root / 'native_q5_axis_tokens.npz') as existing:
        for name, expected in [('original', baseline), ('native_q5_peak_axis', existing['peak_axis'][0])]:
            np.testing.assert_array_equal(engine.forward(models[name], z).argmax(-1).numpy()[0], expected)
    gen = torch.Generator().manual_seed(60411)
    rows = {k: [] for k in models}
    kl = []
    for _ in range(256):
        z = torch.randn(1, 128, 30522, generator=gen)
        target = engine.forward(models['original'], z)
        candidate = engine.forward(models['native_q5_peak_axis'], z)
        kl.append((target.exp() * (target - candidate)).sum(-1).mean().item())
        for name, lp in [('original', target), ('native_q5_peak_axis', candidate)]:
            rows[name].append(lp.argmax(-1).numpy()[0].astype(np.int32))
    ids = {k: np.stack(v) for k, v in rows.items()}
    tmp = archive.with_suffix('.partial.npz')
    np.savez_compressed(tmp, **ids)
    tmp.replace(archive)
    write(archive.with_suffix('.json'), dict(n=256, seed=60411, length=128, kl=kl,
          per_sequence_agreement=(ids['original']==ids['native_q5_peak_axis']).mean(1).tolist(),
          teacher_sha256=digest(src), candidate_sha256=digest(artifact), tokens_sha256=digest(archive)))
    print('Generated', archive, 'and checked both model paths against archived tokens', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run()
