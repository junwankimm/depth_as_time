"""Extract native FMLM commit/confidence covariates on the fixed compression evaluation noise.

Descriptive covariates only: a native-head commit is not a calibrated semantic time.
Exact final-head and archived teacher-token checks precede writing any result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261111)
    p.add_argument('--teacher', choices=['FMLM-B-LM1B', 'FMLM-B-OWT'], default='FMLM-B-LM1B')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU extraction requires Slurm')
    if a.n < 1 or a.batch_size < 1 or a.n % a.batch_size:
        raise ValueError('Use positive complete batches to preserve reference conditioning shape')
    if a.out.exists() or a.out.with_suffix('.json').exists():
        raise FileExistsError(a.out)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from depth_as_time import lens
    from depth_as_time.elf.probe_pipeline import commit_depth
    teacher = lens.load_backbone(a.teacher, 'cuda').eval().requires_grad_(False)
    reference = np.load(a.reference)['teacher_tokens']
    if reference.shape != (a.n, teacher.config.model.length):
        raise ValueError('Reference sample shape mismatch')
    generator = torch.Generator(device='cuda').manual_seed(a.seed)
    records = {'y': [], 'commit': [], 'confidence': []}
    with torch.no_grad():
        for start in range(0, a.n, a.batch_size):
            z = torch.randn(a.batch_size, teacher.config.model.length, teacher.vocab_size,
                            device='cuda', generator=generator)
            hs, c = lens.hidden_states(teacher, z, 0., 1.)
            tokens = []
            for h in hs:
                lp = lens.readout(teacher, h, c)
                tokens.append(lp.argmax(-1).cpu().numpy())
            expected = lens.model_logprobs(teacher, z, 0., 1.)
            if not torch.equal(lp, expected):
                raise RuntimeError('Native final readout differs from ordinary model output')
            if not np.array_equal(tokens[-1], reference[start:start + a.batch_size]):
                raise RuntimeError('Noise or batch convention differs from archived teacher tokens')
            records['y'].append(tokens[-1])
            records['commit'].append(commit_depth(np.stack(tokens)))
            records['confidence'].append(lp.max(-1).values.exp().cpu().numpy())
            print(f'commit covariates {start + a.batch_size}/{a.n}', flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{key: np.concatenate(values) for key, values in records.items()})
    a.out.with_suffix('.json').write_text(json.dumps({
        'args': {**vars(a), 'out': str(a.out), 'reference': str(a.reference)},
        'teacher': a.teacher, 'transition_output_depth': 7 if a.teacher == 'FMLM-B-LM1B' else 5,
        'reference_sha256': hashlib.sha256(a.reference.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'controls': {'final_native_head_bitwise_exact': True, 'archived_teacher_tokens_exact': True},
        'slurm_job_id': os.environ['SLURM_JOB_ID'],
        'limit': 'Native permanent argmax commit is a descriptive readout, not semantic certainty or teacher time.'}, indent=2))


if __name__ == '__main__':
    main()
