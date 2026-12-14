"""Prespecified OWT anchor4-minus-anchor5 replication, separately by training seed."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def paired_summary(first, second, reps=5000):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not a.size or not np.isfinite(a-b).all():
        raise ValueError('Expected finite paired sequence scores')
    d = a-b
    idx = np.random.default_rng(20261231).integers(len(d), size=(reps, len(d)))
    return {'first': float(a.mean()), 'second': float(b.mean()), 'difference': float(d.mean()),
            'sequence_bootstrap95': np.quantile(d[idx].mean(1), [.025, .975]).tolist()}


def validate_cell(rows, arrays, teacher, seed, step):
    expected = {'step': step, 'training_seed': seed, 'teacher': 'FMLM-B-OWT', 'donor': 3,
                'anchor_init': 'own', 'anchor_source': None, 'fold_batch_size': 2}
    params = {'whole_model': 89422162, 'blocks': 11877888, 'trainable': 11877888}
    for name in ['anchor4', 'anchor5']:
        row, data = rows[name], arrays[name]
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f'{name}: {key} differs from fixed protocol')
        if row['parameters'] != params or row.get('hidden_weight', 1.) != 1.:
            raise ValueError('Capacity or training loss differs')
        if not np.array_equal(data['teacher_tokens'], teacher) or data['student_tokens'].shape != teacher.shape:
            raise ValueError('Teacher token or shape mismatch')
        observed = (data['student_tokens'] == teacher).mean(1)
        for key, values in [('agreement', observed), ('kl', np.asarray(row['per_sequence_kl']))]:
            if values.shape != (len(teacher),) or not np.isfinite(values).all():
                raise ValueError('Invalid per-sequence metric')
            if not np.allclose(values, row['per_sequence_'+key], atol=1e-12, rtol=0):
                raise ValueError('Reported per-sequence agreement mismatch')
            if not np.isclose(values.mean(), row[key], atol=1e-12, rtol=0):
                raise ValueError('Reported metric mean mismatch')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('depth_as_time/results/continuation_20261103'))
    p.add_argument('--out', type=Path)
    args = p.parse_args(); root = args.root.resolve()
    out = args.out or root/'owt_training_seed_replication'
    out.mkdir(parents=True, exist_ok=True)
    paths = [root/'commit_owt_seed20261117.npz']
    with np.load(paths[0]) as z:
        teacher = z['y']
    if teacher.shape != (256, 1024):
        raise ValueError('Unexpected evaluation dimensions')
    cells = {}; joint_reference = None
    for seed in [0, 1]:
        for step in [3000, 10000]:
            stem = f'owt_quality_seed0_{step}' if seed == 0 else f'owt_native_seed1_{step}'
            path = root/f'{stem}.json'; paths.append(path); data = json.loads(path.read_text())
            for key, value in [('n', 256), ('batch_size', 2), ('seed', 20261117)]:
                if data['args'][key] != value: raise ValueError('Evaluation protocol mismatch')
            rows = data['models']; arrays = {}
            for name in ['anchor4', 'anchor5']:
                path = root/f'{stem}_{name}.npz'; paths.append(path)
                with np.load(path) as z: arrays[name] = dict(z)
            validate_cell(rows, arrays, teacher, seed, step)
            metrics = {key: paired_summary(rows['anchor4']['per_sequence_'+key], rows['anchor5']['per_sequence_'+key])
                       for key in ['agreement', 'kl']}
            path = root/(f'owt_seed0_retention_recomputed_{step}.json' if seed == 0 else f'owt_seed1_retention_{step}.json')
            paths.append(path); retention = json.loads(path.read_text())
            retention_inputs = {Path(retention['args'][k]).resolve() for k in ['covariates','first','second','frequency_reference']}
            recorded_inputs = {Path(source).resolve():h for source,h in retention['source_sha256'].items() if Path(source).resolve() in retention_inputs}
            if set(recorded_inputs) != retention_inputs: raise ValueError('Missing retention input hashes')
            for source, expected_hash in recorded_inputs.items():
                if hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
                    raise ValueError('Retention input hash mismatch: '+str(source))
            if (retention['args']['transition'] != 5 or retention['args']['special_ids'] != '50256'
                    or retention['args'].get('frequency_source', 'generated') != 'generated'
                    or retention['args'].get('frequency_sequences') is not None):
                raise ValueError('Commitment protocol mismatch')
            for name, slot in [('first','anchor4'), ('second','anchor5')]:
                if Path(retention['args'][name]).resolve() != (root/f'{stem}_{slot}.npz').resolve():
                    raise ValueError('Retention input mismatch')
            for name, expected in [('covariates', root/'commit_owt_seed20261117.npz'), ('frequency_reference', root/'owt_pilot_seed0/anchor3/initial.npz')]:
                if Path(retention['args'][name]).resolve() != expected.resolve():
                    raise ValueError('Retention calibration mismatch')
            joint = retention['joint_matched']['5']
            calibration = {k:joint[k] for k in ['confidence_edges','effective_tokens_per_group','transition_coverage','neighbor_coverage','residual_confidence_difference']}
            if joint_reference is None: joint_reference = calibration
            if calibration != joint_reference: raise ValueError('Joint adjustment population changed')
            metrics['retention_joint5'] = joint
            metrics['retention_raw'] = retention['raw']
            metrics['retention_sensitivity'] = {k:retention['joint_matched'][k] for k in ['3','10']}
            metrics['primary'] = step == 10000
            cells[f'seed{seed}_step{step}'] = metrics
    result = {'protocol': 'Fixed OWT native anchor4-minus-anchor5; 10k primary, 3k secondary; same n256 evaluation noise20261117.',
              'uncertainty': 'Whole-sequence paired bootstrap conditional on each trained model pair. Seeds shown separately; no training-seed population confidence interval.',
              'gates': {'capacity_and_training_recipe':True,'teacher_tokens_exact_across_all_cells_and_native_covariates':True,
                        'reported_agreement_reconstructed':True,'fixed_joint_overlap_population':True},
              'cells':cells,'source_sha256':{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in paths+[Path(__file__)]}}
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True)
    for seed, color in [(0,'#4477aa'),(1,'#cc6677')]:
        for i,(key,title,scale) in enumerate([('agreement','Fidelity gain (pp)',100),('kl','KL difference',1),('retention_joint5','Adjusted transition selectivity (pp)',100)]):
            means=[];lows=[];highs=[]
            for step in [3000,10000]:
                row=cells[f'seed{seed}_step{step}'][key]
                mean=row.get('difference',row.get('contrast'));lo,hi=row.get('sequence_bootstrap95',row.get('contrast_ci95'))
                means.append(scale*mean);lows.append(scale*(mean-lo));highs.append(scale*(hi-mean))
            axes[i].errorbar(np.array([0,1])+(seed-.5)*.06, means, yerr=[lows,highs],marker='o',color=color,label=f'Training seed {seed}',capsize=3)
            axes[i].set(title=title,xticks=[0,1],xticklabels=['3k secondary','10k primary']);axes[i].axhline(0,color='gray',linewidth=.7)
    axes[0].legend(fontsize=8)
    fig.suptitle('OWT anchor4 − anchor5: independent training-seed replication\nPaired sequence intervals conditional on each trained pair')
    for ext in ['png','pdf','svg']:fig.savefig(out/f'replication.{ext}',dpi=180)
    print(json.dumps(cells,indent=2))


if __name__ == '__main__': main()
