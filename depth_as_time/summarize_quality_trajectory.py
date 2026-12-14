"""Render the fixed-seed native-anchor continuation without selecting checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_as_time.summarize_anchor_identification import interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('depth_as_time/results/continuation_20261103'))
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.steps != sorted(set(args.steps)):
        raise ValueError('Supply unique increasing, preselected checkpoints')
    if args.out.exists():
        raise FileExistsError(args.out)
    reference, reference_metrics, hashes, rows = None, None, {}, []
    for step in args.steps:
        path = args.root / f'quality_seed1_{step}.json'
        audit_path = args.root / f'quality_seed1_{step}_clean_audit.json'
        commit_path = args.root / f'commit_joint_lm1b_seed1_{step}_n1024.json'
        data, audit, commit = [json.loads(p.read_text()) for p in (path, audit_path, commit_path)]
        assert data['args']['seed'] == 20261117 and data['args']['n'] == 1024
        assert audit['text_protocol'] == 'source_clean'
        models, arrays = {}, {}
        for variant in ('anchor6', 'anchor7'):
            model = data['models'][variant]
            assert model['step'] == step and model['training_seed'] == 1
            assert model['donor'] == 5 and model['parameters']['whole_model'] == 59087930
            assert model.get('hidden_weight', 1.) == 1. and model['anchor_source'] is None
            token_path = path.with_name(path.stem + '_' + variant + '.npz')
            with np.load(token_path) as archive:
                teacher, student = archive['teacher_tokens'], archive['student_tokens']
                if reference is None:
                    reference = teacher.copy()
                assert np.array_equal(reference, teacher), str(token_path)
                agreement = (teacher == student).mean(1)
                assert np.allclose(agreement, model['per_sequence_agreement'], rtol=0, atol=0)
            arrays[variant] = agreement
            models[variant] = {
                'agreement': interval(agreement), 'kl': interval(np.asarray(model['per_sequence_kl'])),
                'legacy_ppl': model['gen_ppl'], 'entropy': model['entropy'],
                'source_clean_ppl': audit['models'][variant]['strict']['ppl'],
                'source_clean_ppl_ratio': audit['paired_ppl_ratio_to_teacher'][variant]['strict'],
                'source_special_fraction': audit['models'][variant]['source_special_fraction'],
            }
            hashes[str(token_path)] = hashlib.sha256(token_path.read_bytes()).hexdigest()
        if reference_metrics is None:
            reference_metrics = data['teacher']
        assert data['teacher'] == reference_metrics
        rows.append({'step': step, 'models': models,
                     'anchor6_minus_anchor7_agreement': interval(arrays['anchor6'] - arrays['anchor7']),
                     'joint_commitment_contrast': commit['joint_matched']['5']})
        for p in (path, audit_path, commit_path):
            hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    x = np.array(args.steps) / 1000
    for variant, color in [('anchor6', '#2b6cb0'), ('anchor7', '#d97706')]:
        values = [r['models'][variant] for r in rows]
        for ax, key, scale in [(axes[0, 0], 'agreement', 100), (axes[0, 1], 'source_clean_ppl_ratio', 1)]:
            point_key = 'mean' if key == 'agreement' else 'ratio'
            ci_key = 'ci95' if key == 'agreement' else 'sequence_bootstrap_ci95'
            y = np.array([v[key][point_key] for v in values]) * scale
            lo, hi = np.array([v[key][ci_key] for v in values]).T * scale
            ax.errorbar(x, y, yerr=[y-lo, hi-y], marker='o', capsize=3, color=color, label=variant)
        axes[1, 0].plot(x, [v['entropy'] for v in values], marker='o', color=color, label=variant)
    axes[0, 1].axhline(1, color='black', ls='--', lw=1)
    axes[1, 0].axhline(reference_metrics['entropy'], color='black', ls='--', lw=1, label='Original')
    q = [r['joint_commitment_contrast'] for r in rows]
    y = np.array([v['contrast'] for v in q])*100
    lo, hi = np.array([v['contrast_ci95'] for v in q]).T*100
    axes[1, 1].errorbar(x, y, yerr=[y-lo, hi-y], marker='o', capsize=3, color='#805ad5')
    axes[1, 1].axhline(0, color='black', lw=1)
    labels = ['Original-token agreement (%)', 'Clean-text PPL / original PPL',
              'Token unigram entropy (nats)', 'Matched commitment selectivity (pp)']
    for ax, label in zip(axes.flat, labels):
        ax.set(xlabel='Training updates (thousands)', ylabel=label, xticks=x)
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    axes[1, 0].legend()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png', 'svg'):
        fig.savefig(args.out.with_suffix('.'+extension), dpi=170)
    result = {'protocol': 'Unchanged native sharing, fixed seed1; same1024 generation noises seed20261117. '
              'Complete declared checkpoint trajectory, without best-checkpoint selection. '
              'Intervals resample sequences conditional on fitted checkpoints, not training seeds. '
              'Commitment panel is confidence/frequency overlap-adjusted anchor6-minus7 transition-versus-neighbor contrast.',
              'teacher': reference_metrics, 'rows': rows, 'source_sha256': hashes}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps([{k: v for k, v in r.items() if k != 'models'} for r in rows], indent=2))


if __name__ == '__main__':
    main()
