"""Final descriptive summary of the bounded mechanism-guided experiments."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent / 'results/mechanism_audit'
    out = root / 'iteration_summary.json'
    if out.exists():
        raise FileExistsError(out)
    cases = [('donor5 / seed0', 'share_quality_seed0_3000.json'),
             ('donor5 / seed1', 'share_quality_seed1_3000.json'),
             ('donor0 / seed0', 'share_donor0_quality_seed0_3000.json')]
    summary = {'interpretation': 'Preserving the transition MLP is a mechanism-guided reuse hypothesis; '
                                'location and inherited weights remain coupled. Compression is parameter-only.',
               'compression': {}, 'source_sha256': {}}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for i, (name, file) in enumerate(cases):
        path = root / file
        data = json.loads(path.read_text())
        summary['source_sha256'][file] = hashlib.sha256(path.read_bytes()).hexdigest()
        models = data['models']
        delta = np.array(models['anchor6']['per_sequence_agreement']) - np.array(models['anchor7']['per_sequence_agreement'])
        rng = np.random.default_rng(19)
        samples = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(1)
        summary['compression'][name] = {'gain': float(delta.mean()),
            'paired_sequence_ci95': np.quantile(samples, [.025, .975]).tolist(),
            'sequences_improved': int((delta > 0).sum()), 'n_sequences': len(delta),
            'models': {v: {k: r[k] for k in ('step', 'agreement', 'kl', 'entropy', 'gen_ppl', 'parameters')}
                       for v, r in models.items()}, 'teacher': data['teacher']}
        for variant, dx, color in [('anchor6', -.17, '#247b69'), ('anchor7', .17, '#a0a0a0')]:
            axes[1].bar(i + dx, models[variant]['agreement'], width=.30, color=color,
                        label=variant if i == 0 else None)
    axes[1].set_xticks(range(len(cases)), [name.replace(' / ', '\n') for name, _ in cases])
    axes[1].set(ylim=(0, 1), ylabel='Agreement with original FMLM',
                title='Same 59.09M parameters, 3000 training steps')
    axes[1].legend(title='Reserved MLP slot')
    component = json.loads((root / 'cross_dataset_components.json').read_text())
    for name, color in [('LM1B', '#2d659e'), ('OWT', '#b96a32')]:
        r = component['models'][name]
        for kind, linestyle in [('mlp', '-'), ('attention', '--')]:
            axes[0].plot([-1, 0, 1], r['component_mean_agreement'][kind], marker='o',
                         color=color, linestyle=linestyle, label=f'{name} {kind}')
    axes[0].set(ylim=(0, 1), ylabel='Agreement after component substitution',
                xlabel='Position relative to prespecified transition',
                title='Identical donors; oracle update-norm correction')
    axes[0].set_xticks([-1, 0, 1])
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('A local MLP exception to shared computation; not proof of teacher-time replay')
    fig.savefig(root / 'iteration_overview.pdf')
    fig.savefig(root / 'iteration_overview.png', dpi=160)
    for file in ['elf_pair_pilot_seed17.json', 'elf_pair_confirm_seed29.json']:
        d = json.loads((root / file).read_text())
        assert d['exact_pair_gate']['passed']
        summary[file] = {'n': d['args']['n'], 'tokens': d['args']['tokens'],
                        'teacher_agreement_by_source': {name: {k: fit['continuation']['teacher_agreement']['mean']
                                                               for k, fit in source['fits'].items()}
                                                       for name, source in d['sources'].items()}}
    with out.open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(out)


if __name__ == '__main__':
    main()
