"""CPU-only descriptive summaries and figures for a completed mechanism pilot.

Donors are fixed interventions, not independent random samples. Confidence
intervals resample sequences after averaging the fixed nonidentity donors.
These are descriptive pilot intervals, without multiple-comparison correction.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def mean_ci(values, seed=0):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return {'mean': float(x.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist(),
            'n_sequences': len(x)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    a = parser.parse_args()
    out = a.run / 'descriptive_summary.json'
    if out.exists():
        raise FileExistsError(out)
    names = ['elf_pipeline', 'lm1b_transition', 'elf_time', 'lm1b_time']
    data = {n: json.loads((a.run / f'{n}.json').read_text()) for n in names}
    if not data['elf_pipeline']['controls']['passed']:
        raise ValueError('ELF exact controls failed')
    tr = data['lm1b_transition']
    if tr['status'] != 'complete' or not tr['identity_controls']['all_passed']:
        raise ValueError('FMLM identity controls failed')
    summary = {'input_sha256': {n: hashlib.sha256((a.run / f'{n}.json').read_bytes()).hexdigest()
                                for n in names}, 'time': {}, 'transition': {},
               'intervals': 'sequence bootstrap; fixed nonidentity donors averaged before resampling; descriptive only'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for row, family in enumerate(['elf', 'lm1b']):
        d = data[f'{family}_time']
        ts = d['metadata']['sampled_times']
        targets = d['target_order'][:-1]
        steps = [t['step'] for t in ts]
        layers = [f'student/layer_{i}' for i in range(13)]
        known = [f'teacher/step_{k}' for k in steps]
        target_sources = [f'teacher_target/step_{k}' for k in steps]
        if not all(k in d['sources'] for k in target_sources):
            raise ValueError('Target cross-prediction rows missing: use the reviewed pilot revision')
        sm = {'sampled_times': ts, 'student_selected_times': [], 'known_teacher_selected_times': [],
              'student_test_r2': {}, 'teacher_target_offdiagonal_test_r2': {}}
        for key in layers + ['student/answer']:
            r = d['sources'][key]
            sm['student_selected_times'].append({'source': key, 'time': r['validation_selected_time'],
                                                  'selected_test_r2': r['selected_test_r2']})
            sm['student_test_r2'][key] = r['test_r2_by_time']
        for key in known:
            r = d['sources'][key]
            sm['known_teacher_selected_times'].append({'source': key, 'time': r['validation_selected_time'],
                                                        'selected_test_r2': r['selected_test_r2']})
        for i, key in enumerate(target_sources):
            vals = d['sources'][key]['test_r2_by_time']
            sm['teacher_target_offdiagonal_test_r2'][key] = [v for j, v in enumerate(vals) if i != j]
        summary['time'][family] = sm
        for col, (sources, title) in enumerate([(layers, 'Student layer'), (known, 'Known teacher hidden'),
                                                (target_sources, 'Teacher target → target ridge')]):
            matrix = np.array([d['sources'][k]['test_r2_by_time'] for k in sources])
            ax = axes[row, col]
            im = ax.imshow(matrix, aspect='auto', vmin=0, vmax=1, cmap='viridis')
            ax.set_xticks(range(len(steps)), steps)
            labels = range(13) if col == 0 else steps
            ax.set_yticks(range(len(sources)), labels)
            ax.set_xlabel('Target teacher query step')
            ax.set_ylabel('Source layer' if col == 0 else 'Source teacher query step')
            ax.set_title(f'{family.upper()}: {title}\nTest R²; minimum {matrix.min():.2f} (color clipped at 0)')
            fig.colorbar(im, ax=ax, shrink=.7)
    fig.suptitle('Held-out time ruler audit: different target instruments across model families')
    fig.savefig(a.run / 'time_calibration.pdf')
    fig.savefig(a.run / 'time_calibration.png', dpi=160)
    plt.close(fig)

    components = ['whole', 'core', 'modulation', 'attention', 'mlp']
    recipients = tr['recipients']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for oracle, ax in zip([False, True], axes):
        for c in components:
            means, lower, upper = [], [], []
            for r in recipients:
                rows = [x for x in tr['interventions'] if x['recipient'] == r and x['component'] == c
                        and x['oracle_norm_matching'] == oracle and not x['identity_control']]
                if not rows:
                    raise ValueError('Expected both raw/oracle nonidentity interventions')
                vals = np.array([x['token_agreement'] for x in rows]).mean(0)
                stats = mean_ci(vals)
                k = f'recipient_{r}/{c}/oracle_{oracle}'
                summary['transition'][k] = {**stats, 'donors': [x['donor'] for x in rows]}
                means.append(stats['mean']); lower.append(stats['ci95'][0]); upper.append(stats['ci95'][1])
            ax.plot(recipients, means, marker='o', label=c)
            ax.fill_between(recipients, lower, upper, alpha=.1)
        ax.set(title='Oracle residual-norm matched' if oracle else 'Unscaled substitutions',
               xlabel='Recipient block (zero-based)', ylabel='Agreement with unmodified model', ylim=(0, 1))
        ax.set_xticks(recipients)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('LM1B: mean across fixed nonidentity donors, sequence bootstrap 95% intervals')
    fig.savefig(a.run / 'transition_components.pdf')
    fig.savefig(a.run / 'transition_components.png', dpi=160)
    plt.close(fig)

    elf = data['elf_pipeline']
    summary['elf_exact_controls'] = elf['controls']
    summary['elf_commit'] = {k: v['mean_depth'] for k, v in elf['commit'].items()}
    summary['elf_context'] = {k: v for k, v in elf['metrics'].items()
                              if k.startswith('decoder_no_new_context') and k.endswith('/agreement')}
    summary['elf_restart'] = {k: v for k, v in elf['metrics'].items()
                              if k.startswith('restart/') and k.endswith('/agreement_teacher')}
    with out.open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(out)


if __name__ == '__main__':
    main()
