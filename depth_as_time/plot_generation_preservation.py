"""Compact figures from completed feature-MMD and Gaussian-input diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mmd', type=Path, required=True)
    p.add_argument('--gaussian', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m, g = [json.loads(path.read_text()) for path in (a.mmd, a.gaussian)]
    colors = ['#176e9c', '#d27a26']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'savefig.dpi': 180})
    evaluations = sorted(m['evaluations'].items(), key=lambda item: item[1]['anchor6']['source_model']['step'])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, size in zip(axes, ('n1024', 'n512')):
        for j, variant in enumerate(('anchor6', 'anchor7')):
            x = np.arange(len(evaluations)) + (j - .5) * .13
            rows = [value[variant][size] for _, value in evaluations]
            y = np.array([row['mmd2_u'] for row in rows])
            ci = np.array([row['descriptive_resampling_percentiles_95'] for row in rows]).T
            ax.errorbar(x, y, yerr=np.maximum(np.vstack((y-ci[0], ci[1]-y)), 0),
                        fmt='o-', capsize=3, color=colors[j], label=variant)
        ax.axhline(0, color='.7', lw=.8)
        ax.set_xticks(range(len(evaluations)), [f"{v['anchor6']['source_model']['step']//1000}k" for _, v in evaluations])
        ax.set_xlabel('Distillation updates')
        ax.set_title(f"{size[1:]} paired sequences")
    ref = m['original_split_reference_n512']['mmd2_u']
    axes[1].axhline(ref, color='.2', ls=':', label='Original split vs split (512 each)')
    axes[0].set_ylabel('GPT2-feature U-MMD² to original (lower is closer)')
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, loc='upper right', fontsize=8)
    fig.suptitle('Preservation of original-generator features; independent calibration bandwidth')
    fig.text(.5, .015, 'Whiskers: descriptive resampling percentiles; no null inference or real-text quality claim.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, .95))
    for suffix in ('png', 'svg'):
        fig.savefig(a.out / f'feature_preservation.{suffix}')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    names = ('original', 'anchor6_step30000')
    labels = ('Original', 'Anchor6, 30k')
    for i, name in enumerate(names):
        row = g['models'][name]
        for j, (mode, title) in enumerate((('vocabulary_noise', 'Native vocabulary noise'),
                                         ('hidden_noise', 'Gaussian hidden noise'))):
            x = i + (j - .5) * .32
            storage = row['native_storage' if j == 0 else 'gaussian_storage']
            values = [storage['parameter_plus_buffer_scalars'] / 1e6,
                      row['generation'][mode]['gen_ppl'], row['generation'][mode]['entropy']]
            for ax, value in zip(axes, values):
                ax.bar(x, value, width=.3, color=colors[j], label=title if i == 0 else None)
                ax.text(x, value, f'{value:.2f}', ha='center', va='bottom', fontsize=8)
    for ax, title in zip(axes, ('Parameters + persistent buffers (M)', 'Legacy GPT2 PPL', 'Mean sequence unigram entropy')):
        ax.set_title(title)
        ax.set_xticks(range(2), labels)
        ax.margins(y=.20)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Gaussian input compression: n=1024 independent samples per mode')
    fig.text(.5, .015, 'Input law matches in real arithmetic; finite precision changes some tokens. Separate-process artifact reload is bitwise exact.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, .95))
    for suffix in ('png', 'svg'):
        fig.savefig(a.out / f'gaussian_input_preservation.{suffix}')
    plt.close(fig)
    provenance = {'inputs': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (a.mmd, a.gaussian, Path(__file__))},
                  'reference_warning': 'Original-split U-MMD is near its degenerate equality null. '
                     'Naive percentile bootstrap is positively biased there; its interval is deliberately not plotted. '
                     'The signed point estimate is retained. All intervals are descriptive, not hypothesis tests.'}
    (a.out / 'figure_provenance.json').write_text(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
