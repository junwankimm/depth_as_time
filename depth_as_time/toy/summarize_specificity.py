"""Small publication-style summary of the frozen categorical toy control."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    output=args.directory/'frozen_toy_component_controls'
    if any(output.with_suffix(s).exists() for s in ('.pdf','.png','.json')):
        raise FileExistsError('Refusing to overwrite frozen toy summary')
    data=json.loads((args.directory/'summary.json').read_text())
    models=sorted(data['models'],key=lambda m:('c8' in m['tag'],m['depth'],m['tag']))
    table=[]
    for model in models:
        slot=model['transition_slot']
        row=model['all_slots'][slot]
        contrast=model['transition_contrast']
        if not contrast['available']:
            raise ValueError('This plot requires an interior native transition')
        table.append({'tag':model['tag'],'depth':model['depth'],'transition_slot':slot,
                      'contrast_pp':100*contrast['mean'],
                      'interval_pp':[100*v for v in contrast['sequence_bootstrap_95ci']],
                      'attention_agreement':row['attention_norm_matched_agreement'],
                      'mlp_agreement':row['mlp_norm_matched_agreement'],
                      'native_agreement_jump':float(np.diff(model['calibration_agreement'])[slot]),
                      'mean_marginal_entropy':model['marginals']['mean_entropy']})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.7),gridspec_kw={'width_ratios':[1.2,1]})
    colors={'independent':'#386cb0','joint':'#d95f02'}
    labels=[]
    for i,row in enumerate(table):
        coupling='joint' if 'c8' in row['tag'] else 'independent'
        seed=next((int(part[1:]) for part in row['tag'].split('_') if part.startswith('s')),0)
        label=f'{coupling.title()}, seed {seed}' if row['depth']==8 else f'{coupling.title()}, 16 blocks'
        labels.append(label)
        low,high=row['interval_pp']; mean=row['contrast_pp']
        marker='s' if row['depth']==16 else 'o'
        axes[0].errorbar(mean,i,xerr=[[mean-low],[high-mean]],fmt=marker,color=colors[coupling],capsize=3,markersize=5)
        axes[1].scatter(100*row['native_agreement_jump'],mean,c=colors[coupling],marker=marker,s=35)
        short=('J' if coupling=='joint' else 'I')+(str(seed) if row['depth']==8 else '16')
        axes[1].annotate(short,(100*row['native_agreement_jump'],mean),xytext=(5,3),textcoords='offset points',fontsize=8)
    axes[0].set_yticks(range(len(table)),labels)
    axes[0].invert_yaxis()
    axes[0].axvline(0,color='0.4',ls='--',lw=1)
    axes[0].set_xlabel('Transition-local MLP sensitivity (percentage points)')
    axes[0].set_title('No checkpoint reproduces the positive FMLM contrast')
    axes[1].axhline(0,color='0.4',ls='--',lw=1)
    axes[1].set_xlabel('Native-head agreement gain at transition (pp)')
    axes[1].set_ylabel('Transition-local MLP sensitivity (pp)')
    axes[1].set_title('An abrupt readout change is insufficient')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.18)
    fig.text(.02,.025,'Positive contrast = greater MLP than attention disruption at the transition versus its two neighbors.\n'
             'Oracle update-norm matching; common donors exclude all three recipients. Intervals resample evaluation sequences.\n'
             'Existing priors are not exactly marginal matched. I/J denote independent/joint; squares denote 16 blocks.',fontsize=8)
    fig.tight_layout(rect=(0,.14,1,1))
    fig.savefig(output.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(output.with_suffix('.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)
    with output.with_suffix('.json').open('x') as stream:
        json.dump({'source_job':data['job_id'],'table':table,'claim':'Joint categorical generation and native commitment '
                   'are not sufficient to reproduce the measured real-FMLM component contrast in these checkpoints'},stream,indent=2)


if __name__=='__main__': main()
