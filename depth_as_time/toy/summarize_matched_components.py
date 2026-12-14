"""Plot all slots and quality gates for the prespecified six matched toy cells."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    summary=json.loads((args.directory/'summary.json').read_text())
    cells=sorted(summary['cells'],key=lambda c:(c['readout']=='raw',c['sigma'],c['coupling']=='product'))
    if len(cells)!=6: raise ValueError('Expected all six prespecified cells')
    raw_clocks={json.loads((args.directory/(c['tag']+'.json')).read_text())['training_result']['args'].get('time_coordinate','categorical') for c in cells if c['readout']=='raw'}
    clock_note='CE uses the original categorical clock; raw-MSE cells use '+', '.join(sorted(raw_clocks))+' time.'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    for metric in ('agreement','mse'):
        output=args.directory/('matched_components_'+metric)
        if any(output.with_suffix(ext).exists() for ext in ('.png','.pdf')):
            raise FileExistsError('Refusing to overwrite figure')
        fig,axes=plt.subplots(3,2,figsize=(10.8,10.),sharex=True,sharey=metric=='agreement')
        for ax,cell in zip(axes.flat,cells):
            slots=np.arange(len(cell['all_slots']))+1
            for component,color in [('attention','#386cb0'),('mlp','#d95f02')]:
                ax.plot(slots,[r[component+'_norm_matched_'+metric] for r in cell['all_slots']],'-o',
                        color=color,markersize=3,label='MLP' if component=='mlp' else 'Attention')
            for name,linestyle in [('argmax','--'),('mse_progress',':')]:
                ax.axvline(cell['transition_slots'][name]+1,color='0.4',ls=linestyle,lw=1,
                           label='Native '+('argmax gain' if name=='argmax' else 'MSE reduction'))
            head='CE, categorical' if cell['readout']=='probability' else 'Raw MSE, '+('categorical' if cell['sigma']==0 else 'Gaussian-smoothed')
            ax.set_title(head+' / '+cell['coupling'])
            fit=cell['fit_summary']['normalized_mse_to_exact']
            moments=cell['endpoint_moments']
            note=f'Endpoint normalized MSE {fit:.3f}'
            if cell['sigma']>0:
                ratio=moments['student']['mode_orthogonal_trace_ratio']
                reference=moments['exact_flow']['mode_orthogonal_trace_ratio']
                note+=f'; noise trace ratio {ratio:.2f} (flow {reference:.2f})'
            ax.text(.02,.03,note,transform=ax.transAxes,fontsize=7,
                    bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
            ax.set_xticks(slots)
            ax.grid(alpha=.15)
            ax.spines[['top','right']].set_visible(False)
            if metric=='agreement':ax.set_ylim(0,1.02)
            else:ax.set_ylim(bottom=0)
        axes[0,0].legend(fontsize=7,ncol=2,loc='best')
        for ax in axes[-1]:ax.set_xlabel('Recipient block (one-based)')
        for ax in axes[:,0]:ax.set_ylabel('Final token agreement' if metric=='agreement' else 'Normalized output MSE')
        fig.text(.02,.015,'Same-input substitutions; oracle total-update norm matching; all nonself donors shown per slot. '
                 'Transitions selected on independent calibration noise.\n'
                 'One training seed. Curves are component sensitivity, not cross-token mediation. '
                 'Continuous support comparisons require adequate Gaussian variance.\n'+clock_note,fontsize=8)
        fig.tight_layout(rect=(0,.06,1,1))
        fig.savefig(output.with_suffix('.pdf'),bbox_inches='tight')
        fig.savefig(output.with_suffix('.png'),dpi=180,bbox_inches='tight')
        plt.close(fig)


if __name__=='__main__':main()
