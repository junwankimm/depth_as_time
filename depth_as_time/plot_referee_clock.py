"""Plot the native-path identification control and the fixed-depth intervention."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depth_as_time.referee_paths import OUT


def read(name):return json.loads((OUT/name).read_text())


def main(fresh_backend=None):
    fig,grid=plt.subplots(2,2,figsize=(9.8,6.7),layout='constrained')
    axes=[grid[0,0],grid[1,0],grid[1,1]]
    palette={'LM1B':'#17677a','OWT':'#b35a32'}
    for ds,color in palette.items():
        for known,style in [(False,'-'),(True,'--')]:
            j=read(f'{ds}_known_order.json' if known else f'{ds}_archive_paths.json')
            ids=np.array(j['path_query_indices']['monotone'])
            # Held-out teacher positive uses every other sampled query as its matching ruler.
            tau=ids*4/128 if known else np.asarray(j['saved_query_indices'])[ids]/128
            axes[0].plot(range(1,12),tau,style,color=color,linewidth=2,label=f'{ds}, '+('teacher control' if known else 'student'))
    axes[0].set(title='Can depth identify teacher time?',xlabel='Interior depth or control index',ylabel='Selected teacher query (τ)',xticks=[1,3,5,7,9,11],ylim=(-.02,1.01))
    axes[0].legend(frameon=False,fontsize=7)
    j=read('clock_summary.json')
    for h,col in [('0.5','#17677a'),('0.75','#b35a32')]:
        pts=[j['first_stage'][k][h]['kl'] for k in ['fin12','fin10','fin8']]
        means=np.array([x['mean'] for x in pts]);ci=np.array([x['ci'] for x in pts])
        axes[1].errorbar([.5,.6,.75],means,yerr=[means-ci[:,0],ci[:,1]-means],fmt='o-',color=col,capsize=3,label=f'Requested τ = {h}')
    axes[1].set(title='Same sixth block, different training',xlabel='Horizon taught at depth 6',ylabel='KL from requested distribution',xticks=[.5,.6,.75])
    axes[1].legend(frameon=False,fontsize=8)
    for h,col in [('0.5','#17677a'),('0.75','#b35a32')]:
        pts=[j['frozen_handoff_by_rate'][h][k]['acc'] for k in ['fin12','fin10','fin8']]
        means=np.array([x['mean'] for x in pts])*100;ci=np.array([x['ci'] for x in pts])*100
        axes[2].errorbar([.5,.6,.75],means,yerr=[means-ci[:,0],ci[:,1]-means],fmt='o-',color=col,capsize=3,label=f'Resume τ = {h}')
    axes[2].set(title='Resume the original generator',xlabel='Horizon taught at depth 6',ylabel='Two-step token agreement (%)',xticks=[.5,.6,.75])
    axes[2].legend(frameon=False,fontsize=8)
    lexical=grid[0,1]
    lexical.axhline(0,color='0.6',linewidth=.7)
    comparisons=[('paired_per_position','Same input','#17677a'),('cross_input_per_position','Same word, other inputs','#b35a32'),
                 ('paired_minus_cross_input','Paired difference','#4e5559')]
    for index,(field,label,color) in enumerate(comparisons):
        if fresh_backend:
            tag='_cpu' if fresh_backend=='cpu' else ''
            field_name={'paired_per_position':'paired','cross_input_per_position':'other_inputs',
                        'paired_minus_cross_input':'paired_minus_other'}[field]
            points=[read(f'{ds}_fresh128{tag}_confirmation.json')['word'][field_name] for ds in ('LM1B','OWT')]
        else:
            points=[read(ds+'_clock_specificity.json')['word'][field] for ds in ('LM1B','OWT')]
        x=np.arange(2)+(index-1)*.16
        y=100*np.array([v['mean'] for v in points])
        ci=100*np.array([v['ci'] for v in points])
        lexical.errorbar(x,y,yerr=[y-ci[:,0],ci[:,1]-y],fmt='o',capsize=3,label=label,color=color)
    lexical.set(title='Word identity on new noise' if fresh_backend else 'Where does the ordering come from?',xticks=[0,1],xticklabels=['LM1B','OWT'],
                ylabel='Forward − reverse advantage (pp)',xlim=(-.35,1.35),ylim=(-.07,.34))
    lexical.legend(frameon=False,fontsize=8,ncol=2,loc='upper left')
    for ax in [*axes,lexical]:
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.2)
    for ext in ('png','pdf'):fig.savefig(OUT/f'teacher_clock_evidence.{ext}',dpi=160)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--fresh-backend',choices=['cpu','gpu'])
    main(parser.parse_args().fresh_backend)
