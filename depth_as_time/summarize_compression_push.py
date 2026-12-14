"""Summarize within-input contrasts for the width and precision transfer experiments."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent/'results/compression_push'
def read(p):
    return json.loads(p.read_text())

def difference(x,y):
    delta=np.asarray(x)-np.asarray(y)
    indices=np.random.default_rng(75211).integers(0,len(delta),(5000,len(delta)))
    return {'difference':float(delta.mean()),'paired_ci':np.quantile(delta[indices].mean(1),[.025,.975]).tolist()}

def cols(data,col=0):
    return {k:np.asarray(v)[:,col] for k,v in data.items()}

def pct(data):
    return {k:float(100*np.mean(v)) for k,v in data.items()}

def main():
    out={}
    fig,axes=plt.subplots(3,2,figsize=(10,9.3),height_ratios=[1,1,.95])
    for j,(ds,cut) in enumerate([('LM1B',6),('OWT',4)]):
        folder=ROOT/'precision_transfer'/ds
        width_file='native_budget' if ds=='LM1B' else 'native_budget_owt'
        width=read(ROOT/'width_cpu'/f'{width_file}_native_reference.json')['per_sequence_agreement']
        p=read(folder/'results.json');single=cols(p['per_sequence'])
        a=read(folder/'all_layers.json');all_slots=cols(a['per_sequence'])
        s=read(folder/'sparse.json');sparse=cols(s['per_sequence'])
        proj=cols(read(folder/'projection.json')['per_sequence'])
        native_width=read(ROOT/'width_cpu'/f'{width_file}.json')
        ranks=sorted(range(12),key=lambda i:-all_slots[str(i)].mean())
        with np.load(Path(__file__).resolve().parent/f'results/continuation_20261103/commit_{ds.lower()}_seed20261117.npz') as f:
            commits=np.bincount(f['commit'].ravel(),minlength=13)[1:13]/f['commit'].size
        assert np.argmax(commits)==cut
        out[ds]={'index_base':0,'native_commit_peak':cut,'rank_by_fresh_agreement':ranks,'rank_by_relative_weight_mse':np.argsort(a['relative_weight_mse'])[::-1].tolist(),
            'width_parameters':native_width['parameters'],'width_agreement_percent':pct(width),
            'width_vs_neighbor':difference(width[f'protect{cut}'],width[f'protect{cut+1}']),
            'width_vs_uniform':difference(width[f'protect{cut}'],width['uniform']),
            'precision_bytes':p['bytes'],'precision_agreement_percent':pct(single),
            'precision_vs_neighbor':difference(single['transition'],single['neighbor']),
            'precision_vs_uniform':difference(single['transition'],single['uniform']),
            'all_layer_agreement_percent':pct(all_slots),'all_layer_n':a['n'],
            'projection_agreement_percent':pct(proj),'sparse_agreement_percent':pct(sparse),
            'sparse32_vs_random32':difference(sparse['signal32'],sparse['random32']),
            'sparse32_vs_full8':difference(sparse['signal32'],sparse['full_q8']),
            'sparse32_vs_uniform':difference(sparse['signal32'],sparse['uniform']),
            'sparse_patch_bytes':s['patch_bytes'],'sparse_n':s['n']}
        xs=np.arange(12)
        accuracy_curve=np.array([all_slots[str(i)].mean() for i in xs])
        # Quantization agreement is discrete. Preserve ties with average ranks.
        out[ds]['commit_frequency_vs_precision_agreement_spearman']={
            'twelve_blocks':float(spearmanr(commits,accuracy_curve).statistic),
            'excluding_commit_peak':float(spearmanr(commits[xs!=cut],accuracy_curve[xs!=cut]).statistic)}
        ax=axes[0,j];ax.bar(xs,100*commits,color=['#ba5537' if i==cut else '#b6c8d2' for i in xs])
        ax.set(title=f'{ds}  ·  native token commitment',ylabel='Tokens committing here (%)',xticks=xs)
        bx=axes[1,j];gain=[100*(all_slots[str(i)]-all_slots['uniform']).mean() for i in xs]
        intervals=np.array([difference(all_slots[str(i)],all_slots['uniform'])['paired_ci'] for i in xs])*100
        errors=np.vstack([np.asarray(gain)-intervals[:,0],intervals[:,1]-np.asarray(gain)])
        bx.bar(xs,gain,color=['#ba5537' if i==cut else '#467488' for i in xs],yerr=errors,
               error_kw={'elinewidth':1,'capsize':2,'ecolor':'#28383f'})
        bx.axhline(0,color='#555',linewidth=.8)
        bx.set(title='One MLP upgraded from 4 to 8 bits',ylabel='Agreement gain (pp)',xlabel='Transformer block (zero-based)',xticks=xs)
        cohorts=read(ROOT/'retention'/'precision'/f'{ds}_results.json')
        depth=np.arange(13)
        rows=[cohorts['depths'][str(i)] for i in depth]
        points=np.array([row['gain_pp'] for row in rows])
        interval=np.array([row['paired_sequence_ci95'] for row in rows])
        ax3=axes[2,j]
        ax3.errorbar(depth,points,yerr=np.vstack([points-interval[:,0],interval[:,1]-points]),
                     color='#467488',fmt='o',ms=4,elinewidth=1,capsize=2)
        ax3.scatter([cut+1],[points[cut+1]],s=38,color='#ba5537',zorder=3)
        ax3.axhline(0,color='#555',linewidth=.8)
        ax3.set(title='Peak vs. neighbor Q8, by token cohort',ylabel='Agreement difference (pp)',
                xlabel='Depth of final token commitment (0 = input)',xticks=depth)
        for axis in (ax,bx,ax3):
            axis.spines[['right','top']].set_visible(False)
            axis.set_axisbelow(True);axis.grid(axis='y',alpha=.15)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(ROOT/f'precision_by_depth.{ext}',dpi=165)
    (ROOT/'transfer_summary.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
