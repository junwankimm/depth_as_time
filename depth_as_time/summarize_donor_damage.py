"""Render the predeclared fixed-donor frozen-importance ranking."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for row,teacher in enumerate(['FMLM-B-LM1B','FMLM-B-OWT']):
        d=json.loads((a.run/f'{teacher}.json').read_text());kl=np.asarray(d['per_sequence_kl']);jump=np.asarray(d['per_sequence_native_commit_jump'])
        rng=np.random.default_rng(917);ix=rng.integers(0,len(kl),(2000,len(kl)));ci=np.quantile(kl[ix].mean(1),[.025,.975],axis=0);mean=kl.mean(0);j=jump.mean(0)
        colors=['#df8f44' if i==0 else '#2979b9' if i==d['transition'] else '#aaaaaa' if i==d['donor'] else '#b9c8d1' for i in range(12)]
        ax=axes[row,0];ax.bar(range(12),mean,color=colors);ax.errorbar(range(12),mean,yerr=np.maximum(np.stack([mean-ci[0],ci[1]-mean]),0),fmt='none',ecolor='black',capsize=2)
        ax.set(title=f'{teacher}: donor {d["donor"]}',ylabel='Mean KL(original || substituted)',xlabel='Recipient block (zero based)',xticks=range(12))
        ax=axes[row,1];ax.scatter(j*100,mean,c=colors,s=65,edgecolors='white')
        for i in range(12):ax.annotate(str(i),(j[i]*100,mean[i]),xytext=(4,4),textcoords='offset points',fontsize=9)
        ax.set(xlabel='Native final-token agreement increment (percentage points)',ylabel='Mean frozen substitution KL')
    fig.suptitle('Frozen MLP projection importance: largest KL at block 0 in both models\nOrange: preselected KL maximum; blue: preidentified transition; gray: donor/self',fontsize=12)
    for suffix in ('png','pdf'):fig.savefig(a.run/f'donor_damage_ranking.{suffix}',dpi=180)
    plt.close(fig)

if __name__=='__main__':main()
