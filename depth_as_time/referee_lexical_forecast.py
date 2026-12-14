"""Forecast original-FLM vocabulary timing from independent one-step student traces."""
import json

import numpy as np
from scipy.stats import rankdata

from depth_as_time.referee_paths import OUT, ROOT, interval


def lexicon(traces, specials, vocab):
    length=traces.shape[-1]
    sums=np.zeros((vocab,8))
    for sequence in traces:
        a=sequence[1:-1]
        valid=(a!=sequence[0]) & (a!=sequence[-1]) & ~np.isin(a,specials)
        depth,pos=np.where(valid)
        token=a[depth,pos].astype(np.int64)
        key=pos.astype(np.int64)*vocab+token
        unique,first,count=np.unique(key,return_index=True,return_counts=True)
        word=unique%vocab
        p=pos[first]/(length-1)
        for col,val in enumerate([np.ones(len(word)),(depth[first]+1)/(len(sequence)-1),count/len(a),p,p**2]):
            sums[:,col]+=np.bincount(word,weights=val,minlength=vocab)
        sums[np.unique(word),5]+=1
        sums[:,6]+=np.bincount(sequence[0],minlength=vocab)
        sums[:,7]+=np.bincount(sequence[-1],minlength=vocab)
    count=sums[:,0].copy()
    sums[:,1:5]/=np.maximum(count[:,None],1)
    sums[:,4]=np.sqrt(np.maximum(0,sums[:,4]-sums[:,3]**2))
    sums[:,[0,5,6,7]]=np.log1p(sums[:,[0,5,6,7]])
    return count,sums


def ridge(x,y,z):
    mean=x.mean(0); sd=np.maximum(x.std(0),1e-8)
    x=(x-mean)/sd
    beta=np.linalg.solve(x.T@x+.01*len(x)*np.eye(x.shape[1]),x.T@(y-y.mean()))
    return y.mean()+((z-mean)/sd)@beta


def corr(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:return None
    return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])


def main(ds):
    folder=ROOT/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    with np.load(folder/'stats.npz') as f:s,t=f['s_tokens'],f['t_tokens']
    v=int(max(s.max(),t.max()))+1
    cal,test=np.array_split(np.random.default_rng(61415).permutation(len(s)),2)
    ns,x=lexicon(s[cal],specials,v)
    nc,yc=lexicon(t[cal],specials,v)
    nt,yt=lexicon(t[test],specials,v)
    # Assign all vocabulary types to folds independently of their test timing.
    folds=np.random.default_rng(61447).integers(0,2,v)
    results={}
    for minimum in [5,10]:
        use=(ns>=minimum)&(nt>=minimum)
        fitted={}
        for k in ('static','plus_depth'):
            cols=[0,2,3,4,5,6,7]+([1] if k=='plus_depth' else [])
            pred=np.zeros(v)
            for j in [0,1]:
                train=(ns>=minimum)&(nc>=minimum)&(folds!=j)
                hold=use&(folds==j)
                assert train.any() and hold.any()
                pred[hold]=ridge(x[train][:,cols],yc[train,1],x[hold][:,cols])
            fitted[k]=pred
        target=yt[use,1]
        ownteach=use&(nc>=minimum)
        results[str(minimum)]={'types':int(use.sum()),'test_teacher_events_covered':float(nt[use].sum()/nt.sum()),
             'raw_student_spearman':corr(x[use,1],target),'negative_student_logfrequency_spearman':corr(-x[use,0],target),
             'matched_teacher_types':int(ownteach.sum()),'teacher_same_word_spearman':corr(yc[ownteach,1],yt[ownteach,1]),
             'raw_student_on_teacher_matched_types':corr(x[ownteach,1],yt[ownteach,1]),
             'models':{k:{'spearman':corr(y[use],target),'mae':float(np.abs(y[use]-target).mean()),
                     'fold_spearman':[corr(y[use&(folds==j)],yt[use&(folds==j),1]) for j in [0,1]]} for k,y in fitted.items()},
             'mae_gain_from_depth_by_type':interval(np.abs(fitted['static'][use]-target)-np.abs(fitted['plus_depth'][use]-target))}
    (OUT/f'{ds}_lexical_forecast.json').write_text(json.dumps(results,indent=2)+'\n')
    print(ds,results['5'],flush=True)


if __name__=='__main__':
    for ds in ('LM1B','OWT'):main(ds)
