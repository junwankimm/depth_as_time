"""Distinguish sample-specific word ordering and coarse phases in the centered clock."""
import argparse
from collections import defaultdict
import json

import numpy as np

from depth_as_time.experiments.analysis.teacher_time_maps import OUT, choose, interval, stats
from depth_as_time.lib.paths import RESULTS


def curves(s,t,specials):
    out=[]
    for a,b in zip(s,t):
        raw,expected,_=stats(a,b,specials)
        val=raw-expected
        out.append(val-val.mean(0))
    return np.stack(out)


def two_stage(fit):
    best=-np.inf
    for k in range(1,len(fit)):
        early=fit[:k].sum(0)
        late=fit[k:].sum(0)
        scores=early[:,None]+late[None,:]
        scores[np.tril_indices(len(early),-1)]=-np.inf
        i,j=np.unravel_index(scores.argmax(),scores.shape)
        if scores[i,j]>best:
            best=scores[i,j]
            path=np.r_[np.full(k,i),np.full(len(fit)-k,j)]
    return path


def events(s,t,specials):
    excluded=np.vstack([s[0],s[-1],t[0],t[-1]])
    st=s[1:-1]; tt=t[1:-1]
    vs=(~np.isin(st,specials)) & (st[None]!=excluded[:,None]).all(0)
    vt=(~np.isin(tt,specials)) & (tt[None]!=excluded[:,None]).all(0)
    pos=np.flatnonzero(((st[:,None]==tt[None]) & vs[:,None] & vt[None]).any((0,1)))
    result=[]
    for p in pos:
        shared=np.intersect1d(st[vs[:,p],p],tt[vt[:,p],p])
        for w in shared:
            a=(st[:,p]==w).astype(float)
            b=(tt[:,p]==w).astype(float)
            bucket=lambda k: 0 if k==1 else (1 if k<=4 else 2)
            key=(int(w),bucket(int(a.sum())),bucket(int(b.sum())))
            result.append((key,a-a.mean(),b-b.sum()/vt[:,p].sum()*vt[:,p]))
    return result


def main(ds):
    folder=RESULTS/('onestep' if ds=='LM1B' else 'owt/onestep')
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    with np.load(folder/'stats.npz') as f:s,t,saved=f['s_tokens'],f['t_tokens'],f['cross_steps']
    cal,test=np.array_split(np.random.default_rng(61415).permutation(len(s)),2)
    val=curves(s,t,specials); fit=val[cal].mean(0)
    fwd,rev,split=choose(fit),choose(fit,True),two_stage(fit)
    d=np.arange(len(fwd))
    def score(a,p):return a[:,d,p].mean(1)
    whole=score(val[test],fwd)-score(val[test],rev)
    results={'forward_solver':saved[fwd+1].tolist(),'reverse_solver':saved[rev+1].tolist(),
             'two_stage_solver':saved[split+1].tolist(),'forward_minus_two_stage':interval(score(val[test],fwd)-score(val[test],split)),
             'forward_minus_reverse':interval(whole)}
    ev=[events(a,b,specials) for a,b in zip(s,t)]
    for name,keyfn in [('word',lambda k:k[:1]),('word_and_counts',lambda k:k)]:
        pools=defaultdict(list)
        for i in cal:
            for key,_,b in ev[i]:pools[keyfn(key)].append(b)
        means={k:np.mean(v,axis=0) for k,v in pools.items()}
        out=[]
        for j,i in enumerate(test):
            count=0; observed=0.; lexical=0.; all_own=0.
            for key,a,b in ev[i]:
                paired=(a*(b[fwd]-b[rev])).mean()
                all_own+=paired
                other=means.get(keyfn(key))
                if other is None:continue
                count+=1
                observed+=paired
                lexical+=(a*(other[fwd]-other[rev])).mean()
            assert abs(all_own/s.shape[-1]-whole[j])<1e-9
            out.append([len(ev[i]),count,observed,lexical])
        row=np.array(out); n=s.shape[-1]
        results[name]={'covered_events':int(row[:,1].sum()),'total_events':int(row[:,0].sum()),
                       'coverage':float(row[:,1].sum()/row[:,0].sum()),
                       'paired_per_position':interval(row[:,2]/n),'cross_input_per_position':interval(row[:,3]/n),
                       'paired_minus_cross_input':interval((row[:,2]-row[:,3])/n)}
    transfer={}
    for steps in [16,64]:
        with np.load(OUT/f'{ds}_{steps}_61412.npz') as a:
            targets=a['teacher']
            # Both grids execute queries j/N for j=0,...,N-1. Use the actual tau.
            end=targets.shape[1]-1
            scale=lambda path: np.rint(saved[path+1]/128*targets.shape[1]).astype(int).clip(1,end-1)-1
            mapped=[scale(p) for p in (fwd,rev,split)]
            for model in ['student','native_at_zero','native_mid']:
                v=curves(a[model],targets,specials)
                transfer[f'{steps}_{model}']={'forward_minus_reverse':interval(score(v,mapped[0])-score(v,mapped[1])),
                                             'forward_minus_two_stage':interval(score(v,mapped[0])-score(v,mapped[2]))}
    results['fresh_grid_transfer']=transfer
    (OUT/f'{ds}_clock_specificity.json').write_text(json.dumps(results,indent=2)+'\n')
    print(ds,results['forward_minus_two_stage'],results['word_and_counts'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", nargs="*", default=["LM1B", "OWT"], choices=["LM1B", "OWT"])
    for ds in p.parse_args().datasets:
        main(ds)
