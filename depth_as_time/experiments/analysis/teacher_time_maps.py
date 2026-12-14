"""Sequence-held-out tests of transient teacher identities, after removing starts and endpoints."""
import argparse
import itertools
import json

import numpy as np

from depth_as_time.lib.paths import RESULTS

OUT=RESULTS/'referee_development'


def interval(x):
    x=np.asarray(x,dtype=float)
    x=x[np.isfinite(x)]
    if len(x)==0:return None
    draw=np.random.default_rng(61414).integers(0,len(x),(4000,len(x)))
    return {'mean':float(x.mean()),'ci':np.quantile(x[draw].mean(1),[.025,.975]).tolist(),'n':len(x)}


def choose(curve, reverse=False):
    # Dynamic programming, with ties resolved toward the earlier query in array order.
    if reverse:curve=curve[:,::-1]
    score=curve[0].copy(); back=[]
    for depth in range(1,len(curve)):
        best=np.array([score[:j+1].argmax() for j in range(len(score))])
        back.append(best);score=curve[depth]+score[best]
    path=[int(score.argmax())]
    for best in reversed(back):path.append(int(best[path[-1]]))
    path=np.array(path[::-1])
    return len(score)-1-path if reverse else path


def stats(s,t,specials,excluded=None):
    # [depth,position] and [teacher query,position], same input.
    # Endpoints always mean the student's and teacher's respective own final predictions.
    block=s[1:-1]; teacher=t[1:-1]
    if excluded is None:
        excluded=np.vstack([s[0],s[-1],t[0],t[-1]])
    valid_t=(~np.isin(teacher,specials)) & (teacher[None,:,:]!=excluded[:,None,:]).all(0)
    valid_s=(~np.isin(block,specials)) & (block[None,:,:]!=excluded[:,None,:]).all(0)
    matches=(block[:,None,:]==teacher[None,:,:]) & valid_s[:,None,:] & valid_t[None,:,:]
    # Exact expected matches with teacher identities permuted only among transient times
    # of this very position. Preserves temporal occupancy of every nontransient token.
    prob=matches.sum(1)/np.maximum(1,valid_t.sum(0))
    expected=(prob@valid_t.T)/t.shape[1]
    raw=matches.mean(2)
    # Independent of the global fitted clock. Count first-visit order among distinct
    # jointly visited transient IDs; give each eligible position equal mass.
    scores=[]; chance=[]; pair_count=0
    for pos in np.where(matches.any((0,1)))[0]:
        a=block[valid_s[:,pos],pos];b=teacher[valid_t[:,pos],pos]
        ai={int(v):j for j,v in reversed(list(enumerate(a)))}
        bi={int(v):j for j,v in reversed(list(enumerate(b)))}
        same=ai.keys() & bi.keys()
        if len(same)<2:continue
        pairs=[]; null=[]
        for first,second in itertools.combinations(sorted(same,key=ai.get),2):
            pairs.append(bi[first]<bi[second])
            # Under an exchangeable teacher ordering, first arrival favors the more frequent ID.
            nf=(b==first).sum();ns=(b==second).sum()
            null.append(nf/(nf+ns))
        scores.append(np.mean(pairs));chance.append(np.mean(null));pair_count+=len(pairs)
    return raw,expected,[matches.any((0,1)).sum(),len(scores),sum(scores),pair_count,t.shape[1],sum(chance)]


def evaluate(s,t,specials,excluded=None):
    cal,test=np.array_split(np.random.default_rng(61415).permutation(len(s)),2)
    out=[stats(a,b,specials,None if excluded is None else excluded[i]) for i,(a,b) in enumerate(zip(s,t))]
    raw,expected,counts=[np.asarray(v) for v in zip(*out)]
    diff=raw-expected
    fit=diff[cal].mean(0)
    policy={'monotone':choose(fit),'reverse':choose(fit,True),
            'static':np.full(len(fit),fit.mean(0).argmax()),'unconstrained':fit.argmax(1)}
    pred={k:diff[test][:,np.arange(len(v)),v].mean(1) for k,v in policy.items()}
    m=policy['monotone']; rows=counts[test]
    paired_order=np.divide(rows[:,2],rows[:,1],where=rows[:,1]>0,out=np.full(len(rows),np.nan))
    chance=np.divide(rows[:,5],rows[:,1],where=rows[:,1]>0,out=np.full(len(rows),np.nan))
    return {'first_visit_minus_dwell_null':interval(paired_order-chance),'first_visit_dwell_null':interval(chance),'n_cal':len(cal),'n_test':len(test),'n_positions':int(rows[:,4].sum()),
            'path_query_indices':{k:(v+1).tolist() for k,v in policy.items()},
            'raw_match_rate':interval(raw[test][:,np.arange(len(m)),m].mean(1)),
            'within_position_time_shuffle_rate':interval(expected[test][:,np.arange(len(m)),m].mean(1)),
            'excess_over_time_shuffle':{k:interval(x) for k,x in pred.items()},
            'monotone_minus_reverse':interval(pred['monotone']-pred['reverse']),
            'monotone_minus_static':interval(pred['monotone']-pred['static']),
            'at_least_one_shared_transient_fraction':float(rows[:,0].sum()/rows[:,4].sum()),
            'ordered_pair_position_count':int(rows[:,1].sum()),'ordered_pair_count':int(rows[:,3].sum()),
            'ordered_pair_eligible_fraction':float(rows[:,1].sum()/rows[:,4].sum()),
            'first_visit_concordance_by_eligible_sequence':interval(paired_order),
            'first_visit_concordance_by_eligible_position':float(rows[:,2].sum()/rows[:,1].sum()) if rows[:,1].sum() else None}


def archive():
    for ds in ('LM1B','OWT'):
        folder=RESULTS/('onestep' if ds=='LM1B' else 'owt/onestep')
        with np.load(folder/'stats.npz') as a:
            s,t=a['s_tokens'],a['t_tokens']
            assert np.array_equal(t[:,-1],a['t_final_tokens'])
            result=evaluate(s,t,[0,100,101,102,103] if ds=='LM1B' else [50256,50257])
            result['teacher_solver_steps']=128
            result['saved_query_indices']=a['cross_steps'].tolist()
        (OUT/f'{ds}_archive_paths.json').write_text(json.dumps(result,indent=2)+'\n')
        print(ds,{k:v for k,v in result.items() if k in ['monotone_minus_reverse','monotone_minus_static','raw_match_rate','ordered_pair_eligible_fraction','first_visit_concordance_by_eligible_position']},flush=True)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    archive()
