"""Remove the teacher-query main effect before fitting the depth-by-time interaction."""
import json

import numpy as np

from depth_as_time.referee_paths import ROOT, OUT, choose, interval, stats
from depth_as_time.referee_sparse_sensitivity import impose_order


def interaction(student,teacher,specials,saved):
    all_scores=[]
    for s,t in zip(student,teacher):
        observed,dwell,_=stats(s,t,specials)
        corrected=observed-dwell
        all_scores.append(corrected-corrected.mean(0))
    values=np.stack(all_scores)
    cal,test=np.array_split(np.random.default_rng(61415).permutation(len(values)),2)
    fit=values[cal].mean(0)
    fwd,rev=choose(fit),choose(fit,True)
    def score(v):
        return values[test][:,np.arange(len(v)),v]
    results={}
    for label,forward,reverse in [
            ('learned',fwd,rev),
            ('fixed_full',np.rint(np.linspace(0,fit.shape[1]-1,11)).astype(int),None),
            ('fixed_early',np.rint(np.linspace(0,(fit.shape[1]+1)/8-1,11)).astype(int),None)]:
        if reverse is None:
            reverse=forward[::-1]
        a,b=score(forward),score(reverse)
        results[label]={'solver_queries_forward':saved[forward+1].tolist(),'solver_queries_reverse':saved[reverse+1].tolist(),
                        'forward':interval(a.mean(1)),'reverse':interval(b.mean(1)),
                        'forward_minus_reverse':interval((a-b).mean(1)),
                        'depth_contributions_to_difference':(a-b).mean(0).tolist()}
    return results


def main(ds):
    folder=ROOT/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    with np.load(folder/'stats.npz') as f:s,t,saved=f['s_tokens'],f['t_tokens'],f['cross_steps']
    results={'native':interaction(s,t,specials,saved)}
    for label,last in [('early',8),('full',63)]:
        imposed=impose_order(s,t,specials,np.rint(np.linspace(1,last,11)).astype(int))
        results[label+'_sparse_oracle']=interaction(imposed,t,specials,saved)
    idx=np.r_[0,np.linspace(1,t.shape[1]-2,11).astype(int)|1,t.shape[1]-1]
    results['interleaved_teacher']=interaction(t[:,idx],t[:,::2],specials,saved[::2])
    (OUT/f'{ds}_time_interaction.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,v in results.items():print(ds,k,v['learned']['forward_minus_reverse'],v['fixed_full']['forward_minus_reverse'],flush=True)


if __name__=='__main__':
    for ds in ['LM1B','OWT']:main(ds)
