"""Fixed-query FLM and schedule refinement controls with a common exclusion population."""
from pathlib import Path
import json

import numpy as np
from depth_as_time.referee_paths import OUT,evaluate,interval


def shortlist(a,specials):
    scores=[];truncated=0;active=0
    for s,t,top in zip(a['student'],a['teacher'],a['student_top']):
        hit=[0,0]
        for student,teacher,ranked in zip(s.T,t.T,top):
            excluded={student[0],student[-1],teacher[0],teacher[-1],*specials}
            actual=set(teacher)-excluded
            path=list(dict.fromkeys(x for x in student[1:-1] if x not in excluded))
            static=[x for x in ranked if x not in excluded]
            k=min(len(path),len(static))
            truncated+=k<len(path)
            active+=k>0
            hit[0]+=bool(actual.intersection(path[:k]));hit[1]+=bool(actual.intersection(static[:k]))
        scores.append(np.array(hit)/len(top))
    v=np.stack(scores)
    return {'depth_hit':interval(v[:,0]),'static_final_topk_hit':interval(v[:,1]),
            'depth_minus_final_topk':interval(v[:,0]-v[:,1]),'truncated_positions':int(truncated),
            'positions_with_at_least_one_proposal':int(active)}


def analyze(ds):
    summaries={}
    schemes=('student','native_at_zero','native_mid')
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    cache={}
    for steps in (16,64):
        with np.load(OUT/f'{ds}_{steps}_61412.npz') as f:a={k:f[k] for k in f.files}
        t=a['teacher'];s=a['student'];cache[steps]=a
        # Fixed for all comparators; a candidate may not win by producing a different common marginal or endpoint.
        excluded=np.stack([t[:,0],t[:,-1]]+[a[name][:,j] for name in schemes for j in [0,-1]],axis=1)
        rows={name:evaluate(a[name],t,specials,excluded) for name in schemes}
        rows['student_vs_teacher_endpoint']=interval((s[:,-1]==t[:,-1]).mean(1))
        rows['native0_vs_teacher_endpoint']=interval((a['native_at_zero'][:,-1]==t[:,-1]).mean(1))
        rows['budget_matched_transient_shortlist']=shortlist(a,specials)
        summaries[str(steps)]=rows
    lo,hi=cache[16],cache[64];n=len(hi['student'])
    assert np.array_equal(lo['student'][:n],hi['student']) and np.array_equal(lo['native_at_zero'][:n],hi['native_at_zero'])
    summaries['same_noise_teacher_endpoint_grid_agreement']=interval((lo['teacher'][:n,-1]==hi['teacher'][:,-1]).mean(1))
    (OUT/f'{ds}_grid_control.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__':
    for ds in ('LM1B','OWT'):analyze(ds)
