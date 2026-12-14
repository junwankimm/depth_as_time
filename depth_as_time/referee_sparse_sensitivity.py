"""Calibrate time recovery with the exact transient inventories of the native traces."""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from depth_as_time.referee_paths import OUT,ROOT,evaluate


def impose_order(student,teacher,specials,clock):
    out=student.copy()
    for i,(s,t) in enumerate(zip(student,teacher)):
        excluded=np.vstack([s[0],s[-1],t[0],t[-1]])
        st=s[1:-1]
        remaining=(~np.isin(st,specials)) & (st[None]!=excluded[:,None]).all(0)
        tt=t[1:-1]
        valid_t=(~np.isin(tt,specials)) & (tt[None]!=excluded[:,None]).all(0)
        targets=t[clock]
        # Only positions with at least two different movable words can gain.
        active=(remaining.sum(0)>1) & (((st[:,None]==tt[None]) & remaining[:,None] & valid_t[None]).any((0,1)))
        for pos in np.flatnonzero(active):
            idx=np.flatnonzero(remaining[:,pos])
            ids=st[idx,pos]
            if np.all(ids==ids[0]):continue
            tv=tt[valid_t[:,pos],pos]
            dwell=(ids[:,None]==tv[None,:]).mean(1)
            matching=(targets[idx,pos,None]==ids).astype(float)
            obj=matching-valid_t[clock[idx]-1,pos,None]*dwell
            # Changes preserving the objective break ties toward the input ordering.
            rows,cols=linear_sum_assignment(obj+1e-8*np.eye(len(idx)),maximize=True)
            out[i,1+idx[rows],pos]=ids[cols]
    assert np.array_equal(np.sort(student,axis=1),np.sort(out,axis=1))
    return out


def main(ds):
    folder=ROOT/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    with np.load(folder/'stats.npz') as f:
        s,t=f['s_tokens'],f['t_tokens']
        saved=f['cross_steps']
    native=json.loads((OUT/f'{ds}_archive_paths.json').read_text())
    summary={}
    for label,last in [('early',8),('full',63)]:
        clock=np.rint(np.linspace(1,last,11)).astype(int)
        imposed=impose_order(s,t,specials,clock)
        result=evaluate(imposed,t,specials)
        for field in ['at_least_one_shared_transient_fraction','ordered_pair_eligible_fraction','ordered_pair_count']:
            assert result[field]==native[field]
        summary[label]={'imposed_solver_indices':saved[clock].tolist(),'changed_fraction':float((imposed!=s).mean()),
                        'refitted_solver_indices':saved[result['path_query_indices']['monotone']].tolist(),
                        'monotone_minus_static':result['monotone_minus_static'],'monotone_minus_reverse':result['monotone_minus_reverse'],
                        'fraction_shared_one':result['at_least_one_shared_transient_fraction'],'fraction_shared_two':result['ordered_pair_eligible_fraction']}
    (OUT/f'{ds}_sparse_sensitivity.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(ds,summary,flush=True)


if __name__=='__main__':
    for ds in ['LM1B','OWT']:main(ds)
