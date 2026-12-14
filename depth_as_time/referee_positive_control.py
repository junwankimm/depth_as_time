"""Calibrate the trajectory-order instrument on subsampled known teacher queries."""
import json
import numpy as np

from depth_as_time.referee_paths import ROOT,OUT,evaluate


def main(ds):
    folder=ROOT/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')
    with np.load(folder/'stats.npz') as f:teacher=f['t_tokens']
    # Offset its interior sample grid to avoid exact identity with any evaluator query.
    sampled=teacher[:,::2]
    idx=np.r_[0,np.linspace(1,teacher.shape[1]-2,11).astype(int)|1,teacher.shape[1]-1]
    control=teacher[:,idx]
    assert not np.intersect1d(idx[1:-1],np.arange(0,teacher.shape[1],2)).size
    result=evaluate(control,sampled,[0,100,101,102,103] if ds=='LM1B' else [50256,50257])
    (OUT/f'{ds}_known_order.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ds,result['monotone_minus_static'],result['monotone_minus_reverse'],flush=True)
if __name__=='__main__':
    for ds in ('LM1B','OWT'):main(ds)
