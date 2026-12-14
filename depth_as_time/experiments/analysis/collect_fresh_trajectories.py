"""CPU fallback for an independently seeded original 128-step solver confirmation."""
import argparse
import json
import time

import numpy as np
import torch

from depth_as_time.lib.cpu_model import evaluate, load_model
from depth_as_time.lib.paths import RESULTS

OUT = RESULTS / "referee_development"


@torch.inference_mode()
def main(ds,first=0,last=None):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    s=load_model('FMLM-B-'+ds)
    t=load_model('FLM-B-'+ds)
    src=RESULTS/('onestep' if ds=='LM1B' else 'owt/onestep')/'stats.npz'
    with np.load(src) as f:
        grid=np.r_[f['t_t'],1.]
        saved=f['cross_steps']
    seed=61453
    n=96 if ds=='LM1B' else 48
    gen=torch.Generator().manual_seed(seed)
    last=n if last is None else last
    assert 0<=first<last<=n
    tag='' if first==0 and last==n else f'_shard_{first}_{last}'
    dest=OUT/f'{ds}_fresh128_cpu_{seed}{tag}.npz'
    ss=[];tt=[]
    if dest.is_file():
        with np.load(dest) as prev:
            assert int(prev['seed'])==seed
            np.testing.assert_array_equal(saved,prev['cross_steps'])
            ss=list(prev['s_tokens']);tt=list(prev['t_tokens'])
    for i in range(last):
        z=torch.randn(1,s.config.model.length,s.vocab_size,generator=gen)
        if i<first+len(ss):continue
        lp,depth=evaluate(s,z,0.,1.,True)
        assert np.array_equal(depth[:,-1],lp.argmax(-1).numpy())
        x=z; row=[]
        for j in range(128):
            p,_=evaluate(t,x,j/128)
            if j in saved:row.append(p.argmax(-1)[0].numpy().astype(np.int32))
            if j<127:
                v=(p.exp()-x)/(1.-float(grid[j])+1e-5)
                x=x+float(grid[j+1]-grid[j])*v
        ss.append(depth[0].astype(np.int32));tt.append(np.stack(row))
        if (i+1)%4==0 or i+1==last:
            temp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(temp,s_tokens=np.stack(ss),t_tokens=np.stack(tt),cross_steps=saved,seed=seed,indices=np.arange(first,i+1))
            temp.replace(dest)
            print(ds,i+1,flush=True)
    (OUT/f'{ds}_fresh128_cpu{tag}_metadata.json').write_text(json.dumps({'seed':seed,'samples':last-first,'first_index':first,'batch':1,
        'seconds_last_process':time.monotonic()-start,'device':'CPU','attention':'original DIT custom SDPA'},indent=2)+'\n')


def combine(ds):
    """Join deterministic sequence ranges once their overlapping rows agree."""
    n=96 if ds=='LM1B' else 48
    seed=61453
    prefix=OUT/f'{ds}_fresh128_cpu_{seed}'
    paths=[prefix.with_suffix('.npz'),*sorted(OUT.glob(prefix.name+'_shard_*.npz'))]
    if any(not path.exists() for path in paths):
        return False
    rows={}
    copies=0
    for path in paths:
        with np.load(path) as z:
            assert int(z['seed'])==seed
            s,t=z['s_tokens'],z['t_tokens']
            idx=z['indices'] if 'indices' in z else np.arange(len(s))
            if not rows:saved=z['cross_steps']
            else:np.testing.assert_array_equal(saved,z['cross_steps'])
            for i,a,b in zip(idx,s,t):
                if int(i) in rows:
                    np.testing.assert_array_equal(a,rows[int(i)][0])
                    np.testing.assert_array_equal(b,rows[int(i)][1])
                    copies+=1
                rows[int(i)]=a,b
    if len(rows)<n or copies==0:return False
    assert set(rows)==set(range(n))
    final=OUT/f'{ds}_fresh128_cpu_assembled.npz'
    temp=final.with_suffix('.tmp.npz')
    np.savez_compressed(temp,s_tokens=np.stack([rows[i][0] for i in range(n)]),
                        t_tokens=np.stack([rows[i][1] for i in range(n)]),cross_steps=saved,seed=seed)
    temp.replace(final)
    (OUT/f'{ds}_fresh128_cpu_metadata.json').write_text(json.dumps({'seed':seed,'samples':n,'batch':1,
        'device':'CPU','attention':'original DIT custom SDPA','identical_overlap_sequences':copies,
        'ranges':[path.name for path in paths]},indent=2)+'\n')
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('corpus',choices=['LM1B','OWT'])
    parser.add_argument('--first',type=int,default=0)
    parser.add_argument('--last',type=int)
    parser.add_argument('--combine-shards',action='store_true')
    args=parser.parse_args()
    if args.combine_shards:
        if not combine(args.corpus):raise SystemExit(3)
    else:main(args.corpus,args.first,args.last)
