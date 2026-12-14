"""Native-head vocabulary paths after removing per-position endpoint distributions."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.collect_referee_control import BASE,OUT,load_model
from depth_as_time.referee_paths import choose,interval


def dist(m,h,c,normalized):
    with torch.autocast('cpu',dtype=torch.bfloat16):
        if not normalized:
            h=m.output_layer.norm_final(h)
        shift,scale=m.output_layer.adaLN_modulation(c)[:,None].chunk(2,dim=-1)
        # Native modulate_fused uses the same expression in models.dit.
        logits=m.output_layer.linear(h*(1+scale)+shift).float()
    return (30*torch.tanh(logits/30)).softmax(-1)


def kernel(a,b):
    n=len(a)
    both=torch.stack(a+b,dim=1).sqrt()  # position × readout × vocab
    gram=both@both.transpose(-1,-2)
    boundary=[0,n-1,n,len(a+b)-1]
    g=gram.double()
    k=g[:,:,boundary]
    spans=k[:,boundary,:]
    residual=g-k@torch.linalg.pinv(spans,hermitian=True,rtol=1e-6)@k.transpose(1,2)
    interior=(slice(None),slice(1,n-1),slice(n+1,len(a+b)-1))
    norm=residual.diagonal(dim1=-2,dim2=-1).clamp_min(0).sqrt()
    denom=norm[:,:,None]*norm[:,None,:]
    cosine=torch.where(denom>1e-6,residual/denom.clamp_min(1e-6),0.)
    return torch.stack([g[interior].mean(0),residual[interior].mean(0),cosine[interior].mean(0)]).numpy()


def fit(cubes):
    train,test=np.array_split(np.random.default_rng(61415).permutation(len(cubes)),2)
    results={}
    for j,label in enumerate(['full','residual','residual_cosine']):
        arr=cubes[:,j]
        fit=arr[train].mean(0);d=np.arange(len(fit))
        path=choose(fit);back=choose(fit,True);fixed=fit.mean(0).argmax()
        pred=arr[test][:,d,path].mean(1)
        results[label]={'fitted_tau':((path+1)/8).tolist(),'fixed_tau':float((fixed+1)/8),
                        'signed_score':interval(pred),
                        'vs_reverse':interval(pred-arr[test][:,d,back].mean(1)),
                        'vs_fixed':interval(pred-arr[test][:,:,fixed].mean(1))}
    return results


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    native=load_model('FMLM-B-'+ds); teacher=load_model('FLM-B-'+ds)
    records=BASE/'results/continuation_20261103'
    original=records/'diagonal_rollout_physical_seed20261211'/ds.lower()
    hidden=records/'self_horizon_seed20261211'/ds.lower()/'n128/features'
    meta=json.loads((original/'summary.json').read_text());pos=meta['positions']
    t0=torch.zeros(1)
    c=F.silu(native.sigma_map(t0)+native.sigma_map_prime(t0+1))
    layers=[np.load(hidden/f'layer_{j}.npy',mmap_mode='r') for j in range(13)]
    rul={k:np.load(original/f'original_flm_{k}_query_hidden.npy',mmap_mode='r') for k in (128,256)}
    with np.load(original/'endpoint_tokens.npz') as f:
        expected={key:f[key][:,pos] for key in ('one_step','original_flm_128','original_flm_256')}
    counts={k:0 for k in expected};scores={k:[] for k in ('128','256','teacher128_to_256')}
    for i in range(len(expected['one_step'])):
        xs=[dist(native,torch.tensor(layer[i:i+1]),c,False)[0] for layer in layers]
        ts={}
        for k in (128,256):
            times=meta['schedule'][str(k)]['selected_query_tau']
            ts[k]=[dist(teacher,torch.tensor(rul[k][j,i:i+1]),F.silu(teacher.sigma_map(torch.tensor([t],dtype=torch.float32))),True)[0]
                   for j,t in enumerate(times)]
        for key,p in [('one_step',xs[-1]),('original_flm_128',ts[128][-1]),('original_flm_256',ts[256][-1])]:
            counts[key]+=int((p.argmax(-1).numpy()==expected[key][i]).sum())
        for k in (128,256):scores[str(k)].append(kernel(xs,ts[k]))
        scores['teacher128_to_256'].append(kernel(ts[128],ts[256]))
    agreement={k:v/expected[k].size for k,v in counts.items()}
    if min(agreement.values())<.98:raise ValueError(f'Native endpoint decoding failed {agreement}')
    np.savez_compressed(OUT/f'{ds}_soft_curves.npz',**{k:np.stack(v) for k,v in scores.items()})
    result={k:fit(np.stack(v)) for k,v in scores.items()}
    result['native_head_endpoint_agreement']=agreement
    (OUT/f'{ds}_soft_paths.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ds,agreement,{k:v['residual']['vs_fixed'] for k,v in result.items() if k in scores},flush=True)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
