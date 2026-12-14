"""Compute several original short-horizon denoisers using a common, time-switched prefix."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.referee_paths import interval
from depth_as_time.referee_clock_intervention import BASE,OUT,quality,load_model


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model=load_model('FMLM-B-'+ds);tau=[.25,.5,.75,1.];cut=6 if ds=='LM1B' else 4
    cuts=sorted({0,4,8,cut-1,cut,cut+1,12})
    cond=[F.silu(model.sigma_map(torch.zeros(1))+model.sigma_map_prime(torch.tensor([h]))) for h in tau]
    def output(h,c):
        raw=model.output_layer(h,c).float()
        return (30*torch.tanh(raw/30)).log_softmax(-1)
    def run(z,discovery):
        h=model.vocab_embed(z);rot=model.rotary_emb(h);cache=[h]
        with torch.autocast('cpu',dtype=torch.bfloat16):
            for b in model.blocks:
                cache.append(b(cache[-1],rot,c=cond[-1],use_jvp_attn=True))
            ref_end=output(cache[-1],cond[-1])
            def branch(k):
                results=[]
                for c in cond[:-1]:
                    state=cache[k]
                    for b in model.blocks[k:]:
                        state=b(state,rot,c=c,use_jvp_attn=True)
                    results.append(output(state,c))
                return results+[ref_end]
            truth=branch(0)
            def metrics(q):return np.array([quality(a,b) for a,b in zip(truth,q)])
            rows={}
            for count,nodes in [(2,(0,3)),(3,(0,1,3)),(3,(0,2,3))]:
                for mode in ('prob','logprob'):
                    q=[]
                    for j in range(4):
                        if j in nodes:q.append(truth[j]);continue
                        left=max(i for i in nodes if i<j);right=min(i for i in nodes if i>j)
                        w=(j-left)/(right-left)
                        if mode=='prob':lp=torch.logaddexp(truth[left]+float(np.log1p(-w)),truth[right]+float(np.log(w)))
                        else:lp=((1-w)*truth[left]+w*truth[right]).log_softmax(-1)
                        q.append(lp)
                    rows[f'interp{count}_{nodes}_{mode}']=metrics(q)
            if not discovery:
                rows['cut0']=metrics(truth)
                for k in cuts[1:]:rows[f'cut{k}']=metrics(branch(k))
            return rows
    n=32 if ds=='LM1B' else 12
    datasets=[]
    for seed,count in [(61432,8 if ds=='LM1B' else 4),(61433,n)]:
        gen=torch.Generator().manual_seed(seed);rows=[]
        for j in range(count):
            z=torch.randn(1,model.config.model.length,model.vocab_size,generator=gen)
            rows.append(run(z,seed==61432))
        datasets.append({k:np.stack([r[k] for r in rows]) for k in rows[0]})
    cal,ev=datasets
    best={i:min([k for k in cal if k.startswith(f'interp{i}')],key=lambda k:cal[k][:,:,0].mean()) for i in (2,3)}
    result={'n':n,'seeds':[61432,61433],'selected':best,'outcomes':{},'equal_work':{}}
    for k,v in ev.items():
        result['outcomes'][k]={'kl':interval(v[:,:,0].mean(1)),'acc':interval(v[:,:,1].mean(1)),
                              'per_tau_kl':v[:,:,0].mean(0).tolist(),'per_tau_acc':v[:,:,1].mean(0).tolist()}
    for k,i in [(4,3),(8,2)]:
        diff=(ev[f'cut{k}']-ev[best[i]]).mean(1)
        result['equal_work'][str(k)]={'kl_difference':interval(diff[:,0]),'acc_difference':interval(diff[:,1])}
    np.savez_compressed(OUT/f'{ds}_prefix_rows.npz',**ev)
    (OUT/f'{ds}_prefix.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ds,result['equal_work'],flush=True)

if __name__=='__main__':
    import sys
    main(sys.argv[1])
