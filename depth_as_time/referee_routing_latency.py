"""Measure native end-to-end latency of dense and equal-MLP-work routes on Grace CPU."""
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.collect_referee_control import OUT,load_model
from depth_as_time.referee_paths import interval
from depth_as_time.referee_token_routing import SelectiveMLP,hidden_features,location_features,predict


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model=load_model('FMLM-B-'+ds)
    for b in model.blocks[8:]:b.mlp=SelectiveMLP(b.mlp)
    with np.load(OUT/f'{ds}_routing_fit.npz') as f:weights={k:f[k] for k in f}
    with np.load(OUT/f'{ds}_routing_rows.npz') as f:
        labels={k:f['ids_'+k] for k in ['dense','fixed_blocks','commitment_fit','damage_fit','position_fit']}
    seq=model.config.model.length
    location=location_features(seq)
    empty=torch.empty(0,dtype=torch.long)
    masks={}
    for policy in ['dense','fixed_blocks','position_fit']:
        if policy=='dense':masks[policy]=[None]*4
        elif policy=='fixed_blocks':masks[policy]=[empty if j in weights['fixed'] else None for j in range(4)]
        else:
            score=predict(weights[policy],location)
            keep=torch.from_numpy(np.sort(np.argsort(score,kind='stable')[:seq//2]))
            masks[policy]=[keep]*4

    def generate(z,policy):
        h=model.vocab_embed(z)
        c=F.silu(model.sigma_map(torch.zeros(1))+model.sigma_map_prime(torch.ones(1)))
        rotary=model.rotary_emb(h)
        dynamic=policy not in masks
        states=[]
        with torch.autocast('cpu',dtype=torch.bfloat16):
            for j,b in enumerate(model.blocks[:8],1):
                h=b(h,rotary,c=c,use_jvp_attn=True)
                if dynamic and j>=6:states.append(h[0].float())
            if dynamic:
                score=predict(weights[policy],hidden_features(states,location))
                keep=torch.from_numpy(np.sort(np.argsort(score,kind='stable')[:seq//2]))
                route=[keep]*4
            else:route=masks[policy]
            for b,keep in zip(model.blocks[8:],route):
                b.mlp.keep=keep
                h=b(h,rotary,c=c,use_jvp_attn=True)
            logits=model.output_layer(h,c).float()
            return (30*torch.tanh(logits/30)).log_softmax(-1)[0].argmax(-1).numpy()
    torch_rng=torch.Generator().manual_seed(61441)
    order_rng=np.random.default_rng(61459)
    names=list(labels)
    times={k:[] for k in names}
    for j in range(16):
        z=torch.randn(1,seq,model.vocab_size,generator=torch_rng)
        if j==0:
            for label in names:generate(z,label)
        for label in order_rng.permutation(names):
            start=time.perf_counter()
            out=generate(z,label)
            dur=time.perf_counter()-start
            np.testing.assert_array_equal(out,labels[label][j])
            times[label].append(dur*1000)
    stats={name:{'p50_ms':float(np.median(x)),'mean_ms':interval(x),
                 'paired_ms_saved_vs_dense':interval(np.subtract(times['dense'],x)),
                 'paired_speed_ratio':interval(np.divide(times['dense'],x))} for name,x in times.items()}
    (OUT/f'{ds}_routing_latency.json').write_text(json.dumps({'n':16,'device':'Grace CPU',
        'threads':torch.get_num_threads(),'affinity':sorted(os.sched_getaffinity(0)),'ms':times,'summaries':stats},indent=2)+'\n')
    print(ds,[(k,round(v['p50_ms'],2)) for k,v in stats.items()],flush=True)


if __name__=='__main__':
    import sys
    main(sys.argv[1])
