"""Equal-18-block alternatives for the two-step intervention."""
import json
import numpy as np
import torch
from depth_as_time.referee_clock_intervention import BASE,OUT,head,load_model,flow_update,quality


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model=load_model('FMLM-B-LM1B')
    with np.load(BASE/'results/onestep/stats.npz') as f:t=float(f['t_t'][64])
    for seed in (61417,61418):
        g=torch.Generator().manual_seed(seed);rows=[];ids={k:[] for k in ('native_9_9','native_12_6','reference_two')}
        for _ in range(32):
            z=torch.randn(1,128,30522,generator=g)
            full=flow_update(z,head(model,z,0,.5,12).exp(),0.,t)
            short=flow_update(z,head(model,z,0,.5,9).exp(),0.,t)
            ref=head(model,full,.5,1,12)
            variants={'native_9_9':head(model,short,.5,1.,9),'native_12_6':head(model,full,.5,1.,6)}
            rows.append({k:quality(ref,v) for k,v in variants.items()})
            for k,v in dict(variants,reference_two=ref).items():ids[k].append(v.argmax(-1).numpy()[0].astype(np.int32))
        (OUT/f'budget_{seed}.json').write_text(json.dumps(rows,indent=2)+'\n')
        np.savez_compressed(OUT/f'budget_{seed}.npz',**{k:np.stack(v) for k,v in ids.items()})
if __name__=='__main__':main()
