"""Move an explicitly supervised short-horizon readout at fixed depth, and continue it."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.collect_referee_control import BASE,OUT,load_model
from depth_as_time.loop_quality import digest,flow_update


def head(m,z,start,end,blocks):
    h=m.vocab_embed(z)
    t=torch.tensor([start],dtype=torch.float32)
    c=F.silu(m.sigma_map(t)+m.sigma_map_prime(torch.full_like(t,end)))
    rot=m.rotary_emb(h)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for b in m.blocks[:blocks]:h=b(h,rot,c=c,use_jvp_attn=True)
        logits=m.output_layer(h,c).float()
    return (30*torch.tanh(logits/30)).log_softmax(-1)


def quality(target,pred):
    return [float((target.exp()*(target-pred)).sum(-1).mean()),float((target.argmax(-1)==pred.argmax(-1)).float().mean())]


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    original=load_model('FMLM-B-LM1B')
    sources={'fin12':'lam1_mu1','fin10':'lam1_mu1_fin10','fin8':'lam1_mu1_fin8','ctrl12':'lam0_mu1','ctrl8':'lam0_mu1_fin8_ctrl'}
    models={}; hashes={};steps={}
    for name,variant in sources.items():
        folder=BASE/'results/trajsup'/('fmlm-b-lm1b_'+variant)
        path=folder/'student_ema.pt'
        m=load_model('FMLM-B-LM1B');m.load_state_dict(torch.load(path,weights_only=True,mmap=True,map_location='cpu'))
        models[name]=m;hashes[name]=digest(path);steps[name]=json.loads((folder/'eval.json').read_text())['steps_done']
    with np.load(BASE/'results/onestep/stats.npz') as f:
        assert f['t_tau'][64]==.5
        midpoint=float(f['t_t'][64])
    for seed in (61417,61418):
        g=torch.Generator().manual_seed(seed)
        results=[]; ids={}
        for i in range(32):
            z=torch.randn(1,128,30522,generator=g)
            targets={h:head(original,z,0,h,12) for h in (.5,.6,.75,1.)}
            fullstep=lambda w,lp:head(w,flow_update(z,lp.exp(),0.,midpoint),.5,1.,12)
            ref=fullstep(original,targets[.5])
            tok={h:lp.argmax(-1) for h,lp in targets.items()}
            different=tok[.5]!=tok[.75]
            sub=different&(tok[.5]!=tok[1.])&(tok[.75]!=tok[1.])
            row={'different':int(different.sum()),'sub':int(sub.sum()),'target_separation_kl':
                quality(targets[.5],targets[.75])[0]+quality(targets[.75],targets[.5])[0],
                 'first':{},'second':{},'preference':{},'pref_excluding_endpoint':{}}
            def add_id(name,x):
                ids.setdefault(name,[]).append(x.argmax(-1).numpy()[0].astype(np.int32))
            add_id('reference_two',ref);add_id('native_one',targets[1.])
            row['second']['native_one']=quality(ref,targets[1.])
            candidates={k:head(m,z,0,1.,6) for k,m in models.items()}
            candidates.update(native_full=head(original,z,0,1.,6),native_half=head(original,z,0,.5,6),
                              ctrl12_half=head(models['ctrl12'],z,0,.5,6))
            for name,lp in candidates.items():
                pred=lp.argmax(-1)
                row['first'][name]={str(h):quality(target,lp) for h,target in targets.items()}
                for k,mask in [('preference',different),('pref_excluding_endpoint',sub)]:
                    row[k][name]=[int(((pred==tok[h])&mask).sum()) for h in (.5,.75)]
                out=fullstep(original,lp)
                row['second'][name]=quality(ref,out);add_id(name,out)
            for k in ('ctrl12','fin12'):
                m=models[k]
                for label,lp in [('short',candidates[k]),('full',head(m,z,0,.5,12))]:
                    out=fullstep(m,lp);name=k+'_own_'+label
                    row['second'][name]=quality(ref,out);add_id(name,out)
            results.append(row)
            if (i+1)%8==0: print(seed,i+1,flush=True)
        (OUT/f'clock_{seed}.json').write_text(json.dumps({'seed':seed,'n':32,'midpoint':midpoint,
            'weight_sha256':hashes,'training_updates':steps,'quality_columns':['KL','agreement'],'rows':results},indent=2)+'\n')
        np.savez_compressed(OUT/f'clock_{seed}_tokens.npz',**{k:np.stack(v) for k,v in ids.items()})
if __name__=='__main__':main()
