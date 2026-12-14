"""Does the best six-block prefix change with the clock time where a frozen generator resumes?"""
import json
import numpy as np
import torch

from depth_as_time.referee_clock_intervention import BASE,OUT,head,load_model,flow_update,quality


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    original=load_model('FMLM-B-LM1B');models={}
    for key,variant in [('fin12','lam1_mu1'),('fin10','lam1_mu1_fin10'),('fin8','lam1_mu1_fin8'),
                         ('ctrl12','lam0_mu1'),('ctrl8','lam0_mu1_fin8_ctrl')]:
        m=load_model('FMLM-B-LM1B')
        path=BASE/'results/trajsup'/('fmlm-b-lm1b_'+variant)/'student_ema.pt'
        m.load_state_dict(torch.load(path,weights_only=True,mmap=True,map_location='cpu'))
        models[key]=m
    with np.load(BASE/'results/onestep/stats.npz') as f:physical={h:float(f['t_t'][round(128*h)]) for h in (.5,.75)}
    for seed in (61417,61418):
        g=torch.Generator().manual_seed(seed);rows=[]
        for i in range(32):
            z=torch.randn(1,128,30522,generator=g)
            p={h:head(original,z,0,h,12) for h in (.5,.75,1.)}
            y={h:x.argmax(-1) for h,x in p.items()}
            diff=(y[.5]!=y[.75]); subset=diff&(y[.5]!=y[1.])&(y[.75]!=y[1.])
            proposals={k:head(m,z,0,1.,6) for k,m in models.items()}
            proposals.update({f'native_{h}':head(original,z,0,h,6) for h in (.5,.75)})
            proposals['native_full']=head(original,z,0,1.,6)
            row={'handoff':{},'pair_ranking':{},'different':int(diff.sum()),'neither_final':int(subset.sum())}
            for k,q in proposals.items():
                prefer=(q.gather(-1,y[.75].unsqueeze(-1))>q.gather(-1,y[.5].unsqueeze(-1))).squeeze(-1)
                row['pair_ranking'][k]=[int((prefer&mask).sum()) for mask in (diff,subset)]
            for h in (.5,.75):
                def resume(lp):return head(original,flow_update(z,lp.exp(),0.,physical[h]),h,1.,12)
                exact=resume(p[h])
                row['handoff'][str(h)]={k:quality(exact,resume(lp)) for k,lp in proposals.items()}
            rows.append(row)
        (OUT/f'handoff_{seed}.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(seed,'handoff crossover complete',flush=True)
if __name__=='__main__':main()
