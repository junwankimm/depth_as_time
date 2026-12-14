"""Emulate four short-horizon denoiser calls in one pass and test a one-query calibration baseline."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.referee_paths import interval
from depth_as_time.referee_clock_intervention import BASE,OUT,head,load_model,quality


def trace(m,z):
    t=torch.zeros(1);c=F.silu(m.sigma_map(t)+m.sigma_map_prime(t+1))
    h=m.vocab_embed(z);rot=m.rotary_emb(h);pred=[];lp={}
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for d in range(13):
            if d:
                h=m.blocks[d-1](h,rot,c=c,use_jvp_attn=True)
            raw=m.output_layer(h,c).float()
            q=(30*torch.tanh(raw/30)).log_softmax(-1)
            pred.append(q.argmax(-1))
            if d in (2,3,4,6,8,9,12):lp[d]=q
    y=torch.stack(pred,1);change=(y[:,:-1]!=y[:,-1:]).int()
    commit=(change*torch.arange(1,13)[None,:,None]).amax(1)
    return lp,commit.numpy()[0],y[:,-1].numpy()[0]


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    src=load_model('FMLM-B-LM1B')
    models={}
    for key,variant in [('fin12','lam1_mu1'),('fin8','lam1_mu1_fin8'),('ctrl','lam0_mu1')]:
        m=load_model('FMLM-B-LM1B');path=BASE/'results/trajsup'/('fmlm-b-lm1b_'+variant)/'student_ema.pt'
        m.load_state_dict(torch.load(path,weights_only=True,mmap=True,map_location='cpu'));models[key]=m
    tau=(.25,.5,.75,1.);temp=(.35,.5,.75,1.,1.5,2.,3.,4.)
    def prep(z):
        ys=[head(src,z,0,h,12) for h in tau]
        prob=torch.stack([q.exp().flatten() for q in ys])
        yy=torch.stack([q.flatten() for q in ys])
        ent=(prob*yy).sum(1)/128
        return ys,prob@yy.T/128,ent
    cal=[];gen=torch.Generator().manual_seed(61430)
    for _ in range(32):
        ys,dots,ent=prep(torch.randn(1,128,30522,generator=gen));c=[]
        for j,lp in enumerate(ys):
            c.append(torch.stack([ent-dots[:,j]/T+torch.logsumexp(lp/T,dim=-1).mean() for T in temp],dim=1).numpy())
        cal.append(c)
    loss=np.mean(cal,axis=0);best=int(loss.min(2).mean(1).argmin());temps=np.argmin(loss[best],axis=1)
    rows=[];hist={};srcs={};g=torch.Generator().manual_seed(61431)
    for i in range(64):
        z=torch.randn(1,128,30522,generator=g);ys,_,_=prep(z);variants={}
        depth={};tokens={}
        for name,m in dict(models,native=src).items():
            q,depth[name],tokens[name]=trace(m,z)
            if name=='native':assert torch.equal(q[12],ys[-1])
            finish=8 if name=='fin8' else 12
            variants[name]=[q[round(h*finish)] for h in tau]
            if name=='ctrl':variants['ctrl_at_fin8_depths']=[q[round(h*8)] for h in tau]
        for k,v in depth.items():
            hist.setdefault(k,[]).append(v);srcs.setdefault(k,[]).append(tokens[k])
        variants['best_one_temperature']=[(ys[best]/temp[t]).log_softmax(-1) for t in temps]
        variants['one_query_unadjusted']=[ys[best]]*4
        for name in ('two_query_arithmetic','two_query_geometric'):
            outputs=[]
            for h in tau:
                w=(h-.25)/.75
                if h in (.25,1.):q=ys[0 if h==.25 else 3]
                elif name=='two_query_arithmetic':
                    q=torch.logaddexp(ys[0]+float(np.log1p(-w)),ys[-1]+float(np.log(w)))
                else:q=((1-w)*ys[0]+w*ys[-1]).log_softmax(-1)
                outputs.append(q)
            variants[name]=outputs
        rows.append({k:[quality(y,v) for y,v in zip(ys,lps)] for k,lps in variants.items()})
        if (i+1)%16==0:print('multi',i+1,flush=True)
    data={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    summaries={k:{'per_tau_kl':v[:,:,0].mean(0).tolist(),'per_tau_agreement':v[:,:,1].mean(0).tolist(),
               'mean_query_kl':interval(v[:,:,0].mean(1)),'mean_query_agreement':interval(v[:,:,1].mean(1)),
               'fin12_minus_kl':interval((data['fin12'][:,:,0]-v[:,:,0]).mean(1))} for k,v in data.items()}
    equal=np.stack(srcs['fin8'])==np.stack(srcs['fin12'])
    counts={}
    for k,v in hist.items():
        dd=np.stack(v);yy=np.stack(srcs[k]);mask=~np.isin(yy,[0,100,101,102,103])
        counts[k]={str(m):np.bincount(dd[mask if m=='all' else mask&equal],minlength=13).tolist() for m in ('all','common_final')}
    np.savez_compressed(OUT/'multi_query_rows.npz',**data,**{'commit_'+k:np.stack(v) for k,v in hist.items()},
                        **{'ids_'+k:np.stack(v) for k,v in srcs.items()})
    (OUT/'multi_query.json').write_text(json.dumps({'cal_seed':61430,'n_cal':32,'test_seed':61431,'n_test':64,
        'best_single_tau':tau[best],'temperatures':[temp[i] for i in temps],'summaries':summaries,'commit_counts':counts},indent=2)+'\n')
if __name__=='__main__':main()
