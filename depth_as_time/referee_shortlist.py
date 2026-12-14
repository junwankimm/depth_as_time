"""Can one intermediate layer's top-k recover teacher alternatives as well as tracking depth?"""
import json
import numpy as np
import torch
from torch.nn import functional as F
from depth_as_time.collect_referee_control import OUT,load_model
from depth_as_time.referee_paths import interval


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model=load_model('FMLM-B-'+ds);specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    g=torch.Generator().manual_seed(61412)
    n=32 if ds=='LM1B' else 16
    all_top=[]
    for i in range(n):
        z=torch.randn(1,model.config.model.length,model.vocab_size,generator=g)
        h=model.vocab_embed(z);rot=model.rotary_emb(h);t=torch.zeros(1)
        c=F.silu(model.sigma_map(t)+model.sigma_map_prime(t+1))
        top=[]
        with torch.autocast('cpu',dtype=torch.bfloat16):
            for j in range(13):
                if j:h=model.blocks[j-1](h,rot,c=c,use_jvp_attn=True)
                p=30*torch.tanh(model.output_layer(h,c).float()/30)
                v=p.topk(16,dim=-1).indices[0].numpy()
                # Preserve the argmax tie convention for the first choice.
                first=p.argmax(-1)[0].numpy()
                v=np.array([list(dict.fromkeys([choice,*row]))[:16] for choice,row in zip(first,v)])
                top.append(v)
        all_top.append(np.stack(top))
    np.savez_compressed(OUT/f'{ds}_student_top16.npz',top=np.array(all_top).astype(np.int32))
    results={}
    for steps in (16,64):
        p=OUT/f'{ds}_{steps}_61412.npz'
        with np.load(p) as f:
            ss=f['student'];tt=f['teacher'];early=f['early_top']
        ranks=np.stack(all_top[:len(ss)])
        assert np.array_equal(ranks[:,:,:,0],ss)
        rows=[]
        for a,b,rank,zero in zip(ss,tt,ranks,early):
            count=np.zeros(15)
            for pos in range(a.shape[1]):
                s,t=a[:,pos],b[:,pos];excluded={s[0],s[-1],t[0],t[-1],*specials}
                correct=set(t)-excluded
                choices=list(dict.fromkeys(x for x in s[1:-1] if x not in excluded))
                pools=[[x for x in r if x not in excluded] for r in rank[:,pos]]
                pools.append([x for x in zero[pos] if x not in excluded])
                k=min(len(choices),min(map(len,pools)))
                for j,cands in enumerate([choices,*pools]):count[j]+=bool(set(cands[:k])&correct)
            rows.append(count/a.shape[1])
        rows=np.stack(rows)
        if steps==16:
            train,test=np.array_split(np.random.default_rng(61415).permutation(len(rows)),2)
            best=int(rows[train,1:14].mean(0).argmax())
        else:
            # The finer grid shares a noise prefix. Use the original held-out fold only.
            test=np.intersect1d(test,np.arange(len(rows)))
        if len(test):
            results[str(steps)]={'best_single_depth':best,'n_test':len(test),'path':interval(rows[test,0]),
                'single':interval(rows[test,best+1]),'final':interval(rows[test,13]),'teacher_start':interval(rows[test,14]),
                'path_minus_best_single':interval(rows[test,0]-rows[test,best+1]),'path_minus_final':interval(rows[test,0]-rows[test,13])}
    (OUT/f'{ds}_shortlist.json').write_text(json.dumps(results,indent=2)+'\n')
    print(ds,results['16'],flush=True)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
