"""Use all 11 common-slot invocations to recalibrate widths on the original 32 sequences."""
import torch
from depth_as_time import packed_fmlm as engine
from depth_as_time.recompress_width_cpu import CKPT,TEACHER,ROOT,BUDGETS
from depth_as_time.loop_quality import write

@torch.inference_mode()
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--cal-sequences",type=int,default=32)
    ncal=parser.parse_args().cal_sequences
    torch.set_num_threads(3)
    parent=engine.parent_weights(CKPT,TEACHER)
    counts={0:0,6:0}
    sums={i:torch.zeros(3072) for i in counts}
    grams={i:torch.zeros(3072,3072) for i in counts}
    def observe(slot,inputs,activated):
        group=6 if slot==6 else 0
        x=activated.flatten(0,1).float()
        counts[group]+=len(x)
        sums[group]+=x.sum(0)
        grams[group].addmm_(x.T,x)

    generator=torch.Generator().manual_seed(60211)
    for _ in range(ncal):
        engine.forward(parent,torch.randn(1,128,30522,generator=generator),mlp_observer=observe)
    models={}
    for common,special in BUDGETS:
        delta={}
        for group,width in [(0,common),(6,special)]:
            prefix=f'blocks.{group}.mlp.'
            down=parent[prefix+'2.weight']
            gram=grams[group];mean=sums[group]/counts[group]
            keep=(gram.diagonal()*down.square().sum(0)).topk(width).indices.sort().values
            centered=gram - counts[group]*torch.outer(mean,mean)
            kk=centered[keep][:,keep].contiguous()
            rhs=centered[keep] @ down.T - kk @ down[:,keep].T
            kk.diagonal().add_(0.001*kk.diagonal().mean())
            fitted=down[:,keep]+torch.cholesky_solve(rhs,torch.linalg.cholesky(kk)).T
            delta.update({prefix+'0.weight':parent[prefix+'0.weight'][keep], prefix+'0.bias':parent[prefix+'0.bias'][keep],
                          prefix+'2.weight':fitted.contiguous(), prefix+'2.bias':parent[prefix+'2.bias']+down@mean-fitted@mean[keep]})
        torch.save(delta,ROOT/f'cal{ncal}_common{common}_exception{special}.pt')
        models[f'common{common}_exception{special}']={**parent,**delta}
    generator.manual_seed(60215)
    rows={name:[] for name in models}
    for _ in range(64):
        z=torch.randn(1,128,30522,generator=generator)
        ref=engine.forward(parent,z)
        for name,model in models.items():
            pred=engine.forward(model,z)
            rows[name].append([float((ref.argmax(-1)==pred.argmax(-1)).float().mean()),float((ref.exp()*(ref-pred)).sum(-1).mean())])
    write(ROOT/f'all_slots_{ncal}.json',dict(cal_sequences=ncal,counts=counts,seed=60215,n=64,metrics=['parent agreement','parent KL'],per_sequence=rows))
    print({k:torch.tensor(v).mean(0).tolist() for k,v in rows.items()})
if __name__=='__main__':
    main()
