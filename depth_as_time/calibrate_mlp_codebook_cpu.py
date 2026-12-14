"""Choose shared MLPs from local residual changes and evaluate the jointly tied teacher."""
import argparse
from contextlib import ExitStack
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from eval_joint_mlp_donors_cpu import load_native, probabilities, run_case


def calibration_grid(model, length, vocab, n, seed, positions=64):
    """Score hypothetical swaps on the unmodified prefix, with zero endpoint labels."""
    generator=torch.Generator().manual_seed(seed)
    depths=len(model.blocks)
    all_scores=[]
    self_relative_errors=[]
    pos=torch.linspace(0,length-1,positions).round().long()
    assert len(pos.unique())==len(pos)
    with torch.inference_mode():
        condition=F.silu(model.sigma_map(torch.zeros(1))+model.sigma_map_prime(torch.ones(1)))
        for sequence in range(n):
            actual={}
            def keep_block(i):
                def hook(block,args,out):
                    actual[i,"before"]=args[0][:,pos].clone()
                    actual[i,"after"]=out[:,pos].clone()
                return hook
            def keep_postattn(i):
                def hook(norm,args):
                    actual[i,"post"]=args[0][:,pos].clone()
                return hook
            with ExitStack() as pool:
                for i,block in enumerate(model.blocks):
                    pool.callback(block.register_forward_hook(keep_block(i)).remove)
                    pool.callback(block.norm2.register_forward_pre_hook(keep_postattn(i)).remove)
                z=torch.randn(1,length,vocab,generator=generator)
                # Run through blocks only. Selecting the donor bank needs neither
                # the vocabulary head nor candidate continuations.
                h=model.vocab_embed(z)
                rope=model.rotary_emb(h)
                with torch.autocast("cpu",dtype=torch.bfloat16):
                    for block in model.blocks:
                        h=block(h,rope,c=condition,use_jvp_attn=True)
            grid=np.zeros((depths,depths))
            with torch.autocast("cpu",dtype=torch.bfloat16):
                for r,block in enumerate(model.blocks):
                    _,_,_,shift,scale,gate=block.adaLN_modulation(condition).chunk(6,-1)
                    before,after,post=(actual[r,t] for t in ("before","after","post"))
                    reference=(after-before).float()
                    ref_norm=reference.norm(dim=-1).mean()
                    for d,donor in enumerate(model.blocks):
                        x=donor.norm2(post)*(1+scale)+shift
                        raw=(post+gate*donor.mlp(x)-before).float()
                        if r==d:
                            replay_error=(raw-reference).norm()/reference.norm()
                            self_relative_errors.append(float(replay_error))
                            continue
                        ratio=raw.norm(dim=-1).mean()/ref_norm
                        cos=F.cosine_similarity(raw,reference,dim=-1).mean()
                        grid[r,d]=float((ratio-1).square()+2*ratio*(1-cos))
            all_scores.append(grid)
    if max(self_relative_errors)>.01:
        raise RuntimeError(f"Native replay relative error {max(self_relative_errors)}")
    return np.mean(all_scores,axis=0),max(self_relative_errors)


def best_bank(grid,k):
    n=len(grid)
    best=None
    for bank in itertools.combinations(range(n),k):
        scores=grid[:,bank]
        assignment=np.asarray(bank)[scores.argmin(axis=1)]
        objective=float(scores.min(axis=1).sum())
        if best is None or objective<best[0]:
            best=(objective,bank,assignment.tolist())
    return best


def nearest(bank,n=12):
    return [min(bank,key=lambda d:(abs(d-i),d)) for i in range(n)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--dataset",choices=("LM1B","OWT"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--n-cal",type=int,required=True)
    p.add_argument("--banks",type=int,nargs="+",default=[4,8])
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model_dir=args.model_root/("FMLM-B-"+args.dataset)
    model=load_native(model_dir)
    cfg=json.loads((model_dir/"config.json").read_text())
    grid,error=calibration_grid(model,model.config.model.length,cfg["vocab_size"],args.n_cal,917440)
    plans={}
    for k in args.banks:
        _,bank,mapping=best_bank(grid,k)
        # An independent baseline covers equally sized intervals by their midpoints.
        # For an even-sized interval, select the lower of the two central indices.
        spaced=[(int(chunk[0])+int(chunk[-1]))//2 for chunk in np.array_split(np.arange(12),k)]
        plans.update({f"local_k{k}":mapping,f"same_bank_nearest_k{k}":nearest(bank),
                      f"spaced_nearest_k{k}":nearest(spaced)})
        print(k,bank,mapping,flush=True)
    results=run_case(model,cfg,plans,args.n,15568493)
    for k in args.banks:
        counts={v["parameters"] for name,v in results.items() if name.endswith("_k"+str(k))}
        assert len(counts)==1
    record={"dataset":args.dataset,"n_calibration":args.n_cal,"calibration_seed":917440,
            "n_test":args.n,"evaluation_seed":15568493,"positions_per_calibration_sequence":64,
            "native_relative_replay_error_max":error,"grid":grid.tolist(),"models":results,
            "native_parameters":sum(p.numel() for p in model.parameters()),
            "objective":"Minimize sum across recipients of closest keeper's relative_update_error_proxy "
                        "with exact subset enumeration. Keep MLP and norm2 together. Native attention and AdaLN. "
                        "Grid averages per-sequence scores at 64 evenly spaced positions on native states. "
                        "All endpoint logprobs evaluated at full native sequence length with CPU use_jvp_attn."}
    args.out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    for key,value in results.items():
        print(key,value["mean_kl"],value["mean_agreement"],value["parameters"])


if __name__=="__main__":
    main()
