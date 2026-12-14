"""Calibrate a bias or diagonal affine for each frozen, tied MLP using native local outputs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

from eval_joint_mlp_donors_cpu import load_native, run_case


def fit_adapters(model, plans, n, seed, vocab, npos):
    """Fit y_native ~= a*y_donor + b on fixed native post-attention states."""
    length=model.config.model.length
    pos=torch.linspace(0,length-1,npos).round().long()
    pairs=sorted({(r,d) for mapping in plans.values() for r,d in enumerate(mapping) if r!=d})
    rng=torch.Generator().manual_seed(seed)
    stats={key:torch.zeros(4,768,dtype=torch.float64) for key in pairs}
    with torch.inference_mode():
        condition=F.silu(model.sigma_map(torch.zeros(1))+model.sigma_map_prime(torch.ones(1)))
        for seq in range(n):
            post={}
            def capture(slot):
                def hook(module,args):
                    post[slot]=args[0][:,pos].clone()
                return hook
            with ExitStack() as stack:
                for r in {r for r,_ in pairs}:
                    stack.callback(model.blocks[r].norm2.register_forward_pre_hook(capture(r)).remove)
                z=torch.randn(1,length,vocab,generator=rng)
                h=model.vocab_embed(z)
                rope=model.rotary_emb(h)
                with torch.autocast("cpu",dtype=torch.bfloat16):
                    for block in model.blocks:
                        h=block(h,rope,c=condition,use_jvp_attn=True)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                for r,d in pairs:
                    rec,don=model.blocks[r],model.blocks[d]
                    _,_,_,shift,scale,_=rec.adaLN_modulation(condition).chunk(6,dim=-1)
                    def output(module):
                        x=module.norm2(post[r])*(1+scale)+shift
                        return module.mlp(x)[0].double()
                    x=output(don)
                    y=output(rec)
                    stats[r,d]+=torch.stack([x.sum(0),y.sum(0),x.square().sum(0),(x*y).sum(0)])
    npoints=n*npos
    corrections={}
    for key,sums in stats.items():
        mx,my,ex2,exy=sums/npoints
        var=(ex2-mx.square()).clamp_min(0.)
        cov=exy-mx*my
        ridge=.001*var.mean().clamp_min(1e-12)
        slope=(cov+ridge)/(var+ridge)
        global_var=(ex2.mean()-mx.mean().square()).clamp_min(0.)
        global_cov=exy.mean()-mx.mean()*my.mean()
        scalar=(global_cov+ridge)/(global_var+ridge)
        centered=(cov.mean()+ridge)/(var.mean()+ridge)
        corrections[key]={"scale":slope.float(),"bias":(my-slope*mx).float(),
                          "offset_only":(my-mx).float(),"native_mean":my.float(),
                          "scalar_scale":scalar.float().reshape(1),"scalar_bias":(my.mean()-scalar*mx.mean()).float().reshape(1),
                          "centered_scale":centered.float().reshape(1),"centered_bias":(my-centered*mx).float()}
    return corrections


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--dataset",choices=("LM1B","OWT"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--codebook",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--n-cal",type=int,required=True)
    p.add_argument("--additional-controls",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous=json.loads(args.codebook.read_text())
    assert previous["dataset"]==args.dataset
    plans={name:row["mapping"] for name,row in previous["models"].items() if name.startswith("local_k")}
    if args.additional_controls:
        plans={name:mapping for name,mapping in plans.items() if name=="local_k8"}
    model_dir=args.model_root/("FMLM-B-"+args.dataset)
    model=load_native(model_dir)
    cfg=json.loads((model_dir/"config.json").read_text())
    fit_seed,eval_seed=219694,536871
    if args.additional_controls:
        eval_seed=923471
    fit=fit_adapters(model,plans,args.n_cal,fit_seed,cfg["vocab_size"],128)
    file=args.out.with_suffix(".safetensors")
    tensors={f"{r}.{d}.{key}":t for (r,d),values in fit.items()
             for key,t in values.items()}
    save_file(tensors,str(file))
    restored=load_file(str(file))
    assert all(torch.equal(tensors[k],restored[k]) for k in tensors)
    variants,adapters={},{}
    for name,mapping in plans.items():
        methods=("raw","offset_only","affine") if not args.additional_controls else ("raw","constant","scalar_affine","scalar_centered","affine")
        for method in methods:
            key=name+"_"+method
            variants[key]=mapping
            adapters[key]={}
            if method=="raw":
                continue
            for r,d in enumerate(mapping):
                if r!=d:
                    prefix=f"{r}.{d}."
                    if method=="constant":
                        adapters[key][r]=(torch.zeros(1),restored[prefix+"native_mean"])
                    else:
                        scales={"offset_only":None,"affine":"scale","scalar_affine":"scalar_scale","scalar_centered":"centered_scale"}
                        biases={"offset_only":"offset_only","affine":"bias","scalar_affine":"scalar_bias","scalar_centered":"centered_bias"}
                        adapters[key][r]=(restored[prefix+scales[method]] if scales[method] else None,restored[prefix+biases[method]])
    results=run_case(model,cfg,variants,args.n,eval_seed,adapters)
    full=sum(p.numel() for p in model.parameters())
    for name,mapping in plans.items():
        delta=768*(12-len(set(mapping)))
        baseline=results[name+"_raw"]["parameters"]
        assert results[name+"_affine"]["parameters"]==baseline+2*delta
        if args.additional_controls:
            assert results[name+"_scalar_affine"]["parameters"]==baseline+2*(12-len(set(mapping)))
        else:
            assert results[name+"_offset_only"]["parameters"]==baseline+delta
    record={"dataset":args.dataset,"native_parameters":full,"n_test":args.n,"evaluation_seed":eval_seed,
            "fit_n":args.n_cal,"fit_seed":fit_seed,"fit_positions_per_sequence":128,
            "adapters_file":file.name,"adapters_exact_round_trip":True,
            "protocol":"Post-hoc extension after first joint evaluation. Freeze previous local banks and assignments. "
                       "Use unmodified native full-sequence prefixes. Per replaced slot, regress the native MLP output on "
                       "the donor MLP output coordinatewise before recipient gating, with slope prior of 1 and ridge equal "
                       "to 0.001 times average donor channel variance. Offset-only uses mean residual. Disjoint paired test "
                       "seed and CPU repository use_jvp_attn at native sequence length.",
            "models":results}
    args.out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    for key,v in results.items():
        print(key,v["mean_kl"],v["mean_agreement"],v["parameters"],flush=True)


if __name__=="__main__":
    main()
