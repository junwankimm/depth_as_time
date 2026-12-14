"""Confirm fixed, saved K8 donor assignments and scalar/diagonal corrections on fresh paired noise."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from eval_joint_mlp_donors_cpu import load_native,run_case


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--controls",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--save-tokens",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    d=json.loads(args.controls.read_text())
    assert d["evaluation_seed"]==923471 and d["fit_seed"]==219694
    saved=args.controls.with_name(d["adapters_file"])
    w=load_file(str(saved))
    mapping=d["models"]["local_k8_raw"]["mapping"]
    plans={name:mapping for name in ("raw","scalar","channel")}
    adapters={"scalar":{},"channel":{}}
    for r,k in enumerate(mapping):
        if r!=k:
            prefix=f"{r}.{k}."
            adapters["scalar"][r]=w[prefix+"scalar_scale"],w[prefix+"scalar_bias"]
            adapters["channel"][r]=w[prefix+"scale"],w[prefix+"bias"]
    source=args.model_root/("FMLM-B-"+d["dataset"])
    model=load_native(source)
    cfg=json.loads((source/"config.json").read_text())
    seed=727041803
    ids={} if args.save_tokens else None
    models=run_case(model,cfg,plans,args.n,seed,adapters,ids)
    if ids is not None:
        np.savez_compressed(args.save_tokens,**{k:np.concatenate(v) for k,v in ids.items()})
    boots=np.random.default_rng(9157).integers(args.n,size=(10000,args.n))
    paired={}
    for left,right in (("scalar","raw"),("channel","raw"),("channel","scalar")):
        for prop in ("agreement","kl"):
            delta=np.array(models[left][prop])-models[right][prop]
            paired[f"{left}_minus_{right}_{prop}"]={"mean":float(np.mean(delta)),
                "paired_sequence_bootstrap_95ci":np.quantile(delta[boots].mean(1),[.025,.975]).tolist()}
    report={"dataset":d["dataset"],"n":args.n,"seed":seed,"fit_seed":d["fit_seed"],"models":models,
            "fit_sha256":hashlib.sha256(saved.read_bytes()).hexdigest(),"paired":paired,
            "protocol":"Frozen three-way confirmatory evaluation. Same CPU native full-length inputs across variants. "
                       "All donor choices and fitted parameters loaded before any evaluation; no refit. Intervals condition "
                       "on the checkpoint, bank, and fit and resample entire independent noise sequences."}
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(d["dataset"],{k:(v["mean_agreement"],v["mean_kl"]) for k,v in models.items()},paired,flush=True)


if __name__=="__main__":
    main()
