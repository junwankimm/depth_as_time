"""Export/load fixed one-step DIT with an explicit bank of unique MLPs, slot adapters and folded block AdaLN."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from eval_joint_mlp_donors_cpu import AffineMLP,load_native,make_native,probabilities,substitute


class FixedCondition(torch.nn.Module):
    def __init__(self,value):
        super().__init__()
        self.value=torch.nn.Parameter(value,requires_grad=False)

    def forward(self,c):
        return self.value.to(torch.bfloat16).expand(c.shape[0],-1)


def state_for_bank(model,mapping,adapters):
    source=model.state_dict()
    kept=set(mapping)
    tensors={}
    for name,tensor in source.items():
        parts=name.split(".")
        if parts[0]=="blocks" and (parts[2]=="adaLN_modulation" or (
            parts[2] in ("mlp","norm2") and int(parts[1]) not in kept)):
            continue
        tensors[name]=tensor
    with torch.inference_mode():
        c=torch.nn.functional.silu(model.sigma_map(torch.zeros(1))+model.sigma_map_prime(torch.ones(1)))
        with torch.autocast("cpu",dtype=torch.bfloat16):
            for r,block in enumerate(model.blocks):
                tensors[f"blocks.{r}.adaLN_modulation.value"]=block.adaLN_modulation(c).flatten().float()
    for r,(a,b) in adapters.items():
        tensors[f"adapters.{r}.scale"]=a
        tensors[f"adapters.{r}.bias"]=b
    return tensors


def write_bank(path,model,config,mapping,adapters):
    tensors=state_for_bank(model,mapping,adapters)
    metadata={"format":"fmlm-fixed-mlp-bank-v1","config":json.dumps(config),
              "mapping":json.dumps(mapping),"adapters":json.dumps(sorted(adapters))}
    save_file(tensors,str(path),metadata=metadata)
    return {"file_bytes":path.stat().st_size,
            "parameters":sum(v.numel() for k,v in tensors.items() if k!="rotary_emb.inv_freq"),
            "tensor_bytes":sum(v.numel()*v.element_size() for v in tensors.values())}


def read_bank(path):
    with safe_open(str(path),framework="pt") as fh:
        info=fh.metadata()
        if info["format"]!="fmlm-fixed-mlp-bank-v1":
            raise ValueError("Unknown MLP bank format")
        config=json.loads(info["config"])
        mapping=json.loads(info["mapping"])
        recipients=set(json.loads(info["adapters"]))
        w={k:fh.get_tensor(k) for k in fh.keys()}
    if len(mapping)!=12 or any(mapping[d]!=d for d in set(mapping)):
        raise ValueError("Bank must consist of retained native slots")
    model=make_native(config)
    for i,b in enumerate(model.blocks):
        b.adaLN_modulation=FixedCondition(w[f"blocks.{i}.adaLN_modulation.value"])
    native=[(b.mlp,b.norm2) for b in model.blocks]
    for i,d in enumerate(mapping):
        b=model.blocks[i]
        b.mlp,b.norm2=native[d]
        if i in recipients:
            b.mlp=AffineMLP(b.mlp,w[f"adapters.{i}.scale"],w[f"adapters.{i}.bias"])
    expanded={}
    for key in model.state_dict():
        parts=key.split(".")
        src=key
        if parts[0]=="blocks" and parts[2] in ("norm2","mlp"):
            i=int(parts[1])
            src_parts=["blocks",str(mapping[i]),*parts[2:]]
            if i in recipients and parts[2]=="mlp":
                if parts[3] in ("bias","scale"):
                    src_parts=["adapters",str(i),parts[3]]
                elif parts[3]=="donor":
                    src_parts=["blocks",str(mapping[i]),"mlp",*parts[4:]]
            src=".".join(src_parts)
        expanded[key]=w[src]
    model.load_state_dict(expanded,strict=True,assign=True)
    return model.eval().requires_grad_(False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--dataset",choices=("LM1B","OWT"),required=True)
    p.add_argument("--repair",type=Path,required=True)
    p.add_argument("--method",choices=("affine","scalar_affine","raw"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source=args.model_root/("FMLM-B-"+args.dataset)
    model=load_native(source)
    cfg=json.loads((source/"config.json").read_text())
    data=json.loads(args.repair.read_text())
    assert data["dataset"]==args.dataset
    best=data["models"]["local_k8_"+args.method]
    mapping=best["mapping"]
    adapters={}
    if args.method!="raw":
        corrections=load_file(str(args.repair.with_name(data["adapters_file"])))
        for r,d in enumerate(mapping):
            if r!=d:
                kind="scalar_" if args.method=="scalar_affine" else ""
                adapters[r]=(corrections[f"{r}.{d}.{kind}scale"],corrections[f"{r}.{d}.{kind}bias"])
    path=args.out.with_suffix(".safetensors")
    resized=write_bank(path,model,cfg,mapping,adapters)
    loaded=read_bank(path)
    assert sum(p.numel() for p in loaded.parameters())==resized["parameters"]
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        baseline=Path(temp)/"folded.safetensors"
        measured=write_bank(baseline,model,cfg,list(range(12)),{})
        original=read_bank(baseline)
        length=model.config.model.length
        with torch.inference_mode():
            z=torch.randn(1,length,cfg["vocab_size"],generator=torch.Generator().manual_seed(455619))
            teacher_error=float((probabilities(model,z)-probabilities(original,z)).abs().max())
            with substitute(model,mapping):
                for r,(scale,bias) in adapters.items():
                    model.blocks[r].mlp=AffineMLP(model.blocks[r].mlp,scale,bias)
                repaired_error=float((probabilities(model,z)-probabilities(loaded,z)).abs().max())
    if teacher_error!=0 or repaired_error!=0:
        raise RuntimeError(f"Fold/export mismatch {teacher_error=} {repaired_error=}")
    with path.open("rb") as f:
        output_sha=hashlib.file_digest(f,"sha256").hexdigest()
    result={"dataset":args.dataset,"method":args.method,"mapping":mapping,"artifact":path.name,"sha256":output_sha,
            "folded_teacher":measured,"folded_compressed":resized,
            "file_bytes_saved":measured["file_bytes"]-resized["file_bytes"],
            "parameters_saved":measured["parameters"]-resized["parameters"],
            "fraction_file_bytes_saved":1-resized["file_bytes"]/measured["file_bytes"],
            "native_to_folded_teacher_max_abs_logprob_error":teacher_error,
            "repaired_to_loaded_max_abs_logprob_error":repaired_error,
            "verification":"One fresh full-length sequence, B1, repo DIT CPU BF16 use_jvp_attn=True. Both artifacts include complete FP32 one-step inference tensors, config and explicit sharing. The temporary physical folded teacher archive was used for measurement."}
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
