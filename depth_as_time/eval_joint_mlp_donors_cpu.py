"""Evaluate actual shared MLP+norm modules with the repository's CPU-compatible attention path."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_native(config):
    if importlib.util.find_spec("flash_attn") is None:
        # The DIT module imports CUDA FlashAttention unconditionally. The
        # use_jvp_attn path calls only repository-native PyTorch ops. Empty
        # namespace placeholders guarantee any accidental CUDA op is an error.
        names = ["flash_attn","flash_attn.layers","flash_attn.layers.rotary"]
        with patch.dict(sys.modules,{name:ModuleType(name) for name in names}):
            from models.dit import DIT
    else:
        from models.dit import DIT
    with torch.device("meta"):
        model = DIT(**config)
    return model


def load_native(model_dir):
    model = make_native(json.loads((model_dir/"config.json").read_text()))
    model.load_state_dict(load_file(str(model_dir/"model.safetensors")),assign=True,strict=True)
    return model.eval().requires_grad_(False)


@contextmanager
def substitute(model, mapping):
    native = [(b.mlp,b.norm2) for b in model.blocks]
    try:
        for i,d in enumerate(mapping):
            model.blocks[i].mlp,model.blocks[i].norm2 = native[d]
        assert len(set(mapping)) == len({id(b.mlp) for b in model.blocks})
        assert len(set(mapping)) == len({id(b.norm2) for b in model.blocks})
        yield
    finally:
        for b,(mlp,norm) in zip(model.blocks,native):
            b.mlp,b.norm2 = mlp,norm


def probabilities(model,z):
    logits = model(z,torch.zeros(len(z)),torch.ones(len(z)),use_jvp_attn=True)
    return (30*torch.tanh(logits.float()/30)).log_softmax(-1)


def assignment(rows, dropped, method, seed=1201):
    rng=np.random.default_rng(seed)
    slots = list(range(12))
    for r in dropped:
        group=[x for x in rows if x["recipient"]==r and x["donor"] not in dropped]
        if method == "random":
            chosen=rng.choice(sorted([x["donor"] for x in group]))
        elif method.startswith("nearest"):
            sign = 1 if method == "nearest_lower_tie" else -1
            chosen=min(group,key=lambda x:(abs(r-x["donor"]),sign*x["donor"]))["donor"]
        else:
            chosen=min(group,key=lambda x:(x["scores"][method],x["donor"]))["donor"]
        slots[r]=int(chosen)
    assert len(set(slots)) == len(slots)-len(dropped)
    return slots


class AffineMLP(torch.nn.Module):
    def __init__(self, donor, scale, bias):
        super().__init__()
        self.donor = donor
        self.scale = torch.nn.Parameter(scale, requires_grad=False) if scale is not None else None
        self.bias = torch.nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        y = self.donor(x)
        if self.scale is not None:
            y = y * self.scale.to(y.dtype)
        return y + self.bias.to(y.dtype)


def run_case(model,config,plans,n,seed,corrections=None,token_ids=None):
    rng=torch.Generator(device="cpu").manual_seed(seed)
    full=list(range(12))
    report={label:{"mapping":v,"kl":[],"agreement":[],"parameters":None} for label,v in plans.items()}
    length=model.config.model.length
    with torch.inference_mode():
        for idx in range(n):
            z=torch.randn(1,length,config["vocab_size"],generator=rng)
            teacher=probabilities(model,z)
            tokens=teacher.argmax(-1)
            if token_ids is not None:
                token_ids.setdefault("teacher",[]).append(tokens.numpy().astype(np.int32))
            probability=teacher.exp()
            cache={}
            for label,mapping in plans.items():
                adapters=(corrections or {}).get(label,{})
                key=(tuple(mapping),label if adapters else None)
                if key not in cache:
                    with substitute(model,mapping):
                        for i,(scale,bias) in adapters.items():
                            model.blocks[i].mlp=AffineMLP(model.blocks[i].mlp,scale,bias)
                        score=probabilities(model,z)
                        kl=(probability*(teacher-score)).sum(-1).mean().item()
                        candidate_ids=score.argmax(-1)
                        agreement=(tokens == candidate_ids).float().mean().item()
                        params=sum(p.numel() for p in model.parameters())
                        assert torch.isfinite(score).all()
                        ids=candidate_ids.numpy().astype(np.int32) if token_ids is not None else None
                        cache[key]=(kl,agreement,params,ids)
                kl,agreement,params,ids=cache[key]
                if token_ids is not None:
                    token_ids.setdefault(label,[]).append(ids)
                report[label]["kl"].append(kl)
                report[label]["agreement"].append(agreement)
                report[label]["parameters"]=params
            if idx == 0:
                with substitute(model,full):
                    assert torch.equal(probabilities(model,z),teacher)
            print("finished sequence", idx+1, "of", n, flush=True)
    for result in report.values():
        result["mean_kl"]=float(np.mean(result["kl"]))
        result["mean_agreement"]=float(np.mean(result["agreement"]))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--rankings",type=Path,required=True)
    p.add_argument("--dataset",choices=("LM1B","OWT"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--seed",type=int,default=63145)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ranks=json.loads(args.rankings.read_text())["datasets"][args.dataset]
    transition = 6 if args.dataset=="LM1B" else 4
    dropped=[transition-1,transition,transition+1]
    methods=["relative_update_error_proxy","nearest_lower_tie","nearest_upper_tie","random"]
    plans={m:assignment(ranks["pairs"],dropped,m) for m in methods}
    model_dir=args.model_root / ("FMLM-B-" + args.dataset)
    model=load_native(model_dir)
    config=json.loads((model_dir/"config.json").read_text())
    report={"dataset":args.dataset,"seed":args.seed,"n":args.n,"dropped":dropped,
            "torch_version":str(torch.__version__),"native_params":sum(p.numel() for p in model.parameters()),
            "native_source_sha256":hashlib.sha256((ROOT/"models/dit.py").read_bytes()).hexdigest(),
            "rankings_sha256":hashlib.sha256(args.rankings.read_bytes()).hexdigest(),"random_mapping_seed":1201,
            "method":"Repository DIT CPU use_jvp_attn=True, bfloat16 autocast, native length. Model probabilities "
                     "use 30*tanh(logits/30) before log_softmax. Exact restoration checked on first sequence.",
            "plans":run_case(model,config,plans,args.n,args.seed)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for label,v in report["plans"].items():
        print(label,v["mean_kl"],v["mean_agreement"])


if __name__=="__main__":
    main()
