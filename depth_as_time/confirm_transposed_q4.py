"""Export transition-only transposed Q4 grouping and score it on archived paired confirmation noise."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from depth_as_time import packed_fmlm as engine
from depth_as_time.precision_all_layers import roundtrip


ROOT=Path(__file__).resolve().parent/"results/compression_push/precision_transfer"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_archive(base,new,original,changed):
    baseline=engine.load_weights(base)
    candidate=engine.load_weights(new)
    assert baseline.keys()==candidate.keys()==original.keys()
    for k,source in original.items():
        if k in changed:
            assert torch.equal(candidate[k],roundtrip(source.T,4).T)
            assert not torch.equal(candidate[k],baseline[k])
        else:
            assert torch.equal(candidate[k],baseline[k]),k
    with safe_open(base,framework="pt") as old,safe_open(new,framework="pt") as cur:
        assert set(old.keys())==set(cur.keys())
        mt=cur.metadata()
        assert mt["format"]=="fmlm-native12-v2" and set(json.loads(mt["transpose_group"]))==changed
        shapes=json.loads(mt["shapes"])
        assert all(shapes[k]==list(original[k].T.shape) for k in changed)
        payload=0
        for k in old.keys():
            a,b=old.get_tensor(k),cur.get_tensor(k)
            assert a.numel()==b.numel() and a.dtype==b.dtype,k
            payload+=b.numel()*b.element_size()
            if k.rsplit(".",1)[0] not in changed:
                assert torch.equal(a,b),k
    return candidate,payload


def paired_summary(values,n_per_seed,bootstrap):
    values=np.asarray(values,dtype=float)
    assert len(values)%n_per_seed==0
    return {"mean":float(values.mean()),
            "by_seed":values.reshape(-1,n_per_seed).mean(1).tolist(),
            "stratified_sequence_bootstrap_95ci":np.quantile(values[bootstrap].mean(1),[.025,.975]).tolist()}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=("LM1B","OWT"))
    p.add_argument("--model-root",type=Path,default=Path("/ddn/scratch/nyu/awg4562/models/flm"))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    directory=ROOT/args.dataset
    archived=json.loads((directory/"results.json").read_text())
    pilot=json.loads((directory/"axis.json").read_text())
    cut=int(archived["cut"])
    seeds=archived["seeds"]
    n=archived["n_per_seed"]
    assert seeds==[60401,60402] and pilot["seed"]==60407 and pilot["seed"] not in seeds
    assert n=={"LM1B":64,"OWT":12}[args.dataset]
    target_path=args.model_root/f"FMLM-B-{args.dataset}"/"model.safetensors"
    assert digest(target_path)==archived["teacher_sha256"]
    w=load_file(str(target_path))
    c=engine._condition(w,torch.empty(1))
    with torch.autocast("cpu",dtype=torch.bfloat16):
        for i in range(12):
            prefix=f"blocks.{i}.adaLN_modulation"
            w[prefix+".value"]=engine._linear(w,prefix,c)[0].float()
            del w[prefix+".weight"],w[prefix+".bias"]
    changed={f"blocks.{cut}.mlp.{j}.weight" for j in (0,2)}
    artifact=directory/"transposed_q4.safetensors"
    if not artifact.exists():
        engine.save_weights(w,artifact,4,group=64,transpose_group=changed)
    model,payload=verify_archive(directory/"uniform.safetensors",artifact,w,changed)
    vocab=w["vocab_embed.embedding"].shape[0]
    del w
    with np.load(directory/"tokens.npz") as source:
        previous={name:source[name] for name in ("teacher","uniform","transition")}
    original=previous["teacher"]
    assert original.shape==(len(seeds)*n,{"LM1B":128,"OWT":1024}[args.dataset])
    rows={}
    for key in ("uniform","transition"):
        rows[key]=(original==previous[key]).mean(1)
        assert np.array_equal(rows[key],np.asarray(archived["per_sequence"][key])[:,0])
    ids=[]
    for seed in seeds:
        gen=torch.Generator().manual_seed(seed)
        for _ in range(n):
            noise=torch.randn(1,original.shape[1],vocab,generator=gen)
            ids.append(engine.forward(model,noise).argmax(-1).numpy()[0].astype(np.int32))
        print(args.dataset,seed,"finished",flush=True)
    ids=np.stack(ids)
    rows["transposed"]=(ids==original).mean(1)
    np.savez_compressed(directory/"transposed_tokens.npz",transposed=ids)
    rng=np.random.default_rng(749622)
    bootstrap=np.concatenate([start+rng.integers(0,n,(10000,n)) for start in range(0,len(original),n)],axis=1)
    diffs={key:rows["transposed"]-rows[key] for key in ("uniform","transition")}
    paths={"uniform":directory/"uniform.safetensors","transition":directory/"transition.safetensors","transposed":artifact}
    info={"dataset":args.dataset,"cut":cut,"changed":sorted(changed),"group_size":64,
          "discovery":{"seed":pilot["seed"],"n":pilot["n"],"source":"axis.json",
                       "mean_agreement_and_kl":{k:np.mean(v,axis=0).tolist() for k,v in pilot["per_sequence"].items()}},
          "confirm_seeds":seeds,"confirm_n_per_seed":n,"length":original.shape[1],
          "protocol":"Only transposed Q4 was forwarded. Agreement uses previously archived native teacher IDs, uniform "
                     "and peak-Q8 control IDs on identical Gaussian streams. Confirmation sequences differ from discovery. "
                     "Teacher logits were not archived, so confirmation reports token agreement. Paired CIs bootstrap whole "
                     "sequences within each noise-seed stratum; conditional on the fixed model and design.",
          "model_bytes":{k:v.stat().st_size for k,v in paths.items()},
          "sha256":{k:digest(v) for k,v in {**paths,"source_weights":target_path,
                     "native_and_baseline_ids":directory/"tokens.npz","transposed_ids":directory/"transposed_tokens.npz",
                     "engine":Path(engine.__file__),"confirmation_source":Path(__file__)}.items()},
          "tensor_payload_bytes_uniform_and_transposed":payload,
          "unchanged_loaded_and_serialized_tensors_exact":True,"changed_equal_independent_transpose_roundtrip":True,
          "agreement":{k:paired_summary(v,n,bootstrap) for k,v in rows.items()},
          "transposed_minus":{k:paired_summary(v,n,bootstrap) for k,v in diffs.items()},
          "per_sequence_agreement":{k:v.tolist() for k,v in rows.items()},
          "per_sequence_paired_difference":{k:v.tolist() for k,v in diffs.items()}}
    (directory/"transposed_confirm.json").write_text(json.dumps(info,allow_nan=False,indent=2)+"\n")
    print(args.dataset,info["model_bytes"],info["agreement"],info["transposed_minus"],flush=True)


if __name__=="__main__":
    main()
