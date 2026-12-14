"""Compare all equal-cost single-MLP precision assignments on held-out one-step FMLM inputs."""
from pathlib import Path
import argparse
import numpy as np
import torch
from safetensors.torch import load_file
from depth_as_time import packed_fmlm as e
from depth_as_time.loop_quality import write,digest

def roundtrip(tensor,bits):
    rows=tensor.contiguous().view(-1,64)
    hi=2**(bits-1)-1
    scale=(rows.abs().amax(1)/hi).half().float()
    divisor=torch.where(scale>0,scale,1.)[:,None]
    return ((rows/divisor).round().clamp(-hi,hi)*scale[:,None]).view_as(tensor)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['LM1B','OWT']);ds=p.parse_args().dataset
    torch.set_num_threads(2)
    directory=Path('depth_as_time/results/compression_push/precision_transfer')/ds
    src=Path('/ddn/scratch/nyu/awg4562/models/flm')/f'FMLM-B-{ds}'/'model.safetensors'
    w=load_file(str(src));slots=list(range(12));cut=6 if ds=='LM1B' else 4
    c=e._condition(w,torch.empty(1))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in slots:
            base=f'blocks.{i}.adaLN_modulation'
            w[base+'.value']=e._linear(w,base,c)[0].float()
    base=e.load_weights(directory/'uniform.safetensors')
    test=e.load_weights(directory/'transition.safetensors')
    models={};relerr=[]
    for i in slots:
        keys=[f'blocks.{i}.mlp.{j}.weight' for j in (0,2)]
        higher={k:roundtrip(w[k],8) for k in keys}
        assert all(torch.equal(roundtrip(w[k],4),base[k]) for k in keys)
        if i==cut:assert all(torch.equal(v,test[k]) for k,v in higher.items())
        relerr.append(sum(float((base[k]-w[k]).square().sum()) for k in keys)/sum(float(w[k].square().sum()) for k in keys))
        models[i]={**base,**higher}
    rows={name:[] for name in models};rows['uniform']=[]
    n=32 if ds=='LM1B' else 8
    seed=60403
    g=torch.Generator().manual_seed(seed)
    for i in range(n):
        z=torch.randn(1,128 if ds=='LM1B' else 1024,w['vocab_embed.embedding'].shape[0],generator=g)
        ref=e.forward(w,z,mlp_slots=slots);truth=ref.argmax(-1)
        for name,m in [(k,v) for k,v in models.items()]+[('uniform',base)]:
            pred=e.forward(m,z,mlp_slots=slots)
            rows[name].append([float((truth==pred.argmax(-1)).float().mean()),float((ref.exp()*(ref-pred)).sum(-1).mean())])
        if (i+1)%4==0: print(ds,i+1,flush=True)
    write(directory/'all_layers.json',dict(n=n,seed=seed,dataset=ds,cut=cut,relative_weight_mse=relerr,per_sequence=rows,
        metrics=['native original agreement','native original KL'],uniform_bytes=(directory/'uniform.safetensors').stat().st_size,
        added_weight_payload_bytes=2*3072*768//2,source_sha256=digest(__file__)))
if __name__=='__main__':main()
