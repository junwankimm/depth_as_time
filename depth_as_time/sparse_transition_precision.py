"""Correct selected neurons of a quantized MLP with two half-precision weight slices."""
from pathlib import Path
import argparse
import torch
import numpy as np
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from depth_as_time import packed_fmlm as e
from depth_as_time.loop_quality import write,digest

def apply_patch(base,patch_path,slot):
    data=load_file(str(patch_path))
    ids=data['hidden_ids'].long()
    up=f'blocks.{slot}.mlp.0.weight';down=f'blocks.{slot}.mlp.2.weight'
    corrected={**base,up:base[up].clone(),down:base[down].clone()}
    corrected[up][ids]=data['up'].float()
    corrected[down][:,ids]=data['down'].float()
    return corrected

@torch.inference_mode()
def run(ds):
    root=Path('depth_as_time/results/compression_push/precision_transfer')/ds
    base=e.load_weights(root/'uniform.safetensors')
    full=e.load_weights(root/'transition.safetensors')
    teacher=load_file(str(Path('/ddn/scratch/nyu/awg4562/models/flm')/f'FMLM-B-{ds}'/'model.safetensors'))
    slot=6 if ds=='LM1B' else 4
    shape=(1,128 if ds=='LM1B' else 1024,teacher['vocab_embed.embedding'].shape[0])
    condition=e._condition(teacher,torch.empty(1))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in range(12):
            p=f'blocks.{i}.adaLN_modulation'
            teacher[p+'.value']=e._linear(teacher,p,condition)[0].float()
    first=f'blocks.{slot}.mlp.0.weight';last=f'blocks.{slot}.mlp.2.weight'
    gate=base[f'blocks.{slot}.adaLN_modulation.value'].chunk(6)[-1]
    # Individual gated output change if we restore both the incoming row and outgoing column.
    restored=teacher[last].half().float()*gate[:,None]
    diff=restored-base[last]*gate[:,None]
    aa=restored.square().sum(0);bb=diff.square().sum(0);ab=(restored*diff).sum(0)
    score=torch.zeros(3072)
    def collect(i,x,low_activation):
        if i!=slot:return
        a=F.gelu(F.linear(x,teacher[first].half().float(),base[first.replace('weight','bias')]),approximate='tanh').float()
        b=low_activation.float();d=a-b
        score.add_(d.square().sum((0,1))*aa+b.square().sum((0,1))*bb+2*(d*b).sum((0,1))*ab)
    rng=torch.Generator().manual_seed(60405)
    for _ in range(8):
        e.forward(base,torch.randn(*shape,generator=rng),mlp_observer=collect,mlp_slots=list(range(12)))
    weight_error=(teacher[first]-base[first]).square().sum(1)+(teacher[last]-base[last]).square().sum(0)
    ids={'signal1':score.topk(1).indices,'signal8':score.topk(8).indices,'signal32':score.topk(32).indices,
         'weight32':weight_error.topk(32).indices,'random32':torch.randperm(3072,generator=torch.Generator().manual_seed(60405))[:32]}
    models={'uniform':base,'full_q8':full}
    patch_bytes={}
    for name,index in ids.items():
        p=root/f'{name}_FP16_patch.safetensors'
        save_file({'hidden_ids':index.int(),'up':teacher[first][index].half().contiguous(),'down':teacher[last][:,index].half().contiguous()},
                  str(p),metadata={'base':(root/'uniform.safetensors').name,'slot':str(slot),'base_sha256':digest(root/'uniform.safetensors')})
        models[name]=apply_patch(base,p,slot)
        patch_bytes[name]=p.stat().st_size
    n=64 if ds=='LM1B' else 12
    gen=torch.Generator().manual_seed(60406)
    rows={name:[] for name in models};tokens={name:[] for name in ['uniform','full_q8','signal32','teacher']}
    for j in range(n):
        z=torch.randn(*shape,generator=gen)
        ref=e.forward(teacher,z,mlp_slots=list(range(12)));truth=ref.argmax(-1)
        tokens['teacher'].append(truth.numpy())
        for name,w in models.items():
            pred=e.forward(w,z,mlp_slots=list(range(12)));tok=pred.argmax(-1)
            if name in tokens:tokens[name].append(tok.numpy())
            rows[name].append([float((truth==tok).float().mean()),float((ref.exp()*(ref-pred)).sum(-1).mean())])
        if (j+1)%8==0:print(ds,j+1,flush=True)
    write(root/'sparse.json',dict(ds=ds,cut=slot,n=n,cal_n=8,cal_seed=60405,seed=60406,
           per_sequence=rows,ids={k:v.tolist() for k,v in ids.items()},patch_bytes=patch_bytes,code_sha256=digest(__file__),
           score_top32_fraction=float(score.topk(32).values.sum()/score.sum())))
    np.savez_compressed(root/'sparse_tokens.npz',**{k:np.concatenate(v) for k,v in tokens.items()})
if __name__=='__main__':
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser();parser.add_argument('ds',choices=['LM1B','OWT'])
    run(parser.parse_args().ds)
