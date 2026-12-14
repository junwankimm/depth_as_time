"""Independent paired test of the calibrated width allocation and one-MLP controls."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from depth_as_time import packed_fmlm as engine
from depth_as_time.recompress_width_cpu import CKPT, TEACHER, ROOT
from depth_as_time.loop_quality import digest, write

ARCHIVE = Path("depth_as_time/results/continuation_20261103")


def calibrated_one_mlp(parent):
    # Fit the down projection to the same parent activations and same 32 sequences.
    # Weight common/native slots 11:1 as in the actual computation.
    x_rows, y_rows, weights = [], [], []
    common = 'blocks.0.mlp.'
    def collect(slot, inputs, activated):
        selected = slice(None) if slot == 6 else slice(slot % 11,None,11)
        group = 'blocks.6.mlp.' if slot == 6 else common
        h = activated.flatten(0,1)[selected]
        y = F.linear(h,parent[group+'2.weight'],parent[group+'2.bias'])
        if slot == 6:
            h = F.gelu(F.linear(inputs.flatten(0,1)[selected],parent[common+'0.weight'],parent[common+'0.bias']),approximate='tanh')
        x_rows.append(h.float())
        y_rows.append(y.float())
        weights.append(torch.full((len(h),1),1. if slot==6 else 11.))
    g = torch.Generator().manual_seed(60211)
    for _ in range(32):
        engine.forward(parent, torch.randn(1,128,30522,generator=g),mlp_observer=collect)
    x,y,w = torch.cat(x_rows),torch.cat(y_rows),torch.cat(weights)
    mean = (x*w).sum(0)/w.sum()
    residual = y - F.linear(x,parent[common+'2.weight'],parent[common+'2.bias'])
    mean_r = (residual*w).sum(0)/w.sum()
    x = x-mean
    cross = x.T * w.T
    gram = cross @ x
    gram.diagonal().add_(0.001*gram.diagonal().mean())
    adjust = torch.cholesky_solve(cross @ (residual-mean_r),torch.linalg.cholesky(gram)).T
    fitted = {**parent, common+'2.weight':parent[common+'2.weight']+adjust,
              common+'2.bias':parent[common+'2.bias']+mean_r - mean @ adjust.T}
    return fitted


def original(parent):
    with safe_open(TEACHER,framework='pt') as f:
        w={k:f.get_tensor(k) for k in f.keys()}
    ck = torch.load(CKPT.parent/'checkpoint_step0.pt',map_location='cpu',mmap=True,weights_only=False)
    for k,v in ck['trainable'].items():
        if 'adaLN_modulation.value' in k:
            w[k.removeprefix('backbone.')]=v
    return w


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    primary = json.loads((ROOT/'paired.json').read_text())['per_sequence']
    best = min((name for name in primary if name.startswith('common')),key=lambda n:np.mean(primary[n],axis=0)[1])
    parent=engine.parent_weights(CKPT,TEACHER)
    candidate={**parent,**torch.load(ROOT/f'{best}.pt',map_location='cpu',weights_only=True)}
    one=calibrated_one_mlp(parent)
    ck=torch.load(ARCHIVE/'native_attention_no_exception_seed1/shared_mlp5/checkpoint_step10000.pt',map_location='cpu',mmap=True,weights_only=False)
    historical={**parent,**{k.removeprefix('backbone.'):v for k,v in ck['trainable'].items()}}
    teacher=original(parent)
    arms={'parent':(parent,None),best:(candidate,None),'wide_refit':(one,[0]*12),'wide_10k':(historical,[0]*12)}
    ids={name:[] for name in [*arms,'teacher']};rows={name:[] for name in arms}
    rng=torch.Generator().manual_seed(60214)
    for i in range(128):
        z=torch.randn(1,128,30522,generator=rng)
        teacher_lp=engine.forward(teacher,z,mlp_slots=list(range(12)))
        truth=teacher_lp.argmax(-1)
        ids['teacher'].append(truth.numpy())
        for name,(w,slots) in arms.items():
            pred=engine.forward(w,z,mlp_slots=slots)
            if name=='parent': parent_lp=pred
            token=pred.argmax(-1)
            ids[name].append(token.numpy())
            rows[name].append([float((token==truth).float().mean()),float((teacher_lp.exp()*(teacher_lp-pred)).sum(-1).mean()),
                               float((token==parent_lp.argmax(-1)).float().mean()),float((parent_lp.exp()*(parent_lp-pred)).sum(-1).mean())])
        if (i+1)%32==0:print(i+1,{k:np.mean(v,axis=0).round(4).tolist() for k,v in rows.items()},flush=True)
    np.savez_compressed(ROOT/'confirm_tokens.npz',**{k:np.concatenate(v) for k,v in ids.items()})
    write(ROOT/'confirm.json',dict(selected=best,seed=60214,n=128,per_sequence=rows,metrics=['teacher agreement','teacher KL','parent agreement','parent KL'],
        fitted_parent_steps=100000,historical_one_mlp_steps=10000,source_sha256=digest(__file__)))
if __name__=='__main__':
    main()
