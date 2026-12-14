"""Paired frozen FMLM and original FLM depth/readout controls on a discrete teacher trajectory."""
import argparse
import ast
import json
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from depth_as_time.loop_quality import digest

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results/referee_development'
MODELS = Path('/ddn/scratch/nyu/awg4562/models/flm')


def load_model(name):
    src = BASE.parent / 'models/dit.py'
    tree = ast.parse(src.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Import) and
                 any(x.name.startswith('flash_attn') for x in node.names))]
    mod = types.ModuleType('cpu_dit')
    exec(compile(tree, str(src), 'exec'), mod.__dict__)
    directory = MODELS / name
    m = mod.DIT(**json.loads((directory/'config.json').read_text())).eval()
    m.load_state_dict(load_file(str(directory/'model.safetensors')), strict=True)
    return m


def evaluate(m, x, tau, end=None, trace=False):
    t = torch.full((len(x),), tau)
    c = m.sigma_map(t)
    if end is not None:
        c = c + m.sigma_map_prime(torch.full_like(t,end))
    c = F.silu(c)
    h = m.vocab_embed(x)
    rot = m.rotary_emb(h)
    rows = []
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for block in m.blocks:
            if trace:
                rows.append((30*torch.tanh(m.output_layer(h,c).float()/30)).argmax(-1))
            h = block(h,rot,c=c,use_jvp_attn=True)
        raw = m.output_layer(h,c).float()
    lp = (30*torch.tanh(raw/30)).log_softmax(-1)
    if trace:
        # The monotone cap can create a small number of extra ties under saturation.
        # Use capped FP32 logits for intermediate readouts as for the endpoint.
        rows.append(lp.argmax(-1))
    return lp, torch.stack(rows,1).numpy() if trace else None


@torch.inference_mode()
def main(ds, steps, n, seed):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    teacher, student = load_model('FLM-B-'+ds),load_model('FMLM-B-'+ds)
    data = BASE/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')/'stats.npz'
    with np.load(data) as a:
        idx=np.arange(0,128,128//steps)
        assert len(idx)==steps and np.allclose(a['t_tau'][idx],np.arange(steps)/steps,atol=1e-6)
        physical=np.r_[a['t_t'][idx],1.]
    gen=torch.Generator().manual_seed(seed)
    length=student.config.model.length
    arrays={k:[] for k in ['student','native_at_zero','native_mid','teacher','confidence','entropy','student_top','early_confidence','early_top']}
    for i in range(n):
        z=torch.randn(1,length,student.vocab_size,generator=gen)
        lp,s=evaluate(student,z,0.,1.,True)
        arrays['student'].append(s)
        arrays['confidence'].append(lp.max(-1).values.exp().numpy())
        arrays['entropy'].append(-(lp.exp()*lp).sum(-1).numpy())
        arrays['student_top'].append(lp.topk(13).indices.numpy())
        x=z; traj=[]
        for j in range(steps):
            lp,depth=evaluate(teacher,x,j/steps,trace=j in (0,steps//2))
            traj.append(lp.argmax(-1))
            if j==0:
                arrays['native_at_zero'].append(depth)
                arrays['early_confidence'].append(lp.max(-1).values.exp().numpy())
                arrays['early_top'].append(lp.topk(13).indices.numpy())
            elif j==steps//2:
                arrays['native_mid'].append(depth)
            if j+1<steps:
                x=x+(float(physical[j+1]-physical[j]))*((lp.exp()-x)/(1.-float(physical[j])+1e-5))
        arrays['teacher'].append(torch.stack(traj,1).numpy())
        if (i+1)%4==0:print(ds,steps,i+1,flush=True)
    p=OUT/f'{ds}_{steps}_{seed}.npz'
    np.savez_compressed(p,**{k:np.concatenate(v) for k,v in arrays.items()})
    print(p,digest(p),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ds');p.add_argument('steps',type=int);p.add_argument('n',type=int);p.add_argument('seed',type=int)
    a=p.parse_args();main(a.ds,a.steps,a.n,a.seed)
