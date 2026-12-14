"""Transfer test: spend exactly the same extra bits at the transition or its neighbor."""
import argparse
from pathlib import Path
import json
import torch
import numpy as np
from safetensors.torch import load_file
from depth_as_time import packed_fmlm as engine
from depth_as_time.loop_quality import write,digest

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['LM1B','OWT'])
    dataset=parser.parse_args().dataset
    torch.set_num_threads(2)
    path=Path('/ddn/scratch/nyu/awg4562/models/flm')/f'FMLM-B-{dataset}'/'model.safetensors'
    w=load_file(str(path))
    condition=engine._condition(w,torch.empty(1))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in range(12):
            prefix=f'blocks.{i}.adaLN_modulation'
            w[prefix+'.value']=engine._linear(w,prefix,condition)[0].float()
            del w[prefix+'.weight'],w[prefix+'.bias']
    cut=6 if dataset=='LM1B' else 4
    root=Path('depth_as_time/results/compression_push/precision_transfer')/dataset
    root.mkdir(exist_ok=True,parents=True)
    models={};sizes={}
    for name,slot in [('uniform',None),('transition',cut),('neighbor',cut+1)]:
        p=root/f'{name}.safetensors'
        keys={} if slot is None else {f'blocks.{slot}.mlp.{j}.weight':8 for j in [0,2]}
        engine.save_weights(w,p,4,bit_overrides=keys)
        models[name]=engine.load_weights(p);sizes[name]=p.stat().st_size
    assert sizes['transition']==sizes['neighbor']
    rows={name:[] for name in models};ids={name:[] for name in [*rows,'teacher']}
    n=64 if dataset=='LM1B' else 12
    for seed in [60401,60402]:
        g=torch.Generator().manual_seed(seed)
        for _ in range(n):
            z=torch.randn(1,128 if dataset=='LM1B' else 1024,w['vocab_embed.embedding'].shape[0],generator=g)
            ref=engine.forward(w,z,mlp_slots=list(range(12)));truth=ref.argmax(-1)
            ids['teacher'].append(truth.numpy())
            for name,m in models.items():
                pred=engine.forward(m,z,mlp_slots=list(range(12)));tok=pred.argmax(-1)
                rows[name].append([float((truth==tok).float().mean()),float((ref.exp()*(ref-pred)).sum(-1).mean())])
                ids[name].append(tok.numpy())
        print(seed,{k:np.mean(v[-n:],axis=0).round(4).tolist() for k,v in rows.items()},flush=True)
    write(root/'results.json',dict(dataset=dataset,n_per_seed=n,seeds=[60401,60402],cut=cut,bytes=sizes,per_sequence=rows,
        columns=['native1 agreement','native1 KL'],teacher_sha256=digest(path),source_sha256=digest(__file__)))
    np.savez_compressed(root/'tokens.npz',**{k:np.concatenate(v) for k,v in ids.items()})
if __name__=='__main__':main()
