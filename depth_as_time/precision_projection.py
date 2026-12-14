"""Localize the selected FFN precision effect to either projection (paired 2x2 factorial)."""
from pathlib import Path
import torch
import numpy as np
from safetensors.torch import load_file
from depth_as_time import packed_fmlm as e
from depth_as_time.loop_quality import write,digest
from depth_as_time.precision_all_layers import roundtrip

@torch.inference_mode()
def run(ds):
    root=Path('depth_as_time/results/compression_push/precision_transfer')/ds
    w=load_file(str(Path('/ddn/scratch/nyu/awg4562/models/flm')/f'FMLM-B-{ds}/model.safetensors'))
    cut=6 if ds=='LM1B' else 4
    slots=list(range(12))
    cond=e._condition(w,torch.empty(1))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in slots:
            prefix=f'blocks.{i}.adaLN_modulation'
            w[prefix+'.value']=e._linear(w,prefix,cond)[0].float()
    low=e.load_weights(root/'uniform.safetensors')
    high=e.load_weights(root/'transition.safetensors')
    keys=[f'blocks.{cut}.mlp.{j}.weight' for j in (0,2)]
    models={'uniform':low,'up_only':{**low,keys[0]:high[keys[0]]},'down_only':{**low,keys[1]:high[keys[1]]},'both':high}
    g=torch.Generator().manual_seed(60404);rows={k:[] for k in models}
    n=32 if ds=='LM1B' else 8
    for _ in range(n):
        z=torch.randn(1,128 if ds=='LM1B' else 1024,w['vocab_embed.embedding'].shape[0],generator=g)
        ref=e.forward(w,z,mlp_slots=slots);truth=ref.argmax(-1)
        for k,m in models.items():
            out=e.forward(m,z,mlp_slots=slots)
            rows[k].append([float((truth==out.argmax(-1)).float().mean()),float((ref.exp()*(ref-out)).sum(-1).mean())])
    write(root/'projection.json',dict(source=digest(__file__),n=n,seed=60404,dataset=ds,cut=cut,per_sequence=rows))
    print(ds,{k:np.mean(v,axis=0).tolist() for k,v in rows.items()},flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for ds in ('LM1B','OWT'):run(ds)
