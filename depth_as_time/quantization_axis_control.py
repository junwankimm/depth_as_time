"""Test whether the transition precision effect survives a zero-extra-code-bit grouping change."""
from pathlib import Path
import torch
import numpy as np
from safetensors.torch import load_file
from depth_as_time import packed_fmlm as e
from depth_as_time.precision_all_layers import roundtrip
from depth_as_time.loop_quality import write

@torch.inference_mode()
def run(ds):
    root=Path('depth_as_time/results/compression_push/precision_transfer')/ds
    base=e.load_weights(root/'uniform.safetensors')
    w=load_file(str(Path('/ddn/scratch/nyu/awg4562/models/flm')/f'FMLM-B-{ds}'/'model.safetensors'))
    c=e._condition(w,torch.empty(1));slots=list(range(12));cut=6 if ds=='LM1B' else 4
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in slots:
            p=f'blocks.{i}.adaLN_modulation'
            w[p+'.value']=e._linear(w,p,c)[0].float()
    source_keys=[f'blocks.{cut}.mlp.{j}.weight' for j in (0,2)]
    rotated={k:roundtrip(w[k].T,4).T.contiguous() for k in source_keys}
    models={'ordinary4':base,'column_groups4':{**base,**rotated},'transition8':e.load_weights(root/'transition.safetensors')}
    g=torch.Generator().manual_seed(60407);rows={k:[] for k in models}
    n=32 if ds=='LM1B' else 6
    for _ in range(n):
        z=torch.randn(1,128 if ds=='LM1B' else 1024,w['vocab_embed.embedding'].shape[0],generator=g)
        ref=e.forward(w,z,mlp_slots=slots)
        for name,m in models.items():
            out=e.forward(m,z,mlp_slots=slots)
            rows[name].append([float((ref.argmax(-1)==out.argmax(-1)).float().mean()),float((ref.exp()*(ref-out)).sum(-1).mean())])
    write(root/'axis.json',dict(n=n,seed=60407,group_size=64,scope='Different matrix grouping orientation only at selected FFN, identical counts of 4-bit codes and FP16 scales.',per_sequence=rows))
    print(ds,{k:np.mean(v,axis=0).tolist() for k,v in rows.items()},flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for ds in ['LM1B','OWT']:run(ds)
