"""Cross-check saved width predictions against a CPU-native fold on identical noise."""
from pathlib import Path
import torch
import numpy as np
from safetensors.torch import load_file
from depth_as_time import packed_fmlm as e
from depth_as_time.recompress_width_cpu import ROOT,TEACHER
from depth_as_time.loop_quality import write
@torch.inference_mode()
def main(ds):
    base='native_budget' if ds=='LM1B' else 'native_budget_owt'
    w=load_file(str(TEACHER.parent.parent/f'FMLM-B-{ds}'/'model.safetensors'))
    c=e._condition(w,torch.empty(1))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in range(12):
            p=f'blocks.{i}.adaLN_modulation'
            w[p+'.value']=e._linear(w,p,c)[0].float()
    with np.load(ROOT/f'{base}_tokens.npz') as f: arrays={k:f[k] for k in f.files}
    truth=[]
    for seed in [60302,60303]:
        g=torch.Generator().manual_seed(seed)
        for _ in range(len(arrays['teacher'])//2):
            z=torch.randn(1,arrays['teacher'].shape[1],w['vocab_embed.embedding'].shape[0],generator=g)
            truth.append(e.forward(w,z,mlp_slots=list(range(12))).argmax(-1).numpy())
    truth=np.concatenate(truth)
    write(ROOT/f'{base}_native_reference.json',dict(per_sequence_agreement={k:(v==truth).mean(1).tolist() for k,v in arrays.items()}))
if __name__=='__main__':
    torch.set_num_threads(2)
    for ds in ['LM1B','OWT']:main(ds)
