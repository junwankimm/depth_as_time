"""Rerun the archived balanced-subsample fits on the all-slot control's evaluation inputs."""
import torch
from depth_as_time import packed_fmlm as e
from depth_as_time.recompress_width_cpu import ROOT,CKPT,TEACHER,BUDGETS
from depth_as_time.loop_quality import write,digest

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    parent=e.parent_weights(CKPT,TEACHER)
    models={}
    for common,special in BUDGETS:
        name=f'common{common}_exception{special}'
        models[name]={**parent,**torch.load(ROOT/f'{name}.pt',weights_only=True)}
    rows={k:[] for k in models}
    g=torch.Generator().manual_seed(60215)
    for _ in range(64):
        z=torch.randn(1,128,30522,generator=g)
        ref=e.forward(parent,z)
        for k,w in models.items():
            pred=e.forward(w,z)
            rows[k].append([float((ref.argmax(-1)==pred.argmax(-1)).float().mean()),float((ref.exp()*(ref-pred)).sum(-1).mean())])
    write(ROOT/'subset_same_noise.json',dict(n=64,seed=60215,per_sequence=rows,source_sha256=digest(__file__)))
if __name__=='__main__':main()
