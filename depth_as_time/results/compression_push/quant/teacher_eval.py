"""Evaluate the original uncompressed one-step FMLM on the quantization study inputs."""
import argparse
import numpy as np
import torch
from safetensors.torch import load_file
from depth_as_time.packed_fmlm import _condition, _linear, forward
from run import OUT, TEACHER, write

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--seed",type=int,default=2026112001)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    w=load_file(TEACHER)
    generator=torch.Generator().manual_seed(args.seed)
    cond=_condition(w,torch.empty(1))
    with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
        for i in range(12):
            k=f"blocks.{i}.adaLN_modulation"
            w[k+".value"]=_linear(w,k,cond)[0].float()
    ys=[]
    for _ in range(args.n):
        z=torch.randn(1,128,30522,generator=generator)
        ys.append(forward(w,z,mlp_slots=list(range(12))).argmax(-1).numpy().astype(np.int32))
    target=np.concatenate(ys)
    np.save(OUT/f"teacher_n{args.n}.npy",target)
    print("saved",target.shape,flush=True)
