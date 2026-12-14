"""Independent first-sequence check using the repository's ordinary DIT blocks and native output layer."""
import json
import os
from pathlib import Path
os.sched_setaffinity(0, [min(os.sched_getaffinity(0))])
os.environ.update(OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',GOMP_SPINCOUNT='0')
import numpy as np
import torch
from depth_as_time.eval_joint_mlp_donors_cpu import load_native

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / 'precision_transfer'


@torch.inference_mode()
def first_sequence(dataset):
    model = load_native(Path('/ddn/scratch/nyu/awg4562/models/flm')/('FMLM-B-'+dataset))
    size = 128 if dataset=='LM1B' else 1024
    with np.load(BASE/dataset/'tokens.npz') as saved:
        y = saved['teacher'][0]
    rng = torch.Generator().manual_seed(60401)
    z = torch.randn(1,size,model.vocab_embed.embedding.shape[0],generator=rng)
    h = model.vocab_embed(z)
    c = torch.nn.functional.silu(model.sigma_map(torch.zeros(1))+model.sigma_map_prime(torch.ones(1)))
    rot = model.rotary_emb(h)
    hs = [h]
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for block in model.blocks:
            h = block(h,rot,c=c,use_jvp_attn=True)
            hs.append(h)
        tokens=[]
        for h in hs:
            logits = model.output_layer(h,c).float()
            lp = (30*torch.tanh(logits/30)).log_softmax(-1)
            tokens.append(lp.argmax(-1).numpy()[0])
    np.testing.assert_array_equal(tokens[-1], y)
    depth=np.full_like(y,12)
    permanent=np.ones_like(y,dtype=bool)
    for d in reversed(range(13)):
        permanent &= (tokens[d] == y)
        depth[permanent]=d
    return depth,lp.max(-1).values.exp().numpy()[0]


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['LM1B','OWT'])
    ds=p.parse_args().dataset
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    depths,probs=first_sequence(ds)
    with np.load(OUT/(ds+'_covariates.npz')) as ref:
        np.testing.assert_array_equal(depths,ref['commit'][0])
        np.testing.assert_array_equal(probs,ref['confidence'][0])
    print(ds,'native DIT first sequence depths and confidence bitwise exact',flush=True)
