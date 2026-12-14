"""Original CPU forward kernel for the precision study, with native output-head taps."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

# Limit worker libraries that use CPU affinity rather than PyTorch's intra-op setting.
cpus = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, cpus[:2])
os.environ['OMP_NUM_THREADS'] = str(len(cpus[:2]))
os.environ['OMP_THREAD_LIMIT'] = str(len(cpus[:2]))
os.environ['GOMP_SPINCOUNT'] = '0'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from depth_as_time.packed_fmlm import _condition, _linear, _norm

OUT = Path(__file__).resolve().parent
COMPRESSION = OUT.parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def covariates(w, noise, heads=12, mlp_slots=range(12)):

    h = torch.einsum("blv,ve->ble", noise.float(), w["vocab_embed.embedding"])
    c = _condition(w, noise)
    phase = torch.outer(torch.arange(h.shape[1], device=h.device).float(), w["rotary_emb.inv_freq"])
    phase = torch.cat([phase, phase], -1)
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    def rotary(x):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-b, a], dim=-1) * sin
    if mlp_slots is None:
        mlp_slots = range(12) if "blocks.1.mlp.0.weight" in w else [0]*6 + [6] + [0]*5
    hidden = [h]
    with torch.autocast(h.device.type, dtype=torch.bfloat16):
        for i in range(12):
            base = f"blocks.{i}."
            mlp_slot = mlp_slots[i]
            mlp = f"blocks.{mlp_slot}.mlp."
            shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = w[base + "adaLN_modulation.value"].bfloat16().chunk(6)
            x = _norm(h, w[base + "norm1.weight"]) * (1 + scale) + shift
            qkv = _linear(w, base + "attn_qkv", x).reshape(*x.shape[:2], 3, heads, -1)
            q, k, v = (a.transpose(1, 2) for a in qkv.unbind(dim=2))
            scores = (rotary(q) / math.sqrt(q.shape[-1])) @ rotary(k).transpose(-1, -2)
            prob = (50 * torch.tanh(scores / 50)).softmax(-1)
            attended = (prob @ v).transpose(1, 2).reshape(*x.shape[:2], -1)
            h = h + gate * _linear(w, base + "attn_out", attended)
            x = _norm(h, w[base + "norm2.weight"]) * (1 + mlp_scale) + mlp_shift
            x = F.gelu(_linear(w, mlp + "0", x), approximate="tanh")
            h = h + mlp_gate * _linear(w, mlp + "2", x)

            hidden.append(h)
        shift, scale = _linear(w, "output_layer.adaLN_modulation", c).chunk(2, dim=-1)
        ids = []
        for h in hidden:
            x = _norm(h, w["output_layer.norm_final.weight"])
            logits = _linear(w, "output_layer.linear", x * (1 + scale[:, None]) + shift[:, None])
            logp = (30 * torch.tanh(logits.float() / 30)).log_softmax(-1)
            ids.append(logp.argmax(-1).numpy())
        conf = logp.max(-1).values.exp().numpy()
    layers = np.stack(ids)
    depth = np.max(np.where(layers[:-1] != layers[-1], np.arange(1,13)[:,None,None], 0), axis=0)
    return layers[-1], depth.astype(np.int8), conf


@torch.inference_mode()
def main(dataset):
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    torch.set_num_interop_threads(1)
    raw = COMPRESSION / 'precision_transfer' / dataset
    meta = json.loads((raw / 'results.json').read_text())
    with np.load(raw / 'tokens.npz') as tokens:
        target = tokens['teacher']
    path = Path('/ddn/scratch/nyu/awg4562/models/flm') / ('FMLM-B-'+dataset) / 'model.safetensors'
    assert digest(path) == meta['teacher_sha256']
    state = load_file(path)
    cond = _condition(state,torch.empty(1))
    with torch.autocast("cpu",dtype=torch.bfloat16):
        for i in range(12):
            k = f'blocks.{i}.adaLN_modulation'
            state[k+'.value'] = _linear(state,k,cond)[0].float()
    layers,probs = [],[]
    for seed in meta['seeds']:
        g = torch.Generator().manual_seed(seed)
        for j in range(meta['n_per_seed']):
            noise = torch.randn(1,target.shape[1],state['vocab_embed.embedding'].shape[0],generator=g)
            y,depth,confidence = covariates(state,noise)
            np.testing.assert_array_equal(y[0],target[len(layers)])
            layers.append(depth[0])
            probs.append(confidence[0])
            if (j+1)%4==0 and dataset=='OWT':
                print(dataset, seed, j+1, 'sequences matched', flush=True)
        print(dataset, seed, len(layers), 'sequences matched', flush=True)
    assert len(layers) == len(target)
    np.savez_compressed(OUT/(dataset+'_covariates.npz'),y=target,commit=np.stack(layers),confidence=np.stack(probs))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['LM1B','OWT'])
    dataset = p.parse_args().dataset
    with (OUT/('.'+dataset+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(dataset, 'is already running', flush=True)
        else:
            if (OUT/(dataset+'_covariates.npz')).exists():
                print(dataset, 'covariates already stored', flush=True)
            else:
                main(dataset)
