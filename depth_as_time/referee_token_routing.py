"""Route late tokenwise MLPs by native commitment and compare equal-work controls."""
import argparse
from itertools import combinations
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from depth_as_time.collect_referee_control import OUT, load_model
from depth_as_time.referee_clock_intervention import head, quality
from depth_as_time.referee_paths import interval


class SelectiveMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp
        self.keep = None

    def forward(self, x):
        if self.keep is None:
            return self.mlp(x)
        if len(self.keep) == 0:
            return torch.zeros_like(x)
        updated = self.mlp(x[:, self.keep, :])
        result = updated.new_zeros(x.shape)
        result[:, self.keep, :] = updated
        return result


def unit_ranks(x):
    return np.argsort(np.argsort(x, kind='stable'), kind='stable') / len(x)


def location_features(seq):
    position = np.linspace(0.,1.,seq)
    return np.column_stack([position,position**2,np.log1p(np.arange(seq)),np.log1p(np.arange(seq)[::-1])])


def hidden_features(states,location):
    x6,x7,x8 = states
    mag = lambda x: x.square().mean(-1).sqrt()
    return np.column_stack([location,mag(x8),mag(x7-x6)/mag(x6).clamp_min(1e-8),
                            mag(x8-x7)/mag(x7).clamp_min(1e-8),F.cosine_similarity(x8-x7,x7-x6,dim=-1)])


def linear_fit(x, y):
    mean = x.mean(0)
    sd = x.std(0).clip(1e-5)
    x = (x - mean) / sd
    coef = np.linalg.solve(x.T @ x / len(x) + .01 * np.eye(x.shape[1]), x.T @ (y-y.mean()) / len(x))
    return np.stack([mean,sd,coef])


def predict(fit,features):
    mean,sd,coef=fit
    return ((features-mean)/sd)@coef


@torch.inference_mode()
def main(ds,save_fit_only=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model('FMLM-B-' + ds)
    late = model.blocks[8:]
    for block in late:
        block.mlp = SelectiveMLP(block.mlp)
    seq = model.config.model.length
    cond = F.silu(model.sigma_map(torch.zeros(1)) + model.sigma_map_prime(torch.ones(1)))
    location = location_features(seq)
    pairs = list(combinations(range(4), 2))
    empty = torch.empty(0, dtype=torch.long)

    def readout(h):
        raw = model.output_layer(h, cond).float()
        return 30 * torch.tanh(raw / 30)

    def sample(z, rng, policies=None, chosen=None):
        with torch.autocast('cpu', enabled=False):
            h = model.vocab_embed(z)
            rot = model.rotary_emb(h)
        states, tokens = [], []
        for j, block in enumerate(model.blocks[:8], 1):
            h = block(h, rot, c=cond, use_jvp_attn=True)
            if j >= 6:
                states.append(h[0].float())
                scores = readout(h)[0]
                tokens.append(scores.argmax(-1).numpy())
        top = scores.topk(2, dim=-1).values
        margin = (top[:,0] - top[:,1]).numpy()
        features=hidden_features(states,location)
        same = tokens[2] == tokens[1]
        streak = same.astype(float) + (same & (tokens[1] == tokens[0]))
        def tail(masks, intermediate=False):
            out = h
            ids = []
            for block,mask in zip(late,masks):
                block.mlp.keep = mask
                out = block(out,rot,c=cond,use_jvp_attn=True)
                if intermediate:ids.append(readout(out)[0].argmax(-1).numpy())
            return readout(out).log_softmax(-1),ids
        dense, future = tail([None]*4, True)
        if policies is None and not getattr(sample, 'validated', False):
            with torch.autocast('cpu', enabled=False):
                reference = head(model,z,0,1,12)
            torch.testing.assert_close(dense,reference,rtol=0,atol=0)
            sample.validated = True
        y = dense[0].argmax(-1).numpy()
        committed = np.all(np.stack([tokens[-1], *future]) == y, axis=0)
        def fixed(pair):
            return tail([empty if j in pair else None for j in range(4)])[0]
        if policies is None:
            skipped,_ = tail([empty]*4)
            return (features, committed, skipped[0].argmax(-1).numpy()==y,
                    [quality(dense, fixed(pair))[1] for pair in pairs])
        ranked = {'random':rng.random(seq), 'margin':margin, 'streak':streak+unit_ranks(margin),
                  'commitment_fit':predict(policies[0],features), 'damage_fit':predict(policies[1],features),
                  'position_fit':predict(policies[2],location), 'oracle_commitment':committed+unit_ranks(margin)}
        metrics = {'dense': quality(dense,dense)}
        ids = {'dense':y}
        def record(name, pred):
            metrics[name] = quality(dense,pred)
            ids[name] = pred[0].argmax(-1).numpy()
        record('fixed_blocks',fixed(chosen))
        for name,rank in ranked.items():
            keep = torch.from_numpy(np.sort(np.argsort(rank,kind='stable')[:seq//2]))
            record(name,tail([keep]*4)[0])
        return metrics,ids

    trials = (24,32) if ds=='LM1B' else (8,16)
    def inputs(seed,n):
        gen=torch.Generator().manual_seed(seed)
        for _ in range(n):
            yield torch.randn(1,seq,model.vocab_size,generator=gen)
    rng=np.random.default_rng(61442)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        cal=[]
        for z in inputs(61440,trials[0]):
            cal.append(sample(z,rng))
            if len(cal)%8 == 0:print(ds,'calibration',len(cal),flush=True)
        x,y,d=(np.concatenate([r[j] for r in cal]) for j in range(3))
        policies=[linear_fit(x,y),linear_fit(x,d),linear_fit(x[:,:4],y)]
        chosen=pairs[np.argmax(np.mean([r[3] for r in cal],axis=0))]
        if save_fit_only:
            previous=json.loads((OUT/f'{ds}_routing.json').read_text())
            assert [j+9 for j in chosen]==previous['omit_blocks_one_based']
            np.savez(OUT/f'{ds}_routing_fit.npz',commitment_fit=policies[0],damage_fit=policies[1],
                     position_fit=policies[2],fixed=chosen)
            return
        rows=[]; ids=[]
        for z in inputs(61441,trials[1]):
            metrics, tokens=sample(z,rng,policies,chosen)
            rows.append(metrics);ids.append(tokens)
            if len(rows)%8 == 0:print(ds,'evaluation',len(rows),flush=True)
    data={k:np.array([r[k] for r in rows]) for k in rows[0]}
    assert np.array_equal(data['dense'],np.broadcast_to([0,1],data['dense'].shape))
    summary={'n_cal':trials[0],'n_test':trials[1],'omit_blocks_one_based':[i+9 for i in chosen],
             'outcomes':{k:{'agreement':interval(a[:,1]),'kl':interval(a[:,0])} for k,a in data.items()}}
    for method in ['streak','commitment_fit','damage_fit','oracle_commitment']:
        summary[method+'_minus']={k:interval(data[method][:,1]-v[:,1]) for k,v in data.items()}
    np.savez_compressed(OUT/f'{ds}_routing_rows.npz',**data,**{'ids_'+k:np.stack([r[k] for r in ids]) for k in data})
    (OUT/f'{ds}_routing.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(ds,{k:round(v['agreement']['mean'],4) for k,v in summary['outcomes'].items()},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['LM1B','OWT'])
    parser.add_argument('--save-fit-only',action='store_true')
    args=parser.parse_args()
    main(args.dataset,args.save_fit_only)
