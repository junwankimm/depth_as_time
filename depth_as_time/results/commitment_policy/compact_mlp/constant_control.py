"""Test whether private MLP input dependence beats a fitted constant at equal scaffold."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from depth_as_time.compact_commitment_mlp import (BASE, MODELS, OUT, capture, digest, endpoint, interval,
    load_candidates, load_native, task_condition, use_slot, write)


class Constant(nn.Module):
    def __init__(self,bias,shared=None):
        super().__init__()
        self.bias=nn.Parameter(bias)
        self.shared=shared

    def forward(self,x):
        value=self.bias.to(torch.bfloat16).expand_as(x)
        return value if self.shared is None else self.shared(x)+value


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    directory=OUT/ds
    fit=json.loads((directory/'fit.json').read_text())
    best=fit['chosen_before_endpoint']
    peak,donor=(6,5) if ds=='LM1B' else (4,3)
    slots=[peak,peak+1]
    source=load_native(MODELS/('FMLM-B-'+ds))
    models,sources=load_candidates(source,ds,peak,donor,slots=slots)
    c=task_condition(source)
    split=32 if ds=='LM1B' else 12
    means={};raw_params={}
    for slot in slots:
        m=models[slot]
        assert sources[str(slot)]['sha256']==fit['checkpoint_sources'][str(slot)]['sha256']
        widthfit=json.loads((directory/'width_fit.json').read_text())
        assert widthfit['fit_seed']==fit['fit_seed'] and widthfit['fit_sequences']==fit['fit_sequences']
        meanfile=directory/'width_control_means.npz'
        assert digest(meanfile)==widthfit['means_sha256']
        with np.load(meanfile) as cache:
            direct=torch.from_numpy(cache[f'{slot}_constant'])
            correction=torch.from_numpy(cache[f'{slot}_shared_offset'])
        means[slot]={'constant':Constant(direct),'shared_offset':Constant(correction,m.blocks[donor].mlp)}
        raw_params[slot]={}
        for name,sub in means[slot].items():
            with use_slot(m,slot,sub):
                raw_params[slot][name]=sum(p.numel() for p in m.parameters())
            assert raw_params[slot][name]==fit['raw_parameters'][str(slot)]['retied']+len(direct)
    with np.load(directory/'tokens.npz') as base:
        original=base['native'];solver=base['solver']
        fixed={f'{slot}_{arm}':base[f'{slot}_{arm}'] for slot in slots for arm in ('full','retied',best)}
    rng=torch.Generator().manual_seed(61453)
    rows={}
    for i in range(len(original)):
        z=torch.randn(1,source.config.model.length,source.vocab_size,generator=rng)
        start=source.vocab_embed(z);rot=source.rotary_emb(start)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            np.testing.assert_array_equal(endpoint(source,start,rot,c),original[i])
            for slot in slots:
                m=models[slot];h=start
                for b in m.blocks[:slot]:
                    h=b(h,rot,c=c,use_jvp_attn=True)
                if i==0 or i==split:
                    np.testing.assert_array_equal(endpoint(m,h,rot,c,slot),fixed[f'{slot}_full'][i])
                for name,sub in means[slot].items():
                    if i>=split and name=='shared_offset':
                        continue
                    with use_slot(m,slot,sub):
                        ids=endpoint(m,h,rot,c,slot)
                    rows.setdefault(f'{slot}_{name}',[]).append(ids)
        if (i+1)%16==0:
            print(ds,'constant evaluation',i+1,flush=True)
    rows={k:np.stack(v) for k,v in rows.items()}
    arrays={**fixed,**rows}
    np.savez_compressed(directory/'constant_tokens.npz',**rows)
    np.savez_compressed(directory/'constant_values.npz',**{f'{slot}_{k}':v.bias.detach().numpy() for slot,arms in means.items() for k,v in arms.items()})
    result={'raw_parameters':raw_params,'width64_reference':best,'source_sha256':digest(__file__),
            'protocol_sha256':digest(OUT/'CONSTANT_PROTOCOL.md'),'native_target_gate':'Every original token reproduced',
            'primary_tokens_sha256':digest(directory/'tokens.npz'),'constant_tokens_sha256':digest(directory/'constant_tokens.npz'),
            'constant_values_sha256':digest(directory/'constant_values.npz')}
    for label,(lo,hi) in {'screen':(0,split),'confirmation':(split,len(original)),'combined':(0,len(original))}.items():
        boot=np.random.default_rng(61883).integers(hi-lo,size=(4000,hi-lo))
        group={}
        for ref,truth in [('native',original),('solver',solver)]:
            scores={k:(v[lo:hi]==truth[lo:hi]).mean(1) for k,v in arrays.items() if len(v)>=hi}
            table={}
            for slot in slots:
                full=scores[f'{slot}_full'];retied=scores[f'{slot}_retied'];den=(full-retied)
                for arm in ['constant','shared_offset',best]:
                    key=f'{slot}_{arm}'
                    if key not in scores:continue
                    score=scores[key]
                    table[key]={
                        'agreement':interval(score,boot),'vs_full_pp':interval(100*(score-full),boot),
                        'width64_minus_this_pp':interval(100*(scores[f'{slot}_{best}']-score),boot),
                        'gain_over_retied_pp':interval(100*(score-retied),boot),
                        'fraction_restored':float((score-retied).mean()/den.mean()) if den.mean()!=0 else None}
            group[ref]=table
        result[label]=group
    write(directory/'constant.json',result)
    print(ds,'constant complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['LM1B','OWT'])
    main(p.parse_args().dataset)
