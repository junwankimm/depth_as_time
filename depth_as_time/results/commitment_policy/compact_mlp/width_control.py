"""Confirm the same private pruned-GELU width interaction on held-out solver and fresh native inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from depth_as_time.compact_commitment_mlp import (BASE,MODELS,OUT,CompactSlot,capture,digest,endpoint,export,
    fit_pruned,interval,load_candidates,load_export,load_native,task_condition,use_slot,write)


def summary(arr,slots):
    result={}
    for ref in ('native','solver'):
        if ref not in arr:continue
        truth=arr[ref]
        scores={k:(v==truth).mean(1) for k,v in arr.items() if k not in ('native','solver')}
        boot=np.random.default_rng(61886).integers(len(truth),size=(4000,len(truth)))
        table={k:interval(v,boot) for k,v in scores.items()}
        pairs={}
        for rival in slots[1:]:
            differences={}
            for width in [64,256]:
                delta=scores[f'{slots[0]}_{width}']-scores[f'{rival}_{width}']
                differences[width]=delta
                pairs[f'peak_minus_{rival}_{width}_pp']=interval(100*delta,boot)
            pairs[f'peak_minus_{rival}_width_interaction_pp']=interval(100*(differences[256]-differences[64]),boot)
        for slot in slots:
            a,b=scores[f'{slot}_64'],scores[f'{slot}_256']
            pairs[f'{slot}_256_minus_64_pp']=interval(100*(b-a),boot)
            if f'{slot}_full' in scores:
                f,t=scores[f'{slot}_full'],scores[f'{slot}_retied']
                for width,v in [(64,a),(256,b)]:
                    pairs[f'{slot}_{width}_minus_full_pp']=interval(100*(v-f),boot)
                    denom=(f-t)[boot].mean(1)
                    pairs[f'{slot}_{width}_fraction_restored']={'mean':float((v-t).mean()/(f-t).mean()),
                        'paired_sequence_ci95':np.quantile((v-t)[boot].mean(1)/denom,[.025,.975]).tolist() if (denom>0).all() else None}
        result[ref]={'agreements':table,'paired':pairs}
    return result


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    directory=OUT/ds
    previous=json.loads((directory/'fit.json').read_text())
    peak,donor=(6,5) if ds=='LM1B' else (4,3)
    slots=[peak,peak+1,0]
    loc=MODELS/('FMLM-B-'+ds)
    original=load_native(loc)
    config=json.loads((loc/'config.json').read_text())
    models,sources=load_candidates(original,ds,peak,donor,slots=slots)
    c=task_condition(original);dim=models[peak].blocks[peak].norm2.weight.numel()
    compact={};checks={};exports={};means={}
    for slot in slots:
        m=models[slot];shared=m.blocks[donor].mlp
        assert sources[str(slot)]['sha256']==previous['checkpoint_sources'][str(slot)]['sha256']
        cal=capture(m,slot,donor,previous['fit_seed'],previous['fit_sequences'])
        means[f'{slot}_constant']=cal['private'].mean(0).numpy()
        means[f'{slot}_shared_offset']=(cal['private']-cal['shared']).mean(0).numpy()
        prefix=f'blocks.{slot}.mlp.'
        source={prefix+k:v for k,v in m.blocks[slot].mlp.state_dict().items()}
        for width in [64,256]:
            new=CompactSlot(dim,width,'pruned_gelu',shared)
            w=fit_pruned(cal['activated'],source,slot,width)
            new.local.load_state_dict({k.removeprefix(prefix):v for k,v in w.items()})
            compact[slot,width]=new
            if width==256 and slot in slots[:2]:
                suffix='' if slot==peak else '_successor'
                path=directory/('compact256_pruned_gelu'+suffix+'.safetensors')
                with use_slot(m,slot,new):
                    desc=export(m,config,slot,donor,width,'pruned_gelu',path,sources[str(slot)]['sha256'])
                loaded,_=load_export(path)
                checks[slot]=loaded
                exports[str(slot)]={'path':path.name,'bytes':path.stat().st_size,'sha256':digest(path),'parameters':desc['parameters']}
                print(ds,'exported',path.name,flush=True)
        del cal
    np.savez_compressed(directory/'width_control_means.npz',**means)
    write(directory/'width_fit.json',{'exports':exports,'fit_seed':previous['fit_seed'],'fit_sequences':previous['fit_sequences'],
        'means_sha256':digest(directory/'width_control_means.npz'),'trained_sources':sources,'protocol_sha256':digest(OUT/'WIDTH_PROTOCOL.md'),
        'source_sha256':digest(__file__)})
    with np.load(directory/'tokens.npz') as primary:
        native=primary['native'];solver=primary['solver']
        archived={f'{slot}_{k}':primary[f'{slot}_{k}'] for slot in slots for k in ['full','retied','pruned_gelu_64']}
        for slot in slots[:2]:archived[f'{slot}_pruned_gelu_256']=primary[f'{slot}_pruned_gelu_256']
    split=32 if ds=='LM1B' else 12
    reps=[('confirmation',61453,split,len(native)),('fresh',61885,0,32 if ds=='LM1B' else 12)]
    output={}
    for tag,seed,begin,n in reps:
        rng=torch.Generator().manual_seed(seed);rows={}
        for idx in range(n):
            z=torch.randn(1,original.config.model.length,original.vocab_size,generator=rng)
            if idx<begin and idx!=0:continue
            start=original.vocab_embed(z);rot=original.rotary_emb(start)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                y=endpoint(original,start,rot,c)
                if tag=='confirmation':np.testing.assert_array_equal(y,native[idx])
                if idx>=begin:rows.setdefault('native',[]).append(y)
                for slot in slots:
                    model=models[slot];state=start
                    for block in model.blocks[:slot]:state=block(state,rot,c=c,use_jvp_attn=True)
                    for width in [64,256]:
                        with use_slot(model,slot,compact[slot,width]):
                            pred=endpoint(model,state,rot,c,slot)
                        if idx==0 and width==256 and slot in checks:
                            np.testing.assert_array_equal(pred,endpoint(checks[slot],start,rot,c))
                        if tag=='confirmation' and idx==0 and f'{slot}_pruned_gelu_{width}' in archived:
                            np.testing.assert_array_equal(pred,archived[f'{slot}_pruned_gelu_{width}'][0])
                        if idx>=begin:rows.setdefault(f'{slot}_{width}',[]).append(pred)
            if (idx+1-begin)%8==0 and idx>=begin:print(ds,tag,idx+1-begin,'/',n-begin,flush=True)
        arrays={k:np.stack(v) for k,v in rows.items()}
        if tag=='confirmation':
            arrays['solver']=solver[begin:n]
            for slot in slots:
                for k in ('full','retied'):arrays[f'{slot}_{k}']=archived[f'{slot}_{k}'][begin:n]
        np.savez_compressed(directory/f'width_{tag}_tokens.npz',**arrays)
        output[tag]={'seed':seed,'begin':begin,'end':n,'results':summary(arrays,slots),
                     'arrays_sha256':digest(directory/f'width_{tag}_tokens.npz')}
        write(directory/'width_results.json',output)
    print(ds,'width control complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['LM1B','OWT'])
    main(p.parse_args().dataset)
