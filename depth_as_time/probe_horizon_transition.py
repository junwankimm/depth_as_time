"""Prespecified native commitment prerequisite: D(z,0,1) versus D(z,0,.5).

Each interval denoiser is judged against its OWN final native argmax. Actual
flow-map-state argmax is a separate secondary instrument, not generated text.
No horizon search, compression training, or partial-task PPL is performed.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from depth_as_time.elf.probe_pipeline import commit_depth
from depth_as_time.probe_self_horizon import file_hash,atomic_json
from depth_as_time.probe_time_calibration import checkpoint_metadata


def interval_hidden(lens,model,z,end):
    return lens.hidden_states(model,z,0.,end)


def transition_summary(tokens,special_ids,bootstrap=5000):
    tokens=np.asarray(tokens);commit=commit_depth(tokens);valid=~np.isin(tokens[-1],special_ids)
    per_sequence=np.array([np.sum((commit==j)&valid,axis=1) for j in range(len(tokens))]).T
    counts=per_sequence.sum(0);n=len(commit)
    if counts.sum()==0:raise ValueError('No non-special final tokens')
    weights=np.random.default_rng(20261231).multinomial(n,np.full(n,1/n),size=bootstrap)
    resampled=weights@per_sequence;denom=resampled.sum(1)
    if np.any(denom==0):raise ValueError('Empty bootstrap population')
    peak=int(counts.argmax());unique=int(np.sum(counts==counts[peak]))==1
    winners=resampled.argmax(1);strict=(resampled==resampled.max(1,keepdims=True)).sum(1)==1
    return {'counts':counts.tolist(),'fractions':(counts/counts.sum()).tolist(),
        'count_percentiles95':np.quantile(resampled,[.025,.975],axis=0).T.tolist(),
        'fraction_percentiles95':np.quantile(resampled/denom[:,None],[.025,.975],axis=0).T.tolist(),
        'per_sequence_counts':per_sequence.tolist(),'valid_tokens':int(counts.sum()),
        'peak_depth':peak,'peak_slot':None if peak==0 else peak-1,'unique_peak':unique,
        'bootstrap_strict_winner_frequency':float(np.mean((winners==peak)&strict)),
        'bootstrap_winner_frequencies':[float(np.mean((winners==j)&strict)) for j in range(len(tokens))],
        'bootstrap_tie_frequency':float(np.mean(~strict)),
        'uncertainty':'5000 whole-sequence resamples, conditional on checkpoint and observed noise; ties count against a strict winner.'},commit


def shift_eligibility(full,short,known_slot):
    checks={'known_full_peak_replicated':bool(full['unique_peak'] and full['peak_depth']==known_slot+1),
        'short_peak_differs':bool(short['unique_peak'] and short['peak_depth']!=full['peak_depth']),
        'short_peak_bootstrap_winner_ge_0.95':short['bootstrap_strict_winner_frequency']>=.95}
    return {'eligible':all(checks.values()),'checks':checks,'known_full_slot':known_slot,
        'note':'Eligibility uses only the primary own-denoiser ruler; the state ruler cannot rescue a failed gate.'}


def run_model(a,name,torch):
    from depth_as_time import lens
    import transformers
    path=Path(lens.CKPT_DIR)/('FMLM-B-'+name.upper());model=lens.load_backbone(str(path)).eval().requires_grad_(False)
    if model.is_di4c or model.causal:raise ValueError('Only noncausal/non-Di4C released FMLMs supported')
    batch=8 if name=='lm1b' else 2;length=int(model.config.model.length);vocab=int(model.vocab_size)
    if a.n%batch:raise ValueError('Use complete original-shape batches')
    tokenizer_name={'bert-base-uncased':'google-bert/bert-base-uncased','gpt2':'openai-community/gpt2'}[str(model.config.data.tokenizer_name_or_path)]
    tokenizer=transformers.AutoTokenizer.from_pretrained(tokenizer_name,local_files_only=True);special=tokenizer.all_special_ids
    lut=lens.TimeLUT(vocab);times={end:float(lut.tau_to_t(np.float32(end))) for end in (1.,.5)}
    gates={'native_head_max_abs':0.,'same_input_embedding_max_abs':0.,'flow_map_formula_max_abs':0.}
    records={};conf={};generator=torch.Generator(device='cuda').manual_seed(20261231);start=time.monotonic()
    for begin in range(0,a.n,batch):
        z=torch.randn(batch,length,vocab,device='cuda',generator=generator);original_h0=None
        for end,label in [(1.,'full'),(.5,'half')]:
            hs,c=interval_hidden(lens,model,z,end)
            if original_h0 is None:original_h0=hs[0]
            else:gates['same_input_embedding_max_abs']=max(gates['same_input_embedding_max_abs'],float((hs[0]-original_h0).abs().max()))
            denoiser=[];state=[]
            for h in hs:
                lp=lens.readout(model,h,c);denoiser.append(lp.argmax(-1).cpu().numpy().astype(np.uint16))
                flowed=lens.fmlm_update(z,lp,0.,times[end],times[end],gamma=0.)
                state.append(flowed.argmax(-1).cpu().numpy().astype(np.uint16))
                del flowed
            ordinary=lens.model_logprobs(model,z,0.,end)
            gates['native_head_max_abs']=max(gates['native_head_max_abs'],float((ordinary-lp).abs().max()))
            if begin==0:
                mapped=lens.fmlm_update(z,ordinary,0.,times[end],times[end],gamma=0.)
                formula=(1-times[end])*z+times[end]*ordinary.exp()
                gates['flow_map_formula_max_abs']=max(gates['flow_map_formula_max_abs'],float((mapped-formula).abs().max()))
                del mapped,formula
            records.setdefault(label+'_denoiser',[]).append(np.stack(denoiser))
            records.setdefault(label+'_state',[]).append(np.stack(state))
            conf.setdefault(label,[]).append(lp.max(-1).values.exp().cpu().numpy())
            del hs,c,lp,ordinary
        if any(gates.values()):raise RuntimeError(f'Exact native gate failed: {gates}')
        del z,original_h0
        if begin%(batch*8)==0:print(name,begin+batch,'/',a.n,'seconds',time.monotonic()-start,flush=True)
    torch.cuda.synchronize();seconds=time.monotonic()-start
    arrays={key:np.concatenate(v,axis=1) for key,v in records.items()};summaries={}
    for key,arr in list(arrays.items()):
        summary,commit=transition_summary(arr,special);summaries[key]=summary;arrays[key+'_commit']=commit.astype(np.uint8)
    arrays.update({key+'_final_confidence':np.concatenate(v) for key,v in conf.items()})
    if a.reference:
        reference=np.load(a.reference/(name+'.npz'))
        for key in arrays:
            value=arrays[key];old=reference[key];axis=1 if value.ndim==3 else 0
            if not np.array_equal(np.take(value,np.arange(old.shape[axis]),axis=axis),old):raise ValueError('Smoke prefix differs')
        gates['smoke_prefix_bitwise']=True
    np.savez_compressed(a.out/(name+'.npz'),**arrays)
    result={'model':name,'n':a.n,'seed':20261231,'batch_size':batch,'length':length,'special_ids':special,
        'explicit_queries':[[0.,1.],[0.,.5]],'physical_end_times':{str(k):v for k,v in times.items()},
        'checkpoint':checkpoint_metadata(path),'gates':gates,'scientific_seconds':seconds,'rulers':summaries,
        'primary_eligibility':shift_eligibility(summaries['full_denoiser'],summaries['half_denoiser'],6 if name=='lm1b' else 4),
        'same_noise_final_query_agreement':{kind:float(np.mean(arrays['full_'+kind][-1]==arrays['half_'+kind][-1])) for kind in ['denoiser','state']},
        'array_sha256':file_hash(a.out/(name+'.npz')),'interpretation':__doc__}
    atomic_json(a.out/(name+'.json'),result);del model;torch.cuda.empty_cache();return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--n',type=int,default=256);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    if a.n<8 or a.n%8:p.error('Use at least8 sequences, multiple8')
    if a.out.exists():raise FileExistsError(a.out)
    import torch
    from depth_as_time import lens
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(parents=True);report={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'source_hashes':{str(Path(p).resolve()):file_hash(p) for p in [__file__,lens.__file__]},'models':{}}
    with torch.inference_mode():
        for name in ['lm1b','owt']:
            report['models'][name]=run_model(a,name,torch);atomic_json(a.out/'summary.json',report)
    report['status']='complete';atomic_json(a.out/'summary.json',report);(a.out/'SUCCESS').touch()

if __name__=='__main__':main()
