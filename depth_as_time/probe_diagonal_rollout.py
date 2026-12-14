"""Small same-checkpoint diagonal ODE coupling/stability pilot; no ridge fitting."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from depth_as_time.probe_time_calibration import checkpoint_metadata


def euler_update(x, denoiser, start, end, eps=1e-5):
    return x+(end-start)*(denoiser-x)/(1-start+eps)


def query_hidden(lens, model, x, tau, diagonal):
    return lens.hidden_states(model,x,tau,tau) if diagonal else lens.hidden_states(model,x,tau)


def ruler_distances(coarse, fine):
    x,y=np.asarray(coarse,dtype=np.float64),np.asarray(fine,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=4 or x.shape[0]!=8 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected eight matched finite query x sequence x position x feature tensors')
    distance=np.array([[np.square(a-b).mean() for b in y] for a in x])
    perseq=np.array([[np.square(a-b).mean((1,2)) for b in y] for a in x])
    within=np.array([[np.square(a-b).mean() for b in y] for a in y])
    adjacent=np.array([min(within[j,k] for k in [j-1,j+1] if 0<=k<8) for j in range(8)])
    matching=distance.argmin(1)
    ratio=float(np.diag(distance)[1:].mean()/max(adjacent[1:].mean(),1e-12))
    return {'cross_query_mse':distance.tolist(),'per_sequence_cross_query_mse':perseq.tolist(),
            'fine_grid_query_mse':within.tolist(),'best_matching_fine_query_indices':matching.tolist(),
            'nonzero_query_matching_fraction':float(np.mean(matching[1:]==np.arange(1,8))),
            'mean_same_time_mse':float(np.diag(distance)[1:].mean()),
            'mean_nearest_adjacent_fine_query_mse':float(adjacent[1:].mean()),
            'same_time_mse_by_query':np.diag(distance).tolist(),
            'nearest_adjacent_fine_query_mse_by_query':adjacent.tolist(),
            'same_time_drift_to_adjacent_separation_by_query':(np.diag(distance)/np.maximum(adjacent,1e-12)).tolist(),
            'same_time_drift_to_adjacent_separation_ratio':ratio,
            'note':'Tau0 excluded from scalar summaries; direct descriptive geometry, not learned clock recovery.'}


def verify_repeat_arrays(hidden, tokens, directory, families, step):
    with np.load(Path(directory)/'endpoint_tokens.npz') as saved:
        for family in families:
            label=f'{family}_{step}'
            old_hidden=np.load(Path(directory)/(label+'_query_hidden.npy'),mmap_mode='r')
            if not np.array_equal(hidden[label],old_hidden) or not np.array_equal(tokens[label],saved[label]):
                raise RuntimeError('Repeated query-hidden/token arrays differ from frozen reference')
    return True


def physical_union_grid(n, canonical_physical, inverse):
    canonical=np.asarray(canonical_physical,dtype=np.float32)
    if canonical.shape!=(8,) or canonical[0]!=0 or np.any(np.diff(canonical)<=0) or canonical[-1]>=1:
        raise ValueError('Expected eight increasing canonical query nodes starting at zero')
    physical=np.unique(np.concatenate([np.linspace(0,1,n+1,dtype=np.float32),canonical]))
    indices=np.searchsorted(physical,canonical)
    tau=np.clip(inverse(physical),0,1).astype(np.float32)
    expected=np.arange(8,dtype=np.float32)/8
    pin_error=float(np.max(np.abs(tau[indices]-expected)))
    if pin_error>1e-4:raise ValueError('Canonical query times are not consistent with LUT inverse')
    tau[indices]=expected
    tau[0]=0.;tau[-1]=1.
    if not np.isfinite(tau).all() or np.any(np.diff(tau)<0):raise ValueError('Conditioning grid is not finite/monotone')
    return {'physical_t':physical,'tau':tau,'query_indices':indices,'actual_steps':len(physical)-1,
            'canonical_tau_pinning_max_abs':pin_error}


def convergence_gate(agreement, jsd, ruler):
    checks={'endpoint_agreement_ge_0.95':agreement>=.95,
            'endpoint_jsd_le_0.025':jsd<=.025,
            'centered_drift_ratio_le_0.25':ruler['same_time_drift_to_adjacent_separation_ratio']<=.25,
            'all_seven_nonzero_times_match':ruler['nonzero_query_matching_fraction']==1.}
    return {'pass':all(checks.values()),'checks':checks,
            'note':'Predeclared numerical planning criteria; not statistical clock evidence.'}


def array_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def summarize(x):
    x=np.asarray(x,dtype=np.float64)
    weights=np.random.default_rng(20261211).multinomial(len(x),np.full(len(x),1/len(x)),size=2000)
    return {'mean':float(x.mean()),'sequence_resampling_percentiles95':np.quantile(weights@x/len(x),[.025,.975]).tolist(),
            'per_sequence':x.tolist()}


def endpoint_metrics(p,q,torch):
    midpoint=torch.logaddexp(p,q)-math.log(2)
    js=.5*((p.exp()*(p-midpoint)).sum(-1)+(q.exp()*(q-midpoint)).sum(-1))
    kl=(p.exp()*(p-q)).sum(-1)
    return {'agreement':(p.argmax(-1)==q.argmax(-1)).float().mean(-1).cpu().numpy(),
            'jsd':js.mean(-1).cpu().numpy(),'kl_reference_to_candidate':kl.mean(-1).cpu().numpy()}


def run_model(a,name,torch):
    from depth_as_time import lens
    directory=a.out/name;directory.mkdir(parents=True,exist_ok=False)
    original_path=Path(lens.CKPT_DIR)/('FLM-B-'+name.upper())
    student_path=Path(lens.CKPT_DIR)/('FMLM-B-'+name.upper())
    teacher=(lens.load_backbone(str(original_path)).eval().requires_grad_(False) if 'original_flm' in a.families else None)
    student=lens.load_backbone(str(student_path)).eval().requires_grad_(False)
    if any(m.is_di4c or m.causal for m in [teacher,student] if m is not None):raise ValueError('Noncausal/nonDi4C only')
    length=int(student.config.model.length);vocab=int(student.vocab_size)
    if teacher is not None and (int(teacher.config.model.length),int(teacher.vocab_size))!=(length,vocab):raise ValueError('Model dimensions differ')
    positions=np.linspace(0,length-1,64,dtype=int).tolist()
    cache=a.cache/name/'n128/features'
    manifest=json.loads((cache/'manifest.json').read_text())
    if manifest['seed']!=a.seed or manifest['positions']!=positions or manifest['batch_size']!=2:raise ValueError('Cached noise/position protocol differs')
    cached={key:np.load(cache/(key+'.npy'),mmap_mode='r') for key in ['answer','layer_0','tau_0']}
    lut=lens.TimeLUT(vocab)
    if a.grid=='canonical_tau':
        schedules={k:torch.linspace(0,1,k+1,device='cuda') for k in a.steps}
        physical={k:lut.tau_to_t(t) for k,t in schedules.items()}
        selected={k:list(range(0,k,k//8))+[k-1] for k in a.steps}
        pinning={k:0. for k in a.steps}
    else:
        canonical=lut.tau_to_t(np.arange(8,dtype=np.float32)/8).astype(np.float32)
        canonical[0]=0.
        grids={k:physical_union_grid(k,canonical,lut.t_to_tau) for k in a.steps}
        schedules={k:torch.tensor(g['tau'],device='cuda') for k,g in grids.items()}
        physical={k:torch.tensor(g['physical_t'],device='cuda') for k,g in grids.items()}
        selected={k:g['query_indices'].tolist()+[g['actual_steps']-1] for k,g in grids.items()}
        pinning={k:g['canonical_tau_pinning_max_abs'] for k,g in grids.items()}
    hidden={f'{family}_{k}':np.lib.format.open_memmap(directory/f'{family}_{k}_query_hidden.npy',mode='w+',dtype=np.float32,shape=(9,16,64,768))
            for family in a.families for k in a.steps}
    perseq={};tokens={};gates={'cached_answer_max_abs':0.,'cached_h0_max_abs':0.,'native_wrapper_max_abs':0.,'cached_tau0_diagonal_max_abs':0.}
    def push(key,metrics):
        for metric,values in metrics.items():perseq.setdefault(key+'/'+metric,[]).append(values)
    generator=torch.Generator(device='cuda').manual_seed(a.seed)
    started=time.monotonic()
    for begin in range(0,16,2):
        z=torch.randn(2,length,vocab,device='cuda',generator=generator)
        hs,c=lens.hidden_states(student,z,0.,1.)
        answer=student.output_layer.norm_final(hs[-1]).float()[:,positions].cpu().numpy()
        h0=hs[0][:,positions].float().cpu().numpy()
        for key,array,ref in [('cached_answer_max_abs',answer,cached['answer']),('cached_h0_max_abs',h0,cached['layer_0'])]:
            gates[key]=max(gates[key],float(np.max(np.abs(array-ref[begin:begin+2]))))
        one=lens.readout(student,hs[-1],c);del hs,c
        if begin==0:
            native=lens.model_logprobs(student,z,0.,1.)
            gates['native_wrapper_max_abs']=max(gates['native_wrapper_max_abs'],float((native-one).abs().max()))
            del native
        outputs={}
        for family,model,diagonal in [('original_flm',teacher,False),('self_diagonal',student,True)]:
            if family not in a.families:continue
            for steps in a.steps:
                label=f'{family}_{steps}';x=z.clone()
                actual_steps=len(schedules[steps])-1
                for j in range(actual_steps):
                    tau=schedules[steps][j]
                    hs,c=query_hidden(lens,model,x,tau,diagonal)
                    logp=lens.readout(model,hs[-1],c)
                    if j in selected[steps]:
                        h=model.output_layer.norm_final(hs[-1]).float()
                        saved_hidden=h[:,positions].cpu().numpy()
                        hidden[label][selected[steps].index(j),begin:begin+2]=saved_hidden
                        if diagonal and j==0:
                            gates['cached_tau0_diagonal_max_abs']=max(gates['cached_tau0_diagonal_max_abs'],float(np.max(np.abs(saved_hidden-cached['tau_0'][begin:begin+2]))))
                    if begin==0 and j in (0,actual_steps//2,actual_steps-1):
                        native=(lens.model_logprobs(model,x,tau,tau) if diagonal else lens.model_logprobs(model,x,tau))
                        gates['native_wrapper_max_abs']=max(gates['native_wrapper_max_abs'],float((native-logp).abs().max()))
                        del native
                    if j<actual_steps-1:
                        x=euler_update(x,logp.exp(),physical[steps][j],physical[steps][j+1])
                    del hs,c
                outputs[label]=logp
                push('one_step_vs_'+label,endpoint_metrics(one,logp,torch))
                tokens.setdefault(label,[]).append(logp.argmax(-1).cpu().numpy())
                del x
        for family in a.families:
            for coarse,fine in zip(a.steps[:-1],a.steps[1:]):
                push(f'{family}_{coarse}_vs_{fine}',endpoint_metrics(outputs[f'{family}_{coarse}'],outputs[f'{family}_{fine}'],torch))
        for steps in (a.steps if len(a.families)==2 else []):
            push(f'original_flm_vs_self_diagonal_{steps}',endpoint_metrics(outputs[f'original_flm_{steps}'],outputs[f'self_diagonal_{steps}'],torch))
        tokens.setdefault('one_step',[]).append(one.argmax(-1).cpu().numpy())
        if any(value!=0 for value in gates.values()):raise RuntimeError(f'Exact gate failed: {gates}')
        del z,one,outputs
        print(name,'completed sequences',begin+2,'seconds',time.monotonic()-started,flush=True)
    torch.cuda.synchronize()
    for h in hidden.values():h.flush()
    arrays={key:np.concatenate(values) for key,values in perseq.items()}
    token_arrays={key:np.concatenate(values) for key,values in tokens.items()}
    np.savez(directory/'per_sequence.npz',**arrays)
    np.savez(directory/'endpoint_tokens.npz',**token_arrays)
    metrics={key:summarize(values) for key,values in arrays.items()}
    contrasts={}
    for steps in (a.steps if len(a.families)==2 else []):
        for metric in ['agreement','jsd','kl_reference_to_candidate']:
            contrasts[f'self_diagonal_minus_original_flm_{steps}/{metric}']=summarize(
                arrays[f'one_step_vs_self_diagonal_{steps}/{metric}']-arrays[f'one_step_vs_original_flm_{steps}/{metric}'])
    ruler={};convergence={}
    for family in a.families:
        ruler[family]={};convergence[family]={}
        for coarse_k,fine_k in zip(a.steps[:-1],a.steps[1:]):
            coarse,fine=np.array(hidden[f'{family}_{coarse_k}'][:8]),np.array(hidden[f'{family}_{fine_k}'][:8])
            pair=f'{coarse_k}_vs_{fine_k}'
            ruler[family][pair]={'raw':ruler_distances(coarse,fine),
                'position_centered':ruler_distances(coarse-coarse.mean(1,keepdims=True),fine-fine.mean(1,keepdims=True))}
            convergence[family][pair]=convergence_gate(metrics[f'{family}_{pair}/agreement']['mean'],
                metrics[f'{family}_{pair}/jsd']['mean'],ruler[family][pair]['position_centered'])
    if a.reference64 is not None:
        gates['repeated64_query_hidden_and_tokens_bitwise']=verify_repeat_arrays(hidden,token_arrays,a.reference64/name,a.families,64)
    if a.reference_output is not None:
        gates['repeated_grid_query_hidden_and_tokens_bitwise']=verify_repeat_arrays(hidden,token_arrays,a.reference_output/name,a.families,a.reference_step)
    result={'model':name,'families':a.families,'grid_kind':a.grid,'n':16,'seed':a.seed,'batch_size':2,'length':length,'positions':positions,
        'checkpoints':{'original_flm':checkpoint_metadata(original_path),'self_diagonal':checkpoint_metadata(student_path)},
        'exact_gates':gates,'metrics':metrics,'paired_contrasts':contrasts,'ruler':ruler,'convergence':convergence,
        'reference64':None if a.reference64 is None else str(a.reference64),
        'repeat_reference':None if a.reference_output is None else {'path':str(a.reference_output),'nominal_step':a.reference_step},
        'schedule':{str(k):{'nominal_steps':k,'actual_steps':len(schedules[k])-1,
            'canonical_tau_pinning_max_abs':pinning[k],
            'float32_tau_unique_count':len(torch.unique(schedules[k])),
            'float32_tau_one_count':int((schedules[k]==1).sum()),
            'tau':schedules[k].tolist(),'physical_t':physical[k].tolist(),
            'selected_query_indices':selected[k],'selected_query_tau':[float(schedules[k][i]) for i in selected[k]]} for k in a.steps},
        'seconds':time.monotonic()-started,'endpoint_tokens_sha256':{key:array_hash(x) for key,x in token_arrays.items()},
        'query_hidden_sha256':{key:array_hash(x) for key,x in hidden.items()},
        'source_cache_manifest':str(cache/'manifest.json'),'source_cache_manifest_sha256':hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest(),
        'interpretation':'Same-noise endpoint coupling and numerical ruler stability. Eight aligned times0:.125:.875; ninth last query differs between grids. Grid convention is explicit in grid_kind; canonical query nodes are exactly shared, and actual NFEs are reported. No learned probe or text-quality claim.'}
    (directory/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    del teacher,student,hidden
    torch.cuda.empty_cache()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261211)
    p.add_argument('--models',nargs='+',choices=['lm1b','owt'],default=['lm1b','owt'])
    p.add_argument('--steps',type=lambda s:list(map(int,s.split(','))),default=[32,64])
    p.add_argument('--reference64',type=Path)
    p.add_argument('--families',nargs='+',choices=['original_flm','self_diagonal'],default=['original_flm','self_diagonal'])
    p.add_argument('--reference-output',type=Path)
    p.add_argument('--reference-step',type=int,default=256)
    p.add_argument('--grid',choices=['canonical_tau','physical_union'],default='canonical_tau')
    a=p.parse_args()
    if len(set(a.families))!=len(a.families):p.error('Duplicate model families')
    if a.reference_output is not None and a.reference_step not in a.steps:p.error('Repeated reference step must be collected')
    if a.steps!=sorted(set(a.steps)) or len(a.steps)<2 or any(k<16 or k%8 for k in a.steps):p.error('Use sorted unique grid sizes divisible by8, each at least16')
    if a.reference64 is not None and (64 not in a.steps or a.grid!='canonical_tau'):p.error('Reference64 gate requires canonical64-step rerun')
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    if a.out.exists():raise FileExistsError(a.out)
    import torch
    from depth_as_time import lens
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(parents=True)
    started=time.monotonic()
    result={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'torch':torch.__version__,
            'source_hashes':{str(Path(f).resolve()):hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [__file__,lens.__file__]},
            'protocol':__doc__,'models':{}}
    with torch.inference_mode():
        for name in a.models:
            result['models'][name]=run_model(a,name,torch)
            (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    result['status']='complete';result['seconds']=time.monotonic()-started
    (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (a.out/'SUCCESS').touch()

if __name__=='__main__':main()
