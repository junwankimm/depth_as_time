"""Same-input component interventions for matched CE and raw-MSE toy cells.

Primary sensitivity is output-vector squared error divided by analytic target
variance (same denominator for joint/product at each sigma). Token agreement
is secondary. Native-head MSE-progress and argmax transitions are independently
selected on calibration noise before any interventions; every slot is reported.
All endpoints are checked against one common uniform-physical-time exact flow.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def target_variance(codebook, vocab, sigma):
    probabilities = np.eye(vocab)[np.asarray(codebook)].mean(0)
    variance = float(np.mean(1-(probabilities**2).sum(-1)+vocab*sigma**2))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError('Target variance must be positive')
    return variance


def center_span_projector(codebook, vocab):
    centers=np.eye(vocab)[np.asarray(codebook)]
    projectors=[]
    for position in range(centers.shape[1]):
        centered=centers[:,position]-centers[:,position].mean(0)
        _,singular,vh=np.linalg.svd(centered,full_matrices=True)
        basis=vh[:int(np.sum(singular>1e-10))]
        projectors.append(basis.T@basis)
    return np.stack(projectors)


def endpoint_moments(samples, codebook, vocab, sigma):
    """Unbiased empirical trace covariance and finite-sample mean diagnostics.

    These are distributional fit checks, not a decomposition of continuous
    noise from mode errors. The exact-flow sample uses the same initial noise.
    """
    x=np.asarray(samples,dtype=np.float64)
    probabilities=np.eye(vocab)[np.asarray(codebook)].mean(0)
    if x.ndim!=3 or x.shape[1:]!=probabilities.shape or len(x)<2:
        raise ValueError('Need at least two samples with shape [N,L,V]')
    mean=x.mean(0)
    trace=((x-mean)**2).sum((0,2))/(len(x)-1)
    target=1-(probabilities**2).sum(-1)+vocab*sigma**2
    bias=((mean-probabilities)**2).sum(-1)
    # Center differences span all possible categorical mode variation.
    # Their orthogonal complement contains only isotropic Gaussian noise,
    # independent of latent mode assignments, without nearest-center selection.
    projected_trace=[]; projected_target=[]; dimensions=[]
    centers=np.eye(vocab)[np.asarray(codebook)]
    for position in range(x.shape[1]):
        centered=centers[:,position]-probabilities[position]
        _,singular,vh=np.linalg.svd(centered,full_matrices=True)
        rank=int(np.sum(singular>1e-10))
        basis=vh[rank:].T
        projection=(x[:,position]-mean[position])@basis
        projected_trace.append(float((projection**2).sum()/(len(x)-1)))
        dimensions.append(vocab-rank)
        projected_target.append(float((vocab-rank)*sigma**2))
    return {'sample_count':len(x),'empirical_mean':mean.tolist(),
            'analytic_mean':probabilities.tolist(),
            'empirical_trace_covariance_by_position':trace.tolist(),
            'analytic_trace_covariance_by_position':target.tolist(),
            'mean_trace_covariance':float(trace.mean()),
            'analytic_mean_trace_covariance':float(target.mean()),
            'trace_covariance_ratio':float(trace.mean()/target.mean()),
            'mode_orthogonal_dimension_by_position':dimensions,
            'mode_orthogonal_trace_by_position':projected_trace,
            'analytic_mode_orthogonal_trace_by_position':projected_target,
            'mode_orthogonal_trace_ratio':float(np.mean(projected_trace)/np.mean(projected_target)) if sigma>0 else None,
            'mode_orthogonal_note':'Projection orthogonal to the affine span of all centers removes categorical-mode variation exactly; remaining target covariance is sigma squared times projector',
            'mean_squared_mean_error':float(bias.mean()),
            'normalized_mean_squared_mean_error':float(bias.mean()/target.mean()),
            'normalized_mean_squared_mean_error_debiased':float((bias-trace/len(x)).mean()/target.mean()),
            'debiased_note':'Subtract empirical covariance trace/N; finite-sample estimate may be negative',
            'interpretation':'Trace loss can reflect mode or within-mode underdispersion; does not isolate Gaussian noise variance'}


def deformation_parts(per_sequence_mse, delta_sum):
    values=np.asarray(per_sequence_mse,dtype=np.float64)
    mean_delta=np.asarray(delta_sum,dtype=np.float64)/len(values)
    bias=float((mean_delta**2).sum(-1).mean())
    total=float(values.mean())
    centered=total-bias
    if centered < -1e-10*max(1.,total):
        raise ValueError('Mean shift energy exceeds total deformation')
    return {'total_mse':total,'mean_shift_mse':bias,'sample_varying_mse':max(0.,centered),
            'mean_shift_fraction':bias/total if total>0 else 0.,
            'note':'Population decomposition E||delta||² = ||E delta||² + E||delta-E delta||²; sample-varying orthogonal error is not automatically pure Gaussian transport'}


def mse_transition_slot(curve):
    values = np.asarray(curve, dtype=float)
    if values.ndim != 1 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('Need finite input and per-block MSE progress')
    return int(np.argmax(-np.diff(values)))


def sensitivity_contrast(rows, depth, transition, metric):
    if metric not in ('normalized_output_mse','token_agreement'):
        raise ValueError('Unknown contrast metric')
    if not 0<transition<depth-1:
        return {'available':False,'reason':'Two neighbors unavailable at boundary transition'}
    donors=[d for d in range(depth) if d not in (transition-1,transition,transition+1)]
    lookup={(r['recipient'],r['donor'],r['component']):np.asarray(r[metric])
            for r in rows if r['oracle_norm_matching']}
    gap={}
    for r in (transition-1,transition,transition+1):
        gap[r]=np.mean([lookup[r,d,'mlp']-lookup[r,d,'attention'] for d in donors],axis=0)
        if metric=='token_agreement': gap[r]=-gap[r]
    delta=gap[transition]-(gap[transition-1]+gap[transition+1])/2
    rng=np.random.default_rng(917)
    boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
    return {'available':True,'donors':donors,'per_sequence':delta.tolist(),'mean':float(delta.mean()),
            'sequence_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),
            'sign':'positive means more transition-local MLP than attention disruption'}


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dirs',type=Path,nargs='+',required=True)
    p.add_argument('--expected-cells',type=int,default=6)
    p.add_argument('--n-calibration',type=int,default=512)
    p.add_argument('--n-samples',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--ode-steps',type=int,default=400)
    p.add_argument('--seed',type=int,default=71)
    p.add_argument('--out',type=Path,required=True)
    return p.parse_args()


def run_cell(args,directory,metadata):
    import torch
    import toy
    import lens
    import probe_transition as intervention
    from smoothed_prior import SmoothedCategoricalPrior
    from train_matched_mse import integrate_endpoint,evaluation_times
    from probe_component_specificity import transition_slot
    tag=metadata['tag']
    cfg=argparse.Namespace(**metadata['args'])
    cfg.length=len(metadata['codebook'][0])
    vocab=16
    model=toy.make_dit(cfg,vocab,'fmlm')
    model.load_state_dict(torch.load(directory/(tag+'_fmlm.pt'),map_location='cuda',weights_only=True))
    model.eval()
    raw=metadata.get('readout')=='raw'
    sigma=float(metadata.get('sigma',0.))
    prior=SmoothedCategoricalPrior(metadata['codebook'],vocab,metadata['coupling'],sigma).torch('cuda')
    variance=target_variance(metadata['codebook'],vocab,sigma)
    span_projector=torch.as_tensor(center_span_projector(metadata['codebook'],vocab),device='cuda',dtype=torch.float64)
    depth=len(model.blocks)
    def ordinary(z):
        if not raw: return lens.model_logprobs(model,z,0.,1.).exp()
        zero=torch.zeros(len(z),device=z.device)
        return model(z,zero,zero+1).float()
    def views(z):
        hidden,c=lens.hidden_states(model,z,0.,1.)
        if raw: return [lens.readout_logits(model,h,c) for h in hidden]
        return [lens.readout(model,h,c).exp() for h in hidden]
    generator=torch.Generator(device='cuda').manual_seed(args.seed)
    calibration_mse=np.zeros(depth+1)
    calibration_agreement=np.zeros(depth+1)
    with torch.no_grad():
        for start,stop in intervention.batch_ranges(args.n_calibration,args.batch_size):
            z=torch.randn(stop-start,cfg.length,vocab,device='cuda',generator=generator)
            outputs=views(z); direct=ordinary(z)
            if not torch.equal(outputs[-1],direct): raise RuntimeError('Native final head mismatch')
            for i,value in enumerate(outputs):
                calibration_mse[i]+=(value-direct).square().sum(-1).sum().item()/variance
                calibration_agreement[i]+=(value.argmax(-1)==direct.argmax(-1)).sum().item()
    calibration_mse/=args.n_calibration*cfg.length
    calibration_agreement/=args.n_calibration*cfg.length
    selected={'mse_progress':mse_transition_slot(calibration_mse),'argmax':transition_slot(calibration_agreement)}
    print(f'{tag}: PREINTERVENTION transition slots {selected}',flush=True)
    rows=[{'recipient':r,'donor':d,'component':component,'oracle_norm_matching':oracle,
           '_span_delta_sum':np.zeros((cfg.length,vocab)), '_orthogonal_delta_sum':np.zeros((cfg.length,vocab)),
           'normalized_output_mse':[],'center_span_output_mse':[],'mode_orthogonal_output_mse':[],'token_agreement':[],'identity_max_error':0.,
           'max_recipient_input_difference':0.,'max_sequence_mean_update_norm_error':0.,'unmatchable_tokens':0}
          for r in range(depth) for d in range(depth) for component in ('attention','mlp') for oracle in (False,True)]
    endpoint_cache={'student':[],'exact_flow':[]}
    fit={'normalized_mse_to_exact':[],'token_agreement_exact':[],'sequence_agreement_exact':[]}
    grid=torch.as_tensor(evaluation_times(args.ode_steps),device='cuda',dtype=torch.float32)
    generator.manual_seed(args.seed+100000)
    with torch.no_grad():
        for start,stop in intervention.batch_ranges(args.n_samples,args.batch_size):
            z=torch.randn(stop-start,cfg.length,vocab,device='cuda',generator=generator)
            with ExitStack() as stack:
                captured={i:stack.enter_context(intervention.capture_block(model.blocks[i])) for i in range(depth)}
                reference=ordinary(z)
            reference_io={i:intervention._one_capture(c) for i,c in captured.items()}
            exact=integrate_endpoint(prior,z,grid)
            endpoint_cache['student'].append(reference.cpu().numpy())
            endpoint_cache['exact_flow'].append(exact.cpu().numpy())
            fit['normalized_mse_to_exact'].extend(((reference-exact).square().sum(-1).mean(-1)/variance).cpu().tolist())
            fit['token_agreement_exact'].extend((reference.argmax(-1)==exact.argmax(-1)).float().mean(-1).cpu().tolist())
            fit['sequence_agreement_exact'].extend((reference.argmax(-1)==exact.argmax(-1)).all(-1).float().cpu().tolist())
            for row in rows:
                r,d=row['recipient'],row['donor']
                original=reference_io[r]
                norm=(original['output'].float()-original['input'].float()).norm(dim=-1,keepdim=True)
                with intervention.substitute_block(model,r,d,row['component']) as replacement:
                    with ExitStack() as stack:
                        observed=None
                        if row['oracle_norm_matching']:
                            observed=stack.enter_context(intervention.oracle_norm_hook(replacement,norm,identity=r==d))
                        actual_capture=stack.enter_context(intervention.capture_block(replacement))
                        candidate=ordinary(z)
                actual=intervention._one_capture(actual_capture)
                raw_output=observed['raw_output'] if observed is not None else actual['output']
                diagnostic=intervention._residual_statistics(original,actual,raw_output)
                delta=candidate-reference
                # Tiny diagnostic only: avoid TF32 projection error without changing model inference.
                diagnostic_delta=delta.double()
                parallel=torch.einsum('blv,lvw->blw',diagnostic_delta,span_projector)
                perpendicular=diagnostic_delta-parallel
                span_mse=parallel.square().sum(-1).mean(-1)
                orthogonal_mse=perpendicular.square().sum(-1).mean(-1)
                error=delta.square().sum(-1).mean(-1)/variance
                if not torch.allclose(span_mse+orthogonal_mse,(error*variance).double(),atol=1e-10,rtol=4e-6):
                    raise RuntimeError('Endpoint intervention decomposition does not sum to total MSE')
                row['_span_delta_sum']+=parallel.sum(0).cpu().numpy()
                row['_orthogonal_delta_sum']+=perpendicular.sum(0).cpu().numpy()
                row['center_span_output_mse'].extend(span_mse.cpu().tolist())
                row['mode_orthogonal_output_mse'].extend(orthogonal_mse.cpu().tolist())
                if not torch.isfinite(error).all(): raise RuntimeError('Nonfinite normalized intervention MSE')
                row['normalized_output_mse'].extend(error.cpu().tolist())
                row['token_agreement'].extend((candidate.argmax(-1)==reference.argmax(-1)).float().mean(-1).cpu().tolist())
                row['max_recipient_input_difference']=max(row['max_recipient_input_difference'],max(diagnostic['max_abs_recipient_input_difference']))
                row['max_sequence_mean_update_norm_error']=max(row['max_sequence_mean_update_norm_error'],max(diagnostic['mean_absolute_update_norm_error']))
                row['unmatchable_tokens']+=sum(diagnostic['unmatchable_nonzero_target_tokens'])
                if r==d:
                    row['identity_max_error']=max(row['identity_max_error'],(candidate-reference).abs().max().item())
                    if not torch.equal(candidate,reference): raise RuntimeError('Nonexact self substitution')
            print(f'{tag}: sequences {stop}/{args.n_samples}',flush=True)
    for row in rows:
        row['center_span_deformation']=deformation_parts(row['center_span_output_mse'],row.pop('_span_delta_sum'))
        row['mode_orthogonal_deformation']=deformation_parts(row['mode_orthogonal_output_mse'],row.pop('_orthogonal_delta_sum'))
    endpoint_cache={k:np.concatenate(v) for k,v in endpoint_cache.items()}
    moments={k:endpoint_moments(v,metadata['codebook'],vocab,sigma) for k,v in endpoint_cache.items()}
    np.savez_compressed(args.out/(tag+'_endpoints.npz'),**endpoint_cache)
    all_slots=[]
    for recipient in range(depth):
        item={'recipient':recipient}
        for component in ('attention','mlp'):
            for oracle in (False,True):
                subset=[r for r in rows if r['recipient']==recipient and r['donor']!=recipient
                        and r['component']==component and r['oracle_norm_matching']==oracle]
                key=component+('_norm_matched' if oracle else '_raw')
                item[key+'_mse']=float(np.mean([r['normalized_output_mse'] for r in subset]))
                item[key+'_agreement']=float(np.mean([r['token_agreement'] for r in subset]))
        all_slots.append(item)
    result={'tag':tag,'checkpoint_dir':str(directory),'training_result':metadata,'readout':'raw' if raw else 'probability',
            'coupling':metadata['coupling'],'sigma':sigma,'normalization_variance':variance,
            'normalization_definition':'mean_position[1 - sum_vocab(marginal_probability**2) + V*sigma**2]',
            'calibration_mse_to_own_final':calibration_mse.tolist(),'calibration_agreement_to_own_final':calibration_agreement.tolist(),
            'transition_slots':selected,'transition_selection_before_interventions':True,
            'endpoint_moments':moments,'endpoint_cache':tag+'_endpoints.npz',
            'fit_per_sequence':fit,'fit_summary':{k:float(np.mean(v)) for k,v in fit.items()},
            'exact_flow_grid':'400 uniform physical-time Euler steps by default; sigma0 snaps only at final interval',
            'intervention_decomposition':'Unnormalized coordinate-summed per-token MSE: center_span_output_mse + mode_orthogonal_output_mse = normalized_output_mse * normalization_variance; orthogonal to affine center span removes mode variation',
            'all_slots':all_slots,'interventions':rows,'all_self_controls_exact':True,'native_final_max_error':0.,
            'contrasts':{name:{metric:sensitivity_contrast(rows,depth,slot,metric)
                               for metric in ('normalized_output_mse','token_agreement')} for name,slot in selected.items()},
            'limitations':['Interpret component comparisons only when endpoint fitting is adequate',
                           'Native intermediate heads are not calibrated semantic clocks',
                           'Bootstrap intervals condition on one checkpoint and fixed donors',
                           'Support geometry and dependence controls do not establish language exclusivity']}
    intervention.write_result(args.out/(tag+'.json'),result)
    return result


def main():
    args=parse_args()
    if not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('Matched component probe requires Slurm')
    if min(args.n_calibration,args.n_samples,args.batch_size,args.expected_cells,args.ode_steps)<=0:
        raise ValueError('Counts must be positive')
    if args.out.exists(): raise FileExistsError('Refusing to overwrite matched component probe')
    here=Path(__file__).resolve().parent
    sys.path[:0]=[str(here),str(here.parent)]
    import torch
    import probe_transition
    from experiment_resume import load_completed_cell
    if not torch.cuda.is_available(): raise RuntimeError('Matched component probe requires CUDA')
    cells=[]
    for directory in args.checkpoint_dirs:
        for marker in sorted(directory.glob('*.complete.json')):
            tag=marker.name.removesuffix('.complete.json')
            metadata=load_completed_cell(directory,tag)
            cells.append((directory,metadata))
    if len(cells)!=args.expected_cells or len({m['tag'] for _,m in cells})!=len(cells):
        raise ValueError(f'Expected {args.expected_cells} unique verified completed cells; found {len(cells)}')
    args.out.mkdir(parents=True)
    archive=args.out/'sources'; archive.mkdir()
    sources=[Path(__file__),here/'matched_prior.py',here/'smoothed_prior.py',here/'train_matched_mse.py',
             here/'probe_component_specificity.py',here/'experiment_resume.py',here/'toy.py',here.parent/'lens.py',
             here.parent/'probe_transition.py',here.parent.parent/'models/dit.py']
    hashes={}
    for source in sources:
        data=source.read_bytes(); (archive/source.name).write_bytes(data)
        hashes[str(source)]=hashlib.sha256(data).hexdigest()
    started=time.monotonic()
    summary={'job_id':os.environ['SLURM_JOB_ID'],'source_sha256':hashes,'torch_version':str(torch.__version__),
             'device':torch.cuda.get_device_name(),'args':{k:[str(p) for p in v] if k=='checkpoint_dirs' else str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'cells':[]}
    for directory,metadata in cells:
        result=run_cell(args,directory,metadata)
        summary['cells'].append({key:result[key] for key in ('tag','coupling','sigma','readout','fit_summary','endpoint_moments','transition_slots','all_slots','contrasts')})
    summary['seconds']=time.monotonic()-started
    probe_transition.write_result(args.out/'summary.json',summary)
    (args.out/'SUCCESS').write_text('All matched component and exact controls passed.\n')


if __name__=='__main__': main()
