"""Cached fixed-baseline residual probes; no model loading or new trajectories."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from depth_as_time import probe_time_calibration as C
from depth_as_time import conditional_residual as R
from depth_as_time.probe_self_horizon import file_hash,atomic_json,LAMBDAS


def load_record(record):
    if file_hash(record['path'])!=record['sha256']:raise ValueError('Cache hash mismatch')
    x=np.load(record['path'],mmap_mode='r')
    if list(x.shape)!=record['shape'] or not np.isfinite(x).all():raise ValueError('Bad cached feature')
    return x


def load(a):
    meta=json.loads(a.manifest.read_text())
    if a.kind=='elf':
        sources={};targets={}
        for row in meta['arrays']:
            if row['namespace'] not in ('source','target'):continue
            name=row['name'];value=load_record({**row,'path':str(a.manifest.parent/row['file'])})
            if row['namespace']=='source':sources[name.removeprefix('student/')]=value
            elif name.startswith(('single/','ensemble/')):targets[name]=value
        splits={k:np.asarray(v) for k,v in meta['split_sequence_ids'].items()};seed=59
    else:
        values={k:load_record(v) for k,v in meta['arrays'].items()}
        sources={k:v for k,v in values.items() if k=='answer' or k.startswith('layer_')}
        if a.kind=='diagonal':
            target_meta=json.loads(a.targets.read_text());targets={k:load_record(v) for k,v in target_meta['arrays'].items()}
            if (target_meta['seed'],target_meta['n'],target_meta['positions'])!=(meta['seed'],meta['n'],meta['positions']):raise ValueError('Target/source protocol mismatch')
        else:targets={k:v for k,v in values.items() if k.startswith('tau_')}
        seed=meta['seed'];splits=C.sequence_splits(meta['n'],seed)
    return sources,targets,splits,seed


def summaries(base,rows,groups):
    n=len(next(iter(base.values()))['per_sequence_sse']);weights=np.random.default_rng(20261211).multinomial(n,np.full(n,1/n),size=2000)
    result={}
    for group,keys in groups.items():
        vals=np.array([rows[k]['validation_r2']-base[k]['validation_r2'] for k in keys]);raw=[];relative=[];bands=[];rbands=[]
        for k in keys:
            b=np.asarray(base[k]['per_sequence_sse']);a=np.asarray(rows[k]['per_sequence_sse']);st=np.asarray(base[k]['per_sequence_sst'])
            raw.append(float((b-a).sum()/st.sum()));relative.append(float((b-a).sum()/max(b.sum(),1e-30)))
            bands.append(np.quantile(weights@(b-a)/(weights@st),[.025,.975]).tolist())
            rbands.append(np.quantile(weights@(b-a)/np.maximum(weights@b,1e-30),[.025,.975]).tolist())
        vr=vals/np.maximum([1-base[k]['validation_r2'] for k in keys],1e-12)
        result[group]={'targets':keys,'validation_delta_r2':vals.tolist(),'test_delta_r2':raw,'test_relative_residual_gain':relative,
            'delta_r2_sequence_bootstrap95':bands,'relative_gain_sequence_bootstrap95':rbands,
            'validation_selected_target':keys[int(vals.argmax())],'validation_selected_test_delta_r2':raw[int(vals.argmax())],
            'relative_validation_selected_target':keys[int(vr.argmax())],'relative_selected_test_gain':relative[int(vr.argmax())]}
    return result


def backend_fixture(algebra):
    rng=np.random.default_rng(19);b=rng.normal(size=(32,5,4));h=rng.normal(size=(32,5,2));splits=C.sequence_splits(32,12)
    y={'target':b[...,:2]+h};cpu=R.fit_baseline(b,y,splits,LAMBDAS);device=R.fit_baseline(b,y,splits,LAMBDAS,algebra)
    cr=R.fit_addition(cpu,h,y,splits,LAMBDAS);dr=R.fit_addition(device,h,y,splits,LAMBDAS)
    error=float(np.max(np.abs(cr['predictions']['target']-dr['predictions']['target'])))
    if error>1e-9:raise RuntimeError('Backend differs from CPU fixture')
    for x in (b,b@rng.normal(size=(4,3))):
        result=R.fit_addition(device,x,y,splits,LAMBDAS)
        if not result['projection']['numerical_zero'] or not np.array_equal(result['predictions']['target'],device['predictions']['target']):raise RuntimeError('In-span backend gate failed')
    weak=b[...,:2].copy();weak[...,1]*=1e-7;added=weak[...,1:]/1e-7
    weakbase=R.fit_baseline(weak,y,splits,LAMBDAS,algebra);weakresult=R.fit_addition(weakbase,added,y,splits,LAMBDAS)
    if not weakresult['projection']['numerical_zero']:raise RuntimeError('Weak in-span backend gate failed')
    return {'max_prediction_difference_cpu':error,'in_span_exact':True,'weak_direction_exact':True}


def validate_required_gate(name,result,baseline_fits,required):
    if name in required and (not result['projection']['numerical_zero'] or result['fits']!=baseline_fits):
        raise ValueError('Required in-span gate failed: '+name)


def run(a,algebra):
    start=time.monotonic();raw,target,splits,seed=load(a);rms={}
    def scaled(key):
        x,_=C.center_positions(raw[key],splits['train']);x=x.astype(np.float64)
        rms[key]=max(float(np.sqrt(np.square(x[splits['train']]).mean())),1e-12);return x/rms[key]
    answer=scaled('answer');h0=scaled('layer_0');b=answer if a.baseline=='answer' else np.concatenate([answer,h0],-1)
    targets={k:C.center_positions(v,splits['train'])[0] for k,v in target.items()}
    if a.kind=='elf':groups={kind:[f'{kind}/rank_{k}' for k in [0,8,16,24,32,40,48,56,63]] for kind in ['single','ensemble']}
    elif a.kind=='self':groups={'horizon':[f'tau_{j}' for j in range(8)]}
    else:groups={'diagonal':[f'query_{j}' for j in range(9)]}
    config={'manifest':str(a.manifest.resolve()),'manifest_sha256':file_hash(a.manifest),'targets_manifest_sha256':None if a.targets is None else file_hash(a.targets),
        'kind':a.kind,'baseline':a.baseline,'layers':a.layers,'lambda_grid':LAMBDAS,
        'source_hashes':{str(Path(p).resolve()):file_hash(p) for p in [__file__,R.__file__,C.__file__]}}
    if a.out.exists():
        report=json.loads(a.out.read_text())
        if report['config']!=config:raise ValueError('Resume configuration/source differs')
    else:
        report={'status':'fitting','config':config,'protocol':R.__doc__,
            'selection':'Validation per-target residual ridge including zero addition; baseline lambda fixed before any hidden augmentation. Horizon selection uses validation only.',
            'interpretation':'Held-out linear predictivity beyond a fixed baseline in its numerically resolved training span. Not population conditional independence or causal trajectory mediation.',
            'preprocessing':'Train-only position centering and RMS; projection train-only; no rescaling nearzero residuals.',
            'uncertainty':'Sequence bootstrap conditional on fitted probes/split and frozen test SST mean; not refit uncertainty.',
            'splits':{k:v.tolist() for k,v in splits.items()},'fixture':backend_fixture(algebra),'sources':{},'groups':groups}
    required={'duplicate_answer'}
    if a.baseline!='answer':required.update(['duplicate_h0','layer_0'])
    metadata=json.loads(a.manifest.read_text())
    if metadata.get('source_transform'):
        if not np.array_equal(raw['layer_12'],raw['answer']):raise ValueError('Normalized endpoint not bitwise answer')
        required.add('layer_12')
    baseline=R.fit_baseline(b,targets,splits,LAMBDAS,algebra)
    for name,result in report['sources'].items():validate_required_gate(name,result,baseline['fits'],required)
    report['required_zero_gates']=sorted(required)
    report['baseline']=baseline['fits'];report['baseline_spectrum']=baseline['projector'][1]
    mapping=np.arange(len(answer));rng=np.random.default_rng(seed+9181)
    for ids in splits.values():
        order=rng.permutation(ids);mapping[order]=np.roll(order,1)
    additions=['duplicate_answer','duplicate_h0']+[name for j in a.layers for name in [f'layer_{j}',f'shuffled_layer_{j}']]
    for name in additions:
        if name in report['sources']:continue
        if name=='duplicate_answer':x=answer
        elif name=='duplicate_h0':x=h0
        else:
            key=name.removeprefix('shuffled_');x=scaled(key)
            if name.startswith('shuffled_'):x=x[mapping]
        tick=time.monotonic();fitted=R.fit_addition(baseline,x,targets,splits,LAMBDAS)
        validate_required_gate(name,fitted,baseline['fits'],required)
        if name in required and any(not np.array_equal(fitted['predictions'][k],baseline['predictions'][k]) for k in targets):raise ValueError('In-span predictions changed')
        report['sources'][name]={'fits':fitted['fits'],'projection':fitted['projection'],
            'summary':summaries(baseline['fits'],fitted['fits'],groups),'seconds':time.monotonic()-tick}
        report['training_rms']=rms;report['seconds']=time.monotonic()-start
        atomic_json(a.out,report);print('fit',name,'seconds',time.monotonic()-tick,'zero',fitted['projection']['numerical_zero'],flush=True)
        del fitted,x
    report['status']='complete';report['seconds']=time.monotonic()-start;atomic_json(a.out,report)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--targets',type=Path);p.add_argument('--kind',choices=['self','diagonal','elf'],required=True);p.add_argument('--baseline',choices=['answer','answer_h0'],default='answer_h0');p.add_argument('--layers',type=lambda x:list(map(int,x.split(','))),default=list(range(13)));p.add_argument('--out',type=Path,required=True);p.add_argument('--cpu',action='store_true');a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.cpu:algebra=R.Algebra()
    else:
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU algebra requires Slurm')
        import torch
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;algebra=R.Algebra(torch)
    run(a,algebra)

if __name__=='__main__':main()
