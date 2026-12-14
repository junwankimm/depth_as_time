"""Actual frozen ELF RMSNorm: fixed representative-depth residual instrument."""
import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from depth_as_time import conditional_residual as R, probe_time_calibration as C
from depth_as_time import probe_conditional_residual as P
from depth_as_time.probe_self_horizon import file_hash, atomic_json, LAMBDAS

ROOT=Path('depth_as_time/results/continuation_20261103')
MANIFEST=ROOT/'elf_ensemble_confirm_seed59.json.features/manifest.json'

def rms_reference(x,weight,eps):
    x=np.asarray(x,dtype=np.float64);weight=np.asarray(weight,dtype=np.float64)
    if eps<=0 or weight.shape!=(x.shape[-1],):raise ValueError('Invalid native RMSNorm geometry')
    return x/np.sqrt(np.square(x).mean(-1,keepdims=True)+eps)*weight

def prepare_designs(raw,normalized,splits):
    features={};rms={}
    for name,value in [('answer',raw['answer'])]+[(f'{kind}_{key}',values[key]) for kind,values in [('raw',raw),('rms',normalized)] for key in ['layer_0','layer_3','layer_12']]:
        x,_=C.center_positions(value,splits['train']);x=x.astype(np.float64)
        rms[name]=max(float(np.sqrt(np.square(x[splits['train']]).mean())),1e-12)
        features[name]=x/rms[name]
    baselines={f'answer_{kind}_h0':np.concatenate([features['answer'],features[f'{kind}_layer_0']],-1) for kind in ['raw','rms']}
    return {'features':features,'baselines':baselines,'training_rms':rms}

def transform_and_gate(raw,meta,torch):
    from depth_as_time.elf import elf_common as E
    checkpoint=Path(E.STUDENT)/'checkpoint_19017'
    student_meta=meta['checkpoints']['student']
    if Path(student_meta['path'])!=Path(E.STUDENT):raise ValueError('Different student checkpoint')
    for row in student_meta['files']:
        p=Path(E.STUDENT)/row['name']
        if p.stat().st_size!=row['bytes'] or p.stat().st_mtime_ns!=row['mtime_ns']:raise ValueError('Cached source file changed')
    model=E.load_elf(E.STUDENT);head=model.final_layer
    if any(p.dtype!=torch.float32 for p in head.parameters()):raise ValueError('Native head must use original FP32')
    positions=meta['positions'];length=model.cfg['max_length'];weight=head.norm_final.weight.detach().cpu().numpy();eps=head.norm_final.eps
    normalized={};errors={}
    with torch.no_grad(),torch.amp.autocast('cuda',enabled=False):
        for key in ['layer_0','layer_3','layer_12']:
            x=torch.from_numpy(np.array(raw[key],copy=True)).cuda();got=head.norm_final(x).cpu().numpy()
            expected=rms_reference(raw[key],weight,eps)
            error=float(np.max(np.abs(got-expected)));relative=float(np.linalg.norm(got-expected)/np.linalg.norm(expected))
            np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-6)
            normalized[key]=got;errors[key]={'max_abs':error,'relative_l2':relative}
        predictions=[]
        # Preserve original B2 x full1024 matmul shape. Other positions cannot
        # affect a tokenwise RMSNorm/linear head; only cached positions are read.
        for start in range(0,len(raw['answer']),2):
            hidden=torch.zeros((2,length,len(weight)),device='cuda',dtype=torch.float32)
            hidden[:,positions]=torch.from_numpy(np.array(raw['layer_12'][start:start+2],copy=True)).cuda()
            predictions.append(head(hidden)[:,positions].cpu().numpy())
        prediction=np.concatenate(predictions)
        np.testing.assert_array_equal(prediction,raw['answer'])
        # Independent full-dimensional affine arithmetic also checks head mapping.
        w=head.linear.weight.detach().cpu().double().numpy();bias=head.linear.bias.detach().cpu().double().numpy()
        independent=normalized['layer_12'].astype(np.float64)@w.T+bias
        affine_error=float(np.max(np.abs(independent-raw['answer'])))
        np.testing.assert_allclose(independent,raw['answer'],rtol=0,atol=1e-4)
    gate={'actual_fp32_head_cached_answer_bitwise_exact':True,'head_batch_shape':[2,length,len(weight)],'norm_eps':eps,
          'norm_weight':weight.tolist(),'formula_diagnostics':errors,'independent_affine_max_abs':affine_error,
          'checkpoint':str(checkpoint),'checkpoint_sha256':file_hash(checkpoint),'config_sha256':file_hash(Path(E.STUDENT)/'config.yml'),
          'transform':'Actual frozen EMA student final_layer.norm_final; FP32 per-token native RMSNorm before train-only centering/scaling.',
          'checkpoint_keys':'ema_params1 (same load_elf selection as original collection)'}
    del model,head,x,hidden;torch.cuda.empty_cache()
    return normalized,gate

def run(a,torch):
    if a.out.exists():raise FileExistsError(a.out)
    started=time.monotonic();meta=json.loads(MANIFEST.read_text())
    raw,targets,splits,seed=P.load(SimpleNamespace(manifest=MANIFEST,kind='elf'))
    raw={k:v for k,v in raw.items() if k in ['answer','layer_0','layer_3','layer_12']}
    normalized,gates=transform_and_gate(raw,meta,torch);algebra=R.Algebra(torch)
    gates['residual_backend']=P.backend_fixture(algebra)
    expected=ROOT/'conditional_residual_sources_v2/depth_as_time/conditional_residual.py'
    if file_hash(R.__file__)!=file_hash(expected):raise ValueError('Residualv2 implementation changed')
    report={'status':'gated','mode':a.mode,'manifest_sha256':file_hash(MANIFEST),'gates':gates,
            'splits':{k:v.tolist() for k,v in splits.items()},'grids':meta['grids'],'positions':meta['positions'],
            'source_hashes':{str(Path(p).resolve()):file_hash(p) for p in [__file__,R.__file__,P.__file__,C.__file__,Path(__file__).with_name('elf_common.py'),Path(__file__).parent/'elf_src/modules/layers.py']},
            'slurm_job_id':os.environ['SLURM_JOB_ID'],'torch':torch.__version__,
            'interpretation':'Fixed nonlinear native normalization followed by linear conditional predictivity; not causal replay or population conditional independence. No learned nonlinear capacity or layer search.',
            'selection':'Every cached query rank reported. Fixed baseline predictions; residualv2 train-only SVD projection and validation ridge/zero augmentation. No peak-selected inference.',
            'uncertainty':'Sequence bands conditional on 80/24/24 split, fitted probes and eight shared random teacher grids. Query rank is not common physical time.'}
    if a.mode=='smoke':
        report.update(status='complete',seconds=time.monotonic()-started);atomic_json(a.out,report);return
    design=prepare_designs(raw,normalized,splits);features=design['features']
    targets={k:C.center_positions(v,splits['train'])[0] for k,v in targets.items()}
    groups={kind:[f'{kind}/rank_{k}' for k in [0,8,16,24,32,40,48,56,63]] for kind in ['single','ensemble']}
    report.update(groups=groups,training_rms=design['training_rms'],baselines={})
    mapping=np.arange(len(raw['answer']));rng=np.random.default_rng(seed+9181)
    for ids in splits.values():
        order=rng.permutation(ids);mapping[order]=np.roll(order,1)
    report['shuffle_sequence_ids']={k:mapping[v].tolist() for k,v in splits.items()}
    prior_path=ROOT/'conditional_residual_elf59/answer_h0.json';prior=json.loads(prior_path.read_text())
    report['prior_raw_report_sha256']=file_hash(prior_path)
    for name,b in design['baselines'].items():
        baseline=R.fit_baseline(b,targets,splits,LAMBDAS,algebra)
        if name=='answer_raw_h0':
            for key in targets:
                np.testing.assert_allclose(baseline['fits'][key]['per_sequence_sse'],prior['baseline'][key]['per_sequence_sse'],rtol=1e-10,atol=1e-8)
        kind='raw' if name=='answer_raw_h0' else 'rms';alternate='rms' if kind=='raw' else 'raw'
        row={'baseline':baseline['fits'],'baseline_spectrum':baseline['projector'][1],'sources':{}}
        report['baselines'][name]=row
        additions={'duplicate_answer':features['answer'],'duplicate_h0':features[f'{kind}_layer_0']}
        for key in [f'{alternate}_layer_0','raw_layer_3','raw_layer_12','rms_layer_3','rms_layer_12']:
            additions[key]=features[key];additions['shuffled_'+key]=features[key][mapping]
        for key,x in additions.items():
            fitted=R.fit_addition(baseline,x,targets,splits,LAMBDAS)
            if key.startswith('duplicate_'):
                if not fitted['projection']['numerical_zero'] or fitted['fits']!=baseline['fits']:raise ValueError('Duplicate changed fixed baseline')
                for target in targets:np.testing.assert_array_equal(fitted['predictions'][target],baseline['predictions'][target])
            if name=='answer_raw_h0' and key in ['raw_layer_3','raw_layer_12']:
                for target in targets:
                    np.testing.assert_allclose(fitted['fits'][target]['per_sequence_sse'],prior['sources'][key.removeprefix('raw_')]['fits'][target]['per_sequence_sse'],rtol=1e-10,atol=1e-8)
            row['sources'][key]={'fits':fitted['fits'],'projection':fitted['projection'],'summary':P.summaries(baseline['fits'],fitted['fits'],groups)}
            report['seconds']=time.monotonic()-started;atomic_json(a.out,report)
            print('fit',name,key,'zero',fitted['projection']['numerical_zero'],flush=True)
    report.update(status='complete',seconds=time.monotonic()-started,original_raw_primary_reproduced=True);atomic_json(a.out,report)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['smoke','full'],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    import torch
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():run(a,torch)

if __name__=='__main__':main()
