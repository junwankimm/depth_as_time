"""Calibrated same-FMLM query-horizon representation; not teacher trajectory replay.

Fixed nine explicit (0,tau) queries. Nested answer+h0 controls, train-only
preprocessing, float64 ridge, sequence-disjoint selection and endpoint exclusion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from depth_as_time import probe_time_calibration as C

TAUS = np.linspace(0.,1.,9).tolist()
LAMBDAS = [.0001,.001,.01,.1,1.,10.]


def nested_sources(raw, splits, seed):
    rng=np.random.default_rng(seed+9181)
    mapping=np.arange(len(raw['answer']))
    for ids in splits.values():
        order=rng.permutation(ids)
        if len(order)<2: raise ValueError('Each split needs two sequences')
        mapping[order]=np.roll(order,1)
    rms={}
    def scale(name):
        x,_=C.center_positions(raw[name],splits['train'])
        rms[name]=max(float(np.sqrt(np.square(x[splits['train']],dtype=np.float64).mean())),1e-12)
        return x/rms[name]
    answer,h0=scale('answer'),scale('layer_0')
    baseline=np.concatenate([answer,h0],axis=-1)
    result={'baseline':baseline}
    for name in sorted((n for n in raw if n.startswith('layer_')),key=lambda n:int(n.split('_')[1])):
        hidden=scale(name)
        result[name]=np.concatenate([baseline,hidden],axis=-1)
        result['shuffled_'+name]=np.concatenate([baseline,hidden[mapping]],axis=-1)
    return result,{'training_rms':rms,'shuffle_sequence_ids':mapping.tolist(),
                   'baseline':'answer+h0; same-position linear input control, not all-context conditioning',
                   'scaling':'train-only per-position mean then one train RMS per block'}


def conditional_summary(baseline, augmented, shuffled, bootstrap=1000):
    names=[f'tau_{i}' for i in range(9)]
    val=np.array([augmented[t]['validation_r2']-baseline[t]['validation_r2'] for t in names])
    test=np.array([augmented[t]['r2']-baseline[t]['r2'] for t in names])
    null=np.array([augmented[t]['r2']-shuffled[t]['r2'] for t in names])
    selected=int(np.argmax(val[:8]))
    n=len(baseline[names[0]]['per_sequence_sse'])
    weights=np.random.default_rng(20261211).multinomial(n,np.full(n,1/n),size=bootstrap)
    ranges=[];null_ranges=[]
    for t in names:
        denom=weights@np.asarray(baseline[t]['per_sequence_sst'])
        if np.any(denom<=0): raise ValueError('Constant target cannot establish horizon information')
        sse=np.asarray(augmented[t]['per_sequence_sse'])
        delta=weights@(np.asarray(baseline[t]['per_sequence_sse'])-sse)/denom
        null_delta=weights@(np.asarray(shuffled[t]['per_sequence_sse'])-sse)/denom
        ranges.append(np.quantile(delta,[.025,.975]).tolist())
        null_ranges.append(np.quantile(null_delta,[.025,.975]).tolist())
    return {'validation_delta_r2_by_tau':val.tolist(),'test_delta_r2_by_tau':test.tolist(),
            'test_augmented_minus_shuffled_r2_by_tau':null.tolist(),
            'sequence_bootstrap_delta_r2_95_by_tau':ranges,
            'sequence_bootstrap_augmented_minus_shuffled_95_by_tau':null_ranges,
            'validation_selected_nonterminal_index':selected,'validation_selected_tau':TAUS[selected],
            'selected_test_delta_r2':float(test[selected]),'selected_test_augmented_minus_shuffled_r2':float(null[selected]),
            'bootstrap_note':'Held-out sequences, conditional on fitted probes, split and fixed test SST mean; endpoint excluded from selection'}


def atomic_json(path, data):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def closed_form_fixture(torch):
    rng=np.random.default_rng(321)
    x=rng.normal(size=(16,4,3)).astype(np.float32)
    y=(x@np.array([[1.,2.],[3.,-1.],[.5,.25]],np.float32))
    splits=C.sequence_splits(16,7)
    xc,_=C.center_positions(x,splits['train']);yc,_=C.center_positions(y,splits['train'])
    rows=C.fit_source(xc,{'target':yc},splits,LAMBDAS,torch)['target']
    xt=xc[splits['train']].reshape(-1,3).astype(np.float64)
    yt=yc[splits['train']].reshape(-1,2).astype(np.float64)
    gram=xt.T@xt
    w=np.linalg.solve(gram+rows['lambda']*np.trace(gram)/3*np.eye(3),xt.T@yt)
    expected=C.score_predictions(yc[splits['test']],xc[splits['test']]@w)
    err=abs(rows['r2']-expected['r2'])
    if err>1e-10 or rows['r2']<.99: raise RuntimeError('Ridge differs from independent closed-form fixture')
    return {'closed_form_r2_absolute_error':err,'r2':rows['r2'],'lambda':rows['lambda']}


def collect(a, torch):
    from depth_as_time import lens
    directory=a.out/'features'
    directory.mkdir(parents=True,exist_ok=False)
    checkpoint=Path(lens.CKPT_DIR)/('FMLM-B-'+a.model.upper())
    model=lens.load_backbone(str(checkpoint)).eval().requires_grad_(False)
    if model.is_di4c or model.causal: raise ValueError('Only non-Di4C, noncausal original FMLM is supported')
    length=int(model.config.model.length);vocab=int(model.vocab_size)
    positions=np.linspace(0,length-1,min(64,length),dtype=int).tolist()
    width=int(model.vocab_embed.embedding.shape[1]);depth=len(model.blocks)
    if width!=768 or depth!=12: raise ValueError('Unexpected original FMLM dimensions')
    shape=(a.n,len(positions),width)
    names=['answer']+[f'layer_{i}' for i in range(depth+1)]+[f'tau_{i}' for i in range(9)]
    arrays={name:np.lib.format.open_memmap(directory/(name+'.npy'),mode='w+',dtype=np.float32,shape=shape) for name in names}
    gates={'native_wrapper_max_abs':0.,'tau1_hidden_max_abs':0.,'same_input_embedding_max_abs':0.}
    generator=torch.Generator(device='cuda').manual_seed(a.seed)
    lut=lens.TimeLUT(vocab)
    physical=lut.tau_to_t(torch.tensor(TAUS,device='cuda')).tolist()
    start=time.monotonic()
    for begin in range(0,a.n,2):
        count=min(2,a.n-begin);idx=slice(begin,begin+count)
        z=torch.randn(count,length,vocab,device='cuda',generator=generator)
        hs,c=lens.hidden_states(model,z,0.,1.)
        for i,h in enumerate(hs): arrays[f'layer_{i}'][idx]=h[:,positions].float().cpu().numpy()
        answer=model.output_layer.norm_final(hs[-1]).float()
        arrays['answer'][idx]=answer[:,positions].cpu().numpy()
        original_h0=hs[0];del hs
        for j,tau in enumerate(TAUS):
            queried,cond=lens.hidden_states(model,z,0.,tau)
            target=model.output_layer.norm_final(queried[-1]).float()
            arrays[f'tau_{j}'][idx]=target[:,positions].cpu().numpy()
            h0_error=float((queried[0].float()-original_h0.float()).abs().max())
            gates['same_input_embedding_max_abs']=max(gates['same_input_embedding_max_abs'],h0_error)
            if j==8:
                error=float((answer-target).abs().max())
                gates['tau1_hidden_max_abs']=max(gates['tau1_hidden_max_abs'],error)
            # All nine wrappers on the first full batch; no sampled-position shortcut.
            if begin==0:
                direct=lens.model_logprobs(model,z,0.,tau)
                native=lens.readout(model,queried[-1],cond)
                error=float((direct-native).abs().max())
                gates['native_wrapper_max_abs']=max(gates['native_wrapper_max_abs'],error)
                del direct,native
            del queried,target
        del answer,original_h0,z
        if any(value!=0 for value in gates.values()): raise RuntimeError(f'Exact model gate failed: {gates}')
        if begin%16==0:print('collected',begin+count,'/',a.n,flush=True)
    torch.cuda.synchronize()
    for arr in arrays.values():arr.flush()
    if not np.array_equal(arrays['answer'],arrays['tau_8']): raise RuntimeError('Saved answer identity failed')
    records={name:{'path':str((directory/(name+'.npy')).resolve()),'shape':list(shape),
                   'sha256':file_hash(directory/(name+'.npy'))} for name in names}
    metadata={'model':a.model,'n':a.n,'seed':a.seed,'batch_size':2,'positions':positions,
              'taus':TAUS,'physical_times':physical,'checkpoint':C.checkpoint_metadata(checkpoint),
              'gates':gates,'arrays':records,'collection_seconds':time.monotonic()-start,
              'source_hashes':{str(Path(p).resolve()):file_hash(p) for p in [__file__,C.__file__,lens.__file__]},
              'job_id':os.environ['SLURM_JOB_ID']}
    atomic_json(directory/'manifest.json',metadata)
    del arrays,model
    torch.cuda.empty_cache()
    return metadata


def fit(a, metadata, torch, fixture):
    for path,expected in metadata['source_hashes'].items():
        if file_hash(path)!=expected:raise ValueError('Collection source changed')
    raw={}
    targets={}
    for name,record in metadata['arrays'].items():
        if file_hash(record['path'])!=record['sha256']:raise ValueError('Feature cache changed')
        values=np.load(record['path'],mmap_mode='r',allow_pickle=False)
        if list(values.shape)!=record['shape'] or not np.isfinite(values).all():raise ValueError('Invalid cached features')
        (targets if name.startswith('tau_') else raw)[name]=values
    splits=C.sequence_splits(a.n,a.seed)
    sources,preprocess=nested_sources(raw,splits,a.seed)
    centered_targets={name:C.center_positions(targets[name],splits['train'])[0] for name in [f'tau_{i}' for i in range(9)]}
    for name,value in centered_targets.items():sources['ruler_'+name]=value
    config={'model':a.model,'n':a.n,'seed':a.seed,'lambdas':LAMBDAS,'tau_grid':TAUS,
            'source_sha256':file_hash(__file__),'calibration_sha256':file_hash(C.__file__),
            'feature_manifest_sha256':file_hash(a.out/'features/manifest.json')}
    result_path=a.out/'summary.json'
    if result_path.exists():
        report=json.loads(result_path.read_text())
        if report['config']!=config:raise ValueError('Resume configuration/source mismatch')
    else:
        report={'status':'fitting','config':config,'metadata':metadata,'closed_form_fixture':fixture,
                'preprocessing':preprocess,'split_sequence_ids':{k:v.tolist() for k,v in splits.items()},
                'sources':{},'conditional':{},'ruler_native_confusion':{},
                'interpretation':__doc__,'protocol':{'endpoint':'tau1 is exact own-answer identity, excluded from horizon selection; tau0 is diagonal denoiser, not identity flow',
                    'ridge':'float64; highest matmul precision; lambda times mean diagonal training Gram; train-only center and block RMS',
                    'selection':'validation lambda per source/target; validation delta-R2 selects among tau0..0.875; no imposed depth ordering',
                    'controls':'B=answer+h0, B+hidden, B+split-deranged hidden; token-local input control not all-context conditioning',
                    'ruler':'native cross-time similarity and fitted target-to-target crossprediction; diagonal is tautological'}}
    for name,x in sources.items():
        if name in report['sources']:continue
        start=time.monotonic()
        rows=C.fit_source(x,centered_targets,splits,LAMBDAS,torch)
        report['sources'][name]={'feature_dim':x.shape[-1],'fits':rows,'seconds':time.monotonic()-start}
        if name.startswith('shuffled_layer_'):
            layer=name.removeprefix('shuffled_')
            report['conditional'][layer]=conditional_summary(report['sources']['baseline']['fits'],report['sources'][layer]['fits'],rows)
        atomic_json(result_path,report)
        print('fitted',name,'seconds',report['sources'][name]['seconds'],flush=True)
    test_ids=splits['test']
    report['ruler_native_confusion']={source:{target:C.score_predictions(y[test_ids],x[test_ids])
        for target,y in centered_targets.items()} for source,x in centered_targets.items()}
    report['status']='complete'
    atomic_json(result_path,report)
    (a.out/'SUCCESS').touch()
    print('completed',a.model,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['lm1b','owt'],required=True)
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--seed',type=int,default=20261211)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--collect-only',action='store_true')
    a=p.parse_args()
    if a.n not in (2,128) or (a.n==2 and not a.collect_only):p.error('Use declared n128 or n2 collection smoke')
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        fixture=closed_form_fixture(torch)
        manifest=a.out/'features/manifest.json'
        metadata=json.loads(manifest.read_text()) if manifest.exists() else collect(a,torch)
        if (metadata['model'],metadata['n'],metadata['seed'])!=(a.model,a.n,a.seed):raise ValueError('Cached collection differs from request')
        if a.collect_only:
            atomic_json(a.out/'smoke.json',{'fixture':fixture,'metadata':metadata})
        else:fit(a,metadata,torch,fixture)

if __name__=='__main__':main()
