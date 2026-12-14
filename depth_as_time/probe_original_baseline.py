"""Independent original-generator baseline from existing Gaussian-audit tokens.

Extract exactly the frozen GPT2 feature protocol, gated by bitwise re-extraction
of four full original batches. Score official MAUVE on CPU with unchanged settings.
The archive directory's driver seed is not the actual generation seed.
"""
import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from depth_as_time.evaluate_cached_mauve import digest, load_features

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'depth_as_time/results/continuation_20261103'


def validate_source(summary, tokens, expected_n=1024):
    generation = summary['models']['original']['generation']['vocabulary_noise']
    if tokens.shape != (expected_n, 128) or tokens.dtype != np.int64 or generation['n'] != expected_n:
        raise ValueError('Expected archived original vocabulary-noise int64 LM1B chunks')
    return {'model': 'original FMLM-B-LM1B, vocabulary-space Gaussian noise',
            'generation_seed': int(generation['seed']), 'driver_seed': int(summary['args']['seed']),
            'n': expected_n, 'tokens_sha256': hashlib.sha256(tokens.tobytes()).hexdigest()}


def exact_reproduction(actual, expected, lengths, expected_lengths):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite feature values')
    if not np.array_equal(actual, expected) or not np.array_equal(lengths, expected_lengths):
        raise ValueError('Frozen GPT2 feature re-extraction is not bitwise exact')
    return {'sequences': len(actual), 'bitwise_equal': True, 'lengths_equal': True,
            'max_abs_error': float(np.max(np.abs(actual-expected)))}


def extract(args):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU extraction requires Slurm')
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    import transformers
    start = time.monotonic()
    source = args.source / 'summary.json'
    token_path = args.source / 'original_vocabulary_noise.npz'
    summary = json.loads(source.read_text())
    with np.load(token_path, allow_pickle=False) as saved:
        tokens = saved['tokens']
    provenance = validate_source(summary, tokens)
    baseline = json.loads(args.baseline.read_text())
    protocol = baseline['feature_protocol']
    old_record = baseline['targets']['original']
    old, _ = load_features(Path(old_record['path']), old_record['metadata'], (1024,1280))
    with np.load(old_record['path'], allow_pickle=False) as saved:
        old_lengths = saved['lengths']
    with np.load(args.old_tokens, allow_pickle=False) as saved:
        old_tokens = saved['teacher_tokens']
    if hashlib.sha256(old_tokens.tobytes()).hexdigest() != old_record['metadata']['tokens_sha256']:
        raise ValueError('Original teacher tokens do not match frozen cache')
    if np.array_equal(old_tokens, tokens):
        raise ValueError('Independent original sample equals canonical sample')
    source_tokenizer = transformers.AutoTokenizer.from_pretrained('google-bert/bert-base-uncased', local_files_only=True)
    feature_tokenizer = transformers.AutoTokenizer.from_pretrained(protocol['model'], revision=protocol['model_revision'], local_files_only=True)
    feature_tokenizer.pad_token = feature_tokenizer.eos_token
    feature_tokenizer.padding_side = 'right'
    model = transformers.AutoModelForCausalLM.from_pretrained(protocol['model'], revision=protocol['model_revision'], local_files_only=True).eval().cuda()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Frozen feature protocol requires float32 model weights')

    def features(ids, limit=None):
        # Encode full dataset before slicing, exactly preserving canonical padding.
        texts = source_tokenizer.batch_decode(ids, skip_special_tokens=True)
        encoded = feature_tokenizer(texts, return_tensors='pt', return_token_type_ids=False,
                                    padding=True, truncation=True, max_length=ids.shape[1])
        lengths = encoded['attention_mask'].sum(1).numpy()
        if np.any(lengths == 0):
            raise ValueError('Empty source-clean text')
        n = len(ids) if limit is None else limit
        chunks = []
        with torch.no_grad():
            for begin in range(0,n,8):
                x=encoded['input_ids'][begin:begin+8].cuda()
                mask=encoded['attention_mask'][begin:begin+8].cuda()
                hidden=model.transformer(input_ids=x,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
                chunks.append(hidden[torch.arange(len(x),device='cuda'),mask.sum(1)-1].float().cpu().numpy())
        return np.concatenate(chunks), lengths[:n]

    reproduced, lengths = features(old_tokens, 32)
    gate = exact_reproduction(reproduced, old[:32], lengths, old_lengths[:32])
    print('four-full-batch reproduction', gate, flush=True)
    array, lengths = features(tokens)
    if array.shape != (1024,1280) or not np.isfinite(array).all():
        raise ValueError('Invalid extracted feature array')
    metadata={**protocol,'shape':list(tokens.shape),'token_dtype':str(tokens.dtype),
              'tokens_sha256':provenance['tokens_sha256']}
    args.out.mkdir(parents=True)
    path=args.out/'features.npz'
    np.savez_compressed(path,features=array,lengths=lengths,metadata=np.asarray(json.dumps(metadata,sort_keys=True)))
    _,record=load_features(path,metadata,(1024,1280))
    inputs=[source,token_path,args.baseline,args.old_tokens,Path(old_record['path']),Path(__file__)]
    result={'status':'complete','provenance':provenance,'feature_protocol':protocol,'feature_cache':record,
            'reproduction_gate':gate,'original_reference':old_record,'canonical_generation_seed':20261117,
            'input_hashes':{str(p.resolve()):digest(p) for p in inputs},'job_id':os.environ['SLURM_JOB_ID'],
            'torch':torch.__version__,'transformers':transformers.__version__,
            'gpu':torch.cuda.get_device_name(),'seconds':time.monotonic()-start,
            'interpretation':'Independent original sample, not canonical same-noise evaluation. No new text generation.'}
    shutil.copy2(__file__,args.out/Path(__file__).name)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('completed extraction',result['seconds'],provenance,flush=True)


def score(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    import faiss
    import mauve
    from threadpoolctl import threadpool_limits
    faiss.omp_set_num_threads(1)
    extraction=json.loads(args.features.read_text())
    base=json.loads(args.baseline.read_text())
    if extraction['feature_protocol'] != base['feature_protocol'] or not extraction['reproduction_gate']['bitwise_equal']:
        raise ValueError('Protocol/reproduction mismatch')
    for path, expected in extraction['input_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Changed extraction provenance: {path}')
    record=extraction['feature_cache']
    if digest(record['path']) != record['file_sha256']:
        raise ValueError('Independent feature cache changed')
    new,_=load_features(Path(record['path']),record['metadata'],(1024,1280))
    old_record=base['targets']['original']
    old,_=load_features(Path(old_record['path']),old_record['metadata'],(1024,1280))
    real_record=base['real_reference']
    real,_=load_features(Path(real_record['path']),real_record['metadata'],(2048,1280))
    settings=base['settings']
    for key,value in settings.items():
        if inspect.signature(mauve.compute_mauve).parameters[key].default != value:
            raise ValueError('Official MAUVE defaults changed')
    label='original_independent_seed'+str(extraction['provenance']['generation_seed'])
    result={'status':'running','feature_protocol':base['feature_protocol'],'settings':settings,
            'seeds':[25,26,27],'primary_seed':25,'n_per_distribution':1024,
            'provenance':extraction['provenance'],'reproduction_gate':extraction['reproduction_gate'],
            'source_hashes':{str(p.resolve()):digest(p) for p in [args.features,args.baseline,Path(__file__)]},
            'feature_records':{'independent':record,'original':old_record,'real':real_record},
            'uncertainty':'Seeds26/27 are algorithm variation, not statistical confidence intervals.',
            'generator_preservation_note':'Independent original baseline uses different generation seeds 20261117/20261223. Compressed comparisons elsewhere retain same-noise dependence; this is a reference, not an equivalence test.',
            'scores':{},'generator_preservation_scores':{}}
    args.out.mkdir(parents=True)
    official=Path(importlib.import_module('mauve.compute_mauve').__file__)
    shutil.copy2(official,args.out/'official_compute_mauve.py')
    shutil.copy2(__file__,args.out/Path(__file__).name)
    result['official_source_sha256']=digest(official)
    start=time.monotonic()
    with threadpool_limits(limits=1):
        for comparison, reference in [('scores',real[:1024]),('generator_preservation_scores',old)]:
            result[comparison][label]={}
            for seed in result['seeds']:
                output=mauve.compute_mauve(p_features=reference,q_features=new,seed=seed,**settings)
                row={key:float(getattr(output,key)) for key in ('mauve','mauve_star','frontier_integral','frontier_integral_star')}
                row.update(num_buckets=int(output.num_buckets),p_hist=output.p_hist.tolist(),q_hist=output.q_hist.tolist(),divergence_curve=output.divergence_curve.tolist())
                result[comparison][label][str(seed)]=row
                print(comparison,seed,row['mauve'],flush=True)
    result['status']='complete';result['seconds']=time.monotonic()-start
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['extract','score'])
    parser.add_argument('--source',type=Path,default=RESULTS/'gaussian_input_confirm_seed20261123')
    parser.add_argument('--baseline',type=Path,default=RESULTS/'mauve_native_100000/summary.json')
    parser.add_argument('--old-tokens',type=Path,default=RESULTS/'quality_seed1_30000_anchor6.npz')
    parser.add_argument('--features',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    extract(args) if args.mode=='extract' else score(args)

if __name__=='__main__':
    main()
