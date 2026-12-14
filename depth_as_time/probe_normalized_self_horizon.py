"""Same horizon probes with normalized added hidden features; baseline unchanged.

Reuses every cached sample/target/split. Applies the actual checkpoint output
LayerNorm to layers1..12 only; raw h0 and normalized answer baseline are retained.
This is a prespecified scale-sensitivity control, not an optimized clock transform.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import numpy as np
from depth_as_time import probe_self_horizon as H


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    if args.out.exists():raise FileExistsError(args.out)
    import torch
    from safetensors import safe_open
    from models.dit import LayerNorm
    import models.dit as dit
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    args.out.mkdir(parents=True)
    with torch.inference_mode():
        fixture=H.closed_form_fixture(torch)
        for name in ('lm1b','owt'):
            original_path=args.cache/name/'n128/features/manifest.json'
            original=json.loads(original_path.read_text())
            metadata=copy.deepcopy(original)
            out=args.out/name/'n128';directory=out/'features';directory.mkdir(parents=True)
            checkpoint=Path(original['checkpoint']['path'])/'model.safetensors'
            with safe_open(str(checkpoint),framework='pt',device='cpu') as f:
                weight=f.get_tensor('output_layer.norm_final.weight')
            norm=LayerNorm(len(weight)).cuda().eval().requires_grad_(False)
            norm.weight.copy_(weight.cuda())
            norm_path=directory/'frozen_norm_weight.npy';np.save(norm_path,weight.numpy())
            baseline_hashes={k:original['arrays'][k]['sha256'] for k in ('answer','layer_0')}
            for depth in range(1,13):
                key=f'layer_{depth}';record=original['arrays'][key]
                if H.file_hash(record['path'])!=record['sha256']:raise ValueError('Raw source cache changed')
                raw=np.load(record['path'],allow_pickle=False)
                transformed=norm(torch.from_numpy(raw).cuda()).cpu().numpy()
                if transformed.shape!=raw.shape or not np.isfinite(transformed).all():raise ValueError('Invalid normalized features')
                path=directory/f'{key}.npy';np.save(path,transformed)
                metadata['arrays'][key]={'path':str(path.resolve()),'shape':list(transformed.shape),'sha256':H.file_hash(path)}
            answer=np.load(original['arrays']['answer']['path'],allow_pickle=False)
            endpoint=np.load(metadata['arrays']['layer_12']['path'],allow_pickle=False)
            error=float(np.abs(answer-endpoint).max())
            # Fixed before collection: shape-dependent roundoff at most2e-6.
            if error>2e-6:raise ValueError(f'Normalized endpoint does not reproduce answer: {error}')
            for key,value in baseline_hashes.items():
                if metadata['arrays'][key]['sha256']!=value:raise ValueError('Baseline changed')
            metadata['source_transform']={'kind':__doc__,'layer_0':'raw baseline/input duplicate unchanged',
                'layers_1_to_12':'Actual frozen output LayerNorm, before train-only probe centering/scaling',
                'endpoint_answer_max_abs_error':error,'endpoint_answer_bitwise_equal':bool(np.array_equal(answer,endpoint)),
                'baseline_hashes_unchanged':True,'original_manifest':str(original_path.resolve()),
                'original_manifest_sha256':H.file_hash(original_path),'norm_weight_sha256':H.file_hash(norm_path),
                'job_id':os.environ['SLURM_JOB_ID']}
            metadata['source_hashes'].update({str(Path(p).resolve()):H.file_hash(p) for p in (__file__,dit.__file__)})
            H.atomic_json(directory/'manifest.json',metadata)
            fit_args=argparse.Namespace(model=name,n=128,seed=original['seed'],out=out)
            H.fit(fit_args,metadata,torch,fixture)
            report=json.loads((out/'summary.json').read_text())
            report['protocol']['added_hidden_source_transform']=metadata['source_transform']
            H.atomic_json(out/'summary.json',report)
            print(name,'normalized endpoint gate',error,flush=True)
            del norm,raw,transformed,answer,endpoint
            torch.cuda.empty_cache()


if __name__=='__main__':main()
