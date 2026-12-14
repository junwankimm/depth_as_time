"""Reproduce endpoint subspace fits and additive deformation contrast summaries."""
import argparse
import json
from pathlib import Path
import numpy as np
from probe_matched_components import center_span_projector


def analyze(root):
    summary={}
    for path in root.glob('raw*_s0.json'):
        data=json.loads(path.read_text());arrays=np.load(root/data['endpoint_cache'])
        book=data['training_result']['codebook'];mean=np.eye(16)[book].mean(0);span=center_span_projector(book,16)
        result={'native_argmax_jump':float(np.diff(data['calibration_agreement_to_own_final']).max())}
        for name,projector in [('center_span',span),('mode_orthogonal',np.eye(16)[None]-span)]:
            if name=='mode_orthogonal' and data['sigma']==0:continue
            x=np.einsum('blv,lvw->blw',arrays['exact_flow']-mean,projector)
            y=np.einsum('blv,lvw->blw',arrays['student']-mean,projector)
            x=x-x.mean(0);y=y-y.mean(0)
            result[name+'_slope']=float((x*y).sum()/(x*x).sum())
            result[name+'_cosine']=float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))
        if data['sigma']>0 and data['coupling']=='product':
            q=data['transition_slots']['mse_progress']
            if 0<q<7:
                donors=[i for i in range(8) if i not in [q-1,q,q+1]]
                lookup={(r['recipient'],r['donor'],r['component']):r for r in data['interventions'] if r['oracle_norm_matching']}
                for subspace in ['center_span','mode_orthogonal']:
                    for metric in ['mean_shift_mse','sample_varying_mse']:
                        gap={r:np.mean([lookup[r,j,'mlp'][subspace+'_deformation'][metric]-lookup[r,j,'attention'][subspace+'_deformation'][metric] for j in donors]) for r in [q-1,q,q+1]}
                        result[subspace+'_'+metric+'_contrast']=float((gap[q]-(gap[q-1]+gap[q+1])/2)/data['normalization_variance'])
        summary[data['tag']]=result
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--check-existing',action='store_true');args=p.parse_args()
    result=analyze(args.directory);out=args.directory/'center_noise_comparison.json'
    if args.check_existing:
        if result!=json.loads(out.read_text()):raise ValueError('Existing subspace analysis differs')
        print('Saved center/noise comparison reproduced exactly.')
    else:
        with out.open('x') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
