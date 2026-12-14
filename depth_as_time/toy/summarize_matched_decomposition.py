"""CPU analysis of saved additive intervention errors and Gaussian shrinkage."""
import argparse
import json
from pathlib import Path
import numpy as np
from probe_matched_components import center_span_projector


def analyze(root, selection="argmax"):
    analysis={}
    for path in root.glob('*_s0.json'):
        data=json.loads(path.read_text()); slot=data['transition_slots'][selection]; result={}
        if 0<slot<7:
            donors=[i for i in range(8) if i not in (slot-1,slot,slot+1)]
            for metric in ['center_span_output_mse','mode_orthogonal_output_mse']:
                lookup={(r['recipient'],r['donor'],r['component']):np.array(r[metric])
                        for r in data['interventions'] if r['oracle_norm_matching']}
                gap={r:np.mean([lookup[r,j,'mlp']-lookup[r,j,'attention'] for j in donors],axis=0)
                     for r in [slot-1,slot,slot+1]}
                delta=(gap[slot]-(gap[slot-1]+gap[slot+1])/2)/data['normalization_variance']
                rng=np.random.default_rng(917)
                boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
                result[metric]={'mean':float(delta.mean()),'ci':np.quantile(boot,[.025,.975]).tolist()}
        if data['sigma']>0:
            arr=np.load(root/data['endpoint_cache'])
            book=data['training_result']['codebook'];mean=np.eye(16)[book].mean(0)
            orth=np.eye(16)[None]-center_span_projector(book,16)
            x=np.einsum('blv,lvw->blw',arr['exact_flow']-mean,orth)
            y=np.einsum('blv,lvw->blw',arr['student']-mean,orth)
            slope=float((x*y).sum()/(x*x).sum())
            cosine=float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))
            result['orthogonal_regression']={'slope':slope,'cosine':cosine,
                'fraction_of_student_energy_not_explained_by_scaled_exact':float(((y-slope*x)**2).sum()/(y*y).sum())}
        analysis[data['tag']]=result
    return analysis


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--check-existing',action='store_true')
    parser.add_argument('--selection',choices=['argmax','mse_progress'],default='argmax')
    args=parser.parse_args();result=analyze(args.directory,args.selection)
    out=args.directory/('derived_decomposition.json' if args.selection=='argmax' else 'derived_decomposition_mse_progress.json')
    if args.check_existing:
        if result!=json.loads(out.read_text()):raise ValueError('Existing analysis differs')
        print('Saved decomposition analysis reproduced exactly.')
    else:
        with out.open('x') as stream:json.dump(result,stream,indent=2)


if __name__=='__main__':main()
