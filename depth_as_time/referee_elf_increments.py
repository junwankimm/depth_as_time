"""Test whether local ELF hidden updates predict the teacher's next denoising correction."""
import json
from pathlib import Path

import numpy as np

from depth_as_time.conditional_residual import fit_addition,fit_baseline
from depth_as_time.referee_paths import OUT,ROOT,choose


def standardize(a,train):
    result=a.astype(np.float64)
    result-=result[train].mean(0)
    return result/max(1e-12,float(np.sqrt(np.mean(result[train]**2))))


def main():
    records=ROOT/'results/continuation_20261103'
    folder=records/'elf_ensemble_confirm_seed59.json.features'
    old=json.loads((records/'conditional_residual_elf59/answer_h0.json').read_text())
    split={k:np.array(v) for k,v in old['splits'].items()}
    lam=old['config']['lambda_grid']
    train=split['train']
    def load(name):return np.load(folder/(name+'.npy'),mmap_mode='r')
    norm=lambda x:standardize(x,train)
    def h(i):return load(f'source__student__layer_{i}')
    def single(i):return load(f'target__single__rank_{i}')
    def seven(i):return (8.*load(f'target__ensemble__rank_{i}').astype(np.float64)-single(i))/7.
    answer=norm(load('source__student__answer'))
    h0=norm(h(0))
    ranks=[0,16,32,48,63]
    results=[]
    for i,(a,b) in enumerate(zip(ranks,ranks[1:])):
        prev=seven(a)
        targets={'next':norm(seven(b)-prev)}
        design=np.concatenate([answer,h0,norm(prev)],axis=-1)
        base=fit_baseline(design,targets,split,lam)
        row={'baseline':base['fits']['next']}
        for j,end in enumerate([3,6,9,12]):
            result=fit_addition(base,norm(h(end).astype(np.float64)-h(end-3)),targets,split,lam)
            row[str(j)]=result['fits']['next']
        row['other_grid']=fit_addition(base,norm(single(b).astype(np.float64)-single(a)),targets,split,lam)['fits']['next']
        results.append(row)
        print('ELF interval',a,b,'test R2',{k:round(v['r2'],4) for k,v in row.items()},flush=True)
        del base,design,result
    fit=np.array([[row[str(j)]['validation_r2']-row['baseline']['validation_r2'] for j in range(4)] for row in results])
    picked={'forward':choose(fit),'reverse':choose(fit,True),'single':np.repeat(fit.mean(0).argmax(),4),
            'identity':np.arange(4),'other_grid':np.array(['other_grid']*4)}
    sst=np.array([r['baseline']['per_sequence_sst'] for r in results])
    def gains(items):
        return np.stack([np.subtract(r['baseline']['per_sequence_sse'],r[str(k)]['per_sequence_sse']) for r,k in zip(results,items)])
    draws=np.random.default_rng(61455).integers(0,sst.shape[1],(4000,sst.shape[1]))
    def calc(x):
        q=(x[:,draws].sum(-1)/sst[:,draws].sum(-1)).mean(0)
        return {'mean':float(np.mean(x.sum(1)/sst.sum(1))),'ci':np.quantile(q,[.025,.975]).tolist()}
    summary={'teacher_rank_boundaries':ranks,'test_n':len(split['test']),'raw_fits':results,
             'selected_groups':{k:v.tolist() for k,v in picked.items()},'gains':{k:calc(gains(v)) for k,v in picked.items()},
             'forward_minus':{k:calc(gains(picked['forward'])-gains(v)) for k,v in picked.items()},
             'per_interval_gain':{k:list(gains(v).sum(1)/sst.sum(1)) for k,v in picked.items()}}
    (OUT/'ELF_increments.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
