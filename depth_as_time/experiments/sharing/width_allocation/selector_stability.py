"""Archive-only nomination stability across independent original-generator noise streams."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_as_time.experiments.sharing.width_allocation.select_commitment_slot import SPECIAL_IDS, nominate, per_sequence_histograms

from depth_as_time.lib.paths import RESULTS

ROOT = RESULTS
OUT = RESULTS / 'commitment_policy'
CONT = ROOT/'continuation_20261103'
BUDGETS = [1,2,3,4,5,6,7,8,16,32]
REPS = 5000


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def sources(ds):
    lower=ds.lower()
    early = ROOT/('onestep' if ds=='LM1B' else 'owt/onestep')
    old=json.loads((early/'args.json').read_text())
    assert old['student']=='FMLM-B-'+ds
    yield 'discovery',old['seed'],early/'stats.npz','s_tokens',1
    held=ROOT/'referee_development'/('LM1B_fresh128_cpu_61453.npz' if ds=='LM1B' else 'OWT_fresh128_cpu_assembled.npz')
    replay_meta=json.loads((held.parent/f'{ds}_fresh128_cpu_metadata.json').read_text())
    assert replay_meta['seed']==61453
    yield 'cpu_trace',61453,held,'s_tokens',1
    h=CONT/'horizon_transition_seed20261231/n256'
    meta=json.loads((h/(lower+'.json')).read_text())
    assert meta['array_sha256']==digest(h/(lower+'.npz')) and meta['seed']==20261231
    yield 'horizon_trace',20261231,h/(lower+'.npz'),'full_denoiser',0
    for label,seed,path in [
        ('retention_labels',20261117,CONT/f'commit_{lower}_seed20261117.npz'),
        ('confirmation_labels',20261219,CONT/'matched_fidelity_confirm_seed20261219'/f'{lower}_covariates.npz')
    ]:
        record=json.loads(path.with_suffix('.json').read_text())
        assert record['teacher']=='FMLM-B-'+ds and record['args']['seed']==seed
        yield label,seed,path,'commit',None


def sequence_hashes(arr):
    # Canonicalize storage dtype so CPU int32 IDs and CUDA uint16 IDs compare.
    return {hashlib.sha256(np.ascontiguousarray(s,dtype='<i4').tobytes()).digest() for s in arr}


def load(ds,path,key,axis):
    with np.load(path,allow_pickle=False) as a:
        if axis is not None:
            ids=np.moveaxis(a[key],axis,0)
            measures=per_sequence_histograms(ids,SPECIAL_IDS[ds])
            return ids[-1],{group:{'permanent':com,'adjacent_churn':change} for group,(com,change) in measures.items()}
        y,d=a['y'],a['commit']
    assert d.shape==y.shape and d.min()>=0 and d.max()<=12
    outs={}
    for group,valid in [('non_special',~np.isin(y,SPECIAL_IDS[ds])),('all_tokens',np.ones(y.shape,bool))]:
        outs[group]={'permanent':np.stack([((d==i)&valid).sum(1) for i in range(13)],axis=1)}
    return y,outs


def counts_of(arr,ref,first):
    peaks=arr.argmax(1)
    unique=(arr==arr.max(1,keepdims=True)).sum(1)==1
    supported=arr.max(1)>0
    ok=unique & supported
    return {'draws':len(arr), 'correct':int((ok & (peaks+first==ref)).sum()),
            'agreement':float((ok & (peaks+first==ref)).mean()),
            'tie':int((~unique & supported).sum()),'empty':int((~supported).sum()),
            'input_peak':int((ok & (peaks+first==0)).sum()),
            'strict_depth_counts':np.bincount(peaks[ok]+first,minlength=13).tolist()}


def analyze(ds):
    data,sourceinfo={},{}
    previous=set()
    for label,seed,path,key,axis in sources(ds):
        y,m=load(ds,path,key,axis)
        hashes=sequence_hashes(y)
        assert len(hashes)==len(y) and not(hashes & previous), (ds,label)
        previous |= hashes
        data[label]=m
        sourceinfo[label]={'seed':int(seed),'path':str(path.relative_to(ROOT)), 'accessed_keys':[key] if axis is not None else ['y','commit'],
                           'depth_axis':axis,'n':len(y),'length':y.shape[1],'sha256':digest(path),
                           'final_special_id_counts':{token:int((y==token).sum()) for token in SPECIAL_IDS[ds]}}
    ref=nominate(data['discovery']['non_special']['permanent'].sum(0),0)
    assert ref['status']=='nominated'
    result={'reference':ref,'sources':sourceinfo,'matched_final_sequences_between_sources':0,'full':{},'budgets':{}}
    for label,m in data.items():
        n=sourceinfo[label]['n']
        # One permutation shared across all masks, rules and budgets for genuinely disjoint replications.
        order=np.random.default_rng(9123).permutation(n)
        subsets={}
        for budget in BUDGETS:
            if budget>n:continue
            if budget==1:
                subsets[budget]=np.arange(n)[:,None]
            else:
                rng=np.random.default_rng(130001+budget)
                subsets[budget]=np.stack([rng.choice(n,budget,replace=False) for _ in range(REPS)])
        result['full'][label]={}
        result['budgets'][label]={}
        for group,rules in m.items():
            result['full'][label][group]={}
            result['budgets'][label][group]={}
            for name,counts in rules.items():
                first=0 if name=='permanent' else 1
                hist=counts.sum(0)
                full=nominate(hist,first)
                # Paired gap to closest other depth;
                # discovery-known reference is fixed, avoiding winner reselection in the gap estimate.
                ri=ref['peak_depth']-first
                runner=np.arange(counts.shape[1])!=ri
                result['full'][label][group][name]={**full,'counts':hist.tolist(),
                    'reference_minus_max_rival_counts':int(hist[ri]-hist[runner].max())}
                rows={}
                for budget,chosen in subsets.items():
                    samples=n//budget
                    empirical=counts[order[:samples*budget].reshape(samples,budget)].sum(1)
                    # Exactly enumerate n=1; larger samples use 5000 random independent
                    # subsets, without replacement inside each draw. Rows recur across draws.
                    totals=counts[chosen].sum(1)
                    rows[budget]={
                        'resampled':counts_of(totals,ref['peak_depth'],first),
                        'nonoverlapping':counts_of(empirical,ref['peak_depth'],first)}
                result['budgets'][label][group][name]=rows
    return result


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    output={ds:analyze(ds) for ds in SPECIAL_IDS}
    output['scope']='Source IDs and native layer tokens/commit labels only. Sampling conditional on these finite noise streams. Discovery designates the full original seed-0 nomination; held-out comparisons do not reselect it.'
    output['resampling']='All n=1 samples. At higher budgets, 5000 seeded random subsets without replacement per subset. Also one prespecified permutation partitioned into disjoint groups at each budget. Ties/embedding winners count as misses.'
    output['analysis_sha256']={str(p.name):digest(p) for p in [Path(__file__),Path(__file__).with_name('select_commitment_slot.py')]}
    special={label:{'seed':src['seed'],'final_50257':src['final_special_id_counts'][50257],
                    'final_50256':src['final_special_id_counts'][50256],'positions':src['n']*src['length']}
             for label,src in output['OWT']['sources'].items()}
    (OUT/'selector_OWT_special_sensitivity.json').write_text(json.dumps(special,indent=2)+'\n')
    (OUT/'selector_stability.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
