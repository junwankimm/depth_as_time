"""Precision allocation, paired token retention by original permanent commitment."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from commit import estimate


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def matched_bootstrap(sequence, group, cell, outcome, samples, within):
    # Whole sequences are resampled within each noise seed; pooled weights and
    # cell means are recomputed on the repeated sample, with original bins.
    _, idx = np.unique(cell, return_inverse=True)
    idx = idx.ravel()
    width = idx.max()+1
    seq_count = samples.shape[1]
    left, right = idx[group], idx[~group]
    value_l, value_r = outcome[group], outcome[~group]
    ones = np.ones(len(sequence))
    def sums(i, v):
        return np.bincount(i,weights=v,minlength=width)
    if within:
        nl,nr = sums(left,ones[group]),sums(right,ones[~group])
        sl,sr = sums(left,value_l),sums(right,value_r)
        good = (nl>0)&(nr>0)
        w = np.zeros(width)
        num = np.zeros(width)
        w[good] = np.minimum(nl[good],nr[good])
        num[good] = w[good]*(sl[good]/nl[good]-sr[good]/nr[good])
        seq_for_cell = np.empty(width,dtype=int)
        seq_for_cell[idx] = sequence
        weights = np.bincount(seq_for_cell,weights=w,minlength=seq_count)
        numerators = np.bincount(seq_for_cell,weights=num,minlength=seq_count)
        a,b = numerators[samples].sum(1),weights[samples].sum(1)
        return np.quantile(a[b>0]/b[b>0],[.025,.975]).tolist()
    draws = []
    leftseq,rightseq = sequence[group],sequence[~group]
    for s in samples:
        copies = np.bincount(s,minlength=seq_count)
        wl,wr = copies[leftseq],copies[rightseq]
        cl,cr = sums(left,wl),sums(right,wr)
        good = (cl>0)&(cr>0)
        wt = np.minimum(cl[good],cr[good])
        if wt.sum():
            effect = sums(left,wl*value_l)[good]/cl[good] - sums(right,wr*value_r)[good]/cr[good]
            draws.append(wt@effect/wt.sum())
    return np.quantile(draws,[.025,.975]).tolist()


def summarize(name):
    folder = OUT.parents[1] / 'precision_transfer' / name
    p = folder/'tokens.npz'
    c = OUT/(name+'_covariates.npz')
    meta = json.loads((folder/'results.json').read_text())
    with np.load(p) as raw, np.load(c) as cov:
        y = raw['teacher']
        np.testing.assert_array_equal(y, cov['y'])
        t,n,u = [raw[k]==y for k in ('transition','neighbor','uniform')]
        depth,conf = cov['commit'],cov['confidence']
    for k,a in [('transition',t),('neighbor',n),('uniform',u)]:
        np.testing.assert_array_equal(a.mean(1),np.array(meta['per_sequence'][k])[:,0])
    m = meta['n_per_seed']
    assert len(y)==2*m
    valid = ~np.isin(y,[0,100,101,102,103] if name == 'LM1B' else [50256,50257])
    cut = meta['cut']+1
    seq = np.random.default_rng(60913)
    bootstrap = np.hstack((seq.integers(m,size=(4000,m)),seq.integers(m,size=(4000,m))+m))
    cost = t.astype(int)-n
    def ratio(d,v):
        denom = v[bootstrap].sum(1)
        num = d[bootstrap].sum(1)
        res = np.full(len(denom),np.nan)
        np.divide(100*num,denom,out=res,where=denom>0)
        return res
    def pci(x):
        return np.nanquantile(x,[.025,.975]).tolist() if np.isfinite(x).any() else None
    def row(mask):
        counts = mask.sum(1)
        sums = (cost*mask).sum(1)
        return {'n':int(counts.sum()),'sequences':int((counts>0).sum()),
                'Q8_transition_rescues_vs_Q8_neighbor': int((mask & t & ~n).sum()),
                'Q8_transition_losses_vs_Q8_neighbor':int((mask & ~t & n).sum()),
                'Q8_transition_rescues_vs_uniform':int((mask & t & ~u).sum()),
                'Q8_transition_losses_vs_uniform':int((mask & ~t & u).sum()),
                'Q8_neighbor_rescues_vs_uniform':int((mask & n & ~u).sum()),
                'Q8_neighbor_losses_vs_uniform':int((mask & ~n & u).sum()),
                'gain_pp':float(100*sums.sum()/counts.sum()) if counts.sum() else None,
                'paired_sequence_ci95':pci(ratio(sums,counts)),
                'gain_pp_by_seed':[float(100*a.sum()/b.sum()) if b.sum() else None for a,b in zip(
                    np.split(sums,2),np.split(counts,2))]}
    left = valid & (depth==cut)
    right = valid & np.isin(depth,[cut-1,cut+1])
    target = y[left|right].astype(np.int64)
    sequence = np.where(left|right)[0]
    group = left[left|right]
    confs = conf[left|right].astype(np.float64)
    gain = 100*cost[left|right].astype(float)
    outcome = [gain,confs]
    labels = ['selected_minus_neighbor_pp','confidence_difference']
    masks = {'all_positions':np.ones(y.shape,bool),'all_non_special':valid,'transition_output_depth':left,
             'adjacent_output_depths':right}
    by_group = {k:row(v) for k,v in masks.items()}
    raw = by_group['transition_output_depth']['gain_pp']-by_group['adjacent_output_depths']['gain_pp']
    ci = pci(ratio((cost*left).sum(1),left.sum(1))-ratio((cost*right).sum(1),right.sum(1)))
    matches = {}
    # Use the same independently generated token-frequency references as the prior retention analysis.
    archive = OUT.parents[2] / 'continuation_20261103'
    old = json.loads((archive/('native_attention_neighbor_retention_10000.json' if name=='LM1B'
                               else 'native_attention_owt_neighbor_retention_10000.json')).read_text())
    calp = Path(old['args']['frequency_reference'])
    assert digest(calp)==old['source_sha256'][str(calp)]
    with np.load(calp) as cal:
        freq = np.bincount(cal['teacher_tokens'].ravel(),minlength=int(y.max())+1)[target]
    for bins in [1,5,10]:
        quant = np.digitize(confs, np.quantile(conf[valid],np.arange(1,bins)/bins))
        for key in ['frequency','ID']:
            if key=='frequency' and bins!=5:
                continue
            cell = quant + bins*(target if key=='ID' else np.digitize(freq,[1,3,11]))
            for within in [False,True]:
                strata = cell + ((int(cell.max())+1)*sequence if within else 0)
                entry = estimate(sequence,group,strata,outcome,len(y),1,labels)
                if bins==5:
                    entry['sequence_bootstrap_ci95_refit_overlap'] = matched_bootstrap(
                        sequence,group,strata,gain,bootstrap,within)
                matches[f'{key}_confidence{bins}_same_sequence{within}']=entry
    return {'dataset':name,'seeds':meta['seeds'],'shape':list(y.shape),'transition_output_depth':cut,
            'groups':by_group,'depths':{d:row(valid & (depth==d)) for d in range(13)},
            'raw_transition_advantage_minus_neighbors_pp':{'mean':raw,'paired_bootstrap_ci95':ci},
            'overlap':matches,'tokens_sha256':digest(p),'covariate_sha256':digest(c),
            'teacher_sha256':meta['teacher_sha256'],'independent_frequency_sha256':digest(calp),
            'precision_results_sha256':digest(folder/'results.json')}


if __name__=='__main__':
    dataset = sys.argv[1]
    result = summarize(dataset)
    result['source_sha256'] = {p.name:digest(p) for p in [OUT/'collect.py',Path(__file__),OUT.parent/'commit.py']}
    (OUT/(dataset+'_results.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
