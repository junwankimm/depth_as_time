"""Exact-target standardization of native commitment contrasts, conditional on fitted models."""
import json
from pathlib import Path

import numpy as np

from analyze import ARCHIVE, OUT, SOURCES, digest, inputs, read_json, read_npz


def contribution(total, threshold):
    """Row order per stratum: n_T, n_N, sum_T, sum_N for each metric."""
    nt, nn = total[:, 0], total[:, 1]
    valid = (nt >= threshold) & (nn >= threshold)
    out = np.zeros((len(total), 1 + (total.shape[1]-2)//2))
    w = np.minimum(nt[valid], nn[valid])
    out[valid, 0] = w
    out[valid, 1:] = w[:, None] * (total[valid, 2::2] / nt[valid, None] - total[valid, 3::2] / nn[valid, None])
    return out


def estimate(seq, group, cell, measures, nseq, threshold, names=None):
    """Enumerate only observed sequence/stratum/group cells; refit after dropping each sequence."""
    strata, ix = np.unique(cell, return_inverse=True)
    ix = ix.ravel()
    keys, pair_idx = np.unique(seq * len(strata) + ix, return_inverse=True)
    pair_idx = pair_idx.ravel()
    pair_seq, pair_cell = np.divmod(keys, len(strata))
    stats = np.zeros((len(keys), 2 + 2*len(measures)))
    for i, group_index in enumerate([True, False]):
        take = group == group_index
        selected = pair_idx[take]
        stats[:, i] = np.bincount(selected, minlength=len(keys))
        for k, quantity in enumerate(measures):
            stats[:, 2 + 2*k+i] = np.bincount(selected, weights=quantity[take], minlength=len(keys))
    full = np.zeros((len(strata), stats.shape[1]))
    np.add.at(full, pair_cell, stats)
    by_cell = contribution(full, threshold)
    summary = by_cell.sum(0)
    matched_count = summary[0]
    if matched_count == 0:
        raise ValueError('No overlap')
    point = summary[1:] / matched_count
    leave_one = np.empty((nseq, len(point)))
    # Pair indices are sorted by sequence and each affected stratum appears exactly once.
    starts = np.searchsorted(pair_seq, np.arange(nseq+1))
    for s in range(nseq):
        sl = slice(starts[s], starts[s+1])
        affected = pair_cell[sl]
        changed = contribution(full[affected] - stats[sl], threshold)
        new = summary + (changed - by_cell[affected]).sum(0)
        leave_one[s] = new[1:] / new[0]
    se = np.sqrt((nseq-1) * ((leave_one - leave_one.mean(0))**2).mean(0))
    if names is None:
        names = ('selected_minus_one_pp', 'selected_minus_neighbor_pp', 'teacher_confidence_difference')
    return {
        'threshold_each_group':threshold,'eligible_strata':int((by_cell[:,0]>0).sum()),
        'equalized_count_per_group':int(matched_count),'raw_transition_count':int(group.sum()),
        'raw_neighbor_count':int((~group).sum()),'transition_coverage':matched_count/group.sum(),
        'neighbor_coverage':matched_count/(~group).sum(),
        'results': {name: {'estimate':p,'jackknife_se':s,'ci95_normal':[p-1.96*s,p+1.96*s]} for name,p,s in zip(names,point,se)},
    }


def analyze(name):
    small, full, _ = inputs(name)
    data = full if name == 'LM1B' else small
    stem = 'commit_'+name.lower()+'_seed20261117'
    archive = read_npz(ARCHIVE / (stem+'.npz'))
    meta = read_json(ARCHIVE / (stem+'.json'))
    np.testing.assert_array_equal(data['y'], archive['y'])
    depth = meta['transition_output_depth']
    commit = archive['commit']
    y = data['y']
    valid = ~np.isin(y, [0,100,101,102,103] if name == 'LM1B' else [50256,50257])
    confidence = archive['confidence']
    interest = valid & np.isin(commit, [depth-1,depth,depth+1])
    seq, _ = np.where(interest)
    target = y[interest].astype(np.int64)
    group = commit[interest] == depth
    conf = confidence[interest].astype(np.float64)
    selected = (data['selected'][interest] == target).astype(float)
    measures = [100*(selected-(data[arm][interest] == target)) for arm in ['one','neighbor']]
    measures.append(conf)
    calibration_file = ('native_attention_neighbor_retention_10000.json' if name == 'LM1B'
                        else 'native_attention_owt_neighbor_retention_10000.json')
    old = read_json(ARCHIVE / calibration_file)
    calpath = Path(old['args']['frequency_reference'])
    assert digest(calpath) == old['source_sha256'][str(calpath)]
    SOURCES[str(calpath)] = digest(calpath)
    with np.load(calpath) as archive_cal:
        frequency = np.bincount(archive_cal['teacher_tokens'].ravel(), minlength=int(target.max())+1)[target]
    results = {}
    for bins in [1,5,10]:
        edges = np.quantile(confidence[valid], np.arange(1,bins)/bins)
        index = np.digitize(conf, edges)
        cell = bins*target+index
        if bins==5:
            coarse = index*4 + np.digitize(frequency, [1,3,11])
            results['frequency_conf5_same_seq'] = estimate(seq, group, coarse + 20*seq, measures, len(y), 1)
            if name=='OWT':
                np.testing.assert_allclose(results['frequency_conf5_same_seq']['results']['selected_minus_neighbor_pp']['estimate'],
                                           100*old['joint_matched']['5']['contrast'], atol=1e-8)
        for same_seq, minimum in [(False,1),(False,5),(True,1)]:
            key = f'token_conf{bins}'+('_same_seq' if same_seq else '')+f'_min{minimum}'
            strata = cell + (seq*(int(cell.max())+1) if same_seq else 0)
            results[key] = estimate(seq, group, strata, measures, len(y), minimum)
    return {'shape': list(y.shape), 'target_depth':depth,'sequence_seed':20261117,'strata':results}


if __name__ == '__main__':
    out = {d: analyze(d) for d in ('LM1B', 'OWT')}
    out['input_sha256'] = SOURCES
    out['source_sha256'] = {s:digest(OUT / s) for s in ['analyze.py','commit.py']}
    (OUT/'commit.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
