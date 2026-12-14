"""Original matched-fidelity pairs on their fixed fresh sequences, with lexical matching."""
import json
from pathlib import Path

import numpy as np

from analyze import ARCHIVE, OUT, SOURCES, digest, read_json, read_npz
from commit import estimate


def analyze(name):
    base = ARCHIVE / 'matched_fidelity_confirm_seed20261219'
    saved = read_json(base / f'{name}_retention.json')
    args = saved['args']
    cov = read_npz(base / f'{name}_covariates.npz')
    first = read_npz(Path(args['first']).resolve())
    second = read_npz(Path(args['second']).resolve())
    y = cov['y']
    for arm in (first, second):
        np.testing.assert_array_equal(arm['teacher_tokens'], y)
    calpath = Path(args['frequency_reference'])
    assert digest(calpath) == saved['source_sha256'][str(calpath)]
    SOURCES[str(calpath)] = digest(calpath)
    with np.load(calpath) as ref:
        counts = np.bincount(ref['teacher_tokens'].ravel(), minlength=int(y.max())+1)
    valid = ~np.isin(y, [int(i) for i in args['special_ids'].split(',')])
    depth = args['transition']
    c = cov['commit']
    conf = cov['confidence']
    use = valid & np.isin(c, [depth-1, depth, depth+1])
    seq, _ = np.where(use)
    confidence = conf[use].astype(float)
    target = y[use].astype(np.int64)
    group = c[use] == depth
    delta = 100*((first['student_tokens'][use] == target).astype(float) - (second['student_tokens'][use] == target))
    def run(cell, threshold=1, sub=None):
        if sub is None:
            sub = np.ones(len(cell), dtype=bool)
        return estimate(seq[sub], group[sub], cell[sub], [delta[sub], confidence[sub]], len(y), threshold,
                        ('selected_minus_neighbor_pp', 'confidence_difference'))
    out = {}
    for bins in [1,5,10]:
        q = np.digitize(confidence,np.quantile(conf[valid],np.arange(1,bins)/bins))
        coarse = q*4 + np.digitize(counts[target], [1,3,11])
        exact = q + bins*target
        for within in (False,True):
            fid = coarse + ((coarse.max()+1)*seq if within else 0)
            ids = exact + ((exact.max()+1)*seq if within else 0)
            _, idx = np.unique(ids, return_inverse=True)
            idx = idx.ravel()
            ng = np.bincount(idx[group], minlength=idx.max()+1)
            nn = np.bincount(idx[~group], minlength=idx.max()+1)
            overlap = np.minimum(ng,nn)[idx] > 0
            case = {'coarse_all':run(fid),'coarse_on_exact_support':run(fid,sub=overlap),'exact_min1':run(ids)}
            if not within:
                case['exact_min5'] = run(ids,threshold=5)
            out[f'confidence_bins{bins}_same_sequence{within}'] = case
            if bins == 5 and within:
                np.testing.assert_allclose(case['coarse_all']['results']['selected_minus_neighbor_pp']['estimate'],
                                           100*saved['joint_matched']['5']['contrast'], rtol=0, atol=1e-8)
                assert case['coarse_all']['equalized_count_per_group'] == saved['joint_matched']['5']['effective_tokens_per_group']
    return out


if __name__ == '__main__':
    out = {s: analyze(s) for s in ('lm1b','owt')}
    out['sources'] = SOURCES
    out['analysis_sha256'] = {s:digest(OUT/s) for s in ['analyze.py','commit.py','fresh.py']}
    (OUT/'fresh.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
