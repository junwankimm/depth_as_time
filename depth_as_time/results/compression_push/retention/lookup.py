"""Fidelity ceiling for token corrections allowed to depend on position or adjacent predictions."""
import json
from pathlib import Path

import numpy as np

from analyze import OUT, SOURCES, digest, inputs, vocab


def keys(x, kind, size):
    if kind == 'one':
        return x.astype(np.int64).ravel()
    if kind == 'position':
        context = np.arange(x.shape[1], dtype=np.int64)
    elif kind == 'position_octile':
        context = np.arange(x.shape[1], dtype=np.int64) * 8 // x.shape[1]
    elif kind == 'both_neighbors':
        left = np.full(x.shape, size, dtype=np.int64)
        right = left.copy()
        left[:, 1:] = x[:, :-1]
        right[:, :-1] = x[:, 1:]
        context = left * (size + 1) + right
        assert (size + 1)**2 * size**2 < np.iinfo('int64').max
    elif kind in ('previous', 'next'):
        context = np.full(x.shape, size, dtype=np.int64)
        if kind == 'previous':
            context[:, 1:] = x[:, :-1]
        else:
            context[:, :-1] = x[:, 1:]
    else:
        raise ValueError(kind)
    return (context * size + x).ravel()


def fit(src, y, size):
    joint, n = np.unique(src * size + y.ravel(), return_counts=True)
    src, tok = np.divmod(joint, size)
    sort = np.lexsort((tok, src % size != tok, -n, src))
    sorted_src = src[sort]
    winners = sort[np.r_[True, sorted_src[1:] != sorted_src[:-1]]]
    return src[winners], tok[winners], int(n[winners].sum())


def evaluate(kind, discovery, evaluation, size):
    dkeys = keys(discovery['one'], kind, size)
    ekeys = keys(evaluation['one'], kind, size)
    source, targets, _ = fit(dkeys, discovery['y'], size)
    idx = np.minimum(np.searchsorted(source, ekeys), len(source)-1)
    guess = evaluation['one'].ravel().copy()
    covered = source[idx] == ekeys
    guess[covered] = targets[idx[covered]]
    _, _, best = fit(ekeys, evaluation['y'], size)
    total = guess.size
    exact = int((guess == evaluation['y'].ravel()).sum())
    baseline = int((evaluation['one'] == evaluation['y']).sum())
    selected = int((evaluation['selected'] == evaluation['y']).sum())
    return {'discovery_fitted_gain_pp':100*(exact-baseline)/total, 'fraction_with_lookup_entry':covered.mean(),
            'test_oracle_gain_pp':100*(best-baseline)/total,'test_oracle_over_exception_improvement':(best-baseline)/(selected-baseline)}


if __name__ == '__main__':
    out = {}
    for name in ('LM1B','OWT'):
        disc,evaluation,_ = inputs(name)
        size = len(vocab(name)[0])
        out[name] = {x:evaluate(x,disc,evaluation,size) for x in ['one','position_octile','position','previous','next','both_neighbors']}
    out['sources_sha256'] = SOURCES
    out['analysis_sha256'] = {s:digest(OUT/s) for s in ['lookup.py','analyze.py']}
    (OUT/'lookup.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
