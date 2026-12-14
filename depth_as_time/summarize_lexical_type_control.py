"""Sensitivity to observed tokenizer form, without semantic or POS annotations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from depth_as_time.summarize_commit_retention import matched_moments, summarize_moments


def token_form(token):
    if token.startswith('##'): return 0
    if token.isalpha(): return 1
    if token.isdigit(): return 2
    if len(token) == 1 and not token.isalnum(): return 3
    return 4


def matched(delta, y, commit, confidence, frequency, forms):
    valid = ~np.isin(y, [0,100,101,102,103])
    left = valid & (commit == 7)
    right = valid & np.isin(commit, [6,8])
    edges = np.quantile(confidence[valid], np.arange(1,5)/5)
    strata = (np.digitize(confidence,edges)*4+np.digitize(frequency,[1,3,11]))*5+forms[y]
    m = matched_moments(delta, left, strata, left|right, confidence)
    w = m['weight']
    result = summarize_moments(m['transition_sum'],m['neighbor_sum'],w,w)
    result.update(effective_tokens_per_group=float(w.sum()),
                  transition_coverage=float(w.sum()/left.sum()), neighbor_coverage=float(w.sum()/right.sum()),
                  supported_sequences=int((w>0).sum()))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    root=Path(__file__).resolve().parent/'results/continuation_20261103'
    vocabulary=Path('/ddn/scratch/nyu/awg4562/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt')
    vocab=vocabulary.read_text().splitlines()
    assert len(vocab)==30522
    forms=np.array([token_form(t) for t in vocab])
    calibration=root.parent/'mechanism_audit/share_pilot_seed0/all/initial.npz'
    with np.load(calibration) as data: counts=np.bincount(data['teacher_tokens'].reshape(-1),minlength=30522)
    covariates=root/'commit_lm1b_seed20261117.npz'
    with np.load(covariates) as data: y,c,q=[data[k] for k in ('y','commit','confidence')]
    hashes={str(z):hashlib.sha256(z.read_bytes()).hexdigest() for z in (vocabulary,calibration,covariates,Path(__file__))}
    result={'protocol':'Secondary tokenizer-form sensitivity. Fixed original commit7 vs6/8; within-sequence confidence '
        'quintile x independent generated-frequency bin x five mutually exclusive tokenizer-form categories. '
        'Same min-count overlap weights/whole-sequence bootstrap. Categories are string properties, not semantics '
        'or POS; reduced overlap changes the evaluated population. No mediation or language-exclusivity claim.',
        'form_labels':['wordpiece continuation','alphabetic non-continuation','numeric non-continuation',
                       'single non-alphanumeric','other'], 'compressed':{},'native':{},'source_sha256':hashes}
    for step in a.steps:
        correct=[]
        for v in ('anchor6','anchor7'):
            path=root/f'quality_seed1_{step}_{v}.npz'
            with np.load(path) as data:
                np.testing.assert_array_equal(y,data['teacher_tokens'])
                correct.append(data['student_tokens']==y)
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        result['compressed'][str(step)]=matched(correct[0].astype(float)-correct[1],y,c,q,counts[y],forms)
    path=root/'native_selectivity_seed20261127/lm1b.npz'
    with np.load(path) as data:
        for mode in ('raw','oracle_whole_block_norm'):
            result['native'][mode]={}
            for metric in ('damage','retention_loss'):
                result['native'][mode][metric]=matched(data[f'primary_{mode}_{metric}'],data['y'],data['commit'],
                    data['confidence'],data['frequency'],forms)
    hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:result[k] for k in ('compressed','native')},indent=2))


if __name__=='__main__':main()
