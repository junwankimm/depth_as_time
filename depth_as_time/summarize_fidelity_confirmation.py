"""Audit the two checkpoint pairs fixed before fresh-noise confirmation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_commit_retention import matched_moments, summarize_moments


def main():
    root=Path(__file__).resolve().parent/'results/continuation_20261103/matched_fidelity_confirm_seed20261219'
    out=root/'confirmation_summary.json'
    if out.exists(): raise FileExistsError(out)
    result={'protocol':'Checkpoint pairs selected on earlier noise, fixed before fresh seed20261219. '
            'No reselection on confirmation. Primary within-sequence confidence5 x fixed independent '
            'generated-frequency overlap contrast. Intervals resample complete fresh sequences, conditional '
            'on trained checkpoints/calibration; no training-run uncertainty, causal mediation, or '
            'formal fidelity equivalence. Different training budgets remain explicit.',
            'models':{},'source_sha256':{str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    for name,variants,steps,depth,specials in [('lm1b',['anchor6','anchor7'],[10000,60000],7,[0,100,101,102,103]),
                                              ('owt',['anchor4','anchor5'],[3000,10000],5,[50256])]:
        covpath=root/f'{name}_covariates.npz';sources=[covpath]
        with np.load(covpath) as data: y,commit,confidence=[data[k] for k in ('y','commit','confidence')]
        evals=[];correct=[]
        for side,variant,step in zip(['first','second'],variants,steps):
            path=root/f'{name}_{side}.json';sources.append(path)
            d=json.loads(path.read_text());m=d['models'][variant]
            assert d['args']['seed']==20261219 and m['step']==step
            path=root/f'{name}_{side}_{variant}.npz';sources.append(path)
            with np.load(path) as data:
                np.testing.assert_array_equal(y,data['teacher_tokens'])
                c=data['student_tokens']==y
                np.testing.assert_allclose(c.mean(),m['agreement'],rtol=0,atol=1e-15)
                correct.append(c)
            evals.append(m)
        for k in ('teacher','training_seed','donor','fold_batch_size','hidden_weight','parameters'):
            assert evals[0][k]==evals[1][k], k
        path=root/f'{name}_covariates.json';sources.append(path)
        assert all(json.loads(path.read_text())['controls'].values())
        path=root/f'{name}_retention.json';sources.append(path)
        saved=json.loads(path.read_text());calpath=Path(saved['args']['frequency_reference']);sources.append(calpath)
        with np.load(calpath) as data: cal=data['teacher_tokens']
        frequency=np.bincount(cal.reshape(-1),minlength=int(y.max())+1)[y]
        delta=correct[0].astype(float)-correct[1]
        valid=~np.isin(y,specials);left=valid&(commit==depth);right=valid&np.isin(commit,[depth-1,depth+1])
        edges=np.quantile(confidence[valid],np.arange(1,5)/5)
        strata=np.digitize(confidence,edges)*4+np.digitize(frequency,[1,3,11])
        moments=matched_moments(delta,left,strata,left|right,confidence);w=moments['weight']
        primary=summarize_moments(moments['transition_sum'],moments['neighbor_sum'],w,w)
        for key in ('contrast','contrast_ci95','transition_gain','neighbor_gain'):
            np.testing.assert_allclose(primary[key],saved['joint_matched']['5'][key],rtol=0,atol=1e-12)
        rng=np.random.default_rng(20261221);n=len(y);ix=rng.integers(n,size=(5000,n))
        seq=delta.mean(1);kl=np.array(evals[0]['per_sequence_kl'])-np.array(evals[1]['per_sequence_kl'])
        result['models'][name]={'variants':variants,'steps':steps,'n':n,'length':y.shape[1],
            'agreement':[m['agreement'] for m in evals],'kl':[m['kl'] for m in evals],
            'overall_agreement_difference':float(seq.mean()),'overall_agreement_ci95':np.quantile(seq[ix].mean(1),[.025,.975]).tolist(),
            'kl_difference':float(kl.mean()),'kl_difference_ci95':np.quantile(kl[ix].mean(1),[.025,.975]).tolist(),
            'primary':saved['joint_matched']['5'],'all_commit_groups':saved['by_commit'],
            'frequency_calibration_shape':list(cal.shape),'exact_checks':'Native head, archived teacher tokens, parameter counts, source recipes and independently recomputed primary contrast passed.'}
        result['source_sha256'].update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{j:v[j] for j in ['overall_agreement_difference','overall_agreement_ci95','primary']} for k,v in result['models'].items()},indent=2))


if __name__=='__main__':main()
