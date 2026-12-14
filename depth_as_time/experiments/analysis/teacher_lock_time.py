"""Does native depth improve held-out teacher timing and verification over endpoint difficulty?"""
import argparse
import json

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

from depth_as_time.experiments.analysis.teacher_time_maps import OUT,interval
from depth_as_time.lib.paths import RESULTS


def rho(x,y):
    a=rankdata(x);b=rankdata(y)
    if np.ptp(a)==0 or np.ptp(b)==0:return np.nan
    return np.corrcoef(a,b)[0,1]


def lookup(target,ids,mask,train,apply):
    v=ids.max()+1
    sample=ids[train][mask[train]]
    key=np.bincount(sample,minlength=v)
    outcomes=target[train][mask[train]]
    sums=np.bincount(sample,weights=outcomes,minlength=v)
    pred=(sums+16*outcomes.mean())/(key+16)
    return np.stack([np.log1p(key[ids[apply]]),pred[ids[apply]]],axis=-1)


def endpoint_features(a,y,mask,learn,test):
    # The training lexical target statistic for any sequence comes only from other sequences.
    sub=np.zeros((*a['y'].shape,2))
    left,right=np.array_split(learn,2)
    for fit,predict in [(left,right),(right,left),(learn,test)]:
        sub[predict]=lookup(y,a['y'],mask,fit,predict)
    return np.concatenate([np.stack([a['conf'],a['ent'],a['pos']/a['pos'].shape[1]],axis=-1),sub],axis=-1)


def task(a,target,mask,train,test,kind):
    X=endpoint_features(a,target,mask,train,test)
    predictions={'confidence':1.-a['conf'][test]}
    for label,features in [('endpoint',X),('plus_depth',np.dstack([X,a['commit']]))]:
        model=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=15,min_samples_leaf=40,
                                             l2_regularization=2.,early_stopping=False,random_state=0)
        model.fit(features[train][mask[train]],target[train][mask[train]])
        predictions[label]=model.predict(features[test].reshape(-1,features.shape[-1])).reshape(mask[test].shape)
    result={}
    scores={}
    for name,pred in predictions.items():
        rank=[]; p20=[];loss=[]
        for row,seq in enumerate(test):
            valid=mask[seq]; obs=target[seq,valid]; p=pred[row,valid]
            rank.append(rho(obs,p));loss.append(np.mean((obs-p)**2))
            budget=max(1,round(.2*len(obs)))
            # Deterministic stable tie order within every policy.
            selected=np.argsort(-p,kind='stable')[:budget]
            p20.append(np.mean(obs[selected]))
        scores[name]=dict(rank=rank,flag=p20,loss=loss)
        result[name]={'mean_within_sequence_spearman':interval(rank)}
        if kind=='disagreement':result[name]['error_fraction_among_flagged_20pct']=interval(p20)
        if name!='confidence':result[name]['mean_squared_error']=interval(loss)
    for baseline in ('confidence','endpoint'):
        pair={k:np.array(scores['plus_depth'][k])-scores[baseline][k] for k in scores['plus_depth']}
        row={'gain_spearman':interval(pair['rank'])}
        if kind=='disagreement':row['gain_error_fraction_flagged']=interval(pair['flag'])
        if baseline=='endpoint':
            var=target[test][mask[test]].var()
            row['gain_r2_fixed_test_variance']=interval(-pair['loss']/var)
        result['plus_depth_minus_'+baseline]=row
    return result


def main(ds):
    with np.load(RESULTS/'commit'/ds.lower()/'stats.npz') as data:
        a={k:data[k] for k in data.files}
    train,test=np.array_split(np.random.default_rng(61415).permutation(len(a['y'])),2)
    special=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    valid=~np.isin(a['y'],special)
    same=a['y']==a['y_t']
    lock=a['t_lock']/127.
    result={'n_train':len(train),'n_test':len(test),'teacher_steps':128}
    for k,m in [('all',valid),('same_endpoint',valid&same)]:
        result['timing_'+k]=task(a,lock,m,train,test,'timing')
        result['timing_'+k]['raw_depth_time_correlation']=interval([rho(a['commit'][s,m[s]],lock[s,m[s]]) for s in test])
    result['error_triage']=task(a,(~same).astype(float),valid,train,test,'disagreement')
    result['error_rate']=float((~same[test])[valid[test]].mean())
    (OUT/f'{ds}_archive_timing.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(ds,{k:v['plus_depth_minus_endpoint'] for k,v in result.items() if isinstance(v,dict)},flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", nargs="*", default=["LM1B", "OWT"], choices=["LM1B", "OWT"])
    for ds in p.parse_args().datasets:
        main(ds)
