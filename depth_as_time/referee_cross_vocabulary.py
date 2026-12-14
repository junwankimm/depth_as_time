"""Test whether student–teacher mean time transfers across English tokenizers and corpora."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

from depth_as_time.referee_paths import OUT, ROOT, interval
from depth_as_time.referee_lexical_forecast import corr,lexicon,ridge


def token_map(ds):
    hub=Path(os.environ['HF_HOME'])/'hub'
    if ds=='LM1B':
        path=hub/'models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt'
        vocab={s:i for i,s in enumerate(path.read_text().splitlines())}
    else:
        path=hub/'models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/vocab.json'
        vocab={s[1:]:i for s,i in json.loads(path.read_text()).items() if s.startswith('Ġ')}
    return {s:i for s,i in vocab.items() if re.fullmatch('[a-z]{2,}',s)},sha256(path.read_bytes()).hexdigest()


def tables(ds):
    folder=ROOT/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    with np.load(folder/'stats.npz') as f:s,t=f['s_tokens'],f['t_tokens']
    cal,test=np.array_split(np.random.default_rng(61415).permutation(len(s)),2)
    v=30522 if ds=='LM1B' else 50258
    return {name:lexicon(arr,specials,v) for name,arr in [('student',s[cal]),('student_test',s[test]),('teacher',t[cal]),('target',t[test])]}


def main():
    corpus=['LM1B','OWT']
    lookup={k:token_map(k) for k in corpus}
    words=sorted(lookup['LM1B'][0].keys()&lookup['OWT'][0].keys())
    ids={ds:np.array([lookup[ds][0][w] for w in words]) for ds in corpus}
    data={ds:tables(ds) for ds in corpus}
    result={'tokenizer_sha256':{ds:lookup[ds][1] for ds in corpus},'shared_initial_strings':len(words)}
    for source,target in [corpus,corpus[::-1]]:
        def get(ds,key):
            n,x=data[ds][key];return n[ids[ds]],x[ids[ds]]
        ns,xs=get(source,'student')
        nz,xt=get(target,'student')
        nc,tc=get(target,'teacher')
        nt,yt=get(target,'target')
        folds=np.random.default_rng(61448).integers(0,2,len(words))
        observed=(ns>=5)&(nz>=5)
        use=observed&(nt>=5)
        static=[0,2,3,4,5,6,7]
        base=np.column_stack([xs[:,static],xt[:,static]])
        preds={}
        for label,x in [('static',base),('plus_source',np.column_stack([base,xs[:,1]])),
                        ('plus_target',np.column_stack([base,xt[:,1]])),('plus_both',np.column_stack([base,xs[:,1],xt[:,1]]))]:
            pred=np.zeros(len(words))
            for j in [0,1]:
                fit=observed&(nc>=5)&(folds!=j)
                h=use&(folds==j)
                pred[h]=ridge(x[fit],tc[fit,1],x[h])
            preds[label]=pred[use]
        y=yt[use,1]
        r={'types':int(use.sum()),'raw_source_student_to_target_teacher':corr(xs[use,1],y),
            'predictions':{k:{'spearman':corr(v,y),'mae':float(np.abs(v-y).mean())} for k,v in preds.items()}}
        for a,b in [('static','plus_source'),('plus_target','plus_both')]:
            r[b+'_mae_gain_over_'+a]=interval(np.abs(preds[a]-y)-np.abs(preds[b]-y))
        for label,from_key,to_key in [('teacher_to_teacher','teacher','target'),('student_to_student','student','student_test')]:
            ni,ai=get(source,from_key);nj,aj=get(target,to_key);keep=(ni>=5)&(nj>=5)
            r[label]={'types':int(keep.sum()),'rho':corr(ai[keep,1],aj[keep,1])}
        result[source+'_to_'+target]=r
    # Pick illustrative surface strings using only student calibration counts.
    # Frequencies are normalized before taking the minimum across corpora.
    common_mass=np.minimum.reduce([data[ds]['student'][0][ids[ds]]/data[ds]['student'][0].sum() for ds in corpus])
    examples=[]
    for j in np.argsort(-common_mass,kind='stable')[:10]:
        row={'string':words[j]}
        for ds in corpus:
            k=ids[ds][j]
            row[ds]={}
            for label in ['student','target']:
                n,stats=data[ds][label]
                row[ds][label]={'occurrences':int(n[k]),'mean_first_visit_normalized':float(stats[k,1])}
        examples.append(row)
    result['frequent_surface_forms']=examples
    (OUT/'cross_vocabulary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
