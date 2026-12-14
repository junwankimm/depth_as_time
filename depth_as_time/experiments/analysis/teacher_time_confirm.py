"""Evaluate the fixed archive-derived clocks and lexical profiles on a new 128-query stream."""
from collections import defaultdict
import json

import numpy as np

from depth_as_time.experiments.analysis.teacher_time_lexical import events,two_stage
from depth_as_time.experiments.analysis.teacher_time_maps import OUT, choose, interval, stats
from depth_as_time.lib.paths import RESULTS


def main(ds,backend='gpu'):
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    folder=RESULTS/('onestep' if ds=='LM1B' else 'owt/onestep')
    with np.load(folder/'stats.npz') as a:s,t,saved=a['s_tokens'],a['t_tokens'],a['cross_steps']
    train,_=np.array_split(np.random.default_rng(61415).permutation(len(s)),2)
    def surface(a,b):
        raw,expected,_=stats(a,b,specials)
        return raw-expected
    cal=np.stack([surface(s[i],t[i]) for i in train]).mean(0)
    absolute=choose(cal)
    fixed=np.full(len(absolute),cal.mean(0).argmax())
    centered=cal-cal.mean(0)
    fwd,rev,two=choose(centered),choose(centered,True),two_stage(centered)
    keyfns={'word':lambda key:key[0], 'word_and_counts':lambda key:key}
    sums={name:defaultdict(list) for name in keyfns}
    for i in train:
        for key,_,teacher in events(s[i],t[i],specials):
            for name,get in keyfns.items():sums[name][get(key)].append(teacher)
    means={name:{k:np.mean(v,0) for k,v in groups.items()} for name,groups in sums.items()}
    tag='_cpu' if backend=='cpu' else ''
    source=OUT/f'{ds}_fresh128{tag}_61453.npz'
    assembled=OUT/f'{ds}_fresh128_cpu_assembled.npz'
    if backend=='cpu' and assembled.exists():source=assembled
    with np.load(source) as a:
        s,t=a['s_tokens'],a['t_tokens']
        np.testing.assert_array_equal(saved,a['cross_steps'])
        assert len(s)==(96 if ds=='LM1B' else 48)
    diff=np.stack([surface(a,b) for a,b in zip(s,t)])
    d=np.arange(len(absolute))
    delta=lambda arr,a,b:(arr[:,d,a]-arr[:,d,b]).mean(1)
    centered=diff-diff.mean(1,keepdims=True)
    total=delta(centered,fwd,rev)
    results={'backend':backend,'n':len(s),'absolute_forward_minus_fixed':interval(delta(diff,absolute,fixed)),
             'centered_forward_minus_reverse':interval(total),'centered_forward_minus_two_stage':interval(delta(centered,fwd,two))}
    ev=[events(a,b,specials) for a,b in zip(s,t)]
    for name,get in keyfns.items():
        covered=[]; denom=[]; paired=[]; swapped=[]
        for i,seq in enumerate(ev):
            all_paired=0.; hits=0; own_sum=0.; other_sum=0.
            for key,x,y in seq:
                own=(x*(y[fwd]-y[rev])).mean()
                all_paired+=own
                other=means[name].get(get(key))
                if other is not None:
                    hits+=1
                    own_sum+=own
                    other_sum+=(x*(other[fwd]-other[rev])).mean()
            assert abs(all_paired/s.shape[-1]-total[i])<1e-9
            covered.append(hits);denom.append(len(seq))
            paired.append(own_sum/s.shape[-1]);swapped.append(other_sum/s.shape[-1])
        primary=interval(np.subtract(paired,swapped))
        results[name]={'coverage':sum(covered)/sum(denom),'total_events':sum(denom),'covered_events':sum(covered),
                       'paired':interval(paired),'other_inputs':interval(swapped),'paired_minus_other':primary,
                       'ci_within_prespecified_0_1pp':max(abs(x) for x in primary['ci'])<.001}
    (OUT/f'{ds}_fresh128{tag}_confirmation.json').write_text(json.dumps(results,indent=2)+'\n')
    print(ds,results,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['gpu','cpu'],default='gpu')
    parser.add_argument('datasets',nargs='*',default=['LM1B','OWT'])
    args=parser.parse_args()
    for model in args.datasets:main(model,args.backend)
