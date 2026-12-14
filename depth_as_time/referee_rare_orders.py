"""Separate order shared by particular inputs from the usual lexical order of a word pair."""
import json
from collections import Counter,defaultdict

import numpy as np

from depth_as_time.referee_paths import ROOT,OUT,interval


def events(s,t,specials):
    out=[];times=[]
    for pos,(a,b) in enumerate(zip(s.T,t.T)):
        exclude={a[0],a[-1],b[0],b[-1],*specials}
        ai={int(k):i for i,k in reversed(list(enumerate(a))) if k not in exclude}
        bi={int(k):i for i,k in reversed(list(enumerate(b))) if k not in exclude}
        times.extend(bi.items())
        same=sorted(ai.keys() & bi.keys())
        for ix,i in enumerate(same):
            for j in same[ix+1:]:
                out.append((pos,(i,j),ai[i]<ai[j],bi[i]<bi[j]))
    return out,times


def main(ds):
    folder=ROOT/'results'/('onestep' if ds=='LM1B' else 'owt/onestep')
    with np.load(folder/'stats.npz') as f:s,t=f['s_tokens'],f['t_tokens']
    train,test=np.array_split(np.random.default_rng(61415).permutation(len(s)),2)
    specials=[0,100,101,102,103] if ds=='LM1B' else [50256,50257]
    pairwise=defaultdict(list);counts=Counter();sums=Counter()
    for seq in train:
        ev,times=events(s[seq],t[seq],specials)
        for _,pair,_,target in ev:pairwise[pair].append(target)
        for token,time in times:counts[token]+=1;sums[token]+=time
    average=sum(sums.values())/sum(counts.values())
    mean=lambda token:(sums[token]+8*average)/(counts[token]+8)
    totals=Counter();testrows=[];by_pair=defaultdict(list)
    for seq in test:
        ev,_=events(s[seq],t[seq],specials);correct=[];lexical=[]
        for pos,pair,student,teacher in ev:
            first,second=pair
            typical=float(mean(first)<mean(second)) if mean(first)!=mean(second) else .5
            if pair in pairwise:
                # Use only discovery sequences for lexical order prediction.
                pref=np.mean(pairwise[pair]);typical=float(pref>.5) if pref!=.5 else typical
                totals['seen_pairs']+=1
            correct.append(float(student==teacher))
            lexical.append(typical if teacher else 1-typical)
            by_pair[pair].append((seq,pos,student,teacher))
        if ev:
            testrows.append([np.mean(correct),np.mean(lexical)])
        totals['test_pair_events']+=len(ev)
    ctr=Counter();actual=[];lexnull=[]
    for pair,rows in by_pair.items():
        if len({v[0] for v in rows})<2:continue
        for seq,pos,x,y in rows:
            other=[tgt for k,_,_,tgt in rows if k!=seq]
            actual.append(x==y);lexnull.append(np.mean(np.asarray(other)==x))
        ctr['repeated_keys']+=1;ctr['covered_pair_events']+=len(rows)
    v=np.array(testrows)
    result={'counts':dict(totals|ctr),'eligible_sequences':len(v),
            'observed_concordance':interval(v[:,0]),'lexical_predictor':interval(v[:,1]),
            'paired_advantage_over_lexical_baseline':interval(v[:,0]-v[:,1]),
            'same_exact_pair_across_different_sequences_observed':float(np.mean(actual)),
            'same_pair_different_sequence_expected':float(np.mean(lexnull)),
            'conditioning':'Per-sequence average of pair events for predictive comparison. Exact-pair control is event-weighted on covered pairs.'}
    (OUT/f'{ds}_rare_order.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ds,result,flush=True)
if __name__=='__main__':
    for ds in ('LM1B','OWT'):main(ds)
