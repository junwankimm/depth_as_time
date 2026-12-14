"""Paired raw effects for changing the trained clock rate and using the partial step."""
import json
import numpy as np

from depth_as_time.referee_paths import OUT


def load(name):
    return json.loads((OUT/name).read_text())


def main():
    seeds=[61417,61418]
    docs=[load(f'clock_{s}.json') for s in seeds]
    assert docs[0]['weight_sha256']==docs[1]['weight_sha256']
    clock=sum((x['rows'] for x in docs),[]); hand=sum((load(f'handoff_{s}.json') for s in seeds),[])
    budgets=sum((load(f'budget_{s}.json') for s in seeds),[])
    n=len(clock)//2
    rng=np.random.default_rng(61421)
    draws=np.column_stack([rng.integers(0,n,(4000,n)),n+rng.integers(0,n,(4000,n))])
    def summary(v):
        v=np.asarray(v)
        return {'mean':float(v.mean()),'by_seed':[float(x.mean()) for x in np.array_split(v,2)],
                'ci':np.quantile(v[draws].mean(1),[.025,.975]).tolist()}
    def ratio(u,v):
        u,v=map(np.asarray,(u,v))
        return {'mean':float(u.sum()/v.sum()),'by_seed':[float(a.sum()/b.sum()) for a,b in zip(np.array_split(u,2),np.array_split(v,2))],
                'ci':np.quantile(u[draws].sum(1)/v[draws].sum(1),[.025,.975]).tolist()}
    names=clock[0]['first'].keys()
    first={k:{h:np.asarray([r['first'][k][h] for r in clock]) for h in ('0.5','0.6','0.75','1.0')} for k in names}
    out={'n':2*n,'seeds':seeds,'checkpoint_hashes':docs[0]['weight_sha256'],
         'first_stage':{k:{h:{'kl':summary(v[:,0]),'acc':summary(v[:,1])} for h,v in byh.items()} for k,byh in first.items()}}
    out['first_stage_interactions']={}
    for late,early in [('fin8','fin12'),('ctrl8','ctrl12')]:
        kl_early=first[late]['0.5'][:,0]-first[early]['0.5'][:,0]
        kl_late=first[early]['0.75'][:,0]-first[late]['0.75'][:,0]
        q={'early_correct_advantage':summary(kl_early),'late_correct_advantage':summary(kl_late),'sum_kl_interaction':summary(kl_early+kl_late)}
        for group,count in [('preference','different'),('pref_excluding_endpoint','sub')]:
            a,b=[np.array([r[group][k] for r in clock]) for k in (late,early)]
            denom=np.array([r[count] for r in clock])
            q[group]={'positions':int(denom.sum()),'proportion':float(denom.sum()/(2*n*128)),
                      'early_model_picks_early':ratio(b[:,0],denom),'early_model_picks_late':ratio(b[:,1],denom),
                      'late_model_picks_early':ratio(a[:,0],denom),'late_model_picks_late':ratio(a[:,1],denom),
                      'late_minus_early_preference_change':ratio(a[:,1]-a[:,0]-(b[:,1]-b[:,0]),denom)}
        for idx,count in enumerate(['different','neither_final']):
            num=[r['pair_ranking'][late][idx]-r['pair_ranking'][early][idx] for r in hand]
            q['relative_logits_'+count]=ratio(num,[r[count] for r in hand])
        out['first_stage_interactions'][late+'_vs_'+early]=q
    second={k:np.asarray([r['second'][k] for r in clock]) for k in clock[0]['second']}
    second.update({k:np.asarray([r[k] for r in budgets]) for k in budgets[0]})
    out['half_handoff']={k:{'kl':summary(v[:,0]),'acc':summary(v[:,1])} for k,v in second.items()}
    out['own_short_minus_controls']={k:summary(second['fin12_own_short'][:,1]-second[k][:,1]) for k in
          ['fin12_own_full','ctrl12_own_short','native_9_9','native_12_6','native_half','native_one']}
    out['frozen_handoff_by_rate']={}
    for h in ('0.5','0.75'):
        out['frozen_handoff_by_rate'][h]={k:{'kl':summary([r['handoff'][h][k][0] for r in hand]),
                                             'acc':summary([r['handoff'][h][k][1] for r in hand])} for k in hand[0]['handoff'][h]}
    for col,k in [(0,'kl'),(1,'acc')]:
        sign=1 if col==0 else -1
        e=np.array([r['handoff']['0.5']['fin8'][col]-r['handoff']['0.5']['fin12'][col] for r in hand])*sign
        l=np.array([r['handoff']['0.75']['fin12'][col]-r['handoff']['0.75']['fin8'][col] for r in hand])*sign
        out['frozen_interaction_'+k]={'early_correct_advantage':summary(e),'late_correct_advantage':summary(l),
                                     'sum_interaction':summary(e+l)}
    (OUT/'clock_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
