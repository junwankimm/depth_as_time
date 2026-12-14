"""Validation-selected duplicate-feature baseline for cached horizon probes."""
import hashlib,json
from pathlib import Path
import numpy as np


def main():
    root=Path(__file__).resolve().parent/'results/continuation_20261103'
    out=root/'self_horizon_duplicate_control.json'
    if out.exists():raise FileExistsError(out)
    result={'protocol':'Secondary finite-control audit. Select baseline per target on validation R2 '
            'among B=[answer,rawh0], B+rawh0 and B+exactduplicateanswer. The latter is normalized layer12 '
            'and is bitwise equal to answer. Compare unchanged raw/normalized source fits against that '
            'selected baseline on held-out sequences. This controls these specific regularization '
            'reweightings, not every possible basis change within the baseline linear span. '
            'Endpoint excluded from horizon selection; no full advancing clock imposed.',
            'models':{},'source_sha256':{str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    for name in ('lm1b','owt'):
        paths=[root/f'self_horizon_{prefix}seed20261211'/name/'n128/summary.json' for prefix in ('','normalized_sources_')]
        original,normalized=[json.loads(p.read_text()) for p in paths]
        assert normalized['metadata']['source_transform']['endpoint_answer_bitwise_equal']
        raw=original['sources'];norm=normalized['sources'];base_names=['baseline','layer_0','layer_12']
        for j in range(9):
            for kind in ('baseline','layer_0'):
                np.testing.assert_allclose(raw[kind]['fits'][f'tau_{j}']['r2'],norm[kind]['fits'][f'tau_{j}']['r2'],atol=1e-12,rtol=0)
        best=[max(base_names,key=lambda k:norm[k]['fits'][f'tau_{j}']['validation_r2']) for j in range(8)]
        models={'baseline_by_target':best,'source_kinds':{}}
        n=len(norm['baseline']['fits']['tau_0']['per_sequence_sse'])
        weights=np.random.default_rng(20261223).multinomial(n,np.full(n,1/n),size=5000)
        for kind,sources in [('raw',raw),('normalized',norm)]:
            layers=[]
            for depth in range(13):
                val=[];test=[];cis=[]
                for j in range(8):
                    key=f'tau_{j}';b=norm[best[j]]['fits'][key];a=sources[f'layer_{depth}']['fits'][key]
                    np.testing.assert_allclose(a['sst'],b['sst'],atol=1e-10,rtol=1e-12)
                    val.append(a['validation_r2']-b['validation_r2']);test.append(a['r2']-b['r2'])
                    boot=weights@(np.array(b['per_sequence_sse'])-np.array(a['per_sequence_sse']))/(weights@np.array(b['per_sequence_sst']))
                    cis.append(np.quantile(boot,[.025,.975]).tolist())
                j=int(np.argmax(val))
                layers.append({'depth':depth,'validation_delta_r2':val,'test_delta_r2':test,'test_sequence_ci95':cis,
                    'validation_selected_tau':j/8,'selected_test_delta_r2':test[j],'selected_test_ci95':cis[j]})
            models['source_kinds'][kind]=layers
        result['models'][name]=models
        result['source_sha256'].update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({name:{kind:[(r['depth'],r['validation_selected_tau'],round(r['selected_test_delta_r2'],5)) for r in layers]
                 for kind,layers in row['source_kinds'].items()} for name,row in result['models'].items()})


if __name__=='__main__':main()
