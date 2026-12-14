"""Normalize nested-probe gains by the baseline's unexplained variance."""
import hashlib
import json
from pathlib import Path
import numpy as np


def residual_gain(baseline_sse, augmented_sse):
    baseline_sse, augmented_sse = np.asarray(baseline_sse), np.asarray(augmented_sse)
    if np.any(baseline_sse <= 0):
        raise ValueError('Residual normalization requires positive baseline error')
    return 1 - augmented_sse / baseline_sse


def main():
    # Independent algebra fixtures, including a harmful added-feature fit.
    np.testing.assert_allclose(residual_gain([4., 4.], [2., 6.]), [.5, -.5])
    root = Path(__file__).resolve().parent/'results/continuation_20261103'
    out = root/'self_horizon_headroom_sensitivity.json'
    if out.exists():
        raise FileExistsError(out)
    result = {'protocol': 'Secondary headroom sensitivity on unchanged fitted self-horizon probes. '
              'Relative residual-error reduction = 1-SSE_augmented/SSE_baseline = '
              'DeltaR2/(1-R2_baseline). Same train/validation/test splits and regularizers. '
              'Horizon selected only on validation relative residual reduction among tau0:.125:.875; '
              'tau1 exact answer identity excluded. Whole-test-sequence bootstrap conditions on fitted '
              'probes and each selected horizon. All rows, negatives and baseline errors retained. '
              'This is no causal information measure, new fit or nonlinear clock test.',
              'models':{}, 'sha256':{str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    for name in ('lm1b','owt'):
        path = root/'self_horizon_seed20261211'/name/'n128/summary.json'
        d = json.loads(path.read_text()); sources = d['sources']; b = sources['baseline']['fits']
        taus = d['config']['tau_grid'][:8]
        rng = np.random.default_rng(20261221)
        n = len(b['tau_0']['per_sequence_sse'])
        weights = rng.multinomial(n,np.full(n,1/n),size=5000)
        layers = []
        for depth in range(13):
            fits = sources[f'layer_{depth}']['fits']; val=[]; test=[]; intervals=[]
            for j in range(8):
                key=f'tau_{j}'; base=b[key]; full=fits[key]
                np.testing.assert_allclose(base['sst'],full['sst'],rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(base['sse'],sum(base['per_sequence_sse']),rtol=1e-12)
                np.testing.assert_allclose(full['sse'],sum(full['per_sequence_sse']),rtol=1e-12)
                gain=float(residual_gain(base['sse'],full['sse']))
                np.testing.assert_allclose(gain,(full['r2']-base['r2'])/(1-base['r2']),rtol=1e-10,atol=1e-12)
                v=float(residual_gain(1-base['validation_r2'],1-full['validation_r2']))
                boot=residual_gain(weights@np.array(base['per_sequence_sse']),weights@np.array(full['per_sequence_sse']))
                val.append(v);test.append(gain);intervals.append(np.quantile(boot,[.025,.975]).tolist())
            selected=int(np.argmax(val))
            layers.append({'depth':depth,'validation_residual_gain':val,'test_residual_gain':test,
                           'test_sequence_interval95':intervals,'selected_index':selected,
                           'selected_tau':taus[selected], 'selected_test_residual_gain':test[selected],
                           'selected_test_interval95':intervals[selected]})
        result['models'][name]={'tau_grid':taus,'layers':layers,
            'baseline_test_sse':[b[f'tau_{j}']['sse'] for j in range(8)],
            'baseline_test_r2':[b[f'tau_{j}']['r2'] for j in range(8)]}
        result['sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:[(r['depth'],r['selected_tau'],r['selected_test_residual_gain']) for r in v['layers']]
                      for k,v in result['models'].items()}))


if __name__=='__main__': main()
