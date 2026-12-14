"""Reconstruct paired metrics and fingerprint the new evidence and its input archives."""
from hashlib import sha256
from itertools import combinations_with_replacement, permutations
import json
from pathlib import Path
import re

import numpy as np

from depth_as_time.referee_paths import OUT,ROOT,choose,stats


def digest(path):
    with path.open('rb') as handle:
        h=sha256()
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    # Match DP and the conditional-permutation expectation to exhaustive small enumerations.
    a=np.random.default_rng(42).normal(size=(3,5))
    for reverse in [False,True]:
        paths=[v[::-1] if reverse else v for v in combinations_with_replacement(range(5),3)]
        assert np.isclose(max(sum(a[i,j] for i,j in enumerate(v)) for v in paths),a[np.arange(3),choose(a,reverse)].sum())
    s=np.array([[0],[4],[5],[4],[9]]); t=np.array([[1],[4],[4],[5],[8]])
    _,expected,_=stats(s,t,[])
    perms=[stats(s,np.r_[t[:1],np.array(v)[:,None],t[-1:]],[])[0] for v in permutations(t[1:-1,0])]
    np.testing.assert_allclose(np.mean(perms,0),expected)
    for p in OUT.glob('*.json'):
        data=read(p)
        assert 'NaN' not in json.dumps(data,allow_nan=False)
    summary=read(OUT/'clock_summary.json')
    assert summary['checkpoint_hashes']['ctrl12']==summary['checkpoint_hashes']['ctrl8']
    quality=read(OUT/'clock_quality.json')
    models=quality['models']
    reference=read(ROOT/'results/continuation_20261103/real_reference_mmd/summary.json')
    assert reference['n_real']==quality['real_n']==2048
    assert abs(reference['sigma2']-558.0770202947108)<1e-6
    ids={}
    for seed in [61417,61418]:
        clock=read(OUT/f'clock_{seed}.json')
        assert clock['weight_sha256']==summary['checkpoint_hashes']
        assert set(clock['training_updates'].values())=={15000}
        hand=read(OUT/f'handoff_{seed}.json')
        with np.load(OUT/f'clock_{seed}_tokens.npz') as c,np.load(OUT/f'budget_{seed}.npz') as b:
            np.testing.assert_array_equal(c['reference_two'],b['reference_two'])
            np.testing.assert_array_equal(c['ctrl8'],c['ctrl12'])
            for k in models:ids.setdefault(k,[]).append(c[k] if k in c else b[k])
            for j,(first,second) in enumerate(zip(clock['rows'],hand)):
                for k in ['fin8','fin10','fin12','ctrl8','ctrl12','native_full']:
                    np.testing.assert_allclose(first['second'][k],second['handoff']['0.5'][k],rtol=0,atol=0)
                    np.testing.assert_allclose(first['second'][k][1],(c[k][j]==c['reference_two'][j]).mean(),rtol=0,atol=0)
    for k,parts in ids.items():
        with np.load(OUT/f'quality_{k}.npz') as f:
            assert np.isfinite(f['features']).all() and len(f['features'])==64
            assert read_quality_hash(np.concatenate(parts))==str(f['token_hash'])
            assert json.loads(str(f['ppl']))==models[k]['strict']
    for ds in ['LM1B','OWT']:
        with np.load(OUT/f'{ds}_routing_rows.npz') as r:
            dest=read(OUT/f'{ds}_routing.json')['outcomes']
            for k,v in dest.items():
                recovered=(r['ids_dense']==r['ids_'+k]).mean(-1)
                np.testing.assert_allclose(r[k][:,1],recovered,rtol=0,atol=0)
                assert recovered.mean()==v['agreement']['mean']
        for backend,tag in [('cpu','_cpu'),('gpu','')]:
            path=OUT/f'{ds}_fresh128{tag}_confirmation.json'
            if path.is_file():
                info=read(path)
                assert info['backend']==backend and info['n']==(96 if ds=='LM1B' else 48)
                for measure in ['word','word_and_counts']:
                    metric=info[measure]
                    assert 0 < metric['covered_events'] <= metric['total_events']
                    assert metric['ci_within_prespecified_0_1pp']==(max(map(abs,metric['paired_minus_other']['ci']))<.001)
                    np.testing.assert_allclose(metric['paired']['mean']-metric['other_inputs']['mean'],metric['paired_minus_other']['mean'],atol=1e-15)
        lat=read(OUT/f'{ds}_routing_latency.json')
        ext=read(OUT/f'{ds}_routing_external.json')
        assert lat['n']==16 and lat['threads']==2 and ext['n']==(32 if ds=='LM1B' else 16)
        for k,measure in ext['models'].items():
            assert len(lat['ms'][k])==16 and measure['empty_sequences']==0
            assert len(measure['strict']['per_sequence_nll'])==ext['n']
        with np.load(OUT/f'{ds}_student_top16.npz') as layers,np.load(OUT/f'{ds}_16_61412.npz') as origin:
            np.testing.assert_array_equal(layers['top'][:,:,:,0],origin['student'])
        result=read(OUT/f'{ds}_clock_specificity.json')
        centered=read(OUT/f'{ds}_time_interaction.json')['native']['learned']
        np.testing.assert_allclose(result['forward_minus_reverse']['mean'],centered['forward_minus_reverse']['mean'],atol=1e-15)
        for key in ['word','word_and_counts']:
            row=result[key]
            np.testing.assert_allclose(row['paired_per_position']['mean']-row['cross_input_per_position']['mean'],row['paired_minus_cross_input']['mean'],atol=1e-15)
    for p in [ROOT/'REFEREE_DEVELOPMENT_RESULTS.md',ROOT/'REFEREE_DEPTH_TIME.md']:
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if not ref.startswith(('http://','https://','#')):assert (p.parent/ref.split('#')[0]).exists(),ref
    paths=list(ROOT.glob('referee_*.py'))+list(ROOT.glob('collect_referee_*.py'))
    paths+=list(ROOT.glob('*referee_clock.py'))+[Path(__file__).resolve(),ROOT/'lens.py',ROOT/'trajsup.py',ROOT.parent/'models/dit.py']
    paths+=[ROOT/f for f in ['README.md','PAPER_CLAIM_MAP.md','REFEREE_DEPTH_TIME.md','REFEREE_DEVELOPMENT_RESULTS.md']]
    records=ROOT/'results/continuation_20261103'
    for ds in ['lm1b','owt']:
        paths.extend([ROOT/'results'/('onestep' if ds=='lm1b' else 'owt/onestep')/'stats.npz',
                      ROOT/f'results/commit/{ds}/stats.npz',records/f'diagonal_rollout_physical_seed20261211/{ds}/summary.json'])
    paths += [records/'real_reference_mmd/reference_features.npz', records/'real_reference_mmd/summary.json',
              records/'elf_ensemble_confirm_seed59.json.features/manifest.json',
              records/'conditional_residual_elf59/answer_h0.json',ROOT/'conditional_residual.py',
              ROOT/'probe_time_calibration.py',ROOT/'audit_generation_quality.py',ROOT/'replicate_q5_distribution_cpu.py']
    for ds in ['lm1b','owt']:
        paths.append(records/f'self_horizon_seed20261211/{ds}/n128/features/manifest.json')
    paths += [p for p in OUT.iterdir() if p.is_file() and p.name!='provenance.json']
    def label(p):
        return str(p.relative_to(ROOT.parent)) if p.is_relative_to(ROOT.parent) else str(p)
    manifest={'sha256':{label(p):digest(p) for p in sorted(set(paths))},'trained_checkpoint_sha256':summary['checkpoint_hashes'],
              'released_files':{}}
    for name in ['FLM-B-LM1B','FLM-B-OWT','FMLM-B-LM1B','FMLM-B-OWT']:
        p=Path('/ddn/scratch/nyu/awg4562/models/flm')/name/'model.safetensors'
        manifest['released_files'][str(p)]=digest(p)
    (OUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('verified',len(manifest['sha256']),'input, analysis and result files plus four release-model hashes')


def read_quality_hash(tokens):
    # The quality archive fingerprints the contiguous bytes in the original stored integer dtype.
    return sha256(np.ascontiguousarray(tokens).tobytes()).hexdigest()


if __name__=='__main__':main()
