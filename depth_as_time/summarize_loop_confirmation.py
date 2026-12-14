"""Combine the two fixed noise replications; no model or metric selection."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from depth_as_time.loop_quality import ROOT,digest,write
from depth_as_time.probe_generation_distribution import squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se


def main():
    root=ROOT/'depth_as_time/results/loop_continuation_20261106'
    output={'datasets':{},'sources':{},'scope':'Same trained checkpoints, two independent fixed noise sets; not independent training seeds. MAUVE ranges are algorithm-seed variation25/26/27, not confidence intervals. MMD contrasts condition on the frozen real2048 reference. Legacy original keys in distribution artifacts denote the common FMLM2 target.'}
    for label,folder,suffix in [('primary','evaluation_10000',''),('confirmation','confirmation_seed202611091','_fresh')]:
        paths={key:root/path for key,path in dict(evaluation=f'{folder}/evaluation.json',summary=f'{folder}/summary.json',
            features=f'features{suffix}/summary.json',real=f'real_reference{suffix}/summary.json',mauve=f'mauve_real{suffix}/summary.json').items()}
        data={key:json.loads(path.read_text()) for key,path in paths.items()}
        assert data['mauve']['status']=='complete'
        assert data['evaluation']['args']['seed']==(202611071 if label=='primary' else 202611091)
        output['sources'].update({str(path):digest(path) for path in paths.values()})
        rows=data['summary']['rows'];real_rows=next(iter(data['real']['evaluations'].values()))
        for name,row in rows.items():
            if name=='original_2step':
                row['real_mmd2']=data['real']['original']['mmd2_u_to_real'];mkey='original'
            else:
                row['real_mmd2']=real_rows[name]['mmd2_u_to_real'];mkey='evaluation/'+name
            scores=data['mauve']['scores'][mkey]
            row['real_mauve']={seed:v['mauve'] for seed,v in scores.items()}
        cache={v['metadata']['tokens_sha256']:v for v in data['features']['feature_caches'].values()}
        with np.load(root/f'real_reference{suffix}/reference_features.npz') as saved:real=saved['features']
        sigma=data['features']['sigma2']
        def kernel(x,y):return np.exp(-squared_distances(x,y)/(2*sigma))
        kernels={};cross={}
        names=['original_1step','trained_base','pre_r1','pre_r2','pre_fast_r1','pre_fast_r2']
        for name in names:
            with np.load(root/folder/f'evaluation_{name}.npz') as saved:tokens=saved['student_tokens']
            rec=cache[hashlib.sha256(tokens.tobytes()).hexdigest()]
            with np.load(rec['path']) as saved:
                assert json.loads(str(saved['metadata']))==rec['metadata'];x=saved['features']
            kernels[name]=kernel(x,x);cross[name]=kernel(x,real).mean(1)
        differences={}
        pairs=[('pre_r2','pre_r1'),('pre_fast_r2','pre_fast_r1'),('pre_r2','trained_base'),
               ('pre_fast_r2','trained_base'),('pre_fast_r2','original_1step'),('trained_base','original_1step')]
        for a,b in pairs:
            delta=rows[a]['real_mmd2']-rows[b]['real_mmd2'];se=conditional_contrast_se(kernels[a],kernels[b],cross[a],cross[b])
            differences[a+'_minus_'+b]=dict(difference=delta,reference_conditional_paired_jackknife_se=se,
                descriptive_normal_interval=[delta-1.96*se,delta+1.96*se])
        output['datasets'][label]=dict(rows=rows,paired_contrasts=data['summary']['paired_contrasts'],real_mmd_contrasts=differences)
    output['sources'][str(Path(__file__))]=digest(__file__)
    write(root/'comparison.json',output);shutil.copy2(__file__,root/Path(__file__).name)
    lines=['# Longer recurrence: two fixed evaluation samples','',output['scope'],'',
        'All models use one outer step except the FMLM2 target. The extra traversal repeats blocks2–5; native6/11 remain single. r0/r2 use the same weights trained at r1. All adapted arms continue the same2000-update parents to10000 with Adam and paired RNG preserved. Fast-gate changes only the scalar LR from1e-5 to1e-3 after the predeclared diagnostic qualified.','',
        '| Model | Calls | PPL primary / fresh | Real MAUVE seed25 primary / fresh | Real MMD primary / fresh | Speedup vs FMLM2 primary / fresh |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,a in output['datasets']['primary']['rows'].items():
        b=output['datasets']['confirmation']['rows'][name]
        lines.append(f"| {name} | {a['block_calls']} | {a['ppl']:.2f} / {b['ppl']:.2f} | {a['real_mauve']['25']:.5f} / {b['real_mauve']['25']:.5f} | {a['real_mmd2']:.5f} / {b['real_mmd2']:.5f} | {a['speedup_vs_FMLM2']:.2f}x / {b['speedup_vs_FMLM2']:.2f}x |")
    lines+=['','## Fixed contrasts','', '| Sample | Contrast | PPL ratio [paired95% interval] | Repeated-bigram difference, percentage points | Real MMD difference [reference-conditional interval] |',
            '| --- | --- | ---: | ---: | ---: |']
    for label,dataset in output['datasets'].items():
        for name in ['pre_fast_r2_minus_pre_fast_r1','pre_fast_r2_minus_trained_base','pre_fast_r2_minus_original_1step']:
            p=dataset['paired_contrasts'][name];m=dataset['real_mmd_contrasts'][name]
            ci=p['ppl_ratio']['sequence_bootstrap_ci95'];mi=m['descriptive_normal_interval']
            lines.append(f"| {label} | {name} | {p['ppl_ratio']['ratio']:.5f} [{ci[0]:.5f}, {ci[1]:.5f}] | {100*p['repeat2']['difference']:+.4f} | {m['difference']:+.6f} [{mi[0]:+.6f}, {mi[1]:+.6f}] |")
    lines+=['','[Full rows, all algorithm seeds, paired contrasts and source hashes](comparison.json).',
            '', 'Latency is eager B8,L128 generation from fresh Gaussian through argmax, synchronized and randomized within each allocation. Training exposure is matched in updates, not FLOPs. Feature distances and PPL do not prove reproduction of teacher time. No additional layer locations, repeat counts, gates, checkpoints or metric settings were selected after these confirmations.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:{n:v['ppl'] for n,v in d['rows'].items()} for k,d in output['datasets'].items()},indent=2))


if __name__=='__main__':main()
